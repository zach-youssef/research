"""The Mac's resource guards (plan "Where it runs"): peak RSS sampled with psutil and a hard
abort at 4 GB, and the disk check before the rollouts.

- ``RssGuard``: a daemon thread samples the RSS of this process and all its descendants (the
  rollout and extraction subprocesses included) every ``interval_s``, keeps the peak, and over
  the limit kills the descendants and exits the process with ``EXIT_RSS`` (the run then resumes
  from its stores). ``check()`` raises at once when the thread has tripped, for loops that want
  to stop cleanly first.
- ``disk_check``: the outputs under ``runs/<experiment>`` are capped at ``DISK_CAP_GB``, and the
  disk must hold the rest of the cap plus ``DISK_SPARE_GB`` before the rollouts start.
  ``DISK_CAP_GB`` is 7.5, not the plan's 3, by the user's D6-DISK decision (a): W6/W8 measured
  the R0 shards at 4.9-5.3 GB (7.1 GB at the peak while the rollouts run). A run whose
  rollouts would pass the cap stops before them (``r0data.rollout_room``, exit 5).
  ``DISK_DECISION`` next to it records the decision (results.md's deviations say which value
  ran and under which decision).
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
from typing import Callable, Optional

import psutil

RSS_LIMIT_BYTES = 4 * (1 << 30)
DISK_CAP_GB = 7.5
# The user's D6-DISK answer, set together with DISK_CAP_GB (results.md's deviation line is built
# from both): None while it's pending, else e.g. "user-approved (a), 2026-12-03".
DISK_DECISION: Optional[str] = "user-approved (a), 2026-12-02"
DISK_SPARE_GB = 2.0
EXIT_RSS = 3


class RssExceeded(RuntimeError):
    pass


def tree_rss(proc: psutil.Process) -> int:
    total = 0
    for p in [proc] + proc.children(recursive=True):
        try:
            total += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total


class RssGuard:
    def __init__(self, limit_bytes: int = RSS_LIMIT_BYTES, interval_s: float = 1.0,
                 on_trip: Optional[Callable[[int], None]] = None, log=print) -> None:
        self.limit, self.interval = limit_bytes, interval_s
        self.proc = psutil.Process(os.getpid())
        self.peak = 0
        self.tripped: Optional[int] = None
        self.log = log
        self.on_trip = on_trip or self._abort
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True, name="rss-guard")

    def start(self) -> "RssGuard":
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._t.join(5)

    def sample(self) -> int:
        r = tree_rss(self.proc)
        self.peak = max(self.peak, r)
        if r > self.limit and self.tripped is None:
            self.tripped = r
            self.on_trip(r)
        return r

    def check(self) -> None:
        if self.tripped is not None:
            raise RssExceeded("RSS %.2f GB over the %.2f GB limit"
                              % (self.tripped / 2 ** 30, self.limit / 2 ** 30))

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self.sample()

    def _abort(self, rss: int) -> None:
        self.log("RSS guard: %.2f GB over the %.2f GB limit; killing the subprocesses and "
                 "aborting (rerun to resume)" % (rss / 2 ** 30, self.limit / 2 ** 30))
        for p in self.proc.children(recursive=True):
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
        sys.stdout.flush()
        os._exit(EXIT_RSS)


def dir_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def disk_check(runs: str, cap_gb: float = DISK_CAP_GB, spare_gb: float = DISK_SPARE_GB
               ) -> dict:
    """Refuse when the outputs already exceed the cap, or the disk can't hold the rest of it
    plus the spare. Returns the numbers for the log."""
    used = dir_bytes(runs) / 2 ** 30
    free = shutil.disk_usage(runs).free / 2 ** 30
    need = max(cap_gb - used, 0.0) + spare_gb
    res = {"used_gb": round(used, 2), "free_gb": round(free, 2), "cap_gb": cap_gb,
           "need_free_gb": round(need, 2)}
    if used > cap_gb:
        raise RuntimeError("outputs under %s are %.2f GB, over the %.1f GB cap" % (runs, used,
                                                                                    cap_gb))
    if free < need:
        raise RuntimeError("%.2f GB free, need %.2f GB (the rest of the %.1f GB cap plus %.1f "
                           "GB spare)" % (free, need, cap_gb, spare_gb))
    return res


def watch_cap(runs: str, cap_gb: float = DISK_CAP_GB, interval_s: float = 30.0,
              stop: Optional[threading.Event] = None, on_over: Optional[Callable] = None,
              ) -> threading.Thread:
    """While the rollouts write, check the cap every ``interval_s``; over it, ``on_over``."""
    stop = stop or threading.Event()

    def run() -> None:
        while not stop.wait(interval_s):
            if dir_bytes(runs) / 2 ** 30 > cap_gb and on_over is not None:
                on_over()
                return
    t = threading.Thread(target=run, daemon=True, name="disk-cap")
    t.start()
    return t
