"""Resumable writer calls: the per-call output store, the per-thread callers and the pool.

- ``Store``: one JSONL line per finished call (its key, validity and parsed output), appended
  and fsynced as each call completes. A rerun loads it and skips every stored key, so a run
  killed at any point (a reboot of either machine, a dropped tunnel, the RSS guard) resumes
  where it stopped; a torn last line is ignored. Keys are unique per call
  (``<arm>/<unit>/<condition>/r<repeat>/k<k>``).
- ``Caller``: one per worker thread (``LocalClient`` isn't thread-safe), with its own log
  directory and one client per arm (each arm's ``ServerConfig``: the per-mode ``max_tokens``).
  On ``ServerError`` (no valid answer and a server-side failure: a timeout, a refused
  connection) it waits for the server's ``/health`` (``wait_healthy``: the launcher restarts a
  server a reboot killed) and re-makes the call once; a second failure raises ``ServerLost``,
  which stops the run (rerun to resume).
- ``run_pool``: N worker threads over a queue of tasks (a task is one chain of dependent calls,
  or one independent call). Tasks marked ``serial`` (Lh: W3's KV pool holds one Lh call next to
  three L calls, never two) go to worker 0 only, which takes them first.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from clients import local


class ServerLost(RuntimeError):
    """The server stayed unreachable or failing after a wait and a re-made call."""


class Store:
    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._recs: Dict[str, Dict[str, Any]] = {}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue            # a torn last line from a kill mid-write
                    self._recs[r["key"]] = r
        # Drop any torn tail now, so the next append starts on a fresh line.
        with open(path, "w", encoding="utf-8") as f:
            for r in self._recs.values():
                f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._recs.get(key)

    def put(self, rec: Mapping[str, Any]) -> None:
        line = json.dumps(dict(rec), sort_keys=True, ensure_ascii=False) + "\n"
        with self._lock:
            if rec["key"] in self._recs:
                raise RuntimeError("call %s stored twice" % rec["key"])
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            self._recs[rec["key"]] = dict(rec)

    def keys(self) -> List[str]:
        with self._lock:
            return list(self._recs)

    def __len__(self) -> int:
        with self._lock:
            return len(self._recs)


class Caller:
    def __init__(self, configs: Mapping[str, local.ServerConfig], log_dir: str, store: Store,
                 transport: Optional[local.Transport],
                 wait_healthy: Callable[[], bool]) -> None:
        self.configs, self.log_dir, self.store = configs, log_dir, store
        self.transport, self.wait_healthy = transport, wait_healthy
        self._clients: Dict[str, local.LocalClient] = {}
        self.made = 0                       # calls made (not loaded from the store)

    def client(self, arm: str) -> local.LocalClient:
        if arm not in self._clients:
            if arm not in self.configs:
                raise KeyError("no server config for arm %s" % arm)
            self._clients[arm] = local.LocalClient(self.configs[arm], arm, self.log_dir,
                                                   transport=self.transport)
        return self._clients[arm]

    def call(self, arm: str, key: str, messages: Sequence[Mapping[str, Any]],
             cluster_ids: Sequence[str], kind: str, repeat: int) -> Dict[str, Any]:
        """The stored record of call ``key``, making the call when it isn't stored."""
        rec = self.store.get(key)
        if rec is not None:
            return rec
        c = self.client(arm)
        try:
            res = c.call(key, messages, cluster_ids, kind, repeat)
        except local.ServerError as e:
            if not self.wait_healthy():
                raise ServerLost("%s: %s; the server didn't come back" % (key, e)) from e
            try:
                res = c.call(key, messages, cluster_ids, kind, repeat)
            except local.ServerError as e2:
                raise ServerLost("%s: failed again after the server came back: %s"
                                 % (key, e2)) from e2
        rec = {"key": key, "arm": arm, "valid": res.valid, "output": res.output,
               "tries": len(res.tries),
               "completion_tokens": sum(t["completion_tokens"] or 0 for t in res.tries),
               "truncated": any(t["truncated"] for t in res.tries),
               "wall_s": round(sum(t["wall_s"] or 0.0 for t in res.tries), 3),
               "t_end": round(time.time(), 3)}
        self.store.put(rec)
        self.made += 1
        return rec


Task = Callable[[Caller], Any]


def run_pool(tasks: Sequence[Task], serial: Sequence[Task], callers: Sequence[Caller],
             stop: Optional[threading.Event] = None) -> List[Any]:
    """Run ``tasks`` on ``len(callers)`` threads (each task gets its thread's caller) and
    ``serial`` tasks one at a time on worker 0, which takes them before any other. Returns the
    results of ``serial`` then ``tasks``, in order. The first exception stops the other workers
    from taking new tasks and is re-raised here."""
    if not callers:
        raise ValueError("no callers")
    stop = stop or threading.Event()
    main_q: "queue.Queue" = queue.Queue()
    serial_q: "queue.Queue" = queue.Queue()
    for i, t in enumerate(serial):
        serial_q.put((i, t))
    for i, t in enumerate(tasks):
        main_q.put((len(serial) + i, t))
    results: List[Any] = [None] * (len(serial) + len(tasks))
    errors: List[BaseException] = []

    def worker(w: int) -> None:
        qs = [serial_q, main_q] if w == 0 else [main_q]
        while not stop.is_set():
            item = None
            for q in qs:
                try:
                    item = q.get_nowait()
                    break
                except queue.Empty:
                    continue
            if item is None:
                return
            i, t = item
            try:
                results[i] = t(callers[w])
            except BaseException as e:  # noqa: BLE001
                errors.append(e)
                stop.set()
                return

    threads = [threading.Thread(target=worker, args=(w,), daemon=True)
               for w in range(len(callers))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    return results
