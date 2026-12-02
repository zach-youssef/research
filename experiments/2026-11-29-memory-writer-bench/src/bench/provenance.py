"""Provenance for ``results.json`` (docs/experiments.md, "results.json" and "Reproducibility"):
commits with dirty flags, the ``inputs`` fingerprint, the environment, and the invocation log
of a resumed run.

A tree is dirty when ``git status --porcelain`` lists anything outside the experiment's own
outputs (``results.json``, ``results.md``, ``figures/``, ``eval/``). The fingerprint is the git
object ids of ``src``, ``run.sh`` and ``requirements.txt`` at HEAD; on a dirty tree the pilot
and the full run refuse to start, since the R0 tiers and the results are bound to it.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional

from extract import guard

REPO = guard.REPO
EXPERIMENT = guard.EXPERIMENT
EXP_ID = os.path.basename(EXPERIMENT)
EXP_REL = os.path.relpath(EXPERIMENT, REPO)
OUTPUTS = ("results.json", "results.md", "figures/", "eval/")
INPUT_PATHS = ("src", "run.sh", "requirements.txt")
HARNESS_REPO = "game-transformer-harness"


def _git(args: List[str], cwd: str = REPO) -> str:
    return subprocess.run(["git"] + args, cwd=cwd, check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE).stdout.decode("utf-8").strip()


def head(cwd: str = REPO) -> str:
    return _git(["rev-parse", "HEAD"], cwd)


def dirty_paths(cwd: str = REPO, exp_rel: Optional[str] = EXP_REL) -> List[str]:
    out = _git(["status", "--porcelain", "--untracked-files=all"], cwd)
    paths = [ln[3:] for ln in out.splitlines() if ln.strip()]
    if exp_rel is None:
        return paths
    own = tuple(exp_rel + "/" + o for o in OUTPUTS)
    return [p for p in paths if not (p in own or p.startswith(own))]


def inputs(sha: str = "HEAD") -> Dict[str, str]:
    return {p: _git(["rev-parse", "%s:%s/%s" % (sha, EXP_REL, p)]) for p in INPUT_PATHS}


def commits(harness: str) -> List[Dict[str, Any]]:
    return [{"repo": "research", "sha": head(), "dirty": bool(dirty_paths())},
            {"repo": HARNESS_REPO, "sha": head(harness),
             "dirty": bool(dirty_paths(harness, None))}]


def require_clean() -> None:
    d = dirty_paths()
    if d:
        raise SystemExit("the tree is dirty (%s): commit first; the R0 tiers and the results "
                         "are bound to the committed inputs" % ", ".join(d[:5]))


def packages() -> List[str]:
    out = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"],
                         stdout=subprocess.PIPE, check=True).stdout.decode("utf-8")
    return sorted(ln for ln in out.splitlines()
                  if ln.strip() and not ln.startswith(("pip==", "setuptools==")))


def mac_os() -> str:
    if sys.platform == "darwin":
        return "macOS %s %s" % (platform.mac_ver()[0], platform.machine())
    return "%s %s %s" % (platform.system(), platform.release(), platform.machine())


def env(gpu: Optional[Mapping[str, Any]], servers: Mapping[str, Any]) -> Dict[str, Any]:
    return {"python": platform.python_version(), "os": mac_os(), "packages": packages(),
            "gpu": dict(gpu) if gpu else None, "servers": dict(servers)}


class Invocations:
    """``<dir>/invocations.jsonl``, following ``lib/gthrun``'s ``results.Invocations`` (not
    imported: that package needs Python 3.12 and a ``uses_lib`` plan key). One record at the
    start (UTC start, sha, dirty, inputs), a heartbeat a minute (``beat``) and one at the end,
    so a killed invocation's wall clock is known to the minute and a resumed run's total is
    the sum. ``fresh`` (required) removes an old log; a resume refuses inputs that differ from
    the first invocation's, and every invocation refuses a dirty tree (``require_clean``). A
    line cut short by a crash is skipped."""

    def __init__(self, d: str, *, fresh: bool) -> None:
        self.path = os.path.join(d, "invocations.jsonl")
        os.makedirs(d, exist_ok=True)
        if fresh and os.path.exists(self.path):
            os.remove(self.path)
        require_clean()
        if os.path.exists(self.path) and os.path.getsize(self.path):
            with open(self.path, "rb+") as f:          # a line torn by a crash: end it, so
                f.seek(-1, os.SEEK_END)                 # this invocation's records start clean
                if f.read(1) != b"\n":
                    f.write(b"\n")
        prev = self.records()
        if not fresh and not prev:
            raise SystemExit("nothing to resume: %s has no invocations" % self.path)
        now_inputs = inputs()
        if prev and prev[0]["inputs"] != now_inputs:
            raise SystemExit("the code changed since the run's first invocation (inputs %s, "
                             "now %s): start it fresh"
                             % (json.dumps(prev[0]["inputs"], sort_keys=True),
                                json.dumps(now_inputs, sort_keys=True)))
        self.t0 = time.time()
        self.id = "%d-%d-%s" % (os.getpid(), int(self.t0 * 1000), os.urandom(4).hex())
        self._append({"id": self.id, "event": "start", "start": self.t0, "end": self.t0,
                      "sha": head(), "dirty": False, "inputs": now_inputs})

    def _append(self, obj: Mapping[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(obj, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def beat(self) -> None:
        self._append({"id": self.id, "event": "beat", "start": self.t0, "end": time.time()})

    def end(self, status: str) -> None:
        self._append({"id": self.id, "event": "end", "status": status, "start": self.t0,
                      "end": time.time()})

    def records(self) -> List[Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                for ln in f:
                    try:
                        d = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    r = out.setdefault(d["id"], {"id": d["id"], "start": d["start"],
                                                 "end": d["end"], "inputs": None})
                    r["end"] = max(r["end"], d["end"])
                    if d.get("event") == "start":
                        r.update(sha=d["sha"], dirty=d["dirty"], inputs=d["inputs"])
        return sorted(out.values(), key=lambda r: r["start"])

    def total_s(self) -> float:
        return sum((time.time() if r["id"] == self.id else r["end"]) - r["start"]
                   for r in self.records())

    def summary(self) -> List[Dict[str, Any]]:
        """results.json's ``invocations``: per invocation its UTC start, wall seconds, sha and
        dirtiness."""
        out = []
        for r in self.records():
            e = time.time() if r["id"] == self.id else r["end"]
            out.append({"start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(r["start"])),
                        "wall_s": round(e - r["start"], 1), "sha": r.get("sha"),
                        "dirty": r.get("dirty")})
        return out
