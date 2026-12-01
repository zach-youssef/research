"""Keeps R-tier outputs out of git: they hold ROM-derived data (sprite codes, palettes, colours
read from game frames), so they live under the repo's git-ignored ``runs/`` only.

- ``out_dir`` refuses any output path that resolves outside ``<repo>/runs/`` (so under
  ``experiments/`` too, symlinks included).
- Every R-tier JSON carries ``MARKER``; ``committed_hits`` greps the repo's tracked and
  untracked files for it and for an R-tier ``"tier"`` field, so a cluster table copied anywhere
  in the repo (the experiment, ``kb/``, ``docs/``) is found before commit. A table rendered
  into markdown carries neither and isn't found: results stay aggregate (``src/README.md``).
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import List, Optional

MARKER = "wb-rom-derived: runs/ only"
_TIER_RE = re.compile(r'"tier"\s*:\s*"R[0-9]')

_SRC = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
EXPERIMENT = os.path.dirname(_SRC)
REPO = os.path.dirname(os.path.dirname(EXPERIMENT))


class GuardError(RuntimeError):
    pass


def out_dir(path: str, repo: Optional[str] = None) -> str:
    """``path`` resolved, if it is under ``<repo>/runs/``; raises otherwise. Created."""
    root = os.path.realpath(repo or REPO)
    runs = os.path.join(root, "runs")
    real = os.path.realpath(path)
    if os.path.commonpath([real, os.path.join(root, "experiments")]) == \
            os.path.join(root, "experiments"):
        raise GuardError("refusing R-tier output under experiments/: %s" % real)
    if os.path.commonpath([real, runs]) != runs or real == runs:
        raise GuardError("R-tier output must be under %s/<experiment>/: %s" % (runs, real))
    os.makedirs(real, exist_ok=True)
    return real


def scan(paths: List[str]) -> List[str]:
    """The files among ``paths`` that hold ROM-derived R-tier output."""
    hits = []
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        if MARKER in text or _TIER_RE.search(text):
            hits.append(p)
    return hits


def committed_hits(directory: str = REPO) -> List[str]:
    """Tracked, staged or untracked (not ignored) files under ``directory`` that hold R-tier
    output (git ls-files)."""
    out = subprocess.run(["git", "-C", directory, "ls-files", "-z", "--cached", "--others",
                          "--exclude-standard", "--", "."], check=True,
                         capture_output=True).stdout
    files = [os.path.join(directory, f) for f in out.decode().split("\0") if f]
    me = os.path.realpath(__file__)
    return [p for p in scan(files) if os.path.realpath(p) != me]
