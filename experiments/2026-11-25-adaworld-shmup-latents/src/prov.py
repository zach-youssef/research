"""Provenance: the research commit, its dirty flag and the `inputs` fingerprint (docs/experiments.md)."""
from __future__ import annotations

import subprocess
from pathlib import Path

EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def git(exp_dir: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(exp_dir), *args], check=True, capture_output=True, encoding="utf-8",
                          text=True).stdout.strip()


def provenance(exp_dir: Path) -> dict:
    sha = git(exp_dir, "rev-parse", "HEAD")
    top = Path(git(exp_dir, "rev-parse", "--show-toplevel"))
    rel = exp_dir.resolve().relative_to(top.resolve()).as_posix()
    outputs = (f"{rel}/results.json", f"{rel}/results.md", f"{rel}/figures/")
    status = [l for l in git(exp_dir, "status", "--porcelain", "--untracked-files=all").splitlines() if l.strip()]
    dirty_lines = [l for l in status if not any(l[3:].strip('"').startswith(o) for o in outputs)]
    inputs = {}
    for p in ("src", "run.sh", "requirements.txt"):
        try:
            inputs[p] = git(exp_dir, "rev-parse", f"HEAD:{rel}/{p}")
        except subprocess.CalledProcessError:
            inputs[p] = EMPTY_TREE if p == "src" else None
    return {"sha": sha, "dirty": bool(dirty_lines), "dirty_lines": dirty_lines, "inputs": inputs}
