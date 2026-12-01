"""The README's bootstrap (M1 of review 1): an experiment's main.py under `python -I` (no
PYTHONPATH, no script directory on sys.path) imports gthrun and its own src/ modules, and a
spawned loader worker does too; it sets cuBLAS's deterministic workspace when unset.

The experiment tree gets a copy of lib/gthrun, not a symlink: a non-admin on Windows (TheaterPC)
can't make symlinks (WinError 1314)."""

import os
import re
import shutil
import subprocess
import sys

from gthrun import resume

LIB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # lib/

MAIN = '''%s

import batches  # src/, through the bootstrap
from gthrun import loader

if __name__ == "__main__":
    dl, it = loader.replay_loader(batches.make, seed=3, start=0, stop=4, workers=1, pin=False, timeout_s=120)
    got = [int(b) for b in it]
    loader.shutdown(dl)
    print("ok", got, "/nonexistent" in sys.path, sys.flags.isolated, os.environ["CUBLAS_WORKSPACE_CONFIG"])
'''

BATCHES = '''def make(k, rng):
    import gthrun  # the worker resolves lib/ too
    return k * 10
'''


def snippet():
    with open(os.path.join(LIB, "gthrun", "README.md"), encoding="utf-8") as f:
        text = f.read()
    blocks = [b for b in re.findall(r"```python\n(.*?)```", text, re.S) if "lib/gthrun bootstrap" in b]
    assert len(blocks) == 1, "README.md has one bootstrap block"
    return blocks[0]


def test_bootstrap_under_isolated_mode(tmp_path):
    src = tmp_path / "experiments" / "2026-12-01-x" / "src"
    src.mkdir(parents=True)
    shutil.copytree(os.path.join(LIB, "gthrun"), str(tmp_path / "lib" / "gthrun"), ignore=shutil.ignore_patterns("tests", "__pycache__"))
    (src / "main.py").write_text(MAIN % snippet(), encoding="utf-8")
    (src / "batches.py").write_text(BATCHES, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = "/nonexistent"  # -I ignores it
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)  # the bootstrap sets it
    p = subprocess.run([sys.executable, "-I", str(src / "main.py")], cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-3000:]
    assert p.stdout.split("\n")[0] == "ok [0, 10, 20, 30] False 1 %s" % resume.CUBLAS_WORKSPACE


def test_bootstrap_keeps_a_set_workspace():
    ns = {"__file__": os.path.join(LIB, "x", "src", "main.py")}
    old = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    saved = list(sys.path)
    try:
        exec(snippet(), ns)
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    finally:
        sys.path[:] = saved
        if old is None:
            del os.environ["CUBLAS_WORKSPACE_CONFIG"]
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = old
