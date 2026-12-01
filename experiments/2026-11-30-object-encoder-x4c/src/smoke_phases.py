"""The smoke's second half (run.sh --smoke, after `--phase all`): prep, train and score as
separate processes, the way the PC runs them (plan.md, "How it runs on TheaterPC"), on the same
synthetic frames in runs/<id>/smoke_phases/.

1. `--phase prep` builds the caches and writes prep.json.
2. `--phase train --smoke-exit-at N` dies at step N (os._exit, no cleanup), as on a reboot.
3. `--phase train` in a fresh process: reads attempts.json back, sets the dead attempt's ladder
   dir aside and restarts the rung from step 0 (one restart, first evaluation at eval_every).
4. `--phase score` in a fresh process: results.json and results.md.

Between the phases it checks that the caches were reused, not rebuilt (every cache file's size
and mtime unchanged after prep), and that train and score accept the earlier records
(main.require: the same inputs from a clean tree). Exits non-zero on the first failure.
"""

import json
import os
import subprocess
import sys
import time

SRC = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, SRC)

import main as M  # noqa: E402


def log(msg):
    print("[%s] smoke_phases: %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def fail(msg):
    log("FAIL: " + msg)
    sys.exit(1)


def phase(work, extra, *args):
    cmd = [sys.executable, "-I", "-B", "-X", "utf8", os.path.join(SRC, "main.py"), "--smoke"] + list(args) + extra
    log("run " + " ".join(cmd[5:]))
    t = time.time()
    rc = subprocess.call(cmd, env=dict(os.environ, X4_WORK_DIR=work))
    log("exit %d after %.0f s" % (rc, time.time() - t))
    return rc


def cache_files(work):
    d = os.path.join(work, "cache")
    out = {}
    for r, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(r, f)
            st = os.stat(p)
            out[os.path.relpath(p, d)] = (st.st_size, st.st_mtime_ns)
    return out


def load(work, name):
    return json.load(open(os.path.join(work, name), encoding="utf-8"))


def main(argv):
    extra = [a for a in argv if a != "--smoke"]
    if any(a in ("--phase", "--device-checks", "--smoke-exit-at") for a in extra):
        fail("takes only the memory-cap options (got %s)" % extra)
    work = os.path.join(os.environ["X4_RUNS"], "smoke_phases")
    t0 = time.time()

    if phase(work, extra, "--phase", "prep") != 0:
        fail("prep")
    prep = load(work, "prep.json")
    cache = cache_files(work)
    if not cache:
        fail("prep wrote no cache files")

    rc = phase(work, extra, "--phase", "train", "--smoke-exit-at", str(M.SMOKE_INTERRUPT_STEP))
    if rc != M.SMOKE_EXIT_CODE:
        fail("the dying train process exited %d, not %d" % (rc, M.SMOKE_EXIT_CODE))
    att = load(work, "attempts.json")
    if len(att) != 1 or att[0].get("ended") is not None or not att[0].get("started"):
        fail("after the exit, attempts.json should hold one unfinished attempt with a start time: %s" % att)
    if not os.path.isdir(os.path.join(work, "ladder")):
        fail("the dying train process left no ladder dir")
    if os.path.exists(os.path.join(work, "train_done.json")):
        fail("the dying train process wrote train_done.json")

    if phase(work, extra, "--phase", "train") != 0:
        fail("the restarted train")
    td = load(work, "train_done.json")
    a1 = td["attempts"][0]
    if td["restarts"] != 1 or not a1.get("interrupted") or a1.get("dir") != "ladder.attempt1" or not os.path.isdir(os.path.join(work, "ladder.attempt1")):
        fail("expected one restart with ladder.attempt1 set aside, got %s" % td["attempts"])
    if not os.path.isfile(os.path.join(work, "ladder.attempt1", "ckpt_R3.pt")):
        fail("the dead attempt left no checkpoint in ladder.attempt1 (it died before its first save, so the restart tested nothing)")
    if not (a1.get("used_s") or 0) > 0:
        fail("the dead attempt's time isn't counted: %s" % a1)
    if td["wall_s"] < a1["used_s"]:
        fail("train wall_s %.1f is less than the dead attempt's %.1f" % (td["wall_s"], a1["used_s"]))
    trace = td["record"]["trace"]
    if trace and trace[0]["step"] != M.rules(M.SMOKE).eval_every:
        fail("the restarted rung's first evaluation is at step %s, not %d: it resumed" % (trace[0]["step"], M.rules(M.SMOKE).eval_every))
    if td["inputs"] != prep["inputs"] or td["dirty"] != prep["dirty"]:
        fail("train ran at other code than prep (inputs %s vs %s)" % (td["inputs"], prep["inputs"]))
    if cache_files(work) != cache:
        fail("the train phase rebuilt or changed the caches")

    if phase(work, extra, "--phase", "score") != 0:
        fail("score")
    res = load(work, "results.json")
    if cache_files(work) != cache:
        fail("the score phase rebuilt or changed the caches")
    if res["commits"][0]["sha"] != prep["commit"] or set(res["verdicts"]) != set(M.CLAIMS):
        fail("results.json: commit %s (prep %s), verdicts %s" % (res["commits"][0]["sha"], prep["commit"], sorted(res["verdicts"])))
    if not os.path.exists(os.path.join(work, "results.md")):
        fail("score wrote no results.md")
    if res["wall_clock_s"] < td["wall_s"]:
        fail("results wall_clock_s %.1f is less than training's %.1f" % (res["wall_clock_s"], td["wall_s"]))
    log("ok: prep, a dying train (exit %d), a restarted train (1 restart, from step 0), score; caches reused (%d files); %.0f s" % (M.SMOKE_EXIT_CODE, len(cache), time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
