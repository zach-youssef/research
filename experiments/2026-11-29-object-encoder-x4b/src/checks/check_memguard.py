"""check_memguard: the memory safeguards (plan.md amendment 2026-11-29) stop a run.

1. A smoke run (a child process) with a 0.05 GB RAM cap is refused by the preflight: exit
   PREFLIGHT_EXIT with "memory preflight" on stderr.
2. The same with --no-preflight is stopped by the runtime guard: exit GUARD_EXIT with
   "memory guard:" on stderr.
3. In process: a guard whose memory reading jumps over the cap after a few training steps
   makes the ladder's loop raise MemoryCapExceeded at the next step, after writing the rung's
   checkpoint (model and optimizer) at that step; 3 consecutive failed readings also stop it.
4. The feature cache round-trips rows by index and refuses non-finite or fp16-overflowing rows;
   the PCA refuses non-finite input.
5. What the guard counts: touching every page of a 256 MB memory-mapped file leaves
   `private_bytes` within 64 MB, while filling a 256 MB array raises it by at least 192 MB.
6. `recover` after a trip: back under the cap it clears the trip (check passes again); still
   over, it raises MemoryCapExceeded.
7. A child process whose guard trips while its main thread never calls check() is killed by
   the guard's own thread after the grace period: exit GUARD_EXIT, "no clean stop" on stderr.
8. `tree_memory` skips a child whose measurement fails with OSError (it exited after
   children() listed it, review L2), and still raises when the process's own measurement fails.

The child runs set X4_GUARD_CHILD=1, which leaves this check out of their own checks.
"""

import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import torch

import ladder
import ladder_run
import memguard as MG
import recog
from checks import fixture
from featcache import FeatureCache, FeatureCacheWriter, NonFiniteFeatures

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def child(tmp, *extra):
    env = dict(os.environ, X4_GUARD_CHILD="1", X4_RUNS=tmp, X4_WORK_DIR=os.path.join(tmp, "work"))
    p = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", os.path.join(SRC, "main.py"), "--smoke", "--ram-cap-gb", "0.05"] + list(extra), env=env, capture_output=True, text=True, timeout=600)
    return p.returncode, p.stdout, p.stderr


def check_preflight_refuses(tmp):
    rc, out, err = child(tmp)
    assert rc == MG.PREFLIGHT_EXIT, (rc, err[-2000:])
    assert "memory preflight" in err, err[-2000:]


def check_guard_stops(tmp):
    rc, out, err = child(tmp, "--no-preflight")
    assert rc == MG.GUARD_EXIT, (rc, err[-2000:])
    assert "memory guard:" in err and "exceeded the RAM cap" in err, err[-2000:]


def check_trip_in_training(tmp):
    """The ladder's training loop: a guard whose RSS reading jumps over the cap while batch
    trip_after is fetched raises MemoryCapExceeded at the next step's check, and the rung's
    checkpoint is written at that step."""
    over = threading.Event()
    trip_after = 3
    guard = MG.MemoryGuard(1 * MG.GB, lambda m: None, "cpu", mem_fn=lambda: (2 * MG.GB, 0) if over.is_set() else (0, 0), poll_s=0.01, grace_s=60).start()
    ctx = fixture.TinyCtx(tmp, guard)
    make = ctx.make_loader

    def make_loader(setting, start):
        ds, it = make(setting, start)

        def gen():
            for i, b in enumerate(it):
                if i == trip_after:
                    over.set()
                    time.sleep(0.2)  # let the polling thread see it
                yield b

        return ds, gen()

    ctx.make_loader = make_loader
    out = os.path.join(tmp, "ladder")
    lad = ladder_run.Ladder(ctx, [("R0", {})], ctx.model_cfg({}), ladder.Rules(warmup=2, eval_every=100, w_s=100, w_p=100), 3600.0, out, stop_margin_s=0, ckpt_every_s=1e9, log_every=1000)
    try:
        try:
            lad.run()
        except MG.MemoryCapExceeded as e:
            assert "exceeded the RAM cap 1.00 GB" in str(e), e
        else:
            raise AssertionError("the guard didn't stop training")
        state = torch.load(lad.ckpt_path("R0"), weights_only=False)
        # The trip shows while batch trip_after is fetched, so step trip_after runs and the next
        # check raises.
        assert state["trainer"]["step"] == trip_after + 1, state["trainer"]["step"]
        assert state["trainer"]["opt"]["state"]
        assert guard.checkpoint_fn is None
    finally:
        guard.stop()
        ctx.close()


def check_sampling_failures(tmp):
    """SAMPLE_FAILS consecutive failures of the memory reading stop the run."""
    calls = []

    def bad():
        calls.append(1)
        if len(calls) > 1:  # start() takes one good reading
            raise OSError("no reading")
        return 0, 0

    guard = MG.MemoryGuard(1 * MG.GB, lambda m: None, "cpu", mem_fn=bad, poll_s=0.01, grace_s=60).start()
    try:
        time.sleep(0.3)
        try:
            guard.check()
        except MG.MemoryCapExceeded as e:
            assert "consecutive sampling failures" in str(e), e
        else:
            raise AssertionError("sampling failures didn't stop the run")
    finally:
        guard.stop()


def check_private_measure(tmp):
    import psutil

    me = psutil.Process()
    n = 256 * 2**20
    path = os.path.join(tmp, "mapped.bin")
    block = np.full(2**20, 7, np.uint8).tobytes()  # real data: a sparse file maps zero pages
    with open(path, "wb") as f:
        for _ in range(n // 2**20):
            f.write(block)
    before = MG.private_bytes(me)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    touched = int(mm[::4096].astype(np.int64).sum())  # one read per page: every page resident
    mapped = MG.private_bytes(me) - before
    del mm
    before = MG.private_bytes(me)
    a = np.ones(n, np.uint8)
    owned = MG.private_bytes(me) - before
    del a
    assert touched == 7 * (n // 4096) and mapped < 64 * 2**20, ("mapped pages counted", mapped)
    assert owned >= 192 * 2**20, ("private allocation not counted", owned)


def check_recover():
    level = {"v": 2 * MG.GB}
    logs = []
    guard = MG.MemoryGuard(1 * MG.GB, logs.append, "cpu", mem_fn=lambda: (level["v"], level["v"]), poll_s=60, grace_s=60)
    guard.sample()
    try:
        guard.check()
    except MG.MemoryCapExceeded as e:
        assert "--ram-cap-gb" in str(e) and "fewer loader workers" in str(e), e  # says what to do
    else:
        raise AssertionError("no trip")
    try:
        guard.recover("a setting")
    except MG.MemoryCapExceeded as e:
        assert "still 2.00 GB after ending a setting" in str(e), e
    else:
        raise AssertionError("recover cleared a trip while still over the cap")
    level["v"] = 0.5 * MG.GB
    guard.recover("a setting")
    guard.check()
    assert guard.summary()["peak_private_bytes"] == 2 * MG.GB


HARD_EXIT_CHILD = """
import sys, time
sys.path.insert(0, sys.argv[1])
import memguard as MG
g = MG.MemoryGuard(1, lambda m: None, "cpu", mem_fn=lambda: (2, 2), poll_s=0.02, grace_s=0.3).start()
time.sleep(30)
print("not killed")
"""


def check_tree_memory_race():
    """A child that exits between children() and its measurement (macOS proc_pid_rusage raises
    OSError; review L2) is skipped; the process's own measurement failing still raises."""
    import psutil

    me = psutil.Process(os.getpid())
    kid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    real = MG.private_bytes
    try:
        time.sleep(0.2)
        MG.private_bytes = lambda p: (_ for _ in ()).throw(OSError(3, "gone")) if p.pid == kid.pid else real(p)
        priv, rss = MG.tree_memory(me)
        assert priv > 0 and rss > 0, (priv, rss)
        MG.private_bytes = lambda p: (_ for _ in ()).throw(OSError(3, "gone"))
        try:
            MG.tree_memory(me)
        except OSError:
            pass
        else:
            raise AssertionError("the process's own measurement failure was swallowed")
    finally:
        MG.private_bytes = real
        kid.kill()
        kid.wait()


def check_hard_exit(tmp):
    p = subprocess.run([sys.executable, "-I", "-B", "-c", HARD_EXIT_CHILD, SRC], capture_output=True, text=True, timeout=60)
    assert p.returncode == MG.GUARD_EXIT and "no clean stop within" in p.stderr and "not killed" not in p.stdout, (p.returncode, p.stderr[-2000:])


def check_cache_and_pca(tmp):
    rng = np.random.default_rng(1)
    rows = rng.standard_normal((7, 3, 4, 5)).astype(np.float32)
    path = os.path.join(tmp, "small.npy")
    w = FeatureCacheWriter(path, rows.shape)
    w.append(rows[:4])
    w.append(rows[4:])
    w.close()
    c = FeatureCache(path)
    ids = [6, 0, 3, 3]
    assert np.array_equal(c.rows(ids), rows[ids].astype(np.float16))
    c.close()
    assert np.array_equal(np.load(path), rows.astype(np.float16))
    for bad in (np.nan, np.inf, 1e5):
        w = FeatureCacheWriter(os.path.join(tmp, "bad.npy"), (1, 2))
        try:
            w.append(np.array([[0.0, bad]]))
        except NonFiniteFeatures:
            pass
        else:
            raise AssertionError("cache accepted %r" % bad)
        finally:
            w.f.close()
    x = rng.standard_normal((50, 6))
    pca = recog.PCA(3).fit(x)
    assert np.isfinite(pca.transform(x)).all()
    x[3, 2] = np.nan
    for f in (pca.transform, recog.PCA(3).fit):
        try:
            f(x)
        except NonFiniteFeatures:
            pass
        else:
            raise AssertionError("PCA accepted nan")


def run():
    with tempfile.TemporaryDirectory() as tmp:
        check_cache_and_pca(tmp)
        check_private_measure(tmp)
        check_recover()
        check_tree_memory_race()
        check_hard_exit(tmp)
        check_trip_in_training(tmp)
        check_sampling_failures(tmp)
        check_preflight_refuses(os.path.join(tmp, "a"))
        check_guard_stops(os.path.join(tmp, "b"))
    return "ok"
