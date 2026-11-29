"""check_memguard: the memory safeguards (plan.md amendment 2026-11-29) stop a run.

1. A smoke run (a child process) with a 0.05 GB RAM cap is refused by the preflight: exit
   PREFLIGHT_EXIT with "memory preflight" on stderr.
2. The same with --no-preflight is stopped by the runtime guard: exit GUARD_EXIT with
   "memory guard:" on stderr.
3. In process: a guard whose resident-set reading jumps over the cap after a few training steps
   makes the training loop raise MemoryCapExceeded at the next step, and the checkpoint it
   leaves registered writes the model and optimizer at that step.
4. The feature cache round-trips rows by index and refuses non-finite or fp16-overflowing rows;
   the PCA refuses non-finite input.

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

import data as D
import memguard as MG
import recog
import synth
import train as TR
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
    sources = synth.synth_sources()
    shifts = [D.source_shifts(s) for s in sources]
    train_samples = [D.split(s, 40, 5)[0] for s in sources]
    n = sum(len(s) for s in train_samples)
    gh, gw = recog.grid_for(5)
    path = os.path.join(tmp, "cache.npy")
    w = FeatureCacheWriter(path, (n, gh, gw, 8))
    w.append(np.random.default_rng(0).standard_normal((n, gh, gw, 8)).astype(np.float32))
    w.close()
    cache = FeatureCache(path)
    base = np.cumsum([0] + [len(s) for s in train_samples])[:-1]
    ds = D.ClipStream(sources, [(int(b), np.asarray(s)) for b, s in zip(base, train_samples)], shifts, 2, 2, 0)

    over = threading.Event()
    trip_after = 3

    def batches():
        for i, b in enumerate(ds):
            if i == trip_after:
                over.set()
                time.sleep(0.2)  # let the polling thread see it
            yield b

    guard = MG.MemoryGuard(1 * MG.GB, lambda m: None, "cpu", rss_fn=lambda: 2 * MG.GB if over.is_set() else 0, poll_s=0.01, grace_s=60).start()
    cfg = dict(seed=0, grid=(56, 80), feat_dim=8, K=6, dec_hidden=8, dec_chunk=3, lr=1e-3, budget_s=1e9, max_steps=50, log_every=1000)
    ckpt = os.path.join(tmp, "guard_checkpoint.pt")
    try:
        try:
            TR.train(cfg, batches(), cache, "cpu", lambda m: None, guard, ckpt)
        except MG.MemoryCapExceeded as e:
            assert "exceeded the RAM cap 1.00 GB" in str(e), e
        else:
            raise AssertionError("the guard didn't stop training")
        assert guard.checkpoint_fn is not None
        guard.checkpoint_fn()
        state = torch.load(ckpt, weights_only=False)
        # The trip shows while batch trip_after is fetched, so step trip_after runs and the next
        # check raises.
        assert state["step"] == trip_after + 1, state["step"]
        assert "model" in state and "opt" in state and state["opt"]["state"]
    finally:
        guard.stop()
        cache.close()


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
        check_trip_in_training(tmp)
        check_preflight_refuses(os.path.join(tmp, "a"))
        check_guard_stops(os.path.join(tmp, "b"))
    return "ok"
