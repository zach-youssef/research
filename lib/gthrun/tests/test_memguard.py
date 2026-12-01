"""The memory guard (X4b's check_memguard, its generic parts 3 and 5-8) and the preflight with
the measured per-worker charge."""

import os
import subprocess
import sys
import threading
import time

import numpy as np
import psutil
import pytest

from gthrun import loader as L
from gthrun import memguard as MG
from gthrun.resume import load_ckpt, save_ckpt
from helpers import SpikeBatch, Trainer, linear_batch

LIB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # lib/


def test_private_measure_skips_mapped_pages(tmp_path):
    me = psutil.Process()
    n = 256 * 2**20
    path = str(tmp_path / "mapped.bin")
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


def test_recover():
    level = {"v": 2 * MG.GB}
    guard = MG.MemoryGuard(1 * MG.GB, lambda m: None, "cpu", mem_fn=lambda: (level["v"], level["v"]), poll_s=60, grace_s=60)
    guard.sample()
    with pytest.raises(MG.MemoryCapExceeded, match="--ram-cap-gb") as e:
        guard.check()
    assert "fewer loader workers" in str(e.value)  # says what to do
    with pytest.raises(MG.MemoryCapExceeded, match="still 2.00 GB after ending a setting"):
        guard.recover("a setting")
    level["v"] = 0.5 * MG.GB
    guard.recover("a setting")
    guard.check()
    assert guard.summary()["peak_private_bytes"] == 2 * MG.GB


def test_tree_memory_race(monkeypatch):
    """A child that exits between children() and its measurement is skipped (X4b review L2);
    the process's own measurement failing still raises."""
    me = psutil.Process(os.getpid())
    kid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    real = MG.private_bytes
    try:
        time.sleep(0.2)
        monkeypatch.setattr(MG, "private_bytes", lambda p: (_ for _ in ()).throw(OSError(3, "gone")) if p.pid == kid.pid else real(p))
        priv, rss = MG.tree_memory(me)
        assert priv > 0 and rss > 0
        monkeypatch.setattr(MG, "private_bytes", lambda p: (_ for _ in ()).throw(OSError(3, "gone")))
        with pytest.raises(OSError):
            MG.tree_memory(me)
    finally:
        kid.kill()
        kid.wait()


HARD_EXIT_CHILD = """
import sys, time
sys.path.insert(0, sys.argv[1])
from gthrun import memguard as MG
g = MG.MemoryGuard(1, lambda m: None, "cpu", mem_fn=lambda: (2, 2), poll_s=0.02, grace_s=0.3).start()
time.sleep(30)
print("not killed")
"""


def test_hard_exit():
    p = subprocess.run([sys.executable, "-I", "-B", "-c", HARD_EXIT_CHILD, LIB], capture_output=True, text=True, timeout=60)
    assert p.returncode == MG.GUARD_EXIT and "no clean stop within" in p.stderr and "not killed" not in p.stdout, (p.returncode, p.stderr[-2000:])


def test_sampling_failures_stop_the_run():
    calls = []

    def bad():
        calls.append(1)
        if len(calls) > 1:  # start() takes one good reading
            raise OSError("no reading")
        return 0, 0

    guard = MG.MemoryGuard(1 * MG.GB, lambda m: None, "cpu", mem_fn=bad, poll_s=0.01, grace_s=60).start()
    try:
        time.sleep(0.3)
        with pytest.raises(MG.MemoryCapExceeded, match="consecutive sampling failures"):
            guard.check()
    finally:
        guard.stop()


def test_trip_in_training_writes_a_checkpoint(tmp_path):
    """A training loop that checks the guard every step: a reading over the cap while batch
    trip_after is drawn stops the loop at the next step's check, and the loop's handler writes
    the checkpoint at that step (X4b check 3, with a generic loop in place of its ladder)."""
    over = threading.Event()
    trip_after = 3
    guard = MG.MemoryGuard(1 * MG.GB, lambda m: None, "cpu", mem_fn=lambda: (2 * MG.GB, 0) if over.is_set() else (0, 0), poll_s=0.01, grace_s=60).start()
    tr = Trainer()
    ckpt = str(tmp_path / "ckpt.pt")
    _, it = L.replay_loader(linear_batch, seed=1, start=0, workers=0, pin=False, timeout_s=60)
    try:
        with pytest.raises(MG.MemoryCapExceeded, match="exceeded the RAM cap 1.00 GB"):
            try:
                for i in range(100):
                    guard.check()
                    batch = next(it)
                    if i == trip_after:
                        over.set()
                        time.sleep(0.2)  # let the polling thread see it
                    tr.train_step(batch)
            except MG.MemoryCapExceeded:
                save_ckpt(ckpt, {"step": tr.steps, "consumed": it.consumed, "opt": tr.opt.state_dict()})
                raise
    finally:
        guard.stop()
    st = load_ckpt(ckpt)
    assert st["step"] == trip_after + 1 and st["consumed"] == trip_after + 1 and st["opt"]["state"]


def test_measured_worker_charge_feeds_the_preflight():
    """measure_worker_charge sees each spawned worker and its private memory; loader_items with
    it (cache_bytes 0) makes the fixed costs; the report flags a cap below the peak."""

    def make():
        return L.replay_loader(linear_batch, seed=0, start=0, workers=2, pin=False, timeout_s=120)

    m = MG.measure_worker_charge(make, 6, L.shutdown)
    assert m["workers"] == 2 and m["measure"] == MG.PEAK_MEASURE
    # A spawned worker imports torch: tens of MB at least, and under the 2 GB Windows prior here.
    assert 20e6 < m["per_worker_bytes"] < 2 * MG.GB, m
    items = MG.loader_items(2, m["per_worker_bytes"], 0, 1000, "measured")
    assert items[0][1] == 2 * m["per_worker_bytes"] and items[2][1] == 2 * 2 * 1000 * 2
    assert "measured" in items[0][0]
    assert MG.loader_items(0, MG.WORKER_PRIOR, 0, 1000, "prior") == []
    c = {"ram_cap_bytes": int(1.5 * m["per_worker_bytes"]), "vram_cap_bytes": None}
    ok, lines, summ = MG.preflight_report(c, items, {"train": [("model", 1)]}, {})
    assert not ok and "OVER" in lines[-1] and summ["host_worst_stage"] == "train"
    c["ram_cap_bytes"] = 10 * m["per_worker_bytes"] + 10000
    assert MG.preflight_report(c, items, {"train": [("model", 1)]}, {})[0]


def test_worker_charge_sees_a_peak_between_batches():
    """M4 of review 1: the charge is each worker's lifetime peak, so memory a worker touches and
    releases within a batch counts, though no sample between batches would see it."""
    spike = 300 * 10**6

    def make(fn):
        return lambda: L.replay_loader(fn, seed=0, start=0, workers=1, pin=False, timeout_s=120)

    base = MG.measure_worker_charge(make(linear_batch), 3, L.shutdown)["per_worker_bytes"]
    # The spike is mapped, written and unmapped inside each batch. Whether a sample of the
    # current footprint lands inside one depends on prefetch timing, so only the peak is tested.
    dl, it = make(SpikeBatch(spike))()
    try:
        next(it)
        pid = MG.loader_worker_pids(it)[0]
        peak = MG.worker_charges([pid], peak=True)[pid]
    finally:
        L.shutdown(dl)
    assert peak > base + spike * 0.9, (base, peak)
    assert MG.measure_worker_charge(make(SpikeBatch(spike)), 3, L.shutdown)["per_worker_bytes"] > base + spike * 0.9


def test_worker_charge_after_every_worker_exited(monkeypatch):
    def make():
        return L.replay_loader(linear_batch, seed=0, start=0, workers=2, pin=False, timeout_s=120)

    monkeypatch.setattr(MG, "worker_charges", lambda pids, peak=False: {})
    with pytest.raises(RuntimeError, match="all 2 loader workers exited"):
        MG.measure_worker_charge(make, 2, L.shutdown)


def test_worker_charge_needs_workers():
    def make():
        return L.replay_loader(linear_batch, seed=0, start=0, workers=0, pin=False, timeout_s=60)

    with pytest.raises(ValueError, match="no worker processes"):
        MG.measure_worker_charge(make, 2, L.shutdown)


def test_worker_prior_is_explicit_per_platform():
    assert MG.WORKER_PRIOR == (2.0 * MG.GB if sys.platform == "win32" else 0.4 * MG.GB)
    # loader_items takes the per-worker charge and its source with no defaults.
    with pytest.raises(TypeError):
        MG.loader_items(2, MG.WORKER_PRIOR, 0, 1000)


def test_caps_override():
    c = MG.caps("cpu", ram_cap_gb=1.5)
    assert c["ram_cap_bytes"] == int(1.5 * MG.GB) and c["ram_cap_source"] == "--ram-cap-gb" and c["vram_cap_bytes"] is None
    assert "RAM cap 1.50 GB" in MG.describe(c)
