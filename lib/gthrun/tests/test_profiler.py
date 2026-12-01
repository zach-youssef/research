"""The GPU idle share from the trace's interval union (not the double-counted key_averages
sum), and a CPU profiling pass."""

import json
import os

import pytest

from gthrun import loader as L
from gthrun import profiler as P
from helpers import Trainer, linear_batch


def ev(name, ts, dur, cat="cpu_op"):
    return {"ph": "X", "name": name, "cat": cat, "ts": ts, "dur": dur}


def test_union():
    assert P.union_us([]) == 0
    assert P.union_us([(0, 10), (5, 15), (20, 30), (25, 26), (40, 40)]) == 25


def test_idle_share_from_the_union():
    """Two active steps over [0, 100) us; kernels overlap (two streams) and one runs past the
    span. Busy = |[10,30) u [20,40) u [60,100)| = 30 + 40 = 70, idle 0.3. The step annotation's
    own device-side row (X4b's double count) is not a kernel and is ignored."""
    events = [
        ev("ProfilerStep#20", 0, 50, "user_annotation"),
        ev("ProfilerStep#21", 50, 50, "user_annotation"),
        ev("ProfilerStep#20", 0, 50, "gpu_user_annotation"),
        ev("ProfilerStep#21", 50, 50, "gpu_user_annotation"),
        ev("gemm", 10, 20, "kernel"),
        ev("relu", 20, 20, "kernel"),
        ev("Memcpy HtoD", 60, 10, "gpu_memcpy"),
        ev("gemm", 65, 50, "kernel"),
        ev("before", -30, 10, "kernel"),  # a skipped step's kernel
        {"ph": "i", "name": "marker", "ts": 5},
    ]
    idle, busy, span = P.gpu_idle_share(events)
    assert span == 100 and busy == 70 and idle == pytest.approx(0.3)
    # What X4b summed: every row's device time, the annotation rows included.
    naive = 1 - sum(e["dur"] for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_user_annotation") and e["ts"] >= 0) / span
    assert naive < 0


def test_no_device_activity_is_none():
    assert P.gpu_idle_share([ev("ProfilerStep#1", 0, 10)])[0] is None
    assert P.gpu_idle_share([ev("k", 0, 10, "kernel")])[0] is None


def test_cpu_profile_pass(tmp_path):
    r = P.profile({}, lambda s: Trainer(), lambda s: L.replay_loader(linear_batch, seed=0, start=0, workers=0, pin=False, timeout_s=60), "cpu", str(tmp_path), "t", skip_first=1, wait=1, warmup=1, active=3)
    assert r["status"] == "ok" and r["gpu_idle_share"] is None and r["active_steps"] == 3
    assert 0 <= r["data_wait_share"] <= 1 and r["step_s"] > 0 and r["top"]
    assert not any(t["name"].startswith("ProfilerStep#") for t in r["top"])
    with open(os.path.join(str(tmp_path), r["trace"]), encoding="utf-8") as f:
        steps = [e for e in json.load(f)["traceEvents"] if str(e.get("name", "")).startswith("ProfilerStep#")]
    assert len(steps) == 3
    assert os.path.exists(str(tmp_path / "profile_t_table.txt"))


@pytest.mark.cuda
def test_cuda_profile_idle_share(tmp_path):
    """On CUDA the trace has kernels: the idle share is a share (X4b's sum went below 0) and
    the kernels' union is busy time."""
    r = P.profile({}, lambda s: Trainer(device="cuda", conv=True), lambda s: L.replay_loader(linear_batch, seed=0, start=0, workers=0, pin=False, timeout_s=60), "cuda", str(tmp_path), "t", skip_first=1, wait=1, warmup=1, active=3)
    assert r["status"] == "ok" and r["active_steps"] == 3
    assert r["gpu_idle_share"] is not None and 0 <= r["gpu_idle_share"] <= 1
    assert r["gpu_busy_s"] > 0
    assert not any(t["name"].startswith("ProfilerStep#") for t in r["top"])
