"""Resume by replay: a run interrupted at a checkpoint and resumed (with another worker count)
ends bit-for-bit where the uninterrupted run ends; the stream is in order whatever the worker
count; the RNG states, atomic writes, kernel mode and the cap clock."""

import os
import random
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from gthrun import loader as L
from gthrun import resume as R
from helpers import Trainer, linear_batch

SEED = 7
N = 24


@pytest.fixture(autouse=True)
def kernels():
    R.set_kernels(deterministic=True)
    yield
    torch.use_deterministic_algorithms(False)


def train(tr, it, n):
    return [tr.train_step(next(it))["loss"] for _ in range(n)]


def params(tr):
    return [p.detach().clone() for p in tr.model.parameters()]


def uninterrupted(workers, device):
    torch.manual_seed(SEED)
    tr = Trainer(seed=0, device=device, conv=device == "cuda")
    dl, it = L.replay_loader(linear_batch, seed=SEED, start=0, workers=workers, pin=False, timeout_s=120)
    try:
        losses = train(tr, it, N)
    finally:
        L.shutdown(dl)
    return losses, params(tr)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("workers", [(0, 0), (2, 3)])
def test_resume_replays_the_run(tmp_path, workers, device):
    """On CUDA the model has a Conv1d (cuDNN) and its dropout draws from the CUDA generator,
    so the replay covers cuDNN's deterministic mode and the CUDA RNG state's round trip."""
    w1, w2 = workers
    ref_losses, ref_params = uninterrupted(w1, device)

    # First invocation: K steps, a checkpoint, then the process "dies" (everything dropped).
    k = 10
    torch.manual_seed(SEED)
    tr = Trainer(seed=0, device=device, conv=device == "cuda")
    dl, it = L.replay_loader(linear_batch, seed=SEED, start=0, workers=w1, pin=False, timeout_s=120)
    first = train(tr, it, k)
    ck = str(tmp_path / "ckpt.pt")
    R.save_ckpt(ck, {"model": tr.model.state_dict(), "opt": tr.opt.state_dict(), "rng": R.rng_state(), "consumed": it.consumed})
    L.shutdown(dl)
    # Batches drawn after the checkpoint but never trained on: the resume must not see them.
    torch.rand(100)
    torch.rand(100, device=device)
    np.random.rand(5)
    random.random()
    del tr, dl, it

    # Second invocation, another worker count.
    st = R.load_ckpt(ck)
    tr = Trainer(seed=123, device=device, conv=device == "cuda")  # other init: everything must come from the checkpoint
    tr.model.load_state_dict(st["model"])
    tr.opt.load_state_dict(st["opt"])
    R.set_rng_state(st["rng"])
    assert st["consumed"] == k
    dl, it = L.replay_loader(linear_batch, seed=SEED, start=st["consumed"], workers=w2, pin=False, timeout_s=120)
    try:
        second = train(tr, it, N - k)
    finally:
        L.shutdown(dl)
    assert first + second == ref_losses
    for a, b in zip(params(tr), ref_params):
        assert torch.equal(a, b)


def test_stream_order_is_independent_of_workers():
    def batches(workers, start, n):
        dl, it = L.replay_loader(linear_batch, seed=3, start=start, workers=workers, pin=False, timeout_s=120)
        try:
            return [next(it)[0] for _ in range(n)], it.consumed
        finally:
            L.shutdown(dl)

    ref, c = batches(0, 0, 9)
    assert c == 9
    for w in (1, 3):
        got, _ = batches(w, 0, 9)
        assert all(torch.equal(a, b) for a, b in zip(got, ref))
    tail, c = batches(2, 4, 5)
    assert c == 9 and all(torch.equal(a, b) for a, b in zip(tail, ref[4:]))


def test_out_of_order_stream_is_refused():
    it = L.Replay(iter([(0, "a"), (2, "c")]), 0)
    assert next(it) == "a"
    with pytest.raises(L.StreamOrderError):
        next(it)


def test_stop_and_bad_ranges():
    ds = L.IndexedStream(linear_batch, seed=0, start=2, stop=5)
    assert [k for k, _ in ds] == [2, 3, 4]
    with pytest.raises(ValueError):
        L.IndexedStream(linear_batch, seed=0, start=5, stop=2)


def test_rng_state_round_trip_through_a_cpu_checkpoint(tmp_path):
    st = R.rng_state()
    a = (torch.rand(3), np.random.rand(3), random.random())
    p = str(tmp_path / "rng.pt")
    R.save_ckpt(p, st)
    R.set_rng_state(R.load_ckpt(p))
    b = (torch.rand(3), np.random.rand(3), random.random())
    assert torch.equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


@pytest.mark.cuda
def test_rng_state_from_a_cuda_mapped_checkpoint(tmp_path):
    """X4b's first resume mapped its checkpoint to cuda; set_rng_state takes it back."""
    st = R.rng_state()
    a = torch.rand(3, device="cuda")
    p = str(tmp_path / "rng.pt")
    torch.save(st, p)
    R.set_rng_state(torch.load(p, weights_only=False, map_location="cuda"))
    assert torch.equal(a, torch.rand(3, device="cuda"))


def test_atomic_writes(tmp_path):
    p = str(tmp_path / "s.json")
    R.save_json(p, {"a": 1})
    assert R.load_json(p) == {"a": 1} and not os.path.exists(p + ".tmp")
    assert R.load_json(str(tmp_path / "none.json"), default={}) == {}
    with open(p, "rb") as f:
        assert b"\r" not in f.read()


def test_kernel_modes():
    d = R.set_kernels(deterministic=True)
    assert d["deterministic"] and not d["cudnn_benchmark"] and d["cublas_workspace_config"]
    assert torch.are_deterministic_algorithms_enabled()
    d = R.set_kernels(deterministic=False)
    assert not d["deterministic"] and d["cudnn_benchmark"] and not torch.are_deterministic_algorithms_enabled()
    with pytest.raises(TypeError):
        R.set_kernels()  # the choice is explicit


LIB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KERNELS_SCRIPT = """
import sys
sys.path.insert(0, sys.argv[1])
import torch
from gthrun import resume
if sys.argv[2] == "cuda-first":
    torch.zeros(1, device="cuda")  # CUDA starts before set_kernels
try:
    d = resume.set_kernels(deterministic=True)
except RuntimeError as e:
    print("refused", e)
else:
    print("set", d["cublas_workspace_config"])
"""


def run_set_kernels(order, workspace):
    """set_kernels(deterministic=True) in a fresh process, with CUBLAS_WORKSPACE_CONFIG unset or
    empty (`workspace`), since conftest sets it for this one (review 2, L2)."""
    env = {k: v for k, v in os.environ.items() if k != "CUBLAS_WORKSPACE_CONFIG"}
    if workspace is not None:
        env["CUBLAS_WORKSPACE_CONFIG"] = workspace
    p = subprocess.run([sys.executable, "-I", "-c", KERNELS_SCRIPT, LIB, order], env=env,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()


@pytest.mark.parametrize("workspace", [None, ""])
def test_set_kernels_sets_the_workspace_before_cuda(workspace):
    assert run_set_kernels("kernels-first", workspace) == "set " + R.CUBLAS_WORKSPACE


@pytest.mark.cuda
@pytest.mark.parametrize("workspace", [None, ""])
def test_set_kernels_refuses_once_cuda_started_without_the_workspace(workspace):
    out = run_set_kernels("cuda-first", workspace)
    assert out.startswith("refused set_kernels(deterministic=True) after CUDA started"), out


def test_clock():
    c = R.Clock(100.0)
    time.sleep(0.05)
    assert 100.04 < c.used() < 101
