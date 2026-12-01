"""Checkpoints and resume: atomic writes, the cap clock across invocations, the RNG states, and
the kernel mode a resume needs to replay a run.

The rule (docs/experiments.md, "Reproducibility"): a verdict-bearing run that is resumed from a
checkpoint replays the run it would have been. That needs three things: the data stream is
indexed by batch number and restarted at the batches consumed (`gthrun.loader.IndexedStream`),
the model, optimizer and RNG states come back exactly (`save_ckpt`, `load_ckpt`, `rng_state`),
and every kernel is deterministic (`set_kernels(deterministic=True)`: X4b set
cudnn.benchmark, whose autotuned algorithm choice can differ between processes, so its resumed
runs were not bit-exact). Exploratory runs may pick fast kernels; the choice is recorded.
"""

from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch

# cuBLAS's deterministic workspace (CUDA docs, "Results reproducibility"); ":4096:8" is the
# larger of the two documented settings.
CUBLAS_WORKSPACE = ":4096:8"


class Clock:
    """Seconds used: `used_s` from earlier invocations plus this one's so far."""

    def __init__(self, used_s):
        self.base = float(used_s)
        self.t0 = time.time()

    def used(self):
        return self.base + time.time() - self.t0


def save_json(path, obj):
    """Writes obj as JSON atomically (a temporary file, then os.replace)."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, default=float)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_ckpt(path, obj):
    """torch.save(obj) atomically."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return path


def load_ckpt(path):
    """A checkpoint loaded onto the CPU, whatever device wrote it: torch.set_rng_state takes only
    CPU ByteTensors (X4b's first resume mapped its checkpoint to cuda and failed there). Move the
    model and optimizer states to the device after loading."""
    return torch.load(path, weights_only=False, map_location="cpu")


def rng_state():
    st = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    """Restores rng_state(). The tensors go back to the CPU first: a map_location may have moved
    them, and torch's setters take only CPU ByteTensors."""
    torch.set_rng_state(st["torch"].cpu())
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in st["cuda"]])


def set_kernels(*, deterministic):
    """Sets torch's kernel choice for the run and returns it as a dict for results.json.

    deterministic=True (verdict-bearing runs): deterministic algorithms (an op without one
    raises), cuDNN without autotuning, and cuBLAS's deterministic workspace. That variable must
    be set before CUDA starts (the entry script's bootstrap sets it before importing torch,
    README.md "Use"); if CUDA is already up without it this raises rather than run a resume
    that would not replay. deterministic=False: cuDNN autotuning on, for speed."""
    if deterministic:
        if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):  # unset or empty
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                raise RuntimeError("set_kernels(deterministic=True) after CUDA started without CUBLAS_WORKSPACE_CONFIG: call it first")
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    return {
        "deterministic": bool(deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
