"""Device memory bookkeeping between the parts of a run: freeing, peaks, and freeing around an
evaluation whether or not it raises."""

from __future__ import annotations

import contextlib
import gc

import torch


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def free_device(device):
    """Collects garbage and, on CUDA, returns the caching allocator's free blocks, so what comes
    next (a setting, a rung, training after an evaluation) starts from what is really live."""
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def reset_peaks(device):
    free_device(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def device_peaks(device):
    """(peak allocated, peak reserved) bytes since the last reset; (0, 0) off CUDA."""
    if device == "cuda":
        return int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved())
    return 0, 0


@contextlib.contextmanager
def freeing(device):
    """Frees the device when the block ends, also when it raises (an evaluation that runs out of
    memory must not leave its cached blocks to the training that follows: X4b review 5 nit)."""
    try:
        yield
    finally:
        free_device(device)
