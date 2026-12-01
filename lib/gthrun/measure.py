"""Measuring training settings (X4b's Stage P, its generic part): timed steps, one setting
measured with every failure turned into a status, and the decision rules that pick a setting.

A setting failing never stops the caller: a CUDA out-of-memory error is status "oom", a
memory-guard trip "ram" (the setting doesn't fit in the RAM cap; the guard recovers once its
workers are shut down), a loader that delivers nothing within its timeout "timeout" (the
watchdog kills it), any other exception "error" with its message.

The interfaces: `make_trainer(setting)` -> an object with `train_step(batch)` -> {"loss",
"finite", ...}; `make_loader(setting)` -> (DataLoader or None, batch iterator).

Step times are means, not medians ("Feeding the GPU", docs/experiments.md): a loader that stalls
every few steps shows in the mean and is invisible in the median, and the mean is what the run's
wall clock pays.

One VRAM rule (`fits`): a row fits when it ran and its peak allocated VRAM plus a headroom is
within the run's VRAM cap. X4b picked its setting with a looser rule (peak reserved + 1.5 GiB
within the card's total, about 8.5 GiB of a 10 GiB card) than the one each rung then had to pass
(peak allocated + 1 GiB within the 8.5 GiB cap, about 7.5 GiB), so a pick could pass and then
fail every rung (X4b review nit); `choose` and the rungs now use the same rule.
"""

from __future__ import annotations

import contextlib
import gc
import subprocess
import time
import traceback

import numpy as np
import torch

from . import loader as L
from . import memguard as MG
from .device import device_peaks, free_device, reset_peaks, sync

GiB = 1024**3

# CUDA allocation failures that surface as a plain RuntimeError, not torch.OutOfMemoryError
# (cuBLAS/cuDNN workspaces, kernels launched after a failed allocation; X4b review L3).
OOM_MARKERS = ("out of memory", "CUBLAS_STATUS_ALLOC_FAILED", "CUDNN_STATUS_ALLOC_FAILED", "CUDNN_STATUS_NOT_ENOUGH_WORKSPACE")


def is_oom(e):
    return isinstance(e, torch.OutOfMemoryError) or (isinstance(e, RuntimeError) and not isinstance(e, MG.MemoryCapExceeded) and any(m in str(e) for m in OOM_MARKERS))


def failure(e, guard=None):
    """(status, message) of an exception that ended one setting. While the memory guard is
    tripped, any exception is "ram": the guard kills the loader workers on a trip, so the main
    thread may see their exit rather than MemoryCapExceeded."""
    first = (str(e).splitlines() or [""])[0]
    if isinstance(e, MG.MemoryCapExceeded):
        return "ram", first
    if guard is not None and guard.tripped is not None:
        return "ram", "%s (after: %s)" % (guard.tripped, first)
    if is_oom(e):
        return "oom", first
    if isinstance(e, L.LoaderTimeout):
        return "timeout", first
    return "error", "%s: %s" % (type(e).__name__, first)


@contextlib.contextmanager
def watching(guard, it):
    """The guard's on-trip action kills `it`'s workers inside the block."""
    if guard is not None:
        guard.on_trip = lambda: L.kill_workers(it)
    try:
        yield
    finally:
        if guard is not None:
            guard.on_trip = None


def attempt(what, fn, guard=None, log=None):
    """fn() for one extra measurement; a failure gives {"status", "error"} like a failed row
    (after a guard trip, once fn's workers are gone, the guard recovers or raises)."""
    try:
        return fn()
    except Exception as e:
        status, msg = failure(e, guard)
        if log is not None:
            log("%s failed (%s): %s" % (what, status, msg))
            if status == "error":
                log(traceback.format_exc())
    # Collected and recovered outside the except block, once the exception and its traceback
    # (which keep fn's frames, e.g. a trainer, alive) are released, so recovery measures honestly.
    gc.collect()
    if status == "ram":
        guard.recover(what)
    return {"status": status, "error": msg}


# --- steps --------------------------------------------------------------------------------------


def timed_steps(trainer, it, n, device, record=None, guard=None):
    """n training steps; per step (step s, data wait s, loss, finite). The step time includes
    the data wait. guard: checked before every step (a trip raises MemoryCapExceeded)."""
    if guard is not None:
        guard.check()
    out = []
    for _ in range(n):
        if guard is not None:
            guard.check()
        t0 = time.perf_counter()
        batch = next(it)
        t1 = time.perf_counter()
        r = trainer.train_step(batch)
        sync(device)
        t2 = time.perf_counter()
        out.append((t2 - t0, t1 - t0, r["loss"], r["finite"]))
        if record is not None:
            record.append(r)
    return out


def summarise_steps(steps):
    """Mean step time and data wait (module docstring), the data share of the step time, and
    the slowest step."""
    st = np.array([s[0] for s in steps], dtype=float)
    dw = np.array([s[1] for s in steps], dtype=float)
    return {"step_s": float(st.mean()), "data_wait_s": float(dw.mean()), "data_share": float(dw.sum() / st.sum()), "max_step_s": float(st.max()), "n_timed": int(len(st))}


class Smi:
    """nvidia-smi sampled every second into a CSV file (no-op without nvidia-smi)."""

    QUERY = "timestamp,utilization.gpu,memory.used,power.draw"

    def __init__(self, path):
        self.path = path
        self.p = None

    def start(self):
        try:
            self.f = open(self.path, "w", encoding="utf-8", newline="\n")
            self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=" + self.QUERY, "--format=csv,noheader,nounits", "-l", "1"], stdout=self.f, stderr=subprocess.DEVNULL)
        except OSError:
            self.p = None
        return self

    def stop(self):
        if self.p is None:
            return None
        self.p.terminate()
        try:
            self.p.wait(5)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.f.close()
        util, mem, pw = [], [], []
        for line in open(self.path, encoding="utf-8"):
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 4:
                continue
            try:
                util.append(float(parts[1]))
                mem.append(float(parts[2]))
                pw.append(float(parts[3]))
            except ValueError:
                continue
        if not util:
            return None
        return {"samples": len(util), "util_mean": float(np.mean(util)), "idle_share": float(np.mean(np.array(util) == 0)), "mem_used_max_mib": float(max(mem)), "power_mean_w": float(np.mean(pw))}


def measure(name, setting, fields, make_trainer, make_loader, device, n_warm, n_timed, *, guard=None, log=None, smi_path=None, keep=None, ram_est=None, vram_est=None, test_cap=None, start_fn=None, after_fn=None):
    """Warm-up then timed steps of one setting; returns its row ({"name", **fields, "status",
    ...}). A failure gives the row a status from `failure` and ends only this setting (after a
    memory-guard trip, once its workers are shut down, `guard.recover` lets the run go on or
    raises if memory is still over the cap).

    keep: a dict that receives the per-step losses, the trainer, the iterator and the loader when
    the caller continues the run (then the caller shuts the loader down). ram_est, vram_est: the
    preflight's expected bytes, recorded beside the measured peaks. test_cap: bytes; the guard's
    cap is lowered to it once the loader's workers are starting, so the guard trips while the main
    thread waits on them (a smoke's guard-trip row). start_fn(trainer, setting): run after the
    trainer is built and before its loader (row "start", with the device peaks it reached);
    after_fn(trainer): run after the timed steps (row "after"). A failure in either fails the row
    like a failed step."""
    reset_peaks(device)
    row = {"name": name, **fields, "ram_est": ram_est}
    if guard is not None:
        guard.window_start()
    loader = trainer = it = smi = capped = None
    tripped = False
    try:
        trainer = make_trainer(setting)
        if start_fn is not None:
            row["start"] = start_fn(trainer, setting)
            row["start_peak_alloc"], row["start_peak_reserved"] = device_peaks(device)
        loader, it = make_loader(setting)
        if guard is not None:
            guard.on_trip = lambda: L.kill_workers(it)
            if test_cap is not None:
                capped = guard.test_cap(test_cap)
                capped.__enter__()
        t0 = time.perf_counter()
        warm = timed_steps(trainer, it, n_warm, device, guard=guard)
        smi = Smi(smi_path).start() if (smi_path and device == "cuda") else None
        timed = timed_steps(trainer, it, n_timed, device, guard=guard)
        if guard is not None:
            guard.check()
        gpu = smi.stop() if smi else None
        smi = None
        if after_fn is not None:
            row["after"] = after_fn(trainer)
            if guard is not None:
                guard.check()
        row.update(summarise_steps(timed or warm))
        row["first_step_s"] = warm[0][0] if warm else None
        row["wall_s"] = time.perf_counter() - t0
        row["peak_alloc"], row["peak_reserved"] = device_peaks(device)
        row["gpu"] = gpu
        row["vram_est"] = vram_est
        row["nonfinite_steps"] = int(sum(not s[3] for s in warm + timed))
        row["status"] = "ok"
        if keep is not None:
            keep["losses"] = [s[2] for s in warm + timed]
            keep["finite"] = all(s[3] for s in warm + timed)
            keep["trainer"] = trainer
            keep["it"] = it
            keep["loader"] = loader
            loader = None  # the caller shuts it down
    except Exception as e:
        status, msg = failure(e, guard)
        tripped = status == "ram"
        row.update({"status": status, "error": msg})
        if log is not None:
            log("%s failed (%s): %s" % (name, status, msg))
            if status == "error":
                log(traceback.format_exc())
    finally:
        if guard is not None:
            guard.on_trip = None
        if capped is not None:
            capped.__exit__(None, None, None)
        if smi is not None:
            smi.stop()
        if loader is not None:
            L.shutdown(loader)
        del trainer, loader, it
        free_device(device)
        reset_peaks(device)
        if guard is not None:
            row["peak_private_bytes"], row["peak_rss_bytes"] = guard.window_peak()
    if tripped:
        row["recovered"] = guard.recover("setting %s" % name) is not None
    return row


# --- decision rules -----------------------------------------------------------------------------


def numeric_check(ref_losses, cand_losses, cand_finite, *, block, rel):
    """(ok, detail): the candidate had no non-finite loss or gradient, and each `block`-step
    block's mean loss is within `rel` (relative) of the reference's. Callers add their own
    model-specific comparisons (X4b: the final slot spread within a factor 2)."""
    n = min(len(ref_losses), len(cand_losses))
    blocks = []
    ok = bool(cand_finite) and n >= block
    for b0 in range(0, n - block + 1, block):
        r = float(np.mean(ref_losses[b0 : b0 + block]))
        c = float(np.mean(cand_losses[b0 : b0 + block]))
        d = abs(c - r) / abs(r)
        blocks.append({"steps": [b0, b0 + block], "ref": r, "cand": c, "rel_diff": d, "ok": d <= rel})
        ok &= d <= rel
    return bool(ok), {"blocks": blocks, "finite": bool(cand_finite)}


def fits(row, vram_cap, headroom):
    """(ok, detail) for one measured row: it ran, and its peak allocated VRAM plus `headroom`
    is within the run's VRAM cap (None off CUDA: no VRAM rule). Allocated, not reserved: blocks
    cached for other shapes (an evaluation's) are freed and retried before the allocator runs
    out, so what a setting needs is what it allocates; peak_reserved stays in the detail as
    information (X4b R4-M1). The same rule picks the setting (`choose`) and passes each rung."""
    if row.get("status") != "ok":
        return False, "%s (%s)" % (row.get("status"), row.get("error"))
    if vram_cap is None:
        return True, None
    if row["peak_alloc"] + headroom > vram_cap:
        return False, "headroom: peak allocated %.2f GiB + %.1f GiB > VRAM cap %.2f GiB (reserved %.2f GiB)" % (row["peak_alloc"] / GiB, headroom / GiB, vram_cap / GiB, row.get("peak_reserved", 0) / GiB)
    return True, None


def choose(rows, check, baseline, *, vram_cap, headroom, max_replacements):
    """The fastest row that `fits` and passes check(row) -> (ok, detail); at most
    1 + max_replacements candidates are checked, then the baseline. The baseline itself needs no
    check. Returns (row, tried, reason)."""
    cands = sorted([r for r in rows if fits(r, vram_cap, headroom)[0]], key=lambda r: r["step_s"])
    tried = []
    for r in cands:
        if r["name"] == baseline["name"]:
            return r, tried, "fastest passing setting is the baseline"
        if len(tried) > max_replacements:
            break
        ok, detail = check(r)
        tried.append({"name": r["name"], "ok": ok, "detail": detail})
        if ok:
            return r, tried, "fastest setting that fits with %.1f GiB headroom under the VRAM cap and passes the numeric check" % (headroom / GiB)
    return baseline, tried, "no candidate passed within %d replacements: the baseline" % max_replacements


def want_more_workers(loader_rows, threshold):
    """A loader row with more workers is worth measuring only while every measured loader row
    waits on data for more than `threshold` of its step time (X4b: the 8-worker row, 0.10)."""
    ok = [r for r in loader_rows if r.get("status") == "ok"]
    return bool(ok) and min(r["data_share"] for r in ok) > threshold


def ram_skip(need, hard):
    """A loader row is skipped before its workers start only when the preflight's estimate is
    above the guard's hard ceiling (X4b review M1); below it the guard measures and decides."""
    return need is not None and need > hard
