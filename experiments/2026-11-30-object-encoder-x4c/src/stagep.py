"""Stage P: performance settings for the PC (plan.md, "Stage P").

Pure decision logic (`numeric_check`, `fits`, `choose`, `want_w8`) is separate from the
measuring code so the checks can test it on constructed tables. The measuring code takes
factories from main.py: `make_trainer(setting)` -> train.Trainer and `make_loader(setting)` ->
(DataLoader to shut down, endless batch iterator), the loader built from the setting's
`workers`, `pin_memory` and `feat_in`.

One setting failing doesn't stop the stage: a CUDA out-of-memory error is recorded as status
"oom", a memory-guard trip as "ram" (the setting doesn't fit in the RAM cap; the guard resumes
once its workers are shut down), a loader that delivers nothing within data.LOADER_TIMEOUT_S as
"timeout" (data.WatchedIter kills its workers), any other exception as "error" with its
message. The extras (the VRAM probes, the profiles, the validation timing, the memory snapshot)
fail the same way, each recorded with its status. Only the fp32 baseline P1 must succeed. A loader
row is skipped without starting its workers only when the preflight's estimate is above the
guard's hard ceiling; otherwise the guard decides, and each row records the estimate beside its
measured peak private memory. Every result is appended to `rows.jsonl` as it completes, keyed by the code's inputs
fingerprint, the step counts and the setting, so a rerun after a crash reuses what was measured
and runs the rest (`RowStore`).
"""

import contextlib
import gc
import hashlib
import json
import os
import statistics
import subprocess
import time
import traceback

import numpy as np
import torch

import data as D
import memguard as MG
import train as TR

GB = 1024 ** 3
FREE_MARGIN = 1.5 * GB  # the pick leaves 1.5 GB of the card free
RUNG_HEADROOM = 1.0 * GB  # each rung row's peak stays this far under the run's VRAM cap
PROBE_RESERVED_MAX = 8.5 * GB  # recompute-off settings run only if a 3-step probe stays under it
BLOCK = 50  # numeric check: 50-step blocks
NUM_REL = 0.02
SPREAD_FACTOR = 2.0
MAX_REPLACEMENTS = 2


# --- decision logic -----------------------------------------------------------------------------


def numeric_check(ref, cand, block=BLOCK, rel=NUM_REL, factor=SPREAD_FACTOR):
    """ref, cand: {"losses": [per step], "finite": bool, "spread_slot": float}. Passes when the
    candidate had no non-finite loss or gradient, each block's mean loss is within `rel` of the
    reference's, and its final spread_slot is within a factor `factor`."""
    n = min(len(ref["losses"]), len(cand["losses"]))
    blocks = []
    ok = bool(cand["finite"]) and n >= block
    for b0 in range(0, n - block + 1, block):
        r = float(np.mean(ref["losses"][b0 : b0 + block]))
        c = float(np.mean(cand["losses"][b0 : b0 + block]))
        d = abs(c - r) / abs(r)
        blocks.append({"steps": [b0, b0 + block], "ref": r, "cand": c, "rel_diff": d, "ok": d <= rel})
        ok &= d <= rel
    rs, cs = ref["spread_slot"], cand["spread_slot"]
    ratio = cs / rs if rs > 0 else float("inf")
    ok &= (1.0 / factor) <= ratio <= factor
    return bool(ok), {"blocks": blocks, "spread_ratio": ratio, "finite": bool(cand["finite"])}


def fits(row, total_bytes, margin=FREE_MARGIN):
    return row.get("status") == "ok" and row["peak_reserved"] + margin <= total_bytes


def rung_fit(row, vram_cap, headroom=RUNG_HEADROOM):
    """(ok, detail) for one rung row: it ran, and its peak allocated VRAM (start, steps and
    evaluations; the peak is not reset in between) plus `headroom` is within the run's VRAM cap
    (None off CUDA: no VRAM rule). Allocated, not reserved: the evaluations leave cached blocks
    of other shapes reserved (2.5-3.3 GiB at d5da9b6, with 5.5 GiB allocated), which the
    allocator frees and retries with before it runs out, and the ladder frees after each
    evaluation; what a rung really needs is what it allocates (1e82b99's crash was allocated
    memory: the motion balance's retained graph). peak_reserved stays in the row as information.
    X4b R4-M1."""
    if row.get("status") != "ok":
        return False, "%s (%s)" % (row.get("status"), row.get("error"))
    if vram_cap is None:
        return True, None
    if row["peak_alloc"] + headroom > vram_cap:
        return False, "headroom: peak allocated %.2f GiB + %.1f GiB > VRAM cap %.2f GiB (reserved %.2f GiB)" % (row["peak_alloc"] / GB, headroom / GB, vram_cap / GB, row["peak_reserved"] / GB)
    return True, None


def choose(rows, total_bytes, check, baseline, margin=FREE_MARGIN, max_replacements=MAX_REPLACEMENTS):
    """The fastest row that fits and passes check(row) -> (ok, detail); at most
    1 + max_replacements candidates are checked, then the baseline (fp32, TF32 off). The
    baseline itself needs no check. Returns (row, tried, reason)."""
    cands = sorted([r for r in rows if fits(r, total_bytes, margin)], key=lambda r: r["step_s"])
    tried = []
    for r in cands:
        if r["name"] == baseline["name"]:
            return r, tried, "fastest passing setting is the fp32 baseline"
        if len(tried) > max_replacements:
            break
        ok, detail = check(r)
        tried.append({"name": r["name"], "ok": ok, "detail": detail})
        if ok:
            return r, tried, "fastest setting that fits with %.1f GB free and passes the numeric check" % (margin / GB)
    return baseline, tried, "no candidate passed within %d replacements: fp32 with TF32 off" % max_replacements


def want_w8(loader_rows, threshold=0.10):
    """The 8-worker loader row runs only if every measured loader row so far waits on data for
    more than `threshold` of its step time (plan.md: "if data wait is still above 10%")."""
    ok = [r for r in loader_rows if r.get("status") == "ok"]
    return bool(ok) and min(r["data_share"] for r in ok) > threshold


def ram_skip(need, hard):
    """A loader row is skipped before its workers start only when the preflight's estimate is
    above the guard's hard ceiling (review M1); below it the guard measures and decides."""
    return need is not None and need > hard


# --- results as they complete --------------------------------------------------------------------


class RowStore:
    """Stage P's results, one JSON line each, appended (and flushed to disk) as they complete.
    A record's key hashes the code's inputs fingerprint, its kind, its name and its parameters
    (the setting and the step counts), so a rerun at the same code reuses exactly the
    measurements it would repeat; anything else is measured again. The last record of a key
    wins."""

    def __init__(self, path, inputs, log=lambda m: None):
        self.path = path
        self.inputs = inputs
        self.log = log
        self.recs = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:  # a line cut short by a crash
                        continue
                    self.recs[d["key"]] = d["value"]

    def key(self, kind, name, params):
        return hashlib.sha256(json.dumps({"inputs": self.inputs, "kind": kind, "name": name, "params": params}, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, kind, name, params):
        """The stored value, or None. Only successful measurements are reused (review L4): a
        failed one (oom, ram, timeout, error) is measured again on a rerun, since what made it
        fail (another process's memory, a transient stall) may be gone."""
        v = self.recs.get(self.key(kind, name, params))
        if isinstance(v, dict) and v.get("status", "ok") != "ok":
            self.log("stage P: %s %s stored as %s; measuring it again" % (kind, name, v["status"]))
            v = None
        if v is not None:
            self.log("stage P: %s %s reused from %s" % (kind, name, os.path.basename(self.path)))
        return v

    def put(self, kind, name, params, value):
        k = self.key(kind, name, params)
        self.recs[k] = value
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"key": k, "kind": kind, "name": name, "value": value}, default=float) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return value


# --- measuring ----------------------------------------------------------------------------------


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
        except (OSError, FileNotFoundError):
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


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def timed_steps(trainer, it, n, device, record=None, guard=None):
    """n training steps; per step (step s, data wait s, loss). The step time includes the data
    wait. guard: checked before every step (a trip raises MemoryCapExceeded)."""
    if guard is not None:
        guard.check()
    out = []
    for _ in range(n):
        if guard is not None:
            guard.check()
        t0 = time.time()
        batch = next(it)
        t1 = time.time()
        r = trainer.train_step(batch)
        sync(device)
        t2 = time.time()
        out.append((t2 - t0, t1 - t0, r["loss"], r["finite"]))
        if record is not None:
            record.append(r)
    return out


def summarise_steps(steps):
    st = [s[0] for s in steps]
    dw = [s[1] for s in steps]
    med = statistics.median(st)
    return {"step_s": med, "data_wait_s": statistics.median(dw), "data_share": float(np.sum(dw) / np.sum(st)), "n_timed": len(st)}


def reset_peaks(device):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def setting_fields(s):
    return {k: s[k] for k in ("precision", "recompute", "dec_chunk", "compile", "workers", "pin_memory", "sa_detach")}


# CUDA allocation failures that surface as a plain RuntimeError, not torch.OutOfMemoryError
# (cuBLAS/cuDNN workspaces, kernels launched after a failed allocation; review L3).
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
    if isinstance(e, D.LoaderTimeout):
        return "timeout", first
    return "error", "%s: %s" % (type(e).__name__, first)


kill_workers = D.kill_workers


@contextlib.contextmanager
def watching(guard, it):
    """The guard's on-trip action kills `it`'s workers inside the block."""
    if guard is not None:
        guard.on_trip = lambda: kill_workers(it)
    try:
        yield
    finally:
        if guard is not None:
            guard.on_trip = None


def attempt(what, fn, guard=None, log=None):
    """fn() for one of Stage P's extras; a failure gives {"status", "error"} like a failed row
    (after a guard trip, once fn's workers are gone, the guard recovers or raises)."""
    try:
        return fn()
    except Exception as e:
        status, msg = failure(e, guard)
        if log is not None:
            log("stage P: %s failed (%s): %s" % (what, status, msg))
            if status == "error":
                log(traceback.format_exc())
    # Collected and recovered outside the except block, once the exception and its traceback
    # (which keep fn's frames, e.g. a trainer, alive) are released, so recovery measures honestly.
    gc.collect()
    if status == "ram":
        guard.recover(what)
    return {"status": status, "error": msg}


def measure(name, setting, make_trainer, make_loader, device, n_warm, n_timed, smi_path=None, keep=None, vram_est=None, guard=None, log=None, test_cap=None, ram_est=None, start_fn=None, after_fn=None):
    """Warm-up then timed steps of one setting. keep: a dict that receives the per-step losses
    (for the numeric check), the trainer and the iterator when the caller continues the run.
    Returns the row; a failure gives the row a status from `failure` and ends only this
    setting (after a memory-guard trip, once its workers are shut down, `guard.recover` lets
    the run go on or raises if memory is still over the cap). test_cap: bytes; the guard's cap
    is lowered to it once the loader's workers are starting, so the guard trips while the main
    thread waits on them, as a real trip would (the smoke's guard-trip row). ram_est: the
preflight's expected host bytes, recorded beside the measured peak private memory.
    start_fn(trainer, setting): run after the trainer is built and before its loader, as the
    ladder runs a rung's start (row "start", with the device peaks it reached); after_fn(trainer):
    run after the timed steps (row "after", with the peaks so far). A failure in either fails the
    row like a failed step."""
    reset_peaks(device)
    row = {"name": name, **setting_fields(setting), "ram_est": ram_est}
    if guard is not None:
        guard.window_start()
    loader = None
    trainer = None
    smi = None
    tripped = False
    capped = None
    it = None
    try:
        trainer = make_trainer(setting)
        if start_fn is not None:
            row["start"] = start_fn(trainer, setting)
            row["start_peak_alloc"], row["start_peak_reserved"] = TR.device_peaks(device)
        loader, it = make_loader(setting)
        if guard is not None:
            guard.on_trip = lambda: kill_workers(it)
            if test_cap is not None:
                capped = guard.test_cap(test_cap)
                capped.__enter__()
        t0 = time.time()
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
        row["wall_s"] = time.time() - t0
        row["peak_alloc"], row["peak_reserved"] = TR.device_peaks(device)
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
            log("stage P: %s failed (%s): %s" % (name, status, msg))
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
            shutdown(loader)
        del trainer, loader, it
        free_device(device)
        reset_peaks(device)
        if guard is not None:
            row["peak_private_bytes"], row["peak_rss_bytes"] = guard.window_peak()
    if tripped:
        row["recovered"] = guard.recover("setting %s" % name) is not None
    return row


def free_device(device):
    """Collect garbage and, on CUDA, return the caching allocator's free blocks, so the next
    setting (or ladder rung) starts from what is really live."""
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def shutdown(loader):
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        it._shutdown_workers()


def probe_reserved(setting, make_trainer, make_loader, device, n=3, guard=None):
    """Peak reserved VRAM over n steps in the main process, or (None, OOM message). Other
    failures raise (the caller's `attempt` records them)."""
    reset_peaks(device)
    loader = None
    try:
        trainer = make_trainer(setting)
        loader, it = make_loader(dict(setting, workers=0, pin_memory=False))
        timed_steps(trainer, it, n, device, guard=guard)
        return TR.device_peaks(device)[1], None
    except RuntimeError as e:
        if not is_oom(e):
            raise
        return None, str(e).splitlines()[0]
    finally:
        if loader is not None:
            shutdown(loader)
        del loader


def continue_numeric(keep, n_total, device, val_batches, guard=None):
    """Extends a kept run to n_total steps and adds the final validation spread_slot. Its loader
    is shut down whether or not this succeeds."""
    try:
        with watching(guard, keep["it"]):
            left = n_total - len(keep["losses"])
            steps = timed_steps(keep["trainer"], keep["it"], max(0, left), device, guard=guard)
            keep["losses"] += [s[2] for s in steps]
            keep["finite"] = keep["finite"] and all(s[3] for s in steps)
            keep["spread_slot"] = TR.val_eval(keep["trainer"], val_batches())["spread_slot"]
            if guard is not None:
                guard.check()
    finally:
        shutdown(keep["loader"])
    return keep


def numeric_run(setting, make_trainer, make_loader, device, n_total, val_batches, guard=None, log=None):
    """The setting's n_total steps from seed 0 and its final spread_slot; a failed run gives
    no losses (and fails the check) with its status."""
    keep = {}
    r = measure("numeric", setting, make_trainer, make_loader, device, n_total, 0, keep=keep, guard=guard, log=log)
    if "trainer" not in keep:
        return {"losses": [], "finite": False, "spread_slot": float("nan"), "status": r["status"]}
    out = attempt("numeric run", lambda: continue_numeric(keep, n_total, device, val_batches, guard=guard), guard, log)
    if out.get("status") is not None:
        res = {"losses": [], "finite": False, "spread_slot": float("nan"), "status": out["status"]}
    else:
        res = {"losses": out["losses"], "finite": out["finite"], "spread_slot": out["spread_slot"], "status": "ok"}
    keep.clear()  # drops the trainer and the iterator
    return res


def profile(setting, make_trainer, make_loader, device, out_dir, tag, top=30, guard=None):
    """torch.profiler over schedule(skip_first=10, wait=2, warmup=3, active=5): Chrome trace,
    the key_averages top rows by device time, and the GPU busy share of the active steps.
    Failures raise (the caller's `attempt` records them)."""
    from torch.profiler import ProfilerActivity, schedule
    from torch.profiler import profile as tprofile

    trainer = make_trainer(setting)
    loader, it = make_loader(setting)
    trace = os.path.join(out_dir, "profile_%s.json" % tag)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    marks = []
    waits = []
    try:
        with watching(guard, it), tprofile(activities=acts, schedule=schedule(skip_first=10, wait=2, warmup=3, active=5), on_trace_ready=lambda p: p.export_chrome_trace(trace)) as prof:
            for i in range(10 + 2 + 3 + 5):
                if guard is not None:
                    guard.check()
                if i == 15:
                    sync(device)
                    marks.append(time.time())
                t0 = time.time()
                batch = next(it)
                if i >= 15:
                    waits.append(time.time() - t0)
                trainer.train_step(batch)
                prof.step()
            sync(device)
            marks.append(time.time())
    finally:
        shutdown(loader)
    ka = prof.key_averages()

    def dev_total(e):
        return float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0)))

    def dev_self(e):
        return float(getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0)))

    rows = sorted(ka, key=dev_total, reverse=True)[:top]
    table = [{"name": e.key, "device_time_total_us": dev_total(e), "self_device_time_us": dev_self(e), "cpu_time_total_us": float(e.cpu_time_total), "count": int(e.count)} for e in rows]
    busy_us = sum(dev_self(e) for e in ka)
    wall_us = (marks[-1] - marks[0]) * 1e6 if len(marks) == 2 else float("nan")
    with open(os.path.join(out_dir, "profile_%s_table.txt" % tag), "w", encoding="utf-8", newline="\n") as f:
        sort = "device_time_total" if device == "cuda" else "cpu_time_total"
        try:
            f.write(ka.table(sort_by=sort, row_limit=top))
        except Exception:
            f.write(ka.table(sort_by="cuda_time_total" if device == "cuda" else "cpu_time_total", row_limit=top))
    ok = wall_us == wall_us and wall_us > 0
    return {"status": "ok", "trace": os.path.basename(trace), "top": table, "active_steps": 5, "active_wall_s_approx": wall_us / 1e6, "gpu_busy_share_approx": busy_us / wall_us if ok and device == "cuda" else None, "gpu_idle_share_approx": 1 - busy_us / wall_us if ok and device == "cuda" else None, "data_wait_share": sum(waits) * 1e6 / wall_us if ok else None, "data_wait_s_per_step": sum(waits) / len(waits) if waits else None}


def memory_snapshot(setting, make_trainer, make_loader, device, out_dir, steps=5, guard=None):
    """One torch.cuda.memory._record_memory_history snapshot over `steps` steps (recompute off,
    the chosen chunk). Returns the headroom numbers."""
    if device != "cuda":
        return None
    reset_peaks(device)
    s = dict(setting, recompute=False)
    path = os.path.join(out_dir, "memory_snapshot.pickle")
    loader = None
    try:
        torch.cuda.memory._record_memory_history(max_entries=200000)
        trainer = make_trainer(s)
        loader, it = make_loader(dict(s, workers=0, pin_memory=False))
        timed_steps(trainer, it, steps, device, guard=guard)
        torch.cuda.memory._dump_snapshot(path)
        status = "ok"
    except RuntimeError as e:
        if not is_oom(e):
            raise
        status = "oom: " + str(e).splitlines()[0]
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)
        if loader is not None:
            shutdown(loader)
    total = torch.cuda.get_device_properties(0).total_memory
    a, r = TR.device_peaks(device)
    return {"status": status, "snapshot": os.path.basename(path), "recompute": False, "dec_chunk": s["dec_chunk"], "peak_alloc": a, "peak_reserved": r, "card_total": int(total), "headroom_bytes": int(total - r)}


def dump(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, default=float)
        f.write("\n")


# --- the stage ----------------------------------------------------------------------------------

FULL_COUNTS = {"warm": 20, "timed": 40, "numeric": 200, "block": BLOCK, "chunks": (32, 64), "probe": 3, "rung_timed": 20}
# The smoke's extras, so every branch runs: the 8-worker loader row whatever the data wait
# (force_w8), and a row run under a cap below the process's own memory, which the guard trips
# (trip_row: the "ram" path, recover, and the run going on).
SMOKE_COUNTS = {"warm": 2, "timed": 4, "numeric": 6, "block": 3, "chunks": (8,), "probe": 2, "rung_timed": 3, "force_w8": True, "trip_row": True}


def card_total(device):
    return torch.cuda.get_device_properties(0).total_memory if device == "cuda" else float("inf")


def run_stage_p(base, make_trainer, make_loader, val_batches, device, out_dir, log, counts, est_fn=None, rung_cfgs=None, guard=None, ram_fn=None, inputs=None, rung_start=None, rung_after=None, vram_cap=None):
    """Runs P1-P8, the loader settings, the numeric check, the pick, the informational sa_detach
    and per-rung rows, the profiles and the memory snapshot. base: the R0 setting dict (workers
    3, no pinned memory). rung_cfgs: {rung name: setting overrides} for the per-rung rows.
    guard: the run's MemoryGuard, checked every step. ram_fn(setting) -> expected host bytes
    from the preflight: a loader row whose estimate is above the guard's hard ceiling is
    recorded as "skipped: RAM" without starting its workers (below it, the guard decides), and
    every loader row records the estimate as ram_est. inputs: the code's fingerprint and the
    caps, which key `rows.jsonl`. rung_start(trainer, setting) and rung_after(trainer): each
    rung row runs the rung's real start (ladder_run.stage_start) and one of each evaluation
    (ladder_run.rung_evals) around its steps, at the pick, so every path the ladder reaches has
    run on the device first; a rung row that fails (out of VRAM included), or whose peak allocated
    VRAM isn't RUNG_HEADROOM under vram_cap (the run's cap in bytes; None off CUDA), fails the
    stage once stage_p.json is written.
    Returns the stage_p block (also written to stage_p.json)."""
    cuda = device == "cuda"
    total = card_total(device)
    os.makedirs(out_dir, exist_ok=True)
    store = RowStore(os.path.join(out_dir, "rows.jsonl"), inputs, log)
    rows = []
    n = counts
    cparams = {k: n[k] for k in ("warm", "timed")}

    def est(s):
        return est_fn(s) if est_fn else None

    def log_mem(name, r):
        if r.get("ram_est") is not None or r.get("peak_private_bytes") is not None:
            f = lambda b: "-" if b is None else "%.2f GB" % (b / MG.GB)
            log("stage P: %s host memory: preflight estimate %s, measured peak private %s (resident %s), RAM cap %s" % (name, f(r.get("ram_est")), f(r.get("peak_private_bytes")), f(r.get("peak_rss_bytes")), f(guard.cap if guard is not None else None)))

    def log_row(name, r):
        log_mem(name, r)
        if r["status"] == "ok":
            log("stage P: %s %.3f s/step, data wait %.1f%%, peak alloc %.2f GB reserved %.2f GB (estimate %s)%s" % (name, r["step_s"], 100 * r["data_share"], r["peak_alloc"] / GB, r["peak_reserved"] / GB, "-" if r["vram_est"] is None else "%.2f GB" % (r["vram_est"] / GB), "" if not r["gpu"] else ", GPU util %.0f%% idle %.0f%%" % (r["gpu"]["util_mean"], 100 * r["gpu"]["idle_share"])))
        else:
            log("stage P: %s %s%s" % (name, r["status"], " (%s)" % r["error"] if r.get("error") else ""))

    def run(name, s, keep=None, test_cap=None, ram_est=None):
        params = dict(cparams, setting=setting_fields(s), test_cap=test_cap is not None)
        r = store.get("row", name, params) if keep is None else None
        if r is None:
            log("stage P: %s %s" % (name, json.dumps(setting_fields(s))))
            if test_cap is not None:
                r = measure(name, s, make_trainer, make_loader, device, n["warm"], n["timed"], None, vram_est=est(s), guard=guard, log=log, test_cap=test_cap, ram_est=ram_est)
            else:
                r = measure(name, s, make_trainer, make_loader, device, n["warm"], n["timed"], os.path.join(out_dir, "smi_%s.csv" % name) if cuda else None, keep=keep, vram_est=est(s), guard=guard, log=log, ram_est=ram_est)
            if keep is None:
                store.put("row", name, params, r)
        log_row(name, r)
        rows.append(r)
        return r

    def skip(name, s, why):
        rows.append({"name": name, **setting_fields(s), "status": "skipped: " + why})
        log("stage P: %s skipped: %s" % (name, why))

    p1 = dict(base, precision="fp32", recompute=True, dec_chunk=base["dec_chunk"], compile=False, sa_detach=False)
    ref_params = dict(cparams, numeric=n["numeric"], setting=setting_fields(p1))
    got = store.get("reference", "P1", ref_params)
    if got is not None:
        rows.append(got["row"])
        log_row("P1", got["row"])
        ref_rec = got["ref"]
    else:
        keep = {}
        t_ref = time.time()
        run("P1", p1, keep=keep)
        if "trainer" not in keep:
            raise RuntimeError("stage P: the fp32 baseline P1 failed (%s: %s); every other setting is compared with it, so the stage stops. Fix the cause (the log above) and rerun." % (rows[-1].get("status"), rows[-1].get("error")))
        try:
            ref = continue_numeric(keep, n["numeric"], device, val_batches, guard=guard)
        except Exception as e:
            st, msg = failure(e, guard)
            raise RuntimeError("stage P: the fp32 baseline P1's numeric reference failed (%s: %s); every other setting is compared with it, so the stage stops. Fix the cause (the log above) and rerun." % (st, msg)) from e
        log("stage P: fp32 numeric reference, %d steps in %.0f s, final spread_slot %.4f" % (len(ref["losses"]), time.time() - t_ref, ref["spread_slot"]))
        ref_rec = {"losses": ref["losses"], "finite": ref["finite"], "spread_slot": ref["spread_slot"]}
        del keep, ref
        store.put("reference", "P1", ref_params, {"row": rows[-1], "ref": ref_rec})

    settings = {"P1": p1}
    for name, prec in (("P2", "tf32"), ("P3", "bf16")):
        s = dict(p1, precision=prec)
        settings[name] = s
        if not cuda:  # tf32 is CUDA only; CPU bf16 is too slow to time (check_model covers its numerics)
            skip(name, s, "CUDA only")
        else:
            run(name, s)
    for name, src in (("P4", "P1"), ("P5", "P2"), ("P6", "P3")):
        s = dict(settings[src], recompute=False)
        settings[name] = s
        if s["precision"] != "fp32" and not cuda:
            skip(name, s, "CUDA only")
            continue
        if cuda:
            pparams = {"probe": n["probe"], "setting": setting_fields(s)}
            pr = store.get("probe", name, pparams)
            if pr is None:
                pr = attempt("VRAM probe of %s" % name, lambda: dict(zip(("reserved", "error"), probe_reserved(s, make_trainer, make_loader, device, n["probe"], guard=guard))), guard, log)
                store.put("probe", name, pparams, pr)
            if pr.get("status") is not None:
                skip(name, s, "probe failed (%s: %s)" % (pr["status"], pr["error"]))
                continue
            res = pr["reserved"]
            if res is None or res > PROBE_RESERVED_MAX:
                skip(name, s, "VRAM (3-step probe %s)" % ("OOM" if res is None else "%.2f GB reserved" % (res / GB)))
                continue
        run(name, s)

    def ok_rows(pred=lambda r: True):
        return [r for r in rows if r.get("status") == "ok" and pred(r)]

    rec_on = ok_rows(lambda r: r["recompute"] and not r["compile"])
    if rec_on:
        f = min(rec_on, key=lambda r: r["step_s"])
        for ch in n["chunks"]:
            name = "P7-%s-c%d" % (f["name"], ch)
            s = dict(settings[f["name"]], dec_chunk=ch)
            settings[name] = s
            run(name, s)
    fastest = min(ok_rows(), key=lambda r: r["step_s"])
    s8 = dict(settings[fastest["name"]], compile=True)
    if TR.triton_available():
        settings["P8"] = s8
        run("P8", s8)
    else:
        skip("P8", s8, "no triton")

    def check(row):
        s = settings[row["name"]]
        cp = {"numeric": n["numeric"], "block": n["block"], "setting": setting_fields(s)}
        got = store.get("numeric_check", row["name"], cp)
        if got is not None:
            return got["ok"], got["detail"]
        log("stage P: numeric check of %s (%d steps)" % (row["name"], n["numeric"]))
        cand = numeric_run(s, make_trainer, make_loader, device, n["numeric"], val_batches, guard=guard, log=log)
        ok, detail = numeric_check(ref_rec, cand, block=n["block"])
        detail["status"] = cand["status"]
        log("stage P: numeric check of %s: %s, blocks %s, spread ratio %.3f" % (row["name"], "pass" if ok else "FAIL", ["%.4f" % b["rel_diff"] for b in detail["blocks"]], detail["spread_ratio"]))
        store.put("numeric_check", row["name"], cp, {"ok": ok, "detail": detail})
        return ok, detail

    pick_row, tried, reason = choose(ok_rows(), total, check, rows[0])
    pick = dict(settings[pick_row["name"]])
    log("stage P: compute pick %s (%s)" % (pick_row["name"], reason))

    hard = guard.hard if guard is not None else float("inf")
    loader_rows = [dict(pick_row, name="L-%s-w%d" % (pick_row["name"], pick["workers"]), ram_est=ram_fn(pick) if ram_fn else None)]
    log_mem(loader_rows[0]["name"], loader_rows[0])
    for w, pin in ((6, True), (8, True)):
        if w == 8 and not want_w8(loader_rows):
            if not n.get("force_w8"):
                log("stage P: data wait at most 10%% of the step time with %s; no 8-worker row" % [r["name"] for r in loader_rows if r.get("status") == "ok"])
                break
            log("stage P: 8-worker row run anyway (smoke: force_w8)")
        s = dict(pick, workers=w, pin_memory=pin)
        name = "L-%s-w%d%s" % (pick_row["name"], w, "p" if pin else "")
        settings[name] = s
        need = ram_fn(s) if ram_fn else None
        if ram_skip(need, hard):
            skip(name, s, "RAM (preflight expects %.2f GB with %d workers, over the guard's hard ceiling %.2f GB)" % (need / MG.GB, w, hard / MG.GB))
            rows[-1]["ram_est"] = need
            loader_rows.append(rows[-1])
            continue
        loader_rows.append(run(name, s, ram_est=need))
    if n.get("trip_row") and guard is not None:
        s = dict(pick, workers=2, pin_memory=False)
        r = run("T-guard-trip", s, test_cap=1, ram_est=ram_fn(s) if ram_fn else None)
        if r["status"] != "ram" or not r.get("recovered"):
            raise RuntimeError("stage P: the smoke's guard-trip row ended %s, not a recovered 'ram' row" % r["status"])
    best_loader = min([r for r in loader_rows if r.get("status") == "ok"], key=lambda r: r["step_s"])
    pick["workers"], pick["pin_memory"] = best_loader["workers"], best_loader["pin_memory"]
    log("stage P: loader pick %d workers, pinned %s" % (pick["workers"], pick["pin_memory"]))

    # Informational, never picked: slots detached before the last SA iteration (the paper gate).
    det = dict(pick, sa_detach=True)
    dparams = dict(cparams, setting=setting_fields(det))
    rd = store.get("row", "I-sa-detach", dparams)
    if rd is None:
        keep = {}
        log("stage P: I-sa-detach %s" % json.dumps(setting_fields(det)))
        rd = measure("I-sa-detach", det, make_trainer, make_loader, device, n["warm"], n["timed"], os.path.join(out_dir, "smi_I-sa-detach.csv") if cuda else None, keep=keep, vram_est=est(det), guard=guard, log=log)
        if "losses" in keep:
            k = min(len(keep["losses"]), len(ref_rec["losses"]))
            rd["loss_vs_ref_first_steps"] = {"steps": k, "ref_mean": float(np.mean(ref_rec["losses"][:k])), "detach_mean": float(np.mean(keep["losses"][:k])), "note": "same batches as the fp32 reference only when the pick keeps 3 workers"}
        if keep.get("loader") is not None:
            shutdown(keep["loader"])
        del keep
        store.put("row", "I-sa-detach", dparams, rd)
    log_row("I-sa-detach", rd)
    rows.append(rd)

    # Per rung at the pick: its real start, its steps and one of each evaluation, with the
    # VRAM each reached. A rung that fails here would fail in the ladder, so the stage fails.
    rung_rows = []
    for rname, over in (rung_cfgs or {}).items():
        s = dict(pick, **over)
        rp = {"warm": n["warm"], "timed": n["rung_timed"], "setting": setting_fields(s), "over": over, "start": rung_start is not None, "after": rung_after is not None}
        r = store.get("rung", rname, rp)
        if r is None:
            r = store.put("rung", rname, rp, measure("rung-" + rname, s, make_trainer, make_loader, device, n["warm"], n["rung_timed"], None, vram_est=est(s), guard=guard, log=log, start_fn=rung_start, after_fn=rung_after))
        rung_rows.append(r)
        f = lambda b: "-" if b is None else "%.2f GB" % (b / GB)
        log("stage P: rung %s at the pick: %s" % (rname, "start peak reserved %s, %.3f s/step, data wait %.1f%%, peak reserved %s%s" % (f(r.get("start_peak_reserved")), r["step_s"], 100 * r["data_share"], f(r["peak_reserved"]), "" if not r.get("after") else ", evals %s" % json.dumps(r["after"])) if r["status"] == "ok" else "%s (%s)" % (r["status"], r.get("error"))))
    failed_rungs = []
    for r in rung_rows:
        ok, detail = rung_fit(r, vram_cap)
        r["fits_headroom"] = ok
        if not ok:
            failed_rungs.append((r["name"], detail))
            log("stage P: %s fails the rung rule: %s" % (r["name"], detail))

    # Validation evaluation cost at the pick.
    vp = {"setting": setting_fields(pick)}
    ve = store.get("val_eval", "pick", vp)
    if ve is None:

        def timed_val():
            tr = make_trainer(pick)
            t0 = time.time()
            v = TR.val_eval(tr, val_batches())
            if guard is not None:
                guard.check()
            return {"status": "ok", "val_eval_s": time.time() - t0, "val_eval_at_init": v}

        ve = store.put("val_eval", "pick", vp, attempt("validation timing", timed_val, guard, log))

    # The profiles (CPU activities only off CUDA, so the smoke runs this code too) and, on
    # CUDA, the memory snapshot.
    prof = {}
    for tag, s in (("P1", p1), ("pick", pick)):
        pp = {"setting": setting_fields(s)}
        prof[tag] = store.get("profile", tag, pp) or store.put("profile", tag, pp, attempt("profile %s" % tag, lambda: profile(s, make_trainer, make_loader, device, out_dir, tag, guard=guard), guard, log))
        if prof[tag].get("status", "ok") != "ok":
            continue
        log("stage P: profile %s: GPU idle %s, data wait %.1f%% of the active steps" % (tag, "-" if prof[tag]["gpu_idle_share_approx"] is None else "%.0f%%" % (100 * prof[tag]["gpu_idle_share_approx"]), 100 * (prof[tag]["data_wait_share"] or 0)))
    mem = None
    if cuda:
        mp = {"setting": setting_fields(pick)}
        mem = store.get("memory_snapshot", "pick", mp) or store.put("memory_snapshot", "pick", mp, attempt("memory snapshot", lambda: memory_snapshot(pick, make_trainer, make_loader, device, out_dir, guard=guard), guard, log))
    block = {
        "rows": rows,
        "numeric_reference": {"setting": "P1", "steps": len(ref_rec["losses"]), "finite": ref_rec["finite"], "spread_slot": ref_rec["spread_slot"], "block_means": [float(np.mean(ref_rec["losses"][b : b + n["block"]])) for b in range(0, len(ref_rec["losses"]) - n["block"] + 1, n["block"])]},
        "numeric_checks": tried,
        "compute_pick": pick_row["name"],
        "pick": setting_fields(pick),
        "pick_reason": reason,
        "loader_rows": [r["name"] for r in loader_rows],
        "rung_rows": rung_rows,
        "rung_rule": {"measure": "peak_alloc", "vram_cap_bytes": None if vram_cap is None else int(vram_cap), "headroom_bytes": int(RUNG_HEADROOM)},
        "val_eval_s": ve.get("val_eval_s"),
        "val_eval_at_init": ve.get("val_eval_at_init"),
        "val_eval_status": ve.get("status", "ok"),
        "profiles": prof,
        "memory_snapshot": mem,
        "card_total_bytes": None if not cuda else int(total),
        "rows_file": os.path.basename(store.path),
    }
    dump(os.path.join(out_dir, "stage_p.json"), block)
    if failed_rungs:
        raise RuntimeError("stage P: rung rows failed at the pick %s: %s; the ladder would fail the same way, so the stage stops (stage_p.json has the rows). Fix the cause and rerun." % (setting_fields(pick), "; ".join("%s %s" % x for x in failed_rungs)))
    return block
