"""Stage P: performance settings for the PC (plan.md, "Stage P").

Pure decision logic (`numeric_check`, `fits`, `choose`) is separate from the measuring code so
the checks can test it on constructed tables. The measuring code takes factories from main.py:
`make_trainer(setting)` -> train.Trainer and `make_loader(workers, pin)` -> an endless batch
iterator (with its DataLoader to shut down).
"""

import gc
import json
import os
import statistics
import subprocess
import time

import numpy as np
import torch

import train as TR

GB = 1024 ** 3
FREE_MARGIN = 1.5 * GB  # the pick leaves 1.5 GB of the card free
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


def timed_steps(trainer, it, n, device, record=None):
    """n training steps; per step (step s, data wait s, loss). The step time includes the data
    wait."""
    out = []
    for _ in range(n):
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


def measure(name, setting, make_trainer, make_loader, device, n_warm, n_timed, smi_path=None, keep=None, vram_est=None):
    """Warm-up then timed steps of one setting. keep: a list that receives the per-step losses
    (for the numeric check), the trainer and the iterator when the caller continues the run.
    Returns the row; a CUDA OOM gives status "oom"."""
    reset_peaks(device)
    row = {"name": name, **setting_fields(setting)}
    loader = None
    try:
        trainer = make_trainer(setting)
        loader, it = make_loader(setting["workers"], setting["pin_memory"])
        t0 = time.time()
        warm = timed_steps(trainer, it, n_warm, device)
        smi = Smi(smi_path).start() if (smi_path and device == "cuda") else None
        timed = timed_steps(trainer, it, n_timed, device)
        gpu = smi.stop() if smi else None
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
    except torch.OutOfMemoryError as e:
        row.update({"status": "oom", "error": str(e).splitlines()[0]})
    finally:
        if loader is not None:
            shutdown(loader)
    return row


def shutdown(loader):
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        it._shutdown_workers()


def probe_reserved(setting, make_trainer, make_loader, device, n=3):
    reset_peaks(device)
    loader = None
    try:
        trainer = make_trainer(setting)
        loader, it = make_loader(0, False)
        timed_steps(trainer, it, n, device)
        return TR.device_peaks(device)[1], None
    except torch.OutOfMemoryError as e:
        return None, str(e).splitlines()[0]
    finally:
        if loader is not None:
            shutdown(loader)
        del loader


def continue_numeric(keep, n_total, device, val_batches):
    """Extends a kept run to n_total steps and adds the final validation spread_slot."""
    left = n_total - len(keep["losses"])
    steps = timed_steps(keep["trainer"], keep["it"], max(0, left), device)
    keep["losses"] += [s[2] for s in steps]
    keep["finite"] = keep["finite"] and all(s[3] for s in steps)
    keep["spread_slot"] = TR.val_eval(keep["trainer"], val_batches())["spread_slot"]
    shutdown(keep["loader"])
    return keep


def numeric_run(setting, make_trainer, make_loader, device, n_total, val_batches):
    keep = {}
    measure("numeric", setting, make_trainer, make_loader, device, n_total, 0, keep=keep)
    if "trainer" not in keep:
        return {"losses": [], "finite": False, "spread_slot": float("nan")}
    return continue_numeric(keep, n_total, device, val_batches)


def profile(setting, make_trainer, make_loader, device, out_dir, tag, top=30):
    """torch.profiler over schedule(skip_first=10, wait=2, warmup=3, active=5): Chrome trace,
    the key_averages top rows by device time, and the GPU busy share of the active steps."""
    from torch.profiler import ProfilerActivity, schedule
    from torch.profiler import profile as tprofile

    trainer = make_trainer(setting)
    loader, it = make_loader(setting["workers"], setting["pin_memory"])
    trace = os.path.join(out_dir, "profile_%s.json" % tag)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    marks = []
    try:
        with tprofile(activities=acts, schedule=schedule(skip_first=10, wait=2, warmup=3, active=5), on_trace_ready=lambda p: p.export_chrome_trace(trace)) as prof:
            for i in range(10 + 2 + 3 + 5):
                if i == 15:
                    sync(device)
                    marks.append(time.time())
                trainer.train_step(next(it))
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
    return {"trace": os.path.basename(trace), "top": table, "active_steps": 5, "active_wall_s_approx": wall_us / 1e6, "gpu_busy_share_approx": busy_us / wall_us if wall_us == wall_us and wall_us > 0 else None}


def memory_snapshot(setting, make_trainer, make_loader, device, out_dir, steps=5):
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
        loader, it = make_loader(0, False)
        timed_steps(trainer, it, steps, device)
        torch.cuda.memory._dump_snapshot(path)
        status = "ok"
    except torch.OutOfMemoryError as e:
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
SMOKE_COUNTS = {"warm": 2, "timed": 4, "numeric": 6, "block": 3, "chunks": (8,), "probe": 2, "rung_timed": 3}


def card_total(device):
    return torch.cuda.get_device_properties(0).total_memory if device == "cuda" else float("inf")


def run_stage_p(base, make_trainer, make_loader, val_batches, device, out_dir, log, counts, est_fn=None, rung_cfgs=None):
    """Runs P1-P8, the loader settings, the numeric check, the pick, the informational sa_detach
    and per-rung rows, the profiles and the memory snapshot. base: the R0 setting dict (workers
    3, no pinned memory). rung_cfgs: {rung name: setting overrides} for the per-rung rows.
    Returns the stage_p block."""
    cuda = device == "cuda"
    total = card_total(device)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    n = counts

    def est(s):
        return est_fn(s) if est_fn else None

    def run(name, s, keep=None):
        log("stage P: %s %s" % (name, json.dumps(setting_fields(s))))
        r = measure(name, s, make_trainer, make_loader, device, n["warm"], n["timed"], os.path.join(out_dir, "smi_%s.csv" % name) if cuda else None, keep=keep, vram_est=est(s))
        rows.append(r)
        if r["status"] == "ok":
            log("stage P: %s %.3f s/step, data wait %.1f%%, peak alloc %.2f GB reserved %.2f GB (estimate %s)%s" % (name, r["step_s"], 100 * r["data_share"], r["peak_alloc"] / GB, r["peak_reserved"] / GB, "-" if r["vram_est"] is None else "%.2f GB" % (r["vram_est"] / GB), "" if not r["gpu"] else ", GPU util %.0f%% idle %.0f%%" % (r["gpu"]["util_mean"], 100 * r["gpu"]["idle_share"])))
        else:
            log("stage P: %s %s" % (name, r["status"]))
        return r

    def skip(name, s, why):
        rows.append({"name": name, **setting_fields(s), "status": "skipped: " + why})
        log("stage P: %s skipped: %s" % (name, why))

    p1 = dict(base, precision="fp32", recompute=True, dec_chunk=base["dec_chunk"], compile=False, sa_detach=False)
    keep = {}
    t_ref = time.time()
    run("P1", p1, keep=keep)
    ref = continue_numeric(keep, n["numeric"], device, val_batches) if "trainer" in keep else None
    if ref is None:
        raise RuntimeError("stage P: the fp32 baseline P1 failed (%s)" % rows[-1].get("status"))
    log("stage P: fp32 numeric reference, %d steps in %.0f s, final spread_slot %.4f" % (len(ref["losses"]), time.time() - t_ref, ref["spread_slot"]))
    ref_rec = {"losses": ref["losses"], "finite": ref["finite"], "spread_slot": ref["spread_slot"]}
    del keep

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
            res, err = probe_reserved(s, make_trainer, make_loader, device, n["probe"])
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
        log("stage P: numeric check of %s (%d steps)" % (row["name"], n["numeric"]))
        cand = numeric_run(s, make_trainer, make_loader, device, n["numeric"], val_batches)
        ok, detail = numeric_check(ref_rec, cand, block=n["block"])
        log("stage P: numeric check of %s: %s, blocks %s, spread ratio %.3f" % (row["name"], "pass" if ok else "FAIL", ["%.4f" % b["rel_diff"] for b in detail["blocks"]], detail["spread_ratio"]))
        return ok, detail

    pick_row, tried, reason = choose(ok_rows(), total, check, rows[0])
    pick = dict(settings[pick_row["name"]])
    log("stage P: compute pick %s (%s)" % (pick_row["name"], reason))

    loader_rows = [dict(pick_row, name="L-%s-w%d" % (pick_row["name"], pick["workers"]))]
    for w, pin in ((6, True), (8, True)):
        if w == 8 and min(r["data_share"] for r in loader_rows if r.get("status") == "ok") <= 0.10:
            break
        s = dict(pick, workers=w, pin_memory=pin)
        r = run("L-%s-w%d%s" % (pick_row["name"], w, "p" if pin else ""), s)
        loader_rows.append(r)
        settings[r["name"]] = s
    best_loader = min([r for r in loader_rows if r.get("status") == "ok"], key=lambda r: r["step_s"])
    pick["workers"], pick["pin_memory"] = best_loader["workers"], best_loader["pin_memory"]
    log("stage P: loader pick %d workers, pinned %s" % (pick["workers"], pick["pin_memory"]))

    # Informational, never picked: slots detached before the last SA iteration (the paper gate).
    det = dict(pick, sa_detach=True)
    keep = {}
    rd = run("I-sa-detach", det, keep=keep)
    if "losses" in keep:
        k = min(len(keep["losses"]), len(ref_rec["losses"]))
        rd["loss_vs_ref_first_steps"] = {"steps": k, "ref_mean": float(np.mean(ref_rec["losses"][:k])), "detach_mean": float(np.mean(keep["losses"][:k])), "note": "same batches as the fp32 reference only when the pick keeps 3 workers"}
        shutdown(keep["loader"])
    del keep

    # Per-rung step time and VRAM at the pick (informational; each rung logs its own too).
    rung_rows = []
    for rname, over in (rung_cfgs or {}).items():
        s = dict(pick, **over)
        r = measure("rung-" + rname, s, make_trainer, make_loader, device, n["warm"], n["rung_timed"], None, vram_est=est(s))
        rung_rows.append(r)
        log("stage P: rung %s at the pick: %s" % (rname, "%.3f s/step, peak reserved %.2f GB" % (r["step_s"], r["peak_reserved"] / GB) if r["status"] == "ok" else r["status"]))

    # Validation evaluation cost at the pick.
    tr = make_trainer(pick)
    t0 = time.time()
    v = TR.val_eval(tr, val_batches())
    val_s = time.time() - t0
    del tr

    prof = {}
    mem = None
    if cuda:
        prof["P1"] = profile(p1, make_trainer, make_loader, device, out_dir, "P1")
        prof["pick"] = profile(pick, make_trainer, make_loader, device, out_dir, "pick")
        mem = memory_snapshot(pick, make_trainer, make_loader, device, out_dir)
    block = {
        "rows": rows,
        "numeric_reference": {"setting": "P1", "steps": len(ref_rec["losses"]), "finite": ref_rec["finite"], "spread_slot": ref_rec["spread_slot"], "block_means": [float(np.mean(ref_rec["losses"][b : b + n["block"]])) for b in range(0, len(ref_rec["losses"]) - n["block"] + 1, n["block"])]},
        "numeric_checks": tried,
        "compute_pick": pick_row["name"],
        "pick": setting_fields(pick),
        "pick_reason": reason,
        "loader_rows": [r["name"] for r in loader_rows],
        "rung_rows": rung_rows,
        "val_eval_s": val_s,
        "val_eval_at_init": v,
        "profiles": prof,
        "memory_snapshot": mem,
        "card_total_bytes": None if not cuda else int(total),
    }
    dump(os.path.join(out_dir, "stage_p.json"), block)
    return block
