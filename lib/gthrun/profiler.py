"""A torch.profiler pass over a few training steps: the Chrome trace, the top operators, the
data-wait share, and the GPU idle share computed from the trace's device intervals.

The idle share ("Feeding the GPU", docs/experiments.md): the union of the device's kernel,
memcpy and memset intervals, clipped to the active steps' span, over that span. X4b summed
`self_device_time` over `key_averages()`, where the `ProfilerStep*` annotation rows carry the
whole step's device time again, so the busy time was counted twice and the idle share came out
negative. Off CUDA there are no device intervals and the share is None.
"""

from __future__ import annotations

import json
import os
import time

from .device import sync
from .measure import watching
from . import loader as L

# The trace's device-activity categories (torch's Kineto export).
DEVICE_CATS = ("kernel", "gpu_memcpy", "gpu_memset")
STEP_PREFIX = "ProfilerStep#"


def union_us(intervals):
    """Total length of the union of [start, end) intervals."""
    total = 0.0
    cur_s = cur_e = None
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def gpu_idle_share(events):
    """(idle share, busy us, span us) of a Chrome trace's events (its "traceEvents"): the span
    runs from the first ProfilerStep# annotation's start to the last one's end (the active
    steps), and busy is the union of DEVICE_CATS intervals clipped to it. None for the share
    when the trace has no steps or no device activity (a CPU run)."""
    steps = [(float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0))) for e in events if e.get("ph") == "X" and str(e.get("name", "")).startswith(STEP_PREFIX)]
    dev = [(float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0))) for e in events if e.get("ph") == "X" and e.get("cat") in DEVICE_CATS]
    if not steps:
        return None, 0.0, 0.0
    t0, t1 = min(s for s, _ in steps), max(e for _, e in steps)
    span = t1 - t0
    if not dev or span <= 0:
        return None, 0.0, span
    busy = union_us([(max(s, t0), min(e, t1)) for s, e in dev if e > t0 and s < t1])
    return 1.0 - busy / span, busy, span


def profile(setting, make_trainer, make_loader, device, out_dir, tag, *, skip_first, wait, warmup, active, top=30, guard=None):
    """torch.profiler over schedule(skip_first, wait, warmup, active) (X4b: 10, 2, 3, 5) of one
    setting: writes profile_<tag>.json (the Chrome trace) and profile_<tag>_table.txt, and
    returns {"status", "trace", "top", "active_steps", "active_wall_s", "gpu_idle_share",
    "gpu_busy_s", "data_wait_share", "data_wait_s_per_step", "step_s"}. Every step ends with a
    device sync before prof.step(), so a step's time is its own. Failures raise (the caller's
    `measure.attempt` records them)."""
    from torch.profiler import ProfilerActivity, schedule
    from torch.profiler import profile as tprofile

    trainer = make_trainer(setting)
    loader, it = make_loader(setting)
    trace = os.path.join(out_dir, "profile_%s.json" % tag)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    first_active = skip_first + wait + warmup
    n = first_active + active
    waits, steps = [], []
    try:
        with watching(guard, it), tprofile(activities=acts, schedule=schedule(skip_first=skip_first, wait=wait, warmup=warmup, active=active), on_trace_ready=lambda p: p.export_chrome_trace(trace)) as prof:
            for i in range(n):
                if guard is not None:
                    guard.check()
                t0 = time.perf_counter()
                batch = next(it)
                t1 = time.perf_counter()
                trainer.train_step(batch)
                sync(device)
                t2 = time.perf_counter()
                if i >= first_active:
                    waits.append(t1 - t0)
                    steps.append(t2 - t0)
                prof.step()
    finally:
        if loader is not None:
            L.shutdown(loader)
    ka = prof.key_averages()

    def dev_total(e):
        return float(getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0)))

    rows = [e for e in sorted(ka, key=dev_total if device == "cuda" else (lambda e: float(e.cpu_time_total)), reverse=True) if not e.key.startswith(STEP_PREFIX)][:top]
    table = [{"name": e.key, "device_time_total_us": dev_total(e), "cpu_time_total_us": float(e.cpu_time_total), "count": int(e.count)} for e in rows]
    with open(os.path.join(out_dir, "profile_%s_table.txt" % tag), "w", encoding="utf-8", newline="\n") as f:
        f.write(ka.table(sort_by="device_time_total" if device == "cuda" else "cpu_time_total", row_limit=top))
    with open(trace, encoding="utf-8") as f:
        events = json.load(f).get("traceEvents", [])
    idle, busy_us, _ = gpu_idle_share(events)
    total = sum(steps)
    return {
        "status": "ok",
        "trace": os.path.basename(trace),
        "top": table,
        "active_steps": active,
        "active_wall_s": total,
        "gpu_idle_share": idle,
        "gpu_busy_s": busy_us / 1e6 if idle is not None else None,
        "data_wait_share": sum(waits) / total if total > 0 else None,
        "data_wait_s_per_step": sum(waits) / len(waits) if waits else None,
        "step_s": total / len(steps) if steps else None,
    }
