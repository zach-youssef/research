"""Memory safeguards, X4a's (its plan.md amendment 2026-11-29: its first full run took down the
16 GB Mac), with X4b's fixes (plan.md, "Engineering fixes"): the RAM cap is min(50% of physical
RAM, available at start - 2 GB); the guard stops the run after SAMPLE_FAILS consecutive sampling
failures instead of running unguarded; a clear refusal when free VRAM is under the margin.

Three layers, all driven by caps computed from the machine at start-up (`caps`):

1. `preflight`: the expected bytes of every large allocation, from the configured sizes, for host
   RAM and for the device; the run refuses to start (exit PREFLIGHT_EXIT) when either estimate
   exceeds its cap.
2. `MemoryGuard`: a background thread that polls the private memory of this process and its
   children (the DataLoader workers; `private_bytes`: the commit charge on Windows, USS
   elsewhere, so pages of memory-mapped files and shared libraries never count). Above the RAM
   cap it flags a stop; the main thread's next `check()` raises `MemoryCapExceeded`. In Stage P
   that ends the one setting (recorded as not fitting, "ram"; `recover` resumes the guard once
   the setting's workers are gone); elsewhere `main` writes a checkpoint and exits GUARD_EXIT
   with the guard's message. If the main thread doesn't get there within GRACE_S, or the
   private memory reaches the hard ceiling, the thread kills the workers and exits the process
   itself.
3. On CUDA, `torch.cuda.set_per_process_memory_fraction` caps the caching allocator at the VRAM
   cap (so an overrun is an out-of-memory error, never a spill into shared system memory), and
   each stage records `torch.cuda.max_memory_allocated`.

Per stage (`with guard.stage(name)`) the guard records the peak private memory, the peak
resident set (for comparison with X4a's numbers) and peak VRAM; results.json carries them in
`env.memory`.

Why private memory: the phase-1 run's 8-worker Stage P row tripped the guard at 17.14 GB of
resident set. The data-path profile (phase-1 rerun) measured each worker's resident set as
private memory (USS 1.72 of 1.86 GB, 1.3 GB of it the old 6-chunk frame caches), so that trip
was real; but a resident set does count the touched pages of a memory map (3,000 touched pages
of the feature cache added 12 MB), which a cap on the machine's RAM shouldn't. The commit
charge is the stricter of the two private measures (it also counts committed pages not yet
touched) and costs 0.01 ms to read on Windows, where USS costs 20 ms per 3 GB process.

Known gap (review L1): on Windows the DataLoader hands worker batches to the main process in
pagefile-backed shared file mappings. Those count against the system's commit limit but in no
process's commit charge, so the guard doesn't see them: about 2 batches per worker (the
preflight's "loader queue" term, about 0.15 GB per worker at batch 16, so 0.9-1.2 GB at 6-8
workers). The cap is 50% of physical RAM and the hard ceiling 1.25 x cap + 1.5 GB, so that much
uncounted memory still leaves the machine well short of exhausting its RAM; each loader row
logs the preflight's estimate (which includes the queue) beside the measured peak, so the gap
stays visible.
"""

import contextlib
import os
import sys
import threading
import time

import psutil

GB = 1e9
GUARD_EXIT = 3
PREFLIGHT_EXIT = 4
NONFINITE_EXIT = 5
RAM_FRACTION = 0.5
VRAM_FRACTION = 0.85
VRAM_FREE_MARGIN = 0.3 * GB  # left free below what the driver reports free at start-up
POLL_S = 0.25
GRACE_S = 30.0
AVAILABLE_MARGIN = 2 * GB  # the RAM cap stays this far below what is available at start
SAMPLE_FAILS = 3  # consecutive sampling failures that stop the run


class MemoryCapExceeded(RuntimeError):
    pass


if sys.platform == "win32":
    PRIVATE_MEASURE = "commit charge (memory_info().private)"
elif sys.platform == "darwin":
    PRIVATE_MEASURE = "physical footprint (proc_pid_rusage)"
else:
    PRIVATE_MEASURE = "anonymous resident (rss - shared)"

_libproc = None


def _footprint(pid):
    """macOS: the process's physical footprint (what Activity Monitor calls Memory), from
    proc_pid_rusage(RUSAGE_INFO_V2): dirty private and compressed pages, not clean pages of
    mapped files. psutil's USS does count those (a touched 256 MB map adds 256 MB)."""
    global _libproc
    import ctypes

    if _libproc is None:
        _libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    buf = (ctypes.c_uint64 * 64)()  # rusage_info_v2 is 16 bytes of uuid + 22 uint64s
    if _libproc.proc_pid_rusage(int(pid), 2, ctypes.byref(buf)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage(%d) failed" % pid)
    return int(buf[2 + 7])  # uuid (2 words), user, system, idle wakeups, interrupt wakeups, pageins, wired, resident, footprint


def private_bytes(p):
    """The private memory of one process the guard counts (PRIVATE_MEASURE): the commit charge
    on Windows, the physical footprint on macOS, the anonymous resident set on Linux. None of
    them counts pages of mapped files or shared libraries (check_memguard)."""
    if sys.platform == "win32":
        return p.memory_info().private
    if sys.platform == "darwin":
        return _footprint(p.pid)
    mi = p.memory_info()
    return mi.rss - mi.shared


def tree_memory(proc):
    """(private, resident) bytes summed over a process and its live children."""
    priv = rss = 0
    for p in [proc] + proc.children(recursive=True):
        try:
            priv += private_bytes(p)
            rss += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
        except OSError:
            # macOS proc_pid_rusage on a child that exited after children() listed it (review
            # L2): it holds no memory any more. The process itself failing is a real failure.
            if p.pid == proc.pid:
                raise
    return priv, rss


def caps(device, ram_cap_gb=None, vram_frac=None):
    """RAM cap: RAM_FRACTION of physical memory unless overridden (--ram-cap-gb). VRAM cap (CUDA
    only): vram_frac (default VRAM_FRACTION) of the device's memory, and no more than what is free
    at start-up minus a margin (another process may hold some). Returns a dict for the log and
    results.json."""
    vm = psutil.virtual_memory()
    total = vm.total
    ram = int(ram_cap_gb * GB) if ram_cap_gb is not None else int(min(RAM_FRACTION * total, vm.available - AVAILABLE_MARGIN))
    if ram <= 0:
        raise SystemExit("memory caps: only %.2f GB available at start, under the %.0f GB margin; refusing to start" % (vm.available / GB, AVAILABLE_MARGIN / GB))
    out = {
        "ram_total_bytes": int(total),
        "ram_available_at_start_bytes": int(vm.available),
        "ram_cap_bytes": ram,
        "ram_cap_source": "--ram-cap-gb" if ram_cap_gb is not None else "min(%.0f%% of physical RAM, available at start - %.0f GB)" % (100 * RAM_FRACTION, AVAILABLE_MARGIN / GB),
        "vram_total_bytes": None,
        "vram_cap_bytes": None,
        "vram_cap_source": None,
    }
    if device == "cuda":
        import torch

        free, vtotal = torch.cuda.mem_get_info()
        frac = VRAM_FRACTION if vram_frac is None else float(vram_frac)
        cap = min(int(frac * vtotal), int(free - VRAM_FREE_MARGIN))
        if cap <= 0:
            raise SystemExit("memory caps: %.2f GB of VRAM free at start, under the %.1f GB margin (another process holds the GPU); refusing to start" % (free / GB, VRAM_FREE_MARGIN / GB))
        out.update(
            vram_total_bytes=int(vtotal),
            vram_free_at_start_bytes=int(free),
            vram_cap_bytes=int(cap),
            vram_cap_source="min(%.0f%% of VRAM%s, free at start - %.1f GB)" % (100 * frac, " (--vram-frac)" if vram_frac is not None else "", VRAM_FREE_MARGIN / GB),
        )
    return out


def apply_vram_cap(c):
    import torch

    torch.cuda.set_per_process_memory_fraction(c["vram_cap_bytes"] / c["vram_total_bytes"])


def describe(c):
    s = "RAM cap %.2f GB (%s; physical %.1f GB)" % (c["ram_cap_bytes"] / GB, c["ram_cap_source"], c["ram_total_bytes"] / GB)
    if c["vram_cap_bytes"] is not None:
        s += ", VRAM cap %.2f GB (%s; device %.1f GB, free at start %.1f GB)" % (c["vram_cap_bytes"] / GB, c["vram_cap_source"], c["vram_total_bytes"] / GB, c["vram_free_at_start_bytes"] / GB)
    return s


# --- preflight ----------------------------------------------------------------------------------

# Rough fixed costs (interpreter, torch, numpy/scipy/sklearn, CUDA context host side), in the
# measure the guard caps (PRIVATE_MEASURE), deliberately generous. Windows commit charge counts
# every committed page of the loaded DLLs, so it is much larger there than macOS's footprint.
BASE_MAIN = 1.5 * GB
# The PC's main process: 5.22 GB of commit with 1.32 GB of shard caches (phase-1 rerun profile),
# so about 3.9 GB beside the caches; 1.5 + 2.5 GB.
BASE_CUDA_HOST = (2.5 if sys.platform == "win32" else 1.0) * GB
# A loader worker's own memory, its frame caches apart. The PC: 2.81 GB of commit with 1.32 GB of
# caches (phase-1 rerun profile), so 1.5 GB, rounded up to 1.6. The Mac (spawn, CPU torch): two
# smoke workers added about 0.2 GB each to the tree's footprint, so 0.4 GB.
BASE_WORKER = (1.6 if sys.platform == "win32" else 0.4) * GB


CALIB = 7.16 / 5.44


def preflight(cfg, *, n_sources, frame_hw, chunk, cache_limits, recognizer, recog_tokens, recog_dim, n_params, device, n_eval, n_probe_total, feat_row_bytes, disp_row_bytes):
    """Expected peak bytes of the large allocations, from the configured sizes.

    Returns (host_items, device_items): lists of (name, bytes). Stages run one after another,
    so per side the peak is the fixed costs plus the largest stage; `fits` compares those with
    the caps.
    """
    h, w = frame_hw
    frame_b = h * w * 3
    mask_b = h * w * 2
    fc, mc = cache_limits  # frame and mask chunks a Shard keeps decoded
    shard_cache = n_sources * chunk * (fc * frame_b + mc * mask_b)
    workers = cfg["workers"]
    B, T, K = cfg["batch"], 4, cfg["K"]
    gh, gw = 56, 80
    P = gh * gw
    C = 3 + cfg["pca_dim"]
    on_cpu = device == "cpu"

    host_fixed = [
        ("interpreter + libraries (main)", BASE_MAIN + (BASE_CUDA_HOST if device == "cuda" else 0)),
        ("shard chunk caches (main)", shard_cache),
    ]
    if workers:
        host_fixed += [
            ("interpreter + libraries (%d loader workers)" % workers, workers * BASE_WORKER),
            ("shard frame caches (%d loader workers)" % workers, workers * n_sources * chunk * fc * frame_b),
        ]
    feat_b = cfg["feat_batch"] * recog_tokens * recog_dim
    stages_host = {
        "pca_fit": [
            ("PCA-fit patches (float32, + float64 copy)", n_probe_total * cfg["probe_patches"] * recog_dim * (4 + 8)),
            ("recognizer batch output (float32 + float64 PCA copies)", feat_b * (4 + 8 + 8)),
        ],
        "feature_cache": [("recognizer batch output (float32 + float64 PCA copies)", feat_b * (4 + 8 + 8)), ("cache rows of one batch", cfg["feat_batch"] * feat_row_bytes)],
        "train": [
            ("loader queue (prefetch 2 per worker, shared + copy): clips, all T frames' feature rows, displacements", max(1, workers) * 2 * B * (T * frame_b + T * feat_row_bytes + (T - 1) * disp_row_bytes) * 2),
            ("one batch's feature rows, fp16 and float32 on the host", B * T * feat_row_bytes * 3),
        ],
        "eval": [("evaluation outputs (2 label grids per clip)", n_eval * P * 2 * 2), ("one native label map per frame in scoring", 4 * h * w * 4 * 4)],
    }

    # Device side (also host when the device is the CPU).
    params = n_params * 4
    train = [
        ("model params + grads + AdamW moments (float32)", params * 4),
        ("batch on device (rgb, diff, block-match temporaries)", B * T * 3 * h * w * 4 * 4),
        ("encoder activations", T * B * (64 * (h // 2) * (w // 2) + 4 * 128 * P) * 4 * 2),
        ("slot attention (3 iterations x logits, attn, weights)", T * 3 * 3 * B * K * P * 4),
        ("decoder: alpha logits, softmax and per-chunk outputs", T * (2 * B * K * P + (K // cfg["dec_chunk"]) * B * P * C) * 4),
        ("decoder: one chunk recomputed in backward (hidden x 4)", 4 * B * cfg["dec_chunk"] * P * cfg["dec_hidden"] * 4),
        ("feature targets (and, with feat_in, the T input frames)", B * T * P * cfg["pca_dim"] * 4 * 2),
    ]
    # X4a measured 7.16 GB against an estimate of 5.44 GB: autograd keeps more activations than the
    # terms above count. Recalibrated by that ratio on the activation terms (plan.md, "Preflight vs
    # actual VRAM").
    act = sum(b for n, b in train[2:])
    train.append(("autograd-saved activations not counted above (X4a calibration x%.2f)" % (CALIB - 1), int(act * (CALIB - 1))))
    heads = 6
    patch = 14
    tiny = [  # the smoke's recognizer (recog.TinyRecognizer): one 14 px stride-14 conv, no attention
        ("tiny recognizer weights (float32)", recog_dim * 3 * patch * patch * 4),
        ("tiny recognizer input (resized, normalised, float32)", cfg["feat_batch"] * recog_tokens * 3 * patch * patch * 4 * 2),
        ("tiny recognizer conv output (float32)", cfg["feat_batch"] * recog_tokens * recog_dim * 4 * 2),
    ]
    recog = tiny if recognizer == "tiny" else [
        ("recognizer weights (fp16)", 22_100_000 * 2),
        ("recognizer attention matrices (fp16, scores + softmax)", cfg["feat_batch"] * heads * (recog_tokens + 5) ** 2 * 2 * 2),
        ("recognizer token activations", cfg["feat_batch"] * (recog_tokens + 5) * recog_dim * 2 * 12),
        ("recognizer input (896x616, float32)", cfg["feat_batch"] * 3 * 616 * 896 * 4 * 2),
    ]
    stages_dev = {"pca_fit": recog, "feature_cache": recog, "train": train, "eval": train[:2] + [("eval forward, no grad", B * T * K * P * 4 * 3)]}
    if on_cpu:
        for k, v in stages_dev.items():
            stages_host[k] = stages_host[k] + v
        stages_dev = {}
    return host_fixed, stages_host, stages_dev


def peak(fixed, stages):
    if not stages:
        return sum(b for _, b in fixed), None
    tot = {k: sum(b for _, b in v) for k, v in stages.items()}
    worst = max(tot, key=tot.get)
    return sum(b for _, b in fixed) + tot[worst], worst


def preflight_report(c, host_fixed, stages_host, stages_dev):
    """Lines for the log and (ok, summary dict)."""
    hp, hw = peak(host_fixed, stages_host)
    dp, dw = peak([], stages_dev)
    lines = ["memory preflight (expected bytes from the configured sizes):"]
    for name, b in host_fixed:
        lines.append("  host fixed  %-58s %7.2f GB" % (name, b / GB))
    for st, items in stages_host.items():
        for name, b in items:
            lines.append("  host %-13s %-52s %7.2f GB" % (st, name, b / GB))
    for st, items in stages_dev.items():
        for name, b in items:
            lines.append("  dev  %-13s %-52s %7.2f GB" % (st, name, b / GB))
    ok = hp <= c["ram_cap_bytes"]
    lines.append("  host peak %.2f GB (worst stage %s) vs RAM cap %.2f GB: %s" % (hp / GB, hw, c["ram_cap_bytes"] / GB, "ok" if ok else "OVER"))
    if stages_dev:
        dok = c["vram_cap_bytes"] is None or dp <= c["vram_cap_bytes"]
        if c["vram_cap_bytes"] is not None:
            lines.append("  device peak %.2f GB (worst stage %s) vs VRAM cap %.2f GB: %s" % (dp / GB, dw, c["vram_cap_bytes"] / GB, "ok" if dok else "OVER"))
        ok = ok and dok
    return ok, lines, {"host_peak_bytes": int(hp), "host_worst_stage": hw, "device_peak_bytes": int(dp) if stages_dev else None, "device_worst_stage": dw}


# --- runtime guard ------------------------------------------------------------------------------


class MemoryGuard:
    def __init__(self, cap_bytes, log, device="cpu", mem_fn=None, poll_s=POLL_S, grace_s=GRACE_S, hard_bytes=None):
        """mem_fn() -> (private, resident) bytes; tree_memory of this process by default."""
        self.cap = int(cap_bytes)
        self.hard = int(hard_bytes) if hard_bytes is not None else int(1.25 * cap_bytes + 1.5 * GB)
        self.log = log
        self.device = device
        self.proc = psutil.Process(os.getpid())
        self.mem_fn = mem_fn or (lambda: tree_memory(self.proc))
        self.poll_s = poll_s
        self.grace_s = grace_s
        self.tripped = None  # message once tripped
        self.tripped_at = None
        self.stage_name = "start"
        self.stages = {}
        self.overall_peak = 0  # private bytes, what the cap applies to
        self.overall_peak_rss = 0
        self.window = None  # [peak private, peak resident] since window_start(), for Stage P rows
        self._lock = threading.Lock()
        self.checkpoint_fn = None  # set by the trainer: writes a checkpoint on a clean stop
        # Called once from the polling thread when the guard trips: Stage P sets it to kill the
        # current setting's loader workers, so a main thread blocked waiting on them gets an
        # error at once instead of waiting past the grace time.
        self.on_trip = None
        self._stop = threading.Event()
        self._thread = None

    # The polling thread.
    def start(self):
        self._sample()
        self._thread = threading.Thread(target=self._run, name="memory-guard", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _sample(self):
        priv, rss = self.mem_fn()
        with self._lock:
            self.overall_peak = max(self.overall_peak, priv)
            self.overall_peak_rss = max(self.overall_peak_rss, rss)
            if self.window is not None:
                self.window[0] = max(self.window[0], int(priv))
                self.window[1] = max(self.window[1], int(rss))
            st = self.stages.setdefault(self.stage_name, {"peak_private_bytes": 0, "peak_rss_bytes": 0, "peak_vram_bytes": None})
            st["peak_private_bytes"] = max(st["peak_private_bytes"], int(priv))
            st["peak_rss_bytes"] = max(st["peak_rss_bytes"], int(rss))
            if priv > self.cap and self.tripped is None:
                self.tripped = (
                    "memory guard: private memory %.2f GB (%s, this process and its workers; resident %.2f GB) exceeded the RAM cap %.2f GB in stage %s; stopping. "
                    "To fit, use fewer loader workers or smaller caches (data.py, shard_io.py), or raise the cap with --ram-cap-gb if the machine has the memory free"
                    % (priv / GB, PRIVATE_MEASURE, rss / GB, self.cap / GB, self.stage_name)
                )
                self.tripped_at = time.time()
                self.log(self.tripped)
                fire = self.on_trip
            else:
                fire = None
        if fire is not None:
            try:
                fire()
            except Exception as e:
                self.log("memory guard: the on-trip action failed: %r" % (e,))
        return priv

    def sample(self):
        """One measurement now, from the calling thread (the poller's next one may be up to
        poll_s away). Returns the private bytes."""
        return self._sample()

    def _run(self):
        fails = 0
        while not self._stop.wait(self.poll_s):
            try:
                priv = self._sample()
                fails = 0
            except Exception as e:  # never let the guard die silently
                fails += 1
                self.log("memory guard: sampling failed (%d in a row): %r" % (fails, e))
                with self._lock:
                    if fails >= SAMPLE_FAILS and self.tripped is None:
                        self.tripped = "memory guard: %d consecutive sampling failures in stage %s; stopping the run rather than running unguarded" % (fails, self.stage_name)
                        self.tripped_at = time.time()
                        self.log(self.tripped)
                    tripped, at = self.tripped, self.tripped_at
                if tripped is not None and time.time() - at > self.grace_s:
                    self.hard_exit("%s (no clean stop within %.0f s): killing the workers and exiting" % (tripped, self.grace_s))
                continue
            with self._lock:
                tripped, at = self.tripped, self.tripped_at
            if tripped is not None and (priv > self.hard or time.time() - at > self.grace_s):
                why = "hard ceiling %.2f GB reached" % (self.hard / GB) if priv > self.hard else "no clean stop within %.0f s" % self.grace_s
                self.hard_exit("%s (%s): killing the workers and exiting" % (tripped, why))

    def hard_exit(self, msg):
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()
        for p in self.proc.children(recursive=True):
            try:
                p.kill()
            except psutil.Error:
                pass
        os._exit(GUARD_EXIT)

    # Called by the main thread.
    def check(self):
        if self.tripped is not None:
            raise MemoryCapExceeded(self.tripped)

    def recover(self, what):
        """After a trip that the caller handled by ending what caused it (a Stage P setting whose
        workers are now shut down): measure again and, if back under the cap, clear the trip so
        the run goes on. Still over: raise MemoryCapExceeded (the excess isn't that setting's)."""
        priv = self._sample()
        with self._lock:
            if self.tripped is None:
                return priv
            if priv > self.cap:
                raise MemoryCapExceeded("%s; still %.2f GB after ending %s" % (self.tripped, priv / GB, what))
            self.log("memory guard: %.2f GB after ending %s, under the cap again; the run goes on" % (priv / GB, what))
            self.tripped = None
            self.tripped_at = None
        return priv

    def window_start(self):
        """Starts a peak window (one Stage P row): window_peak() then gives the peak private and
        resident bytes of the tree since this call."""
        with self._lock:
            self.window = [0, 0]
        self._sample()

    def window_peak(self):
        with self._lock:
            w, self.window = self.window, None
        return (None, None) if w is None else (w[0], w[1])

    @contextlib.contextmanager
    def test_cap(self, cap_bytes):
        """The cap set to cap_bytes inside the block (the smoke's guard-trip row)."""
        old = self.cap
        self.cap = int(cap_bytes)
        try:
            yield
        finally:
            self.cap = old

    @contextlib.contextmanager
    def stage(self, name):
        prev = self.stage_name
        self.stage_name = name
        cuda = self.device == "cuda"
        if cuda:
            import torch

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._sample()
        self.check()
        try:
            yield
        finally:
            if cuda:
                import torch

                torch.cuda.synchronize()
                st = self.stages.setdefault(name, {"peak_private_bytes": 0, "peak_rss_bytes": 0, "peak_vram_bytes": None})
                st["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())
            self._sample()
            st = self.stages[name]
            self.log(
                "memory: stage %s peak private %.2f GB, resident %.2f GB%s"
                % (name, st["peak_private_bytes"] / GB, st["peak_rss_bytes"] / GB, "" if st["peak_vram_bytes"] is None else ", peak VRAM %.2f GB" % (st["peak_vram_bytes"] / GB))
            )
            self.stage_name = prev

    def summary(self):
        return {
            "ram_cap_bytes": self.cap,
            "hard_ceiling_bytes": self.hard,
            "private_measure": PRIVATE_MEASURE,
            "peak_private_bytes": int(self.overall_peak),
            "peak_rss_bytes": int(self.overall_peak_rss),
            "stages": {k: dict(v) for k, v in self.stages.items()},
        }
