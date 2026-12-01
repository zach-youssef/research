"""Memory safeguards for a training run, from X4b (its memguard.py, research main 56aaa9f): the
RAM cap is min(50% of physical RAM, available at start - 2 GB); the guard stops the run after
SAMPLE_FAILS consecutive sampling failures instead of running unguarded; a clear refusal when
free VRAM is under the margin.

Three layers, all driven by caps computed from the machine at start-up (`caps`):

1. A preflight: the run lists the expected bytes of its large allocations (fixed costs, then
   per stage), and `preflight_report` compares the peak with the caps; the run refuses to start
   (exit PREFLIGHT_EXIT) when it is over. The loader workers' share comes from `loader_items`,
   which needs a per-worker charge: measured on this machine (`measure_worker_charge`) or, before
   that, `WORKER_PRIOR` named explicitly.
2. `MemoryGuard`: a background thread that polls the private memory of this process and its
   children (the DataLoader workers; `private_bytes`: the commit charge on Windows, the physical
   footprint on macOS, so pages of memory-mapped files and shared libraries never count). Above
   the RAM cap it flags a stop; the main thread's next `check()` raises `MemoryCapExceeded`. A
   caller that ended what caused it (one measured setting) calls `recover`; otherwise the run
   writes a checkpoint and exits GUARD_EXIT with the guard's message. If the main thread doesn't
   get there within GRACE_S, or the private memory reaches the hard ceiling, the thread kills the
   workers and exits the process itself.
3. On CUDA, `apply_vram_cap` caps the caching allocator at the VRAM cap (so an overrun is an
   out-of-memory error, never a spill into shared system memory), and each stage records
   `torch.cuda.max_memory_allocated`.

Per stage (`with guard.stage(name)`) the guard records the peak private memory, the peak
resident set and peak VRAM, for results.json's `env.memory`.

Why private memory: a resident set counts the touched pages of a memory map, which a cap on the
machine's RAM shouldn't. The commit charge is the stricter of the private measures on Windows (it
also counts committed pages not yet touched) and costs 0.01 ms to read, where USS costs 20 ms per
3 GB process. It is also much larger than the resident set there: about 3x ("Feeding the GPU",
docs/experiments.md), which is why the per-worker charge is measured, not assumed.

Known gap (X4b review L1): on Windows the DataLoader hands worker batches to the main process in
pagefile-backed shared file mappings. Those count against the system's commit limit but in no
process's commit charge, so the guard doesn't see them: about 2 batches per worker, the "loader
queue" item of `loader_items`. The hard ceiling (1.25 x cap + 1.5 GB) leaves room for it.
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
    PEAK_MEASURE = "peak commit charge (memory_info().peak_pagefile)"
elif sys.platform == "darwin":
    PRIVATE_MEASURE = "physical footprint (proc_pid_rusage)"
    PEAK_MEASURE = "lifetime peak physical footprint (proc_pid_rusage v4)"
else:
    PRIVATE_MEASURE = "anonymous resident (rss - shared)"
    PEAK_MEASURE = "peak resident set (VmHWM; counts mapped file pages too)"

_libproc = None


def _rusage(pid, flavor):
    global _libproc
    import ctypes

    if _libproc is None:
        _libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    buf = (ctypes.c_uint64 * 64)()  # rusage_info_v4 is 2 words of uuid + 37 uint64s
    if _libproc.proc_pid_rusage(int(pid), flavor, ctypes.byref(buf)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage(%d) failed" % pid)
    return buf


def _footprint(pid):
    """macOS: the process's physical footprint (what Activity Monitor calls Memory), from
    proc_pid_rusage(RUSAGE_INFO_V2): dirty private and compressed pages, not clean pages of
    mapped files. psutil's USS does count those (a touched 256 MB map adds 256 MB)."""
    # uuid (2 words), user, system, idle wakeups, interrupt wakeups, pageins, wired, resident, footprint
    return int(_rusage(pid, 2)[9])


def _lifetime_footprint(pid):
    """macOS: ri_lifetime_max_phys_footprint of rusage_info_v4 (word 30: v2's 20 words, v3's
    nine CPU times, logical writes), the largest footprint the process has had."""
    return int(_rusage(pid, 4)[30])


def peak_private_bytes(p):
    """The largest private memory the process has had since it started (PEAK_MEASURE): the
    peak commit charge on Windows, the lifetime peak physical footprint on macOS, the peak
    resident set on Linux. Unlike sampling `private_bytes`, it sees a peak between samples."""
    if sys.platform == "win32":
        return p.memory_info().peak_pagefile
    if sys.platform == "darwin":
        return _lifetime_footprint(p.pid)
    with open("/proc/%d/status" % p.pid, encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    raise OSError("no VmHWM for pid %d" % p.pid)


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

# A spawned loader worker's private memory (PRIVATE_MEASURE) beside its decoded-chunk caches,
# before it has been measured on this machine. Windows: each spawned worker commits about 2 GB
# (resident 0.7 GB: X4b's PC, 3 workers 19.4 GB of commit for 6.8 GB resident, 6 pinned workers
# 25.2 GB for 9.1 GB); X4b's prior of 1.6 GB left its preflight 25-40% low (18.1 GB estimated
# against 25.2 GB). macOS (spawn, CPU torch): two smoke workers added about 0.2 GB each to the
# tree's footprint, so 0.4 GB. Linux: not measured yet; the macOS figure is a floor, not a guess.
if sys.platform == "win32":
    WORKER_PRIOR = 2.0 * GB
else:
    WORKER_PRIOR = 0.4 * GB


def worker_charges(pids, peak=False):
    """{pid: private bytes} of the processes `pids` that are still alive: now, or with
    peak=True the largest since each started (`peak_private_bytes`)."""
    read = peak_private_bytes if peak else private_bytes
    out = {}
    for pid in pids:
        try:
            out[pid] = int(read(psutil.Process(pid)))
        except (psutil.Error, OSError):
            pass  # exited
    return out


def loader_worker_pids(it):
    """The worker process ids of a DataLoader iterator (through WatchedIter or Replay wrappers).
    Only these: the process's other children (multiprocessing's resource tracker, a
    subprocess) are not loader workers."""
    while hasattr(it, "inner"):
        it = it.inner
    return [w.pid for w in getattr(it, "_workers", []) if w.pid is not None]


def measure_worker_charge(make_loader, n_batches, shutdown):
    """The per-worker charge on this machine: start a loader (`make_loader()` -> (loader,
    iterator), with the run's own dataset and worker count), draw n_batches (enough for every
    worker's chunk caches to fill), and return {"per_worker_bytes": the largest worker's peak
    private memory, "workers": how many were measured, "peaks": {pid: bytes}, "measure":
    PEAK_MEASURE}. The peaks are each worker's lifetime peak, read after the draw and before
    `shutdown(loader)` ends the workers, so a peak between batches counts. Use the result in
    `loader_items` in place of WORKER_PRIOR; it includes the worker's caches, so pass
    cache_bytes=0 with it. Raises if no worker is left to read (they all exited)."""
    loader, it = make_loader()
    try:
        pids = loader_worker_pids(it)
        if not pids:
            raise ValueError("measure_worker_charge: the loader started no worker processes (workers=0?)")
        for _ in range(int(n_batches)):
            next(it)
        peaks = worker_charges(pids, peak=True)
    finally:
        shutdown(loader)
    if not peaks:
        raise RuntimeError("measure_worker_charge: all %d loader workers exited before their peaks were read" % len(pids))
    return {"per_worker_bytes": max(peaks.values()), "workers": len(peaks), "peaks": peaks, "measure": PEAK_MEASURE}


def loader_items(workers, per_worker_bytes, cache_bytes, queue_batch_bytes, source):
    """The host items of `workers` loader workers, for the fixed costs of a preflight.

    per_worker_bytes: one worker's private memory beside its caches, either WORKER_PRIOR or a
    measured charge (`measure_worker_charge`; then cache_bytes=0, it already holds them).
    cache_bytes: one worker's decoded-chunk caches at their sizes (`Shard.cache_bytes` summed
    over the sources it opens). queue_batch_bytes: one batch as the main process receives it;
    two are queued per worker (prefetch 2), counted twice (the shared mapping and its copy).
    source: what per_worker_bytes is ("prior", "measured ..."), for the report."""
    if not workers:
        return []
    return [
        ("loader workers (%d x %.2f GB, %s)" % (workers, per_worker_bytes / GB, source), int(workers * per_worker_bytes)),
        ("decoded-chunk caches (%d loader workers)" % workers, int(workers * cache_bytes)),
        ("loader queue (prefetch 2 per worker, shared + copy)", int(workers * 2 * queue_batch_bytes * 2)),
    ]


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
                    "To fit, use fewer loader workers or smaller chunk caches, or raise the cap with --ram-cap-gb if the machine has the memory free"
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
