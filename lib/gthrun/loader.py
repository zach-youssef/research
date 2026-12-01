"""The data loader of a run: a DataLoader over whole batches with a watchdog of its own, and a
batch stream indexed by batch number so a resumed run replays the stream it would have seen.

The watchdog (`WatchedIter`, X4b review H1): torch's own `timeout` makes the main thread do one
queue.get(timeout) and check for dead workers only after it, and Windows has no SIGCHLD handler,
so workers killed by the memory guard went unnoticed for the whole timeout. With timeout=0 torch
polls the workers' liveness every 5 s instead; `WatchedIter` supplies the timeout: a timer kills
the workers when one `next` waits longer than timeout_s, and the resulting worker-exit error is
raised as `LoaderTimeout`.

Replay (docs/experiments.md, "Reproducibility": verdict-bearing runs resume by replay with
deterministic kernels): batch k of a run is a function of (seed, k) only, `make_batch(k,
np.random.default_rng([seed, k]))`. Worker w of W yields k = start + w, start + w + W, ...; the
DataLoader returns its workers' batches round-robin in worker order (in_order=True), so the main
process sees k = start, start + 1, ... with any number of workers, and `Replay` checks that it
does. A run that checkpoints the number of batches it consumed and restarts the stream there
draws exactly the batches the uninterrupted run would have: X4b's ClipStream seeded each worker
with (seed, worker, start) instead, so a resume drew a different, if deterministic, stream.
"""

from __future__ import annotations

import threading

import numpy as np
import torch

# X4b's: a batch takes well under a second; a loader that delivers none for this long is stuck.
LOADER_TIMEOUT_S = 300.0


class LoaderTimeout(RuntimeError):
    pass


class StreamOrderError(RuntimeError):
    pass


def _innermost(it):
    while hasattr(it, "inner"):
        it = it.inner
    return it


def kill_workers(it):
    """Kills a DataLoader iterator's worker processes (through any WatchedIter or Replay
    wrappers). The main thread's wait then ends within torch's worker-status interval (5 s), on
    Windows too, because the DataLoader runs with timeout=0."""
    it = _innermost(it)
    for w in list(getattr(it, "_workers", [])):
        try:
            w.kill()
        except Exception:
            pass


class WatchedIter:
    """A DataLoader iterator with our own timeout (module docstring). Each call arms a timer;
    a lock makes the timer and the call's return exclusive, so a timer that fires once the call
    has returned does nothing, and `timed_out` is set only when it did kill the workers (every
    later call then raises LoaderTimeout, since they are gone)."""

    def __init__(self, inner, timeout_s):
        self.inner = inner
        self.timeout_s = timeout_s
        self.timed_out = False
        self._lock = threading.Lock()

    def __iter__(self):
        return self

    def _fire(self, call):
        with self._lock:
            if call["done"]:
                return
            self.timed_out = True
        kill_workers(self.inner)

    def _timeout(self, e):
        return LoaderTimeout("DataLoader timed out: no batch within %.0f s; its workers were killed (%s)" % (self.timeout_s, (str(e).splitlines() or [""])[0]))

    def __next__(self):
        if self.timed_out:
            raise self._timeout(RuntimeError("an earlier call timed out"))
        call = {"done": False}
        t = threading.Timer(self.timeout_s, self._fire, (call,))
        t.daemon = True
        t.start()
        try:
            b = next(self.inner)
        except Exception as e:
            with self._lock:
                call["done"] = True
            if self.timed_out:
                raise self._timeout(e) from e
            raise
        finally:
            t.cancel()
        with self._lock:
            call["done"] = True  # a timer firing from here on does nothing
        # If the timer won the lock as the batch arrived, the batch is real and is returned;
        # the workers are gone, so the next call raises LoaderTimeout.
        return b


def make_loader(ds, *, workers, pin, timeout_s, seed, prefetch=2):
    """(DataLoader, its iterator) over an IterableDataset of whole batches: `workers` worker
    processes (0: in the main process), `prefetch` batches prefetched each, pinned host memory if
    `pin`. With workers the iterator is a WatchedIter (LoaderTimeout after timeout_s, usually
    LOADER_TIMEOUT_S). Workers are spawned on every platform (no fork of a process holding CUDA
    or open shards), and persistent.

    seed: the loader's own generator. Starting a DataLoader iterator draws a base seed (the
    workers' torch seeds) from its generator, which by default is torch's global RNG: a resumed
    run that restored its RNG state and then started a loader would shift the stream its
    dropout and sampling draw from, and stop replaying."""
    kw = {}
    if workers:
        kw = {"multiprocessing_context": "spawn", "persistent_workers": True, "prefetch_factor": prefetch}
    gen = torch.Generator().manual_seed(int(seed))
    dl = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=bool(pin), timeout=0, in_order=True, generator=gen, **kw)
    it = iter(dl)
    return dl, (WatchedIter(it, timeout_s) if workers else it)


def shutdown(loader):
    """Ends a loader's workers now (not at garbage collection)."""
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        it._shutdown_workers()


class IndexedStream(torch.utils.data.IterableDataset):
    """Batches k = start, start + 1, ... (up to `stop`, exclusive; None: endless), each yielded as
    (k, make_batch(k, np.random.default_rng([seed, k]))), split over the loader's workers by k
    (module docstring). make_batch must be picklable (a module-level function or an object of a
    module-level class) for spawned workers, and must draw from the rng it is given only."""

    def __init__(self, make_batch, *, seed, start, stop=None):
        if start < 0 or (stop is not None and stop < start):
            raise ValueError("IndexedStream: start %r, stop %r" % (start, stop))
        self.make_batch = make_batch
        self.seed = int(seed)
        self.start = int(start)
        self.stop = stop

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, n = (info.id, info.num_workers) if info is not None else (0, 1)
        k = self.start + wid
        while self.stop is None or k < self.stop:
            yield k, self.make_batch(k, np.random.default_rng([self.seed, k]))
            k += n


class Replay:
    """The iterator of an IndexedStream loader: yields the batches without their index, checks
    they come in order from `start` (StreamOrderError otherwise), and counts them: `consumed` is
    the `start` of the stream a resume restarts."""

    def __init__(self, inner, start):
        self.inner = inner
        self.consumed = int(start)

    def __iter__(self):
        return self

    def __next__(self):
        k, batch = next(self.inner)
        if k != self.consumed:
            raise StreamOrderError("batch %d arrived where %d was due: the stream is out of order" % (k, self.consumed))
        self.consumed += 1
        return batch


def replay_loader(make_batch, *, seed, start, workers, pin, timeout_s, stop=None):
    """(DataLoader, Replay) of IndexedStream(make_batch, seed, start, stop); the loader's
    generator is seeded with `seed` too (make_loader)."""
    dl, it = make_loader(IndexedStream(make_batch, seed=seed, start=start, stop=stop), workers=workers, pin=pin, timeout_s=timeout_s, seed=seed)
    return dl, Replay(it, start)
