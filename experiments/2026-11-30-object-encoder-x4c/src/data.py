"""Sources (masked shards, or synthetic for the smoke), the time split, clips and the loader.

A source is one recording: n samples at frameskip 2, each with its frame (uint8[H, W, 3]), owner
plane (uint16[H, W]) and sprite list. Clips are T = 4 consecutive samples ending at a target
sample. Model inputs are pixels only; the planes and lists are evaluation targets.
"""

import json
import os

import threading

import numpy as np
import torch

from motion import shifts_for

T = 4
TRAIN_END_MIN = 8.0
EVAL_START_MIN = 8.5
# Stage L's validation split: minutes 8.0-8.5 (the gap between X4a's training and evaluation
# windows); 7.5-8.0, removed from training, when the owner planes don't cover it.
VAL_WINDOW = (8.0, 8.5)
VAL_WINDOW_ALT = (7.5, 8.0)


class ShardSource:
    def __init__(self, path, roles=None):
        from shard_io import Shard

        self.path = path
        self.shard = Shard(path)
        self.name = self.shard.source_id
        self.game = self.shard.game_id
        self.kind = self.shard.capture_kind
        self.episode_frame = self.shard.episode_frame
        self.n = self.shard.n_samples
        self.fps = float(self.shard.meta["fps"])
        self.frameskip = int(self.shard.meta["frameskip"])
        self.mask_codes = self.shard.mask_codes
        self.chunk = self.shard.chunk_samples
        self.roles = roles  # {(code, palette): role} or None

    def __getstate__(self):
        d = dict(self.__dict__)
        d.pop("shard")
        return d

    def __setstate__(self, d):
        from shard_io import Shard

        self.__dict__.update(d)
        self.shard = Shard(self.path)

    def frame(self, s):
        return self.shard.frame_of_sample(s)

    def frames(self, idx):
        return np.stack([self.frame(int(s)) for s in idx])

    def mask(self, s):
        return self.shard.mask_of_sample(s)

    def sprites(self, s):
        return self.shard.sprites_of_sample(s)


def load_roles(path, source_name):
    """The X3 gunbird role table, for the capture it was made on (same inputs and start state).
    src/data/roles_gunbird.json is a byte copy of X3's file (via X4a's src/data/), not
    regenerated here."""
    d = json.load(open(path, encoding="utf-8"))
    return d["capture"], {(int(e["code"]), int(e["palette"])): e["role"] for e in d["entries"]}


def open_sources(shard_dir, roles_path):
    import glob

    cap, roles = load_roles(roles_path, None)
    out = []
    for p in sorted(glob.glob(os.path.join(shard_dir, "*.npz"))):
        src = ShardSource(p)
        if src.game == "gunbird" and src.kind == "random-play":
            # The X3 table is for gunbird random-play seed 0, whose replay this capture repeats.
            src.roles = roles
            src.roles_capture = cap
        out.append(src)
    return out


def contiguous(src, s):
    """True when samples s-T+1..s are consecutive (frameskip apart)."""
    if s < T - 1:
        return False
    ef = src.episode_frame
    return int(ef[s] - ef[s - T + 1]) == (T - 1) * src.frameskip


def minutes(src):
    return src.episode_frame / src.fps / 60.0


def even(xs, k):
    xs = np.asarray(xs, dtype=np.int64)
    if k >= len(xs):
        return xs
    return xs[np.round(np.linspace(0, len(xs) - 1, k)).astype(np.int64)]


def split(src, n_train, n_eval, train_end=TRAIN_END_MIN):
    """Evenly spaced clip-end samples: n_train in minutes [0, train_end), n_eval in [8.5, end)."""
    t = minutes(src)
    tr = [s for s in range(src.n) if t[s] < train_end and contiguous(src, s)]
    ev = [s for s in range(src.n) if t[s] >= EVAL_START_MIN and contiguous(src, s)]
    return even(tr, n_train), even(ev, n_eval)


def window_clips(src, lo, hi):
    t = minutes(src)
    return np.array([s for s in range(src.n) if lo <= t[s] < hi and contiguous(src, s)], dtype=np.int64)


def owner_coverage(src, lo, hi, n_probe=8):
    """True when the window has clips and the owner planes of evenly spaced samples in it exist
    and hold sprite pixels (code >= first_sprite)."""
    ends = window_clips(src, lo, hi)
    if len(ends) == 0 or src.mask_codes is None:
        return False
    first = int(src.mask_codes.get("first_sprite", 1)) if isinstance(src.mask_codes, dict) else 1
    tmap = [v for v in (src.mask_codes.get("layers", {}) or {}).values()] if isinstance(src.mask_codes, dict) else []
    hit = 0
    for s in even(ends, n_probe):
        try:
            m = np.asarray(src.mask(int(s)))
        except Exception:
            return False
        sprite = (m >= first) & ~np.isin(m, tmap)
        hit += bool(sprite.any())
    return hit > 0


def val_split(sources, n_clips, n_g1):
    """The validation clip ends per source (n_clips for the loss and collapse metrics, n_g1
    for the G1 check), the window used and whether it's the fallback (then cut from training)."""
    win = VAL_WINDOW
    if not all(owner_coverage(s, *VAL_WINDOW) for s in sources):
        win = VAL_WINDOW_ALT
    ends = [window_clips(s, *win) for s in sources]
    return [even(e, n_clips) for e in ends], [even(e, n_g1) for e in ends], win, win == VAL_WINDOW_ALT


def row_index(sources, clip_ends):
    """Every frame of every clip, once: per source an int array sample -> cache row (-1: not
    cached), and the (source, sample) of each row in row order. clip_ends: lists (one per
    clip set) of per-source arrays."""
    maps = []
    order = []
    for si, src in enumerate(sources):
        need = np.zeros(src.n, bool)
        for sets in clip_ends:
            for s in sets[si]:
                need[int(s) - T + 1 : int(s) + 1] = True
        m = np.full(src.n, -1, np.int64)
        idx = np.nonzero(need)[0]
        m[idx] = np.arange(len(order), len(order) + len(idx))
        order.extend((si, int(s)) for s in idx)
        maps.append(m)
    return maps, order


def clip_rows(rowmap, s):
    r = rowmap[s - T + 1 : s + 1]
    if (r < 0).any():
        raise KeyError("clip ending at sample %d has uncached frames" % s)
    return r


def source_shifts(src, cache_path=None):
    """Phase-correlation shift for every consecutive sample pair: int[n, 2] (row 0 is zero)."""
    if cache_path and os.path.exists(cache_path):
        return np.load(cache_path)
    out = np.zeros((src.n, 2), dtype=np.int64)
    prev = None
    for s in range(src.n):
        f = src.frame(s)
        if prev is not None:
            out[s] = shifts_for([prev, f])[0]
        prev = f
    if cache_path:
        np.save(cache_path, out)
    return out


def clip_of(src, s):
    return src.frames(range(s - T + 1, s + 1))


def clip_shifts(shifts, s):
    """Shifts of the T-1 pairs inside the clip ending at s."""
    return shifts[s - T + 2 : s + 1]


class ClipStream(torch.utils.data.IterableDataset):
    """Endless batches of training clips. Clips are drawn in groups from one frame chunk so a
    worker decodes few chunks per batch. Yields (frames uint8 [B, T, H, W, 3], shifts
    [B, T-1, 2], feature-cache rows [B, T]), plus, when `feat_path` and `disp_path` are given,
    the cached features of those rows (fp16 [B, T', gh, gw, F]; T' = T with
    `feat_frames="all"`, else 1, the last frame) and the cached displacement targets of the
    clip's T-1 frame pairs (int8 [B, T-1, 2, H/4, W/4]; row r holds the pair ending at r's
    frame), read in the worker so the main thread never waits on a cache file.

    Resume: worker w's generator is seeded with (seed, w, start), start being the number of
    batches the run had consumed at its checkpoint, so a resumed run draws a fresh,
    deterministic sequence instead of repeating the batches it has seen."""

    def __init__(self, sources, clip_ends, shifts, rowmaps, batch, group, seed, start=0, feat_path=None, feat_frames="last", disp_path=None):
        if (feat_path is None) != (disp_path is None):
            raise ValueError("ClipStream reads both caches or neither")
        self.disp_path = disp_path
        if feat_frames not in ("last", "all"):
            raise ValueError("feat_frames must be 'last' or 'all', not %r" % (feat_frames,))
        self.feat_path = feat_path
        self.feat_frames = feat_frames
        self.sources = sources
        self.clip_ends = clip_ends  # per source, an array of clip-end samples
        self.shifts = shifts
        self.rowmaps = rowmaps
        self.batch = batch
        self.group = group
        self.seed = seed
        self.start = start

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng([self.seed, wid, self.start])
        cache = None
        if self.feat_path is not None:
            from featcache import FeatureCache

            cache = FeatureCache(self.feat_path)  # one file handle per worker process
            dcache = FeatureCache(self.disp_path)
        by_chunk = []
        for si, samples in enumerate(self.clip_ends):
            samples = np.asarray(samples)
            ch = samples // self.sources[si].chunk
            for c in np.unique(ch):
                by_chunk.append((si, samples[ch == c]))
        while True:
            frames, shifts, rows = [], [], []
            while len(frames) < self.batch:
                si, samples = by_chunk[int(rng.integers(len(by_chunk)))]
                pick = rng.choice(samples, size=min(self.group, len(samples), self.batch - len(frames)), replace=False)
                for s in pick:
                    s = int(s)
                    frames.append(clip_of(self.sources[si], s))
                    shifts.append(clip_shifts(self.shifts[si], s))
                    rows.append(clip_rows(self.rowmaps[si], s))
            rows = np.stack(rows)
            out = (torch.from_numpy(np.stack(frames)), torch.from_numpy(np.stack(shifts)), torch.from_numpy(rows))
            if cache is not None:
                sel = rows if self.feat_frames == "all" else rows[:, -1:]
                f = cache.rows(sel.reshape(-1))
                d = dcache.rows(rows[:, 1:].reshape(-1))
                out = out + (torch.from_numpy(f.reshape(sel.shape + f.shape[1:])), torch.from_numpy(d.reshape(rows[:, 1:].shape + d.shape[1:])))
            yield out


# A loader that delivers no batch for this long is killed and raises LoaderTimeout instead of
# hanging the run; a batch takes well under a second (phase-1 profile).
LOADER_TIMEOUT_S = 300.0


class LoaderTimeout(RuntimeError):
    pass


def kill_workers(it):
    """Kills a DataLoader iterator's worker processes (a WatchedIter's or the iterator itself).
    The main thread's wait then ends within torch's worker-status interval (5 s), on Windows
    too, because the DataLoader runs with timeout=0 (see WatchedIter)."""
    it = getattr(it, "inner", it)
    for w in list(getattr(it, "_workers", [])):
        try:
            w.kill()
        except Exception:
            pass


class WatchedIter:
    """A DataLoader iterator with our own timeout. torch's `timeout` makes the main thread do
    one queue.get(timeout) and check for dead workers only after it, and Windows has no SIGCHLD
    handler, so killed workers (the memory guard's on-trip action) went unnoticed for the whole
    timeout (review H1). With timeout=0 torch polls the workers' liveness every 5 s instead; this
    wrapper supplies the timeout: a timer kills the workers when one `next` waits longer than
    timeout_s, and the resulting worker-exit error is raised as LoaderTimeout."""

    def __init__(self, inner, timeout_s):
        self.inner = inner
        self.timeout_s = timeout_s
        self.timed_out = False

    def __iter__(self):
        return self

    def _fire(self):
        self.timed_out = True
        kill_workers(self.inner)

    def __next__(self):
        t = threading.Timer(self.timeout_s, self._fire)
        t.daemon = True
        t.start()
        try:
            return next(self.inner)
        except Exception as e:
            if self.timed_out:
                raise LoaderTimeout("DataLoader timed out: no batch within %.0f s; its workers were killed (%s)" % (self.timeout_s, (str(e).splitlines() or [""])[0])) from e
            raise
        finally:
            t.cancel()


def make_loader(ds, workers, pin, timeout_s=LOADER_TIMEOUT_S):
    """(DataLoader, its iterator) over an IterableDataset of whole batches: `workers` worker
    processes (0: in the main process) with 2 batches prefetched each, pinned host memory if
    `pin`. With workers the iterator is a WatchedIter (LoaderTimeout after timeout_s)."""
    dl = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=workers, persistent_workers=workers > 0, prefetch_factor=2 if workers else None, pin_memory=bool(pin), timeout=0)
    it = iter(dl)
    return dl, (WatchedIter(it, timeout_s) if workers else it)


def fixed_batches(sources, clip_ends, shifts, rowmaps, batch):
    """The clips of a fixed set (validation or evaluation), in source then sample order, as
    (frames, shifts, rows) batches; items gives (source, sample) per clip."""
    items = [(si, int(s)) for si, ends in enumerate(clip_ends) for s in ends]

    def gen():
        for b0 in range(0, len(items), batch):
            it = items[b0 : b0 + batch]
            yield (
                torch.from_numpy(np.stack([clip_of(sources[si], s) for si, s in it])),
                torch.from_numpy(np.stack([clip_shifts(shifts[si], s) for si, s in it])),
                torch.from_numpy(np.stack([clip_rows(rowmaps[si], s) for si, s in it])),
            )

    return items, gen
