"""Sources (masked shards, or synthetic for the smoke), the time split, clips and the loader.

A source is one recording: n samples at frameskip 2, each with its frame (uint8[H, W, 3]), owner
plane (uint16[H, W]) and sprite list. Clips are T = 4 consecutive samples ending at a target
sample. Model inputs are pixels only; the planes and lists are evaluation targets.
"""

import json
import os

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
    [B, T-1, 2], feature-cache rows [B, T]).

    Resume: worker w's generator is seeded with (seed, w, start), start being the number of
    batches the run had consumed at its checkpoint, so a resumed run draws a fresh,
    deterministic sequence instead of repeating the batches it has seen."""

    def __init__(self, sources, clip_ends, shifts, rowmaps, batch, group, seed, start=0):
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
            yield (
                torch.from_numpy(np.stack(frames)),
                torch.from_numpy(np.stack(shifts)),
                torch.from_numpy(np.stack(rows)),
            )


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
