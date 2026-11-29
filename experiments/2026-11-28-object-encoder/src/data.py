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
    """The X3 gunbird role table, for the capture it was made on (same inputs and start state)."""
    d = json.load(open(path))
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


def split(src, n_train, n_eval):
    """Evenly spaced clip-end samples: n_train in minutes [0, 8), n_eval in [8.5, end)."""
    t = src.episode_frame / src.fps / 60.0
    tr = [s for s in range(src.n) if t[s] < TRAIN_END_MIN and contiguous(src, s)]
    ev = [s for s in range(src.n) if t[s] >= EVAL_START_MIN and contiguous(src, s)]

    def even(xs, k):
        xs = np.asarray(xs)
        if k >= len(xs):
            return xs
        return xs[np.round(np.linspace(0, len(xs) - 1, k)).astype(np.int64)]

    return even(tr, n_train), even(ev, n_eval)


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
    [B, T-1, 2], target ids [B])."""

    def __init__(self, sources, targets, shifts, batch, group, seed):
        self.sources = sources
        self.targets = targets  # list per source of (target id base, sample array)
        self.shifts = shifts
        self.batch = batch
        self.group = group
        self.seed = seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng([self.seed, wid])
        # Index: per source, the chunk of each target sample.
        by_chunk = []
        for si, (base, samples) in enumerate(self.targets):
            ch = samples // self.sources[si].chunk
            for c in np.unique(ch):
                ids = np.nonzero(ch == c)[0]
                by_chunk.append((si, base, samples, ids))
        while True:
            frames = []
            shifts = []
            tids = []
            while len(frames) < self.batch:
                si, base, samples, ids = by_chunk[int(rng.integers(len(by_chunk)))]
                pick = rng.choice(ids, size=min(self.group, len(ids), self.batch - len(frames)), replace=False)
                for j in pick:
                    s = int(samples[j])
                    frames.append(clip_of(self.sources[si], s))
                    shifts.append(clip_shifts(self.shifts[si], s))
                    tids.append(base + int(j))
            yield (
                torch.from_numpy(np.stack(frames)),
                torch.from_numpy(np.stack(shifts)),
                torch.from_numpy(np.asarray(tids, dtype=np.int64)),
            )
