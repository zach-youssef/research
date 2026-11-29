"""Reader for the harness's training shards (docs/recording-format.md at harness c9b779a).

Copied from experiments/2026-11-27-sprite-grouping/src/shard_io.py (research main 4aae1ef) and
extended with the owner planes of shard version 5 ("Sprite masks"): spritemask_*.zst chunks of
uint16[n, H, W], chunked as the frames; code 0 backdrop, 1 + i entry i of the sample's list
(list index episode_frame - 1), layer codes from meta sprite_mask_codes.

A shard is an npz (zip of stored members): frames_*.zst chunks of raw uint8[n, H, W, 3] RGB,
per-sample .npy arrays, sprite_offsets.npy (uint64[frames + 1]) and sprites_*.zst chunks of
18-byte packed records. List index i holds frame i + 1's sprites; sample s shows frame
episode_frame[s], so its list index is episode_frame[s] - 1.
"""

import hashlib
import io
import json
import zipfile
from functools import lru_cache

import numpy as np
import zstandard

SPRITE_DTYPE = np.dtype(
    [
        ("x", "<i2"),
        ("y", "<i2"),
        ("width", "<u2"),
        ("height", "<u2"),
        ("code", "<u4"),
        ("palette", "<u2"),
        ("cols", "u1"),
        ("rows", "u1"),
        ("priority", "u1"),
        ("flags", "u1"),
    ]
)
assert SPRITE_DTYPE.itemsize == 18

FLAG_FLIPX = 1
FLAG_FLIPY = 2
FLAG_VISIBLE = 4
FLAG_ZOOM = 8


def sha256_file(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _decompress(data):
    # Frames may lack a content size in the header; stream-decode to be safe.
    return zstandard.ZstdDecompressor().decompressobj().decompress(data)


# Decoded chunks a Shard keeps (per process); memguard.preflight counts them.
SPRITE_CACHE_CHUNKS = 4
FRAME_CACHE_CHUNKS = 6
MASK_CACHE_CHUNKS = 3


class Shard:
    """Read-only view of one shard. Sprite chunks and frame chunks are decoded lazily and cached."""

    def __init__(self, path):
        self.path = str(path)
        self._zip = zipfile.ZipFile(self.path)
        self.meta = json.loads(self._zip.read("meta.json"))
        self.source_id = self.meta["source_id"]
        self.game_id = self.meta["game_id"]
        self.player = (self.meta.get("recording") or {}).get("player", "")
        self.episode_frame = self._npy("episode_frame.npy").astype(np.int64)
        self.sprite_offsets = self._npy("sprite_offsets.npy").astype(np.int64)
        self.chunk_samples = int(self.meta["chunk_samples"])
        self.sprite_chunk_frames = int(self.meta["sprite_chunk_frames"])
        self.n_lists = len(self.sprite_offsets) - 1
        self.screen = tuple(self.meta["sprite_screen"])  # (width, height)
        # list index -> sample index (frames present as samples)
        self.sample_of_list = {int(f) - 1: s for s, f in enumerate(self.episode_frame)}
        self._sprite_cache = {}
        self._frame_cache = {}
        self._mask_cache = {}
        self.n_samples = len(self.episode_frame)
        self.mask_codes = self.meta.get("sprite_mask_codes")

    @property
    def capture_kind(self):
        return "attract" if self.player.startswith("attract") else "random-play"

    def _npy(self, name):
        return np.load(io.BytesIO(self._zip.read(name)), allow_pickle=False)

    def member_names(self):
        return self._zip.namelist()

    def sprite_chunk(self, c):
        if c not in self._sprite_cache:
            raw = _decompress(self._zip.read("sprites_%05d.zst" % c))
            if len(raw) % SPRITE_DTYPE.itemsize:
                raise ValueError("sprite chunk %d: %d bytes is not a multiple of 18" % (c, len(raw)))
            self._sprite_cache[c] = np.frombuffer(raw, dtype=SPRITE_DTYPE)
            if len(self._sprite_cache) > SPRITE_CACHE_CHUNKS:
                self._sprite_cache.pop(next(iter(self._sprite_cache)))
        return self._sprite_cache[c]

    def sprites(self, li):
        """Records of list index li (frame li + 1), in list order."""
        c = li // self.sprite_chunk_frames
        base = self.sprite_offsets[c * self.sprite_chunk_frames]
        a = self.sprite_offsets[li] - base
        b = self.sprite_offsets[li + 1] - base
        return self.sprite_chunk(c)[a:b]

    def frame_chunk(self, c):
        if c not in self._frame_cache:
            raw = _decompress(self._zip.read("frames_%05d.zst" % c))
            h, w = self.meta["obs_size"]
            arr = np.frombuffer(raw, dtype=np.uint8)
            self._frame_cache[c] = arr.reshape(-1, h, w, 3)
            if len(self._frame_cache) > FRAME_CACHE_CHUNKS:
                self._frame_cache.pop(next(iter(self._frame_cache)))
        return self._frame_cache[c]

    def mask_chunk(self, c):
        if self.mask_codes is None:
            raise ValueError("shard %s has no sprite masks" % self.path)
        if c not in self._mask_cache:
            raw = _decompress(self._zip.read("spritemask_%05d.zst" % c))
            h, w = self.meta["obs_size"]
            self._mask_cache[c] = np.frombuffer(raw, dtype="<u2").reshape(-1, h, w)
            if len(self._mask_cache) > MASK_CACHE_CHUNKS:
                self._mask_cache.pop(next(iter(self._mask_cache)))
        return self._mask_cache[c]

    def mask_of_sample(self, s):
        """Owner plane of sample s: uint16[H, W]."""
        return self.mask_chunk(s // self.chunk_samples)[s % self.chunk_samples]

    def sprites_of_sample(self, s):
        """The list the sample's frame shows (list index episode_frame - 1)."""
        return self.sprites(int(self.episode_frame[s]) - 1)

    def frame_of_sample(self, s):
        return self.frame_chunk(s // self.chunk_samples)[s % self.chunk_samples]

    def frame_of_list(self, li):
        """RGB pixels of frame li + 1 (list index li), or None when that frame isn't a sample."""
        s = self.sample_of_list.get(li)
        return None if s is None else self.frame_of_sample(s)


def visible_count(shard, li):
    sp = shard.sprites(li)
    return int(np.count_nonzero(sp["flags"] & FLAG_VISIBLE)), len(sp)


def open_shards(shard_dir):
    import glob
    import os

    paths = sorted(glob.glob(os.path.join(str(shard_dir), "*.npz")))
    return [Shard(p) for p in paths]
