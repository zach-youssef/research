"""A reader for the harness's training shards, version 5 (game-transformer-harness
docs/recording-format.md, "Training shards", at 065b9fe).

Only what extraction needs: ``meta.json``, the per-sample arrays (``direction``, ``buttons``,
``ram``, ``episode_frame``), the sprite lists and, when present, the owner planes and frames.
Self-contained (numpy, zipfile and zstandard), so the checks run without the harness build.

Layout reminders from the spec:
- sample ``s`` shows frame ``episode_frame[s]``; its sprite list is list index
  ``episode_frame[s] - 1``, and its owner plane's codes index into that list;
- ``direction[s]`` / ``buttons[s]`` are the action held during the frame after observation
  ``s`` (0 neutral, 1-8 clockwise from up; bit 0 of ``buttons`` is the ``shot`` slot, bit 1
  the ``bomb`` slot);
- ``ram[s]`` holds the recording's ``game.toml`` RAM variables, named by ``ram_names``. RAM is
  an outcome signal here (lives, score, stage), as the plan allows; nothing else from it is
  read.
"""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any, Dict, Optional

import numpy as np
import zstandard

SPRITE_DTYPE = np.dtype([
    ("x", "<i2"), ("y", "<i2"), ("width", "<u2"), ("height", "<u2"), ("code", "<u4"),
    ("palette", "<u2"), ("cols", "u1"), ("rows", "u1"), ("priority", "u1"), ("flags", "u1"),
])
assert SPRITE_DTYPE.itemsize == 18
FLAG_VISIBLE = 4
SHOT_BIT = 1            # buttons bit 0: the "shot" slot (docs/actions.md)
BOMB_BIT = 2            # buttons bit 1: the "bomb" slot
SUPPORTED_VERSIONS = (5,)
REQUIRED_RAM = ("lives", "score", "stage")


class ShardError(ValueError):
    """A shard extraction can't use (wrong version, missing members or RAM variables)."""


def _decompress(data: bytes) -> bytes:
    # Frames may lack a content size in their header, so stream-decode. Not decompressobj():
    # in zstandard 0.25 an unflushed decompressobj keeps its whole output alive (~52 MB per
    # native frames chunk), which took R0's extraction past its RAM cap over a game's shards.
    with zstandard.ZstdDecompressor().stream_reader(data) as reader:
        return reader.read()


class Shard:
    """Read-only view of one shard. Chunks are decoded on demand, one cached per kind."""

    def __init__(self, path: str):
        self.path = str(path)
        self._zip = zipfile.ZipFile(self.path)
        self.meta: Dict[str, Any] = json.loads(self._zip.read("meta.json"))
        v = self.meta.get("shard_version")
        if v not in SUPPORTED_VERSIONS:
            raise ShardError("%s: shard_version %r, need one of %s"
                             % (self.path, v, SUPPORTED_VERSIONS))
        if self.meta.get("sprite_hw") is None:
            raise ShardError("%s: no sprite lists (export with --sprites yes)" % self.path)
        names = list(self.meta["ram_names"])
        missing = [n for n in REQUIRED_RAM if n not in names]
        if missing:
            raise ShardError("%s: RAM variables %s missing (the recording's game.toml predates "
                             "the RAM map)" % (self.path, missing))
        ram = self._npy("ram.npy")
        self.ram = {n: ram[:, names.index(n)].astype(np.int64) for n in REQUIRED_RAM}
        self.game_id: str = self.meta["game_id"]
        self.source_id: str = self.meta["source_id"]
        self.fps = float(self.meta["fps"])
        self.episode_frame = self._npy("episode_frame.npy").astype(np.int64)
        self.direction = self._npy("direction.npy").astype(np.int64)
        self.buttons = self._npy("buttons.npy").astype(np.int64)
        self.n_samples = int(self.meta["samples"])
        self.screen = tuple(int(v) for v in self.meta["sprite_screen"])   # (width, height)
        self.sprite_offsets = self._npy("sprite_offsets.npy").astype(np.int64)
        self.sprite_chunk_frames = int(self.meta["sprite_chunk_frames"])
        self.chunk_samples = int(self.meta["chunk_samples"])
        self.has_masks = self.meta.get("sprite_mask_codes") is not None
        self.mask_codes: Optional[Dict[str, Any]] = self.meta.get("sprite_mask_codes")
        w, h = self.screen
        self.native = (list(self.meta["obs_size"]) == [h, w] and self.meta.get("crop") is None
                       and int(self.meta.get("orientation", 0)) == 0
                       and int(self.meta.get("channels", 3)) == 3
                       and not self.meta.get("maxpool", False))
        self._cache: Dict[str, Any] = {}

    def close(self) -> None:
        self._zip.close()

    def __enter__(self) -> "Shard":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _npy(self, name: str) -> np.ndarray:
        return np.load(io.BytesIO(self._zip.read(name)), allow_pickle=False)

    def _chunk(self, kind: str, c: int, decode) -> Any:
        key = (kind, c)
        if self._cache.get(kind, (None,))[0] != key:
            self._cache[kind] = (key, decode())
        return self._cache[kind][1]

    def sprites(self, li: int) -> np.ndarray:
        """Records of list index ``li`` (frame ``li + 1``), in list order."""
        c = li // self.sprite_chunk_frames

        def decode():
            raw = _decompress(self._zip.read("sprites_%05d.zst" % c))
            if len(raw) % SPRITE_DTYPE.itemsize:
                raise ShardError("%s: sprite chunk %d is not whole records" % (self.path, c))
            return np.frombuffer(raw, dtype=SPRITE_DTYPE)

        recs = self._chunk("sprites", c, decode)
        base = self.sprite_offsets[c * self.sprite_chunk_frames]
        return recs[self.sprite_offsets[li] - base:self.sprite_offsets[li + 1] - base]

    def sample_sprites(self, s: int) -> np.ndarray:
        return self.sprites(int(self.episode_frame[s]) - 1)

    def sprite_mask(self, s: int) -> np.ndarray:
        """Sample ``s``'s owner plane, ``uint16[height, width]``."""
        if not self.has_masks:
            raise ShardError("%s: no sprite masks" % self.path)
        c = s // self.chunk_samples
        w, h = self.screen

        def decode():
            raw = _decompress(self._zip.read("spritemask_%05d.zst" % c))
            return np.frombuffer(raw, dtype="<u2").reshape(-1, h, w)

        return self._chunk("masks", c, decode)[s % self.chunk_samples]

    def frame(self, s: int) -> np.ndarray:
        """Sample ``s``'s RGB frame (a native export only, so pixels line up with sprites)."""
        if not self.native:
            raise ShardError("%s: not a native RGB export (obs_size = the board's screen, "
                             "crop none, orientation 0, no maxpool)" % self.path)
        c = s // self.chunk_samples
        w, h = self.screen

        def decode():
            raw = _decompress(self._zip.read("frames_%05d.zst" % c))
            return np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, 3)

        return self._chunk("frames", c, decode)[s % self.chunk_samples]


def visible_px(plane: np.ndarray, n_sprites: int, first_sprite: int = 1) -> np.ndarray:
    """Pixels of each of a list's ``n_sprites`` entries that reach the screen in ``plane``."""
    codes = plane.ravel().astype(np.int64) - first_sprite
    codes = codes[(codes >= 0) & (codes < n_sprites)]
    return np.bincount(codes, minlength=n_sprites)[:n_sprites]
