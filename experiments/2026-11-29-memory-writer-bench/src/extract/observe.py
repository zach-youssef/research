"""Pass 1 over a shard: each sample's visible sprites, as compact arrays, plus colour samples.

A sprite counts as on screen when its visible flag is set and, since R0 shards carry owner
planes, at least one of its pixels reaches the screen (``visible_px`` > 0): boards keep
transparent or covered boxes in their lists (docs/sprite-boards/psikyo.md, "Owner plane").

A sprite's key is its ``(code, palette)`` pair as ``code * 65536 + palette``: what the R0
vocabulary groups by. Keys, codes and palettes are ROM-derived; they live in ``runs/`` only.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .shard import BOMB_BIT, FLAG_VISIBLE, SHOT_BIT, Shard, ShardError, visible_px

COLOUR_EVERY = 15        # samples between colour samples (colour is stable; pixels are costly)
COLOUR_PX_MAX = 256      # pixels sampled per sprite per colour sample


def sprite_key(code: int, palette: int) -> int:
    return int(code) * 65536 + int(palette)


def key_parts(key: int):
    return int(key) // 65536, int(key) % 65536


@dataclass
class Obs:
    """One shard's samples. ``keys[off[s]:off[s+1]]`` and ``boxes[...]`` (x, y, w, h, native
    pixels) are sample ``s``'s on-screen sprites in list order."""
    source_id: str
    game_id: str
    fps: float
    screen: tuple                     # (width, height), native
    frame: np.ndarray                 # episode_frame per sample
    direction: np.ndarray
    shot: np.ndarray                  # bool, the shot slot held after the sample
    lives: np.ndarray
    score: np.ndarray
    stage: np.ndarray
    off: np.ndarray
    keys: np.ndarray
    boxes: np.ndarray
    colours: Dict[int, Counter] = field(default_factory=dict)   # key -> colour-name pixel counts
    bomb: Optional[np.ndarray] = None   # bool, the bomb slot held after the sample (None: unknown)

    @property
    def n(self) -> int:
        return len(self.frame)

    def sample(self, s: int):
        a, b = self.off[s], self.off[s + 1]
        return self.keys[a:b], self.boxes[a:b]


COLOUR_NAMES = ("black", "white", "grey", "red", "orange", "brown", "yellow", "green", "cyan",
                "blue", "purple", "pink")


def colour_index(rgb: np.ndarray) -> np.ndarray:
    """Indices into ``COLOUR_NAMES`` for ``uint8[n, 3]`` pixels: the genre model's colour
    vocabulary (``synth/genre.py``) plus black, by hue, saturation and value."""
    x = rgb.astype(np.float64) / 255.0
    mx, mn = x.max(axis=1), x.min(axis=1)
    v = mx
    d = mx - mn
    s = np.where(mx > 0, d / np.where(mx > 0, mx, 1), 0.0)
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    dd = np.where(d > 0, d, 1)
    h = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4))
    hd = h * 60.0
    hue = np.select([(hd < 15) | (hd >= 345), hd < 40, hd < 70, hd < 165, hd < 195, hd < 255,
                     hd < 290], [3, 4, 6, 7, 8, 9, 10], 11)
    hue = np.where((hue == 4) & (v < 0.6), 5, hue)
    return np.where(v < 0.15, 0, np.where(s < 0.2, np.where(v > 0.8, 1, 2), hue))


def colour_name(rgb: np.ndarray) -> List[str]:
    return [COLOUR_NAMES[i] for i in colour_index(rgb)]


def observe(shard: Shard) -> Obs:
    if not shard.has_masks:
        raise ShardError("%s: R0 extraction needs owner planes (--sprite-masks yes)" % shard.path)
    if not shard.native:
        raise ShardError("%s: R0 extraction needs a native export (colours are read under the "
                         "owner plane)" % shard.path)
    first = int(shard.mask_codes["first_sprite"])
    rng = np.random.default_rng(0)
    off = [0]
    keys: List[np.ndarray] = []
    boxes: List[np.ndarray] = []
    colours: Dict[int, Counter] = {}
    for s in range(shard.n_samples):
        recs = shard.sample_sprites(s)
        plane = shard.sprite_mask(s)
        px = visible_px(plane, len(recs), first)
        on = ((recs["flags"] & FLAG_VISIBLE) != 0) & (px > 0)
        idx = np.flatnonzero(on)
        k = recs["code"][idx].astype(np.int64) * 65536 + recs["palette"][idx].astype(np.int64)
        bx = np.stack([recs["x"][idx], recs["y"][idx], recs["width"][idx],
                       recs["height"][idx]], axis=1).astype(np.int32)
        keys.append(k)
        boxes.append(bx)
        off.append(off[-1] + len(idx))
        if s % COLOUR_EVERY == 0 and len(idx):
            frame = shard.frame(s)
            flat = plane.ravel().astype(np.int64) - first
            rgb = frame.reshape(-1, 3)
            pix = np.flatnonzero((flat >= 0) & (flat < len(recs)))
            pix = pix[np.argsort(flat[pix], kind="stable")]
            bounds = np.searchsorted(flat[pix], np.concatenate([idx, idx + 1]))
            for j, key in enumerate(k.tolist()):
                where = pix[bounds[j]:bounds[len(idx) + j]]
                if len(where) > COLOUR_PX_MAX:
                    where = rng.choice(where, COLOUR_PX_MAX, replace=False)
                cnt = np.bincount(colour_index(rgb[where]), minlength=len(COLOUR_NAMES))
                c = colours.setdefault(key, Counter())
                for ci in np.flatnonzero(cnt):
                    c[COLOUR_NAMES[ci]] += int(cnt[ci])
    return Obs(
        source_id=shard.source_id, game_id=shard.game_id, fps=shard.fps, screen=shard.screen,
        frame=shard.episode_frame.copy(), direction=shard.direction.copy(),
        shot=(shard.buttons & SHOT_BIT) != 0, bomb=(shard.buttons & BOMB_BIT) != 0,
        lives=shard.ram["lives"], score=shard.ram["score"], stage=shard.ram["stage"],
        off=np.array(off, dtype=np.int64),
        keys=np.concatenate(keys) if keys else np.zeros(0, np.int64),
        boxes=np.concatenate(boxes) if boxes else np.zeros((0, 4), np.int32),
        colours=colours)
