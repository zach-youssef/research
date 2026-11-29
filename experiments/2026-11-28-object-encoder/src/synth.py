"""Synthetic recordings for the smoke (plan.md, "Smoke mode"): random sprites 2-24 px moving on
a scrolling textured background, with an owner plane and a sprite list in the shard's formats.
Nothing ROM-derived.
"""

import numpy as np

from shard_io import FLAG_VISIBLE, SPRITE_DTYPE

TILEMAP0 = 0xFF00


class SynthSource:
    def __init__(self, name, game, kind, n, seed, h=224, w=320, n_sprites=30, fps=59.29, frameskip=2, roles=None):
        self.name = name
        self.game = game
        self.kind = kind
        self.n = n
        self.fps = fps
        self.frameskip = frameskip
        self.chunk = 16
        self.mask_codes = {"backdrop": 0, "first_sprite": 1, "layers": {"tilemap0": TILEMAP0}}
        # Time stretched so a short source spans the train and eval windows of the split.
        # Consecutive samples are frameskip apart inside runs of 8, so clips exist.
        step = int(round(10.0 * 60 * fps / n))
        ef = np.zeros(n, np.int64)
        for s in range(n):
            ef[s] = 1 + (s // 8) * step * 8 + (s % 8) * frameskip
        self.episode_frame = ef
        rng = np.random.default_rng(seed)
        self.h, self.w = h, w
        self.tex = rng.integers(0, 120, (h + 64, w + 64, 3)).astype(np.uint8)
        self.tex = ((self.tex[::2, ::2].repeat(2, 0).repeat(2, 1))[: h + 64, : w + 64]).copy()
        self.scroll = np.stack([np.arange(n) % 32, np.zeros(n, np.int64)], 1)  # (dy, dx) per sample
        self.size = rng.integers(2, 25, (n_sprites, 2))
        self.pos0 = rng.uniform(0, 1, (n_sprites, 2)) * [h - 24, w - 24]
        self.vel = rng.uniform(-3, 3, (n_sprites, 2))
        self.vel[: n_sprites // 5] = 0  # static on screen (HUD-like)
        self.color = rng.integers(140, 256, (n_sprites, 3)).astype(np.uint8)
        self.code = rng.integers(0, 1000, n_sprites).astype(np.uint32)
        self.palette = rng.integers(0, 64, n_sprites).astype(np.uint16)
        self.roles = roles

    def _pos(self, s):
        p = self.pos0 + self.vel * s
        span = np.array([self.h - 24, self.w - 24], float)
        p = np.abs(np.mod(p, 2 * span) - span)
        p = span - p
        return np.round(p).astype(np.int64)

    def sprites(self, s):
        p = self._pos(s)
        out = np.zeros(len(p), dtype=SPRITE_DTYPE)
        out["y"] = p[:, 0]
        out["x"] = p[:, 1]
        out["height"] = self.size[:, 0]
        out["width"] = self.size[:, 1]
        out["code"] = self.code
        out["palette"] = self.palette
        out["flags"] = FLAG_VISIBLE
        return out

    def _render(self, s):
        dy = int(self.scroll[s, 0])
        f = self.tex[32 + 16 - dy % 32 : 32 + 16 - dy % 32 + self.h, 32 : 32 + self.w].copy()
        owner = np.full((self.h, self.w), TILEMAP0, np.uint16)
        p = self._pos(s)
        for i in range(len(p)):  # later entries drawn on top
            y, x = p[i]
            hh, ww = self.size[i]
            f[y : y + hh, x : x + ww] = self.color[i]
            owner[y : y + hh, x : x + ww] = 1 + i
        return f, owner

    def frame(self, s):
        return self._render(s)[0]

    def frames(self, idx):
        return np.stack([self.frame(int(s)) for s in idx])

    def mask(self, s):
        return self._render(s)[1]


def synth_sources():
    a = SynthSource("synth-a", "gunbird", "random-play", 96, seed=1)
    roles = {}
    for i, (c, p) in enumerate(zip(a.code, a.palette)):
        roles[(int(c), int(p))] = ("hud" if i < 6 else "enemy_bullet" if i % 3 == 0 else "enemy")
    a.roles = roles
    b = SynthSource("synth-b", "s1945", "attract", 96, seed=2, n_sprites=50)
    return [a, b]
