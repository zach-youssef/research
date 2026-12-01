"""check_motion (Hypothesis, derandomized): phase correlation recovers an integer shift of a
random texture exactly; after compensation, block matching gives a pasted moving sprite's
displacement at the cells it covers, and 0 on the static background."""

import numpy as np
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import motion

SET = settings(derandomize=True, max_examples=25, deadline=None, suppress_health_check=list(HealthCheck))
H, W = 96, 128


def texture(seed):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 256, (H // 2 + 40, W // 2 + 40, 3)).astype(np.uint8)
    return t.repeat(2, 0).repeat(2, 1)


@SET
@given(st.integers(0, 10_000), st.integers(-motion.MAX_SHIFT, motion.MAX_SHIFT), st.integers(-motion.MAX_SHIFT, motion.MAX_SHIFT))
def check_phase_shift(seed, dy, dx):
    t = texture(seed)
    prev = t[40:40 + H, 40:40 + W]
    cur = t[40 - dy:40 - dy + H, 40 - dx:40 - dx + W]  # cur(p) = prev(p - s)
    assert motion.phase_shift(prev, cur) == (dy, dx)


@SET
@given(st.integers(0, 10_000), st.integers(-4, 4), st.integers(-4, 4), st.integers(-8, 8), st.integers(-8, 8))
def check_block_match(seed, my, mx, sy, sx):
    t = texture(seed)
    prev = t[40:40 + H, 40:40 + W].copy()
    cur = t[40 - sy:40 - sy + H, 40 - sx:40 - sx + W].copy()
    rng = np.random.default_rng(seed + 1)
    spr = rng.integers(0, 256, (16, 16, 3)).astype(np.uint8)
    y0, x0 = 40, 56
    prev[y0:y0 + 16, x0:x0 + 16] = spr
    cur[y0 + sy + my:y0 + sy + my + 16, x0 + sx + mx:x0 + sx + mx + 16] = spr
    s = motion.phase_shift(prev, cur)
    assert s == (sy, sx), s
    fg, disp = motion.m0_fg_disp(prev[None], cur[None], np.array([s]))
    d = disp[0]
    # Cells well inside the moved sprite.
    cy0 = (y0 + sy + my) // 4 + 1
    cx0 = (x0 + sx + mx) // 4 + 1
    inner = d[:, cy0:cy0 + 2, cx0:cx0 + 2].reshape(2, -1)
    assert (inner[0] == my).all() and (inner[1] == mx).all(), (inner, my, mx)
    # Background cells far from the sprite and the borders: no residual motion.
    bg = d[:, 2:6, 2:8].reshape(2, -1)
    assert (bg == 0).all(), bg


def check_segments():
    """Two sprites moving differently on a static background give two M0 segments."""
    t = texture(3)
    prev = t[40:40 + H, 40:40 + W].copy()
    cur = prev.copy()
    a = np.full((12, 12, 3), 250, np.uint8)
    b = np.full((12, 12, 3), 5, np.uint8)
    prev[20:32, 20:32] = a
    cur[23:35, 20:32] = a
    prev[60:72, 80:92] = b
    cur[60:72, 76:88] = b
    fg, disp = motion.m0_fg_disp(prev[None], cur[None], np.zeros((1, 2), np.int64))
    lab = motion.m0_segments(fg[0], disp[0])
    la = set(np.unique(lab[23:35, 20:32])) - {-1}
    lb = set(np.unique(lab[60:72, 76:88])) - {-1}
    assert la and lb and not (la & lb), (la, lb)


def run():
    check_phase_shift()
    check_block_match()
    check_segments()
    return "ok"
