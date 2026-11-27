"""Hypothesis check of the frame-to-frame velocity matcher (plan, "Correctness checks")."""
import numpy as np
from hypothesis import given, settings, strategies as st

from features import match_velocity
from shards import SPRITE_DTYPE

SET = settings(derandomize=True, database=None, max_examples=200, deadline=None)


@SET
@given(st.integers(1, 25), st.data())
def test_recovers_known_displacements(n, data):
    rng = np.random.default_rng(data.draw(st.integers(0, 2**31 - 1)))
    # Well-separated sprites on a grid (spacing 40 px > 2 * gate) with sizes from a small set,
    # each displaced by up to 6 px per axis; list order shuffled independently per frame.
    cells = rng.choice(64, size=n, replace=False)
    x0 = (cells % 8) * 40.0 + 20
    y0 = (cells // 8) * 40.0 + 20
    sizes = rng.choice([8, 16, 32], size=(n, 2))
    dx = rng.integers(-6, 7, size=n).astype(float)
    dy = rng.integers(-6, 7, size=n).astype(float)

    def rec(xs, ys):
        r = np.zeros(n, SPRITE_DTYPE)
        r["x"], r["y"] = xs, ys
        r["width"], r["height"] = sizes[:, 0], sizes[:, 1]
        return r

    prev = rec(x0, y0)
    cur = rec(x0 + dx, y0 + dy)
    pp = rng.permutation(n)
    cp = rng.permutation(n)
    vx, vy, matched = match_velocity(cur[cp], prev[pp])
    assert matched.all()
    assert np.array_equal(vx, dx[cp]) and np.array_equal(vy, dy[cp])


@SET
@given(st.integers(1, 10), st.data())
def test_far_or_resized_sprites_are_unmatched(n, data):
    rng = np.random.default_rng(data.draw(st.integers(0, 2**31 - 1)))
    prev = np.zeros(n, SPRITE_DTYPE)
    prev["x"] = np.arange(n) * 100
    prev["width"] = prev["height"] = 16
    cur = prev.copy()
    far = rng.random(n) < 0.5
    cur["x"][far] += 50  # beyond the 16 px gate and nearer no other sprite than 16 px
    resized = ~far
    cur["width"][resized] = 32  # same place, other size: no match
    _, _, matched = match_velocity(cur, prev)
    assert not matched.any()
