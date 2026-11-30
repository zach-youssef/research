"""test_variants: the letterbox, histogram matching and crops (plan.md, "Correctness checks").

The plan's "matched CDF within 1/256 of the reference at every level, for frames with at least
64 distinct levels" doesn't hold in general: CDF matching can't split a source level, so the gap
is bounded by the largest single source level's mass, which 64 distinct levels don't make
1/256. `cdf_bound` tests that true bound (0 <= R(k) - M(k) < max source mass) on any frame, and
`cdf_uniform` the plan's 1/256 on frames where every level has the same count (results.md,
deviations)."""

import numpy as np
from hypothesis import assume, given, settings, strategies as st
from hypothesis.extra.numpy import arrays

import variants as V

S = settings(derandomize=True, max_examples=60, deadline=None, database=None)


def cdf(h):
    return np.cumsum(h) / h.sum()


@st.composite
def crop_frames(draw):
    h = draw(st.integers(20, 260))
    w = draw(st.integers(20, 330))
    f = draw(arrays(np.uint8, (h, w), elements=st.integers(1, 255)))
    return f


@S
@given(crop_frames())
def letterbox_shape(f):
    h, w = f.shape
    out = V.letterbox(f, (0, 0, w, h))
    assert out.shape == (84, 84)
    sh, sw = V.letterbox_size(h, w)
    if w >= h:
        assert sw == 84 and abs(sh - 84 * h / w) <= 1
    else:
        assert sh == 84 and abs(sw - 84 * w / h) <= 1
    rows = np.where(out.max(axis=1) > 0)[0]
    cols = np.where(out.max(axis=0) > 0)[0]
    assert len(rows) == sh and len(cols) == sw  # content >= 1 everywhere inside, 0 outside
    assert rows[-1] - rows[0] + 1 == sh and cols[-1] - cols[0] + 1 == sw
    assert abs(rows[0] - (83 - rows[-1])) <= 1 and abs(cols[0] - (83 - cols[-1])) <= 1


@S
@given(arrays(np.float64, 256, elements=st.floats(0, 100)),
       arrays(np.float64, 256, elements=st.floats(0, 100)))
def monotone(sh, rh):
    assume(sh.sum() > 0 and rh.sum() > 0)
    lut = V.match_lut(sh, rh).astype(int)
    assert np.all(np.diff(lut) >= 0)


@S
@given(arrays(np.uint8, (32, 32), elements=st.integers(0, 255)))
def self_identity(f):
    assert np.array_equal(V.hist_match(f, V.histogram(f)), f)


@S
@given(arrays(np.uint8, (40, 40), elements=st.integers(0, 255)),
       arrays(np.float64, 256, elements=st.floats(0, 100)))
def cdf_bound(f, rh):
    assume(rh.sum() > 0)
    src = V.histogram(f)
    m = cdf(V.histogram(V.hist_match(f, rh)))
    r = cdf(rh)
    gap = r - m
    assert gap.min() >= -1e-9 and gap.max() < (src / src.sum()).max() + 1e-9


@S
@given(st.integers(0, 2**32 - 1), arrays(np.float64, 256, elements=st.floats(0, 100)))
def cdf_uniform(seed, rh):
    assume(rh.sum() > 0)
    v = np.random.default_rng(seed).permutation(np.repeat(np.arange(256, dtype=np.uint8), 16))
    f = v.reshape(64, 64)
    m = cdf(V.histogram(V.hist_match(f, rh)))
    assert np.abs(cdf(rh) - m).max() <= 1 / 256 + 1e-9


def crop_outside_raises():
    f = np.zeros((210, 160), np.uint8)
    for box in ((0, 0, 161, 10), (-1, 0, 10, 10), (0, 200, 10, 11), (5, 5, 0, 5)):
        try:
            V.crop(f, box)
        except ValueError:
            continue
        raise AssertionError("crop %s didn't raise" % (box,))


def crops_inside():
    import config as C
    for g, box in C.CROPS.items():
        V.crop(np.zeros(C.NATIVE[g], np.uint8), box)


def main():
    for f in (letterbox_shape, monotone, self_identity, cdf_bound, cdf_uniform,
              crop_outside_raises, crops_inside):
        f()
    print("test_variants: ok")


if __name__ == "__main__":
    main()
