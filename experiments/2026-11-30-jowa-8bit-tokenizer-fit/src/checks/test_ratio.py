"""test_ratio: the reconstruction ratio's properties (plan.md, "Correctness checks")."""

import numpy as np
from hypothesis import given, settings, strategies as st
from hypothesis.extra.numpy import arrays

import tokfit

FRAMES = arrays(np.float64, (3, 84, 84), elements=st.floats(0, 0.5, width=32))
S = settings(derandomize=True, max_examples=60, deadline=None, database=None)


@S
@given(FRAMES)
def self_is_zero(x):
    r, _ = tokfit.frame_ratios(x, x)
    assert np.all((r == 0) | np.isnan(r))


@S
@given(FRAMES)
def mean_is_one(x):
    rec = np.broadcast_to(x.mean(axis=(1, 2), keepdims=True), x.shape)
    r, v = tokfit.frame_ratios(x, rec)
    ok = v > 1e-12
    assert np.allclose(r[ok], 1.0, rtol=1e-6)


@S
@given(FRAMES, arrays(np.float64, (3, 84, 84), elements=st.floats(0, 0.5, width=32)),
       st.floats(0, 0.5))
def shift_invariant(x, rec, c):
    r1, v = tokfit.frame_ratios(x, rec)
    r2, _ = tokfit.frame_ratios(x + c, rec + c)
    ok = v > 1e-9
    assert np.allclose(r1[ok], r2[ok], rtol=1e-6, atol=1e-9)


def flat_left_out():
    x = np.zeros((4, 84, 84))
    x[1:] = np.random.default_rng(0).random((3, 84, 84))
    r, _ = tokfit.frame_ratios(x, np.zeros_like(x))
    s = tokfit.summarise(r)
    assert np.isnan(r[0]) and s["flat_frames"] == 1 and s["frames"] == 3
    assert abs(s["ratio"] - float(np.nanmean(r))) < 1e-12


def standin_load_thresholds():
    tok = tokfit.StandIn()
    noise = tokfit.to_unit(np.random.default_rng(1).integers(0, 256, (8, 84, 84), dtype=np.uint8))
    r, _ = tokfit.frame_ratios(noise, tok.reconstruct(noise))
    assert np.nanmean(r) > 0.5
    r, _ = tokfit.frame_ratios(noise, tokfit.StandIn(broken=True).reconstruct(noise))
    assert np.allclose(r, 1.0, rtol=1e-5)


def main():
    for f in (self_is_zero, mean_is_one, shift_invariant, flat_left_out, standin_load_thresholds):
        f()
    print("test_ratio: ok")


if __name__ == "__main__":
    main()
