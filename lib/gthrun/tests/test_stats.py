"""The stratified bootstrap (X4b's check_bootstrap): the same seed gives the same interval,
resamples stay within strata, the fixed-effect slope removes a between-stratum offset."""

import numpy as np
import pytest

from gthrun import stats


def test_bootstrap():
    rng = np.random.default_rng(0)
    strata = np.repeat([0, 1, 2], [30, 40, 50])
    num = rng.integers(0, 10, 120).astype(float)
    den = num + rng.integers(0, 10, 120)
    kw = {"n": stats.BOOT_N, "seed": stats.BOOT_SEED}
    a = stats.pooled_ratio(num, den, strata, **kw)
    assert a == stats.pooled_ratio(num, den, strata, **kw)
    assert a != stats.pooled_ratio(num, den, strata, n=stats.BOOT_N, seed=1)
    assert a[1] <= a[0] <= a[2] and a[3] == int(den.sum())
    idx = stats.resample_index(strata, np.random.default_rng(1))
    assert (np.bincount(strata[idx], minlength=3) == [30, 40, 50]).all()
    x = np.r_[np.arange(30), np.arange(40)].astype(float)
    s = np.repeat([0, 1], [30, 40])
    y = 0.5 * x + np.where(s == 1, 100.0, 0.0)
    assert abs(stats.fe_slope(x, y, s) - 0.5) < 1e-12
    p, lo, hi = stats.slope_ci(x, y, s, **kw)[:3]
    assert abs(p - 0.5) < 1e-12 and lo <= p <= hi
    assert np.isnan(stats.ratio([1.0], [0.0]))


def test_resampling_settings_are_required():
    # A required n and seed (review 1, L1): the caller names X4b's settings or its own.
    with pytest.raises(TypeError):
        stats.pooled_ratio([1.0], [2.0], [0])
    with pytest.raises(TypeError):
        stats.slope_ci([1.0, 2.0], [1.0, 2.0], [0, 0])
    with pytest.raises(TypeError):
        stats.boot(len, [0])
