"""check_bootstrap: the stratified bootstrap gives the same interval for the same seed, resamples
within strata only, and the fixed-effect slope removes a between-stratum offset."""

import numpy as np

import stats


def run():
    rng = np.random.default_rng(0)
    strata = np.repeat([0, 1, 2], [30, 40, 50])
    num = rng.integers(0, 10, 120).astype(float)
    den = num + rng.integers(0, 10, 120)
    a = stats.pooled_ratio(num, den, strata)
    b = stats.pooled_ratio(num, den, strata)
    assert a == b, (a, b)
    idx = stats.resample_index(strata, np.random.default_rng(1))
    assert (np.bincount(strata[idx], minlength=3) == [30, 40, 50]).all()
    x = np.r_[np.arange(30), np.arange(40)].astype(float)
    s = np.repeat([0, 1], [30, 40])
    y = 0.5 * x + np.where(s == 1, 100.0, 0.0)
    assert abs(stats.fe_slope(x, y, s) - 0.5) < 1e-12
    return "ok"
