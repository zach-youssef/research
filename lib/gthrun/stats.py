"""Frame-level aggregation and the stratified bootstrap (X4b's stats.py; its plan.md, Method,
"Uncertainty"). The resample count and seed are required arguments everywhere; X4b's are
BOOT_N and BOOT_SEED, which a run that matches it passes by name.

Per-frame tables hold, for each evaluation frame, its recording (stratum) and per-bin sums
(numerators and denominators). A pooled ratio is sum(num) / sum(den) over frames; its interval
is the percentile interval of the ratio over resamples that draw frames with replacement within
each recording (2,000 resamples, numpy.random.default_rng(20261128) made fresh per interval).
"""

import numpy as np

BOOT_SEED = 20261128
BOOT_N = 2000
LEVEL = 0.95


def resample_index(strata, rng):
    idx = []
    for s in np.unique(strata):
        ids = np.nonzero(strata == s)[0]
        idx.append(ids[rng.integers(0, len(ids), len(ids))])
    return np.concatenate(idx)


def boot(stat, strata, *, n, seed):
    """Percentile interval of stat(index array) over n stratified resamples of frames, drawn
    from numpy.random.default_rng(seed) made fresh for this interval."""
    rng = np.random.default_rng(seed)
    vals = np.array([stat(resample_index(strata, rng)) for _ in range(n)], dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    a = (1 - LEVEL) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def ratio(num, den):
    d = float(np.sum(den))
    return float(np.sum(num)) / d if d > 0 else float("nan")


def pooled_ratio(num, den, strata, *, n, seed):
    """Point value, interval and n (the denominator) of a pooled ratio over frames; n and seed
    are the bootstrap's (`boot`)."""
    num = np.asarray(num, np.float64)
    den = np.asarray(den, np.float64)
    point = ratio(num, den)
    lo, hi = boot(lambda i: ratio(num[i], den[i]), strata, n=n, seed=seed)
    return point, lo, hi, int(np.sum(den))


def fe_slope(x, y, strata):
    """OLS slope of y on x with a fixed effect per stratum (both demeaned within stratum)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    xd = x.copy()
    yd = y.copy()
    for s in np.unique(strata):
        m = strata == s
        xd[m] -= x[m].mean()
        yd[m] -= y[m].mean()
    v = float(np.sum(xd * xd))
    return float(np.sum(xd * yd)) / v if v > 0 else float("nan")


def slope_ci(x, y, strata, *, n, seed):
    """Point value, interval and sample count of the fixed-effect slope; n and seed are the
    bootstrap's (`boot`)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    strata = np.asarray(strata)
    point = fe_slope(x, y, strata)
    lo, hi = boot(lambda i: fe_slope(x[i], y[i], strata[i]), strata, n=n, seed=seed)
    return point, lo, hi, len(x)
