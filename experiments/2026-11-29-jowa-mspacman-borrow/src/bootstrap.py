"""The plan's percentile bootstraps over episodes (plan.md, "Success criteria").

- `mean_ci`: one arm's mean, resampling its episodes with replacement, a fresh
  ``numpy.random.default_rng(seed)`` per interval.
- `diff_cis`: every difference x - y, each arm resampled independently; one generator draws
  one index matrix per arm (in the order given), and every difference reuses those matrices,
  so all differences share the same resamples.
"""

import numpy as np


def _interval(stats, confidence):
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(stats, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(low), float(high)


def mean_ci(scores, *, resamples, seed, confidence):
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("mean_ci: scores must be a non-empty 1-d list")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(resamples, x.size))
    return _interval(x[idx].mean(axis=1), confidence)


def diff_cis(scores_by_arm, pairs, *, resamples, seed, confidence):
    """`scores_by_arm`: {arm: scores}, its order the draw order; `pairs`: {name: (x, y)}.
    Returns {name: (point, low, high)}."""
    rng = np.random.default_rng(seed)
    means = {}
    for arm, scores in scores_by_arm.items():
        x = np.asarray(scores, dtype=np.float64)
        if x.ndim != 1 or x.size == 0:
            raise ValueError("diff_cis: %s's scores must be a non-empty 1-d list" % arm)
        idx = rng.integers(0, x.size, size=(resamples, x.size))
        means[arm] = (float(x.mean()), x[idx].mean(axis=1))
    out = {}
    for name, (a, b) in pairs.items():
        low, high = _interval(means[a][1] - means[b][1], confidence)
        out[name] = (means[a][0] - means[b][0], low, high)
    return out


def outcome(low, high, above, below, neither):
    """A rule's outcome: `above` when the interval's lower bound is > 0, `below` when its
    upper bound is < 0, else `neither`."""
    if low > 0:
        return above
    if high < 0:
        return below
    return neither
