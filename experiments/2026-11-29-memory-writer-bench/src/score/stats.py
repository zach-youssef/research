"""Aggregation over histories: repeat averaging, learning curves and the stratified bootstrap.

The plan's intervals: 95% percentile bootstrap, 10,000 resamples of histories stratified by
game, ``numpy.random.default_rng(20261129)`` made fresh per interval. Within one interval the
strata are resampled in sorted order of their names, each with one ``rng.integers`` call of
shape (resamples, stratum size), so an interval depends only on its inputs.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BOOTSTRAP_SEED = 20261129
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_LEVEL = 0.95


def stratified_bootstrap(values: Sequence[float], strata: Sequence[str],
                         resamples: int, seed: int, level: float) -> Tuple[float, float, float]:
    """(mean, low, high): the mean of ``values`` and its percentile interval when each stratum's
    values are resampled with replacement, keeping the stratum sizes."""
    v = np.asarray(values, dtype=float)
    s = list(strata)
    if v.ndim != 1 or len(s) != v.size or v.size == 0:
        raise ValueError("values and strata must be non-empty and the same length")
    if not np.all(np.isfinite(v)):
        raise ValueError("values must be finite")
    rng = np.random.default_rng(seed)
    total = np.zeros(resamples)
    for name in sorted(set(s)):
        x = v[[i for i, t in enumerate(s) if t == name]]
        idx = rng.integers(0, x.size, size=(resamples, x.size))
        total += x[idx].sum(axis=1)
    means = total / v.size
    alpha = (1.0 - level) / 2.0
    low, high = np.percentile(means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return float(v.mean()), float(low), float(high)


def interval(values: Sequence[float], strata: Sequence[str]) -> Dict[str, float]:
    """The plan's interval with its fixed settings: {"value", "lo", "hi"}."""
    m, lo, hi = stratified_bootstrap(values, strata, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED,
                                     BOOTSTRAP_LEVEL)
    return {"value": m, "lo": lo, "hi": hi}


def mean_over_repeats(curves: Sequence[Sequence[float]]) -> List[float]:
    """Average a history's per-repeat curves (f1 after attempts 0..K) element-wise."""
    a = np.asarray(curves, dtype=float)
    if a.ndim != 2 or a.shape[0] == 0:
        raise ValueError("expected a non-empty list of equal-length curves")
    return [float(x) for x in a.mean(axis=0)]


def learning_curve(histories: Mapping[str, Mapping[str, object]], first: int,
                   last: int) -> Dict[str, object]:
    """Learning curve and gain over histories.

    ``histories`` maps a history key to {"game": str, "curves": [[f1 at attempt 0..K] per
    sampling repeat]}. Repeats are averaged first; the gain is the mean over histories of
    (f1 after ``last`` minus f1 after ``first``), with the stratified interval.
    """
    keys = sorted(histories)
    games = [str(histories[k]["game"]) for k in keys]
    per = [mean_over_repeats(histories[k]["curves"]) for k in keys]  # type: ignore[arg-type]
    n_points = len(per[0])
    if any(len(c) != n_points for c in per) or not 0 <= first < last < n_points:
        raise ValueError("curves must share a length covering attempts first..last")
    curve = [float(np.mean([c[i] for c in per])) for i in range(n_points)]
    gain = interval([c[last] - c[first] for c in per], games)
    return {"curve": curve, "gain": gain, "n": len(keys)}


def paired_gain(a: Mapping[str, Sequence[float]], b: Mapping[str, Sequence[float]],
                games: Mapping[str, str]) -> Dict[str, float]:
    """Mean over histories of (a - b), each side's sampling repeats paired by index and the
    differences averaged per history, with the stratified interval (C6's and C8's gains)."""
    keys = sorted(a)
    if sorted(b) != keys:
        raise ValueError("a and b must cover the same histories")
    diffs = []
    for k in keys:
        if len(a[k]) != len(b[k]) or not a[k]:
            raise ValueError("history %s: repeats don't pair" % k)
        diffs.append(float(np.mean(np.asarray(a[k], float) - np.asarray(b[k], float))))
    return interval(diffs, [games[k] for k in keys])


def mean_defined(values: Sequence[Optional[float]]) -> Optional[float]:
    """Mean of the values that are defined (None when none is)."""
    d = [v for v in values if v is not None]
    return None if not d else float(np.mean(d))
