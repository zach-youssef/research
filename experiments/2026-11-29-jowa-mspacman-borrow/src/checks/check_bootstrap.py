"""check_bootstrap: on synthetic scores of known mean, the bootstrap's interval covers it, the
same seed gives the same interval, and the difference interval of two arms covers their known
difference (plan.md, "Correctness checks")."""

import numpy as np

import bootstrap
from config import CONFIDENCE, RESAMPLES


def main():
    rng = np.random.default_rng(12345)
    a = 1000.0 + 300.0 * (rng.permutation(32) / 31.0 - 0.5) * 2  # mean exactly 1000
    b = a - 250.0  # mean exactly 750
    assert abs(a.mean() - 1000.0) < 1e-9 and abs(b.mean() - 750.0) < 1e-9
    one = bootstrap.mean_ci(a, resamples=RESAMPLES, seed=0, confidence=CONFIDENCE)
    two = bootstrap.mean_ci(a, resamples=RESAMPLES, seed=0, confidence=CONFIDENCE)
    assert one == two, "the same seed gave different intervals: %s, %s" % (one, two)
    assert one[0] < 1000.0 < one[1], "the interval %s doesn't cover the mean 1000" % (one,)
    other = bootstrap.mean_ci(a, resamples=RESAMPLES, seed=1, confidence=CONFIDENCE)
    assert other != one, "different seeds gave the same interval"
    d = bootstrap.diff_cis({"a": a, "b": b}, {"d": ("a", "b")}, resamples=RESAMPLES, seed=1,
                           confidence=CONFIDENCE)["d"]
    assert abs(d[0] - 250.0) < 1e-9 and d[1] < 250.0 < d[2], "diff %s doesn't cover 250" % (d,)
    assert d[1] > 0, "a 250-point gap at SD ~175 should give an interval above 0: %s" % (d,)
    e = bootstrap.diff_cis({"a": a, "b": a.copy()}, {"d": ("a", "b")}, resamples=RESAMPLES,
                           seed=1, confidence=CONFIDENCE)["d"]
    assert e[1] < 0 < e[2], "identical arms must give an interval around 0: %s" % (e,)
    assert bootstrap.outcome(1, 2, "up", "down", "none") == "up"
    assert bootstrap.outcome(-2, -1, "up", "down", "none") == "down"
    assert bootstrap.outcome(-1, 1, "up", "down", "none") == "none"
    assert bootstrap.outcome(0, 1, "up", "down", "none") == "none"  # strict: 0 isn't above 0
    print("check_bootstrap: ok (mean CI %.1f..%.1f covers 1000; diff CI %.1f..%.1f covers 250)"
          % (one[0], one[1], d[1], d[2]))


if __name__ == "__main__":
    main()
