"""X4c's bootstrap numbers on gthrun.stats (plan.md, Success criteria): paired stratified
95% intervals, strata the recordings, 2,000 resamples, numpy.random.default_rng(20261130) made
fresh per interval. The functions are gthrun.stats' with those numbers bound; stage 1's local
copies computed the same thing (check_bootstrap)."""

from gthrun import stats as _G
from gthrun.stats import LEVEL, fe_slope, ratio, resample_index  # noqa: F401

BOOT_SEED = 20261130  # X4c (plan.md, Success criteria); X4b used 20261128
BOOT_N = 2000


def boot(stat, strata, n=BOOT_N, seed=BOOT_SEED):
    return _G.boot(stat, strata, n=n, seed=seed)


def pooled_ratio(num, den, strata):
    return _G.pooled_ratio(num, den, strata, n=BOOT_N, seed=BOOT_SEED)


def slope_ci(x, y, strata):
    return _G.slope_ci(x, y, strata, n=BOOT_N, seed=BOOT_SEED)
