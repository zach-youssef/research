"""Shared helpers for the correctness checks: import path and Hypothesis settings."""

import os
import sys

SRC = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# Hypothesis caches unicode tables in ./.hypothesis by default, which would dirty the tree;
# keep them with the run's other git-ignored files.
_EXP = os.path.dirname(SRC)
os.environ.setdefault("HYPOTHESIS_STORAGE_DIRECTORY", os.path.join(
    os.path.dirname(os.path.dirname(_EXP)), "runs", os.path.basename(_EXP), ".hypothesis"))

from hypothesis import HealthCheck, settings  # noqa: E402

# derandomize: a rerun checks the same examples (docs/experiments.md, "Correctness checks").
PROPS = settings(max_examples=int(os.environ.get("WB_CHECK_EXAMPLES", "300")), derandomize=True,
                 deadline=None, database=None,
                 suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])


def close(a, b, what, tol=1e-12):
    if a is None or b is None:
        if a is not b:
            raise AssertionError("%s: %r != %r" % (what, a, b))
        return
    if abs(a - b) > tol:
        raise AssertionError("%s: %r != %r" % (what, a, b))
