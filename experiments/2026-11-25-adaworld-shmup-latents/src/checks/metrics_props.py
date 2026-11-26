"""Property-based tests (Hypothesis, derandomized) of the metric code."""
from __future__ import annotations

import numpy as np
import torch
from hypothesis import given, settings, strategies as st
from sklearn.metrics import f1_score

from analysis import _boot_f1, _point_f1
from metrics import confusion, f1_from_confusion, knn_predict, percentile_ci, proto_metrics
from probe import macro_f1

KIND = "property-based, Hypothesis"
WHAT = ("macro-F1 equals scikit-learn's; kNN predictions invariant to reference order; proto_match_acc 1 for "
        "identical orthogonal prototypes and 0 for a cyclic permutation; bootstrap interval contains the estimate")
N_EX = 200
SET = settings(derandomize=True, max_examples=N_EX, deadline=None, database=None)

labels = st.lists(st.tuples(st.integers(0, 5), st.integers(0, 5)), min_size=1, max_size=200)


@SET
@given(labels)
def prop_f1(pairs):
    yt = np.array([a for a, _ in pairs])
    yp = np.array([b for _, b in pairs])
    ref = f1_score(yt, yp, labels=list(range(6)), average="macro", zero_division=0)
    assert abs(macro_f1(yt, yp, 6) - ref) < 1e-12
    assert abs(f1_from_confusion(confusion(yt, yp, 6)) - ref) < 1e-12


@SET
@given(st.integers(0, 2**31 - 1), st.integers(1, 15), st.integers(20, 80), st.integers(1, 30))
def prop_knn_order(seed, nq, nr, perm_seed):
    rng = np.random.default_rng(seed)
    Q = torch.tensor(rng.normal(size=(nq, 5)))
    R = torch.tensor(rng.normal(size=(nr, 5)))
    lab = rng.integers(0, 6, nr)
    perm = np.random.default_rng(perm_seed).permutation(nr)
    a = knn_predict(Q, R, lab, 10, 6)
    b = knn_predict(Q, R[torch.from_numpy(perm)], lab[perm], 10, 6)
    assert np.array_equal(a, b)


@SET
@given(st.integers(0, 2**31 - 1), st.integers(2, 5), st.integers(1, 5), st.floats(0.1, 10))
def prop_proto(seed, n_games, shift, scale):
    rng = np.random.default_rng(seed)
    Qm, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    base = Qm[:6] * scale  # 6 orthogonal prototypes
    same = np.stack([base] * n_games)
    assert proto_metrics(same)["match_acc"] == 1.0
    two = np.stack([base, np.roll(base, shift, axis=0)])
    assert proto_metrics(two)["match_acc"] == 0.0


@SET
@given(st.integers(0, 2**31 - 1))
def prop_boot_ci(seed):
    rng = np.random.default_rng(seed)
    acc = rng.uniform(0.3, 0.9)
    confs = {}
    for e in range(10):
        y = rng.integers(0, 6, 200)
        p = np.where(rng.uniform(size=200) < acc, y, rng.integers(0, 6, 200))
        confs[e] = confusion(y, p, 6)
    rs = np.random.default_rng(seed + 1).integers(0, 10, (1000, 10))
    ci = percentile_ci(_boot_f1(confs, rs))
    pt = _point_f1(confs)
    assert ci["low"] <= pt <= ci["high"], (ci, pt)


def run() -> str:
    for prop in (prop_f1, prop_knn_order, prop_proto, prop_boot_ci):
        prop()
    return f"4 properties, {N_EX} examples each, all passed"
