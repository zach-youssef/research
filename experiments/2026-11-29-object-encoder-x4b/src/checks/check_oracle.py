"""check_oracle: the stride-4 majority-owner oracle and the one-label prediction (oracle.py).

1. majority_grid on an owner plane of 4x4-cell-aligned rectangles, upsampled by train.native,
   reproduces the plane exactly; on a mixed cell it takes the most frequent code, ties to the
   smaller.
2. On the synthetic sources' evaluation clips: the one-label prediction scores obj_recall_all 0
   and merge_rate 1; the oracle scores obj_recall_all at least as high and within [0, 1].
"""

import numpy as np

import data as D
import evaluate as E
import oracle
import synth
from train import native


def check_majority():
    rng = np.random.default_rng(0)
    own = np.zeros((32, 48), np.int32)
    for c in range(1, 8):
        y, x = rng.integers(0, 8) * 4, rng.integers(0, 12) * 4
        own[y : y + 4 * int(rng.integers(1, 3)), x : x + 4 * int(rng.integers(1, 3))] = c
    assert np.array_equal(native(oracle.majority_grid(own)), own)
    cell = np.array([[5, 5, 5, 2], [2, 2, 5, 5], [9, 9, 5, 5], [9, 9, 2, 2]])
    assert oracle.majority_grid(cell)[0, 0] == 5
    tie = np.array([[3] * 4, [3] * 4, [7] * 4, [7] * 4])
    assert oracle.majority_grid(tie)[0, 0] == 3


def check_scores():
    sources = synth.synth_sources()
    shifts = [D.source_shifts(s) for s in sources]
    ends = [D.split(s, 10, 4)[1] for s in sources]
    gt = E.GroundTruth(sources, ends, shifts, D.T)
    one = oracle.one_label_scores(gt)
    orc = oracle.oracle_scores(gt)
    assert one["onelabel_obj_recall_all"]["value"] == 0.0 and one["onelabel_merge_rate"]["value"] == 1.0, one
    r = orc["oracle_obj_recall_all"]["value"]
    assert 0.0 <= r <= 1.0 and r >= one["onelabel_obj_recall_all"]["value"], orc
    return r


def run():
    check_majority()
    r = check_scores()
    return "ok (synthetic oracle obj_recall_all %.3f)" % r
