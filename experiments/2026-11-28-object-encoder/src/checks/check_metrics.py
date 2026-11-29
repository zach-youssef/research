"""check_metrics (Hypothesis, derandomized): matching is invariant to permuting segment ids;
recall is 1 when the predicted segments equal the ground-truth sprites and 0 when the prediction
is empty; merge and split rates on constructed cases; the size and count bins."""

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import metrics as M

H, W = 40, 48
SET = settings(derandomize=True, max_examples=150, deadline=None, suppress_health_check=list(HealthCheck))

boxes_st = st.lists(st.tuples(st.integers(0, H - 2), st.integers(0, W - 2), st.integers(1, 20), st.integers(1, 20)), min_size=1, max_size=8)


def owner_of(boxes):
    o = np.zeros((H, W), np.uint16)
    for i, (y, x, h, w) in enumerate(boxes):
        o[y : y + h, x : x + w] = 1 + i
    return o


@SET
@given(boxes_st, st.randoms(use_true_random=False))
def check_identity_and_permutation(boxes, rnd):
    o = owner_of(boxes)
    lab = o.astype(np.int32) - 1  # segments = sprites, background -1
    r = M.evaluate_frame(lab, o, len(boxes))
    assert r["matched"].all(), r
    assert not r["merged"].any() and not r["split"].any()
    assert r["n_active_fp"] == 0
    k = len(boxes)
    # Active slots that win no pixel (ids past the label map's max) count as false positives.
    ra = M.evaluate_frame(lab, o, k, active=np.arange(k + 3))
    n_present = len(np.unique(lab[lab >= 0]))
    assert ra["n_active"] == k + 3 and ra["n_active_fp"] == r["n_active_fp"] + (k + 3 - n_present), ra
    perm = list(range(k))
    rnd.shuffle(perm)
    lab2 = np.where(lab >= 0, np.array(perm)[np.maximum(lab, 0)], -1)
    r2 = M.evaluate_frame(lab2, o, k)
    assert (r2["matched"] == r["matched"]).all()
    empty = M.evaluate_frame(np.full((H, W), -1, np.int32), o, k)
    assert not empty["matched"].any()
    one = M.evaluate_frame(np.zeros((H, W), np.int32), o, k)  # one segment over everything
    assert one["matched"].sum() <= 1


def check_constructed():
    o = np.zeros((H, W), np.uint16)
    o[0:10, 0:10] = 1
    o[0:10, 20:30] = 2
    o[20:30, 0:20] = 3
    lab = np.full((H, W), -1, np.int32)
    lab[0:10, 0:30] = 0  # merges sprites 1 and 2
    lab[20:30, 0:7] = 1  # splits sprite 3 into three parts of 35% / 35% / 30%
    lab[20:30, 7:14] = 2
    lab[20:30, 14:20] = 3
    r = M.evaluate_frame(lab, o, 3)
    assert r["merged"].tolist() == [True, True, False], r["merged"]
    assert r["split"].tolist() == [False, False, True], r["split"]
    assert not r["matched"].any()
    # A small sprite matched by centroid (IoU < 0.5 but covered and centred).
    o2 = np.zeros((H, W), np.uint16)
    o2[10:14, 10:14] = 1
    lab2 = np.full((H, W), -1, np.int32)
    lab2[9:15, 9:15] = 0  # IoU 16/36 < 0.5, centroid equal, covers 100%
    assert M.evaluate_frame(lab2, o2, 1)["matched"].tolist() == [True]
    assert M.size_bin(np.array([35, 36, 255, 256])).tolist() == [0, 1, 1, 2]
    assert [M.count_bin(n) for n in (0, 19, 20, 59, 60, 99)] == [0, 0, 1, 2, 3, 3]


def run():
    check_identity_and_permutation()
    check_constructed()
    return "ok"
