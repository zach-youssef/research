"""Scoring (plan.md, "Success criteria" and "Scoring").

A frame's ground truth and prediction are both lists of objects, each a set of sprite ids
(record indices in the list) with a box; matching is one-to-one, maximising first the number of
pairs with IoU >= 0.5 and then their total IoU (Hungarian, scipy's linear_sum_assignment).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

IOU_MIN = 0.5


def clip_box(b, screen):
    w, h = screen
    return (max(b[0], 0), max(b[1], 0), min(b[2], w), min(b[3], h))


def union_box(bs):
    bs = list(bs)
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(gt_boxes, pred_boxes, pred_ok=None):
    """Returns list of (gt index, pred index) pairs with IoU >= IOU_MIN, maximum in number.
    pred_ok (optional, one bool per prediction): predictions marked False never match."""
    ng, npr = len(gt_boxes), len(pred_boxes)
    if ng == 0 or npr == 0:
        return []
    m = np.array([[iou(g, p) for p in pred_boxes] for g in gt_boxes], dtype=np.float64)
    ok = m >= IOU_MIN
    if pred_ok is not None:
        ok &= np.asarray(pred_ok, dtype=bool)[None, :]
    big = float(min(ng, npr) + 1)
    w = np.where(ok, big + m, 0.0)
    r, c = linear_sum_assignment(w, maximize=True)
    return [(int(i), int(j)) for i, j in zip(r, c) if ok[i, j]]


class FrameScore:
    __slots__ = ("tp", "fp", "fn", "gt_multi", "oversplit", "pred_with_gt", "merged", "matches")

    def __init__(self):
        self.tp = self.fp = self.fn = 0
        self.gt_multi = self.oversplit = 0
        self.pred_with_gt = self.merged = 0
        self.matches = []


def score_frame(gt_objects, hidden, hud_sprites, pred_objects, sprite_box, screen):
    """gt_objects: list of sets of sprite ids (non-hud objects with sprites).
    hidden: set of user-hidden sprite ids. hud_sprites: set of sprite ids in hud objects.
    pred_objects: list of sets of sprite ids (a partition of the frame's visible sprites).
    sprite_box: id -> (x0, y0, x1, y1) unclipped.
    A prediction made only of user-hidden sprites is a false positive and never matches (plan
    "Scoring"; fixed after review 1, when 63a7ea5 let one such prediction match a GT box)."""
    s = FrameScore()
    gt_of = {}
    for k, o in enumerate(gt_objects):
        for i in o:
            gt_of[i] = k
    preds = [p for p in pred_objects if not (p and p <= hud_sprites)]
    gb = [clip_box(union_box(sprite_box[i] for i in o), screen) for o in gt_objects]
    pb = [clip_box(union_box(sprite_box[i] for i in p), screen) for p in preds]
    m = match(gb, pb, [not (p and p <= hidden) for p in preds])
    s.matches = m
    s.tp = len(m)
    s.fp = len(preds) - s.tp
    s.fn = len(gt_objects) - s.tp
    pred_of = {}
    for k, p in enumerate(preds):
        for i in p:
            pred_of[i] = k
    for o in gt_objects:
        if len(o) >= 2:
            s.gt_multi += 1
            if len({pred_of.get(i, -1 - i) for i in o}) >= 2:
                s.oversplit += 1
    for p in preds:
        g = {gt_of[i] for i in p if i in gt_of}
        if g:
            s.pred_with_gt += 1
            if len(g) >= 2 or any(i in hidden for i in p):
                s.merged += 1
    return s


def hidden_only_matches_unmasked(gt_objects, hidden, hud_sprites, pred_objects, sprite_box, screen):
    """Readout for results.md Deviations: how many hidden-only predictions the matcher before the
    review-1 fix (no pred_ok mask) would have matched."""
    preds = [p for p in pred_objects if not (p and p <= hud_sprites)]
    gb = [clip_box(union_box(sprite_box[i] for i in o), screen) for o in gt_objects]
    pb = [clip_box(union_box(sprite_box[i] for i in p), screen) for p in preds]
    return sum(1 for _, j in match(gb, pb) if preds[j] and preds[j] <= hidden)


def f1_of(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 1.0


def pooled(scores):
    tp = sum(s.tp for s in scores)
    fp = sum(s.fp for s in scores)
    fn = sum(s.fn for s in scores)
    gm = sum(s.gt_multi for s in scores)
    osp = sum(s.oversplit for s in scores)
    pg = sum(s.pred_with_gt for s in scores)
    mg = sum(s.merged for s in scores)
    return {
        "object_f1": f1_of(tp, fp, fn),
        "oversplit_rate": osp / gm if gm else 0.0,
        "merge_rate": mg / pg if pg else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_multi": gm,
        "pred_with_gt": pg,
    }


def bootstrap_f1(scores, n_boot=2000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    tp = np.array([s.tp for s in scores], np.float64)
    fp = np.array([s.fp for s in scores], np.float64)
    fn = np.array([s.fn for s in scores], np.float64)
    n = len(scores)
    idx = rng.integers(0, n, size=(n_boot, n))
    t, p, f = tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1)
    d = 2 * t + p + f
    vals = np.where(d > 0, 2 * t / np.where(d > 0, d, 1), 1.0)
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def bootstrap_rate(num, den, n_boot=2000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    num = np.asarray(num, np.float64)
    den = np.asarray(den, np.float64)
    n = len(num)
    idx = rng.integers(0, n, size=(n_boot, n))
    a_, b_ = num[idx].sum(1), den[idx].sum(1)
    vals = np.where(b_ > 0, a_ / np.where(b_ > 0, b_, 1), 0.0)
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))
