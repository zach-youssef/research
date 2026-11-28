"""check_metrics (Hypothesis): Hungarian matching equals brute-force maximum matching on small
instances; every metric is invariant to renaming object ids and reordering frames; a labelling
scored against itself has F1 1, oversplit and merge rate 0; a prediction made only of
user-hidden sprites never matches, even when its box equals a GT object's (added after review 1)."""

import itertools

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import metrics as M

N_EXAMPLES = 300

box_st = st.tuples(st.integers(0, 40), st.integers(0, 40), st.integers(1, 30), st.integers(1, 30)).map(
    lambda t: (t[0], t[1], t[0] + t[2], t[1] + t[3]))


def brute(gb, pb, ok=None):
    ok = ok if ok is not None else [True] * len(pb)
    good = lambda i, j: ok[j] and M.iou(gb[i], pb[j]) >= M.IOU_MIN  # noqa: E731
    best = 0
    k = min(len(gb), len(pb))
    for perm in itertools.permutations(range(len(pb)), k):
        best = max(best, sum(1 for i, j in enumerate(perm) if good(i, j)))
    if len(gb) > len(pb):
        for perm in itertools.permutations(range(len(gb)), k):
            best = max(best, sum(1 for j, i in enumerate(perm) if good(i, j)))
    return best


@settings(max_examples=N_EXAMPLES, derandomize=True, database=None, deadline=None, suppress_health_check=list(HealthCheck))
@given(st.lists(box_st, max_size=5), st.lists(st.tuples(box_st, st.booleans()), max_size=5))
def _match(gb, pbk):
    pb = [b for b, _ in pbk]
    ok = [k for _, k in pbk]
    m = M.match(gb, pb)
    assert len({i for i, _ in m}) == len(m) == len({j for _, j in m})
    assert all(M.iou(gb[i], pb[j]) >= M.IOU_MIN for i, j in m)
    assert len(m) == brute(gb, pb)
    mk = M.match(gb, pb, ok)
    assert all(ok[j] for _, j in mk)
    assert len(mk) == brute(gb, pb, ok)


frame_st = st.tuples(st.lists(box_st, min_size=1, max_size=8), st.lists(st.integers(0, 4), min_size=8, max_size=8),
                     st.lists(st.integers(0, 4), min_size=8, max_size=8))


def build(frame):
    boxes, gl, pl = frame
    n = len(boxes)
    box = {i: boxes[i] for i in range(n)}
    gt, hidden = {}, set()
    for i in range(n):
        if gl[i] == 4:
            hidden.add(i)
        else:
            gt.setdefault(gl[i], set()).add(i)
    pred = {}
    for i in range(n):
        pred.setdefault(pl[i], set()).add(i)
    return box, gt, hidden, pred


@settings(max_examples=N_EXAMPLES, derandomize=True, database=None, deadline=None, suppress_health_check=list(HealthCheck))
@given(st.lists(frame_st, min_size=1, max_size=4), st.randoms(use_true_random=False))
def _invariance(frames, rnd):
    def score_all(fs, rename):
        out = []
        for box, gt, hidden, pred in fs:
            gkeys = list(gt)
            pkeys = list(pred)
            if rename:
                rnd.shuffle(gkeys)
                rnd.shuffle(pkeys)
            out.append(M.score_frame([gt[k] for k in gkeys], hidden, set(), [pred[k] for k in pkeys], box, (320, 224)))
        return M.pooled(out)

    fs = [build(f) for f in frames]
    a = score_all(fs, False)
    fs2 = list(fs)
    rnd.shuffle(fs2)
    b = score_all(fs2, True)
    for k in ("object_f1", "oversplit_rate", "merge_rate", "tp", "fp", "fn"):
        assert abs(a[k] - b[k]) < 1e-12, k
    # self-score: ground truth (no hidden sprites) as the prediction
    for box, gt, hidden, pred in fs:
        allg = dict(gt)
        if hidden:
            allg[99] = set(hidden)
        objs = list(allg.values())
        s = M.score_frame(objs, set(), set(), objs, box, (320, 224))
        assert s.fp == 0 and s.fn == 0 and s.oversplit == 0 and s.merged == 0


_BITES = [0]


@settings(max_examples=N_EXAMPLES, derandomize=True, database=None, deadline=None, suppress_health_check=list(HealthCheck))
@given(frame_st)
def _hidden_never_match(frame):
    """Every hidden sprite gets a GT object's exact box and is predicted alone: the scorer must
    leave it unmatched (plan "Scoring"), while the unmasked matcher would match some."""
    box, gt, hidden, _ = build(frame)
    objs = list(gt.values())
    if not objs or not hidden:
        return
    for k, h in enumerate(sorted(hidden)):
        o = objs[k % len(objs)]
        box[h] = M.union_box(box[i] for i in o)
    preds = [{h} for h in sorted(hidden)]
    s = M.score_frame(objs, hidden, set(), preds, box, (320, 224))
    assert s.tp == 0 and s.fp == len(preds) and s.fn == len(objs)
    _BITES[0] += M.hidden_only_matches_unmasked(objs, hidden, set(), preds, box, (320, 224))


def run():
    _match()
    _invariance()
    _BITES[0] = 0
    _hidden_never_match()
    assert _BITES[0] > 0, "the hidden-only property never had a box the unmasked matcher would match"
    return "%d matching examples vs brute force (with and without a prediction mask), %d invariance/self-score examples, %d hidden-only-never-match examples" % (
        N_EXAMPLES, N_EXAMPLES, N_EXAMPLES)
