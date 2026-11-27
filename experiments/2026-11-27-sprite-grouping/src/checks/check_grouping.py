"""check_grouping (Hypothesis): every arm's partition is unchanged by permuting the sprite list;
singleton has merge rate 0; links are symmetric."""

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import grouping as G
import metrics as M
from shard_io import FLAG_VISIBLE, SPRITE_DTYPE

N_EXAMPLES = 300


def recs_strategy(max_n=10):
    rec = st.tuples(
        st.integers(-20, 80), st.integers(-20, 80), st.integers(1, 3), st.integers(1, 3),
        st.integers(0, 4), st.integers(0, 2), st.integers(0, 1))
    return st.lists(rec, min_size=0, max_size=max_n)


def to_arr(lst):
    return np.array([(x, y, 16 * c, 16 * r, code, pal, c, r, pr, FLAG_VISIBLE) for x, y, c, r, code, pal, pr in lst], dtype=SPRITE_DTYPE)


def as_sets(sp, labels):
    groups = {}
    for k, l in enumerate(labels.tolist()):
        groups.setdefault(l, []).append(tuple(sp[k].tolist()))
    return sorted(tuple(sorted(g)) for g in groups.values())


@settings(max_examples=N_EXAMPLES, derandomize=True, database=None, deadline=None, suppress_health_check=list(HealthCheck))
@given(recs_strategy(), recs_strategy(), recs_strategy(), st.randoms(use_true_random=False),
       st.sets(st.tuples(st.integers(0, 4), st.integers(0, 4)), max_size=4),
       st.sets(st.tuples(st.integers(0, 4), st.integers(0, 4)), max_size=4))
def _prop(cur, p1, p2, rnd, merge, split):
    sp, a1, a2 = to_arr(cur), to_arr(p1), to_arr(p2)
    tables = G.Tables({G.pair_key(*k) for k in merge}, {G.pair_key(*k) for k in split}, {})
    perm = list(range(len(sp)))
    rnd.shuffle(perm)
    q1 = list(range(len(a1)))
    rnd.shuffle(q1)
    for arm in G.ARMS:
        base = G.group(arm, sp, a1, a2, tables)
        other = G.group(arm, sp[perm], a1[q1], a2, tables)
        assert as_sets(sp, base) == as_sets(sp[perm], other), arm
    for links in (G.spatial_links(sp), G.motion_links(sp, a1, a2), G.table_links(sp, a1, a2, tables)):
        assert np.array_equal(links, links.T)
    # singleton merge rate 0, for a random ground truth over the same sprites
    if len(sp):
        ids = list(range(len(sp)))
        gt_lab = [rnd.randrange(3) for _ in ids]
        gt = [set(i for i in ids if gt_lab[i] == g) for g in range(2)]
        gt = [g for g in gt if g]
        hidden = set(i for i in ids if gt_lab[i] == 2)
        b = G.boxes(sp)
        box = {i: tuple(b[i]) for i in ids}
        s = M.score_frame(gt, hidden, set(), [{i} for i in ids], box, (320, 224))
        assert s.merged == 0


def run():
    _prop()
    return "%d examples, 4 arms, permutation invariance, symmetric links, singleton merge 0" % N_EXAMPLES
