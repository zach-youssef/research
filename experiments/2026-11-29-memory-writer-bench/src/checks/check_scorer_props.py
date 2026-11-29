"""Hypothesis properties of the scorer and the edit operations (``derandomize=True``):

- ``f1``, deadly recall and false-harmless are invariant under any renaming of cluster ids;
- scoring the table an edit list builds from a base table equals scoring that table
  materialised (rebuilt from scratch from ``table_to_edits``), and the two tables are equal;
- applying the same ``set`` edits twice is idempotent;
- with all exposure weights 1, ``f1`` equals an independently counted unweighted macro-F1.
"""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from _util import PROPS, close

import schema
from score import tables

IDS = ["c%d" % i for i in range(1, 13)]

contact = st.sampled_from(schema.CONTACT_VALUES)
shoot = st.sampled_from(schema.SHOOTABLE_VALUES)


@st.composite
def scored_case(draw):
    ids = draw(st.lists(st.sampled_from(IDS), min_size=1, max_size=len(IDS), unique=True))
    oracle = schema.empty_table()
    pred = schema.empty_table()
    weights = {}
    for cid in ids:
        oracle["clusters"][cid] = {"contact": draw(st.sampled_from(("death", "pickup",
                                                                     "harmless"))),
                                   "shootable": draw(st.sampled_from(("yes", "no")))}
        weights[cid] = draw(st.integers(0, 5000))
        c = {}
        if draw(st.booleans()):
            c["contact"] = draw(contact)
        if draw(st.booleans()):
            c["shootable"] = draw(shoot)
        if c:
            pred["clusters"][cid] = c
    return oracle, pred, weights


def _edit(cids):
    cl = st.sampled_from(cids)
    conf = st.floats(0, 1, allow_nan=False)
    sets = st.one_of(
        st.builds(lambda c, v, p: {"op": "set", "cluster": c, "field": "contact", "value": v,
                                   "confidence": p}, cl, contact, conf),
        st.builds(lambda c, v, p: {"op": "set", "cluster": c, "field": "shootable", "value": v,
                                   "confidence": p}, cl, shoot, conf),
        st.builds(lambda c, v, p: {"op": "set", "cluster": c, "field": "hits", "value": v,
                                   "confidence": p}, cl, st.integers(1, 30), conf),
    )
    other = st.one_of(
        st.builds(lambda c, f: {"op": "clear", "cluster": c, "field": f}, cl,
                  st.sampled_from(schema.CLUSTER_FIELDS)),
        st.builds(lambda v: {"op": "set_strategy", "field": "bomb", "value": v},
                  st.sampled_from(schema.BOMB_VALUES)),
        st.builds(lambda v: {"op": "set_strategy", "field": "priority_targets", "value": v},
                  st.lists(cl, max_size=4)),
        st.builds(lambda v: {"op": "set_strategy", "field": "text", "value": v},
                  st.text(max_size=40)),
    )
    return sets, other


@st.composite
def edit_case(draw):
    oracle, raw, weights = draw(scored_case())
    # Every set field of a table built by edits has a confidence; give the base one too.
    base = schema.apply_edits(schema.empty_table(), schema.table_to_edits(raw, 0.5))
    cids = sorted(oracle["clusters"])
    sets, other = _edit(cids)
    edits = draw(st.lists(st.one_of(sets, other), max_size=30))
    set_only = draw(st.lists(sets, max_size=15))
    return oracle, base, weights, edits, set_only


def _scores(pred, oracle, w):
    return (tables.f1(pred, oracle, w), tables.deadly_recall(pred, oracle, w),
            tables.false_harmless(pred, oracle, w))


def _rename(t, m):
    out = schema.empty_table()
    out["clusters"] = {m[c]: dict(v) for c, v in t["clusters"].items()}
    return out


@PROPS
@given(scored_case(), st.randoms(use_true_random=False))
def prop_permutation(case, rnd):
    oracle, pred, w = case
    src = sorted(set(oracle["clusters"]) | set(pred["clusters"]))
    dst = list(IDS)
    rnd.shuffle(dst)
    m = dict(zip(src, dst))
    a = _scores(pred, oracle, w)
    b = _scores(_rename(pred, m), _rename(oracle, m), {m[c]: v for c, v in w.items()})
    for x, y, name in zip(a, b, ("f1", "recall", "false harmless")):
        close(x, y, "permutation: " + name, 1e-9)


@PROPS
@given(edit_case())
def prop_edits_materialised(case):
    oracle, base, w, edits, set_only = case
    built = schema.apply_edits(base, edits)
    again = schema.apply_edits(schema.empty_table(), schema.table_to_edits(built, 1.0))
    if schema.canonical(again) != schema.canonical(built):
        raise AssertionError("materialised table differs:\n%s\n%s"
                             % (schema.canonical(built), schema.canonical(again)))
    for x, y in zip(_scores(built, oracle, w), _scores(again, oracle, w)):
        close(x, y, "scores of the edited and the materialised table")
    # Idempotence of set edits.
    once = schema.apply_edits(built, set_only)
    twice = schema.apply_edits(once, set_only)
    if schema.canonical(once) != schema.canonical(twice):
        raise AssertionError("set edits applied twice differ")


def _unweighted_macro_f1(pred, oracle):
    total = 0.0
    for a in schema.AFFORDANCES:
        tp = fp = fn = 0
        for cid in oracle["clusters"]:
            p = schema.affordance(pred, cid, a)
            t = schema.affordance(oracle, cid, a)
            tp += p and t
            fp += p and not t
            fn += t and not p
        if tp + fn == 0:
            total += 1.0 if fp == 0 else 0.0
        else:
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn)
            total += 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return total / 3


@PROPS
@given(scored_case())
def prop_unit_weights(case):
    oracle, pred, _ = case
    w = {c: 1 for c in oracle["clusters"]}
    close(tables.f1(pred, oracle, w), _unweighted_macro_f1(pred, oracle), "unit weights", 1e-9)


def run() -> str:
    prop_permutation()
    prop_edits_materialised()
    prop_unit_weights()
    return "3 properties, %d examples each" % PROPS.max_examples
