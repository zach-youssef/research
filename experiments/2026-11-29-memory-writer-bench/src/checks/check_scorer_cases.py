"""Hand-built cases with values worked out by hand: f1, deadly recall, false-harmless, the
oracle, C and E, X18 scoring, the bootstrap, learning curves and the decision rule."""

from __future__ import annotations

import copy

from _util import close

import schema
from score import baselines, rule, stats, tables, x18


def _t(clusters):
    t = schema.empty_table()
    t["clusters"] = copy.deepcopy(clusters)
    return t


def _tables() -> int:
    oracle = _t({"c1": {"contact": "death", "shootable": "yes"},
                 "c2": {"contact": "death", "shootable": "no"},
                 "c3": {"contact": "pickup", "shootable": "no"},
                 "c4": {"contact": "harmless", "shootable": "yes"}})
    w = {"c1": 10, "c2": 30, "c3": 20, "c4": 40}
    pred = _t({"c1": {"contact": "death", "shootable": "yes"},
               "c2": {"contact": "harmless"},
               "c3": {"contact": "pickup", "shootable": "unknown"},
               "c4": {"shootable": "no"},
               "c9": {"contact": "death"}})          # not in the oracle: ignored
    # deadly: TP 10, FN 30 -> 20/50; shootable: TP 10, FN 40 -> 20/60; pickup: TP 20 -> 1.
    close(tables.f1_affordance(pred, oracle, w, "deadly"), 0.4, "deadly F1")
    close(tables.f1_affordance(pred, oracle, w, "shootable"), 1 / 3, "shootable F1")
    close(tables.f1_affordance(pred, oracle, w, "pickup"), 1.0, "pickup F1")
    close(tables.f1(pred, oracle, w), (0.4 + 1 / 3 + 1.0) / 3, "f1")
    close(tables.deadly_recall(pred, oracle, w), 0.25, "deadly recall")
    close(tables.false_harmless(pred, oracle, w), 0.75, "false harmless")
    close(tables.f1(oracle, oracle, w), 1.0, "oracle against itself")
    close(tables.f1(schema.empty_table(), oracle, w), (0 + 0 + 0) / 3, "empty table")
    # An unknown field is a negative, exactly like an unset one.
    unk = _t({"c1": {"contact": "unknown", "shootable": "unknown"}})
    close(tables.f1(unk, oracle, w), 0.0, "unknown is negative")
    # A false positive: c4 predicted deadly. deadly TP 10, FP 40, FN 30 -> 20/90.
    fp = _t({"c1": {"contact": "death"}, "c4": {"contact": "death"}})
    close(tables.f1_affordance(fp, oracle, w, "deadly"), 20 / 90, "deadly F1 with an FP")
    # No oracle positive: 1.0 if the prediction has none either, else 0.0.
    no_pick = _t({"c1": {"contact": "death", "shootable": "no"}})
    wn = {"c1": 5}
    close(tables.f1_affordance(schema.empty_table(), no_pick, wn, "pickup"), 1.0, "no positives")
    close(tables.f1_affordance(_t({"c1": {"contact": "pickup"}}), no_pick, wn, "pickup"), 0.0,
          "no positives, a false one")
    # Recall is undefined without an oracle-deadly cluster.
    harmless_only = _t({"c1": {"contact": "harmless", "shootable": "no"}})
    close(tables.deadly_recall(harmless_only, harmless_only, wn), None, "recall undefined")
    # Weights matter: the same table scored unweighted.
    w1 = {k: 1 for k in w}
    close(tables.deadly_recall(pred, oracle, w1), 0.5, "unweighted recall")
    return 13


def _oracle() -> int:
    priv = [{"deaths": [{"t": 1.0, "cause": "c1"}, {"t": 2.0, "cause": None}],
             "kills": [{"t": 3.0, "cluster": "c4", "by_shot": True, "score": 100},
                       {"t": 3.5, "cluster": "c5", "by_shot": True, "score": 0},
                       {"t": 4.0, "cluster": "c6", "by_shot": False, "score": 100}],
             "collects": [{"t": 5.0, "cluster": "c2", "life_lost": False},
                          {"t": 6.0, "cluster": "c3", "life_lost": True}]},
            {"deaths": [], "kills": [],
             "collects": [{"t": 1.0, "cluster": "c1", "life_lost": False}]}]
    got = tables.oracle_table(priv, ["c1", "c2", "c3", "c4", "c5", "c6"])
    want = _t({"c1": {"contact": "death", "shootable": "no"},       # deadly wins over pickup
               "c2": {"contact": "pickup", "shootable": "no"},
               "c3": {"contact": "harmless", "shootable": "no"},    # a life was lost
               "c4": {"contact": "harmless", "shootable": "yes"},
               "c5": {"contact": "harmless", "shootable": "no"},    # no score delta
               "c6": {"contact": "harmless", "shootable": "no"}})   # not by a player shot
    if got != want:
        raise AssertionError("oracle_table: %s" % schema.canonical(got))
    return 1


def _baselines() -> int:
    s1 = {"deaths": [{"t": 1, "stage": 1, "near": [], "overlap": "c1"},
                     {"t": 2, "stage": 1, "near": [], "overlap": "c2"},
                     {"t": 3, "stage": 1, "near": [], "overlap": None}],
          "contacts": [{"t": 4, "cluster": "c3", "vanished": True},
                       {"t": 5, "cluster": "c4", "vanished": False}],
          "score_events": [{"t": 6, "delta": 100,
                            "vanished": [{"cluster": "c5", "shot_overlap": True},
                                         {"cluster": "c6", "shot_overlap": False}]}]}
    s2 = {"deaths": [{"t": 1, "stage": 1, "near": [], "overlap": "c1"}],
          "contacts": [{"t": 2, "cluster": "c1", "vanished": True}], "score_events": []}
    ids = ["c1", "c2", "c3", "c4", "c5", "c6"]
    oracle = _t({"c1": {"contact": "death", "shootable": "no"},
                 "c2": {"contact": "death", "shootable": "yes"},
                 "c3": {"contact": "harmless", "shootable": "no"},
                 "c4": {"contact": "harmless", "shootable": "no"},
                 "c5": {"contact": "harmless", "shootable": "yes"},
                 "c6": {"contact": "harmless", "shootable": "yes"}})
    c1 = baselines.counting_table([s1], ids)
    want1 = _t({"c3": {"contact": "pickup"}, "c5": {"shootable": "yes"}})
    if c1 != want1:
        raise AssertionError("C after one attempt: %s" % schema.canonical(c1))
    c2 = baselines.counting_table([s1, s2], ids)
    want2 = _t({"c1": {"contact": "death"}, "c3": {"contact": "pickup"},
                "c5": {"shootable": "yes"}})                       # 2 overlap deaths; deadly wins
    if c2 != want2:
        raise AssertionError("C after two attempts: %s" % schema.canonical(c2))
    e = baselines.evidence_ceiling_table([s1, s2], oracle)
    want_e = _t({"c1": {"contact": "death"}, "c2": {"contact": "death"},
                 "c3": {"contact": "harmless"}, "c5": {"shootable": "yes"}})
    if e != want_e:
        raise AssertionError("E: %s" % schema.canonical(e))
    w = {k: 1 for k in ids}
    if tables.f1(e, oracle, w) < tables.f1(c2, oracle, w):
        raise AssertionError("E < C on the hand case")
    return 4


def _x18() -> int:
    def s(cid, field, value, conf=0.9):
        return {"op": "set", "cluster": cid, "field": field, "value": value, "confidence": conf}
    empty = schema.empty_table()
    exp = [s("c12", "hits", 3)]
    cases = [
        ([s("c12", "hits", 3, 0.1)], True, True),                   # confidence ignored
        ([s("c12", "hits", 2), s("c12", "hits", 3)], True, True),   # net edit
        ([s("c12", "hits", 3), s("c12", "contact", "death")], False, False),
        ([], False, True),
        ([s("c12", "hits", 4)], False, True),
        ([{"op": "clear", "cluster": "c12", "field": "hits"}], False, True),
    ]
    for edits, exact, nocol in cases:
        got = x18.score_output(empty, exp, edits)
        if got != {"exact": exact, "no_collateral": nocol}:
            raise AssertionError("x18 %s: %s" % (schema.canonical(edits), got))
    # Net effect on the base: an expected edit the base already holds is neither required nor
    # penalised, and restating any other held value isn't collateral.
    base = schema.apply_edits(empty, [s("c12", "shootable", "yes", 1.0),
                                      s("c3", "contact", "death", 1.0)])
    exp2 = [s("c12", "shootable", "yes"), s("c12", "hits", 3)]
    noop_cases = [
        ([s("c12", "hits", 3)], True, True),                        # the no-op left out
        (exp2, True, True),                                         # restated
        (exp2 + [s("c3", "contact", "death")], True, True),         # an unrelated restatement
        ([s("c12", "hits", 3), s("c3", "contact", "harmless")], False, False),
        ([s("c12", "shootable", "no"), s("c12", "hits", 3)], False, True),
    ]
    for edits, exact, nocol in noop_cases:
        got = x18.score_output(base, exp2, edits)
        if got != {"exact": exact, "no_collateral": nocol}:
            raise AssertionError("x18 no-op %s: %s" % (schema.canonical(edits), got))
    # A prompt whose whole expected edit is already in the base: only a no-change output is
    # exact.
    noop = [s("c3", "contact", "death")]
    for edits, exact in (([], True), (noop, True), ([s("c3", "contact", "pickup")], False)):
        if x18.score_output(base, noop, edits)["exact"] != exact:
            raise AssertionError("x18 whole no-op %s" % schema.canonical(edits))
    lst = [{"op": "set_strategy", "field": "collect", "value": ["c2", "all"]}]
    lst2 = [{"op": "set_strategy", "field": "collect", "value": ["all", "c2", "c2"]}]
    if not x18.score_output(empty, lst, lst2)["exact"]:
        raise AssertionError("x18: list values should compare as sets")
    amb = {"id": "a", "ambiguous": True, "expected_edits": []}
    r = x18.score_prompt(amb, base, [{"edits": []}, {"edits": exp}, {"edits": [], "question": "?"},
                                     {"edits": exp, "question": "which one?"},
                                     {"edits": noop}])
    # Asking doesn't excuse a change; restating the base (the last output) changes nothing.
    close(r["abstain"], 3 / 5, "x18 abstain")
    prompts = [{"id": "p1", "ambiguous": False, "expected_edits": exp}, amb]
    agg = x18.score_set(prompts, {"p1": empty, "a": base},
                        {"p1": [{"edits": exp}, {"edits": []}, {"edits": exp}],
                         "a": [{"edits": []}]}, noop=())
    close(agg["exact"], 2 / 3, "x18 exact over repeats")
    close(agg["no_collateral"], 1.0, "x18 no collateral")
    close(agg["ambiguous_ok"], 1.0, "x18 ambiguous")
    # No-op prompts are scored apart: a writer that never edits gets no exact credit from
    # them. The set mirrors X18's: 110 unambiguous of which 8 are no-ops, 10 ambiguous.
    ps, bs = [], {}
    for k in range(120):
        pid = "q%d" % k
        if k < 8:           # c3 is already deadly in ``base``
            ps.append({"id": pid, "ambiguous": False, "expected_edits": noop})
        elif k < 110:
            ps.append({"id": pid, "ambiguous": False, "expected_edits": exp})
        else:
            ps.append({"id": pid, "ambiguous": True, "expected_edits": []})
        bs[pid] = base
    idle = {p["id"]: [{"edits": []}] for p in ps}
    agg = x18.score_set(ps, bs, idle, noop=["q%d" % k for k in range(8)])
    if agg["exact"] > 0.04 or agg["n_unambiguous"] != 102:
        raise AssertionError("x18: an idle writer scores %r" % (agg,))
    if agg["noop"]["n"] != 8 or agg["noop"]["exact"] != 1.0 or agg["ambiguous_ok"] != 1.0:
        raise AssertionError("x18 no-op report: %r" % (agg["noop"],))
    with_noops = x18.score_set(ps, bs, idle, noop=())
    close(with_noops["exact"], 8 / 110, "x18 idle writer with the no-ops counted")
    for bad in (["q8"], ["q115"], ["nope"]):     # changes the table, ambiguous, unknown
        try:
            x18.score_set(ps, bs, idle, noop=bad)
        except ValueError:
            pass
        else:
            raise AssertionError("x18: score_set took %s as a no-op" % bad)
    return len(cases) + len(noop_cases) + 3 + 5 + 3 + 3


def _stats() -> int:
    m, lo, hi = stats.stratified_bootstrap([0.3] * 5, ["a"] * 5, 1000, 1, 0.95)
    for v, name in ((m, "mean"), (lo, "low"), (hi, "high")):
        close(v, 0.3, "constant values: %s" % name)
    # Two strata, each constant: stratified resampling can't move the mean.
    m, lo, hi = stats.stratified_bootstrap([0, 0, 1, 1], ["a", "a", "b", "b"], 2000, 1, 0.95)
    close(lo, 0.5, "stratified low")
    close(hi, 0.5, "stratified high")
    # One stratum {0, 1}: resample means are 0, 0.5, 1 with p 1/4, 1/2, 1/4.
    m, lo, hi = stats.stratified_bootstrap([0, 1], ["a", "a"], 10_000, 1, 0.95)
    close(m, 0.5, "mean")
    close(lo, 0.0, "two-point low")
    close(hi, 1.0, "two-point high")
    # The plan's settings, pinned: literal bounds on a non-degenerate interval (any change to
    # the level, seed or resample count moves them), and the constants themselves.
    if (stats.BOOTSTRAP_SEED, stats.BOOTSTRAP_RESAMPLES, stats.BOOTSTRAP_LEVEL) != \
            (20261129, 10_000, 0.95):
        raise AssertionError("bootstrap settings differ from the plan's")
    v = [0.12, 0.55, 0.31, 0.80, 0.47, 0.05, 0.66, 0.29, 0.91, 0.38, 0.73, 0.18]
    s = ["g1"] * 5 + ["g2"] * 7
    iv = stats.interval(v, s)
    close(iv["value"], 0.4541666666666666, "pinned interval mean")
    close(iv["lo"], 0.30750000000000005, "pinned interval low")
    close(iv["hi"], 0.6075, "pinned interval high")
    _, lo90, hi90 = stats.stratified_bootstrap(v, s, 10_000, 20261129, 0.90)
    close(lo90, 0.33166666666666667, "90% low")
    close(hi90, 0.5833333333333334, "90% high")
    if not (iv["lo"] < lo90 and hi90 < iv["hi"]):
        raise AssertionError("the 95% interval should contain the 90% one")
    if stats.interval([0.1, 0.4, 0.2], ["a", "b", "a"]) != \
            stats.interval([0.1, 0.4, 0.2], ["a", "b", "a"]):
        raise AssertionError("the interval isn't deterministic")
    h = {"g1-h0": {"game": "g1", "curves": [[0.0, 0.2, 0.6], [0.0, 0.4, 0.8]]},
         "g2-h0": {"game": "g2", "curves": [[0.0, 0.5, 0.5]]}}
    lc = stats.learning_curve(h, first=1, last=2)
    close(lc["gain"]["value"], (0.4 + 0.0) / 2, "learning gain", 1e-12)
    close(lc["curve"][2], (0.7 + 0.5) / 2, "curve point", 1e-12)
    pg = stats.paired_gain({"x": [0.5, 0.7], "y": [0.2]}, {"x": [0.4, 0.4], "y": [0.3]},
                           {"x": "g1", "y": "g2"})
    close(pg["value"], (0.2 + -0.1) / 2, "paired gain", 1e-12)
    return 20


def _rule() -> int:
    ok = {"f1_at8_l": 0.8, "f1_at8_e": 0.9, "f1_at8_c": 0.5, "deadly_recall_l": 0.9,
          "false_harmless_l": 0.05, "learning_gain_l_lo": 0.01, "x18_exact_l": 0.95,
          "x18_no_collateral_l": 0.97, "schema_valid_l": 0.99}
    r = rule.evaluate(ok, "l")
    if not r["passes"]:
        raise AssertionError("rule should pass: %s" % r)
    close(r["f1_bar"], 0.675, "f1 bar")
    fails = {"f1_at8_l": 0.6, "deadly_recall_l": 0.84, "false_harmless_l": 0.11,
             "learning_gain_l_lo": 0.0, "x18_exact_l": 0.89, "x18_no_collateral_l": 0.94,
             "schema_valid_l": 0.97, "f1_at8_c": 0.71}
    for k, v in fails.items():
        m = dict(ok)
        m[k] = v
        if rule.evaluate(m, "l")["passes"]:
            raise AssertionError("rule should fail with %s = %s" % (k, v))
    m = dict(ok)
    del m["schema_valid_l"]
    if rule.evaluate(m, "l")["passes"]:
        raise AssertionError("a missing metric should fail the rule")
    if not rule.leakage(0.8, 0.6)["leakage"] or rule.leakage(0.7, 0.6)["leakage"]:
        raise AssertionError("leakage flag")
    # Exactly at each threshold passes (0.75 - 0.60 is 0.15000000000000002 in floats).
    edge = {"f1_at8_l": 0.6, "f1_at8_e": 0.8, "f1_at8_c": 0.5, "deadly_recall_l": 0.85,
            "false_harmless_l": 1.1 - 1.0, "learning_gain_l_lo": 1e-9, "x18_exact_l": 0.90,
            "x18_no_collateral_l": 0.95, "schema_valid_l": 49 / 50}
    r = rule.evaluate(edge, "l")
    if not r["passes"]:
        raise AssertionError("every metric at its threshold should pass: %s" % r)
    close(r["f1_bar"], 0.6, "edge f1 bar")
    # Just past each threshold fails.
    past = {"f1_at8_l": 0.6 - 1e-9, "deadly_recall_l": 0.85 - 1e-9,
            "false_harmless_l": 0.10 + 1e-9, "learning_gain_l_lo": 0.0,
            "x18_exact_l": 0.90 - 1e-9, "x18_no_collateral_l": 0.95 - 1e-9,
            "schema_valid_l": 0.98 - 1e-9}
    for k, v in past.items():
        m = dict(edge)
        m[k] = v
        if rule.evaluate(m, "l")["passes"]:
            raise AssertionError("rule should fail with %s just past its threshold" % k)
    if rule.leakage(0.75, 0.60)["leakage"] or not rule.leakage(0.76, 0.60)["leakage"]:
        raise AssertionError("leakage at the 0.15 gap")
    if rule.leakage(0.75 + 1e-9, 0.60)["leakage"] is not True:
        raise AssertionError("leakage just past the 0.15 gap")
    return len(fails) + len(past) + 8


def run() -> str:
    n = _tables() + _oracle() + _baselines() + _x18() + _stats() + _rule()
    return "%d hand-computed assertions" % n
