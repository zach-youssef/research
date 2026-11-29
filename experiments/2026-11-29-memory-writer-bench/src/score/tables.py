"""The oracle table and the per-table scores: field F1, deadly recall, false-harmless rate.

All scores are over the oracle's clusters, each weighted by its exposure (on-screen frames in
the history, the ``frequency`` descriptor). A prediction for a cluster the oracle doesn't have
is ignored; a cluster the prediction leaves unset (or ``unknown``) is a negative.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional

import schema

Table = Dict[str, Any]


def oracle_table(privileged: Iterable[Mapping[str, Any]], cluster_ids: Iterable[str]) -> Table:
    """The oracle from privileged (RAM-side) events over a history's attempts.

    Per cluster: deadly when it caused a life decrement; pickup when it vanished on player
    contact with no life lost (deadly wins if both happened); shootable when a player shot
    killed it with a score delta. Every cluster gets both fields (``harmless`` / ``no`` when no
    event says otherwise), so the oracle scores ``f1`` 1.0 against itself.

    A death's ``cause`` is the true killer on tier S and the cluster overlapping the player at
    the lives decrement on R0 (RAM gives no killer), so the two tiers' oracles differ in label
    noise; see ``synth/generate.py`` and ``src/README.md``.
    """
    ids = list(cluster_ids)
    caused, collected, killed = set(), set(), set()
    for att in privileged:
        for d in att["deaths"]:
            if d["cause"] is not None:
                caused.add(d["cause"])
        for c in att["collects"]:
            if not c["life_lost"]:
                collected.add(c["cluster"])
        for k in att["kills"]:
            if k["by_shot"] and k["score"] > 0:
                killed.add(k["cluster"])
    table = schema.empty_table()
    for cid in ids:
        contact = "death" if cid in caused else "pickup" if cid in collected else "harmless"
        table["clusters"][cid] = {"contact": contact,
                                  "shootable": "yes" if cid in killed else "no"}
    return table


def f1_affordance(pred: Table, oracle: Table, weights: Mapping[str, float], name: str) -> float:
    """Exposure-weighted F1 of one affordance.

    With no oracle positive (zero positive weight), it is 1.0 when the prediction has no
    positive weight either and 0.0 otherwise, so the mean over affordances is always defined.
    """
    tp = fp = fn = 0.0
    for cid in oracle["clusters"]:
        w = float(weights[cid])
        p = schema.affordance(pred, cid, name)
        t = schema.affordance(oracle, cid, name)
        if p and t:
            tp += w
        elif p:
            fp += w
        elif t:
            fn += w
    if tp + fn == 0.0:
        return 1.0 if fp == 0.0 else 0.0
    return 2.0 * tp / (2.0 * tp + fp + fn)


def f1(pred: Table, oracle: Table, weights: Mapping[str, float]) -> float:
    """The plan's ``f1``: the mean of the three affordances' exposure-weighted F1."""
    return sum(f1_affordance(pred, oracle, weights, a) for a in schema.AFFORDANCES) / 3.0


def _deadly_share(pred: Table, oracle: Table, weights: Mapping[str, float],
                  value: str) -> Optional[float]:
    num = den = 0.0
    for cid, c in oracle["clusters"].items():
        if c.get("contact") != "death":
            continue
        w = float(weights[cid])
        den += w
        if pred["clusters"].get(cid, {}).get("contact") == value:
            num += w
    return None if den == 0.0 else num / den


def deadly_recall(pred: Table, oracle: Table, weights: Mapping[str, float]) -> Optional[float]:
    """Exposure-weighted share of oracle-deadly clusters predicted deadly (None if none)."""
    return _deadly_share(pred, oracle, weights, "death")


def false_harmless(pred: Table, oracle: Table, weights: Mapping[str, float]) -> Optional[float]:
    """Exposure-weighted share of oracle-deadly clusters explicitly labelled harmless."""
    return _deadly_share(pred, oracle, weights, "harmless")
