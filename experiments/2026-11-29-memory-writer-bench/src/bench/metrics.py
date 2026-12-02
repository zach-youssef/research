"""Scoring the writer stages' tables into the plan's metrics (Success criteria).

- A unit's curve: ``f1`` after attempts 0..8, index 0 the empty table (the chain's start), so
  ``learning_gain`` uses indices 1 and 8 (``stats.learning_curve(first=1, last=8)``). The
  zero-attempt probe is scored on its own (``f1_probe_*``), not as index 0.
- C and E are deterministic per unit (the summaries of attempts 1..k); O is 1.0.
- Intervals: tier S histories are resampled unstratified (each generated game has one history,
  Decision D6-R0), so S units share one stratum; R0 is stratified by game.
- ``deadly_recall`` and ``false_harmless`` of a unit are its final (attempt-8) table's,
  averaged over the unit's repeats; the tier value is ``stats.mean_defined`` over units (a
  unit with no oracle-deadly cluster has none).
- The overlap oracle (src/README.md caveats): tier S's true oracle with ``contact`` replaced
  by "death" for every cluster that overlapped the player at some death in the summaries
  (else pickup when the oracle says pickup, else harmless), to show how much R0's
  overlap-based labels alone would move the S numbers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

import schema
from bench.units import Unit
from score import baselines, stats, tables

ARMS_BASE = ("c", "e", "o")


def metric(value: Optional[float], n: int, lo: Optional[float] = None,
           hi: Optional[float] = None, unit: str = "1") -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    m: Dict[str, Any] = {"value": round(float(value), 6), "unit": unit, "n": int(n)}
    if lo is not None and hi is not None:
        m["ci"] = {"low": round(float(lo), 6), "high": round(float(hi), 6),
                   "level": stats.BOOTSTRAP_LEVEL}
    return m


def curve(u: Unit, after: Sequence[Mapping[str, Any]],
          oracle: Optional[Mapping[str, Any]] = None) -> List[float]:
    o = oracle or u.oracle
    return [tables.f1(t, o, u.exposure) for t in [schema.empty_table()] + list(after)]


def base_tables(u: Unit, arm: str) -> List[Dict[str, Any]]:
    """C's or E's (or O's) tables after attempts 1..8."""
    out = []
    for k in range(1, len(u.summaries) + 1):
        seen = u.summaries[:k]
        if arm == "c":
            out.append(baselines.counting_table(seen, u.cluster_ids))
        elif arm == "e":
            out.append(baselines.evidence_ceiling_table(seen, u.oracle))
        elif arm == "o":
            out.append(u.oracle)
        else:
            raise ValueError(arm)
    return out


def overlap_oracle(u: Unit) -> Dict[str, Any]:
    overlap = {d["overlap"] for s in u.summaries for d in s["deaths"] if d["overlap"]}
    t = schema.empty_table()
    for cid, c in u.oracle["clusters"].items():
        contact = ("death" if cid in overlap else
                   "pickup" if c.get("contact") == "pickup" else "harmless")
        t["clusters"][cid] = {"contact": contact, "shootable": c.get("shootable", "no")}
    return t


def tier(units: Sequence[Unit], arm_tables: Mapping[str, Mapping[str, Sequence[Sequence[
         Mapping[str, Any]]]]], suffix: str, stratify: bool,
         oracle_fn=None) -> Dict[str, Dict[str, Any]]:
    """Metrics of one tier and condition.

    ``arm_tables``: writer arm (lower case, e.g. ``l``) -> unit key -> repeats -> the tables
    after attempts 1..8. C, E and O are added here. Names: ``f1_at8_<arm><suffix>``,
    ``f1_at1_``, ``learning_gain_<arm><suffix>`` (+ ``_lo``/``_hi`` entries),
    ``deadly_recall_``, ``false_harmless_``."""
    out: Dict[str, Dict[str, Any]] = {}
    arms: Dict[str, Dict[str, List[List[Mapping[str, Any]]]]] = {
        a: {k: [list(r) for r in v] for k, v in t.items()} for a, t in arm_tables.items()}
    for a in ARMS_BASE:
        arms[a] = {u.key: [base_tables(u, a)] for u in units}
    by = {u.key: u for u in units}
    for a, per in arms.items():
        keys = [k for k in per if k in by]
        if not keys:
            continue
        ora = {k: (oracle_fn(by[k]) if oracle_fn else by[k].oracle) for k in keys}
        hist = {k: {"game": by[k].game if stratify else "S",
                    "curves": [curve(by[k], r, ora[k]) for r in per[k]]} for k in keys}
        lc = stats.learning_curve(hist, first=1, last=8)
        n = len(keys)
        s = suffix
        out["f1_at8_%s%s" % (a, s)] = metric(lc["curve"][8], n)
        out["f1_at1_%s%s" % (a, s)] = metric(lc["curve"][1], n)
        g = lc["gain"]
        out["learning_gain_%s%s" % (a, s)] = metric(g["value"], n, g["lo"], g["hi"])
        out["learning_gain_%s%s_lo" % (a, s)] = metric(g["lo"], n)
        out["learning_gain_%s%s_hi" % (a, s)] = metric(g["hi"], n)
        for name, fn in (("deadly_recall", tables.deadly_recall),
                         ("false_harmless", tables.false_harmless)):
            vals = []
            for k in keys:
                rs = [fn(r[-1], ora[k], by[k].exposure) for r in per[k]]
                d = [v for v in rs if v is not None]
                vals.append(float(np.mean(d)) if d else None)
            out["%s_%s%s" % (name, a, s)] = metric(stats.mean_defined(vals),
                                                   sum(v is not None for v in vals))
    return {k: v for k, v in out.items() if v is not None}


def f1_final(u: Unit, after: Sequence[Mapping[str, Any]]) -> float:
    return tables.f1(after[-1], u.oracle, u.exposure)


def probe_metric(units: Sequence[Unit], probe: Mapping[str, Sequence[Mapping[str, Any]]],
                 name: str) -> Dict[str, Dict[str, Any]]:
    """``probe``: unit key -> repeats -> the probe's table."""
    vals = [float(np.mean([tables.f1(t, u.oracle, u.exposure) for t in probe[u.key]]))
            for u in units if u.key in probe]
    m = metric(float(np.mean(vals)) if vals else None, len(vals))
    return {name: m} if m else {}


def paired(a: Mapping[str, Sequence[float]], b: Mapping[str, Sequence[float]],
           games: Mapping[str, str], name: str) -> Dict[str, Dict[str, Any]]:
    """C6's and C8's gains (``stats.paired_gain``), with the ``_lo``/``_hi`` entries."""
    g = stats.paired_gain(a, b, games)
    n = len(a)
    return {name: metric(g["value"], n, g["lo"], g["hi"]), name + "_lo": metric(g["lo"], n),
            name + "_hi": metric(g["hi"], n)}
