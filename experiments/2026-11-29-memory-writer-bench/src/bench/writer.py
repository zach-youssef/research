"""The writer stages over units: L (incremental, k = 1..8), the zero-attempt probe, Lh (history
mode) and Lx (transfer), as pool tasks; and the per-unit tables they leave, for the scorer.

Call keys: ``<arm>/<unit key>/<cond>/r<repeat>/k<k>``, with ``cond`` ``w`` (name withheld) or
``n`` (name shown); the request seed is ``crc32(key) + repeat`` (``clients.local``).

- **L**: one chain per (unit, cond, repeat): attempt k's call sees the table attempt k-1's call
  left. An invalid call (two schema-invalid tries) keeps the table as it was; its insights are
  None.
- **probe** (arm ``Lp``): k = 0, descriptors only, the empty table; scored as the attempt-0
  table.
- **Lh**: after each attempt k, the summaries of 1..k and no table; the answer builds the whole
  table from empty, so each call is independent of the others. An invalid call carries the
  previous attempt's Lh table forward, the same "an invalid answer changes nothing" rule as L
  (src/README.md, "Runner").
- **Lx**: the attempt-1 call on game B, history i, repeat r, with the ``insights`` of L's
  attempt-8 call on the other R0 game's history i, repeat r (name withheld). A source call
  that was invalid gives no insights, so that Lx call is L's attempt-1 call made again; such
  pairs are counted (``lx_no_source``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import prompt
import schema
from bench.calls import Caller
from bench.units import Unit

CONDS = {"w": False, "n": True}


def key(arm: str, u: Unit, cond: str, r: int, k: int) -> str:
    return "%s/%s/%s/r%d/k%d" % (arm, u.key, cond, r, k)


def _msgs(u: Unit, mode: str, k: int, cond: str, table: Optional[Mapping[str, Any]],
          insights: Optional[Sequence[str]] = None) -> List[Dict[str, str]]:
    shown = CONDS[cond]
    summaries = u.summaries[:k]
    return prompt.build_messages(mode=mode, k=k, descriptors=u.descriptors(k),
                                 summaries=summaries, table=table, name_shown=shown,
                                 game_name=u.game_name if shown else None, insights=insights)


def _apply(table: Dict[str, Any], rec: Mapping[str, Any], ids: Sequence[str]
           ) -> Dict[str, Any]:
    if not rec["valid"]:
        return table
    return schema.apply_edits(table, rec["output"]["edits"], ids)


def l_chain(u: Unit, cond: str, r: int, arm: str = "L"):
    """Task: L's 8 incremental calls. Result: {"tables": [after k = 1..8], "insights8"}."""
    def task(c: Caller) -> Dict[str, Any]:
        table = schema.empty_table()
        out = []
        rec = None
        for k in range(1, prompt.N_ATTEMPTS + 1):
            rec = c.call(arm, key(arm, u, cond, r, k), _msgs(u, "incremental", k, cond, table),
                         u.cluster_ids, "writer", r)
            table = _apply(table, rec, u.cluster_ids)
            out.append(table)
        ins = rec["output"]["insights"] if rec and rec["valid"] else None
        return {"tables": out, "insights8": ins}
    return task


def probe(u: Unit, cond: str, r: int, arm: str = "Lp"):
    def task(c: Caller) -> Dict[str, Any]:
        empty = schema.empty_table()
        rec = c.call(arm, key(arm, u, cond, r, 0), _msgs(u, "incremental", 0, cond, empty),
                     u.cluster_ids, "writer", r)
        return {"table": _apply(empty, rec, u.cluster_ids)}
    return task


def lh_call(u: Unit, cond: str, r: int, k: int, arm: str = "Lh"):
    """Task: one independent Lh call. Result: the stored record (tables are built in order by
    ``lh_tables`` once all are done)."""
    def task(c: Caller) -> Dict[str, Any]:
        return c.call(arm, key(arm, u, cond, r, k), _msgs(u, "history", k, cond, None),
                      u.cluster_ids, "writer", r)
    return task


def lh_tables(u: Unit, cond: str, r: int, recs: Mapping[str, Mapping[str, Any]],
              arm: str = "Lh") -> List[Dict[str, Any]]:
    out = []
    prev = schema.empty_table()
    for k in range(1, prompt.N_ATTEMPTS + 1):
        rec = recs[key(arm, u, cond, r, k)]
        t = _apply(schema.empty_table(), rec, u.cluster_ids) if rec["valid"] else prev
        out.append(t)
        prev = t
    return out


def lx_call(u: Unit, r: int, insights: Optional[Sequence[str]], arm: str = "Lx"):
    def task(c: Caller) -> Dict[str, Any]:
        empty = schema.empty_table()
        rec = c.call(arm, key(arm, u, "w", r, 1),
                     _msgs(u, "incremental", 1, "w", empty, insights=insights or None),
                     u.cluster_ids, "writer", r)
        return {"table": _apply(empty, rec, u.cluster_ids)}
    return task


def lx_source(units: Sequence[Unit], u: Unit) -> Unit:
    """The other R0 game's unit with the same history index."""
    for v in units:
        if v.tier == "R0" and v.game != u.game and v.hist == u.hist:
            return v
    raise KeyError("no Lx source for %s" % u.key)


def chain_key(u: Unit, cond: str, r: int) -> Tuple[str, str, int]:
    return (u.key, cond, r)
