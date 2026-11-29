"""The two no-LLM arms: C (counting heuristic) and E (evidence ceiling).

Both read only the observable summaries of attempts 1..k (E also reads the oracle, but only
for fields the summaries hold decisive evidence for). The three decisive event types are the
ones C counts:
- a death whose overlapping cluster is c (evidence on c's contact: deadly);
- a contact without a death in which c vanished (evidence on c's contact: pickup);
- a score event in whose preceding 10 frames c vanished under a player shot (evidence on c's
  shootable field). The 10-frame window is applied when the summary is made.

Because C's positives all need a decisive event and E copies the oracle wherever one exists,
E's true positives contain C's and E has no false positives, so E >= C in ``f1`` on every
history (``checks/check_synth_determinism`` asserts it on generated games).
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, Mapping, Set, Tuple

import schema

Table = Dict[str, Any]

C_DEADLY_K = 2   # deaths with the cluster overlapping the player


def _evidence(summaries: Iterable[Mapping[str, Any]]) -> Tuple[Counter, Set[str], Set[str]]:
    overlap_deaths: Counter = Counter()
    vanished_on_contact: Set[str] = set()
    shot_vanish: Set[str] = set()
    for s in summaries:
        for d in s["deaths"]:
            if d["overlap"] is not None:
                overlap_deaths[d["overlap"]] += 1
        for c in s["contacts"]:
            if c["vanished"]:
                vanished_on_contact.add(c["cluster"])
        for e in s["score_events"]:
            for v in e["vanished"]:
                if v["shot_overlap"]:
                    shot_vanish.add(v["cluster"])
    return overlap_deaths, vanished_on_contact, shot_vanish


def counting_table(summaries: Iterable[Mapping[str, Any]], cluster_ids: Iterable[str]) -> Table:
    """Arm C: >= 2 overlap deaths -> deadly; vanish on contact -> pickup (deadly wins);
    vanish under a player shot before a score delta -> shootable. Everything else unset."""
    deaths, contact, shot = _evidence(summaries)
    table = schema.empty_table()
    for cid in cluster_ids:
        c: Dict[str, Any] = {}
        if deaths[cid] >= C_DEADLY_K:
            c["contact"] = "death"
        elif cid in contact:
            c["contact"] = "pickup"
        if cid in shot:
            c["shootable"] = "yes"
        if c:
            table["clusters"][cid] = c
    return table


def evidence_ceiling_table(summaries: Iterable[Mapping[str, Any]], oracle: Table) -> Table:
    """Arm E: the oracle restricted to the fields with at least one decisive event."""
    deaths, contact, shot = _evidence(summaries)
    table = schema.empty_table()
    for cid, o in oracle["clusters"].items():
        c: Dict[str, Any] = {}
        if deaths[cid] >= 1 or cid in contact:
            c["contact"] = o["contact"]
        if cid in shot:
            c["shootable"] = o["shootable"]
        if c:
            table["clusters"][cid] = c
    return table
