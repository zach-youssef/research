"""The plan's load check (Method, "Correctness checks"): once the server is up, a canned tier S
game in which every cluster has 5 decisive events must give L ``f1`` >= 0.9 after its 8
incremental calls, and the server must report the expected model file (``Server.check_props``);
the run stops otherwise. A sanity gate on the deployment, not an effect the experiment measures.

The game is ``synth.generate_game(LOAD_SEED)``, a seed outside tier S's 0-47, with its
descriptors and exposure from ``simulate_history``; the summaries are replaced by canned ones
with 5 decisive events per cluster, spread round-robin over the 8 attempts:
- deadly: a death with the cluster overlapping the player (3 px away, closing);
- shootable: a score delta with the cluster vanishing under a player shot;
- pickup: a contact on which the cluster vanished, no death;
- otherwise harmless: a contact on which it didn't vanish.
The oracle is the generator's truth. C scores 1.0 on it by construction (``checks``
``check_runner`` asserts it), so 0.9 for L leaves room for sampling noise only.
"""

from __future__ import annotations

from typing import Any, Dict, List

import schema
import synth
from bench.units import Unit

LOAD_SEED = 9000
EVENTS = 5
F1_MIN = 0.9


def canned_unit() -> Unit:
    g = synth.generate_game(LOAD_SEED, synth.FULL)
    h = synth.simulate_history(g, synth.FULL)
    ids = list(h["cluster_ids"])
    n = synth.FULL.n_attempts
    events: List[tuple] = []
    for cid in ids:
        c = g["clusters"][cid]
        for _ in range(EVENTS):
            if c["deadly"]:
                events.append(("death", cid))
            if c["shootable"]:
                events.append(("kill", cid))
            if c["pickup"]:
                events.append(("collect", cid))
            if not c["deadly"] and not c["pickup"]:
                events.append(("touch", cid))
    per: List[List[tuple]] = [[] for _ in range(n)]
    for i, e in enumerate(events):
        per[i % n].append(e)
    summaries = []
    for a, evs in enumerate(per):
        s: Dict[str, Any] = {"attempt": a + 1, "stage_reached": 4, "survival_s": 400.0,
                             "cleared": False, "deaths": [], "score_events": [],
                             "contacts": []}
        for j, (kind, cid) in enumerate(evs):
            t = round(2.0 + 3.0 * j, 2)
            if kind == "death":
                s["deaths"].append({"t": t, "stage": 1 + j % 4, "overlap": cid,
                                    "near": [{"cluster": cid, "dist": 3.0, "closing": 120.0}]})
            elif kind == "kill":
                s["score_events"].append({"t": t, "delta": 500, "vanished": [
                    {"cluster": cid, "shot_overlap": True}]})
            else:
                s["contacts"].append({"t": t, "cluster": cid, "vanished": kind == "collect"})
        summaries.append(s)
    oracle = schema.empty_table()
    for cid in ids:
        c = g["clusters"][cid]
        oracle["clusters"][cid] = {
            "contact": "death" if c["deadly"] else "pickup" if c["pickup"] else "harmless",
            "shootable": "yes" if c["shootable"] else "no"}
    return Unit(tier="S", game="load%d" % LOAD_SEED, hist=0, cluster_ids=ids,
                summaries=summaries, exposure=dict(h["exposure"]), oracle=oracle,
                _game=g, _attempts=h["attempts"])
