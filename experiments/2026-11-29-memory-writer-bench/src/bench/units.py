"""Writer units: one history of one game, the thing a writer chain runs over, from tier S or R0.

A unit holds what the prompt reads (descriptors after attempt k, the summaries, the cluster
ids, the game's name for the name-shown condition) and what only the scorer reads (the oracle
table and the exposure weights). Tier S units come from the generator (seed = game); R0 units
from ``extract.r0``'s outputs under ``runs/`` (one per driver history), which must carry the
``inputs`` fingerprint of the code now running (``check_fingerprint``).

R0 scoring choices (src/README.md, "Runner"): every history of a game is scored against the
game's one oracle table (built over all its histories, as ``extract.r0`` writes it), weighted by
that history's own exposure, as tier S weights each history by its own.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import prompt
import synth
from extract import guard
from score import tables

R0_GAMES = ("gunbird", "s1945")
GAME_NAMES = {"gunbird": "Gunbird", "s1945": "Strikers 1945"}
R0_HISTORIES = tuple(range(6))
S_SEEDS = tuple(range(48))
FINGERPRINT = "fingerprint.json"


@dataclass
class Unit:
    tier: str                         # "S" or "R0"
    game: str                         # "s<seed>" or the R0 game id
    hist: int
    cluster_ids: List[str]
    summaries: List[Dict[str, Any]]   # attempts 1..8
    exposure: Dict[str, float]        # scorer weights
    oracle: Dict[str, Any]            # scorer only
    privileged: List[Dict[str, Any]] = field(repr=False, default_factory=list)
    _game: Dict[str, Any] = field(repr=False, default_factory=dict)
    _attempts: List[Dict[str, Any]] = field(repr=False, default_factory=list)

    @property
    def key(self) -> str:
        return "%s/%s/h%d" % (self.tier, self.game, self.hist)

    @property
    def game_name(self) -> Optional[str]:
        return GAME_NAMES.get(self.game)

    def descriptors(self, k: int) -> Dict[str, Any]:
        return synth.descriptors(self._game, {"attempts": self._attempts}, k)


def s_unit(seed: int) -> Unit:
    g = synth.generate_game(seed, synth.FULL)
    h = synth.simulate_history(g, synth.FULL)
    priv = [a["privileged"] for a in h["attempts"]]
    return Unit(tier="S", game="s%d" % seed, hist=0, cluster_ids=list(h["cluster_ids"]),
                summaries=[a["summary"] for a in h["attempts"]], exposure=dict(h["exposure"]),
                oracle=tables.oracle_table(priv, h["cluster_ids"]), privileged=priv,
                _game=g, _attempts=h["attempts"])


def _load(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_fingerprint(tier_dir: str, inputs: Mapping[str, str]) -> None:
    with open(os.path.join(tier_dir, FINGERPRINT), "w", encoding="utf-8") as f:
        json.dump(dict(inputs), f, indent=1, sort_keys=True)
        f.write("\n")


def check_fingerprint(tier_dir: str, inputs: Mapping[str, str]) -> None:
    """The plan: R0 summaries carry the ``inputs`` of the commit that made them, and the writer
    stage refuses a mismatch."""
    p = os.path.join(tier_dir, FINGERPRINT)
    if not os.path.exists(p):
        raise RuntimeError("%s: no %s (extracted by another run?)" % (tier_dir, FINGERPRINT))
    got = _load(p)
    if got != dict(inputs):
        raise RuntimeError("%s was made by inputs %r, not the running %r: re-extract"
                           % (tier_dir, got, dict(inputs)))


def r0_units(tier_root: str, games: Sequence[str] = R0_GAMES,
             histories: Sequence[int] = R0_HISTORIES) -> List[Unit]:
    out = []
    for g in games:
        d = os.path.join(tier_root, g)
        game = _load(os.path.join(d, "game.json"))
        hist = _load(os.path.join(d, "history.json"))
        oracle = _load(os.path.join(d, "oracle.json"))["table"]
        for p in (game, hist):
            if p.get("provenance") != guard.MARKER:
                raise RuntimeError("%s: not an extract.r0 output" % d)
        ids = list(hist["cluster_ids"])
        for h in histories:
            atts = sorted((a for a in hist["attempts"] if a.get("history") == h),
                          key=lambda a: a["history_attempt"])
            if len(atts) < prompt.N_ATTEMPTS:
                raise RuntimeError("%s history %d has %d controlled attempts, need %d"
                                   % (g, h, len(atts), prompt.N_ATTEMPTS))
            atts = atts[:prompt.N_ATTEMPTS]
            if [a["summary"]["attempt"] for a in atts] != list(range(1, prompt.N_ATTEMPTS + 1)):
                raise RuntimeError("%s history %d: attempts aren't numbered 1..8" % (g, h))
            expo = {c: float(sum(a["exposure"][c] for a in atts)) for c in ids}
            out.append(Unit(tier="R0", game=g, hist=h, cluster_ids=ids,
                            summaries=[a["summary"] for a in atts], exposure=expo,
                            oracle=oracle, privileged=[a["privileged"] for a in atts],
                            _game=game, _attempts=atts))
    return out


def r0_oracles(tier_root: str, games: Sequence[str] = R0_GAMES) -> Dict[str, Dict[str, Any]]:
    return {g: _load(os.path.join(tier_root, g, "oracle.json"))["table"] for g in games}


def r0_cluster_ids(tier_root: str, games: Sequence[str] = R0_GAMES) -> Dict[str, List[str]]:
    return {g: list(_load(os.path.join(tier_root, g, "history.json"))["cluster_ids"])
            for g in games}
