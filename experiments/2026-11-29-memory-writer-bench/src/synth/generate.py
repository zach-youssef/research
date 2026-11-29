"""Tier S: a seeded game generator and attempt simulator.

``generate_game(seed, cfg)`` invents a game (15-40 clusters drawn from the genre model);
``simulate_history(game, cfg)`` plays ``cfg.n_attempts`` attempts at it with an event model and
returns, per attempt, the observable summary (what a writer sees) and the privileged events
(what the oracle is built from, as RAM events are on R0). Everything is a JSON-native value
with floats rounded, so the same seed gives byte-identical output (``schema.canonical``).

Confounds the simulator puts in on purpose:
- several clusters near each death (bullets and explosion decoys most often);
- the cluster overlapping the player at a death is the killer only most of the time
  (``OVERLAP_KILLER_P``); otherwise nothing or a bystander overlaps;
- contact with a deadly cluster during post-respawn invulnerability, without a death;
- bullets cancelled and decoys vanishing next to a kill, occasionally under a player shot;
- pickups that score, and are sometimes under a player shot when they vanish;
- rare clusters (low rate, late first stage) and shootable-and-deadly clusters (air, heavy).

Privileged event format (the same shape as the R0 extractor's, which builds it from RAM):
``{"deaths": [{"t", "cause"}], "kills": [{"t", "cluster", "by_shot", "score"}],
"collects": [{"t", "cluster", "life_lost"}]}``.

``cause`` doesn't mean the same on the two tiers. Here it is the true killer, known to the
generator; on R0 it is the cluster overlapping the player at the lives decrement, since RAM
says a life was lost but not what took it. In about 15% of S deaths (``1 - OVERLAP_KILLER_P``)
the killer doesn't overlap the player, so the S oracle is a cleaner label than R0's. That is
deliberate for a diagnostic tier, but it means the R0-vs-S leakage gap also carries R0's
label noise. The bias direction depends on the writer: an evidence-faithful writer scores
higher against an overlap oracle, which inflates the gap, while a writer whose priors name the
true killer scores lower on R0, which shrinks it (a results.md caveat; see ``src/README.md``). W6 must not build a causal ``cause`` from RAM.

Calibration (hand-tuned constants below; the seed-0 digests in ``check_synth_determinism``
pin them, so a retune must re-pin and keep these properties). Means over FULL seeds 0-47:
f1 of C after 1 / 8 attempts 0.607 / 0.840, of E 0.761 / 0.992; 21.6 deaths per game; 8.4
oracle-deadly clusters of 14.7 generatively deadly ones; attempt survival 303 s (47-480 s).
What a retune must keep, and ``check_synth_determinism`` asserts: room above C + 0.10 below E
after 8 attempts, and C and E both rising from attempt 1 to attempt 8.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np

from . import genre

OVERLAP_KILLER_P = 0.85        # the death's overlapping cluster is the killer
OVERLAP_NONE_P = 0.5           # otherwise: nothing overlaps (else a bystander does)
KILL_SHOT_OVERLAP_P = 0.9      # a kill's vanish is seen under a player shot
BULLET_CANCEL_P = 0.3          # a kill cancels on-screen bullets (they vanish too)
STRAY_SHOT_OVERLAP_P = 0.05    # a cancelled bullet happens to be under a player shot
DECOY_VANISH_P = 0.2           # a decoy vanishes next to a kill
PICKUP_COLLECT_P = 0.3         # per on-screen pickup instance per second
PICKUP_SCORES_P = 0.5          # a collected pickup's game gives points for it
PICKUP_SHOT_OVERLAP_P = 0.1    # a scoring pickup was under a player shot as it vanished
HARMLESS_CONTACT_P = 0.005     # per instance per second, contact with a harmless cluster
INVULN_CONTACT_SCALE = 1.0     # deadly contacts while invulnerable, relative to danger
NEAR_MAX = 6                   # clusters listed near a death, the killer included
NEAR_RADIUS = 48.0             # px; the plan's r
KILL_P = 0.03                  # per instance per second, divided by the cluster's hits
# Each game's stage-1 death hazard (deaths per second, summed over its deadly clusters' rate x
# danger) is drawn from this range and the dangers rescaled to it, so a life lasts about
# 1.5-4 minutes in stage 1 whatever the cluster count (an attempt has 3 lives; see the
# calibration above for measured attempt lengths).
STAGE1_HAZARD = (1 / 240, 1 / 90)


@dataclass(frozen=True)
class SynthConfig:
    n_attempts: int
    n_stages: int
    stage_s: int         # seconds per stage
    lives: int           # per attempt (one credit)
    invuln_s: int        # after a respawn
    fps: int
    n_clusters: Tuple[int, int]   # inclusive range


# The plan's tier S: 8 attempts, 15-40 clusters.
FULL = SynthConfig(n_attempts=8, n_stages=4, stage_s=120, lives=3, invuln_s=3, fps=60,
                   n_clusters=(15, 40))
# The smoke's tiny games: same model, fewer attempts and shorter stages.
SMOKE = SynthConfig(n_attempts=3, n_stages=2, stage_s=40, lives=3, invuln_s=3, fps=60,
                    n_clusters=(15, 18))


def _r(x: float, nd: int = 2) -> float:
    return float(round(float(x), nd))


def _loguniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def generate_game(seed: int, cfg: SynthConfig) -> Dict[str, Any]:
    """An invented game: clusters with kinds, true affordances, descriptors and event rates."""
    rng = np.random.default_rng([20261129, seed])
    lo, hi = cfg.n_clusters
    n = int(rng.integers(lo, hi + 1))
    kinds = list(genre.REQUIRED_KINDS)
    p = np.array(genre.KIND_MIX)
    kinds += [genre.KIND_ORDER[i] for i in rng.choice(len(p), size=n - len(kinds), p=p / p.sum())]
    order = rng.permutation(n)            # ids carry no information about kinds
    clusters: Dict[str, Any] = {}
    for idx, k in enumerate(kinds):
        cid = "c%d" % (int(order[idx]) + 1)
        g = genre.KINDS[k]
        palette_kind = k
        if rng.uniform() < genre.COLOUR_SWAP_P:
            palette_kind = genre.KIND_ORDER[int(rng.integers(len(genre.KIND_ORDER)))]
        pal = genre.KINDS[palette_kind]["colours"]
        cols = [pal[int(i)] for i in rng.choice(len(pal), size=min(2, len(pal)), replace=False)]
        w = int(rng.integers(g["size"][0], g["size"][1] + 1))
        h = int(max(2, round(w * rng.uniform(0.6, 1.4))))
        speed = rng.uniform(*g["speed"])
        hmean, hspread = g["heading"]
        heading = (hmean + rng.uniform(-hspread, hspread)) % 360
        stage_first = 1 + int(rng.choice(len(genre.STAGE_FIRST_P), p=genre.STAGE_FIRST_P))
        stage_first = min(stage_first, cfg.n_stages)
        hits = int(rng.integers(g["hits"][0], g["hits"][1] + 1))
        score = int(rng.integers(g["score"][0], g["score"][1] + 1)) // 10 * 10
        clusters[cid] = {
            "kind": k,
            "deadly": g["deadly"], "shootable": g["shootable"], "pickup": g["pickup"],
            "hits": hits, "score": score,
            "rate": _r(_loguniform(rng, *g["rate"]), 3),
            "danger": _r(rng.uniform(*g["danger"]), 5) if g["deadly"] else 0.0,
            "near_p": g["near_p"],
            "stage_first": stage_first,
            "descriptor": {
                "size": [w, h],
                "colours": cols,
                "speed_mean": _r(speed, 1),
                "speed_sd": _r(speed * rng.uniform(0.05, 0.3), 1),
                "heading_deg": _r(heading, 0),
                "region": g["regions"][int(rng.integers(len(g["regions"])))],
            },
        }
    hazard = sum(c["rate"] * c["danger"] for c in clusters.values() if c["stage_first"] == 1)
    target = rng.uniform(*STAGE1_HAZARD)
    for c in clusters.values():
        if c["deadly"]:
            c["danger"] = _r(c["danger"] * target / hazard, 6) if hazard > 0 else _r(target, 6)
    return {"tier": "S", "game_id": "s%03d" % seed, "seed": seed,
            "clusters": {c: clusters[c] for c in sorted(clusters, key=lambda s: int(s[1:]))}}


def simulate_history(game: Dict[str, Any], cfg: SynthConfig) -> Dict[str, Any]:
    """Play ``cfg.n_attempts`` attempts; return the summaries, privileged events and exposure."""
    ids = list(game["clusters"])
    C = [game["clusters"][c] for c in ids]
    rate = np.array([c["rate"] for c in C])
    danger = np.array([c["danger"] for c in C])
    first = np.array([c["stage_first"] for c in C])
    deadly = np.array([c["deadly"] for c in C])
    shootable = np.array([c["shootable"] for c in C])
    pickup = np.array([c["pickup"] for c in C])
    kinds = [c["kind"] for c in C]
    bullets = np.array([k == "bullet" for k in kinds])
    decoys = np.array([k == "decoy" for k in kinds])
    harmless_touch = ~deadly & ~pickup
    p_kill = np.where(shootable, KILL_P / np.array([c["hits"] for c in C], dtype=float), 0.0)

    total = np.zeros(len(ids), dtype=np.int64)
    attempts: List[Dict[str, Any]] = []
    for a in range(cfg.n_attempts):
        rng = np.random.default_rng([20261129, game["seed"], 1 + a])
        exposure = np.zeros(len(ids), dtype=np.int64)
        lives = cfg.lives
        invuln_until = -1
        deaths, score_events, contacts = [], [], []
        p_deaths, p_kills, p_collects = [], [], []
        stage_reached, t_end, cleared = 1, 0.0, False
        t0 = 0
        for s in range(1, cfg.n_stages + 1):
            stage_reached = s
            active = first <= s
            for ts in range(cfg.stage_s):
                t = t0 + ts
                n = np.where(active, rng.poisson(rate), 0)
                on = n > 0
                exposure += on * cfg.fps
                tt = lambda: _r(t + rng.uniform(0, 1))  # noqa: E731  event time within the second
                # Deaths, or deadly contacts while invulnerable.
                p_hit = 1.0 - np.exp(-danger * n)
                u = rng.uniform(size=len(ids))
                if t < invuln_until:
                    for i in np.flatnonzero(u < np.minimum(1.0, p_hit * INVULN_CONTACT_SCALE)):
                        contacts.append({"t": tt(), "cluster": ids[i], "vanished": False})
                else:
                    hit = np.flatnonzero(u < p_hit)
                    if hit.size:
                        k = int(hit[int(rng.integers(hit.size))])
                        td = tt()
                        deaths.append(_death_record(rng, td, s, k, ids, C, on))
                        p_deaths.append({"t": td, "cause": ids[k]})
                        lives -= 1
                        invuln_until = t + cfg.invuln_s
                        if lives == 0:
                            t_end = td
                            break
                # Kills of shootable clusters.
                nk = rng.binomial(n, p_kill)
                for i in np.flatnonzero(nk):
                    for _ in range(int(nk[i])):
                        te = tt()
                        van = [{"cluster": ids[i],
                                "shot_overlap": bool(rng.uniform() < KILL_SHOT_OVERLAP_P)}]
                        if rng.uniform() < BULLET_CANCEL_P:
                            for j in np.flatnonzero(on & bullets):
                                van.append({"cluster": ids[j], "shot_overlap":
                                            bool(rng.uniform() < STRAY_SHOT_OVERLAP_P)})
                        for j in np.flatnonzero(on & decoys):
                            if rng.uniform() < DECOY_VANISH_P:
                                van.append({"cluster": ids[j], "shot_overlap": False})
                        score_events.append({"t": te, "delta": C[i]["score"],
                                             "vanished": _dedupe_sorted(van)})
                        p_kills.append({"t": te, "cluster": ids[i], "by_shot": True,
                                        "score": C[i]["score"]})
                # Pickups collected.
                nc = rng.binomial(n, np.where(pickup, PICKUP_COLLECT_P, 0.0))
                for i in np.flatnonzero(nc):
                    for _ in range(int(nc[i])):
                        te = tt()
                        contacts.append({"t": te, "cluster": ids[i], "vanished": True})
                        p_collects.append({"t": te, "cluster": ids[i], "life_lost": False})
                        if C[i]["score"] and rng.uniform() < PICKUP_SCORES_P:
                            score_events.append({"t": te, "delta": C[i]["score"], "vanished": [
                                {"cluster": ids[i], "shot_overlap":
                                 bool(rng.uniform() < PICKUP_SHOT_OVERLAP_P)}]})
                # Contacts with harmless things (flying over ground units, through decoys).
                nh = rng.binomial(n, np.where(harmless_touch, HARMLESS_CONTACT_P, 0.0))
                for i in np.flatnonzero(nh):
                    contacts.append({"t": tt(), "cluster": ids[i], "vanished": False})
            else:
                t0 += cfg.stage_s
                continue
            break
        else:
            cleared = True
            t_end = float(t0)
        key = lambda e: (e["t"], e.get("cluster", ""))  # noqa: E731
        total += exposure
        attempts.append({
            "exposure": {ids[i]: int(exposure[i]) for i in range(len(ids))},
            "summary": {
                "attempt": a + 1,
                "stage_reached": stage_reached,
                "survival_s": _r(t_end),
                "cleared": cleared,
                "deaths": sorted(deaths, key=key),
                "score_events": sorted(score_events, key=key),
                "contacts": sorted(contacts, key=key),
            },
            "privileged": {
                "deaths": sorted(p_deaths, key=key),
                "kills": sorted(p_kills, key=key),
                "collects": sorted(p_collects, key=key),
            },
        })
    return {"tier": "S", "game_id": game["game_id"], "seed": game["seed"],
            "cluster_ids": ids,
            "exposure": {ids[i]: int(total[i]) for i in range(len(ids))},
            "attempts": attempts}


def _dedupe_sorted(van: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for v in van:
        if v["cluster"] not in seen:
            seen[v["cluster"]] = v
    return [seen[c] for c in sorted(seen, key=lambda s: int(s[1:]))]


def _death_record(rng: np.random.Generator, t: float, stage: int, k: int, ids: List[str],
                  C: List[Dict[str, Any]], on: np.ndarray) -> Dict[str, Any]:
    """The observable record of a death caused by cluster ``k``."""
    killer_overlaps = rng.uniform() < OVERLAP_KILLER_P
    near = [{"cluster": ids[k],
             "dist": _r(rng.uniform(0, 6) if killer_overlaps else rng.uniform(6, 20), 1),
             "closing": _r(rng.uniform(60, 300), 1)}]
    others = [int(j) for j in np.flatnonzero(on) if j != k and rng.uniform() < C[j]["near_p"]]
    others = others[:NEAR_MAX - 1]
    for j in others:
        near.append({"cluster": ids[j], "dist": _r(rng.uniform(8, NEAR_RADIUS), 1),
                     "closing": _r(rng.uniform(-100, 150), 1)})
    if killer_overlaps:
        overlap = ids[k]
    elif others and rng.uniform() >= OVERLAP_NONE_P:
        j = others[int(rng.integers(len(others)))]
        overlap = ids[j]
        for e in near:
            if e["cluster"] == overlap:
                e["dist"] = _r(rng.uniform(0, 6), 1)
    else:
        overlap = None
    near.sort(key=lambda e: (e["dist"], e["cluster"]))
    return {"t": t, "stage": stage, "near": near, "overlap": overlap}


def descriptors(game: Dict[str, Any], history: Dict[str, Any], k: int) -> Dict[str, Any]:
    """The writer's descriptors after attempt ``k`` (0 for the zero-attempt probe): the base
    descriptor plus ``frequency``, the cluster's on-screen frames over attempts 1..k."""
    out = {}
    for cid, c in game["clusters"].items():
        d = dict(c["descriptor"])
        d["frequency"] = sum(att["exposure"][cid] for att in history["attempts"][:k])
        out[cid] = d
    return out
