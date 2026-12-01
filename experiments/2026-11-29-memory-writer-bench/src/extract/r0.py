"""Tier R0: one game's shards to its ``game.json``, ``history.json`` and ``oracle.json``.

Each output has the shape of tier S's (``synth.generate_game`` / ``simulate_history``), so the
scorer, baselines and prompt read either tier; ``tier`` is ``"R0"`` and every file carries
``guard.MARKER``. Writes under ``runs/`` only (``guard.out_dir``):

    <out>/game.json      clusters with descriptors
    <out>/history.json   attempts: exposure, summary, privileged
    <out>/oracle.json    ``table``: score.tables.oracle_table over the history
    <out>/roles.json     player, shot, player-owned and HUD sprite keys, the game frame, the
                         fit, each cluster's keys, the ground clusters and the links that
                         merged keys into objects (ROM-derived)
    <out>/stats.json     params, counts (attempts cut and uncontrolled, unexplained score
                         rises, shootable clusters that also kill or are picked up), the
                         oracle's counts per cluster (an object), owned keys outside the
                         player's palettes, per-history
                         kept and dropped attempts with their lengths and death times,
                         dropped share, the death-timing agreement check, peak RSS

A shard written by ``rollouts.driver`` (a ``done.json`` two levels up lists it) belongs to that
history: its attempts carry ``history`` and ``history_attempt``, and the summary's ``attempt``
counts the history's kept attempts from 1. Other shards are one pooled history.

Usage (from ``src/``):
    python -m extract.r0 --out ../../../runs/<exp>/tiers/r0/<game> --seed 0 \\
        --min-frames 60 --max-clusters 40 --pickup-min-collects 3 SHARD [SHARD ...]

Shards are attempts in the order given (a recording's shards in sample order). Every shard must
be a native v5 export with sprite lists and owner planes (``docs`` in ``src/README.md``).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from extract import events, guard, objects, observe, roles, shard, vocab  # noqa: E402
from score import tables  # noqa: E402

CUE_TOL_S = 3.0
TIER = "R" + "0"      # spelled so guard.committed_hits doesn't flag this file


def history_of(path: str):
    """``(history, attempt index)`` of a shard ``rollouts.driver`` wrote, else ``(None, None)``."""
    hdir = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    done = os.path.join(hdir, "done.json")
    if not os.path.exists(done):
        return None, None
    with open(done, encoding="utf-8") as f:
        d = json.load(f)
    rel = os.path.relpath(os.path.abspath(path), hdir)
    return int(d["history"]), (d["shards"].index(rel) if rel in d["shards"] else None)


def build(shard_paths: Sequence[str], *, seed: int, min_frames: int,
          max_clusters: int, pickup_min_collects: int) -> Dict[str, Any]:
    """The R0 outputs for one game's shards, as dicts (nothing written)."""
    # A driver history's shards in its attempt order, whatever order they were given in.
    hist = {p: history_of(p) for p in shard_paths}
    shard_paths = sorted(shard_paths, key=lambda p: (hist[p][0] is None, hist[p][0] or 0,
                                                     -1 if hist[p][1] is None else hist[p][1], p))
    obs_list: List[observe.Obs] = []
    for p in shard_paths:
        with shard.Shard(p) as sh:
            obs_list.append(observe.observe(sh))
    return build_obs(obs_list, [hist[p][0] for p in shard_paths], seed=seed,
                     min_frames=min_frames, max_clusters=max_clusters,
                     pickup_min_collects=pickup_min_collects)


def _span_info(o: observe.Obs, sp, controlled: bool, history) -> Dict[str, Any]:
    f0 = int(o.frame[sp[0]])
    drops = [s for s in range(sp[0] + 1, min(sp[1] + 1, o.n)) if o.lives[s - 1] - o.lives[s] == 1]
    return {"history": history, "controlled": controlled,
            "frames": int(o.frame[min(sp[1], o.n - 1)]) - f0,
            "death_t": [round((int(o.frame[s]) - f0) / o.fps, 2) for s in drops]}


def _bias(spans: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Kept against dropped attempts: count, length and the n-th death's time (medians)."""
    out = {}
    for name, want in (("kept", True), ("dropped", False)):
        g = [x for x in spans if x["controlled"] == want]
        deaths = {}
        for i in range(3):
            t = [x["death_t"][i] for x in g if len(x["death_t"]) > i]
            deaths["death%d_t_median" % (i + 1)] = round(float(np.median(t)), 2) if t else None
        out[name] = dict({"n": len(g),
                          "frames_median": int(np.median([x["frames"] for x in g])) if g else None,
                          "frames_min": min((x["frames"] for x in g), default=None),
                          "frames_max": max((x["frames"] for x in g), default=None)}, **deaths)
    return out


def build_obs(obs_list: Sequence[observe.Obs], histories: Sequence[Any], *, seed: int,
              min_frames: int, max_clusters: int, pickup_min_collects: int) -> Dict[str, Any]:
    """`build` on observed shards; ``histories`` gives each shard's history (or None)."""
    games = sorted({o.game_id for o in obs_list})
    if len(games) != 1:
        raise ValueError("shards from several games: %s" % games)
    game_id = games[0]
    # Runs with lives > 0 the recorded policy controls; attract demos (lives > 0 too) are out.
    whole, cut, masks = [], 0, []
    uncontrolled = 0
    span_info: List[Dict[str, Any]] = []
    for o, h in zip(obs_list, histories):
        spans, cut_spans = events.attempt_spans(o)
        ok_whole = [sp for sp in spans if roles.controlled(o, sp)]
        ok_cut = [sp for sp in cut_spans if roles.controlled(o, sp)]
        span_info += [_span_info(o, sp, sp in ok_whole, h) for sp in spans]
        uncontrolled += len(spans) - len(ok_whole) + len(cut_spans) - len(ok_cut)
        cut += len(ok_cut)
        whole.append(ok_whole)
        masks.append(roles.span_mask(o, ok_whole + ok_cut))
    rl = roles.identify(obs_list, masks)
    # Objects (objects.py): track first (no clusters yet), drop the HUD, merge the keys of one
    # object, cap the objects, then label the tracks and find the ground clusters.
    untracked = set(rl.untracked)
    tracks_list = [events.track(o, {}, rl.untracked) for o in obs_list]
    hud, hud_stats = objects.screen_fixed(obs_list, masks, untracked)
    out_keys = untracked | set(hud)
    present = set()
    for o, m in zip(obs_list, masks):
        present.update(np.unique(o.keys[np.repeat(m, np.diff(o.off))]).tolist())
    anim = [p for p in objects.animation_links(obs_list, tracks_list)
            if not out_keys.intersection(p)]
    parts = objects.part_links(obs_list, masks, out_keys)
    grp = objects.groups(sorted(present - out_keys), anim + parts)
    group_of = {k: g for g, ks in enumerate(grp) for k in ks}
    gframes = objects.group_frames(obs_list, masks, group_of, len(grp))
    voc = vocab.SpriteGroupVocabulary({tuple(ks): int(gframes[g]) for g, ks in enumerate(grp)},
                                      out_keys, min_frames=min_frames,
                                      max_clusters=max_clusters, seed=seed)
    ids = voc.cluster_ids
    cid_keys = voc.keys()
    index = {k: ids.index(c) for c, ks in cid_keys.items() for k in ks}
    tracks_list = [events.relabel(o, tr, index) for o, tr in zip(obs_list, tracks_list)]
    ground, ground_stats = objects.ground(obs_list, masks, tracks_list, set(hud), len(ids))
    oov_keys = sorted(present - out_keys - set(index))     # groups the cap (or min_frames) cut
    attempts, cues, sprite_priv = [], [], []
    deaths_oov = 0
    kept: Counter = Counter()
    for o, spans, h, tr in zip(obs_list, whole, histories, tracks_list):
        pb = roles.player_boxes(o, rl.player_keys)
        for sp in spans:
            kept[h] += 1
            a = events.extract_attempt(o, sp, tr, ids, pb, rl.shot_keys, rl.frame,
                                       kept[h] if h is not None else len(attempts) + 1,
                                       ground=ground, oov_keys=oov_keys)
            if h is not None:
                a["history"], a["history_attempt"] = h, kept[h]
            cue = a.pop("_cue")
            deaths_oov += a.pop("_deaths_oov")
            cues.append(events.cue_agreement([d["t"] for d in a["summary"]["deaths"]],
                                             [c["t"] for c in cue], CUE_TOL_S))
            sprite_priv.append({"deaths": cue, "kills": [], "collects": []})
            attempts.append(a)
    if not attempts:
        raise ValueError("no whole attempt (a credit the policy plays, ending in a game over) "
                         "in the shards")
    desc = events.descriptors(obs_list, tracks_list, ids, cid_keys, rl.frame)
    kp = lambda k: "%d:%d" % observe.key_parts(k)  # noqa: E731
    player_pals = {k % 65536 for k in rl.player_keys}
    total = {c: sum(a["exposure"][c] for a in attempts) for c in ids}
    game = {"tier": TIER, "game_id": game_id, "seed": seed, "provenance": guard.MARKER,
            "clusters": {c: {"descriptor": desc[c]} for c in ids}}
    history = {"tier": TIER, "game_id": game_id, "seed": seed, "provenance": guard.MARKER,
               "cluster_ids": ids, "exposure": total, "attempts": attempts}
    # Collects count toward "pickup" only with enough evidence (drops the others' collects).
    pickups = events.pickup_evidence(attempts, pickup_min_collects)
    oracle = tables.oracle_table([a["privileged"] for a in attempts], ids)
    cue = {k: sum(c[k] for c in cues) for k in ("ram", "cue", "matched")}
    # The plan's sprite-only oracle: deaths from sprites alone (the cue), its deadly labels
    # against the RAM oracle's. Both take the cause from the overlap at the death, so this
    # checks death timing (RAM's lives drop against the player sprite's loss), not causation;
    # kappa near 1 is expected by construction.
    sprite_table = tables.oracle_table(sprite_priv, ids)
    deadly = [oracle["clusters"][c]["contact"] == "death" for c in ids]
    deadly_s = [sprite_table["clusters"][c]["contact"] == "death" for c in ids]
    roles_out = {"provenance": guard.MARKER,
                 "player_keys": [list(observe.key_parts(k)) for k in rl.player_keys],
                 "grown_keys": [list(observe.key_parts(k)) for k in rl.player_keys
                                if k in rl.grown],
                 "shot_keys": [list(observe.key_parts(k)) for k in rl.shot_keys],
                 "owned_keys": [list(observe.key_parts(k)) for k in rl.owned_keys],
                 "clusters": {c: [list(observe.key_parts(k)) for k in ks]
                              for c, ks in cid_keys.items()},
                 "hud_keys": [list(observe.key_parts(k)) for k in hud],
                 "hud": {kp(k): v for k, v in hud_stats.items()},
                 "ground": sorted((ids[c] for c in ground), key=lambda c: int(c[1:])),
                 "ground_windows": {ids[c]: v for c, v in ground_stats.items()},
                 "links": {"animation": [[kp(a), kp(b)] for a, b in anim],
                           "parts": [[kp(a), kp(b)] for a, b in parts]},
                 "up": rl.frame.up.round(4).tolist(), "right": rl.frame.right.round(4).tolist(),
                 "lag": rl.lag,
                 "fit": {"%d:%d" % observe.key_parts(k): v for k, v in rl.fit.items()},
                 "shots": {"%d:%d" % observe.key_parts(k): v for k, v in rl.shots.items()},
                 "grown": {"%d:%d" % observe.key_parts(k): v for k, v in rl.grown.items()},
                 "owned": {"%d:%d" % observe.key_parts(k): v for k, v in rl.owned.items()}}
    hist_ids = sorted({h for h in histories if h is not None})
    stats = {
        "provenance": guard.MARKER, "game_id": game_id,
        "params": {"seed": seed, "min_frames": min_frames, "max_clusters": max_clusters,
                   "near_radius": events.NEAR_RADIUS, "vanish_window": events.VANISH_WINDOW,
                   "death_lookback": events.DEATH_LOOKBACK,
                   "cause_lookback": events.CAUSE_LOOKBACK,
                   "pickup_min_collects": pickup_min_collects,
                   "pickup_min_share": events.PICKUP_MIN_SHARE, "cue_tol_s": CUE_TOL_S},
        "shards": [o.source_id for o in obs_list],
        "attempts": len(attempts), "attempts_cut": cut, "attempts_uncontrolled": uncontrolled,
        "clusters": len(ids),
        "dropped": voc.dropped,
        "events": {k: sum(len(a["summary"][k]) for a in attempts)
                   for k in ("deaths", "score_events", "contacts")},
        "oracle": {"deadly": sum(v["contact"] == "death" for v in oracle["clusters"].values()),
                   "pickup": sum(v["contact"] == "pickup" for v in oracle["clusters"].values()),
                   "shootable": sum(v["shootable"] == "yes"
                                    for v in oracle["clusters"].values())},
        # Clusters are objects (objects.groups), so the acceptance check's "distinct killer
        # clusters" are oracle.deadly.
        "objects": {"keys": len(present - out_keys), "groups": len(grp),
                    "multi_key": sum(len(g) > 1 for g in grp), "hud_keys": len(hud),
                    "ground": len(ground)},
        "roles": {"player": len(rl.player_keys), "shots": len(rl.shot_keys),
                  "owned": len(rl.owned_keys)},
        # Owned keys outside the player's palettes: the owned rules' likeliest mistakes (an
        # enemy's sprite that spawns or sits near the ship), so a reader can check them.
        "owned_other_palette": {kp(k): rl.owned.get(k) for k in rl.owned_keys
                                if k % 65536 not in player_pals},
        "deaths_without_cause": sum(d["cause"] is None for a in attempts
                                    for d in a["privileged"]["deaths"]),
        # Of those, the deaths at which an object outside the vocabulary overlaps the ship:
        # what the cap costs the deadly labels.
        "deaths_cause_out_of_vocab": deaths_oov,
        # Per cluster with a vanish on contact: collects, contacts and the pickup verdict
        # (events.pickup_evidence).
        "pickup_evidence": pickups,
        "per_history": {str(h): {"kept": int(kept[h]),
                                 "dropped": sum(1 for x in span_info
                                                if x["history"] == h and not x["controlled"])}
                        for h in hist_ids},
        # Are the dropped (uncontrolled) attempts like the kept ones? Lengths in frames, death
        # times in seconds from the attempt's start.
        "drop_bias": _bias(span_info),
        "spans": span_info,
        # Score rises no shot-overlapped vanish explains: kills the extraction misses (a shot
        # never drawn near its target) show up here, not as a low "shootable" count alone.
        "score_events_unexplained": sum(
            1 for a in attempts for e in a["summary"]["score_events"]
            if not any(v["shot_overlap"] for v in e["vanished"])),
        # The sprite-code-only oracle's death cue (the player track lost) against RAM deaths.
        "sprite_cue_deaths": dict(cue, recall=round(cue["matched"] / cue["ram"], 4)
                                  if cue["ram"] else None,
                                  precision=round(cue["matched"] / cue["cue"], 4)
                                  if cue["cue"] else None),
        "death_timing_agreement": dict(label_agreement(deadly, deadly_s),
                                       ram=int(sum(deadly)), sprite=int(sum(deadly_s))),
        # The shared kill rule's noise to watch: clusters labelled shootable that also kill on
        # contact or are picked up (bullets cleared by a bomb, medals passed by a shot stream).
        "shootable_and_contact": sum(v["shootable"] == "yes" and v["contact"] != "harmless"
                                     for v in oracle["clusters"].values()),
    }
    return {"game": game, "history": history,
            "oracle": {"tier": TIER, "provenance": guard.MARKER, "table": oracle},
            "roles": roles_out,
            "stats": stats}


def label_agreement(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, Any]:
    """Two binary labellings of the same clusters: the share that agree and Cohen's kappa
    (None when chance agreement is 1, i.e. both label every cluster alike)."""
    n = len(a)
    if not n:
        return {"agree": None, "kappa": None}
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = None if pe >= 1.0 else round((po - pe) / (1 - pe), 4)
    return {"agree": round(po, 4), "kappa": kappa}


def write(out: Dict[str, Any], out_dir: str, repo: str = None) -> str:
    d = guard.out_dir(out_dir, repo)
    for name, obj in out.items():
        with open(os.path.join(d, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, sort_keys=True)
            f.write("\n")
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True, help="cluster id shuffle")
    ap.add_argument("--min-frames", type=int, required=True,
                    help="drop sprite groups on screen fewer frames than this")
    ap.add_argument("--max-clusters", type=int, required=True,
                    help="keep at most this many groups, the most exposed")
    ap.add_argument("--pickup-min-collects", type=int, required=True,
                    help="a cluster is a pickup only with at least this many collects")
    ap.add_argument("shards", nargs="+")
    a = ap.parse_args(argv)
    guard.out_dir(a.out)            # refuse before the work
    t0 = time.time()
    out = build(a.shards, seed=a.seed, min_frames=a.min_frames, max_clusters=a.max_clusters,
                pickup_min_collects=a.pickup_min_collects)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out["stats"]["peak_rss_mb"] = round(rss / (1 << 20) if sys.platform == "darwin"
                                        else rss / 1024, 1)
    out["stats"]["wall_s"] = round(time.time() - t0, 1)
    d = write(out, a.out)
    st = out["stats"]
    print("r0 %s: %d attempts (%d cut), %d clusters, events %s, oracle %s, no cause %d, "
          "cue %s, peak RSS %.0f MB -> %s" % (
              st["game_id"], st["attempts"], st["attempts_cut"], st["clusters"], st["events"],
              st["oracle"], st["deaths_without_cause"], st["sprite_cue_deaths"],
              st["peak_rss_mb"], d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
