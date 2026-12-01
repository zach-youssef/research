"""Pass 2: attempts, their observable summaries (tier S's format) and the RAM-side oracle events.

An attempt is one credit: a run of samples with ``lives`` > 0 that ends in a game over
(``lives`` reaching 0) and that the recorded inputs drive (``roles.controlled``; an attract
demo sets lives too). Samples with ``lives`` == 0 (continue and game-over screens) belong to no
attempt; a run the recording cuts off before its game over is dropped and counted
(``prompt.render_summary`` reports every attempt as "lost all lives").

Sprites are tracked as objects (``track``): one thing on screen across its animation frames
(several keys) and through a few frames out of sight. A vanish is an object gone for good away
from the screen edge. ``t`` is seconds since
the attempt's first sample; ``stage`` counts from 1 at the attempt's start (Gunbird's and
Strikers 1945's stage counters persist across games).

Summary records, as ``synth/generate.py`` writes them (``prompt.RECORD_KEYS``):

- **deaths**: a lives decrement by one (a larger drop is a reset, no death). RAM lags the hit
  (the explosion plays first), so the death's moment is the player's last tracked sample in
  the ``DEATH_LOOKBACK`` frames before it. ``near`` lists clusters within ``NEAR_RADIUS`` px
  (box edge to box edge) then, with their closing speed (px/s, positive approaching);
  ``overlap`` is the cause (``_overlap_cause``): of the overlapping clusters that aren't
  ground (``objects.ground``), the one with the largest share of its own box inside the
  player's, or None. When no cluster overlaps at that sample, the up to ``CAUSE_LOOKBACK``
  samples before it with a player box are tried, latest first: a game can remove the bullet
  on the hit frame and keep drawing the ship (Strikers 1945 does, for about 50 frames before
  a mid-credit lives drop). HUD sprites have no cluster (``objects.screen_fixed``).
- **score_events**: a score increase; ``vanished`` lists the cluster instances that vanished
  in the ``VANISH_WINDOW`` frames up to it, with ``shot_overlap`` when a player shot's box
  (stretched ``SHOT_REACH_PX`` along up) overlapped it within ``VANISH_WINDOW`` frames before
  it vanished (the plan's C rule: the killing hit's shot can go first).
- **contacts**: the start of each overlap between the player and an object that isn't at a
  death (``prompt``: "contacts without a death"); ``vanished`` when the object vanished while
  overlapping. A vanished contact is credited to the cluster shown last (the collect's, so the
  summary and the oracle name one cluster for a pickup), any other to the one shown at its
  start.

Privileged events (``score.tables.oracle_table``'s input), from RAM outcomes plus boxes; RAM is
never a policy input (the plan, "W6"):

- deaths ``{t, cause}``: cause is the death's ``overlap``; RAM names no killer, so this is R0's
  label noise (``src/README.md``, "Caveats");
- kills ``{t, cluster, by_shot, score, hits}``: each instance in a score event's ``vanished``
  with ``shot_overlap``; ``hits`` = the shot-overlap episodes it had before vanishing;
- collects ``{t, cluster, life_lost}``: a contact whose object vanished on contact (credited
  to the cluster it showed last, as its contact is; never a ground cluster), unless a shot
  overlapped it within ``VANISH_WINDOW`` frames before it vanished or it vanished within
  ``VANISH_WINDOW`` frames before a score rise (an enemy shot point-blank, or the debris of
  a kill); ``life_lost`` when lives dropped within ``COLLECT_LIFE_WINDOW`` frames.
  ``pickup_evidence`` then keeps a cluster's collects only with enough of them.

``_cue`` is the sprite-only oracle's deaths ``{t, cause}``: the player track lost for
``CUE_GONE_FRAMES``, cause the cluster overlapping its last box (with the same lookback).
``_deaths_oov`` counts the deaths with no cause at which a sprite of ``oov_keys`` (objects
the vocabulary's cap dropped) overlaps the player. It shares the overlap rule
with the RAM oracle, so ``r0``'s ``death_timing_agreement`` checks death timing, not
causation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .observe import Obs
from .roles import Frame, centers

NEAR_RADIUS = 48.0          # px, as tier S (synth.generate.NEAR_RADIUS)
NEAR_MAX = 6
DEATH_LOOKBACK = 120        # frames before a lives decrement searched for the player
CAUSE_LOOKBACK = 3          # earlier player samples tried for a cause when the death's has none
VANISH_WINDOW = 10          # frames: a vanish this close before a score delta counts, and a
                            # shot overlap this close before a vanish makes it a shot's
SHOT_REACH_PX = 8           # shot boxes stretched along up: a hit tested before drawing
COLLECT_LIFE_WINDOW = 30    # frames after a collect in which a lives drop marks life_lost
PICKUP_MIN_SHARE = 0.5      # a cluster's collects count (pickup) when at least this share of
                            # its vanishing contacts (and at least pickup_evidence's min_collects)
TRACK_PX_PER_FRAME = 12.0   # association radius per frame of gap
HOLD_FRAMES = 4             # an object unseen this long (blinking, covered) can still return
ANIM_SIZE_PX = 4            # across keys (an animation frame): sizes within this many px ...
ANIM_SIZE_SHARE = 0.25      # ... or this share of the old size, and the same palette or code
EDGE_PX = 8                 # a box this close to the screen edge left the screen, didn't vanish
CUE_GONE_FRAMES = 30        # sprite-only death cue: the player track lost this long


def _r(x: float, nd: int = 2) -> float:
    return float(round(float(x), nd))


def overlaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Box ``a`` (x, y, w, h) against boxes ``b[n, 4]``: the intersection area (0 if apart)."""
    ix = np.minimum(a[0] + a[2], b[:, 0] + b[:, 2]) - np.maximum(a[0], b[:, 0])
    iy = np.minimum(a[1] + a[3], b[:, 1] + b[:, 3]) - np.maximum(a[1], b[:, 1])
    return np.maximum(ix, 0) * np.maximum(iy, 0)


def edge_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dx = np.maximum(0, np.maximum(a[0] - (b[:, 0] + b[:, 2]), b[:, 0] - (a[0] + a[2])))
    dy = np.maximum(0, np.maximum(a[1] - (b[:, 1] + b[:, 3]), b[:, 1] - (a[1] + a[3])))
    return np.hypot(dx, dy)


@dataclass
class Tracks:
    """Per sprite entry of an ``Obs`` (aligned with ``obs.keys``): its cluster index (-1 for
    sprites outside the vocabulary) and its object id (-1 for untracked player and shot
    sprites). An object is one thing on screen across animation frames: it can span keys."""
    cluster: np.ndarray
    inst: np.ndarray
    inst_cluster: np.ndarray      # object -> cluster index of its last in-vocabulary entry, or -1
    inst_first: np.ndarray        # object -> first sample
    inst_last: np.ndarray         # object -> last sample
    inst_vanished: np.ndarray     # bool: vanished (not left the screen, not cut by the end)


def _greedy(d: np.ndarray, ok: np.ndarray) -> List[Tuple[int, int]]:
    """Pairs ``(row, col)`` of ``d`` where ``ok``, nearest first, each row and col once."""
    rows, cols = np.nonzero(ok)
    out, used_r, used_c = [], set(), set()
    for k in np.argsort(d[rows, cols], kind="stable"):
        r, c = int(rows[k]), int(cols[k])
        if r not in used_r and c not in used_c:
            used_r.add(r)
            used_c.add(c)
            out.append((r, c))
    return out


def track(obs: Obs, cluster_index: Dict[int, int], untracked: Sequence[int]) -> Tracks:
    """Objects across samples: nearest-neighbour association, first within a key, then across
    keys of the same palette or the same code and about the same size (an animation frame or a
    hit flash changing in place). Clusters come from ``cluster_index`` (``{}``: none yet;
    ``relabel`` sets them later).
    An object unseen for up to ``HOLD_FRAMES`` (blinking, covered to 0 px) is picked up again.
    Sprites of ``untracked`` keys (the player's and its shots) get no object."""
    W, H = obs.screen
    cl = np.array([cluster_index.get(int(k), -1) for k in obs.keys], dtype=np.int64)
    skip = np.isin(obs.keys, np.array(sorted(untracked), dtype=np.int64))
    inst = np.full(len(obs.keys), -1, dtype=np.int64)
    first: List[int] = []
    last: List[int] = []
    icl: List[int] = []
    last_box: List[np.ndarray] = []
    # Live objects: id, key, last centre, last size, last frame.
    l_id = np.zeros(0, np.int64)
    l_key = np.zeros(0, np.int64)
    l_c = np.zeros((0, 2))
    l_wh = np.zeros((0, 2))
    l_f = np.zeros(0, np.int64)
    for s in range(obs.n):
        a, b = obs.off[s], obs.off[s + 1]
        f = int(obs.frame[s])
        keep = l_f >= f - HOLD_FRAMES - 1
        l_id, l_key, l_c, l_wh, l_f = l_id[keep], l_key[keep], l_c[keep], l_wh[keep], l_f[keep]
        js = np.flatnonzero(~skip[a:b])
        keys = obs.keys[a:b][js]
        bx = obs.boxes[a:b][js].astype(np.float64)
        c = centers(bx)
        wh = bx[:, 2:4]
        got = np.full(len(js), -1, dtype=np.int64)
        if len(js) and len(l_id):
            d = np.hypot(c[:, None, 0] - l_c[None, :, 0], c[:, None, 1] - l_c[None, :, 1])
            near = d <= TRACK_PX_PER_FRAME * (f - l_f)[None, :]
            for r, k in _greedy(d, near & (keys[:, None] == l_key[None, :])):
                got[r] = k
            free_r = got < 0
            free_c = np.ones(len(l_id), dtype=bool)
            free_c[got[got >= 0]] = False
            size_ok = (np.abs(wh[:, None, :] - l_wh[None, :, :])
                       <= np.maximum(ANIM_SIZE_PX, ANIM_SIZE_SHARE * l_wh[None, :, :])).all(axis=2)
            # An animation frame (another code, same palette) or a hit flash (the same code in
            # another palette).
            kin = (((keys[:, None] % 65536) == (l_key[None, :] % 65536))
                   | ((keys[:, None] // 65536) == (l_key[None, :] // 65536)))
            for r, k in _greedy(d, near & size_ok & kin & free_r[:, None] & free_c[None, :]):
                got[r] = k
        n_id, n_key, n_c, n_wh, n_f = [], [], [], [], []
        matched = set()
        for r, j in enumerate(js):
            if got[r] >= 0:
                o = int(l_id[got[r]])
                matched.add(int(got[r]))
            else:
                o = len(first)
                first.append(s)
                last.append(s)
                icl.append(-1)
                last_box.append(None)
            inst[a + j] = o
            last[o] = s
            last_box[o] = obs.boxes[a + j]
            if cl[a + j] >= 0:
                icl[o] = int(cl[a + j])
            n_id.append(o)
            n_key.append(int(keys[r]))
            n_c.append(c[r])
            n_wh.append(wh[r])
            n_f.append(f)
        held = np.array([k for k in range(len(l_id)) if k not in matched], dtype=np.int64)
        l_id = np.concatenate([np.array(n_id, np.int64), l_id[held]])
        l_key = np.concatenate([np.array(n_key, np.int64), l_key[held]])
        l_c = np.concatenate([np.array(n_c).reshape(-1, 2), l_c[held]])
        l_wh = np.concatenate([np.array(n_wh).reshape(-1, 2), l_wh[held]])
        l_f = np.concatenate([np.array(n_f, np.int64), l_f[held]])
    last_a = np.array(last, dtype=np.int64)
    vanished = np.zeros(len(first), dtype=bool)
    # Vanished: gone for good before the shard's end (by more than the hold) with its last box
    # inside the screen by EDGE_PX.
    end = int(obs.frame[obs.n - 1]) if obs.n else 0
    for o in range(len(first)):
        if int(obs.frame[last_a[o]]) + HOLD_FRAMES >= end:
            continue
        x, y, w, h = last_box[o]
        vanished[o] = (x >= EDGE_PX and y >= EDGE_PX and x + w <= W - EDGE_PX
                       and y + h <= H - EDGE_PX)
    return Tracks(cluster=cl, inst=inst, inst_cluster=np.array(icl, dtype=np.int64),
                  inst_first=np.array(first, dtype=np.int64), inst_last=last_a,
                  inst_vanished=vanished)


def relabel(obs: Obs, tracks: Tracks, cluster_index: Dict[int, int]) -> Tracks:
    """``tracks`` with clusters from ``cluster_index`` (sprite key -> cluster index); objects
    keep their ids, so tracking doesn't depend on the vocabulary."""
    cl = np.array([cluster_index.get(int(k), -1) for k in obs.keys], dtype=np.int64)
    icl = np.full(len(tracks.inst_first), -1, dtype=np.int64)
    e = np.flatnonzero((cl >= 0) & (tracks.inst >= 0))[::-1]   # entries in sample order
    u, first = np.unique(tracks.inst[e], return_index=True)    # each object's last one
    icl[u] = cl[e[first]]
    return Tracks(cluster=cl, inst=tracks.inst, inst_cluster=icl, inst_first=tracks.inst_first,
                  inst_last=tracks.inst_last, inst_vanished=tracks.inst_vanished)


def attempt_spans(obs: Obs) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """``[(start, end)]`` sample spans of the runs with lives > 0: those ending in a game over
    (``end`` = the first lives-0 sample) and those the recording cuts off (``end`` = ``n``).
    Whether the recorded policy controls a run (not an attract demo) is ``roles.controlled``."""
    alive = obs.lives > 0
    spans, cut = [], []
    s = 0
    while s < obs.n:
        if not alive[s]:
            s += 1
            continue
        e = s
        while e < obs.n and alive[e]:
            e += 1
        if e < obs.n:
            spans.append((s, e))
        else:
            cut.append((s, e))
        s = e
    return spans, cut


def _box_ok(b: np.ndarray) -> bool:
    return bool(b[2] > 0)


def shot_reach(boxes: np.ndarray, frame: Frame) -> np.ndarray:
    """Shot boxes stretched ``SHOT_REACH_PX`` along game-up: a game that tests the hit before
    drawing removes the shot one step short of its target, so it is never drawn over it."""
    b = boxes.astype(np.int64).copy()
    ax = int(np.argmax(np.abs(frame.up)))
    if frame.up[ax] < 0:
        b[:, ax] -= SHOT_REACH_PX
    b[:, 2 + ax] += SHOT_REACH_PX
    return b


def extract_attempt(obs: Obs, span: Tuple[int, int], tracks: Tracks, ids: Sequence[str],
                    player: np.ndarray, shot_keys: Sequence[int], frame: Frame,
                    attempt_no: int, ground: Sequence[int] = (),
                    oov_keys: Sequence[int] = ()) -> Dict[str, Any]:
    """One attempt's ``exposure``, ``summary``, ``privileged``, the sprite-only oracle's
    deaths (``_cue``) and ``_deaths_oov``. ``ground``: cluster indices of scenery
    (``objects.ground``), never a death's cause or a pickup. ``oov_keys``: the keys of objects
    outside the vocabulary (counted, never a cause)."""
    ground = frozenset(int(c) for c in ground)
    oov = np.array(sorted(int(k) for k in oov_keys), dtype=np.int64)
    s0, s1 = span                         # samples s0..s1-1 are alive; s1 shows lives 0
    f0 = int(obs.frame[s0])
    fps = obs.fps
    t_of = lambda s: _r((int(obs.frame[s]) - f0) / fps)  # noqa: E731
    gaps = np.diff(obs.frame[s0:s1 + 1]).astype(np.int64)
    shot_set = np.array(sorted(shot_keys), dtype=np.int64)
    n_cl = len(ids)
    exposure = np.zeros(n_cl, dtype=np.int64)
    # Per object: shot-overlap episodes, and the frame of its last overlap with a shot.
    hits: Counter = Counter()
    under_shot_prev: set = set()
    shot_frame: Dict[int, int] = {}
    for s in range(s0, s1):
        a, b = obs.off[s], obs.off[s + 1]
        cls = tracks.cluster[a:b]
        on = np.unique(cls[cls >= 0])
        exposure[on] += int(gaps[s - s0])
        sb = shot_reach(obs.boxes[a:b][np.isin(obs.keys[a:b], shot_set)], frame)
        now = set()
        for j in range(a, b):
            i = int(tracks.inst[j])
            if i < 0 or not len(sb):
                continue
            if (overlaps(obs.boxes[j], sb) > 0).any():
                now.add(i)
        for i in now - under_shot_prev:
            hits[i] += 1
        for i in now:
            shot_frame[i] = int(obs.frame[s])
        under_shot_prev = now

    lives = obs.lives
    # A death takes one life; a larger drop is a reset (a demo ending, a new credit), no death.
    drops = [s for s in range(s0 + 1, s1 + 1) if lives[s - 1] - lives[s] == 1]

    def at(s: int):
        a, b = obs.off[s], obs.off[s + 1]
        return obs.boxes[a:b], tracks.cluster[a:b], tracks.inst[a:b]

    def cluster_dists(pb: np.ndarray, s: int) -> Dict[int, Tuple[float, float, float, float]]:
        """cluster index -> (min edge distance, max overlap area, min centre distance, the
        largest share of a sprite's own box inside the player's) at sample ``s``."""
        bx, cl, _ = at(s)
        m = cl >= 0
        out: Dict[int, Tuple[float, float, float, float]] = {}
        if not m.any():
            return out
        d = edge_dist(pb, bx[m])
        ov = overlaps(pb, bx[m])
        area = np.maximum(bx[m][:, 2].astype(np.float64) * bx[m][:, 3], 1.0)
        sh = ov / area
        cd = np.hypot(*(centers(bx[m]) - centers(pb[None])[0]).T)
        for c, dd, oo, cc, ss in zip(cl[m].tolist(), d.tolist(), ov.tolist(), cd.tolist(),
                                     sh.tolist()):
            p = out.get(c)
            out[c] = ((min(dd, p[0]), max(oo, p[1]), min(cc, p[2]), max(ss, p[3])) if p
                      else (dd, oo, cc, ss))
        return out

    def cause_from(s_end: int, dn=None):
        """The cause at ``s_end`` (its ``cluster_dists`` if given), else at the latest of the
        ``CAUSE_LOOKBACK`` player samples before it that has one; the sample tried last."""
        s = s_end
        for k in range(CAUSE_LOOKBACK + 1):
            if s < s0:
                break
            if _box_ok(player[s]):
                c = _overlap_cause(dn if k == 0 and dn is not None
                                   else cluster_dists(player[s], s), ids, ground)
                if c is not None:
                    return c, s
            s -= 1
        return None, s_end

    def oov_overlap(s: int) -> bool:
        if not len(oov) or not _box_ok(player[s]):
            return False
        a, b = obs.off[s], obs.off[s + 1]
        m = np.isin(obs.keys[a:b], oov)
        return bool(m.any() and (overlaps(player[s], obs.boxes[a:b][m]) > 0).any())

    deaths_oov = 0
    deaths, p_deaths = [], []
    death_samples = set()        # from each death's moment to its lives decrement
    for sd_ram in drops:
        lo = int(obs.frame[sd_ram]) - DEATH_LOOKBACK
        sd = None
        for s in range(sd_ram - 1, s0 - 1, -1):
            if int(obs.frame[s]) < lo:
                break
            if _box_ok(player[s]):
                sd = s
                break
        # The stage before the decrement: the game-over sample may already show it reset.
        stage = int(obs.stage[sd if sd is not None else sd_ram - 1] - obs.stage[s0]) + 1
        near, overlap = [], None
        t = t_of(sd if sd is not None else sd_ram)
        if sd is not None:
            dn = cluster_dists(player[sd], sd)
            dp = {}
            if sd > s0 and _box_ok(player[sd - 1]):
                dp = cluster_dists(player[sd - 1], sd - 1)
            gap = float(obs.frame[sd] - obs.frame[sd - 1]) if sd > s0 else 1.0
            for c, (dd, _, cc, _) in dn.items():
                if dd <= NEAR_RADIUS:
                    # Closing speed from centre distances (edge distance is 0 once overlapping).
                    closing = (dp[c][2] - cc) * fps / gap if c in dp else 0.0
                    near.append({"cluster": ids[c], "dist": _r(dd, 1), "closing": _r(closing, 1)})
            near.sort(key=lambda e: (e["dist"], int(e["cluster"][1:])))
            near = near[:NEAR_MAX]
            overlap, _ = cause_from(sd, dn)
            if overlap is None and any(oov_overlap(s) for s in
                                       range(max(s0, sd - CAUSE_LOOKBACK), sd + 1)):
                deaths_oov += 1
        death_samples.update(range(sd if sd is not None else sd_ram, sd_ram + 1))
        deaths.append({"t": t, "stage": stage, "near": near, "overlap": overlap})
        p_deaths.append({"t": t, "cause": overlap})

    # Vanishes by sample, then score events.
    van_at: Dict[int, List[int]] = defaultdict(list)    # sample after the last -> objects
    for i in np.flatnonzero(tracks.inst_vanished & (tracks.inst_cluster >= 0)):
        sl = int(tracks.inst_last[i])
        if s0 <= sl < s1 - 1:
            van_at[sl + 1].append(int(i))
    score_events, p_kills = [], []
    scored: set = set()          # objects that vanished within VANISH_WINDOW before a score rise
    for s in range(s0 + 1, s1):
        delta = int(obs.score[s] - obs.score[s - 1])
        if delta <= 0:
            continue
        lo = int(obs.frame[s]) - VANISH_WINDOW
        van: Dict[str, bool] = {}
        killed: List[int] = []
        for sv in range(s, s0, -1):
            if int(obs.frame[sv]) <= lo:
                break
            for i in van_at.get(sv, []):
                scored.add(i)
                # Under a shot within VANISH_WINDOW frames before it vanished (the plan's C
                # rule): the killing hit may be drawn a few frames before the target goes.
                sf = shot_frame.get(i)
                shot = sf is not None and int(obs.frame[sv]) - sf <= VANISH_WINDOW
                cid = ids[int(tracks.inst_cluster[i])]
                van[cid] = van.get(cid, False) or shot
                if shot:
                    killed.append(i)
        t = t_of(s)
        score_events.append({"t": t, "delta": delta, "vanished": [
            {"cluster": c, "shot_overlap": van[c]} for c in sorted(van, key=lambda c: int(c[1:]))]})
        for i in sorted(set(killed)):
            p_kills.append({"t": t, "cluster": ids[int(tracks.inst_cluster[i])], "by_shot": True,
                            "score": delta, "hits": int(hits[i])})

    # Contacts: overlap episodes between the player and an instance.
    contacts, p_collects = [], []
    # An object out of sight for a few frames (blinking) stays in its episode; the episode ends
    # when it is seen apart from the player, or is gone for good.
    touching: Dict[int, List[int]] = {}    # object -> [start sample, cluster at start, last]
    for s in range(s0, s1 + 1):
        pb = player[s] if s < s1 else np.array([-1, -1, -1, -1])
        now, seen = set(), set()
        if s < s1:
            bx, cl, ins = at(s)
            seen = set(ins[ins >= 0].tolist())
            m = (ins >= 0) & (cl >= 0)
            if _box_ok(pb) and m.any():
                hit = overlaps(pb, bx[m]) > 0
                for i, c in zip(ins[m][hit].tolist(), cl[m][hit].tolist()):
                    now.add(i)
                    touching.setdefault(i, [s, c, s])[2] = s
        for i in list(touching):
            if i in now:
                continue
            start, c_start, s_last = touching[i]
            gone = int(tracks.inst_last[i]) == s_last          # never seen again
            if s < s1 and i not in seen and not gone:
                continue                    # out of sight for a few frames; it comes back
            del touching[i]
            vanished = gone and bool(tracks.inst_vanished[i]) and s_last < s1 - 1
            if any(x in death_samples for x in (start, s_last)):
                continue
            # One cluster for both records: the frame shown at the vanish for a pickup (an
            # animated item collected), the frame shown at the start otherwise.
            on_vanish = (vanished and tracks.inst_cluster[i] >= 0
                         and int(tracks.inst_cluster[i]) not in ground)
            cid = ids[int(tracks.inst_cluster[i])] if on_vanish else ids[c_start]
            contacts.append({"t": t_of(start), "cluster": cid, "vanished": vanished})
            sf = shot_frame.get(i)
            shot = sf is not None and int(obs.frame[s_last + 1]) - sf <= VANISH_WINDOW
            if on_vanish and not shot and i not in scored:
                fl = int(obs.frame[s_last + 1])
                lost = any(int(obs.frame[d]) - fl <= COLLECT_LIFE_WINDOW
                           and int(obs.frame[d]) >= fl for d in drops)
                p_collects.append({"t": t_of(s_last + 1), "cluster": cid, "life_lost": lost})

    # The sprite-only oracle's deaths: the player track lost for CUE_GONE_FRAMES after being
    # present; the cause is the cluster overlapping the player's last box before the loss.
    cue_starts = []
    gone_since: Optional[int] = None
    seen = False
    for s in range(s0, s1):
        if _box_ok(player[s]):
            if gone_since is not None and seen and \
                    int(obs.frame[s]) - int(obs.frame[gone_since]) >= CUE_GONE_FRAMES:
                cue_starts.append(gone_since)
            gone_since = None
            seen = True
        elif gone_since is None and seen:
            gone_since = s
    if gone_since is not None and seen:
        cue_starts.append(gone_since)
    cue = [{"t": t_of(g), "cause": cause_from(g - 1)[0]} for g in cue_starts]

    key = lambda e: (e["t"], e.get("cluster", ""))  # noqa: E731
    # The attempt ends at its last death (the game over); t_of(s1) if RAM shows none.
    survival = max(d["t"] for d in deaths) if deaths else t_of(s1)
    return {
        "exposure": {ids[c]: int(exposure[c]) for c in range(n_cl)},
        "summary": {
            "attempt": attempt_no,
            "stage_reached": int(obs.stage[s0:s1].max() - obs.stage[s0]) + 1,
            "survival_s": _r(survival),
            "cleared": False,
            "deaths": sorted(deaths, key=key),
            "score_events": sorted(score_events, key=key),
            "contacts": sorted(contacts, key=key),
        },
        "privileged": {
            "deaths": sorted(p_deaths, key=key),
            "kills": sorted(p_kills, key=key),
            "collects": sorted(p_collects, key=key),
        },
        "_cue": cue,
        "_deaths_oov": deaths_oov,
    }


def pickup_evidence(attempts: Sequence[Dict[str, Any]],
                    min_collects: int) -> Dict[str, Dict[str, Any]]:
    """Per cluster with a collect: its collects (no life lost), its vanishing contacts, all
    its contacts and whether it counts as a pickup (at least ``min_collects`` collects, at
    least ``PICKUP_MIN_SHARE`` of its vanishing contacts: an item goes when touched, while a
    cluster whose vanishes on the ship are mostly kills or debris isn't one). Then drops, in
    place, the privileged collects of the clusters that don't: a vanish or two on contact is
    as likely an artifact as an item. All contacts are recorded, not used: the sprite boxes
    are larger than the games' hit boxes, so box contacts without a touch are common."""
    col: Counter = Counter()
    van: Counter = Counter()
    con: Counter = Counter()
    for a in attempts:
        for c in a["privileged"]["collects"]:
            if not c["life_lost"]:
                col[c["cluster"]] += 1
        for c in a["summary"]["contacts"]:
            con[c["cluster"]] += 1
            van[c["cluster"]] += int(c["vanished"])
    out = {}
    for cid in sorted(col, key=lambda c: int(c[1:])):
        ok = col[cid] >= min_collects and col[cid] >= PICKUP_MIN_SHARE * van[cid]
        out[cid] = {"collects": int(col[cid]), "vanished_contacts": int(van[cid]),
                    "contacts": int(con[cid]), "pickup": bool(ok)}
    weak = {c for c, v in out.items() if not v["pickup"]}
    for a in attempts:
        a["privileged"]["collects"] = [c for c in a["privileged"]["collects"]
                                       if c["cluster"] not in weak]
    return out


def _overlap_cause(dists: Dict[int, Tuple[float, float, float, float]], ids: Sequence[str],
                   ground: frozenset = frozenset()):
    """The death's cause: of the clusters overlapping the player, not ``ground``, the one with
    the most of its own box inside the player's (a bullet inside the ship over a big enemy
    whose corner touches it); ties: the larger overlap, then the lower index. None if none."""
    ov = [(ss, oo, -c) for c, (_, oo, _, ss) in dists.items() if oo > 0 and c not in ground]
    return ids[-max(ov)[2]] if ov else None


def cue_agreement(ram_deaths: Sequence[float], cue: Sequence[float], tol_s: float) -> Dict:
    """The sprite-only death cue against RAM's deaths: matches within ``tol_s`` seconds."""
    used = set()
    tp = 0
    for t in ram_deaths:
        best = None
        for j, c in enumerate(cue):
            if j not in used and abs(c - t) <= tol_s and (best is None or
                                                          abs(c - t) < abs(cue[best] - t)):
                best = j
        if best is not None:
            used.add(best)
            tp += 1
    return {"ram": len(ram_deaths), "cue": len(cue), "matched": tp}


def descriptors(obs_list: Sequence[Obs], tracks_list: Sequence[Tracks], ids: Sequence[str],
                cid_keys: Dict[str, Sequence[int]], frame: Frame) -> Dict[str, Dict[str, Any]]:
    """Per cluster: median size (game frame), two dominant colours, speed mean/sd (px/s),
    heading (deg clockwise from game-up, circular mean of velocities) and the region of most
    first appearances."""
    import synth.genre as genre     # colour names outside its vocabulary (black) are dropped
    n_cl = len(ids)
    sizes: List[List[np.ndarray]] = [[] for _ in range(n_cl)]
    vel: List[List[np.ndarray]] = [[] for _ in range(n_cl)]
    regions: List[Counter] = [Counter() for _ in range(n_cl)]
    colours: List[Counter] = [Counter() for _ in range(n_cl)]
    swap = abs(frame.up[0]) > abs(frame.up[1])          # playfield sideways on the screen
    for o, tr in zip(obs_list, tracks_list):
        W, H = o.screen
        corners = np.array([[0, 0], [W, 0], [0, H], [W, H]], dtype=np.float64)
        g = frame.to_game(corners)
        gmin, gmax = g.min(axis=0), g.max(axis=0)
        last_c: Dict[int, Tuple[int, np.ndarray]] = {}
        for s in range(o.n):
            a, b = o.off[s], o.off[s + 1]
            c = centers(o.boxes[a:b])
            for j in range(b - a):
                k = int(tr.cluster[a + j])
                if k < 0:
                    continue
                i = int(tr.inst[a + j])
                w, h = o.boxes[a + j, 2], o.boxes[a + j, 3]
                sizes[k].append(np.array([h, w] if swap else [w, h]))
                p = last_c.get(i)
                if p is not None and p[0] == s - 1:
                    gap = float(o.frame[s] - o.frame[s - 1])
                    vel[k].append((c[j] - p[1]) * o.fps / gap)
                last_c[i] = (s, c[j])
                if int(tr.inst_first[i]) == s:
                    gx, gy = (frame.to_game(c[j]) - gmin) / np.maximum(gmax - gmin, 1)
                    regions[k][_region(float(gx), float(gy))] += 1
        for key, cnt in o.colours.items():
            for cid, kk in cid_keys.items():
                if key in kk:
                    colours[ids.index(cid)].update(cnt)
    out = {}
    for k, cid in enumerate(ids):
        sz = np.median(np.array(sizes[k]), axis=0) if sizes[k] else np.zeros(2)
        v = np.array(vel[k]) if vel[k] else np.zeros((1, 2))
        sp = np.hypot(v[:, 0], v[:, 1])
        moving = v[sp > 1.0]
        if len(moving):
            hd = frame.heading_deg(moving)
            rad = np.radians(hd)
            heading = float(np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360)
        else:
            heading = 0.0
        cols = [n for n, _ in sorted(colours[k].items(), key=lambda e: (-e[1], e[0]))
                if n in genre.COLOURS][:2] or ["grey"]
        out[cid] = {"size": [int(round(sz[0])), int(round(sz[1]))], "colours": cols,
                    "speed_mean": _r(sp.mean(), 1), "speed_sd": _r(sp.std(), 1),
                    "heading_deg": _r(heading, 0),
                    "region": regions[k].most_common(1)[0][0] if regions[k] else "middle"}
    return out


def _region(gx: float, gy: float) -> str:
    if gy < 0.25:
        return "top"
    if gy > 0.75:
        return "bottom"
    if gx < 0.2:
        return "left"
    if gx > 0.8:
        return "right"
    return "middle"
