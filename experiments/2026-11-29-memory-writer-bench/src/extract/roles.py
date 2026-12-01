"""Which sprites are the player and the player's shots, and which way is up, from play alone.

R0 needs the player's position (deaths, contacts, nearness) and the player's shots (the
``shot_overlap`` evidence). Both are found from the recorded inputs, not from hand labels or
game RAM, so ``run.sh`` reproduces them on any recording with play in it:

- **Player keys**: the ``(code, palette)`` groups whose frame-to-frame displacement the d-pad
  explains: a linear fit ``v = A u + b`` of the displacement on the direction held ``lag``
  frames earlier, with R^2 >= ``PLAYER_R2`` over at least ``PLAYER_MIN_PAIRS`` pairs, whose
  centre ranges at least ``PLAYER_MIN_RANGE_PX`` (5th to 95th percentile, along one screen
  axis): a still sprite drawn at a pixel's jitter can fit the inputs' sign. The ship's
  banking frames are separate codes; each passes on its own. The player's box in a sample is
  its largest player-key sprite.
- **Up**: ``A`` maps the game's up input to a native displacement, so it gives the playfield's
  orientation (a vertical shooter's playfield is sideways on Psikyo's 320x224 screen). Headings
  and regions are reported in that game frame, as tier S's are (clockwise from screen-up).
- **Grown player keys**: the ship's extreme banking frames are seen in runs too short for the
  fit. A key joins the player when it replaces the player's sprite in place (same palette,
  centre within ``GROW_PX``) at least ``GROW_MIN`` times and is replaced by a player key in
  place as often (``grow_player``). A player explosion takes the ship's place but isn't
  replaced by it, so it doesn't join.
- **Shot keys**: non-player groups whose new instances appear next to the player (a gap of at
  most ``SHOT_NEAR_GAP_PX`` between the spawn's box and the player's) while the shot slot was
  held, and then fly up. ``near`` is a share of the spawns that have a player box (at least
  ``SHOT_MIN_SPAWNS``), so it measures proximity, not how often the player box is found
  (``coverage``, reported alongside).
- **Player-owned keys**: other groups that belong to the player: ones that spawn next to it
  (``OWNED_SPAWN_SHARE`` of their spawns with a player box), such as side shots or its
  explosion, or that move with it (``OWNED_NEAR_SHARE`` of their samples beside a player box
  within ``OWNED_GAP_PX``, and ``OWNED_FOLLOW_SHARE`` of their consecutive beside pairs in
  which the player moved stepping as it stepped, within ``FOLLOW_PX``), such as a shadow or
  options. An enemy that only passes over the player doesn't follow it. A key also joins
  when at least ``OWNED_GROW_SHARE`` of its spawns (and ``OWNED_MIN``) replace a player-owned,
  shot or player sprite of its palette in place (``GROW_PX``): a trail's later frames, which
  have drifted off the player (``grow_owned``). And a key joins when at least
  ``OWNED_BOMB_SHARE`` of its spawns (and ``OWNED_MIN``) come within ``BOMB_WINDOW`` frames of
  an isolated bomb press (none in the ``BOMB_ISOLATE`` frames before it): the bomb's blast,
  which moves off the ship. Spawns after a press that wasn't isolated (a random policy's
  presses come every few frames) are left out of that share; chance is about the share of
  frames after an isolated press (``owned`` records ``bomb_spawns`` and ``after_bomb``).
  They get no cluster, as the player and
  its shots don't, so they are never a death's cause, a contact, a killer or a pickup.
- **Control**: a run with lives > 0 counts only when the player fit passes on that run alone
  (``controlled``): an attract demo shows lives but ignores the inputs. The fits above use
  controlled runs only.

This is the R0 rule. R1 (X4a clusters, gunhed frames only) uses an action-correlated track
instead of sprite keys (``vocab.PointsVocabulary``); the fit is the same idea.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .observe import Obs

PLAYER_R2 = 0.5
PLAYER_MIN_PAIRS = 60
PLAYER_MIN_MOVING = 0.2          # share of pairs with a non-neutral input
PLAYER_MIN_RANGE_PX = 16.0       # the player's centre ranges at least this far (5th to 95th
                                 # percentile, along one screen axis)
PLAYER_STEP_PX = 0.5             # recorded: the share of input-held pairs moving this far
LAGS = range(0, 5)               # frames of input latency tried
SPAWN_MATCH_PX = 12.0            # a same-key instance this close in the previous sample: not new
SHOT_NEAR_GAP_PX = 16.0         # box edge to box edge: a spawn this close to the player is near
SHOT_MIN_SPAWNS = 20             # spawns with a player box needed to judge a key
SHOT_NEAR_SHARE = 0.7
SHOT_HELD_SHARE = 0.9
SHOT_HELD_WINDOW = 10            # samples before a spawn in which the shot slot was held
SHOT_MIN_UP = 3.0                # px per frame along up, mean over the spawn's next displacement
GROW_PX = 8.0                    # centre distance of an in-place replacement of the player
GROW_MIN = 10                    # replacements each way for a key to join the player
OWNED_GAP_PX = 24.0              # box edge to box edge: "beside the player"
FOLLOW_PX = 2.0                  # a beside sprite whose step differs from the player's by this
                                 # little, from one sample to the next, moved with it
OWNED_FOLLOW_SHARE = 0.8         # ... of the beside pairs in which the player moved at least
FOLLOW_MIN_STEP_PX = 1.0         # this much (a still player says nothing), at least OWNED_MIN
OWNED_MIN = 20                   # spawns, or samples beside a player box, needed to judge
OWNED_SPAWN_SHARE = 0.8
OWNED_NEAR_SHARE = 0.8
OWNED_GROW_SHARE = 0.5           # spawns that replace a player-owned sprite in place
OWNED_BOMB_SHARE = 0.95          # spawns within BOMB_WINDOW frames after an isolated bomb press
BOMB_WINDOW = 180                # frames a bomb's blast is drawn after its press, at most
BOMB_ISOLATE = 240               # frames without a press before an isolated press

# Direction codes (docs/actions.md): 0 neutral, 1-8 clockwise from up, in the game's frame
# (x right, y down).
DIR_VEC = np.array([[0, 0], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0],
                    [-1, -1]], dtype=np.float64)


class RoleError(RuntimeError):
    """No player could be identified (no play in the recordings, or the rule's thresholds)."""


@dataclass
class Frame:
    """The game frame in native coordinates: unit vectors for up and right."""
    up: np.ndarray
    right: np.ndarray

    def to_game(self, v: np.ndarray) -> np.ndarray:
        """Native vectors ``[..., 2]`` to game-frame ``(x right, y down)``."""
        v = np.asarray(v, dtype=np.float64)
        # Elementwise, not ``@``: numpy 2.0's Accelerate matmul raises spurious FP warnings.
        r = v[..., 0] * self.right[0] + v[..., 1] * self.right[1]
        u = v[..., 0] * self.up[0] + v[..., 1] * self.up[1]
        return np.stack([r, -u], axis=-1)

    def heading_deg(self, v: np.ndarray) -> np.ndarray:
        """Degrees clockwise from up of native vectors ``[..., 2]``."""
        g = self.to_game(v)
        return np.degrees(np.arctan2(g[..., 0], -g[..., 1])) % 360.0


@dataclass
class Roles:
    player_keys: List[int]                # fitted and grown
    shot_keys: List[int]
    frame: Frame
    lag: int
    fit: Dict[int, Dict[str, float]]      # key -> {"r2", "pairs", "range_px", "moved"} per
                                          # candidate tried
    shots: Dict[int, Dict[str, float]]    # key -> spawn statistics for every candidate
    grown: Dict[int, Dict[str, int]]      # key -> in-place replacements, for every candidate
    owned_keys: List[int]                 # player-owned: neither player nor shot, no cluster
    owned: Dict[int, Dict[str, float]]    # key -> ownership statistics for every candidate

    @property
    def untracked(self) -> List[int]:
        """The keys that get no cluster: player, shots and player-owned."""
        return sorted(set(self.player_keys) | set(self.shot_keys) | set(self.owned_keys))


def gaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Box ``a`` (x, y, w, h) against boxes ``b[n, 4]``: the edge-to-edge distance (0 when
    they touch or overlap)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    dx = np.maximum(0, np.maximum(a[0] - (b[:, 0] + b[:, 2]), b[:, 0] - (a[0] + a[2])))
    dy = np.maximum(0, np.maximum(a[1] - (b[:, 1] + b[:, 3]), b[:, 1] - (a[1] + a[3])))
    return np.hypot(dx, dy)


def centers(boxes: np.ndarray) -> np.ndarray:
    return boxes[:, :2].astype(np.float64) + boxes[:, 2:4].astype(np.float64) / 2.0


def span_mask(obs: Obs, spans: Sequence[Tuple[int, int]]) -> np.ndarray:
    """``bool[n]``: the samples in ``spans``."""
    m = np.zeros(obs.n, dtype=bool)
    for a, b in spans:
        m[a:b] = True
    return m


def _single_tracks(obs: Obs, mask: np.ndarray) -> Dict[int, Tuple[List[int], List[np.ndarray]]]:
    out: Dict[int, Tuple[List[int], List[np.ndarray]]] = {}
    for s in range(obs.n):
        k, b = obs.sample(s)
        if not len(k) or not mask[s]:     # attract demos and game-over screens: no control
            continue
        u, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
        c = centers(b)
        for j in np.flatnonzero(cnt == 1):
            e = out.setdefault(int(u[j]), ([], []))
            e[0].append(s)
            e[1].append(c[int(np.flatnonzero(inv == j)[0])])
    return out


def _pairs(obs: Obs, s_list: List[int], c_list: List[np.ndarray], lag: int):
    s = np.array(s_list)
    c = np.array(c_list)
    ok = np.flatnonzero((s[1:] == s[:-1] + 1) & (s[:-1] - lag >= 0))
    if not len(ok):
        return np.zeros((0, 2)), np.zeros((0, 2))
    s0 = s[ok]
    gap = (obs.frame[s0 + 1] - obs.frame[s0]).astype(np.float64)
    v = (c[ok + 1] - c[ok]) / gap[:, None]
    u = DIR_VEC[obs.direction[s0 - lag]]
    return u, v


def _fit(u: np.ndarray, v: np.ndarray):
    X = np.concatenate([u, np.ones((len(u), 1))], axis=1)
    B, *_ = np.linalg.lstsq(X, v, rcond=None)
    res = v - X @ B
    tot = ((v - v.mean(axis=0)) ** 2).sum()
    r2 = 1.0 - (res ** 2).sum() / tot if tot > 0 else 0.0
    return B[:2].T, float(r2)        # A (2x2: native = A @ game), R^2


def _best(obs_list: Sequence[Obs], masks: Sequence[np.ndarray]):
    """The lag whose passing keys explain the most displacement: ``(score, lag, keys, u, v)``
    and every candidate's fit, or ``(None, {})``."""
    tracks = [_single_tracks(o, m) for o, m in zip(obs_list, masks)]
    cand = sorted({k for t in tracks for k in t})
    best = None
    fit: Dict[int, Dict[str, float]] = {}
    for lag in LAGS:
        passed, us, vs = [], [], []
        per: Dict[int, Dict[str, float]] = {}
        for k in cand:
            parts = [_pairs(o, *t[k], lag) for o, t in zip(obs_list, tracks) if k in t]
            u = np.concatenate([p[0] for p in parts])
            v = np.concatenate([p[1] for p in parts])
            held = np.abs(u).sum(axis=1) > 0
            if len(u) < PLAYER_MIN_PAIRS or held.mean() < PLAYER_MIN_MOVING:
                continue
            _, r2 = _fit(u, v)
            # A sprite that stays put (scenery drawn at a pixel's jitter) can fit the inputs'
            # sign; the player travels across the screen.
            c = np.concatenate([np.array(t[k][1]) for t in tracks if k in t])
            rng = float((np.percentile(c, 95, axis=0) - np.percentile(c, 5, axis=0)).max())
            moved = float((np.abs(v[held]).max(axis=1) >= PLAYER_STEP_PX).mean())
            per[k] = {"r2": round(r2, 4), "pairs": int(len(u)), "range_px": round(rng, 1),
                      "moved": round(moved, 4)}
            if r2 >= PLAYER_R2 and rng >= PLAYER_MIN_RANGE_PX:
                passed.append(k)
                us.append(u)
                vs.append(v)
        score = sum(per[k]["r2"] * per[k]["pairs"] for k in passed)
        if passed and (best is None or score > best[0]):
            best = (score, lag, passed, np.concatenate(us), np.concatenate(vs))
            fit = per
    return best, fit


def controlled(obs: Obs, span: Tuple[int, int]) -> bool:
    """Whether the recorded inputs drive a sprite in ``span``: the player's fit passes on the
    span alone. An attract demo (lives > 0, but the game plays itself) fails it, as does a run
    too short to tell (fewer than ``PLAYER_MIN_PAIRS`` pairs)."""
    best, _ = _best([obs], [span_mask(obs, [span])])
    return best is not None


def identify(obs_list: Sequence[Obs], masks: Sequence[np.ndarray]) -> Roles:
    """The player keys, the game frame and the shot keys, pooled over a game's shards, from the
    samples in ``masks`` (one per shard: the runs the policy controls, ``controlled``)."""
    best, fit = _best(obs_list, masks)
    if best is None:
        raise RoleError("no sprite group follows the inputs (R^2 >= %.2f over >= %d pairs)"
                        % (PLAYER_R2, PLAYER_MIN_PAIRS))
    _, lag, player_keys, u, v = best
    A, _ = _fit(u, v)
    up = -A[:, 1]              # A @ (0, -1): the game's up input in native pixels
    right = A[:, 0]
    frame = Frame(up=up / np.linalg.norm(up), right=right / np.linalg.norm(right))
    player, grown = grow_player(obs_list, masks, player_keys)
    stats = _spawn_stats(obs_list, masks, player, frame)
    shot_keys, shots = _shots(stats)
    owned_keys, owned = _owned(stats, set(shot_keys))
    owned_keys = grow_owned(obs_list, masks, set(player) | set(shot_keys), owned_keys, owned)
    return Roles(player_keys=sorted(player), shot_keys=shot_keys, frame=frame, lag=lag,
                 fit=fit, shots=shots, grown=grown, owned_keys=owned_keys, owned=owned)


def grow_player(obs_list: Sequence[Obs], masks: Sequence[np.ndarray],
                fitted: Sequence[int]) -> Tuple[List[int], Dict[int, Dict[str, int]]]:
    """The fitted player keys plus the keys that take the player's place in place and give it
    back (see the module docstring), repeated until none joins; and every candidate's counts
    ``{"enter", "exit"}``."""
    player = set(int(k) for k in fitted)
    counts: Dict[int, Dict[str, int]] = {}
    while True:
        enter: Dict[int, int] = {}
        leave: Dict[int, int] = {}
        for o, mask in zip(obs_list, masks):
            pk = np.array(sorted(player), dtype=np.int64)
            prev = None                    # (player key, centre) of the previous sample, or None
            prev_k = prev_c = None
            for s in range(o.n):
                k, b = o.sample(s)
                c = centers(b)
                m = np.flatnonzero(np.isin(k, pk))
                cur = None
                if len(m):
                    j = m[int(np.argmax(b[m, 2] * b[m, 3]))]
                    cur = (int(k[j]), c[j])
                if s > 0 and mask[s] and mask[s - 1]:
                    if prev is not None and cur is None:        # the player replaced at s
                        _replacement(enter, k, c, prev, player)
                    elif prev is None and cur is not None:      # the player back at s
                        _replacement(leave, prev_k, prev_c, cur, player)
                prev, prev_k, prev_c = cur, k, c
        new = {key for key in set(enter) & set(leave)
               if enter[key] >= GROW_MIN and leave[key] >= GROW_MIN} - player
        for key in set(enter) | set(leave):
            counts[key] = {"enter": int(enter.get(key, 0)), "exit": int(leave.get(key, 0))}
        if not new:
            break
        player |= new
    return sorted(player), {k: v for k, v in counts.items() if k not in fitted}


def _replacement(acc: Dict[int, int], keys: np.ndarray, cs: np.ndarray, at, player: set) -> None:
    """Counts the same-palette non-player sprite nearest ``at``'s centre, within ``GROW_PX``."""
    pkey, pc = at
    best, best_d = None, GROW_PX
    for key, c in zip(keys.tolist(), cs):
        if key in player or key % 65536 != pkey % 65536:
            continue
        d = float(np.hypot(*(c - pc)))
        if d <= best_d:
            best, best_d = key, d
    if best is not None:
        acc[best] = acc.get(best, 0) + 1


def player_boxes(obs: Obs, player_keys: Sequence[int]) -> np.ndarray:
    """``int32[n, 4]``: the player's box per sample (its largest player-key sprite), or -1."""
    pk = np.array(sorted(player_keys), dtype=np.int64)
    out = np.full((obs.n, 4), -1, dtype=np.int32)
    for s in range(obs.n):
        k, b = obs.sample(s)
        m = np.flatnonzero(np.isin(k, pk))
        if len(m):
            j = m[int(np.argmax(b[m, 2] * b[m, 3]))]
            out[s] = b[j]
    return out


def _spawn_stats(obs_list: Sequence[Obs], masks: Sequence[np.ndarray], player: Sequence[int],
                 frame: Frame) -> Dict[int, Dict[str, float]]:
    """Per non-player key over the masked samples: spawns (new instances), those with a player
    box (the previous sample's, else the spawn's own), those near it, those after the shot slot
    was held, the mean displacement along up after a spawn, and the samples it shares with a
    player box and those beside it."""
    player = set(int(k) for k in player)
    # spawns, boxed, near, held, up_sum, up_n, with, beside, follow pairs, followed,
    # spawns away from non-isolated bomb presses, those after an isolated press
    raw: Dict[int, List[float]] = {}
    for o, mask in zip(obs_list, masks):
        after_bomb, bomb_clean = bomb_windows(o)
        pb = player_boxes(o, sorted(player))
        pcs = centers(pb.astype(np.float64))
        prev_k, prev_c = np.zeros(0, np.int64), np.zeros((0, 2))
        side: Dict[int, np.ndarray] = {}     # key -> its beside instance's centre at s - 1
        for s in range(o.n):
            k, b = o.sample(s)
            c = centers(b)
            now_side: Dict[int, np.ndarray] = {}
            if s > 0 and len(k) and mask[s]:
                box = pb[s - 1] if pb[s - 1, 2] > 0 else pb[s] if pb[s, 2] > 0 else None
                if pb[s, 2] > 0:
                    g_now = gaps(pb[s], b)
                    for key in set(k.tolist()) - player:
                        st = raw.setdefault(key, [0, 0, 0, 0, 0.0, 0, 0, 0, 0, 0, 0, 0])
                        st[6] += 1
                        idx = np.flatnonzero(k == key)
                        j = idx[int(np.argmin(g_now[idx]))]
                        if g_now[j] <= OWNED_GAP_PX:
                            st[7] += 1
                            now_side[key] = c[j]
                            moved = float(np.hypot(*(pcs[s] - pcs[s - 1])))
                            if key in side and pb[s - 1, 2] > 0 and moved >= FOLLOW_MIN_STEP_PX:
                                st[8] += 1
                                step = (c[j] - side[key]) - (pcs[s] - pcs[s - 1])
                                if float(np.hypot(*step)) <= FOLLOW_PX:
                                    st[9] += 1
                g_spawn = gaps(box, b) if box is not None else None
                for j in range(len(k)):
                    key = int(k[j])
                    if key in player:
                        continue
                    same = prev_c[prev_k == key]
                    if len(same) and np.min(np.hypot(*(same - c[j]).T)) <= SPAWN_MATCH_PX:
                        continue
                    st = raw.setdefault(key, [0, 0, 0, 0, 0.0, 0, 0, 0, 0, 0, 0, 0])
                    st[0] += 1
                    if g_spawn is not None:
                        st[1] += 1
                        if g_spawn[j] <= SHOT_NEAR_GAP_PX:
                            st[2] += 1
                    lo = max(0, s - SHOT_HELD_WINDOW)
                    if o.shot[lo:s].any():
                        st[3] += 1
                    if bomb_clean[s]:
                        st[10] += 1
                        st[11] += int(after_bomb[s])
                    if s + 1 < o.n:
                        nk, nb = o.sample(s + 1)
                        nxt = centers(nb)[nk == key]
                        if len(nxt):
                            d = nxt - c[j]
                            i = int(np.argmin(np.hypot(*d.T)))
                            gap = float(o.frame[s + 1] - o.frame[s])
                            st[4] += float(d[i, 0] * frame.up[0] + d[i, 1] * frame.up[1]) / gap
                            st[5] += 1
            prev_k, prev_c, side = k, c, now_side
    out = {}
    for key, (n, boxed, near, held, up_sum, up_n, with_p, beside, pairs, fol, bn,
              ba) in raw.items():
        out[key] = {"spawns": int(n), "boxed": int(boxed),
                    "coverage": round(boxed / n, 4) if n else 0.0,
                    "near": round(near / boxed, 4) if boxed else 0.0,
                    "held": round(held / n, 4) if n else 0.0,
                    "up_px_per_frame": round(up_sum / up_n, 3) if up_n else 0.0,
                    "with_player": int(with_p),
                    "beside": round(beside / with_p, 4) if with_p else 0.0,
                    "follow_pairs": int(pairs),
                    "follows": round(fol / pairs, 4) if pairs else 0.0,
                    "bomb_spawns": int(bn), "after_bomb": round(ba / bn, 4) if bn else 0.0}
    return out


def bomb_windows(obs: Obs) -> Tuple[np.ndarray, np.ndarray]:
    """Per sample: within ``BOMB_WINDOW`` frames after an isolated bomb press (a press with
    none in the ``BOMB_ISOLATE`` frames before it), and clean (the latest press in the window,
    if any, is isolated). Both False and True everywhere with no bomb slot recorded."""
    n = obs.n
    if obs.bomb is None:
        return np.zeros(n, bool), np.ones(n, bool)
    b = np.asarray(obs.bomb, bool)
    fr = obs.frame.astype(np.int64)
    rf = fr[np.flatnonzero(b & ~np.r_[False, b[:-1]])]
    iso = rf[np.r_[True, np.diff(rf) >= BOMB_ISOLATE]] if len(rf) else rf
    def last(p):
        j = np.searchsorted(p, fr, side="right") - 1
        out = np.full(n, -(1 << 40), np.int64)
        out[j >= 0] = p[j[j >= 0]]
        return out
    la, li = last(rf), last(iso)
    after = fr - li <= BOMB_WINDOW
    clean = ~((fr - la <= BOMB_WINDOW) & (la != li))
    return after & clean, clean


def _shots(stats: Dict[int, Dict[str, float]]):
    keys, out = [], {}
    for key, st in sorted(stats.items()):
        if st["boxed"] < SHOT_MIN_SPAWNS:
            continue
        out[key] = {f: st[f] for f in ("spawns", "boxed", "coverage", "near", "held",
                                       "up_px_per_frame")}
        if st["near"] >= SHOT_NEAR_SHARE and st["held"] >= SHOT_HELD_SHARE and \
                st["up_px_per_frame"] >= SHOT_MIN_UP:
            keys.append(key)
    return keys, out


def grow_owned(obs_list: Sequence[Obs], masks: Sequence[np.ndarray], base: set,
               owned_keys: Sequence[int], owned: Dict[int, Dict[str, float]]) -> List[int]:
    """``owned_keys`` plus the keys whose spawns mostly replace an owned (or ``base``) sprite in
    place, until none joins; each candidate's ``{"spawns", "in_place"}`` goes into ``owned``."""
    keys = set(int(k) for k in owned_keys)
    while True:
        attached = keys | base
        cnt: Dict[int, List[int]] = {}
        for o, mask in zip(obs_list, masks):
            prev_k, prev_c = np.zeros(0, np.int64), np.zeros((0, 2))
            for s in range(o.n):
                k, b = o.sample(s)
                c = centers(b)
                if s > 0 and mask[s] and len(k):
                    for j in range(len(k)):
                        key = int(k[j])
                        if key in attached:
                            continue
                        same = prev_c[prev_k == key]
                        if len(same) and np.min(np.hypot(*(same - c[j]).T)) <= SPAWN_MATCH_PX:
                            continue
                        st = cnt.setdefault(key, [0, 0])
                        st[0] += 1
                        for pk, pc in zip(prev_k.tolist(), prev_c):
                            if pk in attached and pk % 65536 == key % 65536 and \
                                    float(np.hypot(*(pc - c[j]))) <= GROW_PX and \
                                    not np.any((k == pk) & (np.hypot(*(c - pc).T) <= GROW_PX)):
                                st[1] += 1
                                break
                prev_k, prev_c = k, c
        new = {key for key, (n, ip) in cnt.items()
               if ip >= OWNED_MIN and ip >= OWNED_GROW_SHARE * n}
        for key, (n, ip) in cnt.items():
            if ip >= OWNED_MIN:
                owned.setdefault(key, {}).update({"spawns": int(n), "in_place": int(ip)})
        if not new:
            return sorted(keys)
        keys |= new


def _owned(stats: Dict[int, Dict[str, float]], shots: set):
    keys, out = [], {}
    for key, st in sorted(stats.items()):
        if key in shots:
            continue
        by_spawn = st["boxed"] >= OWNED_MIN and st["near"] >= OWNED_SPAWN_SHARE
        by_side = st["with_player"] >= OWNED_MIN and st["beside"] >= OWNED_NEAR_SHARE and \
            st["follow_pairs"] >= OWNED_MIN and st["follows"] >= OWNED_FOLLOW_SHARE
        by_bomb = st["bomb_spawns"] >= OWNED_MIN and st["after_bomb"] >= OWNED_BOMB_SHARE
        if st["boxed"] >= OWNED_MIN or st["with_player"] >= OWNED_MIN or by_bomb:
            out[key] = {f: st[f] for f in ("boxed", "near", "with_player", "beside",
                                           "follow_pairs", "follows", "bomb_spawns",
                                           "after_bomb")}
        if by_spawn or by_side or by_bomb:
            keys.append(key)
    return keys, out
