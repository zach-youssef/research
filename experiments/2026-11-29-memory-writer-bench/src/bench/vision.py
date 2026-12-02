"""The C4 vision probe (Lv, plan "C4 vision probe (Lv)"): frames, ground truth, prompt, matching.

Ground truth per sample, from the sprite tables (eval only, never in the prompt):
- the player's centre: the centre of its largest player-key sprite (``roles.player_boxes``);
- objects: the on-screen sprites whose key belongs to an R0 vocabulary cluster
  (``roles.json`` ``clusters``) and isn't a player, shot or player-owned key. One object can
  be several sprites, so a cluster's sprites whose boxes touch or overlap are merged into one
  object (the union box); its position is the union box's centre;
- near objects: those whose centre lies within ``NEAR_PX`` (48) of the player's centre.

Candidates: samples inside a controlled attempt span (``events.attempt_spans`` and
``roles.controlled``, as ``extract.r0`` keeps them), with the player on screen and >= 2 near
objects. ``draw``: per game in the order gunbird, s1945, ``numpy.random.default_rng(7)`` (one
generator for both) picks ``PER_GAME`` (100) candidates without replacement; the pilot uses the
first ``PILOT_PER_GAME`` (10) of each game's draw, so its frames are a subset of the full run's.

The scan observes every shard of the game once, one at a time (each ``observe`` pass is freed
before the next), and writes ``candidates.json`` per game, so a rerun skips it.

Matching: one-to-one, greedy by distance over all (truth, prediction) pairs within
``MATCH_PX`` (12). ``vlm_loc_recall`` = matched / near truth objects, pooled over frames;
precision = matched / predictions. An invalid call predicts nothing.

Frames are sent at native resolution, turned to the player's orientation: the board stores a
vertical shooter's playfield sideways, and the harness's ``orientation`` flag is still 0 for
gunbird and s1945 (a stub until its G6), so the turn comes from the game's up that
``extract.r0`` fits from the inputs (``roles.json`` ``up`` and ``right``, never RAM):
``quarter_turns`` picks the quarter turn that brings that up to the frame's top and refuses an
up that isn't along an axis or a mirrored right. The player's position and the truth objects
are moved into the turned frame with it (``turn_xy``), so the prompt, the truth and the
predictions share one pixel frame; matching is unchanged, since a quarter turn keeps distances.
"""

from __future__ import annotations

import base64
import io
import json
import os
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from extract import events, observe, roles, shard

NEAR_PX = 48.0
MATCH_PX = 12.0
PER_GAME = 100
PILOT_PER_GAME = 10
FRAME_SEED = 7
GAMES = ("gunbird", "s1945")


def _keys(pairs: Sequence[Sequence[int]]) -> set:
    return {observe.sprite_key(c, p) for c, p in pairs}


def _turn_dir(v: Sequence[float], k: int) -> Tuple[float, float]:
    """A direction ``(dx, dy)`` in native pixels, in the frame turned by ``np.rot90(k)``."""
    dx, dy = float(v[0]), float(v[1])
    for _ in range(k % 4):
        dx, dy = dy, -dx
    return dx, dy


def quarter_turns(up: Sequence[float], right: Sequence[float], tol: float = 0.9) -> int:
    """The ``k`` of ``np.rot90(frame, k)`` that turns the game's up (a native unit vector) to
    the frame's top and its right to the frame's right."""
    for k in range(4):
        u, r = _turn_dir(up, k), _turn_dir(right, k)
        if -u[1] >= tol and r[0] >= tol:
            return k
    raise ValueError("the game frame (up %s, right %s) isn't a quarter turn of the screen"
                     % (list(up), list(right)))


def turn_xy(xy: np.ndarray, k: int, w: int, h: int) -> np.ndarray:
    """Points ``[..., 2]`` (continuous native pixels of a ``w`` x ``h`` frame) in the frame
    ``np.rot90(frame, k)`` gives."""
    p = np.asarray(xy, dtype=float).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    k %= 4
    if k == 0:
        q = np.stack([x, y], 1)
    elif k == 1:
        q = np.stack([y, w - x], 1)
    elif k == 2:
        q = np.stack([w - x, h - y], 1)
    else:
        q = np.stack([h - y, x], 1)
    return q


def load_roles(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    excl = _keys(r["player_keys"]) | _keys(r["shot_keys"]) | _keys(r["owned_keys"])
    key_cluster = {}
    for cid, pairs in r["clusters"].items():
        for k in _keys(pairs):
            if k not in excl:
                key_cluster[k] = cid
    return {"player": sorted(_keys(r["player_keys"])), "key_cluster": key_cluster,
            "turns": quarter_turns(r["up"], r["right"])}


def merge_boxes(boxes: np.ndarray) -> np.ndarray:
    """Union of touching or overlapping boxes (x, y, w, h), to a fixed point."""
    bs = [list(map(float, b)) for b in boxes]
    merged = True
    while merged:
        merged = False
        out: List[List[float]] = []
        for b in bs:
            for o in out:
                if (b[0] <= o[0] + o[2] and o[0] <= b[0] + b[2]
                        and b[1] <= o[1] + o[3] and o[1] <= b[1] + b[3]):
                    x0, y0 = min(b[0], o[0]), min(b[1], o[1])
                    x1, y1 = max(b[0] + b[2], o[0] + o[2]), max(b[1] + b[3], o[1] + o[3])
                    o[:] = [x0, y0, x1 - x0, y1 - y0]
                    merged = True
                    break
            else:
                out.append(list(b))
        bs = out
    return np.asarray(bs, dtype=float).reshape(-1, 4)


def objects(keys: np.ndarray, boxes: np.ndarray, key_cluster: Mapping[int, str]
            ) -> np.ndarray:
    """Centres ``float[m, 2]`` of the sample's vocabulary objects."""
    by: Dict[str, List[np.ndarray]] = {}
    for k, b in zip(keys.tolist(), boxes):
        cid = key_cluster.get(int(k))
        if cid is not None and b[2] > 0 and b[3] > 0:
            by.setdefault(cid, []).append(b)
    cs = []
    for cid in sorted(by):
        for m in merge_boxes(np.asarray(by[cid])):
            cs.append((m[0] + m[2] / 2.0, m[1] + m[3] / 2.0))
    return np.asarray(cs, dtype=float).reshape(-1, 2)


def near(centres: np.ndarray, player: Tuple[float, float]) -> np.ndarray:
    if not len(centres):
        return centres
    d = np.hypot(centres[:, 0] - player[0], centres[:, 1] - player[1])
    return centres[d <= NEAR_PX]


def _player_centre(pb: np.ndarray) -> Tuple[float, float]:
    return (float(pb[0] + pb[2] / 2.0), float(pb[1] + pb[3] / 2.0))


def scan_shard(path: str, rl: Mapping[str, Any]) -> List[int]:
    """The candidate samples of one shard."""
    with shard.Shard(path) as sh:
        o = observe.observe(sh)
    spans, cut = events.attempt_spans(o)
    ok = [sp for sp in spans + cut if roles.controlled(o, sp)]
    mask = roles.span_mask(o, ok)
    pbox = roles.player_boxes(o, rl["player"])
    out = []
    for s in np.flatnonzero(mask).tolist():
        if pbox[s, 2] <= 0:
            continue
        k, b = o.sample(s)
        if len(near(objects(k, b, rl["key_cluster"]), _player_centre(pbox[s]))) >= 2:
            out.append(int(s))
    return out


def scan(game: str, shard_paths: Sequence[str], roles_path: str, out_path: str,
         guard_rss=None) -> Dict[str, Any]:
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            return json.load(f)
    rl = load_roles(roles_path)
    cands = []
    for i, p in enumerate(shard_paths):
        cands.append(scan_shard(p, rl))
        if guard_rss is not None:
            guard_rss()
    res = {"game": game, "shards": list(shard_paths), "samples": cands,
           "n": sum(len(c) for c in cands)}
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(tmp, out_path)
    return res


def draw(cands: Mapping[str, Mapping[str, Any]], per_game: int = PER_GAME
         ) -> Dict[str, List[Tuple[int, int]]]:
    """Game -> [(shard index, sample)] in draw order (``default_rng(7)``, games in order)."""
    rng = np.random.default_rng(FRAME_SEED)
    out = {}
    for g in GAMES:
        flat = [(i, s) for i, ss in enumerate(cands[g]["samples"]) for s in ss]
        if len(flat) < per_game:
            raise RuntimeError("%s: %d candidate frames, need %d" % (g, len(flat), per_game))
        idx = rng.choice(len(flat), size=per_game, replace=False)
        out[g] = [flat[int(j)] for j in idx]
    return out


def frame_items(path: str, samples: Sequence[int], rl: Mapping[str, Any]
                ) -> Dict[int, Dict[str, Any]]:
    """Sample -> its probe frame (PNG bytes, size, the player's centre and the near truth
    objects, all in the frame turned upright by ``rl["turns"]``), for the samples of one shard
    (one observe pass)."""
    from PIL import Image
    out = {}
    with shard.Shard(path) as sh:
        o = observe.observe(sh)
        pboxes = roles.player_boxes(o, rl["player"])
        for s in samples:
            rgb = np.array(sh.frame(s))
            k, b = o.sample(s)
            pc = _player_centre(pboxes[s])
            gt = near(objects(k, b, rl["key_cluster"]), pc)
            t = rl["turns"]
            h0, w0 = rgb.shape[:2]
            up = np.ascontiguousarray(np.rot90(rgb, t))
            pt = turn_xy(np.array([pc], dtype=float), t, w0, h0)[0]
            buf = io.BytesIO()
            Image.fromarray(up).save(buf, format="PNG")
            out[s] = {"png": buf.getvalue(), "w": int(up.shape[1]), "h": int(up.shape[0]),
                      "player": [round(float(pt[0]), 1), round(float(pt[1]), 1)],
                      "truth": turn_xy(gt, t, w0, h0).round(2).tolist() if len(gt) else [],
                      "turns": int(t)}
    return out


SYSTEM_PROMPT = """\
You look at one frame of a 2D shoot-'em-up game and report where objects are. Coordinates are \
pixels of the frame: x from the left edge, y from the top edge.
Answer with one JSON object and nothing else:
{"objects": [{"x": 101.5, "y": 87.0}, ...]}
with the centre of every enemy, enemy bullet or item whose centre is within %d px of the \
player's ship centre. Leave out the player's ship and its own shots. An empty list means none.
""" % int(NEAR_PX)


def build_messages(png: bytes, w: int, h: int, player: Sequence[float]
                   ) -> List[Dict[str, Any]]:
    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    text = ("The frame is %d x %d px. The player's ship is centred at x=%.0f, y=%.0f. List "
            "the objects within %d px of it." % (w, h, player[0], player[1], int(NEAR_PX)))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": text}]}]


def match(truth: Sequence[Sequence[float]], pred: Sequence[Mapping[str, float]]
          ) -> int:
    """Matched pairs, one-to-one, greedy by distance within ``MATCH_PX``."""
    t = np.asarray(truth, dtype=float).reshape(-1, 2)
    p = np.asarray([[o["x"], o["y"]] for o in pred], dtype=float).reshape(-1, 2)
    if not len(t) or not len(p):
        return 0
    d = np.hypot(t[:, None, 0] - p[None, :, 0], t[:, None, 1] - p[None, :, 1])
    pairs = sorted((d[i, j], i, j) for i, j in zip(*np.nonzero(d <= MATCH_PX)))
    ut, up, n = set(), set(), 0
    for _, i, j in pairs:
        if i not in ut and j not in up:
            ut.add(i)
            up.add(j)
            n += 1
    return n


def score(items: Sequence[Mapping[str, Any]], boot_seed: int = 20261129,
          n_boot: int = 10000) -> Dict[str, Any]:
    """Pooled recall and precision over frames; recall's 95% interval resamples frames
    stratified by game (the ratio recomputed per resample). ``items``: {"game", "truth",
    "pred"}."""
    m = np.array([match(it["truth"], it["pred"]) for it in items], dtype=float)
    nt = np.array([len(it["truth"]) for it in items], dtype=float)
    npred = np.array([len(it["pred"]) for it in items], dtype=float)
    games = [it["game"] for it in items]
    recall = float(m.sum() / nt.sum()) if nt.sum() else None
    prec = float(m.sum() / npred.sum()) if npred.sum() else None
    rng = np.random.default_rng(boot_seed)
    idx_by = [np.flatnonzero(np.array(games) == g) for g in sorted(set(games))]
    bs = np.empty(n_boot)
    for b in range(n_boot):
        sel = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by])
        bs[b] = m[sel].sum() / max(nt[sel].sum(), 1.0)
    per_game = {g: {"recall": float(m[ix].sum() / nt[ix].sum()) if nt[ix].sum() else None,
                    "frames": int(len(ix)), "truth": int(nt[ix].sum())}
                for g, ix in zip(sorted(set(games)), idx_by)}
    return {"recall": recall, "precision": prec, "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)), "frames": len(items),
            "truth": int(nt.sum()), "predicted": int(npred.sum()), "matched": int(m.sum()),
            "per_game": per_game}
