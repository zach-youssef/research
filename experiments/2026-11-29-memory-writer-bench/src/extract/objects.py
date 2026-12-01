"""Objects: which sprite keys are one thing on screen, and which things are scenery.

R0's clusters are objects, not ``(code, palette)`` keys. One enemy is drawn with several keys
(animation frames, a hit-flash palette, a body built from several sprites), and a cluster per
key splits its exposure, its labels and the killer count between them; the cluster cap then
drops whole frames of a frequent object (a bullet's) and leaves its deaths without a cause.
So keys are merged into objects before the vocabulary is built and capped:

- **HUD** (``screen_fixed``): keys drawn at a few fixed screen positions that are on screen
  in most samples (the score frame, the lives icon) or whose positions show several codes
  (a score digit's place); a boss holding still is drawn in place too, but shows one code
  per place. HUD keys are no game object: they get no cluster, so they are never a death's
  cause, a contact or a pickup.
- **Animation families** (``animation_links``): two keys the tracker (``events.track``)
  followed as one object, alternating: both shown before and after each other in the same
  object, in at least ``FAMILY_MIN_OBJECTS`` objects and ``FAMILY_SHARE`` of the rarer key's
  multi-key objects. Animation cycles and hit flashes (the same code in another palette)
  alternate; an explosion replaces its enemy once and doesn't, so the enemies that share an
  explosion aren't merged through it. Same-code twins merge only when they alternate within
  a tracked object: twins seen apart (a recoloured item shape, a flash the tracker loses)
  stay separate clusters, which may be right (Gunbird recolours item shapes) or a split.
- **Parts** (``part_links``): two keys drawn touching (an edge gap of at most ``PART_GAP_PX``)
  at one offset (box corner to box corner, the commonest) in at least ``PART_SHARE`` of the
  sampled frames that show both, over at least ``PART_MIN`` of them, and shown together in
  ``PART_TOGETHER`` of the frames that show the commoner one: the sprites of one multi-sprite
  object. The offset keeps a sprite passing over tiled scenery from joining it; the last
  condition keeps an explosion, drawn touching every enemy it replaces, from chaining the
  enemies into one object.
- **Groups** (``groups``): the linked components; the vocabulary keeps the most exposed ones.
- **Ground** (``ground``): clusters that move with the scrolling background. A window of
  ``GROUND_WINDOW`` frames gives each tracked object a displacement; the scroll is the
  displacement most objects share (pixel-exact for scenery), when at least
  ``SCROLL_MIN_OBJECTS`` share it and it is at most ``SCROLL_MAX_PX``. A cluster is ground when
  ``GROUND_SHARE`` of its windows (at least ``GROUND_MIN``) move with the scroll within
  ``GROUND_TOL_PX``. In these vertical shooters ground things (terrain, buildings, turrets)
  don't collide with the aircraft: they stay clusters (they can be shot), but are never a
  death's cause or a pickup (``events.extract_attempt``).

Keys are ROM-derived: the outputs go under ``runs/`` only.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from .observe import Obs

HUD_MIN_SAMPLES = 600       # samples a key needs to be judged screen-fixed
HUD_MAX_POSITIONS = 16      # its most common positions ...
HUD_SHARE = 0.95            # ... hold this share of its draws
HUD_CORE_SHARE = 0.2        # draws per sample of a HUD key drawn in place, or ...
HUD_SLOT_CODES = 3          # ... codes every one of its positions shows

FAMILY_MIN_OBJECTS = 5      # objects alternating between two keys, for a family link
FAMILY_SHARE = 0.2          # ... and this share of the rarer key's multi-key objects

PART_EVERY = 4              # samples between the ones the part statistics read
PART_GAP_PX = 2.0           # box edge to box edge: touching
PART_SHARE = 0.8            # of the sampled frames showing both keys
PART_MIN = 50               # sampled frames showing both, at least
PART_TOGETHER = 0.5         # of the sampled frames showing the commoner key, both shown

GROUND_WINDOW = 60          # frames per displacement window
GROUND_STEP = 30            # frames between window starts
SCROLL_MIN_OBJECTS = 3      # objects sharing a displacement for it to be the scroll
SCROLL_MAX_PX = 60.0        # the scroll moves at most 1 px per frame
GROUND_TOL_PX = 1.5         # an object this close to the scroll's displacement moves with it
GROUND_SHARE = 0.8
GROUND_MIN = 20             # windows a cluster needs to be judged


def _entry_mask(o: Obs, mask: np.ndarray) -> np.ndarray:
    """``bool[len(o.keys)]``: the entries of the samples in ``mask``."""
    return np.repeat(mask, np.diff(o.off))


def screen_fixed(obs_list: Sequence[Obs], masks: Sequence[np.ndarray],
                 exclude: Set[int]) -> Tuple[List[int], Dict[int, Dict[str, float]]]:
    """HUD keys and, for every key drawn in place (``HUD_SHARE`` of its draws, at least
    ``HUD_MIN_SAMPLES``, at its ``HUD_MAX_POSITIONS`` most common positions), its draws, that
    share, its draws per sample and the fewest codes one of its positions shows.

    Drawn in place isn't enough: a boss that holds still for its fight is too. A HUD key is
    drawn at least ``HUD_CORE_SHARE`` times per sample (the score frame, the lives icon), or every
    one of its positions is a slot that shows at least ``HUD_SLOT_CODES`` codes over the run
    (a score digit's place shows every digit; a still boss's tile shows one code, flashing
    palettes)."""
    codes, counts = [], []
    n_samples = 0
    for o, m in zip(obs_list, masks):
        n_samples += int(m.sum())
        e = _entry_mask(o, m)
        k = o.keys[e].astype(np.int64)
        b = o.boxes[e].astype(np.int64)
        c = (k << 24) | ((b[:, 0] + 2048) << 12) | (b[:, 1] + 2048)
        u, n = np.unique(c, return_counts=True)
        codes.append(u)
        counts.append(n)
    if not codes:
        return [], {}
    u, inv = np.unique(np.concatenate(codes), return_inverse=True)
    n = np.bincount(inv, weights=np.concatenate(counts)).astype(np.int64)
    per: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for code, cnt in zip(u.tolist(), n.tolist()):
        per[code >> 24].append((cnt, code & 0xFFFFFF))
    fixed: Dict[int, List[int]] = {}
    stats = {}
    for key, cnts in sorted(per.items()):
        if key in exclude:
            continue
        total = sum(c for c, _ in cnts)
        if total < HUD_MIN_SAMPLES:
            continue
        top = sorted(cnts, reverse=True)[:HUD_MAX_POSITIONS]
        share = sum(c for c, _ in top) / total
        if share >= HUD_SHARE:
            fixed[key] = [p for _, p in top]
            stats[key] = {"draws": int(total), "top_share": round(share, 4),
                          "draws_per_sample": round(total / max(n_samples, 1), 4)}
    slot_codes: Dict[int, Set[int]] = defaultdict(set)
    for key, pos in fixed.items():
        for p in pos:
            slot_codes[p].add(key >> 16)
    keys = []
    for key, pos in fixed.items():
        slots = min(len(slot_codes[p]) for p in pos)
        stats[key]["slot_codes"] = slots
        if stats[key]["draws_per_sample"] >= HUD_CORE_SHARE or slots >= HUD_SLOT_CODES:
            keys.append(key)
    return sorted(keys), stats


def animation_links(obs_list: Sequence[Obs], tracks_list) -> List[Tuple[int, int]]:
    """Key pairs the tracker followed as one object, alternating (see the module docstring)."""
    n_obj: Counter = Counter()
    co: Counter = Counter()
    for o, tr in zip(obs_list, tracks_list):
        m = np.flatnonzero(tr.inst >= 0)
        if not len(m):
            continue
        samp = np.repeat(np.arange(o.n), np.diff(o.off))[m]
        inst, key = tr.inst[m], o.keys[m].astype(np.int64)
        order = np.lexsort((samp, key, inst))
        inst, key, samp = inst[order], key[order], samp[order]
        start = np.flatnonzero(np.r_[True, (np.diff(inst) != 0) | (np.diff(key) != 0)])
        g_inst, g_key = inst[start], key[start]
        g_first = samp[start]
        g_last = np.maximum.reduceat(samp, start)
        bounds = np.flatnonzero(np.diff(g_inst)) + 1
        for ks, fs, ls in zip(np.split(g_key, bounds), np.split(g_first, bounds),
                              np.split(g_last, bounds)):
            if len(ks) < 2:
                continue
            ks, fs, ls = ks.tolist(), fs.tolist(), ls.tolist()
            for k in ks:
                n_obj[k] += 1
            for i in range(len(ks)):
                for j in range(i + 1, len(ks)):
                    # Alternating: each key shown before and after the other.
                    if max(fs[i], fs[j]) < min(ls[i], ls[j]):
                        co[(ks[i], ks[j])] += 1
    return sorted(p for p, n in co.items()
                  if n >= FAMILY_MIN_OBJECTS and n >= FAMILY_SHARE * min(n_obj[p[0]], n_obj[p[1]]))


def part_links(obs_list: Sequence[Obs], masks: Sequence[np.ndarray],
               exclude: Set[int]) -> List[Tuple[int, int]]:
    """Key pairs drawn touching at one offset in most frames that show both (see the module
    docstring)."""
    touch: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
    present: Dict[int, List[int]] = defaultdict(list)
    ex = np.array(sorted(exclude), dtype=np.int64)
    base = 0
    for o, m in zip(obs_list, masks):
        for s in np.flatnonzero(m)[::PART_EVERY]:
            a, b = o.off[s], o.off[s + 1]
            k = o.keys[a:b].astype(np.int64)
            keep = ~np.isin(k, ex)
            k, bx = k[keep], o.boxes[a:b][keep].astype(np.float64)
            uk = np.unique(k)
            for key in uk.tolist():
                present[key].append(base + int(s))
            if len(uk) < 2:
                continue
            x0, y0 = bx[:, 0], bx[:, 1]
            x1, y1 = x0 + bx[:, 2], y0 + bx[:, 3]
            dx = np.maximum(0, np.maximum(x0[:, None] - x1[None, :], x0[None, :] - x1[:, None]))
            dy = np.maximum(0, np.maximum(y0[:, None] - y1[None, :], y0[None, :] - y1[:, None]))
            near = (np.hypot(dx, dy) <= PART_GAP_PX) & (k[:, None] < k[None, :])
            i, j = np.nonzero(near)
            dxy = (bx[j, :2] - bx[i, :2]).astype(np.int64).tolist()
            for pair, d in set(zip(zip(k[i].tolist(), k[j].tolist()), map(tuple, dxy))):
                touch[pair][d] += 1
        base += o.n
    pres = {k: np.array(v, dtype=np.int64) for k, v in present.items()}
    out = []
    for (a, b), offs in sorted(touch.items()):
        n = offs.most_common(1)[0][1]
        if n < PART_MIN:
            continue
        both = len(np.intersect1d(pres[a], pres[b], assume_unique=True))
        if (both >= PART_MIN and n >= PART_SHARE * both
                and both >= PART_TOGETHER * max(len(pres[a]), len(pres[b]))):
            out.append((a, b))
    return out


def groups(keys: Sequence[int], links: Sequence[Tuple[int, int]]) -> List[List[int]]:
    """The linked components of ``keys`` (sorted lists, sorted by their first key)."""
    parent = {int(k): int(k) for k in keys}

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        if a in parent and b in parent:
            ra, rb = root(a), root(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    out: Dict[int, List[int]] = defaultdict(list)
    for k in sorted(parent):
        out[root(k)].append(k)
    return sorted(out.values())


def group_frames(obs_list: Sequence[Obs], masks: Sequence[np.ndarray],
                 group_of: Dict[int, int], n_groups: int) -> np.ndarray:
    """Frames on screen per group (a sample stands for the frames since the one before)."""
    out = np.zeros(n_groups, dtype=np.int64)
    for o, m in zip(obs_list, masks):
        if not o.n:
            continue
        gap = np.diff(o.frame, prepend=o.frame[0] - 1).astype(np.int64)
        samp = np.repeat(np.arange(o.n), np.diff(o.off))
        g = np.array([group_of.get(int(k), -1) for k in o.keys], dtype=np.int64)
        e = (g >= 0) & m[samp]
        u = np.unique(samp[e] * n_groups + g[e])
        np.add.at(out, u % n_groups, gap[u // n_groups])
    return out


def ground(obs_list: Sequence[Obs], masks: Sequence[np.ndarray], tracks_list,
           hud: Set[int], n_clusters: int) -> Tuple[List[int], Dict[int, Dict[str, float]]]:
    """Ground cluster indices and, per cluster with windows, ``{windows, with_scroll}``."""
    tot = np.zeros(n_clusters, dtype=np.int64)
    with_ = np.zeros(n_clusters, dtype=np.int64)
    hud_a = np.array(sorted(hud), dtype=np.int64)
    for o, m, tr in zip(obs_list, masks, tracks_list):
        if not o.n:
            continue
        cen = o.boxes[:, :2].astype(np.float64) + o.boxes[:, 2:4] / 2.0
        ok_e = (tr.inst >= 0) & ~np.isin(o.keys, hud_a)
        fr = o.frame.astype(np.int64)
        starts = np.unique(np.searchsorted(fr, np.arange(fr[0], fr[-1] + 1, GROUND_STEP)))
        for s in starts.tolist():
            if s >= o.n or not m[s]:
                continue
            s2 = int(np.searchsorted(fr, fr[s] + GROUND_WINDOW))
            # The sample a window later (the first one at or after it, within a step).
            if s2 >= o.n or fr[s2] - fr[s] > GROUND_WINDOW + GROUND_STEP or not m[s2]:
                continue
            a, b = o.off[s], o.off[s + 1]
            a2, b2 = o.off[s2], o.off[s2 + 1]
            e1 = np.arange(a, b)[ok_e[a:b]]
            e2 = np.arange(a2, b2)[ok_e[a2:b2]]
            later = dict(zip(tr.inst[e2].tolist(), e2.tolist()))
            d, cl = [], []
            for j in e1.tolist():
                j2 = later.get(int(tr.inst[j]))
                if j2 is not None:
                    d.append(cen[j2] - cen[j])
                    cl.append(int(tr.cluster[j]))
            if len(d) < SCROLL_MIN_OBJECTS:
                continue
            d = np.array(d)
            r = np.round(d).astype(np.int64)
            (mode, cnt), = Counter(map(tuple, r.tolist())).most_common(1)
            if cnt < SCROLL_MIN_OBJECTS or max(abs(mode[0]), abs(mode[1])) > SCROLL_MAX_PX:
                continue
            moving = (np.abs(d - np.array(mode, dtype=np.float64)) <= GROUND_TOL_PX).all(axis=1)
            for c, w in zip(cl, moving.tolist()):
                if c >= 0:
                    tot[c] += 1
                    with_[c] += int(w)
    stats = {c: {"windows": int(tot[c]), "with_scroll": round(float(with_[c] / tot[c]), 4)}
             for c in range(n_clusters) if tot[c]}
    keys = [c for c in range(n_clusters)
            if tot[c] >= GROUND_MIN and with_[c] >= GROUND_SHARE * tot[c]]
    return keys, stats
