"""check_alignment (data): over 50 frames per capture with moving sprites, the share of changed
pixels (frame f vs f - 1) inside the union of list f's and list f - 1's visible boxes is
largest at list offset 0 among offsets -2..2.

"Changed pixels" are taken after compensating the background scroll: frame f - 1 is shifted
by the whole-pixel offset (within SCROLL_PX in x and y) that leaves the fewest changed pixels,
and a SCROLL_PX border is ignored. Without it the scrolling background dominates the changed
pixels and the shares are flat across offsets (results.md, "Deviations")."""

import numpy as np

from shard_io import FLAG_VISIBLE

OFFSETS = (-2, -1, 0, 1, 2)
N_FRAMES = 50
SCROLL_PX = 4


def mask_of(sh, li):
    w, h = sh.screen
    m = np.zeros((h, w), bool)
    for r in sh.sprites(li):
        if not (r["flags"] & FLAG_VISIBLE):
            continue
        x0, y0 = max(int(r["x"]), 0), max(int(r["y"]), 0)
        x1, y1 = min(int(r["x"]) + int(r["width"]), w), min(int(r["y"]) + int(r["height"]), h)
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = True
    return m


def frames_with_motion(sh, n=N_FRAMES):
    n_rec = np.diff(sh.sprite_offsets)
    cand = []
    for li in range(3, sh.n_lists - 3):
        if n_rec[li] >= 1000 or n_rec[li - 1] >= 1000 or li not in sh.sample_of_list or li - 1 not in sh.sample_of_list:
            continue
        cand.append(li)
    pick = []
    for li in np.array(cand)[np.linspace(0, len(cand) - 1, 4 * n).astype(int)].tolist():
        a, b = sh.sprites(li), sh.sprites(li - 1)
        moved = len(a) != len(b) or bool(np.any(a["x"] != b["x"]) or np.any(a["y"] != b["y"]))
        if len(a) and moved:
            pick.append(li)
        if len(pick) == n:
            break
    return pick


def changed_pixels(a, b, r=SCROLL_PX):
    best = None
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            c = np.any(a != np.roll(b, (dy, dx), (0, 1)), axis=2)
            c[:r] = c[-r:] = False
            c[:, :r] = c[:, -r:] = False
            k = int(c.sum())
            # ties: smallest |shift|, then (dx, dy)
            key = (k, abs(dx) + abs(dy), dx, dy)
            if best is None or key < best[0]:
                best = (key, c)
    return best[1]


def best_offset(sh, n=N_FRAMES):
    share = {}
    lis = frames_with_motion(sh, n)
    inside = {o: 0 for o in OFFSETS}
    changed_tot = 0
    for li in lis:
        a, b = sh.frame_of_list(li), sh.frame_of_list(li - 1)
        changed = changed_pixels(a, b)
        changed_tot += int(changed.sum())
        for o in OFFSETS:
            if not (2 <= li + o - 1 and li + o < sh.n_lists):
                continue
            u = mask_of(sh, li + o) | mask_of(sh, li + o - 1)
            inside[o] += int((changed & u).sum())
    for o in OFFSETS:
        share[o] = inside[o] / changed_tot if changed_tot else 0.0
    return max(OFFSETS, key=lambda o: (share[o], -abs(o))), share, len(lis)


def run(shards, expect=0):
    out = []
    for sh in shards:
        o, share, n = best_offset(sh)
        assert o == expect, "%s: best list offset %d (shares %s), expected %d" % (sh.source_id, o, share, expect)
        out.append("%s: offset %d best of %d frames (share %.3f vs next %.3f)" % (
            sh.source_id, o, n, share[o], max(v for k, v in share.items() if k != o)))
    return "; ".join(out)
