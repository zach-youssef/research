"""Object metrics against the owner plane (plan.md, Method, "Metrics").

Ground truth: every list entry i with visible pixels in the owner plane (code 1 + i) is one
object; its pixels are its mask. A prediction is a label map int[H, W] of segment ids 0..K-1
(-1: no segment).

Matching: Hungarian matching of segments to sprites. A (segment, sprite) pair is valid when its
IoU >= 0.5, or, for a sprite whose visible pixels span under 16 px in both dimensions, when the
segment's centroid is within 2 native px of the sprite's and the segment covers >= 50% of the
sprite's pixels. The assignment maximises the number of valid pairs (ties broken by IoU); a
sprite is matched when its assigned pair is valid.
"""

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

SIZE_BINS = ("tiny", "small", "large")  # < 36, 36-255, >= 256 visible px
COUNT_EDGES = (20, 40, 60)  # per-frame visible count bins [0,20), [20,40), [40,60), [60,inf)
SMALL_DIM = 16
CENTROID_PX = 2.0


def size_bin(vis):
    return np.where(vis < 36, 0, np.where(vis < 256, 1, 2))


def count_bin(n):
    return int(np.searchsorted(COUNT_EDGES, n, side="right"))


def gt_index(owner, n_list):
    """Sprite index per pixel (-1: not a sprite) from an owner plane."""
    o = owner.astype(np.int64)
    g = o - 1
    g[(o < 1) | (o > n_list)] = -1
    return g


def evaluate_frame(labels, owner, n_list, active=None):
    """Match one frame. Returns a dict with per-sprite arrays (visible sprites only, in list
    order) and per-segment counts.

    active: segment ids counted for hidden_fp (default: every segment present).
    """
    g = gt_index(owner, n_list)
    lab = labels.astype(np.int64)
    k = int(lab.max()) + 1 if lab.size and lab.max() >= 0 else 0
    lab_n = np.where(lab < 0, k, lab)  # k = "no segment"
    n = n_list
    joint = np.bincount((lab_n * (n + 1) + (g + 1)).ravel(), minlength=(k + 1) * (n + 1)).reshape(k + 1, n + 1)
    vis = joint[:, 1:].sum(0)  # visible px per list entry
    vis_ids = np.nonzero(vis > 0)[0]
    out = {"vis_ids": vis_ids, "vis_px": vis[vis_ids]}
    m = len(vis_ids)
    seg_area = joint[:k].sum(1)
    seg_on_sprite = joint[:k, 1:].sum(1)
    if active is None:
        active = np.nonzero(seg_area > 0)[0]
    active = np.asarray(active, dtype=np.int64)
    # An active slot may win no pixel of the argmax map (ids >= k): area 0, so a false positive.
    a_area = np.zeros(len(active), np.int64)
    a_on = np.zeros(len(active), np.int64)
    inside = active < k
    a_area[inside] = seg_area[active[inside]]
    a_on[inside] = seg_on_sprite[active[inside]]
    out["n_active"] = int(len(active))
    out["n_active_fp"] = int(np.count_nonzero(a_on < 0.5 * np.maximum(a_area, 1)))
    if m == 0:
        for key in ("matched", "merged", "split"):
            out[key] = np.zeros(0, bool)
        out["slot"] = np.zeros(0, np.int64)
        return out
    inter = joint[:k, 1:][:, vis_ids].astype(np.float64)  # [k, m]
    area_g = vis[vis_ids].astype(np.float64)
    union = seg_area[:, None] + area_g[None, :] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    cover = inter / area_g[None, :]
    # Small sprites: bounding box of visible pixels, centroids.
    sl = ndimage.find_objects((g + 1).astype(np.int64), max_label=n)
    small = np.zeros(m, bool)
    for j, i in enumerate(vis_ids):
        s = sl[i]
        small[j] = (s[0].stop - s[0].start) < SMALL_DIM and (s[1].stop - s[1].start) < SMALL_DIM
    valid = iou >= 0.5
    if small.any() and k > 0:
        h, w = owner.shape
        yy, xx = np.mgrid[0:h, 0:w]
        gi = (g + 1).ravel()
        gy = np.bincount(gi, weights=yy.ravel(), minlength=n + 1)[1:][vis_ids] / area_g
        gx = np.bincount(gi, weights=xx.ravel(), minlength=n + 1)[1:][vis_ids] / area_g
        li = lab_n.ravel()
        sa = np.maximum(np.bincount(li, minlength=k + 1)[:k], 1)
        sy = np.bincount(li, weights=yy.ravel(), minlength=k + 1)[:k] / sa
        sx = np.bincount(li, weights=xx.ravel(), minlength=k + 1)[:k] / sa
        dist = np.hypot(sy[:, None] - gy[None, :], sx[:, None] - gx[None, :])
        valid |= small[None, :] & (dist <= CENTROID_PX) & (cover >= 0.5)
    matched = np.zeros(m, bool)
    slot = np.full(m, -1, np.int64)
    if k > 0:
        score = valid * (1.0 + iou)
        r, c = linear_sum_assignment(-score)
        ok = valid[r, c]
        matched[c[ok]] = True
        slot[c[ok]] = r[ok]
        best = cover.argmax(0)
        best_cov = cover.max(0)
        holds = best_cov >= 0.5
        cnt = np.bincount(best[holds], minlength=k)
        merged = holds & (cnt[best] >= 2)
        split = (~holds) & ((cover >= 0.2).sum(0) >= 2)
    else:
        merged = np.zeros(m, bool)
        split = np.zeros(m, bool)
    out.update(matched=matched, merged=merged, split=split, slot=slot, small=small)
    return out


def link_sprites(prev_list, cur_list, max_dist=16):
    """Per entry of cur_list, the index of the same sprite in prev_list (same code and palette,
    nearest top-left within max_dist px), or -1; and its displacement (dy, dx)."""
    link = np.full(len(cur_list), -1, np.int64)
    disp = np.zeros((len(cur_list), 2), np.int64)
    if len(prev_list) == 0 or len(cur_list) == 0:
        return link, disp
    key_p = prev_list["code"].astype(np.int64) * 64 + prev_list["palette"]
    key_c = cur_list["code"].astype(np.int64) * 64 + cur_list["palette"]
    for i in range(len(cur_list)):
        cand = np.nonzero(key_p == key_c[i])[0]
        if len(cand) == 0:
            continue
        dy = cur_list["y"][i].astype(np.int64) - prev_list["y"][cand].astype(np.int64)
        dx = cur_list["x"][i].astype(np.int64) - prev_list["x"][cand].astype(np.int64)
        d = np.hypot(dy, dx)
        j = int(np.argmin(d))
        if d[j] <= max_dist:
            link[i] = cand[j]
            disp[i] = (dy[j], dx[j])
    return link, disp
