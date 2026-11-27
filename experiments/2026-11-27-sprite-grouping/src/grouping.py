"""The four grouping arms (plan.md, "Grouping arms").

Each arm takes one frame's listed-visible sprites (a structured array of shard_io.SPRITE_DTYPE
records) plus the two previous frames' visible sprites, and returns a partition: an int array,
one object label per sprite, labels 0..k-1 numbered by each object's smallest member index.
Every decision depends on record contents only (never on list position), so a partition is
invariant to permuting the list (checks/check_grouping.py).
"""

import numpy as np

from shard_io import FLAG_VISIBLE

GAP_PX = 1  # spatial: boxes touch or overlap with a gap of at most this, in x and in y
VEL_PX = 1  # motion: displacements agree within this, in x and y
MATCH_PX = 16  # motion: previous-frame match radius
TABLE_GAP_PX = 4  # motion_table: merge-rule box distance
TABLE_MIN = 2  # motion_table: minimum training occurrences of a code pair

ARMS = ("singleton", "spatial", "motion", "motion_table")


def visible(records):
    return records[(records["flags"] & FLAG_VISIBLE) != 0]


def boxes(sp):
    """int64[n, 4]: x0, y0, x1, y1 (x1, y1 exclusive), unclipped."""
    x = sp["x"].astype(np.int64)
    y = sp["y"].astype(np.int64)
    return np.stack([x, y, x + sp["width"].astype(np.int64), y + sp["height"].astype(np.int64)], 1)


def box_gaps(b):
    """Pairwise gaps in x and y (negative when overlapping)."""
    gx = np.maximum(b[:, None, 0], b[None, :, 0]) - np.minimum(b[:, None, 2], b[None, :, 2])
    gy = np.maximum(b[:, None, 1], b[None, :, 1]) - np.minimum(b[:, None, 3], b[None, :, 3])
    return gx, gy


def components(n, links):
    """links: bool[n, n] symmetric. Returns labels numbered by smallest member index."""
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ii, jj = np.nonzero(np.triu(links, 1))
    for i, j in zip(ii.tolist(), jj.tolist()):
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    _, labels = np.unique(roots, return_inverse=True)
    # np.unique sorts roots ascending, and each root is its component's smallest index.
    return labels.astype(np.int64)


def spatial_links(sp, gap=GAP_PX):
    n = len(sp)
    if n == 0:
        return np.zeros((0, 0), bool)
    b = boxes(sp)
    gx, gy = box_gaps(b)
    same = (sp["palette"][:, None] == sp["palette"][None, :]) & (
        sp["priority"][:, None] == sp["priority"][None, :]
    )
    links = same & (gx <= gap) & (gy <= gap)
    np.fill_diagonal(links, False)
    return links


def displacement(cur, prev, radius=MATCH_PX):
    """For each sprite in cur, (dx, dy, matched index into prev) to the prev sprite with the same
    code and palette nearest in position (Euclidean on the top-left corner, <= radius). Ties go
    to the smaller (dx, dy) lexicographically, a content-based rule. Unmatched: known False."""
    n = len(cur)
    d = np.zeros((n, 2), np.int64)
    known = np.zeros(n, bool)
    idx = np.full(n, -1, np.int64)
    if n == 0 or len(prev) == 0:
        return d, known, idx
    cx, cy = cur["x"].astype(np.int64), cur["y"].astype(np.int64)
    px, py = prev["x"].astype(np.int64), prev["y"].astype(np.int64)
    same = (cur["code"][:, None] == prev["code"][None, :]) & (
        cur["palette"][:, None] == prev["palette"][None, :]
    )
    dx = cx[:, None] - px[None, :]
    dy = cy[:, None] - py[None, :]
    d2 = dx * dx + dy * dy
    ok = same & (d2 <= radius * radius)
    # lexicographic (d2, dx, dy) as one integer key; |dx|, |dy| <= radius inside ok
    span = 2 * radius + 1
    key = (d2 * span + (dx + radius)) * span + (dy + radius)
    big = np.iinfo(np.int64).max
    key = np.where(ok, key, big)
    best = np.argmin(key, axis=1)
    known = ok[np.arange(n), best]
    idx = np.where(known, best, -1)
    d[:, 0] = np.where(known, dx[np.arange(n), best], 0)
    d[:, 1] = np.where(known, dy[np.arange(n), best], 0)
    return d, known, idx


def motion_links(sp, prev1, prev2, gap=GAP_PX, vel=VEL_PX):
    links = spatial_links(sp, gap)
    n = len(sp)
    if n == 0:
        return links
    d1, k1, m1 = displacement(sp, prev1)
    # f-1 -> f-2 displacement of each sprite's matched f-1 sprite
    pd, pk, _ = displacement(prev1, prev2)
    # The matched f-1 index only looks up that sprite's own displacement; identical f-1
    # records give identical displacements, so ties among them don't break invariance.
    d2 = np.zeros_like(d1)
    k2 = np.zeros_like(k1)
    has = m1 >= 0
    d2[has] = pd[m1[has]]
    k2[has] = pk[m1[has]]

    def agree(d, k):
        both = k[:, None] & k[None, :]
        close = (np.abs(d[:, None, 0] - d[None, :, 0]) <= vel) & (np.abs(d[:, None, 1] - d[None, :, 1]) <= vel)
        return ~both | close

    return links & agree(d1, k1) & agree(d2, k2)


def pair_key(a, b):
    a, b = int(a), int(b)
    return (a, b) if a <= b else (b, a)


class Tables:
    """motion_table's per-game tables, learned from one capture's labelled frames."""

    def __init__(self, merge_pairs, split_pairs, code_role):
        self.merge_pairs = merge_pairs  # set of (code, code)
        self.split_pairs = split_pairs  # set of (code, code)
        self.code_role = code_role  # code -> role


def table_links(sp, prev1, prev2, tables, gap=GAP_PX, vel=VEL_PX):
    links = motion_links(sp, prev1, prev2, gap, vel).copy()
    n = len(sp)
    if n == 0:
        return links
    codes = sp["code"].tolist()
    gx, gy = box_gaps(boxes(sp))
    for i in range(n):
        for j in range(i + 1, n):
            k = pair_key(codes[i], codes[j])
            if links[i, j] and k in tables.split_pairs:
                links[i, j] = links[j, i] = False
            if k in tables.merge_pairs and gx[i, j] <= TABLE_GAP_PX and gy[i, j] <= TABLE_GAP_PX:
                links[i, j] = links[j, i] = True
    return links


def group(arm, sp, prev1, prev2, tables=None, gap=GAP_PX, vel=VEL_PX):
    """Partition labels for the visible sprites sp of frame f."""
    n = len(sp)
    if arm == "singleton":
        return np.arange(n, dtype=np.int64)
    if arm == "spatial":
        return components(n, spatial_links(sp, gap))
    if arm == "motion":
        return components(n, motion_links(sp, prev1, prev2, gap, vel))
    if arm == "motion_table":
        return components(n, table_links(sp, prev1, prev2, tables, gap, vel))
    raise ValueError(arm)
