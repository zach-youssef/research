"""Scroll compensation and common-fate motion (plan.md, Method, "Model" and "Arms" M0).

Conventions. A shift s = (dy, dx) between frames prev and cur means cur(p) ~= prev(p - s), so
np.roll(prev, s, axis=(0, 1)) lines prev up with cur. Displacements of a cell (object motion
beyond the scroll) use the same convention against the compensated previous frame.
"""

import numpy as np
import torch
import torch.nn.functional as F

MAX_SHIFT = 16
SEARCH = 6
CELL = 4
WIN = 8
# A cell whose mean absolute difference (summed over RGB, 0-255 scale) at zero displacement is
# below this has no residual motion; displacement 0.
STILL_SAD = 6.0
# Tie-break towards small displacements: added to the window's mean SAD per pixel of |d|_1.
DISP_PENALTY = 1.0
# M0 foreground: a pixel whose compensated absolute difference (summed over RGB) exceeds this.
FG_DIFF = 30


def gray(frame):
    f = frame.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def phase_shift(prev, cur, max_shift=MAX_SHIFT):
    """Dominant integer translation s with cur(p) ~= prev(p - s), |s| <= max_shift per axis."""
    a = gray(prev)
    b = gray(cur)
    a = a - a.mean()
    b = b - b.mean()
    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-6
    c = np.fft.irfft2(r, s=a.shape)
    h, w = a.shape
    m = max_shift
    # Window of shifts -m..m on both axes (wrapping indices).
    ys = np.r_[0 : m + 1, h - m : h]
    xs = np.r_[0 : m + 1, w - m : w]
    sub = c[np.ix_(ys, xs)]
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    dy = int(ys[iy])
    dx = int(xs[ix])
    if dy > h // 2:
        dy -= h
    if dx > w // 2:
        dx -= w
    return dy, dx


def shifts_for(frames):
    """Shift between each consecutive pair of a sequence: int[len - 1, 2]."""
    return np.array([phase_shift(frames[i - 1], frames[i]) for i in range(1, len(frames))], dtype=np.int64).reshape(-1, 2)


def compensate(prev, shift):
    """prev rolled by shift (torch [..., C, H, W]) and the valid mask (False where it wrapped)."""
    dy, dx = int(shift[0]), int(shift[1])
    out = torch.roll(prev, shifts=(dy, dx), dims=(-2, -1))
    h, w = prev.shape[-2:]
    valid = torch.ones((h, w), dtype=torch.bool, device=prev.device)
    if dy > 0:
        valid[:dy] = False
    elif dy < 0:
        valid[dy:] = False
    if dx > 0:
        valid[:, :dx] = False
    elif dx < 0:
        valid[:, dx:] = False
    return out, valid


def residuals(clip, shifts):
    """clip float [B, T, 3, H, W] (0-255), shifts int [B, T-1, 2].

    Returns comp [B, T-1, 3, H, W] (each frame's previous frame, compensated), and the signed
    residual cur - comp, zeroed where the roll wrapped, [B, T-1, 3, H, W].
    """
    b, t = clip.shape[:2]
    comps = []
    res = []
    for i in range(b):
        ci = []
        ri = []
        for j in range(1, t):
            c, v = compensate(clip[i, j - 1], shifts[i, j - 1])
            ci.append(c)
            ri.append((clip[i, j] - c) * v)
        comps.append(torch.stack(ci))
        res.append(torch.stack(ri))
    return torch.stack(comps), torch.stack(res)


def block_match(cur, comp, search=SEARCH, cell=CELL, win=WIN):
    """Per cell displacement d minimising the window SAD between cur(p) and comp(p - d).

    cur, comp: float [N, 3, H, W] (0-255). Returns disp int [N, 2, H/cell, W/cell] (dy, dx)
    and the zero-displacement SAD [N, H/cell, W/cell].
    """
    pad = (win - cell) // 2
    best = None
    best_d = None
    sad0 = None
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            sh = torch.roll(comp, shifts=(dy, dx), dims=(-2, -1))
            d = (cur - sh).abs().sum(1, keepdim=True)
            sad = F.avg_pool2d(d, win, stride=cell, padding=pad, count_include_pad=False)[:, 0]
            if dy == 0 and dx == 0:
                sad0 = sad
            score = sad + DISP_PENALTY * (abs(dy) + abs(dx))
            if best is None:
                best = score
                best_d = torch.zeros(score.shape + (2,), dtype=torch.int64, device=cur.device)
                best_d[..., 0] = dy
                best_d[..., 1] = dx
            else:
                better = score < best
                best = torch.where(better, score, best)
                best_d[..., 0] = torch.where(better, torch.full_like(best_d[..., 0], dy), best_d[..., 0])
                best_d[..., 1] = torch.where(better, torch.full_like(best_d[..., 1], dx), best_d[..., 1])
    still = sad0 < STILL_SAD
    best_d[still] = 0
    return best_d.permute(0, 3, 1, 2).contiguous(), sad0


def motion_targets(clip, shifts):
    """Encoder inputs and motion targets for a batch of clips.

    clip uint8 or float [B, T, H, W, 3] (0-255); shifts int [B, T-1, 2].
    Returns rgb float [B, T, 3, H, W] in [0, 1], diff float [B, T, 3, H, W] (frame 0's is
    zero) in [-1, 1], disp float [B, T-1, 2, H/4, W/4] in px.
    """
    x, diff, comp = motion_inputs(clip, shifts)
    return x / 255.0, diff, displacements(x, comp)


def motion_inputs(clip, shifts):
    """The part of motion_targets every step needs: x float [B, T, 3, H, W] (0-255), diff (as
    motion_targets) and comp (residuals')."""
    x = clip.float().permute(0, 1, 4, 2, 3).contiguous()
    comp, res = residuals(x, shifts)
    diff = torch.cat([torch.zeros_like(x[:, :1]), res], 1) / 255.0
    return x, diff, comp


def displacements(x, comp):
    """The block-match displacement targets of motion_targets: float [B, T-1, 2, H/4, W/4]. A
    pair's value depends only on its two frames and their shift, so they can be computed once
    per frame pair and cached (main.disp_cache; the loader then yields them)."""
    b, t, c, h, w = x.shape
    cur = x[:, 1:].reshape(b * (t - 1), c, h, w)
    disp, _ = block_match(cur, comp.reshape(b * (t - 1), c, h, w))
    return disp.reshape(b, t - 1, 2, h // CELL, w // CELL).float()


# --- M0, motion-only common-fate components ------------------------------------------------------


def m0_fg_disp(prev, cur, shifts, device="cpu"):
    """Foreground masks and cell displacements of a batch of frame pairs.

    prev, cur uint8 [N, H, W, 3]; shifts int [N, 2] (all zero for M0-raw).
    Returns fg bool [N, H, W] and disp int [N, 2, H/4, W/4] (numpy).
    """
    with torch.no_grad():
        p = torch.from_numpy(np.ascontiguousarray(prev)).to(device).float().permute(0, 3, 1, 2)
        c = torch.from_numpy(np.ascontiguousarray(cur)).to(device).float().permute(0, 3, 1, 2)
        comps = []
        valids = []
        for i in range(len(p)):
            ci, vi = compensate(p[i], shifts[i])
            comps.append(ci)
            valids.append(vi)
        comp = torch.stack(comps)
        valid = torch.stack(valids)
        fg = ((c - comp).abs().sum(1) > FG_DIFF) & valid
        disp, _ = block_match(c, comp)
    return fg.cpu().numpy(), disp.cpu().numpy()


def m0_segments(fg, disp):
    """Label map int32[H, W] of the motion-only baseline for one frame (-1: no segment).

    fg bool [H, W], disp int [2, H/4, W/4] from m0_fg_disp. Cells holding a foreground pixel
    are joined to their 8-neighbours whose displacement is within 1 px per axis (common fate);
    each connected group of cells is one segment, made of its foreground pixels.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    h, w = fg.shape
    gh, gw = h // CELL, w // CELL
    cell_fg = fg[: gh * CELL, : gw * CELL].reshape(gh, CELL, gw, CELL).any(axis=(1, 3))
    idx = np.arange(gh * gw).reshape(gh, gw)
    rows = []
    cols = []
    for oy, ox in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ya = slice(0, gh - oy)
        yb = slice(oy, gh)
        if ox >= 0:
            xa = slice(0, gw - ox)
            xb = slice(ox, gw)
        else:
            xa = slice(-ox, gw)
            xb = slice(0, gw + ox)
        ok = cell_fg[ya, xa] & cell_fg[yb, xb]
        ok &= np.abs(disp[0][ya, xa] - disp[0][yb, xb]) <= 1
        ok &= np.abs(disp[1][ya, xa] - disp[1][yb, xb]) <= 1
        rows.append(idx[ya, xa][ok])
        cols.append(idx[yb, xb][ok])
    r = np.concatenate(rows)
    q = np.concatenate(cols)
    n = gh * gw
    g = coo_matrix((np.ones(len(r)), (r, q)), shape=(n, n))
    _, comp_of = connected_components(g, directed=False)
    comp_of = comp_of.reshape(gh, gw)
    # Renumber components that hold foreground cells to 0..k-1.
    lab = np.full((gh, gw), -1, dtype=np.int64)
    ids = np.unique(comp_of[cell_fg])
    remap = {int(v): i for i, v in enumerate(ids)}
    for v, i in remap.items():
        lab[(comp_of == v) & cell_fg] = i
    full = np.full((h, w), -1, dtype=np.int32)
    up = np.repeat(np.repeat(lab, CELL, 0), CELL, 1)
    full[: gh * CELL, : gw * CELL] = up
    full[~fg] = -1
    return full
