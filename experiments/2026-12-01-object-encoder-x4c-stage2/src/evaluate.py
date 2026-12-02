"""Scoring a segmenter on the evaluation clips (plan.md, Method, "Metrics" and the breakdown
table). A segmenter gives, per evaluation clip, a label map of the clip's last frame (and for a
tracking model, of the frame before), plus the active segment ids.
"""

import numpy as np

import metrics as M
import stats

ROLE_BULLET = ("enemy_bullet", "player_shot")
ROLE_HUD = ("hud",)


class GroundTruth:
    """Per evaluation clip (source index, end sample s): owner plane, list, and per visible
    sprite its size bin, static flag and role flags."""

    def __init__(self, sources, eval_samples, shifts, T):
        self.items = []
        for si, samples in enumerate(eval_samples):
            src = sources[si]
            for s in samples:
                self.items.append((si, int(s)))
        self.sources = sources
        self.shifts = shifts
        self.T = T

    def frame(self, si, s):
        src = self.sources[si]
        return src.mask(s), src.sprites(s)

    def static_flags(self, si, s, cur_list):
        """True per entry of cur_list when its screen displacement equals the scroll shift
        within 1 px on every pair of the clip (linked by code/palette, nearest)."""
        src = self.sources[si]
        ok = np.ones(len(cur_list), bool)
        idx = np.arange(len(cur_list))
        lst = cur_list
        for j in range(s, s - self.T + 1, -1):
            prev = src.sprites(j - 1)
            link, disp = M.link_sprites(prev, lst)
            sh = self.shifts[si][j]
            good = (link >= 0) & (np.abs(disp[:, 0] - sh[0]) <= 1) & (np.abs(disp[:, 1] - sh[1]) <= 1)
            ok[idx] &= good
            keep = link >= 0
            idx = idx[keep]
            lst = prev[link[keep]]
            if len(lst) == 0:
                break
        # Entries whose chain broke were already set False by `good` at the break.
        return ok


def role_flags(src, lst, ids):
    if src.roles is None:
        return None, None
    roles = [src.roles.get((int(lst["code"][i]), int(lst["palette"][i]))) for i in ids]
    return np.array([r in ROLE_BULLET for r in roles]), np.array([r in ROLE_HUD for r in roles])


def score(gt, segment_fn, track=False):
    """segment_fn(item index) -> dict(labels=int[H, W], active=ids or None, and when track:
    labels_prev=int[H, W]). Returns per-sprite and per-frame tables."""
    rows = []
    frames = []
    for fi, (si, s) in enumerate(gt.items):
        src = gt.sources[si]
        seg = segment_fn(fi)
        owner, lst = gt.frame(si, s)
        r = M.evaluate_frame(seg["labels"], owner, len(lst), seg.get("active"))
        ids = r["vis_ids"]
        n_vis = len(ids)
        static = gt.static_flags(si, s, lst)[ids] if n_vis else np.zeros(0, bool)
        bullet, hud = role_flags(src, lst, ids)
        tc_num = tc_den = 0
        if track and n_vis:
            owner_p, lst_p = gt.frame(si, s - 1)
            rp = M.evaluate_frame(seg["labels_prev"], owner_p, len(lst_p))
            link, _ = M.link_sprites(lst_p, lst)
            slot_prev = np.full(len(lst_p), -1, np.int64)
            slot_prev[rp["vis_ids"]] = rp["slot"]
            for j, i in enumerate(ids):
                if r["matched"][j] and link[i] >= 0 and slot_prev[link[i]] >= 0:
                    tc_den += 1
                    tc_num += int(slot_prev[link[i]] == r["slot"][j])
        for j in range(n_vis):
            rows.append(
                (
                    fi,
                    int(M.size_bin(np.array([r["vis_px"][j]]))[0]),
                    bool(static[j]),
                    -1 if bullet is None else int(bullet[j]),
                    -1 if hud is None else int(hud[j]),
                    bool(r["matched"][j]),
                    bool(r["merged"][j]),
                    bool(r["split"][j]),
                )
            )
        frames.append((si, n_vis, r["n_active"], r["n_active_fp"], tc_num, tc_den))
    rows = np.array(rows, dtype=[("f", "i8"), ("size", "i8"), ("static", "?"), ("bullet", "i8"), ("hud", "i8"), ("matched", "?"), ("merged", "?"), ("split", "?")])
    frames = np.array(frames, dtype=[("src", "i8"), ("n_vis", "i8"), ("n_active", "i8"), ("n_fp", "i8"), ("tc_num", "i8"), ("tc_den", "i8")])
    return rows, frames


def per_frame(rows, n_frames, mask, value):
    """Per-frame numerator (value over masked rows) and denominator (masked rows)."""
    f = rows["f"][mask]
    return (np.bincount(f, weights=value[mask].astype(np.float64), minlength=n_frames), np.bincount(f, minlength=n_frames).astype(np.float64))


def summarise(rows, frames, prefix, track=False):
    """Metrics (value, n, ci) named `<prefix><metric>`, and the breakdown table."""
    nf = len(frames)
    strata = frames["src"]
    out = {}
    all_ = np.ones(len(rows), bool)

    def put(name, num, den):
        v, lo, hi, n = stats.pooled_ratio(num, den, strata)
        out[prefix + name] = {"value": v, "unit": "1", "n": n, "ci": {"low": lo, "high": hi, "level": stats.LEVEL}}

    m = rows["matched"]
    put("obj_recall_all", *per_frame(rows, nf, all_, m))
    for b, name in enumerate(M.SIZE_BINS):
        put("obj_recall_" + name, *per_frame(rows, nf, rows["size"] == b, m))
    put("obj_recall_static", *per_frame(rows, nf, rows["static"], m))
    put("obj_recall_moving", *per_frame(rows, nf, ~rows["static"], m))
    if (rows["bullet"] >= 0).any():
        put("obj_recall_bullets", *per_frame(rows, nf, rows["bullet"] == 1, m))
        put("obj_recall_hud", *per_frame(rows, nf, rows["hud"] == 1, m))
    put("merge_rate", *per_frame(rows, nf, all_, rows["merged"]))
    put("split_rate", *per_frame(rows, nf, all_, rows["split"]))
    put("hidden_fp_rate", frames["n_fp"].astype(float), frames["n_active"].astype(float))
    if track:
        put("track_consistency", frames["tc_num"].astype(float), frames["tc_den"].astype(float))
    num, den = per_frame(rows, nf, all_, m)
    ok = den > 0
    x = frames["n_vis"][ok] / 10.0
    y = num[ok] / den[ok]
    v, lo, hi, n = stats.slope_ci(x, y, strata[ok])
    out[prefix + "recall_count_slope"] = {"value": v, "unit": "recall per +10 sprites", "n": n, "ci": {"low": lo, "high": hi, "level": stats.LEVEL}}
    out[prefix + "mean_visible_per_frame"] = {"value": float(frames["n_vis"].mean()), "unit": "sprites", "n": nf}
    # Breakdown: count bin x size bin x moving/static.
    cb = np.array([M.count_bin(int(n)) for n in frames["n_vis"]])
    table = []
    for c in range(len(M.COUNT_EDGES) + 1):
        for b, sname in enumerate(M.SIZE_BINS):
            for st in (False, True):
                sel = (cb[rows["f"]] == c) & (rows["size"] == b) & (rows["static"] == st)
                table.append(
                    {
                        "count_bin": c,
                        "size": sname,
                        "motion": "static" if st else "moving",
                        "sprites": int(sel.sum()),
                        "matched": int(rows["matched"][sel].sum()),
                        "frames": int(len(np.unique(rows["f"][sel]))),
                    }
                )
    return out, table
