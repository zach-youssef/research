"""X4c's scoring on the confirmation frames (plan.md, Stage 1 steps 4-7, "Metrics", the remedy
trigger and the stage gates).

A segmenter here is a list of label grids (int, [gh, gw] at stride 4, one per confirmation clip,
in `GroundTruth.items` order) plus, optionally, each frame's active ids for `hidden_fp_rate`.
`score_grids` turns them into X4a's per-sprite and per-frame tables (evaluate.score);
`summary` adds X4c's extras (the split rate on large sprites, the active-slot count per count
bin); `paired_gain` is the paired stratified bootstrap of a recall difference over the same
frames. The owner planes are read only through `evaluate.GroundTruth` (scoring targets, never
model input).
"""

import hashlib
import os

import numpy as np

import evaluate as E
import metrics as M
import stats
import train as TR

KMEANS_K = 32
KMEANS_N_INIT = 4
KMEANS_SEED = 20261130

# Remedy trigger and gates (plan.md, fixed at approval).
TRIG_MERGE = 0.5
TRIG_SPLIT_LARGE = 0.2
TRIG_HIDDEN_FP = 0.5
TRIG_LARGE = 0.3
TRIG_TINY = 0.1
GATE_S1 = 0.1
GATE_S2 = 0.3

SUPPORT_GAIN = 0.05


# --- segmenters -----------------------------------------------------------------------------------


def model_grids(model, batches, cache, cfg, device, guard=None):
    """A slot model's argmax grids and active slots (alpha mass >= 4 cells, train.run_model)."""
    outs, ms = TR.run_model(model, batches, cache, cfg, device, guard)
    return [o["grid"] for o in outs], [o["active"] for o in outs], ms


def last_frame_features(cache, rows, grid, device):
    """The last frame's cached PCA features resampled to the slot grid, as the slots see them:
    [B, P, F] float32 numpy."""
    f = TR.cache_feats(cache, np.asarray(rows)[:, -1:], grid, device)
    return f[:, 0].cpu().numpy().astype(np.float32)


def kmeans_grid(feat, grid, k=KMEANS_K, n_init=KMEANS_N_INIT, seed=KMEANS_SEED):
    """Per-frame K-Means on one frame's [P, F] features: the cluster labels as a grid."""
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=min(k, len(feat)), n_init=n_init, random_state=seed)
    return km.fit_predict(feat).reshape(grid).astype(np.int16)


def kmeans_grids(batches, cache, grid, device, k=KMEANS_K, guard=None):
    out = []
    for batch in batches:
        if guard is not None:
            guard.check()
        f = last_frame_features(cache, batch[2].numpy(), grid, device)
        out.extend(kmeans_grid(x, grid, k) for x in f)
    return out


def active_from_grids(grids):
    """Active ids of a hard segmenter: every label present in its grid."""
    return [np.unique(g[g >= 0]).astype(np.int64) for g in grids]


def score_grids(gt, grids, active=None):
    if len(grids) != len(gt.items):
        raise ValueError("%d grids for %d frames" % (len(grids), len(gt.items)))
    act = active if active is not None else active_from_grids(grids)
    rows, frames = E.score(gt, lambda fi: {"labels": TR.native(grids[fi]), "active": act[fi]})
    n_used = np.array([len(np.unique(g[g >= 0])) for g in grids], np.int64)
    return rows, frames, n_used


# --- summaries ------------------------------------------------------------------------------------


def summary(rows, frames, n_used, prefix):
    """evaluate.summarise's metrics and breakdown table, plus split_rate_large, and the
    active-slot count (labels with any argmax pixel) per frame overall and per count bin, with
    merge_rate, split_rate and hidden_fp_rate per count bin (plan.md, Stage 1 step 6)."""
    m, table = E.summarise(rows, frames, prefix)
    nf = len(frames)
    large = rows["size"] == 2
    v, lo, hi, n = stats.pooled_ratio(*E.per_frame(rows, nf, large, rows["split"]), frames["src"])
    m[prefix + "split_rate_large"] = {"value": v, "unit": "1", "n": n, "ci": {"low": lo, "high": hi, "level": stats.LEVEL}}
    m[prefix + "active_slots_median"] = {"value": float(np.median(n_used)), "unit": "slots", "n": int(nf)}
    m[prefix + "active_slots_mean"] = {"value": float(np.mean(n_used)), "unit": "slots", "n": int(nf)}
    cb = np.array([M.count_bin(int(x)) for x in frames["n_vis"]])
    every = np.ones(len(rows), bool)
    rates = {"merge_rate": E.per_frame(rows, nf, every, rows["merged"]), "split_rate": E.per_frame(rows, nf, every, rows["split"]), "hidden_fp_rate": (frames["n_fp"].astype(np.float64), frames["n_active"].astype(np.float64))}
    per_bin = []
    for c in range(len(M.COUNT_EDGES) + 1):
        sel = cb == c
        b = {"count_bin": c, "frames": int(sel.sum()), "active_median": float(np.median(n_used[sel])) if sel.any() else None, "active_mean": float(np.mean(n_used[sel])) if sel.any() else None}
        for k, (num, den) in rates.items():
            b[k] = bin_rate(num[sel], den[sel], frames["src"][sel])
        per_bin.append(b)
    return m, table, per_bin


def bin_rate(num, den, strata):
    """A pooled ratio over one count bin's frames with its bootstrap interval, or None when the
    bin has no denominator (no frames, or no sprites / active slots in them)."""
    if len(den) == 0 or float(np.sum(den)) <= 0:
        return None
    v, lo, hi, n = stats.pooled_ratio(num, den, strata)
    return {"value": v, "unit": "1", "n": n, "ci": {"low": lo, "high": hi, "level": stats.LEVEL}}


def flat_ci(m):
    """{name: {value, unit, n, ci}} -> results.json metrics, with each interval's bounds also
    as `<name>_ci_low` / `<name>_ci_high` (plan.md, Success criteria)."""
    out = {}
    for k, e in m.items():
        out[k] = {"value": float(e["value"]), "unit": e["unit"], "n": int(e["n"])}
        if "ci" in e:
            out[k + "_ci_low"] = {"value": float(e["ci"]["low"]), "unit": e["unit"], "n": int(e["n"])}
            out[k + "_ci_high"] = {"value": float(e["ci"]["high"]), "unit": e["unit"], "n": int(e["n"])}
    return out


def paired_gain(rows_a, frames_a, rows_b, frames_b, size_bin=2):
    """recall(a) - recall(b) in one size bin (None: all sprites) over the same frames, with the
    paired stratified bootstrap (each resample draws the same frames for both). Returns
    (value, low, high, n sprites)."""
    if not np.array_equal(frames_a["src"], frames_b["src"]) or not np.array_equal(frames_a["n_vis"], frames_b["n_vis"]):
        raise ValueError("paired_gain: the two segmenters were scored on different frames")
    nf = len(frames_a)
    sel_a = np.ones(len(rows_a), bool) if size_bin is None else rows_a["size"] == size_bin
    sel_b = np.ones(len(rows_b), bool) if size_bin is None else rows_b["size"] == size_bin
    na, da = E.per_frame(rows_a, nf, sel_a, rows_a["matched"])
    nb, db = E.per_frame(rows_b, nf, sel_b, rows_b["matched"])
    if not np.array_equal(da, db):
        raise ValueError("paired_gain: different ground truth per frame")
    return paired_diff(na, nb, da, frames_a["src"])


def paired_diff(na, nb, den, strata):
    point = stats.ratio(na, den) - stats.ratio(nb, den)
    lo, hi = stats.boot(lambda i: stats.ratio(na[i], den[i]) - stats.ratio(nb[i], den[i]), np.asarray(strata))
    return point, lo, hi, int(np.sum(den))


# --- the trigger, the gates, the verdicts -----------------------------------------------------------


def trigger(m, K, prefix=""):
    """The remedy round picked by the plan's rule from R3's stage-1 metrics: (a), (b) or (c), and
    the reason. The first rule that holds wins; none holds: (a)."""
    g = lambda k: float(m[prefix + k]["value"])
    if g("merge_rate") >= TRIG_MERGE:
        return "a", "merge_rate %.3f >= %.1f" % (g("merge_rate"), TRIG_MERGE)
    if g("active_slots_median") < K / 2.0:
        return "a", "median active slots %.1f < K/2 = %.1f" % (g("active_slots_median"), K / 2.0)
    if g("split_rate_large") >= TRIG_SPLIT_LARGE:
        return "b", "split_rate on large sprites %.3f >= %.1f" % (g("split_rate_large"), TRIG_SPLIT_LARGE)
    if g("hidden_fp_rate") >= TRIG_HIDDEN_FP:
        return "b", "hidden_fp_rate %.3f >= %.1f" % (g("hidden_fp_rate"), TRIG_HIDDEN_FP)
    if g("obj_recall_large") >= TRIG_LARGE and g("obj_recall_tiny") < TRIG_TINY:
        return "c", "obj_recall_large %.3f >= %.1f and obj_recall_tiny %.3f < %.1f" % (g("obj_recall_large"), TRIG_LARGE, g("obj_recall_tiny"), TRIG_TINY)
    return "a", "none of the rules holds"


def gate_s1(recall_large):
    """'stage2' at >= 0.1, else 'stop' (the track pauses until X20)."""
    return "stage2" if recall_large >= GATE_S1 else "stop"


def gate_s2(recall_large):
    return "available" if recall_large >= GATE_S2 else "stop"


def verdict_c10(slope_lo, slope_hi, recall_all):
    if slope_hi < 0 and recall_all >= 0.2:
        return "supports"
    if slope_lo > -0.02 and recall_all >= 0.2:
        return "contradicts"
    return "inconclusive"


def verdict_gain(gain, lo, hi):
    """seitzer2023bridging#C1's rule."""
    if gain >= SUPPORT_GAIN and lo > 0:
        return "supports"
    if hi < 0:
        return "contradicts"
    return "inconclusive"


# --- checkpoints from X4b -------------------------------------------------------------------------


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def load_ckpt_model(path, sha256, model_cfg, device):
    """X4b's rung checkpoint as a model (informational scoring). Returns (model or None,
    record); a missing file, a sha256 mismatch or a state dict that doesn't fit the copied
    model is skipped with its reason."""
    import torch

    rec = {"path": path, "sha256_expected": sha256}
    if not path or not os.path.exists(path):
        rec["status"] = "missing"
        return None, rec
    got = sha256_file(path)
    rec["sha256"] = got
    if got != sha256:
        rec["status"] = "sha256 mismatch"
        return None, rec
    d = torch.load(path, weights_only=False, map_location=device)
    model = TR.build_model(model_cfg).to(device)
    try:
        model.load_state_dict(d["trainer"]["model"], strict=True)
    except (RuntimeError, KeyError) as e:
        rec["status"] = "state dict mismatch: %s" % str(e).splitlines()[0]
        return None, rec
    rec["status"] = "ok"
    rec["step"] = int(d["trainer"]["step"])
    return model, rec


# --- overlays -------------------------------------------------------------------------------------


def colour_table(k):
    """K distinct RGB colours (golden-ratio hue steps, two value levels), fixed."""
    import colorsys

    out = []
    for i in range(k):
        h = (i * 0.6180339887498949) % 1.0
        v = 1.0 if i % 2 == 0 else 0.7
        out.append(tuple(int(round(255 * c)) for c in colorsys.hsv_to_rgb(h, 0.85, v)))
    return np.array(out, np.uint8)


def pick_overlay_frames(frames, per_source):
    """Indices into the confirmation frames: per recording, first the frame nearest each count
    bin's median count (bins with frames in that recording, lowest bin first; ties: the earlier
    frame), then evenly spaced frames not yet picked, up to per_source."""
    picks = []
    cb = np.array([M.count_bin(int(n)) for n in frames["n_vis"]])
    for s in np.unique(frames["src"]):
        ids = np.nonzero(frames["src"] == s)[0]
        mine = []
        for c in range(len(M.COUNT_EDGES) + 1):
            sel = ids[cb[ids] == c]
            if len(sel) == 0 or len(mine) >= per_source:
                continue
            med = np.median(frames["n_vis"][sel])
            mine.append(int(sel[np.argmin(np.abs(frames["n_vis"][sel] - med))]))
        rest = [int(i) for i in ids if int(i) not in mine]
        need = per_source - len(mine)
        if need > 0 and rest:
            mine += [rest[int(j)] for j in np.unique(np.round(np.linspace(0, len(rest) - 1, need)).astype(int))]
        picks += sorted(mine[:per_source])
    return picks


def overlay_image(frame, labels, owner, n_list, colours, alpha=0.45):
    """frame uint8 [H, W, 3], labels int [H, W] (native), owner plane: the frame blended with the
    label colours, each visible sprite's outline green when matched, red when missed."""
    from scipy import ndimage

    r = M.evaluate_frame(labels, owner, n_list)
    lab = np.clip(labels, 0, len(colours) - 1)
    img = (frame.astype(np.float32) * (1 - alpha) + colours[lab].astype(np.float32) * alpha).astype(np.uint8)
    g = M.gt_index(owner, n_list)
    for j, i in enumerate(r["vis_ids"]):
        m = g == i
        edge = m & ~ndimage.binary_erosion(m)
        img[edge] = (0, 255, 0) if r["matched"][j] else (255, 0, 0)
    return img, int(r["matched"].sum()), int(len(r["vis_ids"]))


def write_overlays(out_dir, gt, picks, named_grids, colours):
    """One PNG per picked frame and segmenter (named_grids: {name: grids}); returns the files."""
    from PIL import Image

    os.makedirs(out_dir, exist_ok=True)
    files = []
    for fi in picks:
        si, s = gt.items[fi]
        src = gt.sources[si]
        owner, lst = gt.frame(si, s)
        frame = np.asarray(src.frame(s))
        for name, grids in named_grids.items():
            img, hit, n = overlay_image(frame, TR.native(grids[fi]), np.asarray(owner), len(lst), colours)
            p = os.path.join(out_dir, "%s_%s_s%06d_%s.png" % (name, src.name, s, "m%dof%d" % (hit, n)))
            Image.fromarray(img).save(p)
            files.append(p)
    return files
