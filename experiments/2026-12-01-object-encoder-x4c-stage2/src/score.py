"""X4c's scoring on the confirmation frames (X4c's plan, Stage 1 steps 4-7, "Metrics"), carried
over for stage 2 without the K-Means baseline, the overlays and stage 1's trigger and verdicts;
with stage 2's validation pick, Gate S2 and verdict rule (plan.md, Success criteria).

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


# Gate S2 and the verdict threshold (plan.md, fixed at approval).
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


def gate_s2(recall_large):
    """'available' (X20's arm (vi) may use the arm) at >= 0.3, else 'stop' (the track pauses
    until X20). Gate S2 of X4c's plan, unchanged."""
    return "available" if recall_large >= GATE_S2 else "stop"


def verdict_s2(gain, lo):
    """The stage-2 rule for didolkar2025transfer#C16 and jia2023improving#C12 (plan.md, Success
    criteria): supports at gain >= 0.05 with its interval's low end > 0, contradicts at gain
    <= 0, otherwise inconclusive."""
    if gain >= SUPPORT_GAIN and lo > 0:
        return "supports"
    if gain <= 0:
        return "contradicts"
    return "inconclusive"


def pick_arm(val_recall):
    """The arm for Gate S2: the higher validation obj_recall_large ({arm: value}, in the plan's
    order a1, a2); a tie goes to the first arm in that order. Returns the arm's name."""
    best = None
    for name, v in val_recall.items():
        if best is None or v > val_recall[best]:
            best = name
    return best


# --- checkpoints -------------------------------------------------------------------------


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def load_ckpt_model(path, sha256, model_cfg, device):
    """A ladder checkpoint (ladder_run.save_ckpt's format; stage 1's ckpt_R3.pt) as a model, on
    `device`. Returns (model or None, record); a missing file, a sha256 mismatch or a state dict
    that doesn't fit the model is returned with its reason (main.py stops the run on any of
    them for the pinned R3)."""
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
