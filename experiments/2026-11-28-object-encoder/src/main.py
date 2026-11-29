"""Entry point behind run.sh: Stages 0 and 1 of plan.md (the user approved only these), or the
smoke on synthetic data (--smoke).

Full run, in order: the checks; scroll shifts of every recording; M0 and M0-raw on the 2,000
evaluation clips; the DINOv2 foreground probe at strides 5 and 10 and the PCA; the stride-5
feature cache of the 12,000 training target frames; the B-full seed-0 pilot for 15 min; its
evaluation and gate G1; results.json and results.md (partial and exploratory: Stage 2 is not
run, so every claim is inconclusive).
"""

import argparse
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import time

SRC = os.path.dirname(os.path.realpath(__file__))
EXP = os.path.dirname(SRC)
EXP_ID = os.path.basename(EXP)
sys.path.insert(0, SRC)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import data as D  # noqa: E402
import evaluate as E  # noqa: E402
import memguard as MG  # noqa: E402
import shard_io  # noqa: E402
from featcache import FeatureCache, FeatureCacheWriter, NonFiniteFeatures  # noqa: E402
import motion  # noqa: E402
import recog  # noqa: E402
import train as TR  # noqa: E402
from checks import check_bootstrap, check_memguard, check_metrics, check_model, check_motion  # noqa: E402

CLAIMS = ["locatello2020slot#C10", "seitzer2023bridging#C4", "seitzer2023bridging#C9", "delfosse2023continuity#C2", "cheng2022masked#C12"]
SEED = 0
G1_MIN = 0.3

FULL = {
    "n_train": 3000,  # per recording: 12,000 training target clips
    "n_eval": 500,  # per recording: 2,000 evaluation clips
    "n_probe": 250,  # per recording: 1,000 probe-train frames (a subset of the training targets)
    "probe_patches": 64,
    "pca_dim": 64,
    "K": 128,
    "dec_hidden": 64,
    "dec_chunk": 16,
    "batch": 16,
    "group": 4,
    "lr": 4e-4,
    "budget_s": 15 * 60,
    "max_steps": 20000,
    "log_every": 25,
    "workers": 3,
    "eval_batch": 8,
    "feat_batch": 8,
}
SMOKE = dict(FULL, n_train=40, n_eval=5, n_probe=6, probe_patches=16, pca_dim=8, K=12, dec_chunk=4, batch=2, group=2, budget_s=1e9, max_steps=20, log_every=10, workers=0, eval_batch=2, feat_batch=4)


def log(msg):
    print("[%s] %s" % (datetime.datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def git(*a):
    return subprocess.check_output(["git", "-C", EXP] + list(a), text=True).strip()


def provenance():
    sha = git("rev-parse", "HEAD")
    rel = git("rev-parse", "--show-prefix").rstrip("/")  # git's own "/" separators, on Windows too
    status = git("status", "--porcelain", "--untracked-files=all")
    own = {rel + "/results.json", rel + "/results.md"}
    dirty = [l for l in status.splitlines() if l[3:] not in own and not l[3:].startswith(rel + "/figures/")]
    inputs = {}
    for p in ("src", "run.sh", "requirements.txt"):
        try:
            inputs[p] = git("rev-parse", "-q", "--verify", "HEAD:%s/%s" % (rel, p))
        except subprocess.CalledProcessError:
            # docs/experiments.md: a placeholder only on a dirty tree; on a clean one it's a bug.
            if not dirty:
                raise
            inputs[p] = "0" * 40
    return sha, bool(dirty), inputs, dirty


def run_checks():
    lines = []
    checks = [
        ("check_metrics", check_metrics, "Hypothesis: matching invariant to segment ids, recall 1 on identity and 0 on empty, constructed merge/split, centroid rule, bins"),
        ("check_motion", check_motion, "Hypothesis: phase correlation recovers integer shifts exactly; block matching gives a pasted sprite's motion and 0 on the background; M0 separates two movers"),
        ("check_model", check_model, "chunked checkpointed decoder = naive (values, gradients, float64); gradcheck of the motion reconstruction; full-model forward/backward"),
        ("check_bootstrap", check_bootstrap, "same seed same interval; resampling within strata; fixed-effect slope"),
    ]
    if not os.environ.get("X4_GUARD_CHILD"):
        checks.append(("check_memguard", check_memguard, "a smoke run with a 0.05 GB RAM cap is refused by the preflight (exit 4) and, with the preflight skipped, stopped by the runtime guard (exit 3), each with its message; a simulated trip in training raises at the next step and writes the checkpoint; the feature cache round-trips and refuses non-finite rows; the PCA refuses non-finite input"))
    for name, mod, what in checks:
        t = time.time()
        res = mod.run()
        log("check %s: %s (%.1f s)" % (name, res, time.time() - t))
        lines.append("- %s: %s; %s" % (name, what, res))
    return lines


def device_choice(smoke):
    if smoke:
        return "cpu"
    if not torch.cuda.is_available():
        # plan.md amendment 2026-11-29: the full run is on TheaterPC's RTX 3080 only; it took the
        # 16 GB Mac down once, so it doesn't run on MPS.
        raise SystemExit("CUDA is not available; the full run needs TheaterPC's GPU (plan.md, amendment 2026-11-29). On the Mac run only --smoke.")
    return "cuda"


# --- Stage 0 ------------------------------------------------------------------------------------


def stage0_m0(sources, eval_samples, shifts, device, guard, batch=16):
    """M0 and M0-raw on the evaluation clips' last frames. Returns metrics, tables and
    scroll_fp_share."""
    gt = E.GroundTruth(sources, eval_samples, shifts, D.T)
    res = {}
    tables = {}
    fp_num = fp_den = 0
    for arm, comp in (("m0_", True), ("m0raw_", False)):
        labels = []
        for b0 in range(0, len(gt.items), batch):
            guard.check()
            items = gt.items[b0 : b0 + batch]
            prev = np.stack([sources[si].frame(s - 1) for si, s in items])
            cur = np.stack([sources[si].frame(s) for si, s in items])
            sh = np.stack([shifts[si][s] if comp else np.zeros(2, np.int64) for si, s in items])
            fg, disp = motion.m0_fg_disp(prev, cur, sh, device)
            for i, (si, s) in enumerate(items):
                labels.append(motion.m0_segments(fg[i], disp[i]).astype(np.int32))
                if comp:
                    owner = sources[si].mask(s).astype(np.int64)
                    n_list = len(sources[si].sprites(s))
                    not_sprite = (owner < 1) | (owner > n_list)
                    fp_num += int((fg[i] & not_sprite).sum())
                    fp_den += int(fg[i].sum())
        rows, frames = E.score(gt, lambda fi: {"labels": labels[fi]})
        m, t = E.summarise(rows, frames, arm)
        res.update(m)
        tables[arm.rstrip("_")] = t
        log("stage0 %s: obj_recall_all %.3f large %.3f, %d sprites in %d frames" % (arm, m[arm + "obj_recall_all"]["value"], m[arm + "obj_recall_large"]["value"], len(rows), len(frames)))
        del labels
    res["scroll_fp_share"] = {"value": fp_num / max(1, fp_den), "unit": "1", "n": fp_den}
    return res, tables


def stage0_probe(sources, probe_samples, eval_samples, model, device, cfg, rng, guard):
    """dino_fg_probe_auc at strides 5 and 10, and the PCA (fitted on the stride-5 probe-train
    patches)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    out = {}
    pca = None
    for stride in (5, 10):
        xs, ys = [], []
        for si, samples in enumerate(probe_samples):
            src = sources[si]
            for b0 in range(0, len(samples), cfg["feat_batch"]):
                guard.check()
                ss = samples[b0 : b0 + cfg["feat_batch"]]
                f = recog.patch_features(model, src.frames(ss), stride, device)
                for i, s in enumerate(ss):
                    lab = recog.patch_labels(src.mask(int(s)), len(src.sprites(int(s))), stride)
                    pick = rng.choice(lab.size, size=min(cfg["probe_patches"], lab.size), replace=False)
                    xs.append(f[i].reshape(-1, recog.DIM)[pick])
                    ys.append(lab.reshape(-1)[pick])
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        if stride == 5:
            pca = recog.PCA(cfg["pca_dim"]).fit(x)
        sc = StandardScaler().fit(x)
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(x), y)
        scores, labels = [], []
        for si, samples in enumerate(eval_samples):
            src = sources[si]
            for b0 in range(0, len(samples), cfg["feat_batch"]):
                guard.check()
                ss = samples[b0 : b0 + cfg["feat_batch"]]
                f = recog.patch_features(model, src.frames(ss), stride, device)
                for i, s in enumerate(ss):
                    lab = recog.patch_labels(src.mask(int(s)), len(src.sprites(int(s))), stride)
                    scores.append(clf.decision_function(sc.transform(f[i].reshape(-1, recog.DIM))).astype(np.float32))
                    labels.append(lab.reshape(-1))
        s_all = recog.require_finite(np.concatenate(scores), "probe scores")
        l_all = np.concatenate(labels)
        auc = float(roc_auc_score(l_all, s_all)) if 0 < l_all.sum() < len(l_all) else float("nan")
        name = "dino_fg_probe_auc_s%d" % stride
        out[name] = {"value": auc, "unit": "1", "n": int(len(l_all))}
        out["dino_fg_patch_share_s%d" % stride] = {"value": float(l_all.mean()), "unit": "1", "n": int(len(l_all))}
        log("stage0 probe stride %d: AUC %.3f over %d eval patches (train %d patches, %.1f%% positive)" % (stride, auc, len(l_all), len(y), 100 * y.mean()))
    out["pca_explained_var"] = {"value": pca.explained, "unit": "1", "n": int(len(x))}
    return out, pca


def build_feature_cache(path, sources, train_samples, model, pca, device, cfg, guard):
    """Writes the stride-5 PCA features of every training target frame to `path` block by
    block (never all in RAM) and returns a FeatureCache reading it."""
    gh, gw = recog.grid_for(5)
    n = sum(len(s) for s in train_samples)
    w = FeatureCacheWriter(path, (n, gh, gw, cfg["pca_dim"]), np.float16)
    t0 = time.time()
    try:
        for si, samples in enumerate(train_samples):
            src = sources[si]
            for b0 in range(0, len(samples), cfg["feat_batch"]):
                guard.check()
                ss = samples[b0 : b0 + cfg["feat_batch"]]
                f = recog.patch_features(model, src.frames(ss), 5, device)
                z = pca.transform(f.reshape(-1, recog.DIM)).reshape(len(ss), gh, gw, cfg["pca_dim"])
                w.append(z)
            log("feature cache: %d/%d frames, %.0f s" % (w.n, n, time.time() - t0))
    finally:
        w.f.close()
    w.close()
    return FeatureCache(path), time.time() - t0


# --- Stage 1 ------------------------------------------------------------------------------------


def eval_batches(gt, sources, shifts, batch):
    for b0 in range(0, len(gt.items), batch):
        items = gt.items[b0 : b0 + batch]
        frames = np.stack([D.clip_of(sources[si], s) for si, s in items])
        sh = np.stack([D.clip_shifts(shifts[si], s) for si, s in items])
        yield torch.from_numpy(frames), torch.from_numpy(sh)


def stage1(sources, train_samples, eval_samples, shifts, feat_cache, device, cfg, guard, work):
    base = np.cumsum([0] + [len(s) for s in train_samples])[:-1]
    targets = [(int(b), np.asarray(s)) for b, s in zip(base, train_samples)]
    ds = D.ClipStream(sources, targets, shifts, cfg["batch"], cfg["group"], SEED)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=cfg["workers"], persistent_workers=cfg["workers"] > 0, prefetch_factor=2 if cfg["workers"] else None)
    tcfg = dict(cfg, seed=SEED, grid=(56, 80), feat_dim=cfg["pca_dim"])
    with guard.stage("stage1_train"):
        model, rec = TR.train(tcfg, loader, feat_cache, device, log, guard, os.path.join(work, "guard_checkpoint.pt"))
    del loader
    slope, mean_tail, k = TR.loss_slope(rec["history"])
    gt = E.GroundTruth(sources, eval_samples, shifts, D.T)
    t0 = time.time()
    with guard.stage("stage1_eval"):
        outs, ms = TR.run_model(model, eval_batches(gt, sources, shifts, cfg["eval_batch"]), device, guard)
        rows, frames = E.score(gt, lambda fi: {"labels": TR.native(outs[fi]["grid"]), "labels_prev": TR.native(outs[fi]["grid_prev"]), "active": outs[fi]["active"]}, track=True)
    m, table = E.summarise(rows, frames, "pilot_", track=True)
    log("stage1 eval: %.0f s, obj_recall_all %.3f large %.3f" % (time.time() - t0, m["pilot_obj_recall_all"]["value"], m["pilot_obj_recall_large"]["value"]))
    m["pilot_ms_per_frame"] = {"value": ms, "unit": "ms", "n": int(len(gt.items) * D.T)}
    m["pilot_steps"] = {"value": rec["steps"], "unit": "steps", "n": 1}
    m["pilot_step_s"] = {"value": rec["step_s"], "unit": "s", "n": rec["steps"]}
    m["pilot_train_wall_s"] = {"value": rec["wall_s"], "unit": "s", "n": 1}
    m["pilot_data_wait_s"] = {"value": rec["data_wait_s"], "unit": "s", "n": rec["steps"]}
    m["pilot_peak_mem_gb"] = {"value": rec["peak_mem_bytes"] / 1e9, "unit": "GB", "n": rec["steps"]}
    m["pilot_loss_slope_per_1k"] = {"value": slope, "unit": "loss per 1k steps", "n": k}
    m["pilot_loss_tail_mean"] = {"value": mean_tail, "unit": "loss", "n": k}
    m["pilot_active_slots_mean"] = {"value": float(frames["n_active"].mean()), "unit": "slots", "n": int(len(frames))}
    h = rec["history"]
    m["pilot_loss_first"] = {"value": float(h[: max(1, len(h) // 50), 2].mean()), "unit": "loss", "n": max(1, len(h) // 50)}
    large = m["pilot_obj_recall_large"]["value"]
    g1 = bool(large >= G1_MIN)
    m["g1_pass"] = {"value": int(g1), "unit": "1", "n": m["pilot_obj_recall_large"]["n"]}
    curve = h[:: max(1, len(h) // 200)][:, [0, 1, 2, 3, 4, 5]]
    return m, table, rec, g1, curve, model


# --- results ------------------------------------------------------------------------------------


def env_block(device, memory):
    freeze = os.environ.get("X4_PIP_FREEZE")
    pkgs = [l.strip() for l in open(freeze, encoding="utf-8")] if freeze and os.path.exists(freeze) else []
    gpu = None
    if device == "cuda":
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        gpu = "%s, driver %s, CUDA %s via torch %s" % (torch.cuda.get_device_name(0), drv, torch.version.cuda, torch.__version__)
    if platform.system() == "Darwin":
        osname = "macOS %s %s" % (platform.mac_ver()[0], platform.machine())
    else:
        osname = "%s %s %s" % (platform.system(), platform.version(), platform.machine())
    return {"python": platform.python_version(), "os": osname, "packages": pkgs, "gpu": gpu, "memory": memory}


def finite_metrics(metrics):
    """JSON metrics need numeric values: a metric with no data (e.g. no tracked sprites) is
    left out and listed; an interval that is not finite is dropped."""
    out, undefined = {}, []
    for k, e in metrics.items():
        v = e["value"]
        if v is None or not np.isfinite(float(v)):
            undefined.append(k)
            continue
        e = dict(e)
        if "ci" in e and not (np.isfinite(e["ci"]["low"]) and np.isfinite(e["ci"]["high"])):
            del e["ci"]
        out[k] = e
    return out, undefined


def write_results(out_dir, metrics, g1, extra, check_lines, wall, device, smoke, memory):
    metrics, undefined = finite_metrics(metrics)
    extra["undefined"] = undefined
    sha, dirty, inputs, dirty_lines = provenance()
    if dirty and not smoke:
        log("tree is dirty: %s" % dirty_lines)
    commits = [{"repo": "research", "sha": sha, "dirty": dirty}]
    if extra.get("harness_sha"):
        commits.append({"repo": "game-transformer-harness", "sha": extra["harness_sha"], "dirty": False})
    why = "partial run: Stages 0-1 only (the user approved these; Stage 2, which every criterion needs, was not run)"
    verdicts = {c: {"verdict": "inconclusive", "evidence": "%s; pilot obj_recall_large %.3f, gate G1 %s" % (why, metrics["pilot_obj_recall_large"]["value"], "passed" if g1 else "failed")} for c in CLAIMS}
    res = {
        "schema": 1,
        "experiment": EXP_ID,
        "date": datetime.date.today().isoformat(),
        "commits": commits,
        "inputs": inputs,
        "exploratory": True,
        "tests": CLAIMS,
        "verdicts": verdicts,
        "metrics": metrics,
        "seeds": [SEED],
        "wall_clock_s": round(wall, 1),
        "env": env_block(device, memory),
    }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, sort_keys=False)
        f.write("\n")
    return res


def fmt(m, name, pct=False):
    e = m.get(name)
    if e is None:
        return "-"
    v = e["value"]
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    s = "%.3f" % v
    if "ci" in e:
        s += " [%.3f, %.3f]" % (e["ci"]["low"], e["ci"]["high"])
    return s


def write_md(out_dir, res, tables, extra, check_lines, g1):
    m = res["metrics"]
    L = []
    L.append("# Results: %s (Stages 0-1, partial and exploratory)" % EXP_ID)
    L.append("")
    L.append("## Verdicts")
    L.append("")
    L.append("Every claim is `inconclusive`: the user approved Stages 0 and 1 only, and every criterion needs Stage 2's arms (B-full's 3 seeds, B-norecog, B-nomotion, B-K64, A-ref). `exploratory: true` as the run brief asks for a partial run.")
    L.append("")
    for c, v in res["verdicts"].items():
        L.append("- %s: %s (%s)" % (c, v["verdict"], v["evidence"]))
    L.append("")
    L.append("**Gate G1** (pilot `obj_recall_large` >= %.1f): %s, `pilot_obj_recall_large` = %s, n = %d sprites." % (G1_MIN, "passed" if g1 else "failed", fmt(m, "pilot_obj_recall_large"), m["pilot_obj_recall_large"]["n"]))
    L.append("")
    L.append("## Metrics")
    L.append("")
    L.append("Pooled over the evaluation clips' last frames (500 per recording, minutes 8.5-10), 95% stratified-bootstrap intervals (strata: recording, 2,000 resamples, seed 20261128). `pilot_` is B-full seed 0 after the Stage 1 pilot, `m0_` the motion-only baseline, `m0raw_` M0 without scroll compensation.")
    L.append("")
    names = ["obj_recall_all", "obj_recall_tiny", "obj_recall_small", "obj_recall_large", "obj_recall_moving", "obj_recall_static", "obj_recall_bullets", "obj_recall_hud", "merge_rate", "split_rate", "hidden_fp_rate", "recall_count_slope", "track_consistency"]
    L.append("| metric | pilot (B-full s0) | M0 | M0-raw |")
    L.append("|---|---|---|---|")
    for n in names:
        L.append("| %s | %s | %s | %s |" % (n, fmt(m, "pilot_" + n), fmt(m, "m0_" + n), fmt(m, "m0raw_" + n)))
    L.append("")
    L.append("Pilot training and the run-brief numbers:")
    L.append("")
    for n in ("pilot_steps", "pilot_step_s", "pilot_train_wall_s", "pilot_data_wait_s", "pilot_peak_mem_gb", "pilot_loss_first", "pilot_loss_tail_mean", "pilot_loss_slope_per_1k", "pilot_ms_per_frame", "pilot_active_slots_mean", "pilot_mean_visible_per_frame"):
        e = m.get(n, {"unit": "", "n": 0})
        L.append("- `%s`: %s %s (n = %s)" % (n, fmt(m, n), e["unit"], e["n"]))
    L.append("")
    L.append("Stage 0:")
    L.append("")
    for n in ("dino_fg_probe_auc_s5", "dino_fg_probe_auc_s10", "dino_fg_patch_share_s5", "dino_fg_patch_share_s10", "pca_explained_var", "scroll_fp_share", "m0_mean_visible_per_frame"):
        e = m.get(n, {"unit": "", "n": 0})
        L.append("- `%s`: %s (n = %s)" % (n, fmt(m, n), e["n"]))
    L.append("")
    L.append("### Breakdown (recall by per-frame visible count x size x motion)")
    L.append("")
    cbn = ["[0,20)", "[20,40)", "[40,60)", "[60,inf)"]
    L.append("| count bin | size | motion | pilot matched/sprites (frames) | M0 matched/sprites |")
    L.append("|---|---|---|---|---|")
    for a, b in zip(tables["pilot"], tables["m0"]):
        if a["sprites"] == 0:
            continue
        L.append("| %s | %s | %s | %d/%d = %.3f (%d) | %d/%d = %.3f |" % (cbn[a["count_bin"]], a["size"], a["motion"], a["matched"], a["sprites"], a["matched"] / a["sprites"], a["frames"], b["matched"], b["sprites"], b["matched"] / max(1, b["sprites"])))
    L.append("")
    if extra.get("undefined"):
        L.append("Not defined in this run (no data, n = 0), so left out of `results.json`: %s." % ", ".join("`%s`" % u for u in extra["undefined"]))
        L.append("")
    mem = extra.get("memory")
    if mem:
        L.append("### Memory (per stage)")
        L.append("")
        cc = mem["caps"]
        L.append("Caps: %s. Preflight estimate: host peak %.2f GB (worst stage %s)%s. Peak RSS counts this process and its loader workers." % (MG.describe(cc), mem["preflight"]["host_peak_bytes"] / MG.GB, mem["preflight"]["host_worst_stage"], "" if mem["preflight"]["device_peak_bytes"] is None else ", device peak %.2f GB (worst stage %s)" % (mem["preflight"]["device_peak_bytes"] / MG.GB, mem["preflight"]["device_worst_stage"])))
        L.append("")
        L.append("| stage | peak RSS (GB) | peak VRAM allocated (GB) |")
        L.append("|---|---|---|")
        for st, v in mem["stages"].items():
            L.append("| %s | %.2f | %s |" % (st, v["peak_rss_bytes"] / MG.GB, "-" if v["peak_vram_bytes"] is None else "%.2f" % (v["peak_vram_bytes"] / MG.GB)))
        L.append("")
    L.append("## Checks")
    L.append("")
    L.extend(check_lines)
    L.append("")
    L.append("## Deviations")
    L.append("")
    L.extend("- " + d for d in extra["deviations"])
    L.append("")
    L.append("## Figures")
    L.append("")
    L.append("None committed. The pilot's loss curve (about 200 rows: step, seconds, total, feat, motion, pix) and the breakdown tables are written to `runs/%s/pilot_loss_curve.csv` and `breakdown.json` by `./run.sh`." % EXP_ID)
    L.append("")
    L.append("## Reproduce")
    L.append("")
    L.extend(extra["reproduce"])
    L.append("")
    L.append("## Notes")
    L.append("")
    L.extend("- " + d for d in extra["notes"])
    L.append("")
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# --- main ---------------------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--keep-cache", action="store_true", help="keep the DINOv2 feature cache (4.3 GB) after the run")
    ap.add_argument("--ram-cap-gb", type=float, default=None, help="override the RAM cap (default: %.0f%% of physical RAM)" % (100 * MG.RAM_FRACTION))
    ap.add_argument("--vram-frac", type=float, default=None, help="override the VRAM fraction (default %.2f; never above what is free at start)" % MG.VRAM_FRACTION)
    ap.add_argument("--no-preflight", action="store_true", help="skip the preflight refusal (the runtime guard still runs); used by check_memguard to test the guard")
    return ap.parse_args(argv)


def run_preflight(cfg, sources, c, device, smoke):
    h, w = sources[0].frame(0).shape[:2]
    gh, gw = recog.grid_for(5, h, w)
    n_params = sum(p.numel() for p in TR.build_model(dict(cfg, grid=(56, 80), feat_dim=cfg["pca_dim"])).parameters())
    chunk = max(int(getattr(s, "chunk", 1)) for s in sources)
    items = MG.preflight(
        cfg,
        n_sources=len(sources),
        frame_hw=(h, w),
        chunk=chunk,
        cache_limits=(shard_io.FRAME_CACHE_CHUNKS, shard_io.MASK_CACHE_CHUNKS),
        recog_tokens=gh * gw,
        recog_dim=recog.DIM,
        n_params=n_params,
        device=device,
        n_eval=cfg["n_eval"] * len(sources),
        n_probe_total=cfg["n_probe"] * len(sources),
        feat_row_bytes=gh * gw * cfg["pca_dim"] * 2,
    )
    ok, lines, summary = MG.preflight_report(c, *items)
    for l in lines:
        log(l)
    return ok, summary


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    smoke = args.smoke
    cfg = SMOKE if smoke else FULL
    runs = os.environ["X4_RUNS"]
    work = os.environ.get("X4_WORK_DIR") or (os.path.join(runs, "smoke") if smoke else runs)
    if smoke:
        shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    cache_dir = os.path.join(work, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = device_choice(smoke)
    log("device %s, config %s" % (device, "smoke" if smoke else "full"))

    # Memory caps from this machine, then the runtime guard (before anything large is allocated).
    c = MG.caps(device, args.ram_cap_gb, args.vram_frac)
    log("memory caps: " + MG.describe(c))
    if device == "cuda":
        MG.apply_vram_cap(c)

    # The sources (lazy: nothing decoded yet) give the frame size for the preflight, which runs
    # before anything large is allocated.
    if smoke:
        import synth

        sources = synth.synth_sources()
    else:
        sources = D.open_sources(os.environ["X4_SHARD_DIR"], os.path.join(SRC, "data", "roles_gunbird.json"))
        if len(sources) != 4 or any(s.mask_codes is None for s in sources):
            raise SystemExit("expected the 4 masked Psikyo shards in %s" % os.environ["X4_SHARD_DIR"])
    log("sources: %s" % ", ".join("%s (%s %s, %d samples)" % (s.name, s.game, s.kind, s.n) for s in sources))
    ok, pre = run_preflight(cfg, sources, c, device, smoke)
    if not ok:
        msg = "memory preflight: the expected peak exceeds the cap (see the table above); refusing to start. Lower the sizes, or override the cap with --ram-cap-gb / --vram-frac if the estimate is known to be pessimistic."
        if not args.no_preflight:
            log(msg)
            sys.stderr.write(msg + "\n")
            return MG.PREFLIGHT_EXIT
        log("--no-preflight: " + msg.split(";")[0] + "; continuing so the runtime guard can be tested")

    guard = MG.MemoryGuard(c["ram_cap_bytes"], log, device).start()
    try:
        return run(args, cfg, smoke, work, cache_dir, device, c, guard, t_start, sources, pre)
    except (MG.MemoryCapExceeded, torch.OutOfMemoryError) as e:
        msg = str(e) if isinstance(e, MG.MemoryCapExceeded) else "memory guard: CUDA allocation over the VRAM cap %.2f GB in stage %s (%s); stopping the run" % (c["vram_cap_bytes"] / MG.GB, guard.stage_name, str(e).splitlines()[0])
        if guard.checkpoint_fn is not None:
            try:
                log("memory guard: wrote checkpoint %s" % guard.checkpoint_fn())
            except Exception as ce:  # the stop matters more than the checkpoint
                log("memory guard: checkpoint failed: %r" % (ce,))
        log(msg)
        log("memory: per-stage peaks %s" % json.dumps(guard.summary()["stages"]))
        sys.stderr.write(msg + "\n")
        return MG.GUARD_EXIT
    except NonFiniteFeatures as e:
        log("non-finite features: %s" % e)
        sys.stderr.write("non-finite features: %s\n" % e)
        return MG.NONFINITE_EXIT
    finally:
        guard.stop()


def run(args, cfg, smoke, work, cache_dir, device, c, guard, t_start, sources, pre):
    with guard.stage("checks"):
        check_lines = run_checks()

    metrics = {}
    with guard.stage("stage0_shifts"):
        t = time.time()
        shifts = [D.source_shifts(s, os.path.join(cache_dir, "shifts_%s.npy" % s.name) if not smoke else None) for s in sources]
        log("scroll shifts: %.0f s" % (time.time() - t))
    splits = [D.split(s, cfg["n_train"], cfg["n_eval"]) for s in sources]
    train_samples = [sp[0] for sp in splits]
    eval_samples = [sp[1] for sp in splits]
    probe_samples = [tr[np.round(np.linspace(0, len(tr) - 1, cfg["n_probe"])).astype(np.int64)] for tr in train_samples]
    log("split: train %s, eval %s" % ([len(x) for x in train_samples], [len(x) for x in eval_samples]))

    with guard.stage("stage0_m0"):
        t = time.time()
        m0, tables = stage0_m0(sources, eval_samples, shifts, device, guard)
        metrics.update(m0)
        log("stage0 M0: %.0f s" % (time.time() - t))

    rng = np.random.default_rng(SEED)
    if smoke:
        rmodel, rname = recog.TinyRecognizer(SEED).eval(), "tiny-random (smoke)"
    else:
        rmodel, rname = recog.load_dinov2(os.environ["DINOV2_CODE"])
    log("recognizer: %s" % rname)
    with guard.stage("stage0_probe"):
        t = time.time()
        probe, pca = stage0_probe(sources, probe_samples, eval_samples, rmodel, device, cfg, rng, guard)
        metrics.update(probe)
        log("stage0 probe: %.0f s" % (time.time() - t))

    cache_path = os.path.join(cache_dir, "dinov2_s5_pca%d.npy" % cfg["pca_dim"])
    with guard.stage("feature_cache"):
        feat_cache, cache_s = build_feature_cache(cache_path, sources, train_samples, rmodel, pca, device, cfg, guard)
    metrics["feature_cache_s"] = {"value": cache_s, "unit": "s", "n": int(len(feat_cache))}
    del rmodel
    if device == "cuda":
        torch.cuda.empty_cache()

    try:
        m1, table1, rec, g1, curve, _ = stage1(sources, train_samples, eval_samples, shifts, feat_cache, device, cfg, guard, work)
    finally:
        feat_cache.close()
    metrics.update(m1)
    tables["pilot"] = table1
    np.savetxt(os.path.join(work, "pilot_loss_curve.csv"), curve, delimiter=",", header="step,seconds,total,feat,motion,pix", fmt="%.6g")
    with open(os.path.join(work, "breakdown.json"), "w", encoding="utf-8") as f:
        json.dump(tables, f, indent=1)
    if not args.keep_cache:
        os.remove(cache_path)
        log("deleted the feature cache %s" % cache_path)

    memory = {"caps": c, "preflight": pre, **guard.summary()}
    for st, v in memory["stages"].items():
        log("memory: stage %-14s peak RSS %.2f GB%s" % (st, v["peak_rss_bytes"] / MG.GB, "" if v["peak_vram_bytes"] is None else ", peak VRAM %.2f GB" % (v["peak_vram_bytes"] / MG.GB)))
    wall = time.time() - t_start
    extra = {
        "harness_sha": os.environ.get("X4_HARNESS_SHA", ""),
        "deviations": [
            "Partial run by the user's approval: Stages 0-1 only; every claim `inconclusive`, `exploratory: true`.",
            "Machine: TheaterPC's RTX 3080 (CUDA, Windows, Git Bash), not the Mac (plan.md amendment 2026-11-29, the user's direction after the first full run took the Mac down at the start of the pilot). The environment moved with it: Python 3.12 and torch 2.10.0 (cu128 on the PC), numpy 2.4.1, scikit-learn 1.9.1, instead of the Mac's Python 3.9 and torch 2.5.1.",
            "Memory safeguards added before this run (plan.md amendment 2026-11-29): caps from the machine, a preflight estimate, a runtime RSS guard over the process and its loader workers, a CUDA allocator cap, the feature cache read from disk per batch, and finite checks on every recognizer feature and PCA projection. Per-stage peaks are in `env.memory`.",
            "Recordings re-captured with the pinned harness (c9b779a) instead of re-exported from the old local rec/: those were made with an older core (9ee23cb) the pinned harness refuses. Inputs, start state and checks streams are byte-identical to the old recordings', so the emulation is the same and the X3 role table applies.",
            "DINOv2 hub code pinned at 9c7e3245 (2023-10-27, the commit that added the register backbones), not main: main's code needed Python >= 3.10 on the Mac's first environment. `dinov2_vits14_reg` exists there, so no fallback to `dinov2_vits14` was needed.",
            "The feature cache is stored on the 64x44 patch grid and resampled to 80x56 per batch (bilinear), not stored at 80x56, to fit the planned ~4.5 GB.",
            "Stage 0 (M0, the probe) and the feature cache ran on the GPU inside the slot, not CPU: block matching and DINOv2 at 896x616 are too slow on CPU for the budget.",
            "Warm-up min(1000, 0.1 S) instead of 1,000 steps, and S = floor(15 min / step time over the first %d steps): the pilot is too short for the plan's 1k warm-up." % TR.STEP_PROBE,
            "M0 groups the last clip pair (t-1, t) rather than all 4 samples; the static flag uses all 3 pairs of the clip.",
            "Bootstrap: frame-level percentile intervals implemented here (stats.py) with the plan's strata, resamples and seed; the harness's `stratified_bootstrap_ci` works on per-run scores, not per-frame ratios.",
            "No AUC interval for the probe (millions of patches; reported with n only), and no figures.",
        ],
        "memory": memory,
        "reproduce": [
            "```",
            "# TheaterPC, Git Bash, in a clone of this commit:",
            "UV=/d/research/tools/bin/uv.exe PYTHON_BASE=\"$(cat /d/research/tools/python312.txt)\" UV_CACHE_DIR=D:/research/nitrogen/cache/uv \\",
            "  GTH_HARNESS=/d/research/gth GTH_ROM_DIR=D:/research/roms ./run.sh",
            "```",
            "",
            "Needs CUDA (the full run refuses to start without it) and the user's gunbird and s1945 ROMs (or the four masked shards copied into runs/%s/shards/). Expected wall clock about %.0f min (this run), plus captures, export and the venv on a fresh clone." % (EXP_ID, wall / 60),
            "",
            "Tolerances (plan.md, unchanged):",
            "",
        ] + ["- tolerance " + t for t in extra_tol()] + [
            "",
            "None of these metrics is produced by a partial run (they need Stage 2); the reproduction of this partial run compares the pilot numbers only informally, since CUDA training is not bit-deterministic.",
        ],
        "notes": [
            "B-full@K192 (Stage 2) with learned first-frame slot init may be undefined: learned initial slots are a fixed set of K=128 vectors, so raising K to 192 at test time has no init for the extra 64 slots (didolkar2025transfer#C16). Stage 2's re-plan has to pick sampled init or another remedy.",
            "Run-brief note (zadaianchuk2023videosaur#C11, #C19): the loss slope at the cap and Stage 1 peak memory at K=128 with the MLP decoder are the `pilot_loss_slope_per_1k` and `pilot_peak_mem_gb` metrics above.",
            "The plan's \"papers the KB doesn't have\" list is stale: all 11 papers are in the KB now; see trajectory-review §1.1 for the claim ids (fan2024adaptive, didolkar2025transfer#C12/#C16, zadaianchuk2023videosaur#C5/#C6/#C11/#C15/#C19, elsayed2022savi#C4, jiang2020scalor#C2/#C3, crawford2019spatially#C1/#C3, choudhury2022guess#C6, yang2021grouping#C4, darcet2024registers#C2/#C13, oquab2024dinov2#C6, kipf2022conditional#C15).",
        ],
    }
    out_dir = work if smoke else EXP
    res = write_results(out_dir, metrics, g1, extra, check_lines, wall, device, smoke, memory)
    write_md(out_dir, res, tables, extra, check_lines, g1)
    if smoke:
        log("smoke: done in %.1f s, peak RSS %.2f GB, results under %s" % (wall, guard.overall_peak / MG.GB, work))
    else:
        log("done in %.0f s; G1 %s" % (wall, "passed" if g1 else "failed"))
    return 0


def extra_tol():
    out = []
    for line in open(os.path.join(EXP, "plan.md"), encoding="utf-8"):
        if line.startswith("- tolerance "):
            out.append(line[len("- tolerance ") :].strip())
    return out


if __name__ == "__main__":
    sys.exit(main())
