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
import motion  # noqa: E402
import recog  # noqa: E402
import train as TR  # noqa: E402
from checks import check_bootstrap, check_metrics, check_model, check_motion  # noqa: E402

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
    rel = os.path.relpath(EXP, git("rev-parse", "--show-toplevel"))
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
    for name, mod, what in (
        ("check_metrics", check_metrics, "Hypothesis: matching invariant to segment ids, recall 1 on identity and 0 on empty, constructed merge/split, centroid rule, bins"),
        ("check_motion", check_motion, "Hypothesis: phase correlation recovers integer shifts exactly; block matching gives a pasted sprite's motion and 0 on the background; M0 separates two movers"),
        ("check_model", check_model, "chunked checkpointed decoder = naive (values, gradients, float64); gradcheck of the motion reconstruction; full-model forward/backward"),
        ("check_bootstrap", check_bootstrap, "same seed same interval; resampling within strata; fixed-effect slope"),
    ):
        t = time.time()
        res = mod.run()
        log("check %s: %s (%.1f s)" % (name, res, time.time() - t))
        lines.append("- %s: %s; %s" % (name, what, res))
    return lines


def device_choice(smoke):
    if smoke:
        return "cpu"
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is not available; the full run needs the Mac GPU (plan.md gpu: yes)")
    return "mps"


# --- Stage 0 ------------------------------------------------------------------------------------


def stage0_m0(sources, eval_samples, shifts, device, batch=16):
    """M0 and M0-raw on the evaluation clips' last frames. Returns metrics, tables and
    scroll_fp_share."""
    gt = E.GroundTruth(sources, eval_samples, shifts, D.T)
    res = {}
    tables = {}
    fp_num = fp_den = 0
    for arm, comp in (("m0_", True), ("m0raw_", False)):
        labels = []
        for b0 in range(0, len(gt.items), batch):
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


def stage0_probe(sources, probe_samples, eval_samples, model, device, cfg, rng):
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
                ss = samples[b0 : b0 + cfg["feat_batch"]]
                f = recog.patch_features(model, src.frames(ss), stride, device)
                for i, s in enumerate(ss):
                    lab = recog.patch_labels(src.mask(int(s)), len(src.sprites(int(s))), stride)
                    scores.append(clf.decision_function(sc.transform(f[i].reshape(-1, recog.DIM))).astype(np.float32))
                    labels.append(lab.reshape(-1))
        s_all = np.concatenate(scores)
        l_all = np.concatenate(labels)
        auc = float(roc_auc_score(l_all, s_all)) if 0 < l_all.sum() < len(l_all) else float("nan")
        name = "dino_fg_probe_auc_s%d" % stride
        out[name] = {"value": auc, "unit": "1", "n": int(len(l_all))}
        out["dino_fg_patch_share_s%d" % stride] = {"value": float(l_all.mean()), "unit": "1", "n": int(len(l_all))}
        log("stage0 probe stride %d: AUC %.3f over %d eval patches (train %d patches, %.1f%% positive)" % (stride, auc, len(l_all), len(y), 100 * y.mean()))
    out["pca_explained_var"] = {"value": pca.explained, "unit": "1", "n": int(len(x))}
    return out, pca


def build_feature_cache(path, sources, train_samples, model, pca, device, cfg):
    gh, gw = recog.grid_for(5)
    n = sum(len(s) for s in train_samples)
    cache = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n, gh, gw, cfg["pca_dim"]))
    k = 0
    t0 = time.time()
    for si, samples in enumerate(train_samples):
        src = sources[si]
        for b0 in range(0, len(samples), cfg["feat_batch"]):
            ss = samples[b0 : b0 + cfg["feat_batch"]]
            f = recog.patch_features(model, src.frames(ss), 5, device)
            z = pca.transform(f.reshape(-1, recog.DIM)).reshape(len(ss), gh, gw, cfg["pca_dim"])
            cache[k : k + len(ss)] = z.astype(np.float16)
            k += len(ss)
        log("feature cache: %d/%d frames, %.0f s" % (k, n, time.time() - t0))
    cache.flush()
    return np.load(path, mmap_mode="r"), time.time() - t0


# --- Stage 1 ------------------------------------------------------------------------------------


def eval_batches(gt, sources, shifts, batch):
    for b0 in range(0, len(gt.items), batch):
        items = gt.items[b0 : b0 + batch]
        frames = np.stack([D.clip_of(sources[si], s) for si, s in items])
        sh = np.stack([D.clip_shifts(shifts[si], s) for si, s in items])
        yield torch.from_numpy(frames), torch.from_numpy(sh)


def stage1(sources, train_samples, eval_samples, shifts, feat_cache, device, cfg):
    base = np.cumsum([0] + [len(s) for s in train_samples])[:-1]
    targets = [(int(b), np.asarray(s)) for b, s in zip(base, train_samples)]
    ds = D.ClipStream(sources, targets, shifts, cfg["batch"], cfg["group"], SEED)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=cfg["workers"], persistent_workers=cfg["workers"] > 0, prefetch_factor=2 if cfg["workers"] else None)
    tcfg = dict(cfg, seed=SEED, grid=(56, 80), feat_dim=cfg["pca_dim"])
    model, rec = TR.train(tcfg, loader, feat_cache, device, log)
    del loader
    slope, mean_tail, k = TR.loss_slope(rec["history"])
    gt = E.GroundTruth(sources, eval_samples, shifts, D.T)
    t0 = time.time()
    outs, ms = TR.run_model(model, eval_batches(gt, sources, shifts, cfg["eval_batch"]), device)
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


def env_block(device):
    freeze = os.environ.get("X4_PIP_FREEZE")
    pkgs = [l.strip() for l in open(freeze)] if freeze and os.path.exists(freeze) else []
    mac = platform.mac_ver()[0]
    gpu = None
    if device == "mps":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        gpu = "%s GPU via torch %s MPS (macOS %s)" % (chip, torch.__version__, mac)
    return {"python": platform.python_version(), "os": "macOS %s %s" % (mac, platform.machine()), "packages": pkgs, "gpu": gpu}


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


def write_results(out_dir, metrics, g1, extra, check_lines, wall, device, smoke):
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
        "env": env_block(device),
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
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
    with open(os.path.join(out_dir, "results.md"), "w") as f:
        f.write("\n".join(L))


# --- main ---------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--keep-cache", action="store_true", help="keep the DINOv2 feature cache (4.3 GB) after the run")
    args = ap.parse_args()
    t_start = time.time()
    smoke = args.smoke
    cfg = SMOKE if smoke else FULL
    runs = os.environ["X4_RUNS"]
    work = os.path.join(runs, "smoke") if smoke else runs
    if smoke:
        shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    cache_dir = os.path.join(work, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = device_choice(smoke)
    log("device %s, config %s" % (device, "smoke" if smoke else "full"))

    check_lines = run_checks()

    if smoke:
        import synth

        sources = synth.synth_sources()
    else:
        sources = D.open_sources(os.environ["X4_SHARD_DIR"], os.path.join(SRC, "data", "roles_gunbird.json"))
        if len(sources) != 4 or any(s.mask_codes is None for s in sources):
            raise SystemExit("expected the 4 masked Psikyo shards in %s" % os.environ["X4_SHARD_DIR"])
    log("sources: %s" % ", ".join("%s (%s %s, %d samples)" % (s.name, s.game, s.kind, s.n) for s in sources))

    t = time.time()
    shifts = [D.source_shifts(s, os.path.join(cache_dir, "shifts_%s.npy" % s.name) if not smoke else None) for s in sources]
    log("scroll shifts: %.0f s" % (time.time() - t))
    splits = [D.split(s, cfg["n_train"], cfg["n_eval"]) for s in sources]
    train_samples = [sp[0] for sp in splits]
    eval_samples = [sp[1] for sp in splits]
    probe_samples = [tr[np.round(np.linspace(0, len(tr) - 1, cfg["n_probe"])).astype(np.int64)] for tr in train_samples]
    log("split: train %s, eval %s" % ([len(x) for x in train_samples], [len(x) for x in eval_samples]))

    metrics = {}
    t = time.time()
    m0, tables = stage0_m0(sources, eval_samples, shifts, device)
    metrics.update(m0)
    log("stage0 M0: %.0f s" % (time.time() - t))

    rng = np.random.default_rng(SEED)
    if smoke:
        rmodel, rname = recog.TinyRecognizer(SEED).eval(), "tiny-random (smoke)"
    else:
        rmodel, rname = recog.load_dinov2(os.environ["DINOV2_CODE"])
    log("recognizer: %s" % rname)
    t = time.time()
    probe, pca = stage0_probe(sources, probe_samples, eval_samples, rmodel, device, cfg, rng)
    metrics.update(probe)
    log("stage0 probe: %.0f s" % (time.time() - t))

    cache_path = os.path.join(cache_dir, "dinov2_s5_pca%d.npy" % cfg["pca_dim"])
    feat_cache, cache_s = build_feature_cache(cache_path, sources, train_samples, rmodel, pca, device, cfg)
    metrics["feature_cache_s"] = {"value": cache_s, "unit": "s", "n": int(feat_cache.shape[0])}
    del rmodel
    if device == "mps":
        torch.mps.empty_cache()

    m1, table1, rec, g1, curve, _ = stage1(sources, train_samples, eval_samples, shifts, feat_cache, device, cfg)
    metrics.update(m1)
    tables["pilot"] = table1
    np.savetxt(os.path.join(work, "pilot_loss_curve.csv"), curve, delimiter=",", header="step,seconds,total,feat,motion,pix", fmt="%.6g")
    with open(os.path.join(work, "breakdown.json"), "w") as f:
        json.dump(tables, f, indent=1)
    del feat_cache
    if not args.keep_cache:
        os.remove(cache_path)
        log("deleted the feature cache %s" % cache_path)

    wall = time.time() - t_start
    extra = {
        "harness_sha": os.environ.get("X4_HARNESS_SHA", ""),
        "deviations": [
            "Partial run by the user's approval: Stages 0-1 only; every claim `inconclusive`, `exploratory: true`.",
            "Recordings re-captured with the pinned harness (c9b779a) instead of re-exported from the old local rec/: those were made with an older core (9ee23cb) the pinned harness refuses. Inputs, start state and checks streams are byte-identical to the old recordings', so the emulation is the same and the X3 role table applies.",
            "DINOv2 hub code pinned at 9c7e3245 (2023-10-27, the commit that added the register backbones), not main: main's code needs Python >= 3.10. `dinov2_vits14_reg` exists there, so no fallback to `dinov2_vits14` was needed.",
            "The feature cache is stored on the 64x44 patch grid and resampled to 80x56 per batch (bilinear), not stored at 80x56, to fit the planned ~4.5 GB.",
            "Stage 0 (M0, the probe) and the feature cache ran on MPS inside the GPU slot, not CPU: block matching and DINOv2 at 896x616 are too slow on CPU for the budget.",
            "Warm-up min(1000, 0.1 S) instead of 1,000 steps, and S = floor(15 min / step time over the first %d steps): the pilot is too short for the plan's 1k warm-up." % TR.STEP_PROBE,
            "M0 groups the last clip pair (t-1, t) rather than all 4 samples; the static flag uses all 3 pairs of the clip.",
            "Bootstrap: frame-level percentile intervals implemented here (stats.py) with the plan's strata, resamples and seed; the harness's `stratified_bootstrap_ci` works on per-run scores, not per-frame ratios.",
            "No AUC interval for the probe (millions of patches; reported with n only), and no figures.",
        ],
        "reproduce": [
            "```",
            "GTH_HARNESS=<harness checkout at c9b779a> GTH_ROM_DIR=~/roms ./run.sh",
            "```",
            "",
            "Needs the Mac GPU (MPS) and the user's gunbird and s1945 ROMs. Expected wall clock about %.0f min (this run), plus captures, export and the venv on a fresh clone." % (wall / 60),
            "",
            "Tolerances (plan.md, unchanged):",
            "",
        ] + ["- tolerance " + t for t in extra_tol()] + [
            "",
            "None of these metrics is produced by a partial run (they need Stage 2); the reproduction of this partial run compares the pilot numbers only informally, since MPS training is not bit-deterministic.",
        ],
        "notes": [
            "B-full@K192 (Stage 2) with learned first-frame slot init may be undefined: learned initial slots are a fixed set of K=128 vectors, so raising K to 192 at test time has no init for the extra 64 slots (didolkar2025transfer#C16). Stage 2's re-plan has to pick sampled init or another remedy.",
            "Run-brief note (zadaianchuk2023videosaur#C11, #C19): the loss slope at the cap and Stage 1 peak memory at K=128 with the MLP decoder are the `pilot_loss_slope_per_1k` and `pilot_peak_mem_gb` metrics above.",
            "The plan's \"papers the KB doesn't have\" list is stale: all 11 papers are in the KB now; see trajectory-review §1.1 for the claim ids (fan2024adaptive, didolkar2025transfer#C12/#C16, zadaianchuk2023videosaur#C5/#C6/#C11/#C15/#C19, elsayed2022savi#C4, jiang2020scalor#C2/#C3, crawford2019spatially#C1/#C3, choudhury2022guess#C6, yang2021grouping#C4, darcet2024registers#C2/#C13, oquab2024dinov2#C6, kipf2022conditional#C15).",
        ],
    }
    if smoke:
        res = write_results(work, metrics, g1, extra, check_lines, wall, device, smoke)
        write_md(work, res, tables, extra, check_lines, g1)
        log("smoke: done in %.1f s, results under %s" % (wall, work))
        return
    res = write_results(EXP, metrics, g1, extra, check_lines, wall, device, smoke)
    write_md(EXP, res, tables, extra, check_lines, g1)
    log("done in %.0f s; G1 %s" % (wall, "passed" if g1 else "failed"))


def extra_tol():
    out = []
    for line in open(os.path.join(EXP, "plan.md")):
        if line.startswith("- tolerance "):
            out.append(line[len("- tolerance ") :].strip())
    return out


if __name__ == "__main__":
    main()
