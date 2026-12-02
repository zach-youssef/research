"""Entry point behind run.sh: X4c stage 2, remedy round (a) (plan.md, Method).

One invocation runs the whole experiment; a resumed one (`--resume`, the launcher's resume
command) picks up where the last stopped:
- prep: the checks, the device checks on the run's device, scroll shifts, the splits, the
  feature and displacement caches (stage 1's kept caches when their done-markers match, else
  rebuilt under runs/), B3 and the displacement-cache check; writes work/prep.json. A resume
  with prep.json skips the checks and the device checks.
- arms: a1 (sampled init) and a2 (learned table plus annealed query noise), each one rung of
  X4c's ladder controller under its own 90 min cap, in work/arm_<name>/. An interrupted arm
  resumes from its last checkpoint and replays bit-exactly (gthrun: indexed batches, RNG
  states, deterministic kernels).
- score: the pinned R3 checkpoint (stage 1's, sha256-checked, rescored and checked against
  stage 1's recorded recall), a1 and a2 on the 500 confirmation frames; the validation pick on
  the 200 G1 frames, the paired gains, Gate S2 and the verdicts; results.json and results.md.

`--smoke`: the same on synthetic frames with a tiny random recognizer, on the CPU, with a random
R3 stand-in written and pinned by the smoke, arms of SMOKE["max_steps"] steps, and an
uninterrupted reference run of a1. run.sh runs it as two processes: the first dies (os._exit)
in a1 between two checkpoints (`--smoke-exit-at`), the second (`--smoke --resume`) resumes it
and checks that the resumed a1 equals the reference bit for bit. Writes only runs/<id>/smoke/.

`--device-checks`: the device checks alone on synthetic frames with the full run's model and
loader settings, on the PC's GPU before the full run.
"""

# lib/gthrun bootstrap: before importing torch, gthrun or anything from src/
import os
import sys

if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):  # unset or empty
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # gthrun.resume.CUBLAS_WORKSPACE
_SRC = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_SRC, os.path.normpath(os.path.join(_SRC, "..", "..", "..", "lib"))]

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import data as D  # noqa: E402
import evaluate as E  # noqa: E402
import ladder  # noqa: E402
import ladder_run  # noqa: E402
import memguard as MG  # noqa: E402
import motion  # noqa: E402
import recog  # noqa: E402
import score as SC  # noqa: E402
import shard_io  # noqa: E402
import stagep  # noqa: E402
import stats  # noqa: E402
import train as TR  # noqa: E402
from featcache import FeatureCache, FeatureCacheWriter, NonFiniteFeatures  # noqa: E402
from gthrun import loader as L  # noqa: E402
from gthrun import results as RES  # noqa: E402
from gthrun import resume as RS  # noqa: E402

SRC = _SRC
EXP = os.path.dirname(SRC)
EXP_ID = os.path.basename(EXP)
TITLE = "X4c stage 2: remedy round (a), sampled slot init and annealed query noise"

CLAIMS = ["didolkar2025transfer#C16", "jia2023improving#C12"]
SEED = 0
B3_STD_MIN = 1e-3
G1_LOG_ONLY = 2.0  # ladder.Rules.g1_min above any recall: G1 is logged, never ends an arm (X4c's R3)
ARMS = ("a1", "a2")  # the plan's order: a tie in the validation pick goes to a1

# Stage 1's final R3 checkpoint on TheaterPC (plan.md, "R3 baseline", supervisor decision S2-BASE).
R3_CKPT = {"bytes": 5421324, "sha256": "ac54affd55ea97819831ae1bbfdbda0b921b80b92388819f4f85c946bfc0b915"}
R3_STAGE1_RECALL = 0.048424737456242706  # stage 1's results.json, obj_recall_large (n 5142)
RESCORE_TOL = 0.005  # plan.md: a rescored R3 further than this from stage 1's stops the run
# Stage 1's kept feature cache (its results.json, stage1.feature_cache).
STAGE1_CACHE_DONE_SHA = "18e1259d7e7fa22766eac117fe66d658863a083465793418f3235d87fb49b5e7"

FULL = {
    "n_train": 3000,  # clip ends per recording (X4a's 12,000 training clips)
    "n_eval": 500,
    "n_confirm": 125,  # the 500 confirmation frames
    "n_val": 16,
    "n_g1": 50,  # the 200 validation (G1) frames of the pick
    "n_probe": 250,
    "probe_patches": 64,
    "pca_dim": 64,
    "K": 32,
    "dec_hidden": 64,
    "dec_chunk": 32,
    "batch": 16,
    "group": 4,
    "lr": 4e-4,
    "workers": 3,
    "precision": "bf16",
    "eval_batch": 8,
    "feat_batch": 8,
    "disp_batch": 32,
    "disp_check_batches": 8,
    "b3_rows": 1000,
    "cap_s": 90 * 60.0,  # per arm
    "stop_margin_s": 6 * 60.0,
    "ckpt_every_s": 15 * 60.0,
    "log_every": 50,
    "rules": {},  # ladder.Rules defaults: X4b's and X4c's numbers
    "noise_anneal": 10000,  # a2 (plan.md, "Arms")
    "max_steps": None,
    "device_check_frames": 4,
    "worker_charge_batches": 24,
}
# The smoke: tiny sizes, arms of max_steps steps (the cap is set out of reach, so the step count
# ends them the way the cap ends a full arm), the anneal scaled to the smoke's steps.
SMOKE = dict(FULL, n_train=20, dec_hidden=16, n_eval=6, n_confirm=4, n_val=2, n_g1=3, n_probe=6, probe_patches=16, pca_dim=8, K=4, dec_chunk=4, batch=2, group=2, workers=0, eval_batch=2, feat_batch=4, disp_batch=8, disp_check_batches=2, b3_rows=50, cap_s=1e9, stop_margin_s=0.0, ckpt_every_s=1e9, log_every=5, rules={"warmup": 4, "eval_every": 5, "w_s": 10, "w_p": 10, "half_life": 10, "g1_every": 10, "stuck_min_step": 25}, noise_anneal=12, max_steps=20, device_check_frames=2)
SMOKE_EXIT_AT = 13  # run.sh's first smoke process dies in a1 at this step (its last checkpoint: step 10)
SMOKE_EXIT_CODE = 75
DEVCHECK = dict(SMOKE, pca_dim=FULL["pca_dim"], K=FULL["K"], dec_hidden=FULL["dec_hidden"], dec_chunk=FULL["dec_chunk"], workers=FULL["workers"], probe_patches=64, n_probe=12, b3_rows=100, device_check_frames=4)


def r3_setting(cfg):
    """X4b's rung R3 on X4b's Stage P pick for R3: the recipe every arm keeps."""
    return {"pos": "fourier", "init": "learned", "feat_in": True, "balance_motion": True, "K": cfg["K"], "precision": cfg["precision"], "recompute": True, "dec_chunk": cfg["dec_chunk"], "compile": False, "workers": cfg["workers"], "pin_memory": False, "sa_detach": False}


def arm_setting(cfg, name):
    if name == "a1":
        return dict(r3_setting(cfg), init="sampled")
    if name == "a2":
        return dict(r3_setting(cfg), init="learned_noise", noise_anneal=cfg["noise_anneal"])
    raise ValueError(name)


def rules(cfg):
    return ladder.Rules(**dict(cfg["rules"], g1_min=G1_LOG_ONLY))


def log(msg):
    print("[%s] %s" % (datetime.datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def provenance():
    return RES.provenance(EXP)


def run_checks():
    from checks import check_bootstrap, check_ladder, check_metrics, check_model, check_motion, check_shard_io, check_stage2, check_x4c

    checks = [
        ("check_metrics", check_metrics, "Hypothesis: matching invariant to segment ids, recall 1 on identity and 0 on empty, constructed merge/split, centroid rule, bins"),
        ("check_motion", check_motion, "Hypothesis: phase correlation recovers integer shifts exactly; block matching gives a pasted sprite's motion and 0 on the background"),
        ("check_model", check_model, "chunked checkpointed decoder = naive (float64); recompute and dec-chunk equal in float64; CPU bf16 loss within 5e-2 of fp32; the sampled init's statistics; the micro-batched motion balance equals the single pass; gradcheck of the motion reconstruction"),
        ("check_bootstrap", check_bootstrap, "same seed same interval; resampling within strata; fixed-effect slope"),
        ("check_ladder", check_ladder, "the controller on the known-answer traces, a flat collapsed trace (stuck), a separated flat trace (halve, then converged-fail); shares, the schedule; a mid-rung resume loaded onto the CPU; the collapse metrics"),
        ("check_x4c", check_x4c, "the paired bootstrap; Gate S2, the stage-2 verdict rule and the validation pick on every branch and tie; the checkpoint loader (missing, sha, state dict); batches carry no owner plane; the cap ends the arm and the model is still scored"),
        ("check_shard_io", check_shard_io, "stage 1's shard reader: the single-call zstd chunk decode returns the original bytes with or without a content size in the header, and refuses a missing or wrong expected size; a read whose CRC check fails once is retried on a reopened zip and logged, a member corrupt on disk raises after one logged retry"),
        ("check_stage2", check_stage2, "the noise schedule; an interrupted arm resumes at its checkpoint, replays bit-exactly and books the time past it as lost; a guard trip writes the checkpoint at its step and stops; a CUDA OOM (recompute on) stops the arm without a checkpoint, the last one stands and the resume replays bit-exactly; an OOM, a guard trip and non-finite features map to their exit codes; a stuck loader raises LoaderTimeout; the R3 rescore check"),
    ]
    lines = []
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
        raise SystemExit("CUDA is not available; the full run needs TheaterPC's GPU. On the Mac run only --smoke (CPU).")
    return "cuda"


# --- data -----------------------------------------------------------------------------------------


def splits(sources, cfg):
    val_ends, g1_ends, win, fallback = D.val_split(sources, cfg["n_val"], cfg["n_g1"])
    train_end = D.VAL_WINDOW_ALT[0] if fallback else D.TRAIN_END_MIN
    sp = [D.split(s, cfg["n_train"], cfg["n_eval"], train_end) for s in sources]
    train_ends = [x[0] for x in sp]
    eval_ends = [x[1] for x in sp]
    conf_ends = [D.even(e, cfg["n_confirm"]) for e in eval_ends]
    for name, sets in (("validation", val_ends), ("G1", g1_ends), ("training", train_ends), ("evaluation", eval_ends)):
        if any(len(x) == 0 for x in sets):
            raise SystemExit("split: no %s clips in some recording (%s)" % (name, [len(x) for x in sets]))
    return {"train": train_ends, "eval": eval_ends, "confirm": conf_ends, "val": val_ends, "g1": g1_ends, "val_window": list(win), "val_fallback": bool(fallback), "train_end_min": train_end}


def file_sha256(path):
    """A source file's hash with CRLF normalised (stage 1's displacement-cache key)."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def order_hash(order, extra):
    h = hashlib.sha256(json.dumps(extra, sort_keys=True).encode())
    h.update(np.asarray(order, np.int64).tobytes())
    return h.hexdigest()


def fit_pca(sources, train_ends, model, device, cfg, guard):
    rng = np.random.default_rng(SEED)
    xs = []
    for si, ends in enumerate(train_ends):
        ss = D.even(ends, cfg["n_probe"])
        for b0 in range(0, len(ss), cfg["feat_batch"]):
            guard.check()
            b = ss[b0 : b0 + cfg["feat_batch"]]
            f = recog.patch_features(model, sources[si].frames(b), 5, device)
            for i in range(len(b)):
                fl = f[i].reshape(-1, recog.DIM)
                xs.append(fl[rng.choice(len(fl), size=min(cfg["probe_patches"], len(fl)), replace=False)])
    x = np.concatenate(xs)
    return recog.PCA(cfg["pca_dim"]).fit(x), len(x)


def reusable(path, key, want_sha=None):
    """The done-marker of a kept cache file when it is there for `key` (and, given want_sha, the
    marker's own sha256 matches), else None."""
    done = path + ".done.json"
    if not (os.path.exists(path) and os.path.exists(done)):
        return None
    if want_sha is not None and SC.sha256_file(done) != want_sha:
        log("%s: done-marker sha256 differs from stage 1's recorded %s" % (done, want_sha[:12]))
        return None
    d = RS.load_json(done)
    if d.get("key") != key:
        log("%s: done-marker is for other rows or settings" % done)
        return None
    return d


def feature_cache(dirs, sources, order, model_fn, device, cfg, guard, key, want_sha, build=True):
    """The stride-5 PCA features of every row in `order`, fp16: stage 1's kept cache
    (dirs["kept"]) when its done-marker is stage 1's and matches `key`, else this run's
    (dirs["own"]), reused by its done-marker or built. Returns (FeatureCache, info)."""
    gh, gw = recog.grid_for(5)
    name = "feats_s5_pca%d.npy" % cfg["pca_dim"]
    if dirs.get("kept"):
        p = os.path.join(dirs["kept"], name)
        d = reusable(p, key, want_sha)
        if d is not None:
            log("feature cache: stage 1's kept cache %s (%d rows, built %s)" % (p, d["rows"], d["built"]))
            return FeatureCache(p), dict(d, reused="stage1", path=p)
        log("feature cache: stage 1's kept cache at %s doesn't match; using this run's" % dirs["kept"])
    path = os.path.join(dirs["own"], name)
    d = reusable(path, key)
    if d is not None:
        log("feature cache: reusing %s (%d rows, built %s)" % (path, d["rows"], d["built"]))
        return FeatureCache(path), dict(d, reused="own", path=path)
    if not build:
        raise SystemExit("feature cache: stage 1's kept cache (X4C_CACHE %s) doesn't match this run's key %s, and this mode doesn't build one" % (dirs.get("kept"), key))
    if os.path.exists(path + ".done.json"):
        os.remove(path + ".done.json")
    model, pca, pca_info = model_fn()
    w = FeatureCacheWriter(path, (len(order), gh, gw, cfg["pca_dim"]), np.float16)
    t0 = last = time.time()
    try:
        i = 0
        while i < len(order):
            si = order[i][0]
            j = i
            while j < len(order) and j - i < cfg["feat_batch"] and order[j][0] == si:
                j += 1
            guard.check()
            ss = [s for _, s in order[i:j]]
            f = recog.patch_features(model, sources[si].frames(ss), 5, device)
            w.append(pca.transform(f.reshape(-1, recog.DIM)).reshape(len(ss), gh, gw, cfg["pca_dim"]))
            i = j
            if time.time() - last > 60:
                log("feature cache: %d/%d rows, %.0f s" % (w.n, len(order), time.time() - t0))
                last = time.time()
    finally:
        w.f.close()
    w.close()
    info = {"key": key, "rows": len(order), "shape": [len(order), gh, gw, cfg["pca_dim"]], "bytes": os.path.getsize(path), "build_s": time.time() - t0, "built": datetime.datetime.now().isoformat(timespec="seconds"), **pca_info}
    RS.save_json(path + ".done.json", info)
    log("feature cache: %d rows, %.2f GB in %.0f s" % (len(order), info["bytes"] / MG.GB, info["build_s"]))
    return FeatureCache(path), dict(info, reused=None, path=path)


def disp_cache(dirs, sources, order, shifts, device, cfg, guard, key, build=True):
    """The block-match displacement targets of every row's frame pair, int8 [rows, 2, H/4, W/4]
    (stage 1's recipe): stage 1's kept file when its done-marker matches `key`, else this run's."""
    h, w = sources[0].frame(0).shape[:2]
    if dirs.get("kept"):
        p = os.path.join(dirs["kept"], "disp_s4.npy")
        d = reusable(p, key)
        if d is not None:
            log("displacement cache: stage 1's kept cache %s (%d rows)" % (p, d["rows"]))
            return p, dict(d, reused="stage1", path=p)
    path = os.path.join(dirs["own"], "disp_s4.npy")
    d = reusable(path, key)
    if d is not None:
        log("displacement cache: reusing %s (%d rows)" % (path, d["rows"]))
        return path, dict(d, reused="own", path=path)
    if not build:
        raise SystemExit("displacement cache: stage 1's kept cache (X4C_CACHE %s) doesn't match this run's key %s, and this mode doesn't build one" % (dirs.get("kept"), key))
    if os.path.exists(path + ".done.json"):
        os.remove(path + ".done.json")
    shape = (len(order), 2, h // motion.CELL, w // motion.CELL)
    wr = FeatureCacheWriter(path, shape, np.int8)
    t0 = last = time.time()
    n = cfg["disp_batch"]
    try:
        i = 0
        while i < len(order):
            si = order[i][0]
            j = i
            while j < len(order) and j - i < n and order[j][0] == si:
                j += 1
            guard.check()
            ss = [s for _, s in order[i:j]]
            pairs = torch.from_numpy(np.stack([np.stack([sources[si].frame(max(s - 1, 0)), sources[si].frame(s)]) for s in ss]))
            sh = torch.from_numpy(np.stack([shifts[si][s : s + 1] for s in ss]))
            with torch.no_grad():
                x, _, comp = motion.motion_inputs(pairs.to(device), sh)
                dd = motion.displacements(x, comp)[:, 0]
            dd = dd.cpu().numpy()
            dd[[k for k, s in enumerate(ss) if s == 0]] = 0
            if np.abs(dd).max(initial=0) > 127:
                raise ValueError("displacement cache: a displacement outside int8")
            wr.append(dd.astype(np.int8))
            i = j
            if time.time() - last > 60:
                log("displacement cache: %d/%d rows, %.0f s" % (wr.n, len(order), time.time() - t0))
                last = time.time()
    finally:
        wr.f.close()
    wr.close()
    info = {"key": key, "rows": len(order), "shape": list(shape), "bytes": os.path.getsize(path), "build_s": time.time() - t0, "built": datetime.datetime.now().isoformat(timespec="seconds")}
    RS.save_json(path + ".done.json", info)
    log("displacement cache: %d rows, %.2f GB in %.0f s" % (len(order), info["bytes"] / MG.GB, info["build_s"]))
    return path, dict(info, reused=None, path=path)


def check_disp_cache(ctx, n_batches):
    """The loader's cached displacements equal on-the-fly block matching exactly on n_batches
    training batches, and its features equal the cache's rows (stage 1's check)."""
    loader, it = ctx.make_loader(r3_setting(ctx.cfg), 0)
    try:
        for b in range(n_batches):
            frames, sh, rows, feats, disp = next(it)
            _, _, ref = motion.motion_targets(frames.to(ctx.device), sh)
            got = disp.to(ctx.device).float()
            if not torch.equal(got, ref):
                raise SystemExit("displacement cache: batch %d differs from on-the-fly block matching in %d of %d values" % (b, int((got != ref).sum()), ref.numel()))
            if not np.array_equal(feats.numpy(), ctx.cache.rows(rows.numpy().reshape(-1)).reshape(feats.shape)):
                raise SystemExit("loader features of batch %d differ from the feature cache's rows" % b)
    finally:
        L.shutdown(loader)
    log("displacement cache: equal to on-the-fly block matching on %d training batches" % n_batches)
    return {"batches": n_batches, "values_per_batch": int(ref.numel()), "equal": True}


def b3(cache, n_rows):
    """B3: no dead PCA channel (per-channel std over n_rows evenly spaced rows > 1e-3)."""
    ids = D.even(np.arange(len(cache)), n_rows)
    x = np.concatenate([cache.rows(ids[i : i + 100]).astype(np.float32) for i in range(0, len(ids), 100)])
    std = x.reshape(-1, x.shape[-1]).std(0)
    return {"rows": int(len(ids)), "std_min": float(std.min()), "std_max": float(std.max()), "dead_channels": int((std <= B3_STD_MIN).sum()), "pass": bool((std > B3_STD_MIN).all())}


# --- the training context -------------------------------------------------------------------------


class Ctx:
    """What the ladder needs (trainers, loaders, the fixed evaluation sets), with stage 1's
    model config, gthrun's replay loader and the smoke's process exit."""

    exit_at = None  # the smoke: the process dies (os._exit) once a trainer reaches this step

    def __init__(self, cfg, sources, shifts, sp, rowmaps, cache, disp_path, device, guard):
        self.cfg = cfg
        self.sources = sources
        self.shifts = shifts
        self.sp = sp
        self.rowmaps = rowmaps
        self.cache = cache
        self.disp_path = disp_path
        self.device = device
        self.guard = guard
        self.log = log
        self.total_vram = stagep.card_total(device)
        self.gts = {"val": E.GroundTruth(sources, sp["g1"], shifts, D.T), "confirm": E.GroundTruth(sources, sp["confirm"], shifts, D.T)}

    def model_cfg(self, setting):
        c = self.cfg
        base = {"seed": SEED, "grid": (56, 80), "feat_dim": c["pca_dim"], "dec_hidden": c["dec_hidden"], "lr": c["lr"], "warmup": ladder.Rules(**c["rules"]).warmup, "w_pix": 0.1, "w_motion": 1.0, "K": c["K"], "pos": "table", "init": "learned", "feat_in": False, "noise_anneal": c["noise_anneal"]}
        return dict(base, **setting)

    def make_trainer(self, setting):
        tr = TR.Trainer(self.model_cfg(setting), self.device, self.cache)
        if self.exit_at is not None:
            step, at = tr.train_step, self.exit_at

            def train_step(batch, **kw):
                if tr.step >= at:
                    log("smoke: the process exits at step %d (code %d, no cleanup)" % (tr.step, SMOKE_EXIT_CODE))
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(SMOKE_EXIT_CODE)
                return step(batch, **kw)

            tr.train_step = train_step
        return tr

    def make_loader(self, setting, start=0):
        c = self.cfg
        make = D.ClipBatches(self.sources, self.sp["train"], self.shifts, self.rowmaps, c["batch"], c["group"], feat_path=self.cache.path, disp_path=self.disp_path, feat_frames="all" if setting.get("feat_in") else "last")
        return L.replay_loader(make, seed=SEED, start=start, workers=setting["workers"], pin=bool(setting["pin_memory"]) and self.device == "cuda", timeout_s=L.LOADER_TIMEOUT_S)

    def val_batches(self):
        _, gen = D.fixed_batches(self.sources, self.sp["val"], self.shifts, self.rowmaps, self.cfg["batch"])
        return gen()

    def g1(self, trainer, which):
        gt = self.gts[which]
        ends = self.sp["g1"] if which == "val" else self.sp["confirm"]
        _, gen = D.fixed_batches(self.sources, ends, self.shifts, self.rowmaps, self.cfg["eval_batch"])
        outs, ms = TR.run_model(trainer.model, gen(), self.cache, trainer.cfg, self.device, self.guard)
        rows, frames = E.score(gt, lambda fi: {"labels": TR.native(outs[fi]["grid"]), "labels_prev": TR.native(outs[fi]["grid_prev"]), "active": outs[fi]["active"]}, track=True)
        m, _ = E.summarise(rows, frames, "", track=True)
        keep = {k: {"value": float(m[k]["value"]), "n": int(m[k]["n"])} for k in ("obj_recall_large", "obj_recall_all", "merge_rate", "split_rate") if k in m}
        return {"recall_large": float(m["obj_recall_large"]["value"]), "merge_rate": float(m["merge_rate"]["value"]), "n": int(m["obj_recall_large"]["n"]), "metrics": keep, "ms_per_frame": ms}


class ModelOnly:
    """A loaded checkpoint's model and config where Ctx.g1 takes a trainer."""

    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg


# --- preflight ------------------------------------------------------------------------------------


def preflight_items(cfg, sources, device, smoke, worker_charge):
    h, w = sources[0].frame(0).shape[:2]
    gh, gw = recog.grid_for(5, h, w)
    n_params = sum(p.numel() for p in TR.build_model(dict(cfg, grid=(56, 80), feat_dim=cfg["pca_dim"], feat_in=True, init="learned_noise", pos="fourier", seed=SEED)).parameters())
    chunk = max(int(getattr(s, "chunk", 1)) for s in sources)
    return MG.preflight(cfg, worker_charge=worker_charge, n_sources=len(sources), frame_hw=(h, w), chunk=chunk, cache_limits=(shard_io.FRAME_CACHE_CHUNKS, shard_io.MASK_CACHE_CHUNKS), recognizer="tiny" if smoke else "dinov2", recog_tokens=gh * gw, recog_dim=recog.DIM, n_params=n_params, device=device, n_eval=(cfg["n_g1"] + cfg["n_confirm"]) * len(sources), n_probe_total=cfg["n_probe"] * len(sources), feat_row_bytes=gh * gw * cfg["pca_dim"] * 2, disp_row_bytes=2 * (h // motion.CELL) * (w // motion.CELL))


def run_preflight(cfg, sources, c, device, smoke, worker_charge):
    ok, lines, summary = MG.preflight_report(c, *preflight_items(cfg, sources, device, smoke, worker_charge))
    for line in lines:
        log(line)
    return ok, summary


def refuse_preflight(args):
    msg = "memory preflight: the expected peak exceeds the cap (see the table above); refusing to start. Lower the sizes, or override the cap with --ram-cap-gb / --vram-frac if the estimate is known to be pessimistic."
    if args.no_preflight:
        log("--no-preflight: " + msg.split(";")[0] + "; continuing")
        return False
    log(msg)
    sys.stderr.write(msg + "\n")
    return True


# --- R3, device checks ----------------------------------------------------------------------------


def r3_ckpt(smoke, work):
    """(path, expected sha256) of the R3 checkpoint: the pinned stage-1 file (X4C_R3_CKPT), or
    the smoke's stand-in, pinned by the smoke when it writes it."""
    if smoke:
        p = os.path.join(work, "standin_ckpt_R3.pt")
        rec = RS.load_json(p + ".sha256.json")
        return p, rec["sha256"] if rec else None
    return os.environ.get("X4C_R3_CKPT", ""), R3_CKPT["sha256"]


def write_standin(ctx, cfg, work):
    """The smoke's R3: a randomly initialised trainer in the ladder's checkpoint format, its
    sha256 pinned beside it."""
    p = os.path.join(work, "standin_ckpt_R3.pt")
    tr = ctx.make_trainer(r3_setting(cfg))
    ladder_run.save_ckpt(p, tr, ladder.Controller(rules(cfg)), {"rung_used_s": 0.0, "setting_over": {}})
    RS.save_json(p + ".sha256.json", {"sha256": SC.sha256_file(p)})
    return p


def check_rescore(value, expected=R3_STAGE1_RECALL, tol=RESCORE_TOL):
    """plan.md, "R3 baseline": the rescored R3 within tol of stage 1's recorded recall, else
    the scorer or the features differ from stage 1's and the run stops."""
    diff = abs(float(value) - float(expected))
    if not diff <= tol:
        raise SystemExit("R3 rescore: obj_recall_large %.6f vs stage 1's %.6f (|diff| %.6f > %.3f): the scorer or the features differ from stage 1's; stopping" % (value, expected, diff, tol))
    return {"value": float(value), "stage1": float(expected), "abs_diff": diff, "tol": tol, "ok": True}


R3_SCORED = "r3_scored.pkl"


def r3_rescore(ctx, cfg, smoke, work, device, guard):
    """plan.md, "R3 baseline": the pinned R3 loaded on the device, scored on the confirmation
    frames and checked against stage 1's recall (check_rescore: off by more than RESCORE_TOL
    stops the run). Runs in prep, before any arm trains (code review 1, M1), so a scorer or
    feature mismatch costs no arm time; the scored record goes to work/r3_scored.pkl for
    phase_score. Returns {"checkpoint", "rescore", "arms_present", "scored"}."""
    path, sha = r3_ckpt(smoke, work)
    mcfg = ctx.model_cfg(r3_setting(cfg))
    model, r3rec = SC.load_ckpt_model(path, sha, mcfg, device)
    log("R3 checkpoint %s: %s" % (path, r3rec["status"]))
    if model is None:
        raise SystemExit("R3 checkpoint %s: %s; stopping" % (path, r3rec["status"]))
    arms_present = [n for n in ARMS if os.path.exists(os.path.join(work, "arm_" + n))]
    if arms_present:
        raise SystemExit("R3 rescore: arm dirs %s exist already; the rescore must come before any arm" % arms_present)
    seg = score_model(ctx, model, mcfg, device, guard, ctx.gts["confirm"], "r3_")
    del model
    stagep.free_device(device)
    value = float(seg["metrics"]["r3_obj_recall_large"]["value"])
    if smoke:
        rescore = {"value": value, "stage1": R3_STAGE1_RECALL, "ok": None, "note": "the smoke's R3 is a random stand-in: not compared"}
    else:
        rescore = check_rescore(value)
    rescore["frames"] = len(ctx.gts["confirm"].items)
    log("R3 rescored before the arms: obj_recall_large %.6f on %d frames (stage 1 %.6f)%s" % (value, rescore["frames"], R3_STAGE1_RECALL, "" if smoke else ", within %.3f" % RESCORE_TOL))
    out = os.path.join(work, R3_SCORED)
    with open(out + ".tmp", "wb") as f:
        pickle.dump(seg, f, protocol=4)
    os.replace(out + ".tmp", out)
    return {"checkpoint": r3rec, "rescore": rescore, "arms_present": arms_present, "scored": out}


def subset_batches(ctx, n_frames):
    per = max(1, n_frames // len(ctx.sources))
    ends = [D.even(e, per) for e in ctx.sp["confirm"]]
    _, gen = D.fixed_batches(ctx.sources, ends, ctx.shifts, ctx.rowmaps, ctx.cfg["eval_batch"])
    return E.GroundTruth(ctx.sources, ends, ctx.shifts, D.T), gen


def state_dict_compare(a, b):
    """Tensor-by-tensor comparison of two model state dicts (informational)."""
    keys = sorted(set(a) | set(b))
    diff = {}
    equal = 0
    for k in keys:
        if k not in a or k not in b or a[k].shape != b[k].shape:
            diff[k] = "missing or shape"
            continue
        if torch.equal(a[k], b[k]):
            equal += 1
        else:
            diff[k] = float((a[k].float() - b[k].float()).abs().max())
    return {"tensors": len(keys), "equal": equal, "max_abs_diff": diff}


def device_checks(ctx, cfg, work, smoke):
    """The device-dependent paths on the run's device (plan.md, Correctness checks, "On the
    PC's GPU"), for both arms' settings: data loading into the device with the run's workers,
    bf16 autocast against fp32 on a batch, checkpoint save / load (map_location cpu) / resume
    with an exact replay of the next steps, the pinned R3 loaded on the device and scored on a
    few confirmation frames, and the state-dict comparison with the reproduction's R3
    (X4C_R3_REPRO, informational). Raises SystemExit on a failure; returns the record."""
    from model import losses

    dev = ctx.device
    out = {"device": dev}
    setting = r3_setting(cfg)
    mcfg = ctx.model_cfg(setting)
    loader, it = ctx.make_loader(setting)
    try:
        batches = [next(it) for _ in range(5)]
    finally:
        L.shutdown(loader)
    for i, b in enumerate(batches):
        if not np.array_equal(b[3].numpy().astype(np.float32), ctx.cache.rows(b[2].numpy().reshape(-1)).astype(np.float32).reshape(b[3].shape)):
            raise SystemExit("device check: loader batch %d's features differ from the cache rows" % i)
        x = TR.inputs(b, ctx.cache, mcfg, dev)
        bad = [k for k, v in x.items() if v is not None and (v.device.type != torch.device(dev).type or not torch.isfinite(v).all())]
        if bad:
            raise SystemExit("device check: inputs %s not finite or not on %s" % (bad, dev))
    out["loader"] = {"workers": setting["workers"], "batches": len(batches), "ok": True}
    tr = ctx.make_trainer(setting)
    x = TR.inputs(batches[0], ctx.cache, mcfg, dev)
    with torch.no_grad():
        o32 = tr.model(x["rgb"], x["diff"], use_checkpoint=False, feats_in=x["feats_in"])
        l32 = float(losses(o32, x["rgb_t"], x["feat_t"], x["disp_t"], 1.0, tr.w_motion, mcfg["w_pix"])[0])
        with TR.autocast("bf16", dev):
            o16 = tr.model(x["rgb"], x["diff"], use_checkpoint=False, feats_in=x["feats_in"])
        l16 = float(losses(o16, x["rgb_t"], x["feat_t"], x["disp_t"], 1.0, tr.w_motion, mcfg["w_pix"])[0])
    rel = abs(l16 - l32) / abs(l32)
    out["bf16"] = {"loss_fp32": l32, "loss_bf16": l16, "rel": rel, "ok": rel < 5e-2}
    if not rel < 5e-2:
        raise SystemExit("device check: bf16 loss %.6g vs fp32 %.6g (rel %.3g >= 5e-2)" % (l16, l32, rel))
    del tr
    out["resume"] = {}
    for arm in ARMS:
        out["resume"][arm] = resume_replay(ctx, arm_setting(cfg, arm), batches, work)
    stagep.free_device(dev)
    path, sha = r3_ckpt(smoke, work)
    model, rec = SC.load_ckpt_model(path, sha, mcfg, dev)
    out["r3"] = rec
    if model is not None:
        gt, gen = subset_batches(ctx, cfg["device_check_frames"])
        g, a, ms = SC.model_grids(model, gen(), ctx.cache, mcfg, dev, ctx.guard)
        rows, frames, _ = SC.score_grids(gt, g, a)
        m, _ = E.summarise(rows, frames, "")
        rec.update(frames=len(gt.items), obj_recall_all=float(m["obj_recall_all"]["value"]), ms_per_frame=ms)
        repro = os.environ.get("X4C_R3_REPRO")
        if smoke:
            out["r3_vs_repro"] = {"status": "skipped: the smoke's R3 is a stand-in"}
        elif repro and os.path.exists(repro):
            other = RS.load_ckpt(repro)["trainer"]["model"]
            mine = RS.load_ckpt(path)["trainer"]["model"]
            out["r3_vs_repro"] = dict(state_dict_compare(mine, other), path=repro, sha256=SC.sha256_file(repro))
        else:
            out["r3_vs_repro"] = {"status": "X4C_R3_REPRO not given or missing"}
        del model
    stagep.free_device(dev)
    return out


def resume_replay(ctx, setting, batches, work):
    """A step, a checkpoint, another step; then a fresh trainer from the checkpoint (loaded onto
    the CPU, as the ladder loads it) replays that step: losses, parameters and
    optimizer state must come out bit-identical (deterministic kernels)."""
    tr = ctx.make_trainer(setting)
    tr.train_step(batches[0])
    ck = os.path.join(work, "device_check_ckpt.pt")
    ladder_run.save_ckpt(ck, tr, ladder.Controller(rules(ctx.cfg)), {"rung_used_s": 1.0, "setting_over": {}})
    la = [tr.train_step(batches[1])["loss"]]
    saved = RS.load_ckpt(ck)
    tr2 = ctx.make_trainer(setting)
    tr2.load_state_dict(saved["trainer"])
    lb = [tr2.train_step(batches[1])["loss"]]
    os.remove(ck)
    params = all(torch.equal(a, b) for a, b in zip(tr.model.state_dict().values(), tr2.model.state_dict().values()))
    opt = all(torch.equal(sa[k], sb[k]) for sa, sb in zip(tr.opt.state_dict()["state"].values(), tr2.opt.state_dict()["state"].values()) for k in sa if torch.is_tensor(sa[k]))
    rec = {"init": setting["init"], "losses": la, "losses_resumed": lb, "losses_equal": la == lb, "params_equal": params, "opt_equal": opt, "step": tr2.step}
    if not (la == lb and params and opt and tr.step == tr2.step):
        raise SystemExit("device check: the resume of a %s trainer didn't replay bit-exactly (%s)" % (setting["init"], json.dumps(rec)))
    return rec


# --- phases ---------------------------------------------------------------------------------------


def setup_data(cfg, smoke, work, sources, device, guard, build=True):
    """Shifts, splits, both caches (stage 1's kept ones when they match; with build=False only
    those, else SystemExit) and the context."""
    own = os.path.join(work, "cache")
    os.makedirs(own, exist_ok=True)
    kept = None if smoke else os.environ.get("X4C_CACHE") or None
    dirs = {"own": own, "kept": kept}
    with guard.stage("shifts"):
        t = time.time()
        shifts = []
        for s in sources:
            p = os.path.join(kept, "shifts_%s.npy" % s.name) if kept else None
            shifts.append(D.source_shifts(s, p if p and os.path.exists(p) else os.path.join(own, "shifts_%s.npy" % s.name)))
        log("scroll shifts: %.0f s" % (time.time() - t))
    sp = splits(sources, cfg)
    log("splits: train %s, validation window %s%s: %s clips, %s G1 frames; evaluation %s, confirmation %s" % ([len(x) for x in sp["train"]], sp["val_window"], " (fallback)" if sp["val_fallback"] else "", [len(x) for x in sp["val"]], [len(x) for x in sp["g1"]], [len(x) for x in sp["eval"]], [len(x) for x in sp["confirm"]]))
    rowmaps, order = D.row_index(sources, [sp["train"], sp["val"], sp["g1"], sp["confirm"]])
    key = order_hash(order, {"pca_dim": cfg["pca_dim"], "n_probe": cfg["n_probe"], "probe_patches": cfg["probe_patches"], "smoke": smoke, "sources": [s.name for s in sources]})

    def recognizer():
        if smoke:
            model, name = recog.TinyRecognizer(SEED).eval(), "tiny-random (smoke)"
        else:
            if not os.environ.get("DINOV2_CODE"):
                raise SystemExit("feature cache: stage 1's cache doesn't match and DINOV2_CODE isn't set to rebuild it (run.sh: X4C_DINOV2)")
            model, name = recog.load_dinov2(os.environ["DINOV2_CODE"])
        log("recognizer: %s" % name)
        with guard.stage("pca_fit"):
            t = time.time()
            pca, n = fit_pca(sources, sp["train"], model, device, cfg, guard)
            log("PCA-%d fit on %d patches: explained variance %.4f (%.0f s)" % (cfg["pca_dim"], n, pca.explained, time.time() - t))
        np.savez(os.path.join(own, "pca.npz"), mean=pca.mean, components=pca.components, explained=pca.explained)
        return model, pca, {"recognizer": name, "pca_explained_var": pca.explained, "pca_fit_patches": int(n)}

    with guard.stage("feature_cache"):
        cache, cache_info = feature_cache(dirs, sources, order, recognizer, device, cfg, guard, key, None if smoke else STAGE1_CACHE_DONE_SHA, build)
    with guard.stage("disp_cache"):
        dkey = order_hash(order, {"shifts": hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes() for x in shifts)).hexdigest(), "motion": [motion.SEARCH, motion.CELL, motion.WIN, motion.STILL_SAD, motion.DISP_PENALTY], "motion_py": file_sha256(motion.__file__), "smoke": smoke, "sources": [s.name for s in sources]})
        disp_path, disp_info = disp_cache(dirs, sources, order, shifts, device, cfg, guard, dkey, build)
    if device == "cuda":
        torch.cuda.empty_cache()
    ctx = Ctx(cfg, sources, shifts, sp, rowmaps, cache, disp_path, device, guard)
    cache_info = dict(cache_info, done_marker_sha256=SC.sha256_file(cache.path + ".done.json"), disp_cache=disp_info)
    return ctx, cache_info


def phase_prep(cfg, smoke, work, device, guard, pre, ctx, cache_info, worker):
    t0 = time.time()
    with guard.stage("checks"):
        check_lines = run_checks()
    b3r = b3(ctx.cache, cfg["b3_rows"])
    log("B3: per-channel std over %d rows %.4g..%.4g, %d dead channels -> %s" % (b3r["rows"], b3r["std_min"], b3r["std_max"], b3r["dead_channels"], "pass" if b3r["pass"] else "FAIL"))
    if not b3r["pass"]:
        raise SystemExit("B3: dead PCA channels in the feature cache")
    with guard.stage("disp_check"):
        disp_check = check_disp_cache(ctx, cfg["disp_check_batches"])
    if smoke:
        write_standin(ctx, cfg, work)
    with guard.stage("device_checks"):
        t = time.time()
        dc = device_checks(ctx, cfg, work, smoke)
        log("device checks on %s: %s (%.0f s)" % (device, json.dumps(dc, default=float), time.time() - t))
    if dc["r3"]["status"] != "ok":
        raise SystemExit("R3 checkpoint %s: %s" % (dc["r3"]["path"], dc["r3"]["status"]))
    with guard.stage("r3_rescore"):
        r3 = r3_rescore(ctx, cfg, smoke, work, device, guard)
    sp = ctx.sp
    rec = {"checks": check_lines, "device_checks": dc, "r3": r3, "feature_cache": cache_info, "disp_check": disp_check, "b3": b3r, "splits": dict({k: sp[k] for k in ("val_window", "val_fallback", "train_end_min")}, counts={k: [len(x) for x in sp[k]] for k in ("train", "eval", "confirm", "val", "g1")}), "preflight": pre, "worker_charge": worker, "memory": guard.summary(), "wall_s": time.time() - t0}
    RS.save_json(os.path.join(work, "prep.json"), rec)
    log("prep: wrote %s" % os.path.join(work, "prep.json"))
    return rec


def arm_ladder(ctx, cfg, work, name, out=None):
    return ladder_run.Ladder(ctx, [(name, arm_setting(cfg, name))], {}, rules(cfg), cfg["cap_s"], out or os.path.join(work, "arm_" + name), stop_margin_s=cfg["stop_margin_s"], ckpt_every_s=cfg["ckpt_every_s"], log_every=cfg["log_every"], max_steps=cfg["max_steps"])


def phase_arm(ctx, cfg, work, guard, name, inv, out=None):
    lad = arm_ladder(ctx, cfg, work, name, out)
    if lad.state.get("done"):
        log("arm %s: done (%s at step %s)" % (name, lad.state["records"][name]["outcome"], lad.state["records"][name].get("step")))
        return lad.state["records"][name]
    persist = lad.persist

    def persist_and_beat():  # every checkpoint also records the invocation's progress
        persist()
        inv.beat()

    lad.persist = persist_and_beat
    with guard.stage("arm_" + name):
        state = lad.run()
    return state["records"][name]


def load_trainer_model(ctx, setting, ck):
    d = RS.load_ckpt(ck)
    tr = ctx.make_trainer(dict(setting, **d.get("setting_over", {})))
    tr.load_state_dict(d["trainer"])
    return tr


def smoke_reference(ctx, cfg, work, guard, inv):
    """The smoke: a1 uninterrupted in work/ref_a1, once, for the bit-exact resume check."""
    out = os.path.join(work, "ref_a1")
    exit_at, ctx.exit_at = ctx.exit_at, None
    try:
        return phase_arm(ctx, cfg, work, guard, "a1", inv, out)
    finally:
        ctx.exit_at = exit_at


def smoke_resume_check(ctx, cfg, work):
    """The smoke's resumed a1 (it died at SMOKE_EXIT_AT, after its checkpoint at step 10)
    equals the uninterrupted reference: the same step and every tensor of the trainer state."""
    a = RS.load_ckpt(os.path.join(work, "arm_a1", "ckpt_a1.pt"))["trainer"]
    b = RS.load_ckpt(os.path.join(work, "ref_a1", "ckpt_a1.pt"))["trainer"]
    same = a["step"] == b["step"] and all(torch.equal(x, y) for x, y in zip(a["model"].values(), b["model"].values()))
    st = RS.load_json(os.path.join(work, "arm_a1", ladder_run.STATE))
    events = st["records"]["a1"]
    rec = {"step": int(a["step"]), "equal_to_reference": bool(same), "trace_steps": [t["step"] for t in events["trace"]], "lost": events.get("lost")}
    ck_step = (SMOKE_EXIT_AT // rules(cfg).eval_every) * rules(cfg).eval_every
    if not (len(events.get("lost") or []) == 1 and events["lost"][0]["from_step"] == ck_step and events["lost"][0]["s"] >= 0):
        raise SystemExit("smoke: the process death wasn't booked as lost time from the checkpoint at step %d (%s)" % (ck_step, json.dumps(rec)))
    if not same:
        raise SystemExit("smoke: the resumed a1 differs from the uninterrupted reference (%s)" % json.dumps(rec))
    log("smoke: the resumed a1 equals the uninterrupted reference at step %d; the death booked %s" % (rec["step"], json.dumps(rec["lost"])))
    return rec


def score_model(ctx, model, mcfg, device, guard, gt, prefix):
    _, gen = D.fixed_batches(ctx.sources, ctx.sp["confirm"], ctx.shifts, ctx.rowmaps, ctx.cfg["eval_batch"])
    g, a, ms = SC.model_grids(model, gen(), ctx.cache, mcfg, device, guard)
    rows, frames, n_used = SC.score_grids(gt, g, a)
    m, table, per_bin = SC.summary(rows, frames, n_used, prefix)
    val = ctx.g1(ModelOnly(model, mcfg), "val")
    return {"rows": rows, "frames": frames, "metrics": m, "table": table, "per_bin": per_bin, "ms_per_frame": ms, "val": val}


KEY_METRICS = ["obj_recall_large", "obj_recall_small", "obj_recall_tiny", "obj_recall_all", "obj_recall_moving", "obj_recall_static", "merge_rate", "split_rate", "split_rate_large", "hidden_fp_rate", "recall_count_slope", "active_slots_median"]


def gain_entry(g):
    return {"value": g[0], "unit": "1", "n": g[3], "ci": {"low": g[1], "high": g[2], "level": stats.LEVEL}}


def phase_score(cfg, smoke, work, device, guard, ctx, prep, arm_recs, inv, extra_checks):
    gt = ctx.gts["confirm"]
    segs = {}
    r3rec, rescore = prep["r3"]["checkpoint"], prep["r3"]["rescore"]
    with open(os.path.join(work, R3_SCORED), "rb") as f:
        segs["r3"] = pickle.load(f)  # prep's scoring of R3 (r3_rescore), before the arms
    log("R3: prep's scoring, obj_recall_large %.6f (stage 1 %.6f)" % (rescore["value"], R3_STAGE1_RECALL))
    with guard.stage("score"):
        for name in ARMS:
            tr = load_trainer_model(ctx, arm_setting(cfg, name), os.path.join(work, "arm_" + name, "ckpt_%s.pt" % name))
            segs[name] = score_model(ctx, tr.model, tr.cfg, device, guard, gt, name + "_")
            del tr
            stagep.free_device(device)
    m = {}
    for name, s in segs.items():
        m.update({name + "_" + k: v for k, v in ((k[len(name) + 1 :], v) for k, v in s["metrics"].items()) if k in KEY_METRICS})
        m[name + "_val_obj_recall_large"] = {"value": s["val"]["recall_large"], "unit": "1", "n": s["val"]["n"]}
    a1g = SC.paired_gain(segs["a1"]["rows"], segs["a1"]["frames"], segs["r3"]["rows"], segs["r3"]["frames"], size_bin=2)
    a2g = SC.paired_gain(segs["a2"]["rows"], segs["a2"]["frames"], segs["r3"]["rows"], segs["r3"]["frames"], size_bin=2)
    a1all = SC.paired_gain(segs["a1"]["rows"], segs["a1"]["frames"], segs["r3"]["rows"], segs["r3"]["frames"], size_bin=None)
    a2all = SC.paired_gain(segs["a2"]["rows"], segs["a2"]["frames"], segs["r3"]["rows"], segs["r3"]["frames"], size_bin=None)
    m["sampled_init_gain_large"] = gain_entry(a1g)
    m["noise_gain_large"] = gain_entry(a2g)
    m["sampled_init_gain_all"] = gain_entry(a1all)
    m["noise_gain_all"] = gain_entry(a2all)
    val = {n: segs[n]["val"]["recall_large"] for n in ARMS}
    pick = SC.pick_arm(val)
    picked = segs[pick]["metrics"]
    m["obj_recall_large"] = dict(picked[pick + "_obj_recall_large"])
    m["merge_rate"] = dict(picked[pick + "_merge_rate"])
    gate = SC.gate_s2(m["obj_recall_large"]["value"])
    _, dirty, _, _ = provenance()
    exploratory = bool(dirty or smoke)
    v = {
        "didolkar2025transfer#C16": (SC.verdict_s2(a1g[0], a1g[1]), "sampled_init_gain_large %.4f [%.4f, %.4f] (a1 %.4f vs R3 %.4f, n %d large sprites on %d frames)" % (a1g[0], a1g[1], a1g[2], m["a1_obj_recall_large"]["value"], m["r3_obj_recall_large"]["value"], a1g[3], len(gt.items))),
        "jia2023improving#C12": (SC.verdict_s2(a2g[0], a2g[1]), "noise_gain_large %.4f [%.4f, %.4f] (a2 %.4f vs R3 %.4f, n %d large sprites on %d frames)" % (a2g[0], a2g[1], a2g[2], m["a2_obj_recall_large"]["value"], m["r3_obj_recall_large"]["value"], a2g[3], len(gt.items))),
    }
    if exploratory:
        v = {k: ("inconclusive", "exploratory run (%s); by the plan: %s; %s" % ("smoke" if smoke else "dirty tree", x[0], x[1])) for k, x in v.items()}
    verdicts = {k: {"verdict": x[0], "evidence": x[1]} for k, x in v.items()}
    metrics = SC.flat_ci(m)
    for name in ARMS:
        r = arm_recs[name]
        metrics[name + "_steps"] = RES.metric(r.get("step", 0), "steps", 1)
        metrics[name + "_used_s"] = RES.metric(r["used_s"], "s", 1)
        metrics[name + "_lost_s"] = RES.metric(sum(x["s"] for x in r.get("lost") or []), "s", 1)
        sep = [ev for ev in r["events"] if ev[1] == "separated"]
        if sep:
            metrics[name + "_steps_to_separation"] = RES.metric(sep[0][0], "steps", 1)
    out_dir = work if smoke else EXP
    gate_line = "Gate S2: **%s**. Picked arm %s (validation obj_recall_large a1 %.4f, a2 %.4f on %d large sprites of the %d G1 frames; a tie goes to a1); its confirmation obj_recall_large %.4f [%.4f, %.4f], merge_rate %.4f (the gate is 0.3: %s)." % (gate, pick, val["a1"], val["a2"], segs[pick]["val"]["n"], len(ctx.gts["val"].items), m["obj_recall_large"]["value"], m["obj_recall_large"]["ci"]["low"], m["obj_recall_large"]["ci"]["high"], m["merge_rate"]["value"], "the arm is a slot model X20's arm (vi) may use" if gate == "available" else "the track stops and pauses until X20")
    sections = [("Gate S2", [gate_line, "", "R3 is stage 1's checkpoint, rescored here: obj_recall_large %.4f (stage 1 recorded %.4f)." % (rescore["value"], R3_STAGE1_RECALL)])]
    sections.append(("Arms", arm_lines(arm_recs, cfg)))
    sections.append(("Breakdown", breakdown_lines(segs)))
    dc = prep["device_checks"]
    checks = list(prep["checks"]) + [
        "- device checks on %s (prep): loader with %d workers, %d batches equal to the cache rows; bf16 loss rel diff %.2g vs fp32 (< 5e-2); resume from a checkpoint loaded onto the CPU replays a step bit-exactly for a1 and a2 (losses, parameters, optimizer); the R3 checkpoint loaded on the device: %s" % (dc["device"], dc["loader"]["workers"], dc["loader"]["batches"], dc["bf16"]["rel"], dc["r3"]["status"]),
        "- B3: %d dead PCA channels over %d rows; displacement cache equal to on-the-fly block matching on %d batches" % (prep["b3"]["dead_channels"], prep["b3"]["rows"], prep["disp_check"]["batches"]),
        "- R3 rescore (prep, before any arm): %s" % ("obj_recall_large %.6f, |diff| %.6f from stage 1's (<= %.3f)" % (rescore["value"], rescore["abs_diff"], RESCORE_TOL) if rescore.get("ok") else rescore["note"]),
    ] + extra_checks
    cmd = "python3 tools/pc/launch.py submit ... -- 'C:\\Program Files\\Git\\bin\\bash.exe' run.sh --ram-cap-gb 24 (resume command: run.sh --ram-cap-gb 24 --resume)"
    reproduce = RES.reproduce_lines(cmd, inv.total_s(), RES.tolerances(os.path.join(EXP, "plan.md")), extra=["Environment on TheaterPC (nothing is downloaded): X4C_SHARDS (X4a's masked shards), X4C_DINOV2 (X4a's dinov2 dir; used only when the cache is rebuilt), X4C_CACHE (stage 1's kept cache dir; optional, a fresh clone rebuilds it in about 32 min), X4C_R3_CKPT (stage 1's ckpt_R3.pt, sha256-pinned), X4C_R3_REPRO (optional, informational)."])
    extra = {"stage2": {
        "pick": pick, "gate_s2": gate, "val_recall_large": val,
        "r3": {"checkpoint": r3rec, "rescore": rescore},
        "arms": {n: {k: arm_recs[n].get(k) for k in ("outcome", "step", "used_s", "lost", "separated", "events", "w_motion", "peak_vram", "nonfinite_steps", "final", "g1", "motion_balance", "setting")} for n in ARMS},
        "per_count_bin": {n: s["per_bin"] for n, s in segs.items()},
        "breakdown": {n: s["table"] for n, s in segs.items()},
        "ms_per_frame": {n: s["ms_per_frame"] for n, s in segs.items()},
        "device_checks": dc,
        "feature_cache": {k: prep["feature_cache"].get(k) for k in ("path", "rows", "bytes", "shape", "key", "done_marker_sha256", "reused")},
        "disp_cache": {k: prep["feature_cache"]["disp_cache"].get(k) for k in ("path", "rows", "key", "reused")},
        "kernels": KERNELS,
        "worker_charge": prep.get("worker_charge"),
    }, "shards_manifest_sha256": os.environ.get("X4_SHARDS_MANIFEST_SHA256")}
    freeze = os.environ.get("X4_PIP_FREEZE")
    pkgs = [x.strip() for x in open(freeze, encoding="utf-8")] if freeze and os.path.exists(freeze) else []
    res = RES.write_results(out_dir, experiment=EXP_ID, title=TITLE, exp_dir=EXP, tests=CLAIMS, verdicts=verdicts, metrics=metrics, seeds=[SEED, stats.BOOT_SEED], invocations=inv, env=RES.env_block(device, guard.summary(), pkgs), exploratory=exploratory, checks=checks, deviations=DEVIATIONS, figures=[], reproduce=reproduce, notes=NOTES, extra=extra, sections=sections)
    log("score: R3 %.4f, a1 %.4f (gain %.4f [%.4f, %.4f]), a2 %.4f (gain %.4f [%.4f, %.4f]); pick %s; Gate S2 %s" % (m["r3_obj_recall_large"]["value"], m["a1_obj_recall_large"]["value"], a1g[0], a1g[1], a1g[2], m["a2_obj_recall_large"]["value"], a2g[0], a2g[1], a2g[2], pick, gate))
    log("verdicts: %s" % json.dumps({k: x["verdict"] for k, x in res["verdicts"].items()}))
    return res


def fmt(e):
    if e is None:
        return "-"
    s = "%.4f" % e["value"]
    if "ci" in e and e["ci"] is not None:
        s += " [%.4f, %.4f]" % (e["ci"]["low"], e["ci"]["high"])
    return s


def arm_lines(recs, cfg):
    out = ["Each arm trains under its own %.0f min cap; training stops %.0f min before it (stop_margin_s) for the final evaluation, so an arm that hits the cap trains about %.0f min of wall clock. \"used\" counts training from the arm's checkpoints; \"lost\" is wall clock an interruption threw away after the last checkpoint (ladder_run), not counted in \"used\" or against the cap." % (cfg["cap_s"] / 60, cfg["stop_margin_s"] / 60, (cfg["cap_s"] - cfg["stop_margin_s"]) / 60), "",
           "| arm | outcome | steps | used (s) | lost (s) | separated | first separated | motion weight | confirm obj_recall_large at the end (ladder) |", "|---|---|---|---|---|---|---|---|---|"]
    for n in ARMS:
        r = recs[n]
        sep = [ev for ev in r["events"] if ev[1] == "separated"]
        fin = r.get("final") or {}
        lost = r.get("lost") or []
        out.append("| %s | %s | %s | %.0f | %s | %s | %s | %s | %s |" % (n, r["outcome"], r.get("step"), r["used_s"], "%.0f (%d)" % (sum(x["s"] for x in lost), len(lost)) if lost else "0", r.get("separated"), sep[0][0] if sep else "-", "%.4g" % r["w_motion"] if r.get("w_motion") is not None else "-", "%.4f" % fin["confirm_recall_large"] if "confirm_recall_large" in fin else "-"))
    return out


def breakdown_lines(segs):
    bins = ["[0,20)", "[20,40)", "[40,60)", "[60,inf)"]
    heads = {"r3": "R3 (stage 1's checkpoint)", "a1": "a1 sampled init", "a2": "a2 annealed query noise"}
    out = ["Recall by count bin x size x motion (matched / ground truth), and per count bin the merge, split and hidden-FP rates with 95% bootstrap intervals, on the confirmation frames.", ""]
    for n, s in segs.items():
        out += ["%s:" % heads[n], "", "| count bin | size | motion | matched / sprites | recall |", "|---|---|---|---|---|"]
        for r in s["table"]:
            out.append("| %s | %s | %s | %d / %d | %s |" % (bins[r["count_bin"]], r["size"], r["motion"], r["matched"], r["sprites"], "%.3f" % (r["matched"] / r["sprites"]) if r["sprites"] else "-"))
        out += ["", "| count bin | frames | merge_rate | split_rate | hidden_fp_rate | active slots median |", "|---|---|---|---|---|---|"]
        for b in s["per_bin"]:
            out.append("| %s | %d | %s | %s | %s | %s |" % (bins[b["count_bin"]], b["frames"], fmt(b["merge_rate"]), fmt(b["split_rate"]), fmt(b["hidden_fp_rate"]), "-" if b["active_median"] is None else "%.1f" % b["active_median"]))
        out.append("")
    return out


DEVIATIONS = [
    "From X4c's plan: stage 2 runs although stage 1 ended Gate S1 under its 0.1 gate (R3 obj_recall_large 0.0484); the user overrode Gate S1 (decision X4C-S2 b, 2026-12-01; plan.md, \"Gate S1 override\").",
    "R3 is stage 1's final checkpoint, loaded (sha256-pinned) and rescored on the same 500 frames, not retrained (plan.md, \"R3 baseline\", supervisor decision S2-BASE).",
    "Shards are read through stage 1's shard_io (carried byte-identical, with its check), not lib/gthrun's reader: gthrun.shards needs the maturin-built harness module, which this run's environment doesn't install (code review 1, H1). The reads and the row order are stage 1's.",
    "The smoke takes minutes, not the plan's \"under a minute\" (Mac CPU about 4.5 min, TheaterPC about 7.5 min): it trains both arms, an uninterrupted a1 reference and the two-process resume (supervisor, 2026-12-02).",
    "Downloads: 10.1 MiB, not the plan's 0 MB: the maturin wheel, fetched by uv on TheaterPC for the PC smoke at the first code commit (efba806), before the unused pin was dropped (supervisor, 2026-12-02).",
    "Wall clock: the run's share is 270 of the plan's 490 min; the supervisor approved going past it up to 540 min (the 2x stop), about 400 min projected, after the clean code review (supervisor, 2026-12-02). The time spent is in the experimenter's report; this run's own is under Reproduce.",
    "On CI (CI=true) run.sh gives the smoke --ram-cap-gb 4 unless a cap is passed (the macos-15 runner leaves about 3.3 GB available); the full run's caps are unchanged.",
]
NOTES = [
    "The arms train with gthrun's deterministic kernels (results.json stage2.kernels); stage 1's R3 trained with cudnn.benchmark on. plan.md states this as a difference from R3's run, not a deviation.",
    "a1's sampled init draws its evaluation noise from a generator seeded per call (model.EVAL_NOISE_SEED), so the same clips get the same slots in every evaluation.",
    "Rounds (b) and (c) were not run, so zadaianchuk2023videosaur#C12 keeps X4c stage 1's inconclusive.",
]
KERNELS = None


# --- main -----------------------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device-checks", action="store_true", help="the device checks alone on synthetic frames with the full run's model and loader settings; writes runs/<id>/device_checks/device_checks.json")
    ap.add_argument("--resume", action="store_true", help="continue the run in runs/<id> (the launcher's resume command)")
    ap.add_argument("--ram-cap-gb", type=float, default=None)
    ap.add_argument("--vram-frac", type=float, default=None)
    ap.add_argument("--no-preflight", action="store_true")
    ap.add_argument("--smoke-exit-at", type=int, default=None, help="with --smoke: the process exits (code %d, no cleanup) when a1 reaches this step" % SMOKE_EXIT_CODE)
    return ap.parse_args(argv)


def exit_code(e, guard, c):
    """The exit code (and message) for a run-ending exception: the memory guard's trip or a CUDA
    OOM -> GUARD_EXIT; non-finite features -> NONFINITE_EXIT; anything else is not ours to map
    (None). Writes nothing: in an arm, ladder_run has already written the guard trip's
    checkpoint, and after an OOM the arm's last checkpoint stands (ladder_run's docstring);
    outside the arms there is nothing to checkpoint (prep reruns on a resume)."""
    if isinstance(e, (MG.MemoryCapExceeded, torch.OutOfMemoryError)):
        msg = str(e) if isinstance(e, MG.MemoryCapExceeded) else "memory guard: CUDA allocation over the VRAM cap %.2f GB in stage %s (%s); stopping the run (an arm resumes from its last checkpoint)" % (c["vram_cap_bytes"] / MG.GB, guard.stage_name, str(e).splitlines()[0])
        return MG.GUARD_EXIT, msg
    if isinstance(e, NonFiniteFeatures):
        return MG.NONFINITE_EXIT, "non-finite features: %s" % e
    return None, None


def main(argv=None):
    global KERNELS
    args = parse_args(argv)
    if args.device_checks and (args.smoke or args.resume):
        raise SystemExit("--device-checks runs alone; it takes neither --smoke nor --resume")
    if args.smoke_exit_at is not None and (not args.smoke or args.resume):
        raise SystemExit("--smoke-exit-at needs --smoke without --resume")
    KERNELS = RS.set_kernels(deterministic=True)
    runs = os.environ["X4_RUNS"]
    smoke = args.smoke or args.device_checks  # synthetic frames
    cfg = DEVCHECK if args.device_checks else SMOKE if smoke else FULL
    work = os.path.join(runs, "device_checks") if args.device_checks else os.path.join(runs, "smoke") if args.smoke else runs
    if smoke and not args.resume:
        shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    if not smoke and not args.resume and any(os.path.exists(os.path.join(work, p)) for p in ("prep.json", "arm_a1", "arm_a2", "invocations.jsonl")):
        raise SystemExit("%s holds an earlier run (prep.json or arm dirs): continue it with --resume, or start in a fresh clone" % work)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = device_choice(smoke and not args.device_checks)
    log("device %s, config %s%s; kernels %s" % (device, "device-checks" if args.device_checks else "smoke" if smoke else "full", ", resume" if args.resume else "", json.dumps(KERNELS)))
    inv = None
    if not args.device_checks:
        _, dirty, _, _ = provenance()
        inv = RES.Invocations(os.path.join(work, "invocations.jsonl"), EXP, fresh=not args.resume, exploratory=bool(smoke or dirty)).start()
    c = MG.caps(device, args.ram_cap_gb, args.vram_frac)
    log("memory caps: " + MG.describe(c))
    if device == "cuda":
        MG.apply_vram_cap(c)
    if smoke:
        import synth

        sources = synth.synth_sources()
    else:
        sources = real_sources()
    log("sources: %s" % ", ".join("%s (%s %s, %d samples)" % (s.name, s.game, s.kind, s.n) for s in sources))
    ok, pre = run_preflight(cfg, sources, c, device, smoke, (MG.WORKER_PRIOR, "prior"))
    if not ok and refuse_preflight(args):
        return MG.PREFLIGHT_EXIT
    guard = MG.MemoryGuard(c["ram_cap_bytes"], log, device).start()
    try:
        return run(args, cfg, smoke, work, device, c, guard, sources, pre, inv)
    except Exception as e:
        code, msg = exit_code(e, guard, c)
        if code is None:
            raise
        log(msg)
        log("memory: per-stage peaks %s" % json.dumps(guard.summary()["stages"]))
        sys.stderr.write(msg + "\n")
        return code
    finally:
        guard.stop()
        if inv is not None:
            inv.end()


def real_sources():
    """X4a's four masked shards from X4_SHARD_DIR (run.sh checks them against the manifest)."""
    sources = D.open_sources(os.environ["X4_SHARD_DIR"], os.path.join(SRC, "data", "roles_gunbird.json"))
    if len(sources) != 4 or any(s.mask_codes is None for s in sources):
        raise SystemExit("expected the 4 masked Psikyo shards in %s" % os.environ["X4_SHARD_DIR"])
    return sources


def measured_preflight(args, cfg, sources, c, device, smoke, ctx):
    """The preflight again with the loader workers' charge measured on this machine
    (gthrun.memguard.measure_worker_charge); (ok, summary, charge record). Without workers
    the prior's report stands."""
    setting = r3_setting(cfg)
    if not setting["workers"]:
        return True, None, {"source": "none (0 workers)"}
    w = MG.measure_worker_charge(lambda: ctx.make_loader(setting, 0), cfg["worker_charge_batches"], L.shutdown)
    log("loader workers: measured charge %.2f GB per worker (%d workers, %s)" % (w["per_worker_bytes"] / MG.GB, w["workers"], w["measure"]))
    ok, summary = run_preflight(cfg, sources, c, device, smoke, (w["per_worker_bytes"], "measured"))
    return ok, summary, {"source": "measured", "per_worker_bytes": w["per_worker_bytes"], "workers": w["workers"], "measure": w["measure"]}


def run(args, cfg, smoke, work, device, c, guard, sources, pre, inv):
    t0 = time.time()
    if args.device_checks:
        return run_device_checks(cfg, work, device, guard, sources)
    ctx, cache_info = setup_data(cfg, smoke, work, sources, device, guard)
    try:
        prep = RS.load_json(os.path.join(work, "prep.json"))
        if prep is None:
            ok, pre2, worker = measured_preflight(args, cfg, sources, c, device, smoke, ctx)
            if not ok and refuse_preflight(args):
                return MG.PREFLIGHT_EXIT
            prep = phase_prep(cfg, smoke, work, device, guard, pre2 or pre, ctx, cache_info, worker)
        else:
            log("prep: %s exists (written by this run's code: the invocations ledger checks it); the checks are not rerun" % os.path.join(work, "prep.json"))
        if "r3" not in prep or prep["r3"]["arms_present"]:
            raise SystemExit("prep.json: no R3 rescore before the arms")
        inv.beat()
        extra_checks = []
        if smoke:
            smoke_reference(ctx, cfg, work, guard, inv)
            ctx.exit_at = args.smoke_exit_at
        recs = {}
        for name in ARMS:
            recs[name] = phase_arm(ctx, cfg, work, guard, name, inv)
            ctx.exit_at = None
            if smoke and name == "a1":
                if args.smoke_exit_at is not None:
                    raise SystemExit("smoke: a1 finished without the process exit at step %d" % args.smoke_exit_at)
                rc = smoke_resume_check(ctx, cfg, work)
                extra_checks.append("- smoke resume: the first process died at a1 step %d (after the checkpoint at step %d); the resumed a1 equals an uninterrupted run at step %d, every tensor equal" % (SMOKE_EXIT_AT, (SMOKE_EXIT_AT // rules(cfg).eval_every) * rules(cfg).eval_every, rc["step"]))
            inv.beat()
        phase_score(cfg, smoke, work, device, guard, ctx, prep, recs, inv, extra_checks)
    finally:
        ctx.cache.close()
    log("%s: done in %.1f s (this invocation), %.1f s over all; peak private memory %.2f GB (%s)" % ("smoke" if smoke else "run", time.time() - t0, inv.total_s(), guard.overall_peak / MG.GB, MG.PRIVATE_MEASURE))
    return 0


def run_device_checks(cfg, work, device, guard, sources):
    t0 = time.time()
    ctx, cache_info = setup_data(cfg, True, work, sources, device, guard)
    try:
        if not os.environ.get("X4C_R3_CKPT"):
            log("X4C_R3_CKPT not set: the R3 checkpoint is reported missing")
        with guard.stage("device_checks"):
            dc = device_checks(ctx, cfg, work, False)
    finally:
        ctx.cache.close()
    rc = 0
    if os.environ.get("X4_SHARD_DIR"):
        try:
            with guard.stage("real_data_checks"):
                dc["real"] = real_data_checks(work, device, guard)
        except SystemExit as e:
            dc["real"] = {"ok": False, "error": str(e)}
            log("device checks: the real-data checks failed: %s" % e)
            rc = 1
    else:
        dc["real"] = {"ok": None, "status": "X4_SHARD_DIR not set (run.sh exports it when X4C_SHARDS is set)"}
        log("device checks: X4_SHARD_DIR not set; the real-data checks are skipped")
    sha, dirty, inputs, _ = provenance()
    dc.update(commit=sha, dirty=dirty, inputs=inputs, kernels=KERNELS, wall_s=time.time() - t0, env=RES.env_block(device, guard.summary(), []))
    RS.save_json(os.path.join(work, "device_checks.json"), dc)
    log("device checks on %s: %s" % (device, json.dumps({k: dc.get(k) for k in ("loader", "bf16", "resume", "r3", "r3_vs_repro", "real")}, default=float)))
    if dc["r3"]["status"] != "ok":
        log("device checks: the R3 checkpoint %s" % dc["r3"]["status"])
        return 1
    if rc:
        return rc
    log("device checks passed in %.0f s" % (time.time() - t0))
    return 0


def real_data_checks(work, device, guard):
    """--device-checks on the real data (run.sh exports X4_SHARD_DIR when X4C_SHARDS is set):
    the full run's data path, so a reader, cache or scorer mismatch shows before the full run
    (code review 1, H1). X4a's four shards opened through the run's reader (stage 1's
    shard_io), one frame, owner plane and sprite list read from each at its first confirmation
    sample; the full config's splits, row order and cache keys against stage 1's kept caches
    (X4C_CACHE: reused, never built here; the feature cache's done-marker sha256 is stage 1's);
    the pinned R3 rescored on the 500 confirmation frames within RESCORE_TOL of stage 1's
    recall (r3_rescore, as the full run's prep runs it). SystemExit on any failure."""
    from shard_io import SPRITE_DTYPE

    t0 = time.time()
    sources = real_sources()
    log("real data: %s" % ", ".join("%s (%s %s, %d samples)" % (s.name, s.game, s.kind, s.n) for s in sources))
    real = os.path.join(work, "real")
    os.makedirs(real, exist_ok=True)
    ctx, cache_info = setup_data(FULL, False, real, sources, device, guard, build=False)
    try:
        reads = []
        for src, ends in zip(sources, ctx.sp["confirm"]):
            i = int(ends[0])
            f, m, sp = src.frame(i), src.mask(i), src.sprites(i)
            r = {"source": src.name, "sample": i, "frame": [list(f.shape), str(f.dtype)], "mask": [list(m.shape), str(m.dtype)], "sprites": int(len(sp))}
            if f.dtype != np.uint8 or f.ndim != 3 or m.dtype != np.uint16 or m.shape != f.shape[:2] or sp.dtype != SPRITE_DTYPE:
                raise SystemExit("real data: unexpected arrays from %s: %s" % (src.name, json.dumps(r)))
            reads.append(r)
        out = {"shards": reads, "feature_cache": {k: cache_info.get(k) for k in ("path", "rows", "key", "reused", "done_marker_sha256")}, "disp_cache": {k: cache_info["disp_cache"].get(k) for k in ("path", "rows", "key", "reused")}}
        if cache_info.get("reused") != "stage1" or cache_info["disp_cache"].get("reused") != "stage1":
            raise SystemExit("real data: stage 1's kept caches weren't reused (%s)" % json.dumps(out))
        with guard.stage("r3_rescore"):
            out["r3"] = r3_rescore(ctx, FULL, False, real, device, guard)
    finally:
        ctx.cache.close()
    out.update(ok=True, wall_s=time.time() - t0)
    return out


if __name__ == "__main__":
    sys.exit(main())
