"""Entry point behind run.sh: X4c stage 1 (plan.md, Method, "Stage 1").

Phases (`--phase`, default `all`; on TheaterPC each phase is its own detached invocation, plan.md
"How it runs on TheaterPC"):
- `prep`: the checks (X4b's and check_x4c), the device checks on the run's device, scroll
  shifts, the splits, the oracle on the confirmation frames, the PCA fit and the feature and
  displacement caches (kept, with done-markers), B3 and the displacement-cache check; writes
  runs/<id>/prep.json.
- `train`: X4b's rung R3 under one 90 min cap with X4b's Stage P pick and Stage L rules, the
  G1 check logged only. Never resumed mid-rung: a ladder dir left by an interrupted attempt is
  renamed `ladder.attempt<k>` and the rung restarts from step 0, at most twice (MAX_RESTARTS);
  writes runs/<id>/train_done.json.
- `score`: R3, the per-frame K-Means baseline and X4b's two pinned checkpoints on the 500
  confirmation frames; the breakdown table, the paired gains, the remedy trigger, Gate S1, the
  verdicts, the overlays (runs/<id>/overlays/, never committed); results.json and results.md.

`--smoke`: the same three phases on synthetic frames and owner planes with a tiny random conv
net for DINOv2, on the CPU, with a simulated interruption of the first training attempt and a
stand-in for X4b's checkpoints; writes only runs/<id>/smoke/.

Memory guard, exit codes and the preflight are X4a's (memguard.py).
"""

import argparse
import datetime
import hashlib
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
import ladder  # noqa: E402
import ladder_run  # noqa: E402
import memguard as MG  # noqa: E402
import motion  # noqa: E402
import oracle  # noqa: E402
import recog  # noqa: E402
import score as SC  # noqa: E402
import shard_io  # noqa: E402
import stagep  # noqa: E402
import stats  # noqa: E402
import train as TR  # noqa: E402
from featcache import FeatureCache, FeatureCacheWriter, NonFiniteFeatures  # noqa: E402
from checks import check_bootstrap, check_ladder, check_memguard, check_metrics, check_model, check_motion, check_oracle, check_shard_io, check_stagep, check_x4c  # noqa: E402

CLAIMS = ["locatello2020slot#C10", "seitzer2023bridging#C1", "didolkar2025transfer#C16", "jia2023improving#C12", "zadaianchuk2023videosaur#C12"]
STAGE2_CLAIMS = CLAIMS[2:]
SEED = 0
ORACLE_MIN = 0.9
B3_STD_MIN = 1e-3
MAX_RESTARTS = 2  # plan.md, Stage 1 step 3
G1_LOG_ONLY = 2.0  # ladder.Rules.g1_min above any recall: the G1 check is logged and never confirms

# X4b's surviving checkpoints (plan.md, "What survives on TheaterPC"): informational scoring only.
X4B_CKPTS = {
    "R3": {"bytes": 5421580, "sha256": "46a9350ee1fd55a08d0ef6d736ed86c30c95836f600cafa457138fc480e163d0"},
    "R2": {"bytes": 5569420, "sha256": "fde362ce64f161db83a7879b1d9f5bb6546ebf82dc1ff2c137ded60c2e768be9"},
}

FULL = {
    "n_train": 3000,  # clip ends per recording (X4a's 12,000 training clips)
    "n_eval": 500,  # X4a's evaluation clips per recording
    "n_confirm": 125,  # of those, evenly spaced: the 500 confirmation frames
    "n_val": 16,  # validation clips per recording (loss and collapse metrics)
    "n_g1": 50,  # validation G1 frames per recording
    "n_probe": 250,  # PCA-fit frames per recording, evenly from the training clip ends
    "probe_patches": 64,
    "pca_dim": 64,
    "K": 32,  # R3
    "K_r2": 128,  # X4b's R2 checkpoint
    "dec_hidden": 64,
    "dec_chunk": 32,  # X4b's Stage P pick for R3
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
    "cap_s": 90 * 60.0,  # the rung's cap
    "stop_margin_s": 6 * 60.0,
    "ckpt_every_s": 15 * 60.0,
    "log_every": 50,
    "rules": {},  # ladder.Rules defaults: X4b's numbers
    "kmeans_k": SC.KMEANS_K,
    "overlays_per_source": 6,
    "device_check_frames": 4,
}
SMOKE = dict(FULL, n_train=40, n_eval=6, n_confirm=4, n_val=2, n_g1=3, n_probe=6, probe_patches=16, pca_dim=8, K=4, K_r2=8, dec_chunk=4, batch=2, group=2, workers=0, eval_batch=2, feat_batch=4, disp_batch=8, disp_check_batches=2, b3_rows=50, cap_s=14.0, stop_margin_s=2.0, ckpt_every_s=4.0, log_every=5, rules={"warmup": 4, "eval_every": 5, "w_s": 10, "w_p": 10, "half_life": 10, "g1_every": 10}, kmeans_k=4, overlays_per_source=2, device_check_frames=2)
SMOKE_INTERRUPT_STEP = 6  # the smoke's first training attempt is stopped here
SMOKE_EXIT_CODE = 75  # --smoke-exit-at: the process dies (os._exit) with this code, no cleanup
SLOW_STEP_ENV = "X4C_SMOKE_STEP_SLEEP_S"  # a check only: seconds to sleep before each smoke training step
# --device-checks: the smoke's synthetic frames on the run's device with the full run's model and
# loader settings (K 32, PCA-64, bf16, 3 workers), so X4b's real ckpt_R3 loads and the spawned
# loader workers, autocast and the checkpoint round trip run on the PC's GPU before the full run.
DEVCHECK = dict(SMOKE, pca_dim=FULL["pca_dim"], K=FULL["K"], dec_chunk=FULL["dec_chunk"], workers=FULL["workers"], probe_patches=64, n_probe=12, b3_rows=100, device_check_frames=4)


def r3_setting(cfg):
    """X4b's rung R3 (its cumulative R0-R3 overrides) on X4b's Stage P pick for R3."""
    return {"pos": "fourier", "init": "learned", "feat_in": True, "balance_motion": True, "K": cfg["K"], "precision": cfg["precision"], "recompute": True, "dec_chunk": cfg["dec_chunk"], "compile": False, "workers": cfg["workers"], "pin_memory": False, "sa_detach": False}


def r2_setting(cfg):
    return dict(r3_setting(cfg), K=cfg["K_r2"])


def rules(cfg):
    return ladder.Rules(**dict(cfg["rules"], g1_min=G1_LOG_ONLY))


def log(msg):
    print("[%s] %s" % (datetime.datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def git(*a):
    return subprocess.check_output(["git", "-C", EXP] + list(a), text=True).strip()


# The shard read retry logs (shard_io.RETRY_LOG_ENV) of this invocation: "before_ladder" (keyed by
# its start time) and "ladder" (in the ladder's dir), set by main and run_training.
RETRY_LOGS = {}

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
            if not dirty:
                raise
            inputs[p] = "0" * 40
    return sha, bool(dirty), inputs, dirty


def dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, default=float)
        f.write("\n")
    os.replace(tmp, path)


def run_checks(smoke):
    lines = []
    checks = [
        ("check_metrics", check_metrics, "Hypothesis: matching invariant to segment ids, recall 1 on identity and 0 on empty, constructed merge/split, centroid rule, bins"),
        ("check_motion", check_motion, "Hypothesis: phase correlation recovers integer shifts exactly; block matching gives a pasted sprite's motion and 0 on the background; M0 separates two movers"),
        ("check_model", check_model, "chunked checkpointed decoder = naive (float64, both position codes); recompute on/off and dec-chunk 4/16/K equal in float64; every Stage P flag combination runs forward and backward; CPU bf16 loss within 5e-2 of fp32; the sampled init's statistics; the micro-batched (1, 2, 4 parts), two-pass, recomputed motion balance equals the single full-batch retain_graph pass (float64, each init and input kind, RNG left as one pass leaves it); gradcheck of the motion reconstruction"),
        ("check_bootstrap", check_bootstrap, "same seed same interval; resampling within strata; fixed-effect slope"),
        ("check_ladder", check_ladder, "the controller on the known-answer traces (never stuck; separated at 1,500 and 6,500), a flat collapsed trace (stuck at 2,500), a separated flat trace (halve, then converged-fail); shares, the continuation pick, a mid-rung resume (the checkpoint loaded onto the CPU), the device freed before every rung and continuation and after every evaluation, the RNG state restored from accelerator tensors; the schedule (no warm-up jump, never below half the peak); the collapse metrics on constructed alphas"),
        ("check_shard_io", check_shard_io, "the single-call zstd chunk decode returns the original bytes with or without a content size in the header, and refuses a missing or wrong expected size; a read whose CRC check fails once is retried on a reopened zip and logged, a member corrupt on disk raises after one logged retry"),
        ("check_stagep", check_stagep, "the numeric check, the fit rule, the pick and the 8-worker gate on constructed tables; error, timeout (our watchdog, torch's timeout unused), oom (incl. cuBLAS ALLOC_FAILED) and memory-guard-trip rows (real spawned workers, the guard killing them and the wait ending within the production grace time, on Windows too) each end only their setting, with their peak private memory; Stage P's extras fail the same way; a loader row is pre-skipped only above the guard's hard ceiling; on a fixture, a failing setting is recorded and the stage goes on, a P1 failure stops the stage, and rows.jsonl makes a rerun re-measure only failed rows and an interrupted run resume; every rung row runs the rung's real start (the motion balance) and one of each evaluation, and a rung that runs out of VRAM there, or whose peak allocated VRAM isn't 1 GiB under the run's cap, fails the stage after stage_p.json is written"),
        ("check_oracle", check_oracle, "the one-label prediction scores recall 0.000 and merge_rate 1.0, the majority oracle 1.0 on cell-aligned sprites, on a fixture"),
    ]
    checks.append(("check_x4c", check_x4c, "K-Means recall 1 on a constructed map; the paired bootstrap deterministic and recovering a constructed difference; the remedy trigger, Gate S1/S2 and the verdict rules on every branch and tie; overlay export (file count, size, colour table); the checkpoint loader (sha, missing, mismatched, keys); batches carry no owner plane; the restart path (step 0, cache kept, attempts stop past 2); the cap ends the rung and the model is still scored"))
    if not os.environ.get("X4_GUARD_CHILD"):
        checks.append(("check_memguard", check_memguard, "a smoke run with a 0.05 GB RAM cap is refused by the preflight (exit 4) and, with the preflight skipped, stopped by the runtime guard (exit 3); a simulated trip in the ladder raises at the next step and writes the checkpoint; 3 sampling failures stop the run; the private-memory measure ignores a touched 256 MB file map and counts a 256 MB array; recover clears a trip only once back under the cap; a trip with no clean stop hard-exits (exit 3); the feature cache round-trips and refuses non-finite rows; the PCA refuses non-finite input"))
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
        raise SystemExit("CUDA is not available; the full run needs TheaterPC's GPU. On the Mac run only --smoke (CPU, no MPS).")
    return "cuda"


# --- data ---------------------------------------------------------------------------------------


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
    """The source file's hash: a cache built by this code is stale once the code changes (the
    displacement cache and motion.py; review nit)."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def order_hash(order, extra):
    h = hashlib.sha256(json.dumps(extra, sort_keys=True).encode())
    h.update(np.asarray(order, np.int64).tobytes())
    return h.hexdigest()


def fit_pca(sources, train_ends, model, device, cfg, guard):
    """X4a's probe recipe, fit only: n_probe frames per recording evenly from the training clip
    ends, probe_patches random stride-5 patches per frame."""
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


def feature_cache(cache_dir, sources, order, model_fn, device, cfg, guard, key):
    """The stride-5 PCA features of every row in `order` ((source, sample) pairs), fp16, written
    block by block; reused when its done-marker matches `key`. Returns (FeatureCache, info)."""
    gh, gw = recog.grid_for(5)
    path = os.path.join(cache_dir, "feats_s5_pca%d.npy" % cfg["pca_dim"])
    done = path + ".done.json"
    if os.path.exists(done) and os.path.exists(path):
        d = json.load(open(done, encoding="utf-8"))
        if d.get("key") == key:
            log("feature cache: reusing %s (%d rows, built %s)" % (path, d["rows"], d["built"]))
            return FeatureCache(path), dict(d, reused=True)
        log("feature cache: done-marker is for other rows or settings; rebuilding")
    if os.path.exists(done):
        os.remove(done)
    model, pca, pca_info = model_fn()
    w = FeatureCacheWriter(path, (len(order), gh, gw, cfg["pca_dim"]), np.float16)
    t0 = time.time()
    last = t0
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
    dump(done, info)
    log("feature cache: %d rows, %.2f GB in %.0f s" % (len(order), info["bytes"] / MG.GB, info["build_s"]))
    return FeatureCache(path), dict(info, reused=False)


def disp_cache(cache_dir, sources, order, shifts, device, cfg, guard, key):
    """The block-match displacement targets of every row's frame pair (the row's frame and its
    source's previous sample, compensated by that pair's shift), int8 [rows, 2, H/4, W/4]; row
    0 of a source (no previous frame) holds zeros and is never a pair inside a clip. Computed
    with motion.motion_inputs and motion.displacements, the functions train.prepare uses on the
    fly, so the cached values are the same numbers (check_disp_cache verifies it on real
    batches before training). Reused when its done-marker matches `key`."""
    h, w = sources[0].frame(0).shape[:2]
    path = os.path.join(cache_dir, "disp_s4.npy")
    done = path + ".done.json"
    if os.path.exists(done) and os.path.exists(path):
        d = json.load(open(done, encoding="utf-8"))
        if d.get("key") == key:
            log("displacement cache: reusing %s (%d rows, built %s)" % (path, d["rows"], d["built"]))
            return path, dict(d, reused=True)
        log("displacement cache: done-marker is for other rows or settings; rebuilding")
    if os.path.exists(done):
        os.remove(done)
    shape = (len(order), 2, h // motion.CELL, w // motion.CELL)
    wr = FeatureCacheWriter(path, shape, np.int8)
    t0 = time.time()
    last = t0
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
                d = motion.displacements(x, comp)[:, 0]
            d = d.cpu().numpy()
            d[[k for k, s in enumerate(ss) if s == 0]] = 0
            if np.abs(d).max(initial=0) > 127:
                raise ValueError("displacement cache: a displacement outside int8")
            wr.append(d.astype(np.int8))
            i = j
            if time.time() - last > 60:
                log("displacement cache: %d/%d rows, %.0f s" % (wr.n, len(order), time.time() - t0))
                last = time.time()
    finally:
        wr.f.close()
    wr.close()
    info = {"key": key, "rows": len(order), "shape": list(shape), "bytes": os.path.getsize(path), "build_s": time.time() - t0, "built": datetime.datetime.now().isoformat(timespec="seconds")}
    dump(done, info)
    log("displacement cache: %d rows, %.2f GB in %.0f s" % (len(order), info["bytes"] / MG.GB, info["build_s"]))
    return path, dict(info, reused=False)


def check_disp_cache(ctx, n_batches):
    """The loader's cached displacements equal train.prepare's on-the-fly block matching,
    exactly, on n_batches real training batches (and its features equal the cache's rows).
    Raises SystemExit otherwise: the cache would change the training targets."""
    _, it = ctx.loader(0, False, feat_in=True)
    for b in range(n_batches):
        frames, sh, rows, feats, disp = next(it)
        _, diff, ref = motion.motion_targets(frames.to(ctx.device), sh)
        got = disp.to(ctx.device).float()
        if not torch.equal(got, ref):
            raise SystemExit("displacement cache: batch %d differs from on-the-fly block matching in %d of %d values; delete %s and rerun" % (b, int((got != ref).sum()), ref.numel(), ctx.disp_path))
        if not np.array_equal(feats.numpy(), ctx.cache.rows(rows.numpy().reshape(-1)).reshape(feats.shape)):
            raise SystemExit("loader features of batch %d differ from the feature cache's rows" % b)
    log("displacement cache: equal to on-the-fly block matching on %d training batches (%d values each)" % (n_batches, ref.numel()))
    return {"batches": n_batches, "values_per_batch": int(ref.numel()), "equal": True}


def b3(cache, n_rows):
    """B3: no dead PCA channel. Per-channel std over n_rows evenly spaced rows > 1e-3."""
    ids = D.even(np.arange(len(cache)), n_rows)
    x = np.concatenate([cache.rows(ids[i : i + 100]).astype(np.float32) for i in range(0, len(ids), 100)])
    std = x.reshape(-1, x.shape[-1]).std(0)
    return {"rows": int(len(ids)), "std_min": float(std.min()), "std_max": float(std.max()), "dead_channels": int((std <= B3_STD_MIN).sum()), "pass": bool((std > B3_STD_MIN).all())}


# --- training contexts ---------------------------------------------------------------------------


class Ctx:
    """What Stage P and the ladder need: trainers, loaders, the fixed evaluation sets."""

    def __init__(self, cfg, sources, shifts, sp, rowmaps, cache, disp_path, device, guard, smoke):
        self.disp_path = disp_path
        self.cfg = cfg
        self.sources = sources
        self.shifts = shifts
        self.sp = sp
        self.rowmaps = rowmaps
        self.cache = cache
        self.device = device
        self.guard = guard
        self.smoke = smoke
        self.log = log
        self.total_vram = stagep.card_total(device)
        self.gts = {"val": E.GroundTruth(sources, sp["g1"], shifts, D.T), "confirm": E.GroundTruth(sources, sp["confirm"], shifts, D.T)}

    def model_cfg(self, setting):
        c = self.cfg
        base = {"seed": SEED, "grid": (56, 80), "feat_dim": c["pca_dim"], "dec_hidden": c["dec_hidden"], "lr": c["lr"], "warmup": ladder.Rules(**c["rules"]).warmup, "w_pix": 0.1, "w_motion": 1.0, "K": c["K"], "pos": "table", "init": "learned", "feat_in": False}
        return dict(base, **setting)

    def make_trainer(self, setting):
        return TR.Trainer(self.model_cfg(setting), self.device, self.cache)

    def loader(self, workers, pin, start=0, feat_in=False):
        """The training batches: the workers read the clips, their feature rows (all T frames
        with feat_in, else the last) and their cached displacements (data.ClipStream)."""
        c = self.cfg
        ds = D.ClipStream(self.sources, self.sp["train"], self.shifts, self.rowmaps, c["batch"], c["group"], SEED, start, feat_path=self.cache.path, feat_frames="all" if feat_in else "last", disp_path=self.disp_path)
        return D.make_loader(ds, workers, bool(pin) and self.device == "cuda")

    def make_loader(self, setting, start=0):
        return self.loader(setting["workers"], setting["pin_memory"], start, feat_in=bool(setting.get("feat_in")))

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


def metric(v, unit, n):
    return {"value": float(v), "unit": unit, "n": int(n)}


def tolerances():
    return [l[len("- tolerance ") :].strip() for l in open(os.path.join(EXP, "plan.md"), encoding="utf-8") if l.startswith("- tolerance ")]


def preflight_items(cfg, sources, device, smoke):
    h, w = sources[0].frame(0).shape[:2]
    gh, gw = recog.grid_for(5, h, w)
    n_params = sum(p.numel() for p in TR.build_model(dict(cfg, grid=(56, 80), feat_dim=cfg["pca_dim"], feat_in=True)).parameters())
    chunk = max(int(getattr(s, "chunk", 1)) for s in sources)
    return MG.preflight(cfg, n_sources=len(sources), frame_hw=(h, w), chunk=chunk, cache_limits=(shard_io.FRAME_CACHE_CHUNKS, shard_io.MASK_CACHE_CHUNKS), recognizer="tiny" if smoke else "dinov2", recog_tokens=gh * gw, recog_dim=recog.DIM, n_params=n_params, device=device, n_eval=(cfg["n_g1"] + cfg["n_confirm"]) * len(sources), n_probe_total=cfg["n_probe"] * len(sources), feat_row_bytes=gh * gw * cfg["pca_dim"] * 2, disp_row_bytes=2 * (h // motion.CELL) * (w // motion.CELL))


def run_preflight(cfg, sources, c, device, smoke):
    ok, lines, summary = MG.preflight_report(c, *preflight_items(cfg, sources, device, smoke))
    for l in lines:
        log(l)
    return ok, summary



# --- X4c's context, restarts, device checks ------------------------------------------------------


class SimulatedInterrupt(RuntimeError):
    """The smoke's stand-in for a reboot or a killed process during training."""


class Ctx3(Ctx):
    """main.Ctx with X4c's model config (R3's numbers) and the smoke's simulated interruption:
    with `interrupt_at` set, a trainer's step raises SimulatedInterrupt once it reaches it."""

    interrupt_at = None
    interrupt_exit = False  # True: the process dies at `interrupt_at` (os._exit), as on a reboot

    step_sleep_s = 0.0  # the smoke under SLOW_STEP_ENV: a sleep before every training step (a slow runner)

    def make_trainer(self, setting):
        tr = TR.Trainer(self.model_cfg(setting), self.device, self.cache)
        if self.step_sleep_s:
            slow_step, pause = tr.train_step, self.step_sleep_s

            def slow_train_step(batch, **kw):
                time.sleep(pause)
                return slow_step(batch, **kw)

            tr.train_step = slow_train_step
        if self.interrupt_at is not None:
            step, at, die = tr.train_step, self.interrupt_at, self.interrupt_exit

            def train_step(batch, **kw):
                if tr.step >= at:
                    if die:
                        log("smoke: the process exits at step %d (code %d, no cleanup)" % (tr.step, SMOKE_EXIT_CODE))
                        sys.stdout.flush()
                        sys.stderr.flush()
                        os._exit(SMOKE_EXIT_CODE)
                    raise SimulatedInterrupt("simulated interruption at step %d" % tr.step)
                return step(batch, **kw)

            tr.train_step = train_step
        return tr


class TooManyRestarts(SystemExit):
    pass


def ladder_finished(lad_dir, rung="R3"):
    """True when a ladder dir holds a finished rung (its state done, an outcome and the
    checkpoint): a crash after the rung ended, which needs no retraining."""
    p = os.path.join(lad_dir, ladder_run.STATE)
    if not os.path.exists(p) or not os.path.exists(os.path.join(lad_dir, "ckpt_%s.pt" % rung)):
        return False
    st = json.load(open(p, encoding="utf-8"))
    return bool(st.get("done")) and bool(st.get("records", {}).get(rung, {}).get("outcome"))


def interrupted_used_s(lad_dir, started):
    """Wall time an interrupted attempt spent: from its start to the newest file it wrote (or
    the ladder state's used seconds when the start isn't known)."""
    newest = max([os.path.getmtime(os.path.join(r, f)) for r, _, fs in os.walk(lad_dir) for f in fs] or [os.path.getmtime(lad_dir)])
    if started:
        return max(0.0, newest - started)
    p = os.path.join(lad_dir, ladder_run.STATE)
    return float(json.load(open(p, encoding="utf-8"))["used_s"]) if os.path.exists(p) else 0.0


def begin_attempt(work, max_restarts=MAX_RESTARTS, now=time.time):
    """Starts a training attempt (plan.md, Stage 1 step 3: no mid-rung resume). A ladder dir
    left by an interrupted attempt is renamed `ladder.attempt<k>` (kept, its time recorded), so
    the rung restarts from step 0; the feature cache is untouched (its done-marker). Refuses
    (TooManyRestarts) once more than `max_restarts` attempts were interrupted. A finished
    ladder dir is kept as it is. Returns (attempts, reuse_finished)."""
    path = os.path.join(work, "attempts.json")
    att = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
    lad = os.path.join(work, "ladder")
    if os.path.exists(lad) and ladder_finished(lad):
        # The process died after the rung ended but before train_done.json: the attempt that
        # trained it keeps its time (the ladder state's used seconds) and outcome.
        st = json.load(open(os.path.join(lad, ladder_run.STATE), encoding="utf-8"))
        r = st["records"]["R3"]
        if not att:
            att.append({"attempt": 1, "started": None})
        last = att[-1]
        if last.get("ended") is None:
            last["ended"] = os.path.getmtime(os.path.join(lad, ladder_run.STATE))
        if last.get("used_s") is None:
            last["used_s"] = float(r.get("used_s") or st.get("used_s") or 0.0)
        last.setdefault("outcome", r["outcome"])
        last.setdefault("step", r.get("step"))
        last["reused_finished"] = True
        dump(path, att)
        return att, True
    if att and "ended" not in att[-1]:
        last = att[-1]
        last["interrupted"] = os.path.exists(lad)
        last["used_s"] = interrupted_used_s(lad, last.get("started")) if os.path.exists(lad) else max(0.0, now() - last["started"]) if last.get("started") else 0.0
        last["ended"] = None
    elif os.path.exists(lad):
        att.append({"attempt": len(att) + 1, "started": None, "interrupted": True, "used_s": interrupted_used_s(lad, None), "ended": None})
    if os.path.exists(lad):
        aside = lad + ".attempt%d" % att[-1]["attempt"]
        if os.path.exists(aside):
            raise SystemExit("restart: %s exists already" % aside)
        os.rename(lad, aside)
        att[-1]["dir"] = os.path.basename(aside)
    restarts = sum(1 for a in att if a.get("interrupted"))
    if restarts > max_restarts:
        dump(path, att)
        raise TooManyRestarts("restart: %d interrupted attempts, more than the plan's %d restarts; stopping (report blocked)" % (restarts, max_restarts))
    att.append({"attempt": len(att) + 1, "started": now()})
    dump(path, att)
    return att, False


def end_attempt(work, att, rec):
    att[-1].update(ended=time.time(), used_s=time.time() - att[-1]["started"], outcome=rec["outcome"], step=rec.get("step"))
    dump(os.path.join(work, "attempts.json"), att)


def x4b_ckpt_paths(standin, work):
    """{name: (path, expected sha256)} of X4b's checkpoints: on the PC from X4C_X4B_LADDER
    with the pinned hashes; in the smoke, stand-ins prep writes (their hashes read back)."""
    if standin:
        d = os.path.join(work, "x4b_standin")
        out = {}
        for n in X4B_CKPTS:
            p = os.path.join(d, "ckpt_%s.pt" % n)
            out[n] = (p, SC.sha256_file(p) if os.path.exists(p) else None)
        return out
    d = os.environ.get("X4C_X4B_LADDER", "")
    return {n: (os.path.join(d, "ckpt_%s.pt" % n) if d else "", v["sha256"]) for n, v in X4B_CKPTS.items()}


def write_standins(ctx, cfg, work):
    """The smoke's stand-ins for X4b's checkpoints, in X4b's format (ladder_run.save_ckpt)."""
    d = os.path.join(work, "x4b_standin")
    os.makedirs(d, exist_ok=True)
    for n, s in (("R3", r3_setting(cfg)), ("R2", r2_setting(cfg))):
        tr = TR.Trainer(ctx.model_cfg(s), ctx.device, ctx.cache)
        ladder_run.save_ckpt(os.path.join(d, "ckpt_%s.pt" % n), tr, ladder.Controller(rules(cfg)), {"rung_used_s": 0.0, "setting_over": {}})


def subset_gt(ctx, n_frames):
    """A GroundTruth over n_frames confirmation frames (evenly over the recordings) and its
    batches."""
    per = max(1, n_frames // len(ctx.sources))
    ends = [D.even(e, per) for e in ctx.sp["confirm"]]
    _, gen = D.fixed_batches(ctx.sources, ends, ctx.shifts, ctx.rowmaps, ctx.cfg["eval_batch"])
    return E.GroundTruth(ctx.sources, ends, ctx.shifts, D.T), gen


def device_checks(ctx, cfg, work, setting):
    """The device-dependent paths on the run's device (plan.md, Correctness checks, "On the PC's
    GPU"): data loading into the device with the run's workers, bf16 autocast against fp32 on a
    batch, checkpoint save / load (map_location) / resume with the RNG, and X4b's R3 checkpoint
    loaded on the device and scored on a few confirmation frames. Raises SystemExit on a
    failure; returns the record."""
    from model import losses

    dev = ctx.device
    out = {"device": dev}
    mcfg = ctx.model_cfg(setting)
    loader, it = ctx.make_loader(setting)
    try:
        batches = [next(it) for _ in range(3)]
    finally:
        stagep.shutdown(loader)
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
    for b in batches[:2]:
        tr.train_step(b)
    ck = os.path.join(work, "device_check_ckpt.pt")
    ladder_run.save_ckpt(ck, tr, ladder.Controller(rules(cfg)), {"rung_used_s": 1.0, "setting_over": {}})
    saved = torch.load(ck, weights_only=False, map_location="cpu")
    tr2 = ctx.make_trainer(setting)
    tr2.load_state_dict(saved["trainer"])
    same = all(torch.equal(a, b) for a, b in zip(tr.model.state_dict().values(), tr2.model.state_dict().values()))
    opt_same = all(torch.equal(sa[k], sb[k]) for sa, sb in zip(tr.opt.state_dict()["state"].values(), tr2.opt.state_dict()["state"].values()) for k in sa if torch.is_tensor(sa[k]))
    rng_same = torch.equal(torch.get_rng_state(), saved["trainer"]["rng"]["torch"].cpu())
    if dev == "cuda":
        rng_same = rng_same and all(torch.equal(a, b.cpu()) for a, b in zip(torch.cuda.get_rng_state_all(), saved["trainer"]["rng"]["cuda"]))
    TR.set_rng_state(saved["trainer"]["rng"])
    ra = tr.train_step(batches[2])
    TR.set_rng_state(saved["trainer"]["rng"])
    rb = tr2.train_step(batches[2])
    step_rel = abs(ra["loss"] - rb["loss"]) / abs(ra["loss"])
    os.remove(ck)
    out["checkpoint"] = {"params_equal": same, "opt_equal": opt_same, "rng_restored": rng_same, "step": tr2.step - 1, "resumed_step_loss_rel": step_rel}
    if not (same and opt_same and rng_same and step_rel < 1e-2 and tr2.step == tr.step):
        raise SystemExit("device check: checkpoint round trip failed (%s)" % json.dumps(out["checkpoint"]))
    del tr, tr2, saved
    stagep.free_device(dev)
    path, sha = x4b_ckpt_paths(ctx.smoke and ctx.device == "cpu", work)["R3"]
    model, rec = SC.load_ckpt_model(path, sha, mcfg, dev)
    out["x4b_r3"] = rec
    if model is not None:
        gt, gen = subset_gt(ctx, cfg["device_check_frames"])
        g, a, ms = SC.model_grids(model, gen(), ctx.cache, mcfg, dev, ctx.guard)
        rows, frames, _ = SC.score_grids(gt, g, a)
        m, _ = E.summarise(rows, frames, "")
        rec.update(frames=len(gt.items), obj_recall_all=float(m["obj_recall_all"]["value"]), ms_per_frame=ms)
        del model
    stagep.free_device(dev)
    return out


# --- phases ---------------------------------------------------------------------------------------


def phase_file(work, name):
    return os.path.join(work, "%s.json" % name)


def same_code(rec):
    """True when a phase record was written by this code: the same inputs from a clean tree.
    From a dirty tree any record is accepted (the results are exploratory anyway); the smoke
    follows the same rule, so a clean-tree smoke exercises the comparison."""
    _, dirty, inputs, _ = provenance()
    return bool(dirty) or (rec.get("inputs") == inputs and not rec.get("dirty"))


def require(work, name, smoke):
    """A previous phase's record, written by this code (same_code)."""
    p = phase_file(work, name)
    if not os.path.exists(p):
        raise SystemExit("%s missing: run --phase %s first" % (p, {"prep": "prep", "train_done": "train"}[name]))
    rec = json.load(open(p, encoding="utf-8"))
    if not same_code(rec):
        raise SystemExit("%s was written by other code (inputs %s, dirty %s; now %s); rerun from --phase prep" % (p, rec.get("inputs"), rec.get("dirty"), provenance()[2]))
    return rec


def setup_data(cfg, smoke, work, sources, device, guard, building):
    """Shifts, splits, both caches (built only when `building`, the prep phase; reused by
    their done-markers afterwards) and the context."""
    cache_dir = os.path.join(work, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    with guard.stage("shifts"):
        t = time.time()
        shifts = [D.source_shifts(s, os.path.join(cache_dir, "shifts_%s.npy" % s.name)) for s in sources]
        log("scroll shifts: %.0f s" % (time.time() - t))
    sp = splits(sources, cfg)
    log("splits: train %s (minutes 0-%.1f), validation window %s%s: %s clips, %s G1 frames; evaluation %s, confirmation %s" % ([len(x) for x in sp["train"]], sp["train_end_min"], sp["val_window"], " (fallback, cut from training)" if sp["val_fallback"] else "", [len(x) for x in sp["val"]], [len(x) for x in sp["g1"]], [len(x) for x in sp["eval"]], [len(x) for x in sp["confirm"]]))
    rowmaps, order = D.row_index(sources, [sp["train"], sp["val"], sp["g1"], sp["confirm"]])
    key = order_hash(order, {"pca_dim": cfg["pca_dim"], "n_probe": cfg["n_probe"], "probe_patches": cfg["probe_patches"], "smoke": smoke, "sources": [s.name for s in sources]})

    def recognizer():
        if not building:
            raise SystemExit("feature cache: no done-marker for these rows; run --phase prep first")
        if smoke:
            model, name = recog.TinyRecognizer(SEED).eval(), "tiny-random (smoke)"
        else:
            model, name = recog.load_dinov2(os.environ["DINOV2_CODE"])
        log("recognizer: %s" % name)
        with guard.stage("pca_fit"):
            t = time.time()
            pca, n = fit_pca(sources, sp["train"], model, device, cfg, guard)
            log("PCA-%d fit on %d patches: explained variance %.4f (%.0f s)" % (cfg["pca_dim"], n, pca.explained, time.time() - t))
        np.savez(os.path.join(cache_dir, "pca.npz"), mean=pca.mean, components=pca.components, explained=pca.explained)
        return model, pca, {"recognizer": name, "pca_explained_var": pca.explained, "pca_fit_patches": int(n)}

    with guard.stage("feature_cache"):
        cache, cache_info = feature_cache(cache_dir, sources, order, recognizer, device, cfg, guard, key)
    with guard.stage("disp_cache"):
        dkey = order_hash(order, {"shifts": hashlib.sha256(b"".join(np.ascontiguousarray(x).tobytes() for x in shifts)).hexdigest(), "motion": [motion.SEARCH, motion.CELL, motion.WIN, motion.STILL_SAD, motion.DISP_PENALTY], "motion_py": file_sha256(motion.__file__), "smoke": smoke, "sources": [s.name for s in sources]})
        if not building and not os.path.exists(os.path.join(cache_dir, "disp_s4.npy.done.json")):
            raise SystemExit("displacement cache: no done-marker; run --phase prep first")
        disp_path, disp_info = disp_cache(cache_dir, sources, order, shifts, device, cfg, guard, dkey)
    if device == "cuda":
        torch.cuda.empty_cache()
    ctx = Ctx3(cfg, sources, shifts, sp, rowmaps, cache, disp_path, device, guard, smoke)
    if os.environ.get(SLOW_STEP_ENV):
        if not smoke:
            raise SystemExit("%s is for checking the smoke only" % SLOW_STEP_ENV)
        ctx.step_sleep_s = float(os.environ[SLOW_STEP_ENV])
        log("smoke: %s=%s: every training step sleeps %.1f s first" % (SLOW_STEP_ENV, os.environ[SLOW_STEP_ENV], ctx.step_sleep_s))
    cache_info = dict(cache_info, path=cache.path, done_marker_sha256=SC.sha256_file(cache.path + ".done.json"), disp_cache=disp_info)
    return ctx, cache_info


def phase_prep(args, cfg, smoke, work, device, c, guard, sources, pre, check_lines, ctx, cache_info):
    t0 = time.time()
    sp = ctx.sp
    with guard.stage("eval"):
        t = time.time()
        gt = ctx.gts["confirm"]
        orc = oracle.oracle_scores(gt)
        one = oracle.one_label_scores(gt)
        oracle_rec = {k: {"value": float(v["value"]), "n": int(v["n"])} for k, v in list(orc.items()) + list(one.items()) if k.endswith(("obj_recall_large", "obj_recall_all", "merge_rate"))}
        log("oracle on the %d confirmation frames: obj_recall_large %.4f, obj_recall_all %.4f; one-label recall_all %.4f merge_rate %.4f (%.0f s)" % (len(gt.items), orc["oracle_obj_recall_large"]["value"], orc["oracle_obj_recall_all"]["value"], one["onelabel_obj_recall_all"]["value"], one["onelabel_merge_rate"]["value"], time.time() - t))
        if smoke and (one["onelabel_obj_recall_all"]["value"] != 0.0 or one["onelabel_merge_rate"]["value"] != 1.0):
            raise SystemExit("oracle check: the one-label prediction must score recall 0 and merge_rate 1 on the smoke fixture")
        if not smoke and orc["oracle_obj_recall_large"]["value"] < ORACLE_MIN:
            raise SystemExit("oracle check: the stride-4 majority oracle reaches obj_recall_large %.4f < %.1f on the confirmation frames" % (orc["oracle_obj_recall_large"]["value"], ORACLE_MIN))
    b3r = b3(ctx.cache, cfg["b3_rows"])
    b3r["pca_explained_var"] = cache_info.get("pca_explained_var")
    log("B3: per-channel std over %d rows %.4g..%.4g, %d dead channels -> %s" % (b3r["rows"], b3r["std_min"], b3r["std_max"], b3r["dead_channels"], "pass" if b3r["pass"] else "FAIL"))
    if not b3r["pass"]:
        raise SystemExit("B3: dead PCA channels in the feature cache")
    with guard.stage("disp_check"):
        disp_check = check_disp_cache(ctx, cfg["disp_check_batches"])
    if smoke:
        write_standins(ctx, cfg, work)
    with guard.stage("device_checks"):
        t = time.time()
        dc = device_checks(ctx, cfg, work, r3_setting(cfg))
        log("device checks on %s: %s (%.0f s)" % (device, json.dumps(dc, default=float), time.time() - t))
    sha, dirty, inputs, _ = provenance()
    rec = {"commit": sha, "dirty": dirty, "inputs": inputs, "checks": check_lines, "device_checks": dc, "oracle": oracle_rec, "feature_cache": cache_info, "disp_check": disp_check, "b3": b3r, "splits": {k: sp[k] for k in ("val_window", "val_fallback", "train_end_min")} | {"counts": {k: [len(x) for x in sp[k]] for k in ("train", "eval", "confirm", "val", "g1")}}, "preflight": pre, "memory": guard.summary(), "wall_s": time.time() - t0 + args.setup_s}
    dump(phase_file(work, "prep"), rec)
    log("prep: wrote %s" % phase_file(work, "prep"))
    return rec


def phase_train(args, cfg, smoke, work, device, c, guard, ctx):
    require(work, "prep", smoke)
    done = phase_file(work, "train_done")
    if os.path.exists(done):
        d = json.load(open(done, encoding="utf-8"))
        if same_code(d):
            log("train: %s exists (R3 %s at step %s); not retraining" % (done, d["record"]["outcome"], d["record"].get("step")))
            return d
        raise SystemExit("train: %s is from other code; move it and the ladder dir aside to retrain" % done)
    att, finished = begin_attempt(work)
    log("train: attempt %d%s" % (att[-1]["attempt"] if not finished else len(att), " (the finished ladder dir is reused)" if finished else ""))
    lad_dir = os.path.join(work, "ladder")
    # The smoke's interrupted attempt runs with no time cap, so the interruption (after the first
    # checkpoint) always comes before a cap stop, however slow the machine; the restart keeps the cap.
    cap_s = float("inf") if ctx.interrupt_at is not None else cfg["cap_s"]
    if ctx.interrupt_at is not None:
        log("train: the attempt to be interrupted at step %d runs with no time cap" % ctx.interrupt_at)
    lad = ladder_run.Ladder(ctx, [("R3", r3_setting(cfg))], {}, rules(cfg), cap_s, lad_dir, stop_margin_s=cfg["stop_margin_s"], ckpt_every_s=cfg["ckpt_every_s"], log_every=cfg["log_every"])
    RETRY_LOGS["ladder"] = os.path.join(lad_dir, "read_retries.jsonl")
    os.environ[shard_io.RETRY_LOG_ENV] = RETRY_LOGS["ladder"]
    with guard.stage("train"):
        state = lad.run()
    rec = state["records"]["R3"]
    if not finished:
        end_attempt(work, att, rec)
    sha, dirty, inputs, _ = provenance()
    out = {"commit": sha, "dirty": dirty, "inputs": inputs, "record": rec, "attempts": att, "restarts": sum(1 for a in att if a.get("interrupted")), "wall_s": float(sum(a.get("used_s") or 0.0 for a in att)), "memory": guard.summary(), "retries": shard_io.retry_summary(RETRY_LOGS["ladder"])}
    dump(done, out)
    log("train: R3 %s at step %s after %.0f s; wrote %s" % (rec["outcome"], rec.get("step"), rec["used_s"], done))
    return out


def load_r3(ctx, cfg, work):
    d = torch.load(os.path.join(work, "ladder", "ckpt_R3.pt"), weights_only=False, map_location="cpu")
    tr = ctx.make_trainer(dict(r3_setting(cfg), **d.get("setting_over", {})))
    tr.load_state_dict(d["trainer"])
    return tr


def phase_score(args, cfg, smoke, work, device, c, guard, ctx, t_phase):
    prep = require(work, "prep", smoke)
    td = require(work, "train_done", smoke)
    rec = td["record"]
    gt = ctx.gts["confirm"]

    def batches():
        return D.fixed_batches(ctx.sources, ctx.sp["confirm"], ctx.shifts, ctx.rowmaps, cfg["eval_batch"])[1]()

    segs = {}
    with guard.stage("score"):
        tr = load_r3(ctx, cfg, work)
        g, a, ms = SC.model_grids(tr.model, batches(), ctx.cache, tr.cfg, device, guard)
        segs["r3"] = {"grids": g, "active": a, "ms_per_frame": ms, "K": cfg["K"]}
        del tr
        stagep.free_device(device)
        t = time.time()
        segs["kmeans"] = {"grids": SC.kmeans_grids(batches(), ctx.cache, (56, 80), device, cfg["kmeans_k"], guard), "active": None, "K": cfg["kmeans_k"]}
        log("K-Means (K=%d, n_init %d) on %d frames: %.0f s" % (cfg["kmeans_k"], SC.KMEANS_N_INIT, len(gt.items), time.time() - t))
        ck_recs = {}
        for n, (path, sha) in x4b_ckpt_paths(smoke, work).items():
            s = r3_setting(cfg) if n == "R3" else r2_setting(cfg)
            mcfg = ctx.model_cfg(s)
            model, crec = SC.load_ckpt_model(path, sha, mcfg, device)
            ck_recs[n] = crec
            log("X4b checkpoint %s: %s" % (n, crec["status"]))
            if model is not None:
                g, a, ms = SC.model_grids(model, batches(), ctx.cache, mcfg, device, guard)
                segs["x4b_" + n.lower()] = {"grids": g, "active": a, "ms_per_frame": ms, "K": mcfg["K"]}
                del model
                stagep.free_device(device)
    scored = {}
    metrics = {}
    tables = {}
    per_bin = {}
    for name, s in segs.items():
        rows, frames, n_used = SC.score_grids(gt, s["grids"], s["active"])
        prefix = "" if name == "r3" else name + "_"
        m, table, pb = SC.summary(rows, frames, n_used, prefix)
        scored[name] = (rows, frames)
        metrics.update(m)
        tables[name] = table
        per_bin[name] = pb
    m = metrics
    gain = SC.paired_gain(*scored["r3"], *scored["kmeans"], size_bin=2)
    gain_all = SC.paired_gain(*scored["r3"], *scored["kmeans"], size_bin=None)
    m["slot_kmeans_gain_large"] = {"value": gain[0], "unit": "1", "n": gain[3], "ci": {"low": gain[1], "high": gain[2], "level": stats.LEVEL}}
    m["slot_kmeans_gain_all"] = {"value": gain_all[0], "unit": "1", "n": gain_all[3], "ci": {"low": gain_all[1], "high": gain_all[2], "level": stats.LEVEL}}
    if "x4b_r3" in scored:
        d = SC.paired_gain(*scored["r3"], *scored["x4b_r3"], size_bin=2)
        m["r3_vs_x4b_r3_large"] = {"value": d[0], "unit": "1", "n": d[3], "ci": {"low": d[1], "high": d[2], "level": stats.LEVEL}}
    rlarge = float(m["obj_recall_large"]["value"])
    stuck = rec["outcome"] == ladder.STUCK
    gate = "stop" if stuck else SC.gate_s1(rlarge)
    trig = SC.trigger(m, cfg["K"])
    _, dirty, _, _ = provenance()
    exploratory = bool(dirty or smoke)
    v = {}
    lo, hi, ra = m["recall_count_slope"]["ci"]["low"], m["recall_count_slope"]["ci"]["high"], m["obj_recall_all"]["value"]
    v["locatello2020slot#C10"] = (SC.verdict_c10(lo, hi, ra), "recall_count_slope %.4f [%.4f, %.4f] per +10 sprites, obj_recall_all %.4f (n %d sprites, %d frames)" % (m["recall_count_slope"]["value"], lo, hi, ra, m["obj_recall_all"]["n"], len(gt.items)))
    v["seitzer2023bridging#C1"] = (SC.verdict_gain(gain[0], gain[1], gain[2]), "slot_kmeans_gain_large %.4f [%.4f, %.4f] (R3 %.4f vs K-Means %.4f, n %d large sprites)" % (gain[0], gain[1], gain[2], rlarge, m["kmeans_obj_recall_large"]["value"], gain[3]))
    why2 = "stage 2 not run: Gate S1 %s (R3 obj_recall_large %.4f%s)" % ("failed" if gate == "stop" else "passed, stage 2 waits for T4", rlarge, ", outcome stuck" if stuck else "")
    for cl in STAGE2_CLAIMS:
        v[cl] = ("inconclusive", why2)
    if exploratory:
        v = {k: ("inconclusive", "exploratory run (dirty tree or smoke); by the plan: %s; %s" % (vv[0], vv[1])) for k, vv in v.items()}
    picks = SC.pick_overlay_frames(scored["r3"][1], cfg["overlays_per_source"])
    with guard.stage("overlays"):
        files = SC.write_overlays(os.path.join(work, "overlays"), gt, picks, {"r3": segs["r3"]["grids"], "kmeans": segs["kmeans"]["grids"]}, SC.colour_table(max(cfg["K"], cfg["kmeans_k"])))
    log("overlays: %d PNGs of %d frames in %s" % (len(files), len(picks), os.path.join(work, "overlays")))
    out_dir = work if smoke else EXP
    wall = prep["wall_s"] + td["wall_s"] + (time.time() - t_phase) + args.setup_s
    extra = {"prep": prep, "train": td, "trigger": trig, "gate_s1": gate, "tables": tables, "per_bin": per_bin, "ckpts": ck_recs, "n_frames": len(gt.items), "overlays": {"dir": os.path.join(work, "overlays"), "files": len(files), "frames": len(picks)}, "ms_per_frame": {k: s.get("ms_per_frame") for k, s in segs.items()}, "pca_match": pca_match(work), "memory": guard.summary()}
    res = write_results(out_dir, m, v, exploratory, wall, device, extra)
    log("score: R3 obj_recall_large %.4f, K-Means %.4f, gain %.4f [%.4f, %.4f]; Gate S1 %s; trigger (%s): %s" % (rlarge, m["kmeans_obj_recall_large"]["value"], gain[0], gain[1], gain[2], gate, trig[0], trig[1]))
    log("verdicts: %s" % json.dumps({k: x["verdict"] for k, x in res["verdicts"].items()}))
    return res


def pca_match(work):
    """Our refit PCA against X4b's (X4C_X4B_RUN/cache/pca.npz), when present: X4b's checkpoints
    see our features, so their scores mean something only when the two bases agree."""
    d = os.environ.get("X4C_X4B_RUN")
    p = os.path.join(d, "cache", "pca.npz") if d else None
    if not p or not os.path.exists(p):
        return {"status": "X4b's pca.npz not given or missing"}
    a = np.load(os.path.join(work, "cache", "pca.npz"))
    b = np.load(p)
    if a["components"].shape != b["components"].shape:
        return {"status": "shape mismatch"}
    cos = np.abs(np.sum(a["components"] * b["components"], 1) / (np.linalg.norm(a["components"], axis=1) * np.linalg.norm(b["components"], axis=1)))
    sign = np.sign(np.sum(a["components"] * b["components"], 1))
    return {"status": "ok", "abs_cos_min": float(cos.min()), "abs_cos_median": float(np.median(cos)), "sign_flips": int((sign < 0).sum()), "mean_max_abs_diff": float(np.abs(a["mean"] - b["mean"]).max())}


# --- results ----------------------------------------------------------------------------------------


KEY_METRICS = ["obj_recall_large", "obj_recall_small", "obj_recall_tiny", "obj_recall_all", "obj_recall_moving", "obj_recall_static", "merge_rate", "split_rate", "split_rate_large", "hidden_fp_rate", "recall_count_slope", "active_slots_median"]


def fmt(e):
    if e is None:
        return "-"
    s = "%.4f" % e["value"]
    if "ci" in e:
        s += " [%.4f, %.4f]" % (e["ci"]["low"], e["ci"]["high"])
    return s


def write_results(out_dir, m, v, exploratory, wall, device, extra):
    sha, dirty, inputs, dirty_lines = provenance()
    td, prep = extra["train"], extra["prep"]
    rec = td["record"]
    metrics = SC.flat_ci(m)
    metrics["r3_steps"] = metric(rec.get("step", 0), "steps", 1)
    metrics["r3_used_s"] = metric(rec["used_s"], "s", 1)
    metrics["r3_restarts"] = metric(td["restarts"], "1", 1)
    sep = [ev for ev in rec["events"] if ev[1] == "separated"]
    if sep:
        metrics["r3_steps_to_separation"] = metric(sep[0][0], "steps", 1)
    for k in ("oracle_obj_recall_large", "oracle_obj_recall_all"):
        if k in prep["oracle"]:
            metrics[k] = metric(prep["oracle"][k]["value"], "1", prep["oracle"][k]["n"])
    fc = prep["feature_cache"]
    res = {
        "schema": 1,
        "experiment": EXP_ID,
        "date": datetime.date.today().isoformat(),
        "commits": [{"repo": "research", "sha": sha, "dirty": dirty}],
        "inputs": inputs,
        "exploratory": exploratory,
        "tests": CLAIMS,
        "verdicts": {c: {"verdict": v[c][0], "evidence": v[c][1]} for c in CLAIMS},
        "metrics": metrics,
        "seeds": [SEED, SC.KMEANS_SEED, stats.BOOT_SEED],
        "wall_clock_s": round(wall, 1),
        "env": env_block(device, extra["memory"]),
        "stage1": {
            "r3": {k: rec.get(k) for k in ("outcome", "step", "used_s", "separated", "events", "w_motion", "peak_vram", "nonfinite_steps", "final", "g1", "motion_balance", "setting")},
            "attempts": td["attempts"],
            "gate_s1": extra["gate_s1"],
            "remedy_trigger": {"round": extra["trigger"][0], "reason": extra["trigger"][1]},
            "x4b_checkpoints": extra["ckpts"],
            "pca_match_x4b": extra["pca_match"],
            "per_count_bin": extra["per_bin"],
            "breakdown": extra["tables"],
            "overlays": {k: extra["overlays"][k] for k in ("files", "frames")},
            "ms_per_frame": extra["ms_per_frame"],
            "device_checks": prep["device_checks"],
            "feature_cache": {"path": fc.get("path"), "rows": fc["rows"], "bytes": fc["bytes"], "shape": fc["shape"], "key": fc["key"], "done_marker_sha256": fc.get("done_marker_sha256"), "kept": True},
            "phase_wall_s": {"prep": prep["wall_s"], "train": td["wall_s"]},
        },
        "shards_manifest_sha256": os.environ.get("X4_SHARDS_MANIFEST_SHA256"),
    }
    dump(os.path.join(out_dir, "results.json"), res)
    L = ["# Results: %s, stage 1%s" % (EXP_ID, " (exploratory)" if exploratory else ""), "", "## Verdicts", "", "| claim | verdict | evidence |", "|---|---|---|"]
    for c in CLAIMS:
        L.append("| %s | %s | %s |" % (c, v[c][0], v[c][1]))
    L += ["", "Gate S1: **%s** (R3 confirmation obj_recall_large %s; the gate is 0.1). Remedy trigger: round (%s), %s." % (extra["gate_s1"], fmt(m["obj_recall_large"]), extra["trigger"][0], extra["trigger"][1]), ""]
    names = [n for n in ("r3", "kmeans", "x4b_r3", "x4b_r2") if any(k.startswith(("" if n == "r3" else n + "_") + "obj_recall_large") for k in m)]
    heads = {"r3": "R3 (retrain)", "kmeans": "K-Means", "x4b_r3": "X4b ckpt_R3", "x4b_r2": "X4b ckpt_R2 (K=128)"}
    L += ["## Metrics", "", "On the %d confirmation frames, with 95%% paired stratified-bootstrap intervals (2,000 resamples, seed %d)." % (extra["n_frames"], stats.BOOT_SEED), "", "| metric | " + " | ".join(heads[n] for n in names) + " |", "|---|" + "---|" * len(names)]
    for k in KEY_METRICS:
        L.append("| %s | " % k + " | ".join(fmt(m.get(("" if n == "r3" else n + "_") + k)) for n in names) + " |")
    L += ["", "- slot_kmeans_gain_large: %s (n %d large sprites)" % (fmt(m["slot_kmeans_gain_large"]), m["slot_kmeans_gain_large"]["n"]), "- slot_kmeans_gain_all: %s" % fmt(m["slot_kmeans_gain_all"])]
    if "r3_vs_x4b_r3_large" in m:
        pm = extra["pca_match"]
        agree = pm["status"] == "ok" and pm["abs_cos_min"] >= PCA_AGREE_COS and pm["sign_flips"] == 0
        L.append("- R3 retrain minus X4b's ckpt_R3, obj_recall_large: %s (%s)" % (fmt(m["r3_vs_x4b_r3_large"]), "run-to-run spread of the recipe, the PCA bases agree; informational" if agree else "informational only: X4b's ckpt_R3 saw this run's refit PCA, which doesn't match X4b's basis (%s), so this is not the recipe's run-to-run spread" % (pm["status"] if pm["status"] != "ok" else "min |cos| %.4f, %d sign flips" % (pm["abs_cos_min"], pm["sign_flips"]))))
    L += ["- R3 rung: %s at step %s after %.0f s, %s; %d restart(s); motion weight %s" % (rec["outcome"], rec.get("step"), rec["used_s"], "separated at step %d" % sep[0][0] if sep else "never separated", td["restarts"], "%.4g" % rec["w_motion"] if rec.get("w_motion") is not None else "-")]
    for n, cr in extra["ckpts"].items():
        L.append("- X4b ckpt_%s: %s" % (n, cr["status"]))
    pm = extra["pca_match"]
    L.append("- PCA refit vs X4b's: %s" % (pm["status"] if pm["status"] != "ok" else "min |cos| %.4f, median %.4f, %d sign flips" % (pm["abs_cos_min"], pm["abs_cos_median"], pm["sign_flips"])))
    L += ["", "### Breakdown (recall by count bin x size x motion; matched / ground truth)", ""]
    bins = ["[0,20)", "[20,40)", "[40,60)", "[60,inf)"]
    for n in names:
        L += ["%s:" % heads[n], "", "| count bin | size | motion | matched / sprites | recall |", "|---|---|---|---|---|"]
        for r in extra["tables"][n]:
            L.append("| %s | %s | %s | %d / %d | %s |" % (bins[r["count_bin"]], r["size"], r["motion"], r["matched"], r["sprites"], "%.3f" % (r["matched"] / r["sprites"]) if r["sprites"] else "-"))
        L += ["", "By count bin: merge, split and hidden-FP rates (pooled, 95% bootstrap CI) and the active slots per frame (labels with any argmax pixel):", "", "| count bin | frames | merge_rate | split_rate | hidden_fp_rate | active slots median |", "|---|---|---|---|---|---|"]
        for b in extra["per_bin"][n]:
            L.append("| %s | %d | %s | %s | %s | %s |" % (bins[b["count_bin"]], b["frames"], fmt(b["merge_rate"]), fmt(b["split_rate"]), fmt(b["hidden_fp_rate"]), "-" if b["active_median"] is None else "%.1f" % b["active_median"]))
        L.append("")
    L += ["## Checks", ""] + prep["checks"]
    dc = prep["device_checks"]
    L.append("- device checks on %s (run in prep): loader with %d workers, %d batches equal to the cache rows on the device; bf16 loss rel diff %.2g vs fp32 (< 5e-2); checkpoint save/load (map_location cpu) params, optimizer and RNG equal, resumed step loss rel diff %.2g; X4b ckpt_R3 on the device: %s" % (dc["device"], dc["loader"]["workers"], dc["loader"]["batches"], dc["bf16"]["rel"], dc["checkpoint"]["resumed_step_loss_rel"], dc["x4b_r3"]["status"] + (", obj_recall_all %.3f on %d frames" % (dc["x4b_r3"]["obj_recall_all"], dc["x4b_r3"]["frames"]) if "frames" in dc["x4b_r3"] else "")))
    L.append("- oracle on the confirmation frames (stride-4 majority): obj_recall_large %.4f (floor %.1f)" % (prep["oracle"]["oracle_obj_recall_large"]["value"], ORACLE_MIN))
    L.append("- B3: %d dead PCA channels over %d rows; displacement cache equal to on-the-fly block matching on %d batches" % (prep["b3"]["dead_channels"], prep["b3"]["rows"], prep["disp_check"]["batches"]))
    L += ["", "## Deviations from the plan", ""] + ["- " + d for d in DEVIATIONS]
    L += ["", "## Figures", "", "None committed. %d overlay PNGs of %d confirmation frames (R3 and K-Means) are under `%s` (game imagery, never committed)." % (extra["overlays"]["files"], extra["overlays"]["frames"], os.path.relpath(extra["overlays"]["dir"], os.path.dirname(os.path.dirname(EXP))).replace(os.sep, "/"))]
    L += ["", "## Reproduce", "", "```", "# TheaterPC, Git Bash, in a fresh clone of this commit (three detached phases, each restartable):", "export UV=/d/research/tools/bin/uv.exe PYTHON_BASE=\"$(cat /d/research/tools/python312.txt)\" UV_CACHE_DIR=D:/research/nitrogen/cache/uv", "export X4C_SHARDS=<X4a shards dir> X4C_DINOV2=<X4a runs dir>/dinov2 X4C_X4B_LADDER=<X4b runs dir>/ladder X4C_X4B_RUN=<X4b runs dir>", "./run.sh --ram-cap-gb 24 --phase prep", "./run.sh --ram-cap-gb 24 --phase train", "./run.sh --ram-cap-gb 24 --phase score", "```", "", "Expected wall clock about %.0f min (prep %.0f, train %.0f, score %.0f). Tolerances (plan.md, unchanged):" % (wall / 60, prep["wall_s"] / 60, td["wall_s"] / 60, (wall - prep["wall_s"] - td["wall_s"]) / 60), ""] + ["- tolerance " + t for t in tolerances()]
    L += ["", "## Notes", "", "- Stage 2 is not part of this run (the brief: stage 1 only); its claims are `inconclusive` here whatever Gate S1 says.", ""]
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    return res


DEVIATIONS = [
    "The oracle sanity check runs on the 500 confirmation frames (X4b ran it on the 2,000 evaluation frames); the confirmation frames are the ones scored.",
    "X4b's Stage B and Stage P are not rerun: R3 uses X4b's Stage P pick for R3 (bf16, recompute on, dec_chunk 32, 3 workers, no pin, no compile), as the plan says.",
    "The smoke takes about 7.2 min on the Mac, not the plan's 'under 3 minutes': it runs X4b's checks unchanged (check_stagep alone takes about 205 s), and it runs the three phases twice, in one process (--phase all) and as separate processes with a real process exit between two training attempts (src/smoke_phases.py, as on the PC).",
    "X4b's two checkpoints are scored on features from this run's refit PCA-64, not X4b's own basis (only the refit is cached). results.md reports how the two bases match (pca_match); R3 minus X4b's ckpt_R3 is read as the recipe's run-to-run spread only when they agree (min |cos| >= %.2f, no sign flips), and as informational otherwise." % 0.99,
    "--device-checks (run.sh) is an addition: the device checks alone on synthetic frames on the PC's GPU before code review, so they didn't need the 45 min cache rebuild; the prep phase runs the same checks again on the real data.",
    "On CI (CI=true) run.sh gives the smoke --ram-cap-gb 4 unless a cap is passed: the macos-15 runner leaves about 3.3 GB available, so the default cap (available - 2 GB) is 1.34 GB, under the preflight's fixed 1.5 GB for the interpreter and libraries alone. The full run's caps are unchanged.",
    "The smoke's memory preflight counts its tiny conv recognizer (weights, input, conv output), not DINOv2's attention matrices and input, which it never allocates (0.76 GB of the smoke's 2.58 GB estimate); the full run's terms are unchanged.",
    "The smoke's interrupted training attempt runs with no time cap (the restart keeps the smoke's 14 s cap): on a slow runner the cap stopped the rung at step 5, before the interruption at step 6, so whether the restart path ran depended on machine speed. X4C_SMOKE_STEP_SLEEP_S (smoke only) slows each step, to check that.",
]
PCA_AGREE_COS = 0.99  # DEVIATIONS: the refit and X4b's PCA bases agree


# --- main -------------------------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device-checks", action="store_true", help="the device checks alone, on synthetic frames on the run's device (CUDA) with the full run's model and loader settings; writes runs/<id>/device_checks/device_checks.json")
    ap.add_argument("--phase", choices=["prep", "train", "score", "all"], default="all")
    ap.add_argument("--keep-cache", action="store_true", help="accepted for the plan's command line; X4c always keeps the caches (for X19)")
    ap.add_argument("--ram-cap-gb", type=float, default=None)
    ap.add_argument("--vram-frac", type=float, default=None)
    ap.add_argument("--no-preflight", action="store_true", help="skip the preflight refusal (the runtime guard still runs); used by check_memguard")
    ap.add_argument("--smoke-exit-at", type=int, default=None, help="with --smoke --phase train: the process exits (code %d, no cleanup) when training reaches this step; used by src/smoke_phases.py" % SMOKE_EXIT_CODE)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.device_checks and (args.phase != "all" or args.smoke):
        raise SystemExit("--device-checks runs the device checks alone; it takes neither --phase nor --smoke")
    if args.smoke_exit_at is not None and not (args.smoke and args.phase == "train"):
        raise SystemExit("--smoke-exit-at needs --smoke --phase train")
    runs = os.environ["X4_RUNS"]
    t_start = time.time()
    smoke = args.smoke or args.device_checks  # synthetic frames
    cfg = DEVCHECK if args.device_checks else SMOKE if smoke else FULL
    work = os.environ.get("X4_WORK_DIR") or (os.path.join(runs, "device_checks") if args.device_checks else os.path.join(runs, "smoke") if smoke else runs)
    if smoke and (args.device_checks or args.phase in ("all", "prep")):
        shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    RETRY_LOGS["before_ladder"] = os.path.join(work, "read_retries-%s.jsonl" % time.strftime("%Y%m%dT%H%M%S", time.localtime(t_start)))
    os.environ[shard_io.RETRY_LOG_ENV] = RETRY_LOGS["before_ladder"]
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = device_choice(smoke and not args.device_checks)
    log("device %s, config %s, phase %s" % (device, "device-checks" if args.device_checks else "smoke" if smoke else "full", "-" if args.device_checks else args.phase))
    c = MG.caps(device, args.ram_cap_gb, args.vram_frac)
    log("memory caps: " + MG.describe(c))
    if device == "cuda":
        MG.apply_vram_cap(c)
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
        return run(args, cfg, smoke, work, device, c, guard, t_start, sources, pre)
    except (MG.MemoryCapExceeded, torch.OutOfMemoryError) as e:
        msg = str(e) if isinstance(e, MG.MemoryCapExceeded) else "memory guard: CUDA allocation over the VRAM cap %.2f GB in stage %s (%s); stopping the run" % (c["vram_cap_bytes"] / MG.GB, guard.stage_name, str(e).splitlines()[0])
        if guard.checkpoint_fn is not None:
            try:
                log("memory guard: wrote checkpoint %s" % guard.checkpoint_fn())
            except Exception as ce:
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


def run(args, cfg, smoke, work, device, c, guard, t_start, sources, pre):
    if args.device_checks:
        return run_device_checks(cfg, work, device, guard, t_start, sources)
    phases = ["prep", "train", "score"] if args.phase == "all" else [args.phase]
    check_lines = None
    if "prep" in phases:
        with guard.stage("checks"):
            check_lines = run_checks(smoke)
    ctx, cache_info = setup_data(cfg, smoke, work, sources, device, guard, building="prep" in phases)
    args.setup_s = time.time() - t_start
    try:
        for ph in phases:
            t_phase = time.time()
            if ph == "prep":
                phase_prep(args, cfg, smoke, work, device, c, guard, sources, pre, check_lines, ctx, cache_info)
            elif ph == "train":
                if smoke and args.phase == "train":
                    # The multi-process smoke (src/smoke_phases.py): a train process that dies
                    # for real, then a fresh one that must restart the rung from step 0.
                    if args.smoke_exit_at is not None:
                        ctx.interrupt_at, ctx.interrupt_exit = args.smoke_exit_at, True
                    phase_train(args, cfg, smoke, work, device, c, guard, ctx)
                elif smoke:
                    # The smoke's simulated interruption: the first attempt stops mid-rung (after a
                    # checkpoint); the rerun must restart the rung from step 0 (plan.md, Smoke mode).
                    ctx.interrupt_at = SMOKE_INTERRUPT_STEP
                    try:
                        phase_train(args, cfg, smoke, work, device, c, guard, ctx)
                        raise SystemExit("smoke: the simulated interruption did not happen")
                    except SimulatedInterrupt as e:
                        log("smoke: %s; restarting the rung" % e)
                    ctx.interrupt_at = None
                    if not os.path.exists(os.path.join(work, "ladder", "ckpt_R3.pt")):
                        raise SystemExit("smoke: the interrupted attempt wrote no checkpoint, so the restart path isn't exercised")
                    td = phase_train(args, cfg, smoke, work, device, c, guard, ctx)
                    if td["restarts"] != 1 or not os.path.isdir(os.path.join(work, "ladder.attempt1")):
                        raise SystemExit("smoke: expected one restart with ladder.attempt1 kept aside, got %s" % td["attempts"])
                    first_eval = td["record"]["trace"][0]["step"] if td["record"]["trace"] else None
                    if first_eval is not None and first_eval != rules(cfg).eval_every:
                        raise SystemExit("smoke: the restarted rung's first evaluation is at step %s, not %d: it resumed" % (first_eval, rules(cfg).eval_every))
                else:
                    phase_train(args, cfg, smoke, work, device, c, guard, ctx)
            else:
                phase_score(args, cfg, smoke, work, device, c, guard, ctx, t_phase)
            args.setup_s = 0.0
    finally:
        ctx.cache.close()
    log("%s: phase %s done in %.1f s, peak private memory %.2f GB (%s)" % ("smoke" if smoke else "run", args.phase, time.time() - t_start, guard.overall_peak / MG.GB, MG.PRIVATE_MEASURE))
    return 0


def run_device_checks(cfg, work, device, guard, t_start, sources):
    ctx, _ = setup_data(cfg, True, work, sources, device, guard, building=True)
    try:
        if not os.environ.get("X4C_X4B_LADDER"):
            log("X4C_X4B_LADDER not set: X4b's ckpt_R3 is reported missing")
        with guard.stage("device_checks"):
            dc = device_checks(ctx, cfg, work, r3_setting(cfg))
    finally:
        ctx.cache.close()
    sha, dirty, inputs, _ = provenance()
    dc.update(commit=sha, dirty=dirty, inputs=inputs, wall_s=time.time() - t_start, env=env_block(device, guard.summary()))
    dump(os.path.join(work, "device_checks.json"), dc)
    log("device checks on %s: %s" % (device, json.dumps({k: dc[k] for k in ("loader", "bf16", "checkpoint", "x4b_r3")}, default=float)))
    if dc["x4b_r3"]["status"] != "ok":
        log("device checks: X4b's ckpt_R3 %s" % dc["x4b_r3"]["status"])
        return 1
    log("device checks passed in %.0f s" % (time.time() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
