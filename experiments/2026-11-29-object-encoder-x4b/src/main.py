"""Entry point behind run.sh (plan.md, scope D1 a: Stage B, Stage P and the ladder).

Modes:
- `--smoke`: synthetic frames and owner planes, a tiny random conv net for DINOv2, CPU; the
  checks, the oracle, Stage P (CUDA-only settings skipped), the ladder scaled down over every
  rung, results under runs/<id>/smoke/.
- `--stage-b`: Stage B (B1, B2) on the CPU, writing runs/<id>/stage_b.json (stageb.py).
- full (CUDA): the Stage B gate; the checks; scroll shifts; the splits (training, validation
  with its coverage check, G1, confirmation); the oracle on the evaluation frames; the PCA fit;
  the feature cache of every clip frame (kept across runs with a done-marker); B3; Stage P;
  then, unless `--stop-after stage_p`, Stage L and results.json / results.md. Phase 1 (stopped
  after Stage P) writes runs/<id>/phase1.json, not results.

Memory guard, exit codes and the preflight are X4a's (memguard.py) with X4b's stage names.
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
import shard_io  # noqa: E402
import stageb  # noqa: E402
import stagep  # noqa: E402
import train as TR  # noqa: E402
from featcache import FeatureCache, FeatureCacheWriter, NonFiniteFeatures  # noqa: E402
from checks import check_bootstrap, check_ladder, check_memguard, check_metrics, check_model, check_motion, check_oracle, check_shard_io, check_stagep  # noqa: E402

CLAIMS = ["locatello2020slot#C10", "seitzer2023bridging#C4", "seitzer2023bridging#C9", "delfosse2023continuity#C2", "cheng2022masked#C12", "fan2024adaptive#C6", "fan2024adaptive#C11", "fan2024adaptive#C15"]
SEED = 0
ORACLE_MIN = 0.9
B3_STD_MIN = 1e-3

FULL = {
    "n_train": 3000,  # clip ends per recording (X4a's 12,000 training clips)
    "n_eval": 500,  # X4a's evaluation clips per recording
    "n_confirm": 125,  # of those, evenly spaced: the confirming G1 evaluation
    "n_val": 16,  # validation clips per recording (loss and collapse metrics)
    "n_g1": 50,  # validation G1 frames per recording
    "n_probe": 250,  # PCA-fit frames per recording, evenly from the training clip ends
    "probe_patches": 64,
    "pca_dim": 64,
    "K": 128,
    "K_r3": 32,
    "dec_hidden": 64,
    "dec_chunk": 16,
    "batch": 16,
    "group": 4,
    "lr": 4e-4,
    "workers": 3,
    "eval_batch": 8,
    "feat_batch": 8,
    "disp_batch": 32,  # frame pairs per block-match batch when building the displacement cache
    "disp_check_batches": 8,  # training batches compared with on-the-fly block matching
    "b3_rows": 1000,
    "cap_s": 12 * 3600.0,
    "stop_margin_s": 6 * 60.0,
    "ckpt_every_s": 15 * 60.0,
    "log_every": 50,
    "rules": {},  # ladder.Rules defaults: the plan's numbers
}
SMOKE = dict(FULL, n_train=40, n_eval=6, n_confirm=4, n_val=2, n_g1=3, n_probe=6, probe_patches=16, pca_dim=8, K=8, K_r3=4, dec_chunk=4, batch=2, group=2, workers=0, eval_batch=2, feat_batch=4, disp_batch=8, disp_check_batches=2, b3_rows=50, cap_s=28.0, stop_margin_s=2.0, ckpt_every_s=10.0, log_every=5, rules={"warmup": 4, "eval_every": 5, "w_s": 10, "w_p": 10, "half_life": 10, "g1_every": 20})


def rungs(cfg):
    """Cumulative overrides (plan.md, Stage L table; D2 a: the learned init kept)."""
    return [
        ("R0", {"pos": "table", "init": "learned", "feat_in": False, "balance_motion": False, "K": cfg["K"]}),
        ("R1", {"pos": "fourier", "balance_motion": True}),
        ("R2", {"feat_in": True}),
        ("R3", {"K": cfg["K_r3"]}),
    ]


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
        raise SystemExit("CUDA is not available; the full run needs TheaterPC's GPU. On the Mac run only --smoke and --stage-b (CPU, no MPS).")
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


def vram_estimate(cfg, sources, device):
    """The preflight's training-stage device estimate for a setting (Stage P logs it beside the
    measured peak)."""
    h, w = sources[0].frame(0).shape[:2]

    def est(setting):
        c = dict(cfg, K=setting.get("K", cfg["K"]), dec_chunk=setting["dec_chunk"])
        n_params = sum(p.numel() for p in TR.build_model(dict(c, grid=(56, 80), feat_dim=cfg["pca_dim"], pos=setting.get("pos", "table"), feat_in=setting.get("feat_in", False))).parameters())
        _, _, dev = MG.preflight(c, n_sources=len(sources), frame_hw=(h, w), chunk=16, cache_limits=(1, 1), recog_tokens=1, recog_dim=recog.DIM, n_params=n_params, device=device, n_eval=1, n_probe_total=1, feat_row_bytes=1, disp_row_bytes=1)
        return sum(b for _, b in dev["train"]) if dev else None

    return est


def projection(block, cfg, n_rungs=4):
    """Steps per rung if each got an equal share of the cap: training at the measured per-rung
    step time plus a validation evaluation every eval_every steps (G1 checks not counted)."""
    rules = ladder.Rules(**cfg["rules"])
    share = (cfg["cap_s"] - cfg["stop_margin_s"]) / n_rungs
    out = {}
    for r in block["rung_rows"]:
        if r.get("status") != "ok":
            out[r["name"]] = None
            continue
        per = r["step_s"] + block["val_eval_s"] / rules.eval_every
        out[r["name"][len("rung-") :]] = {"step_s": r["step_s"], "share_s": share, "steps_in_share": int(share / per), "steps_if_whole_cap": int((cfg["cap_s"] - cfg["stop_margin_s"]) / per)}
    return out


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


def ladder_metrics(state, oracle_m):
    m = {}
    for k in ("obj_recall_large", "obj_recall_all", "merge_rate"):
        if ("oracle_" + k) in oracle_m:
            e = oracle_m["oracle_" + k]
            m["oracle_" + k] = metric(e["value"], "1", e["n"])
    m["ladder_cap_used_s"] = metric(state["used_s"], "s", 1)
    for name, r in state["records"].items():
        p = name.lower() + "_"
        m[p + "steps"] = metric(r.get("step", 0), "steps", 1)
        m[p + "used_s"] = metric(r["used_s"], "s", 1)
        sep = [ev for ev in r["events"] if ev[1] == "separated"]
        if sep:
            m[p + "steps_to_separation"] = metric(sep[0][0], "steps", 1)
        if r["outcome"] == ladder.PASS:
            m[p + "steps_to_pass"] = metric(r.get("step", 0), "steps", 1)
        if r["trace"]:
            t = r["trace"][-1]
            for k in ("slot_cos", "spread_slot", "top_share", "val_loss"):
                m[p + "final_" + k] = metric(t[k], "1", 1)
        fin = r.get("confirm_metrics") or r.get("final_metrics") or {}
        for k, e in fin.items():
            m[p + "confirm_" + k] = metric(e["value"], "1", e["n"])
    return m


def write_results(out_dir, state, phase1, check_lines, wall, device, memory, extra):
    sha, dirty, inputs, dirty_lines = provenance()
    commits = [{"repo": "research", "sha": sha, "dirty": dirty}]
    passed = [n for n, r in state["records"].items() if r["outcome"] == ladder.PASS]
    retries = {k: dict(shard_io.retry_summary(RETRY_LOGS.get(k)), file=os.path.basename(RETRY_LOGS[k]) if RETRY_LOGS.get(k) else None) for k in ("ladder", "before_ladder")}
    why = "scope D1 a: Stage B, Stage P and the ladder only; every criterion needs Stages 2-3, which were not run"
    ev = "%s; ladder outcome: %s" % (why, ", ".join("%s %s at step %s" % (n, r["outcome"], r.get("step")) for n, r in state["records"].items()))
    res = {
        "schema": 1,
        "experiment": EXP_ID,
        "date": datetime.date.today().isoformat(),
        "commits": commits,
        "inputs": inputs,
        "exploratory": True,
        "tests": CLAIMS,
        "verdicts": {c: {"verdict": "inconclusive", "evidence": ev} for c in CLAIMS},
        "metrics": ladder_metrics(state, phase1.get("oracle", {})),
        "seeds": [SEED],
        "wall_clock_s": round(wall, 1),
        "env": env_block(device, memory),
        "ladder": {"passed": passed, "continued": state.get("continued"), "records": state["records"]},
        "stage_p": {k: phase1["stage_p"][k] for k in ("pick", "compute_pick", "pick_reason")},
        "val_window": phase1["splits"]["val_window"],
        "val_fallback": phase1["splits"]["val_fallback"],
        "shards_manifest_sha256": os.environ.get("X4_SHARDS_MANIFEST_SHA256"),
        "read_retries": retries,
    }
    dump(os.path.join(out_dir, "results.json"), res)
    L = ["# Results: %s (scope D1 a, exploratory)" % EXP_ID, "", "## Verdicts", ""]
    L.append("Every claim is `inconclusive` (%s)." % why)
    L.append("")
    for c in CLAIMS:
        L.append("- %s: inconclusive" % c)
    L += ["", "## Ladder", "", "| rung | outcome | steps | cap time (s) | separated | confirm obj_recall_large | confirm merge_rate |", "|---|---|---|---|---|---|---|"]
    for n, r in state["records"].items():
        fin = r.get("confirm_metrics") or r.get("final_metrics") or {}
        L.append("| %s | %s | %s | %.0f | %s | %s | %s |" % (n, r["outcome"], r.get("step"), r["used_s"], r.get("separated"), "%.3f" % fin["obj_recall_large"]["value"] if "obj_recall_large" in fin else "-", "%.3f" % fin["merge_rate"]["value"] if "merge_rate" in fin else "-"))
    L += ["", "## Shard read retries", "", "Shard member reads retried once after a failed CRC check (shard_io), by outcome of the retry:", ""]
    for k, what in (("ladder", "the ladder, all its invocations (resumes included)"), ("before_ladder", "before the ladder, in the invocation that wrote these results")):
        r = retries[k]
        L.append("- %s: %d retries, %d ok, %d failed%s" % (what, r["count"], r["ok"], r["failed"], " (%s)" % r["file"] if r["file"] else ""))
        L += ["  - %s %s in %s (pid %s): %s -> %s%s" % (datetime.datetime.fromtimestamp(e["t"]).isoformat(timespec="seconds"), e["member"], e["shard"], e["pid"], e["error"], e["outcome"], " (%s)" % e["retry_error"] if "retry_error" in e else "") for e in r["log"]]
    L += ["", "## Checks", ""] + check_lines + ["", "## Deviations", ""] + ["- " + d for d in extra["deviations"]]
    L += ["", "## Reproduce", ""] + extra["reproduce"] + [""]
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    return res


def tolerances():
    return [l[len("- tolerance ") :].strip() for l in open(os.path.join(EXP, "plan.md"), encoding="utf-8") if l.startswith("- tolerance ")]


DEVIATIONS = [
    "Scope D1 a: Stage B, Stage P and the ladder; Stages 2-3 not run; every claim `inconclusive`, `exploratory: true`.",
    "The feature cache holds every frame of every clip the run reads (training, validation, G1 and confirmation clips; about 48k rows on X4a's 44x64 stride-5 grid, about 17 GB fp16), not the plan's estimate of 14k frames and 5 GB: R2 feeds all T frames' features to slot attention. It is kept between phase 1 and phase 2 (done-marker) and resampled to 56x80 per batch.",
    "The PCA is refit with X4a's probe recipe (250 frames per recording evenly from the training clip ends, 64 random stride-5 patches per frame); the probe classifier is not rerun (X4a's AUC is cited).",
    "The motion weight (R1+, D5 a) is balanced on the first validation batch at init.",
    "A step with a non-finite loss or gradient norm skips the optimizer step and is counted.",
]


# --- main ---------------------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage-b", action="store_true")
    ap.add_argument("--stop-after", choices=["stage_p"], default=None)
    ap.add_argument("--keep-cache", action="store_true", help="keep the feature cache after the ladder (phase 1 always keeps it)")
    ap.add_argument("--b2-minutes", type=float, default=stageb.B2_MINUTES)
    ap.add_argument("--ram-cap-gb", type=float, default=None)
    ap.add_argument("--vram-frac", type=float, default=None)
    ap.add_argument("--no-preflight", action="store_true", help="skip the preflight refusal (the runtime guard still runs); used by check_memguard")
    return ap.parse_args(argv)


def preflight_items(cfg, sources, device):
    h, w = sources[0].frame(0).shape[:2]
    gh, gw = recog.grid_for(5, h, w)
    n_params = sum(p.numel() for p in TR.build_model(dict(cfg, grid=(56, 80), feat_dim=cfg["pca_dim"], feat_in=True)).parameters())
    chunk = max(int(getattr(s, "chunk", 1)) for s in sources)
    return MG.preflight(cfg, n_sources=len(sources), frame_hw=(h, w), chunk=chunk, cache_limits=(shard_io.FRAME_CACHE_CHUNKS, shard_io.MASK_CACHE_CHUNKS), recog_tokens=gh * gw, recog_dim=recog.DIM, n_params=n_params, device=device, n_eval=(cfg["n_g1"] + cfg["n_confirm"]) * len(sources), n_probe_total=cfg["n_probe"] * len(sources), feat_row_bytes=gh * gw * cfg["pca_dim"] * 2, disp_row_bytes=2 * (h // motion.CELL) * (w // motion.CELL))


def run_preflight(cfg, sources, c, device):
    ok, lines, summary = MG.preflight_report(c, *preflight_items(cfg, sources, device))
    for l in lines:
        log(l)
    return ok, summary


def ram_fit(cfg, sources, c, device):
    """ram_fn for Stage P: the expected host peak bytes of a loader setting during training,
    from the same preflight as the run's with that setting's worker count. Stage P skips a row
    only above the guard's hard ceiling and logs this beside the measured peak."""

    def fn(setting):
        host_fixed, stages_host, _ = preflight_items(dict(cfg, workers=setting["workers"]), sources, device)
        hp, _ = MG.peak(host_fixed, {"train": stages_host["train"]})
        return hp

    return fn


def main(argv=None):
    args = parse_args(argv)
    runs = os.environ["X4_RUNS"]
    if args.stage_b:
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        rec = stageb.run(runs, provenance, log, minutes=args.b2_minutes)
        return 0 if rec["pass"] else 1
    t_start = time.time()
    smoke = args.smoke
    cfg = SMOKE if smoke else FULL
    work = os.environ.get("X4_WORK_DIR") or (os.path.join(runs, "smoke") if smoke else runs)
    if smoke:
        shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    cache_dir = os.path.join(work, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    # Shard reads retried after a failed CRC check, from every process (spawned loader workers inherit
    # the variable as it is when they start). Until the ladder: a log of this invocation only, keyed by
    # its start time, so an earlier run's retries (a phase-1-only run, a crashed attempt) aren't
    # counted as this one's. The ladder switches to the log in its own dir (run_training).
    RETRY_LOGS["before_ladder"] = os.path.join(work, "read_retries-%s.jsonl" % time.strftime("%Y%m%dT%H%M%S", time.localtime(t_start)))
    os.environ[shard_io.RETRY_LOG_ENV] = RETRY_LOGS["before_ladder"]
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = device_choice(smoke)
    log("device %s, config %s" % (device, "smoke" if smoke else "full"))
    stage_b = None
    if not smoke:
        stage_b = stageb.require(os.environ.get("X4_STAGE_B"), provenance()[2], log)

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
    ok, pre = run_preflight(cfg, sources, c, device)
    if not ok:
        msg = "memory preflight: the expected peak exceeds the cap (see the table above); refusing to start. Lower the sizes, or override the cap with --ram-cap-gb / --vram-frac if the estimate is known to be pessimistic."
        if not args.no_preflight:
            log(msg)
            sys.stderr.write(msg + "\n")
            return MG.PREFLIGHT_EXIT
        log("--no-preflight: " + msg.split(";")[0] + "; continuing so the runtime guard can be tested")

    guard = MG.MemoryGuard(c["ram_cap_bytes"], log, device).start()
    try:
        return run(args, cfg, smoke, work, cache_dir, device, c, guard, t_start, sources, pre, stage_b)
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


def run(args, cfg, smoke, work, cache_dir, device, c, guard, t_start, sources, pre, stage_b):
    with guard.stage("checks"):
        check_lines = run_checks(smoke)

    with guard.stage("shifts"):
        t = time.time()
        shifts = [D.source_shifts(s, None if smoke else os.path.join(cache_dir, "shifts_%s.npy" % s.name)) for s in sources]
        log("scroll shifts: %.0f s" % (time.time() - t))
    sp = splits(sources, cfg)
    log("splits: train %s (minutes 0-%.1f), validation window %s%s: %s clips, %s G1 frames; evaluation %s, confirmation %s" % ([len(x) for x in sp["train"]], sp["train_end_min"], sp["val_window"], " (fallback, cut from training)" if sp["val_fallback"] else "", [len(x) for x in sp["val"]], [len(x) for x in sp["g1"]], [len(x) for x in sp["eval"]], [len(x) for x in sp["confirm"]]))

    with guard.stage("eval"):
        t = time.time()
        gt = E.GroundTruth(sources, sp["eval"], shifts, D.T)
        orc = oracle.oracle_scores(gt)
        one = oracle.one_label_scores(gt)
        oracle_rec = {k: {"value": float(v["value"]), "n": int(v["n"])} for k, v in list(orc.items()) + list(one.items()) if k.endswith(("obj_recall_large", "obj_recall_all", "merge_rate"))}
        log("oracle on the %d evaluation frames: obj_recall_large %.4f, obj_recall_all %.4f; one-label recall_all %.4f merge_rate %.4f (%.0f s)" % (len(gt.items), orc["oracle_obj_recall_large"]["value"], orc["oracle_obj_recall_all"]["value"], one["onelabel_obj_recall_all"]["value"], one["onelabel_merge_rate"]["value"], time.time() - t))
        # The exact one-label scores (recall 0, merge_rate 1) hold on the smoke fixture only (plan.md,
        # "Oracle in src/checks/"): on real frames an object covering most of the frame can match the
        # whole-frame label, so there they are logged, and only the oracle's floor gates the run.
        if smoke and (one["onelabel_obj_recall_all"]["value"] != 0.0 or one["onelabel_merge_rate"]["value"] != 1.0):
            raise SystemExit("oracle check: the one-label prediction must score recall 0 and merge_rate 1 on the smoke fixture")
        if not smoke and orc["oracle_obj_recall_large"]["value"] < ORACLE_MIN:
            raise SystemExit("oracle check: the stride-4 majority oracle reaches obj_recall_large %.4f < %.1f on the evaluation frames; the evaluation can't read G1 as planned" % (orc["oracle_obj_recall_large"]["value"], ORACLE_MIN))

    sets = [sp["train"], sp["val"], sp["g1"], sp["confirm"]]
    rowmaps, order = D.row_index(sources, sets)
    key = order_hash(order, {"pca_dim": cfg["pca_dim"], "n_probe": cfg["n_probe"], "probe_patches": cfg["probe_patches"], "smoke": smoke, "sources": [s.name for s in sources]})

    def recognizer():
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
        disp_path, disp_info = disp_cache(cache_dir, sources, order, shifts, device, cfg, guard, dkey)
    if device == "cuda":
        torch.cuda.empty_cache()
    try:
        b3r = b3(cache, cfg["b3_rows"])
        b3r["pca_explained_var"] = cache_info.get("pca_explained_var")
        log("B3: per-channel std over %d rows %.4g..%.4g, %d dead channels, PCA explained variance %s -> %s" % (b3r["rows"], b3r["std_min"], b3r["std_max"], b3r["dead_channels"], b3r["pca_explained_var"], "pass" if b3r["pass"] else "FAIL"))
        if not b3r["pass"]:
            raise SystemExit("B3: dead PCA channels in the feature cache")
        ctx = Ctx(cfg, sources, shifts, sp, rowmaps, cache, disp_path, device, guard, smoke)
        with guard.stage("disp_check"):
            disp_info["check"] = check_disp_cache(ctx, cfg["disp_check_batches"])
        cache_info = dict(cache_info, disp_cache=disp_info)
        return run_training(args, cfg, smoke, work, device, c, guard, t_start, sources, pre, stage_b, check_lines, sp, oracle_rec, cache_info, b3r, ctx)
    finally:
        cache.close()


def stagep_key(smoke, c):
    """What Stage P's stored rows are keyed by: the code's inputs fingerprint, the config and
    the memory caps (a row that ran out of RAM or VRAM under one cap says nothing about
    another; review L4). A dirty tree's rows are never reused (its fingerprint doesn't describe
    the code)."""
    _, dirty, inputs, _ = provenance()
    return {"inputs": inputs, "smoke": smoke, "ram_cap_bytes": c["ram_cap_bytes"], "vram_cap_bytes": c["vram_cap_bytes"], "dirty_run": time.time() if dirty else None}


def run_training(args, cfg, smoke, work, device, c, guard, t_start, sources, pre, stage_b, check_lines, sp, oracle_rec, cache_info, b3r, ctx):
    rs = rungs(cfg)
    base = dict(rs[0][1], precision="fp32", recompute=True, dec_chunk=cfg["dec_chunk"], compile=False, workers=cfg["workers"], pin_memory=False, sa_detach=False)
    phase1_path = os.path.join(work, "phase1.json")
    inputs = provenance()[2]
    phase1 = None
    if not smoke and os.path.exists(phase1_path):
        p = json.load(open(phase1_path, encoding="utf-8"))
        if p.get("inputs") == inputs and not p.get("dirty"):
            phase1 = p
            log("stage P: reusing the pick in %s (%s)" % (phase1_path, json.dumps(p["stage_p"]["pick"])))
    if phase1 is None:
        cum = {}
        rung_cfgs = {}
        for name, over in rs:
            cum = dict(cum, **over)
            rung_cfgs[name] = dict(cum)  # nothing stripped: each rung row runs the rung's real start
        with guard.stage("train"):
            block = stagep.run_stage_p(base, ctx.make_trainer, ctx.make_loader, ctx.val_batches, device, os.path.join(work, "stage_p"), log, stagep.SMOKE_COUNTS if smoke else stagep.FULL_COUNTS, est_fn=vram_estimate(cfg, sources, device), rung_cfgs=rung_cfgs, rung_start=lambda tr, s: ladder_run.stage_start(ctx, tr, s), rung_after=lambda tr: ladder_run.rung_evals(ctx, tr), guard=guard, ram_fn=ram_fit(cfg, sources, c, device), inputs=stagep_key(smoke, c), vram_cap=c["vram_cap_bytes"] if device == "cuda" else None)
        proj = projection(block, cfg, len(rs))
        for n, p in proj.items():
            if p:
                log("projection: %s %.3f s/step -> %d steps in an equal share (%.1f h), %d over the whole cap" % (n, p["step_s"], p["steps_in_share"], p["share_s"] / 3600, p["steps_if_whole_cap"]))
        sha, dirty, inputs, _ = provenance()
        phase1 = {"commit": sha, "dirty": dirty, "inputs": inputs, "stage_b": None if stage_b is None else {k: stage_b[k] for k in ("commit", "pass", "b1", "b2")}, "splits": {k: sp[k] for k in ("val_window", "val_fallback", "train_end_min")} | {"counts": {k: [len(x) for x in sp[k]] for k in ("train", "eval", "confirm", "val", "g1")}}, "oracle": oracle_rec, "feature_cache": cache_info, "b3": b3r, "stage_p": block, "projection": proj, "preflight": pre, "memory": guard.summary(), "wall_s": time.time() - t_start}
        dump(phase1_path, phase1)
        log("phase 1: wrote %s" % phase1_path)
    if args.stop_after == "stage_p":
        log("stopping after Stage P (--stop-after stage_p); the feature cache is kept for phase 2")
        return 0

    pick = phase1["stage_p"]["pick"]
    lad = ladder_run.Ladder(ctx, rs, dict(base, **pick), ladder.Rules(**cfg["rules"]), cfg["cap_s"], os.path.join(work, "ladder"), stop_margin_s=cfg["stop_margin_s"], ckpt_every_s=cfg["ckpt_every_s"], log_every=cfg["log_every"])
    # The ladder's retries go to its own dir: one log for all its invocations (a resume appends), and
    # a ladder started from scratch (its dir renamed aside) starts a fresh one.
    RETRY_LOGS["ladder"] = os.path.join(work, "ladder", "read_retries.jsonl")
    os.environ[shard_io.RETRY_LOG_ENV] = RETRY_LOGS["ladder"]
    with guard.stage("train"):
        state = lad.run()
    memory = {"caps": c, "preflight": pre, **guard.summary()}
    wall = time.time() - t_start
    extra = {
        "deviations": DEVIATIONS,
        "reproduce": [
            "```",
            "# Mac CPU, at this commit: Stage B",
            "X4B_CLIPS=<npz of 16 real clips> ./run.sh --stage-b",
            "# TheaterPC, Git Bash, in a clone of this commit, with that stage_b.json in runs/%s/:" % EXP_ID,
            "UV=/d/research/tools/bin/uv.exe PYTHON_BASE=\"$(cat /d/research/tools/python312.txt)\" UV_CACHE_DIR=D:/research/nitrogen/cache/uv \\",
            "  X4B_SHARDS=<X4a's shards> X4B_DINOV2=<X4a's dinov2 dir> ./run.sh --stop-after stage_p --keep-cache",
            "  ... ./run.sh --keep-cache   # phase 2: the ladder",
            "```",
            "",
            "Expected wall clock about %.0f min for this run. Tolerances (plan.md, unchanged):" % (wall / 60),
            "",
        ] + ["- tolerance " + t for t in tolerances()],
    }
    out_dir = work if smoke else EXP
    write_results(out_dir, state, phase1, check_lines, wall, device, memory, extra)
    if not smoke and not args.keep_cache:
        p = ctx.cache.path
        ctx.cache.close()
        os.remove(p)
        os.remove(p + ".done.json")
        log("deleted the feature cache %s" % p)
        os.remove(ctx.disp_path)
        os.remove(ctx.disp_path + ".done.json")
        log("deleted the displacement cache %s" % ctx.disp_path)
    log("%s: done in %.1f s, peak private memory %.2f GB (%s), peak resident %.2f GB; ladder %s" % ("smoke" if smoke else "run", wall, guard.overall_peak / MG.GB, MG.PRIVATE_MEASURE, guard.overall_peak_rss / MG.GB, {n: r["outcome"] for n, r in state["records"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
