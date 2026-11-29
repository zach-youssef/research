"""Stage B (plan.md, "Stage B: implementation checks"; CPU, before any GPU step; must pass).

- B1: check/reference.py (the reference comparison against X4b's code, every rung's variant, and
  the pipeline audit) on 16 real clips.
- B2: check/known_answer.py for X4a's path and the R1 recipe, 18 min each, seed 0, one after the
  other. Each passes if at its end slot_cos <= 0.7, spread_slot >= 0.5 and FG-ARI >= 0.5; recall
  at IoU 0.5 is reported, not gated.

The clips: an npz (frames [N, 4, 224, 320, 3] uint8, shifts [N, 3, 2]) given by X4B_CLIPS, or
built from the shards in X4B_CLIPS_SHARDS (or X4_SHARD_DIR) the way the bug check built its
(4 clips per shard, minutes 0-8, evenly spaced from 10% in) and saved under runs/. Pixels only.

Writes runs/<id>/stage_b.json: the inputs fingerprint and commit it ran at, the clips' sha256,
each check's result and whether Stage B passed. The full run refuses to start without a passing
record at the same inputs (main.require_stage_b).
"""

import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
CHECK = os.path.join(SRC, "check")
T = 4
B2_MINUTES = 18.0
B2_PASS = {"slot_cos_max": 0.7, "spread_slot_min": 0.5, "fg_ari_min": 0.5}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_clips(shard_dir, out, per_shard=4):
    from motion import shifts_for
    from shard_io import Shard

    clips = []
    for p in sorted(glob.glob(os.path.join(shard_dir, "*.npz"))):
        sh = Shard(p)
        fps = float(sh.meta["fps"])
        fs = int(sh.meta["frameskip"])
        ef = sh.episode_frame
        t = ef / fps / 60.0
        ok = [s for s in range(T - 1, sh.n_samples) if t[s] < 8.0 and ef[s] - ef[s - T + 1] == (T - 1) * fs]
        pick = np.asarray(ok)[np.round(np.linspace(len(ok) * 0.1, len(ok) - 1, per_shard)).astype(int)]
        for s in pick:
            clips.append(np.stack([sh.frame_of_sample(int(i)) for i in range(s - T + 1, s + 1)]))
    frames = np.stack(clips)
    shifts = np.stack([shifts_for(list(c)) for c in frames]).astype(np.int64)
    np.savez(out, frames=frames, shifts=shifts)
    return out


def clips_path(runs):
    p = os.environ.get("X4B_CLIPS")
    if p:
        return p
    out = os.path.join(runs, "stage_b_clips.npz")
    if not os.path.exists(out):
        d = os.environ.get("X4B_CLIPS_SHARDS") or os.environ.get("X4_SHARD_DIR")
        if not d:
            raise SystemExit("stage B: set X4B_CLIPS (an npz of real clips) or X4B_CLIPS_SHARDS (a shard directory)")
        build_clips(d, out)
    return out


def last_json(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return rows


def run_b1(clips, out_dir, log):
    out = os.path.join(out_dir, "b1_reference.jsonl")
    t = time.time()
    p = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", os.path.join(CHECK, "reference.py"), "--clips", clips, "--out", out], capture_output=True, text=True)
    rows = last_json(out) if os.path.exists(out) else []
    done = [r for r in rows if r.get("check") == "done"]
    ref = [r for r in rows if r.get("check") == "1_reference"]
    res = {
        "exit": p.returncode,
        "wall_s": time.time() - t,
        "failed": done[0]["failed"] if done else ["no result"],
        "peak_rss_gb": done[0]["peak_rss_gb"] if done else None,
        "n_comparisons": ref[0]["n_compared"] if ref else 0,
        "n_mismatch": ref[0]["n_mismatch"] if ref else None,
        "worst": ref[0]["worst"] if ref else None,
        "log": os.path.basename(out),
    }
    res["pass"] = p.returncode == 0 and not res["failed"]
    if not res["pass"]:
        log("stage B: B1 stderr tail: %s" % p.stderr[-2000:])
    log("stage B: B1 %s, %d comparisons, failed %s, %.0f s" % ("pass" if res["pass"] else "FAIL", res["n_comparisons"], res["failed"], res["wall_s"]))
    return res


def run_b2(impl, out_dir, log, minutes):
    out = os.path.join(out_dir, "b2_known_answer_%s.jsonl" % impl)
    t = time.time()
    p = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", os.path.join(CHECK, "known_answer.py"), "--impl", impl, "--minutes", str(minutes), "--seed", "0", "--out", out], capture_output=True, text=True)
    rows = last_json(out) if os.path.exists(out) else []
    fin = [r for r in rows if r.get("phase") == "final"]
    res = {"impl": impl, "exit": p.returncode, "wall_s": time.time() - t, "log": os.path.basename(out)}
    if fin:
        f = fin[-1]
        res.update({k: f[k] for k in ("step", "fg_ari", "recall50", "slot_cos", "spread_slot", "slots_used", "rss_gb")})
        sep = [r["step"] for r in rows if r.get("phase") == "eval" and r["slot_cos"] < 0.9]
        res["first_eval_below_cos_0.9"] = sep[0] if sep else None
        res["pass"] = p.returncode == 0 and f["slot_cos"] <= B2_PASS["slot_cos_max"] and f["spread_slot"] >= B2_PASS["spread_slot_min"] and f["fg_ari"] >= B2_PASS["fg_ari_min"]
    else:
        res["pass"] = False
        log("stage B: B2 %s stderr tail: %s" % (impl, p.stderr[-2000:]))
    log("stage B: B2 %s %s: %s" % (impl, "pass" if res["pass"] else "FAIL", json.dumps({k: res.get(k) for k in ("step", "fg_ari", "recall50", "slot_cos", "spread_slot", "rss_gb")})))
    return res


def run(runs, provenance, log, minutes=B2_MINUTES, out_path=None):
    out_dir = os.path.join(runs, "stage_b")
    os.makedirs(out_dir, exist_ok=True)
    clips = clips_path(runs)
    sha, dirty, inputs, _ = provenance()
    t0 = time.time()
    b1 = run_b1(clips, out_dir, log)
    b2 = [run_b2(impl, out_dir, log, minutes) for impl in ("x4a", "r1")]
    rec = {
        "commit": sha,
        "dirty": dirty,
        "inputs": inputs,
        "clips_sha256": sha256(clips),
        "b2_minutes": minutes,
        "b2_criteria": B2_PASS,
        "b1": b1,
        "b2": b2,
        "wall_s": time.time() - t0,
        "pass": bool(b1["pass"] and all(r["pass"] for r in b2)),
        "date": time.strftime("%Y-%m-%d"),
    }
    out_path = out_path or os.path.join(runs, "stage_b.json")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, indent=1)
        f.write("\n")
    log("stage B: %s in %.0f s -> %s" % ("PASS" if rec["pass"] else "FAIL", rec["wall_s"], out_path))
    return rec


def require(path, inputs, log):
    """The full run's gate: a passing Stage B record at these inputs."""
    if not path or not os.path.exists(path):
        raise SystemExit("stage B: no record at %s; run ./run.sh --stage-b first (on the Mac CPU) and pass X4B_STAGE_B" % path)
    rec = json.load(open(path, encoding="utf-8"))
    if not rec.get("pass"):
        raise SystemExit("stage B: the record %s did not pass" % path)
    if rec.get("dirty") or rec.get("inputs") != inputs:
        raise SystemExit("stage B: the record %s is for other inputs (%s, dirty %s), not this commit's %s" % (path, rec.get("inputs"), rec.get("dirty"), inputs))
    log("stage B: passing record at these inputs (%s, commit %s)" % (os.path.basename(path), rec["commit"][:7]))
    return rec
