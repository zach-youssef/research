"""AdaWorld shmup latent actions: tier-1 run (full and smoke). See ../plan.md."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

EXP_ID = "2026-11-25-adaworld-shmup-latents"
CLAIMS = ["gao2025adaworld#C3", "jiang2026olaf#C4"]
N_BOOT = 1000
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ provenance

from prov import provenance  # noqa: E402


def env_info(device: torch.device) -> dict:
    pkgs = sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()}, key=str.lower)
    gpu = None
    if device.type == "cuda":
        try:
            drv = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        except Exception:  # noqa: BLE001
            drv = torch.cuda.get_device_name(0)
        gpu = f"{drv} (torch {torch.__version__}, CUDA {torch.version.cuda})"
    elif device.type == "mps":
        gpu = f"Apple MPS (torch {torch.__version__})"
    return {"python": platform.python_version(), "os": f"{platform.system()} {platform.release()} {platform.machine()}",
            "packages": pkgs, "gpu": gpu}


# ------------------------------------------------------------------ verdicts

def verdict_c3(m: dict) -> tuple[str, str]:
    w, x, k = m["within_f1_adaworld"], m["xgame_f1_adaworld"], m["knn_xgame_action_acc_adaworld"]
    if x >= 0.40 and k >= 0.40:
        v = "supports"
    elif w >= 0.40 and (x < 0.25 or k < 0.25):
        v = "contradicts"
    else:
        v = "inconclusive"
    ev = (f"xgame_f1_adaworld {x:.3f}, knn_xgame_action_acc_adaworld {k:.3f}, within_f1_adaworld {w:.3f}; "
          f"criterion: supports if both cross-game metrics >= 0.40, contradicts if within >= 0.40 and either "
          f"cross-game metric < 0.25 (chance about 0.167)")
    return v, ev


def verdict_c4(m: dict) -> tuple[str, str]:
    o, a = m["proto_offdiag_cos_adaworld"], m["proto_match_acc_adaworld"]
    if o >= 0.50 and a <= 0.50:
        mapped = "supports"
    elif o < 0.30 and a >= 0.80:
        mapped = "contradicts"
    else:
        mapped = "inconclusive"
    ev = (f"proto_offdiag_cos_adaworld {o:.3f}, proto_match_acc_adaworld {a:.3f}; the criterion maps this to "
          f"'{mapped}', recorded as inconclusive by the plan's cap (released Retro-pretrained checkpoint on Atari "
          f"sprite controls, not the MiraData retrain on MIND camera controls: assumptions A1 and A5 broken on purpose)")
    return "inconclusive", ev


# ------------------------------------------------------------------ main

def parse_tolerances(plan: str) -> list[str]:
    return [l[2:].strip() for l in plan.splitlines() if l.startswith("- tolerance ")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tier2", action="store_true", help="tier 2: encode and probe runs/<id>/tier2/*.npz")
    ap.add_argument("--allow-non-cuda", action="store_true", help="full run off CUDA (exploratory debugging)")
    args = ap.parse_args()
    runs, exp_dir = Path(args.runs_dir), Path(args.exp_dir)

    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    prov = provenance(exp_dir)
    log("research", prov["sha"][:10], "dirty" if prov["dirty"] else "clean", prov["inputs"])
    if prov["dirty"]:
        log("dirty paths:", prov["dirty_lines"])

    # frames from run.sh --generate (made on the Mac with the shared ale_py; plan.md Method)
    import data
    frames_dir = runs / ("smoke" if args.smoke else "") / "frames"
    frames_info = {}
    for game in data.GAMES:
        path = data.frames_path(frames_dir, game)
        if not path.is_file():
            log(f"missing {path}: run ./run.sh --generate{' --smoke' if args.smoke else ''} first (needs ALE_PY_SITE)")
            return 2
        fm = data.frames_meta(path)
        if fm["inputs"] != prov["inputs"] or fm["dirty"]:
            msg = (f"{path.name} was generated from inputs {fm['inputs']} (dirty {fm['dirty']}), "
                   f"this run is {prov['inputs']}")
            if not (args.smoke or prov["dirty"]):
                log(msg + ": regenerate the frames at this commit")
                return 2
            log("warning:", msg)
        frames_info[game] = {"sha256": data.sha256(path), "ale_py": fm["ale_py"], "research": fm["research"],
                             "inputs_match": fm["inputs"] == prov["inputs"]}
        log("frames", game, frames_info[game])
    data.FRAMES_DIR = frames_dir

    from checks import run_all
    checks = run_all(log)

    import features as fx
    from analysis import FeatureAnalysis, Meta, make_resamples

    if args.smoke:
        device = torch.device("cpu")
        games = data.GAMES[:2]
        n_eps, steps = 2, 20
        out_dir = runs / "smoke"
        torch.set_num_threads(4)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda" and not args.allow_non_cuda:
            log("full run needs CUDA (plan: TheaterPC RTX 3080)")
            return 2
        games = data.GAMES
        n_eps, steps = 30, 200
        out_dir = exp_dir
    n_train = (2 * n_eps) // 3
    out_dir.mkdir(parents=True, exist_ok=True)
    log("device", device, "games", games, "episodes", n_eps, "steps", steps, "train episodes", n_train)

    # models
    if args.smoke:
        lam_cfg = dict(fx.lam_config(), lam_model_dim=64, lam_latent_dim=32, lam_enc_blocks=2, lam_dec_blocks=2,
                       lam_num_heads=4)
        lam = fx.build_lam(lam_cfg).eval().to(device)
        lam_info = {"random_init": True, "config": lam_cfg}
        vae, wan_info = None, None
    else:
        lam, lam_info = fx.load_released_lam(device)
        log("lam loaded", lam_info)
        vae, wan_info = fx.load_wan_vae(device)
        log("wan vae loaded", wan_info)

    if args.tier2:
        from tier2 import analyse as t2
        games2 = t2.load_games(runs / "tier2", args.smoke)
        if len(games2) < 2:
            log("tier 2 needs at least two games' frames in", runs / "tier2", "(run.sh --tier2-generate)")
            return 2
        t1_feats = (out_dir / "features.npz") if args.smoke else (runs / "features.npz")
        m2, p2 = t2.run(games2, lam, vae, device, t1_feats, 50 if args.smoke else N_BOOT, log)
        p2["code"] = {"research": prov["sha"], "dirty": prov["dirty"], "inputs": prov["inputs"]}
        t2.merge(out_dir, m2, p2)
        log(f"tier 2 done: {len(m2)} t2_ metrics merged into {out_dir / 'results.json'}")
        return 0

    # data and features, one episode at a time
    feats = {"adaworld": [], "adaworld_crop": [], "pixdiff": []}
    if vae is not None:
        feats["wanvae"] = []
    meta_rows = {"game": [], "ep": [], "y": [], "test": []}
    episodes_info = []
    recon_frames = []  # (game, first test episode's frames) for the load sanity check
    t_gen = t_lam = t_wan = 0.0
    for gi, game in enumerate(games):
        t = time.time()
        for epi in data.load_game(frames_dir, gi, n_eps, steps):
            t_gen += time.time() - t
            T = len(epi.labels)
            fr = epi.frames
            t = time.time()
            for mode, key in (("full", "adaworld"), ("crop", "adaworld_crop")):
                x = fx.preprocess(fr, mode, device)
                feats[key].append(fx.lam_z_mu(lam, fx.pairs_of(x)).cpu())
            t_lam += time.time() - t
            t = time.time()
            if vae is not None:
                x = fx.preprocess(fr, "full", device)
                feats["wanvae"].append(fx.wan_diff_features(fx.wan_means(vae, x)).cpu())
            t_wan += time.time() - t
            feats["pixdiff"].append(fx.pixdiff_features(fr, device).cpu())
            is_test = epi.episode >= n_train
            meta_rows["game"].append(np.full(T, gi))
            meta_rows["ep"].append(np.full(T, epi.episode))
            meta_rows["y"].append(epi.labels)
            meta_rows["test"].append(np.full(T, is_test))
            episodes_info.append({"game": game, "episode": epi.episode, "seed": epi.seed, "n_noop": epi.n_noop,
                                  "steps": T, "ended_early": epi.ended_early})
            if is_test and epi.episode == n_train:
                recon_frames.append(fr[: (256 // len(games)) + 1])
            t = time.time()
        log(f"{game}: {n_eps} episodes, load {t_gen:.0f}s, lam {t_lam:.0f}s, wan {t_wan:.0f}s")

    meta = Meta(*(np.concatenate(meta_rows[k]) for k in ("game", "ep", "y", "test")), len(games), list(games))
    X = {k: torch.cat(v).to(device) for k, v in feats.items()}
    np.savez_compressed(out_dir / "features.npz" if args.smoke else runs / "features.npz",
                        **{k: v.cpu().numpy() for k, v in X.items()},
                        game=meta.game, ep=meta.ep, y=meta.y, test=meta.test)
    log("features", {k: tuple(v.shape) for k, v in X.items()}, "label counts", np.bincount(meta.y).tolist())

    # load sanity (plan.md amendment 1): replacing every pair's latent with the vector 5 * sd(z_mu)
    # per dimension (sd over these pairs) must cost more than 1 dB of the decoder's frame t+1 PSNR.
    # The shuffle gain and the additive perturbation (z_mu + 5 * sd) are informational.
    pairs = torch.cat([fx.pairs_of(fx.preprocess(f, "full", device)) for f in recon_frames])
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(pairs.shape[0], generator=g)
    while (perm == torch.arange(len(perm))).any():
        perm = torch.randperm(pairs.shape[0], generator=g)
    z_all = fx.lam_z_mu(lam, pairs)
    sd5 = 5 * z_all.std(0)

    def recon(z=None):
        return torch.cat([fx.lam_recon_psnr(lam, pairs[i:i + 32], None if z is None else z[i:i + 32])
                          for i in range(0, len(pairs), 32)])

    own, shuf = recon(), recon(z_all[perm])
    rep, add = recon(sd5.expand_as(z_all).contiguous()), recon(z_all + sd5)
    gain = float(own.mean() - shuf.mean())
    cost = float(own.mean() - rep.mean())
    cost_add = float(own.mean() - add.mean())
    log(f"recon PSNR own {own.mean():.2f} dB, shuffled {shuf.mean():.2f} dB (gain {gain:.3f}), "
        f"5sd-replace {rep.mean():.2f} dB (cost {cost:.3f}), 5sd-add {add.mean():.2f} dB (cost {cost_add:.3f}) "
        f"on {len(pairs)} pairs")
    if not args.smoke and not cost > 1.0:
        log("load sanity failed: lam_sd5_replace_psnr_cost <= 1 dB")
        return 3

    # analysis
    rs = make_resamples(meta, N_BOOT if not args.smoke else 50, seed=0)
    metrics, details = {}, {"lambda": {}, "pairs": {}}
    move = meta.y % 3
    fire = meta.y // 3
    t = time.time()
    protos = {}
    for key, Xk in X.items():
        fa = FeatureAnalysis(Xk, meta, rs, log)
        full_set = key != "adaworld_crop"
        out = fa.probe_metrics(meta.y, 6, "f1", key, logo=full_set, shuffled=full_set)
        if full_set:
            out.update(fa.probe_metrics(move, 3, "move_f1", key))
            out.update(fa.probe_metrics(fire, 2, "fire_f1", key))
        out.update(fa.knn_metrics(key, 6))
        if full_set:
            pm, P = fa.proto_metrics(key, 6)
            out.update(pm)
            protos[key] = P
        for name, v in out.items():
            if name.startswith("pairs_"):
                details["pairs"][name[len("pairs_"):]] = v
            elif name.startswith("lambda_"):
                details["lambda"][name[len("lambda_"):]] = v
            else:
                metrics[name] = v
        log(f"analysis {key} done ({time.time() - t:.0f}s)")
    from analysis import Metric
    metrics["lam_recon_psnr_gain"] = Metric(gain, len(pairs))
    metrics["lam_sd5_replace_psnr_cost"] = Metric(cost, len(pairs))
    metrics["lam_sd5_add_psnr_cost"] = Metric(cost_add, len(pairs))
    metrics["episodes_ended_early"] = Metric(float(sum(e["ended_early"] for e in episodes_info)), len(episodes_info))

    values = {k: m.value for k, m in metrics.items()}
    exploratory = prov["dirty"] or args.smoke
    v3, e3 = verdict_c3(values)
    v4, e4 = verdict_c4(values)
    if exploratory:
        v3, e3 = "inconclusive", "exploratory (dirty tree or smoke), capped at inconclusive. " + e3
    verdicts = {CLAIMS[0]: {"verdict": v3, "evidence": e3}, CLAIMS[1]: {"verdict": v4, "evidence": e4}}
    log("verdicts", json.dumps(verdicts, indent=1))

    seeds = sorted({e["seed"] for e in episodes_info} | {0})
    wall = time.time() - T0
    results = {
        "schema": 1,
        "experiment": EXP_ID,
        "date": dt.date.today().isoformat(),
        "commits": [{"repo": "research", "sha": prov["sha"], "dirty": prov["dirty"]}],
        "inputs": prov["inputs"],
        "exploratory": exploratory,
        "tests": CLAIMS,
        "verdicts": verdicts,
        "metrics": {},
        "seeds": seeds,
        "wall_clock_s": round(wall, 1),
        "env": env_info(device),
        "provenance": {
            "adaworld": lam_info, "adaworld_code": "github.com/Little-Podi/AdaWorld@fe3701e607d025376b54aad28d04121f592ddbb3 (vendored)",
            "wan_vae": wan_info, "games": list(games), "episodes": n_eps, "steps": steps, "train_episodes": n_train,
            "n_boot": rs.n, "timing_s": {"load_frames": round(t_gen, 1), "adaworld": round(t_lam, 1),
                                         "wan": round(t_wan, 1)},
            "recon_psnr_own_db": float(own.mean()), "recon_psnr_shuffled_db": float(shuf.mean()),
            "recon_psnr_sd5_replace_db": float(rep.mean()), "recon_psnr_sd5_add_db": float(add.mean()),
            "gpu_sharing": "none (TheaterPC, no other GPU workload)" if not args.smoke else None,
        },
        "details": {**details, "episodes": episodes_info, "frames": frames_info, "checks": checks},
    }
    for k in sorted(metrics):
        m = metrics[k]
        entry = {"value": m.value, "unit": "dB" if k.startswith("lam_") else "1", "n": m.n}
        if m.boot is not None:
            entry["ci"] = m.ci()
        results["metrics"][k] = entry
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    import report
    plan = (exp_dir / "plan.md").read_text(encoding="utf-8")
    report.write_markdown(out_dir / "results.md", results, parse_tolerances(plan), checks)
    figdir = out_dir / "figures"
    figdir.mkdir(exist_ok=True)
    report.figures(figdir, results, protos.get("adaworld"), X["adaworld"].cpu().numpy(), meta)
    log(f"done, wall clock {wall:.0f}s; wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
