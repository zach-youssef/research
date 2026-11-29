"""Exploratory positive control for the failed load sanity gate (plan.md, Method, amendment 1).

Not part of the results: main.py never imports this. It asks whether the released LAM's latents
collapse on Atari frames because of the data (out of domain) or because of a bug in our port.

Measured, per preprocessing mode (full, crop), on console gameplay pairs (Airstriker-Genesis,
stable-retro's bundled ROM, frames made by tier2/generate.py at the 4-frame gap):
  own / shuffled PSNR and their gain   the load sanity gate's quantity
  zero-z, 5sd-replace, 5sd-add PSNR    z replaced by 0; z replaced by 5 * sd(z_mu) per dimension
                                       (the definition of the first diagnostic); z_mu + 5 * sd(z_mu)
  copy-frame PSNR                      frame t as the prediction of t+1
  z_std                                mean over dimensions of z_mu's std across pairs
  the same own / shuffled / z_std with the channels reversed (RGB -> BGR)
and a synthetic-motion probe on Airstriker and on each Atari game: K real frames, each paired with
itself shifted 8 native pixels in each of 4 directions (np.roll), plus the identity pair. It
also runs on an untrained LAM of the released config as a reference. It
reports leave-one-frame-out nearest-centroid direction accuracy (chance 0.25) and the ratio of the
mean distance between direction centroids to the mean within-direction spread.

Usage (from the experiment directory, with the tier-1 venv):
  python -I -B src/diagnostics/control.py --npz <Airstriker-Genesis-v0.npz> --out <json> [--smoke]
--smoke uses the random-init small LAM of main.py --smoke, on CPU, to test the code path only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data  # noqa: E402
import features as fx  # noqa: E402

SHIFT = 8
DIRS = {"up": (-SHIFT, 0), "down": (SHIFT, 0), "left": (0, -SHIFT), "right": (0, SHIFT)}


def derangement(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    while (perm == torch.arange(n)).any():
        perm = torch.randperm(n, generator=g)
    return perm


def psnr(lam, pairs, z=None, bs=16):
    return torch.cat([fx.lam_recon_psnr(lam, pairs[i:i + bs], None if z is None else z[i:i + bs])
                      for i in range(0, len(pairs), bs)]).cpu()


def recon_block(lam, pairs) -> dict:
    z = fx.lam_z_mu(lam, pairs, batch=16).cpu()
    sd = z.std(0)
    perm = derangement(len(pairs))
    own, shuf = psnr(lam, pairs), psnr(lam, pairs, z[perm])
    out = {"n": len(pairs), "own": own.mean().item(), "shuffled": shuf.mean().item(),
           "gain": (own - shuf).mean().item(),
           "zero_z": psnr(lam, pairs, torch.zeros_like(z)).mean().item(),
           "sd5_replace": psnr(lam, pairs, (5 * sd).expand_as(z).contiguous()).mean().item(),
           "sd5_add": psnr(lam, pairs, z + 5 * sd).mean().item(),
           "z_std": sd.mean().item(), "z_norm": z.norm(dim=1).mean().item()}
    mse = ((pairs[:, 1] - pairs[:, 0]).float() ** 2).flatten(1).mean(1).cpu()
    out["copy_frame"] = (10 * torch.log10(1 / mse.clamp_min(1e-12))).clamp(max=60).mean().item()
    out["cost_sd5_replace"] = out["own"] - out["sd5_replace"]
    out["cost_sd5_add"] = out["own"] - out["sd5_add"]
    return out


def shift_probe(lam, frames: np.ndarray, mode: str, device, k: int) -> dict:
    idx = np.linspace(0, len(frames) - 1, k).round().astype(int)
    a, b, lab, grp = [], [], [], []
    for j, i in enumerate(idx):
        f = frames[i]
        for d, (dy, dx) in enumerate([(0, 0)] + list(DIRS.values())):
            a.append(f)
            b.append(np.roll(f, (dy, dx), axis=(0, 1)))
            lab.append(d)
            grp.append(j)
    pa, pb = fx.preprocess(np.stack(a), mode, device), fx.preprocess(np.stack(b), mode, device)
    z = fx.lam_z_mu(lam, torch.stack([pa, pb], 1), batch=16).cpu().numpy().astype(np.float64)
    lab, grp = np.array(lab), np.array(grp)
    mv = lab > 0
    zm, lm, gm = z[mv], lab[mv], grp[mv]
    hits = 0
    for j in range(k):  # leave one source frame out
        tr, te = gm != j, gm == j
        cents = np.stack([zm[tr & (lm == d)].mean(0) for d in range(1, 5)])
        pred = 1 + np.argmin(((zm[te][:, None] - cents[None]) ** 2).sum(-1), 1)
        hits += int((pred == lm[te]).sum())
    cents = np.stack([zm[lm == d].mean(0) for d in range(1, 5)])
    between = np.mean([np.linalg.norm(cents[i] - cents[j]) for i in range(4) for j in range(i + 1, 4)])
    within = np.mean([np.linalg.norm(zm[lm == d] - cents[d - 1], axis=1).mean() for d in range(1, 5)])
    ident = z[~mv]
    return {"k": k, "dir_acc": hits / mv.sum(), "between_over_within": between / max(within, 1e-12),
            "shift_vs_identity": float(np.linalg.norm(zm.mean(0) - ident.mean(0))),
            "z_std_moving": float(zm.std(0).mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    device = torch.device("cpu")
    t0 = time.time()
    if args.smoke:
        cfg = dict(fx.lam_config(), lam_model_dim=64, lam_latent_dim=32, lam_enc_blocks=2, lam_dec_blocks=2,
                   lam_num_heads=4)
        lam, info = fx.build_lam(cfg).eval(), {"random_init": True}
        args.pairs, args.k, atari_steps = 8, 3, 10
    else:
        lam, info = fx.load_released_lam(device)
        atari_steps = 60
    log = lambda *m: print(f"[{time.time() - t0:7.1f}s]", *m, flush=True)  # noqa: E731
    log("lam", info)

    d = np.load(args.npz)
    eps = sorted(k for k in d.files if k.startswith("frames_"))
    per = args.pairs // len(eps)
    air = np.concatenate([d[e][: per + 1] for e in eps])
    res = {"lam": info, "source": str(args.npz.name), "shift_px": SHIFT, "recon": {}, "shift": {}}
    for mode in ("full", "crop"):
        x = torch.cat([fx.pairs_of(fx.preprocess(d[e][: per + 1], mode, device)) for e in eps])
        r = recon_block(lam, x)
        rb = recon_block(lam, x.flip(-1))
        r.update({f"bgr_{k}": rb[k] for k in ("own", "shuffled", "gain", "z_std")})
        res["recon"][f"Airstriker/{mode}"] = r
        log(f"Airstriker {mode}", json.dumps({k: round(v, 3) for k, v in r.items()}))
        s = shift_probe(lam, air, mode, device, args.k)
        res["shift"][f"Airstriker/{mode}"] = s
        log(f"shift Airstriker {mode}", json.dumps({k: round(float(v), 3) for k, v in s.items()}))
    for gi, game in enumerate(data.GAMES[:2] if args.smoke else data.GAMES):
        env = data.make_env(game)
        epi = data.generate_episode(env, data.action_map(data.game_meanings(game)), gi, 20, atari_steps)
        env.close()
        s = shift_probe(lam, epi.frames, "full", device, args.k)
        res["shift"][f"{game}/full"] = s
        log(f"shift {game} full", json.dumps({k: round(float(v), 3) for k, v in s.items()}))
    # reference: the same probe with an untrained LAM of the released config (seed 0), since even
    # random features can separate whole-frame shifts
    torch.manual_seed(0)
    rnd = fx.build_lam(None if not args.smoke else cfg).eval()
    for mode in ("full", "crop"):
        s = shift_probe(rnd, air, mode, device, args.k)
        res["shift"][f"Airstriker/{mode}/random_init"] = s
        log(f"shift Airstriker {mode} random-init", json.dumps({k: round(float(v), 3) for k, v in s.items()}))
    res["wall_clock_s"] = time.time() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    log("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
