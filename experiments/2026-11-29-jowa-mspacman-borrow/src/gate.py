"""The load gate and the model diagnostics (gthbaselines' venv; plan.md, "Correctness checks"
and "Reported, not in a rule").

    python src/launch.py --lib lib gate --stage gate --frames F.npy --size S --device D --out J
    python src/launch.py --lib lib gate --stage mspacman --frames F.npy --size S --device D --out J

``--stage gate`` (before any arm): loads JOWA through `JowaPolicy` as the arms do, measures the
tokenizer's reconstruction ratio (MSE over the frame's pixel variance, averaged over frames;
a frame of zero variance is left out and counted) on 64 atari-seaquest frames
(``recon_ratio_seaquest``, must be < 0.1) and on as many frames of uniform noise (must be
> 0.5), and the task-embedding tables' rows for MsPacman and Berzerk against the 15
pretraining games' (upstream's eval/JOWA_150M_raw_scores.json keys): L2 norms, and each row's
nearest pretraining row by cosine. Exits 3 when the gate fails. ``--stage mspacman``: the same
ratio on arm R's first 64 MsPacman frames (``recon_ratio_ms_pacman``), no threshold.
"""

import argparse
import json
import os
import sys

import numpy as np

from config import (JOWA_DIR, NOISE_SEED, POLICY_SEED, RECON_FRAMES, context_steps,
                    jowa_kwargs)

GATE_MAX = 0.1
NOISE_MIN = 0.5


def load(size, device):
    from logged_jowa import LoggedJowaPolicy

    kwargs = jowa_kwargs("berzerk_full18", size, device, context_steps())
    return LoggedJowaPolicy(policy_seed=POLICY_SEED, **kwargs)


def recon_ratio(policy, frames):
    import torch

    tok = policy._agent.tokenizer
    dev = policy._device
    ratios, flat = [], 0
    with torch.no_grad():
        for frame in frames:
            x = torch.from_numpy(np.ascontiguousarray(frame)).to(dev, torch.float32).div(255)
            x = x.view(1, 1, 84, 84)
            enc = tok.encode(x, should_preprocess=True)
            rec = tok.decode(enc.z_quantized, should_postprocess=True).clamp(0, 1)
            var = float(x.var(unbiased=False))
            if var == 0.0:
                flat += 1
                continue
            ratios.append(float(((rec - x) ** 2).mean()) / var)
    if not ratios:
        raise SystemExit("every frame has zero variance")
    return {"ratio": float(np.mean(ratios)), "frames": len(ratios), "flat_frames": flat,
            "ratio_min": float(np.min(ratios)), "ratio_max": float(np.max(ratios))}


def embedding_rows(policy):
    from action_tokenizer import GAME_NAMES  # on sys.path once JowaPolicy installed upstream

    with open(os.path.join(JOWA_DIR, "eval", "JOWA_150M_raw_scores.json"),
              encoding="utf-8") as f:
        pretrain = sorted(json.load(f))
    assert len(pretrain) == 15, pretrain
    out = {"pretraining_games": pretrain, "tables": {}}
    model = policy._agent.jowa_model
    for t, name in enumerate(("act_tokens", "obs_tokens")):
        w = model.task_emb.embedding_tables[t].weight.detach().cpu().double().numpy()
        norms = np.linalg.norm(w, axis=1)
        unit = w / norms[:, None]
        pre = [GAME_NAMES.index(g) for g in pretrain]
        others = [i for i in range(len(GAME_NAMES)) if i not in pre]
        table = {
            "pretraining_norm_mean": float(norms[pre].mean()),
            "pretraining_norm_min": float(norms[pre].min()),
            "pretraining_norm_max": float(norms[pre].max()),
            "untrained_rows_norm_mean": float(norms[others].mean()),
            "rows": {},
        }
        for g in ("MsPacman", "Berzerk"):
            i = GAME_NAMES.index(g)
            cos = {p: float(unit[i] @ unit[GAME_NAMES.index(p)]) for p in pretrain if p != g}
            best = max(cos, key=cos.get)
            table["rows"][g] = {"norm": float(norms[i]), "nearest_pretraining": best,
                                "nearest_cosine": cos[best],
                                "pretrained": g in pretrain}
        out["tables"][name] = table
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("gate", "mspacman"), required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--size", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frames = np.load(a.frames)
    if frames.shape != (RECON_FRAMES, 84, 84) or frames.dtype != np.uint8:
        raise SystemExit("%s: frames are %s%s, not uint8(%d, 84, 84)"
                         % (a.frames, frames.dtype, frames.shape, RECON_FRAMES))
    policy = load(a.size, a.device)
    if a.stage == "gate":
        game = recon_ratio(policy, frames)
        noise = np.random.default_rng(NOISE_SEED).integers(0, 256, frames.shape, dtype=np.uint8)
        noisy = recon_ratio(policy, noise)
        result = {"recon_seaquest": game, "recon_noise": noisy, "embedding": embedding_rows(policy),
                  "gate_passed": game["ratio"] < GATE_MAX and noisy["ratio"] > NOISE_MIN,
                  "gate_max": GATE_MAX, "noise_min": NOISE_MIN}
    else:
        result = {"recon_ms_pacman": recon_ratio(policy, frames)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, sort_keys=True)
    if a.stage == "gate":
        print("load gate: recon_ratio_seaquest %.4f (< %g), noise %.4f (> %g): %s" % (
            game["ratio"], GATE_MAX, noisy["ratio"], NOISE_MIN,
            "pass" if result["gate_passed"] else "FAIL"))
        return 0 if result["gate_passed"] else 3
    print("recon_ratio_ms_pacman %.4f" % result["recon_ms_pacman"]["ratio"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
