"""Tier-1 ALE frame generation (plan.md, Method, "Frame generation on the Mac").

  run.sh --generate [--smoke]

Imports ale_py from the shared install named by ALE_PY_SITE (never installed into a venv here,
since its wheel ships the Atari ROMs), plays the plan's episodes and writes, per game,
<runs>/frames/<Game>.npz (smoke: <runs>/smoke/frames/): frames_<e> (T+1, 210, 160, 3) uint8 and
labels_<e> (T,) per episode, seeds, n_noop, ended, and a JSON `meta` with the ALE action
meanings, the episode settings and the code's `inputs` fingerprint, which the full run checks.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.dont_write_bytecode = True

ALE_PY_VERSION = "0.12.1"


def import_ale():
    site = os.environ.get("ALE_PY_SITE")
    if not site:
        raise SystemExit("ALE_PY_SITE must name the site-packages directory of the shared ale-py "
                         f"{ALE_PY_VERSION} install (never pip-install ale-py into this venv)")
    sys.path.append(site)  # appended: the venv's own numpy and gymnasium win
    import ale_py
    if ale_py.__version__ != ALE_PY_VERSION:
        raise SystemExit(f"ale_py {ale_py.__version__} at {ale_py.__file__}, need {ALE_PY_VERSION}")
    return ale_py


def settings(smoke: bool) -> dict:
    """The plan's episode settings (smoke: the small set main.py --smoke reads; all four games, so the
    Z3 check sees every game's action meanings)."""
    import data
    if smoke:
        return {"games": data.GAMES, "n_eps": 2, "steps": 20}
    return {"games": data.GAMES, "n_eps": 30, "steps": 200}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    import numpy as np

    import data
    from prov import provenance

    ale_py = import_ale()
    prov = provenance(Path(args.exp_dir))
    cfg = settings(args.smoke)
    out = Path(args.runs_dir) / ("smoke" if args.smoke else "") / "frames"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"ale_py {ale_py.__version__}, research {prov['sha'][:10]} {'dirty' if prov['dirty'] else 'clean'}, "
          f"inputs {prov['inputs']}", flush=True)
    for gi, game in enumerate(cfg["games"]):
        arrays, seeds, n_noop, ended = {}, [], [], []
        for epi in data.generate_game(gi, cfg["n_eps"], cfg["steps"]):
            arrays[f"frames_{epi.episode}"] = epi.frames
            arrays[f"labels_{epi.episode}"] = epi.labels
            seeds.append(epi.seed)
            n_noop.append(epi.n_noop)
            ended.append(epi.ended_early)
        meta = {"game": game, "game_index": gi, "meanings": data.game_meanings(game),
                "n_eps": cfg["n_eps"], "steps": cfg["steps"], "ale_py": ale_py.__version__,
                "research": prov["sha"], "dirty": prov["dirty"], "inputs": prov["inputs"]}
        path = out / f"{game}.npz"
        np.savez_compressed(path, **arrays, seeds=np.asarray(seeds), n_noop=np.asarray(n_noop),
                            ended=np.asarray(ended), meta=np.asarray(json.dumps(meta)))
        print(f"{game}: {cfg['n_eps']} episodes -> {path} ({path.stat().st_size / 1e6:.1f} MB, "
              f"{time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
