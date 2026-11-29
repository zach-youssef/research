"""Tier 2 frame generation (plan.md "Tier 2"): runs in the stable-retro venv on macOS/Linux, CPU.

  run.sh --tier2-import <folder>   hash the user's dumps, import the ones matching roms.json
  run.sh --tier2-generate [--games A,B]   30 episodes x 200 steps per available game -> runs/<id>/tier2/<game>.npz

Episodes: reset to the integration's default state, 0-30 random no-op steps (unrecorded), then
200 recorded steps of 4 emulator frames each with the action held. Movement label in
{0 none, 1 up, 2 down, 3 left, 4 right}, uniform; every other non-system button pressed with
probability 0.5, unlabelled. Seeds s = 1000 * (10 + g) + e (g = index in roms.json's games list,
alternates after it), also seeding the policy's numpy Generator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import stable_retro

HERE = Path(__file__).resolve().parent
FRAME_GAP = 4
N_EPISODES, STEPS, MAX_NOOP = 30, 200, 30
MOVES = ["none", "UP", "DOWN", "LEFT", "RIGHT"]
SYSTEM = {None, "START", "SELECT", "MODE"}
ROM_SUFFIXES = {".md", ".bin", ".gen", ".smd", ".sms", ".nes"}


def catalog() -> list[dict]:
    c = json.loads((HERE / "roms.json").read_text(encoding="utf-8"))
    return c["games"] + c["alternates"]


def sha1(path: Path) -> str:
    """SHA-1 as stable-retro computes it: an iNES file's 16-byte header is left out."""
    data = path.read_bytes()
    if path.suffix.lower() == ".nes" and data[:4] == b"NES\x1a":
        data = data[16:]
    return hashlib.sha1(data).hexdigest()


def installed(integration: str) -> bool:
    try:
        stable_retro.data.get_romfile_path(integration)
        return True
    except FileNotFoundError:
        return False


def do_import(folder: Path) -> int:
    if not folder.is_dir():
        print(f"not a folder: {folder}", file=sys.stderr)
        return 2
    want = {g["sha1"]: g for g in catalog()}
    found = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in ROM_SUFFIXES:
            h = sha1(p)
            if h in want:
                found[want[h]["integration"]] = p
            print(f"{p.name}: sha1 {h} -> {want[h]['integration'] if h in want else 'no match'}")
    if found:
        # stable-retro's own importer copies each dump whose hash matches an integration
        subprocess.run([sys.executable, "-I", "-m", "stable_retro.import", str(folder)], check=True)
    for g in catalog():
        print(f"{g['integration']:28s} {'installed' if installed(g['integration']) else 'missing'}")
    return 0


def episode(env, buttons: list, ep_seed: int, steps: int):
    rng = np.random.default_rng(ep_seed)
    env.reset(seed=ep_seed)
    idx = {b: i for i, b in enumerate(buttons)}
    extra = [i for i, b in enumerate(buttons) if b not in SYSTEM and b not in MOVES]
    noop = np.zeros(len(buttons), np.int8)

    def act(a):
        obs = None
        for _ in range(FRAME_GAP):
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                return obs, True
        return obs, False

    n_noop = int(rng.integers(0, MAX_NOOP + 1))
    obs = None
    for _ in range(n_noop):
        obs, done = act(noop)
        if done:
            raise RuntimeError("game over during the no-op prefix")
    if obs is None:
        obs = env.get_screen()
    frames, labels, ended = [obs.copy()], [], False
    for _ in range(steps):
        mv = int(rng.integers(0, len(MOVES)))
        a = noop.copy()
        if mv:
            a[idx[MOVES[mv]]] = 1
        a[extra] = (rng.uniform(size=len(extra)) < 0.5).astype(np.int8)
        obs, done = act(a)
        frames.append(obs.copy())
        labels.append(mv)
        if done:
            ended = True
            break
    return np.stack(frames), np.array(labels, np.int8), n_noop, ended


def do_generate(runs: Path, games: list[str] | None, n_eps: int, steps: int) -> int:
    out = runs / "tier2"
    out.mkdir(parents=True, exist_ok=True)
    cat = catalog()
    todo = [(gi, g) for gi, g in enumerate(cat) if (games is None and installed(g["integration"]))
            or (games is not None and g["integration"] in games)]
    extra = [] if games is None else [g for g in games if g not in {c["integration"] for c in cat}]
    for k, name in enumerate(extra):  # e.g. the bundled Airstriker-Genesis-v0, to test the pipeline
        todo.append((len(cat) + k, {"integration": name, "state": None, "scroll": "test", "platform": name.split("-")[1]}))
    if not todo:
        print("no tier-2 ROMs installed; run.sh --tier2-import <folder> first", file=sys.stderr)
        return 2
    for gi, g in todo:
        name = g["integration"]
        state = g["state"] if g["state"] else stable_retro.State.DEFAULT
        env = stable_retro.make(name, state=state, use_restricted_actions=stable_retro.Actions.ALL, render_mode=None)
        arrays, info = {}, []
        for e in range(n_eps):
            s = 1000 * (10 + gi) + e
            fr, lab, n_noop, ended = episode(env, env.buttons, s, steps)
            arrays[f"frames_{e:02d}"] = fr
            arrays[f"labels_{e:02d}"] = lab
            info.append({"episode": e, "seed": s, "n_noop": n_noop, "steps": int(len(lab)), "ended_early": ended})
        env.close()
        meta = {"integration": name, "state": str(g["state"]), "scroll": g["scroll"], "platform": g["platform"],
                "buttons": [str(b) for b in env.buttons], "frame_gap": FRAME_GAP, "episodes": info,
                "stable_retro": stable_retro.__version__ if hasattr(stable_retro, "__version__") else "1.0.1"}
        path = out / f"{name}.npz"
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)
        print(f"{name}: {n_eps} episodes, {sum(i['steps'] for i in info)} steps, "
              f"{sum(i['ended_early'] for i in info)} ended early -> {path} ({path.stat().st_size >> 20} MB)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--tier2-import", type=Path)
    ap.add_argument("--tier2-generate", action="store_true")
    ap.add_argument("--games", help="comma-separated integrations (default: every installed one in roms.json)")
    ap.add_argument("--episodes", type=int, default=N_EPISODES)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    if a.tier2_import:
        return do_import(a.tier2_import)
    return do_generate(Path(a.runs_dir), a.games.split(",") if a.games else None, a.episodes, a.steps)


if __name__ == "__main__":
    sys.exit(main())
