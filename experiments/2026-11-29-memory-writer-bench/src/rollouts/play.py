"""Play one R0 history and record it: the episode loop of `gth evaluate` on `RetroEnv` with
`Record`, for the harness's public Python API (run under the harness's Python).

Why not `gth evaluate`: at harness 065b9fe its protocol check reads a top-level ``sha1`` from
the game's content, which multi-member zips (every arcade board, gunbird and s1945 included)
don't have, so it raises KeyError before playing. This loop is evaluate's (docs/evaluation.md,
"Running an evaluation"): one env per history, ``later_episodes`` reload, no sticky actions,
no no-ops, the policy's chunks played one per frame, and `episodes.jsonl` rows with evaluate's
fields. One difference: the episode ends `GAME_OVER_TAIL` frames after ``lives`` reaches 0,
not on that frame; ``frames`` excludes that tail (``tail_frames``). It writes nothing the
harness's results schema checks (no `run.json`). ``--first-attempt a`` numbers the episodes
from ``a`` (the policies' seeds follow it): the driver's top-up attempts.

Usage (from ``src/``):
    PYTHONPATH=. uv run --project HARNESS python -m rollouts.play --data HARNESS/data \\
        --rom-dir ~/roms --games-dir G --game gunbird --history 0 --policy scripted \\
        --attempts 8 [--first-attempt 0] --max-frames 36000 --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from rollouts import policy as policies  # noqa: E402

POLICIES = {"scripted": policies.ScriptedPolicy, "random": policies.RandomPolicy}
GAME_OVER_TAIL = 60
"""Neutral frames played after ``lives`` reaches 0 before the episode ends (the generated
config's terminate is ``"0"``), so the shard keeps lives-0 samples for `extract.r0`'s attempt
end even though the export drops each recording's last frame."""


def _no_reward(previous: Any, current: Any) -> float:
    return 0.0


def run_episode(env: Any, pol: Any, obs: Any, info: Dict[str, Any],
                tail_frames: int = GAME_OVER_TAIL) -> Dict[str, Any]:
    """Plays one episode from a reset's ``(obs, info)``: the policy's chunks one per frame until
    ``lives`` is 0 after at least one step, then ``tail_frames`` neutral frames, or until the
    env truncates (the frame cap; then the tail is cut short). Returns the last ``info``,
    ``steps``, ``terminated``, ``truncated`` and ``tail`` (the tail frames played)."""
    pending: List[int] = []
    steps = 0
    terminated = truncated = False
    tail = -1                              # frames left after the game over
    played_tail = 0
    while not (terminated or truncated):
        if tail == 0:
            terminated = True
            break
        if tail > 0:
            tail -= 1
            obs, _, _, truncated, info = env.step(0)
            steps += 1
            played_tail += 1
            continue
        if info["ram"]["lives"] == 0 and steps > 0:
            tail = tail_frames
            continue
        if not pending:
            chosen = pol.act(obs[None])
            pending = [int(chosen)] if np.isscalar(chosen) else [int(a) for a in chosen]
        obs, _, _, truncated, info = env.step(pending.pop(0))
        steps += 1
    return {"info": info, "steps": steps, "terminated": bool(terminated),
            "truncated": bool(truncated), "tail": played_tail}


def play(*, data: str, rom_dir: str, games_dir: str, game: str, history: int, kind: str,
         attempts: int, max_frames: int, out: str, license: str, checks_every: int,
         first_attempt: int = 0) -> List[Dict[str, Any]]:
    from gtharness.env import RetroEnv
    from gtharness.policies import GameInfo
    from gtharness.record import Record

    pol = POLICIES[kind](policy_seed=history, first_attempt=first_attempt)
    record = Record(directory=os.path.join(out, "recordings"), recorder="scripted",
                    player="%s seed=%d" % (pol.id, history), license=license,
                    checks_every=checks_every)
    env = RetroEnv.from_game(
        game, data, frameskip=1, obs_size=policies.OBS_SIZE, action_format="flat",
        reward=_no_reward, sticky_prob=0.0, max_episode_frames=max_frames, noop_max=0,
        later_episodes="reload", rom_dir=rom_dir, games_dir=games_dir, interpolation="area",
        maxpool=False, grayscale=False, record=record)
    config = env.config
    script_frames = sum(frames for _, frames in config.reset_inputs or [])
    info_game = GameInfo(game, config.n_actions, None, tuple(config.mapped_slots))
    rows: List[Dict[str, Any]] = []
    try:
        for i in range(attempts):
            episode = first_attempt + i
            t0 = time.time()
            obs, info = env.reset(seed=0 if i == 0 else None)
            pol.reset(None, info_game)
            start_score = info["ram"]["score"]
            ep = run_episode(env, pol, obs, info)
            info = ep["info"]
            rows.append({"game": game, "history": history, "policy_id": pol.id,
                         "episode": episode,
                         "score": info["ram"]["score"] - start_score,
                         "frames": info["episode_frame"] - script_frames - ep["tail"],
                         "tail_frames": ep["tail"], "steps": ep["steps"],
                         "terminated": ep["terminated"], "truncated": ep["truncated"],
                         "wall_s": round(time.time() - t0, 1)})
            print("%s h%d attempt %d: %d frames, score %d, %s" % (
                game, history, episode, rows[-1]["frames"], rows[-1]["score"],
                "game over" if ep["terminated"] else "cut at the cap"), flush=True)
    finally:
        env.close()
    for row, path in zip(rows, env.recordings):
        row["recording"] = os.path.relpath(str(path), out)
    if len(env.recordings) != len(rows):
        raise RuntimeError("%d recordings for %d episodes" % (len(env.recordings), len(rows)))
    with open(os.path.join(out, "episodes.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return rows


def main(argv: List[str] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("data", "rom-dir", "games-dir", "game", "out"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--history", type=int, required=True)
    ap.add_argument("--policy", choices=sorted(POLICIES), required=True)
    ap.add_argument("--attempts", type=int, required=True)
    ap.add_argument("--first-attempt", type=int, default=0)
    ap.add_argument("--max-frames", type=int, required=True)
    ap.add_argument("--license", default="CC-BY-NC-4.0")
    ap.add_argument("--checks-every", type=int, default=600)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    play(data=a.data, rom_dir=a.rom_dir, games_dir=a.games_dir, game=a.game,
         history=a.history, kind=a.policy, attempts=a.attempts, max_frames=a.max_frames,
         out=a.out, license=a.license, checks_every=a.checks_every,
         first_attempt=a.first_attempt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
