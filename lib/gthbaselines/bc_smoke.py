"""The BC-CNN's testcore run: record a scripted expert, train on its shard, play it with
``gth evaluate``, and measure training samples per second (the X2 calibration).

    python -m gthbaselines.bc_smoke --out DIR --core-path LIB --device mps --torsos nature impala \\
        --record-steps 2000 --train-steps 300 --batch-size 64 --threads 1 --eval-steps 200

The expert (`Expert`) moves the test core's white square right, holding ``bomb``, for 8
steps, then left for as many, and repeats (docs/libretro.md in the harness, "Test core": the
d-pad moves the square, held buttons light cells of the top strip). It never holds ``shot``:
the test core scores while A (``shot``) is held, and its episode ends at a score of 20, so an
expert that never scores plays until the protocol's cap. Its action is a function
of the square's position and the way it last moved, both visible in a stack of 2 or more
frames, so a CNN can clone it. It tracks the square from the actions played: it reads
neither RAM nor frames.

Observations are the Atari presets' (84x84 gray, max-pooled, frame skip 4) and the policy
plays the ``harness`` action set with the game's mask. It writes DIR/data (the test core's
files), DIR/recordings, DIR/shards, DIR/<torso>/ (each training run), DIR/protocol.toml and
DIR/eval-<torso> (the runs), and prints one JSON line per torso: training samples/s, the final
loss and accuracy, the closed-loop agreement with the expert and the evaluation's policy ms
per step. It exits 1 when a torso's agreement is below `MIN_AGREEMENT`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any

from gthbaselines.jowa_smoke import write_testcore_data

FRAMESKIP = 4
OBS_SIZE = (84, 84)
LOW, HIGH = 152, 280
"""The square's sweep, in core pixels: it starts at x = 152 (docs/libretro.md) and the core
moves it 4 pixels a frame (games/testcore/game.toml's ``gth_testcore_step``), 16 a step, so a
sweep is 8 steps and never reaches the screen's edge."""
PIXELS_PER_STEP = 4 * FRAMESKIP
RIGHT_BOMB = 3 * 16 + 2  # direction 3 (right), bomb (bit 1)
LEFT = 7 * 16  # direction 7 (left), no button
MIN_AGREEMENT = 0.95
"""The closed-loop agreement a clone must reach: the smoke fails below it."""
MAPPED_SLOTS = ("shot", "bomb", "aux1", "aux2")  # games/testcore/game.toml maps all four


class Expert:
    """The scripted expert: right (holding ``bomb``) until the square reaches ``HIGH``, then
    left until it is back at ``LOW``, and again. It tracks the square from the actions
    played (by it or by a policy it labels), never from RAM or frames."""

    def __init__(self) -> None:
        self.x, self.right = LOW, True

    def action(self) -> int:
        if self.right and self.x >= HIGH:
            self.right = False
        elif not self.right and self.x <= LOW:
            self.right = True
        return RIGHT_BOMB if self.right else LEFT

    def played(self, action: int) -> None:
        direction = action // 16
        if direction in (2, 3, 4):
            self.x += PIXELS_PER_STEP
        elif direction in (6, 7, 8):
            self.x -= PIXELS_PER_STEP
        self.x = min(max(self.x, 0), 320 - 16)


def env_kwargs() -> dict[str, Any]:
    """`RetroEnv.from_game`'s settings for the recordings and the closed-loop check."""
    from gtharness.rewards import score_delta

    return {
        "frameskip": FRAMESKIP,
        "obs_size": OBS_SIZE,
        "action_format": "flat",
        "reward": score_delta,
        "sticky_prob": 0.0,
        "max_episode_frames": None,
        "noop_max": 0,
        "later_episodes": "reload",  # one episode: a reload or a chain alike
        "maxpool": True,
        "grayscale": True,
    }


def record_expert(
    data: Path,
    core_path: Path,
    out: Path,
    steps: int,
    chunk_samples: int,
    orientation: int | str,
    interpolation: str,
) -> Path:
    """Records ``steps`` expert steps on the test core and exports them as one shard (under
    ``out/recordings`` and ``out/shards``), rotated by ``orientation`` (`ShardOptions`: degrees
    or "game") and resized with ``interpolation``; returns the shard. GTH_ROM_DIR must name the
    test core's ROM directory (`write_testcore_data`)."""
    from gtharness.env import RetroEnv
    from gtharness.record import Record
    from gtharness.shards import ShardOptions, export_shards

    env = RetroEnv.from_game(
        "testcore",
        data,
        core_path=core_path,
        record=Record(
            directory=out / "recordings",
            recorder="scripted",
            player="bc-smoke expert",
            license="CC0-1.0",
            checks_every=600,
        ),
        **env_kwargs(),
    )
    try:
        env.reset()
        expert = Expert()
        for _ in range(steps):
            action = expert.action()
            env.step(action)
            expert.played(action)
    finally:
        env.close()
    (recording,) = env.recordings
    options = ShardOptions(
        obs_size=OBS_SIZE,
        crop="game",
        orientation=orientation,
        frameskip="recorded",
        filter="all",
        chunk_samples=chunk_samples,
        interpolation=interpolation,
        maxpool=True,
        grayscale=True,
        sprites=False,
        sprite_masks=False,
    )
    (result,) = export_shards(
        [recording], out / "shards", data, options, jobs=1, core_path=core_path
    )
    if result.error is not None:
        raise RuntimeError(f"shard export failed: {result.error}")
    return Path(result.shard)


def agreement(policy, data: Path, core_path: Path, steps: int) -> float:
    """The fraction of ``steps`` closed-loop steps on which ``policy`` (reset with seed 0)
    plays the expert's action: the policy drives the env, with its frame stack padded at the
    start as the runner pads it, and the `Expert`, following the policy's actions, labels
    each step."""
    import numpy as np
    from gtharness.env import RetroEnv
    from gtharness.policies import GameInfo

    k = policy.obs_requirements.frame_stack
    env = RetroEnv.from_game("testcore", data, core_path=core_path, **env_kwargs())
    try:
        game = GameInfo("testcore", env.config.n_actions, None, tuple(env.config.mapped_slots))
        policy.reset(0, game)
        obs, _ = env.reset()
        stack = [obs] * k
        same, expert = 0, Expert()
        for _ in range(steps):
            action = int(policy.act(np.stack(stack)))
            same += action == expert.action()
            expert.played(action)
            obs, *_ = env.step(action)
            stack = [*stack[1:], obs]
    finally:
        env.close()
    return same / steps


def smoke_protocol(steps: int) -> str:
    """jowa2025-v2 on the test core with the harness action set, capped at ``steps`` agent steps
    (canonical text): the observations the shards have, 4 frames stacked."""
    from gtharness.protocol import PROTOCOLS_DIR, load

    base = load(PROTOCOLS_DIR / "jowa2025-v2.toml")
    protocol = dataclasses.replace(
        base,
        games=("testcore",),
        action_set="harness",
        max_episode_frames=steps * FRAMESKIP,
        episodes_per_seed=1,
    )
    return protocol.expand().text


def evaluate(
    out: Path,
    data: Path,
    core_path: Path,
    checkpoint: Path,
    device: str,
    threads: int,
    protocol: Path,
) -> dict[str, Any]:
    """Plays the checkpoint under ``protocol`` with ``gth evaluate``; returns its one episode
    and the run's ``policy_ms_per_step``."""
    from gtharness.cli import main as gth
    from gtharness.evaluate import check_results

    kwargs = {
        "checkpoints": {"0": str(checkpoint)},
        "action_set": "harness",
        "mask": "game",
        "sampling": "greedy",
        "device": device,
        "threads": threads,
    }
    status = gth(
        [
            "evaluate", str(data),
            "--protocol", str(protocol),
            "--policy", "gthbaselines.bc_cnn:BcCnnPolicy",
            "--policy-kwargs", json.dumps(kwargs),
            "--core-path", str(core_path),
            "--out", str(out),
            "--jobs", "1",
        ]
    )  # fmt: skip
    if status != 0:
        raise RuntimeError(f"gth evaluate exited {status}")
    check_results(out)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    (episode,) = [json.loads(line) for line in (out / "episodes.jsonl").open()]
    return {"episode": episode, "policy_ms_per_step": run["policy_ms_per_step"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-path", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--torsos", nargs="+", required=True)
    parser.add_argument("--record-steps", type=int, required=True)
    parser.add_argument("--train-steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--eval-steps", type=int, required=True)
    args = parser.parse_args(argv)

    from gthbaselines import bc_train

    data, roms = write_testcore_data(args.out)
    os.environ["GTH_ROM_DIR"] = str(roms)
    shard = record_expert(
        data,
        args.core_path,
        args.out,
        args.record_steps,
        chunk_samples=256,
        orientation="game",
        interpolation="area",
    )
    protocol = args.out / "protocol.toml"
    protocol.write_text(smoke_protocol(args.eval_steps), encoding="utf-8")
    failed = []
    for torso in args.torsos:
        summary = bc_train.train(
            out=args.out / torso,
            shards=[shard],
            torso=torso,
            frame_stack=4,
            mapped_slots=MAPPED_SLOTS,
            reward="score_delta",
            batch_size=args.batch_size,
            steps=args.train_steps,
            lr=5e-4,
            weight_decay=0.0,
            buffer_chunks=4,
            seed=0,
            device=args.device,
            threads=args.threads,
        )
        played = evaluate(
            args.out / f"eval-{torso}", data, args.core_path, args.out / torso / "model.pt",
            args.device, args.threads, protocol,
        )  # fmt: skip
        from gthbaselines.bc_cnn import BcCnnPolicy

        policy = BcCnnPolicy(
            policy_seed=0, checkpoints={"0": str(args.out / torso / "model.pt")},
            action_set="harness", mask="game", sampling="greedy", device=args.device,
            threads=args.threads,
        )  # fmt: skip
        agree = agreement(policy, data, args.core_path, args.eval_steps)
        if agree < MIN_AGREEMENT:
            failed.append(torso)
        last = summary["log"][-1]
        print(
            json.dumps(
                {
                    "torso": torso,
                    "device": args.device,
                    "batch_size": args.batch_size,
                    "train_steps": args.train_steps,
                    "train_samples_per_s": round(summary["samples_per_s"], 1),
                    "data_s": round(summary["data_s"], 2),
                    "wall_s": round(summary["wall_s"], 2),
                    "loss": round(last["loss"], 4),
                    "batch_accuracy": last["batch_accuracy"],
                    "closed_loop_agreement": agree,
                    "eval_steps": played["episode"]["steps"],
                    "policy_ms_per_step": round(played["policy_ms_per_step"], 2),
                }
            ),
            flush=True,
        )
    if failed:
        print(f"closed-loop agreement below {MIN_AGREEMENT}: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
