"""Trains a BC-CNN (`bc_cnn`) on training shards, over `gtharness.train.Windows`.

    python -m gthbaselines.bc_train --out RUN --shards S1.npz S2.npz ... --torso nature \\
        --frame-stack 4 --mapped-slots shot --reward score_delta --batch-size 32 --steps 10000 \\
        --lr 2.5e-4 --weight-decay 0 --buffer-chunks 8 --seed 0 --device cpu --threads 4

Every setting is required (README.md, "BC-CNN"). A training example is a window of
``frame_stack`` consecutive samples within one segment (stride 1, so every sample that has
``frame_stack - 1`` samples before it in its segment is a target once per pass): the frames are
the model's input, the last sample's flat action its cross-entropy target. Windows never
cross a segment gap and are never padded, so a segment's first ``frame_stack - 1`` samples are
context only, where the runner pads an episode's start with its first observation.

``--reward`` only satisfies `Windows`, which computes rewards from every shard: BC reads no
reward. Use ``score_delta`` for recorded shards and ``dataset_reward`` for imported ones.

It writes RUN/model.pt (the checkpoint: config, weights and this run's summary; never commit
it) and RUN/train.json (the summary), and prints the last log line as JSON: loss, batch
accuracy and samples per second (the X2 calibration). The rate counts from the first batch,
after the shards are opened and their rewards computed, so it includes the device's warm-up
(MPS compiles its kernels in the first steps); ``data_s`` is the part of it spent waiting for
batches (decoding and stacking frames).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gthbaselines import bc_cnn

REWARDS = ("score_delta", "dataset_reward")
LOG_EVERY = 50


def shard_config(paths: list[Path]) -> dict[str, Any]:
    """The observation settings every shard shares (``ValueError`` when they differ), their
    games and each one's ``chunk_samples``."""
    from gtharness.shards import Shard

    if not paths:
        raise ValueError("no shards")
    seen: dict[str, set] = {}
    games: list[str] = []
    chunk_samples: list[int] = []
    for path in paths:
        with Shard(path) as shard:
            meta = shard.meta
            values = {
                "obs_size": tuple(meta["obs_size"]),
                "channels": shard.channels,
                "grayscale": bool(meta.get("grayscale", False)),
                "maxpool": bool(meta.get("maxpool", False)),
                "frameskip": meta["frameskip"],
                # Lists aren't hashable: the resolved (x, y, width, height), or None.
                "crop": None if meta["crop"] is None else tuple(meta["crop"]),
                "orientation": meta["orientation"],
                "interpolation": meta["interpolation"],
            }
            for key, value in values.items():
                seen.setdefault(key, set()).add(value)
            games.append(meta["game_id"])
            chunk_samples.append(int(meta["chunk_samples"]))
    mixed = {key: sorted(map(str, v)) for key, v in seen.items() if len(v) > 1}
    if mixed:
        raise ValueError(f"the shards' observation settings differ: {mixed}")
    out = {key: next(iter(v)) for key, v in seen.items()}
    out["games"] = sorted(set(games))
    out["chunk_samples"] = chunk_samples
    return out


def train(
    *,
    out: Path,
    shards: list[Path],
    torso: str,
    frame_stack: int,
    mapped_slots: tuple[str, ...] | None,
    reward: str,
    batch_size: int,
    steps: int,
    lr: float,
    weight_decay: float,
    buffer_chunks: int,
    seed: int,
    device: str,
    threads: int,
) -> dict[str, Any]:
    """Trains for ``steps`` optimiser steps, passing over the windows as often as that takes,
    and writes the checkpoint and summary to ``out`` (new or empty). Returns the summary."""
    bc_cnn._choice("reward", reward, REWARDS)
    bc_cnn._choice("device", device, bc_cnn.DEVICES)
    for name, value in (("batch_size", batch_size), ("steps", steps), ("threads", threads)):
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be an integer >= 1, not {value!r}")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"{out} isn't empty: runs are never overwritten")

    import torch
    from gtharness import rewards
    from gtharness.train import Windows

    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("device 'mps': torch reports MPS unavailable")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    obs = shard_config(shards)
    config = bc_cnn.ModelConfig(
        torso=torso,
        frame_stack=frame_stack,
        obs_size=obs["obs_size"],
        channels=obs["channels"],
        grayscale=obs["grayscale"],
        maxpool=obs["maxpool"],
        frameskip=obs["frameskip"],
        crop=obs["crop"],
        orientation=obs["orientation"],
        interpolation=obs["interpolation"],
        mapped_slots=mapped_slots,
    )
    model = bc_cnn.build_model(config).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    mask = None
    if mapped_slots is not None:
        mask = torch.from_numpy(bc_cnn.slot_mask(mapped_slots)).to(device)

    # The chunks one window can span (docs/training.md in the harness, "Reading windows").
    span = max((frame_stack + c - 2) // c + 1 for c in obs["chunk_samples"])

    rng = np.random.default_rng(seed)
    log: list[dict[str, Any]] = []
    step = passes = samples = 0
    data_s = 0.0
    with Windows(
        shards,
        length=frame_stack,
        stride=1,
        reward=getattr(rewards, reward),
        action_format="flat",
        cache_chunks=span,
    ) as windows:
        if len(windows) == 0:
            raise ValueError(f"the shards hold no window of {frame_stack} samples")
        n_windows = len(windows)
        started = time.perf_counter()  # after the shards are opened and their rewards computed
        if mask is not None:
            targets_ok = bc_cnn.slot_mask(mapped_slots)
        while step < steps:
            passes += 1
            batches = windows.batches(batch_size, rng=rng, buffer_chunks=buffer_chunks)
            while step < steps:
                t0 = time.perf_counter()
                batch = next(batches, None)
                data_s += time.perf_counter() - t0
                if batch is None:
                    break
                target_np = batch["action"][:, -1]
                if mask is not None and not targets_ok[target_np].all():
                    bad = sorted({int(a) for a in target_np[~targets_ok[target_np]]})
                    raise ValueError(
                        f"actions {bad} press slots outside mapped_slots {mapped_slots}"
                    )
                frames = torch.from_numpy(batch["frame"]).to(device)
                target = torch.from_numpy(target_np).to(device)
                logits = model(frames)
                if mask is not None:
                    logits = logits.masked_fill(~mask, float("-inf"))
                loss = torch.nn.functional.cross_entropy(logits, target)
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                optimiser.step()
                step += 1
                samples += len(target_np)
                if step % LOG_EVERY == 0 or step == steps:
                    # float() synchronises the device, so the rate is the work's.
                    log.append(
                        {
                            "step": step,
                            "loss": float(loss.detach()),
                            "batch_accuracy": float((logits.argmax(1) == target).float().mean()),
                            "samples_per_s": samples / (time.perf_counter() - started),
                        }
                    )
    wall = time.perf_counter() - started
    summary = {
        "config": config.to_json(),
        "train": {
            "shards": [str(p) for p in shards],
            "games": obs["games"],
            "windows": n_windows,
            "reward": reward,
            "batch_size": batch_size,
            "steps": steps,
            "lr": lr,
            "weight_decay": weight_decay,
            "optimiser": "AdamW",
            "buffer_chunks": buffer_chunks,
            "seed": seed,
            "device": device,
            "threads": threads,
        },
        "passes": passes,
        "samples": samples,
        "wall_s": wall,
        "samples_per_s": samples / wall,
        "data_s": data_s,
        "log": log,
        "torch": str(torch.__version__),
    }
    summary["checkpoint_sha256"] = bc_cnn.save(out / "model.pt", config, model, summary)
    (out / "train.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--torso", choices=bc_cnn.TORSOS, required=True)
    parser.add_argument("--frame-stack", type=int, required=True)
    parser.add_argument(
        "--mapped-slots",
        required=True,
        help="comma-separated slots to train with (the mask), or 'all' for all 144 actions",
    )
    parser.add_argument("--reward", choices=REWARDS, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--weight-decay", type=float, required=True)
    parser.add_argument("--buffer-chunks", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=bc_cnn.DEVICES, required=True)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args(argv)
    slots = None if args.mapped_slots == "all" else tuple(args.mapped_slots.split(","))
    summary = train(
        out=args.out,
        shards=args.shards,
        torso=args.torso,
        frame_stack=args.frame_stack,
        mapped_slots=slots,
        reward=args.reward,
        batch_size=args.batch_size,
        steps=args.steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        buffer_chunks=args.buffer_chunks,
        seed=args.seed,
        device=args.device,
        threads=args.threads,
    )
    print(
        json.dumps(
            {
                "checkpoint_sha256": summary["checkpoint_sha256"],
                **summary["log"][-1],
                "samples_per_s": summary["samples_per_s"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
