"""How settled bc_smoke's training is: its training and closed-loop agreement over seeds and
step budgets, printing every logged loss (the README's bc_smoke evidence, measured on MPS).

    python -m gthbaselines.bc_settle --out DIR --core-path LIB --device mps \\
        --torsos nature impala --steps 300 600 --seeds 8 --threads 1

Each run trains as `bc_smoke` does (its 2,000 expert samples, batch 64 as ``check.sh --mps``,
lr 5e-4, 4 buffer chunks; the loss logged every 50 steps), with the seed varied, then measures
`bc_smoke.agreement` over 200 steps. One JSON line per run: torso, steps, seed, agreement,
the logged losses, the worst loss in the second half and the training rate. On MPS it needs
the Mac GPU slot.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

RECORD_STEPS = 2000
BATCH_SIZE = 64
EVAL_STEPS = 200


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-path", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--torsos", nargs="+", required=True)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, required=True, help="seeds 0..N-1")
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args(argv)

    from gthbaselines import bc_smoke, bc_train
    from gthbaselines.bc_cnn import BcCnnPolicy
    from gthbaselines.jowa_smoke import write_testcore_data

    data, roms = write_testcore_data(args.out)
    os.environ["GTH_ROM_DIR"] = str(roms)
    shard = bc_smoke.record_expert(
        data, args.core_path, args.out, RECORD_STEPS, chunk_samples=256,
        orientation="game", interpolation="area",
    )  # fmt: skip
    for torso in args.torsos:
        for steps in args.steps:
            for seed in range(args.seeds):
                run = args.out / f"{torso}-{steps}-s{seed}"
                summary = bc_train.train(
                    out=run, shards=[shard], torso=torso, frame_stack=4,
                    mapped_slots=bc_smoke.MAPPED_SLOTS, reward="score_delta",
                    batch_size=BATCH_SIZE, steps=steps, lr=5e-4, weight_decay=0.0,
                    buffer_chunks=4, seed=seed, device=args.device, threads=args.threads,
                )  # fmt: skip
                policy = BcCnnPolicy(
                    policy_seed=0, checkpoints={"0": str(run / "model.pt")},
                    action_set="harness", mask="game", sampling="greedy",
                    device=args.device, threads=args.threads,
                )  # fmt: skip
                log = [(r["step"], round(r["loss"], 4)) for r in summary["log"]]
                print(
                    json.dumps(
                        {
                            "torso": torso,
                            "steps": steps,
                            "seed": seed,
                            "agreement": bc_smoke.agreement(
                                policy, data, args.core_path, EVAL_STEPS
                            ),
                            "late_max_loss": max(loss for s, loss in log if s > steps // 2),
                            "log": log,
                            "samples_per_s": round(summary["samples_per_s"]),
                        }
                    ),
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
