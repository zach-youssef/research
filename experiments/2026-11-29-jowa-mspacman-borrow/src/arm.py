"""Plays one arm: ``gth evaluate`` (gthbaselines' venv), then the harness's own results check.

    python src/launch.py --lib lib arm --arm A --protocol P --out DIR --size S --device D \\
        --rom-dir R --core-path C --action-log FILE [--capture FILE.npy]

Runs from the checkout's root, so the policy kwargs (and run.json) hold relative paths. One
pair of seeds, ``--jobs 1``, without ``--record``. EXP_ACTION_LOG and EXP_CAPTURE_FRAMES are
set for the policies (`action_log`, `atari_random`); the worker inherits them.
"""

import argparse
import json
import os
import sys

from config import DATA_DIR, arm_policy, context_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--rom-dir", required=True)
    ap.add_argument("--core-path", required=True)
    ap.add_argument("--action-log", required=True)
    ap.add_argument("--capture")
    a = ap.parse_args()
    from gtharness.cli import main as gth
    from gtharness.evaluate import check_results

    spec, kwargs = arm_policy(a.arm, a.size, a.device, context_steps())
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(a.action_log):
        os.remove(a.action_log)
    os.environ["EXP_ACTION_LOG"] = a.action_log
    if a.capture:
        os.environ["EXP_CAPTURE_FRAMES"] = a.capture
    status = gth(["evaluate", DATA_DIR, "--protocol", a.protocol, "--policy", spec,
                  "--policy-kwargs", json.dumps(kwargs, sort_keys=True), "--rom-dir", a.rom_dir,
                  "--core-path", a.core_path, "--out", a.out, "--jobs", "1"])
    if status != 0:
        print("arm %s: gth evaluate exited %d" % (a.arm, status), file=sys.stderr)
        return status
    results = check_results(a.out)  # raises on a malformed or inconsistent run
    scores = [row["score"] for row in results["episodes"]]
    print("arm %s: %d episodes, mean score %.1f, %d steps, %.1f ms/step" % (
        a.arm, len(scores), sum(scores) / len(scores), results["run"]["steps"],
        results["run"]["policy_ms_per_step"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
