"""Run every correctness check; exit non-zero on the first failure."""

import importlib
import os
import sys
import time

# run.sh runs Python with -I, which leaves the script's directory off sys.path.
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import _util  # noqa: E402,F401  (puts src/ on sys.path)

MODULES = ["check_scorer_cases", "check_scorer_props", "check_schema_export",
           "check_synth_determinism", "check_prompt",
           "check_clients_stub", "check_oracle_case", "check_guard", "check_x18_prompts",
           "check_rollouts", "check_vision", "check_runner"]


def main() -> None:
    for name in MODULES:
        t0 = time.time()
        try:
            msg = importlib.import_module(name).run()
        except Exception as e:  # noqa: BLE001
            print("CHECK FAILED %s: %s: %s" % (name, type(e).__name__, e), flush=True)
            sys.exit(1)
        print("check %s: ok (%.1fs): %s" % (name, time.time() - t0, msg), flush=True)


if __name__ == "__main__":
    main()
