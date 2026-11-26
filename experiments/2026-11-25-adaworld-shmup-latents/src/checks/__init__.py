"""Correctness checks, run by main.py before anything else (docs/experiments.md "Correctness checks")."""
from __future__ import annotations

import importlib

CHECKS = ["probe_vs_sklearn", "metrics_props", "action_map_z3", "adaworld_port"]


def run_all(log=print) -> dict:
    """Run every check; raise on the first failure. Returns module -> outcome line."""
    out = {}
    for name in CHECKS:
        mod = importlib.import_module(f"checks.{name}")
        outcome = mod.run()
        log(f"check {name} ({mod.KIND}): {outcome}")
        out[name] = {"kind": mod.KIND, "what": mod.WHAT, "outcome": outcome}
    return out
