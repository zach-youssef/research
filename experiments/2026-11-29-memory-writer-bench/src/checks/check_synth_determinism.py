"""Tier S generator determinism, and E >= C on every generated game.

- The same seed gives byte-identical games and histories, in this process and in a fresh one
  with a different ``PYTHONHASHSEED``; the digests of seed 0 match the pinned ones, so a change
  to the generator (or its numpy) can't pass unnoticed.
- Different seeds give different games.
- On all 48 tier S games (seeds 0-47, full size) and the smoke's 2 tiny ones, E's ``f1`` is at
  least C's after every attempt.
- Calibration (``synth/generate.py``): over the 48 full games, mean C + 0.10 < mean E after 8
  attempts, and the means of C and E both rise from attempt 1 to attempt 8.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys

from typing import List, Tuple

from _util import SRC

import schema
import synth
from score import baselines, tables
from score.rule import C_MARGIN

S_SEEDS = range(48)
SMOKE_SEEDS = range(2)
# sha256 of canonical(generate_game(0, cfg)) + canonical(simulate_history(...)), per config.
PINNED = {
    "FULL": "710960a4a4f24b1b6c0873fe9be87896a31217ecea3d376cade9983d6f76ebda",
    "SMOKE": "04b8b9b314aa0dc16e0366baddc4a8f133f91558ea172cb723f53018d30d91f0",
}

_DIGEST_SNIPPET = (
    "import hashlib, sys; sys.path.insert(0, %r); import schema, synth; "
    "cfg = getattr(synth, sys.argv[1]); g = synth.generate_game(int(sys.argv[2]), cfg); "
    "h = synth.simulate_history(g, cfg); "
    "print(hashlib.sha256((schema.canonical(g) + schema.canonical(h)).encode()).hexdigest())"
)


def digest(seed: int, cfg_name: str) -> str:
    cfg = getattr(synth, cfg_name)
    g = synth.generate_game(seed, cfg)
    h = synth.simulate_history(g, cfg)
    return hashlib.sha256((schema.canonical(g) + schema.canonical(h)).encode()).hexdigest()


def _fresh_digest(seed: int, cfg_name: str, hashseed: str) -> str:
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    # -B keeps __pycache__ out of src/; not -I, which would ignore PYTHONHASHSEED.
    out = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", _DIGEST_SNIPPET % SRC,
                          cfg_name, str(seed)],
                         env=env, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def _e_ge_c(seed: int, cfg) -> List[Tuple[float, float]]:
    """(C, E) f1 after each attempt, checking E >= C."""
    g = synth.generate_game(seed, cfg)
    h = synth.simulate_history(g, cfg)
    ids = h["cluster_ids"]
    oracle = tables.oracle_table([a["privileged"] for a in h["attempts"]], ids)
    if tables.f1(oracle, oracle, h["exposure"]) != 1.0:
        raise AssertionError("seed %d: the oracle doesn't score 1.0 against itself" % seed)
    summaries = [a["summary"] for a in h["attempts"]]
    points = []
    for k in range(1, len(summaries) + 1):
        c = baselines.counting_table(summaries[:k], ids)
        e = baselines.evidence_ceiling_table(summaries[:k], oracle)
        fc, fe = tables.f1(c, oracle, h["exposure"]), tables.f1(e, oracle, h["exposure"])
        if fe < fc - 1e-12:
            raise AssertionError("seed %d, attempt %d: E %.4f < C %.4f" % (seed, k, fe, fc))
        points.append((fc, fe))
    return points


def run() -> str:
    for name in ("FULL", "SMOKE"):
        a, b = digest(0, name), digest(0, name)
        if a != b:
            raise AssertionError("%s seed 0: two generations differ" % name)
        for hs in ("0", "12345"):
            if _fresh_digest(0, name, hs) != a:
                raise AssertionError("%s seed 0: a fresh process (PYTHONHASHSEED=%s) differs"
                                     % (name, hs))
        if a != PINNED[name]:
            raise AssertionError("%s seed 0: digest %s, pinned %s" % (name, a, PINNED[name]))
    if len({digest(s, "SMOKE") for s in range(4)}) != 4:
        raise AssertionError("different seeds gave the same game")
    full = [_e_ge_c(s, synth.FULL) for s in S_SEEDS]
    smoke = [_e_ge_c(s, synth.SMOKE) for s in SMOKE_SEEDS]
    n = sum(len(p) for p in full + smoke)
    last = synth.FULL.n_attempts - 1

    def mean(k: int, i: int) -> float:
        return sum(p[k][i] for p in full) / len(full)

    c1, e1, c8, e8 = mean(0, 0), mean(0, 1), mean(last, 0), mean(last, 1)
    if not (c8 + C_MARGIN < e8 and c1 < c8 and e1 < e8):
        raise AssertionError("calibration lost: C@1 %.3f C@8 %.3f E@1 %.3f E@8 %.3f"
                             % (c1, c8, e1, e8))
    return ("byte-identical across processes, digests pinned; E >= C at %d (game, attempt) "
            "points over %d games; calibration C@1 %.3f C@8 %.3f E@1 %.3f E@8 %.3f"
            % (n, len(S_SEEDS) + len(SMOKE_SEEDS), c1, c8, e1, e8))
