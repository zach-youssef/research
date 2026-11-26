"""Z3: the map from each game's sampled ALE actions to the 6 shared labels is total, injective,
and decomposes into movement x fire consistently with the action names."""
from __future__ import annotations

import z3

from data import GAMES, N_CLASSES, action_map, game_meanings

KIND = "Z3"
WHAT = ("per game, the sampled ALE actions -> 6 shared labels map is total and injective, and "
        "label = 3*fire + move agrees with the ALE action names")


def check_game(meanings: list[str]) -> None:
    amap = action_map(meanings)  # label -> ALE index
    acts = sorted(amap.values())
    lab_of = {a: l for l, a in amap.items()}
    f = z3.Function("f", z3.IntSort(), z3.IntSort())
    mv = z3.Function("move", z3.IntSort(), z3.IntSort())
    fi = z3.Function("fire", z3.IntSort(), z3.IntSort())
    s = z3.Solver()
    for a in acts:
        m = meanings[a]
        s.add(f(a) == lab_of[a])
        # an independent reading of the name: substrings, not the lookup table data.py uses
        s.add(mv(a) == (1 if "LEFT" in m else 2 if "RIGHT" in m else 0))
        s.add(fi(a) == (1 if "FIRE" in m else 0))
    # injective: no two sampled actions share a label
    i, j = z3.Ints("i j")
    dom = lambda x: z3.Or([x == a for a in acts])
    s.push(); s.add(dom(i), dom(j), i != j, f(i) == f(j))
    assert s.check() == z3.unsat, "not injective"
    s.pop()
    # total over the labels: every label 0..5 has a preimage among the sampled actions
    for lab in range(N_CLASSES):
        s.push(); s.add(z3.And([f(a) != lab for a in acts]))
        assert s.check() == z3.unsat, f"label {lab} has no action"
        s.pop()
    # decomposition: no sampled action whose label differs from 3*fire + move, or that moves up/down
    s.push(); s.add(dom(i), f(i) != 3 * fi(i) + mv(i))
    assert s.check() == z3.unsat, "label != 3*fire + move"
    s.pop()
    for a in acts:
        assert "UP" not in meanings[a] and "DOWN" not in meanings[a]


def run() -> str:
    for g in GAMES:
        check_game(game_meanings(g))
    return f"{len(GAMES)} games ({', '.join(GAMES)}): total, injective, movement x fire consistent"
