"""check_masks (Z3): the arms' masks as ALE action sets, and the effect map H2 is read with.

- B's and C's mask (upstream's ``_LIMITED_ACTION_SET["MsPacman"]`` at 8cb02c5, mapped to ALE
  numbers through ``_FULL_ACTION_SET``, which is what `JowaPolicy` uses as
  ``LIMITED_ACTION_TO_FULL_ACTION``) equals `atari-ms-pacman`'s ``atari_minimal_actions``
  ([0, 2-9]) in the harness's game.toml; A's and R's sets are 0-17.
- The effect map (FIRE -> NOOP, DIRECTION+FIRE -> DIRECTION) is total on 0-17, lands in the
  9-action set, is onto it, and gives every effect exactly two preimages, so R (uniform over
  18) is uniform over the 9 effects.

Upstream's table is read from the clone's source with `ast` (no import: the module needs
numpy and its package); where the clone or the harness's games are missing (CI), those two
equalities are skipped with a message and the effect-map proof still runs.
"""

import ast
import os
import sys

import z3

from config import JOWA_DIR, GAME

FULL = ["NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN", "UPRIGHT", "UPLEFT", "DOWNRIGHT",
        "DOWNLEFT", "UPFIRE", "RIGHTFIRE", "LEFTFIRE", "DOWNFIRE", "UPRIGHTFIRE", "UPLEFTFIRE",
        "DOWNRIGHTFIRE", "DOWNLEFTFIRE"]  # ALE's order (docs/actions.md, "Atari")
MINIMAL = [0, 2, 3, 4, 5, 6, 7, 8, 9]
HARNESS_GAMES = "runs/gthbaselines/harness/games"


def effect(a):
    """The ALE action whose effect action `a` has on Ms. Pac-Man (fire does nothing)."""
    name = FULL[a]
    base = name[:-4] if name.endswith("FIRE") else name
    return FULL.index(base or "NOOP")


def set_equal(name, xs, ys):
    """Proves the two ALE action sets equal: no action is in one and not the other."""
    a = z3.Int("a")
    inx = z3.Or([a == x for x in xs])
    iny = z3.Or([a == y for y in ys])
    s = z3.Solver()
    s.add(z3.Xor(inx, iny))
    r = s.check()
    if r != z3.unsat:
        raise AssertionError("%s: sets differ, e.g. at %s" % (name, s.model()[a]))


def upstream_table():
    path = os.path.join(JOWA_DIR, "src", "action_tokenizer.py")
    if not os.path.isfile(path):
        return None
    tree = ast.parse(open(path, encoding="utf-8").read())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("_LIMITED_ACTION_SET", "_FULL_ACTION_SET"):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    assert found["_FULL_ACTION_SET"] == FULL, "upstream's full action order differs from ALE's"
    return found["_LIMITED_ACTION_SET"]


def harness_minimal():
    path = os.path.join(HARNESS_GAMES, GAME, "game.toml")
    if not os.path.isfile(path):
        return None
    import tomllib
    with open(path, "rb") as f:
        return list(tomllib.load(f)["atari_minimal_actions"])


def main():
    skipped = []
    table = upstream_table()
    minimal = harness_minimal()
    if minimal is not None:
        set_equal("atari-ms-pacman's atari_minimal_actions vs [0, 2-9]", minimal, MINIMAL)
    else:
        skipped.append("the harness's game.toml (no %s)" % HARNESS_GAMES)
    if table is not None:
        mask9 = [FULL.index(n) for n in table["MsPacman"]]
        set_equal("arms B/C mask (upstream MsPacman) vs [0, 2-9]", mask9, MINIMAL)
        if minimal is not None:
            set_equal("arms B/C mask vs the game's minimal set", mask9, minimal)
    else:
        skipped.append("upstream's MsPacman table (no %s)" % JOWA_DIR)
    set_equal("arms A/R: all 18", list(range(18)), list(range(18)))

    # The effect map, as a Z3 function defined by its table on 0..17.
    f = z3.Function("effect", z3.IntSort(), z3.IntSort())
    s = z3.Solver()
    for a in range(18):
        s.add(f(a) == effect(a))
    a = z3.Int("a")
    dom = lambda x: z3.And(x >= 0, x <= 17)  # noqa: E731
    in9 = lambda y: z3.Or([y == m for m in MINIMAL])  # noqa: E731
    claims = {
        "total, into the 9": z3.ForAll([a], z3.Implies(dom(a), in9(f(a)))),
        "onto the 9": z3.And([z3.Or([f(x) == m for x in range(18)]) for m in MINIMAL]),
        "two preimages each": z3.And([
            z3.Sum([z3.If(f(x) == m, 1, 0) for x in range(18)]) == 2 for m in MINIMAL]),
        "fixes the 9": z3.And([f(m) == m for m in MINIMAL]),
    }
    for name, claim in claims.items():
        s.push()
        s.add(z3.Not(claim))
        if s.check() != z3.unsat:
            raise AssertionError("effect map: not %s" % name)
        s.pop()
    msg = "check_masks: ok (B/C = [0, 2-9], A/R = 0-17, effect map total, onto, 2 preimages each)"
    if skipped:
        msg += "; skipped: " + "; ".join(skipped)
    print(msg)


if __name__ == "__main__":
    sys.exit(main())
