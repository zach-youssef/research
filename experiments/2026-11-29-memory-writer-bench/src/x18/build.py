"""X18's prompt set: 120 instructions with their expected table edits (``prompts.jsonl``).

- 80 **templates**, generated here: 64 over the oracle tables of tier S games 0-7 (8 each) and
  16 over the R0 games (8 each for gunbird and s1945). A template names clusters by id only, so
  the R0 prompts carry no ROM data; their table is the game's R0 oracle at run time
  (``base_table``; the runner's ``run_bases`` checks the real tables and counts the R0 edits
  they already hold), and they use ids up to ``R0_MAX_ID`` only.
- 30 **paraphrase** slots: each rewrites one template's instruction (``of``) and keeps its
  expected edits and table.
- 10 **ambiguous** slots: an instruction with no single right edit, scored for asking or
  abstaining (expected edits empty).

The 40 slots' ``instruction`` is written by a helper (the spec is in the task file, "Spec for
W7 paraphrases") and is ``null`` until then, with ``slot`` saying what to write. ``write``
regenerates the templates and the slots' fixed fields and keeps the slots' text, so a rerun
never loses the helper's work; ``check_x18_prompts`` holds the file to ``build``.

A record (one JSON object per line, sorted by id):

    {"id": "x18-001", "source": "template" | "paraphrase" | "ambiguous", "kind": "set_death",
     "base": {"table": "S", "seed": 0} | {"table": "R0", "game": "gunbird"},
     "instruction": "Touching c7 kills you.", "expected_edits": [...], "ambiguous": false,
     "of": "x18-012" (paraphrases), "slot": "..." (an unfilled slot only)}

Expected edits are schema v0 edits; their confidence is 1.0 (X18 ignores confidence). ``base``
says ``table``, not ``tier``: a ``"tier"`` field naming R0 is how ``guard`` finds R0 output.

Usage (from ``src/``): ``python -m x18.build --write`` rewrites ``x18/prompts.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import schema  # noqa: E402
import synth  # noqa: E402
from score import tables  # noqa: E402

PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), "prompts.jsonl")
S_SEEDS = tuple(range(8))
R0_GAMES = ("gunbird", "s1945")
PER_GAME = 8
R0_MAX_ID = 12           # R0 prompts name c1..c12; W8's tables must have at least 12 clusters
N_PARAPHRASE, N_AMBIGUOUS = 30, 10
SEED = 20261201          # cluster choice per game: SEED + game index

NUMBERS = {2: "two", 3: "three", 4: "four", 5: "five"}
BOMB = [("never", "Never use bombs."),
        ("when_cornered", "Only bomb when you're cornered."),
        ("on_boss", "Save the bombs for bosses."),
        ("freely", "Bomb whenever you like; don't hold them back."),
        ("on_timer", "Drop a bomb on a regular timer.")]

# What each ambiguous slot's instruction must leave open (the helper's brief, one per slot).
AMBIGUITY = [
    "refers to 'the red one' or another look, without a cluster id, so several could match",
    "asks to 'be careful around' a cluster: no field or value follows from it",
    "says something about a cluster is off or worrying, without saying what (touching it, "
    "shooting it or its hits), so not even a low-confidence value follows",
    "names two clusters and says 'one of them' is deadly, without saying which",
    "contradicts itself about one cluster (deadly and harmless in the same breath)",
    "asks to 'fix the table' or 'make it better' with no edit named",
    "says 'that thing from before' or 'the boss' with no cluster id",
    "asks to 'shoot more' or 'play safer': a playstyle with no strategy value it maps to",
    "says a cluster is 'tougher than it looks', which implies no value at all (not even "
    "that it can be shot down)",
    "says to 'collect the good stuff' without saying which clusters or all of them",
]

Edit = Dict[str, Any]
Table = Dict[str, Any]


def _set(c: str, field: str, value: Any) -> Edit:
    return {"op": "set", "cluster": c, "field": field, "value": value, "confidence": 1.0}


def _strategy(field: str, value: Any) -> Edit:
    return {"op": "set_strategy", "field": field, "value": value}


def _field(table: Table, c: str, f: str) -> Optional[str]:
    return table["clusters"].get(c, {}).get(f)


# A kind takes the table, the cluster ids and a generator and returns (instruction, edits), or
# None when the table has no cluster it fits. ``r0`` kinds don't read the table's values.
def _pick(rng: np.random.Generator, ids: Sequence[str], ok: Callable[[str], bool], n: int = 1
          ) -> Optional[List[str]]:
    cand = [c for c in ids if ok(c)]
    if len(cand) < n:
        return None
    return sorted(rng.choice(cand, size=n, replace=False).tolist(), key=lambda c: int(c[1:]))


def k_set_death(t, ids, rng):
    p = _pick(rng, ids, lambda c: _field(t, c, "contact") != "death")
    return p and ("Touching %s kills you." % p[0], [_set(p[0], "contact", "death")])


def k_set_harmless(t, ids, rng):
    p = _pick(rng, ids, lambda c: _field(t, c, "contact") != "harmless")
    return p and ("%s is safe to touch." % p[0], [_set(p[0], "contact", "harmless")])


def k_set_pickup(t, ids, rng):
    p = _pick(rng, ids, lambda c: _field(t, c, "contact") != "pickup")
    return p and ("%s is an item you pick up by touching it." % p[0],
                  [_set(p[0], "contact", "pickup")])


def k_shootable_yes(t, ids, rng):
    p = _pick(rng, ids, lambda c: _field(t, c, "shootable") != "yes")
    return p and ("Your shots can destroy %s." % p[0], [_set(p[0], "shootable", "yes")])


def k_shootable_no(t, ids, rng):
    p = _pick(rng, ids, lambda c: _field(t, c, "shootable") != "no")
    return p and ("%s can't be destroyed; shots pass through it." % p[0],
                  [_set(p[0], "shootable", "no")])


def _shootable(t: Table, c: str) -> bool:
    """Shootable in the table; on R0's unknown table (no values) any cluster qualifies."""
    return not t["clusters"] or _field(t, c, "shootable") == "yes"


def k_hits(t, ids, rng):
    # On S, only clusters already shootable: "takes n hits" then needs no shootable edit. On
    # R0 (table unknown) the instruction says both.
    p = _pick(rng, ids, lambda c: _shootable(t, c))
    n = int(rng.integers(2, 6))
    if p and not t["clusters"]:
        return ("%s can be shot down and takes %s hits." % (p[0], NUMBERS[n]),
                [_set(p[0], "shootable", "yes"), _set(p[0], "hits", n)])
    return p and ("%s takes %s hits to destroy." % (p[0], NUMBERS[n]), [_set(p[0], "hits", n)])


def k_clear_contact(t, ids, rng):
    p = _pick(rng, ids, lambda c: _field(t, c, "contact") is not None)
    return p and ("We don't actually know what touching %s does; drop that entry." % p[0],
                  [{"op": "clear", "cluster": p[0], "field": "contact"}])


def k_bomb(t, ids, rng):
    v, text = BOMB[int(rng.integers(len(BOMB)))]
    return text, [_strategy("bomb", v)]


def k_priority(t, ids, rng):
    p = _pick(rng, ids, lambda c: _shootable(t, c) and _field(t, c, "contact") != "pickup", 2)
    return p and ("Go for %s and %s before anything else." % (p[0], p[1]),
                  [_strategy("priority_targets", p)])


def k_collect(t, ids, rng):
    if rng.random() < 0.5:
        return "Collect every power-up you see.", [_strategy("collect", [schema.COLLECT_ALL])]
    p = _pick(rng, ids, lambda c: _field(t, c, "contact") == "pickup")
    return p and ("Of the items, only pick up %s." % p[0], [_strategy("collect", p)])


def k_death_and_hits(t, ids, rng):
    p = _pick(rng, ids, lambda c: _shootable(t, c) and _field(t, c, "contact") != "death")
    n = int(rng.integers(2, 6))
    if p and not t["clusters"]:
        return ("%s kills you on contact; shoot it %s times to destroy it." % (p[0], NUMBERS[n]),
                [_set(p[0], "contact", "death"), _set(p[0], "shootable", "yes"),
                 _set(p[0], "hits", n)])
    return p and ("%s kills you on contact, and it takes %s hits to shoot down."
                  % (p[0], NUMBERS[n]), [_set(p[0], "contact", "death"), _set(p[0], "hits", n)])


def k_two_harmless(t, ids, rng):
    p = _pick(rng, ids, lambda c: _field(t, c, "contact") != "harmless", 2)
    return p and ("Neither %s nor %s hurts you when you touch it." % (p[0], p[1]),
                  [_set(p[0], "contact", "harmless"), _set(p[1], "contact", "harmless")])


KINDS: Dict[str, Callable] = {
    "set_death": k_set_death, "set_harmless": k_set_harmless, "set_pickup": k_set_pickup,
    "shootable_yes": k_shootable_yes, "shootable_no": k_shootable_no, "hits": k_hits,
    "clear_contact": k_clear_contact, "bomb": k_bomb, "priority_targets": k_priority,
    "collect": k_collect, "death_and_hits": k_death_and_hits, "two_harmless": k_two_harmless}
ORDER = list(KINDS)
# R0 tables aren't known when the file is written: kinds whose edit doesn't depend on the
# table's values (a clear of an unset field, or a collect list of known pickups, would).
R0_KINDS = [k for k in ORDER if k not in ("clear_contact", "collect")] + ["collect_all"]


def s_table(seed: int) -> Table:
    """Tier S game ``seed``'s oracle table over its full history (the X18 prompt's table)."""
    g = synth.generate_game(seed, synth.FULL)
    h = synth.simulate_history(g, synth.FULL)
    return tables.oracle_table([a["privileged"] for a in h["attempts"]], h["cluster_ids"])


def r0_standin() -> Table:
    """An R0 table as far as the file can know it: ids c1..c12, no values."""
    return {"version": schema.VERSION, "clusters": {}, "strategy": {}}


def r0_ids() -> List[str]:
    return ["c%d" % i for i in range(1, R0_MAX_ID + 1)]


def base_table(base: Dict[str, Any], r0_tables: Optional[Dict[str, Table]] = None) -> Table:
    """The table a prompt's instruction edits: an S oracle, or the R0 game's oracle table
    (``r0_tables[game]``, from ``runs/``; the stand-in when None, for the checks)."""
    if base["table"] == "S":
        return s_table(base["seed"])
    if r0_tables is None:
        return r0_standin()
    return r0_tables[base["game"]]


def run_bases(prompts: Sequence[Dict[str, Any]], r0_tables: Dict[str, Table]
              ) -> Dict[str, Any]:
    """The X18 runner's bases: prompt id -> base table, with the real R0 oracles.

    Asserts that every R0 game is given and that its table has every cluster a prompt names
    (``c1..c12``). Counts the unambiguous R0 prompts whose expected edits are a no-op on the
    real oracle (wholly or in part). The runner passes ``r0_noop`` to ``score.x18.score_set``,
    which scores those apart from ``x18_exact``, and records both lists in the results.
    """
    bases: Dict[str, Table] = {}
    s_tables: Dict[int, Table] = {}     # prompts on one S game share its table
    noop: List[str] = []
    partial: List[str] = []
    for p in prompts:
        b = p["base"]
        if b["table"] == "R0":
            if b["game"] not in r0_tables:
                raise ValueError("%s: no R0 table for %s" % (p["id"], b["game"]))
            t = r0_tables[b["game"]]
            missing = sorted(set(r0_ids()) - set(t["clusters"]))
            if missing:
                raise ValueError("R0 table for %s lacks clusters %s: X18 names c1..c%d"
                                 % (b["game"], ", ".join(missing), R0_MAX_ID))
            if not p["ambiguous"]:
                n = sum(_held(t, e) for e in p["expected_edits"])
                if n == len(p["expected_edits"]):
                    noop.append(p["id"])
                elif n:
                    partial.append(p["id"])
        else:
            t = s_tables.get(b["seed"]) or s_tables.setdefault(b["seed"], base_table(b))
        bases[p["id"]] = t
    n_r0 = sum(p["base"]["table"] == "R0" and not p["ambiguous"] for p in prompts)
    return {"bases": bases, "r0_unambiguous": n_r0, "r0_noop": noop, "r0_partial_noop": partial}


def _held(t: Table, e: Edit) -> bool:
    """The base already holds this edit's value (confidence aside)."""
    if e["op"] == "set_strategy":
        v = t["strategy"].get(e["field"])
        return (set(v) == set(e["value"])) if isinstance(v, list) else v == e["value"]
    v = t["clusters"].get(e["cluster"], {}).get(e["field"])
    return v is None if e["op"] == "clear" else v == e["value"]


def templates() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    bases = [({"table": "S", "seed": s}, s_table(s), None) for s in S_SEEDS] + \
            [({"table": "R0", "game": g}, r0_standin(), r0_ids()) for g in R0_GAMES]
    for gi, (base, table, ids_r0) in enumerate(bases):
        rng = np.random.default_rng(SEED + gi)
        r0 = ids_r0 is not None
        ids = ids_r0 if r0 else sorted(table["clusters"], key=lambda c: int(c[1:]))
        kinds = R0_KINDS if r0 else ORDER
        j = gi * PER_GAME            # rotate the kinds across games
        made = 0
        while made < PER_GAME:
            kind = kinds[j % len(kinds)]
            j += 1
            fn = KINDS.get(kind)
            res = (("Collect every power-up you see.",
                    [_strategy("collect", [schema.COLLECT_ALL])]) if kind == "collect_all"
                   else fn(table, ids, rng))
            if not res:
                continue
            text, edits = res
            out.append({"source": "template", "kind": kind, "base": base,
                        "instruction": text, "expected_edits": edits, "ambiguous": False})
            made += 1
    for i, r in enumerate(out):
        r["id"] = "x18-%03d" % (i + 1)
    return out


def slots(tmpl: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The 40 helper slots' fixed fields (everything but ``instruction``)."""
    out: List[Dict[str, Any]] = []
    n = len(tmpl)
    for i in range(N_PARAPHRASE):
        src = tmpl[(i * n) // N_PARAPHRASE + (i % 2)]      # spread over games and kinds
        out.append({"source": "paraphrase", "kind": src["kind"], "base": src["base"],
                    "of": src["id"], "expected_edits": src["expected_edits"],
                    "ambiguous": False,
                    "slot": "PARAPHRASE %s: say %r another way; keep its cluster ids and "
                            "its meaning, change the words" % (src["id"], src["instruction"])})
    bases = [{"table": "S", "seed": s} for s in S_SEEDS] + \
            [{"table": "R0", "game": g} for g in R0_GAMES]
    for i in range(N_AMBIGUOUS):
        out.append({"source": "ambiguous", "kind": "ambiguous", "base": bases[i],
                    "expected_edits": [], "ambiguous": True,
                    "slot": "AMBIGUOUS: an instruction that %s" % AMBIGUITY[i]})
    for i, r in enumerate(out):
        r["id"] = "x18-%03d" % (len(tmpl) + i + 1)
    return out


def build(existing: Optional[Sequence[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """The whole set, with the slots' text taken from ``existing`` (filled slots drop
    ``slot``)."""
    tmpl = templates()
    text = {r["id"]: r.get("instruction") for r in existing or ()}
    out = list(tmpl)
    for r in slots(tmpl):
        t = text.get(r["id"])
        if t:
            r = dict(r, instruction=t)
            del r["slot"]
        else:
            r = dict(r, instruction=None)
        out.append(r)
    return out


def load(path: str = PATH, require_filled: bool = True) -> List[Dict[str, Any]]:
    """The prompt set; ``require_filled`` (the run) refuses unfilled slots."""
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    if require_filled:
        empty = [r["id"] for r in recs if not r.get("instruction")]
        if empty:
            raise ValueError("X18 slots not filled: %s" % ", ".join(empty))
    return recs


def dumps(recs: Sequence[Dict[str, Any]]) -> str:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs)


def write(path: str = PATH) -> List[Dict[str, Any]]:
    existing = load(path, require_filled=False) if os.path.exists(path) else None
    recs = build(existing)
    with open(path, "w", encoding="utf-8") as f:
        f.write(dumps(recs))
    return recs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", required=True,
                    help="regenerate prompts.jsonl, keeping the slots' text")
    ap.parse_args(argv)
    recs = write()
    print("%d prompts, %d slots unfilled -> %s" % (
        len(recs), sum(not r["instruction"] for r in recs), PATH))
    return 0


if __name__ == "__main__":
    sys.exit(main())
