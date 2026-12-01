"""X18's prompt set (``x18/prompts.jsonl``): the file is what ``x18.build`` generates (templates
and slots' fixed fields; the slots' text is the helper's), 120 prompts with 110 unambiguous,
every expected edit schema-valid against its table's cluster ids and each one changing the table,
no cluster named in an edit missing from its instruction, each paraphrase keeping its original's
cluster ids and numbers, and R0 prompts naming ids only. ``build.run_bases`` on synthetic R0
tables (no ROM data): it refuses a table short of c1..c12 and counts the no-op prompts."""

import re

import _util  # noqa: F401

import schema
from score import x18 as x18_score
from x18 import build

WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10, "once": 1, "twice": 2}


def numbers(text: str) -> list:
    """The numbers an instruction states, digits or words, cluster ids aside (sorted)."""
    out = [int(m) for m in re.findall(r"(?<![c0-9])[0-9]+", text.lower())]
    out += [WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in WORDS]
    return sorted(out)


def cluster_ids(text: str) -> set:
    return set(re.findall(r"\bc[0-9]{1,4}\b", text))


def _run_bases(recs) -> str:
    """run_bases on hand-made R0 tables: every cluster deadly and shootable."""
    full = {"version": schema.VERSION, "strategy": {},
            "clusters": {c: {"contact": "death", "shootable": "yes"} for c in build.r0_ids()}}
    short = {"version": schema.VERSION, "strategy": {},
             "clusters": {c: {"contact": "death"} for c in build.r0_ids()[:-1]}}
    for tabs in ({"gunbird": full}, {"gunbird": full, "s1945": short}):
        try:
            build.run_bases(recs, tabs)
        except ValueError:
            pass
        else:
            raise AssertionError("run_bases took R0 tables missing a game or c12: %s"
                                 % sorted(tabs))
    rb = build.run_bases(recs, {"gunbird": full, "s1945": full})
    assert set(rb["bases"]) == {r["id"] for r in recs}
    assert rb["r0_unambiguous"] == sum(r["base"]["table"] == "R0" and not r["ambiguous"]
                                       for r in recs)
    by = {r["id"]: r for r in recs}
    # x18-067 "Touching c4 kills you." is already held; x18-072 (shootable and hits) half held;
    # x18-068 "c9 is safe to touch." changes the table.
    assert "x18-067" in rb["r0_noop"] and "x18-072" in rb["r0_partial_noop"], rb
    assert "x18-068" not in rb["r0_noop"] + rb["r0_partial_noop"], rb
    assert not any(by[i]["ambiguous"] for i in rb["r0_noop"] + rb["r0_partial_noop"])
    for i in rb["r0_noop"]:     # the scorer: leaving a held edit out is exact
        assert x18_score.score_output(rb["bases"][i], by[i]["expected_edits"], [])["exact"], i
    # The R0 oracle's default (every cluster with no event harmless and not shootable): the
    # harmless and shootable-no prompts become no-ops, and leaving them out of exact keeps a
    # writer that never edits near 0 rather than at 8/110.
    default = {"version": schema.VERSION, "strategy": {},
               "clusters": {c: {"contact": "harmless", "shootable": "no"}
                            for c in build.r0_ids()}}
    rd = build.run_bases(recs, {"gunbird": default, "s1945": default})
    want = {"x18-065", "x18-068", "x18-071", "x18-076", "x18-079", "x18-105", "x18-106",
            "x18-110"}
    assert set(rd["r0_noop"]) == want, rd["r0_noop"]
    idle = {r["id"]: [{"edits": []}] for r in recs}
    agg = x18_score.score_set(recs, rd["bases"], idle, noop=rd["r0_noop"])
    assert agg["exact"] <= 0.04 and agg["n_unambiguous"] == 110 - len(want), agg
    assert agg["noop"]["n"] == len(want) and agg["ambiguous_ok"] == 1.0, agg
    return "%d no-op, %d partial; on the default table %d no-ops, an idle writer exact %.3f" % (
        len(rb["r0_noop"]), len(rb["r0_partial_noop"]), len(want), agg["exact"])


def run() -> str:
    recs = build.load(require_filled=False)
    assert build.dumps(recs) == build.dumps(build.build(recs)), \
        "prompts.jsonl differs from x18.build (rerun python -m x18.build --write)"
    ids = [r["id"] for r in recs]
    assert ids == ["x18-%03d" % i for i in range(1, 121)], ids
    by_src = {s: [r for r in recs if r["source"] == s]
              for s in ("template", "paraphrase", "ambiguous")}
    assert [len(v) for v in by_src.values()] == [80, 30, 10]
    assert sum(not r["ambiguous"] for r in recs) == 110
    assert {r["kind"] for r in by_src["template"]} >= set(build.KINDS), "a kind never used"
    tables = {}
    for r in recs:
        b = r["base"]
        key = (b["table"], b.get("seed", b.get("game")))
        if key not in tables:
            tables[key] = build.base_table(b)
        t = tables[key]
        cids = (build.r0_ids() if b["table"] == "R0"
                else sorted(t["clusters"], key=lambda c: int(c[1:])))
        if r["ambiguous"]:
            assert r["expected_edits"] == [], r["id"]
        else:
            assert r["expected_edits"], r["id"]
            edits = [schema.parse_edit(e, cids) for e in r["expected_edits"]]
            assert edits == r["expected_edits"], r["id"]     # stored normalised
            # Each edit does something: a field changes, or (R0's empty stand-in) gets a value.
            for e in edits:
                assert not build._held(t, e), (r["id"], e)
            assert x18_score.score_output(t, edits, edits) == {"exact": True,
                                                               "no_collateral": True}
        text = r["instruction"]
        if text is None:
            assert r["source"] != "template" and r["slot"], r["id"]
            continue
        assert "slot" not in r, r["id"]
        named = cluster_ids(text)
        assert named <= set(cids), (r["id"], named)
        wanted = {e["cluster"] for e in r["expected_edits"] if "cluster" in e} | \
                 {c for e in r["expected_edits"] if e["op"] == "set_strategy"
                  and isinstance(e["value"], list) for c in e["value"] if c != "all"}
        assert wanted <= named, (r["id"], wanted, named)
        if b["table"] == "R0":
            assert set(r) <= {"id", "source", "kind", "base", "instruction", "expected_edits",
                              "ambiguous", "of"}, r["id"]
    for r in by_src["paraphrase"]:
        src = recs[ids.index(r["of"])]
        assert src["source"] == "template" and r["expected_edits"] == src["expected_edits"]
        assert r["base"] == src["base"] and r["instruction"] != src["instruction"], r["id"]
        if r["instruction"] is not None:
            assert cluster_ids(r["instruction"]) == cluster_ids(src["instruction"]), r["id"]
            assert numbers(r["instruction"]) == numbers(src["instruction"]), \
                (r["id"], numbers(r["instruction"]), numbers(src["instruction"]))
    nb = _run_bases(recs)
    try:
        build.load()
    except ValueError:
        unfilled = sum(r["instruction"] is None for r in recs)
    else:
        unfilled = 0
    return ("120 prompts (80 templates over %d tables, 30 paraphrase and 10 ambiguous slots), "
            "expected edits valid and applied; %d slots unfilled; R0 bases on a hand table: %s"
            % (len(tables), unfilled, nb))
