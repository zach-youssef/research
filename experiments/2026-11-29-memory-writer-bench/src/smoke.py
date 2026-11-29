"""The smoke: 2 tiny tier S games through O, C, E and a stand-in writer, the scorer, the
rule and X18 scoring on a tiny prompt set. No network; writes one JSON file.

The stand-in writer turns C's table after each attempt into an edit list, which goes through
``schema.parse_output`` and ``schema.apply_edits`` as a model's output would. W5 replaces it
with the recorded-response stub client.

Usage: python smoke.py --out <dir>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import schema  # noqa: E402
import synth  # noqa: E402
from score import baselines, rule, stats, tables, x18  # noqa: E402

SEEDS = (0, 1)


def stand_in_writer(summaries, ids, table):
    """One writer step: the edits that turn ``table`` into C's table, as a parsed output."""
    target = baselines.counting_table(summaries, ids)
    out = schema.parse_output({"edits": schema.table_to_edits(target, 0.8),
                               "insights": ["stand-in: counting rules"]},
                              ids, "writer")
    return schema.apply_edits(table, out["edits"], ids), out


def run_game(seed, cfg):
    g = synth.generate_game(seed, cfg)
    h = synth.simulate_history(g, cfg)
    ids = h["cluster_ids"]
    w = h["exposure"]
    oracle = tables.oracle_table([a["privileged"] for a in h["attempts"]], ids)
    summaries = [a["summary"] for a in h["attempts"]]
    curves = {"o": [], "c": [], "e": [], "w": []}
    table = schema.empty_table()
    valid = 0
    for k in range(len(summaries) + 1):
        seen = summaries[:k]
        if k:
            table, _ = stand_in_writer(seen, ids, table)
            valid += 1
        curves["o"].append(tables.f1(oracle, oracle, w))
        curves["c"].append(tables.f1(baselines.counting_table(seen, ids), oracle, w))
        curves["e"].append(tables.f1(baselines.evidence_ceiling_table(seen, oracle), oracle, w))
        curves["w"].append(tables.f1(table, oracle, w))
    final = {"c": baselines.counting_table(summaries, ids), "w": table}
    extra = {}
    for arm, t in final.items():
        extra["deadly_recall_" + arm] = tables.deadly_recall(t, oracle, w)
        extra["false_harmless_" + arm] = tables.false_harmless(t, oracle, w)
    return {"game": g["game_id"], "n_clusters": len(ids), "curves": curves,
            "schema_valid": valid / len(summaries), **extra}


def x18_tiny():
    prompts = [
        {"id": "p1", "ambiguous": False, "expected_edits": [
            {"op": "set", "cluster": "c1", "field": "contact", "value": "death",
             "confidence": 1.0}]},
        {"id": "p2", "ambiguous": True, "expected_edits": []},
    ]
    outputs = {
        "p1": [schema.parse_output({"edits": prompts[0]["expected_edits"]}, ["c1"], "x18")],
        "p2": [schema.parse_output({"edits": [], "question": "which one?"}, ["c1"], "x18")],
    }
    return x18.score_set(prompts, outputs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    cfg = synth.SMOKE
    games = [run_game(s, cfg) for s in SEEDS]
    last = cfg.n_attempts
    metrics = {}
    curves = {}
    for arm in ("o", "c", "e", "w"):
        lc = stats.learning_curve({g["game"]: {"game": g["game"], "curves": [g["curves"][arm]]}
                                   for g in games}, first=1, last=last)
        curves[arm] = lc
        metrics["f1_at8_" + arm] = lc["curve"][last]
        metrics["learning_gain_%s_lo" % arm] = lc["gain"]["lo"]
    for arm in ("c", "w"):
        for m in ("deadly_recall", "false_harmless"):
            metrics["%s_%s" % (m, arm)] = stats.mean_defined([g["%s_%s" % (m, arm)]
                                                              for g in games])
    xs = x18_tiny()
    metrics["x18_exact_w"], metrics["x18_no_collateral_w"] = xs["exact"], xs["no_collateral"]
    metrics["schema_valid_w"] = float(sum(g["schema_valid"] for g in games) / len(games))
    for g in games:
        for k, (fc, fe) in enumerate(zip(g["curves"]["c"], g["curves"]["e"])):
            if fe < fc - 1e-12:
                raise SystemExit("%s attempt %d: E < C" % (g["game"], k))
        if any(v != 1.0 for v in g["curves"]["o"]):
            raise SystemExit("%s: O isn't 1.0" % g["game"])
    if xs["exact"] != 1.0 or xs["no_collateral"] != 1.0 or xs["ambiguous_ok"] != 1.0:
        raise SystemExit("x18 scoring of the tiny set is wrong: %r" % (xs,))
    decision = rule.evaluate(metrics, "w")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / (1 << 20) if sys.platform == "darwin" else rss / 1024
    out = {"note": "smoke at toy size; the stand-in writer is C's table, so these numbers mean "
                   "nothing beyond the pipeline running",
           "config": dataclasses.asdict(cfg),
           "games": games, "curves": curves, "metrics": metrics, "x18": xs,
           "rule_w": decision, "wall_s": round(time.time() - t0, 3),
           "peak_rss_mb": round(rss_mb, 1)}
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "smoke.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True, default=list)
        f.write("\n")
    print("smoke: %d games, f1@%d C %.3f E %.3f W %.3f; rule(w) passes=%s; peak RSS %.0f MB; %s"
          % (len(games), last, metrics["f1_at8_c"], metrics["f1_at8_e"], metrics["f1_at8_w"],
             decision["passes"], rss_mb, path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
