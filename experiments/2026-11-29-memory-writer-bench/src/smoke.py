"""The smoke: 2 tiny tier S games through O, C, E and the writer pipeline, the scorer, the
rule and X18 scoring on a tiny prompt set. No network; writes under ``--out`` only.

The writer ("w") is arm L's real path with the server swapped out: ``prompt.build_messages``
(incremental, name withheld), ``clients.local.LocalClient`` with its ledger and payload log
under ``<out>/writer/``, and ``checks/recorded.RecordedTransport`` serving
``checks/fixtures/smoke_recorded.json`` instead of llama-server. Those responses are C's table
after each attempt (``checks/smoke_fixture.py``), one of them after a retry, so the numbers
mean nothing beyond the pipeline running. The transport answers only the request recorded for
each call (its attempt number and the sha256 of its messages), so a changed or broken prompt
fails the smoke, and the writer's curve must equal C's.

Usage: python smoke.py --out <dir>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import resource
import shutil
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "checks"))

import prompt  # noqa: E402
import schema  # noqa: E402
import smoke_fixture  # noqa: E402
import synth  # noqa: E402
from clients import local  # noqa: E402
from recorded import RecordedTransport  # noqa: E402
from score import baselines, rule, stats, tables, x18  # noqa: E402

SEEDS = smoke_fixture.SEEDS
# Stand-ins for W3's recorded server settings; the transport never sends them anywhere.
STUB_SERVER = local.ServerConfig(
    base_url="http://127.0.0.1:8080", model="recorded-stub", timeout_s=60.0, max_tokens=3072,
    sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
    enable_thinking=True)


def writer_step(client, game, history, k, table):
    """One writer call after attempt ``k``; returns the new table and whether it was valid."""
    ids = history["cluster_ids"]
    msgs = prompt.build_messages(
        mode="incremental", k=k, descriptors=synth.descriptors(game, history, k),
        summaries=[a["summary"] for a in history["attempts"][:k]], table=table,
        name_shown=False, game_name=None)
    res = client.call(smoke_fixture.call_key(game["game_id"], k, 0), msgs, ids, "writer",
                      repeat=0)
    if not res.valid:
        return table, False
    return schema.apply_edits(table, res.output["edits"], ids), True


def run_game(seed, cfg, client):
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
            table, ok = writer_step(client, g, h, k, table)
            valid += ok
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
    bases = {p["id"]: schema.empty_table() for p in prompts}
    return x18.score_set(prompts, bases, outputs, noop=())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    cfg = synth.SMOKE
    wdir = os.path.join(args.out, "writer")
    shutil.rmtree(wdir, ignore_errors=True)    # the logs are append-only
    fx = smoke_fixture.load()
    transport = RecordedTransport(fx["calls"], expect=fx["expect"])
    client = local.LocalClient(STUB_SERVER, "w", wdir, transport=transport)
    games = [run_game(s, cfg, client) for s in SEEDS]
    if transport.unused():
        raise SystemExit("recorded calls never made: %s" % transport.unused())
    ledger = local.ledger_totals(local.read_ledger(client.ledger_path), warmup_calls=0)["w"]
    n_calls = len(SEEDS) * cfg.n_attempts
    if (ledger["calls"], ledger["tries"], ledger["retries"]) != (n_calls, n_calls + 1, 1):
        raise SystemExit("writer ledger: %r" % (ledger,))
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
    metrics["schema_valid_w"] = ledger["schema_valid"]
    if metrics["schema_valid_w"] != 1.0:
        raise SystemExit("the recorded writer calls should all be valid after the retry")
    for g in games:
        for k, (fc, fe) in enumerate(zip(g["curves"]["c"], g["curves"]["e"])):
            if fe < fc - 1e-12:
                raise SystemExit("%s attempt %d: E < C" % (g["game"], k))
        if any(v != 1.0 for v in g["curves"]["o"]):
            raise SystemExit("%s: O isn't 1.0" % g["game"])
        # The recorded answers are C's table after each attempt, so the writer's curve is C's.
        if g["curves"]["w"] != g["curves"]["c"]:
            raise SystemExit("%s: the stand-in writer's curve %r isn't C's %r"
                             % (g["game"], g["curves"]["w"], g["curves"]["c"]))
    if xs["exact"] != 1.0 or xs["no_collateral"] != 1.0 or xs["ambiguous_ok"] != 1.0:
        raise SystemExit("x18 scoring of the tiny set is wrong: %r" % (xs,))
    decision = rule.evaluate(metrics, "w")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / (1 << 20) if sys.platform == "darwin" else rss / 1024
    out = {"note": "smoke at toy size; the recorded writer responses are C's table, so these "
                   "numbers mean nothing beyond the pipeline running",
           "writer_ledger": ledger,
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
