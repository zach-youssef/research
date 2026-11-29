"""The metrics, the decision rules and the results files (the experiment's venv: numpy only).

`analyse(arms)` turns each arm's episodes (and action log) into the plan's metrics and the
four rules' outcomes; `results_json` adds the eval block and the run's record; `tables_md`
writes the tables that results.md quotes. The full run calls `write` on the committed eval
directories; the smoke on its own, or on synthetic scores where it has no runs.
"""

import hashlib
import json
import os
import subprocess

import numpy as np

import action_log
import bootstrap
from config import (ARMS, BOOT_SEED_DIFF, BOOT_SEED_MEAN, C18_DQN, C18_JOWA150M_FINETUNED_PLANNING,
                    C18_RANDOM, CONFIDENCE, DIFFS, EVAL_KEY, EXP_DIR, EXP_ID, JOWA_ARMS,
                    JOWA_COMMIT, RESAMPLES, SEEDS, VARIANTS)

FULL = ["NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN", "UPRIGHT", "UPLEFT", "DOWNRIGHT",
        "DOWNLEFT", "UPFIRE", "RIGHTFIRE", "LEFTFIRE", "DOWNFIRE", "UPRIGHTFIRE", "UPLEFTFIRE",
        "DOWNRIGHTFIRE", "DOWNLEFTFIRE"]
EFFECTS = [0, 2, 3, 4, 5, 6, 7, 8, 9]
FIRE_VARIANTS = [1] + list(range(10, 18))
RUN_FILES = ("protocol.toml", "run.json", "episodes.jsonl")
OUTPUTS = ("results.json", "results.md", "figures/", "eval/")

RULES = [  # (rule, metric, above, below, neither)
    ("R1 borrowing, 9-action mask", "diff_berzerk_mask9_vs_mspacman_mask9",
     "borrowing helps", "borrowing hurts", "no detectable difference"),
    ("R2 borrowing, all 18 vs MsPacman's own", "diff_berzerk_full18_vs_mspacman_mask9",
     "borrowing helps", "borrowing hurts", "no detectable difference"),
    ("R3 the mask, borrowed embedding", "diff_berzerk_mask9_vs_berzerk_full18",
     "the 9-action mask helps", "the mask hurts", "no detectable difference"),
] + [
    ("R4 above random: %s" % a, "diff_%s_vs_random_full18" % a, "above random", "below random",
     "not distinguishable from random") for a in JOWA_ARMS
]


def effect(a):
    name = FULL[a]
    base = name[:-4] if name.endswith("FIRE") else name
    return FULL.index(base or "NOOP")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_arm(run_dir, log_path):
    """An arm's run.json, episodes (in episode order) and per-episode actions (or None)."""
    with open(os.path.join(run_dir, "run.json"), encoding="utf-8") as f:
        run = json.load(f)
    with open(os.path.join(run_dir, "episodes.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows.sort(key=lambda r: (r["policy_seed"], r["env_seed"], r["episode"]))
    actions = action_log.read_log(log_path) if log_path and os.path.isfile(log_path) else None
    if actions is not None:
        steps = [r["steps"] for r in rows]
        got = [len(e) for e in actions]
        if got != steps:
            raise SystemExit("%s: the action log's episode lengths %s aren't episodes.jsonl's "
                             "steps %s" % (log_path, got, steps))
    return {"dir": run_dir, "run": run, "rows": rows, "actions": actions}


def action_shares(actions):
    flat = np.concatenate([np.asarray(e, dtype=np.int64) for e in actions if e]) \
        if any(actions) else np.zeros(0, dtype=np.int64)
    counts = np.bincount(flat, minlength=18)[:18]
    total = int(counts.sum())
    share = counts / total if total else np.zeros(18)
    eff = np.zeros(18)
    for a in range(18):
        eff[effect(a)] += share[a]
    return {"steps": total, "ale": [float(x) for x in share],
            "effect": {FULL[e]: float(eff[e]) for e in EFFECTS},
            "fire": float(share[1]), "fire_variants": float(share[FIRE_VARIANTS].sum())}


def analyse(arms):
    """`arms`: {arm: load_arm(...)}, every arm of ARMS. The metrics and the rules' outcomes."""
    scores = {a: np.array([float(r["score"]) for r in arms[a]["rows"]]) for a in ARMS}
    metrics, per_arm = {}, {}
    for a in ARMS:
        s = scores[a]
        low, high = bootstrap.mean_ci(s, resamples=RESAMPLES, seed=BOOT_SEED_MEAN,
                                      confidence=CONFIDENCE)
        metrics["mean_score_" + a] = {"value": float(s.mean()), "unit": "points", "n": int(s.size),
                                      "ci": {"low": low, "high": high, "level": CONFIDENCE}}
        rows = arms[a]["rows"]
        run = arms[a]["run"]
        per_arm[a] = {
            "episodes": len(rows),
            "truncated": sum(1 for r in rows if r["truncated"]),
            "mean": float(s.mean()), "ci": [low, high], "sd": float(s.std(ddof=1)) if s.size > 1 else 0.0,
            "median": float(np.median(s)), "min": float(s.min()), "max": float(s.max()),
            "steps_per_episode": float(np.mean([r["steps"] for r in rows])),
            "ms_per_step": float(run["policy_ms_per_step"]),
            "wall_s": float(run["wall_s"]),
            "dqn_normalised_c18": (float(s.mean()) - C18_RANDOM) / (C18_DQN - C18_RANDOM),
            "actions": action_shares(arms[a]["actions"]) if arms[a]["actions"] is not None else None,
        }
    diffs = bootstrap.diff_cis({a: scores[a] for a in ARMS}, DIFFS, resamples=RESAMPLES,
                               seed=BOOT_SEED_DIFF, confidence=CONFIDENCE)
    for name, (point, low, high) in diffs.items():
        x, y = DIFFS[name]
        metrics[name] = {"value": point, "unit": "points", "n": int(scores[x].size + scores[y].size),
                         "ci": {"low": low, "high": high, "level": CONFIDENCE}}
    rules = []
    for rule, metric, above, below, neither in RULES:
        ci = metrics[metric]["ci"]
        rules.append({"rule": rule, "metric": metric, "value": metrics[metric]["value"],
                      "low": ci["low"], "high": ci["high"],
                      "outcome": bootstrap.outcome(ci["low"], ci["high"], above, below, neither)})
    a = per_arm["berzerk_full18"]["actions"]
    if a is not None:
        metrics["fire_variant_share_berzerk_full18"] = {"value": a["fire_variants"], "unit": "1",
                                                        "n": a["steps"]}
    for arm in ARMS:
        metrics["steps_per_episode_" + arm] = {"value": per_arm[arm]["steps_per_episode"],
                                               "unit": "steps", "n": per_arm[arm]["episodes"]}
    return {"metrics": metrics, "per_arm": per_arm, "rules": rules}


def git(*args):
    return subprocess.run(["git"] + list(args), check=True, capture_output=True,
                          text=True).stdout.strip()


def dirty():
    """`git status --porcelain` outside the experiment's outputs (docs/experiments.md)."""
    out = []
    for line in git("status", "--porcelain", "--untracked-files=all").splitlines():
        path = line[3:]
        rel = path[len(EXP_DIR) + 1:] if path.startswith(EXP_DIR + "/") else None
        if rel is not None and any(rel == o or (o.endswith("/") and rel.startswith(o))
                                   for o in OUTPUTS):
            continue
        out.append(line)
    return out


def eval_block(arms, protocol_sha1):
    runs, aggregates = {}, {}
    for a in ARMS:
        run = arms[a]["run"]
        rel = os.path.relpath(arms[a]["dir"], EXP_DIR)
        rows = arms[a]["rows"]
        games = {}
        for g in run["games"]:
            gr = [r for r in rows if r["game"] == g]
            games[g] = {"episodes": len(gr), "truncated": sum(1 for r in gr if r["truncated"]),
                        "raw": [float(np.mean([r["score"] for r in gr]))]}
        runs[a] = {
            "dir": rel,
            "sha256": {n: sha256(os.path.join(arms[a]["dir"], n)) for n in RUN_FILES},
            "variant": VARIANTS[a],
            "policy": run["policy"],
            "harness": run["harness"],
            "seeds_are": "sampling_seeds",
            "games": games,
        }
        aggregates["run_mean_" + a] = {
            "statistic": "mean", "params": {}, "runs": [a], "scores": "raw",
            "point": float(np.mean([s["raw"][0] for s in games.values()])), "ci": None,
        }
    return {"protocol_sha1": protocol_sha1, "runs": runs, "normalisation": None,
            "aggregates": aggregates, "published": []}


def results_json(arms, analysis, *, date, wall_clock_s, env):
    shas = {arms[a]["run"]["protocol_sha1"] for a in ARMS}
    if len(shas) != 1:
        raise SystemExit("the arms ran under different protocols: %s" % sorted(shas))
    harness = {arms[a]["run"]["harness"]["git_sha"] for a in ARMS}
    if len(harness) != 1:
        raise SystemExit("the arms ran on different harness builds: %s" % sorted(harness))
    head = git("rev-parse", "HEAD")
    is_dirty = bool(dirty())
    inputs = {}
    for k in ("src", "run.sh", "requirements.txt"):
        try:
            inputs[k] = git("rev-parse", "HEAD:%s/%s" % (EXP_DIR, k))
        except subprocess.CalledProcessError:
            if not is_dirty:
                raise SystemExit("can't fingerprint %s on a clean tree" % k)
            inputs[k] = "0" * 40
    return {
        "schema": 1,
        "experiment": EXP_ID,
        "date": date,
        "commits": [
            {"repo": "research", "sha": head, "dirty": is_dirty},
            {"repo": "game-transformer-harness", "sha": harness.pop(), "dirty": False},
            {"repo": "JOWA (github.com/CJReinforce/JOWA, upstream; runs/gthbaselines/JOWA)",
             "sha": JOWA_COMMIT, "dirty": False},
        ],
        "inputs": inputs,
        "exploratory": is_dirty,
        "tests": [],
        "verdicts": {},
        "metrics": analysis["metrics"],
        "seeds": SEEDS,
        "wall_clock_s": wall_clock_s,
        "env": env,
        "eval": {EVAL_KEY: eval_block(arms, shas.pop())},
    }


def _f(x, d=1):
    return ("%%.%df" % d) % x


def tables_md(analysis, extra):
    """The tables results.md quotes, as markdown."""
    pa = analysis["per_arm"]
    out = ["### Scores (32 chained episodes of atari-ms-pacman per arm)", "",
           "| Arm | Episodes | Truncated | Mean | 95% CI | SD | Median | Min-max | Steps/episode "
           "| Policy ms/step | DQN-normalised (C18 refs, context) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        p = pa[a]
        out.append("| `%s` | %d | %d | %s | %s to %s | %s | %s | %s-%s | %s | %s | %s |" % (
            a, p["episodes"], p["truncated"], _f(p["mean"]), _f(p["ci"][0]), _f(p["ci"][1]),
            _f(p["sd"]), _f(p["median"]), _f(p["min"], 0), _f(p["max"], 0),
            _f(p["steps_per_episode"]), _f(p["ms_per_step"], 2), _f(p["dqn_normalised_c18"], 3)))
    out += ["", "### Differences and decision rules", "",
            "| Rule | Metric | Difference | 95% CI | Outcome |", "|---|---|---|---|---|"]
    for r in analysis["rules"]:
        out.append("| %s | `%s` | %s | %s to %s | **%s** |" % (
            r["rule"], r["metric"], _f(r["value"]), _f(r["low"]), _f(r["high"]), r["outcome"]))
    if all(pa[a]["actions"] is not None for a in ARMS):
        out += ["", "### Action shares by effect on Ms. Pac-Man (FIRE = NOOP, DIR+FIRE = DIR)", "",
                "| Arm | " + " | ".join(FULL[e] for e in EFFECTS) + " | FIRE | any fire variant |",
                "|---|" + "---|" * (len(EFFECTS) + 2)]
        for a in ARMS:
            s = pa[a]["actions"]
            out.append("| `%s` | " % a + " | ".join(_f(s["effect"][FULL[e]], 3) for e in EFFECTS)
                       + " | %s | %s |" % (_f(s["fire"], 3), _f(s["fire_variants"], 3)))
        out += ["", "ALE action shares (0-17, %s):" % ", ".join(FULL), ""]
        for a in ARMS:
            out.append("- `%s`: %s" % (a, " ".join(_f(x, 3) for x in pa[a]["actions"]["ale"])))
    for k, v in extra.items():
        out += ["", "### " + k, ""] + v
    return "\n".join(out) + "\n"


def synthetic_arms():
    """Stand-in arms for a smoke without weights or ROMs (CI): scores and actions from a
    seeded generator, in load_arm's shape. Never written to results.json."""
    rng = np.random.default_rng(2026)
    arms = {}
    for i, a in enumerate(ARMS):
        steps = rng.integers(500, 900, size=32)
        rows = [{"game": "atari-ms-pacman", "policy_seed": 0, "env_seed": 0, "episode": e,
                 "score": float(rng.integers(100, 400) + 50 * i), "steps": int(steps[e]),
                 "truncated": False} for e in range(32)]
        acts = [list(rng.integers(0, 18 if a.endswith("18") else 10, size=int(n))) for n in steps]
        acts = [[x if x != 1 or a.endswith("18") else 0 for x in ep] for ep in acts]
        arms[a] = {"dir": None, "rows": rows, "actions": acts,
                   "run": {"policy_ms_per_step": 1.0, "wall_s": 1.0}}
    return arms
