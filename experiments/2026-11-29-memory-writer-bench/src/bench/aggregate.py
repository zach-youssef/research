"""The full run's ``results.json`` and ``results.md``, rebuilt from the stores alone (``Replay``),
so they can be regenerated without the server (``run.sh --aggregate``).

Only aggregates leave ``runs/``: metrics per tier, condition and game, per-arm payload totals,
counts. No per-cluster table of a real game, no frame, no model output on R0 (``guard``'s
grep runs over both files before they're written).

Judged on tier S (Decision D6-R0): the claims' verdicts and the rule. R0 (both conditions),
C6 (``reflection_gain_l``) and C8 (``transfer_gain_l``) are descriptive (D6-R1). C4 is judged
on ``vlm_loc_recall``.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

import prompt
from bench import calls, macguard, main as M, metrics as mx, provenance, r0data, server
from bench import units, vision, writer, x18run
from extract import guard
from score import rule, stats, tables
from score import x18 as x18score
from x18 import build as x18build

TESTS = ["shinn2023reflexion#C1", "tan2025cradle#C4"]
TOL_RE = re.compile(r"^- tolerance (\S+): (\S+)\s*$")


def verdict_c1(m: Mapping[str, Mapping[str, Any]]) -> Dict[str, str]:
    g, lo, hi = (m["learning_gain_l" + s]["value"] for s in ("", "_lo", "_hi"))
    if lo > 0 and g >= 0.05:
        v = "supports"
    elif hi < 0.02:
        v = "contradicts"
    else:
        v = "inconclusive"
    return {"verdict": v, "evidence": "learning_gain_l %.4f [%.4f, %.4f] (95%%, n %d tier S "
            "histories); criterion: supports if _lo > 0 and >= 0.05, contradicts if _hi < 0.02"
            % (g, lo, hi, m["learning_gain_l"]["n"])}


def verdict_c4(m: Mapping[str, Mapping[str, Any]],
               meta: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
    skipped = ((meta or {}).get("lv") or {}).get("skipped")
    if skipped:
        return {"verdict": "inconclusive", "evidence": "Lv not run: %s" % skipped}
    if "vlm_loc_recall" not in m:
        return {"verdict": "inconclusive", "evidence": "vlm_loc_recall not computed (no "
                "official vision projector for the L model the pilot chose)"}
    r = m["vlm_loc_recall"]
    v = ("supports" if r["value"] < 0.5 else "contradicts" if r["value"] >= 0.8
         else "inconclusive")
    return {"verdict": v, "evidence": "vlm_loc_recall %.4f [%.4f, %.4f] over %d ground-truth "
            "objects in %d frames; criterion: supports if < 0.5, contradicts if >= 0.8"
            % (r["value"], r["ci"]["low"], r["ci"]["high"], r["n"],
               m["vlm_frames"]["value"])}


def tolerances(plan: str) -> List[str]:
    with open(plan, encoding="utf-8") as f:
        return ["%s: %s" % mt.groups() for mt in (TOL_RE.match(ln) for ln in f) if mt]


def caveats() -> str:
    with open(os.path.join(r0data.SRC, "README.md"), encoding="utf-8") as f:
        text = f.read()
    i = text.index("## Caveats for results.md")
    j = text.index("\n## ", i + 3)
    body = text[i:j].split("\n", 1)[1].strip()
    return body.replace("Each item here is a known limitation that the results write-up must "
                        "state.", "").strip()


def thinking_vs_f1(us: Sequence[units.Unit], l_tabs, store: calls.Store) -> Dict[str, Any]:
    """Per tier S unit: its L calls' mean completion tokens (thinking plus answer) and its f1
    after attempt 8; their Pearson r and the f1 by token tercile."""
    tok, f1 = [], []
    for u in us:
        ks = [writer.key("L", u, "w", 0, k) for k in range(1, prompt.N_ATTEMPTS + 1)]
        tok.append(float(np.mean([store.get(k)["completion_tokens"] for k in ks])))
        f1.append(tables.f1(l_tabs[u.key][0][-1], u.oracle, u.exposure))
    t, f = np.array(tok), np.array(f1)
    r = float(np.corrcoef(t, f)[0, 1]) if t.std() > 0 and f.std() > 0 else None
    cuts = np.quantile(t, [1 / 3, 2 / 3])
    bins = np.digitize(t, cuts)
    terc = [{"tokens_mean": round(float(t[bins == b].mean()), 1),
             "f1_at8_mean": round(float(f[bins == b].mean()), 4), "n": int((bins == b).sum())}
            for b in range(3) if (bins == b).any()]
    return {"pearson_r": None if r is None else round(r, 4), "terciles": terc, "n": len(us)}


def compute(runs: str, items: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
    with open(os.path.join(runs, "full", "run.json"), encoding="utf-8") as f:
        meta = json.load(f)
    prof = server.PROFILES[meta["profile"]]
    d = os.path.join(runs, "full", prof.name)
    store = calls.Store(os.path.join(d, "store.jsonl"))
    rp = M.Replay(store)
    tier_root = r0data.tier_root(runs)
    us = M.full_units(tier_root)
    S, R0 = us["S"], us["R0"]
    m: Dict[str, Dict[str, Any]] = {}
    desc: Dict[str, Any] = {"profile": prof.name, "model": prof.model_file,
                            "fallback_9b": prof.model != "35b", "load_check": meta["load_check"]}

    # Tier S: L, C, E, O.
    chains = {u.key: [writer.l_chain(u, "w", 0)(rp)] for u in S}
    l_s = {k: [c["tables"] for c in v] for k, v in chains.items()}
    m.update(mx.tier(S, {"l": l_s}, "", stratify=False))
    m.update(mx.tier(S, {"l": l_s}, "_s_overlap", stratify=False, oracle_fn=mx.overlap_oracle))

    # R0, per condition (L and, name withheld, Lh), then per game.
    l_r0: Dict[str, Dict[str, List]] = {c: {} for c in writer.CONDS}
    ins8: Dict[tuple, Any] = {}
    for u, c, r in M.r0_chains(us):
        res = writer.l_chain(u, c, r)(rp)
        l_r0[c].setdefault(u.key, []).append(res["tables"])
        ins8[(u.key, c, r)] = res["insights8"]
    lh = {u.key: [writer.lh_tables(u, "w", r, {k: store.get(k) for k in store.keys()})
                  for r in range(2)] for u in R0}
    for c in writer.CONDS:
        arms = {"l": l_r0[c]}
        if c == "w":
            arms["lh"] = lh
        m.update(mx.tier(R0, arms, "_r0" + c, stratify=True))
        for g in units.R0_GAMES:
            gu = [u for u in R0 if u.game == g]
            m.update(mx.tier(gu, {k: {u.key: v[u.key] for u in gu} for k, v in arms.items()},
                             "_r0%s_%s" % (c, g), stratify=True))

    games = {u.key: u.game for u in R0}
    # C6 (descriptive): L f1@8 minus Lh f1@8, name withheld, paired by history and repeat.
    f8 = lambda u, tabs: [tables.f1(t[-1], u.oracle, u.exposure) for t in tabs]  # noqa: E731
    by = {u.key: u for u in R0}
    m.update(mx.paired({k: f8(by[k], l_r0["w"][k]) for k in by},
                       {k: f8(by[k], lh[k]) for k in by}, games, "reflection_gain_l"))
    # C8 (descriptive): Lx f1@1 minus L f1@1, name withheld.
    lx_f1, l1_f1, no_src = {}, {}, 0
    for u in R0:
        src = writer.lx_source(R0, u)
        a_, b_ = [], []
        for r in range(2):
            ins = ins8[(src.key, "w", r)]
            no_src += 0 if ins else 1
            t = writer.lx_call(u, r, ins)(rp)["table"]
            a_.append(tables.f1(t, u.oracle, u.exposure))
            b_.append(tables.f1(l_r0["w"][u.key][r][0], u.oracle, u.exposure))
        lx_f1[u.key], l1_f1[u.key] = a_, b_
    m.update(mx.paired(lx_f1, l1_f1, games, "transfer_gain_l"))
    desc["lx_no_source"] = no_src

    # Zero-attempt probes: S per unit; R0 one per game and condition, scored on every history.
    pr_s = {u.key: [writer.probe(u, "w", 0)(rp)["table"]] for u in S}
    m.update(mx.probe_metric(S, pr_s, "f1_probe_l"))
    for c in writer.CONDS:
        pr = {}
        for g in units.R0_GAMES:
            u0 = next(u for u in R0 if u.game == g and u.hist == 0)
            ts = [writer.probe(u0, c, r)(rp)["table"] for r in range(2)]
            pr.update({u.key: ts for u in R0 if u.game == g})
        m.update(mx.probe_metric(R0, pr, "f1_probe_l_r0" + c))

    # X18 on all 120 prompts.
    prompts = x18build.load()
    rb = x18build.run_bases(prompts, units.r0_oracles(tier_root))
    outs = x18run.outputs(prompts, {k: store.get(k) for k in store.keys()}, "X18",
                          x18run.REPEATS)
    xs = x18score.score_set(prompts, rb["bases"], outs, noop=rb["r0_noop"])
    n_u = xs["n_unambiguous"]
    for name, key, n in (("x18_exact_l", "exact", n_u), ("x18_no_collateral_l", "no_collateral",
                         n_u), ("x18_ambiguous_ok_l", "ambiguous_ok", xs["n_ambiguous"])):
        mm = mx.metric(xs[key], n)
        if mm:
            m[name] = mm
    desc["x18"] = {"noop": xs["noop"], "r0_partial_noop": rb["r0_partial_noop"],
                   "r0_unambiguous": rb["r0_unambiguous"]}

    # Schema validity and payloads, per arm. L's judged rate (the rule's condition 5) is tier
    # S's alone, as the rule is computed on S (D6-R0); R0's is reported per condition.
    pw = M.ledger_lines(d)
    st = M.stage_stats(store, pw)
    per_l = {"": lambda k: _key_tier(k) == ("S", "w"),
             "_r0w": lambda k: _key_tier(k) == ("R0", "w"),
             "_r0n": lambda k: _key_tier(k) == ("R0", "n")}
    for arm in ("L", "Lp", "Lh", "Lx", "X18"):
        for suf, keep in (per_l.items() if arm == "L" else [("", None)]):
            sa = (M.stage_stats(store, pw, keep) if keep else st).get(arm, {})
            if sa.get("calls"):
                m["schema_valid_" + arm.lower() + suf] = mx.metric(sa["schema_valid"],
                                                                   sa["calls"])
                m["truncated_share_" + arm.lower() + suf] = mx.metric(sa["truncated_share"],
                                                                      sa["stored_calls"])
    if "L" in st and st["L"].get("decode_tok_s_per_slot"):
        m["decode_tok_s_per_slot_l"] = mx.metric(st["L"]["decode_tok_s_per_slot"],
                                                 st["L"]["calls"], unit="tok/s")
    desc["thinking_vs_f1"] = thinking_vs_f1(S, l_s, store)

    # Lv.
    lv_dir = os.path.join(runs, "full", "lv")
    lv = None
    if os.path.exists(os.path.join(lv_dir, "store.jsonl")):
        lst = calls.Store(os.path.join(lv_dir, "store.jsonl"))
        if items is None:
            items = lv_items(runs)
        lv = M.lv_score(lst, items)
        m["vlm_loc_recall"] = mx.metric(lv["recall"], lv["truth"], lv["lo"], lv["hi"])
        pm = mx.metric(lv["precision"], lv["predicted"])
        if pm:
            m["vlm_loc_precision"] = pm
        m["vlm_frames"] = mx.metric(lv["frames"], lv["frames"], unit="frames")
        for g, pg in lv["per_game"].items():
            mm = mx.metric(pg["recall"], pg["truth"])
            if mm:
                m["vlm_loc_recall_" + g] = mm
        lst_st = M.stage_stats(lst, M.ledger_lines(lv_dir)).get("Lv", {})
        st["Lv"] = lst_st
        if lst_st.get("calls"):
            m["schema_valid_lv"] = mx.metric(lst_st["schema_valid"], lst_st["calls"])
        desc["lv"] = {k: lv[k] for k in ("frames", "truth", "predicted", "matched", "invalid")}

    # The rule on S (judged), and on R0 name withheld (descriptive).
    vals = {k: v["value"] for k, v in m.items()}
    desc["rule_s"] = rule.evaluate(vals, "l")
    r0v = {k.replace("_r0w", ""): v for k, v in vals.items() if "_r0w" in k
           and not k.endswith(tuple("_" + g for g in units.R0_GAMES))}
    r0v.update({k: vals[k] for k in vals if k.startswith("x18_")})
    desc["rule_r0w"] = rule.evaluate(r0v, "l")
    if "f1_at8_l_r0w" in vals:
        desc["leakage"] = rule.leakage(vals["f1_at8_l_r0w"], vals["f1_at8_l"])
        m["leakage_gap_l"] = mx.metric(desc["leakage"]["gap"], len(R0))
    if "f1_at8_l_r0n" in vals:
        m["name_shown_gain_l"] = mx.metric(vals["f1_at8_l_r0n"] - vals["f1_at8_l_r0w"], len(R0))
    m["overlap_oracle_shift_l"] = mx.metric(vals["f1_at8_l_s_overlap"] - vals["f1_at8_l"],
                                            len(S))
    desc["payloads"] = {a_: {k: s_.get(k) for k in ("calls", "tries", "bytes_out", "bytes_in",
                                                     "prompt_tokens", "cached_tokens",
                                                     "completion_tokens", "aborted_calls",
                                                     "transport_errors")}
                        for a_, s_ in st.items()}
    desc["r0_seeds"] = r0data.seeds_used(runs)
    return {"metrics": {k: v for k, v in m.items() if v is not None}, "desc": desc,
            "meta": meta}


def _key_tier(key: str) -> tuple:
    """A writer call key's (tier, condition): ``<arm>/<tier>/<game>/h<i>/<cond>/r<r>/k<k>``."""
    p = key.split("/")
    return (p[1], p[4]) if len(p) == 7 else (None, None)


def lv_items(runs: str) -> List[Dict[str, Any]]:
    """The Lv frames' truths, drawn again from the cached candidates."""
    class _NoGuard:
        rss = macguard.RssGuard(log=lambda *a: None)       # not started: check() only samples
    return M.vision_frames(_NoGuard, vision.PER_GAME)


# --------------------------------------------------------------------------- writing

def _fmt(v: Any) -> str:
    return "%.4g" % v if isinstance(v, float) else str(v)


def metrics_table(m: Mapping[str, Mapping[str, Any]]) -> List[str]:
    out = ["| Metric | Value | Unit | n | CI |", "|---|---|---|---|---|"]
    for k in sorted(m):
        v = m[k]
        ci = ("[%s, %s] at %s" % (_fmt(v["ci"]["low"]), _fmt(v["ci"]["high"]), v["ci"]["level"])
              if "ci" in v else "")
        out.append("| %s | %s | %s | %d | %s |" % (k, _fmt(v["value"]), v["unit"], v["n"], ci))
    return out


PLAN_DISK_CAP_GB = 3.0


def disk_deviation(cap_gb: float, decision: Optional[str]) -> str:
    """The D6-DISK line, from the cap that ran and the decision behind it."""
    if decision is None:
        if cap_gb != PLAN_DISK_CAP_GB:
            raise ValueError("DISK_CAP_GB is %.1f GB with no DISK_DECISION: set the user's "
                             "D6-DISK answer next to it" % cap_gb)
        return ("D6-DISK (pending user decision): the Mac output cap is the plan's %.1f GB; the "
                "R0 shards measured 4.9-5.3 GB (7.1 GB at the rollouts' peak), so a run that "
                "needs the rollouts stops before them (exit 5) until the decision raises it."
                % cap_gb)
    return ("D6-DISK (%s): the Mac output cap is %.1f GB, not the plan's %.1f GB, since the R0 "
            "shards measured 4.9-5.3 GB (7.1 GB at the rollouts' peak)."
            % (decision, cap_gb, PLAN_DISK_CAP_GB))


def deviations(rj: Mapping[str, Any], meta: Mapping[str, Any]) -> List[str]:
    """results.md's deviations from the plan, for this run."""
    lv_gpu = ((rj["env"]["servers"].get("lv") or {}).get("gpu") or {})
    card = ("the %s's %.0f GB" % (lv_gpu["name"], lv_gpu["memory_total_mib"] / 1024.0)
            if lv_gpu.get("memory_total_mib") else "the PC card's")
    out = [
        "D6-THINK a (user-approved): llama-server runs with `--reasoning-budget-message` "
        "(\"%s\"), keeping the 2,048-token thinking budget; the pilot's A/B without the "
        "message on the 5 pilot S games is descriptive (pilot.json `ab`)." % server.BUDGET_MESSAGE,
        "D6-FALLBACK a (user-approved): the fallback rule's tok/s is measured per slot at the "
        "pilot's real load; under 15 the pilot retried with `-np 3` before falling back to the "
        "9B.",
        "X18: unambiguous R0 prompts whose expected edits already hold on the real R0 oracle "
        "(no-ops) are scored apart from `x18_exact_l` (`desc.x18.noop`), since a correct no-op "
        "edit set can't be told from doing nothing.",
        "R0 exposure weights are per history (the frames of that history's 8 attempts), as on "
        "tier S.",
        "Arm H (the brief's) isn't run: the plan has no such arm; the supervisor's brief named "
        "it in error.",
        disk_deviation(macguard.DISK_CAP_GB, macguard.DISK_DECISION),
        "R0's sprite-only oracle is a death-timing agreement check (the player's track lost "
        "for 30 frames), not the plan's explosion-code cue (src/README.md caveats).",
        "R0 zero-attempt probes run once per game and condition (k = 0 descriptors don't "
        "depend on the history), 2 repeats: 8 calls, scored against every history of the game.",
    ]
    lv = meta.get("lv") or {}
    if lv.get("skipped"):
        out.append("Lv isn't run (C4 inconclusive, not judged): %s. The plan would have "
                   "downloaded the 9B's projector for it." % lv["skipped"])
    else:
        out += [
            "Lv runs on its own server config (`lv` profile: 1 slot, 16K context, "
            "`--n-cpu-moe 31`, `--mmproj`): the projector and the image tokens don't fit the "
            "4-slot text config's VRAM on %s card. The config is recorded in `env.servers.lv`."
            % card,
            "Lv frames are turned to the player's orientation before they're sent (the plan "
            "says native resolution; the board stores these vertical shooters sideways): the "
            "quarter turn comes from the game's up that `extract.r0` fits from the inputs, "
            "since the harness's `orientation` flag is still a stub (0) for both games. The "
            "player's position and the truths are moved into the turned frame."]
    return out


def write(runs: str, inv: provenance.Invocations, harness: str,
          res: Mapping[str, Any]) -> Dict[str, Any]:
    m, desc, meta = res["metrics"], res["desc"], res["meta"]
    verdicts = {TESTS[0]: verdict_c1(m), TESTS[1]: verdict_c4(m, meta)}
    gpu = next((e.get("gpu") for e in meta["servers"].values() if e.get("gpu")), None)
    rj = {
        "schema": 1, "experiment": provenance.EXP_ID,
        "date": time.strftime("%Y-%m-%d"),
        "commits": provenance.commits(harness), "inputs": provenance.inputs(),
        "exploratory": False, "tests": TESTS, "verdicts": verdicts, "metrics": dict(m),
        "seeds": sorted(set(list(units.S_SEEDS) + desc["r0_seeds"]
                            + [stats.BOOTSTRAP_SEED, vision.FRAME_SEED, loadcheck_seed()])),
        "wall_clock_s": round(inv.total_s(), 1), "invocations": inv.summary(),
        "env": provenance.env(gpu, meta["servers"]),
        "rule": {"s": desc["rule_s"], "r0_name_withheld_descriptive": desc["rule_r0w"]},
        "descriptive": {k: v for k, v in desc.items() if k not in ("rule_s", "rule_r0w",
                                                                   "r0_seeds")},
    }
    rj["env"]["llama_cpp"] = {"build": server.LLAMA_BUILD, "commit": server.LLAMA_COMMIT}
    if rj["commits"][0]["dirty"]:
        raise SystemExit("the tree is dirty: results would be exploratory")
    md = markdown(rj, desc, meta)
    out = provenance.EXPERIMENT
    text_j = json.dumps(rj, indent=1, sort_keys=True) + "\n"
    for name, text in (("results.json", text_j), ("results.md", md)):
        if guard._TIER_RE.search(text) or guard.MARKER in text:
            raise SystemExit("%s would carry R-tier data: refusing" % name)
    for name, text in (("results.json", text_j), ("results.md", md)):
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            f.write(text)
    return rj


def loadcheck_seed() -> int:
    from bench import loadcheck
    return loadcheck.LOAD_SEED


def markdown(rj: Mapping[str, Any], desc: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    sha = rj["commits"][0]["sha"]
    rs = desc["rule_s"]
    L = ["# Memory-writer benchmark (D6): results", "",
         "Experiment `%s`, run on %s at research `%s` (code id `inputs.src` `%s`). Plan: "
         "[plan.md](plan.md). Machine-readable results: [results.json](results.json)."
         % (rj["experiment"], rj["date"], sha[:7], rj["inputs"]["src"][:7]), "",
         "Arm L is `%s` (server profile `%s`)%s. The D6 rule on tier S: **L %s** (f1 bar %s; "
         "conditions %s). R0 is descriptive (Decision D6-R0); C6 and C8 are reported without "
         "a verdict (D6-R1)." % (desc["model"], desc["profile"],
                                 ", the pre-committed 9B fallback" if desc["fallback_9b"] else "",
                                 "passes" if rs["passes"] else "fails",
                                 _fmt(rs["f1_bar"]), ", ".join("%s %s" % (k, "ok" if v else
                                                                          "fails")
                                                               for k, v in rs["conditions"].items())),
         "", "## Verdicts", "", "| Claim | Verdict | Evidence |", "|---|---|---|"]
    for c, v in rj["verdicts"].items():
        L.append("| %s | %s | %s |" % (c, v["verdict"], v["evidence"]))
    L += ["", "## Metrics", "",
          "Suffixes: none = tier S (%d histories, name withheld); `_s_overlap` = tier S scored "
          "against the overlap-based oracle; `_r0w` / `_r0n` = R0 name withheld / shown (12 "
          "histories, 2 repeats), with `_<game>` per game; `lh` = the history-only ablation. "
          "Intervals are 95%% percentile bootstraps (seed %d)."
          % (rj["metrics"]["f1_at8_l"]["n"], stats.BOOTSTRAP_SEED), ""]
    L += metrics_table(rj["metrics"])
    tv = desc["thinking_vs_f1"]
    L += ["", "F1 after attempt 8 against completion tokens (thinking plus answer) per tier S "
          "history: Pearson r %s (n %d)." % (_fmt(tv["pearson_r"]), tv["n"]), "",
          "| Token tercile | Mean tokens | Mean f1@8 | n |", "|---|---|---|---|"]
    for i, t in enumerate(tv["terciles"]):
        L.append("| %d | %s | %s | %d |" % (i + 1, _fmt(t["tokens_mean"]),
                                           _fmt(t["f1_at8_mean"]), t["n"]))
    L += ["", "Payloads to TheaterPC per arm (calls, bytes out, completion tokens): "
          + "; ".join("%s %s / %s / %s" % (a, p["calls"], p["bytes_out"], p["completion_tokens"])
                      for a, p in sorted(desc["payloads"].items())) + ". Nothing went to an "
          "API.", "", "## Checks", ""]
    for name in sorted(os.listdir(os.path.join(r0data.SRC, "checks"))):
        if name.startswith("check_") and name.endswith(".py"):
            L.append("- checks/%s: passed (run.sh runs every check before the run; any "
                     "failure stops it)" % name)
    L.append("- load check (deployment): canned S game, L f1 %s against the %s minimum"
             % (_fmt(desc["load_check"]["f1"]), desc["load_check"]["min"]))
    L += ["", "## Deviations from the plan", ""] + ["- " + d for d in deviations(rj, meta)]
    if desc["fallback_9b"]:
        L.append("- The fallback rule triggered: L is Qwen3.5-9B Q4_K_M for the whole run.")
    L += ["", "## Figures", "", "- none", "", "## Reproduce", "", "```sh",
          "WB_HARNESS=<harness checkout> WB_ROM_DIR=~/roms WB_UV_BIN=<uv dir> WB_HOST=theaterpc "
          "experiments/%s/run.sh --full --profile %s" % (rj["experiment"], desc["profile"]),
          "```", "",
          "The PC's server setup (plan, \"Where it runs\") and the GPU slot are needed; the "
          "model files' sha256 must match `bench/server.py`. Expected wall clock: about %.1f h."
          % (rj["wall_clock_s"] / 3600.0),
          "Tolerances (plan.md): " + "; ".join("`%s`" % t for t in tolerances(
              os.path.join(provenance.EXPERIMENT, "plan.md"))) + ".",
          "A rerun reproduces when every criterion's verdict and the rule's L outcome are "
          "unchanged and each toleranced metric is within its tolerance.", "",
          "## Notes", "", "### Caveats", "", caveats(), ""]
    lk = desc.get("leakage")
    if lk:
        L.append("- Known-vs-unknown gap (R0 name withheld minus tier S, f1@8): %s (leakage "
                 "flag %s; descriptive, and it carries R0's label noise, above)."
                 % (_fmt(lk["gap"]), lk["leakage"]))
    L.append("- Lx calls without source insights (an invalid source call): %d."
             % desc["lx_no_source"])
    return "\n".join(L) + "\n"


def main(runs: str, inv: provenance.Invocations, harness: str,
         items: Optional[Sequence[Mapping[str, Any]]]) -> int:
    res = compute(runs, items)
    rj = write(runs, inv, harness, res)
    M.log("results:", json.dumps({c: v["verdict"] for c, v in rj["verdicts"].items()}),
          "rule passes" if rj["rule"]["s"]["passes"] else "rule fails")
    return 0
