"""Entry point behind run.sh: --smoke, --sample, --label [--roles] [--export], and the full run."""

import argparse
import datetime
import glob
import json
import os
import platform
import subprocess
import sys
import time

SRC = os.path.dirname(os.path.realpath(__file__))  # realpath: provenance() fails through a symlinked $TMPDIR
EXP = os.path.dirname(SRC)
EXP_ID = os.path.basename(EXP)
sys.path.insert(0, SRC)

import analysis  # noqa: E402
import roles as R  # noqa: E402
from checks import check_alignment, check_grouping, check_labeller, check_metrics, check_shard_format  # noqa: E402
from labels import dump_json, load_json  # noqa: E402
from shard_io import Shard, sha256_file  # noqa: E402

LABELS_DIR = os.path.join(SRC, "labels")
SEEDS = [0, 1, 2]
# Experimenter wall clock spent so far (results.md Deviations), against plan.md's
# budget_wall_min 60 (45 the run's share); update it before each results commit.
BUDGET_SPENT_MIN = 110


def runs_dir(*p):
    root = os.environ.get("X3_RUNS") or os.path.join(os.path.dirname(os.path.dirname(EXP)), "runs", EXP_ID)
    return os.path.join(root, *p)


def log_check(lines, name, kind, what, fn, *a, **kw):
    t = time.time()
    res = fn(*a, **kw)
    line = "- %s (%s): %s; %s (%.1f s)" % (name, kind, what, res, time.time() - t)
    print(line, flush=True)
    lines.append("- %s (%s): %s; %s" % (name, kind, what, res))


def generic_checks(lines):
    log_check(lines, "check_grouping", "Hypothesis", "arm partitions invariant to list permutation, symmetric links, singleton merge rate 0", check_grouping.run)
    log_check(lines, "check_metrics", "Hypothesis", "Hungarian = brute-force maximum matching (with and without a prediction mask), metrics invariant to id renaming and frame order, self-score F1 1, hidden-only predictions never match", check_metrics.run)


def shard_dir_or_die():
    d = os.environ.get("X3_SHARD_DIR")
    if not d or not os.path.isdir(d):
        raise SystemExit("set X3_SHARD_DIR to the directory with the four Psikyo shards")
    return d


def open_by_frames_json(shard_dir, fj, check_hash=True):
    out = {}
    for info in fj["shards"]:
        p = os.path.join(shard_dir, info["file"])
        if check_hash:
            h = sha256_file(p)
            if h != info["sha256"]:
                raise SystemExit("shard %s: sha256 %s differs from frames.json's %s" % (p, h, info["sha256"]))
        out[info["source_id"]] = Shard(p)
    return out


# --- results ------------------------------------------------------------------

def git(*a):
    return subprocess.check_output(["git", "-C", EXP] + list(a), text=True).strip()


def provenance():
    sha = git("rev-parse", "HEAD")
    rel = os.path.relpath(EXP, git("rev-parse", "--show-toplevel"))
    status = git("status", "--porcelain", "--untracked-files=all")
    own = {rel + "/results.json", rel + "/results.md"}
    dirty_lines = [l for l in status.splitlines() if l[3:] not in own and not l[3:].startswith(rel + "/figures/")]
    inputs = {}
    for p in ("src", "run.sh", "requirements.txt"):
        inputs[p] = git("rev-parse", "HEAD:%s/%s" % (rel, p))
    return sha, bool(dirty_lines), inputs, dirty_lines


def env_block():
    freeze = os.environ.get("X3_PIP_FREEZE", "")
    pk = [l for l in open(freeze).read().splitlines() if l.strip()] if freeze and os.path.exists(freeze) else []
    mac = platform.mac_ver()[0]
    os_s = ("macOS %s %s" % (mac, platform.machine())) if mac else "%s %s %s" % (platform.system(), platform.release(), platform.machine())
    return {"python": platform.python_version(), "os": os_s, "packages": pk, "gpu": None}


def results_json(out, read, wall, prov=None):
    metrics = dict(out)
    metrics.update(read)
    if prov is None:
        sha, dirty, inputs = "0" * 40, True, {"src": "0" * 40, "run.sh": "0" * 40, "requirements.txt": "0" * 40}
    else:
        sha, dirty, inputs, _ = prov
    return {
        "schema": 1,
        "experiment": EXP_ID,
        "date": datetime.date.today().isoformat(),
        "commits": [{"repo": "research", "sha": sha, "dirty": dirty}],
        "inputs": inputs,
        "exploratory": bool(dirty),
        "tests": [],
        "verdicts": {},
        "metrics": metrics,
        "seeds": SEEDS,
        "wall_clock_s": round(wall, 1),
        "env": env_block(),
    }


def fmt(v):
    if isinstance(v, float):
        return ("%.4f" % v).rstrip("0").rstrip(".") if v != int(v) or abs(v) < 1 else "%g" % v
    return str(v)


def metric_rows(ms, names):
    rows = []
    for k in names:
        m = ms[k]
        ci = "[%s, %s] at %s" % (fmt(m["ci"]["low"]), fmt(m["ci"]["high"]), m["ci"]["level"]) if "ci" in m else ""
        rows.append("| %s | %s | %s | %s | %s |" % (k, fmt(m["value"]), m["unit"], m["n"], ci))
    return rows


def decision_lines(dec, out):
    L = []
    for g, d in dec["games"].items():
        arms = ", ".join("%s F1 %s merge %s oversplit %s%s" % (a, fmt(v["f1"]), fmt(v["merge"]), fmt(v["oversplit"]), " (passes)" if v["passes"] else "")
                         for a, v in d["arms"].items())
        rule = d["R1_rule"]
        L.append("| R1 grouping rule, %s | %s%s | %s |" % (g, rule if rule else "no passing arm: the next step is the user's call", " (marginal)" if d["R1_marginal"] else "", arms))
        L.append("| R2 role tables, %s | %s%s | role_acc_motion_table_%s %s, unseen_code_rate_%s %s; criterion >= 0.90 and <= 0.10 |" % (
            g, "use the code -> role table" if d["R2_role_tables"] else "role targets need more labelled frames", " (marginal)" if d["R2_marginal"] else "",
            g, fmt(out["role_acc_motion_table_%s" % g]["value"]), g, fmt(out["unseen_code_rate_%s" % g]["value"])))
        L.append("| R3 target semantics, %s | %s%s | hidden_rate_%s %s, unsprited_object_rate_%s %s; filter needed if either >= 0.05 |" % (
            g, "visibility filter needed" if d["R3_visibility_filter_needed"] else "use the list's visible flag", " (marginal)" if d["R3_marginal"] else "",
            g, fmt(out["hidden_rate_%s" % g]["value"]), g, fmt(out["unsprited_object_rate_%s" % g]["value"])))
    L.append("| Psikyo per-hardware rule | %s | both games' R1 rules |" % (dec["per_hardware_rule"] or "none (games differ, or a table/no rule)"))
    return L


def tolerance_lines():
    lines = []
    for l in open(os.path.join(EXP, "plan.md")).read().splitlines():
        if l.startswith("- tolerance "):
            lines.append(l)
    return lines


def results_md(rj, out, read, dec, check_lines, deviations, notes, wall_note):
    sha = rj["commits"][0]["sha"][:7]
    L = ["# Grouping Psikyo hardware sprites into game objects (X3): results", "",
         "Experiment `%s`, run on %s at research `%s` (code id `inputs.src` `%s`). Plan:" % (EXP_ID, rj["date"], sha, rj["inputs"]["src"][:7]),
         "[plan.md](plan.md). Machine-readable results: [results.json](results.json).", "",
         "## Verdicts", "",
         "No claim is tested (`claims: []`); the plan's pre-registered decision rules give these decisions.",
         "Label-noise margin (1 - relabel_object_f1): %s." % fmt(dec["noise_margin"]), "",
         "| Decision | Outcome | Evidence |", "|---|---|---|"]
    L += decision_lines(dec, out)
    L += ["", "## Metrics", "", "Decision metrics (toleranced):", "", "| Metric | Value | Unit | n | CI |", "|---|---|---|---|---|"]
    L += metric_rows(rj["metrics"], sorted(out))
    L += ["", "Readouts (not decided on, not compared when reproducing), split by where they come from:"]
    for origin, what, _ in analysis.READOUT_ORIGINS:
        names = sorted(k for k in read if analysis.readout_origin(k) == origin)
        if not names:
            continue
        L += ["", "Readouts %s:" % what, "", "| Metric | Value | Unit | n | CI |", "|---|---|---|---|---|"]
        L += metric_rows(rj["metrics"], names)
    L += ["", "## Checks", ""] + check_lines
    L += ["", "## Deviations from the plan", ""] + (deviations or ["- none"])
    L += ["", "## Figures", "", "- none (frame overlays are ROM-derived and stay in `runs/`)"]
    L += ["", "## Reproduce", "", "```sh", "X3_SHARD_DIR=~/code/.supervisor/scratch/attract-capture/shards experiments/%s/run.sh" % EXP_ID, "```", "",
          wall_note + " Tolerances from plan.md:", ""] + tolerance_lines()
    L += ["", "A rerun reproduces when every decision above is unchanged and each toleranced metric is within its tolerance.",
          "", "## Notes", ""] + (notes or ["- none"])
    return "\n".join(L) + "\n"


def deviations(out, read, labels, have_roles):
    """have_roles: [(game, coverage, entries)] of the committed roles files."""
    v = lambda k: read[k]["value"]  # noqa: E731
    games = sorted(k[len("label_forced_hidden_share_"):] for k in read if k.startswith("label_forced_hidden_share_"))
    first = int(v("label_first_suggestion_order_position"))
    n_rep = sum(1 for f in labels["frames"] if f.get("repeat"))
    rep_off = all(f.get("suggestions") == "off" for f in labels["frames"] if f.get("repeat"))

    def by_state(prefix):
        st = [k[len(prefix):] for k in sorted(read) if k.startswith(prefix)]
        return ", ".join("%s %s (n %d, %d repeat%s)" % ("primary " + s_ if s_ != "all" else "all",
                                                         fmt(v(prefix + s_)) if read[prefix + s_]["n"] else "n/a", read[prefix + s_]["n"],
                                                         int(v("relabel_repeats_" + s_)), "" if v("relabel_repeats_" + s_) == 1 else "s") for s_ in st)

    games_r = sorted(k[len("object_f1_singleton_"):] for k in out if k.startswith("object_f1_singleton_"))
    leg = ", ".join("%s %s %d" % (a, g, int(v("legacy_hidden_only_matches_%s_%s" % (a, g)))) for g in games_r for a in analysis.ARMS)
    post_fams = [p_.rstrip("_") for o_, _, ps in analysis.READOUT_ORIGINS if o_ == "post_hoc" for p_ in ps if p_ != "fail_"]
    L = [
        "- **check_alignment compensates for background scroll.** The plan compares changed pixels (frame f vs f - 1) "
        "inside the sprite boxes at list offsets -2..2. On the real captures the scrolling background made those shares "
        "nearly flat across offsets (gunbird random-play picked -2), so the check takes, per offset, the best whole-pixel "
        "shift of f - 1 within 4 px and ignores a 4 px border. With it, offset 0 is best on all four shards, which an overlay "
        "render confirmed; the random-play margins are small (see `## Checks`). The alignment rule itself is unchanged.",
        "- **Role suggestions were added mid-labelling** at the user's request (2026-11-27): unlabelled sprites showed their "
        "(code, palette)'s majority role from her other saved frames, accepted with A or overridden by a role key; groups "
        "were never suggested. They were on from labelling-order position %d (0-based; positions 0-1 are the practice frames) "
        "on %d frames; the frames before had none (`suggestions: \"before\"`), and the %d blind repeats had none (%s). "
        "Of %d sprites offered a suggestion, a share of %s ended with the suggested role (%s accepted with A) and the rest "
        "got another role or were marked hidden. `relabel_object_f1` (%s on the repeats, labelled without suggestions, "
        "against their primaries) compares object boxes only, so it measures grouping and visibility noise, not role bias. "
        "The post-hoc relabel readouts (added after review 1) split agreement by the primary's suggestions state: role "
        "agreement on matched objects %s, hidden-mark agreement %s and per-sprite label agreement %s. Suggestions "
        "touch roles only, so the grouping metrics (`object_f1`, `merge_rate`, `oversplit_rate`) can be affected only through "
        "which sprites she marked hidden; `role_acc_motion_table` and the role recalls rest partly on accepted suggestions."
        % (first, int(v("label_frames_with_suggestions")), n_rep, "all `off`" if rep_off else "NOT all off",
           int(v("label_suggestions_offered")), fmt(v("label_suggestions_unchanged_share")),
           fmt(v("label_suggestions_accepted_with_a_share")), fmt(out["relabel_object_f1"]["value"]),
           by_state("relabel_role_agreement_"), by_state("relabel_hidden_agreement_"), by_state("relabel_sprite_agreement_")),
        "- **Force save (Shift+Enter) was added** at the user's request (2026-11-28): it marks every still-unlabelled "
        "sprite hidden with `forced: true`, a weaker label than a manual H. Forced-hidden sprites in the scored and repeat "
        "frames: %s%s."
        % (", ".join("%s %d (share %s of hidden)" % (g, int(v("label_forced_hidden_%s" % g)), fmt(v("label_forced_hidden_share_%s" % g))) for g in games),
           ", so no sensitivity run without them is needed" if all(v("label_forced_hidden_%s" % g) == 0 for g in games)
           else "; the forced sprites count as hidden in every metric, and no sensitivity run excluding them was planned"),
        "- **Changes made after seeing the first full run (adb0e62, 2026-11-28).** (1) `decide()`'s marginal flag: it "
        "had flagged a decision as marginal when any of its metrics was within the noise margin of its threshold, even one "
        "that passed comfortably, so the adb0e62 run marked R1 and R3 marginal in both games. It now flags a decision only "
        "when noise could flip it (plan: \"a decision whose deciding metric is within ... of its threshold\"); the "
        "decisions themselves never depended on the flag (\"the decision stands\"). (2) The failures by kind (`fail_*`), "
        "which R1 asks for when no arm passes, were missing and were written then. (3) Post-hoc readouts chosen after "
        "seeing the results: %s. They are in their own readouts table above, and no decision uses them."
        % ", ".join("`%s_*`" % f_ for f_ in post_fams),
        "- **Scoring fix after review 1 (hidden-only predictions).** plan.md \"Scoring\" makes a prediction made only of "
        "user-hidden sprites a false positive; the matcher up to 63a7ea5 let such a prediction match a GT box. It now never "
        "matches (a Hypothesis property in `check_metrics` covers it). Hidden-only predictions the old matcher would match "
        "on these labels (readout `legacy_hidden_only_matches_<arm>_<g>`): %s. This changes decision-metric code after the "
        "results were seen, to make it follow the plan; the thresholds and decision rules are unchanged." % leg,
        "- **Budget overrun.** About %d min of experimenter wall clock so far (build, labeller changes during labelling, five "
        "40 s full runs, review-1 fixes, the post-gallery export and rerun) against plan.md's `budget_wall_min` 60 (45 the "
        "run's share); the 2x stop on the run's share (90 min) was reached during the review-1 fixes the supervisor asked "
        "for and reported, and the user approved about 5-10 more minutes for the post-gallery export, roles commit and "
        "rerun. The full run itself takes under a minute, not the planned 10." % BUDGET_SPENT_MIN,
        "- **Labeller usability fixes during labelling** (click cycling through overlapping boxes, drag on the clipped "
        "centre, flashing the unlabelled boxes on a refused save, L to brighten dark frames): display only, no effect on "
        "what a label means.",
    ]
    games_all = sorted(k[len("hidden_rate_"):] for k in out if k.startswith("hidden_rate_"))
    cov = {g: c for g, c, _ in have_roles}
    ents = {g: n for g, _, n in have_roles}
    L.append("- **The role gallery (X6's hand-off) is partial.** The user stopped it during gunbird (2026-11-28, "
             "\"Yeah lets go for it\", agreeing to no more labelling, X3 finishing on the saved labels; her reason: the full "
             "encoder will learn groupings unsupervised across games, so hand labels become a small fixed evaluation anchor, "
             "not training targets). Exported from what the gallery saved: %s; no other game's gallery was started, so it "
             "gets no file. The coverage is of the random-play capture's visible sprite instances (readout "
             "`role_table_coverage_<g>`), against the plan's 0.90 for X6. The plan's single labels-and-roles commit became "
             "two (labels first, roles after the gallery), and the analysis was rerun on the roles commit. X3's decision "
             "metrics never read the gallery (R2's table is learned from the frame labels), so no decision depends on it."
             % ("; ".join("`roles_%s.json` %d entries, coverage %s" % (g, ents[g], fmt(cov[g])) for g in games_all if g in cov) or "nothing",))
    return L


def notes_lines(out, read, dec):
    v = lambda k: (out.get(k) or read[k])["value"]  # noqa: E731
    games = sorted(dec["games"])
    L = []
    for g in games:
        f = lambda a: fmt(v("object_f1_%s_%s" % (a, g)))  # noqa: E731
        o = lambda a: fmt(v("oracle_vis_object_f1_%s_%s" % (a, g)))  # noqa: E731
        L.append(
            "- **%s: singleton's misses are visibility, not grouping.** `singleton` has %d false positives made only of sprites "
            "she marked hidden and %d holding GT sprites (the parts of %d multi-sprite objects), and misses %d GT object(s). "
            "With the hidden sprites removed after grouping (post-hoc readout `oracle_vis_object_f1`, not a decision "
            "metric), `singleton` scores %s (vs %s as planned), `spatial` %s, `motion` %s, `motion_table` %s: the linking "
            "rules merge separate same-palette objects (`spatial` leaves %d one-sprite GT objects unmatched), which costs "
            "more than the few multi-sprite objects they join, so their misses are grouping (over-merging) errors."
            % (g, int(v("fail_singleton_%s_fp_hidden_only" % g)), int(v("fail_singleton_%s_fp_with_gt" % g)),
               int(v("gt_multi_sprite_objects_%s" % g)), int(v("fail_singleton_%s_fn_single" % g) + v("fail_singleton_%s_fn_multi" % g)),
               o("singleton"), f("singleton"), o("spatial"), o("motion"), o("motion_table"), int(v("fail_spatial_%s_fn_single" % g))))
        L.append(
            "- **%s: how code-specific the hidden marks are.** %s of the hidden sprites have a code she hid in every "
            "labelled occurrence, and the single most-hidden code holds %s of them; %d codes were both shown and hidden. "
            "A per-code or per-tile transparency visibility filter is the obvious candidate for R3's finding; it was not "
            "planned, so it is a follow-up."
            % (g, fmt(v("hidden_pure_code_share_%s" % g)), fmt(v("hidden_top_code_share_%s" % g)), int(v("codes_mixed_visibility_%s" % g))))
        L.append(
            "- **%s: role tables do not transfer between captures.** %s of the test capture's GT sprites have a code never "
            "seen in the other capture's 12 labelled frames, so `role_acc_motion_table` is %s: the two captures' labelled "
            "frames share few codes."
            % (g, fmt(v("unseen_code_rate_%s" % g)), fmt(v("role_acc_motion_table_%s" % g))))
    for g in games:
        L.append(
            "- **%s: R1 can't pick `singleton` while multi-sprite objects exist.** `singleton` puts every sprite in its own "
            "object, so `oversplit_rate_singleton_%s` is %s by construction (n = %d multi-sprite GT objects) and fails "
            "R1's oversplit <= 0.10 whatever its F1; R1's \"starting with singleton\" clause can't fire here. A follow-up that "
            "tries `singleton` plus a visibility filter has to pre-register a different multi-sprite criterion, for example "
            "`singleton` plus a code-pair merge table judged on the multi-sprite objects only, or an F1-only R1."
            % (g, g, fmt(v("oversplit_rate_singleton_%s" % g)), int(v("gt_multi_sprite_objects_%s" % g))))
    lower = [(a, g) for a in analysis.ARMS for g in games
             if v("object_f1_%s_%s_attract" % (a, g)) < v("object_f1_%s_%s_random-play" % (a, g))]
    L.append("- Attract frames score below random-play ones for %d of %d arm-game pairs (`object_f1_<arm>_<g>_<capture>` "
             "readouts)." % (len(lower), len(analysis.ARMS) * len(games)))
    L.append("- Next (the user's call under R1): `singleton` plus a visibility filter, tested on these labels as a new "
             "pre-registered experiment with a multi-sprite criterion it can meet (see the R1 note above), for instance with a "
             "code-pair merge table only for the few multi-sprite objects. X4 no longer plans role targets (the user, "
             "2026-11-28: the encoder learns groupings unsupervised, and the hand labels are an evaluation anchor only), so "
             "R2's \"more labelled frames\" branch is not being pursued.")
    return L


# --- modes --------------------------------------------------------------------

def smoke():
    import synth
    from labeller import server
    from sample import sample_frames

    t0 = time.time()
    out_dir = runs_dir("smoke")
    os.makedirs(out_dir, exist_ok=True)
    for p in glob.glob(os.path.join(out_dir, "*")):
        if os.path.isfile(p):
            os.remove(p)
    sd = os.path.join(out_dir, "shards")
    os.makedirs(sd, exist_ok=True)
    worlds = synth.make_smoke_shards(sd)
    shards = {os.path.basename(p)[:-4] + ".gthrec": Shard(p) for p in sorted(glob.glob(os.path.join(sd, "*.npz")))}
    lines = []
    log_check(lines, "check_shard_format", "format", "synthetic shards", check_shard_format.run, list(shards.values()))
    log_check(lines, "check_alignment", "data", "synthetic shards at offset 0", check_alignment.run, list(shards.values())[:1])
    planted = os.path.join(out_dir, "planted.npz")
    synth.write_shard(planted, "gunbird", "attract", 11, plant_offset=1)
    log_check(lines, "check_alignment", "data", "a shard with a planted list offset of 1", check_alignment.run, [Shard(planted)], expect=1)
    generic_checks(lines)
    fj = sample_frames(list(shards.values()), min_sep=20)
    fj_path = os.path.join(out_dir, "frames.json")
    dump_json(fj, fj_path)
    assert len(fj["frames"]) == 48 and len(fj["practice"]) == 2 and len(fj["repeats"]) == 6 and len(fj["order"]) == 56
    labels = synth.smoke_labels(worlds, fj)
    # labeller server: a post built from a truth label is stored as that label
    store = server.Store(sd, fj_path, os.path.join(out_dir, "labelling"))
    it0 = labels["frames"][0]
    nb = (5, 200, 25, 212)
    body = {"seconds": 30.0, "sprites": it0["sprites"], "objects": it0["objects"],
            "drawn": [{"native": list(nb), "display": list(__import__("view").box_to_display(nb, "up", (320, 224))), "mode": "up", "role": "enemy"}]}
    fl = server.label_from_post(store, 0, body)
    assert fl["drawn"] == [{"box": [5, 200, 20, 12], "role": "enemy"}]
    assert fl["sprites"] == [dict(s, role_source="user") if not s["hidden"] else s for s in it0["sprites"]]
    # role suggestions: with the truth labels as the saved frames, the server suggests each
    # sprite's own role from the other frames, never on a repeat, and a post that accepts them
    # is stored with role_source suggested
    store.saved = lambda k: labels["frames"][k]
    rep = next(k for k, it in enumerate(fj["order"]) if it["repeat"])
    recs, ids = store.visible(rep)
    assert store.suggestions(rep, recs, ids) == {}
    k0 = next(k for k, it in enumerate(fj["order"]) if not it["repeat"] and not it["practice"])
    recs, ids = store.visible(k0)
    sug = store.suggestions(k0, recs, ids)
    truth = labels["frames"][k0]
    role_of = {o["id"]: o["role"] for o in truth["objects"]}
    tr = {s["i"]: role_of[s["object"]] for s in truth["sprites"] if s["object"] is not None}
    assert sug and sum(sug[i] == tr.get(i) for i in sug) >= 0.9 * len(sug), "suggestions disagree with the truth"
    post = {"seconds": 1.0, "suggestions": "on", "objects": truth["objects"], "drawn": [],
            "sprites": [dict(s, role_source="suggested" if s["i"] in sug and sug[s["i"]] == tr.get(s["i"]) else "user",
                             suggested=sug.get(s["i"])) for s in truth["sprites"]]}
    fl = server.label_from_post(store, k0, post)
    assert fl["suggestions"] == "on" and any(s.get("role_source") == "suggested" for s in fl["sprites"])
    # force save: unlabelled sprites posted hidden with forced are stored with forced: true
    post = {"seconds": 1.0, "suggestions": "on", "objects": [], "drawn": [],
            "sprites": [{"i": s["i"], "object": None, "hidden": True, "forced": True} for s in truth["sprites"]]}
    fl = server.label_from_post(store, k0, post)
    assert all(s["hidden"] and s["forced"] is True for s in fl["sprites"])
    bad = dict(truth, sprites=[dict(s, forced=True) if not s["hidden"] else s for s in truth["sprites"]])
    try:
        server.validate_frame_label(bad, [s["i"] for s in truth["sprites"]])
        raise AssertionError("forced on a non-hidden sprite was accepted")
    except ValueError:
        pass
    assert server.with_suggestion_fields({"repeat": False, "sprites": [{"i": 0, "object": 1, "hidden": False}]}) == \
        {"repeat": False, "suggestions": "before", "sprites": [{"i": 0, "object": 1, "hidden": False, "role_source": "user"}]}
    gw = {}
    for game in ("gunbird", "s1945"):
        sh = shards["%s-smoke-random-play.gthrec" % game]
        t = R.pair_table(sh)
        state = {"%d,%d" % (r["code"], r["palette"]): {"role": "enemy", "source": "gallery"} for r in t["rows"][:5]}
        gw[game] = (sh, None, state)
    log_check(lines, "check_labeller", "Hypothesis", "rotation exact both ways, labels and roles round-trip, role map total, coverage recomputed",
              check_labeller.run, labels, shards, gw)
    out, read, dec = analysis.analyse(shards, fj, labels)
    # the synthetic scene is built so that motion separates the bullet fan and the table fixes the
    # hull and the formation: check the pipeline sees that
    for g in ("gunbird", "s1945"):
        assert out["merge_rate_spatial_%s" % g]["value"] > 0, "spatial should merge the bullet fan"
        assert out["oversplit_rate_singleton_%s" % g]["value"] > 0, "singleton should split the player"
        assert out["merge_rate_motion_%s" % g]["value"] < out["merge_rate_spatial_%s" % g]["value"], "motion should separate the crossing bullets"
        assert out["object_f1_motion_table_%s" % g]["value"] > out["object_f1_motion_%s" % g]["value"], "tables should help"
    assert abs(out["relabel_object_f1"]["value"] - 1.0) < 1e-12
    # marginal flags: a failing all-of decision is marginal only when every failing condition is near
    fl = analysis._flips_and
    assert fl([(0.62, 0.9, False), (0.0, 0.05, True)], 0.13) is False
    assert fl([(0.85, 0.9, False), (0.0, 0.05, True)], 0.13) is True
    assert fl([(0.95, 0.9, True), (0.0, 0.05, True)], 0.13) is True
    assert fl([(0.95, 0.9, True), (0.0, 0.05, True)], 0.01) is False
    wall = time.time() - t0
    rj = results_json(out, read, wall)
    dump_json(rj, os.path.join(out_dir, "results.json"))
    # the synthetic repeats are the truth labels again: every relabel agreement is 1
    for k in read:
        if k.startswith(("relabel_role_agreement_", "relabel_hidden_agreement_", "relabel_sprite_agreement_")):
            assert read[k]["n"] == 0 or abs(read[k]["value"] - 1.0) < 1e-12, k
    # the generated Deviations and Notes, and the readouts split by origin, build on smoke output too
    md = results_md(rj, out, read, dec, lines, deviations(out, read, labels, []), notes_lines(out, read, dec), "Smoke.")
    open(os.path.join(out_dir, "results.md"), "w").write(md)
    print("smoke ok in %.1f s: %s" % (time.time() - t0, out_dir))
    for g in ("gunbird", "s1945"):
        print("  %s: R1 %s, F1 %s" % (g, dec["games"][g]["R1_rule"], {a: round(out["object_f1_%s_%s" % (a, g)]["value"], 3) for a in analysis.ARMS}))


def sample_mode():
    from sample import write_frames

    d = shard_dir_or_die()
    shards = [Shard(p) for p in sorted(glob.glob(os.path.join(d, "*.npz")))]
    lines = []
    log_check(lines, "check_shard_format", "format", "the four shards", check_shard_format.run, shards)
    log_check(lines, "check_alignment", "data", "the four shards", check_alignment.run, shards)
    os.makedirs(LABELS_DIR, exist_ok=True)
    fj = write_frames(shards, os.path.join(LABELS_DIR, "frames.json"))
    print("frames.json: %d frames, %d practice, %d repeats, %d in the labelling order" % (len(fj["frames"]), len(fj["practice"]), len(fj["repeats"]), len(fj["order"])))


def label_mode(argv):
    from labeller import server

    d = shard_dir_or_die()
    a = ["--shard-dir", d, "--frames", os.path.join(LABELS_DIR, "frames.json"), "--work", runs_dir("labelling"), "--labels-dir", LABELS_DIR] + argv
    server.main(a)


def full():
    t0 = time.time()
    prov = provenance()
    if prov[1]:
        print("WARNING: tree is dirty (%s): results are exploratory" % "; ".join(prov[3][:5]), flush=True)
    d = shard_dir_or_die()
    fj = load_json(os.path.join(LABELS_DIR, "frames.json"))
    labels = load_json(os.path.join(LABELS_DIR, "labels.json"))
    shards = open_by_frames_json(d, fj)
    lines = []
    log_check(lines, "check_shard_format", "format", "the four shards", check_shard_format.run, list(shards.values()))
    log_check(lines, "check_alignment", "data", "the four shards", check_alignment.run, list(shards.values()))
    generic_checks(lines)
    by_cap = {sid: sh for sid, sh in shards.items()}
    roles_paths = sorted(glob.glob(os.path.join(LABELS_DIR, "roles_*.json")))
    log_check(lines, "check_labeller", "Hypothesis", "rotation exact both ways, labels round-trip, role map total", check_labeller.run, labels, shards, {})
    res = check_labeller.check_roles_files(roles_paths, by_cap)
    if res:
        lines[-1] = lines[-1] + "; roles files valid with recomputed coverage %s" % ", ".join("%s %.3f (%d entries)" % r for r in res)
    else:
        lines[-1] = lines[-1] + "; no roles files committed (X6's role gallery not done yet)"
    out, read, dec = analysis.analyse(shards, fj, labels)
    for g, cov, n in res:
        read["role_table_coverage_%s" % g] = analysis.metric(cov, n, unit="1")
    wall = time.time() - t0
    rj = results_json(out, read, wall, prov)
    rj_path = os.path.join(EXP, "results.json")
    with open(rj_path, "w") as f:
        json.dump(rj, f, indent=2)
        f.write("\n")
    dump_json(dec, runs_dir("decisions.json"))
    notes = notes_lines(out, read, dec)
    md = results_md(rj, out, read, dec, lines, deviations(out, read, labels, res), notes, "Expected wall clock about %d min on the M4 Mac (this run: %.0f s)." % (max(1, round(wall / 60)), wall))
    open(os.path.join(EXP, "results.md"), "w").write(md)
    print("full run done in %.0f s; results.json and results.md written" % wall)
    print(json.dumps(dec, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--label", action="store_true")
    a, rest = ap.parse_known_args()
    if a.smoke:
        smoke()
    elif a.sample:
        sample_mode()
    elif a.label:
        label_mode(rest)
    else:
        if rest:
            raise SystemExit("unknown arguments %s" % rest)
        full()


if __name__ == "__main__":
    main()
