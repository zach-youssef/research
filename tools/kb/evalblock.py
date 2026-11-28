"""results.json's `eval` block (docs/experiments.md, "The eval block" and "Comparisons with
published numbers").

Checked here, with the standard library: the files' SHA-256, run.json against the block,
absolute paths in kwargs, the normalisation table against its sources, the `normalised`
scores against the rescale, and `published` entries against the published-numbers table.
Not checked here, because they need the harness: `raw` against `run_scores` over
episodes.jsonl, and a preset key's `protocol_sha1` against the preset at `harness.git_sha`.
"""

import csv
import hashlib
import json
import os
import re

from .repo import REFERENCE_CSV
from .results import SHA1_RE, is_number

RUN_FILES = ("protocol.toml", "run.json", "episodes.jsonl")
SEEDS_ARE = ("independent_runs", "sampling_seeds")
STATISTICS = ("iqm", "median", "mean", "optimality_gap", "probability_of_improvement")
PRESET_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
HARNESS_REPO = "game-transformer-harness"
# normalised values are written rounded; allow for 4-decimal rounding.
TOLERANCE = 1e-4


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _close(a, b, tol=TOLERANCE):
    return abs(a - b) <= tol + 1e-9 * max(abs(a), abs(b))


def _absolute_paths(value):
    if isinstance(value, str):
        if value.startswith("/") or value.startswith("~") or re.match(r"^[A-Za-z]:[\\/]", value):
            return [value]
        return []
    if isinstance(value, dict):
        return [p for v in value.values() for p in _absolute_paths(v)]
    if isinstance(value, list):
        return [p for v in value for p in _absolute_paths(v)]
    return []


def _read_reference_rows(root):
    path = os.path.join(root, REFERENCE_CSV)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_eval(ck, exp, plan, known=()):
    """Checks results.json's eval block; `plan` gives the criterion metrics that an
    aggregate must be mirrored into `metrics` for, `known` the other metric names."""
    r = exp.results
    path = exp.results_path
    exp_abs = ck.repo.abspath(exp.dir)

    def err(message):
        ck.error(path, 0, "eval: %s" % message)

    block_map = r.get("eval")
    if not isinstance(block_map, dict) or not block_map:
        err("must map protocol keys to blocks")
        return
    exploratory = r.get("exploratory") is True
    commits = r.get("commits") if isinstance(r.get("commits"), list) else []
    harness_commits = [c.get("sha") for c in commits if isinstance(c, dict)
                       and c.get("repo") == HARNESS_REPO]
    rows = None
    all_aggregates = {}  # name -> [(where, aggregate, runs)]
    for key, block in sorted(block_map.items()):
        where = "eval.%s" % key
        if key.startswith("file:"):
            stem = key[5:]
            dir_key = "file-" + stem
            if not stem:
                err("%s: a file: key names the protocol file's stem" % where)
        else:
            dir_key = key
            if not PRESET_KEY_RE.match(key):
                err("%s: key is a preset name or file:<stem>" % where)
        if not isinstance(block, dict):
            err("%s must be an object" % where)
            continue
        protocol_sha1 = block.get("protocol_sha1")
        if not isinstance(protocol_sha1, str) or not SHA1_RE.match(protocol_sha1):
            err("%s.protocol_sha1 is not a 40-hex SHA-1" % where)
        runs = block.get("runs")
        if not isinstance(runs, dict) or not runs:
            err("%s.runs must map arm names to runs" % where)
            runs = {}
        norm = block.get("normalisation")
        for arm, run in sorted(runs.items()):
            _check_run(err, "%s.runs.%s" % (where, arm), run, exp_abs, dir_key, arm, protocol_sha1,
                       norm is not None, exploratory, harness_commits)
        if norm is not None:
            _check_normalisation(ck, err, where, norm, runs, exp_abs, protocol_sha1)
        aggregates = block.get("aggregates")
        if not isinstance(aggregates, dict):
            err("%s.aggregates must be an object" % where)
            aggregates = {}
        for name, agg in sorted(aggregates.items()):
            _check_aggregate(err, "%s.aggregates.%s" % (where, name), agg, runs, norm)
            all_aggregates.setdefault(name, []).append(("%s.aggregates.%s" % (where, name), agg, runs))
        published = block.get("published")
        if not isinstance(published, list):
            err("%s.published must be a list ([] when none)" % where)
            continue
        if published and rows is None:
            rows = _read_reference_rows(ck.repo.root) or []
        for i, entry in enumerate(published):
            _check_published(ck, err, "%s.published[%d]" % (where, i), entry, protocol_sha1, runs,
                             aggregates, norm, rows or [])
    named = plan.criterion_metrics(tuple(known) + tuple(all_aggregates))
    metrics = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
    for name in sorted(set(named) & set(all_aggregates)):
        found = all_aggregates[name]
        if len(found) > 1:
            err("%s, a metric a criterion names, is an aggregate of several blocks (%s); name "
                "one" % (name, ", ".join(w for w, _, _ in found)))
            continue
        _check_mirrored_metric(err, name, found[0][0], found[0][1], found[0][2], metrics.get(name))


def _check_mirrored_metric(err, name, where, agg, runs, metric):
    """A criterion's metric taken from an aggregate is copied into `metrics`."""
    if not isinstance(agg, dict):
        return
    if not isinstance(metric, dict):
        err("metrics.%s is missing; a criterion names it and %s computes it" % (name, where))
        return
    if is_number(agg.get("point")) and is_number(metric.get("value")) \
            and not _close(metric["value"], agg["point"]):
        err("metrics.%s.value is %s; %s.point is %s" % (name, metric["value"], where, agg["point"]))
    arms = agg.get("runs") if isinstance(agg.get("runs"), list) else []
    n = 0
    for a in arms:
        run = runs.get(a) if isinstance(a, str) else None
        games = run.get("games") if isinstance(run, dict) else None
        if not isinstance(games, dict):
            return  # the arm's own checks report it
        for s in games.values():
            raw = s.get("raw") if isinstance(s, dict) else None
            n += len(raw) if isinstance(raw, list) else 0
    if metric.get("n") != n:
        err("metrics.%s.n is %r; %s reads %d scores (runs times games, summed over its arms)"
            % (name, metric.get("n"), where, n))
    ci = agg.get("ci")
    if isinstance(ci, dict):
        want = {"low": ci.get("low"), "high": ci.get("high"), "level": ci.get("confidence")}
        got = metric.get("ci")
        if not isinstance(got, dict) or any(
                not (is_number(got.get(k)) and is_number(v) and _close(got[k], v)) for k, v in want.items()):
            err("metrics.%s.ci must be %s's ci: low %s, high %s, level %s"
                % (name, where, want["low"], want["high"], want["level"]))
    elif ci is None and metric.get("ci") is not None:
        err("metrics.%s.ci is set but %s.ci is null" % (name, where))


def _check_run(err, where, run, exp_abs, dir_key, arm, protocol_sha1, normalised, exploratory,
               harness_commits):
    if not isinstance(run, dict):
        err("%s must be an object" % where)
        return
    want_dir = "eval/%s/%s" % (dir_key, arm)
    if run.get("dir") != want_dir:
        err("%s.dir is %r; expected %s" % (where, run.get("dir"), want_dir))
    run_dir = os.path.join(exp_abs, run["dir"] if isinstance(run.get("dir"), str) and run["dir"] else want_dir)
    sums = run.get("sha256")
    if not isinstance(sums, dict) or set(sums) != set(RUN_FILES):
        err("%s.sha256 must hold %s" % (where, ", ".join(RUN_FILES)))
        sums = {}
    for name, digest in sorted(sums.items()):
        f = os.path.join(run_dir, name)
        if not os.path.isfile(f):
            err("%s: %s/%s is missing" % (where, run.get("dir"), name))
        elif sha256_file(f) != digest:
            err("%s: %s/%s doesn't match its sha256" % (where, run.get("dir"), name))
    if not isinstance(run.get("variant"), str) or not run.get("variant"):
        err("%s.variant is required" % where)
    policy = run.get("policy")
    if not isinstance(policy, dict) or not {"spec", "kwargs", "seeds"} <= set(policy):
        err("%s.policy must hold spec, kwargs and seeds" % where)
        policy = {}
    for p in _absolute_paths(policy.get("kwargs")):
        err("%s.policy.kwargs has an absolute path %r; paths are relative to the checkout" % (where, p))
    harness = run.get("harness")
    if not isinstance(harness, dict) or not isinstance(harness.get("git_sha"), str):
        err("%s.harness must be run.json's harness" % where)
        harness = {}
    else:
        if harness["git_sha"] not in harness_commits:
            err("%s.harness.git_sha isn't the %s entry of commits" % (where, HARNESS_REPO))
        if harness.get("git_dirty") != "false" and not exploratory:
            err("%s.harness.git_dirty must be \"false\" unless the run is exploratory" % where)
    if run.get("seeds_are") not in SEEDS_ARE:
        err("%s.seeds_are must be %s" % (where, " or ".join(SEEDS_ARE)))
    games = run.get("games")
    if not isinstance(games, dict) or not games:
        err("%s.games must map games to scores" % where)
    else:
        for g, s in sorted(games.items()):
            gw = "%s.games.%s" % (where, g)
            if not isinstance(s, dict):
                err("%s must be an object" % gw)
                continue
            for k in ("episodes", "truncated"):
                if not isinstance(s.get(k), int) or isinstance(s.get(k), bool):
                    err("%s.%s must be an integer" % (gw, k))
            raw = s.get("raw")
            if not isinstance(raw, list) or not all(is_number(x) for x in raw):
                err("%s.raw must be a list of numbers" % gw)
            if normalised:
                nv = s.get("normalised")
                if not isinstance(nv, list) or not all(is_number(x) for x in nv):
                    err("%s.normalised must be a list of numbers" % gw)
                elif isinstance(raw, list) and len(nv) != len(raw):
                    err("%s.normalised has %d scores for %d raw" % (gw, len(nv), len(raw)))
            elif "normalised" in s:
                err("%s.normalised is present but the block's normalisation is null" % gw)
    run_json_path = os.path.join(run_dir, "run.json")
    if os.path.isfile(run_json_path):
        try:
            with open(run_json_path, encoding="utf-8") as f:
                rj = json.load(f)
        except ValueError as e:
            err("%s: run.json isn't valid JSON: %s" % (where, e))
            return
        if not isinstance(rj, dict):
            err("%s: run.json isn't an object" % where)
            return
        if rj.get("protocol_sha1") != protocol_sha1:
            err("%s: run.json's protocol_sha1 differs from the block's" % where)
        if rj.get("harness") != run.get("harness"):
            err("%s.harness differs from run.json's" % where)
        if rj.get("recorded") is not False:
            err("%s: run.json has recorded: %r; the scored run is made without --record"
                % (where, rj.get("recorded")))
        rpolicy = rj.get("policy")
        if isinstance(rpolicy, dict):
            for p in _absolute_paths(rpolicy.get("kwargs")):
                err("%s: run.json's kwargs have an absolute path %r" % (where, p))
            if rpolicy != run.get("policy"):
                err("%s.policy differs from run.json's policy" % where)


def _source_values(ck, err, where, source, runs, exp_abs, norm, protocol_sha1, which):
    """{game: value} for a low or high source, or None when it isn't computable here (a
    claim's published table)."""
    if not isinstance(source, str) or not source:
        err("%s.%s_source is required" % (where, which))
        return None
    if source.startswith("runs."):
        arm = source[5:]
        run = runs.get(arm)
        if not isinstance(run, dict) or not isinstance(run.get("games"), dict):
            err("%s.%s_source names arm %s, which isn't in the block" % (where, which, arm))
            return None
        out = {}
        for g, s in run["games"].items():
            raw = s.get("raw") if isinstance(s, dict) else None
            if isinstance(raw, list) and raw and all(is_number(x) for x in raw):
                out[g] = sum(raw) / len(raw)
        return out
    if "#" in source:
        note, item = ck.lookup(source)
        if note is None:
            err("%s.%s_source: %s" % (where, which, item))
        return None
    f = os.path.join(exp_abs, source)
    if not os.path.isfile(f):
        err("%s.%s_source: %s isn't a file in the experiment" % (where, which, source))
        return None
    sums = norm.get("sha256") if isinstance(norm.get("sha256"), dict) else {}
    if source not in sums:
        err("%s.sha256 has no entry for %s" % (where, source))
    elif sha256_file(f) != sums[source]:
        err("%s: %s doesn't match its sha256" % (where, source))
    # high reads the file's high_statistic; low always reads its mean, as an arm's low does.
    stat = norm.get("high_statistic") if which == "high" else "mean"
    if stat not in ("mean", "median"):
        err("%s.high_statistic must be mean or median with a reference-scores source" % where)
        return None
    try:
        with open(f, encoding="utf-8") as fh:
            ref = json.load(fh)
    except ValueError as e:
        err("%s: %s isn't valid JSON: %s" % (where, source, e))
        return None
    proto = ref.get("protocol") if isinstance(ref, dict) else None
    if not isinstance(proto, dict) or proto.get("sha1") != protocol_sha1:
        err("%s: %s's protocol.sha1 isn't the block's protocol_sha1" % (where, source))
    games = ref.get("games") if isinstance(ref, dict) else None
    out = {}
    if isinstance(games, dict):
        for g, s in games.items():
            if isinstance(s, dict) and is_number(s.get(stat)):
                out[g] = s[stat]
    return out


def _check_normalisation(ck, err, where, norm, runs, exp_abs, protocol_sha1):
    where = where + ".normalisation"
    if not isinstance(norm, dict):
        err("%s must be an object or null" % where)
        return
    if not isinstance(norm.get("name"), str) or not norm.get("name"):
        err("%s.name is required" % where)
    if not isinstance(norm.get("sha256"), dict):
        err("%s.sha256 must be an object ({} when no source is a file)" % where)
    high_is_file = isinstance(norm.get("high_source"), str) and not norm["high_source"].startswith("runs.") \
        and "#" not in norm["high_source"]
    if not high_is_file and norm.get("high_statistic") is not None:
        err("%s.high_statistic is null unless high_source is a reference-scores file" % where)
    table = norm.get("games")
    if not isinstance(table, dict):
        err("%s.games must map games to low and high" % where)
        return
    for g, lh in table.items():
        if not isinstance(lh, dict) or not is_number(lh.get("low")) or not is_number(lh.get("high")):
            err("%s.games.%s needs numeric low and high" % (where, g))
    for which in ("low", "high"):
        values = _source_values(ck, err, where, norm.get(which + "_source"), runs, exp_abs, norm,
                                protocol_sha1, which)
        if values is None:
            continue
        for g, lh in sorted(table.items()):
            if not isinstance(lh, dict) or not is_number(lh.get(which)):
                continue
            if g not in values:
                err("%s.games.%s.%s: its source has no value for %s" % (where, g, which, g))
            elif not _close(values[g], lh[which]):
                err("%s.games.%s.%s is %s; its source gives %s" % (where, g, which, lh[which], values[g]))
    for arm, run in sorted(runs.items()):
        games = run.get("games") if isinstance(run, dict) else None
        if not isinstance(games, dict):
            continue
        for g, s in sorted(games.items()):
            lh = table.get(g)
            if g not in table:
                err("%s has no row for %s" % (where, g))
                continue
            if not isinstance(s, dict) or not isinstance(lh, dict):
                continue
            raw, nv = s.get("raw"), s.get("normalised")
            lo, hi = lh.get("low"), lh.get("high")
            if not (isinstance(raw, list) and isinstance(nv, list) and is_number(lo) and is_number(hi)):
                continue
            if hi == lo:
                err("%s.games.%s has high equal to low" % (where, g))
                continue
            for x, y in zip(raw, nv):
                if is_number(x) and is_number(y) and not _close((x - lo) / (hi - lo), y):
                    err("runs.%s.games.%s.normalised %s isn't (raw - low) / (high - low) = %.6g"
                        % (arm, g, y, (x - lo) / (hi - lo)))
                    break


def _check_aggregate(err, where, agg, runs, norm):
    if not isinstance(agg, dict):
        err("%s must be an object" % where)
        return
    if agg.get("statistic") not in STATISTICS:
        err("%s.statistic must be one of %s" % (where, ", ".join(STATISTICS)))
    if not isinstance(agg.get("params"), dict):
        err("%s.params must be an object ({} when none)" % where)
    arms = agg.get("runs")
    want = 2 if agg.get("statistic") == "probability_of_improvement" else 1
    if not isinstance(arms, list) or len(arms) != want:
        err("%s.runs must name %d arm(s)" % (where, want))
    else:
        for a in arms:
            if not isinstance(a, str) or a not in runs:
                err("%s.runs names %s, which isn't an arm of the block" % (where, a))
    if agg.get("scores") not in ("normalised", "raw"):
        err("%s.scores must be normalised or raw" % where)
    elif agg.get("scores") == "normalised" and norm is None:
        err("%s reads normalised scores but the normalisation is null" % where)
    if not is_number(agg.get("point")):
        err("%s.point must be a number" % where)
    ci = agg.get("ci")
    runs_per_game = set()
    for a in (arms if isinstance(arms, list) else []):
        run = runs.get(a) if isinstance(a, str) else None
        games = run.get("games") if isinstance(run, dict) else None
        for s in (games.values() if isinstance(games, dict) else []):
            if isinstance(s, dict) and isinstance(s.get("raw"), list):
                runs_per_game.add(len(s["raw"]))
    # The bootstrap is refused with one run per game, and only then.
    if ci is None and runs_per_game - {1}:
        err("%s.ci is null, but its arms have more than one run per game" % where)
    elif ci is not None and runs_per_game == {1}:
        err("%s.ci must be null with one run per game (the bootstrap is refused)" % where)
    if ci is not None:
        if not isinstance(ci, dict):
            err("%s.ci must be an object or null" % where)
        else:
            for k in ("low", "high", "confidence"):
                if not is_number(ci.get(k)):
                    err("%s.ci.%s must be a number" % (where, k))
            for k in ("resamples", "rng_seed"):
                if not isinstance(ci.get(k), int):
                    err("%s.ci.%s must be an integer" % (where, k))
            if not isinstance(ci.get("method"), str):
                err("%s.ci.method is required" % where)


def _check_published(ck, err, where, entry, protocol_sha1, runs, aggregates, norm, rows):
    if not isinstance(entry, dict):
        err("%s must be an object" % where)
        return
    claim = entry.get("claim")
    note, item = ck.lookup(claim) if isinstance(claim, str) else (None, "missing claim")
    if note is None:
        err("%s.claim: %s" % (where, item))
    if entry.get("protocol_sha1") != protocol_sha1:
        err("%s.protocol_sha1 isn't the block's" % where)
    kind = entry.get("kind")
    if kind not in ("reproduction", "baseline"):
        err("%s.kind must be reproduction or baseline" % where)
    arm = entry.get("arm")
    if not isinstance(arm, str) or arm not in runs:
        err("%s.arm %r isn't an arm of the block" % (where, arm))
    elif kind == "reproduction" and isinstance(runs[arm], dict) and runs[arm].get("variant") != entry.get("model"):
        err("%s: a reproduction's arm variant %r must equal the model %r"
            % (where, runs[arm].get("variant"), entry.get("model")))
    compare = entry.get("compare")
    agg = aggregates.get(compare) if isinstance(compare, str) else None
    if agg is None:
        err("%s.compare %r isn't an aggregate of the block" % (where, compare))
    elif isinstance(agg, dict):
        if isinstance(agg.get("runs"), list) and arm not in agg["runs"]:
            err("%s.compare %s doesn't read arm %s" % (where, compare, arm))
        if entry.get("aggregate") != agg.get("statistic"):
            err("%s.aggregate %r isn't the statistic %r of its compare %s"
                % (where, entry.get("aggregate"), agg.get("statistic"), compare))
        if agg.get("scores") == "raw":
            want_norm = "raw"
        else:
            want_norm = norm.get("name") if isinstance(norm, dict) else None
        if agg.get("scores") in ("raw", "normalised") and entry.get("normalisation") != want_norm:
            err("%s.normalisation %r isn't %r, the scores its compare %s reads"
                % (where, entry.get("normalisation"), want_norm, compare))
    matched = False
    for row in rows:
        if row.get("claim") != claim or row.get("model") != entry.get("model"):
            continue
        if not row.get("preset") or row.get("preset_sha1") != entry.get("protocol_sha1"):
            continue
        if row.get("normalisation") != entry.get("normalisation") or row.get("aggregate") != entry.get("aggregate"):
            continue
        try:
            score = float(row.get("score") or "")
        except (TypeError, ValueError):
            continue
        if is_number(entry.get("score")) and score == float(entry["score"]):
            matched = True
            break
    if not matched:
        err("%s matches no row of %s with a preset (claim, model, preset_sha1, normalisation, "
            "aggregate, score)" % (where, REFERENCE_CSV))
