"""results.json: validation (docs/experiments.md, "results.json") and the latest verdict per
claim (docs/knowledge-base.md, "Statuses")."""

import re

from .repo import object_type, rev_parse

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
VERDICTS = ("supports", "contradicts", "inconclusive")
INPUT_PATHS = ("src", "run.sh", "requirements.txt")


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def latest_verdicts(repo):
    """{full claim id: (date, experiment id, verdict)}: per claim, the verdict of the
    non-exploratory, non-abandoned results.json with the latest date (ties by run id)."""
    latest = {}
    for exp_id in sorted(repo.experiments):
        exp = repo.experiments[exp_id]
        r = exp.results
        if not isinstance(r, dict) or r.get("exploratory") is not False:
            continue
        if exp.status == "abandoned":
            continue
        date = r.get("date")
        verdicts = r.get("verdicts")
        if not isinstance(date, str) or not isinstance(verdicts, dict):
            continue
        for claim, entry in verdicts.items():
            if not isinstance(entry, dict):
                continue
            key = (date, exp_id, entry.get("verdict"))
            if claim not in latest or key[:2] > latest[claim][:2]:
                latest[claim] = key
    return latest


def check_results(ck, exp):
    from .check import valid_date
    path = exp.results_path
    r = exp.results
    if exp.results_error is not None:
        ck.error(path, 0, "not valid JSON: %s" % exp.results_error)
        return
    if not isinstance(r, dict):
        ck.error(path, 0, "results.json must be a JSON object")
        return

    def err(message):
        ck.error(path, 0, message)

    plan = exp.plan
    if r.get("schema") != 1:
        err("schema must be 1")
    if r.get("experiment") != exp.id:
        err("experiment %r does not equal the directory name %s" % (r.get("experiment"), exp.id))
    if not valid_date(r.get("date")):
        err("date %r is not a YYYY-MM-DD date" % (r.get("date"),))
    exploratory = r.get("exploratory")
    if not isinstance(exploratory, bool):
        err("exploratory must be true or false")
    commits = r.get("commits")
    if not isinstance(commits, list) or not commits:
        err("commits must be a non-empty list")
    else:
        for i, c in enumerate(commits):
            if not isinstance(c, dict):
                err("commits[%d] must be an object" % i)
                continue
            if i == 0 and c.get("repo") != "research":
                err("commits must list research first")
            if not isinstance(c.get("repo"), str) or not c.get("repo"):
                err("commits[%d].repo is missing" % i)
            if not isinstance(c.get("sha"), str) or not SHA1_RE.match(c["sha"]):
                err("commits[%d].sha is not a full 40-hex sha" % i)
            if not isinstance(c.get("dirty"), bool):
                err("commits[%d].dirty must be true or false" % i)
            elif c["dirty"] and exploratory is not True:
                err("commit %s is dirty but the run isn't exploratory" % c.get("repo"))
    inputs = r.get("inputs")
    declared = _declared_libs(plan)
    if not isinstance(inputs, dict) or set(inputs) - {"lib"} != set(INPUT_PATHS):
        err("inputs must have exactly src, run.sh and requirements.txt (and lib when the plan has uses_lib)")
    else:
        ok = True
        for k in INPUT_PATHS:
            if not isinstance(inputs[k], str) or not SHA1_RE.match(inputs[k]):
                err("inputs.%s is not a 40-hex git object id" % k)
                ok = False
        lib = inputs.get("lib")
        if declared and lib is None:
            err("inputs.lib is missing: the plan's uses_lib declares %s" % ", ".join(declared))
            ok = False
        elif not declared and "lib" in inputs:
            err("inputs.lib is set but the plan has no uses_lib")
            ok = False
        elif declared:
            if not isinstance(lib, dict) or set(lib) != set(declared):
                err("inputs.lib must map exactly the plan's uses_lib (%s) to tree ids" % ", ".join(declared))
                ok = False
            elif not all(isinstance(v, str) and SHA1_RE.match(v) for v in lib.values()):
                err("inputs.lib values must be 40-hex git tree ids")
                ok = False
        if exploratory is False and ok:
            _check_inputs(ck, exp, inputs)
    tests = r.get("tests")
    if not isinstance(tests, list) or not all(isinstance(t, str) for t in tests):
        err("tests must be a list of claim ids")
        tests = []
    for t in tests:
        note, item = ck.lookup(t)
        if note is None:
            err("tests cites %s, which doesn't exist (%s)" % (t, item))
    if plan is not None and set(tests) != set(plan.list_value("claims")):
        err("tests %s is not the plan's claims %s" % (sorted(tests), sorted(plan.list_value("claims"))))
    verdicts = r.get("verdicts")
    if not isinstance(verdicts, dict):
        err("verdicts must be an object")
        verdicts = {}
    for t in tests:
        if t not in verdicts:
            err("no verdict for tested claim %s" % t)
    for claim, entry in sorted(verdicts.items()):
        if claim not in tests:
            err("verdict for %s, which isn't in tests" % claim)
        if not isinstance(entry, dict):
            err("verdicts.%s must be an object" % claim)
            continue
        v = entry.get("verdict")
        if v not in VERDICTS:
            err("verdicts.%s.verdict %r is not one of %s" % (claim, v, ", ".join(VERDICTS)))
        elif exploratory is True and v != "inconclusive":
            err("exploratory run: verdict for %s must be inconclusive" % claim)
        if not isinstance(entry.get("evidence"), str) or not entry["evidence"].strip():
            err("verdicts.%s.evidence is missing" % claim)
    metrics = r.get("metrics")
    if not isinstance(metrics, dict):
        err("metrics must be an object")
    else:
        for name, m in sorted(metrics.items()):
            if not isinstance(m, dict):
                err("metrics.%s must be an object" % name)
                continue
            if not is_number(m.get("value")):
                err("metrics.%s.value must be a number" % name)
            if not isinstance(m.get("unit"), str):
                err("metrics.%s.unit must be a string (\"1\" for dimensionless)" % name)
            if not isinstance(m.get("n"), int) or isinstance(m.get("n"), bool):
                err("metrics.%s.n must be an integer" % name)
            if "ci" in m:
                ci = m["ci"]
                if not isinstance(ci, dict) or not all(is_number(ci.get(k)) for k in ("low", "high", "level")):
                    err("metrics.%s.ci must have numeric low, high and level" % name)
    seeds = r.get("seeds")
    if not isinstance(seeds, list):
        err("seeds must be a list")
    if not is_number(r.get("wall_clock_s")):
        err("wall_clock_s must be a number")
    env = r.get("env")
    if not isinstance(env, dict):
        err("env must be an object")
    else:
        if not isinstance(env.get("python"), str):
            err("env.python must be a string")
        if not isinstance(env.get("os"), str):
            err("env.os must be a string")
        if not isinstance(env.get("packages"), list):
            err("env.packages must be a list of pip freeze lines")
        if "gpu" not in env:
            err("env.gpu is missing (null when the plan says gpu: no)")
        elif plan is not None:
            gpu = plan.fm.get("gpu")
            if gpu == "yes" and env["gpu"] is None:
                # A done plan's results are a historical record and aren't rewritten.
                report = ck.warn if plan.fm.get("status") == "done" else ck.error
                report(path, 0, "env.gpu is null but the plan says gpu: yes")
            elif gpu == "no" and env["gpu"] is not None:
                err("env.gpu is set but the plan says gpu: no")
    if plan is not None and not plan.fm.get("approved"):
        err("results.json belongs to a plan without `approved:`")


def _declared_libs(plan):
    if plan is None or not plan.fm.end:
        return []
    v = plan.fm.get("uses_lib")
    return sorted(v) if isinstance(v, list) else []


def _check_inputs(ck, exp, inputs):
    root = ck.repo.root
    head = rev_parse(root, "HEAD")
    if head is None:
        ck.error(exp.results_path, 0, "inputs: no HEAD commit to compare with")
        return
    for k in INPUT_PATHS:
        spec = "HEAD:%s/%s" % (exp.dir.replace("\\", "/"), k)
        actual = rev_parse(root, spec)
        if actual is None:
            if k == "src":
                actual = EMPTY_TREE
            else:
                ck.error(exp.results_path, 0, "inputs.%s: %s isn't committed at HEAD" % (k, spec[5:]))
                continue
        if inputs.get(k) != actual:
            ck.error(exp.results_path, 0, "inputs.%s is %s but HEAD has %s: the code changed after the "
                     "run, so rerun it (EXP results.json)" % (k, inputs.get(k), actual))
    # A library is shared: later experiments' branches change it. A done plan's results are a
    # historical record, so a library that moved on since is only a warning there (like env.gpu),
    # as long as the recorded tree is still in the repo for a rerun to `git archive`.
    done = exp.plan is not None and exp.plan.fm.get("status") == "done"
    for name, tree in sorted((inputs.get("lib") or {}).items()):
        if object_type(root, tree) != "tree":
            ck.error(exp.results_path, 0, "inputs.lib.%s is %s, which isn't a tree in this repo, so the "
                     "run's lib/%s can't be recovered (EXP results.json)" % (name, tree, name))
            continue
        actual = rev_parse(root, "HEAD:lib/%s" % name)
        if tree == actual:
            continue
        if done:
            ck.warn(exp.results_path, 0, "inputs.lib.%s is %s but HEAD has %s: lib/%s changed after this "
                    "done run; a rerun uses the recorded tree (EXP results.json)" % (name, tree, actual, name))
        else:
            ck.error(exp.results_path, 0, "inputs.lib.%s is %s but HEAD has %s: lib/%s changed after the "
                     "run, so rerun it (EXP results.json)" % (name, tree, actual, name))
