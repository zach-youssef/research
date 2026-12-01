"""results.json and results.md as docs/experiments.md defines them ("results.json",
"results.md", "Reproducibility"), from X4b's writer with its gaps closed: every section of
results.md in order, the wall clock summed over all the run's invocations (a resumed run's
earlier ones included), provenance taken when each invocation starts (a run whose code changed
between its invocations, or since it started, records nothing), the libraries under lib/ it
imports fingerprinted in `inputs.lib`, and the Reproduce section built from a template with the
plan's tolerances.

The run passes what only it knows (verdicts, metrics, checks, deviations); provenance, the
environment and the wall clock come from here.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import re
import subprocess
import sys
import time

EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
INPUT_PATHS = ("src", "run.sh", "requirements.txt")
# The experiment's own outputs: a tree with changes only here is clean (docs/experiments.md).
OUTPUT_FILES = ("results.json", "results.md")
OUTPUT_DIRS = ("figures/", "eval/")
VERDICTS = ("supports", "contradicts", "inconclusive")


def _git(exp_dir, *a):
    return subprocess.check_output(["git", "-C", exp_dir] + list(a), text=True, encoding="utf-8").strip()


_USES_LIB_RE = re.compile(r"^uses_lib:\s*\[(.*)\]\s*$")


def declared_libs(exp_dir):
    """The libraries the plan's `uses_lib: [<name>, ...]` frontmatter line declares (names of
    directories under lib/), sorted; () when it has none (docs/experiments.md, "plan.md")."""
    path = os.path.join(exp_dir, "plan.md")
    if not os.path.exists(path):
        return ()
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    if not lines or lines[0] != "---":
        return ()
    for line in lines[1:]:
        if line == "---":
            break
        m = _USES_LIB_RE.match(line)
        if m:
            return tuple(sorted(x.strip() for x in m.group(1).split(",") if x.strip()))
    return ()


def imported_libs(exp_dir):
    """The packages under the repository's lib/ that this process has imported, sorted."""
    lib = os.path.join(_git(os.path.realpath(exp_dir), "rev-parse", "--show-toplevel"), "lib")
    lib = os.path.normcase(os.path.realpath(lib)) + os.sep
    names = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f:
            f = os.path.normcase(os.path.realpath(f))
            if f.startswith(lib):
                names.add(f[len(lib) :].split(os.sep)[0])
    return tuple(sorted(names))


def provenance(exp_dir):
    """(sha, dirty, inputs, dirty_lines) of the experiment at `exp_dir` (resolved with realpath:
    a path through a symlink would leave the repository). `inputs` holds the git object ids of
    src, run.sh and requirements.txt at HEAD; a missing src is the empty tree. A missing input
    on a clean tree raises; on a dirty tree (an exploratory run) it is forty zeros. When the
    plan declares `uses_lib`, `inputs["lib"]` maps each name to the tree id of lib/<name>.
    Importing a package from lib/ that the plan doesn't declare raises: its code would affect
    the results outside the fingerprint. `dirty` covers the whole repository, lib/ included."""
    exp_dir = os.path.realpath(exp_dir)
    libs = declared_libs(exp_dir)
    undeclared = sorted(set(imported_libs(exp_dir)) - set(libs))
    if undeclared:
        raise ValueError("the run imports lib/%s, which plan.md doesn't declare: add `uses_lib: [%s]` to its frontmatter" % (", lib/".join(undeclared), ", ".join(sorted(set(libs) | set(undeclared)))))
    sha = _git(exp_dir, "rev-parse", "HEAD")
    rel = _git(exp_dir, "rev-parse", "--show-prefix").rstrip("/")
    status = _git(exp_dir, "status", "--porcelain", "--untracked-files=all")
    own = {rel + "/" + f for f in OUTPUT_FILES}
    dirs = tuple(rel + "/" + d for d in OUTPUT_DIRS)
    dirty = [l for l in status.splitlines() if l[3:] not in own and not l[3:].startswith(dirs)]
    inputs = {}
    for p in INPUT_PATHS:
        try:
            inputs[p] = _git(exp_dir, "rev-parse", "-q", "--verify", "HEAD:%s/%s" % (rel, p))
        except subprocess.CalledProcessError:
            if p == "src":
                inputs[p] = EMPTY_TREE
            elif dirty:
                inputs[p] = "0" * 40
            else:
                raise
    if libs:
        inputs["lib"] = {n: _git(exp_dir, "rev-parse", "-q", "--verify", "HEAD:lib/%s" % n) for n in libs}
    return sha, bool(dirty), inputs, dirty


def tolerances(plan_path):
    """The plan's "- tolerance <metric>: <number>[%]" lines, without the prefix."""
    with open(plan_path, encoding="utf-8") as f:
        return [l[len("- tolerance ") :].strip() for l in f if l.startswith("- tolerance ")]


def pip_freeze(python):
    """The `pip freeze` lines of the venv whose interpreter is `python` (uv's venvs have no pip,
    so through `uv pip freeze --python` when uv is on PATH)."""
    for cmd in (["uv", "pip", "freeze", "--python", python], [python, "-m", "pip", "freeze"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
        return [l.strip() for l in out.splitlines() if l.strip()]
    return []


def env_block(device, memory, packages):
    """results.json's env: python, os, packages (pip freeze lines: `pip_freeze`, or a file the
    run wrote), gpu (on CUDA: the device, driver and CUDA version; on MPS: the chip), and memory
    (the memory guard's summary)."""
    gpu = None
    if device == "cuda":
        import torch

        try:
            drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        except OSError:
            drv = "unknown"
        gpu = "%s, driver %s, CUDA %s via torch %s" % (torch.cuda.get_device_name(0), drv, torch.version.cuda, torch.__version__)
    elif device == "mps":
        import torch

        try:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or "unknown"
        except OSError:
            chip = "unknown"
        gpu = "%s (MPS) via torch %s" % (chip, torch.__version__)
    if platform.system() == "Darwin":
        osname = "macOS %s %s" % (platform.mac_ver()[0], platform.machine())
    else:
        osname = "%s %s %s" % (platform.system(), platform.version(), platform.machine())
    return {"python": platform.python_version(), "os": osname, "packages": list(packages), "gpu": gpu, "memory": memory}


def metric(v, unit, n, ci=None):
    """A metrics entry; ci = (low, high, level)."""
    m = {"value": float(v), "unit": unit, "n": int(n)}
    if ci is not None:
        m["ci"] = {"low": float(ci[0]), "high": float(ci[1]), "level": float(ci[2])}
    return m


# --- the wall clock over invocations ------------------------------------------------------------


class ProvenanceChanged(RuntimeError):
    """The code differs from the run's first invocation, or the tree is dirty in a run that
    isn't exploratory: resuming it or recording its results would bind them to other code."""


def _prov_record(exp_dir):
    sha, dirty, inputs, lines = provenance(exp_dir)
    return {"sha": sha, "dirty": dirty, "inputs": inputs}, lines


class Invocations:
    """An append-only ledger (JSON lines) of the run's invocations, so wall_clock_s covers the
    whole run when it was resumed, and provenance is the code each invocation ran.

    `start()` when an invocation begins: it records the commit, dirtiness and `inputs` then. In
    a run that isn't exploratory it refuses a dirty tree, and a resume (`fresh=False`) refuses
    code whose `inputs` differ from the first invocation's. `beat()` with each checkpoint and
    `end()` at the end record its wall time; an invocation that died leaves its last beat as its
    end. `fresh` (required) says whether this is a new run, which removes an old ledger, or a
    resume of the one there. Keep the file beside the run's checkpoints (in runs/), not with
    the results."""

    def __init__(self, path, exp_dir, *, fresh, exploratory):
        self.path = path
        self.exp_dir = exp_dir
        self.fresh = bool(fresh)
        self.exploratory = bool(exploratory)
        self.t0 = None
        self.id = None

    def _append(self, rec):
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def check(self, prov, lines, first=None):
        """Raises ProvenanceChanged when `prov` (a `_prov_record`) can't belong to this run."""
        if self.exploratory:
            return
        if prov["dirty"]:
            raise ProvenanceChanged("the tree is dirty (%s): only an exploratory run runs on uncommitted code" % "; ".join(lines[:5]))
        if first is not None and prov["inputs"] != first["inputs"]:
            raise ProvenanceChanged("the code changed since the run's first invocation (inputs %s, now %s): start it fresh" % (json.dumps(first["inputs"], sort_keys=True), json.dumps(prov["inputs"], sort_keys=True)))

    def start(self):
        if self.fresh:
            if os.path.exists(self.path):
                os.remove(self.path)
            first = None
        else:
            recs = self.records()
            if not recs:
                raise ProvenanceChanged("nothing to resume: %s has no invocations" % self.path)
            first = recs[0]["prov"]
        prov, lines = _prov_record(self.exp_dir)
        self.check(prov, lines, first)
        self.t0 = time.time()
        self.id = "%d-%d" % (os.getpid(), int(self.t0 * 1000))
        self._append({"id": self.id, "start": self.t0, "end": self.t0, "prov": prov})
        return self

    def beat(self):
        """Records the invocation's progress (call it with each checkpoint)."""
        self._append({"id": self.id, "start": self.t0, "end": time.time()})

    end = beat

    def records(self):
        """Every invocation in order of its start: {"id", "start", "end", "prov"}, the last
        record of each giving its end."""
        out = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:  # a line cut short by a crash
                        continue
                    r = out.setdefault(d["id"], {"id": d["id"], "start": d["start"], "end": d["end"], "prov": d.get("prov")})
                    r["end"] = max(r["end"], d["end"])
                    if d.get("prov") is not None:
                        r["prov"] = d["prov"]
        return sorted(out.values(), key=lambda r: r["start"])

    def total_s(self):
        """Seconds over all invocations, the running one up to now."""
        tot = 0.0
        for r in self.records():
            e = time.time() if r["id"] == self.id else r["end"]
            tot += e - r["start"]
        return tot

    def summary(self):
        """results.json's `invocations`: per invocation its start (UTC), wall seconds, commit
        and dirtiness."""
        out = []
        for r in self.records():
            e = time.time() if r["id"] == self.id else r["end"]
            p = r["prov"] or {}
            out.append({"start": datetime.datetime.fromtimestamp(r["start"], datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "wall_s": round(e - r["start"], 1), "sha": p.get("sha"), "dirty": p.get("dirty")})
        return out


# --- writing ------------------------------------------------------------------------------------


def reproduce_lines(command, expected_wall_s, tolerance_lines, extra=()):
    """The Reproduce section's body: the command, `extra` (what a rerun needs beyond it, e.g. a
    flag for a smaller machine or rebuilding a cache), the expected wall clock and the plan's
    tolerances (`tolerances`)."""
    L = ["```sh", command, "```", ""]
    L += list(extra) + ([""] if extra else [])
    L.append("Expected wall clock: about %s." % _duration(expected_wall_s))
    if tolerance_lines:
        L.append("Tolerances (plan.md): " + "; ".join("`%s`" % t for t in tolerance_lines) + ".")
    else:
        L.append("Tolerances (plan.md): none.")
    L.append("A rerun reproduces when every criterion's verdict is unchanged and each toleranced metric is within its tolerance.")
    return L


def _duration(s):
    s = float(s)
    if s < 120:
        return "%.0f s" % s
    if s < 7200:
        return "%.0f min" % (s / 60)
    return "%.1f h" % (s / 3600)


def _fmt(v):
    if isinstance(v, float):
        return "%.4g" % v
    return str(v)


def write_results(out_dir, *, experiment, title, exp_dir, tests, verdicts, metrics, seeds, invocations, env, exploratory, checks, deviations, figures, reproduce, notes, other_commits=(), eval_block=None, extra=None, sections=()):
    """Writes out_dir/results.json and results.md; returns the results dict.

    verdicts: {claim: {"verdict", "evidence"}} for every claim in `tests` (an exploratory run's
    are all "inconclusive"). metrics: {name: metric(...)}. checks: results.md lines, one per
    check ("- <module> (<kind>): ...", or "- none (<why no check applies>)"). deviations, notes: lines (without "- "); figures:
    (path relative to the experiment, caption) pairs. reproduce: `reproduce_lines(...)`.
    other_commits: entries for domain repos after research's. extra: more top-level fields of
    results.json. sections: (heading, lines) pairs placed after the Metrics section.
    invocations: the run's `Invocations`, started (its exploratory flag must match): the wall
    clock is its total, and the results are refused unless every invocation and the tree now
    ran the same `inputs` (and, outside an exploratory run, a clean tree)."""
    missing = set(tests) - set(verdicts)
    if missing:
        raise ValueError("no verdict for %s" % sorted(missing))
    for c, v in verdicts.items():
        if v["verdict"] not in VERDICTS:
            raise ValueError("%s: verdict %r" % (c, v["verdict"]))
        if exploratory and v["verdict"] != "inconclusive":
            raise ValueError("%s: an exploratory run's verdicts are inconclusive, not %r" % (c, v["verdict"]))
    if not checks:
        raise ValueError("checks: give one line per check, or \"- none (<why no check applies>)\"")
    if invocations.exploratory != bool(exploratory):
        raise ValueError("the invocations ledger's exploratory flag differs from the results'")
    recs = invocations.records()
    if not recs or invocations.id is None:
        raise ValueError("no invocation started: call invocations.start() when the run begins")
    sha, dirty, inputs, dirty_lines = provenance(exp_dir)
    if dirty and not exploratory:
        raise ValueError("the tree is dirty (%s): only an exploratory run records results from it" % "; ".join(dirty_lines[:5]))
    if not exploratory:
        for r in recs:
            if r["prov"] is None or r["prov"]["dirty"] or r["prov"]["inputs"] != inputs:
                raise ProvenanceChanged("invocation %s ran other code than the tree has now (%s): rerun from a fresh start" % (r["id"], json.dumps(r["prov"], sort_keys=True)))
    res = {
        "schema": 1,
        "experiment": experiment,
        "date": datetime.date.today().isoformat(),
        "commits": [{"repo": "research", "sha": sha, "dirty": dirty}] + list(other_commits),
        "inputs": inputs,
        "exploratory": bool(exploratory),
        "tests": list(tests),
        "verdicts": {c: verdicts[c] for c in tests},
        "metrics": metrics,
        "seeds": list(seeds),
        "wall_clock_s": round(float(invocations.total_s()), 1),
        "env": env,
        "invocations": invocations.summary(),
    }
    if eval_block is not None:
        res["eval"] = eval_block
    res.update(extra or {})
    from .resume import save_json

    os.makedirs(out_dir, exist_ok=True)
    save_json(os.path.join(out_dir, "results.json"), res)

    L = ["# %s: results" % title, ""]
    L.append("Experiment `%s`, run on %s at research `%s` (code id `inputs.src` `%s`)%s. Plan: [plan.md](plan.md). Machine-readable results: [results.json](results.json)." % (experiment, res["date"], sha[:12], inputs["src"][:12], ", exploratory" if exploratory else ""))
    L += ["", "## Verdicts", "", "| Claim | Verdict | Evidence |", "|---|---|---|"]
    L += ["| %s | %s | %s |" % (c, verdicts[c]["verdict"], verdicts[c]["evidence"].replace("|", "\\|")) for c in tests]
    L += ["", "## Metrics", "", "| Metric | Value | Unit | n | CI |", "|---|---|---|---|---|"]
    for k, m in metrics.items():
        ci = m.get("ci")
        L.append("| %s | %s | %s | %d | %s |" % (k, _fmt(m["value"]), m["unit"], m["n"], "[%s, %s] at %s" % (_fmt(ci["low"]), _fmt(ci["high"]), _fmt(ci["level"])) if ci else ""))
    for heading, lines in sections:
        L += ["", "## " + heading, ""] + list(lines)
    L += ["", "## Checks", ""] + list(checks)
    L += ["", "## Deviations from the plan", ""] + (["- " + d for d in deviations] or ["- none"])
    L += ["", "## Figures", ""] + (["- ![%s](%s)" % (cap, p) for p, cap in figures] or ["- none"])
    L += ["", "## Reproduce", ""] + list(reproduce)
    L += ["", "## Notes", ""] + (["- " + n for n in notes] or ["- none"]) + [""]
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    return res
