#!/usr/bin/env python3
"""Chooses the experiments whose `./run.sh --smoke` CI runs (docs/experiments.md, "CI smoke").

An experiment is chosen when its plan.md sets `ci_smoke: true`, it has a run.sh (a proposal is
plan.md only), and the diff from the base touches its code: `src/`, `run.sh` or
`requirements.txt`, or a package under `lib/` that its plan declares in `uses_lib`. Docs-only
changes (plan.md, results.*, figures/, notes, docs/) choose
nothing. A change to this tool, its tests, the frontmatter parser it uses or the workflow
chooses every flagged experiment, so the job tests itself; so do `--base none` (a new main) and
a base that isn't a commit in the clone (all zeros, or main's `before` after a force-push).

A `done` plan whose run.sh pins a lib/ tree (`LIB_TREE=<40 hex>`) that isn't any lib/ package's
tree at HEAD is left out, with a notice on stderr: its run.sh refuses any other tree, and the
pin is part of its record, so its smoke can't pass at HEAD.

Usage: smoke_matrix.py --base <rev | none>
Prints the chosen ids as a JSON list on one line. Stdlib only, Python 3.9.
"""

import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kb.frontmatter import FrontmatterError, parse  # noqa: E402

CODE_PATHS = ("src/", "run.sh", "requirements.txt")
# Paths whose change chooses every flagged experiment; a trailing `/` matches the directory.
SELF_PATHS = (".github/workflows/experiments-smoke.yml", "tools/ci/", "tools/kb/__init__.py",
              "tools/kb/frontmatter.py")
ZERO_SHA = "0" * 40
# A run.sh line pinning a lib/ package's tree (as tools/kb/check.py's LIB_TREE_PIN_RE).
LIB_TREE_PIN_RE = re.compile(r"^LIB_TREE=([0-9a-f]{40})\b", re.M)


def _is_self(path):
    return any(path == s or (s.endswith("/") and path.startswith(s)) for s in SELF_PATHS)


def flagged(repo):
    """Ids of the experiments under `repo` whose plan.md sets `ci_smoke: true` and that have a
    run.sh, sorted."""
    return sorted(_flagged_libs(repo))


def _flagged_libs(repo):
    """{id: the lib/ packages its plan's `uses_lib` declares} for the flagged experiments."""
    root = os.path.join(repo, "experiments")
    ids = {}
    for name in sorted(os.listdir(root)):
        plan = os.path.join(root, name, "plan.md")
        if name.startswith("_") or not os.path.isfile(plan):
            continue
        if not os.path.isfile(os.path.join(root, name, "run.sh")):
            continue
        with open(plan, encoding="utf-8") as f:
            lines = f.read().splitlines()
        try:
            fm, _ = parse(lines)
        except FrontmatterError:
            continue  # kb.py check reports it
        if fm.get("ci_smoke") == "true":
            libs = fm.get("uses_lib")
            ids[name] = set(libs) if isinstance(libs, list) else set()
    return ids


def _head_lib_trees(repo):
    """The tree ids of the directories under lib/ at HEAD (empty when there's no HEAD)."""
    proc = subprocess.run(["git", "-C", repo, "ls-tree", "HEAD", "lib/"], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, universal_newlines=True)
    if proc.returncode != 0:
        return set()
    return {line.split()[2] for line in proc.stdout.splitlines() if line.split()[1:2] == ["tree"]}


def stale_pins(repo, ids):
    """{id: pinned tree} for the `done` experiments among `ids` whose run.sh pins a lib/ tree that
    no lib/ package has at HEAD."""
    trees = None
    stale = {}
    for name in ids:
        exp = os.path.join(repo, "experiments", name)
        with open(os.path.join(exp, "plan.md"), encoding="utf-8") as f:
            fm, _ = parse(f.read().splitlines())
        if fm.get("status") != "done":
            continue
        with open(os.path.join(exp, "run.sh"), encoding="utf-8", errors="replace") as f:
            pins = LIB_TREE_PIN_RE.findall(f.read())
        if not pins:
            continue
        if trees is None:
            trees = _head_lib_trees(repo)
        lost = [t for t in pins if t not in trees]
        if lost:
            stale[name] = lost[0]
    return stale


def choose(repo, changed):
    """The flagged ids to smoke, given the changed paths (repo-relative, `/`-separated), or
    every flagged id when `changed` is None; less the done ones whose pinned lib/ tree moved on,
    each named on stderr."""
    ids = _choose(repo, changed)
    stale = stale_pins(repo, ids)
    for name in sorted(stale):
        print("smoke_matrix: leaving out %s: done, and its run.sh pins lib tree %s, which isn't at "
              "HEAD" % (name, stale[name]), file=sys.stderr)
    return [i for i in ids if i not in stale]


def _choose(repo, changed):
    libs = _flagged_libs(repo)
    ids = sorted(libs)
    if changed is None or any(_is_self(p) for p in changed):
        return ids
    hit = set()
    for p in changed:
        parts = p.split("/", 2)
        if len(parts) == 3 and parts[0] == "experiments":
            rest = parts[2]
            if rest in CODE_PATHS or rest.startswith(CODE_PATHS[0]):
                hit.add(parts[1])
        elif len(parts) >= 2 and parts[0] == "lib":
            hit.update(i for i in ids if parts[1] in libs[i])
    return [i for i in ids if i in hit]


def is_commit(repo, rev):
    """Whether `rev` names a commit in `repo`'s object store."""
    return subprocess.run(["git", "-C", repo, "cat-file", "-e", rev + "^{commit}"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def changed_since(repo, base):
    """Paths changed between the merge base of `base` and HEAD, and HEAD (renames count at
    both their old and new paths)."""
    out = subprocess.run(
        ["git", "-C", repo, "diff", "--name-only", "--no-renames", base + "...HEAD"],
        check=True, stdout=subprocess.PIPE, universal_newlines=True).stdout
    return [line for line in out.splitlines() if line]


def changed_or_all(repo, base):
    """`changed_since(repo, base)`, or None (every flagged experiment) when `base` is `none`,
    all zeros or not a commit in the clone."""
    if base in ("none", "", ZERO_SHA):
        return None
    if not is_commit(repo, base):
        print("smoke_matrix: base %s is not a commit here; choosing every flagged experiment"
              % base, file=sys.stderr)
        return None
    return changed_since(repo, base)


def main(argv=None, repo=None, out=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="a git revision, or `none` for every flagged experiment")
    args = ap.parse_args(argv)
    if repo is None:
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    print(json.dumps(choose(repo, changed_or_all(repo, args.base))), file=out or sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
