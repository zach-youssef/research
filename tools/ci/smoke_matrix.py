#!/usr/bin/env python3
"""Chooses the experiments whose `./run.sh --smoke` CI runs (docs/experiments.md, "CI smoke").

An experiment is chosen when its plan.md sets `ci_smoke: true`, it has a run.sh (a proposal is
plan.md only), and the diff from the base touches its code: `src/`, `run.sh` or
`requirements.txt`. Docs-only changes (plan.md, results.*, figures/, notes, docs/) choose
nothing. A change to this tool, its tests, the frontmatter parser it uses or the workflow
chooses every flagged experiment, so the job tests itself; so do `--base none` (a new main) and
a base that isn't a commit in the clone (all zeros, or main's `before` after a force-push).

Usage: smoke_matrix.py --base <rev | none>
Prints the chosen ids as a JSON list on one line. Stdlib only, Python 3.9.
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kb.frontmatter import FrontmatterError, parse  # noqa: E402

CODE_PATHS = ("src/", "run.sh", "requirements.txt")
# Paths whose change chooses every flagged experiment; a trailing `/` matches the directory.
SELF_PATHS = (".github/workflows/experiments-smoke.yml", "tools/ci/", "tools/kb/__init__.py",
              "tools/kb/frontmatter.py")
ZERO_SHA = "0" * 40


def _is_self(path):
    return any(path == s or (s.endswith("/") and path.startswith(s)) for s in SELF_PATHS)


def flagged(repo):
    """Ids of the experiments under `repo` whose plan.md sets `ci_smoke: true` and that have a
    run.sh, sorted."""
    root = os.path.join(repo, "experiments")
    ids = []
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
            ids.append(name)
    return ids


def choose(repo, changed):
    """The flagged ids to smoke, given the changed paths (repo-relative, `/`-separated), or
    every flagged id when `changed` is None."""
    ids = flagged(repo)
    if changed is None or any(_is_self(p) for p in changed):
        return ids
    hit = set()
    for p in changed:
        parts = p.split("/", 2)
        if len(parts) == 3 and parts[0] == "experiments":
            rest = parts[2]
            if rest in CODE_PATHS or rest.startswith(CODE_PATHS[0]):
                hit.add(parts[1])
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
