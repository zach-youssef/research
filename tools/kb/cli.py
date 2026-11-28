"""Command-line interface of `kb.py`."""

import argparse
import os
import sys

from . import check, index
from .repo import Repo

DEFAULT_BASE = "origin/main"


def repo_root():
    """The repository root: the directory holding kb.py."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv=None, root=None, out=None):
    out = out or sys.stdout
    root = root or repo_root()
    p = argparse.ArgumentParser(prog="kb.py", description="Check, index and search the knowledge base.")
    sub = p.add_subparsers(dest="command")
    sub.required = True
    pc = sub.add_parser("check", help="validate notes, topics and experiments")
    pc.add_argument("--base", default=DEFAULT_BASE,
                    help="the ref ids must stay stable against (default %s; `none` skips)" % DEFAULT_BASE)
    pi = sub.add_parser("index", help="regenerate INDEX.md and the notes' Experiments blocks")
    pi.add_argument("--check", action="store_true", help="exit 1 when they are stale; write nothing")
    args = p.parse_args(argv)

    repo = Repo(root)
    if args.command == "check":
        base = None if args.base in ("", "none") else args.base
        issues = check.run(repo, base)
        for i in issues:
            print(i, file=out)
        errors = sum(1 for i in issues if i.level == "error")
        warnings = len(issues) - errors
        print("%d error(s), %d warning(s)" % (errors, warnings), file=out)
        return 1 if errors else 0
    if args.command == "index":
        changes = index.stale(repo)
        if args.check:
            for path, _ in changes:
                print("stale: %s" % path, file=out)
            return 1 if changes else 0
        index.write(repo, changes)
        for path, _ in changes:
            print("wrote %s" % path, file=out)
        return 0
    return 2
