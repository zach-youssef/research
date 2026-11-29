"""Command-line interface of `kb.py`."""

import argparse
import os
import sys

from . import browse, check, index, new, primers, search, show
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
    pi = sub.add_parser("index", help="regenerate INDEX.md, the area pages and the notes' Experiments blocks")
    pi.add_argument("--check", action="store_true", help="exit 1 when they are stale; write nothing")
    pn = sub.add_parser("new", help="scaffold a note, plan or primer from templates/")
    pn.add_argument("kind", choices=("paper", "experiment", "primer"))
    pn.add_argument("name", help="the paper id, the experiment slug or the area slug")
    pt = sub.add_parser("stamp", help="record an area's notes as they are now in its primer")
    pt.add_argument("area")
    ps = sub.add_parser("search", help="lines containing every term")
    ps.add_argument("query", nargs="+")
    ps.add_argument("--tag")
    ps.add_argument("--status")
    ps.add_argument("--limit", type=int, default=search.DEFAULT_LIMIT, help="0 for no limit")
    pw = sub.add_parser("show", help="a note's frontmatter, outline, claims and backlinks")
    pw.add_argument("id")
    pb = sub.add_parser("browse", help="write the KB as one self-contained HTML page for reading")
    pb.add_argument("--out", required=True,
                    help="the HTML file to write (keep it out of the repo, or don't commit it)")
    args = p.parse_args(argv)

    if args.command == "new":
        try:
            if args.kind == "paper":
                path = new.new_paper(root, args.name)
            elif args.kind == "experiment":
                path = new.new_experiment(root, args.name)
            else:
                path = new.new_primer(root, args.name)
                primers.stamp(Repo(root), args.name)  # nothing to clear in a new primer
        except new.NewError as e:
            print("kb.py new: %s" % e, file=sys.stderr)
            return 1
        print(path, file=out)
        return 0

    repo = Repo(root)
    if args.command == "stamp":
        try:
            path, cleared = primers.stamp(repo, args.area)
        except ValueError as e:
            print("kb.py stamp: %s" % e, file=sys.stderr)
            return 1
        # What the writer is accepting as read, so it shows and can go in the commit message.
        for message in cleared:
            print("cleared: %s" % message, file=out)
        print(path, file=out)
        return 0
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
        for path, text in changes:
            print("%s %s" % ("wrote" if text is not None else "removed", path), file=out)
        return 0
    if args.command == "search":
        if args.limit < 0:
            print("kb.py search: --limit is 0 (no limit) or more, not %d" % args.limit, file=sys.stderr)
            return 2
        hits = search.search(repo, " ".join(args.query), args.tag, args.status, args.limit or None)
        for h in hits:
            print(search.format_hit(h), file=out)
        return 0
    if args.command == "show":
        lines = show.show(repo, args.id)
        if lines is None:
            print("kb.py show: no note or topic %s" % args.id, file=sys.stderr)
            return 1
        print("\n".join(lines), file=out)
        return 0
    if args.command == "browse":
        try:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(browse.render(repo))
        except OSError as e:
            print("kb.py browse: %s" % e, file=sys.stderr)
            return 1
        print(args.out, file=out)
        return 0
    return 2
