"""R-tier outputs stay out of git: writes under ``experiments/`` (or anywhere outside ``runs/``)
are refused, and the committed-results grep finds a planted real-game cluster table anywhere in
the repo."""

import json
import os
import subprocess
import tempfile

import _util  # noqa: F401

from extract import guard, r0


def _refused(path: str, repo: str) -> bool:
    try:
        guard.out_dir(path, repo)
    except guard.GuardError:
        return True
    return False


def run() -> str:
    with tempfile.TemporaryDirectory() as d:
        repo = os.path.realpath(d)
        exp = os.path.join(repo, "experiments", "x")
        os.makedirs(exp)
        os.makedirs(os.path.join(repo, "runs"))
        assert _refused(os.path.join(exp, "tiers"), repo), "a write under experiments/"
        assert _refused(os.path.join(repo, "elsewhere"), repo), "a write outside runs/"
        assert _refused(os.path.join(repo, "runs"), repo), "a write to runs/ itself"
        link = os.path.join(repo, "runs", "link")
        os.symlink(exp, link)
        assert _refused(os.path.join(link, "tiers"), repo), "a symlink into experiments/"
        ok = guard.out_dir(os.path.join(repo, "runs", "x", "tiers", "r0"), repo)
        assert os.path.isdir(ok)
        r0.write({"stats": {"provenance": guard.MARKER}}, ok, repo)
        assert os.path.isfile(os.path.join(ok, "stats.json"))
        try:
            r0.write({"stats": {}}, os.path.join(exp, "t"), repo)
        except guard.GuardError:
            pass
        else:
            raise AssertionError("r0.write wrote under experiments/")
        assert not os.path.exists(os.path.join(exp, "t"))

        # The grep: a cluster table as R0 writes it, planted in a git repo's experiment.
        subprocess.run(["git", "init", "-q", repo], check=True)
        with open(os.path.join(repo, ".gitignore"), "w") as f:
            f.write("/runs/\n")           # as the real repo's: R-tier output lives there
        clean = os.path.join(exp, "results.json")
        with open(clean, "w") as f:
            json.dump({"tier": "S", "clusters": {"c1": {"contact": "death"}}}, f)
        subprocess.run(["git", "-C", repo, "add", "-A"], check=True)
        assert guard.committed_hits(exp) == [], "a tier S table was flagged"
        planted = os.path.join(exp, "tables", "gunbird.json")
        os.makedirs(os.path.dirname(planted))
        with open(planted, "w") as f:
            json.dump({"tier": r0.TIER, "game_id": "gunbird",
                       "clusters": {"c1": {"contact": "death"}}}, f, indent=1)
        hits = guard.committed_hits(exp)        # untracked counts: it could be added next
        assert hits == [planted], hits
        subprocess.run(["git", "-C", repo, "add", "-A"], check=True)
        assert guard.committed_hits(exp) == [planted]
        # The marker alone (a copied roles.json without a tier field) is found too, and outside
        # the experiment (the repo-wide default).
        kb = os.path.join(repo, "kb", "roles.json")
        os.makedirs(os.path.dirname(kb))
        with open(kb, "w") as f:
            json.dump({"provenance": guard.MARKER, "player_keys": [[1, 2]]}, f)
        assert sorted(guard.committed_hits(repo)) == sorted([planted, kb]), \
            guard.committed_hits(repo)

    real = guard.committed_hits()
    assert real == [], "R-tier output in the repo's files: %s" % real
    return "4 refusals, the planted table and marker found, the repo's files clean"
