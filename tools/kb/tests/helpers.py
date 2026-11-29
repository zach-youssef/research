"""A throwaway repository for the tests: templates and the example note from the real repo,
plus notes derived from the example."""

import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from kb import check
from kb.repo import Repo

REAL_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EXAMPLE = os.path.join(REAL_ROOT, "kb", "papers", "_example.md")


def git_free_env(base=None, **extra):
    """`base` (default os.environ) without any GIT_* variable, plus `extra`. Every git call
    a test makes, directly or through the tools, runs with this: a caller's GIT_DIR,
    GIT_WORK_TREE or GIT_INDEX_FILE (set under `git rebase --exec`, for example) would
    otherwise send the fixtures' git commands to the caller's repository."""
    env = {k: v for k, v in (os.environ if base is None else base).items() if not k.startswith("GIT_")}
    env.update(extra)
    return env


def example_text():
    with open(EXAMPLE, encoding="utf-8") as f:
        return f.read()


def derived_note(paper_id, year, related="- none"):
    """The example note as `paper_id`, with its links replaced so it stands alone."""
    text = example_text().replace("id: example2000jittered", "id: " + paper_id)
    text = text.replace("year: 2000", "year: %s" % year)
    text = text.replace("- Open question: C2 restates [[sample1999grid#C2]]; is the proof here any tighter?\n", "")
    head, rest = text.split("## Related\n", 1)
    tail = rest[rest.index("## Experiments"):]
    return head + "## Related\n\n" + related + "\n\n" + tail


class RepoTest(unittest.TestCase):
    """Each test gets a fresh repo: the example as example2000jittered (the known-good note)
    and the two notes it links."""

    def setUp(self):
        # The tools' own git calls inherit os.environ, so clear GIT_* there for the test.
        patcher = mock.patch.dict(os.environ, git_free_env(), clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.root = tempfile.mkdtemp(prefix="kbtest-")
        self.addCleanup(shutil.rmtree, self.root)
        shutil.copytree(os.path.join(REAL_ROOT, "templates"), os.path.join(self.root, "templates"))
        os.makedirs(os.path.join(self.root, "kb", "papers"))
        os.makedirs(os.path.join(self.root, "kb", "topics"))
        os.makedirs(os.path.join(self.root, "experiments"))
        self.write("kb/papers/_example.md", example_text())
        self.write("kb/papers/example2000jittered.md", example_text())
        self.write("kb/papers/sample1999grid.md", derived_note("sample1999grid", 1999))
        self.write("kb/papers/sample2001hashing.md", derived_note("sample2001hashing", 2001))
        self.index()

    def path(self, rel):
        return os.path.join(self.root, rel)

    def write(self, rel, text):
        p = self.path(rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)

    def read(self, rel):
        with open(self.path(rel), encoding="utf-8") as f:
            return f.read()

    def edit(self, rel, old, new):
        text = self.read(rel)
        self.assertIn(old, text, "fixture edit: %r not in %s" % (old, rel))
        self.write(rel, text.replace(old, new, 1))

    def index(self):
        from kb import index
        repo = Repo(self.root)
        index.write(repo, index.stale(repo))

    def issues(self, base=None, level="error"):
        return [i for i in check.run(Repo(self.root), base) if i.level == level]

    def messages(self, base=None, level="error"):
        return [str(i) for i in self.issues(base, level)]

    def assertClean(self, base=None):
        self.assertEqual(self.messages(base), [])

    def assertError(self, fragment, base=None, path=None):
        msgs = self.messages(base)
        hits = [m for m in msgs if fragment in m and (path is None or m.startswith(path))]
        self.assertTrue(hits, "no error containing %r; got:\n%s" % (fragment, "\n".join(msgs)))

    def git(self, *args):
        env = git_free_env(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                           GIT_COMMITTER_EMAIL="t@t")
        return subprocess.run(["git", "-C", self.root] + list(args), check=True, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              encoding="utf-8").stdout.strip()

    def commit_all(self):
        if not os.path.isdir(self.path(".git")):
            self.git("init", "-q")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "fixture")
        return self.git("rev-parse", "HEAD")
