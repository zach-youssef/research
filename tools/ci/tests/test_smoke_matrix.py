import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from ci.smoke_matrix import ZERO_SHA, changed_since, choose, flagged, main

PLAN = "---\nid: {id}\nci_smoke: {flag}\n---\n\n# x\n"
A, B, C = "2026-01-01-a", "2026-01-02-b", "2026-01-03-c"


def write(repo, rel, text="x\n"):
    path = os.path.join(repo, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def experiment(repo, name, flag, code=True):
    write(repo, "experiments/%s/plan.md" % name, PLAN.format(id=name, flag=flag))
    if code:
        write(repo, "experiments/%s/run.sh" % name, "#!/bin/sh\n")
        write(repo, "experiments/%s/src/main.py" % name)


class ChooseTest(unittest.TestCase):
    def setUp(self):
        self.repo = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.repo)
        experiment(self.repo, A, "true")
        experiment(self.repo, B, "false")
        experiment(self.repo, C, "true")
        experiment(self.repo, "2026-01-05-proposal", "true", code=False)
        os.makedirs(os.path.join(self.repo, "experiments", "_reference"))
        write(self.repo, "experiments/2026-01-04-d/plan.md", "no frontmatter\n")
        write(self.repo, "experiments/2026-01-04-d/run.sh")

    def test_flagged(self):
        # Unflagged, unparsable and plan-only (proposed, no run.sh) experiments are left out.
        self.assertEqual(flagged(self.repo), [A, C])

    def test_code_changes(self):
        self.assertEqual(choose(self.repo, ["experiments/%s/src/x/y.py" % A]), [A])
        self.assertEqual(choose(self.repo, ["experiments/%s/run.sh" % C,
                                            "experiments/%s/requirements.txt" % A]), [A, C])

    def test_lib_changes(self):
        # A change under lib/<name>/ smokes the flagged experiments whose plan declares it, and
        # only those: not a flagged one without uses_lib, an unflagged user or another package.
        write(self.repo, "experiments/%s/plan.md" % A,
              "---\nid: %s\nci_smoke: true\nuses_lib: [gthrun]\n---\n\n# x\n" % A)
        write(self.repo, "experiments/%s/plan.md" % B,
              "---\nid: %s\nci_smoke: false\nuses_lib: [gthrun]\n---\n\n# x\n" % B)
        self.assertEqual(choose(self.repo, ["lib/gthrun/loader.py"]), [A])
        self.assertEqual(choose(self.repo, ["lib/gthrun/tests/test_resume.py", "lib/gthbaselines/x.py"]), [A])
        self.assertEqual(choose(self.repo, ["lib/gthbaselines/check.sh"]), [])
        self.assertEqual(choose(self.repo, ["lib/README.md"]), [])

    def test_docs_only(self):
        for p in ("experiments/%s/plan.md" % A, "experiments/%s/results.md" % A,
                  "experiments/%s/results.json" % A, "experiments/%s/figures/f.png" % A,
                  "experiments/%s/srcnotes.md" % A, "experiments/%s/src" % A,
                  "experiments/%s/sub/run.sh" % A, "experiments/%s/sub/src/m.py" % A,
                  "experiments/%s/sub/requirements.txt" % A, "docs/experiments.md",
                  "kb/papers/x.md", "kb/INDEX.md", "README.md", "tools/kb/check.py"):
            self.assertEqual(choose(self.repo, [p]), [], p)

    def test_unflagged_or_plan_only(self):
        self.assertEqual(choose(self.repo, ["experiments/%s/src/m.py" % B]), [])
        self.assertEqual(choose(self.repo, ["experiments/2026-01-05-proposal/plan.md"]), [])

    def test_all(self):
        self.assertEqual(choose(self.repo, None), [A, C])
        for p in ("tools/ci/smoke_matrix.py", "tools/ci/tests/test_smoke_matrix.py",
                  "tools/kb/frontmatter.py", "tools/kb/__init__.py",
                  ".github/workflows/experiments-smoke.yml"):
            self.assertEqual(choose(self.repo, [p]), [A, C], p)


def git_free_env(base=None):
    """`base` (default os.environ) without any GIT_* variable. A caller's GIT_DIR, GIT_WORK_TREE
    or GIT_INDEX_FILE (set under `git rebase --exec`, for example) would otherwise send the
    fixtures' git commands, and smoke_matrix's own, to the caller's repository."""
    return {k: v for k, v in (os.environ if base is None else base).items()
            if not k.startswith("GIT_")}


class GitTest(unittest.TestCase):
    """changed_since and main against a real repository."""

    def git(self, *args):
        return subprocess.run(["git", "-C", self.repo] + list(args), check=True,
                              env=git_free_env(), stdout=subprocess.PIPE,
                              universal_newlines=True).stdout.strip()

    def commit(self, message):
        self.git("add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                 "-c", "core.hooksPath=/dev/null", "commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def run_main(self, base):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main(["--base", base], repo=self.repo, out=out), 0)
        return json.loads(out.getvalue()), err.getvalue()

    def setUp(self):
        # smoke_matrix's own git calls inherit os.environ, so clear GIT_* there for the test.
        patcher = mock.patch.dict(os.environ, git_free_env(), clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.repo = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.repo)
        self.git("init", "-q", "-b", "main")
        experiment(self.repo, A, "true")
        experiment(self.repo, B, "true")
        experiment(self.repo, C, "true")
        self.base = self.commit("base")

    def test_rename_and_delete(self):
        self.git("checkout", "-q", "-b", "work")
        # A rename out of one experiment into another counts on both sides; a deleted
        # experiment has no plan.md left, so it isn't chosen.
        self.git("mv", "experiments/%s/src/main.py" % A, "experiments/%s/src/moved.py" % C)
        self.git("rm", "-q", "-r", "experiments/%s" % B)
        self.commit("work")
        changed = changed_since(self.repo, "main")
        self.assertIn("experiments/%s/src/main.py" % A, changed)
        self.assertIn("experiments/%s/src/moved.py" % C, changed)
        self.assertEqual(choose(self.repo, changed), [A, C])
        self.assertEqual(self.run_main("main"), ([A, C], ""))

    def test_triple_dot(self):
        # main moves ahead after the branch point: its changes aren't the branch's.
        self.git("checkout", "-q", "-b", "work")
        write(self.repo, "experiments/%s/run.sh" % A, "#!/bin/sh\necho a\n")
        self.commit("work")
        self.git("checkout", "-q", "main")
        write(self.repo, "experiments/%s/requirements.txt" % B, "numpy==2.0.2\n")
        self.commit("main ahead")
        self.git("checkout", "-q", "work")
        self.assertEqual(changed_since(self.repo, "main"), ["experiments/%s/run.sh" % A])
        self.assertEqual(self.run_main("main"), ([A], ""))

    def test_docs_only_push(self):
        write(self.repo, "experiments/%s/results.md" % A)
        write(self.repo, "docs/experiments.md")
        self.commit("docs")
        self.assertEqual(self.run_main(self.base), ([], ""))

    def test_unusable_base_chooses_all(self):
        self.assertEqual(self.run_main("none"), ([A, B, C], ""))
        self.assertEqual(self.run_main(ZERO_SHA), ([A, B, C], ""))
        ids, err = self.run_main("1234567" * 5 + "12345")  # 40 hex, not in the repo
        self.assertEqual(ids, [A, B, C])
        self.assertIn("not a commit here", err)

    def test_done_plan_with_a_moved_pin_is_left_out(self):
        # A done plan whose run.sh pins a lib/ tree that HEAD no longer has can't pass its smoke,
        # so it's left out and named; a live plan with the same pin isn't (its smoke should fail).
        write(self.repo, "lib/gthbaselines/__init__.py", "")
        self.commit("lib")
        tree = self.git("rev-parse", "HEAD:lib/gthbaselines")
        for name, status in ((A, "done"), (B, "approved"), (C, "done")):
            write(self.repo, "experiments/%s/plan.md" % name,
                  "---\nid: %s\nstatus: %s\nci_smoke: true\n---\n\n# x\n" % (name, status))
            write(self.repo, "experiments/%s/run.sh" % name,
                  "#!/bin/sh\nLIB_TREE=%s  # git rev-parse HEAD:lib/gthbaselines\n" % tree)
        self.commit("pinned")
        self.assertEqual(self.run_main("none"), ([A, B, C], ""))  # every pin is at HEAD
        write(self.repo, "lib/gthbaselines/__init__.py", "X = 1\n")
        self.commit("lib moved on")
        ids, err = self.run_main("none")
        self.assertEqual(ids, [B])
        for name in (A, C):
            self.assertIn("leaving out %s: done, and its run.sh pins lib tree %s" % (name, tree), err)
        self.assertNotIn(B, err)
        # Only the chosen ones are considered: a code change to B alone names nobody.
        write(self.repo, "experiments/%s/src/main.py" % B, "print(2)\n")
        base = self.git("rev-parse", "HEAD")
        self.commit("b")
        self.assertEqual(self.run_main(base), ([B], ""))


class GitDirDecoyTest(GitTest):
    """The same tests with GIT_DIR (and friends) pointing at a decoy repository, as under
    `git rebase --exec`: the fixture repository must be used, the decoy left alone."""

    def setUp(self):
        self.decoy = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.decoy)
        subprocess.run(["git", "init", "-q", "--bare", self.decoy], check=True,
                       env=git_free_env())
        patcher = mock.patch.dict(os.environ, {"GIT_DIR": self.decoy, "GIT_WORK_TREE": self.decoy,
                                               "GIT_INDEX_FILE": self.decoy + "/index"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.before = self.decoy_state()
        super().setUp()

    def decoy_state(self):
        state = {}
        for root, _, files in os.walk(self.decoy):
            for f in files:
                with open(os.path.join(root, f), "rb") as fh:
                    state[os.path.relpath(os.path.join(root, f), self.decoy)] = fh.read()
        return state

    def test_fixture_used_not_decoy(self):
        self.assertEqual(self.run_main(self.base), ([], ""))
        write(self.repo, "experiments/%s/src/new.py" % A, "print(1)\n")
        self.commit("work")
        self.assertEqual(self.run_main(self.base), ([A], ""))
        self.assertEqual(self.git("log", "--format=%s", "-1"), "work")
        self.assertEqual(self.decoy_state(), self.before)


if __name__ == "__main__":
    unittest.main()
