import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from kb.tests.helpers import RepoTest, git_free_env


def decoy_git(decoy, *args):
    return subprocess.run(["git", "-C", decoy] + list(args), env=git_free_env(), stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, encoding="utf-8")


class GitEnvTest(unittest.TestCase):
    """A caller's GIT_* variables (as `git rebase --exec` sets them) must not reach the
    fixtures' git calls or the tools' own."""

    def test_fixtures_ignore_callers_git_env(self):
        decoy = tempfile.mkdtemp(prefix="kbdecoy-")
        self.addCleanup(shutil.rmtree, decoy)
        self.assertEqual(decoy_git(decoy, "init", "-q").returncode, 0)
        seen = {}

        class Inner(RepoTest):
            def runTest(inner):
                sha = inner.commit_all()
                seen["git_dir"] = inner.git("rev-parse", "--absolute-git-dir")
                seen["sha"] = sha
                inner.assertClean(base=sha)  # the tools' git calls find the fixture's commit

        bogus = {"GIT_DIR": os.path.join(decoy, ".git"), "GIT_WORK_TREE": decoy,
                 "GIT_INDEX_FILE": os.path.join(decoy, ".git", "index")}
        with mock.patch.dict(os.environ, bogus):
            case = Inner()
            result = unittest.TestResult()
            case.run(result)
            self.assertEqual(os.environ["GIT_DIR"], bogus["GIT_DIR"])  # restored after the case
        self.assertEqual(result.errors + result.failures, [])
        self.assertTrue(result.wasSuccessful())
        self.assertEqual(seen["git_dir"], os.path.realpath(os.path.join(case.root, ".git")))
        self.assertNotEqual(decoy_git(decoy, "rev-parse", "--verify", "-q", "HEAD").returncode, 0)
        self.assertEqual(decoy_git(decoy, "config", "core.bare").stdout.strip(), "false")
        self.assertFalse(os.path.exists(os.path.join(decoy, ".git", "index")))

    def test_git_free_env(self):
        env = git_free_env({"GIT_DIR": "x", "GIT_INDEX_FILE": "y", "PATH": "/bin", "HOME": "/h"}, GIT_AUTHOR_NAME="t")
        self.assertEqual(env, {"PATH": "/bin", "HOME": "/h", "GIT_AUTHOR_NAME": "t"})


if __name__ == "__main__":
    unittest.main()
