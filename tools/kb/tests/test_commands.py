import io
import os

from kb import cli
from kb.tests import fixtures
from kb.tests.helpers import RepoTest


class CommandTest(RepoTest):
    def run_cli(self, *argv):
        out = io.StringIO()
        code = cli.main(list(argv), root=self.root, out=out)
        return code, out.getvalue()

    def test_search(self):
        code, out = self.run_cli("search", "DART", "throwing")
        self.assertEqual(code, 0)
        lines = out.strip().split("\n")
        self.assertIn("example2000jittered §Problem L30: Dart throwing gives well-spaced samples but slows "
                      "down sharply as the domain fills, because", lines)
        self.assertTrue(all("_example" not in l for l in lines))
        self.assertTrue(all(l.split(" ")[0] in ("example2000jittered", "sample1999grid", "sample2001hashing")
                            for l in lines))

    def test_search_filters(self):
        self.edit("kb/papers/sample1999grid.md", "tags: [sampling, blue-noise, example]", "tags: [grids]")
        _, out = self.run_cli("search", "dart", "--tag", "grids")
        self.assertTrue(out and all(l.startswith("sample1999grid ") for l in out.strip().split("\n")))
        _, out = self.run_cli("search", "dart", "--status", "skimmed")
        self.assertEqual(out, "")
        _, out = self.run_cli("search", "dart", "--limit", "2")
        self.assertEqual(len(out.strip().split("\n")), 2)
        _, out = self.run_cli("search", "jittered", "--limit", "1")
        self.assertEqual(out.split(" L")[0], "example2000jittered §frontmatter")

    def test_search_negative_limit(self):
        self.assertEqual(self.run_cli("search", "dart", "--limit", "-1"), (2, ""))

    def test_search_topics(self):
        self.write("kb/topics/sampling.md", fixtures.TOPIC)
        _, out = self.run_cli("search", "fits in memory")
        self.assertEqual(out, "sampling §Compatibility: grid timing with spacing L15: - S1: The grid fits in memory.\n")

    def test_show(self):
        self.write("experiments/%s/plan.md" % fixtures.EXP, fixtures.plan())
        code, out = self.run_cli("show", "sample1999grid")
        self.assertEqual(code, 0)
        self.assertIn("id: sample1999grid\n", out)
        self.assertIn("  L22 ## TL;DR\n", out)
        self.assertIn("  L49 - C1: Run time is linear", out)
        self.assertIn("kb/papers/example2000jittered.md:68 [[sample1999grid]]", out)
        self.assertIn("kb/papers/example2000jittered.md:64 [[sample1999grid#C2]]", out)
        self.assertNotIn("Places one random point", out)  # no body
        code, out = self.run_cli("show", "example2000jittered")
        self.assertIn("experiments/%s/plan.md:4 example2000jittered#C1" % fixtures.EXP, out)
        self.assertIn("experiments/%s/plan.md:5 example2000jittered#A1" % fixtures.EXP, out)

    def test_show_outline_skips_code_blocks(self):
        self.edit("kb/papers/sample1999grid.md", "## Method\n", "## Method\n\n```\n## not a heading\n```\n")
        _, out = self.run_cli("show", "sample1999grid")
        self.assertIn(" ## Method\n", out)
        self.assertNotIn("not a heading", out)

    def test_show_missing(self):
        self.assertEqual(self.run_cli("show", "nothing2000here")[0], 1)

    def test_new_paper(self):
        code, out = self.run_cli("new", "paper", "doe2024widgets")
        self.assertEqual((code, out), (0, "kb/papers/doe2024widgets.md\n"))
        text = self.read("kb/papers/doe2024widgets.md")
        self.assertTrue(text.startswith("---\nid: doe2024widgets\ntitle: <title as printed>\n"))
        self.assertIn("\ntags: [<tag>, <tag>]\narea: <primary research area", text)
        self.assertIn("\narea2: <another area", text)
        self.assertEqual(self.run_cli("new", "paper", "doe2024widgets")[0], 1)  # exists
        self.assertEqual(self.run_cli("new", "paper", "Doe2024")[0], 1)  # bad id

    def test_new_experiment(self):
        from kb import new
        rel = new.new_experiment(self.root, "grid-speed", today="2026-03-04")
        self.assertEqual(rel, os.path.join("experiments", "2026-03-04-grid-speed", "plan.md"))
        self.assertIn("id: 2026-03-04-grid-speed\n", self.read(rel))
        with self.assertRaises(new.NewError):
            new.new_experiment(self.root, "grid-speed", today="2026-03-04")
        with self.assertRaises(new.NewError):
            new.new_experiment(self.root, "Grid Speed")
