import io

from kb import cli, index
from kb.model import AREAS
from kb.repo import Repo
from kb.tests import fixtures
from kb.tests.helpers import RepoTest

NOTE = "kb/papers/example2000jittered.md"


class IndexTest(RepoTest):
    def run_cli(self, *argv):
        out = io.StringIO()
        code = cli.main(list(argv), root=self.root, out=out)
        return code, out.getvalue()

    def test_index_layout(self):
        text = self.read("kb/INDEX.md")
        lines = text.split("\n")
        self.assertEqual(lines[0], index.HEADER)
        self.assertEqual(lines[1], "# Knowledge base index")
        self.assertIn("| id | year | title | tags | status | TL;DR |", text)
        self.assertIn("| experiment | status | claims | verdicts |", text)
        rows = [l for l in lines if l.startswith("| ") and "papers" not in l]
        ids = [r.split(" | ")[0][2:] for r in rows if r.split(" | ")[0][2:].startswith(("example", "sample"))]
        self.assertEqual(ids, ["example2000jittered", "sample1999grid", "sample2001hashing"])
        self.assertNotIn("| example2000jittered | 2000 | Jittered Grids: Fast Sampling with a Minimum Distance | "
                         "sampling, blue-noise, example | read | Places one random point per cell of a grid "
                         "whose cell size is the minimum distance, and rejects\n", text)
        self.assertIn("| example2000jittered | 2000 | Jittered Grids: Fast Sampling with a Minimum Distance | "
                      "sampling, blue-noise, example | read | Places one random point", text)

    def test_papers_grouped_by_area(self):
        self.edit("kb/papers/sample1999grid.md", "area: graphics\narea2:\n", "area: memory\narea2: graphics\n")
        self.index()
        text = self.read("kb/INDEX.md")
        papers = text.split("## Papers\n", 1)[1].split("\n## Experiments", 1)[0]
        headings = [l[4:] for l in papers.split("\n") if l.startswith("### ")]
        self.assertEqual(headings, ["%s (`%s`)" % (name, slug) for slug, name in AREAS])
        groups = {}
        for block in papers.split("\n### ")[1:]:
            head, body = block.split("\n", 1)
            groups[head] = [l.split(" | ")[0][2:] for l in body.split("\n") if l.startswith("| ")
                            and not l.startswith("| id ")]
            if not groups[head]:
                self.assertEqual(body.strip(), "- none", head)
        # area2 doesn't list a note twice.
        self.assertEqual(groups["Graphics and neural rendering (`graphics`)"],
                         ["example2000jittered", "sample2001hashing"])
        self.assertEqual(groups["Memory and sequence models (`memory`)"], ["sample1999grid"])
        self.assertEqual(sum(len(v) for v in groups.values()), 3)
        self.assertIn("### Memory and sequence models (`memory`)\n\n| id | year | title | tags | status | TL;DR |\n"
                      "|---|---|---|---|---|---|\n| sample1999grid | 1999 |", text)
        self.assertNotIn(index.UNKNOWN_AREA, text)

    def test_unknown_area_still_indexed(self):
        self.edit("kb/papers/sample1999grid.md", "area: graphics\n", "area: rendering\n")
        self.index()
        text = self.read("kb/INDEX.md")
        self.assertIn("\n### %s\n\n| id | year | title | tags | status | TL;DR |\n|---|---|---|---|---|---|\n"
                      "| sample1999grid | 1999 |" % index.UNKNOWN_AREA, text)
        self.assertLess(text.index("`graphics`"), text.index(index.UNKNOWN_AREA))
        self.assertLess(text.index(index.UNKNOWN_AREA), text.index("## Experiments"))

    def test_pipe_escaped(self):
        self.edit(NOTE, "Places one random point", "Places one | random point")
        self.index()
        self.assertIn("Places one \\| random point", self.read("kb/INDEX.md"))

    def test_experiment_rows_and_blocks(self):
        self.write("experiments/%s/plan.md" % fixtures.EXP, fixtures.plan())
        later = "2026-02-01-grid-later"
        self.write("experiments/%s/plan.md" % later, fixtures.plan(later, status="proposed", approved="")
                   .replace("claims: [example2000jittered#C1]", "claims: [example2000jittered#C4, example2000jittered#C1, sample1999grid#C2]")
                   .replace("assumptions: [example2000jittered#A1]", "assumptions: [example2000jittered#A1, example2000jittered#A2, example2000jittered#A3, sample1999grid#A1]"))
        self.index()
        note = self.read(NOTE)
        self.assertIn("<!-- kb:begin experiments -->\n"
                      "- [2026-01-02-grid-timing](../../experiments/2026-01-02-grid-timing/plan.md) (done): tests C1\n"
                      "- [2026-02-01-grid-later](../../experiments/2026-02-01-grid-later/plan.md) (proposed): tests C1, C4\n"
                      "<!-- kb:end experiments -->", note)
        self.assertIn("tests C2\n", self.read("kb/papers/sample1999grid.md"))
        self.assertIn("<!-- kb:begin experiments -->\n- none\n", self.read("kb/papers/sample2001hashing.md"))
        self.write("experiments/%s/results.json" % fixtures.EXP, fixtures.results())
        self.index()
        self.assertIn("- [2026-01-02-grid-timing](../../experiments/2026-01-02-grid-timing/results.md): C1 inconclusive\n",
                      self.read(NOTE))
        idx = self.read("kb/INDEX.md")
        self.assertIn("| 2026-01-02-grid-timing | done | example2000jittered#C1 | example2000jittered#C1 inconclusive |", idx)
        self.assertIn("| 2026-02-01-grid-later | proposed | example2000jittered#C1, example2000jittered#C4, "
                      "sample1999grid#C2 |  |", idx)

    def test_examples_left_out(self):
        self.assertNotIn("_example", self.read("kb/INDEX.md"))
        # The example's own block is not rewritten either.
        self.assertEqual(self.read("kb/papers/_example.md"), self.read(NOTE))

    def test_check_flag(self):
        self.assertEqual(self.run_cli("index", "--check"), (0, ""))
        self.edit(NOTE, "status: read", "status: skimmed")
        code, out = self.run_cli("index", "--check")
        self.assertEqual(code, 1)
        self.assertIn("stale: kb/INDEX.md", out)
        self.assertError("generated content is stale")
        self.assertEqual(self.run_cli("index")[0], 0)
        self.assertEqual(self.run_cli("index", "--check"), (0, ""))

    def test_hand_edit_in_block_is_stale(self):
        self.edit(NOTE, "<!-- kb:begin experiments -->\n- none", "<!-- kb:begin experiments -->\n- my note")
        self.assertError("generated content is stale", path=NOTE)

    def test_idempotent(self):
        self.assertEqual(index.stale(Repo(self.root)), [])

    def test_check_command_exit(self):
        code, out = self.run_cli("check", "--base", "none")
        self.assertEqual(code, 0, out)
        self.assertTrue(out.endswith("0 error(s), 0 warning(s)\n"))
        self.edit(NOTE, "[A1] (Sec. 3, p. 3).", "[A1].")
        code, out = self.run_cli("check", "--base", "none")
        self.assertEqual(code, 1)
        self.assertIn("kb/papers/example2000jittered.md:49: C1 has no reference group", out)
