import contextlib
import io
import os

from kb import cli, primers
from kb.repo import Repo
from kb.tests import fixtures
from kb.tests.helpers import RepoTest

NOTE = "kb/papers/example2000jittered.md"
PRIMER = "kb/primers/graphics.md"

BODY = """---
id: graphics
title: "Graphics: a primer"
updated: 2026-01-05
---

# Graphics: a primer

## Key ideas

Grids make sampling fast ([[example2000jittered#C1]]).
"""


class PrimerTest(RepoTest):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err):
            code = cli.main(list(argv), root=self.root, out=out)
        return code, out.getvalue() + err.getvalue()

    def stamped(self):
        self.write(PRIMER, BODY)
        self.assertEqual(self.run_cli("stamp", "graphics"), (0, PRIMER + "\n"))
        self.index()

    def warnings(self):
        return self.messages(level="warning")

    def test_stamp_records_area_notes(self):
        self.stamped()
        text = self.read(PRIMER)
        self.assertTrue(text.startswith(BODY + "\n<!-- kb:written-against\n"), text)
        block = text.split("<!-- kb:written-against\n", 1)[1].split("\n-->\n")[0].split("\n")
        self.assertEqual([l.split(" ")[0] for l in block],
                         ["example2000jittered", "sample1999grid", "sample2001hashing"])
        keys = [kv.split("=")[0] for kv in block[0].split(" ")[1:]]
        self.assertEqual(keys, ["status", "tldr", "related", "limitations", "experiments",
                                "C1", "C2", "C3", "C4", "A1", "A2", "A3"])
        self.assertIn(" status=read ", block[0])
        self.assertTrue([kv for kv in block[0].split(" ") if kv.startswith("C3=x")], "C3 is withdrawn")
        self.assertTrue(text.endswith("\n-->\n"))
        self.assertClean()
        self.assertEqual(self.warnings(), [])
        # Stamping again replaces the block rather than adding one; the result is the same.
        self.assertEqual(self.run_cli("stamp", "graphics")[0], 0)
        self.assertEqual(self.read(PRIMER), text)

    def test_primer_linked_from_area_page_and_index(self):
        self.stamped()
        self.assertIn("Primer: [primers/graphics.md](../primers/graphics.md), the area in plain language; "
                      "read it first.\n", self.read("kb/areas/graphics.md"))
        self.assertIn("Area page: [areas/graphics.md](areas/graphics.md) · primer: "
                      "[primers/graphics.md](primers/graphics.md)\n", self.read("kb/INDEX.md"))
        self.assertIn("Primer: none yet.\n", self.read("kb/areas/memory.md"))

    def test_no_primer_no_warning(self):
        self.edit(NOTE, "- C1: Run time is linear", "- C1: Run time is close to linear")
        self.assertEqual([w for w in self.warnings() if "primer" in w or "stale:" in w], [])

    def test_claim_change_warns(self):
        self.stamped()
        self.edit(NOTE, "- C1: Run time is linear", "- C1: Run time is close to linear")
        self.edit(NOTE, "- C2: Every pair", "- C2 [withdrawn: wrong]: Every pair")
        self.edit(NOTE, "status: read", "status: skimmed")
        self.index()
        self.assertClean()
        warnings = self.warnings()
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn(PRIMER + ":", warnings[0])
        self.assertIn("stale: example2000jittered: status read -> skimmed; C1 changed; C2 withdrawn; "
                      "update the primer if it needs it, then run kb.py stamp graphics (KB Primers)", warnings[0])
        self.run_cli("stamp", "graphics")
        self.assertEqual(self.warnings(), [])

    def test_new_claim_and_sections_warn(self):
        self.stamped()
        self.edit(NOTE, "## Implementation notes", "- C5: A new claim [] (p. 5).\n\n## Implementation notes")
        self.edit(NOTE, "## Related\n", "## Related\n\n- Something else.\n")
        warnings = self.warnings()
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn("stale: example2000jittered: Related changed; new C5;", warnings[0])

    def test_tldr_and_experiments_warn(self):
        self.stamped()
        text = self.read(NOTE)
        tldr = text.split("## TL;DR\n\n", 1)[1].split("\n")[0]
        self.edit(NOTE, tldr, "A different summary.")
        self.assertIn("TL;DR changed", self.warnings()[0])

    def test_membership_changes_warn(self):
        self.stamped()
        self.edit("kb/papers/sample1999grid.md", "area: graphics\n", "area: memory\n")
        self.write("kb/papers/sample2002more.md",
                   self.read("kb/papers/sample2001hashing.md").replace("sample2001hashing", "sample2002more")
                   .replace("year: 2001", "year: 2002"))
        self.index()
        warnings = self.warnings()
        self.assertTrue([w for w in warnings if "stale: written before sample2002more joined the area" in w],
                        warnings)
        self.assertTrue([w for w in warnings if "stale: sample1999grid is no longer in the area" in w], warnings)

    def test_area2_members(self):
        self.stamped()
        hashing = "kb/papers/sample2001hashing.md"
        # Moving a note to area2 keeps it in the area; its changes still warn.
        self.edit(hashing, "area: graphics\narea2:\n", "area: memory\narea2: graphics\n")
        self.index()
        self.assertEqual(self.warnings(), [])
        self.edit(hashing, "- A2: The domain", "- A2: The whole domain")
        self.edit(hashing, "- The point count is lower", "- The point count is much lower")
        warnings = self.warnings()
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn("stale: sample2001hashing: Limitations changed; A2 changed;", warnings[0])
        # Leaving area2 (and so the area) warns; joining through area2 warns too.
        self.edit(hashing, "area2: graphics\n", "area2:\n")
        self.edit("kb/papers/sample1999grid.md", "area: graphics\narea2:\n", "area: memory\narea2:\n")
        self.run_cli("stamp", "graphics")
        self.edit("kb/papers/sample1999grid.md", "area2:\n", "area2: graphics\n")
        self.index()
        warnings = self.warnings()
        self.assertTrue([w for w in warnings if "written before sample1999grid joined the area or was linked" in w],
                        warnings)
        self.edit("kb/papers/sample1999grid.md", "area2: graphics\n", "area2:\n")
        self.run_cli("stamp", "graphics")
        self.edit(hashing, "area2:\n", "area2: graphics\n")
        self.run_cli("stamp", "graphics")
        self.edit(hashing, "area2: graphics\n", "area2:\n")
        self.index()
        self.assertTrue([w for w in self.warnings() if "sample2001hashing is no longer in the area or linked" in w])

    def test_linked_notes_and_experiments_covered(self):
        # sample2001hashing leaves the area but the primer links it; it names the experiment.
        self.edit("kb/papers/sample2001hashing.md", "area: graphics\n", "area: memory\n")
        self.write("experiments/%s/plan.md" % fixtures.EXP, fixtures.plan())
        self.index()
        self.write(PRIMER, BODY + "\nHashing is related ([[sample2001hashing#C2]]); see `%s`.\n" % fixtures.EXP)
        self.run_cli("stamp", "graphics")
        self.index()
        block = self.read(PRIMER).split("<!-- kb:written-against\n", 1)[1].split("\n-->")[0].split("\n")
        self.assertEqual([l.split(" ")[0] for l in block],
                         ["example2000jittered", "sample1999grid", "sample2001hashing", fixtures.EXP])
        self.assertTrue(block[-1].startswith(fixtures.EXP + " status=done plan="), block[-1])
        self.assertTrue(block[-1].endswith(" results=-"), block[-1])
        self.assertEqual(self.warnings(), [])
        self.edit("kb/papers/sample2001hashing.md", "- C2: Every pair", "- C2: Each pair")
        self.write("experiments/%s/results.json" % fixtures.EXP, fixtures.results())
        self.index()
        warnings = self.warnings()
        self.assertTrue([w for w in warnings if "stale: sample2001hashing: C2 changed;" in w], warnings)
        self.assertTrue([w for w in warnings if "stale: %s: results.json changed;" % fixtures.EXP in w], warnings)
        # stamp says what it clears.
        code, out = self.run_cli("stamp", "graphics")
        self.assertEqual(code, 0)
        self.assertIn("cleared: sample2001hashing: C2 changed\n", out)
        self.assertIn("cleared: %s: results.json changed\n" % fixtures.EXP, out)
        self.assertTrue(out.endswith(PRIMER + "\n"))
        self.assertEqual(self.warnings(), [])

    def test_markup_and_trailing_text_warn(self):
        self.write(PRIMER, BODY + "\n| a | b |\n\nSome **bold** and a [link](x.md), `**fine**`.\n")
        self.run_cli("stamp", "graphics")
        self.write(PRIMER, self.read(PRIMER) + "\nAfter the block.\n")
        warnings = self.warnings()
        self.assertEqual(len([w for w in warnings if "markup kb.py browse doesn't render" in w]), 2, warnings)
        self.assertTrue([w for w in warnings if "text after the written-against block is ignored" in w], warnings)

    def test_bare_experiment_id_warns(self):
        self.write("experiments/%s/plan.md" % fixtures.EXP, fixtures.plan())
        self.write(PRIMER, BODY + "\nSee `%s` and also %s.\n" % (fixtures.EXP, fixtures.EXP))
        self.run_cli("stamp", "graphics")
        warnings = [w for w in self.warnings() if "named outside `code`" in w]
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn(fixtures.EXP, warnings[0])

    def test_format_errors(self):
        self.write(PRIMER, BODY)
        self.assertError("no written-against block; run kb.py stamp graphics", path=PRIMER)
        self.write(PRIMER, BODY + "\n<!-- kb:written-against\nnot a line!\n-->\n")
        self.assertError("written-against line must read", path=PRIMER)
        self.write(PRIMER, BODY + "\n<!-- kb:written-against\nexample2000jittered status=read\n")
        self.assertError("has no closing `-->` line", path=PRIMER)
        self.write("kb/primers/rendering.md", BODY.replace("id: graphics", "id: rendering"))
        self.assertError("a primer's file name is an area slug", path="kb/primers/rendering.md")
        os.remove(self.path("kb/primers/rendering.md"))
        self.write(PRIMER, BODY.replace("id: graphics", "id: memory").replace("2026-01-05", "soon")
                   .replace("[[example2000jittered#C1]]", "[[example2000jittered#C9]]"))
        msgs = self.messages()
        for fragment in ("does not equal the file name", "updated is not a YYYY-MM-DD date", "C9"):
            self.assertTrue([m for m in msgs if fragment in m and m.startswith(PRIMER)], (fragment, msgs))

    def test_length_warning(self):
        self.write(PRIMER, BODY + "\nline\n" * primers.MAX_PRIMER_LINES)
        self.run_cli("stamp", "graphics")
        self.assertTrue([w for w in self.warnings() if "lines of prose; keep it within" in w])

    def test_new_primer_and_stamp_errors(self):
        code, out = self.run_cli("new", "primer", "memory")
        self.assertEqual((code, out), (0, "kb/primers/memory.md\n"))
        text = self.read("kb/primers/memory.md")
        self.assertIn("id: memory\n", text)
        self.assertIn("# Memory and sequence models: a primer\n", text)
        self.assertIn("<!-- kb:written-against\n-->\n", text)  # no notes in memory yet
        self.index()
        self.assertClean()
        self.assertEqual(self.run_cli("new", "primer", "rendering")[0], 1)
        code, out = self.run_cli("stamp", "exploration")
        self.assertEqual(code, 1)
        self.assertIn("no primer kb/primers/exploration.md", out)

    def test_search_and_show_include_primers(self):
        self.stamped()
        code, out = self.run_cli("search", "grids", "fast")
        self.assertIn("graphics §Key ideas L11: Grids make sampling fast", out)
        code, out = self.run_cli("show", "example2000jittered")
        self.assertIn(PRIMER, out)
