import io
import os
import shutil
import tempfile

from kb import browse, cli, glossary
from kb.repo import Repo
from kb.tests import fixtures
from kb.tests.helpers import RepoTest

GLOSSARY = """# Glossary

Prose here is ignored.

## Terms

- RT: run time: how long the method takes
- grid cell | grid cells | cell: a square of the grid
- point set: the sampled points
- ε-greedy: mostly the best action, sometimes a random one
- MD | min dist: minimum distance: the smallest gap
  allowed between two points
- RT [notes: sample1999grid]: rejection threshold
- MD [areas: graphics]: minimum distance, in graphics notes
- cell [notes: sample2001hashing]: -

## Not terms

- XYZ: a placeholder
"""


class GlossaryTest(RepoTest):
    def setUp(self):
        super().setUp()
        self.write(glossary.GLOSSARY_PATH, GLOSSARY)
        self.out_dir = tempfile.mkdtemp(prefix="kbgloss-")
        self.addCleanup(shutil.rmtree, self.out_dir)

    def page(self):
        path = os.path.join(self.out_dir, "kb.html")
        self.assertEqual(cli.main(["browse", "--out", path], root=self.root, out=io.StringIO()), 0)
        with open(path, encoding="utf-8") as f:
            return f.read()

    def spans(self, text, note=None):
        g = glossary.load(self.root)
        self.assertEqual(g.issues, [])
        return [(text[s:e], entry.meaning) for s, e, entry in g.matcher(note).spans(text)]

    # --- matching -------------------------------------------------------------------------

    def test_whole_words_case_and_plurals(self):
        got = self.spans("RT, RTs, rt, ART, RT2, Grid Cells and a grid cell; cells, point sets.")
        self.assertEqual([t for t, _ in got], ["RT", "RTs", "Grid Cells", "grid cell", "cells", "point sets"])

    def test_non_ascii_letters(self):
        # A name may start with a non-ASCII letter; such a letter doesn't join a word, so the
        # RT of "ΔRT" is marked (as the alternation-of-all-names matcher did).
        got = self.spans("ΔRT with ε-greedy, not xε-greedy")
        self.assertEqual([t for t, _ in got], ["RT", "ε-greedy"])

    def test_longest_first_and_wrapped_lines(self):
        got = self.spans("the grid\ncell and min dist")
        self.assertEqual(got, [("grid\ncell", "a square of the grid"),
                               ("min dist", "minimum distance: the smallest gap allowed between two points")])

    def test_exclusions(self):
        text = ("See https://x.org/RT, sample1999grid#C1, RT2026, C1 A2 S3, 2026-01-01-rt-cell, "
                "rtcell and RT_x")
        self.assertEqual(self.spans(text), [])

    def test_scopes(self):
        repo = Repo(self.root)
        grid, hashing, ex = (repo.note(i) for i in ("sample1999grid", "sample2001hashing", "example2000jittered"))
        self.assertEqual(self.spans("RT", grid), [("RT", "rejection threshold")])
        self.assertEqual(self.spans("RT", ex), [("RT", "run time: how long the method takes")])
        self.assertEqual(self.spans("MD", ex), [("MD", "minimum distance, in graphics notes")])
        self.assertEqual(self.spans("MD"), [("MD", "minimum distance: the smallest gap allowed between two points")])
        # An area-scoped entry replaces the global one whole, aliases included.
        self.assertEqual(self.spans("min dist", ex), [])
        # `-` turns a term off in that note.
        self.assertEqual(self.spans("cell", hashing), [])
        self.assertEqual(self.spans("cell", grid), [("cell", "a square of the grid")])

    # --- the page -------------------------------------------------------------------------

    def test_page_wraps_first_occurrence_per_block(self):
        self.edit("kb/papers/sample1999grid.md", "- C1: Run time", "- C1: RT and RT again, `RT`, [[sample2001hashing]] RT")
        page = self.page()
        self.assertHas('<abbr title="rejection threshold">RT</abbr> and RT again, <code>RT</code>, '
                       '<a href="#p-sample2001hashing">sample2001hashing</a> RT', page)
        self.assertHas('<div id="gloss" role="tooltip" hidden></div>', page)
        # The example's TL;DR has "cell" twice: only the first is wrapped.
        self.assertHas('per <abbr title="a square of the grid">cell</abbr> of a grid whose cell size', page)

    def test_titles_not_glossed_and_escaped(self):
        self.write(glossary.GLOSSARY_PATH, GLOSSARY.replace("rejection threshold", 'a "<b>" & co'))
        self.edit("kb/papers/sample1999grid.md", 'title: "Jittered Grids', 'title: "RT Jittered Grids')
        self.edit("kb/papers/sample1999grid.md", "- C1: Run time", "- C1: RT time")
        page = self.page()
        self.assertHas('<span class="title s">RT Jittered', page)
        self.assertHas('<abbr title="a &quot;&lt;b&gt;&quot; &amp; co">RT</abbr> time', page)

    def test_touch_and_keyboard(self):
        # iOS Safari only sends a tap on an <abbr> to the document's click listener when the
        # element looks clickable; terms aren't tab stops (the title reaches screen readers).
        page = self.page()
        self.assertHas("@media (hover:none){abbr[title]{cursor:pointer}}", page)
        self.assertLacks("tabindex", page)

    def test_deterministic_and_without_glossary(self):
        first = self.page()
        self.assertEqual(first, self.page())
        self.assertEqual(first, browse.render(Repo(self.root)))
        os.remove(self.path(glossary.GLOSSARY_PATH))
        self.assertLacks("<abbr", self.page())

    def assertHas(self, fragment, page):
        self.assertTrue(fragment in page, "not in the page: %r" % fragment)

    def assertLacks(self, fragment, page):
        self.assertFalse(fragment in page, "in the page: %r" % fragment)


class GlossaryCheckTest(RepoTest):
    def setUp(self):
        super().setUp()
        self.write(glossary.GLOSSARY_PATH, GLOSSARY)

    def glossary_edit(self, old, new):
        self.edit(glossary.GLOSSARY_PATH, old, new)

    def test_clean(self):
        self.assertClean()

    def test_comments_and_fences_skipped(self):
        self.glossary_edit("- point set: the sampled points",
                           "<!-- a comment\nover - two: lines -->\n- point set: the sampled points\n"
                           "```\n- not: an entry\n```")
        self.assertClean()
        g = glossary.load(self.root)
        self.assertNotIn("two", {n for e in g.entries for n in e.names})
        self.assertNotIn("not", {n for e in g.entries for n in e.names})

    def test_fence_inside_comment_is_comment_text(self):
        self.glossary_edit("- point set: the sampled points",
                           "<!-- a comment\n```\nstill comment -->\n- point set: the sampled points")
        self.assertClean()
        g = glossary.load(self.root)
        self.assertIn("point set", {n for e in g.entries for n in e.names})

    def test_bad_lines(self):
        self.glossary_edit("- point set: the sampled points", "- point set the sampled points\nloose text")
        self.assertError("glossary.md:9: expected `- <term>")
        self.assertError("glossary.md:10: expected `- <term>")

    def test_bad_names_and_scopes(self):
        for line, fragment in (
                ("- -RT: x", "must start and end with a letter or digit"),
                ("- C12: x", "looks like a claim"),
                ("- QQ [areas: nowhere]: x", "unknown area 'nowhere'"),
                ("- QQ [notes: nobody2020x]: x", "no note nobody2020x"),
                ("- QQ [notes: a, ]: x", "empty item in [notes: ...]"),
                ("- QQ: -", "needs a [notes: ...] or [areas: ...] scope"),
                ("- rt: x", "name 'rt' is also on line 7"),
                ("- Grid | : x", "expected"),
                ("- grids | point set: x", "name 'point set' is also on line 9"),
                ("- RT [notes: sample1999grid]: again", "name 'RT' is also on line 13 in [notes: sample1999grid]")):
            self.write(glossary.GLOSSARY_PATH, GLOSSARY.replace("## Not terms", line + "\n\n## Not terms"))
            self.assertError(fragment)

    def test_missing_terms_and_not_terms(self):
        self.write(glossary.GLOSSARY_PATH, "# Glossary\n")
        self.assertError("missing section ## Terms")
        self.write(glossary.GLOSSARY_PATH, GLOSSARY + "- XYZ\n- RT\n- two words\n")
        self.assertError("XYZ is listed twice")
        self.assertError("RT is under ## Not terms and also a glossary name")
        self.assertError("expected `- <TOKEN>`")

    def test_undefined_terms_warn(self):
        for paper_id in ("example2000jittered", "sample1999grid", "sample2001hashing"):
            self.edit("kb/papers/%s.md" % paper_id, "## Problem\n", "## Problem\n\nQQZ and XYZ, `KKZ`, TL;DR, VII.\n")
        self.assertClean()
        warnings = self.messages(level="warning")
        self.assertIn("kb/glossary.md: warning: QQZ is in 3 notes (example2000jittered, sample1999grid, "
                      "sample2001hashing) but not in the glossary; add an entry or list it under ## Not terms "
                      "(KB Glossary)", warnings)
        self.assertFalse([w for w in warnings if any(t in w for t in ("XYZ", "KKZ", " TL ", "VII", " DR "))], warnings)
        # Fewer notes, or an entry that applies (even one that turns it off), and it's quiet.
        self.glossary_edit("## Not terms", "- QQZ [notes: example2000jittered]: -\n\n## Not terms")
        self.assertFalse([w for w in self.messages(level="warning") if "QQZ" in w])

    def test_no_glossary_is_fine(self):
        os.remove(self.path(glossary.GLOSSARY_PATH))
        self.assertClean()


class StdlibOnlyTest(RepoTest):
    def test_tools_import_only_the_standard_library(self):
        import ast
        import importlib.util
        import sysconfig
        stdlib = os.path.realpath(sysconfig.get_paths()["stdlib"])
        kb_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for name in sorted(os.listdir(kb_dir)):
            if not name.endswith(".py"):
                continue
            with open(os.path.join(kb_dir, name), encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    mods = [node.module]
                else:
                    continue
                for mod in mods:
                    top = mod.split(".")[0]
                    if top == "kb":
                        continue
                    spec = importlib.util.find_spec(top)
                    self.assertIsNotNone(spec, "%s imports unknown %s" % (name, top))
                    origin = spec.origin or ""
                    self.assertTrue(origin in ("built-in", "frozen") or
                                    os.path.realpath(origin).startswith(stdlib),
                                    "%s imports %s from outside the standard library (%s)" % (name, top, origin))
