import io
import os
import re
import tempfile
import shutil
from contextlib import redirect_stderr

from kb import browse, cli
from kb.repo import Repo
from kb.tests import fixtures
from kb.tests.helpers import RepoTest

IDS = ("example2000jittered", "sample1999grid", "sample2001hashing")


class BrowseTest(RepoTest):
    def setUp(self):
        super().setUp()
        self.out_dir = tempfile.mkdtemp(prefix="kbbrowse-")
        self.addCleanup(shutil.rmtree, self.out_dir)

    def browse(self):
        path = os.path.join(self.out_dir, "kb.html")
        out = io.StringIO()
        self.assertEqual(cli.main(["browse", "--out", path], root=self.root, out=out), 0)
        self.assertEqual(out.getvalue(), path + "\n")
        with open(path, encoding="utf-8") as f:
            return f.read()

    def assertHas(self, fragment, page):
        self.assertTrue(fragment in page, "not in the page: %r" % fragment)

    def assertLacks(self, fragment, page):
        self.assertFalse(fragment in page, "in the page: %r" % fragment)

    def test_runs_and_holds_every_note(self):
        self.edit("kb/papers/sample2001hashing.md", "- C2: Every pair", "- C2: As [[sample1999grid#C2]], `[[x]]`, every pair")
        page = self.browse()
        self.assertTrue(page.startswith("<!doctype html>"))
        for paper_id in IDS:
            self.assertHas('id="p-%s"' % paper_id, page)
        self.assertLacks("p-_example", page)
        self.assertHas('id="c-example2000jittered-C4"', page)
        self.assertHas('id="a-sample1999grid-A2"', page)
        # Related and inline links point within the page.
        self.assertHas('extends <a href="#p-sample1999grid">sample1999grid</a>: replaces', page)
        self.assertHas('<a href="#c-sample1999grid-C2">sample1999grid#C2</a>, <code>[[x]]</code>, every', page)
        self.assertHas('[<a href="#a-example2000jittered-A2">A2</a>, <a href="#a-example2000jittered-A3">A3</a>]', page)
        self.assertHas('<section class="group" data-group="graphics"><h2>Graphics and neural rendering '
                      '<span class="count" data-total="3">3</span>', page)
        self.assertHas('<span class="why">withdrawn: the paper reports', page)
        # Every in-page link resolves to an id in the page.
        ids = set(re.findall(r' id="([^"]+)"', page))
        targets = set(re.findall(r'href="#([^"]+)"', page))
        self.assertEqual(targets - ids, set())

    def test_deterministic(self):
        self.write("experiments/%s/plan.md" % fixtures.EXP, fixtures.plan())
        self.write("experiments/%s/results.json" % fixtures.EXP, fixtures.results())
        first = self.browse()
        self.assertEqual(first, self.browse())
        self.assertEqual(first, browse.render(Repo(self.root)))

    def test_experiments_and_verdicts(self):
        self.write("experiments/%s/plan.md" % fixtures.EXP, fixtures.plan())
        page = self.browse()
        self.assertHas('<div class="exp" id="e-%s">' % fixtures.EXP, page)
        self.assertHas('<a class="chip v-planned" href="#e-%s">%s: planned</a>' % (fixtures.EXP, fixtures.EXP), page)
        self.write("experiments/%s/results.json" % fixtures.EXP, fixtures.results(verdict="supports"))
        page = self.browse()
        self.assertHas('<a class="chip v-supports" href="#e-%s">%s: supports</a>' % (fixtures.EXP, fixtures.EXP), page)
        self.assertHas('<li><a href="#c-example2000jittered-C1">example2000jittered#C1</a> '
                      '<span class="chip v-supports">supports</span></li>', page)
        self.assertHas("run 2026-01-03 · exploratory", page)

    def test_escapes_note_text(self):
        note = "kb/papers/sample1999grid.md"
        self.edit(note, "## TL;DR\n\n", "## TL;DR\n\n<script>alert(1)</script> & \"q\" `<b>` ")
        self.edit(note, "- C1: Run time", "- C1: <img src=x onerror=alert(2)> Run time")
        self.edit(note, 'title: "Jittered Grids', 'title: "<i>Grids</i> Jittered Grids')
        page = self.browse()
        self.assertLacks("<script>alert", page)
        self.assertLacks("<img", page)
        self.assertLacks("<i>Grids", page)
        self.assertLacks("<b>", page)
        self.assertHas("&lt;script&gt;alert(1)&lt;/script&gt; &amp; &quot;q&quot; <code>&lt;b&gt;</code>", page)
        self.assertHas("&lt;img src=x onerror=alert(2)&gt; Run time", page)
        self.assertHas("&lt;i&gt;Grids&lt;/i&gt;", page)
        self.assertEqual(page.count("<script>"), 1)  # the page's own

    def test_no_external_urls_but_the_notes(self):
        self.edit("kb/papers/sample2001hashing.md", "url: https://example.org/papers/jittered-grids",
                  "url: https://example.org/hashing")
        self.edit("kb/papers/sample1999grid.md", "## Problem\n", "## Problem\n\nSee https://evil.example/x.\n")
        self.edit("kb/papers/sample1999grid.md", "- C1: Run time", "- C1: See http://evil.example/y. Run time")
        page = self.browse()
        urls = set(re.findall(r"(?:https?:)?//[^\s\"'<>)]+", page))
        self.assertHas("https://example.org/hashing", urls)
        allowed = {"https://example.org/papers/jittered-grids", "https://example.org/hashing"}
        # Claim text is shown as text, never as a link.
        self.assertEqual(urls - allowed, {"http://evil.example/y."})
        self.assertHas("See http://evil.example/y. Run time", page)
        self.assertLacks('href="http://evil', page)
        hrefs = set(re.findall(r'(?:href|src|action)="([^"#][^"]*)"', page))
        self.assertEqual(hrefs, allowed)
        for marker in ("<link", "<iframe", "<img", "@import", "url(", " src="):
            self.assertLacks(marker, page)

    def test_primer_under_its_area(self):
        self.write("kb/primers/graphics.md", """---
id: graphics
title: "Graphics: a primer"
updated: 2026-01-05
---

# Graphics: a primer

<!-- A note to the author,
over two lines. -->

## Key ideas

Grids make sampling
fast ([[example2000jittered#C1]]) with `cells`.

- First point, wrapped
  onto a second line.
- Second <point>.
""")
        self.assertEqual(cli.main(["stamp", "graphics"], root=self.root, out=io.StringIO()), 0)
        page = self.browse()
        group = page.split('data-group="graphics"', 1)[1].split("</section>", 1)[0]
        primer = group.split('<details class="primer" id="primer-graphics">', 1)[1].split("</details>", 1)[0]
        self.assertLess(group.index("primer-graphics"), group.index('class="paper"'))
        self.assertIn('<span class="title">Graphics: a primer</span>', primer)
        self.assertIn("<h3>Key ideas</h3><p>Grids make sampling fast (<a href=\"#c-example2000jittered-C1\">"
                      "example2000jittered#C1</a>) with <code>cells</code>.</p>", primer)
        self.assertIn("<ul><li>First point, wrapped onto a second line.</li><li>Second &lt;point&gt;.</li></ul>",
                      primer)
        for absent in ("note to the author", "written-against", "# Graphics"):
            self.assertNotIn(absent, primer)
        # Areas without a primer render no block.
        self.assertEqual(page.count('<details class="primer"'), 1)

    def test_out_is_required(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
            cli.main(["browse"], root=self.root, out=io.StringIO())
        self.assertEqual(e.exception.code, 2)

    def test_unwritable_out(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code = cli.main(["browse", "--out", os.path.join(self.out_dir, "no", "kb.html")], root=self.root,
                            out=io.StringIO())
        self.assertEqual(code, 1)
        self.assertIn("kb.py browse:", err.getvalue())
