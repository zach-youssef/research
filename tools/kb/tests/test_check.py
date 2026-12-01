import os
import re
import unittest

from kb.tests import fixtures
from kb.tests.helpers import RepoTest, derived_note

NOTE = "kb/papers/example2000jittered.md"


class GoodRepoTest(RepoTest):
    def test_example_is_clean(self):
        self.assertClean()
        self.assertEqual(self.messages(level="warning"), [])

    def test_example_alone_is_checked_without_links(self):
        os.remove(self.path(NOTE))
        os.remove(self.path("kb/papers/sample1999grid.md"))
        os.remove(self.path("kb/papers/sample2001hashing.md"))
        self.index()
        self.assertClean()

    def test_wrapped_claims(self):
        self.edit(NOTE, "for a fixed dimension [A1]", "for a fixed\n  dimension [A1]")
        self.assertClean()


class FrontmatterRejectionTest(RepoTest):
    def test_missing_key(self):
        self.edit(NOTE, "venue: Fictional Workshop on Sampling 2000\n", "")
        self.assertError("frontmatter is missing venue")

    def test_key_order(self):
        self.edit(NOTE, "year: 2000\nvenue: Fictional Workshop on Sampling 2000\n",
                  "venue: Fictional Workshop on Sampling 2000\nyear: 2000\n")
        self.assertError("out of order")

    def test_unknown_key(self):
        self.edit(NOTE, "read: 2026-10-25\n", "read: 2026-10-25\nextra: x\n")
        self.assertError("unknown frontmatter key(s) extra")

    def test_id_differs_from_file(self):
        self.edit(NOTE, "id: example2000jittered", "id: example2000other")
        self.assertError("does not equal the file name")

    def test_bad_values(self):
        for old, new, fragment in (
                ("status: read", "status: done", "status 'done'"),
                ("year: 2000", "year: 20001", "not four digits"),
                ("read: 2026-10-25", "read: 2026-13-01", "not a YYYY-MM-DD"),
                ("tags: [sampling, blue-noise, example]", "tags: [Sampling]", "kebab-case"),
                ("url: https://example.org/papers/jittered-grids", "url: example.org", "not an http"),
                ("pdf_sha256: 0000", "pdf_sha256: 00G0", "pdf_sha256"),
                ("doi: 10.0000/example.2000.1", "doi: https://doi.org/10.0000/x", "doi"),
                ("arxiv:", "arxiv: 2308.04079v2", "arXiv id")):
            with self.subTest(old=old):
                self.setUp()
                self.edit(NOTE, old, new)
                self.assertError(fragment)

    def test_area(self):
        for old, new, fragment in (
                ("area: graphics\n", "area:\n", "area is empty"),
                ("area: graphics\n", "area: rendering\n", "area 'rendering' is not one of the research areas"),
                ("area: graphics\n", "area: [graphics, memory]\n", "area must be a single value"),
                ("area2:\n", "area2: rendering\n", "area2 'rendering' is not one of the research areas"),
                ("area2:\n", "area2: graphics\n", "area2 equals area graphics")):
            with self.subTest(new=new):
                self.setUp()
                self.edit(NOTE, old, new)
                self.assertError(fragment, path=NOTE)

    def test_missing_area(self):
        self.edit(NOTE, "area: graphics\n", "")
        self.assertError("frontmatter is missing area", path=NOTE)

    def test_area2_other_area_is_clean(self):
        self.edit(NOTE, "area2:\n", "area2: memory\n")
        self.index()  # the memory area page now lists the note
        self.assertClean()

    def test_areas_match_docs(self):
        """AREAS and AREA_SCOPES in model.py are the docs' Research areas table, in order."""
        from kb.model import AREA_SCOPES, AREAS
        from kb.tests.helpers import REAL_ROOT
        with open(os.path.join(REAL_ROOT, "docs", "knowledge-base.md"), encoding="utf-8") as f:
            text = f.read()
        section = text.split("### Research areas\n", 1)[1].split("\n### ", 1)[0]
        rows = re.findall(r"^\| `([a-z0-9-]+)` \| ([^|]+?) \| ([^|]+?) \|$", section, re.M)
        self.assertEqual([r[:2] for r in rows], list(AREAS))
        self.assertEqual({r[0]: r[2] for r in rows}, AREA_SCOPES)

    def test_title_heading(self):
        self.edit(NOTE, "# Jittered Grids: Fast Sampling", "# Jittered Grids: Faster Sampling")
        self.assertError("heading differs from the frontmatter title")

    def test_not_closed(self):
        text = self.read(NOTE).replace("---\n\n# Jittered", "\n# Jittered", 1)
        self.write(NOTE, text)
        self.assertError("not closed")


class SectionRejectionTest(RepoTest):
    def test_missing_section(self):
        text = self.read(NOTE)
        start = text.index("## Implementation notes")
        end = text.index("## Limitations")
        self.write(NOTE, text[:start] + text[end:])
        self.assertError("missing section(s) ## Implementation notes")

    def test_unexpected_section(self):
        self.edit(NOTE, "## Related", "## Extra\n\n- x\n\n## Related")
        self.assertError("unexpected section ## Extra")

    def test_empty_section_needs_none(self):
        text = self.read(NOTE)
        start = text.index("## Implementation notes\n") + len("## Implementation notes\n")
        end = text.index("## Limitations")
        self.write(NOTE, text[:start] + "\n" + text[end:])
        self.assertError("is empty; write `- none`")

    def test_none_mixed_with_content(self):
        self.edit(NOTE, "- The point count is lower", "- none\n- The point count is lower")
        self.assertError("mixes `- none` with content")

    def test_tldr_length(self):
        self.edit(NOTE, "distance that always holds,", "distance\nthat always holds,")
        self.assertError("TL;DR has 4 lines")

    def test_year_may_differ_from_id(self):
        # A paper published after its arXiv version keeps its id (KB Paper ids).
        self.edit(NOTE, "year: 2000", "year: 2001")
        self.index()
        self.assertClean()

    def test_trailing_whitespace(self):
        self.edit(NOTE, "[A1] (Sec. 3, p. 3).\n", "[A1] (Sec. 3, p. 3). \n")
        self.assertEqual(self.messages(level="error"),
                         ["kb/papers/example2000jittered.md:49: C1 ends with trailing whitespace"])

    def test_claims_never_none(self):
        text = self.read(NOTE)
        start = text.index("## Claims\n") + len("## Claims\n")
        end = text.index("## Implementation notes")
        self.write(NOTE, text[:start] + "\n- none\n\n" + text[end:])
        self.assertError("## Claims is always filled in")

    def test_implementation_note_needs_source(self):
        self.edit(NOTE, " (source: Sec. 4, p. 4).", " (Sec. 4, p. 4).")
        self.assertError("implementation note has no `(source: ...)`")

    def test_implementation_note_source_covers_sub_items(self):
        self.edit(NOTE, "r = 0.01 for Table 1 (source: Sec. 4, p. 4).",
                  "per table (source: Sec. 4, p. 4):\n  - r = 0.01 for Table 1;\n  - r = 0.02 for Table 2.")
        self.assertClean()

    def test_implementation_note_sub_items_each_need_source(self):
        self.edit(NOTE, "r = 0.01 for Table 1 (source: Sec. 4, p. 4).",
                  "per table:\n  - r = 0.01 for Table 1 (source: Sec. 4, p. 4);\n  - r = 0.02 for Table 2.")
        self.assertError("implementation note has no `(source: ...)`")

    def test_implementation_note_heading_with_sourced_sub_items(self):
        self.edit(NOTE, "r = 0.01 for Table 1 (source: Sec. 4, p. 4).",
                  "per table:\n  - r = 0.01 for Table 1 (source: Sec. 4, p. 4);\n"
                  "  - r = 0.02 for Table 2 (source: Sec. 4, p. 4).")
        self.assertClean()

    def test_not_read_yet_needs_skimmed(self):
        text = self.read(NOTE)
        start = text.index("## Problem\n") + len("## Problem\n")
        end = text.index("## Method")
        self.write(NOTE, text[:start] + "\n- not read yet\n\n" + text[end:])
        self.assertError("says `- not read yet` but the status is read")

    def test_not_read_yet_in_skimmed_note(self):
        text = self.read(NOTE).replace("status: read", "status: skimmed")
        start = text.index("## Problem\n") + len("## Problem\n")
        end = text.index("## Method")
        self.write(NOTE, text[:start] + "\n- not read yet\n\n" + text[end:])
        self.index()
        self.assertClean()

    def test_not_read_yet_not_for_tldr(self):
        text = self.read(NOTE).replace("status: read", "status: skimmed")
        start = text.index("## TL;DR\n") + len("## TL;DR\n")
        end = text.index("## Problem")
        self.write(NOTE, text[:start] + "\n- not read yet\n\n" + text[end:])
        self.assertError("always filled in; `- not read yet` is not allowed")

    def test_skimmed_assumptions_mean_no_lists(self):
        text = self.read(NOTE).replace("status: read", "status: skimmed")
        start = text.index("## Assumptions\n") + len("## Assumptions\n")
        end = text.index("## Claims")
        self.write(NOTE, text[:start] + "\n- not read yet\n\n" + text[end:])
        self.assertError("C1 has an assumption list but ## Assumptions says `- not read yet`")

    def test_experiments_block_required(self):
        self.edit(NOTE, "<!-- kb:begin experiments -->\n- none\n<!-- kb:end experiments -->", "- none")
        self.assertError("no kb:begin/kb:end experiments block")

    def test_long_note_warns(self):
        self.edit(NOTE, "- Open question: does", "- x\n" * 260 + "- Open question: does")
        self.assertIn("note has", "\n".join(self.messages(level="warning")))


class ClaimRejectionTest(RepoTest):
    def check_line(self, old, new, fragment):
        self.edit(NOTE, old, new)
        self.assertError(fragment)

    def test_no_reference(self):
        self.check_line("[A1] (Sec. 3, p. 3).", "[A1].", "C1 has no reference group")

    def test_semicolon(self):
        self.check_line("[A1] (Sec. 3, p. 3).", "[A1] (Sec. 3; p. 3).", "uses ';'")

    def test_bad_part(self):
        self.check_line("[A1] (Sec. 3, p. 3).", "[A1] (Theorem 2, p. 3).", "reference part 'Theorem 2'")

    def test_no_page_or_section(self):
        self.check_line("[A2, A3] (Table 1, p. 4).", "[A2, A3] (Table 1).", "no page or section")

    def test_no_list(self):
        self.check_line("[A1] (Sec. 3, p. 3).", "(Sec. 3, p. 3).", "C1 has no assumption list")

    def test_withdrawn_needs_no_list(self):
        # C3 is withdrawn in the example and carries no list.
        self.assertClean()

    def test_undefined_assumption(self):
        self.check_line("[A1] (Sec. 3, p. 3).", "[A1, A9] (Sec. 3, p. 3).", "uses A9, which isn't defined")

    def test_list_order(self):
        self.check_line("[A2, A3] (Table 1, p. 4)", "[A3, A2] (Table 1, p. 4)", "unique ids in id order")

    def test_bad_list(self):
        self.check_line("[A1] (Sec. 3, p. 3).", "[1] (Sec. 3, p. 3).", "must be `[]` or `[A1, A3]`")

    def test_withdrawn_assumption_used(self):
        self.edit(NOTE, "- A2: The domain", "- A2 [withdrawn: wrong domain]: The domain")
        self.assertError("C4 uses withdrawn A2")

    def test_ids_in_order(self):
        self.check_line("- C2: Every pair", "- C5: Every pair", "C5 is out of order")

    def test_duplicate_id(self):
        self.check_line("- C2: Every pair", "- C1: Every pair", "duplicate id C1")

    def test_not_a_claim_line(self):
        self.check_line("- C2: Every pair", "- Claim 2: Every pair", "not a claim line")

    def test_assumption_source(self):
        self.check_line("(reader's inference, Alg. 1, p. 2)", "(reader's inference; Alg. 1, p. 2)", "uses ';'")


class LinkRejectionTest(RepoTest):
    def test_unresolved_note(self):
        os.remove(self.path("kb/papers/sample2001hashing.md"))
        self.assertError("link [[sample2001hashing]] doesn't resolve")

    def test_unresolved_claim(self):
        self.edit(NOTE, "[[sample1999grid#C2]]", "[[sample1999grid#C9]]")
        self.assertError("sample1999grid has no C9")

    def test_malformed(self):
        self.edit(NOTE, "[[sample1999grid#C2]]", "[[Sample1999grid#claim2]]")
        self.assertError("malformed link")

    def test_link_in_inline_code_is_ignored(self):
        self.edit(NOTE, "- The point count", "- Write `[[nope2000x]]` for a link.\n- The point count")
        self.assertClean()

    def test_related_relation(self):
        self.edit(NOTE, "- extends [[sample1999grid]]", "- improves [[sample1999grid]]")
        self.assertError("relation 'improves'")

    def test_related_form(self):
        self.edit(NOTE, "- extends [[sample1999grid]]:", "- extends [[sample1999grid]] -")
        self.assertError("related line must read")

    def test_related_claim_link(self):
        self.edit(NOTE, "- extends [[sample1999grid]]", "- extends [[sample1999grid#C1]]")
        self.assertError("links a note, not a claim")

    def test_related_plain_text_sibling(self):
        self.edit(NOTE, "- extends [[sample1999grid]]", "- Kurin et al. 2021, kurin2021cage, not on main yet.\n"
                  "- extends [[sample1999grid]]")
        self.assertClean()

    def test_related_wrapped_line(self):
        self.edit(NOTE, "- extends [[sample1999grid]]: replaces", "- extends [[sample1999grid]]: it\n  replaces")
        self.assertClean()
        self.edit(NOTE, "- extends [[sample1999grid]]: it\n  replaces", "- extends [[sample1999grid]]: it\nreplaces")
        self.assertError("related line must be a `- ` list item")


class ExperimentTest(RepoTest):
    def add_experiment(self, plan=None, results=None, exp_id=fixtures.EXP):
        self.write("experiments/%s/plan.md" % exp_id, plan or fixtures.plan(exp_id))
        if results is not False:
            self.write("experiments/%s/results.json" % exp_id, results or fixtures.results(exp_id))
        self.index()

    def test_good_experiment(self):
        self.add_experiment()
        self.assertClean()

    def test_bad_directory_name(self):
        os.makedirs(self.path("experiments/grid-timing"))
        self.assertError("not an experiment id")

    def test_plan_rules(self):
        cases = (
            ("status: done", "status: finished", "status 'finished'"),
            ("gpu: no", "gpu: maybe", "gpu must be yes or no"),
            ("ci_smoke: false", "ci_smoke: no", "ci_smoke must be true or false"),
            ("approved: zach-youssef 2026-01-02", "approved:", "must fill `approved:`"),
            ("claims: [example2000jittered#C1]", "claims: [example2000jittered#C9]", "doesn't exist"),
            ("- tolerance time_slope: 5%", "- tolerance time_slope: five", "not a number"),
            ("otherwise inconclusive.", "else inconclusive.", "must read `supports if"),
        )
        for old, new, fragment in cases:
            with self.subTest(old=old):
                self.setUp()
                self.add_experiment(plan=fixtures.plan().replace(old, new, 1))
                self.assertError(fragment)

    def test_tolerance_per_criterion_metric(self):
        no_tolerance = fixtures.plan().replace("- tolerance time_slope: 5%\n", "", 1)
        self.add_experiment(plan=no_tolerance, results=False)
        self.assertError("no `- tolerance time_slope")
        self.add_experiment(plan=no_tolerance, results=fixtures.results(exploratory=False))
        self.assertError("no `- tolerance time_slope")
        # An exploratory run is never reproduced, so it needs no tolerances.
        self.add_experiment(plan=no_tolerance, results=fixtures.results(exploratory=True))
        self.assertEqual([m for m in self.messages() if "tolerance" in m], [])

    def test_gpu_null_on_a_gpu_plan(self):
        self.add_experiment(plan=fixtures.plan().replace("gpu: no", "gpu: yes", 1))
        # A done plan's results are historical: a warning.
        self.assertClean()
        self.assertTrue(any("env.gpu is null" in m for m in self.messages(level="warning")))
        self.add_experiment(plan=fixtures.plan(status="approved").replace("gpu: no", "gpu: yes", 1))
        self.assertError("env.gpu is null but the plan says gpu: yes")

    def test_live_plan_lists_the_claims_assumptions(self):
        self.add_experiment(plan=fixtures.plan(status="approved").replace(
            "assumptions: [example2000jittered#A1]", "assumptions: []"), results=False)
        self.assertError("assumptions misses example2000jittered#A1")

    def test_proposed_plan_has_no_approval(self):
        self.add_experiment(plan=fixtures.plan(status="proposed"), results=False)
        self.assertError("a proposed plan has `approved:` empty")

    def test_withdrawn_claim_in_live_plan(self):
        self.add_experiment(plan=fixtures.plan(status="approved").replace(
            "example2000jittered#C1", "example2000jittered#C3").replace(
            "assumptions: [example2000jittered#A1]", "assumptions: []"), results=False)
        self.assertError("example2000jittered#C3 is withdrawn")

    def test_results_rules(self):
        cases = (
            ('"schema": 1', '"schema": 2', "schema must be 1"),
            ('"tests": [\n    "example2000jittered#C1"\n  ]', '"tests": []', "is not the plan's claims"),
            ('"verdict": "inconclusive"', '"verdict": "supports"', "exploratory run: verdict"),
            ('"verdict": "inconclusive"', '"verdict": "maybe"', "is not one of"),
            ('"repo": "research"', '"repo": "harness"', "research first"),
            ('"gpu": null', '"gpu": "M1"', "env.gpu is set"),
            ('"date": "2026-01-03"', '"date": "Jan 3"', "not a YYYY-MM-DD"),
        )
        for old, new, fragment in cases:
            with self.subTest(old=old):
                self.setUp()
                text = fixtures.results()
                self.assertIn(old, text)
                self.add_experiment(results=text.replace(old, new, 1))
                self.assertError(fragment)

    def test_invalid_json(self):
        self.add_experiment(results="{not json")
        self.assertError("not valid JSON")

    def test_verified_rule_and_inputs(self):
        # A non-exploratory supporting verdict makes the note verified, with inputs that
        # match HEAD.
        self.add_experiment(results=False)
        self.write("experiments/%s/run.sh" % fixtures.EXP, "#!/bin/sh\n")
        self.write("experiments/%s/requirements.txt" % fixtures.EXP, "\n")
        self.commit_all()
        ids = {k: self.git("rev-parse", "HEAD:experiments/%s/%s" % (fixtures.EXP, k))
               for k in ("run.sh", "requirements.txt")}
        ids["src"] = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
        self.write("experiments/%s/results.json" % fixtures.EXP,
                   fixtures.results(verdict="supports", exploratory=False, inputs=ids))
        self.index()
        self.assertError("status must be verified")
        self.edit(NOTE, "status: read", "status: verified")
        self.index()
        self.assertClean()
        # The run's code changed after it.
        self.write("experiments/%s/run.sh" % fixtures.EXP, "#!/bin/sh\necho changed\n")
        self.commit_all()
        self.assertError("inputs.run.sh is")

    def _lib_experiment(self, uses_lib=True):
        """A committed run of the fixture experiment that imports lib/gthrun; returns its inputs
        at HEAD (with inputs.lib when the plan declares it)."""
        plan = fixtures.plan()
        if uses_lib:
            plan = plan.replace("approved:", "uses_lib: [gthrun]\napproved:", 1)
        self.add_experiment(plan=plan, results=False)
        self.write("lib/gthrun/__init__.py", "")
        self.write("lib/gthrun/loader.py", "X = 1\n")
        self.write("experiments/%s/src/main.py" % fixtures.EXP, "from gthrun import loader\n")
        self.write("experiments/%s/run.sh" % fixtures.EXP, "#!/bin/sh\n")
        self.write("experiments/%s/requirements.txt" % fixtures.EXP, "\n")
        self.commit_all()
        ids = {k: self.git("rev-parse", "HEAD:experiments/%s/%s" % (fixtures.EXP, k))
               for k in ("src", "run.sh", "requirements.txt")}
        if uses_lib:
            ids["lib"] = {"gthrun": self.git("rev-parse", "HEAD:lib/gthrun")}
        return ids

    def test_lib_inputs(self):
        # inputs.lib holds the tree of each package the plan's uses_lib declares and is
        # compared with HEAD like src: a commit to lib/gthrun after the run makes it stale.
        ids = self._lib_experiment()
        self.write("experiments/%s/results.json" % fixtures.EXP, fixtures.results(exploratory=False, inputs=ids))
        self.index()
        self.assertClean()
        self.write("lib/gthrun/loader.py", "X = 2\n")
        self.commit_all()
        # The plan is done: a library later experiments changed is a warning naming it, since
        # the record isn't rewritten (review 2, M1).
        self.assertClean()
        warnings = self.messages(level="warning")
        self.assertTrue([m for m in warnings if "inputs.lib.gthrun is" in m
                         and "lib/gthrun changed after this done run" in m], warnings)
        # While the plan is live, it's an error: rerun before recording.
        self.edit("experiments/%s/plan.md" % fixtures.EXP, "status: done", "status: approved")
        self.index()
        self.assertError("inputs.lib.gthrun is")
        self.assertError("lib/gthrun changed after the run, so rerun it")
        # On any plan the recorded tree must be in the repo, so a rerun can git archive it.
        self.edit("experiments/%s/plan.md" % fixtures.EXP, "status: approved", "status: done")
        self.index()
        lost = dict(ids, lib={"gthrun": "e" * 40})
        self.write("experiments/%s/results.json" % fixtures.EXP, fixtures.results(exploratory=False, inputs=lost))
        self.assertError("inputs.lib.gthrun is %s, which isn't a tree in this repo" % ("e" * 40))
        blob = dict(ids, lib={"gthrun": ids["run.sh"]})
        self.write("experiments/%s/results.json" % fixtures.EXP, fixtures.results(exploratory=False, inputs=blob))
        self.assertError("which isn't a tree in this repo")
        # The plan declares a library, so results.json must fingerprint it, and only it.
        del ids["lib"]
        self.write("experiments/%s/results.json" % fixtures.EXP, fixtures.results(exploratory=False, inputs=ids))
        self.assertError("inputs.lib is missing")
        ids["lib"] = {"gthrun": "e" * 40, "gthbaselines": "f" * 40}
        self.write("experiments/%s/results.json" % fixtures.EXP, fixtures.results(exploratory=True, inputs=ids))
        self.assertError("inputs.lib must map exactly")

    def test_lib_declaration(self):
        # A live plan whose src imports a lib/ package must declare it in uses_lib.
        self._lib_experiment(uses_lib=False)
        # A done plan is exempt only when run.sh pins the library's tree (review 2, L1).
        self.assertError("src/main.py imports gthrun from lib/ but uses_lib doesn't declare it")
        self.write("experiments/%s/run.sh" % fixtures.EXP, "#!/bin/sh\nLIB_TREE=abc  # too short\n")
        self.assertError("src/main.py imports gthrun from lib/ but uses_lib doesn't declare it")
        self.write("experiments/%s/run.sh" % fixtures.EXP,
                   "#!/bin/sh\nLIB_TREE=%s  # git rev-parse HEAD:lib/gthrun\n" % ("a" * 40))
        self.assertClean()  # a done, pinned run is a historical record
        self.edit("experiments/%s/plan.md" % fixtures.EXP, "status: done", "status: approved")
        self.index()
        self.assertError("src/main.py imports gthrun from lib/ but uses_lib doesn't declare it")
        self.edit("experiments/%s/plan.md" % fixtures.EXP, "approved:", "uses_lib: [gthrun]\napproved:")
        self.assertClean()
        self.edit("experiments/%s/plan.md" % fixtures.EXP, "uses_lib: [gthrun]", "uses_lib: [gthrun, nolib]")
        self.assertError("uses_lib: lib/nolib is not a package")
        self.edit("experiments/%s/plan.md" % fixtures.EXP, "uses_lib: [gthrun, nolib]\napproved:", "approved:")
        self.edit("experiments/%s/plan.md" % fixtures.EXP, "gpu: no", "gpu: no\nuses_lib: [gthrun]")
        self.assertError("frontmatter keys are out of order")

    def test_lib_not_used(self):
        # An experiment that doesn't import from lib/ needs no uses_lib and has no inputs.lib.
        self.write("lib/gthrun/__init__.py", "")
        self.add_experiment(plan=fixtures.plan(status="approved"), results=False)
        self.write("experiments/%s/src/main.py" % fixtures.EXP, "import gthrunner  # not lib/gthrun\nprint(1)\n")
        self.assertClean()
        inputs = {"src": "b" * 40, "run.sh": "c" * 40, "requirements.txt": "d" * 40, "lib": {"gthrun": "e" * 40}}
        self.write("experiments/%s/results.json" % fixtures.EXP, fixtures.results(inputs=inputs))
        self.index()
        self.assertError("inputs.lib is set but the plan has no uses_lib")

    def test_later_verdict_removes_verified(self):
        self.edit(NOTE, "status: read", "status: verified")
        self.add_experiment()
        self.assertError("status must be read")


class TopicTest(RepoTest):
    def setUp(self):
        super().setUp()
        self.write("kb/topics/sampling.md", fixtures.TOPIC)

    def test_good_topic(self):
        self.assertClean()

    def test_rules(self):
        cases = (
            ("| [[example2000jittered#C1]] | [[example2000jittered#A1]] |",
             "| [[example2000jittered#C1]] | none |", "assumptions are example2000jittered#A1"),
            (", S1\n", "\n", "missing S1"),
            ("| unverified |", "| open |", "status 'open'"),
            ("| assume: S1 |", "| assume: S2 |", "names an entry of the block's Assume list"),
            ("| assume: S1 |", "| maybe later |", "starts with experiment:, paper: or assume:"),
            ("[[example2000jittered#A1]] / [[sample1999grid#A2]]",
             "[[sample1999grid#A3]] / [[sample1999grid#A2]]", "different sources"),
            ("[[example2000jittered#A1]] / [[sample1999grid#A2]]",
             "[[example2000jittered#A2]] / [[sample1999grid#A2]]", "not in the union"),
            ("updated: 2026-01-04", "updated: soon", "updated is not"),
            ("Links [[example2000jittered]].", "Links [[nothing2000here]].", "doesn't resolve"),
        )
        for old, new, fragment in cases:
            with self.subTest(old=old):
                self.setUp()
                self.edit("kb/topics/sampling.md", old, new)
                self.assertError(fragment)

    def test_gaps_none(self):
        text = fixtures.TOPIC
        self.write("kb/topics/sampling.md", text[:text.index("| Pair |")] + "Gaps: none\n")
        self.assertClean()

    def test_needs_assume(self):
        self.edit("kb/topics/sampling.md", "Assume:\n- S1: The grid fits in memory.\n", "")
        self.edit("kb/topics/sampling.md", ", S1\n", "\n")
        self.edit("kb/topics/sampling.md", "| assume: S1 |", "| paper: a bound |")
        self.assertError("needs an `Assume:` list")

    def test_empty_gaps_table(self):
        self.edit("kb/topics/sampling.md",
                  "| [[example2000jittered#A1]] / [[sample1999grid#A2]] | unverified | dimension vs unit square | assume: S1 |\n",
                  "")
        self.assertError("the gaps table has no rows; write `Gaps: none` instead")

    def _skim_grid(self):
        """sample1999grid becomes skimmed, so its C4 is a not-read claim in the topic."""
        text = self.read("kb/papers/sample1999grid.md").replace("status: read", "status: skimmed")
        start = text.index("## Assumptions\n") + len("## Assumptions\n")
        text = text[:start] + "\n- not read yet\n\n" + text[text.index("## Claims"):]
        for lst in (" [A1]", " []", " [A2, A3]"):
            text = text.replace(lst + " (", " (")
        self.write("kb/papers/sample1999grid.md", text)
        self.index()
        topic = fixtures.TOPIC.replace(
            "| [[sample1999grid#A2]], [[sample1999grid#A3]] |", "| not read yet |").replace(
            ", [[sample1999grid#A2]], [[sample1999grid#A3]]", "").replace(
            "[[example2000jittered#A1]] / [[sample1999grid#A2]] | unverified | dimension vs unit square | assume: S1",
            "[[sample1999grid#C4]] / all | unverified | its conditions aren't recorded | paper: read [[sample1999grid]]")
        self.write("kb/topics/sampling.md", topic)

    def test_not_read_claim_row(self):
        self._skim_grid()
        self.assertClean()

    def test_not_read_claim_rules(self):
        cases = (
            ("| [[sample1999grid#C4]] / all | unverified |", "| [[sample1999grid#C4]] / all | conflicts |",
             "a `<claim> / all` row's status is unverified"),
            ("| [[sample1999grid#C4]] / all | unverified | its conditions aren't recorded | paper: read [[sample1999grid]] |\n",
             "| S1 / [[example2000jittered#A1]] | unverified | memory | paper: a bound |\n",
             "needs a `[[sample1999grid#C4]] / all` row"),
        )
        for old, new, fragment in cases:
            with self.subTest(new=new):
                self.setUp()
                self._skim_grid()
                self.edit("kb/topics/sampling.md", old, new)
                self.assertError(fragment)

    def test_not_read_claim_with_gaps_none(self):
        self._skim_grid()
        text = self.read("kb/topics/sampling.md")
        self.write("kb/topics/sampling.md", text[:text.index("| Pair |")] + "Gaps: none\n")
        self.assertError("`Gaps: none`, but sample1999grid#C4 is not read yet")


class StabilityTest(RepoTest):
    def setUp(self):
        super().setUp()
        self.base = self.commit_all()

    def test_unchanged(self):
        self.assertClean(base=self.base)

    def test_bad_base(self):
        self.assertError("doesn't resolve", base="no-such-ref")

    def test_deleted_claim(self):
        self.edit(NOTE, "- C4: Accepts 0.6", "- C9: Accepts 0.6")
        self.assertError("C4 exists on", base=self.base)

    def test_unwithdrawn(self):
        self.edit(NOTE, "- C3 [withdrawn: the paper reports 0.6 of dart throwing's count, not 0.9; see C4]:",
                  "- C3:")
        self.assertError("C3 is withdrawn on", base=self.base)

    def test_deleted_assumption(self):
        self.edit(NOTE, "- A3: Candidates in different cells are drawn independently (reader's inference, Alg. 1, p. 2).\n", "")
        self.assertError("A3 exists on", base=self.base)

    def test_deleted_note(self):
        os.remove(self.path("kb/papers/sample2001hashing.md"))
        self.assertError("note sample2001hashing exists on", base=self.base)

    def test_base_ahead_of_the_branch(self):
        # Notes added on the base after this branch forked aren't deletions here.
        self.git("checkout", "-q", "-b", "side")
        self.write("kb/papers/sample2002later.md", derived_note("sample2002later", 2002))
        self.index()
        ahead = self.commit_all()
        self.git("checkout", "-q", "-")
        self.assertClean(base=ahead)

    def test_new_claims_are_fine(self):
        self.edit(NOTE, "- C4: Accepts 0.6", "- C5: New [] (Sec. 3, p. 3).\n- C4: Accepts 0.6")
        msgs = self.messages(base=self.base)
        self.assertTrue(all("exists on" not in m for m in msgs), msgs)


if __name__ == "__main__":
    unittest.main()
