"""`kb.py check`: validates notes, topics, primers, experiments and the generated content.

Each rule cites the doc section it implements: docs/knowledge-base.md (KB) or
docs/experiments.md (EXP).
"""

import datetime
import os
import re

from . import index
from .model import (
    AREA_SLUGS, NONE, NOT_READ, NOTE_KEYS, NOTE_SECTIONS, PAPER_ID_RE, PLAN_KEYS, PLAN_OPTIONAL_KEY, PLAN_SECTIONS,
    PLAN_STATUSES, SKIMMABLE, STATUSES, TOPIC_ID_RE, TOPIC_KEYS, Issue, Note,
    join_items, related_line_issue, split_full_id, top_level_items,
)
from .repo import PAPERS_DIR, GitError, files_at, merge_base, rev_parse
from . import evalblock, glossary as glossary_mod, primers as primers_mod, results as results_mod

MAX_NOTE_LINES = 250
MAX_TLDR_LINES = 3
# An acronym-shaped token in at least this many notes, with no glossary entry for them and not
# under `## Not terms`, gets a warning (KB Glossary).
UNDEFINED_TERM_MIN_NOTES = 3
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ARXIV_RE = re.compile(r"^(?:[0-9]{4}\.[0-9]{4,5}|[a-z-]+(?:\.[A-Z]{2})?/[0-9]{7})$")
DOI_RE = re.compile(r"^10\.[0-9]{4,9}/\S+$")
TAG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
YEAR_RE = re.compile(r"^[0-9]{4}$")
URL_RE = re.compile(r"^https?://\S+$")
ASSUME_RE = re.compile(r"^- (S[0-9]+): \S")
APPROVED_RE = re.compile(r"^(\S+) ([0-9]{4}-[0-9]{2}-[0-9]{2})$")
NUMBER_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")


def valid_date(text):
    if not isinstance(text, str) or not re.match(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$", text):
        return False
    try:
        datetime.date.fromisoformat(text)
    except ValueError:
        return False
    return True



def lib_packages(root):
    """The package names under lib/ (directories with an __init__.py)."""
    lib = os.path.join(root, "lib")
    if not os.path.isdir(lib):
        return ()
    return tuple(sorted(n for n in os.listdir(lib) if os.path.isfile(os.path.join(lib, n, "__init__.py"))))


# A run.sh line that pins a lib/ package's tree, e.g. `LIB_TREE=<40 hex>  # git rev-parse HEAD:lib/x`.
LIB_TREE_PIN_RE = re.compile(r"^LIB_TREE=[0-9a-f]{40}\b", re.M)


def _text_or_empty(path):
    """A file's text, or "" when it's missing."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except FileNotFoundError:
        return ""


def imported_lib_packages(src, packages):
    """{package: the first file under src (relative) that imports it} for the lib/ packages.

    A heuristic: it sees `import x` and `from x import` at a line's start, so it misses
    `import os, x`, importlib and run.sh's `python -c`, and counts such a line in a docstring.
    write_results' check of sys.modules is the exact guard; this one catches the usual case."""
    if not packages or not os.path.isdir(src):
        return {}
    pat = re.compile(r"^\s*(?:from|import)\s+(%s)\b" % "|".join(re.escape(n) for n in packages), re.M)
    found = {}
    for d, dirs, files in os.walk(src):
        dirs.sort()
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            path = os.path.join(d, f)
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            for m in pat.finditer(text):
                found.setdefault(m.group(1), os.path.relpath(path, src).replace(os.sep, "/"))
    return found

class Checker:
    def __init__(self, repo, base="origin/main"):
        self.repo = repo
        self.base = base
        self.issues = []

    def error(self, path, line, message):
        self.issues.append(Issue(path, line, message))

    def warn(self, path, line, message):
        self.issues.append(Issue(path, line, message, "warning"))

    # --- resolution helpers -------------------------------------------------------------

    def resolve(self, paper_id, kind=None, num=None):
        """Returns None when [[paper_id#<kind><num>]] resolves, else the reason."""
        note = self.repo.note(paper_id)
        if note is None:
            return "no note %s" % paper_id
        if kind is None:
            return None
        table = note.claims if kind == "C" else note.assumptions
        if num not in table:
            return "%s has no %s%d" % (paper_id, kind, num)
        return None

    def lookup(self, full_id):
        """(note, Claim) for a full claim or assumption id, or (None, reason)."""
        parts = split_full_id(full_id) if isinstance(full_id, str) else None
        if parts is None:
            return None, "%r is not a full id <paper>#C<n> or #A<n>" % (full_id,)
        paper_id, kind, num = parts
        reason = self.resolve(paper_id, kind, num)
        if reason:
            return None, reason
        note = self.repo.note(paper_id)
        return note, (note.claims if kind == "C" else note.assumptions)[num]

    # --- run ----------------------------------------------------------------------------

    def run(self):
        self.latest = results_mod.latest_verdicts(self.repo)
        for note in self.repo.notes.values():
            self.check_note(note)
        for topic in self.repo.topics.values():
            self.check_topic(topic)
        for primer in self.repo.primers.values():
            primers_mod.check(self, primer)
        for name in self.repo.experiment_dirs_bad:
            self.error("experiments/" + name, 0,
                       "not an experiment id <YYYY-MM-DD>-<slug> (EXP Layout)")
        for exp in self.repo.experiments.values():
            self.check_experiment(exp)
        self.check_glossary()
        self.check_stability()
        self.check_generated()
        return self.issues

    # --- notes --------------------------------------------------------------------------

    def check_note(self, note):
        p = note.path
        if note.fm.end:
            note.check_keys(NOTE_KEYS)
        note.check_sections(NOTE_SECTIONS)
        self.issues.extend(note.issues)
        self._check_note_frontmatter(note)
        if len(note.lines) > MAX_NOTE_LINES:
            self.warn(p, 0, "note has %d lines; keep notes under about %d (KB Note format)"
                      % (len(note.lines), MAX_NOTE_LINES))
        self._check_note_sections(note)
        self._check_ids(note, note.assumptions, note.assumption_order, "A")
        self._check_ids(note, note.claims, note.claim_order, "C")
        self._check_claim_lists(note)
        self._check_links(note)
        self._check_verified(note)

    def _check_note_frontmatter(self, note):
        p, fm = note.path, note.fm
        if not fm.end:
            return

        def line(key):
            return fm.lines.get(key, 1)

        def s(key):
            v = fm.get(key)
            if v is None:
                return None
            if not isinstance(v, str):
                self.error(p, line(key), "%s must be a single value, not a list" % key)
                return None
            return v

        def lst(key):
            v = fm.get(key)
            if v is None:
                return None
            if not isinstance(v, list):
                self.error(p, line(key), "%s must be an inline list [a, b]" % key)
                return None
            return v

        pid = s("id")
        if pid is not None:
            if not PAPER_ID_RE.match(pid):
                self.error(p, line("id"), "id %r does not match ^[a-z]+[0-9]{4}[a-z0-9]+$ (KB Paper ids)" % pid)
            elif not note.is_example and pid != note.file_id:
                self.error(p, line("id"), "id %s does not equal the file name %s.md" % (pid, note.file_id))
        title = s("title")
        if title is not None:
            if title == "":
                self.error(p, line("title"), "title is empty")
            elif note.title is not None and note.title != title:
                self.error(p, note.title_line, "the # heading differs from the frontmatter title")
        authors = lst("authors")
        if authors is not None and not authors:
            self.error(p, line("authors"), "authors is empty")
        year = s("year")
        if year is not None and not YEAR_RE.match(year):
            self.error(p, line("year"), "year %r is not four digits" % year)
        venue = s("venue")
        if venue == "":
            self.error(p, line("venue"), "venue is empty")
        url = s("url")
        if url is not None and not URL_RE.match(url):
            self.error(p, line("url"), "url %r is not an http(s) URL" % url)
        arxiv = s("arxiv")
        if arxiv and not ARXIV_RE.match(arxiv):
            self.error(p, line("arxiv"), "arxiv %r is not an arXiv id without version" % arxiv)
        doi = s("doi")
        if doi and not DOI_RE.match(doi):
            self.error(p, line("doi"), "doi %r is not a DOI without https://doi.org/" % doi)
        sha = s("pdf_sha256")
        if sha and not SHA256_RE.match(sha):
            self.error(p, line("pdf_sha256"), "pdf_sha256 is not 64 lowercase hex digits")
        tags = lst("tags")
        for t in tags or []:
            if not TAG_RE.match(t):
                self.error(p, line("tags"), "tag %r is not lowercase kebab-case" % t)
        area = s("area")
        if area is not None:
            if area == "":
                self.error(p, line("area"), "area is empty: pick one of the research areas (KB Research areas)")
            elif area not in AREA_SLUGS:
                self.error(p, line("area"), "area %r is not one of the research areas (KB Research areas): %s"
                           % (area, ", ".join(AREA_SLUGS)))
        area2 = s("area2")
        if area2:
            if area2 not in AREA_SLUGS:
                self.error(p, line("area2"), "area2 %r is not one of the research areas (KB Research areas): %s"
                           % (area2, ", ".join(AREA_SLUGS)))
            elif area2 == area:
                self.error(p, line("area2"), "area2 equals area %s: leave it empty or pick another area" % area)
        status = s("status")
        if status is not None and status not in STATUSES:
            self.error(p, line("status"), "status %r is not one of %s" % (status, ", ".join(STATUSES)))
        read = s("read")
        if read is not None and not valid_date(read):
            self.error(p, line("read"), "read %r is not a YYYY-MM-DD date" % read)

    def _check_note_sections(self, note):
        p = note.path
        skimmed = note.status == "skimmed"
        for sec in note.sections:
            content = sec.content()
            if sec.name == "Experiments":
                self._check_experiments_section(note, sec)
                continue
            if not content:
                self.error(p, sec.line, "## %s is empty; write `- none` (KB Note format)" % sec.name)
                continue
            texts = [t.strip() for _, t in content]
            if NOT_READ in texts:
                if len(texts) != 1:
                    self.error(p, sec.line, "## %s mixes `- not read yet` with content" % sec.name)
                elif sec.name not in SKIMMABLE:
                    self.error(p, sec.line, "## %s is always filled in; `- not read yet` is not allowed"
                               % sec.name)
                elif not skimmed:
                    self.error(p, sec.line, "## %s says `- not read yet` but the status is %s, not skimmed"
                               % (sec.name, note.status))
                continue
            if NONE in texts and len(texts) != 1:
                self.error(p, content[texts.index(NONE)][0], "## %s mixes `- none` with content" % sec.name)
            if sec.name == "TL;DR":
                if texts == [NONE]:
                    self.error(p, sec.line, "## TL;DR is always filled in")
                elif len(content) > MAX_TLDR_LINES:
                    self.error(p, sec.line, "## TL;DR has %d lines; at most %d" % (len(content), MAX_TLDR_LINES))
            elif sec.name == "Claims" and texts == [NONE]:
                self.error(p, sec.line, "## Claims is always filled in; `- none` is not allowed")
            elif sec.name == "Implementation notes" and texts != [NONE]:
                for n, text, subs in top_level_items(content):
                    if "(source: " in text:
                        continue
                    # Without a source of its own, the parent passes only as a heading
                    # whose sub-items each give one.
                    missing = [m for m, sub in subs if "(source: " not in sub] if subs else [n]
                    for m in missing:
                        self.error(p, m, "implementation note has no `(source: ...)` (KB Implementation notes)")
            elif sec.name == "Related" and texts != [NONE]:
                for n, text in join_items(content):
                    problem = related_line_issue(text)
                    if problem:
                        self.error(p, n, problem)

    def _check_experiments_section(self, note, sec):
        p = note.path
        block = note.experiments_block
        if block is None:
            self.error(p, sec.line, "## Experiments has no kb:begin/kb:end experiments block")
            return
        begin, end = block
        for n, text in sec.body:
            if text.strip() and not (begin + 1 <= n <= end + 1):
                self.error(p, n, "## Experiments holds only the generated block")
                return
        if not sec.line < begin + 1:
            self.error(p, begin + 1, "the experiments block is outside ## Experiments")

    def _check_ids(self, note, table, order, kind):
        p = note.path
        for i, num in enumerate(order):
            if num != i + 1:
                self.error(p, table[num].line, "%s%d is out of order: ids are %s1, %s2, ... in order, "
                           "with none missing" % (kind, num, kind, kind))
                return

    def _check_claim_lists(self, note):
        p = note.path
        not_read = note.assumptions_not_read()
        for num in note.claim_order:
            c = note.claims[num]
            if not_read:
                if c.assumptions is not None:
                    self.error(p, c.line, "C%d has an assumption list but ## Assumptions says "
                               "`- not read yet`; drop the list" % num)
                continue
            if c.assumptions is None:
                if not c.withdrawn:
                    self.error(p, c.line, "C%d has no assumption list [..] before its reference "
                               "(`[]` when it rests on none)" % num)
                continue
            if c.assumptions != sorted(set(c.assumptions)):
                self.error(p, c.line, "C%d: assumption list must be unique ids in id order" % num)
            for a in c.assumptions:
                if a not in note.assumptions:
                    self.error(p, c.line, "C%d uses A%d, which isn't defined" % (num, a))
                elif note.assumptions[a].withdrawn and not c.withdrawn:
                    self.error(p, c.line, "C%d uses withdrawn A%d" % (num, a))

    def _check_links(self, doc):
        if getattr(doc, "is_example", False):
            return
        for n, target, pid, kind, num in doc.links:
            reason = self.resolve(pid, kind, num)
            if reason:
                self.error(doc.path, n, "link [[%s]] doesn't resolve: %s" % (target, reason))

    def _check_verified(self, note):
        if note.is_example or note.status not in ("read", "verified"):
            return
        qualifying = []
        for num in note.claim_order:
            c = note.claims[num]
            if c.withdrawn:
                continue
            latest = self.latest.get("%s#C%d" % (note.id, num))
            if latest and latest[2] == "supports":
                qualifying.append("C%d (%s)" % (num, latest[1]))
        line = note.fm.lines.get("status", 1)
        if qualifying and note.status != "verified":
            self.error(note.path, line, "status must be verified: latest verdict supports %s (KB Statuses)"
                       % ", ".join(qualifying))
        elif not qualifying and note.status == "verified":
            self.error(note.path, line, "status must be read: no claim has a supporting latest verdict "
                       "(KB Statuses)")

    # --- topics -------------------------------------------------------------------------

    def check_topic(self, topic):
        p, fm = topic.path, topic.fm
        topic.check_keys(TOPIC_KEYS)
        self.issues.extend(topic.issues)
        if fm.end:
            tid = fm.get("id")
            if not isinstance(tid, str) or not TOPIC_ID_RE.match(tid):
                self.error(p, fm.lines.get("id", 1), "topic id must be lowercase kebab-case")
            elif tid != topic.file_id:
                self.error(p, fm.lines.get("id", 1), "id %s does not equal the file name" % tid)
            if not fm.get("title"):
                self.error(p, fm.lines.get("title", 1), "title is empty")
            tags = fm.get("tags")
            if not isinstance(tags, list):
                self.error(p, fm.lines.get("tags", 1), "tags must be an inline list")
            else:
                for t in tags:
                    if not TAG_RE.match(t):
                        self.error(p, fm.lines.get("tags", 1), "tag %r is not lowercase kebab-case" % t)
            if not valid_date(fm.get("updated")):
                self.error(p, fm.lines.get("updated", 1), "updated is not a YYYY-MM-DD date")
        self._check_links(topic)
        from .compat import check_compatibility
        check_compatibility(self, topic)

    # --- experiments --------------------------------------------------------------------

    def _check_uses_lib(self, exp, live):
        """`uses_lib` names packages under lib/, and every lib/ package that src/ imports is
        declared, so results.json fingerprints its code (inputs.lib). A done plan is exempt from
        the second rule only when its run.sh pins the library's tree (`LIB_TREE=<40 hex>`, as the
        two JOWA experiments that import lib/gthbaselines do): inputs covers run.sh, so the pin
        fingerprints the code, and that record isn't rewritten."""
        plan = exp.plan
        p = plan.path
        fm = plan.fm
        line = fm.lines.get(PLAN_OPTIONAL_KEY, 1)
        packages = lib_packages(self.repo.root)
        declared = []
        if PLAN_OPTIONAL_KEY in fm.values:
            value = fm.get(PLAN_OPTIONAL_KEY)
            if not isinstance(value, list) or not value:
                self.error(p, line, "uses_lib must be a non-empty inline list of packages under lib/ (or left out)")
            else:
                declared = value
                if len(set(value)) != len(value):
                    self.error(p, line, "uses_lib lists a package twice")
                for name in value:
                    if name not in packages:
                        self.error(p, line, "uses_lib: lib/%s is not a package (lib/<name>/__init__.py)" % name)
        if not live and LIB_TREE_PIN_RE.search(_text_or_empty(os.path.join(self.repo.root, exp.dir, "run.sh"))):
            return
        used = imported_lib_packages(os.path.join(self.repo.root, exp.dir, "src"), packages)
        for name in sorted(set(used) - set(declared)):
            self.error(p, line, "src/%s imports %s from lib/ but uses_lib doesn't declare it, so results.json "
                   "wouldn't fingerprint its code (EXP plan.md)" % (used[name], name))

    def check_experiment(self, exp):
        plan = exp.plan
        if plan is None:
            self.error(exp.dir, 0, "missing plan.md (EXP plan.md)")
            return
        p = plan.path
        self.issues.extend(plan.issues)
        before = len(plan.issues)
        keys = PLAN_KEYS
        if plan.fm.end and PLAN_OPTIONAL_KEY in plan.fm.values:
            keys = PLAN_KEYS[:-1] + (PLAN_OPTIONAL_KEY,) + PLAN_KEYS[-1:]
        plan.check_keys(keys)
        plan.check_sections(PLAN_SECTIONS)
        self.issues.extend(plan.issues[before:])
        fm = plan.fm
        if not fm.end:
            return

        def line(key):
            return fm.lines.get(key, 1)

        if fm.get("id") != exp.id:
            self.error(p, line("id"), "id %r does not equal the directory name %s" % (fm.get("id"), exp.id))
        if not fm.get("title"):
            self.error(p, line("title"), "title is empty")
        status = fm.get("status")
        if status not in PLAN_STATUSES:
            self.error(p, line("status"), "status %r is not one of %s" % (status, ", ".join(PLAN_STATUSES)))
        live = status in ("proposed", "approved")
        for key, kind in (("claims", "C"), ("assumptions", "A")):
            value = fm.get(key)
            if value is None:
                continue
            if not isinstance(value, list):
                self.error(p, line(key), "%s must be an inline list" % key)
                continue
            if len(set(value)) != len(value):
                self.error(p, line(key), "%s lists an id twice" % key)
            for full in value:
                parts = split_full_id(full)
                if parts is None or parts[1] != kind:
                    self.error(p, line(key), "%s: %r is not a full %s id <paper>#%s<n>"
                               % (key, full, "claim" if kind == "C" else "assumption", kind))
                    continue
                note, item = self.lookup(full)
                if note is None:
                    self.error(p, line(key), "%s: %s doesn't exist (%s)" % (key, full, item))
                elif live and item.withdrawn:
                    self.error(p, line(key), "%s: %s is withdrawn" % (key, full))
        if live:
            listed = set(plan.list_value("assumptions"))
            for full in plan.list_value("claims"):
                note, c = self.lookup(full)
                if note is None or not isinstance(c.assumptions, list):
                    continue
                for a in c.assumptions:
                    aid = "%s#A%d" % (note.id, a)
                    if aid not in listed:
                        self.error(p, line("assumptions"), "assumptions misses %s, which %s uses" % (aid, full))
        if fm.get("gpu") not in ("yes", "no"):
            self.error(p, line("gpu"), "gpu must be yes or no")
        for key in ("budget_wall_min", "budget_downloads_mb"):
            v = fm.get(key)
            if not isinstance(v, str) or not NUMBER_RE.match(v):
                self.error(p, line(key), "%s must be a non-negative number" % key)
        if fm.get("ci_smoke") not in ("true", "false"):
            self.error(p, line("ci_smoke"), "ci_smoke must be true or false")
        self._check_uses_lib(exp, live)
        approved = fm.get("approved")
        if isinstance(approved, str) and approved:
            m = APPROVED_RE.match(approved)
            if not m or not valid_date(m.group(2)):
                self.error(p, line("approved"), "approved must be `<user> <YYYY-MM-DD>`")
            if status == "proposed":
                self.error(p, line("approved"), "a proposed plan has `approved:` empty")
        elif status in ("approved", "done"):
            self.error(p, line("approved"), "an %s plan must fill `approved:`" % status)
        # Success criteria.
        claims = plan.list_value("claims")
        crit_sec = plan.section("Success criteria")
        crit_line = crit_sec.line if crit_sec else 1
        for full in claims:
            if full not in plan.criteria:
                self.error(p, crit_line, "no criterion line for %s" % full)
        for full, (n, _) in plan.criteria.items():
            if full not in claims:
                self.error(p, n, "criterion for %s, which isn't in claims" % full)
        known = ()
        if isinstance(exp.results, dict) and isinstance(exp.results.get("metrics"), dict):
            known = tuple(exp.results["metrics"])
        # Tolerances say how closely a rerun must reproduce a metric; an exploratory run is
        # never reproduced, so its plan needn't give them.
        exploratory = isinstance(exp.results, dict) and exp.results.get("exploratory") is True
        for metric in ([] if exploratory else sorted(plan.criterion_metrics(known))):
            if metric not in plan.tolerances:
                self.error(p, crit_line, "no `- tolerance %s: ...` line for a metric a criterion names"
                           % metric)
        if exp.has_results:
            results_mod.check_results(self, exp)
            if isinstance(exp.results, dict) and "eval" in exp.results:
                evalblock.check_eval(self, exp, plan, known)

    # --- stability against main ---------------------------------------------------------

    def check_stability(self):
        if not self.base:
            return
        ref = rev_parse(self.repo.root, self.base + "^{commit}")
        if ref is None:
            self.error("", 0, "stability: base %s doesn't resolve; fetch it or pass --base (KB Claims)"
                       % self.base)
            return
        # Compare with the commit this branch forked from, so notes and ids that reached the
        # base after the fork don't count as deleted here (the base itself when it is an
        # ancestor, as in CI).
        ref = merge_base(self.repo.root, "HEAD", ref) or ref
        try:
            old_files = files_at(self.repo.root, ref, PAPERS_DIR)
        except GitError as e:
            self.error("", 0, "stability: %s" % e)
            return
        for path, text in sorted(old_files.items()):
            file_id = path.rsplit("/", 1)[1][:-3]
            if file_id.startswith("_"):
                continue
            current = self.repo.note(file_id)
            if current is None:
                self.error(path, 0, "note %s exists on %s but not here: ids never change once on main"
                           % (file_id, self.base))
                continue
            old = Note(path, text, file_id)
            for kind, old_table, new_table in (("C", old.claims, current.claims),
                                               ("A", old.assumptions, current.assumptions)):
                for num, item in sorted(old_table.items()):
                    now = new_table.get(num)
                    if now is None:
                        self.error(current.path, 0, "%s%d exists on %s but not here: ids are never "
                                   "renumbered or deleted; withdraw it instead" % (kind, num, self.base))
                    elif item.withdrawn and not now.withdrawn:
                        self.error(current.path, now.line, "%s%d is withdrawn on %s; it stays withdrawn "
                                   "(ids are never reused)" % (kind, num, self.base))

    # --- glossary -----------------------------------------------------------------------

    def check_glossary(self):
        g = glossary_mod.load(self.repo.root)
        if g is None:
            return
        self.issues.extend(g.issues)
        self.issues.extend(g.check({n.id for n in self.repo.papers()}))
        undefined = {}
        for note in self.repo.papers():
            for token in glossary_mod.acronym_tokens(note):
                if token in g.not_terms or g.covers(note, token):
                    continue
                undefined.setdefault(token, []).append(note.id)
        for token in sorted(undefined):
            ids = undefined[token]
            if len(ids) >= UNDEFINED_TERM_MIN_NOTES:
                self.warn(g.path, 0, "%s is in %d notes (%s) but not in the glossary; add an entry or "
                          "list it under ## Not terms (KB Glossary)" % (
                              token, len(ids), ", ".join(ids[:3]) + (", ..." if len(ids) > 3 else "")))

    # --- generated content --------------------------------------------------------------

    def check_generated(self):
        for path, _ in index.stale(self.repo):
            self.error(path, 0, "generated content is stale; run kb.py index")


def run(repo, base="origin/main"):
    """Returns the sorted list of issues."""
    issues = Checker(repo, base).run()
    seen = set()
    out = []
    for i in issues:
        key = (i.path, i.line, i.message, i.level)
        if key in seen:
            continue
        seen.add(key)
        out.append(i)
    out.sort(key=lambda i: (i.path, i.line, i.level != "error"))
    return out
