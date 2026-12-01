"""Parsing of paper notes, topics and experiment plans into plain objects.

Parsing records format errors it can see within one file; cross-file rules (links resolve,
ids stable against main, the `verified` rule) are in check.py.
"""

import re

from . import frontmatter, refs

NOTE_KEYS = (
    "id", "title", "authors", "year", "venue", "url", "arxiv", "doi", "pdf_sha256", "tags",
    "area", "area2", "status", "read",
)
# The research areas a note's `area` and `area2` name, as (slug, name), in the order of the
# table in docs/knowledge-base.md ("Research areas"). A test keeps the two, and AREA_SCOPES,
# equal to the table.
AREAS = (
    ("object-centric", "Object-centric representation"),
    ("segmentation", "Segmentation and tracking"),
    ("representation-learning", "Visual representation learning"),
    ("world-models", "World models"),
    ("model-based-rl", "Model-based RL and planning"),
    ("memory", "Memory and sequence models"),
    ("offline-in-context-rl", "Offline and in-context RL"),
    ("hierarchical-rl", "Hierarchical RL and skills"),
    ("exploration", "Exploration and curricula"),
    ("generalization", "Generalization and robustness"),
    ("cross-domain-transfer", "Cross-domain and cross-embodiment transfer"),
    ("imitation-from-video", "Imitation from video and latent actions"),
    ("game-agents", "Generalist game agents"),
    ("rl-algorithms", "RL algorithms and benchmarks"),
    ("llm-agents", "LLM agents"),
    ("audio-representation", "Audio representation and generation"),
    ("audio-visual-agents", "Audio-visual agents"),
    ("graphics", "Graphics and neural rendering"),
)
AREA_SLUGS = tuple(slug for slug, _ in AREAS)
# Each area's scope, the table's third column (the area index pages show it).
AREA_SCOPES = {
    "object-centric": "Slots, unsupervised object discovery and tracking, object and entity states for RL.",
    "segmentation": "Image, video and motion segmentation, and promptable segmenters.",
    "representation-learning": "Self-supervised and pretrained image and video encoders and tokenizers, in general and for RL and control.",
    "world-models": "Learned generative or predictive models of environments, from video with or without actions.",
    "model-based-rl": "Agents that learn or plan with a learned model: MuZero, Dreamer, TD-MPC and their kin.",
    "memory": "Memory in agents and models, long context and its compression, sequence model architecture.",
    "offline-in-context-rl": "RL from fixed datasets, return-conditioned sequence models, in-context and meta RL.",
    "hierarchical-rl": "Options, manager-worker agents, subgoals, latent plans and skill abstractions.",
    "exploration": "Exploration strategies, intrinsic motivation and task curricula.",
    "generalization": "Zero-shot generalisation to new levels or variants, overfitting, robustness.",
    "cross-domain-transfer": "Transfer across state and action spaces, morphologies and domains, cross-domain imitation, domain adaptation.",
    "imitation-from-video": "Learning to act from action-free video: inverse dynamics, latent action models, video rewards.",
    "game-agents": "One agent across many games or tasks, trained at scale from play data.",
    "rl-algorithms": "Core model-free algorithms and theory, benchmarks, evaluation protocols and statistics.",
    "llm-agents": "Language-model agents that act through prompts, memory and code, without weight updates.",
    "audio-representation": "Audio and speech self-supervision, codecs and tokenizers, audio language models and generation.",
    "audio-visual-agents": "Agents and environments that use sound alongside vision: audio-visual navigation, game sound.",
    "graphics": "Rendering, sampling, avatars and Gaussian splatting.",
}
NOTE_SECTIONS = (
    "TL;DR", "Problem", "Method", "Assumptions", "Claims", "Implementation notes",
    "Limitations / open questions", "Related", "Experiments",
)
# Sections a skimmed note may leave as `- not read yet`.
SKIMMABLE = ("Problem", "Method", "Assumptions", "Implementation notes", "Limitations / open questions")
STATUSES = ("skimmed", "read", "verified")
RELATIONS = ("extends", "uses", "contradicts", "related")

TOPIC_KEYS = ("id", "title", "tags", "updated")
PRIMER_KEYS = ("id", "title", "updated")

PLAN_KEYS = (
    "id", "title", "claims", "assumptions", "status", "gpu", "budget_wall_min",
    "budget_downloads_mb", "ci_smoke", "approved",
)
# An optional plan key, placed before `approved` when present: the packages under lib/ the
# experiment imports (docs/experiments.md, "plan.md").
PLAN_OPTIONAL_KEY = "uses_lib"
PLAN_SECTIONS = ("Hypothesis", "Success criteria", "Method", "Budget")
PLAN_STATUSES = ("proposed", "approved", "done", "abandoned")

NONE = "- none"
NOT_READ = "- not read yet"

BEGIN_EXPERIMENTS = "<!-- kb:begin experiments -->"
END_EXPERIMENTS = "<!-- kb:end experiments -->"

PAPER_ID_RE = re.compile(r"^[a-z]+[0-9]{4}[a-z0-9]+$")
TOPIC_ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
EXPERIMENT_ID_RE = re.compile(r"^([0-9]{4}-[0-9]{2}-[0-9]{2})-([a-z0-9]+(?:-[a-z0-9]+)*)$")
FULL_ID_RE = re.compile(r"^([a-z0-9_]+)#([CA])([0-9]+)$")
LINK_RE = re.compile(r"\[\[([^\[\]]*)\]\]")
LINK_TARGET_RE = re.compile(r"^([a-z0-9_]+)(?:#([CA])([0-9]+))?$")

_CLAIM_HEAD_RE = re.compile(r"^- C([0-9]+)(?: \[withdrawn: ([^\]]*)\])?: (.*)$")
_ASSUMPTION_HEAD_RE = re.compile(r"^- A([0-9]+)(?: \[withdrawn: ([^\]]*)\])?: (.*)$")
_REF_TAIL_RE = re.compile(r" \(([^()]*)\)\.?$")
_LIST_TAIL_RE = re.compile(r" \[([^\[\]]*)\]$")
_LIST_BODY_RE = re.compile(r"^A[0-9]+(?:, A[0-9]+)*$")
_RELATED_RE = re.compile(r"^- ([a-z]+) \[\[([^\[\]]+)\]\]: \S")
_INLINE_CODE_RE = re.compile(r"`[^`]*`")


class Issue:
    """One finding of `kb.py check`: `level` is "error" or "warning"."""

    def __init__(self, path, line, message, level="error"):
        self.path = path
        self.line = line
        self.message = message
        self.level = level

    def __str__(self):
        where = "%s:%d" % (self.path, self.line) if self.line else self.path
        prefix = "warning: " if self.level == "warning" else ""
        return "%s: %s%s" % (where, prefix, self.message)

    def __repr__(self):
        return "Issue(%r)" % str(self)


class Section:
    """A `## ` section: `name`, `line` (its heading, 1-based) and `body`, a list of
    (line number, text) for the lines up to the next `## ` heading."""

    def __init__(self, name, line):
        self.name = name
        self.line = line
        self.body = []

    def content(self):
        """The body lines that aren't blank or an HTML comment line."""
        out = []
        for n, text in self.body:
            s = text.strip()
            if s == "" or (s.startswith("<!--") and s.endswith("-->")):
                continue
            out.append((n, text))
        return out

    def holds_only(self, marker):
        content = self.content()
        return len(content) == 1 and content[0][1].strip() == marker


class Claim:
    """A claim or assumption line. `kind` is "C" or "A"; `assumptions` is the list of
    assumption numbers, or None when the line has no list."""

    def __init__(self, kind, num, line, withdrawn, why, text, assumptions, ref):
        self.kind = kind
        self.num = num
        self.line = line
        self.withdrawn = withdrawn
        self.why = why
        self.text = text
        self.assumptions = assumptions
        self.ref = ref

    @property
    def label(self):
        return "%s%d" % (self.kind, self.num)


class Document:
    """A markdown file with frontmatter: notes, topics and plans share this parse."""

    def __init__(self, path, text):
        self.path = path
        self.text = text
        self.lines = text.split("\n")
        if self.lines and self.lines[-1] == "":
            self.lines.pop()
        self.issues = []
        self.fm = frontmatter.Frontmatter()
        self.title_line = 0
        self.title = None
        self.sections = []
        self.links = []  # (line, target text, paper id, kind or None, number or None)
        self._parse_frontmatter()
        self._parse_body()

    def error(self, line, message):
        self.issues.append(Issue(self.path, line, message))

    def warn(self, line, message):
        self.issues.append(Issue(self.path, line, message, "warning"))

    def _parse_frontmatter(self):
        try:
            fm, errors = frontmatter.parse(self.lines)
        except frontmatter.FrontmatterError as e:
            self.error(e.line, e.message)
            return
        self.fm = fm
        for e in errors:
            self.error(e.line, e.message)

    def section(self, name):
        for s in self.sections:
            if s.name == name:
                return s
        return None

    def _parse_body(self):
        start = self.fm.end  # 0-based index of the first body line
        in_fence = False
        current = None
        for i in range(start, len(self.lines)):
            n = i + 1
            text = self.lines[i]
            if text.startswith("```"):
                in_fence = not in_fence
            if not in_fence:
                if text.startswith("# ") and self.title is None and current is None:
                    self.title = text[2:].strip()
                    self.title_line = n
                    continue
                if text.startswith("## "):
                    current = Section(text[3:].strip(), n)
                    self.sections.append(current)
                    continue
                self._collect_links(n, text)
            if current is not None:
                current.body.append((n, text))

    def _collect_links(self, n, text):
        for m in LINK_RE.finditer(_INLINE_CODE_RE.sub("", text)):
            target = m.group(1)
            t = LINK_TARGET_RE.match(target)
            if not t:
                self.error(n, "malformed link [[%s]]: write [[id]], [[id#C<n>]] or [[id#A<n>]]" % target)
                continue
            num = int(t.group(3)) if t.group(3) else None
            self.links.append((n, target, t.group(1), t.group(2), num))

    def check_keys(self, expected):
        """Every key present, in this order, and no others."""
        if not self.fm.end:
            return
        if tuple(self.fm.keys) == tuple(expected):
            return
        missing = [k for k in expected if k not in self.fm.values]
        extra = [k for k in self.fm.keys if k not in expected]
        if missing:
            self.error(1, "frontmatter is missing %s" % ", ".join(missing))
        if extra:
            self.error(self.fm.lines[extra[0]], "unknown frontmatter key(s) %s" % ", ".join(extra))
        if not missing and not extra:
            self.error(1, "frontmatter keys are out of order: expected %s" % ", ".join(expected))

    def check_sections(self, expected, allow_others=False):
        names = [s.name for s in self.sections]
        if not allow_others:
            for s in self.sections:
                if s.name not in expected:
                    self.error(s.line, "unexpected section ## %s" % s.name)
        for name in expected:
            if names.count(name) > 1:
                self.error(self.sections[names.index(name)].line, "duplicate section ## %s" % name)
        missing = [name for name in expected if name not in names]
        if missing:
            self.error(self.title_line or 1, "missing section(s) %s" % ", ".join("## " + m for m in missing))
            return
        positions = [names.index(name) for name in expected]
        if positions != sorted(positions):
            self.error(self.sections[positions[0]].line, "sections out of order: expected %s"
                       % ", ".join(expected))


def join_items(content):
    """Joins wrapped list items: an indented line continues the item above it (notes wrap
    long claims at about 100 columns). Takes and returns [(first line, text)]."""
    out = []
    for n, text in content:
        if out and text[:1] in (" ", "\t") and not text.lstrip().startswith("- "):
            out[-1] = (out[-1][0], out[-1][1].rstrip() + " " + text.strip())
        else:
            out.append((n, text))
    return out


def top_level_items(content):
    """Groups join_items' items: each top-level item with the indented `- ` sub-items under
    it, so a source given once on the parent can cover them. Returns
    [(first line, parent text, [(line, sub-item text)])]."""
    out = []
    for n, text in join_items(content):
        if out and text[:1] in (" ", "\t"):
            out[-1][2].append((n, text.strip()))
        else:
            out.append((n, text, []))
    return out


def _parse_claim_line(kind, n, text, errors):
    """Parses a claim (kind "C") or assumption ("A") line; returns a Claim or None and
    appends (line, message) to `errors`."""
    head = (_CLAIM_HEAD_RE if kind == "C" else _ASSUMPTION_HEAD_RE).match(text)
    if not head:
        errors.append((n, "not a %s line: expected `- %s<n>: ...`" % (
            "claim" if kind == "C" else "assumption", kind)))
        return None
    num = int(head.group(1))
    withdrawn = head.group(2) is not None
    rest = head.group(3)
    if rest != rest.rstrip():
        errors.append((n, "%s%d ends with trailing whitespace" % (kind, num)))
        rest = rest.rstrip()
    ref_m = _REF_TAIL_RE.search(rest)
    if not ref_m:
        errors.append((n, "%s%d has no reference group `(...)` at the end of the line" % (kind, num)))
        return Claim(kind, num, n, withdrawn, head.group(2), rest, None, None)
    ref = ref_m.group(1)
    prefix = rest[:ref_m.start()]
    assumptions = None
    if kind == "C":
        list_m = _LIST_TAIL_RE.search(prefix)
        if list_m:
            body = list_m.group(1)
            prefix = prefix[:list_m.start()]
            if body == "":
                assumptions = []
            elif _LIST_BODY_RE.match(body):
                assumptions = [int(x.strip()[1:]) for x in body.split(",")]
            else:
                errors.append((n, "C%d: assumption list [%s] must be `[]` or `[A1, A3]`" % (num, body)))
                assumptions = []
        problems = refs.check_reference(ref)
    else:
        problems = refs.check_assumption_source(ref)
    for p in problems:
        errors.append((n, "%s%d: %s" % (kind, num, p)))
    return Claim(kind, num, n, withdrawn, head.group(2), prefix, assumptions, ref)


class Note(Document):
    """A paper note, kb/papers/<id>.md (or a `_` format example)."""

    def __init__(self, path, text, file_id):
        self.file_id = file_id
        self.is_example = file_id.startswith("_")
        self.claims = {}
        self.assumptions = {}
        self.claim_order = []
        self.assumption_order = []
        self.experiments_block = None  # (begin line index, end line index), 0-based
        super().__init__(path, text)
        self._parse_note()

    @property
    def id(self):
        value = self.fm.get("id")
        return value if isinstance(value, str) else self.file_id

    @property
    def status(self):
        return self.fm.get("status")

    def assumptions_not_read(self):
        s = self.section("Assumptions")
        return s is not None and s.holds_only(NOT_READ)

    def _parse_note(self):
        if self.title is None:
            self.error(self.fm.end + 1 if self.fm.end else 1, "missing `# <title>` heading")
        self._parse_items("Assumptions", "A", self.assumptions, self.assumption_order)
        self._parse_items("Claims", "C", self.claims, self.claim_order)
        self._find_experiments_block()

    def _parse_items(self, name, kind, table, order):
        s = self.section(name)
        if s is None:
            return
        content = s.content()
        if len(content) == 1 and content[0][1].strip() in (NONE, NOT_READ):
            return
        errors = []
        for n, text in join_items(content):
            item = _parse_claim_line(kind, n, text, errors)
            if item is None:
                continue
            if item.num in table:
                errors.append((n, "duplicate id %s%d" % (kind, item.num)))
                continue
            table[item.num] = item
            order.append(item.num)
        for n, message in errors:
            self.error(n, message)

    def _find_experiments_block(self):
        begin = end = None
        for i, text in enumerate(self.lines):
            if text.strip() == BEGIN_EXPERIMENTS:
                begin = i if begin is None else begin
            elif text.strip() == END_EXPERIMENTS:
                end = i
        if begin is not None and end is not None and begin < end:
            self.experiments_block = (begin, end)


class Topic(Document):
    """A topic synthesis, kb/topics/<topic>.md."""

    def __init__(self, path, text, file_id):
        self.file_id = file_id
        super().__init__(path, text)

    @property
    def id(self):
        value = self.fm.get("id")
        return value if isinstance(value, str) else self.file_id


class Primer(Document):
    """An area primer, kb/primers/<area>.md. `basis` maps each note or experiment id in its
    written-against block to (line, {key: value}); it is None when the file has no block."""

    BEGIN = "<!-- kb:written-against"
    END = "-->"
    _ENTRY_RE = re.compile(r"^([a-z0-9_][a-z0-9_-]*)((?: [A-Za-z0-9_]+=[^ =]+)*)$")

    def __init__(self, path, text, file_id):
        self.file_id = file_id
        self.basis = None
        self.basis_lines = None  # (begin, end) line numbers, 1-based, of the block's markers
        super().__init__(path, text)
        self._parse_basis()

    @property
    def id(self):
        value = self.fm.get("id")
        return value if isinstance(value, str) else self.file_id

    def prose_lines(self):
        """The number of lines between the frontmatter and the block (or the end), not
        counting the blank lines before the block."""
        end = (self.basis_lines[0] - 1) if self.basis_lines else len(self.lines)
        body = self.lines[self.fm.end:end]
        while body and not body[-1].strip():
            body.pop()
        return len(body)

    def _parse_basis(self):
        begin = None
        for i, text in enumerate(self.lines):
            if text.strip() == self.BEGIN:
                begin = i
                break
        if begin is None:
            return
        end = None
        for i in range(begin + 1, len(self.lines)):
            if self.lines[i].strip() == self.END:
                end = i
                break
        if end is None:
            self.error(begin + 1, "the written-against block has no closing `-->` line")
            return
        self.basis_lines = (begin + 1, end + 1)
        self.basis = {}
        for i in range(begin + 1, end):
            n, text = i + 1, self.lines[i].strip()
            if not text:
                continue
            m = self._ENTRY_RE.match(text)
            if not m:
                self.error(n, "written-against line must read `<id> <key>=<value> ...`; "
                           "run kb.py stamp %s" % self.id)
                continue
            if m.group(1) in self.basis:
                self.error(n, "written-against lists %s twice" % m.group(1))
                continue
            parts = dict(kv.split("=", 1) for kv in m.group(2).split())
            self.basis[m.group(1)] = (n, parts)


class Plan(Document):
    """An experiment plan, experiments/<id>/plan.md."""

    _CRITERION_RE = re.compile(r"^- ([a-z0-9_]+#C[0-9]+): (.*)$")
    _CRITERION_BODY_RE = re.compile(
        r"^supports if (.+); contradicts if (.+); otherwise inconclusive\.(?:\s.*)?$")
    _TOLERANCE_RE = re.compile(r"^- tolerance ([A-Za-z0-9_]+): (.*)$")
    _TOLERANCE_VALUE_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?%?$")
    _METRIC_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")

    def __init__(self, path, text, dir_id):
        self.dir_id = dir_id
        self.criteria = {}  # claim id -> (line, text)
        self.tolerances = {}  # metric -> (line, value text)
        super().__init__(path, text)
        self._parse_criteria()

    @property
    def id(self):
        value = self.fm.get("id")
        return value if isinstance(value, str) else self.dir_id

    @property
    def status(self):
        return self.fm.get("status")

    def list_value(self, key):
        value = self.fm.get(key)
        return value if isinstance(value, list) else []

    def _parse_criteria(self):
        s = self.section("Success criteria")
        if s is None:
            return
        for n, text in s.content():
            m = self._TOLERANCE_RE.match(text)
            if m:
                metric, value = m.group(1), m.group(2).strip()
                if metric in self.tolerances:
                    self.error(n, "duplicate tolerance for %s" % metric)
                elif not self._TOLERANCE_VALUE_RE.match(value):
                    self.error(n, "tolerance %s: %r is not a number or number%%" % (metric, value))
                self.tolerances[metric] = (n, value)
                continue
            m = self._CRITERION_RE.match(text)
            if m:
                claim, body = m.group(1), m.group(2)
                if claim in self.criteria:
                    self.error(n, "duplicate criterion for %s" % claim)
                if not self._CRITERION_BODY_RE.match(body):
                    self.error(n, "criterion for %s must read `supports if ...; contradicts if ...; "
                               "otherwise inconclusive.`" % claim)
                self.criteria[claim] = (n, body)

    def criterion_metrics(self, known=()):
        """Metric names a criterion uses: snake_case identifiers (every metric name in the
        KB has an underscore), plus any of `known` (e.g. results.json's metric names) that
        appear as whole words."""
        names = set()
        for _, body in self.criteria.values():
            m = self._CRITERION_BODY_RE.match(body)
            text = (m.group(1) + " " + m.group(2)) if m else body
            names.update(self._METRIC_RE.findall(text))
            for k in known:
                if re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(k), text):
                    names.add(k)
        return names


def related_line_issue(text):
    """Returns an error message for a malformed `## Related` line, or None."""
    if "[[" not in text:
        # A plain-text line names a note that isn't on main yet ("Notes written in parallel").
        return None if text.startswith("- ") else "related line must be a `- ` list item"
    m = _RELATED_RE.match(text)
    if not m:
        return "related line must read `- <relation> [[id]]: <how>`"
    if m.group(1) not in RELATIONS:
        return "relation %r is not one of %s" % (m.group(1), ", ".join(RELATIONS))
    if "#" in m.group(2):
        return "a Related line links a note, not a claim: [[%s]]" % m.group(2)
    return None


def split_full_id(text):
    """`paper#C3` -> ("paper", "C", 3), or None."""
    m = FULL_ID_RE.match(text)
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3))


def full_id_key(text):
    """Sort key putting full claim ids in id order (`x#C2` before `x#C10`)."""
    parts = split_full_id(text)
    if parts is None:
        return (text, "", 0)
    return parts
