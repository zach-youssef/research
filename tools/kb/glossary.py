"""The glossary (`kb/glossary.md`): terms of art and abbreviations, with their meanings, which
`kb.py browse` shows on hover or tap.

Format (docs/knowledge-base.md, "Glossary"): under `## Terms`, one entry per item,
`- <term>[ | <alias>]...[ [notes: <ids>] or [areas: <slugs>]]: <meaning>`. A name written
with a capital letter matches exactly; an all-lower-case one matches in any case. Every name
also matches with a trailing `s`. A scoped entry replaces the entries that share a name with it
in the notes it names, or the notes of those areas; the meaning `-` turns the term off there.
`## Not terms` lists `- <TOKEN>[: reason]`: acronym-shaped words that need no entry, which
`kb.py check` then doesn't report as undefined.
"""

import os
import re

from .model import AREA_SLUGS, Issue, join_items

GLOSSARY_PATH = os.path.join("kb", "glossary.md")
TERMS = "Terms"
NOT_TERMS = "Not terms"
OFF = "-"

_NAME = r"[^\[\]:`|]+?"
_ENTRY_RE = re.compile(
    r"^- (?P<names>%s(?: \| %s)*)(?: \[(?P<kind>notes|areas): (?P<scope>[^\[\]]*)\])?: (?P<meaning>\S.*)$"
    % (_NAME, _NAME))
_NOT_TERM_RE = re.compile(r"^- (?P<token>[^\s:]+)(?:: (?P<why>\S.*))?$")
# ASCII letters, digits and `_` bound a match, so "ΔPSNR" still marks PSNR.
_WORD = "A-Za-z0-9_"
_WORD_CHAR_RE = re.compile("[%s]" % _WORD)
# Where a name can start, and the key it's indexed by: a run of ASCII word characters, or one
# other letter or digit (the "ε" of "ε-greedy").
_KEY_RE = re.compile(r"[%s]+|[^\W_]" % _WORD)
# Text the glossary never marks inside: URLs, claim and assumption ids (bare or full),
# experiment ids. Code and [[links]] are split off before glossing.
_PROTECTED_RE = re.compile(
    r"https?://\S+"
    r"|[a-z0-9_]+#[CA][0-9]+"
    r"|[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9]+(?:-[a-z0-9]+)*"
    r"|(?<![%(w)s])[CAS][0-9]+(?![%(w)s])" % {"w": _WORD})
# Acronym-shaped tokens, for the undefined-term warning: two or more capitals (digits allowed
# between), optionally a plural `s`.
ACRONYM_RE = re.compile(r"(?<![%(w)s])([A-Z][A-Z0-9]*[A-Z])s?(?![%(w)s])" % {"w": _WORD})
_ROMAN_RE = re.compile(r"^(?:X{0,3})(?:IX|IV|V?I{0,3})$")
_SKIP_RE = re.compile(r"`[^`]*`|\[\[[^\[\]]*\]\]|https?://\S+|<!--.*?-->|TL;DR")


def case_insensitive(name):
    """An all-lower-case name matches in any case; one with a capital matches exactly."""
    return name == name.lower()


class Entry:
    def __init__(self, names, meaning, kind, scope, line):
        self.names = names  # the term first, then its aliases
        self.meaning = meaning
        self.kind = kind  # None (global), "notes" or "areas"
        self.scope = scope  # tuple of note ids or area slugs
        self.line = line
        self.folded_names = frozenset(n.lower() for n in names)

    @property
    def term(self):
        return self.names[0]

    @property
    def off(self):
        return self.meaning == OFF


class Matcher:
    """Finds glossary names in plain text: whole words, longest first.

    One regex alternation over every name is slow (Python's re tries each alternative at each
    position), so names are indexed by their first word and tried only where a word starts."""

    def __init__(self, entries):
        self.exact = {}
        self.folded = {}
        for e in entries:
            for name in e.names:
                if case_insensitive(name):
                    self.folded[name] = e
                else:
                    self.exact[name] = e
        self.by_first = {}  # lower-cased first word -> [(name, regex)], longest first
        for name in sorted(list(self.exact) + list(self.folded), key=lambda n: (-len(n), n)):
            body = r"\s+".join(re.escape(w) for w in name.split(" "))
            flags = re.IGNORECASE if name in self.folded else 0
            regex = re.compile(r"%s(?:s)?(?![%s])" % (body, _WORD), flags)
            first = _KEY_RE.match(name).group(0).lower()
            self.by_first.setdefault(first, []).append((name, regex))

    def entry_for(self, matched):
        text = " ".join(matched.split())
        for t in (text, text[:-1] if text.endswith("s") else None):
            if t is None:
                continue
            if t in self.exact:
                return self.exact[t]
            if t.lower() in self.folded:
                return self.folded[t.lower()]
        return None

    def _match_at(self, text, start, end):
        word = _KEY_RE.match(text, start, end).group(0).lower()
        keys = [word] + ([word[:-1]] if word.endswith("s") else [])
        for key in keys:
            for _, regex in self.by_first.get(key, ()):
                m = regex.match(text, start, end)
                if m:
                    e = self.entry_for(m.group(0))
                    if e is not None:
                        return m.end(), e
        return None

    def _search(self, text, pos, end, out):
        for w in _KEY_RE.finditer(text, pos, end):
            if w.start() < pos:
                continue
            if w.start() > 0 and _WORD_CHAR_RE.match(text[w.start() - 1]):
                continue
            hit = self._match_at(text, w.start(), end)
            if hit is not None:
                out.append((w.start(), hit[0], hit[1]))
                pos = hit[0]

    def spans(self, text):
        """[(start, end, Entry)] of the names in `text`, outside protected spans."""
        out = []
        if not self.by_first:
            return out
        pos = 0
        for p in list(_PROTECTED_RE.finditer(text)) + [None]:
            end = p.start() if p is not None else len(text)
            self._search(text, pos, end, out)
            if p is not None:
                pos = p.end()
        return out


class Glossary:
    """A parsed kb/glossary.md. `issues` holds its format errors."""

    def __init__(self, path, text):
        self.path = path
        self.entries = []
        self.not_terms = {}  # token -> line
        self.issues = []
        self._cache = {}
        self._resolved = {}  # (note id, off) -> entries_for's result
        self._parse(text)

    def error(self, line, message):
        self.issues.append(Issue(self.path, line, message))

    def _parse(self, text):
        sections = {}
        current = None
        in_fence = in_comment = False
        for i, line in enumerate(text.split("\n")):
            s = line.strip()
            if in_comment or (not in_fence and s.startswith("<!--")):
                # A comment, on one line or several (text after its `-->` is ignored too).
                # Checked before fences, so a ``` line inside a comment is just comment text.
                in_comment = "-->" not in s
                continue
            if line.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if line.startswith("## "):
                current = line[3:].strip()
                if current in sections:
                    self.error(i + 1, "duplicate section ## %s" % current)
                sections[current] = []
                continue
            if current is None:
                continue
            if s:
                sections[current].append((i + 1, line))
        if TERMS not in sections:
            self.error(1, "missing section ## %s (KB Glossary)" % TERMS)
        for n, line in join_items(sections.get(TERMS, [])):
            self._parse_entry(n, line)
        for n, line in join_items(sections.get(NOT_TERMS, [])):
            m = _NOT_TERM_RE.match(line)
            if not m:
                self.error(n, "expected `- <TOKEN>` or `- <TOKEN>: <reason>` (KB Glossary)")
            elif m.group("token") in self.not_terms:
                self.error(n, "%s is listed twice under ## %s" % (m.group("token"), NOT_TERMS))
            else:
                self.not_terms[m.group("token")] = n

    def _parse_entry(self, n, line):
        m = _ENTRY_RE.match(line)
        if not m:
            self.error(n, "expected `- <term>[ | <alias>]...[ [notes: <ids>] or [areas: <slugs>]]: "
                       "<meaning>` (KB Glossary)")
            return
        names = [x.strip() for x in m.group("names").split(" | ")]
        for name in names:
            if not name or not (name[0].isalnum() and name[-1].isalnum()) or "  " in name:
                self.error(n, "name %r must start and end with a letter or digit, with single "
                           "spaces between words" % name)
                return
            if re.match(r"^[CAS][0-9]+$", name):
                self.error(n, "name %r looks like a claim, assumption or source id" % name)
                return
        kind = m.group("kind")
        scope = ()
        if kind:
            scope = tuple(x.strip() for x in m.group("scope").split(","))
            if not all(scope):
                self.error(n, "empty item in [%s: ...]" % kind)
                return
            if kind == "areas":
                for slug in scope:
                    if slug not in AREA_SLUGS:
                        self.error(n, "unknown area %r (KB Research areas)" % slug)
        meaning = m.group("meaning").strip()
        if meaning == OFF and not kind:
            self.error(n, "the meaning `-` (off) needs a [notes: ...] or [areas: ...] scope")
        self.entries.append(Entry(names, meaning, kind, scope, n))

    # --- consistency (needs the notes) ----------------------------------------------------

    def check(self, note_ids):
        """Errors that need the repository: unknown note ids, names defined twice in one
        scope, Not terms that are also names. Returns a list of Issues."""
        out = []
        layers = {}  # (kind, value) -> [Entry]
        for e in self.entries:
            if e.kind == "notes":
                for nid in e.scope:
                    if nid not in note_ids:
                        out.append(Issue(self.path, e.line, "no note %s" % nid))
            for value in (e.scope or (None,)):
                layers.setdefault((e.kind, value), []).append(e)
        for (kind, value), entries in sorted(layers.items(), key=lambda kv: (kv[0][0] or "", kv[0][1] or "")):
            seen = {}
            for e in entries:
                for name in e.names:
                    if name.lower() in seen:
                        out.append(Issue(self.path, e.line, "name %r is also on line %d%s" % (
                            name, seen[name.lower()], _where(kind, value))))
                    else:
                        seen[name.lower()] = e.line
        names = {name for e in self.entries for name in e.names}
        for token, line in sorted(self.not_terms.items()):
            if token in names:
                out.append(Issue(self.path, line, "%s is under ## %s and also a glossary name" % (token, NOT_TERMS)))
        return out

    # --- resolution -------------------------------------------------------------------------

    def entries_for(self, note=None, off=False):
        """The entries that apply to `note` (None: the global ones): global, then the
        area2's, the area's and the note's own entries, each replacing the entries before it
        that share a name with it. Entries that turn a term off are left out unless `off`."""
        key = (note.id if note is not None else None, off)
        if key in self._resolved:
            return self._resolved[key]
        chosen = {}  # id(entry) -> entry
        owner = {}  # folded name -> entry

        def put(e):
            for name in e.folded_names:
                old = owner.get(name)
                if old is not None:
                    chosen.pop(id(old), None)
            for name in e.folded_names:
                owner[name] = e
            chosen[id(e)] = e

        layers = [lambda e: e.kind is None]
        if note is not None:
            area2, area = note.fm.get("area2"), note.fm.get("area")
            layers.append(lambda e: e.kind == "areas" and isinstance(area2, str) and area2 in e.scope)
            layers.append(lambda e: e.kind == "areas" and isinstance(area, str) and area in e.scope)
            layers.append(lambda e: e.kind == "notes" and note.id in e.scope)
        for applies in layers:
            for e in self.entries:
                if applies(e):
                    put(e)
        out = [e for e in sorted(chosen.values(), key=lambda e: e.line) if off or not e.off]
        self._resolved[key] = out
        return out

    def covers(self, note, token):
        """Whether an entry for `note`, including one that turns it off, names `token`."""
        return any(token in e.names or (token.lower() in e.names and case_insensitive(token.lower()))
                   for e in self.entries_for(note, off=True))

    def matcher(self, note=None):
        entries = self.entries_for(note)
        key = tuple(id(e) for e in entries)
        if key not in self._cache:
            self._cache[key] = Matcher(entries)
        return self._cache[key]


def _where(kind, value):
    return " in [%s: %s]" % (kind, value) if kind else ""


def load(root):
    """The repository's Glossary, or None when kb/glossary.md doesn't exist."""
    path = os.path.join(root, GLOSSARY_PATH)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return Glossary(GLOSSARY_PATH, f.read())


def acronym_tokens(note):
    """The acronym-shaped tokens of a note's body (frontmatter, fenced code, inline code,
    links, URLs and comments left out; plural `s` removed), as a set."""
    out = set()
    in_fence = False
    for line in note.lines[note.fm.end:]:
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for m in ACRONYM_RE.finditer(_SKIP_RE.sub(" ", line)):
            token = m.group(1)
            if not _ROMAN_RE.match(token):
                out.add(token)
    return out
