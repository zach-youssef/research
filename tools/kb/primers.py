"""Area primers (docs/knowledge-base.md, "Primers"): what a primer was written against (the
area's notes, the other notes it links and the experiments it names), the staleness warning
`kb.py check` gives when they change, and `kb.py stamp`."""

import hashlib
import os
import re

from . import index
from .model import AREA_SLUGS, PRIMER_KEYS, join_items
from .repo import read_text

_CODE_RE = re.compile(r"`([^`]*)`")

# A primer's prose (everything but its frontmatter and written-against block) over this many
# lines gets a warning: a primer is an orientation, read before the notes, not a survey.
MAX_PRIMER_LINES = 120
# The note sections a primer draws on whose text is fingerprinted as a whole, with their keys.
WHOLE_SECTIONS = (("related", "Related"), ("limitations", "Limitations / open questions"))
LABELS = {"tldr": "TL;DR", "related": "Related", "limitations": "Limitations",
          "experiments": "experiments", "plan": "plan.md", "results": "results.json"}


def _hash(text):
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()[:8]


def _section_text(note, name):
    s = note.section(name)
    return "\n".join(t.strip() for _, t in join_items(s.content())) if s is not None else ""


def area_notes(repo, slug):
    """The notes in the area `slug`: area or area2 is `slug`, by id."""
    primary, secondary = index.area_notes(repo, slug)
    return sorted(primary + secondary, key=lambda n: n.id)


def prose(primer):
    """[(line number, text)] of the primer between its frontmatter and its block (or the end)."""
    end = (primer.basis_lines[0] - 1) if primer.basis_lines else len(primer.lines)
    return [(i + 1, primer.lines[i]) for i in range(primer.fm.end, end)]


def covered(repo, primer):
    """What the primer is written against: ([notes], [experiment ids]), each sorted by id. The
    notes are the area's plus every other note the primer links; the experiments are those
    the prose names in `code` (an experiment id)."""
    notes = {n.id: n for n in area_notes(repo, primer.file_id)}
    for _, _, pid, _, _ in primer.links:
        note = repo.notes.get(pid)
        if note is not None and not note.is_example:
            notes.setdefault(pid, note)
    exps = set()
    for _, text in prose(primer):
        for m in _CODE_RE.finditer(text):
            if m.group(1) in repo.experiments:
                exps.add(m.group(1))
    return [notes[k] for k in sorted(notes)], sorted(exps)


def fingerprint(repo, note):
    """[(key, value)] in a fixed order: the note's status and short hashes of its TL;DR,
    Related, Limitations, experiments block and each claim and assumption (prefixed with `x`
    when withdrawn)."""
    parts = [("status", note.status if isinstance(note.status, str) and note.status else "-"),
             ("tldr", _hash(index.tldr_text(note)))]
    parts += [(key, _hash(_section_text(note, name))) for key, name in WHOLE_SECTIONS]
    parts.append(("experiments", _hash("\n".join(index.experiments_block(repo, note.id)))))
    for kind, section, table, order in (("C", "Claims", note.claims, note.claim_order),
                                        ("A", "Assumptions", note.assumptions, note.assumption_order)):
        s = note.section(section)
        joined = dict(join_items(s.content())) if s is not None else {}
        for num in order:
            item = table[num]
            value = _hash(joined.get(item.line, item.text))
            parts.append(("%s%d" % (kind, num), ("x" + value) if item.withdrawn else value))
    return parts


def experiment_fingerprint(repo, exp_id):
    """[(key, value)]: the plan's status and short hashes of plan.md and results.json (`-` for
    a missing file)."""
    exp = repo.experiments[exp_id]
    status = exp.plan.fm.get("status") if exp.plan is not None else None
    parts = [("status", status if isinstance(status, str) and status else "-")]
    for key, name in (("plan", "plan.md"), ("results", "results.json")):
        path = repo.abspath(os.path.join(exp.dir, name))
        parts.append((key, _hash(read_text(path)) if os.path.isfile(path) else "-"))
    return parts


def current(repo, primer):
    """{id: {key: value}} for everything the primer is written against now."""
    notes, exps = covered(repo, primer)
    out = {n.id: dict(fingerprint(repo, n)) for n in notes}
    out.update((e, dict(experiment_fingerprint(repo, e))) for e in exps)
    return out


def basis_lines(repo, primer):
    """The written-against block's lines, markers included: the notes, then the experiments."""
    notes, exps = covered(repo, primer)
    out = ["<!-- kb:written-against"]
    for note in notes:
        out.append(note.id + "".join(" %s=%s" % kv for kv in fingerprint(repo, note)))
    for exp_id in exps:
        out.append(exp_id + "".join(" %s=%s" % kv for kv in experiment_fingerprint(repo, exp_id)))
    out.append("-->")
    return out


def changes(recorded, current):
    """What changed in one note or experiment between two fingerprints ({key: value}), as
    phrases."""
    out = []
    if recorded.get("status") != current.get("status"):
        out.append("status %s -> %s" % (recorded.get("status", "?"), current.get("status", "?")))
    for key in ("tldr", "related", "limitations", "experiments", "plan", "results"):
        if recorded.get(key) != current.get(key):
            out.append("%s changed" % LABELS[key])
    items = [k for k in current if k[:1] in "CA" and k[1:].isdigit()]
    new = [k for k in items if k not in recorded]
    if new:
        out.append("new " + ", ".join(new))
    for k in items:
        if k in recorded and recorded[k] != current[k]:
            withdrawn = current[k].startswith("x") and not recorded[k].startswith("x")
            out.append("%s %s" % (k, "withdrawn" if withdrawn else "changed"))
    gone = [k for k in recorded if k[:1] in "CA" and k[1:].isdigit() and k not in current]
    if gone:
        out.append("no longer has " + ", ".join(gone))
    return out


def pending(repo, primer):
    """[(line, message)]: what changed since the primer was stamped, one entry per note or
    experiment (the line is its block line, or the block's first for a new one)."""
    if primer.basis is None:
        return []
    now = current(repo, primer)
    out = []
    added = sorted(set(now) - set(primer.basis))
    if added:
        out.append((primer.basis_lines[0], "written before %s joined the area or was linked"
                    % ", ".join(added)))
    for key in sorted(primer.basis):
        line, recorded = primer.basis[key]
        if key not in now:
            out.append((line, "%s is no longer in the area or linked" % key))
            continue
        what = changes(recorded, now[key])
        if what:
            out.append((line, "%s: %s" % (key, "; ".join(what))))
    return out


def _check_markup(checker, primer):
    """Warnings for what kb.py browse wouldn't render, and for text after the block."""
    for n, text in prose(primer):
        bare = _CODE_RE.sub("", text)
        if bare.lstrip().startswith("|") or "**" in bare or "__" in bare or "](" in bare:
            checker.warn(primer.path, n, "markup kb.py browse doesn't render (a table, `**`/`__` "
                         "emphasis or a markdown link); use plain text, `code` or [[links]] (KB Primers)")
        for m in re.finditer(r"[0-9]{4}-[0-9]{2}-[0-9]{2}-[a-z0-9-]+", bare):
            if m.group(0) in checker.repo.experiments:
                checker.warn(primer.path, n, "experiment %s is named outside `code`, so its results "
                             "are not tracked; put it in a code span (KB Primers)" % m.group(0))
    if primer.basis_lines is not None:
        for i in range(primer.basis_lines[1], len(primer.lines)):
            if primer.lines[i].strip():
                checker.warn(primer.path, i + 1, "text after the written-against block is ignored; "
                             "the block ends the file (KB Primers)")
                break


def check(checker, primer):
    """The primer rules of `kb.py check`: errors for its format, warnings when it is stale."""
    p, fm = primer.path, primer.fm
    if fm.end:
        primer.check_keys(PRIMER_KEYS)
    checker.issues.extend(primer.issues)
    slug = primer.file_id
    if slug not in AREA_SLUGS:
        checker.error(p, 0, "a primer's file name is an area slug, not %r (KB Primers)" % slug)
        return
    if fm.end:
        if fm.get("id") != slug:
            checker.error(p, fm.lines.get("id", 1), "id %r does not equal the file name %s"
                          % (fm.get("id"), slug))
        if not fm.get("title"):
            checker.error(p, fm.lines.get("title", 1), "title is empty")
        from .check import valid_date
        if not valid_date(fm.get("updated")):
            checker.error(p, fm.lines.get("updated", 1), "updated is not a YYYY-MM-DD date")
    if primer.title is None:
        checker.error(p, fm.end + 1 if fm.end else 1, "missing `# <title>` heading")
    checker._check_links(primer)
    _check_markup(checker, primer)
    if primer.prose_lines() > MAX_PRIMER_LINES:
        checker.warn(p, 0, "primer has %d lines of prose; keep it within %d (KB Primers)"
                     % (primer.prose_lines(), MAX_PRIMER_LINES))
    if primer.basis is None:
        if primer.basis_lines is None:
            checker.error(p, 0, "no written-against block; run kb.py stamp %s (KB Primers)" % slug)
        return
    hint = "; update the primer if it needs it, then run kb.py stamp %s (KB Primers)" % slug
    for line, message in pending(checker.repo, primer):
        checker.warn(p, line, "stale: %s%s" % (message, hint))


def stamp(repo, slug):
    """Records what kb/primers/<slug>.md is written against as it is now, replacing its block
    or appending one. Returns (path, [the pending changes it cleared]), or raises ValueError."""
    primer = repo.primers.get(slug)
    if slug not in AREA_SLUGS:
        raise ValueError("%r is not an area slug" % slug)
    if primer is None:
        raise ValueError("no primer kb/primers/%s.md; kb.py new primer %s writes one" % (slug, slug))
    if primer.basis_lines is None and any(t.strip() == primer.BEGIN for t in primer.lines):
        raise ValueError("%s: the written-against block has no closing `-->` line" % primer.path)
    cleared = [m for _, m in pending(repo, primer)]
    lines = list(primer.lines)
    block = basis_lines(repo, primer)
    if primer.basis_lines is not None:
        begin, end = primer.basis_lines
        lines[begin - 1:end] = block
    else:
        while lines and not lines[-1].strip():
            lines.pop()
        lines += [""] + block
    with open(repo.abspath(primer.path), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return primer.path, cleared
