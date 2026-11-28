"""The reference grammar of claims and assumptions (docs/knowledge-base.md, "Claims")."""

import re

# A label as the paper prints it: arabic or Roman numerals and capital letters (a segment
# such as `C7` mixes them), joined by `.` or `-`, with an optional one-letter sub-label
# (`Fig. 9a`, `Fig. 3A`).
_SEGMENT = r"(?:[0-9]+|[A-Z]+[0-9]*)"
_LABEL = r"%s(?:[.-]%s)*[a-zA-Z]?" % (_SEGMENT, _SEGMENT)
# Each keyword as written before its label: `Table`, `Lemma` and `footnote` take no period.
LABEL_KEYWORDS = ("Sec.", "Eq.", "Fig.", "Table", "Alg.", "App.", "Prop.", "Thm.", "Lemma", "footnote")
# Parts that are a location on their own, with no label.
BARE_PARTS = ("Abstract",)
# The parts that place a reference well enough on their own (with pages).
SECTION_PARTS = ("Sec.", "Abstract")

_PAGE_RE = re.compile(r"^p\. ([0-9]+)$")
_PAGES_RE = re.compile(r"^pp\. ([0-9]+)[–-]([0-9]+)$")
_LABEL_RE = re.compile(r"^(%s) (%s)$" % ("|".join(re.escape(k) for k in LABEL_KEYWORDS), _LABEL))

READERS_INFERENCE = "reader's inference"


def check_reference(group):
    """Validates a reference group's content (without the parentheses).

    Returns a list of error strings; empty when the group is valid.
    """
    if ";" in group:
        return ["reference %r uses ';'; separate parts with commas" % group]
    parts = [p.strip() for p in group.split(",")]
    errors = []
    has_locator = False
    for part in parts:
        if part == "":
            errors.append("reference %r has an empty part" % group)
            continue
        m = _PAGE_RE.match(part)
        if m:
            has_locator = True
            if int(m.group(1)) < 1:
                errors.append("page %r: PDF pages count from 1" % part)
            continue
        m = _PAGES_RE.match(part)
        if m:
            has_locator = True
            lo, hi = int(m.group(1)), int(m.group(2))
            if lo < 1 or hi <= lo:
                errors.append("page range %r must run from a lower page to a higher one" % part)
            continue
        if part in BARE_PARTS:
            has_locator = has_locator or part in SECTION_PARTS
            continue
        m = _LABEL_RE.match(part)
        if m:
            if m.group(1) in SECTION_PARTS:
                has_locator = True
            continue
        errors.append("reference part %r is not p. N, pp. N-M, Abstract, or one of %s followed by a label"
                      % (part, ", ".join(LABEL_KEYWORDS)))
    if not errors and not has_locator:
        errors.append("reference %r has no page or section" % group)
    return errors


def check_assumption_source(group):
    """Validates an assumption's parenthesized group: a reference, `reader's inference`, or
    `reader's inference, <reference>`."""
    if group == READERS_INFERENCE:
        return []
    prefix = READERS_INFERENCE + ","
    if group.startswith(prefix):
        return check_reference(group[len(prefix):].strip())
    return check_reference(group)
