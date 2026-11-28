"""Topics' `### Compatibility:` blocks (docs/knowledge-base.md, "Combining claims")."""

import re

from .model import LINK_RE, split_full_id

HEADING = "### Compatibility:"
CLAIMS_HEADER = ("Claim", "Assumptions")
GAPS_HEADER = ("Pair", "Status", "Gap", "What would close it")
GAP_STATUSES = ("conflicts", "unverified")
CLOSING_KINDS = ("experiment:", "paper:", "assume:")
ASSUME_RE = re.compile(r"^- (S[0-9]+): \S")
LINK_CELL_RE = re.compile(r"^\[\[([a-z0-9_]+#[CA][0-9]+)\]\]$")
ASSUME_CLOSE_RE = re.compile(r"^assume: (S[0-9]+)\b")


def split_row(text):
    """Cells of a `| a | b |` table row, with `\\|` kept inside a cell."""
    s = text.strip()
    if not (s.startswith("|") and s.endswith("|")):
        return None
    cells = re.split(r"(?<!\\)\|", s[1:-1])
    return [c.strip() for c in cells]


def _is_separator(cells):
    return cells is not None and all(re.match(r"^:?-+:?$", c) for c in cells)


def blocks(topic):
    """[(heading line, [(line, text)])] for each compatibility block, up to the next
    `##` or `###` heading."""
    out = []
    current = None
    for i in range(topic.fm.end, len(topic.lines)):
        text = topic.lines[i]
        if text.startswith("## ") or text.startswith("### "):
            current = None
            if text.startswith(HEADING):
                current = (i + 1, [])
                out.append(current)
            continue
        if current is not None:
            current[1].append((i + 1, text))
    return out


def _tables(lines):
    """[(header cells, header line, [(line, cells)])] for the tables in `lines`."""
    tables = []
    i = 0
    while i < len(lines):
        n, text = lines[i]
        cells = split_row(text)
        if cells is not None and i + 1 < len(lines) and _is_separator(split_row(lines[i + 1][1])):
            rows = []
            j = i + 2
            while j < len(lines) and split_row(lines[j][1]) is not None:
                rows.append((lines[j][0], split_row(lines[j][1])))
                j += 1
            tables.append((tuple(cells), n, rows))
            i = j
            continue
        i += 1
    return tables


def _member(text):
    """A union or pair member: `S3` or a full assumption id from `[[...]]`."""
    t = text.strip()
    if re.match(r"^S[0-9]+$", t):
        return t
    m = LINK_CELL_RE.match(t)
    return m.group(1) if m else None


def _source(member):
    return "Assume" if member.startswith("S") else member.split("#")[0]


def check_compatibility(ck, topic):
    for heading_line, lines in blocks(topic):
        _check_block(ck, topic.path, heading_line, lines)


def _check_block(ck, path, heading_line, lines):
    def err(n, message):
        ck.error(path, n, "compatibility: %s" % message)

    # 1. Assume.
    assume = []
    in_assume = False
    has_assume = False
    for n, text in lines:
        if text.strip() == "Assume:":
            has_assume = True
            in_assume = True
            continue
        if in_assume:
            m = ASSUME_RE.match(text)
            if m:
                if m.group(1) in assume:
                    err(n, "duplicate Assume entry %s" % m.group(1))
                assume.append(m.group(1))
                continue
            if text.strip() == "":
                if assume:
                    in_assume = False
                continue
            in_assume = False
    if not has_assume:
        err(heading_line, "needs an `Assume:` list (the target setting's conditions)")
    tables = _tables(lines)
    claims_tables = [t for t in tables if t[0] == CLAIMS_HEADER]
    gaps_tables = [t for t in tables if t[0] == GAPS_HEADER]
    if len(claims_tables) != 1:
        err(heading_line, "needs one `| Claim | Assumptions |` table")
        return
    # 2. Claims.
    table_assumptions = []
    not_read_claims = set()
    claims_in_table = set()
    for n, cells in claims_tables[0][2]:
        if len(cells) != 2:
            err(n, "a Claims row has two cells")
            continue
        m = LINK_CELL_RE.match(cells[0])
        parts = split_full_id(m.group(1)) if m else None
        if parts is None or parts[1] != "C":
            err(n, "the Claim cell must be one claim link [[id#C<n>]]")
            continue
        claim_id = m.group(1)
        claims_in_table.add(claim_id)
        note, claim = ck.lookup(claim_id)
        if note is None:
            continue  # the link check reports it
        listed = cells[1]
        if note.assumptions_not_read():
            expected = "not read yet"
            if listed != expected:
                err(n, "%s's note says `- not read yet` under Assumptions; the cell is `not read yet`"
                    % claim_id)
            not_read_claims.add(claim_id)
            continue
        if listed == "none":
            got = []
        else:
            got = []
            for item in [x.strip() for x in listed.split(",")]:
                mm = LINK_CELL_RE.match(item)
                if not mm:
                    err(n, "assumption cell item %r is not an [[id#A<n>]] link" % item)
                    continue
                got.append(mm.group(1))
        want = ["%s#A%d" % (note.id, a) for a in (claim.assumptions or [])]
        if sorted(got) != sorted(want):
            err(n, "%s's assumptions are %s in its note, not %s" % (
                claim_id, ", ".join(want) or "none", ", ".join(got) or "none"))
        table_assumptions.extend(got)
    # 3. Union.
    union_lines = [(n, t) for n, t in lines if t.startswith("Union:")]
    if len(union_lines) != 1:
        err(heading_line, "needs one `Union:` line")
        return
    n, text = union_lines[0]
    union = []
    for item in [x.strip() for x in text[len("Union:"):].split(",") if x.strip()]:
        m = _member(item)
        if m is None:
            err(n, "union item %r is neither an Assume id nor an [[id#A<n>]] link" % item)
            continue
        union.append(m)
    expected = set(table_assumptions) | set(assume)
    if set(union) != expected:
        missing = sorted(expected - set(union))
        extra = sorted(set(union) - expected)
        detail = []
        if missing:
            detail.append("missing %s" % ", ".join(missing))
        if extra:
            detail.append("not in the table or Assume: %s" % ", ".join(extra))
        err(n, "the union must be the table's assumptions plus the Assume entries (%s)" % "; ".join(detail))
    # 4. Gaps.
    gaps_none = any(t.strip() == "Gaps: none" for _, t in lines)
    if gaps_none:
        if gaps_tables:
            err(heading_line, "`Gaps: none` with a gaps table")
        for claim_id in sorted(not_read_claims):
            err(heading_line, "`Gaps: none`, but %s is not read yet and needs a `[[%s]] / all` row"
                % (claim_id, claim_id))
        return
    if len(gaps_tables) != 1:
        err(heading_line, "needs `Gaps: none` or one `| Pair | Status | Gap | What would close it |` table")
        return
    union_set = set(union)
    gaps_line, gap_rows = gaps_tables[0][1], gaps_tables[0][2]
    if not gap_rows:
        err(gaps_line, "the gaps table has no rows; write `Gaps: none` instead")
    all_rows = set()
    for n, cells in gap_rows:
        if len(cells) != 4:
            err(n, "a Gaps row has four cells")
            continue
        pair = [x.strip() for x in cells[0].split(" / ")]
        if len(pair) != 2:
            err(n, "the Pair cell must be `<a> / <b>`")
        elif pair[1] == "all":
            m = LINK_CELL_RE.match(pair[0])
            if not m or m.group(1) not in not_read_claims:
                err(n, "`<claim> / all` names a claim of the table whose assumptions are not read yet")
            else:
                all_rows.add(m.group(1))
                if cells[1] != "unverified":
                    err(n, "a `<claim> / all` row's status is unverified")
        else:
            members = [_member(x) for x in pair]
            for raw, m in zip(pair, members):
                if m is None or m not in union_set:
                    err(n, "pair member %s is not in the union" % raw)
            if None not in members and _source(members[0]) == _source(members[1]):
                err(n, "a pair's members come from different sources (two papers, or a paper and Assume)")
        if cells[1] not in GAP_STATUSES:
            err(n, "status %r is not conflicts or unverified" % cells[1])
        closing = cells[3]
        if not closing.startswith(CLOSING_KINDS):
            err(n, "`What would close it` starts with experiment:, paper: or assume:")
        elif closing.startswith("assume:"):
            m = ASSUME_CLOSE_RE.match(closing)
            if not m or m.group(1) not in assume:
                err(n, "`assume:` names an entry of the block's Assume list")
    for claim_id in sorted(not_read_claims - all_rows):
        err(gaps_line, "%s is not read yet and needs a `[[%s]] / all` row (status unverified)"
            % (claim_id, claim_id))


__all__ = ["check_compatibility", "blocks", "split_row", "LINK_RE"]
