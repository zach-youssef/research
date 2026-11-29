"""`kb.py show`: a note's or topic's frontmatter, outline, claims and backlinks, without the
body."""

from .model import join_items


def backlinks(repo, target_id):
    """[(path, line, text)] of links to `target_id` (any of its items) from notes, topics and
    primers, and plans whose claims or assumptions name it."""
    out = []
    docs = ([repo.notes[k] for k in sorted(repo.notes)] + [repo.topics[k] for k in sorted(repo.topics)]
            + [repo.primers[k] for k in sorted(repo.primers)])
    for doc in docs:
        if getattr(doc, "is_example", False) or doc.id == target_id:
            continue
        for n, target, paper, _, _ in doc.links:
            if paper == target_id:
                out.append((doc.path, n, "[[%s]]" % target))
    for exp_id in sorted(repo.experiments):
        plan = repo.experiments[exp_id].plan
        if plan is None:
            continue
        for key in ("claims", "assumptions"):
            for item in plan.list_value(key):
                if item.split("#")[0] == target_id:
                    out.append((plan.path, plan.fm.lines.get(key, 0), item))
    return out


def show(repo, doc_id):
    """The lines to print, or None when there is no note or topic `doc_id`."""
    doc_id = doc_id.split("#")[0]
    doc = repo.note(doc_id) or repo.topics.get(doc_id)
    if doc is None:
        return None
    lines = [doc.path, ""]
    for i in range(doc.fm.end):
        lines.append(doc.lines[i])
    lines.append("")
    lines.append("Outline:")
    if doc.title_line:
        lines.append("  L%d # %s" % (doc.title_line, doc.title))
    in_fence = False
    for i, text in enumerate(doc.lines):
        if i < doc.fm.end:
            continue
        if text.lstrip().startswith("```"):
            in_fence = not in_fence  # a heading inside a code example isn't one
            continue
        if not in_fence and (text.startswith("## ") or text.startswith("### ")):
            lines.append("  L%d %s" % (i + 1, text))
    claims = getattr(doc, "claim_order", None)
    if claims is not None:
        lines.append("")
        lines.append("Claims:")
        joined = dict(join_items(doc.section("Claims").content())) if doc.section("Claims") else {}
        for num in claims:
            c = doc.claims[num]
            lines.append("  L%d %s" % (c.line, joined.get(c.line, doc.lines[c.line - 1]).strip()))
        if not claims:
            lines.append("  none")
    lines.append("")
    lines.append("Backlinks:")
    links = backlinks(repo, doc_id)
    for path, n, what in links:
        lines.append("  %s:%d %s" % (path, n, what))
    if not links:
        lines.append("  none")
    return lines
