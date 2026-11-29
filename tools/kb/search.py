"""`kb.py search`: lines of notes, topics and primers that contain every query term."""

DEFAULT_LIMIT = 20
SNIPPET = 160


def _matches_filters(doc, tag, status):
    if tag is not None:
        tags = doc.fm.get("tags", [])
        if not isinstance(tags, list) or tag not in tags:
            return False
    if status is not None and doc.fm.get("status") != status:
        return False
    return True


def _snippet(text, first_term):
    text = text.strip()
    if len(text) <= SNIPPET:
        return text
    at = max(0, text.lower().find(first_term) - SNIPPET // 4)
    out = text[at:at + SNIPPET]
    return ("..." if at else "") + out + "..."


def search(repo, query, tag=None, status=None, limit=DEFAULT_LIMIT):
    """[(id, section, line, snippet)] in id then line order, at most `limit` (None for all).
    The section is the nearest `##` or `###` heading above the line; frontmatter lines are
    under `frontmatter`, the title under `title`."""
    terms = [t.lower() for t in query.split() if t]
    if not terms:
        return []
    docs = (repo.papers() + [repo.topics[k] for k in sorted(repo.topics)]
            + [repo.primers[k] for k in sorted(repo.primers)])
    out = []
    for doc in docs:
        if not _matches_filters(doc, tag, status):
            continue
        heading = ""
        in_fence = False
        for i, text in enumerate(doc.lines):
            n = i + 1
            if text.startswith("```"):
                in_fence = not in_fence
            if not in_fence and n > doc.fm.end and (text.startswith("## ") or text.startswith("### ")):
                heading = text.split(" ", 1)[1].strip()
            low = text.lower()
            if not all(t in low for t in terms):
                continue
            if n <= doc.fm.end:
                name = "frontmatter"
            elif n == doc.title_line:
                name = "title"
            else:
                name = heading
            out.append((doc.id, name, n, _snippet(text, terms[0])))
            if limit is not None and len(out) >= limit:
                return out
    return out


def format_hit(hit):
    doc_id, section, line, snippet = hit
    return "%s §%s L%d: %s" % (doc_id, section, line, snippet)
