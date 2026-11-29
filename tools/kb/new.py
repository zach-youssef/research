"""`kb.py new`: scaffolds a paper note, an experiment plan or an area primer from templates/."""

import datetime
import os

from .model import AREAS, AREA_SLUGS, EXPERIMENT_ID_RE, PAPER_ID_RE
from .repo import EXPERIMENTS_DIR, PAPERS_DIR, PRIMERS_DIR, TEMPLATES_DIR, read_text


class NewError(Exception):
    pass


def _fill_id(template, new_id):
    lines = template.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("id: "):
            lines[i] = "id: " + new_id
            break
    else:
        raise NewError("the template has no `id:` line")
    return "\n".join(lines)


def _write_new(path, text):
    if os.path.exists(path):
        raise NewError("%s already exists" % path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def new_paper(root, paper_id):
    """Writes kb/papers/<id>.md; returns its path relative to the root."""
    if not PAPER_ID_RE.match(paper_id) or paper_id.startswith("_"):
        raise NewError("%r is not a paper id <firstauthor><year><keyword> (lowercase ASCII)" % paper_id)
    rel = os.path.join(PAPERS_DIR, paper_id + ".md")
    text = _fill_id(read_text(os.path.join(root, TEMPLATES_DIR, "paper-note.md")), paper_id)
    _write_new(os.path.join(root, rel), text)
    return rel


def new_experiment(root, slug, today=None):
    """Writes experiments/<today>-<slug>/plan.md; returns its path relative to the root."""
    today = today or datetime.date.today().isoformat()
    exp_id = "%s-%s" % (today, slug)
    if not EXPERIMENT_ID_RE.match(exp_id):
        raise NewError("%r is not a slug (lowercase kebab-case)" % slug)
    rel = os.path.join(EXPERIMENTS_DIR, exp_id, "plan.md")
    if os.path.exists(os.path.join(root, EXPERIMENTS_DIR, exp_id)):
        raise NewError("%s already exists" % os.path.join(EXPERIMENTS_DIR, exp_id))
    text = _fill_id(read_text(os.path.join(root, TEMPLATES_DIR, "experiment-plan.md")), exp_id)
    _write_new(os.path.join(root, rel), text)
    return rel


def new_primer(root, slug, today=None):
    """Writes kb/primers/<area>.md (without its written-against block, which `kb.py stamp`
    adds); returns its path relative to the root."""
    if slug not in AREA_SLUGS:
        raise NewError("%r is not an area slug (docs/knowledge-base.md, Research areas)" % slug)
    rel = os.path.join(PRIMERS_DIR, slug + ".md")
    text = _fill_id(read_text(os.path.join(root, TEMPLATES_DIR, "primer.md")), slug)
    name = dict(AREAS)[slug]
    text = text.replace("<area name>", name).replace("<YYYY-MM-DD>", today or datetime.date.today().isoformat())
    _write_new(os.path.join(root, rel), text)
    return rel
