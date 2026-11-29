"""`kb.py browse`: one self-contained HTML page for reading the knowledge base on a phone.

Everything is rendered here, in Python, so the page reads without JavaScript; the inline script
only filters, searches, opens the paper a link points to and shows a glossary term's meaning
on tap (on hover, the `<abbr title>` shows it without the script). Nothing in the page loads
from the network: the only URLs in it are the notes' own `url` values. The output depends only
on the tree (no dates, no git state), so the same tree gives the same bytes.
"""

import html
import re

from . import glossary
from .index import UNKNOWN_AREA, has_results, plan_claims, tldr_text, verdict_of
from .model import AREAS, AREA_SLUGS, LINK_TARGET_RE, NONE, NOT_READ, STATUSES, join_items

# Inline markup the page renders: `code` and [[links]]; everything else is escaped text.
_INLINE_RE = re.compile(r"`([^`]*)`|\[\[([^\[\]]*)\]\]")


def esc(text):
    return html.escape(text, quote=True)


def _str(value):
    if isinstance(value, list):
        return ", ".join(value)
    return value if isinstance(value, str) else ""


def _list(value):
    if isinstance(value, list):
        return value
    return [value] if isinstance(value, str) and value else []


def paper_anchor(paper_id):
    return "p-" + paper_id


def item_anchor(paper_id, label):
    """The anchor of a claim (`C2`) or assumption (`A1`) of a paper."""
    return "%s-%s" % ("c" if label[0] == "C" else "a", paper_id) + "-" + label


def experiment_anchor(exp_id):
    return "e-" + exp_id


class Page:
    """Renders one repository; `repo` is a loaded kb.repo.Repo."""

    def __init__(self, repo):
        self.repo = repo
        self.papers = repo.papers()
        self.ids = {n.id for n in self.papers}
        self.glossary = glossary.load(repo.root)
        # full claim id -> [(experiment id, verdict or None when it has no results yet)]
        self.tests = {}
        for exp_id in sorted(repo.experiments):
            exp = repo.experiments[exp_id]
            for c in plan_claims(exp):
                v = verdict_of(exp, c) if has_results(exp) else None
                self.tests.setdefault(c, []).append((exp_id, v))

    # Text ------------------------------------------------------------------------------

    def link(self, target, label=None):
        """An in-page link to a note, claim or assumption, or the escaped text when the target
        isn't in the KB (check rejects that, but the page still renders)."""
        label = esc(target if label is None else label)
        m = LINK_TARGET_RE.match(target)
        if not m or m.group(1) not in self.ids:
            return label
        note = self.repo.note(m.group(1))
        if m.group(2):
            num = int(m.group(3))
            table = note.claims if m.group(2) == "C" else note.assumptions
            if num in table:
                return '<a href="#%s">%s</a>' % (esc(item_anchor(note.id, "%s%d" % (m.group(2), num))), label)
        return '<a href="#%s">%s</a>' % (esc(paper_anchor(note.id)), label)

    def matcher(self, note=None):
        """The glossary matcher for a note's text (None: the global entries), or None."""
        return self.glossary.matcher(note) if self.glossary is not None else None

    def gloss(self, text, matcher, seen):
        """Escaped plain text with each glossary name wrapped in <abbr>, the first time its
        entry occurs in the block (`seen` holds the entries already wrapped)."""
        if matcher is None:
            return esc(text)
        out = []
        pos = 0
        for start, end, entry in matcher.spans(text):
            if id(entry) in seen:
                continue
            seen.add(id(entry))
            out.append(esc(text[pos:start]))
            out.append('<abbr title="%s">%s</abbr>' % (esc(entry.meaning), esc(text[start:end])))
            pos = end
        out.append(esc(text[pos:]))
        return "".join(out)

    def inline(self, text, matcher=None, seen=None):
        """`code`, [[links]] and escaped text; with a glossary matcher, the text between them
        is glossed, sharing `seen` across the calls for one block."""
        seen = set() if seen is None else seen
        out = []
        pos = 0
        for m in _INLINE_RE.finditer(text):
            out.append(self.gloss(text[pos:m.start()], matcher, seen))
            if m.group(1) is not None:
                out.append("<code>%s</code>" % esc(m.group(1)))
            else:
                out.append(self.link(m.group(2)))
            pos = m.end()
        out.append(self.gloss(text[pos:], matcher, seen))
        return "".join(out)

    # Primers ---------------------------------------------------------------------------

    def primer_blocks(self, primer):
        """[(kind, text)] of a primer's prose: kind is "h" for a `##` heading, "li" for a list
        item (indented lines continue it), "p" for a paragraph. The title heading, HTML comments
        and the written-against block are left out."""
        end = (primer.basis_lines[0] - 1) if primer.basis_lines else len(primer.lines)
        blocks, comment = [], False
        for raw in primer.lines[primer.fm.end:end]:
            text = raw.strip()
            if comment or text.startswith("<!--"):
                comment = "-->" not in text
                continue
            if not text or text.startswith("# "):
                blocks.append(None)
            elif text.startswith("#"):
                blocks.append(("h", text.lstrip("#").strip()))
            elif text.startswith("- "):
                blocks.append(("li", text[2:]))
            elif blocks and blocks[-1] is not None and (raw[:1] == " " or blocks[-1][0] == "p"):
                blocks[-1] = (blocks[-1][0], blocks[-1][1] + " " + text)
            else:
                blocks.append(("p", text))
        return [b for b in blocks if b is not None]

    def primer_html(self, primer):
        """The primer as a collapsed block under its area's heading."""
        matcher, seen = self.matcher(), set()
        out, items = [], []

        def flush():
            if items:
                out.append("<ul>%s</ul>" % "".join("<li>%s</li>" % i for i in items))
                del items[:]

        for kind, text in self.primer_blocks(primer):
            if kind == "li":
                items.append(self.inline(text, matcher, seen))
                continue
            flush()
            tag = "h3" if kind == "h" else "p"
            out.append("<%s>%s</%s>" % (tag, self.inline(text, matcher, seen), tag))
        flush()
        title = primer.title or primer.id
        return ('<details class="primer" id="primer-%s"><summary><span class="title">%s</span>'
                '<span class="sub">The area in plain language; read it first.</span></summary>'
                '<div class="body">%s</div></details>' % (esc(primer.id), esc(title), "".join(out)))

    # Papers ----------------------------------------------------------------------------

    def groups(self):
        """[(slug, name, notes)] in AREAS order, empty areas left out, then the notes whose
        area is missing or unknown."""
        by_area = {slug: [] for slug in AREA_SLUGS}
        unknown = []
        for note in self.papers:
            area = note.fm.get("area")
            (by_area[area] if isinstance(area, str) and area in by_area else unknown).append(note)
        out = [(slug, name, by_area[slug]) for slug, name in AREAS if by_area[slug]]
        if unknown:
            out.append(("", UNKNOWN_AREA, unknown))
        return out

    def section_items(self, note, name):
        """(items, marker): the section's items with their `- ` removed, or ([], "none" or
        "not read yet") when it holds only that marker."""
        s = note.section(name)
        if s is None:
            return [], None
        content = s.content()
        if len(content) == 1 and content[0][1].strip() in (NONE, NOT_READ):
            return [], content[0][1].strip()[2:]
        return [t.strip()[2:] if t.strip().startswith("- ") else t.strip() for _, t in join_items(content)], None

    def claim_html(self, note, claim, kind):
        g, seen = self.matcher(note), set()
        anchor = item_anchor(note.id, claim.label)
        cls = "item withdrawn" if claim.withdrawn else "item"
        out = ['<li id="%s" class="%s"><a class="cid" href="#%s">%s</a> ' % (
            esc(anchor), cls, esc(anchor), esc(claim.label))]
        if claim.withdrawn:
            out.append('<span class="why">withdrawn: %s</span> ' % self.inline(claim.why or "", g, seen))
        text = self.inline(claim.text.strip(), g, seen)
        out.append('<span class="s">%s</span>' % text if kind == "C" else text)
        if kind == "C" and claim.assumptions is not None:
            refs = [self.link("%s#A%d" % (note.id, a), "A%d" % a) for a in claim.assumptions]
            out.append(' <span class="alist">[%s]</span>' % ", ".join(refs))
        if claim.ref:
            out.append(' <span class="ref">(%s)</span>' % esc(claim.ref))
        if kind == "C":
            chips = []
            for exp_id, verdict in self.tests.get("%s#%s" % (note.id, claim.label), []):
                chips.append('<a class="chip v-%s" href="#%s">%s: %s</a>' % (
                    esc(verdict or "planned"), esc(experiment_anchor(exp_id)), esc(exp_id),
                    esc(verdict or "planned")))
            if chips:
                out.append('<span class="tests">%s</span>' % " ".join(chips))
        out.append("</li>")
        return "".join(out)

    def items_html(self, note, name, kind, table, order):
        _, marker = self.section_items(note, name)
        if marker is not None or not order:
            return '<p class="muted">%s</p>' % esc(marker or "none")
        return '<ul class="items">%s</ul>' % "".join(self.claim_html(note, table[k], kind) for k in order)

    def paper_html(self, note):
        fm = note.fm
        title = _str(fm.get("title")) or note.title or note.id
        area, area2 = _str(fm.get("area")), _str(fm.get("area2"))
        tags = _list(fm.get("tags"))
        status = _str(fm.get("status"))
        attrs = 'id="%s" class="paper" data-area="%s" data-area2="%s" data-tags="%s" data-status="%s"' % (
            esc(paper_anchor(note.id)), esc(area), esc(area2), esc(" ".join(tags)), esc(status))
        names = dict(AREAS)
        meta = [esc(_str(fm.get("authors"))), esc(_str(fm.get("venue")))]
        url = _str(fm.get("url"))
        if url.startswith("https://") or url.startswith("http://"):
            meta.append('<a href="%s" rel="noreferrer">paper</a>' % esc(url))
        arxiv = _str(fm.get("arxiv"))
        if arxiv:
            meta.append("arXiv " + esc(arxiv))
        areas = [esc(names.get(area, area))] + ([esc(names.get(area2, area2))] if area2 else [])
        related, marker = self.section_items(note, "Related")
        rel_html = ('<ul class="related">%s</ul>' % "".join(
            "<li>%s</li>" % self.inline(r, self.matcher(note)) for r in related)
                    if related else '<p class="muted">%s</p>' % esc(marker or "none"))
        return "".join([
            "<details %s>" % attrs,
            '<summary><span class="title s">%s</span>' % self.inline(title),
            '<span class="sub"><span class="s">%s</span> · %s · <span class="st st-%s">%s</span></span></summary>' % (
                esc(note.id), esc(_str(fm.get("year"))), esc(status), esc(status)),
            '<div class="body">',
            '<p class="meta">%s</p>' % " · ".join(m for m in meta if m),
            '<p class="meta">%s</p>' % " / ".join(areas),
            '<p class="tags">%s</p>' % " ".join(
                '<button type="button" class="tag s" data-tag="%s">%s</button>' % (esc(t), esc(t)) for t in tags),
            "<h4>TL;DR</h4><p class=\"s\">%s</p>" % self.inline(tldr_text(note), self.matcher(note)),
            "<h4>Claims</h4>", self.items_html(note, "Claims", "C", note.claims, note.claim_order),
            "<h4>Assumptions</h4>",
            self.items_html(note, "Assumptions", "A", note.assumptions, note.assumption_order),
            "<h4>Related</h4>", rel_html,
            "</div></details>",
        ])

    # Experiments -----------------------------------------------------------------------

    def experiment_html(self, exp_id):
        exp = self.repo.experiments[exp_id]
        title = _str(exp.plan.fm.get("title")) if exp.plan is not None else ""
        sub = [esc(exp.status or "no plan")]
        if has_results(exp):
            sub.append("run " + esc(_str(exp.results.get("date"))))
            if exp.results.get("exploratory") is True:
                sub.append("exploratory")
        rows = []
        for c in plan_claims(exp):
            v = verdict_of(exp, c) if has_results(exp) else None
            label = v or ("no verdict" if has_results(exp) else "planned")
            rows.append('<li>%s <span class="chip v-%s">%s</span></li>' % (
                self.link(c), esc(v or "planned"), esc(label)))
        return "".join([
            '<div class="exp" id="%s">' % esc(experiment_anchor(exp_id)),
            '<div class="title">%s</div>' % esc(exp_id),
            '<div>%s</div>' % self.inline(title, self.matcher()) if title else "",
            '<div class="sub">%s</div>' % " · ".join(sub),
            '<ul class="items">%s</ul>' % "".join(rows) if rows else '<p class="muted">no claims</p>',
            "</div>",
        ])

    # Page ------------------------------------------------------------------------------

    def options(self, values_counts, all_label):
        out = ['<option value="">%s</option>' % esc(all_label)]
        for value, label, count in values_counts:
            out.append('<option value="%s">%s (%d)</option>' % (esc(value), esc(label), count))
        return "".join(out)

    def render(self):
        area_counts = {}
        tag_counts = {}
        status_counts = {}
        for n in self.papers:
            for a in (_str(n.fm.get("area")), _str(n.fm.get("area2"))):
                if a:
                    area_counts[a] = area_counts.get(a, 0) + 1
            for t in _list(n.fm.get("tags")):
                tag_counts[t] = tag_counts.get(t, 0) + 1
            s = _str(n.fm.get("status"))
            status_counts[s] = status_counts.get(s, 0) + 1
        areas = [(slug, name, area_counts[slug]) for slug, name in AREAS if slug in area_counts]
        tags = [(t, t, tag_counts[t]) for t in sorted(tag_counts)]
        statuses = [(s, s, status_counts[s]) for s in STATUSES if s in status_counts]
        statuses += [(s, s or "(none)", status_counts[s]) for s in sorted(status_counts) if s not in STATUSES]

        groups = []
        for slug, name, notes in self.groups():
            primer = self.repo.primers.get(slug) if slug else None
            groups.append('<section class="group" data-group="%s"><h2>%s <span class="count" data-total="%d">%d</span></h2>%s%s</section>' % (
                esc(slug), esc(name), len(notes), len(notes), self.primer_html(primer) if primer else "",
                "".join(self.paper_html(n) for n in notes)))
        exps = [self.experiment_html(e) for e in sorted(self.repo.experiments)]
        return TEMPLATE % {
            "css": CSS,
            "js": JS,
            "summary": "%d papers · %d experiments" % (len(self.papers), len(exps)),
            "areas": self.options(areas, "All areas"),
            "tags": self.options(tags, "All tags"),
            "statuses": self.options(statuses, "Any status"),
            "groups": "".join(groups),
            "experiments": "".join(exps) or '<p class="muted">none</p>',
        }


def render(repo):
    return Page(repo).render()


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Knowledge base</title>
<style>%(css)s</style>
</head>
<body>
<header>
<h1>Knowledge base</h1>
<p class="muted">%(summary)s · <a href="#experiments">experiments</a></p>
<div class="controls">
<input id="q" type="search" placeholder="Search id, title, TL;DR, tags, claims" autocomplete="off">
<select id="area" aria-label="Area">%(areas)s</select>
<label class="check"><input id="area2" type="checkbox" checked> incl. area2</label>
<select id="tag" aria-label="Tag">%(tags)s</select>
<select id="status" aria-label="Status">%(statuses)s</select>
<button id="reset" type="button">Reset</button>
</div>
<p id="shown" class="muted" aria-live="polite"></p>
</header>
<main>
%(groups)s
<section id="experiments"><h2>Experiments</h2>%(experiments)s</section>
</main>
<div id="gloss" role="tooltip" hidden></div>
<script>%(js)s</script>
</body>
</html>
"""

CSS = """
:root{--bg:#fff;--fg:#1b1b1f;--muted:#666a73;--line:#dcdde2;--card:#f5f6f8;--link:#1a5fb4;
--ok:#1e7b34;--bad:#b3261e;--mid:#946200;--chip:#e8e9ee}
@media (prefers-color-scheme: dark){:root{--bg:#141518;--fg:#e6e6ea;--muted:#9a9ea8;--line:#33353c;
--card:#1d1f24;--link:#8ab4f8;--ok:#6fcf86;--bad:#f28b82;--mid:#e0b552;--chip:#2a2d34}}
*{box-sizing:border-box}
body{margin:0 auto;max-width:860px;padding:12px 16px 48px;background:var(--bg);color:var(--fg);
font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;overflow-wrap:anywhere}
a{color:var(--link)}
h1{font-size:1.4em;margin:.2em 0}
h2{font-size:1.1em;margin:1.4em 0 .4em;border-bottom:1px solid var(--line);padding-bottom:.2em}
h4{margin:.8em 0 .2em;font-size:.9em;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
.muted,.sub,.ref,.meta{color:var(--muted)}
.controls{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.controls input[type=search]{grid-column:1/-1}
input,select,button{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);
border-radius:6px;padding:6px 8px;min-width:0}
.check{display:flex;align-items:center;gap:6px}
details.paper{border:1px solid var(--line);border-radius:8px;margin:6px 0;background:var(--card)}
details.paper[hidden]{display:none}
details.primer{border:1px solid var(--line);border-left:3px solid var(--link);border-radius:8px;margin:6px 0}
details.primer h3{font-size:1em;margin:.8em 0 .2em}
details.primer ul{margin:.2em 0;padding-left:1.1em}
summary{cursor:pointer;padding:8px 10px}
summary .title{display:block;font-weight:600}
summary .sub{display:block;font-size:.85em}
.body{padding:0 10px 10px}
.body p{margin:.3em 0}
.items,.related{margin:.2em 0;padding-left:1.1em}
.items li,.related li{margin:.3em 0}
.cid{font-weight:600;text-decoration:none;margin-right:2px}
.withdrawn{opacity:.6}
.why{font-style:italic}
.alist,.ref{font-size:.85em}
:target{outline:2px solid var(--link);outline-offset:2px;border-radius:4px}
.chip,.tag{display:inline-block;font-size:.8em;padding:1px 7px;border-radius:10px;background:var(--chip);
border:0;margin:2px 2px 0 0;text-decoration:none;color:var(--fg)}
.tag{cursor:pointer}
.tests{display:block}
.v-supports,.st-verified{color:var(--ok)}
.v-contradicts{color:var(--bad)}
.v-inconclusive{color:var(--mid)}
.st{font-weight:600}
.exp{border:1px solid var(--line);border-radius:8px;margin:6px 0;padding:8px 10px;background:var(--card)}
.exp .title{font-weight:600}
code{font-size:.9em;background:var(--chip);padding:0 3px;border-radius:3px}
section.group[hidden]{display:none}
abbr[title]{text-decoration:underline dotted;text-underline-offset:2px;cursor:help}
@media (hover:none){abbr[title]{cursor:pointer}}
#gloss{position:absolute;z-index:10;max-width:min(340px,calc(100vw - 24px));padding:6px 9px;
background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px;
box-shadow:0 2px 8px rgba(0,0,0,.25);font-size:.9em}
#gloss[hidden]{display:none}
"""

JS = """
(function(){
var q=document.getElementById('q'),area=document.getElementById('area'),area2=document.getElementById('area2'),
tag=document.getElementById('tag'),status=document.getElementById('status'),shown=document.getElementById('shown');
var papers=Array.prototype.slice.call(document.querySelectorAll('details.paper'));
// The search text: id, title, TL;DR, tags and claim text (the elements marked .s).
papers.forEach(function(p){p.s=Array.prototype.map.call(p.querySelectorAll('.s'),function(e){return e.textContent;}).join(' ').toLowerCase().replace(/\\s+/g,' ');});
var groups=Array.prototype.slice.call(document.querySelectorAll('section.group'));
function apply(){
  var terms=q.value.toLowerCase().split(/\\s+/).filter(Boolean),a=area.value,t=tag.value,s=status.value,n=0;
  var filtered=terms.length||a||t||s;
  papers.forEach(function(p){
    var ok=(!a||p.dataset.area===a||(area2.checked&&p.dataset.area2===a))&&
      (!t||(' '+p.dataset.tags+' ').indexOf(' '+t+' ')>=0)&&(!s||p.dataset.status===s)&&
      terms.every(function(w){return p.s.indexOf(w)>=0;});
    p.hidden=!ok;if(ok)n++;
  });
  groups.forEach(function(g){
    var c=g.querySelector('.count'),k=g.querySelectorAll('details.paper:not([hidden])').length;
    g.hidden=k===0;c.textContent=filtered?k+' / '+c.dataset.total:c.dataset.total;
  });
  shown.textContent=filtered?n+' of '+papers.length+' papers match':'';
  hideGloss();
}
function reset(){q.value='';area.value='';tag.value='';status.value='';area2.checked=true;apply();}
function dec(h){try{return decodeURIComponent(h);}catch(e){return h;}}
function reveal(id){
  var el=id&&document.getElementById(id);if(!el)return;
  var p=el.closest('details.paper');
  if(p&&p.hidden)reset();
  if(p)p.open=true;
  el.scrollIntoView({block:'start'});
}
[q,area,area2,tag,status].forEach(function(e){e.addEventListener('input',apply);e.addEventListener('change',apply);});
document.getElementById('reset').addEventListener('click',reset);
// Glossary: a tap or click shows the meaning under the term. iOS Safari sends a tap on a
// term to this document listener only because of its cursor:pointer (the CSS above).
var gloss=document.getElementById('gloss'),glossFor=null;
function hideGloss(){gloss.hidden=true;glossFor=null;}
function showGloss(t){
  if(glossFor===t){hideGloss();return;}
  gloss.textContent='';var b=document.createElement('b');b.textContent=t.textContent;
  gloss.appendChild(b);gloss.appendChild(document.createTextNode(': '+t.title));
  gloss.hidden=false;glossFor=t;
  var r=t.getBoundingClientRect(),w=gloss.offsetWidth,max=document.documentElement.clientWidth-w-12;
  gloss.style.left=Math.max(12,Math.min(r.left+window.scrollX,max+window.scrollX))+'px';
  gloss.style.top=(r.bottom+window.scrollY+4)+'px';
}
document.addEventListener('keydown',function(e){if(e.key==='Escape')hideGloss();});
Array.prototype.forEach.call(document.querySelectorAll('details.paper,details.primer'),function(p){p.addEventListener('toggle',function(){if(!p.open&&glossFor&&p.contains(glossFor))hideGloss();});});
document.addEventListener('click',function(e){
  var g=e.target.closest('abbr[title]');
  if(g){e.preventDefault();showGloss(g);return;}
  if(!e.target.closest('#gloss'))hideGloss();
  var b=e.target.closest('button.tag');
  if(b){tag.value=b.dataset.tag;apply();return;}
  var a=e.target.closest('a[href^="#"]');
  if(a)setTimeout(function(){reveal(dec(a.getAttribute('href').slice(1)));},0);
});
window.addEventListener('hashchange',function(){reveal(dec(location.hash.slice(1)));});
apply();
if(location.hash)reveal(dec(location.hash.slice(1)));
})();
"""
