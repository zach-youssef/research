# Paper intake

How papers get into the repo: who picks them, where the PDFs live, and how to read big ones.

## Choosing papers

The user picks the papers that are read:
- they supply arXiv ids, URLs or local PDFs; or
- they ask for a search, and pick from the candidates it lists.

The one exception (user, 2026-11-29): any agent on research work that needs information the
KB lacks gets it read rather than carrying on with a gap in its understanding. It nominates the
papers likely to fill the gap in its report, or asks mid-task when the answer could change its
work, and waits on the parts of its task that depend on the answer. The supervisor checks the KB
and queues a reader without asking the user for up to 3 nominations per task; a chain of pulls
(a pulled paper's reader nominating more, and so on) also totals at most 3 papers, counted from
the task's first pull. Only open-access copies
are fetched (arXiv, open proceedings, the authors' pages). Nominations past the cap, or with no
open-access copy, go to the user as a choice.

Otherwise agents never fetch or read papers nobody picked, and the nominating worker never
fetches papers itself. A reader lists papers its note can't be right without (the definition
or baseline it relies on) under "Papers to pull", which follow the rule above. Its general
"papers worth reading next" go to the user to choose from; it doesn't fetch them. Before reading a paper, check
`kb/INDEX.md`: a paper already in the KB is re-read only when asked, and a re-read keeps its
claim ids (`docs/knowledge-base.md`).

## Storing PDFs

PDFs are **never committed**: their licenses vary and they are large. They live git-ignored in
the **main checkout**, not a worktree, because worktrees are removed after a merge:
```
<main>/papers/<id>/paper.pdf     the PDF that was read
<main>/papers/<id>/pages/pN.txt  per-page text (N counts PDF pages from 1)
<main>/papers/<id>/pages/pN.png  page renders, made on request
```
`<main>` is the main checkout, found from any worktree as the parent of
`git rev-parse --path-format=absolute --git-common-dir`; tools resolve it that way and never
hard-code a path. Wherever the docs write `papers/<id>/…` (in `pdf_sha256`, in the fetch tool),
they mean `<main>/papers/<id>/…`, even when run from a worktree.
Supplementary material goes next to it (`supp.pdf`, …). The note's `pdf_sha256` is the SHA-256
of `paper.pdf` (`shasum -a 256`), so a later reader or reviewer can tell it has the same file;
when re-fetching gives a different hash, the paper changed version, and the note says which
version it describes.

## Fetching

`tools/fetch_paper.py` (not written yet) will:
- take an arXiv id, a URL or a local PDF; download (or copy) it to `papers/<id>/paper.pdf` and
  record `pdf_sha256`;
- look up arXiv metadata through the export.arxiv.org API, with the User-Agent
  `research-kb-reader/0.1` and at least 3 s between calls, as arXiv's API terms ask. Never put
  the user's name, email or other identity in a request's headers or URL;
- scaffold the note with `kb.py new paper` and fill in the frontmatter;
- with `--search "<query>"`, list candidates (id, year, title, authors) and download nothing.

Until it exists, download by hand into the layout above and fill the frontmatter from the
paper's landing page (its `citation_title`, `citation_author` and `citation_date` meta tags
are the quickest read). Prefer the arXiv or the authors' version when the publisher's is
paywalled, and record which one was read in `url`. Requests made by hand follow the same rules:
use `curl -L -A research-kb-reader/0.1` (a fetch tool that can't set the User-Agent is fine as
long as nothing identifying is added), no identity, and 3 s between calls to arXiv.
- Query the export API over **https** (`https://export.arxiv.org/api/query?id_list=<id>`): plain
  http returned nothing. `-L` follows arXiv's redirects.
- Compare the API's title with the title printed on the PDF; versions get retitled. The note's
  `title` is the printed one, and a mismatch means the metadata may describe another version.
- **OpenReview** answers curl with 403 (a browser challenge). Take the paper from arXiv or the
  authors' page instead; if only OpenReview has it, that's a choice for the user.

## Reading

- **Read tool first.** Read the PDF with the `pages` parameter, at most 20 pages per call, so
  figures, tables and equations are seen as printed. Read renders PDFs with poppler
  (`pdftoppm`), which is installed (2026-11-21). Read needs poppler: if `pdftoppm` is missing,
  run `brew install poppler`.
- **Page counts.** Trust the renderer's count (Read's, or `pdfinfo`'s): `file` reports wrong
  counts (it said 8 pages for a 34-page PDF), and `mdls`'s `kMDItemNumberOfPages` can be `(null)`.
  Front matter (title page, roman-numbered pages) shifts the printed page numbers from the PDF's:
  cite PDF pages, as `docs/knowledge-base.md` ("Claims") requires.
- **Big, scanned or broken PDFs.** When Read can't take the PDF (the 117 MB 3DGS PDF was too
  big), or a page has no text layer, or a page looks short (a broken xref can make Read drop a
  page column), use poppler directly: `pdftotext -f N -l N` for a page's text and
  `pdftoppm -r <dpi> -png` for renders. `pdftoppm` zero-pads the page number to the count's
  digits (`p-01.png` for a 10–99 page PDF, `p-001.png` for 100–999), so rename them to
  `pages/pN.png`. Keep the text under `pages/pN.txt`. Read the PNGs to see the page, and
  Grep the text to find where something is said. `pdftotext` scrambles table columns (and
  `-layout` garbles two-column tables) and renders check and cross marks as `3` and `7`: read
  tables from the PNGs. Check equations and numbers against the page image before writing
  them into a note. (`tools/pdf_pages.swift` was dropped: poppler covers it.)
- **Small labels in charts** that are drawn as graphics (no text layer) are unreadable at the
  normal render size: render the page at 4× and crop the region with
  `sips -c <height> <width> --cropOffset <y> <x> in.png --out crop.png` (macOS `sips` takes the
  offset Y first, then X). Crops are working files: keep them under `papers/<id>/pages/`, never
  commit them.
- Read appendices and the supplementary material the brief points to; the reader's report says
  what it didn't read.

### Web sources

Some sources are web pages, not papers (a launch post, a project page). Save the HTML and its
extracted text under `papers/<id>/` (for example `launch.html`, `launch.txt`), leave
`pdf_sha256` empty, and record in a comment at the top of the note which pages were read and
when they were fetched. Pages built with site generators often hide text from a plain text
dump:
- Framer sites keep collapsed content (FAQ answers, tabs) in the page's embedded JSON as text
  nodes; extract those too.
- Chart point labels are often only in SVG `<title>` elements or `aria-label` attributes.

How such a note numbers its sections for claim references is in `docs/knowledge-base.md`
("Claims").

## Licensing

- Notes paraphrase. Quote only short passages where the exact wording matters, in double
  quotes with a page reference.
- Don't commit figures, tables or page images from papers, even cropped. Committed figures are
  produced by our own experiments (`docs/experiments.md`).
- Code from a paper's repository is used under its license; an experiment that vendors any
  records the URL, commit and license in its `plan.md` method.
