# research

A knowledge base of research-paper notes (`kb/`), experiments that test their claims
(`experiments/`), and the stdlib-only Python tools that check and search them (`tools/`).

Read the docs for the area you touch:

- [docs/knowledge-base.md](docs/knowledge-base.md): before writing or changing a note, searching
  the KB, or changing `tools/kb`. Note format, ids, claims, links, generated blocks, `INDEX.md`,
  area pages, primers, and the search order (an area's primer and page before its notes).
- [docs/intake.md](docs/intake.md): before fetching or reading a paper. Who picks papers, where
  PDFs live, reading big PDFs, licensing.
- [docs/recent-work-scan.md](docs/recent-work-scan.md): before checking for new papers the KB
  doesn't cover. The saved searches and arXiv queries, and the scan log.
- [docs/experiments.md](docs/experiments.md): before proposing, running or reviewing an
  experiment. Layout, `plan.md`, `results.json` (and its `eval` block), comparisons with
  published numbers, reproducibility, running on TheaterPC (Windows, CUDA), budgets, the GPU
  slot.
- [docs/pc-launcher.md](docs/pc-launcher.md): before starting a long run on TheaterPC, or
  changing `tools/pc`. The scheduled-task launcher that keeps runs alive through ssh drops and
  reboots: queueing a job, resumable jobs, status and logs, the user's one-time setup.
- [docs/data-sources.md](docs/data-sources.md): before downloading or using third-party data
  (replays, videos, datasets). Each source's licence and terms, and its verdict.
- [lib/gthbaselines/README.md](lib/gthbaselines/README.md): before changing the baseline
  policies for the harness's evaluation runner (GPL adapters such as JOWA), their pinned venv or
  `check.sh`, the check every commit touching them runs.
- [lib/gthrun/README.md](lib/gthrun/README.md): before writing an experiment's run machinery
  (shards, memory caps, resumable loaders, measuring settings, profiling, the results writer)
  or changing `lib/gthrun`, its pinned venv or `check.sh`.

Templates for new notes, plans and results are in `templates/`; `kb/papers/_example.md` is a
filled-in note.

Rules that apply everywhere:

- Never commit PDFs, page renders or figures from papers; PDFs live in the main checkout's
  git-ignored `papers/<id>/`.
- `kb/INDEX.md`, the area pages `kb/areas/*.md` and the notes' `Experiments` blocks are
  generated: run `kb.py index`, never edit them by hand, and resolve rebase conflicts in them by
  regenerating.
- Claim and assumption ids (`<paper id>#C<n>`, `#A<n>`) are never renumbered, reused or deleted
  once on `main`.
- Branches: `paper-<id>` (or `papers-<topic>`) for notes, `exp-<slug>` for experiments.
- Tools target Python 3.9 (the system `python3`) with the standard library only; experiments,
  `lib/gthbaselines` and `lib/gthrun` pin their own dependencies.

Check and index with `python3 kb.py check` and `python3 kb.py index` (docs/knowledge-base.md,
"Tools"); CI runs both. Open items: `tools/fetch_paper.py` and `tools/lab` are
not written yet.
