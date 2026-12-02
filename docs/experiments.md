# Experiments

An experiment tests claims recorded in the knowledge base (`docs/knowledge-base.md`). Its plan,
including the success criterion, is approved by the user before anything runs, and its results
record a verdict for every claim it tests.

## Lifecycle

1. **Propose:** write `plan.md` only (no code, no runs, no downloads), with `status: proposed`
   and `approved:` empty.
2. **Approve:** the user approves the plan, or asks for changes. The first commit after that
   fills `approved:`, sets `status: approved`, and makes only the changes the user asked for.
   From then on the hypothesis, claims, assumptions, criteria, tolerances and metrics don't
   change.
3. **Run:** implement in `src/`, with the correctness checks that apply (below), commit, then
   run from the clean tree.
4. **Record:** write `results.json` and `results.md` from the run's output, set
   `status: done`, set `status: verified` on the `read` paper notes that gain a
   qualifying latest verdict from a non-exploratory run (the rule is in `docs/knowledge-base.md`,
   "Statuses"), and run `kb.py index` so the tested notes' `Experiments` blocks list the
   result.

A plan that won't be run is set to `status: abandoned`, with the reason under `## Method`, and
stays in the repo.

## Layout

```
experiments/<YYYY-MM-DD>-<slug>/
  plan.md            the approved plan (format below)
  src/               the experiment's code
  src/checks/        correctness checks, run by run.sh before anything else (below)
  run.sh             entry point: ./run.sh (full run) and ./run.sh --smoke
  requirements.txt   pinned dependencies, one name==version per line (may be empty)
  results.json       machine-readable results (schema below)
  results.md         the human summary of results.json
  figures/           PNGs made by the run, at most 500 KB each
  eval/              gth evaluate's outputs the results rest on (below, "The eval block")
runs/<experiment>/   git-ignored: .venv/, logs/, smoke/, large outputs
experiments/_reference/  reference data shared by experiments, such as published scores (below)
```

The experiment id is the directory name: the date the plan was proposed, then a lowercase
kebab-case slug (`2026-11-02-jittered-grid`). Its branch is `exp-<slug>`. `runs/` is relative
to the checkout that runs it, so a worktree's runs go away with the worktree: everything the
results need must be reproducible from `run.sh`.

No notebooks: they diff, review and run in CI badly. Plain Python modules in `src/`.

The run machinery experiments share lives in `lib/gthrun` (lib/gthrun/README.md): shard
reading, RAM and VRAM caps with the measured worker charge, loaders that resume bit-exactly,
measuring and choosing settings, profiling, and `write_results`, which writes `results.json` and
`results.md` as this page describes. Import it rather than copying an earlier experiment's
`src/`: the entry script starts with the bootstrap in lib/gthrun/README.md ("Use"), which puts
`src/` and `lib/` on `sys.path` (not through `PYTHONPATH`, so a run works under `python -I`) and
sets `CUBLAS_WORKSPACE_CONFIG` before torch is imported, since a deterministic CUDA run needs it
before CUDA starts. The plan declares the packages it imports from `lib/` in `uses_lib`.

## plan.md

`templates/experiment-plan.md` is the starting point. Frontmatter, in the restricted subset of
`docs/knowledge-base.md`, every key present, in this order:

| Key | Value |
|---|---|
| `id` | The experiment id; equals the directory name. |
| `title` | One line. |
| `claims` | Inline list of the full claim ids under test: `[example2000jittered#C1, example2000jittered#C2]`. Each must exist and, while the plan is `proposed` or `approved`, must not be withdrawn (`done` and `abandoned` plans keep their claims as history). |
| `assumptions` | Inline list of the full assumption ids the experiment relies on (`docs/knowledge-base.md`, "Assumptions"): every assumption the tested claims use, plus any other note's that the setup relies on (a method borrowed from another paper brings its conditions). Same existence and withdrawal rules as `claims`; while the plan is `proposed` or `approved`, `kb.py check` also fails when it misses an assumption a tested claim uses (a claim's list may grow when its paper is re-read, and `done` and `abandoned` plans keep theirs as history). `[]` when there are none. `## Method` says how the setup meets each one, or which one it deliberately breaks and why. |
| `status` | `proposed`, `approved`, `done` or `abandoned`. |
| `gpu` | `yes` or `no`: whether any step uses the GPU. |
| `budget_wall_min` | Wall-clock budget in minutes for all runs, smoke runs included. |
| `budget_downloads_mb` | Download budget in MB: datasets, models and packages all count. |
| `ci_smoke` | `true` or `false`: whether CI runs `./run.sh --smoke` ("CI smoke" below). Set it only when the smoke needs no GPU, ROM, private data or download beyond the pinned requirements. |
| `uses_lib` | Optional, before `approved`: an inline list of the packages under `lib/` the experiment's `src/` imports (`uses_lib: [gthrun]`). `results.json` then fingerprints them (`inputs.lib`), and the CI smoke reruns the experiment when they change. `kb.py check` requires it on a plan whose `src/` imports from `lib/`, except a `done` plan whose `run.sh` pins the package's tree (`LIB_TREE=<40 hex>`, as the JOWA experiments do), and leaves it out otherwise. |
| `approved` | Empty until approved, then `<user> <YYYY-MM-DD>` (`zoey-youssef 2026-11-03`). |

`gpu`, `budget_wall_min` and `budget_downloads_mb` are the plan's budget. Sections, in this
order:

| Section | Contents |
|---|---|
| `## Hypothesis` | What we expect and why, in a few lines, citing the claims. |
| `## Success criteria` | Fixed before the run. One criterion line per claim in `claims`, then one tolerance line per metric the criteria name (formats below). |
| `## Method` | Inputs, parameters, seeds, repetitions, what is measured and how; how the setup meets the listed assumptions; the correctness checks (below); domain-repo code needed, if any; anything vendored, with its URL, commit and license. |
| `## Budget` | How the budget numbers were estimated. |

A criterion maps every outcome to a verdict:
```
- <claim id>: supports if <metric> <comparison>; contradicts if <metric> <comparison>; otherwise inconclusive.
```
The metric names are the ones `results.json` will use. After the criteria, a tolerance line for
every metric a criterion names says how far a rerun's value may differ from the recorded one
and still reproduce it, either absolute or relative (with `%`):
```
- tolerance <metric>: <number>
- tolerance <metric>: <number>%
```
The tolerance is fixed with the criteria, before the run, so reproduction isn't judged after the
numbers are known. `kb.py check` rejects a plan missing one, except when its `results.json` is
exploratory: an exploratory run is never reproduced. Metrics that no criterion names
are reported but not compared when reproducing.

## results.json

Written by the run (never by hand-copying numbers), and validated by `kb.py check`:

```json
{
  "schema": 1,
  "experiment": "2026-11-02-jittered-grid",
  "date": "2026-11-03",
  "commits": [
    {"repo": "research", "sha": "<40 hex>", "dirty": false}
  ],
  "inputs": {"src": "<40 hex>", "run.sh": "<40 hex>", "requirements.txt": "<40 hex>"},
  "exploratory": false,
  "tests": ["example2000jittered#C1", "example2000jittered#C2"],
  "verdicts": {
    "example2000jittered#C1": {"verdict": "supports", "evidence": "time_slope 1.01, criterion [0.9, 1.1]"},
    "example2000jittered#C2": {"verdict": "contradicts", "evidence": "min_dist_ratio 0.998, criterion >= 1"}
  },
  "metrics": {
    "time_slope": {"value": 1.01, "unit": "1", "n": 5, "ci": {"low": 0.97, "high": 1.05, "level": 0.95}},
    "min_dist_ratio": {"value": 0.998, "unit": "1", "n": 5}
  },
  "seeds": [0, 1, 2, 3, 4],
  "wall_clock_s": 41.2,
  "invocations": [{"start": "2026-11-03T10:00:00Z", "wall_s": 41.2, "sha": "<40 hex>", "dirty": false}],
  "env": {
    "python": "3.9.6",
    "os": "macOS 26.0 arm64",
    "packages": ["numpy==2.0.2"],
    "gpu": null
  }
}
```

| Field | Meaning |
|---|---|
| `schema` | `1`. |
| `experiment` | The experiment id. |
| `date` | Date of the run, `YYYY-MM-DD`. |
| `commits` | Every repo whose code the run used: `repo` (directory name under `~/code`), the full `sha`, and whether its tree was `dirty`. `research` comes first. The `research` sha is informational once the branch is rewritten (below); domain repos' shas are merged commits, so they stay valid. |
| `inputs` | The fingerprint of the experiment's code at the run: the git object ids of `src` (a tree), `run.sh` and `requirements.txt` (blobs), from `git rev-parse <sha>:experiments/<id>/<path>`. If `src/` is missing or empty (git doesn't track an empty directory; the code may live in a domain repo), `src` is git's empty-tree id, `4b825dc642cb6eb9a060e54bf8d69288fbee4904`. When the plan declares `uses_lib`, `lib` maps each declared package to its tree id (`git rev-parse <sha>:lib/<name>`), compared with HEAD the same way; it is absent otherwise. |
| `exploratory` | `true` allows dirty trees; every verdict must then be `inconclusive`, because the run can't be reproduced, so an exploratory run never makes a note `verified`. `kb.py check` skips the `inputs` comparison for it. |
| `tests` | The claim ids tested; the same set as the plan's `claims`. |
| `verdicts` | One entry per id in `tests`: `verdict` is `supports`, `contradicts` or `inconclusive`, as the plan's criterion maps the metrics; `evidence` names the metrics and values it rests on. |
| `metrics` | By name: `value` (number), `unit` (`"1"` for dimensionless), `n` (sample count), and optionally `ci` (`low`, `high`, `level`). |
| `seeds` | Every seed used, as a list. |
| `wall_clock_s` | Total wall clock of the full run, in seconds. |
| `invocations` | Optional: per invocation of a resumed run, its start (UTC), wall seconds, and the commit and dirty flag it started at (`lib/gthrun`'s `write_results` writes it, and refuses results when an invocation ran other `inputs` than the tree has now). |
| `env` | `python` version; `os` (name, version, architecture); `packages`, the venv's `pip freeze` lines; `gpu`, the device and driver when the plan says `gpu: yes` (from `vulkaninfo --summary` when present), otherwise `null`. |
| `eval` | Present when any result comes from `gth evaluate` runs: one block per evaluation protocol (below, "The eval block"). Absent otherwise. |

`kb.py check` rejects a `results.json` that cites a claim that doesn't exist, lacks a verdict
for a tested claim, has a dirty commit without `exploratory: true`, belongs to a plan
without `approved:`, or, unless `exploratory: true`, whose `inputs` differ from the current
commit's (`git rev-parse HEAD:experiments/<id>/<path>`): code changed after the run, so the
results must be rerun. An `env.gpu` of `null` under a `gpu: yes` plan is an error, and only a
warning once the plan is `done`, since a finished run's record isn't rewritten. The same holds
for `inputs.lib`: a `lib/` package is shared and later experiments change it, so on a `done` plan
a package that changed since the run is a warning that names it, not an error (a rerun uses the
recorded tree). On any plan the recorded tree must exist in the repo (`git cat-file -t` gives
`tree`), so a rerun can `git archive` it.

### The eval block

`templates/results.json` is the starting point for an experiment that evaluates policies with
the harness (`game-transformer-harness`). Its `eval` block records where every score came
from, so a number can be recomputed and compared. It mirrors the harness's outputs and
doesn't redefine them: the run directory (`protocol.toml`, `run.json`, `episodes.jsonl`) is in
`game-transformer-harness/docs/evaluation.md`, "Results"; normalisation, the aggregates,
`run_scores` and its `seeds_are`, and the stratified bootstrap are in
`game-transformer-harness/docs/metrics.md`; the human reference file is in
`docs/evaluation.md`, "Human reference". The numbers in the template are illustrative.

`eval` maps a protocol key to one block. The key is the preset's name (`jowa2025`) when the
runs used `gth evaluate --protocol <preset>`, and `file:<stem>` for a protocol file of the
experiment's own, so a modified copy of a preset can't pass for it. A block holds only runs
under that protocol, so its aggregates can't mix protocols:

| Field | Meaning |
|---|---|
| `protocol_sha1` | The protocol's SHA-1 (`run.json`'s `protocol_sha1`). Every run of the block has it. Under a preset key, it is the preset's canonical SHA-1 at the runs' `harness.git_sha`. |
| `runs` | By arm name (the policy evaluated: `model`, `random-v1`, a baseline's name): one `gth evaluate` run each, below. |
| `normalisation` | How the block's `normalised` scores were made, or `null` when it reports raw scores only (below). One table per block. |
| `aggregates` | By metric name: `statistic` (a `gtharness.metrics` function: `iqm`, `median`, `mean`, `optimality_gap`, `probability_of_improvement`), `params` (its required keyword arguments, such as `{"threshold": 1}` for the optimality gap; `{}` when none), `runs` (the arms it reads: one, or two for `probability_of_improvement`, first arm compared against the second), `scores` (`normalised` or `raw`), `point`, and `ci`. Every aggregate is over all of the protocol's games. |
| `ci` | The interval on `point`: `method` (`stratified_bootstrap_percentile`, `stratified_bootstrap_ci`'s), `low`, `high`, `confidence`, `resamples`, and `rng_seed`, the seed of the `numpy.random.default_rng(rng_seed)` made fresh for this interval alone, so it reproduces. `null` when the bootstrap is refused: one run per game (a single checkpoint), which `results.md` then says. |
| `published` | The published numbers this block's aggregates are set against, or `[]`. Per number: `claim` (the claim id that states it), `model` (the paper's model as the claim names it), `protocol_sha1` (the protocol the number is matched with: the block's), `normalisation`, `aggregate` and `score` (the paper's), `kind` (`reproduction` when the arm claims to be the published model, `baseline` when our arm is set against it), `arm` (the run set against it) and `compare` (the block's aggregate, one that reads `arm`). |

A run (`runs.<arm>`):

| Field | Meaning |
|---|---|
| `dir` | The run's directory, relative to the experiment, as `gth evaluate --out` wrote it: `eval/<key>/<arm>` (`eval/file-<stem>/<arm>` for a `file:` key). Committed, so the scores can be recomputed from `episodes.jsonl` with `gtharness.evaluate.check_results` and `run_scores`, without rerunning; its three files are small (a few MB at most). The scored run is made without `--record` (`run.json`'s `recorded` is `false`), since `check_results` refuses a recorded run whose recordings are missing; recordings, when wanted, come from a separate run under `runs/`. |
| `sha256` | The SHA-256 of `protocol.toml`, `run.json` and `episodes.jsonl`. |
| `variant` | What was played: the model and the settings that change its play (planning, beam width, sampling), such as `JOWA-150M no planning`, or our model's name and settings. Required, since those settings live in the policy's kwargs, not in the protocol. |
| `policy` | `run.json`'s `policy`, verbatim: `spec`, `kwargs`, and `seeds`, per policy seed, its `id` and `checkpoint_sha256`. Paths in `kwargs` are relative to the checkout's root (`runs/<experiment>/checkpoints/seed0.pt`), which assumes `gth evaluate` ran from there (the policy gets its kwargs as given); never absolute, which `kb.py check` refuses. |
| `harness` | `run.json`'s `harness` (the build: `git_sha`, `git_dirty`, `profile`, `rustc`, `target`, `version`), verbatim. Its `git_sha` is the `game-transformer-harness` entry of `commits`, and `git_dirty` is `"false"` unless the run is exploratory. |
| `seeds_are` | The `seeds_are` passed to `run_scores`: `independent_runs` or `sampling_seeds`. With `sampling_seeds`, intervals cover the evaluation's randomness for one model only, and `results.md` says so. |
| `games` | Per game of the protocol: `episodes` (played), `truncated` (how many hit the cap, which `results.md` flags when not 0), `raw` (`run_scores`' per-run scores, in the protocol's policy-seed order) and `normalised` (the same runs normalised with the block's table; omitted when `normalisation` is `null`). |

The normalisation (`normalisation`):

| Field | Meaning |
|---|---|
| `name` | `hns` for human-normalised (the HNS analogue on our games), `dns` for DQN-normalised, another name for another pair. |
| `low_source`, `high_source` | Where each reference comes from: a claim id for a published table (`mnih2015human#C8` and `badia2020agent57#C10` differ for some games), an arm of the block (`runs.random-v1`: the reference is the mean of that arm's `raw` runs), or a `gth reference-scores` output committed in the block's directory (`eval/<key>/human-reference.json`). |
| `high_statistic` | With a `gth reference-scores` source for `high`, which of its per-game values is `high`: `mean` or `median`. Required then, `null` otherwise. A reference-scores file as `low_source` always gives its per-game `mean`, as an arm does. |
| `sha256` | By path, the SHA-256 of every source that is a file in the experiment; `{}` when none is. |
| `games` | Per game of the protocol, `low` and `high`. |

A metric that a criterion names, taken from an aggregate, also appears in `metrics` under the
same name, with `value` the aggregate's `point`, `n` the number of scores it reads summed over
its arms (runs times games per arm: 12 for a probability of improvement between two arms of 3
runs on 2 games), and `ci` the aggregate's `low`, `high` and `confidence` as `level`.

`kb.py check` also rejects an `eval` block whose files don't match their
`sha256`; whose `run.json` has another `protocol_sha1` or `harness`, has `recorded: true`, or
has an absolute path in `kwargs`; whose `protocol_sha1`, under a preset key, isn't the
preset's at `harness.git_sha`; whose `raw` scores differ from `run_scores` over the run;
whose `low` or `high` differ from their source (an arm's mean, or a reference file's
`high_statistic`, whose `protocol.sha1` must be the block's `protocol_sha1`); whose
`normalised` scores differ from the table's rescale; whose aggregate has a null `ci` with more
than one run per game, or a `ci` with one; whose criterion metrics taken from an aggregate
aren't copied into `metrics` as above; or whose `published` entries cite a claim that doesn't
exist, name another `protocol_sha1`, an `aggregate` other than their `compare`'s `statistic`
or a `normalisation` other than the block's `name` (`raw` when the `compare` reads raw
scores), or, for a `reproduction`, an arm whose `variant` isn't the entry's `model`. It also
rejects an entry that doesn't match a row of the published-numbers table ("Comparisons with
published numbers" below), as its rules say.

The reviewer checks the rest by hand: recomputing `raw` from `run_scores` and the preset's
`protocol_sha1` at `harness.git_sha` (both need the harness); that every aggregate covers all
of the protocol's games (the game list is in `protocol.toml`, and Python 3.9's standard library
has no TOML parser); when the block is required, that an "about" row is never a criterion's
threshold, and what `results.md` must say (these are in prose: criteria, verdicts and
`results.md`).

## Comparisons with published numbers

A comparison with a paper's number holds only under the paper's evaluation settings, so it
goes through the harness's protocol presets (`game-transformer-harness/docs/evaluation.md`,
"Presets") and the `eval` block:

- **When the `eval` block is required.** In every `results.json` with a result from
  `gth evaluate`, and always when a criterion, a verdict or `results.md` compares a score with
  a published number or with another experiment's.
- **Between experiments.** Raw scores compare only when the blocks' `protocol_sha1` match.
  Normalised scores also need the same `normalisation` (`name`, sources, `sha256` and every
  game's `low` and `high`): under `ours-v1` each experiment's `low` is its own random arm, so
  otherwise normalise one side's `raw` scores with the other's table first.
- **One protocol per comparison.** A published number is compared only with an aggregate of
  the block whose `protocol_sha1` is the number's `preset_sha1` in the table below (the
  preset's SHA-1 at the pinned harness commit, not its name, so an edited copy doesn't
  match), with the same `normalisation` and `aggregate`. Numbers under different presets,
  splits or normalisations are never combined into one aggregate or averaged together, and
  an aggregate is always over all of its protocol's games (the paper's set). A row with no
  `preset` (the papers' training-game sets have none yet) is context in `results.md`'s
  `## Notes`, never in a criterion, until a preset for its games exists.
- **Reproduction or baseline.** A comparison is one of two kinds, the `published` entry's
  `kind`:
  - `reproduction`: the arm claims to be the published model (a fidelity check: JOWA's
    weights played under `jowa2025`). Its `variant` must equal the row's `model`, so a row
    whose `model` says `planning unstated` can't be a reproduction target until a re-read
    states the variant.
  - `baseline`: our arm is set against the published number (our model's
    `iqm_dns_jowa2025` against JOWA's). Any row under the same preset SHA-1, normalisation
    and aggregate qualifies, whatever its model; `results.md` reports the row's `model`
    (planning status included, or that it is unstated) next to the comparison.
- **Citing.** A published number is cited by its claim id, never by page alone: the plan
  lists the claim in `claims` when the experiment tests it, its criterion names our metric and
  the claim (`- lee2022multigame#C4: supports if iqm_hns_mgdt2022 >= 0.72; ...`), and the
  block's `published` copies the table's row (`claim`, `model`, `preset_sha1` as
  `protocol_sha1`, `normalisation`, `aggregate`, `score`) with `kind`, `arm` and `compare`.
- **Approximate numbers.** A row whose `note` says "about" (read off a figure) is context or a
  baseline in `results.md`, never a criterion's threshold.
- **Guessed settings.** A preset approximates the paper's settings: the fields its file marks
  `# guessed:` are ours, and `results.md` names those that could move the comparison.
- **Reference tables.** Normalised numbers compare only when both sides used the same
  `low`/`high` table; human tables differ between papers (`mnih2015human#C8` against
  `badia2020agent57#C10`). Where the paper's table is `unknown`, `results.md` says the
  comparison is approximate for that reason.

### The published-numbers table

`experiments/_reference/published-atari.csv` (not an experiment: `_reference` holds
reference data) has one row per published number, with these columns:

| Column | Meaning |
|---|---|
| `paper`, `claim` | The paper id and the full claim id that states the number. The number appears in the claim's text (as a fraction or a percentage); a number no claim states isn't added until a re-read of the paper adds the claim. |
| `model` | The model as the claim names it, with the variant the claim states: `JOWA-150M planning`, `JOWA-150M no planning`, or `planning unstated` when neither the claim nor a second claim cited in `note` states it (`planning per cheng2025jointly#C17`; the source paper's claim, when the number is quoted from another paper); a retrain by other authors says so in `model` (`MGDT-200M JOWA retrain`). |
| `preset` | The harness preset that approximates the paper's settings for these games, or empty when none exists. |
| `preset_sha1`, `harness` | The preset's canonical SHA-1 (`EvalProtocol.expand`, pinned in the harness's `tests/test_protocol.py`) and the full `game-transformer-harness` commit it was read at; empty without a preset. A changed preset gets a new name in the harness, so a row stays bound to the settings it was matched with. (One exception: at harness 75de845 the Atari presets kept their names when their game ids gained the `atari-` prefix, because the old ids named no game config; this table's rows were repinned to harness 0cc2c56.) When a preset gets a new version, its rows are repeated under the new name as they're needed (JOWA's own held-out rows are under both `jowa2025` at 0cc2c56 and `jowa2025-v2` at b2d8aa3; pan2026mhwa's held-out rows aren't repeated yet), and the old rows stay for results bound to the old SHA-1. |
| `split` | `train` (games the model was trained on) or `held-out` (games held out of pretraining, fine-tuned as the claim says). |
| `n_games` | How many games the aggregate covers; 1 on a per-game row. |
| `game` | The harness's game id (`atari-ms-pacman`) for a per-game score; empty for an aggregate. |
| `normalisation` | `hns`, `dns` or `raw`. Normalised scores are fractions: 1 is the reference's `high` (126% HNS is `1.26`). |
| `reference` | The `low`/`high` table's claim id, or `unknown` when the note doesn't say which; empty on a `raw` (per-game) row. |
| `aggregate` | `iqm`, `median` or `mean`; empty for a per-game score. |
| `score` | The number. |
| `ci_low`, `ci_high`, `ci_level` | The paper's interval, when the claim gives one; empty otherwise (a `+/-` over seeds isn't an interval). |
| `note` | What a reader needs about the number: approximate ("about", read off a figure), a `+/-` that isn't an interval; empty otherwise. |

## results.md

`templates/results.md` is the starting point. Sections, in this order: `## Verdicts` and
`## Metrics` (tables repeating `results.json`, with the same numbers), `## Checks` (the
correctness checks, below), `## Deviations from the plan` (what was done differently and why),
`## Figures`, `## Reproduce` (the command, the expected wall clock, and the tolerances restated
from the plan), and `## Notes`
(anything surprising, experiments worth running next). It doesn't repeat the plan.

## Reproducibility

- `requirements.txt` pins every dependency with `==`, transitive ones included: pin the full
  resolved set, not only the direct imports. `run.sh` creates
  `runs/<experiment>/.venv` from it with the Python it was tested with, and records that
  version in `env.python`.
- **ale-py** (the Atari emulator) is pinned in the experiment's own venv only, and never
  installed anywhere else. Its 0.9 and later wheels bundle the Atari ROMs.
- **cv2:** prefer `opencv-python-headless` for a new experiment that only runs over ssh or in CI,
  where there's no display. Some existing experiments pin the GUI build (`opencv-python`); they
  work either way, so don't change a pin just for this.
- **A resizer named "area" isn't necessarily cv2 `INTER_AREA`.** The harness's `area` is a
  `fast_image_resize` Box convolution, and it differs from cv2 `INTER_AREA` by up to 55 gray
  levels on Atari frames. Compare at native size before any resize, and say which resizer a
  comparison used.
- **Long jobs** run with `python -u`: Python block-buffers a redirected stdout, so without it
  the log is written in large blocks and looks empty or stale for a long time.
- Every source of randomness is seeded from `seeds`, and the seeds are recorded.
- The full run is from a clean, committed tree; `record_env` (in `tools/lab`, not written yet)
  captures the commits, the dirty flags, the `inputs` fingerprint and the environment. A tree
  is `dirty` when `git status --porcelain` lists anything outside the experiment's own outputs
  (`results.json`, `results.md`, `figures/`, `eval/`), so a rerun over committed results is
  still clean.
- **Branch rewrites.** The working branch is rebased onto `main` and fixups are folded in before
  merge, so the recorded `research` sha may be unreachable afterwards. What binds the results to
  the code is `inputs`: a rewrite that leaves `src/`, `run.sh`, `requirements.txt` and the
  declared `lib/` packages unchanged keeps them valid, and one that changes them makes
  `kb.py check` fail until the run is repeated (for a `lib/` package changed after a `done` run,
  only a warning). Keep everything that affects the results inside
  those paths (or in a domain repo at a merged commit).
- **Reproducing** (a reviewer or test-runner): from a checkout whose `inputs` match, run
  `./run.sh` and compare with `git show HEAD:experiments/<id>/results.json`. The rerun
  reproduces when every criterion's verdict is the same as the recorded one and each
  toleranced metric is within its tolerance. Then `git restore` the outputs and `git clean --
  experiments/<id>/figures/` (a rerun's new untracked figures aren't removed by restore).
  An experiment that ran on TheaterPC is reproduced there, from a fresh clone of the same
  bundle ("TheaterPC" below).
- **Symlinked paths.** Call `run.sh` through a resolved path (`"$(cd <dir> && pwd -P)"/run.sh`),
  and write `run.sh` to resolve its own directory with `pwd -P` and the aggregation step to use
  `os.path.realpath`. `git rev-parse --show-toplevel` returns the real path, so a logical path
  through a symlink (macOS `$TMPDIR` is under `/var` -> `/private/var`) makes the
  experiment-relative path leave the repository, and `git rev-parse HEAD:<path>` fails. A
  fingerprint that can't be computed must fail the run on a clean tree (a placeholder such as
  forty zeros is allowed only when the tree is dirty and the run is exploratory). A zeroed
  `inputs` on a clean tree is a bug: don't record it.
- **Portable `run.sh`.** It runs under macOS's bash 3.2 as well as Linux bash and Git Bash
  (on Windows). Under `set -u`, bash 3.2 fails on expanding an empty array: write
  `${a[@]+"${a[@]}"}`. Run Python as `python -I -B -X utf8`: `-I` ignores every `PYTHON*`
  variable, so `-B` (not `PYTHONDONTWRITEBYTECODE`) keeps `__pycache__` out of `src/`, which
  would make the tree dirty, and `-X utf8` (not `PYTHONUTF8`) makes text IO UTF-8 on Windows
  too, where it defaults to cp1252; open text files with `encoding="utf-8"` as well.
- `./run.sh --smoke` finishes in under a minute on CPU with no downloads beyond the pinned
  requirements, writes only under `runs/<experiment>/smoke/` (never the committed results),
  and exits non-zero on failure. CI runs it for plans with `ci_smoke: true` ("CI smoke").
- **Inputs made on another machine** (frames played on the Mac, where the emulator is, then
  copied to TheaterPC) carry the `inputs` fingerprint of the commit that made them, and the
  run should refuse a mismatch, so any change to `src/`, `run.sh` or `requirements.txt` means
  regenerating and copying them again (about 30 s on the Mac for the AdaWorld frames: cheap,
  but easy to forget). For stable-retro 1.0.1 (no Windows wheel) and where it keeps an
  integration and its ROM hash (`stable_retro/data/stable/<Game>-<System>-v0/rom.sha`), see
  `2026-11-25-adaworld-shmup-latents/plan.md`, "Tier 2".
- Figures are made by the run from its own data, as PNGs of at most 500 KB under `figures/`.
  Larger outputs stay in `runs/`.
- Experiments that need domain code (ZGAL in zgal, vulkan_splatting) get it on a working
  branch in that repo, through that repo's normal review and merge. The experiment runs against
  the merged commit and records its sha in `commits`.

## CI smoke

`.github/workflows/experiments-smoke.yml` runs `./run.sh --smoke` for each experiment whose
`plan.md` sets `ci_smoke: true`, that has a `run.sh` (a proposal, `plan.md` only, is skipped),
and whose code the push or pull request changes: anything under `src/`, `run.sh` or
`requirements.txt`, or under a `lib/` package its plan declares in `uses_lib`. Changes to anything else (notes, `plan.md`, `results.*`, `figures/`,
`docs/`) run no smoke, so setting `ci_smoke: true` in `plan.md` alone doesn't smoke the
experiment until its code next changes (or the workflow does). The diff is from the same base as
the kb workflow: a pull request's target, where `main` was before a push to it, or the merge base
with `main` for a push to any other branch, so every push to a working branch smokes everything
the branch changes. A change to the workflow, to `tools/ci/` (`smoke_matrix.py` picks the experiments;
`python3 tools/ci/smoke_matrix.py --base origin/main` shows what a branch would run) or to the
frontmatter parser it uses smokes every flagged experiment, as does a push to `main` whose
previous commit isn't in the clone (after a force-push). A `done` experiment whose `run.sh` pins a
`lib/` tree (`LIB_TREE=<40 hex>`) that HEAD no longer has is left out, with a notice naming it in
the job log: its `run.sh` refuses any other tree, and the pin is part of its record.

- **Runner: macos-15 (arm64).** The `run.sh` files build their venvs from `/usr/bin/python3`,
  which is 3.9.x there (a step fails the job otherwise), as on the Mac they were tested on (on ubuntu-24.04 it is 3.12, which
  the 3.9-era pins don't promise to install), and editing `run.sh` to choose another Python
  would change the `inputs` fingerprint of recorded results. An experiment that needs another
  Python pins it in `run.sh` itself (`2026-11-28-object-encoder` has uv install 3.12).
- **Venv cache.** Each experiment's `runs/<id>/.venv` (with uv and its Pythons) is cached,
  keyed on `requirements.txt` and `run.sh`, so a cached run times the smoke itself. Known
  limit: the `run.sh` files' own venv stamps hash only `requirements.txt`, so locally a `run.sh`
  change to how the venv is built (another Python, uv version or install flag) reuses the old
  venv; delete `runs/<id>/.venv` after such a change, or recreate it in place with
  `uv venv --clear <path>`. CI is unaffected, since the cache key
  changes. Fixing the stamps would mean editing `run.sh`, which changes recorded `inputs`.
- **Wall time.** The job writes each smoke's wall time to the run summary and warns, without
  failing, when a cached run takes 60 s or more: fix the smoke, or say why in `plan.md`.
- A smoke runs only on CPU, so it must not need a GPU, ROMs, shards or private data; a smoke
  that does sets `ci_smoke: false`.

## Correctness checks

Mechanical checks catch the errors a reviewer reading code misses. Where they apply, an
experiment includes them:
- **SymPy** for a derivation the experiment depends on (a closed-form gradient, a bound, an
  expected value the criteria compare against): the check derives or simplifies it and asserts
  it equals the formula the code uses.
- **Finite-difference gradient checks** for every custom loss and custom gradient op (a
  gradient reversal layer, a hand-written backward): compare the analytic gradient with central
  differences in float64, on small random inputs.
- **Property-based tests (Hypothesis)** for every invariance the experiment or a tested claim
  states (a set encoder is permutation-invariant, a state embedding ignores entity order).
- **Z3** for discrete properties (an action-space mapping between games is total and
  unambiguous, a tokenisation round-trips).
- **Load checks** for pretrained weights the experiment loads: a perturbation test, such as
  replacing an input the model must use (every latent set to 5 standard deviations) and
  asserting the output gets clearly worse. It needs the weights, which the smoke doesn't
  download, so it isn't in `src/checks/`: the full run applies it once the weights are loaded
  and stops if it fails (the AdaWorld run's load sanity gate in `src/main.py`), and
  `results.md` reports it under `## Checks`. Don't gate on an
  effect the experiment itself measures: "shuffling the latents must hurt reconstruction"
  fails both for a broken load and for latents that collapse on out-of-domain frames, so
  record such a gain as a metric instead (`2026-11-25-adaworld-shmup-latents`, results.md
  "Deviations from the plan").
- **Lean** only for a genuinely new theoretical statement, never to re-prove a paper's
  theorem, and only when `## Method` in `plan.md` states the theorem and asks for it, so the
  user's approval of the plan covers it.

The checks live in `src/checks/` (so `inputs` fingerprints them), one module per check, with
their tools pinned with `==` in `requirements.txt` (`sympy`, `hypothesis`, `z3-solver`; a Lean
check pins its toolchain in `src/checks/lean-toolchain`). `./run.sh` and `./run.sh --smoke` run
them first and stop with a non-zero exit if one fails, so recorded results always passed them;
seed Hypothesis (`derandomize=True`) so a rerun checks the same examples. `plan.md`'s
`## Method` lists the planned checks, and `results.md` reports them under `## Checks`, one line
per check:
```
- <module> (<kind>): <what it checks>; <outcome, e.g. max relative error 3e-7, 500 examples>
```
or `- none (<why no check applies>)`. They aren't recorded in `results.json`: a failing
check means there is no result to record.

## TheaterPC (Windows, CUDA)

TheaterPC is the Windows PC with an RTX 3080 that runs CUDA work: Git Bash, a non-admin user,
experiments and caches under `D:\research\`. `2026-11-25-adaworld-shmup-latents` (plan.md
"Compute", results.md "Reproduce") is a worked example.

- **Clone from a bundle.** Commit on the Mac, `git bundle create` the branch, scp it over and
  clone it at the commit into `D:\research\<slug>\run-<sha7>`, so the run is from a clean tree.
  Copy `results.json`, `results.md`, `figures/` and `eval/` back to the worktree and check
  `inputs` against HEAD before committing. The reproduction clones the same bundle into a fresh
  `repro-<sha7>` with an empty `runs/`.
- **Long runs go through the launcher.** A run started over ssh dies when the connection drops
  or Windows reboots for an update. Queue anything longer than a few minutes with
  `tools/pc/launch.py submit` (docs/pc-launcher.md), and give a run that checkpoints a resume
  command so it restarts after a reboot.
- **Commands, exit codes and waiting.** cmd.exe splits the arguments of an `ssh theaterpc`
  command on `,` and `;`: quote them, or put the command in a script file. Into Git Bash,
  `echo RUN_EXIT=\$?` inside the cmd-quoted command string printed a literal `$?`: don't rely
  on `$` surviving the cmd quoting. Have the remote command write its exit code to a file and wait by polling that
  file, not the log: the log is buffered, and `dir` showed it at 0 bytes while the run was
  going.
- **Watchers are script files.** Any watcher run over ssh to the PC is a script file: inline
  `bash -lc "grep -E \"…\""` breaks under cmd, silently, and a watcher that never fired is
  easy to miss.
- **Updates and resumes.** Forced Windows updates can reboot the PC mid-run. Pause updates
  before a long run, or rely on the resume path. A resume uses new log names: a
  `pc_phaseN.sh` script overwrites its log with `>`, so each launch gets its own name
  (`pc_phase2e.log`, `pc_phase2f.log`) and earlier logs survive. A watcher must follow the
  newest log, not a fixed name.
- **Account limits.** The `claude` account can't run `systeminfo` or `net statistics`, so
  boot time is read from MSYS `/proc/uptime` instead.
- **Text and `-I`.** Windows Python defaults text IO to cp1252, and `-I` ignores `PYTHONUTF8`:
  run Python with `-X utf8` and open text files with `encoding="utf-8"` (Reproducibility,
  "Portable `run.sh`"). The default newline writes CRLF: open output files with
  `newline="\n"` too. `-I` ignores `PYTHONHASHSEED` as well, so `hash()` of a string changes
  between runs: seed from a stable hash in code (`zlib.crc32`, `hashlib`), or don't use `-I`
  there.
- **Processes.** Windows multiprocessing starts workers with spawn, which re-imports the entry
  module: an entry point that starts DataLoader workers or a Pool needs an
  `if __name__ == "__main__":` guard. The non-admin user can't list other users' processes
  (`tasklist`, `Get-Process`), so measure peak RSS in the run itself, e.g. psutil sampled by
  the run.
- **Checkouts.** Git for Windows has git-lfs, which smudges LFS pointers whenever files are
  checked out, a clone's checkout included: set `GIT_LFS_SKIP_SMUDGE=1` on clone and checkout
  for a repo whose LFS objects aren't wanted. Clone with `core.autocrlf=false`
  (`lib/gthbaselines/README.md`, "Windows and CUDA"). Build repo-relative paths for git from
  `git rev-parse --show-prefix`, not from the Windows cwd.
- **uv.** Build venvs from an existing CPython with `python -m venv` (uv's own Python install
  needs a junction a non-admin can't make) and install with uv. A `uv --offline` resolve, to see
  whether the cache already holds CUDA torch, fails when any dependency (sympy, say) isn't
  cached; its output still says whether `torch+cu128` itself is. The cache lacked even small wheels
  (psutil, zstandard): check that every wheel is cached before relying on `--offline`, and
  drop `--quiet` on installs so the log shows what was downloaded.
- **PowerShell 5.1** (Windows' own, for `.ps1` scripts and commands outside Git Bash): `H` is
  an alias of `Get-History`; an unquoted `a,b` is an array; a bare `--` passed through a
  function is dropped (quote it, `'--'`); and a native command's non-zero exit doesn't stop a
  script, so check `$LASTEXITCODE`.
- **No symlinks.** The non-admin user can't create symlinks (`os.symlink` raises WinError 1314):
  scripts and tests copy instead.
- **Leftovers.** A killed `gth` run leaves `gth-save-*` directories in
  `C:\Users\claude\AppData\Local\Temp`; remove them after killing one.

### Feeding the GPU

Measured on TheaterPC (RTX 3080, Windows) in `2026-11-29-object-encoder-x4b` (results.md
"Stage P"), a slot-attention model fed from zstd-compressed frame shards plus an 18 GB
memory-mapped feature cache. The lessons apply to any GPU job fed by worker processes: training
runs, harness rollouts and offline renders.

- **Profile the loader on its own first.** Time each part of one batch in one worker (read,
  decompress, convert, collate, pin, host-to-device copy) with a standalone script, before
  tuning worker counts. Here one worker spent 8.46 s per batch of 16, 99.9% of it in zstd
  decoding. No worker count or pinning setting could have fixed that.
- **Windows can be far slower than macOS for the same library call.** `zstandard`'s
  `decompressobj()` took 2.6 s per 55 MB chunk on Windows against 0.012 s on the Mac. A single
  call with the size known in advance (`ZstdDecompressor().decompress(data, max_output_size=n)`,
  or `stream_reader().readinto`) took 0.060 s. Time hot I/O and codec calls on the machine
  that runs the job.
- **Report throughput (mean step time), not the median, while the loader may be the
  bottleneck.** With 3 workers at 8.46 s per batch, most steps found a batch waiting. The
  median step was 0.793 s, but the mean was about 3.2 s (data wait 80% of the total), and
  nvidia-smi showed 20% GPU utilisation. The median hid a 4.9x starvation. After the fix: a
  0.661 s median, 0.5% data wait and 98% utilisation. The same setting therefore goes about
  4.9x faster, not the 17% the medians suggest.
- **Move all per-sample work into the workers, and cache what is deterministic.** Feature-row
  reads (33 ms per batch) moved from the main thread into the workers. A block-matching motion
  target (0.15 s per batch on the GPU, in the main process) became a 0.46 GB int8 cache. The
  cache is built once on the GPU with the same functions and checked to equal the on-the-fly
  values on real batches before use. The main process should only copy and compute.
- **Host-to-device copies weren't the problem.** 11.7 GB/s pageable and 12.6 GB/s pinned, or
  1-2 ms per batch, under 0.3% of a step. Measure the copy before adding pinning or prefetch
  streams.
- **On Windows, guard commit charge, and expect it to be about 3x resident.** Spawned workers
  each re-import torch and commit about 2 GB (resident about 0.7 GB). In this run, 3 workers
  meant a 19.4 GB commit charge for 6.8 GB resident, and 6 pinned workers meant 25.2 GB for
  9.1 GB. A preflight sum of per-worker estimates came out 25-40% low (18.1 GB estimated, 25.2 GB
  measured). Guard the commit charge, since that is what runs out (RAM plus pagefile), and set
  its cap from the machine's RAM, not from the resident size.
- **Once the GPU is busy, look at the kernels.** At the chosen setting (bf16) the casts
  (`aten::copy_`/`to`) were about 19% of GPU time, ahead of ReLU (15% forward, 12% backward)
  and the matmuls (about 10% each). That is the next lever. Compute the GPU idle share from the
  trace's kernel intervals (their union over the active steps; 7% here). Don't sum
  `self_device_time` over `key_averages()`: the `ProfilerStep*` annotation rows carry the whole
  step's device time, so the sum counts it twice and gives a negative idle share.

## Budgets and the GPU

- The run is held to the plan's budget. At **2×** the wall clock or the downloads, stop and
  report what was spent and what's left; raising the budget is the user's call.
- Budgeted step counts come from the steady-state step time, measured after start-up (CUDA
  init, the first loader batches), never from the first steps: X4a's pilot, sized from its
  first steps, used only half its budget.
- A gated pilot logs a cheap collapse or failure signal during training (for slot models: the
  top slot's share and the number of distinct argmax slots) and saves its checkpoint, so a
  failed gate is diagnosed from the run rather than inferred.
- The user also approves, before it happens: GPU use when the plan says `gpu: no`, and
  downloads over 1 GB in total.
- The Mac has one GPU, shared with the other repos' work. A step that uses it waits for the
  supervisor to grant the GPU slot (`## GPU slot` in `~/code/.supervisor/ledger.md`) and
  releases it when done. Without a grant, don't run it.
