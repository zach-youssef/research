---
id: 2026-11-29-jowa-mspacman-borrow
title: JOWA-150M on MsPacman with Berzerk's borrowed task embedding - full 18 actions vs MsPacman's 9-action mask vs MsPacman's own embedding, greedy, zero-shot
claims: []
assumptions: [cheng2025jointly#A1, cheng2025jointly#A3, cheng2025jointly#A5, cheng2025jointly#A6]
status: approved
gpu: yes
budget_wall_min: 320
budget_downloads_mb: 300
ci_smoke: true
approved: zach-youssef 2026-11-29
---

# JOWA-150M on MsPacman with Berzerk's borrowed task embedding - full 18 actions vs MsPacman's 9-action mask vs MsPacman's own embedding, greedy, zero-shot

The user, 2026-11-29: "For gthb-msk, I think we should see what happens when mspacman uses the
18 action embedding". In `lib/gthbaselines`, `task_game` picks both JOWA's task embedding and
its action mask, so the embedding upstream borrows for MsPacman
(`action_tokenizer.map_test_env_to_similar_train_env`: Berzerk, an 18-action game) can't be
played on `atari-ms-pacman` under the v2 presets' minimal set (9 actions) and is refused
(`lib/gthbaselines/tests/test_jowa.py`, `test_upstreams_borrowed_task_games_under_atari_minimal`).
This experiment plays it anyway, two ways, and sets it against MsPacman's own embedding.

**No KB claim is under test.** JOWA's MsPacman numbers (cheng2025jointly#C18: JOWA-150M 2016.7
raw; #C4 for the 5-game aggregate) are for models **fine-tuned** on 5k expert MsPacman
transitions (#A3) and evaluated **with planning** (#C17). The weights here are the released
pretrained checkpoint, never fine-tuned on MsPacman, and the borrowed-embedding arms can't plan
over MsPacman's mask (upstream's world model masks with the task game's set; README "JOWA"), so
every arm is zero-shot and greedy, a setting the paper never reports (#C19: no held-out score
without planning). Testing #C18 or #C4 would need fine-tuning and planning, which this isn't.
#C13 (task embeddings help) is a training-time ablation on 6 training games, not borrowing at
evaluation. So `claims` is empty, as in `2026-11-27-sprite-grouping`: `## Success criteria`
holds pre-registered decision rules over named metrics, with tolerances, so the supervisor's
reproduction is still checked, and #C18's 2016.7 is context in `results.md`, never a threshold.

## Hypothesis

Expectations (mine; no KB evidence states any of them):

- **H1, borrowing vs MsPacman's own embedding.** MsPacman is one of upstream's `GAME_NAMES`
  (the policy accepts `task_game="MsPacman"`), but as a held-out game its task-embedding row
  never received a pretraining gradient (#A3: the held-out games are only fine-tuned), so arm C
  plays with an untrained (initialisation-valued) embedding, and upstream borrows Berzerk's for
  that reason. A trained embedding from a maze game with a moving player should play at least
  as well: B >= C, likely B > C.
- **H2, the mask barely matters.** Ms. Pac-Man on the 2600 ignores the fire button, so ALE's 18
  actions collapse onto its 9: FIRE does what NOOP does and each DIRECTION+FIRE what its
  DIRECTION does. Arm A's greedy action, mapped to its effect, differs from arm B's only where
  Berzerk's Q-values rank a fire variant above every direction, so A and B should score about
  the same (no detectable difference); a gap would show the embedding's Q-values carry
  Berzerk's shooting preference into MsPacman.
- **H3, zero-shot is weak.** All three JOWA arms are far below the fine-tuned, planning 2016.7
  (#C18), and possibly not clearly above uniform random play (#C18's random reference is 307.3);
  the VQ-VAE was trained on pretraining-game frames only (#A5), so MsPacman frames may tokenise
  poorly, which the run measures (`recon_ratio_ms_pacman`) rather than assumes.

## Success criteria

No claim is tested, so there are no verdict lines. The decision rules below are fixed now;
`results.md` records the outcome each one gives, and the tolerances apply to every metric they
name.

Arms (defined under `## Method`): `berzerk_full18` (A), `berzerk_mask9` (B), `mspacman_mask9`
(C), `random_full18` (R). Metrics, all over each arm's 32 scored episodes of `atari-ms-pacman`
(one episode's score is its raw game score, `episodes.jsonl`):
- `mean_score_<arm>`: the mean episode score, with a 95% percentile bootstrap CI over episodes
  (10,000 resamples, `numpy.random.default_rng(0)`).
- `diff_<x>_vs_<y>`: `mean_score_<x>` - `mean_score_<y>`, with a 95% percentile bootstrap CI
  from resampling each arm's episodes independently (10,000 resamples,
  `numpy.random.default_rng(1)`, the same resample indices for every difference).

Decision rules (an interval "above 0" means its lower bound is > 0, "below 0" its upper bound
is < 0; the CI is the 95% one above):
- R1 borrowing, on the 9-action mask: **borrowing helps** if `diff_berzerk_mask9_vs_mspacman_mask9`'s
  CI is above 0; **borrowing hurts** if it is below 0; otherwise **no detectable difference**.
- R2 borrowing, all 18 actions against MsPacman's own: the same three outcomes for
  `diff_berzerk_full18_vs_mspacman_mask9`.
- R3 the mask, under the borrowed embedding: **the 9-action mask helps** if
  `diff_berzerk_mask9_vs_berzerk_full18`'s CI is above 0; **the mask hurts** if it is below 0;
  otherwise **no detectable difference** (H2 predicts this one).
- R4 above random, per JOWA arm a in {`berzerk_full18`, `berzerk_mask9`, `mspacman_mask9`}:
  **above random** if `diff_<a>_vs_random_full18`'s CI is above 0; **below random** if it is
  below 0; otherwise **not distinguishable from random**.

Every rule's outcome holds only for this setting (JOWA-150M pretrained, greedy, MPS float32,
the context length below); `results.md` says so next to the table.

- tolerance mean_score_berzerk_full18: 20%
- tolerance mean_score_berzerk_mask9: 20%
- tolerance mean_score_mspacman_mask9: 20%
- tolerance mean_score_random_full18: 20%
- tolerance diff_berzerk_mask9_vs_mspacman_mask9: 150
- tolerance diff_berzerk_full18_vs_mspacman_mask9: 150
- tolerance diff_berzerk_mask9_vs_berzerk_full18: 150
- tolerance diff_berzerk_full18_vs_random_full18: 150
- tolerance diff_berzerk_mask9_vs_random_full18: 150
- tolerance diff_mspacman_mask9_vs_random_full18: 150

(The rerun is on the same Mac and device with the same seeds, so it should repeat the episodes
exactly; the tolerances allow for MPS kernels that aren't bit-reproducible between processes,
where a diverged rerun is a fresh sample: 20% is about two standard errors of a 32-episode mean
at a coefficient of variation near 0.5, and 150 points about one and a half standard errors of
a difference at an episode SD near 300. A reproduction also needs every rule's outcome to be
the same.)

## Method

### Code change in `lib/gthbaselines` (a separate task, merged before the run)

`JowaPolicy` takes the mask from `task_game` (`valid_actions="task_game"`), so it gets an
explicit, required mask parameter, with no default:

- **Recommended (a):** replace `valid_actions` with a required `mask_game`: `"atari_full"` for all 18
  actions (the old `"all"`) or one of upstream's `GAME_NAMES`, whose ALE minimal set
  (`LIMITED_ACTION_TO_FULL_ACTION[mask_game]`) is the mask; the old `"task_game"` is
  `mask_game=task_game`, written out. One keyword for one choice, and every call site says which
  game's mask it plays.
- (b) keep `valid_actions` and add a value `"mask_game"` plus a keyword `mask_game` that must be
  given (None unless `valid_actions="mask_game"`): two keywords for one choice.

Either way: `beam_search` still requires the mask to be the task game's (upstream's world model
masks with it), `reset`'s atari_minimal check is unchanged (Berzerk's embedding with MsPacman's
mask then fits `atari-ms-pacman`), the policy id names the mask game (`-task<T>-mask<M|all>`,
with the id's version bumped, since the id's format changes), and the README's "JOWA" table and
the "whether to take the mask from the game instead is open" sentence are updated.
`test_upstreams_borrowed_task_games_under_atari_minimal` gains the Berzerk-embedding,
MsPacman-mask case (fits), and a test checks that the mask, not `task_game`, decides the legal
actions. The task also adds a `GTHB_JOWA_URL` override to `check.sh` (as `GTH_HARNESS_URL`
exists), so a setup can take upstream JOWA's source from a local clone instead of GitHub. The
change goes through its own branch, `check.sh` and review, and is merged to `main` before this
experiment's code is written; the experiment branch is rebased onto it, and `run.sh` pins
`git rev-parse HEAD:lib/gthbaselines` (the tree id) and refuses to run on another, so the
`inputs` fingerprint (which covers only `src/`, `run.sh` and `requirements.txt`) binds the
results to the lib code too.

### Arms

All four play `atari-ms-pacman` under one protocol (below), so their raw scores compare within
one `eval` block. The JOWA arms share every `JowaPolicy` setting except `task_game` and the mask:

| Arm | `task_game` (embedding) | mask | legal ALE actions |
|---|---|---|---|
| A `berzerk_full18` | Berzerk | all 18 (`mask_game="atari_full"`) | 0-17 |
| B `berzerk_mask9` | Berzerk | MsPacman (`mask_game="MsPacman"`) | 0, 2-9 |
| C `mspacman_mask9` | MsPacman | MsPacman | 0, 2-9 |
| R `random_full18` | none | all 18 | 0-17, uniform |

Shared JOWA settings: `size="JOWA_150M"` (the model #C18 reports on MsPacman), `planning="greedy"`
(arms A and B can't plan over MsPacman's mask; C is greedy too so that only the embedding
differs from B), `epsilon=0.001` and `q_dropout="upstream"` (the paper's evaluation, Table 16
and the README), `precision="float32"` (faster than bfloat16 autocast on MPS, README "Speed";
all arms use it, so no comparison mixes precisions), `device="mps"`, `threads=1`, and
`context_steps` = upstream's `buffer_size` for Berzerk in `eval/JOWA_150M_raw_scores.json` at
8cb02c5, the same for all three arms (MsPacman, held out, has no entry of its own there; if
Berzerk's entry is missing too, the run stops and reports rather than picking a value).

Arm R is the experiment's own `src/atari_random.py`: uniform over ALE's 18 actions with numpy's
PCG64, seeded at each seeded reset, `action_set="atari_full"`, id `atari-random-full18-v1`; the
harness's `random-v1` plays only the `harness` action set, so it can't share the protocol. On
Ms. Pac-Man, uniform over the 18 is uniform over the 9 distinct effects (each effect is 2 of
the 18), so R is also the random of the 9-action mask.

### Protocol

`src/protocols/jowa2025-v2-mspacman-full.toml`, the `eval` key `file:jowa2025-v2-mspacman-full`:
the harness's `jowa2025-v2` preset (at harness b2d8aa3, `check.sh`'s pin) with three changes:
`games = ["atari-ms-pacman"]`; `action_set = "atari_full"` (arm A plays ALE actions outside the
minimal set; under `atari_full` arms B and C play the same ALE actions they would under
`atari_minimal`, README "JOWA"); `episodes_per_seed = 32` with `policy_seeds = [0]` (one
checkpoint, so its only seed is a sampling seed: `seeds_are = "sampling_seeds"`, and intervals
cover the evaluation's randomness for this one model only, which `results.md` says). Everything
else is the preset's: frame skip 4, no sticky actions, max-pool, 84x84 gray, 108,000-frame cap,
game over terminal (a lost life isn't), raw rewards, ALE's reset, no no-ops, chained episodes,
`env_seeds = [0]`. Episodes are chained, so an arm's 32 episodes aren't strictly independent
draws; the bootstrap treats them as exchangeable, and `results.md` says so.

### Running

`run.sh` (bash 3.2-safe, `python -I -B -X utf8`):
1. Refuses to run unless `HEAD:lib/gthbaselines` is the pinned tree, `~/.cache/jowa` (or
   `$JOWA_WEIGHTS_DIR`) holds `tokenizer.pt` and `JOWA_150M.pt` matching `jowa_weights.FILES`
   (no download: a missing file stops the run), the ROM directory is the existing pinned ale-py
   venv's `ale_py/roms` (`GTH_ROM_DIR`, ale-py 0.12.1; nothing copied), and the ALE libretro core
   (harness fork pin ef6d7ff, built outside the checkout) has the SHA-256 that `run.sh` pins.
2. Sets up through `lib/gthbaselines/check.sh --setup` with `UV_OFFLINE=1` and
   `CARGO_NET_OFFLINE=true`, so packages and crates come from the caches or the setup fails;
   `GTH_HARNESS_URL` is the local harness clone; upstream JOWA's source is a shallow fetch of
   8cb02c5 (a few MB), or `GTHB_JOWA_URL` when a local clone exists (the reproduction can point
   at the run's).
3. Runs `src/checks/` (below), then the load gate, then `gth evaluate` once per arm into
   `eval/file-jowa2025-v2-mspacman-full/<arm>/` (without `--record`), `--jobs 1`, one arm at a
   time, under a memory guard: a sampler records the evaluation process tree's peak RSS every 2 s
   and kills it at 6 GB (the Mac cap), and `results.json` reports `peak_rss_gb`.
4. `src/aggregate.py` computes the metrics from the four `episodes.jsonl` files, writes
   `results.json` (with the `eval` block: `normalisation: null`, raw scores, per-arm `mean`
   aggregates with `ci: null` since there is one run per game, `published: []`) and the tables
   for `results.md`.

Reported, not in a rule: per arm, the episode count, steps per episode, the share of each ALE
action played (and for arm A the share of FIRE and of the fire variants), ms per step;
`recon_ratio_ms_pacman` and `recon_ratio_seaquest` (the tokenizer's reconstruction MSE over the
frames' pixel variance, 64 frames each from arm R's first episode and the load gate); the task
embedding table's rows for MsPacman and Berzerk against the 15 pretraining games' rows (L2
norms, and each row's nearest pretraining row by cosine), to show whether MsPacman's row looks
trained (H1's premise); `peak_rss_gb`. In `results.md` `## Notes`, as context only: #C18's
fine-tuned, planning JOWA-150M 2016.7 and its random 307.3 / DQN 3085.6 references, with each
arm's DQN-normalised score computed from them, saying that the settings differ (fine-tuning,
planning, protocol), so it is not a comparison under one protocol.

### Assumptions

- cheng2025jointly#A1 (18 actions, 84x84 gray, sticky actions off): met; the protocol is the
  preset's, and JOWA's 18-action output is kept whole in arm A.
- cheng2025jointly#A3 (held-out games are fine-tuned): **broken on purpose**: no fine-tuning;
  the question is what the pretrained model does with a borrowed embedding.
- cheng2025jointly#A5 (the frozen VQ-VAE was trained on pretraining frames): relied on and
  measured: MsPacman is out of its training data, so `recon_ratio_ms_pacman` is reported.
- cheng2025jointly#A6 (planning needs accurate dynamics and Q): planning is **not used**, for
  the reason under "Arms".

### Correctness checks (`src/checks/`, run first by `./run.sh` and `--smoke`)

- `check_protocol` (load and compare): the protocol file loads with `gtharness.protocol`, and
  its expanded fields equal `jowa2025-v2`'s at the pinned harness except `games`, `action_set`,
  `episodes_per_seed` and `policy_seeds` (the smoke's copy also `max_episode_frames`), so no
  other setting drifted.
- `check_masks` (Z3): the arms' masks as ALE action sets: B's and C's equal
  `atari-ms-pacman`'s `atari_minimal_actions` ([0, 2-9]); A's and R's are 0-17; and the effect
  map used for H2's reading (FIRE -> NOOP, DIRECTION+FIRE -> DIRECTION) is total on 0-17, onto
  the 9, with exactly two preimages each, so R is uniform over the 9 effects.
- `check_random` (Hypothesis, `derandomize=True`): `atari_random` returns only 0-17, repeats
  under the same seed, and over 18,000 draws each action's share is within 0.01 of 1/18.
- `check_bootstrap`: the bootstrap on synthetic scores of known mean gives a CI covering it, and
  the same seed gives the same interval.
- Load gate (needs the weights, so in the full run only, before any arm): the tokenizer
  reconstructs 64 frames of `atari-seaquest` (a pretraining game, which
  `2026-11-24-jowa-mac-smoke` found it reconstructs near-exactly) with `recon_ratio_seaquest`
  < 0.1, and replacing those frames with uniform noise raises it above 0.5; otherwise the run
  stops. It doesn't gate on MsPacman, whose reconstruction is a measured effect.

Smoke (`./run.sh --smoke`, under a minute once `check.sh --setup` has run and the weights and
ROM directory are present; writes only `runs/2026-11-29-jowa-mspacman-borrow/smoke/`): the
checks, then all four arms with JOWA-40M on the CPU, `float32`, through a copy of the protocol
with `max_episode_frames = 200` (50 agent steps) and 1 episode, then the aggregation into
`smoke/results.json`. CI has neither weights nor ROMs, so where they are missing the smoke runs
the checks and the aggregation on a synthetic `episodes.jsonl` and says what it skipped.

Device: MPS on the Mac, not CUDA on TheaterPC. Greedy JOWA-150M is about 55 ms a step on MPS
(KB note, Mac smoke), which fits the budget without the PC; the PC's slot queues behind X4b
and D6 W3, needs a bundle, a clone and copying back, and its bf16 CUDA numerics would buy
nothing here, since no comparison is with upstream's numbers. The MPS steps need the Mac GPU
slot (`gpu: yes`), asked of the supervisor before the first one.

Nothing vendored. The upstream JOWA code (GPL-3.0) runs from `check.sh`'s pinned clone under
`runs/`, as in `lib/gthbaselines`; the weights stay in `~/.cache/jowa`, never committed.

## Budget

Wall clock, the full run assumed at 55 ms a step for greedy JOWA-150M on MPS (the KB note's
pooled Mac figure) plus about 5 ms for the emulator and runner, and MsPacman episodes of about
1,000 agent steps for weak play (game over after 3 lives; a 108,000-frame episode would be
27,000 steps, which the 2x stop catches):

| Part | Run (min) | Reproduction (min) |
|---|---|---|
| `check.sh --setup` from the caches (venv, upstream JOWA, harness extension and test core, release build) | 15 | 15 |
| Smoke, checks, debugging while writing `src/` | 20 | 1 |
| Load gate and embedding diagnostics | 3 | 3 |
| Arms A, B, C: 3 x 32 episodes x ~1,000 steps x ~60 ms = 96 min, plus model loads; budgeted with a 30% margin for longer episodes | 125 | 125 |
| Arm R: 32 x ~800 steps at a few ms | 2 | 2 |
| Aggregation, `results.md`, `kb.py` | 5 | 4 |
| Total | 170 | 150 |

`budget_wall_min: 320`, within the brief's 600 ceiling; my share is 170, so the 2x stop is at
340 minutes of my own time.

Downloads: none of models or data. The weights (`tokenizer.pt`, `JOWA_150M.pt`, plus
`JOWA_40M.pt` for the smoke) are already in `~/.cache/jowa`, pinned in `jowa_weights.FILES`,
and outside the checkout, so the reproduction doesn't fetch them again; packages and crates
come from the uv and cargo caches, with offline flags so a miss fails instead of downloading.
Two small fetches remain in a fresh checkout's setup, which `check.sh` makes: upstream JOWA's
source at 8cb02c5 (a shallow fetch, a few MB; no local clone exists on the Mac now) and,
if pip's cache misses, the pinned `uv==0.13.10` wheel for `check.sh`'s bootstrap (about 15
MB). Budgeted at 20 MB a setup, 40 MB for the run and the reproduction (the reproduction's
drops to the uv wheel at most with `GTHB_JOWA_URL` set to the run's clone). This is above the
brief's 0: `budget_downloads_mb: 40` is an upper bound for source code and a tool, nothing
near the 1 GB that needs asking.

Revised after approval (the user, 2026-11-29: a 300 MB cap): the shallow fetch of upstream
JOWA at 8cb02c5 was 131 MB, not a few MB, because that commit's tree holds demo videos
(`static/mp4/`, 104 MB for one) and `fine_tuning_dataset.zip` (29 MB). `budget_downloads_mb:
300`: the run's share is 150 MB (the 131 MB spent, plus up to 19 MB for the uv wheel or
another cache miss), and the reproduction's up to 150 MB, so that it may fetch upstream JOWA
from GitHub as a fresh checkout does (or 0 with `GTHB_JOWA_URL` set to a local clone).

GPU: the Mac's (MPS), for the load gate and arms A-C (about 2 hours in each of the run and the
reproduction); arm R, the checks and the smoke use the CPU.
