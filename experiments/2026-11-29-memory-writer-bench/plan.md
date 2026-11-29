---
id: 2026-11-29-memory-writer-bench
title: Memory-writer benchmark (D6) - can a local LLM write a per-cluster affordance table from attempt summaries, with a Claude escalation ladder
claims: [shinn2023reflexion#C1, shinn2023reflexion#C6, zhao2024expel#C8, tan2025cradle#C4]
assumptions: [shinn2023reflexion#A1, shinn2023reflexion#A2, shinn2023reflexion#A3, shinn2023reflexion#A4, shinn2023reflexion#A5, shinn2023reflexion#A8, zhao2024expel#A1, zhao2024expel#A3, zhao2024expel#A4, zhao2024expel#A5, zhao2024expel#A7, tan2025cradle#A1, tan2025cradle#A2, tan2025cradle#A3, tan2025cradle#A4, tan2025cradle#A6]
status: proposed
gpu: yes
budget_wall_min: 2960
budget_downloads_mb: 30520
ci_smoke: true
approved:
---

# Memory-writer benchmark (D6) - can a local LLM write a per-cluster affordance table from attempt summaries, with a Claude escalation ladder

D6 asks which model should write X17's text memory: after each attempt at a game, the writer
reads what the agent observed and edits a per-cluster affordance table (does contact kill, can
it be shot, is it a pickup) plus a short strategy field. X17 itself needs play and a live
memory channel (phase P4), so D6 is decided earlier by this **writer-only benchmark (WB)**: the
writer gets the text an X17 agent would have after N attempts, and its table is scored against
an oracle table built from RAM events that the writer never sees. A second part scores X18
prompt -> table-edit fidelity. The table schema is v0, the one X16 starts from.

**Escalation ladder (user decision 2026-11-29, D6-E changed).** The user, verbatim: "start with
Qwen, and then only try haiku if necessary, (then sonnet, etc)". So:
1. **L** (Qwen3.6-35B-A3B on TheaterPC, fallback Qwen3.5-9B) is the primary arm and always
   runs, with the baselines **C** (counting heuristic) and **E** (evidence ceiling) and the
   oracle **O** for evaluation.
2. **H** (`claude-haiku-5-5`) runs only if L fails the pre-registered rule below.
3. **S5** (`claude-sonnet-5-5`) runs only if H also fails.
4. **O5** (`claude-opus-5-5`) runs only if S5 also fails.
5. If O5 fails too, the inputs or the schema are the problem, not the model: stop, and feed X16.

Each rung runs only if the one before it fails. No API arm runs in the pilot, and none runs at
all unless L fails. The first rung that passes is the D6 answer for X17. The claims are judged
on L alone (below), so their verdicts don't depend on how far the ladder climbs.

Scope: tier S (synthetic) and tier R0 (real Psikyo rollouts, sprite-group vocabulary). The R1
rerun on X4a's clusters (plus gunhed) is a separate experiment plan once X4a's atlas exists
(D6 plan task W11); it reuses this code and schema.

## Hypothesis

- **Learning from attempt outcomes (shinn2023reflexion#C1).** Reflexion's agent improves over
  consecutive trials at the same task because it reflects on each trial's outcome, while the
  memoryless baseline plateaus. We expect a writer that sees one attempt's outcome-annotated
  summary at a time, together with the table it wrote so far, to have a clearly better table
  after 8 attempts than after 1. A memoryless writer can't improve in expectation, so the gain
  is the analogue of Reflexion's gain over ReAct-only.
- **Distilled memory beats retry-with-history (shinn2023reflexion#C6).** Reflexion's ablation
  credits the reflection step with +8 points over episodic memory alone. We expect the
  incremental writer (its own table as the memory, plus the latest attempt) to beat the same
  model given the raw summaries of every attempt so far and no table.
- **Insights transfer between related games (zhao2024expel#C8).** ExpeL's insights from
  HotpotQA lift FEVER even without target demonstrations (65 vs ReAct's 63). We expect generic
  insights written in descriptor terms on gunbird to lift the writer's first-attempt table on
  s1945, and the reverse (same developer and genre, so ExpeL's shared-knowledge condition
  holds), by a small amount.
- **Text over pixels (tan2025cradle#C4).** Cradle reports that GPT-4o has trouble locating
  objects near the player in a 2D game that needs exact tile alignment. D6 keeps the writer's
  input text-only on that basis (D6-D a). We expect a current open VLM (the L model with its
  vision projector), asked to locate the objects near the player on real shmup frames, to
  miss most of them at tile precision, which would back the text-only choice.

## Success criteria

All four claims are judged on arm **L** (whichever local model the pilot's fallback rule
settles on), on tier **R0**, name withheld, unless a line says otherwise. Metric definitions:
- `f1` of a table: the mean over the three affordances (contact is deadly, shootable, pickup)
  of the exposure-weighted F1 against the oracle, each cluster weighted by its on-screen
  frame count in the history (the `frequency` descriptor). A field the writer leaves unset or
  `unknown` counts as a negative prediction.
- `learning_gain_l`: mean over R0 histories of (`f1` after attempt 8 minus `f1` after attempt
  1), each history's value first averaged over its sampling repeats.
- `reflection_gain_l`: mean over R0 histories of (`f1` after attempt 8 of L minus `f1` after
  attempt 8 of the history-only ablation Lh), paired by history and repeat.
- `transfer_gain_l`: mean over R0 target histories of (`f1` after attempt 1 with the other
  game's insights in the prompt minus `f1` after attempt 1 without them, the latter from L's
  main run), paired by history and repeat.
- `vlm_loc_recall`: over the probe's frames, the share of ground-truth objects within 48 px
  of the player's centre whose position the local VLM reports within 12 px (Psikyo sprites sit
  on a 16 px grid; 12 px is three quarters of a tile).
- A `_lo` / `_hi` suffix is the 95% percentile bootstrap interval of the metric: 10,000
  resamples of histories, stratified by game, `numpy.random.default_rng(20261129)` made fresh
  per interval.

- shinn2023reflexion#C1: supports if learning_gain_l_lo > 0 and learning_gain_l >= 0.05; contradicts if learning_gain_l_hi < 0.02; otherwise inconclusive.
- shinn2023reflexion#C6: supports if reflection_gain_l_lo > 0 and reflection_gain_l >= 0.03; contradicts if reflection_gain_l_hi < 0.02; otherwise inconclusive.
- zhao2024expel#C8: supports if transfer_gain_l_lo > 0; contradicts if transfer_gain_l_hi < 0; otherwise inconclusive.
- tan2025cradle#C4: supports if vlm_loc_recall < 0.5; contradicts if vlm_loc_recall >= 0.8; otherwise inconclusive. If no vision projector for the L model exists in the official repos (Method, "Downloads"), the metric is not computed and the verdict is inconclusive.
- tolerance learning_gain_l: 0.05
- tolerance learning_gain_l_lo: 0.06
- tolerance learning_gain_l_hi: 0.06
- tolerance reflection_gain_l: 0.05
- tolerance reflection_gain_l_lo: 0.06
- tolerance reflection_gain_l_hi: 0.06
- tolerance transfer_gain_l: 0.04
- tolerance transfer_gain_l_lo: 0.05
- tolerance transfer_gain_l_hi: 0.05
- tolerance vlm_loc_recall: 0.08

**D6 decision rule (pre-registered "not good enough" rule; frozen on approval).** It decides
the ladder, not a claim. A rung (L, then H, S5, O5) **passes** when all five hold, computed on
R0, name withheld, after 8 attempts (tier S is diagnostic only):
1. `f1_at8_<arm>` >= max(0.75 x `f1_at8_e`, `f1_at8_c` + 0.10), where `e` is the evidence
   ceiling and `c` the counting heuristic.
2. `deadly_recall_<arm>` >= 0.85 and `false_harmless_<arm>` <= 0.10: exposure-weighted recall
   of oracle-deadly clusters, and the exposure-weighted share of oracle-deadly clusters the
   writer explicitly labels harmless (the costly error in play).
3. `learning_gain_<arm>_lo` > 0 (as defined above, for that arm).
4. X18: `x18_exact_<arm>` >= 0.90 on the 110 unambiguous prompts and
   `x18_no_collateral_<arm>` >= 0.95.
5. `schema_valid_<arm>` >= 0.98 of calls valid after at most one retry.

If L passes, L is the D6 answer and no API arm runs. If L fails, H runs; and so on up the
ladder as above. A known-vs-unknown gap (s1945 and gunbird against tier S) larger than 0.15 F1
is reported as prior leakage, not as a reason to escalate. A rung whose cost cap stops it
before it finishes gives the rule no answer for that rung: the run stops and goes back to the
user rather than raising the cap or skipping the rung.

Reproduction tolerances for the rule's L metrics (so a rerun reproduces the ladder decision
too; the claim verdicts and the rule's L outcome must both be the same):
- tolerance f1_at8_l: 0.05
- tolerance f1_at8_c: 0
- tolerance f1_at8_e: 0
- tolerance deadly_recall_l: 0.06
- tolerance false_harmless_l: 0.05
- tolerance x18_exact_l: 0.04
- tolerance x18_no_collateral_l: 0.03
- tolerance schema_valid_l: 0.02

C and E are deterministic functions of the R0 summaries, which are deterministic given the
rollout seeds and the harness commit, hence tolerance 0.

## Method

### Arms

| Arm | Model | Setting | When it runs |
|---|---|---|---|
| L | Qwen3.6-35B-A3B UD-Q4_K_M on TheaterPC (fallback Qwen3.5-9B Q4_K_M) | llama.cpp `llama-server`, thinking on with a 2,048-token thinking budget, JSON-schema grammar, the sampling settings the model card recommends for thinking mode, `--parallel 4` | always (pilot and full run) |
| C | counting heuristic, no LLM | rules over the same summaries: >= k = 2 deaths with the cluster overlapping the player -> deadly; vanish within 10 frames after a player-shot overlap and before a score delta -> shootable; vanish on player contact with no life lost -> pickup | always |
| E | evidence ceiling | the oracle table restricted to the fields for which the summaries hold at least one decisive event (the three event types C counts); other fields unset | always |
| O | oracle table | from RAM events, eval only (below) | always; `f1` 1.0 by construction |
| Lh | as L | no table in the prompt: the raw summaries of attempts 1..k, and the writer outputs the full table at each k | full run, R0 name withheld only (C6) |
| Lx | as L | attempt 1 only, with the other game's insights (the `insights` field of the paired source history's attempt-8 output) in the prompt | full run, R0 name withheld only (C8) |
| Lv | the L model with its vision projector | frames, no text descriptors (C4 probe) | full run, 200 frames |
| H | `claude-haiku-5-5` | adaptive thinking at the default effort (medium), structured outputs (`output_config.format`, the same JSON schema), Message Batches API, cached system prompt | only if L fails the rule |
| S5 | `claude-sonnet-5-5` | as H, effort set to medium explicitly (its default is high) | only if H fails |
| O5 | `claude-opus-5-5` | as H, effort medium | only if S5 fails |

Thinking tokens count as output and are recorded per call. L against a Claude rung compares
the configurations a user would actually run, not equal thinking budgets (Claude 5.5 thinking
can't be turned off); `results.md` reports F1 against thinking tokens per arm. If the pilot
shows L truncating at the thinking budget on more than 10% of calls, that is reported; the
budget isn't changed after approval.

### Writer input and output (text only; never RAM)

- **Input per call:** a fixed system prompt (task, schema, the edit operations; about 1.5K
  tokens, cached); opaque cluster ids (`c17`) with perceptual descriptors (size, dominant
  colours as names, speed and heading statistics, screen region of appearance, frequency);
  the latest attempt's summary: deaths (time, stage, the clusters within r = 48 px of the
  player with distance and closing speed, the overlapping cluster if any), score deltas with the
  clusters that vanished in the preceding 10 frames and whether a player shot overlapped them,
  contact events without a death, stage reached, survival time; and the current table. Lives,
  score and stage are outcome signals the environment gives any agent (as ALE does), so they
  are inputs; everything else from RAM, the owner plane and the sprite codes is eval only.
- **Output:** a list of table edits (`set c17.contact = death`, with a confidence in [0, 1]),
  the strategy field (<= 300 characters, with structured items: priority targets, pickups to
  collect, bomb trigger), and `insights`: at most 5 generic rules written in descriptor terms
  that would help on another game of the genre, with no cluster ids (used by Lx only, scored
  nowhere else). Edits instead of a full table keep the output short and match X18's interface.
- **Protocol:** one call after each of attempts 1..8 (incremental, Reflexion-style). Name
  withheld (primary) and name shown on every real game. Zero-attempt probe: descriptors only,
  name withheld and shown, scored as an attempt-0 table.

### Oracle (eval only)

Per cluster, from RAM and the sprite tables: deadly when a RAM lives decrement happens while the
cluster overlaps the player; shootable when it vanishes after a player-shot overlap with a RAM
score delta (hits = overlaps before the vanish, score on kill); pickup when it vanishes on player
contact with no life lost. The same code later becomes X16's training-time oracle. Oracle
agreement with a sprite-code-only oracle (a death cue from the player sprite's explosion code)
is reported on R0 as a check on "overlap at death is not causation".

### Input tiers

| Tier | Vocabulary | Attempts | Games, histories | Repeats | Committable |
|---|---|---|---|---|---|
| S | invented clusters and affordances: a seeded generator (15-40 clusters per game) with confounds: several clusters near each death, rare clusters, shootable-and-deadly clusters, decoys; descriptors tied to affordances by a shared genre model, so generic insights exist | simulated from an event model | 48 generated games (seeds 0-47), 1 history each | 1 | yes (no ROM data) |
| R0 | Psikyo sprite (code, palette) groups as stand-in clusters (privileged perception: an upper bound on X4a's) | real: scripted and random rollouts | gunbird and s1945, 6 histories x 8 attempts each (histories 0-3 scripted, 4-5 random) | 2 sampling repeats | no (`runs/` only) |

- **R0 rollouts (D6-F a).** `gth evaluate` with `--record --sprites yes --sprite-masks yes` on
  the Mac, CPU only, from the run's own code: a scripted policy (fire held, a dodge heuristic
  over screen pixels, a bomb on a timer) and a uniform random policy, rollout seed
  `1000 + 8 x history + attempt`. One attempt is one credit from the game's `[reset]`. The
  user's own play sessions, when they exist, are extracted and reported as a separate tier
  (`R0u`) and never enter the criteria or the rule, since `run.sh` can't reproduce them.
- **R0 acceptance check** (when extracted, before any writer call): per game, >= 5 distinct
  killer clusters and >= 30 deaths over its 6 histories. If either game fails it, the run
  stops before the pilot and goes back to the user (options then: user sessions, more
  scripted variety, or S as the main tier); the experiment isn't redesigned in the run.
- **Prior-knowledge controls:** name withheld (primary) against name shown on R0 (the gain is
  the leakage estimate); the zero-attempt probe; known (s1945, widely documented, and gunbird)
  against unknown (tier S, invented: no leakage possible). Every metric is reported per game.

### X18 part

120 prompts over S and R0 tables (`src/x18/prompts.jsonl`; real-game prompts reference cluster
ids only, so the file stays ROM-free): 80 templated with known expected edits ("never bomb",
"collect every power-up", "c12 takes three hits") and 40 paraphrases drafted by a helper and
checked by the supervisor, 10 of which are deliberately ambiguous and scored for asking or
abstaining, not for edits. `x18_exact_<arm>`: share of the 110 unambiguous prompts whose edit
set equals the expected one; `x18_no_collateral_<arm>`: share of those 110 with no edit outside
the expected fields. 3 sampling repeats per prompt, each scored, then averaged.

### C8 transfer (Lx)

For target game B, history i and repeat r, the source is game A's history i, repeat r: the
`insights` list from L's attempt-8 call there (name withheld). Lx makes the attempt-1 call on
B with those insights in the prompt and no other change; the attempt-1 call of L's main run is
the paired control. 12 target histories x 2 repeats = 24 calls. This is ExpeL's transfer
without target demonstrations (65 vs 63 in zhao2024expel#C8); the variant with fixed target
few-shot examples isn't run.

### C4 vision probe (Lv)

200 frames (100 per R0 game) drawn with `numpy.random.default_rng(7)` from the R0 recordings
among frames with >= 2 non-player objects within 48 px of the player. Each frame goes to the L
model through `llama-server --mmproj` as a PNG at native resolution, with the player's
position given in pixels and the request to list the (x, y) centre of every enemy, bullet or
item within 48 px of it (JSON schema output). Ground truth: centres of the R0 vocabulary's
objects not owned by the player, from the sprite tables. Matching is one-to-one, greedy by
distance, within 12 px; `vlm_loc_recall` is matched over ground-truth objects, and precision
is reported alongside. Frames go over the LAN to TheaterPC only, never to an API. One call
per frame, same sampling seed scheme.

### Pilot, gates and the full run

- **Pilot** (10%): S games 0-4, gunbird histories 0-5 name withheld with 1 repeat, 12 X18
  prompts, 20 vision frames; arms L, C, E, O only. Gates: decode speed (the fallback rule),
  schema-valid rate (if < 0.9, stop and report: the schema or prompt is the problem, and the
  user decides), wall clock per call against this budget (stop if the projected full run
  exceeds 2x the run share). Pilot outputs are discarded; the full run starts from a clean tree.
- **Fallback rule (pre-committed, D6-A b):** if Qwen3.6-35B-A3B fails to load or the pilot
  measures below 15 tok/s steady-state decode per slot, L becomes Qwen3.5-9B Q4_K_M fully on the
  GPU for the whole run, and `results.md` says so. Speeds are steady-state, measured after the
  model load and the first calls.
- **Full run:** S, R0 (both name conditions), zero-attempt probes, X18, Lh, Lx, Lv; then the
  rule on L. **Ladder:** if L fails, the experimenter reports to the supervisor (the user then
  creates the Console key, D6-C a, needed only from here on), and H runs: pilot subset first
  (cost per call against the estimate below: stop at 2x), then the R0 stage, S and X18 as for
  L. If H fails, S5 runs on R0, X18 and the R0 probes (S skipped: the rule doesn't use it), pilot
  subset first; then O5 the same way if S5 fails. Approval of this plan covers every rung and
  its cap; the experimenter tells the supervisor when each rung starts and ends.
- **Repetitions and seeds:** S 1 repeat; R0 and Lh/Lx 2 sampling repeats; X18 3; probes 2.
  llama-server `seed` per request = `zlib.crc32(call key) + repeat` (stable across runs; not
  `hash()`); Claude calls have no seed, so their repeats are independent samples. S generator
  seeds 0-47; rollout seeds as above; bootstrap seed 20261129; frame sampling seed 7. All seeds
  go into `results.json`.

### Claude client, caps and what leaves the machine (D6-C a, D6-D a)

- **Billing:** an API key from the Console org linked to the Max plan (its monthly API credit is
  spent first; requests stop when it runs out), created and stored by the user (macOS Keychain
  or an env file outside every repo), read by `src/clients/claude.py` and never logged. Signed-in
  `claude -p` isn't used.
- **Prices** (Anthropic first-party, per million tokens, from the price table cached
  2026-11-03 in Claude Code's `claude-api` skill; `src/clients/prices.py` carries it with that
  date, and the experimenter rechecks it against the live pricing page before the first API
  rung, recording any change in `results.md`):

  | Model | Input | Output | Batch API |
  |---|---|---|---|
  | `claude-haiku-5-5` | $0.10 (prompts <= 100K tokens) | $0.50 | 50% off both |
  | `claude-sonnet-5-5` | $2.00 (cache read $0.10) | $10.00 | 50% off both |
  | `claude-opus-5-5` | $4.00 (cache read $0.20) | $20.00 | 50% off both |

- **Per-rung caps (conditional: a rung spends nothing unless the rung below it failed).** The
  client keeps a cost ledger per call (tokens x the price table) and refuses any request that
  would take the rung past its cap:

  | Rung | Calls | Expected cost (run) | Hard cap (run) | Reproduction spot check (cap) |
  |---|---|---|---|---|
  | H | ~1,300 (S, R0, probes, X18; pilot subset first) | ~$1 | $5 | $1 |
  | S5 | ~750 (R0, R0 probes, X18; pilot subset first) | ~$9 | $25 | $3 |
  | O5 | ~750 (as S5) | ~$18 | $45 | $5 |

  Worst case, every rung plus its spot check at the cap: $84, inside the $100 monthly credit.
  Expected worst case (every rung runs): about $30.
- **What leaves the machine.** To Anthropic (H, S5, O5 only): text summaries of R0 (cluster
  ids, numeric descriptors, event counts and times; the game name only in the name-shown
  condition) and tier S. No frames, crops, RAM or ROM bytes. Every payload is logged: the full
  request body under `runs/2026-11-29-memory-writer-bench/payloads/<arm>/` and a line per call
  (sha256, bytes, tokens, cost) in the ledger; `results.json` gets the per-arm totals (calls,
  bytes, tokens, dollars). To TheaterPC (L, Lh, Lx, Lv): the same text, and the probe frames
  for Lv, over `ssh -L 8080:127.0.0.1:8080 theaterpc` inside the LAN; the server binds
  127.0.0.1 only.
- **Fair use and the public repo.** Recordings, shards, summaries, oracle tables, frames and
  model outputs on R0 stay in `runs/2026-11-29-memory-writer-bench/` (git-ignored) on the Mac
  and under `D:\research\llm\` on the PC. The repo gets the plan, the code, tier S data and
  aggregate metrics and figures made from aggregates (no frames, no per-cluster tables of real
  games, no sprite crops). `run.sh` refuses to write R-tier files under `experiments/`, and a
  check greps the committed results for cluster tables keyed by real game names.

### Where it runs

The runner (`run.sh`) runs on the Mac: rollouts and extraction on CPU, scoring, and the
writer clients. Only the model server runs on TheaterPC, so this experiment is reproduced from
a fresh Mac clone with an empty `runs/` against the same server setup, not from a PC clone
(docs/experiments.md, "TheaterPC", assumes the run itself is on the PC). PC setup (D6 plan task
W3): the llama.cpp prebuilt Windows CUDA 13.x build and its cudart under
`D:\research\llm\llama.cpp-<build>\`, weights under `D:\research\llm\models\`, no admin and
nothing on C:; a start/stop script there; the measured setting (`--n-cpu-moe`, `-ngl 99`,
`--flash-attn on`, ctx 32K for Lh) and tok/s recorded in `decisions/winpc.md` and in
`results.md`. The full run records the llama.cpp build, every model file's sha256 and the
server command in `results.json` `env`, and refuses a model file whose sha256 isn't the one
the pilot recorded. L runs never overlap the user's play sessions (32 GB RAM, ~13 GB of it for
the experts) and use the PC GPU slot. Mac runs: peak RSS sampled with psutil and a hard abort
at 4 GB (the 16 GB Mac crashed under X4a), `df` checked before the rollouts (outputs capped at
3 GB), and nothing on the Mac GPU. The R0 summaries carry the `inputs` fingerprint of the
commit that made them, and the writer stage refuses a mismatch.

### Downloads

All to TheaterPC `D:\research\llm\` only, from the official Qwen, ggml-org or unsloth Hugging
Face repos and the ggml-org/llama.cpp GitHub releases, with URL, revision and sha256 of every
file recorded: llama.cpp CUDA build + cudart (~600 MB, MIT); Qwen3.6-35B-A3B UD-Q4_K_M
(22,100 MB, Apache-2.0); Qwen3.5-9B Q4_K_M (6,200 MB, Apache-2.0, the pre-committed fallback,
downloaded up front per D6-A b); the Qwen3.6-35B-A3B vision projector (mmproj, BF16/F16,
~900 MB, Apache-2.0) for the C4 probe; and, only if the fallback triggers, the Qwen3.5-9B
projector (~600 MB). The projector's size is checked on the repo page before downloading. If
no official repo ships a projector for the L model, the probe isn't run (C4 inconclusive);
community conversions aren't used. On the Mac: the pinned venv (~60 MB).

### Code layout (`src/`)

`src/schema.py` (table v0, edit ops, JSON schema export used by every client), `src/synth/`
(tier S generator and attempt simulator), `src/rollouts/` (scripted and random policies),
`src/extract/` (summaries and the oracle from recordings; the vocabulary is pluggable: sprite
groups now, X4a clusters for the R1 plan), `src/score/` (F1, deadly recall, false-harmless,
learning curve with bootstrap, C, E, X18 scoring, the rule), `src/clients/` (`claude.py`:
Messages and Batch APIs through the pinned `anthropic` package, structured outputs, cached
system prompt, effort, cost ledger and caps, payload log; `local.py`: llama-server's
OpenAI-compatible endpoint with the schema, timeouts and tok/s logging; `prices.py`),
`src/prompt.py` (shared prompt, name shown/withheld switch), `src/x18/`, `src/checks/`.

### Correctness checks (`src/checks/`, run first by `run.sh` and `run.sh --smoke`)

- `check_scorer_props` (Hypothesis, `derandomize=True`): `f1` is invariant under any
  permutation of cluster ids; scoring an edit list applied to a table equals scoring the
  materialised table; applying the same `set` edits twice is idempotent; exposure weights of 1
  reduce `f1` to the unweighted macro-F1.
- `check_scorer_cases`: hand-built tables with known F1, recall and false-harmless values.
- `check_synth_determinism`: the same seed gives byte-identical games and attempts; E >= C on
  every generated game of the smoke set.
- `check_oracle_case`: the oracle on a hand-built synthetic shard fixture (a death on overlap,
  a kill with a score delta, a pickup).
- `check_guard`: R-tier writes under `experiments/` are refused; the committed-results grep
  finds a planted real-game cluster table.
- `check_clients_stub`: both clients against recorded responses (no network): schema
  validation and the one retry, cost ledger arithmetic, the cap refusal, the payload log
  writing one entry per call.
- Load check (full run only, not in `src/checks/`): once the server is up, a canned tier S game
  in which every cluster has 5 decisive events must give L `f1` >= 0.9, and the server must
  report the expected model file; the run stops otherwise. This is a sanity gate on the
  deployment, not on an effect the experiment measures.
- No SymPy, gradient or Z3 check applies: no derivation, no custom gradient, and the discrete
  properties (edit application) are covered by the Hypothesis properties.

The smoke (`./run.sh --smoke`, CI): checks, then 2 tiny S games through C, E, O and the
recorded-response stub writer, the scorer and the rule; no network, under a minute, writes only
under `runs/2026-11-29-memory-writer-bench/smoke/`.

### Assumptions

- shinn2023reflexion#A1 (reset and retry the same task): met, 8 attempts at the same game from
  the same reset.
- #A2 (an evaluation signal per trial): met, deaths, score and stage per attempt in the summary.
- #A3 (text observations): met for every writer arm; the summaries are text.
- #A4 (a strong LLM): met to the extent a 35B MoE is strong (vendor GPQA 86); if the fallback
  9B model runs, `results.md` says the claims were judged on a weaker model.
- #A5 (the memory fits the prompt): met, the table and strategy field are about 1K tokens; Lh's
  full history (up to ~24K tokens) fits the 32K context.
- #A8 (evaluated on the task the reflections were written for): met for C1 and C6; Lx
  deliberately leaves it, but that arm tests zhao2024expel#C8, not a Reflexion claim.
- zhao2024expel#A1 (text, deterministic environments): met; the emulator is deterministic given
  the rollout seeds.
- #A3 (single-attempt evaluation): met, Lx is scored at attempt 1.
- #A4 (insights fit the context): met, at most 5 short insights.
- #A5 (a strong closed LLM extracts the insights): broken on purpose: L writes them, since the
  claims are judged on the local arm; if the ladder reaches a Claude rung, its Lx-equivalent
  isn't run (cost), and `results.md` notes the gap.
- #A7 (shared knowledge, few target examples): shared knowledge met (same developer, genre and
  vertical-scroller conventions); the target few-shot variant isn't run (the no-demonstration
  number is the one tested).
- tan2025cradle#A1 (GPT-4o as the backbone): broken on purpose: frames may not leave the
  machines (D6-D a), so the probe uses the local model's vision; a verdict says something
  about a current open VLM on our frames, not about GPT-4o.
- #A2 (game paused while the model responds): met trivially, the probe runs on recorded frames.
- #A3 (human judges): broken on purpose: automatic ground truth from the sprite tables, which is
  stricter and reproducible.
- #A4 (per-environment scaffolding): met in spirit; the probe gets the player position and a
  task-specific prompt, nothing else.
- #A6 (one or a few actions per call): not applicable (no actions); one frame per call.

### Domain-repo code

game-transformer-harness: the Psikyo RAM maps (`[ram.score]`, `[ram.lives]`, `[ram.stage]` for
gunbird and s1945; D6 plan task W2), on a harness branch through its review, merged before the
full run; the run records that merged sha in `commits`. Nothing is vendored.

## Budget

Estimates use the call sizes of the D6 plan: a writer call is ~6K tokens in (1.5K cached system
prompt and schema, 1.5K descriptors, 2-4K summaries, 1K table) and ~2K out (~1.5K thinking and
0.5K edits); an X18 call ~3K in and 1K out; a vision call ~1.8K in (image plus prompt) and
~0.6K out. L's speeds are unmeasured until W3: 45 tok/s aggregate decode over 4 slots and
600 tok/s prefill with the experts on the CPU are assumptions, and the pilot gate stops the run
if they are far off.

**L calls (full run):** S 48 x 8 = 384; R0 2 games x 6 histories x 8 attempts x 2 name
conditions x 2 repeats = 384; probes 56; Lh 192 (12 histories x 8 x 2); Lx 24; X18 360
(120 x 3); Lv 200. 1,600 calls, ~2.56M output tokens and ~7.6M uncached prefill tokens (Lh's
growing histories add ~2M). Pilot: ~120 calls, ~0.2M out, ~0.6M prefill.

| Item | Run (min) | Reproduction (min) |
|---|---|---|
| Server start, model load, load check | 15 | 15 |
| Pilot (decode ~75 + prefill ~17) | 92 | - |
| L full: decode 2.56M / 45 tok/s | 948 | 948 |
| L full: prefill 7.6M / 600 tok/s | 211 | 211 |
| R0 rollouts on the Mac (96 episodes, 4 jobs) and extraction | 75 | 75 |
| Checks, smoke, scoring, bootstrap | 15 | 15 |
| **Unconditional subtotal** | **1,356** | **1,264** |
| Ladder, conditional: up to 3 rungs x (pilot subset 15 + Batch API turnaround ~60) | 225 | - |
| Ladder, conditional: reproduction spot check (highest rung, pilot subset) | - | 30 |
| **Share** | **1,581** | **1,294** |

`budget_wall_min` 2,960 = 1,581 + 1,294 rounded up with 85 minutes of slack, about 2% (the
rung turnaround is the least certain item). The planner's ~1,500 covered the run alone with H
in every stage; the new ladder moves the API arms behind L, and this plan adds Lh, Lx and Lv
(~280 minutes of L time) to test C6, C8 and C4, and counts the reproduction. With the fallback
9B model, L's time roughly halves.

**Reproduction scope.** The supervisor's reproduction reruns everything unconditional (L, C,
E, O, Lh, Lx, Lv, from a fresh clone with an empty `runs/`, rollouts included) and, if the
ladder climbed, only the highest rung that ran, on its pilot subset, as a spot check of the
recorded rung metrics (API outputs aren't seedable, and a full rerun of every rung would
double the API spend). The ladder's lower rungs aren't rerun.

**Downloads** (MB):

| Item | Run | Reproduction |
|---|---|---|
| llama.cpp CUDA 13.x build + cudart (PC) | 600 | 0 (outside the checkout) |
| Qwen3.6-35B-A3B UD-Q4_K_M (PC) | 22,100 | 0 |
| Qwen3.5-9B Q4_K_M, the fallback (PC, up front per D6-A b) | 6,200 | 0 |
| Qwen3.6-35B-A3B mmproj (PC, C4 probe) | 900 | 0 |
| Qwen3.5-9B mmproj (PC, only if the fallback triggers) | 600 | 0 |
| Mac venv (anthropic, httpx, numpy, hypothesis, pillow, psutil, jsonschema) | 60 | 60 |
| **Total** | **30,460** | **60** |

`budget_downloads_mb` 30,520. The user approved ~29 GB for D6-A b (2026-11-29); the two
vision projectors (~1.5 GB, of which ~0.6 GB only with the fallback) are beyond that and need
the user's OK with this plan. Without them, C4 is dropped from `claims` and the total is
28,960. The weights live outside the checkout, so the reproduction downloads only the venv.

**GPU:** `gpu: yes` for the TheaterPC RTX 3080 (llama-server); the run asks the supervisor for
the PC GPU slot before the first L step and releases it after. Nothing uses the Mac GPU.

**API dollars:** conditional, per rung, as in Method ("Per-rung caps"): $0 unless L fails;
caps $5 (H), $25 (S5), $45 (O5) for the run and $1 / $3 / $5 for the reproduction's spot
check; $84 at most if every rung runs to its cap.
