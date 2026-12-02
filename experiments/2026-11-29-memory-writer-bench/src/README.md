# src

The layout is in `../plan.md` ("Code layout"); conventions live in each module's docstring.

## Extraction (R0)

`python -m extract.r0` (from `src/`; usage in its docstring) turns one game's native v5 shards
(`--sprites yes --sprite-masks yes`, `--obs-size` the board's screen, `--crop none
--orientation 0 --maxpool no --grayscale no`) into `game.json`, `history.json` and
`oracle.json` in tier S's formats under `runs/<experiment>/tiers/`. RAM (`lives`, `score`,
`stage`) is read only for outcomes and labels, never as a policy input. Every output carries
`extract.guard.MARKER` and holds ROM-derived data: `guard.out_dir` refuses paths outside
`runs/`, and `check_guard` greps the repo's tracked and untracked files for the marker and for
an R-tier `tier` field. It can't see R-tier tables rendered into markdown (no marker, no
field), so `results.md` reports R0 aggregates only, never per-cluster rows.
`check_oracle_case` runs the whole path on `checks/shard_fixture.py`, a synthetic shard with
invented codes.

Runs with lives > 0 that the recorded inputs don't drive (an attract demo: s1945 sets lives
there too) are no attempts: `roles.controlled` fits the player on each run alone, and runs
that fail are left out of the attempts and of the player and shot fit (`attempts_uncontrolled`
in `stats.json`). Shards a driver history wrote are ordered by its `done.json`; each attempt
records `history` and `history_attempt` (its rank among the kept), and `stats.json` reports
`per_history` (kept and dropped) and `drop_bias` (the dropped attempts' lengths and death
times next to the kept ones').

Groups that belong to the player are never clusters (`roles.untracked`): the player's own
frames (`grown`, frames that replace a fitted frame in place), its shots, and the player-owned
groups (`owned`): ones that spawn on or within 16 px of the player box, or that stay beside it
(within 24 px) and step with it while it moves (trails, side shots, option ships), ones whose
spawns follow the bomb slot (at least 95% of at least 20 spawns within 180 frames of an
isolated press, one with no press in the 240 frames before; spawns near a press that isn't
isolated are left out), and frames that replace an owned sprite in place. They get no killer, hazard or pickup credit and are never a death's
cause. `roles.json` lists each with the share that put it there.

Clusters are objects, not keys (`extract/objects.py`, its docstring has the thresholds). Keys
the tracker follows as one object, alternating (animation frames, a hit-flash palette), and
keys drawn touching at one offset in most frames showing both (a sprite built from several)
are merged; the cap (`--max-clusters`) then keeps the most exposed objects. Keys drawn at a
few fixed places (the score, the lives icons) are HUD and get no cluster; clusters that move
with the scrolling background are ground and are never a death's cause or a pickup.
`roles.json` lists each cluster's keys, the HUD keys, the ground clusters and the links;
`stats.json` `objects` counts them. A death's cause is the overlapping cluster with the most
of its own box on the player (a bullet inside the ship's box beats a large sprite it
grazes).

`python -m extract.accept --runs <runs/experiment>` (or `run.sh --r0-accept`) prints the
plan's R0 acceptance per game from `tiers/r0/<game>/stats.json`: at least 5 distinct killer
clusters, 30 deaths and 12 clusters. It exits 1 when a game fails. Both games failed it
(2026-12-01), so under the plan's Decision D6-R0 tier S is the main tier and R0 a descriptive
one: the failure is reported with R0's metrics in `results.md` and no longer stops the run.

## R0 rollouts

`python -m rollouts.driver` (from `src/`, under the experiment's venv with `uv` on `PATH`;
usage in its docstring) records the plan's R0 histories and exports them as the native shards
`extract.r0` reads, under `runs/<experiment>/rollouts/<game>/h<h>/shards/`. Each history keeps
a `done.json` (per attempt: shard, frames, controlled; bytes, wall time), and a rerun skips
finished histories. An attempt `roles.controlled` rejects is topped up by further attempts
until 8 are controlled, at most 16 tries per history (`--max-tries`); `--jobs` (4, the plan's)
histories run at once. The recordings are deleted once their shards open.
- `rollouts.games` writes a games dir under `runs/`: the harness's gunbird and s1945 configs,
  whose `[reset]` is a stub, with a reset that credits, starts and picks the ship. It refuses
  a harness config that is no longer that stub.
- `rollouts.play` runs under the harness's Python. It is `gth evaluate`'s episode loop on
  `RetroEnv` with `Record`, because `gth evaluate` raises KeyError `sha1` on arcade zip
  content at the pinned harness (065b9fe). An episode ends 60 frames after `lives` reaches 0,
  so the shard keeps lives-0 samples: the export drops each recording's last frame, and
  `extract.r0` needs a lives-0 sample to count an attempt as whole. A row's `frames` is the
  played part; `tail_frames` holds the tail. `check_rollouts` drives the loop on a fake env.
- `rollouts.policy` holds the scripted policy (tapped shot, ship held down with a small
  vertical bob, a pixel-motion dodge, a bomb timer) and the random one. The bob lets the
  player fit see a down input move the ship. Without it the ship sits pinned at the bottom
  edge, and `roles.controlled` drops more short attempts as not driven by the inputs. Both
  see pixels only. Attempt `a` of history `h` is seeded `1000 + 8 h + a`, and top-up attempt
  `a` (8 to 15) `2000 + 8 h + (a - 8)`, a range no first attempt uses.
  `check_rollouts` covers them and `rollouts.games` without the harness.

## X18 prompts

`x18/prompts.jsonl` is generated by `python -m x18.build --write` (from `src/`; the format is in
its docstring), never edited by hand except for the 40 helper slots' `instruction`. A rerun keeps
that text, and `check_x18_prompts` fails if the file and the generator disagree.
- 80 templates over the S oracle tables of games 0-7 and over the R0 games. R0 prompts name
  cluster ids c1-c12 only.
- 30 paraphrase slots and 10 ambiguous slots. `build.load()` refuses unfilled slots, so a run
  can't start with a partial set.
- Scoring (`score/x18.py`) compares the output's and the expected edits' **net effect on the
  prompt's base table**, so an edit the base already holds is neither required nor penalised.
  The R0 templates are written blind (the R0 oracle isn't in git), and some of their facts can
  already be in the real oracle.
- The X18 runner gets its bases from `build.run_bases(prompts, r0_tables)`. It refuses an R0
  table without all of c1-c12, and it lists the R0 prompts whose expected edits are wholly or
  partly held already (`r0_noop`, `r0_partial_noop`).
- `score_set` requires the no-op list (`noop=r0_noop`) and leaves those prompts out of
  `x18_exact` and `x18_no_collateral`. They would hand a writer that never edits free credit:
  the R0 oracle's default (`harmless`, not shootable) makes the R0 harmless and shootable-no
  prompts no-ops, about 8 of the 110. It reports them apart as a no-contradiction rate.
  W8 (the X18 run) reports which prompts were no-ops and which partly held, and the smaller
  denominator, in results.md (a plan deviation: the plan scores all 110).
- For the X18 prompt renderer: x18-111 ("the red one") and x18-117 ("the boss") stay ambiguous
  only if the rendered table shows no colour, size or other descriptors.

## Runner

`run.sh` modes (its header lists them; `bench/main.py` holds the stages, `bench/aggregate.py`
the results). Outputs go under `runs/<experiment>/` only: `rollouts/` and `tiers/` (R0 data,
reused while their `fingerprint.json` matches the running `inputs`), `pilot/<profile>/` and
`full/<profile>/` (one `store.jsonl` of every call's parsed record per stage, the per-worker
ledgers and payload logs in `w<i>/`), `full/lv/`, `pilot/pilot.json` and `full/run.json`.

- **Resuming.** A rerun of `--pilot` or `--full` loads every stored call and makes only the
  missing ones; `invocations.jsonl` (one per mode) sums the wall clock over invocations and
  refuses a resume over other `inputs` (as `lib/gthrun` does; it isn't imported, since it needs
  Python 3.12 and a `uses_lib` plan key). Delete `runs/<experiment>/<mode>/` to start over. A
  full run resumes only with the profile it started with, and `--full --profile` must be the
  profile `pilot/pilot.json` chose (and the pilot must have proceeded); without a
  `pilot.json` the profile is recorded as the operator's choice in `full/run.json`.
- **Server.** One llama-server at a time, as a `tools/pc/launch.py` job (`bench/server.py`):
  file hashes and `/props` are checked at each start, and every text-server start runs the
  load check (`bench/loadcheck.py`; the plan asks it of the full run, the pilot runs it too).
  Its calls go to a store of their own per server start (`<stage>/loadcheck/<invocation>-<n>/`),
  so a resumed run checks the server it just started rather than replaying an earlier answer.
  A call that fails on the server side waits for the server to come back (the launcher resumes
  the job) and is retried once; otherwise the run stops (`ServerLost`) and a rerun resumes.
  `--stop-server` clears a crashed run's job.
- **Guards.** The Mac's RSS over 4 GB exits 3, the outputs over the disk cap exit 5
  (`bench/macguard.py`); a gate stop exits 4, a failed load check 6 and an orientation fit
  Lv can't use 7. The disk cap is `macguard.DISK_CAP_GB` (the plan's 3 GB) with
  `DISK_DECISION` next to it (None while the user's D6-DISK answer is pending; results.md's
  D6-DISK line is built from both, and a cap other than 3 GB without a decision is refused):
  before any rollout, `r0data.rollout_room` adds the rollouts still to make (`ROLLOUT_PEAK_GB`
  per game still to do, less what those games' rollouts already hold) to what's under `runs/`
  and stops with exit 5 when that passes the cap, before a server starts.
- **Lv.** Frames are turned upright before they go to the VLM: Psikyo's vertical shooters are
  stored sideways, and the harness's `orientation` is a stub, so the quarter turns come from
  the extraction's `roles.json` (`up` and `right`, fitted from the inputs; `vision.quarter_turns`),
  and the player and the truth objects are turned with the frame. Each game's turns are taken
  right after the R0 tier is ready (`main.frame_turns`, recorded as `turns` in pilot.json and
  full/run.json), so a fit that isn't a quarter turn stops the run (exit 7) before any server
  starts; the full run checks it only when Lv runs. When the pilot falls back to
  the 9B, Lv isn't run (no mixed-model judging) and C4 is reported as not run.
- **Schema validity.** `schema_valid_l` (the rule's condition 5 in the
  results) counts tier S's name-withheld calls only; R0's are `schema_valid_l_r0w` and
  `_r0n`. The pilot's schema gate stays pooled over its L (S and R0) and X18 calls: the plan's
  gate names no tier, and it checks the schema and prompt, not the rule.
- **Scoring choices.** Every R0 history is scored against its game's one oracle table, weighted
  by that history's own exposure (as tier S weights each history by its own). An invalid Lh
  call carries the previous attempt's Lh table forward, the same rule as an invalid L call.
  The zero-attempt probe on R0 runs once per game, condition and repeat (its descriptors don't
  depend on the history) and is scored against every history of that game.
- **Checks.** `checks/check_runner.py` runs every mode except `--live-check` against a stub
  transport, a fake PC and a synth stand-in for the R0 tier: the fallback chain, each gate
  (schema, wall clock) and exit path (load check, disk cap), the full run's profile rule, the
  9B path without Lv, a lost server and the resume, and the aggregation (every metric a
  tolerance names). `checks/check_vision.py` checks the frame turning on the shard fixture. `--live-check` is the one real-server check (one call on `lv`, one on `np4`).

## Caveats for results.md

Each item here is a known limitation that the results write-up must state.

- **The tier S and R0 oracles differ in label noise.** A death's `cause` on tier S is the true
  killer. On R0 it is the cluster overlapping the player at the lives decrement (the one with
  the most of its box on the player, ground excluded), because RAM gives no killer. About 15% of S deaths have a killer that doesn't overlap the player
  (`synth/generate.py`, `OVERLAP_KILLER_P`), so S labels are cleaner than R0's.
  - The leakage comparison (known-game R0 F1 minus tier S F1 > 0.15) therefore also carries
    R0's label noise.
  - The direction depends on the writer. An evidence-faithful writer scores higher against an
    overlap oracle, which inflates the gap, and a writer whose priors name the true killer
    scores lower on R0, which shrinks it. The size is small (C 0.840 vs 0.837, E 0.992 vs
    1.000 on seeds 0-47).
  - Report this next to the leakage gap. Also score S against an
    overlap-based oracle built from the summaries' `overlap` field, and report the
    difference.

- **R0 objects are merged from (code, palette) keys by rules, not labels.** An animation
  frame the tracker never follows into (a key swapped in at a jump, or seen in fewer than 5
  objects), or a part drawn at a varying offset, stays its own cluster, splitting its object's
  exposure, descriptors and labels; a still boss's tiles or a status sprite drawn at a few
  fixed places can be taken for HUD, and terrain that doesn't scroll pixel-exactly isn't
  ground. `roles.json` records every merge, HUD key and ground cluster for the write-up. The
  tracker (`extract/events.py`, `track`) follows one object across its frames (same palette,
  about the same size, in place) and through a few frames out of sight, so an animation switch
  or a blink isn't a vanish; a kill or a pickup (its contact and its collect alike) is
  credited to the frame shown last. Where the
  game swaps in a same-palette, same-size sprite at the spot (an explosion), the tracker
  takes it for the same object and the vanish is lost. The plan's "privileged perception"
  upper bound is this vocabulary, noise included.
- **R0's player and shots are found by a fit, not labelled** (`extract/roles.py`): the groups
  whose displacement the d-pad explains (R^2 >= 0.5), and the groups that spawn within 16 px
  of the player box (70% of at least 20 spawns seen with the box) while the shot slot is held
  and fly up. The player-owned groups come from shares of the same spawn statistics. The
  thresholds were set on gunbird and s1945; a game whose ship is built from many layers, or
  whose own effects stay apart from the ship, can leave owned groups among the clusters. A
  fitted key must also range 16 px across the screen: a still sprite drawn at a pixel's jitter
  (gunbird 18291:28, R^2 0.54) can fit the inputs' sign.
- **Some player-owned keys use enemy palettes.** The owned rule reads spawn and follow
  statistics, not palettes, so a key in another palette that spawns at the ship (an
  explosion over it, a bullet fired point-blank) is owned and loses its cluster and its
  credit. `stats.json` `owned_other_palette` lists the owned keys whose palette isn't a
  player palette, with the shares that made them owned, for the write-up to check.
  `roles.json` and `stats.json` record the fit, so a
  results write-up can show it; a game whose player isn't found fails loudly (`RoleError`).
- **R0's sprite-only oracle is a death-timing agreement check, not a test of "overlap at death
  is causation".** Its deaths come from the player's track being lost for 30 frames, not from
  an explosion code (the plan's wording), which would need hand labels per game: a deviation
  `results.md` records under the plan's deviations. Its cause is the cluster overlapping the
  player's last box, the same rule as the RAM oracle's, so the two differ only where the death
  timings differ (a lives drop without a track loss, or the reverse) and kappa near 1 is
  expected by construction. `stats.json` reports `death_timing_agreement` (the share of
  clusters whose deadly label agrees, and Cohen's kappa; the many clusters both call harmless
  inflate the share) and `sprite_cue_deaths` (the timing's recall and precision). `results.md`
  presents the number as death-timing agreement, never as oracle validation.
- **A kill needs a player shot within reach of the target** (its box stretched 8 px along
  up, within 10 frames before the vanish). A game that removes shots further from their
  target misses kills; `stats.json` `score_events_unexplained` counts the score rises that no
  shot-overlapped vanish explains, next to the `shootable` count. The reverse noise: with
  fire held, anything a shot stream passed over that vanishes within 10 frames of a score rise
  is a kill (bullets cleared by a bomb or a boss kill, medals collected in front of the ship).
  The oracle shares the rule; `stats.json` `shootable_and_contact` counts shootable clusters
  that also kill or are picked up, and `results.md` lists the shootable clusters whose
  descriptors look like bullets or pickups.
- **R0 pickups are what vanishes on the ship and isn't otherwise explained.** A collect is
  a cluster's contact that ends in a vanish with no player shot on the object within 10
  frames and no score rise within 10 frames after; a cluster is a pickup only with at least
  `--pickup-min-collects` collects (3 for the R0 tier) making at least half of its vanishing
  contacts, and the other clusters' collects are dropped (`stats.json` `pickup_evidence` has
  the counts). The score-rise rule also drops items that score when taken, and an enemy or
  debris that the game removes on contact without scoring can still pass: at 3 the R0 tier has
  1 pickup on gunbird and 2 on s1945, and spot frames of each show no clear item, so
  `results.md` reports the pickup labels as unvalidated.

- **R0 attempts are not a random sample of play.** Dropped (uncontrolled) attempts are the
  short ones: on gunbird 8 of 56, median 1139 frames against 2008 kept, with earlier deaths;
  `stats.json` `drop_bias` has the numbers. The scripted policy also loses lives at fixed
  times: several attempts of one history die at the same sample (the third death at sample
  1145 in five gunbird attempts), so deaths cluster on a few hazards and a few moments.
- **Some R0 deaths have no cause: their killer is outside the vocabulary.** A death's cause
  is taken at the player's last box, or at the latest of the 3 samples before it that has
  one, since s1945 removes the bullet on the hit frame (the sprite cue does the same). The cap
  counts objects, so a bullet's frames are one cluster, but a bullet type linked into a group
  of its own can be dropped: `stats.json` `deaths_without_cause` and, of those,
  `deaths_cause_out_of_vocab` (a sprite of a dropped key on the ship). At `--max-clusters 40`,
  gunbird has 9 of 144, all out of vocabulary (the 3605-3612:2 bullet), and s1945 has none.

## Gotchas

- R-tier output files are found by grepping for `guard.MARKER` and a `"tier"` field naming an
  R tier, so source files spell the tier name in pieces (`r0.TIER`), or the grep flags them.

- Decode shard chunks with zstandard's `stream_reader`, not `decompressobj()`. In zstandard
  0.25 an unflushed decompressobj keeps its whole output alive, about 52 MB per native frames
  chunk, and R0 extraction then grows past its RAM cap (`extract/shard.py`).

- Never `sort_keys` a json_schema request: llama-server's grammar follows key order, and
  sorting puts `cluster` before `op`, so only `clear` ops could finish (`clients/local.py`,
  checked by `check_clients_stub`).
