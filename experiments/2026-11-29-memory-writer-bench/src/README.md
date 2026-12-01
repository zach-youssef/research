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

## Gotchas

- R-tier output files are found by grepping for `guard.MARKER` and a `"tier"` field naming an
  R tier, so source files spell the tier name in pieces (`r0.TIER`), or the grep flags them.

- Never `sort_keys` a json_schema request: llama-server's grammar follows key order, and
  sorting puts `cluster` before `op`, so only `clear` ops could finish (`clients/local.py`,
  checked by `check_clients_stub`).
