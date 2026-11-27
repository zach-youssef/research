---
id: 2026-11-27-sprite-grouping
title: Grouping Psikyo hardware sprites into game objects (X3) - a per-hardware heuristic against the user's labels, per-game tile tables where it fails
claims: []
assumptions: []
status: approved
gpu: no
budget_wall_min: 60
budget_downloads_mb: 80
ci_smoke: true
approved: zyoussef 2026-11-27
---

# Grouping Psikyo hardware sprites into game objects (X3) - a per-hardware heuristic against the user's labels, per-game tile tables where it fails

A design study for the object encoder (X4): it decides how a frame's hardware sprite list
(harness `sprite_hw = "psikyo"` labels) becomes the set of game objects X4 trains on, and
which per-game tables that needs. It follows the user's decision on X3 (per-hardware heuristic
validated on about 50 labelled frames, plus per-game tile tables where it fails; decisions
2026-11-27) on attract-mode and scripted random-play captures (approved for phase 1).

**No KB claim is under test.** The open question it answers (topic note
`cross-domain-game-agents`, "How should a hardware sprite list be grouped into game objects?")
cites only OCAtari's RAM-versus-rendered disagreement, delfosse2024ocatari#C3 with #A4, which
is about Atari 2600 RAM extractors scored against a colour-filter detector; nothing here
measures that. The B1 claims (kipf2022conditional, locatello2020slot, delfosse2023continuity,
derstroff2026relative, gupta2022metamorph) are about learned encoders and belong to X4. So
`claims` is empty, and `## Success criteria` holds pre-registered decision rules over named
metrics, with tolerances, so the supervisor's reproduction is still checked.

## Hypothesis

On Psikyo boards most game objects are single sprite-list entries (an entry is already up to
8 x 8 tiles of 16 px), so "one visible sprite = one object" is already close, and the
residual errors are large enemies and bosses built from several entries. We expect (mine, no
KB evidence):
- a per-hardware rule - sprites with the same palette and priority whose boxes touch, and
  whose displacement over the last two frames agrees - recovers the user's objects with an
  object F1 of at least 0.9 in both games; the motion condition matters most where bullets of
  one palette touch (dense patterns), which a purely spatial rule merges;
- where it fails, the failures are per-game and code-specific (a boss whose parts use
  different palettes, an object whose parts move independently), so a tile-code table learned
  from one capture's labelled frames fixes them on the other capture;
- the same labelled frames give a code -> role table that labels at least 90% of objects
  correctly on the held-out capture, which X4 needs for its role targets;
- the list's own `visible` flag is a good proxy for "visible this frame" (the target semantics
  the design recommends): few listed-visible sprites show nothing, and few visible objects
  have no sprite (drawn on a tilemap). OCAtari found the RAM-side analogue of this gap large
  for blinking and hidden objects (delfosse2024ocatari#C3, context only).

## Success criteria

No claim is tested, so there are no verdict lines. The decision rules below are fixed now;
`results.md` records the decision each one gives, and the tolerances apply to every metric
they name. Games g in {gunbird, s1945}; arms in the order of simplicity: `singleton`,
`spatial`, `motion`, `motion_table` (defined under `## Method`).

Metric definitions (all pooled over the game's 24 labelled frames, both captures; hud objects
excluded; "GT object" is a user-labelled non-hud object with at least one sprite):
- `object_f1_<arm>_<g>`: predicted objects matched one-to-one to GT objects by the Hungarian
  algorithm on box IoU, a match counting when IoU >= 0.5; F1 = 2 TP / (2 TP + FP + FN), with a
  95% bootstrap CI over frames (2000 resamples, seed 0).
- `oversplit_rate_<arm>_<g>`: share of GT objects with >= 2 sprites whose sprites fall in >= 2
  predicted objects.
- `merge_rate_<arm>_<g>`: share of predicted objects holding at least one GT-object sprite
  that hold sprites of >= 2 GT objects, or a GT-object sprite and a user-hidden one.
- `role_acc_motion_table_<g>`: among `motion_table`'s matched objects, the share whose
  predicted role (below) equals the GT role.
- `unseen_code_rate_<g>`: share of the test capture's GT-object sprites whose tile code never
  occurs in the training capture's labelled frames (both folds pooled).
- `hidden_rate_<g>`: share of the labelled frames' listed-visible sprites the user marked as
  showing nothing.
- `unsprited_object_rate_<g>`: share of all non-hud labelled objects (with or without
  sprites) that have no sprite.
- `relabel_object_f1`: object F1 between the user's two labellings of the 6 repeated frames
  (both games pooled), her label-noise ceiling.

Decision rules:
- R1 grouping rule, per game: an arm **passes** when `object_f1_<arm>_<g>` >= 0.90,
  `merge_rate_<arm>_<g>` <= 0.05 and `oversplit_rate_<arm>_<g>` <= 0.10. X4 uses, for game g,
  the first passing arm in the order singleton, spatial, motion, motion_table whose
  `object_f1_<arm>_<g>` is within 0.02 of the largest `object_f1_<arm>_<g>` over the four
  arms. A game with no passing arm gets no rule; the result then lists the failing objects by
  kind, and the next step (more labelled frames for its table, a learned grouping as in D4's
  option (c), or a looser target) is the user's call. Psikyo's rule is per hardware (the
  heuristic arms) when both games pick `singleton`, `spatial` or `motion` and the same one.
- R2 role tables, per game: X4 takes its role targets from the code -> role table when
  `role_acc_motion_table_<g>` >= 0.90 and `unseen_code_rate_<g>` <= 0.10; otherwise role
  targets need more labelled frames, and the result says how many codes are unseen.
- R3 target semantics, per game: when `hidden_rate_<g>` >= 0.05 or
  `unsprited_object_rate_<g>` >= 0.05, the list's `visible` flag is not "visible this frame",
  and X4's plan needs a visibility filter (recorded as a finding); otherwise X4 uses the flag.
- Label noise: a decision whose deciding metric is within (1 - `relabel_object_f1`) of its
  threshold is reported as marginal (the decision stands; the user may label more frames).

- tolerance object_f1_singleton_gunbird: 0.0005
- tolerance object_f1_singleton_s1945: 0.0005
- tolerance object_f1_spatial_gunbird: 0.0005
- tolerance object_f1_spatial_s1945: 0.0005
- tolerance object_f1_motion_gunbird: 0.0005
- tolerance object_f1_motion_s1945: 0.0005
- tolerance object_f1_motion_table_gunbird: 0.0005
- tolerance object_f1_motion_table_s1945: 0.0005
- tolerance oversplit_rate_singleton_gunbird: 0.0005
- tolerance oversplit_rate_singleton_s1945: 0.0005
- tolerance oversplit_rate_spatial_gunbird: 0.0005
- tolerance oversplit_rate_spatial_s1945: 0.0005
- tolerance oversplit_rate_motion_gunbird: 0.0005
- tolerance oversplit_rate_motion_s1945: 0.0005
- tolerance oversplit_rate_motion_table_gunbird: 0.0005
- tolerance oversplit_rate_motion_table_s1945: 0.0005
- tolerance merge_rate_singleton_gunbird: 0.0005
- tolerance merge_rate_singleton_s1945: 0.0005
- tolerance merge_rate_spatial_gunbird: 0.0005
- tolerance merge_rate_spatial_s1945: 0.0005
- tolerance merge_rate_motion_gunbird: 0.0005
- tolerance merge_rate_motion_s1945: 0.0005
- tolerance merge_rate_motion_table_gunbird: 0.0005
- tolerance merge_rate_motion_table_s1945: 0.0005
- tolerance role_acc_motion_table_gunbird: 0.0005
- tolerance role_acc_motion_table_s1945: 0.0005
- tolerance unseen_code_rate_gunbird: 0.0005
- tolerance unseen_code_rate_s1945: 0.0005
- tolerance hidden_rate_gunbird: 0.0005
- tolerance hidden_rate_s1945: 0.0005
- tolerance unsprited_object_rate_gunbird: 0.0005
- tolerance unsprited_object_rate_s1945: 0.0005
- tolerance relabel_object_f1: 0.0005

The analysis is deterministic given the committed labels and the shards (integer geometry,
fixed tie-breaking, a seeded bootstrap), so a rerun on the same inputs reproduces the values
exactly; 0.0005 only absorbs rounding. The labels are fixed inputs: the reproduction reruns
the analysis, not the user's labelling.

## Method

### Inputs

- The four Psikyo shards in `~/code/.supervisor/scratch/attract-capture/shards/` (made with the
  commands in the harness's `docs/recording-format.md` at
  harness main b3cd7ad): gunbird and s1945, one `attract-v1` and one `random-play-v1 seed=0`
  capture each, 36,000 frames at 59.29 fps, frameskip 1, native 320 x 224 observations
  (`--crop none --orientation 0`), every frame's sprite list (shard_version 2). Their path is
  passed as `X3_SHARD_DIR`; `run.sh` refuses to run unless each shard's sha256 equals the one
  recorded in `src/labels/frames.json`. Shards, frames and anything rendered from them stay in
  `runs/` (ROM-derived, never committed).
- The user's labels, `src/labels/labels.json` (format below), committed: sprite-list indices,
  groups, roles and hand-drawn boxes, no pixels and no tile codes. They sit under `src/` so the
  `inputs` fingerprint binds the results to them.
- No game RAM is read (the shards have no RAM variables for these stubs anyway); sprite lists
  are labels, used here only to define and score grouping.

The shard reader is `src/shard_io.py`, written to `docs/recording-format.md` at b3cd7ad
(npz of stored members; `frames_*.zst` raw RGB chunks of 256 samples; `sprite_offsets.npy`;
`sprites_*.zst` 18-byte packed records x, y, width, height, code, palette, cols, rows,
priority, flags), with `zstandard` and numpy. Sample i shows frame `episode_frame[i]`, whose
sprite list is list index `episode_frame[i] - 1` (the format's alignment rule); the alignment
check below tests it on the real data. No domain-repo code is needed (the harness only made
the shards).

### Frame sampling (`./run.sh --sample`, seed 0)

Per capture, candidate frames are list indices f with: at least 8 listed-visible sprites;
fewer than 1000 records (boot frames hold 1023 uninitialised records); f >= 2; and frames f,
f - 1 and f - 2 all present as samples (random-play drops the coin/start samples), so the
labeller can show the previous frames. Candidates are split into tertiles of visible-sprite
count, and 4 frames are drawn per tertile, uniformly, rejecting any within 600 frames (10 s) of
one already drawn: 12 frames per capture, 48 in all (24 per game). Two more frames from
gunbird random-play, outside that set, are practice frames (not scored). Six of the 48 (seed
2, three per game) are repeated near the end for `relabel_object_f1`. The list, with each
shard's source_id and sha256, is written to `src/labels/frames.json` and committed before
labelling starts.

### The user's labelling

What the user does, once, after approval and after the code commit:

- **Tool:** a local web labeller in `src/labeller/` (one HTML page plus a Python standard
  library server): `X3_SHARD_DIR=~/code/.supervisor/scratch/attract-capture/shards
  ./run.sh --label` serves it on `127.0.0.1:8765` and opens it in the browser. Frames are
  rendered from the shards in memory; nothing leaves the Mac and nothing is written outside
  `runs/` until the export.
- **Screen:** the frame at 3x, rotated to the upright (tate) view (R toggles native), with
  every listed-visible sprite outlined as a thin box. Space flips to frame f - 1 and back (to
  see motion and flicker); B hides the outlines. The heuristic's groups are never shown, so
  the labels can't be anchored to them; starting from the raw sprites biases the labels, if
  at all, toward the `singleton` arm, against the rule being tested.
- **Task per frame:** put every outlined sprite in exactly one object and give each object a
  role, or mark it as showing nothing:
  - click a box, or drag a rectangle, to select sprites (Shift adds); C adds every sprite in
    this frame with the same tile code as the selection (a selection helper only);
  - G joins the selection into one object, U splits it back into single sprites;
  - 1-8 sets the role of the selected objects (a selected sprite not yet in an object
    becomes a one-sprite object): 1 player, 2 player shot, 3 enemy, 4 enemy bullet, 5 pickup,
    6 effect (explosions, smoke, shadows, sparks), 7 hud (score, lives, bombs, text), 8 other;
  - H marks the selection as showing nothing this frame (transparent tiles, under a tilemap,
    flickered off);
  - D then a drag draws a box for a visible object that has no sprite (drawn on a tilemap),
    then a role key;
  - Ctrl-Z undoes; Enter saves and moves on, refused while any outlined sprite has neither a
    role nor H (the status bar counts them).
- **What an object is:** one thing the game treats as a unit: it moves together and is hit or
  destroyed as one. A boss turret that is destroyed separately is its own enemy object; the
  hull is another. The player's ship is one player object, each option pod another. A shadow
  is a separate effect object. HUD text: one object per word or number (hud is scored
  separately, so its grouping doesn't matter much).
- **Order:** the 2 practice frames first, then the 48 frames shuffled across captures (seed
  1), with the 6 repeats mixed unmarked into the last 18. Each frame is saved as soon as it is
  done, so sessions can stop and resume anywhere.
- **Time (estimate, mine):** median frames hold 24-67 listed sprites (90th percentile 59-126),
  mostly single-sprite bullets that take one rectangle, C and a role key; joining the few
  multi-sprite objects and roling the rest should take 1.5-3 minutes a frame. 2 practice + 48
  + 6 repeats is **about 1.5-3 hours in all**, in as many sittings as she likes; the tool logs
  active seconds per frame (idle gaps over 60 s left out) and the result reports them. If
  that is too long, 32 frames (8 per capture, repeats 4) is the fallback at about 1-2 h, with
  wider CIs.
- **Then the role gallery, for X6** (exp-gw-couplings, which needs per-game
  `(code, palette) -> role` tables covering at least 90% of the visible sprite instances of
  each game's random-play capture, instance-weighted; its plan, "Role labels and the
  dependency on X3"). Done after all frames, so it can't influence the frame labels:
  `./run.sh --label --roles` shows, per game, one row per `(code, palette)` seen visible in
  the random-play capture, sorted by instance count, each with three example crops from
  different frames (rendered in memory, with a context view of the frame on hover). Rows whose
  pair occurs in her frame labels come pre-filled with its majority role there (marked "from
  frames"); she confirms them (Enter) or changes them, and roles the rest with the same 1-8
  keys, until the coverage bar passes 90% (she may go further; anything left is unlabelled).
  Expect 100-300 rows per game, most of the frequent ones pre-filled: **about 15-30 minutes
  per game, 30-60 minutes for both.**
- **Her total: about 2-4 hours** (frames 1.5-3 h, gallery 0.5-1 h), or about 1.5-3 h with the
  32-frame fallback; in as many sittings as she likes.
- **Hand-off:** `./run.sh --label --export` writes `src/labels/labels.json`,
  `src/labels/roles_gunbird.json` and `src/labels/roles_s1945.json`; she tells the supervisor,
  and the experimenter commits all three in one commit and starts the full run.

`labels.json`: `{"version": 1, "frames": [{"capture": source_id, "shard_sha256": ...,
"list_index": f, "repeat": bool, "practice": bool, "seconds": s, "sprites": [{"i": record
index in the list, "object": id or null, "hidden": bool}], "objects": [{"id": ..., "role":
...}], "drawn": [{"box": [x, y, w, h] in native pixels, "role": ...}]}]}`.

`roles_<game>.json` (the X6 hand-off; tile numbers and role names only, nothing
ROM-derived): `{"version": 1, "game": ..., "capture": the random-play source_id,
"shard_sha256": ..., "coverage": instance-weighted share of the capture's visible sprites
covered, "entries": [{"code": int, "palette": int, "role": X3 role, "x6_role": ..., "instances":
int, "source": "frames" | "gallery"}]}`, entries sorted by instances. `x6_role` maps X3's
eight roles onto X6's six: player, player_shot, enemy, enemy_bullet and pickup unchanged;
effect, hud and other -> `other`. X6 consumes them by copying the two files from this branch's
labels commit (or from main once merged) to its own `src/data/roles_gunbird.json` and
`src/data/roles_s1945.json`, so its `inputs` fingerprint covers them; X6 needs nothing else
from X3. X3's own metrics never read the gallery: `motion_table`'s code -> role table is
learned from `labels.json` frames of the other capture only (a gallery entry would leak the
test capture's codes); the full run only validates the role files and reports
`role_table_coverage_<g>` as a readout.

### Grouping arms

All arms see only one capture's sprite lists (frames f, f - 1, f - 2 for the motion test) and
group the frame's listed-visible sprites (flag bit 2); a predicted object's box is the union
of its sprites' boxes, clipped to the screen. Parameters are fixed now, not tuned on the
labels.
- `singleton`: each listed-visible sprite is an object (the baseline).
- `spatial`: sprites i and j are linked when they have the same palette and the same
  priority and their boxes touch or overlap with a gap of at most 1 px in x and in y (8-
  connected); objects are the connected components of the links.
- `motion` (D4's option (a), the recommendation): `spatial`'s links, kept only when the two
  sprites' displacements agree within 1 px in x and y over both f - 2 -> f - 1 and f - 1 -> f.
  A sprite's displacement comes from matching it to the previous frame's sprite with the same
  code and palette nearest in position, within 16 px; a sprite without a match has an unknown
  displacement, which doesn't block a link.
- `motion_table` (option (a) plus (b)): `motion`, edited by per-game tables learned from the
  *other* capture of the same game (two folds: train on attract, test on random-play, and the
  reverse). A merge rule joins sprites whose unordered code pair the user put in one object at
  least twice in training, when their boxes are within 4 px, regardless of palette, priority
  and motion; a split rule drops a `motion` link between a code pair that `motion` linked at
  least twice in training but the user never put in one object. Roles: each sprite takes its
  code's majority role in training (ties broken by role order), an object takes the majority
  over its sprites, and a code never seen in training gives the role `unknown` (always wrong).
  Hidden sprites and hud objects in training feed the tables like any other.

### Scoring

GT objects are the user's non-hud objects with at least one sprite, each with the union box of
its sprites (exact, from the records, not hand-drawn), so IoU differences come from grouping
alone. Predicted objects made only of user-hidden sprites are false positives; predicted
objects made only of hud sprites are left out. The metric definitions are under `## Success
criteria`. Readouts reported but not decided on: per-role recall of every arm
(`recall_<arm>_<g>_<role>`); a sensitivity sweep of `motion` over gap in {0, 1, 2, 4} px and
velocity tolerance in {0, 1, 2} px; `object_f1` per capture (attract vs random-play); the
user's seconds per frame; and over every 4th frame of each whole capture (no labels): mean
listed-visible sprites, mean `motion` objects per frame, and the share of sprites present in
frame f but missing from f - 1 and f + 1 at the matched position (a flicker proxy).

### Correctness checks (`src/checks/`, run first by both modes; Hypothesis with `derandomize=True`)

- `check_shard_format` (format): decoded sprite chunks hold exactly the records the offsets
  give, records are 18 bytes, flags use bits 0-3 only, Psikyo palette <= 31 and cols, rows in
  1-8; frame chunks decode to `[n, 224, 320, 3]` with n as `meta.json` says.
- `check_alignment` (data): over 50 frames per capture with moving sprites, the share of
  changed pixels (frame f vs f - 1) inside the union of list f's and list f - 1's visible
  boxes is largest at list offset 0 among offsets -2..2; on the smoke data, a planted offset
  is found.
- `check_grouping` (Hypothesis): every arm's partition is unchanged by permuting the sprite
  list; `singleton` has merge rate 0; links are symmetric.
- `check_metrics` (Hypothesis): Hungarian matching equals brute-force maximum matching on
  small instances; every metric is invariant to renaming object ids and reordering frames; a
  labelling scored against itself has F1 1, oversplit and merge rate 0.
- `check_labeller` (Hypothesis): the display rotation maps native coordinates to the upright
  view and back exactly; `labels.json` and `roles_<game>.json` round-trip through the
  exporter and loader, every role is in the vocabulary, the X3 -> X6 role map is total, and
  `coverage` recomputed from the capture equals the stored value.

### Repetitions and modes

One labelled set, one deterministic analysis; uncertainty is the bootstrap CI over frames
plus the user's relabel agreement. Seeds: 0 (sampling, bootstrap), 1 (labelling order), 2
(repeats).
- `./run.sh --smoke`: synthetic shards made in code (small frames with planted multi-sprite
  objects, bullets, a planted list offset) and synthetic labels; runs the checks, sampling,
  all arms and scoring under `runs/2026-11-27-sprite-grouping/smoke/`; no ROM data, under a
  minute, fit for CI.
- `./run.sh --sample` and `./run.sh --label [--roles] [--export]`: the steps above, before the
  full run.
- `./run.sh`: checks, shard hashes against `frames.json`, all arms, scoring and readouts;
  writes `results.json` and `results.md`. No figures are committed: overlays of frames are
  ROM-derived and stay in `runs/`.

The run has a pause for the user: implement and commit the code, run `--sample` and commit
`frames.json`, then report `blocked` (waiting for labels) to the supervisor; after the user
exports, commit `labels.json` and the two `roles_<game>.json` (one commit, which X6 copies
from) and do the full run from the clean tree.

## Budget

- `gpu: no`: integer geometry and a few thousand small assignment problems.
- Downloads, 80 MB: a venv with numpy, scipy (Hungarian matching), zstandard and hypothesis,
  about 40 MB of wheels for Python 3.9 on macOS arm64; the run's share 40 MB, and the
  reproduction's 40 MB again in a fresh clone (the pip cache outside the checkout will likely
  serve it). No data downloads: the shards are local.
- Wall clock, 60 min for the machine, not counting the user's labelling: the run's share is
  45 min (venv 2 min; about 15 smoke runs while developing, 15 min; `--sample`, which hashes
  2 GB and reads the four shards' sprite lists, 2 min; the full run about 10 min, mostly the
  every-4th-frame whole-capture readouts, 36,000 frames of numpy work; 15 min margin for
  reruns), and the reproduction's 15 min (venv, smoke, one full run). The labeller server
  idles while the user labels; that time is hers, about 2-4 h with X6's role gallery,
  budgeted separately above.
