---
id: 2026-11-28-object-encoder
title: Unsupervised object discovery on crowded shmup frames (X4a) - where slot discovery breaks with 30-70 sprites, what motion, a frozen recognizer, slot count and masks buy, and a human-rated embedding atlas
claims: [locatello2020slot#C10, seitzer2023bridging#C4, seitzer2023bridging#C9, delfosse2023continuity#C2, cheng2022masked#C12]
assumptions: [locatello2020slot#A1, locatello2020slot#A2, locatello2020slot#A4, seitzer2023bridging#A2, seitzer2023bridging#A4, delfosse2023continuity#A1, delfosse2023continuity#A2, delfosse2023continuity#A3, delfosse2023continuity#A4, delfosse2023continuity#A5, delfosse2023continuity#A6, delfosse2023continuity#A7, cheng2022masked#A1, cheng2022masked#A2, cheng2022masked#A3]
status: approved
gpu: yes
budget_wall_min: 970
budget_downloads_mb: 520
ci_smoke: true
approved: Zoey 2026-11-28
---

# Unsupervised object discovery on crowded shmup frames (X4a) - where slot discovery breaks with 30-70 sprites, what motion, a frozen recognizer, slot count and masks buy, and a human-rated embedding atlas

## Hypothesis

The primary method is fully unsupervised object discovery (the user's decision, 2026-11-28): a
slot model trained on Psikyo frames (gunbird, s1945) with no masks, roles or RAM, whose slot
vectors are then clustered into groupings across games. The Psikyo owner-plane masks score it
automatically; a human-rated embedding atlas judges the groupings. The research problem this
plan makes explicit is **object count**. Slot methods are shown on 3-10 objects
([[locatello2020slot#A1]], [[kipf2022conditional#A1]]) with K set to the object count
([[locatello2020slot#A4]]), while these frames carry 33-73 visible sprites on average (X3,
2026-11-27-sprite-grouping) and many are 2-6 px bullets, smaller than a ViT patch
([[seitzer2023bridging#A3]]). Expected:

- (i) **Count**: recall falls as the per-frame object count rises, within a game
  ([[locatello2020slot#C10]], tested far outside its 7-10 object range), and the fall is
  steepest for tiny sprites (bullets). Staged gates locate where it breaks: by count bin, by
  size bin, moving vs static.
- (ii) **Recognizer**: reconstructing frozen DINOv2 patch features beats reconstructing pixels
  ([[seitzer2023bridging#C4]]) despite the photo-to-pixel-art domain gap, if the features are
  taken at a fine enough stride.
- (iii) **Motion**: a scroll-compensated common-fate motion target and slots tracked across
  frames raise detection, as motion supervision does for SPACE on Atari
  ([[delfosse2023continuity#C2]]), with the cases motion gets wrong (static HUD, ground
  enemies that scroll with the background) reported separately.
- (iv) **Slot count**: too few slots merge objects and too many split them
  ([[seitzer2023bridging#C9]]): halving K from 128 to 64 raises the merge rate.
- (v) **What masks buy**: a mask-supervised reference arm (owner-plane targets, Hungarian
  matching, categories never supervised) sets the ceiling the unsupervised method is measured
  against, and is itself weakest on small objects ([[cheng2022masked#C12]]).
- (vi) **Groupings** (pre-registered decision metrics, not a claim verdict): k-means clusters of
  the slot vectors, pooled over training games and frames-only held-out games, are rated
  coherent by the user well above blinded random clusters, and the encoder's cross-game
  nearest-neighbour pairs are judged "same kind" more often than X6's GW couplings and random
  pairs.

## Success criteria

Metric definitions are under Method, "Metrics". "B-full" means the mean over its 3 seeds; other
arms have 1 seed. Every arm difference also needs its stratified-bootstrap 95% interval to
exclude 0 to count as `supports` (otherwise `inconclusive`), with the CI bounds recorded as
`<metric>_ci_low` / `<metric>_ci_high`.

- locatello2020slot#C10: supports if recall_count_slope_ci_high < 0 and obj_recall_all >= 0.2; contradicts if recall_count_slope_ci_low > -0.02 and obj_recall_all >= 0.2; otherwise inconclusive.
- seitzer2023bridging#C4: supports if recog_gain_recall >= 0.10 and recog_gain_recall_ci_low > 0; contradicts if recog_gain_recall <= 0; otherwise inconclusive.
- seitzer2023bridging#C9: supports if k_merge_gain >= 0.05 and k_merge_gain_ci_low > 0 and k_split_gain >= 0; contradicts if k_merge_gain <= 0; otherwise inconclusive.
- delfosse2023continuity#C2: supports if motion_gain_recall >= 0.10 and motion_gain_recall_ci_low > 0; contradicts if motion_gain_recall <= 0; otherwise inconclusive.
- cheng2022masked#C12: supports if small_gap_ref <= -0.10 and small_gap_ref_ci_high < 0; contradicts if small_gap_ref >= 0; otherwise inconclusive.
- tolerance recall_count_slope_ci_high: 0.02
- tolerance recall_count_slope_ci_low: 0.02
- tolerance obj_recall_all: 0.05
- tolerance recog_gain_recall: 0.05
- tolerance recog_gain_recall_ci_low: 0.05
- tolerance k_merge_gain: 0.03
- tolerance k_merge_gain_ci_low: 0.03
- tolerance k_split_gain: 0.03
- tolerance motion_gain_recall: 0.05
- tolerance motion_gain_recall_ci_low: 0.05
- tolerance small_gap_ref: 0.05
- tolerance small_gap_ref_ci_high: 0.05

The tolerances are wide because the arms are short training runs on MPS, whose kernels are not
bit-deterministic. The seed spread of B-full's 3 seeds is reported next to each difference.

## Method

### Amendment at approval (2026-11-28, approved by the user)

- The user approved this plan on 2026-11-28 with two changes. The A-role arm is dropped (it was
  never in the frontmatter budget, so the budget keys are unchanged). Only Stages 0 and 1 run
  now: the CPU checks, then the pilot with gate G1. The run stops after the pilot and reports,
  whatever G1 says, and records Stage 0-1 results as partial and exploratory.
- Stage 2 (the arms, the atlas and the GW baseline) is re-planned after the pilot around a
  bigger game set, in a separate task. Until that re-plan is approved, the Stage 2 sections
  below describe the design as proposed, not a run that will happen as written.

### Amendment: machine and memory safeguards (2026-11-29, the user's direction)

- The first full run took the 16 GB Mac down at the start of the pilot. The user's direction
  (2026-11-29): "yeah mac's fine, move X4a to the PC since it doesn't fit here. But add some
  memory size safeguards before you run it". Stages 0-1 therefore run on TheaterPC (RTX 3080
  10 GB, 32 GB RAM, Windows, Git Bash) inside the supervisor's TheaterPC GPU slot, and the Mac
  runs `--smoke` only. Where the plan says MPS or the Mac GPU, read CUDA on TheaterPC.
- The environment moves with the machine: Python 3.12, torch 2.10.0 (CUDA 12.8 wheels on the
  PC), numpy 2.4.1 and scikit-learn 1.9.1 (`requirements.txt`), installed with uv.
- Memory safeguards, before any non-smoke run: caps computed from the machine (50% of RAM; on
  CUDA 85% of VRAM and no more than is free at start, as the allocator's per-process cap),
  logged, with override flags; a preflight that refuses to start when the expected bytes of the
  large allocations exceed a cap; a runtime guard that stops the run cleanly (checkpoint,
  message, non-zero exit) when the resident set of the run and its loader workers passes the
  RAM cap; the feature cache read from disk one batch at a time, never held in RAM; and
  finite checks that fail the run on any non-finite recognizer feature or PCA projection. Peak
  RAM and VRAM per stage are recorded in `results.json` `env.memory`. A check
  (`check_memguard`) shows the preflight and the guard each stop a smoke-sized run.
- Nothing else changes: the hypothesis, claims, criteria, gates, metrics, tolerances, seeds and
  budget keys are as approved. Re-downloading the packages and the DINOv2 weights on the PC
  falls within `budget_downloads_mb`.

### Games: what trains and evaluates now, and what waits

- **Train and auto-evaluate: gunbird and s1945 (Psikyo)**, the only games with owner-plane
  masks (harness main c9b779a, `--sprite-masks yes`, shard v5). The four local recordings in
  `~/code/.supervisor/scratch/attract-capture/rec` (one attract, one random-play per game,
  10 min each at 59.29 fps) are re-exported into this experiment's `runs/` with
  `GTH_ROM_DIR=~/roms gth export-shards data <rec> --out runs/... --frameskip 2 --sprites yes
  --sprite-masks yes --filter all`. The existing v2 shards have no masks and are not used.
- **Split by time, per recording**: minutes 0-8 train, 8.5-10 evaluation (a 30 s gap), so
  evaluation frames are unseen but from the same games. Evaluation uses 500 evenly spaced
  samples per recording (2,000 frames, about 100k ground-truth sprites).
- **Held-out games, frames only, for the atlas: bgaregga (Toaplan GP9001) and ket (PGM)**, new
  attract captures made locally with `gth capture <data> <game> --script attract --frames
  36000 --frameskip 2 --seed 0` and exported with `--sprites no`. Their slots are embedded by
  the trained model and enter the atlas; they have no automatic metric. The user supplies the
  ROMs (`~/roms`); nothing ROM-derived is downloaded or committed.
- **Waits**: mask-scored evaluation on Toaplan/PGM (needs owner-plane support for those boards,
  not planned now); training on held-out games; the anchor-free role readouts the original
  design had for bgaregga (dropped: no labels will be made).
- **Labels**: the X3 labels (main, `experiments/2026-11-27-sprite-grouping/src/labels/labels.json`,
  48 frames; `roles_gunbird.json`, 613 (code, palette) entries, 87.2% coverage of the
  gunbird random-play capture) are an evaluation anchor only, never a training target. They
  are copied into `src/data/` at their main commit so the inputs fingerprint binds them.
- The agent never reads game RAM: sprite lists and owner planes are evaluation targets (and the
  mask-supervised reference arm's targets), never model inputs.

### Model (B, the primary method)

- **Input**: a clip of k=4 consecutive samples (frameskip 2, spanning 8 frames) at native
  320x224 RGB, plus 3 scroll-compensated difference maps. Model input is pixels only.
- **Scroll compensation**: the dominant translation between consecutive frames by phase
  correlation (integer px, |shift| <= 16) over the whole frame; the residual is the frame
  difference after undoing it. Psikyo has two tilemap layers that can scroll independently, so
  the residual is not zero on a parallax layer: `scroll_fp_share` (share of residual-motion
  pixels whose owner is a tilemap, 0xFF00/0xFF01, or backdrop) is logged as a diagnostic.
- **Encoder (trained from scratch)**: a conv stem to stride 4 (80x56 tokens, 128-d) with an
  absolute position embedding ([[locatello2020slot#A5]]).
- **Slots**: Slot Attention with K=128 slots of 128-d, 3 iterations
  ([[locatello2020slot#C11]]), applied per clip frame; slots for frame t are initialised from
  frame t-1's through a 1-layer transformer predictor (SAVi-style,
  [[kipf2022conditional#C10]]); frame 1 uses learned initial slots. K=128 exceeds the largest
  per-frame visible count in most frames (s1945 averages 56-73), matching the spirit of
  [[locatello2020slot#A4]] (K >= object count) with a crowd of empty slots.
- **Decoder**: a per-slot MLP spatial-broadcast decoder over the 80x56 grid giving each slot
  an alpha mask (softmax over slots) and per-position outputs for each target below
  (DINOSAUR's MLP decoder, [[seitzer2023bridging#C7]]). Masks are at stride 4 (4 native px),
  so a 2-6 px bullet covers 1-2 cells.
- **Targets** (B-full):
  1. **Recognizer features** on the clip's last frame: frozen DINOv2 ViT-S/14 with registers
     (`dinov2_vits14_reg`, 22M parameters) on the frame upsampled x2.8 to 896x616, so a 14 px
     patch is 5 native px (a 64x44 grid); 384-d patch features projected by a PCA fitted on
     train frames to 64-d, bilinearly resampled to 80x56; MSE ([[seitzer2023bridging#A1]],
     frozen SSL ViT target). Precomputed once for the 12,000 training target frames and the
     2,000 evaluation frames, cached as fp16 in `runs/` (about 4.5 GB, deleted after the run).
  2. **Common-fate motion**: per stride-4 cell, the scroll-compensated displacement from the
     previous sample by block matching (search +-6 px), on every clip frame. Each slot decodes
     one 2D velocity, and the alpha-weighted sum reconstructs the displacement field (L1),
     so cells moving together are pulled into one slot (flow-as-target,
     [[kipf2022conditional#A3]]).
  3. **Pixels**: RGB at stride 4 on every clip frame (MSE, weight 0.1), so frames without a
     recognizer target still have an appearance signal.
  Loss weights 1 / 1 / 0.1. AdamW lr 4e-4, warm-up 1k steps, cosine decay, batch 16 clips,
  gradient clip 1.0.
- **Slot embedding for groupings**: a 64-d projection of the slot vector (a linear head
  trained only by the losses above through the slot vector; no contrastive or label loss).
  Active slots are those with alpha mass >= 4 cells (16 native px^2) on the clip's last frame.
- **What motion gets wrong**, handled and measured:
  - **Scrolling background**: compensated as above; tilemap-owned residual reported.
  - **HUD** (static on screen while the background scrolls): after compensation it moves
    against the scroll, so the motion target separates it from the background; recall on
    sprites inside the HUD regions is reported (`obj_recall_hud`, regions from X3's hud role).
  - **Stationary-in-world objects** (ground turrets, idle enemies that scroll with the
    tilemap): zero residual motion, so only the recognizer and pixel targets can separate
    them; `obj_recall_static` covers ground-truth sprites whose screen displacement matches
    the estimated scroll within 1 px over the clip (displacement from sprite-list matching,
    X6's velocity code).
- **Steps**: the pilot (Stage 1) measures B-full's step time; every Stage 2 arm then trains the
  same number of steps S = floor(40 min / step time), capped at 20,000, so arms are compared at
  equal steps. S is recorded in `results.json`.

### Arms

| arm | what changes from B-full | seeds | tests |
|---|---|---|---|
| M0 motion-only | no learning: connected components of the scroll-compensated residual over 4 samples, split by displacement (common fate) | - | baseline for all |
| M0-raw | M0 without scroll compensation | - | diagnostic: camera motion |
| B-full | as above, K=128, recognizer stride 5 px | 3 | C10; reference for the rest |
| B-norecog | no recognizer target; pixel target weight 1 at stride 2 | 1 | seitzer2023bridging#C4; what the recognizer buys |
| B-nomotion | no motion target, no temporal predictor (single frame, slots from learned init) | 1 | delfosse2023continuity#C2 |
| B-K64 | K=64 | 1 | seitzer2023bridging#C9 |
| B-sf10 | recognizer at x1.4 (896 -> 448 wide), patch 10 native px | 1 | resolution remedy |
| B-full@K192 | B-full seed 0 evaluated with K raised to 192 at test time, no training ([[seitzer2023bridging#C10]], [[locatello2020slot#C4]]) | - | count remedy, eval only |
| A-ref | B-full plus a mask loss: Hungarian matching of slot alpha masks to owner-plane visible-sprite masks (dice + BCE at stride 4), existence from alpha mass; categories never supervised | 1 | cheng2022masked#C12; what masks buy |

The A-role arm (a role-loss reference) was dropped by the user at approval (Amendment below).

### Stages and gates (where it breaks)

- **Stage 0, CPU, no training (about 15 min)**: M0 and M0-raw on the evaluation frames;
  `dino_fg_probe_auc`, a logistic probe from frozen DINOv2 patch features to "this patch holds
  visible sprite pixels" (owner plane), at strides 10 and 5, trained on 1,000 train frames and
  scored on the evaluation frames: how much the photo-trained recognizer sees in pixel art.
  Reported, no gate.
- **Stage 1, pilot (15 min of GPU)**: B-full seed 0 for 15 min. **Gate G1**: if
  `obj_recall_large` (sprites >= 256 visible px) < 0.3 on the evaluation frames, discovery fails
  before count is the issue: stop, record Stage 0-1 results with every claim `inconclusive`,
  and report so the follow-up remedies (below) are chosen with the user. Otherwise Stage 2.
- **Stage 2 (about 6.5 h of GPU)**: the arms above, then evaluation, the atlas export and the GW
  baseline.
- **The breakdown table** (every arm, plus M0): recall by per-frame visible-count bin
  ([0,20), [20,40), [40,60), [60,inf)) x size bin (tiny < 36 visible px, small 36-255, large
  >= 256) x moving / static, with frame counts per cell. It is the main output for the
  follow-up plan, whatever the verdicts.

### Remedies for high object count

Tested in this plan: more slots than the count and test-time K (B-full vs B-K64, B-full@K192;
[[seitzer2023bridging#C9]], [[seitzer2023bridging#C10]], [[locatello2020slot#C10]]); finer
recognizer resolution (B-full stride 5 vs B-sf10 stride 10, against
[[seitzer2023bridging#A3]]); motion and temporal grouping (B-nomotion; [[delfosse2023continuity#C2]],
[[kipf2022conditional#C6]]); a stride-4 decoder below the patch size.

For a follow-up, chosen from this plan's breakdown table:
- a per-frame slot count (adaptive slot attention, not in the KB) or pruning by alpha mass;
- grid-cell or patch-then-group discovery: SPACE-style per-cell glimpses with z_pres suit many
  small objects ([[lin2020space#A1]], [[lin2020space#C1]] at 18-24 objects, and SPACE+MOC on Atari,
  [[delfosse2023continuity#C2]]), or slot attention per image tile, then grouping across tiles;
- aggregate slots for bullet streams (one slot per pattern; [[kipf2022conditional]]'s open
  question on per-class slot sets);
- VideoSAUR-style temporal feature-similarity targets, and SAVi++-style depth/flow cues (not in
  the KB);
- fine-tuning the recognizer on shmup frames (FT-DINOSAUR-style, not in the KB).

### Metrics

- **Ground truth**: per evaluation frame, every list sprite with `visible_px > 0` in the owner
  plane is one ground-truth object (its pixels are its mask). Multi-sprite objects are rare
  (X3: 7 in gunbird, 15 in s1945), so per-sprite truth is used and merges of touching parts of
  one object are a known small bias. Sprites with `visible_px == 0` are not objects (the
  owner-plane negative).
- **Matching**: slot hard masks (argmax over slots, upsampled to native) are matched to
  ground-truth sprites by Hungarian matching on IoU. A match counts if IoU >= 0.5, or, for a
  sprite under 16 px in both dimensions, if the slot's mask centroid is within 2 native px of
  the sprite's and the slot covers >= 50% of the sprite's pixels.
- `obj_recall_all`: matched ground-truth sprites / all, pooled over evaluation frames of both
  games. `obj_recall_tiny`, `obj_recall_small`, `obj_recall_large` by size bin.
  `obj_recall_bullets`: on the gunbird random-play capture only, sprites whose (code, palette)
  role in `roles_gunbird.json` is `enemy_bullet` or `player_shot` (X3 found role tables don't
  transfer between captures). `obj_recall_hud`, `obj_recall_static` as above.
- `recall_count_slope`: OLS slope of per-frame recall on per-frame visible count, per +10
  sprites, with a fixed effect per recording (so the between-game count difference doesn't
  drive it), on B-full's 3 seeds pooled; `_ci_low` / `_ci_high` from the bootstrap below.
- `merge_rate`: share of ground-truth sprites that share their best-covering slot (>= 50% of
  their pixels) with another sprite. `split_rate`: share with no slot covering >= 50% and at
  least two slots covering >= 20% each. `k_merge_gain` = merge_rate(B-K64) - merge_rate(B-full);
  `k_split_gain` = split_rate(B-full) - split_rate(B-K64).
- `recog_gain_recall` = obj_recall_all(B-full) - obj_recall_all(B-norecog);
  `motion_gain_recall` = obj_recall_all(B-full) - obj_recall_all(B-nomotion);
  `small_gap_ref` = obj_recall_tiny(A-ref) - obj_recall_large(A-ref).
- `hidden_fp_rate` (redefined): share of active slots for which less than 50% of the mask's
  pixels belong to visible sprites in the owner plane, that is slots placed where the owner
  plane shows no sprite (tilemap or backdrop). The user's "hidden" mark is not this: it means
  "not perceived as an object".
- `objectness_probe_auc`: on X3's 48 anchor frames, a logistic probe from each matched
  sprite's slot vector to the user's hidden mark (visible sprites only; 569 user-hidden
  sprites draw pixels), 5-fold cross-validated by frame. Reported per arm.
- `role_knn_acc`: on the gunbird random-play evaluation frames, 5-NN accuracy of matched slot
  embeddings against `roles_gunbird.json` roles, with neighbours restricted to other (code,
  palette) entries (code-disjoint, so it can't match by identical sprites; cf.
  [[delfosse2023continuity#C8]]). Reported per arm, no criterion.
- `track_consistency`: share of ground-truth sprites matched in consecutive clip frames whose
  slot index stays the same. `ms_per_frame`: inference time on MPS. `scroll_fp_share` as above.
- **Uncertainty**: stratified bootstrap over evaluation frames (strata: recording; 2,000
  resamples, `numpy.random.default_rng(20261128)`), the repo's `stratified_bootstrap_ci`.
  Arm differences resample frames jointly so the pairing holds. B-full's per-seed values and
  their range are reported too.

### Human-rated embedding atlas (pre-registered)

The atlas is the evaluation of the groupings. Everything below is fixed now, before the user
looks.

- **Embedded set**: active slots on the clip's last frame from B-full seed 0, on 2,500
  evaluation frames per game for gunbird and s1945 and 2,500 frames each from bgaregga and
  ket (frames evenly spaced; at most 8 slots per frame, sampled with the fixed seed), giving
  about 20,000 points per arm. A-ref's slots are embedded the same way.
- **Clustering**: per-game-centred, L2-normalised 64-d embeddings (centring removes the
  per-game offset a palette or art style adds, so clusters can span games); k-means with
  K_c = 40, 10 restarts, seed 0. A 2D t-SNE (perplexity 30, seed 0) places the points.
- **Rated items, blinded and shuffled together**:
  - 40 encoder clusters (B-full) and 40 A-ref clusters, shown as 24 members each, sampled
    stratified by game (up to 6 per game, seed fixed), with the full member list browsable;
  - 10 control clusters: 24 random active slots each (same game stratification);
  - 75 cross-game pairs, gunbird to s1945: 30 encoder nearest-neighbour pairs (a random
    gunbird slot and its nearest s1945 slot, cosine), 30 GW pairs (a random gunbird sprite and
    its argmax-coupled s1945 sprite from X6's GW coupling), 15 random pairs.
  Item ids carry no arm; the unblinding key stays local (`runs/`) until the ratings are in.
- **Verdicts**: per cluster, coherent / mixed / should split; per pair, same kind / different /
  unsure. Definitions shown on the page:
  - **coherent**: at least about 20 of the 24 shown members are the same kind of thing as she
    sees it in play (one role or behaviour: player bullets, enemy bullets, the player, a type
    of enemy, explosions, pickups, HUD, terrain), in whatever games appear;
  - **should split**: 2-3 clearly distinct coherent sub-groups;
  - **mixed**: no dominant kind;
  - a pair is the **same kind** when both would get the same coherent-cluster name.
- **Rating time**: 145 items, about 40 min.
- **Metrics from ratings** (Wilson 95% intervals): `atlas_coherent_share` per arm (coherent /
  40), `atlas_split_share`, `control_coherent_share`, `atlas_lift` = coherent share minus the
  control's; `nn_same_share_encoder`, `nn_same_share_gw`, `nn_same_share_random` (unsure
  excluded, count reported). Computed automatically: `cross_game_cluster_share`, the share of
  clusters with >= 20% of members from each of at least 2 games.
- **Decisions** (not claim verdicts):
  - the groupings are **good** if `atlas_coherent_share` >= 0.6 and `atlas_lift` >= 0.3: X4b
    uses B's slots as object tokens;
  - **bad** if `atlas_coherent_share` < 0.4 or `atlas_lift` < 0.15: the grouping follow-up
    runs before X4b;
  - otherwise **partial**: X4b may start on B, with the grouping follow-up in parallel;
  - `atlas_split_share` >= 0.3 means K_c is too coarse: the follow-up re-clusters at 80 and
    re-rates;
  - if the encoder's same-kind share exceeds GW's by >= 0.15 (intervals reported), X6's GW
    alignment is dropped; if GW's exceeds the encoder's by >= 0.15, GW couplings are kept as a
    cross-game alignment input for X4b; otherwise both stay reported, and no decision is taken;
  - A-ref vs B-full coherent shares say what masks buy for grouping (reported, no threshold).
- **Collection** (the supervisor builds the page): a private artifact with a shared store; one
  document per rated item `{item_id, verdict, rated_at}`. The ratings export (ids and verdicts
  only, nothing ROM-derived) is committed as `src/data/atlas_ratings.json`, and
  `./run.sh --score-atlas` turns it into the atlas metrics in `results.json` in a second
  commit. Results without ratings are recorded first, with the atlas metrics absent.
- **What the run hands the supervisor**, under `runs/2026-11-28-object-encoder/atlas/`, never
  committed (crops are ROM-derived; they go only into the private artifact):
  - `sheets/*.png`: crop sprite sheets, 64x64 per crop (the slot mask's box plus a 4 px margin,
    native pixels, scaled down only if larger), 32x32 crops per 2048x2048 sheet; about 40,000
    crops (two arms), about 60 MB;
  - `points.json`: per point id, arm, game, recording, frame, slot, box, t-SNE x/y, cluster id,
    sheet and offset, top-5 cross-game neighbours; about 10 MB;
  - `items.json`: the 145 blinded items with their member or pair ids; about 0.2 MB;
  - `key.json`: the unblinding key, kept local; `embeddings.f16.npy` (20,000 x 64 per arm,
    about 5 MB), kept local.
  Total about 75 MB, within the artifact limits.

### GW baseline (from X6)

X6 (2026-11-27-gw-couplings, abandoned, code at main 76b0677) is reused as the unsupervised
baseline: its `features.py` (type-agnostic sprite points: centre, matched velocity, size; no
codes, no pixels), `gw.py` (POT's exact `ot.gromov.gromov_wasserstein`, pooled z-score,
Euclidean within-space costs) and its velocity and invariance checks are copied into `src/gw/`
(so the inputs fingerprint binds them), on the re-exported shards: one 4,000-frame window per
game from the evaluation segments, every 4th frame, n = 1,000 visible-sprite points per
window. Its argmax couplings give the 30 GW pairs. It needs sprite lists, so it covers gunbird
to s1945 only. No GW claim is tested here; X6's claims stay as they are.

### Recognizer: risks and how they are handled

- **Patch size vs bullets**: 14 px patches at 224 input would be 20-40 native px here, far
  larger than a 2-6 px bullet. The frame is upsampled to 5 native px per patch (B-full) or 10
  (B-sf10), and the slot decoder works at stride 4 below the patch grid with the motion and
  pixel targets at that stride. Tiny-sprite recall is reported per arm.
- **Domain gap** (photos to pixel art): measured directly by `dino_fg_probe_auc` (Stage 0), and
  by B-full vs B-norecog.
- **Download**: `dinov2_vits14_reg` weights, about 85 MB, plus the pinned hub code; cached in
  `runs/` (`TORCH_HOME`), never committed. DINOv2's code and weights are Apache-2.0 (vendored
  nothing; the hub commit is pinned in `run.sh`).
- **A vision-language model to name clusters** is not in this run: a local VLM is well over
  1 GB, and sending crops to a hosted model would upload ROM-derived images. It is an open
  option for the atlas page later.

### Assumptions of the tested claims

- [[locatello2020slot#A1]] (3-10 objects, simple backgrounds): **broken on purpose**; 30-70
  sprites on scrolling, textured backgrounds is the question.
- [[locatello2020slot#A2]], [[seitzer2023bridging#A4]] (no segmentation labels; no motion for
  DINOSAUR): met for every B arm except that B-full uses motion, which breaks
  [[seitzer2023bridging#A4]]'s "no motion" on purpose; B-nomotion meets it. A-ref breaks A2 by
  design (it is the supervised reference).
- [[locatello2020slot#A4]], [[seitzer2023bridging#A2]] (K fixed per dataset, about the object
  count): met in kind, K fixed per arm (128 or 64) and not per frame; K=128 is above most
  frames' counts.
- [[delfosse2023continuity#A1]] (relevant objects move, static background): **broken on
  purpose**; the background scrolls (compensated) and some objects are static
  (`obj_recall_static`).
- [[delfosse2023continuity#A2]] (4-frame Atari sequences, 128x128): partly met; 4-sample clips,
  but Psikyo frames at native 320x224.
- [[delfosse2023continuity#A3]] (relevant objects only, centre matching): changed; all visible
  sprites count, HUD included, matched by IoU or, for small sprites, by centroid (close to
  their centre rule).
- [[delfosse2023continuity#A4]] (heuristic labels): exceeded; ground truth is the exact owner
  plane.
- [[delfosse2023continuity#A5]], [[delfosse2023continuity#A7]] (per-game hyperparameters, SPACE
  learning rate): not met; one setting for both games, no per-game tuning, and the model is
  slot attention, not SPACE. The claim is tested for its mechanism (motion supervision raises
  detection), not its numbers.
- [[delfosse2023continuity#A6]] (5,000 steps at batch 16, 5 seeds): steps S from the pilot
  (likely 5k-20k at batch 16); 3 seeds for B-full, 1 per ablation.
- [[cheng2022masked#A1]], [[cheng2022masked#A2]] (natural photos at 512-1024 px, ImageNet
  backbone): **broken**; pixel art at 320x224 and a scratch encoder (A-ref's recognizer target
  is the only pretrained part). [[cheng2022masked#A3]] (mask-supervised): met by A-ref.

### Correctness checks (`src/checks/`, run by `./run.sh` and `--smoke`)

- Hypothesis (`derandomize=True`): matching metrics are invariant to permuting slots; recall is
  1 when predicted masks equal ground truth and 0 when empty; merge and split rates on
  constructed cases; scroll compensation recovers an integer shift of a random texture
  exactly; the block-matching displacement of a pasted moving sprite equals its motion.
- `torch.autograd.gradcheck` (float64) on the soft dice + BCE mask loss and on the
  alpha-weighted motion reconstruction.
- X6's GW checks (invariance, velocity) carried over with its code.
- Bootstrap determinism: the same seed gives the same interval.

### Smoke mode

`./run.sh --smoke`: synthetic frames (random sprites 2-24 px moving on a scrolling textured
background, with a synthetic owner plane and sprite list), the recognizer replaced by a
randomly initialised tiny conv net (no download), every arm 20 steps, evaluation, the atlas
export with K_c = 3, the GW baseline on 50 points, the checks. CPU, under 1 minute, writes only
under `runs/2026-11-28-object-encoder/smoke/`.

### Hand-off to X4b

- Outputs per frame: active slots with alpha masks (stride 4), the slot vector (128-d), the
  64-d embedding, a velocity, the alpha mass (an existence score), and a track: the slot index
  carried by the temporal predictor, so one object keeps one slot across frames.
- Nothing freezes the slot vector to appearance: it is trained by reconstruction through a
  separate decoder and a separate embedding head, so X4b can fine-tune the encoder and add
  heads. The track is what a later per-object consequence loss attaches to (the user's idea
  of embeddings coming to encode what contact with an object does, or whether it can be
  shot): predict, from a tracked slot and the player's slot, the next-step events (life lost,
  score change, pickup, the slot disappearing after a hit) that the harness logs. No such loss
  is trained here.
- X4b's object-token input uses B-full or A-ref by this plan's decisions (above).

### Domain repo

No new harness code: masked export (c9b779a) and attract capture exist. `run.sh` uses a harness
checkout at c9b779a or a later main commit (path given by `GTH_HARNESS`, commit checked and
recorded in `results.json`), with its own `uv` environment and `gth cores fetch`.

### Papers the plan leans on that the KB doesn't have (for the user; none fetched)

- DINOv2 (Oquab et al., 2023, arXiv 2304.07193), and "Vision Transformers Need Registers"
  (Darcet et al., 2023, arXiv 2309.16588): the recognizer.
- VideoSAUR (Zadaianchuk et al., NeurIPS 2023, arXiv 2306.04829): temporal feature-similarity
  targets for video slots.
- SAVi++ (Elsayed et al., NeurIPS 2022, arXiv 2206.07764): depth/flow targets, moving cameras.
- Adaptive Slot Attention (Fan et al., CVPR 2024, arXiv 2406.09196): a per-image slot count.
- SCALOR (Jiang et al., ICLR 2020, arXiv 1910.02384): scales sequential object discovery to
  about 100 objects; the closest prior on count.
- SPAIR (Crawford and Pineau, AAAI 2019) and G-SWM (Lin et al., NeurIPS 2020): grid-cell object
  discovery and its video version.
- FT-DINOSAUR (Didolkar et al., 2024, "On the transfer of object-centric representation
  learning"): fine-tuning the recognizer.
- Motion grouping (Yang et al., ICCV 2021, arXiv 2104.07658) and "Guess What Moves"
  (Choudhury et al., BMVC 2022, arXiv 2205.07844): motion-only grouping baselines.

## Budget

- `gpu: yes`: slot attention with 128 slots over 4,480 tokens, decoded at 80x56 per slot, is
  too slow on CPU; the Mac's MPS, through the supervisor's GPU slot. Stage 0 and the atlas
  scoring are CPU and can run outside the slot.
- **Wall clock, 970 min.** The run's share is 520 min:
  - venv and harness environment 10; masked re-export of 4 recordings 30; two held-out attract
    captures and exports 15; DINOv2 feature cache (14,000 frames at 2,816 and 1,232 tokens) 20;
  - Stage 0 15; Stage 1 pilot 15;
  - Stage 2 training: 7 runs x 45 min (40 min of steps plus loading) = 315;
  - evaluation of 8 models and test-time K on 2,000 frames 30; atlas export, t-SNE and GW 15;
  - smoke runs and debugging while developing 30; margin 25.
  The reproduction's share is 450 min: the same full run once, without development and
  margin. The user's rating, about 40 min, is hers and not counted.
- **Downloads, 520 MB.** The run's share is 260 MB: pip wheels for torch, numpy, scipy,
  scikit-learn, POT, pillow, zstandard and hypothesis for Python 3.9 on macOS arm64, about
  110 MB; DINOv2 ViT-S/14-reg weights and pinned hub code, about 90 MB; the harness's `uv`
  environment and `gth cores fetch`, about 60 MB if its caches don't serve them. The
  reproduction's share is the same 260 MB in a fresh clone (the pip and uv caches outside the
  checkout will likely serve most of it). Under 1 GB in total; no data downloads (recordings
  are local, ROMs are the user's).
- **Disk** (not a budget key, flagged because the disk filled before): about 6 GB under `runs/`
  during the run (masked shards about 1.2 GB, the DINOv2 feature cache about 4.5 GB, atlas
  about 75 MB); the feature cache is deleted when the run ends.
- These numbers rest on an unmeasured MPS step time. The pilot fixes S to the time budget, so
  overrunning the steps can't overrun the wall clock; the export and feature-cache times are
  the least certain items.
