---
id: 2026-11-30-object-encoder-x4c
title: X4c - score X4b's separated slots (R3 recipe) on the confirmation frames, then at most one pre-committed remedy round
claims: [locatello2020slot#C10, seitzer2023bridging#C1, didolkar2025transfer#C16, jia2023improving#C12, zadaianchuk2023videosaur#C12]
assumptions: [locatello2020slot#A1, locatello2020slot#A2, locatello2020slot#A4, seitzer2023bridging#A1, seitzer2023bridging#A2, seitzer2023bridging#A4, seitzer2023bridging#A5, didolkar2025transfer#A1, didolkar2025transfer#A2, didolkar2025transfer#A5, didolkar2025transfer#A7, jia2023improving#A1, jia2023improving#A2, jia2023improving#A3, zadaianchuk2023videosaur#A1, zadaianchuk2023videosaur#A2, zadaianchuk2023videosaur#A4]
status: approved
gpu: yes
budget_wall_min: 885
budget_downloads_mb: 0
ci_smoke: true
approved: Zoey 2026-11-30
---

# X4c - score X4b's separated slots (R3 recipe) on the confirmation frames, then at most one pre-committed remedy round

## Hypothesis

X4b ([2026-11-29-object-encoder-x4b](../2026-11-29-object-encoder-x4b/results.md)) found the
lever that gets slots out of the collapsed symmetric state: frozen DINOv2 features as the
slot-attention input (rungs R2 and R3 both separated at step 3,250). Both then ended
`converged-fail`: on the 200 validation frames `obj_recall_large` peaked at 0.041 (R2, K=128)
and 0.040 (R3, K=32), with `merge_rate` about 0.55 and 0.80. No rung reached its confirmation
evaluation, so what the separated slots actually segment, by sprite size and per-frame count,
is unmeasured. X4c measures it first and picks at most one remedy from that measurement.

The user decided TU1 a on 2026-11-30: slots are off the critical path (the policy runs on patch
tokens; slots return only if X20's emulator-object ceiling arm shows objects help). X4c is
therefore a bounded side track with a hard stop rule.

Expected, stated now so the plan can be held to it:

- **Stage 1** (R3's recipe, retrained): the prior from X4b's validation numbers is that
  `obj_recall_large` on the 500 confirmation frames lands near 0.04, below the 0.1 gate, so
  the stop rule most likely fires after stage 1 and the unsupervised track pauses until X20.
  The by-size and by-count table and the mask overlays are the deliverable either way.
- **Count** ([[locatello2020slot#C10]], X4a's criterion unchanged): recall falls as the
  per-frame count rises. Expected `inconclusive`, since the criterion needs `obj_recall_all >= 0.2`
  and R3 was at about 0.012 on validation.
- **Slots versus clustering** ([[seitzer2023bridging#C1]]): on MOVi, DINOSAUR's slots beat
  K-Means on the same DINO features in mBO (by 0.6 points on MOVi-C and 11.9 on MOVi-E, the
  more crowded set). If the separated slots carry anything beyond the features' own clusters,
  R3 beats a per-frame K-Means (K=32) on the same 80x56 PCA-64 features. Here the bar is set at
  a 0.05 gain in `obj_recall_large`.
- **Stage 2** (only if earned): the remedy the table points at raises `obj_recall_large`:
  a sampled (shared-Gaussian) slot init beats X4b's learned per-slot table
  ([[didolkar2025transfer#C16]]; also [[locatello2020slot#C13]], not tested here, which says
  per-slot init slightly hurts discovery); annealed zero-mean noise on the learned queries helps
  ([[jia2023improving#C12]]); or a temporal feature-similarity target stabilises masks that are
  Voronoi-like or position-bound ([[zadaianchuk2023videosaur#C12]]).

## Success criteria

Metric definitions are under Method, "Metrics" (X4a's, unchanged, plus X4c's comparison
metrics). All metrics are on the **500 confirmation frames** (minutes 8.5-10, 125 per recording,
as in X4a and X4b), with paired stratified-bootstrap 95% intervals (strata: recording; 2,000
resamples, `numpy.random.default_rng(20261130)`), bounds recorded as `<metric>_ci_low` /
`<metric>_ci_high`. "R3" is the stage-1 retrain (Method, Stage 1), not X4b's surviving
checkpoint. A stage-2 claim whose arm is not run (stage 2 not earned, or a different remedy
picked by the trigger rule) is `inconclusive`.

- locatello2020slot#C10: supports if recall_count_slope_ci_high < 0 and obj_recall_all >= 0.2; contradicts if recall_count_slope_ci_low > -0.02 and obj_recall_all >= 0.2; otherwise inconclusive.
- seitzer2023bridging#C1: supports if slot_kmeans_gain_large >= 0.05 and slot_kmeans_gain_large_ci_low > 0; contradicts if slot_kmeans_gain_large_ci_high < 0; otherwise inconclusive.
- didolkar2025transfer#C16: supports if sampled_init_gain_large >= 0.05 and sampled_init_gain_large_ci_low > 0; contradicts if sampled_init_gain_large <= 0; otherwise inconclusive.
- jia2023improving#C12: supports if noise_gain_large >= 0.05 and noise_gain_large_ci_low > 0; contradicts if noise_gain_large <= 0; otherwise inconclusive.
- zadaianchuk2023videosaur#C12: supports if simtarget_gain_large >= 0.05 and simtarget_gain_large_ci_low > 0; contradicts if simtarget_gain_large <= 0; otherwise inconclusive.
- tolerance obj_recall_large: 0.03
- tolerance obj_recall_all: 0.05
- tolerance recall_count_slope_ci_high: 0.02
- tolerance recall_count_slope_ci_low: 0.02
- tolerance slot_kmeans_gain_large: 0.03
- tolerance slot_kmeans_gain_large_ci_low: 0.03
- tolerance slot_kmeans_gain_large_ci_high: 0.03
- tolerance sampled_init_gain_large: 0.05
- tolerance sampled_init_gain_large_ci_low: 0.05
- tolerance noise_gain_large: 0.05
- tolerance noise_gain_large_ci_low: 0.05
- tolerance simtarget_gain_large: 0.05
- tolerance simtarget_gain_large_ci_low: 0.05

X4a's C10 criterion and tolerances are copied unchanged. The K-Means baseline is deterministic
given its seed and the features, so `slot_kmeans_gain_large`'s spread comes from R3's training,
which is not bit-exact on CUDA (X4b kept `cudnn.benchmark` on); 0.03 is about the gap between
X4b's R3 peak and final validation values (0.040 vs 0.035) plus margin. Stage-2 gains take X4a's
0.05 for gains between two trained arms. `obj_recall_large` gets a tolerance because the stage
gates below use it, although the gates are decision rules and not claim criteria.

**Stage gates (decision rules, fixed now):**

- **Gate S1 (after stage 1):** R3's confirmation `obj_recall_large` < 0.1: stop. Stage 2 is not
  run, its claims are `inconclusive`, and the unsupervised slot track pauses until X20. At
  >= 0.1: stage 2, one remedy round, after T4 (below).
- **Gate S2 (after stage 2):** the round's picked arm (chosen on the 200 validation frames, then
  confirmed on the 500) has confirmation `obj_recall_large` < 0.3 (X4a's G1): stop, and the track
  pauses until X20. At >= 0.3 (with `merge_rate` < 0.8 reported, as in X4b): the arm is a slot
  model X20's arm (vi) may use. No second remedy round either way.

## Method

### Context

- X4a ([2026-11-28-object-encoder](../2026-11-28-object-encoder/plan.md)) set the metrics, the
  size and count bins and gate G1 (`obj_recall_large` >= 0.3); its slots collapsed.
- X4b ([2026-11-29-object-encoder-x4b](../2026-11-29-object-encoder-x4b/results.md)) ran the
  ladder R0-R3: R0 and R1 stayed collapsed; R2 and R3 separated and ended `converged-fail`.
  Its follow-ups that matter here: the resume is not bit-exact (loader reseeding,
  `cudnn.benchmark`); the run needs `--ram-cap-gb 24` (peak private 21.71 GB on a 34.28 GB
  host, the preflight underestimates the loader's commit charge); the feature cache is 18.4 GB
  for every clip frame and takes about 32 min to rebuild; the per-rung median step time and
  data wait are not written by the ladder. X4b's oracle (best achievable recall with stride-4
  hard masks) is `oracle_obj_recall_large` 0.973 and `oracle_obj_recall_all` 0.785: the grid
  caps recall in the tiny bin, not the large one.
- TU1 a (user, 2026-11-30): slots are off the critical path (trajectory update, section 3,
  "X4c slots after separation").
- **Code base.** Stage 1 runs on a copy of X4b's `src/` (at X4b's merged commit, file by file
  under this experiment's `src/`), with only the changes listed under Stage 1. The run library
  T4 (`lib/gthrun/`: Windows-safe loader, memory guard with a measured per-worker commit charge,
  resume that replays the data stream with deterministic kernels, frame bootstrap, results
  writer) comes later; **stage 2 waits for T4** and runs on it, so its resumes are exact.

### What survives on TheaterPC (listed read-only on 2026-11-30)

- X4b's PC clone `D:\research\object-encoder-x4b\run-7eb5418` (at 0c94f3a),
  `runs\2026-11-29-object-encoder-x4b\ladder\`: `ckpt_R0.pt` to `ckpt_R3.pt` and
  `ladder_state.json` all survive. `ckpt_R3.pt` (5,421,580 B, sha256
  `46a9350ee1fd55a08d0ef6d736ed86c30c95836f600cafa457138fc480e163d0`) and `ckpt_R2.pt`
  (5,569,420 B, sha256 `fde362ce64f161db83a7879b1d9f5bb6546ebf82dc1ff2c137ded60c2e768be9`) hold
  each rung's final state (model and optimizer; `ladder_run.save_ckpt` at the rung's end: R3 at
  step 19,000, R2 at 20,000).
- `cache\` holds only `pca.npz` and the `shifts_*.npy` files: **the feature cache (about
  18.4 GB) is gone** and is rebuilt (about 32 min).
- X4a's inputs survive under `D:\research\object-encoder\repo\runs\2026-11-28-object-encoder\`:
  the four shards (1,441,015,232 B, checked against `src/data/shards.sha256`) and the DINOv2
  weights `dinov2_vits14_reg4_pretrain.pth` with the pinned hub code. D: has 844 GB free. So
  nothing is downloaded.

### Data, splits and the evaluation-only rule

X4a's shards: gunbird and s1945, two recordings each, frames with the Psikyo owner plane.
Splits as in X4b: training minutes 0-8, validation minutes 8.0-8.5 (64 fixed clips for the loss
and collapse metrics, 200 frames for the ladder's G1 check and stage 2's arm pick), confirmation
minutes 8.5-10 (500 frames, 125 per recording). **The agent never reads game RAM:** the owner
plane is used only to score (ground-truth sprite masks) and is never an input or a training
target. A check (below) asserts that no training or inference batch carries owner-plane data.

### Stage 1 (TheaterPC CUDA, inside the supervisor's GPU slot)

1. **Start-up**: the checks (below), including the device checks on the PC's GPU; the shard
   manifest check; the feature-cache rebuild (X4b's `featcache.py`: DINOv2 ViT-S/14-reg on every
   clip frame, X4b's PCA refit recipe, PCA-64, written with a done-marker). The cache is **kept**
   at the end (`--keep-cache`) for X19, and its path, row count, size and a manifest hash are
   recorded in `results.json`.
2. **R3 retrain** (the verdict-bearing model): X4b's rung R3 exactly (R2's DINOv2 PCA-64
   features plus the diff map as slot-attention input, Fourier position code, the motion-weight
   balance, X4a's per-slot learned init, K=32, SAVi-style predictor, per-slot MLP broadcast
   decoder; feat MSE x1, motion L1, pixel MSE x0.1; batch 16, clips of 4 at frameskip 2; AdamW,
   peak lr 4e-4, 1,000-step warm-up, then constant), seed 0, with X4b's Stage P setting for R3
   (bf16, recompute on, dec_chunk 32, 3 workers, no pin) and X4b's Stage L rules: `separated`
   (`slot_cos` <= 0.8, `spread_slot` >= 0.5, `top_share` < 0.8 at two consecutive evaluations),
   the plateau rule (loss EMA < 1% over 1,000 steps) with one lr halving, `converged-fail` at
   the second plateau. The rung's own G1 check on the 200 validation frames is logged but does
   not stop training (X4c needs the final model either way). **Cap 90 min** of rung time (X4b's
   R3 took 56 min). The model at the rung's end (converged-fail, or the cap) is the one scored.
   An X4b-style `stuck` outcome (never separated by step 2,500) is recorded and ends stage 1
   with Gate S1 failed.
3. **Interruptions.** X4b's resume isn't bit-exact, so stage 1 never resumes mid-rung: an
   interrupted rung (reboot, killed process) restarts from step 0 with the cache kept (its
   done-marker), at most twice; the interrupted attempt's time counts against the budget.
4. **Scoring** on the 500 confirmation frames: R3; the per-frame K-Means baseline (below); and,
   informational only, X4b's surviving `ckpt_R3.pt` and `ckpt_R2.pt` (sha256-pinned above; if
   missing or mismatched at run time, skipped and reported). The checkpoint scores give a
   second R3 run (a run-to-run spread for the same recipe, reported next to R3) and R2 at K=128.
   They don't decide anything.
5. **K-Means baseline** (for [[seitzer2023bridging#C1]]): per frame, K-Means with K=32 on the
   same 80x56 PCA-64 feature map the slots see (no position features; `sklearn.cluster.KMeans`,
   already pinned in X4b's requirements, `n_init=4`, `random_state=20261130`), each cluster's hard
   mask upsampled to native resolution and scored with the same matching as the slots.
6. **The breakdown table** (R3, K-Means, and the two checkpoints): recall by per-frame visible-count
   bin ([0,20), [20,40), [40,60), [60,inf)) x size bin (tiny < 36 visible px, small 36-255,
   large >= 256) x moving / static, with ground-truth counts per cell; plus `merge_rate`,
   `split_rate`, `hidden_fp_rate` and the active-slot count per frame (slots with any argmax
   pixel) per count bin.
7. **Mask overlays for the user's eye**: 24 confirmation frames (6 per recording, spread over the
   count bins, picked by a fixed rule: the frames nearest to each bin's median count, then
   evenly spaced), each as a PNG of the frame with R3's argmax slot masks in a fixed colour
   table, the owner-plane sprite outlines, and matched / missed marks; the same for K-Means.
   They stay under `runs/` (game imagery, never committed) and are copied to the supervisor's
   scratch for the user. Not scored.

**Remedy trigger (fixed now, read off R3's stage-1 table, used only if Gate S1 passes).** The
first rule that holds, in the pre-committed order, picks the one remedy round:

- (a) **merge-dominated**: `merge_rate` >= 0.5, or a median active-slot count below half of K
  (slots unused): sampled slot init and annealed query noise;
- (b) **position-bound or Voronoi-like**: `split_rate` >= 0.2 on large sprites, or
  `hidden_fp_rate` >= 0.5 (slots laid on background tiles): the temporal similarity target;
- (c) **tiny bin is the gap**: `obj_recall_large` >= 0.3 and `obj_recall_tiny` < 0.1: a finer
  grid;
- none of these holds: (a).

At X4b's validation numbers (`merge_rate` about 0.80) the rule picks (a).

### Stage 2 (only if Gate S1 passes; after T4; TheaterPC CUDA)

Each arm is R3's recipe on T4's run library with the one change below, seed 0, under the same
Stage L rules and a **90 min cap per arm**, scored like R3 on the 500 confirmation frames, with
each gain a paired difference on those frames. The feature cache is stage 1's kept cache if it
still matches its manifest, otherwise rebuilt.

- **Round (a), two arms**, so the two claims are separated:
  - **a1 sampled init**: slots drawn per sample from a learned shared Gaussian (mean and
    log-sigma learned, as in Slot Attention, DINOSAUR and FT-DINOSAUR) instead of the per-slot
    table. `sampled_init_gain_large` = `obj_recall_large`(a1) - `obj_recall_large`(R3), for
    [[didolkar2025transfer#C16]].
  - **a2 annealed query noise**: the per-slot learned table kept, plus zero-mean Gaussian noise
    on the initial queries in training, its standard deviation scaled by a cosine from 1 to 0
    over the first 10,000 steps (jia2023improving's 30,000 scaled to X4b's runs of about
    20,000 steps), times the table's per-dimension std at init. `noise_gain_large` =
    `obj_recall_large`(a2) - `obj_recall_large`(R3), for [[jia2023improving#C12]].
  - The arm picked for Gate S2 is the one with the higher validation `obj_recall_large`.
- **Round (b), one arm**, b1: VideoSAUR's temporal feature-similarity loss added to the feature
  reconstruction (time shift k=1 at frameskip 2, softmax temperature 0.075, the cached PCA-64
  DINOv2 output features at 80x56 as the similarity source (VideoSAUR's C9 prefers DINO keys; the
  cache holds outputs, a stated departure), weight set so its gradient norm on slot attention
  at init equals the feature term's, as X4b balanced the motion term). `simtarget_gain_large` =
  `obj_recall_large`(b1) - `obj_recall_large`(R3), for [[zadaianchuk2023videosaur#C12]].
- **Round (c), one arm**, c1: decoder and mask grid at stride 2 (160x112) with the slot-attention
  input unchanged. First the oracle at stride 2 (no training) is reported next to X4b's stride-4
  oracle; the arm runs at batch 16 if it fits X4b's Stage P rule (peak allocated + 1 GiB <=
  8.5 GiB), else at batch 8 (reported). No KB claim; `tiny_gain` = `obj_recall_tiny`(c1) -
  `obj_recall_tiny`(R3) is reported.

### Assumptions of the tested claims

- [[locatello2020slot#A1]] broken on purpose (30-70 sprites, pixel-art backgrounds), as in X4a;
  [[locatello2020slot#A2]] met in the main (no segmentation labels; the motion target and diff
  map are unsupervised cues); [[locatello2020slot#A4]] broken: K=32 is below the count in the
  busiest bins, so C10's "K raised to the count" condition holds only in the [0,20) and [20,40)
  bins; the table shows recall per bin so the bins where it holds can be read separately.
- [[seitzer2023bridging#A1]] met in kind (frozen self-supervised ViT; DINOv2 is trained on
  LVD-142M rather than ImageNet); [[seitzer2023bridging#A2]] met (K fixed for the dataset);
  [[seitzer2023bridging#A4]] broken (rendered 2D pixel art; motion cues used in training);
  [[seitzer2023bridging#A5]] broken (320x224 frames, an 80x56 grid, no square crop). Also
  R3 feeds the features as the slot-attention input through an MLP, as DINOSAUR does, but at
  stride 4 instead of patch level ([[seitzer2023bridging#A3]], not cited by C1).
- [[didolkar2025transfer#A1]] partly met (single-frame evaluation, but training on clips with a
  predictor); [[didolkar2025transfer#A2]] met (K fixed); [[didolkar2025transfer#A5]] met in kind
  (DINOv2 ViT-S/14, but frozen, not fine-tuned: C16's comparison is inside FT-DINOSAUR);
  [[didolkar2025transfer#A7]] broken (one domain, no zero-shot transfer; X4c compares on held-out
  minutes of the training recordings).
- [[jia2023improving#A1]] broken (K=32, clips, 320x224); [[jia2023improving#A2]] broken (frozen
  DINOv2 input, not a 4-layer CNN); [[jia2023improving#A3]] partly met (unsupervised
  reconstruction, but about 20,000 steps at batch 16, not 250k at 128, hence the scaled
  anneal).
- [[zadaianchuk2023videosaur#A1]] met in kind (frozen DINOv2, not DINO);
  [[zadaianchuk2023videosaur#A2]] met; [[zadaianchuk2023videosaur#A4]] changed (features at
  stride 4 rather than patch level). C12's statement is about the SlotMixer decoder; X4c keeps
  X4b's MLP broadcast decoder (VideoSAUR's C11 finds the two match), so the test is of the
  similarity loss's stabilising effect with an MLP decoder, a stated departure.

### Metrics

X4a's definitions, unchanged (its plan, "Metrics"): ground truth (every list sprite with
`visible_px > 0` in the owner plane), Hungarian matching on IoU >= 0.5 or the small-sprite
centroid rule, `obj_recall_tiny / small / large / all`, `merge_rate`, `split_rate`,
`hidden_fp_rate`, `recall_count_slope` (OLS slope of per-frame recall on per-frame visible count,
per +10 sprites, with a fixed effect per recording; here on the one R3 model). New:
`slot_kmeans_gain_large` = `obj_recall_large`(R3) - `obj_recall_large`(K-Means), and the stage-2
gains above, each a paired difference over the same 500 frames with the bootstrap above; the
active-slot count per frame.

### Correctness checks (`src/checks/`, run by `./run.sh` and `--smoke`)

- X4b's checks, carried over with the copied code (metrics, motion, model, bootstrap, ladder
  controller on the known-answer traces, shard I/O, Stage P switches, oracle, memory guard).
- New: the K-Means baseline on a constructed feature map (two feature clusters on a synthetic
  two-sprite frame give recall 1); the paired bootstrap's determinism and its interval on a
  constructed difference; the remedy trigger and both gates on constructed tables (each branch,
  including "none holds" and ties at the thresholds); the overlay export on synthetic frames
  (file count, size, colour table); the checkpoint loader (sha256 check, a missing or mismatched
  file is skipped with a record, state-dict keys match the copied model); the evaluation-only
  rule (training and inference batches carry no owner-plane arrays); the restart-from-scratch
  path (an interrupted rung restarts at step 0, the cache done-marker is honoured, the attempt
  count stops at 2); the 90 min cap ends the rung and the final model is still scored.
- **On the PC's GPU before the full run** (device-dependent paths): checkpoint save and load with
  `map_location`, bf16 autocast against fp32 on a batch, data loading into the device with 3
  workers, and loading `ckpt_R3.pt` on CUDA and scoring 4 frames.
- Stage 2 adds checks for its arms on T4's harness: the sampled init's statistics (as X4b's),
  the noise schedule (1 at step 0, 0 from step 10,000, cosine in between), the similarity
  loss on a constructed pair (identical frames give a diagonal affinity target), and stride-2
  masks against the oracle on synthetic sprites.

### Smoke mode

`./run.sh --smoke`: X4b's synthetic frames and owner planes, a random tiny conv net standing in
for DINOv2 (no download), the ladder controller with scaled-down numbers over the R3 rung (and,
in stage 2, every arm) for 20 steps each, a simulated interruption and restart, the K-Means
baseline, scoring, the table, 4 overlays, the trigger rule and the checks. CPU, under 3 minutes,
writes only under `runs/2026-11-30-object-encoder-x4c/smoke/`. CI runs it (`ci_smoke: true`).

### How it runs on TheaterPC

Stage 1 takes about 2 h on the PC, so it goes through the launcher (docs/pc-launcher.md, on the
unmerged `pc-launcher` branch). If the launcher is merged and set up by then: one job,
`run.sh --ram-cap-gb 24 --keep-cache`, with a resume command that restarts the rung from step 0
(Stage 1, step 3) and `--max-resumes 2`. If it isn't: X4b's practice, a detached script over
`ssh theaterpc` that writes its exit code to a file, with a `watch.py` command watch, split into
three phases of under an hour each that start from the previous phase's outputs: (1) checks and
the cache rebuild (about 45 min), (2) the R3 rung (56 min, cap 90), (3) scoring, K-Means, table
and overlays (about 25 min). An interrupted phase reruns from its start. Stage 2 runs on T4 and
the launcher (by then merged, or stage 2 waits for it), with T4's exact resume.

### Domain repo

None. No harness code; the shards and DINOv2 weights are X4a's, already on the PC.

## Budget

`gpu: yes`, TheaterPC (RTX 3080 10 GB, CUDA), inside the supervisor's GPU slot: the retrain and
the arms need the GPU (R3 at 0.175 s/step). Smoke and checks run on the Mac CPU. Downloads:
**0 MB** (shards and DINOv2 weights are on the PC; torch 2.10.0+cu128 and X4b's other wheels are
in the PC's uv cache and the Mac's; a download that turns out to be needed stops the run). Disk:
about 19 GB on D: per clone (the 18.4 GB cache, kept for X19), twice with the reproduction's
clone; 844 GB free.

**Wall clock, 885 min in total**: stage 1 395, stage 2 490 (spent only if Gate S1 passes).

- **Stage 1, run share 230 min**: development, smoke and checks on the Mac 40; PC clone and venv
  from the uv cache 10; checks including the GPU device checks 10; the cache rebuild 32 (X4b
  measured); the R3 rung at its 90 min cap (X4b's 56 min plus a margin for the restart rule's
  first restart being partly spent); scoring R3, K-Means and the two checkpoints on 500 frames,
  the table and the overlays 25; margin 23.
- **Stage 1, reproduction share 165 min**: the supervisor's fresh clone on the PC (empty
  `runs/`, so the cache is rebuilt): clone and venv 10, checks 10, cache 32, rung cap 90,
  scoring 23. The reproduction uses its own cache; it does not reuse the one kept for X19.
- **Stage 2, run share 270 min** (worst case, round (a) with two arms): adapting the arms to T4
  and their smoke on the Mac 30; PC checks 10; two arms at 90 min each 180; scoring and the
  validation pick 30; margin 20. Rounds (b) and (c) have one arm and fit in about 180.
- **Stage 2, reproduction share 220 min**: checks 10, the cache rebuild 32 (fresh clone), the
  arms 180, scoring after them (inside the arms' caps' slack, no margin).
- GPU slot holds: stage 1 about 2.5 h, its reproduction about 2.5 h; stage 2 about 4 h, its
  reproduction about 3.5 h.
- **Memory**: `--ram-cap-gb 24` on the PC as X4b needed (peak private 21.71 GB); the Mac runs only
  the smoke and the checks (well under 2 GB).
