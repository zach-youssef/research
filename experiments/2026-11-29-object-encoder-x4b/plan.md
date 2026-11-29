---
id: 2026-11-29-object-encoder-x4b
title: X4b - why X4a's slots collapsed, a gated GPU ladder of setup fixes that re-runs gate G1, then X4a's claims and an adaptive-slot stage on the first recipe that passes
claims: [locatello2020slot#C10, seitzer2023bridging#C4, seitzer2023bridging#C9, delfosse2023continuity#C2, cheng2022masked#C12, fan2024adaptive#C6, fan2024adaptive#C11, fan2024adaptive#C15]
assumptions: [locatello2020slot#A1, locatello2020slot#A2, locatello2020slot#A4, seitzer2023bridging#A2, seitzer2023bridging#A4, delfosse2023continuity#A1, delfosse2023continuity#A2, delfosse2023continuity#A3, delfosse2023continuity#A4, delfosse2023continuity#A5, delfosse2023continuity#A6, delfosse2023continuity#A7, cheng2022masked#A1, cheng2022masked#A2, cheng2022masked#A3, fan2024adaptive#A1, fan2024adaptive#A2, fan2024adaptive#A3, fan2024adaptive#A4, fan2024adaptive#A5, fan2024adaptive#A6]
status: approved
gpu: yes
budget_wall_min: 925
budget_downloads_mb: 150
ci_smoke: true
approved: zyoussef 2026-11-29
---

# X4b - why X4a's slots collapsed, a gated GPU ladder of setup fixes that re-runs gate G1, then X4a's claims and an adaptive-slot stage on the first recipe that passes

## Hypothesis

X4a (2026-11-28-object-encoder) stopped at gate G1: its B-full pilot gave one slot almost every
cell (`obj_recall_large` 0.000, merge_rate 1.0). The investigation below (desk audit plus Mac
CPU diagnostics, exploratory) finds that the collapse is the **symmetric initial state never
being left**, not something training produced: at initialisation all 128 slots are nearly the
same vector after slot attention (mean pairwise cosine 0.9994), the alpha logits differ across
slots by about 1e-3, and in 100-150 training steps no single change (schedule, slot init, K,
decoder position encoding, recognizer features as the input) breaks the symmetry on the CPU.
X4a's pilot ran only 115 steps, with a warm-up that jumped from 4e-6 to 4e-4 at step 10 and a
cosine decay to zero by step 115, against the 100k-500k steps of the published recipes.

**No implementation bug was found** (Method, "Background: the bug check", exploratory). An
independent Slot Attention (Locatello et al. 2020, Algorithm 1) and MLP broadcast decoder,
written without X4a's code and loaded with matched weights, agree with X4a's SlotAttention,
chunked decoder and whole model + losses on every output, attention map, alpha and parameter
gradient (136 comparisons in float64, none off by more than 1e-5 relative); the pipeline
outside the model (frames, diff maps, targets, feature-target layout and ids, optimizer
coverage, schedule) is consistent. In a known-answer test X4a's own encoder, Slot Attention,
learned per-slot init and decoder, trained on synthetic sprites, start in the same symmetric
state (slot cosine 0.98, `spread_slot` 0.004) and leave it within 1,500 steps (2 min of CPU),
ending at FG-ARI 0.62 and object recall 0.80. So identical slots at initialisation are the normal
starting state of this code, and X4a's 115 steps were far too few to leave it. The check also
measured a design hazard that the ladder now addresses: at X4a's init the motion L1 term
carries about 70x the gradient of the feature and pixel terms, and the global gradient norm
(11.9) is clipped to 1, so the reconstruction terms that drive separation get about 1/12 of
their gradient (H6, rung R1 under D5).

Expected:

- (i) **Length is necessary but not sufficient.** X4a's recipe with only the schedule fixed and
  about 4x the steps (rung R0) still collapses; the recipe moved toward DINOSAUR's and
  VideoSAUR's (a smooth decoder position code and a balanced motion term, then frozen recognizer
  features as the slot-attention input, rungs R1-R2; the slot init per D2) leaves the collapsed state and passes
  the G1-style gate within the ladder's shared 12 h of GPU, where each rung runs until it passes,
  converges without passing, or is stuck in the symmetric state (Stage L), not for a fixed time.
- (ii) **K=128 is not the cause of the collapse** (K=32 collapses the same way on the CPU), but it
  is the dominant cost (the per-slot decoder runs at K x 4,480 positions), so K=32 (rung R3)
  buys steps. The user's question, whether a learned slot count would help: an adaptive count
  (AdaSlot, [[fan2024adaptive]]) can only drop slots that already differ, so it cannot repair a
  symmetric collapse; it belongs after a fixed-K recipe works, where it is expected to
  over-segment less than fixed K_max at equal recall ([[fan2024adaptive#C11]]), to track the
  per-frame object count ([[fan2024adaptive#C6]]) and to miss more tiny sprites
  ([[fan2024adaptive#C15]]).
- (iii) Once a recipe passes, X4a's expectations stand unchanged and are re-tested with X4a's
  criteria: recall falls with count ([[locatello2020slot#C10]]), the recognizer target helps
  ([[seitzer2023bridging#C4]]), halving K raises merges ([[seitzer2023bridging#C9]]), motion
  helps ([[delfosse2023continuity#C2]]), and the mask-supervised reference is weakest on small
  objects ([[cheng2022masked#C12]]).

What runs depends on the scope the user picks (Options, D1): the recommended scope runs Stage 0,
the implementation checks (Stage B), the performance pick (Stage P) and the ladder (Stage L) now, exploratory, and re-plans Stages 2-3 with measured step times.

## Success criteria

Metric definitions are under Method, "Metrics" (X4a's, unchanged, plus the adaptive ones).
"B-full" is the first ladder rung that passes, mean over its 3 seeds; other arms 1 seed. Every
difference also needs its stratified-bootstrap 95% interval to exclude 0 to count as `supports`
(otherwise `inconclusive`), with bounds recorded as `<metric>_ci_low` / `<metric>_ci_high`. If
no rung passes the ladder gate (Stage L), or Stages 2-3 are not run under the approved scope,
every claim is `inconclusive`.

- locatello2020slot#C10: supports if recall_count_slope_ci_high < 0 and obj_recall_all >= 0.2; contradicts if recall_count_slope_ci_low > -0.02 and obj_recall_all >= 0.2; otherwise inconclusive.
- seitzer2023bridging#C4: supports if recog_gain_recall >= 0.10 and recog_gain_recall_ci_low > 0; contradicts if recog_gain_recall <= 0; otherwise inconclusive.
- seitzer2023bridging#C9: supports if k_merge_gain >= 0.05 and k_merge_gain_ci_low > 0 and k_split_gain >= 0; contradicts if k_merge_gain <= 0; otherwise inconclusive.
- delfosse2023continuity#C2: supports if motion_gain_recall >= 0.10 and motion_gain_recall_ci_low > 0; contradicts if motion_gain_recall <= 0; otherwise inconclusive.
- cheng2022masked#C12: supports if small_gap_ref <= -0.10 and small_gap_ref_ci_high < 0; contradicts if small_gap_ref >= 0; otherwise inconclusive.
- fan2024adaptive#C6: supports if ada_count_corr >= 0.5 and ada_count_corr_ci_low > 0.3; contradicts if ada_count_corr_ci_high < 0.2; otherwise inconclusive.
- fan2024adaptive#C11: supports if ada_split_gain >= 0.05 and ada_split_gain_ci_low > 0 and ada_gain_recall_ci_low > -0.03; contradicts if ada_split_gain <= 0 or ada_gain_recall_ci_high < -0.03; otherwise inconclusive.
- fan2024adaptive#C15: supports if ada_tiny_gap <= -0.05 and ada_tiny_gap_ci_high < 0; contradicts if ada_tiny_gap >= 0; otherwise inconclusive.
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
- tolerance ada_count_corr: 0.1
- tolerance ada_count_corr_ci_low: 0.1
- tolerance ada_count_corr_ci_high: 0.1
- tolerance ada_split_gain: 0.03
- tolerance ada_split_gain_ci_low: 0.03
- tolerance ada_gain_recall_ci_low: 0.03
- tolerance ada_gain_recall_ci_high: 0.03
- tolerance ada_tiny_gap: 0.05
- tolerance ada_tiny_gap_ci_high: 0.05

X4a's criteria and tolerances are copied unchanged, so X4b re-tests the same thresholds. The
tolerances are wide because the arms are short CUDA runs whose kernels are not bit-deterministic;
the seed spread of B-full's 3 seeds is reported next to each difference. The ladder's gates
(Stage L) are decision rules, not claim criteria, and get no tolerance.

## Method

### Background: the investigation (exploratory)

Everything in this subsection is **exploratory**: Mac CPU, 16 real clips, a proxy feature
target, 100-150 steps, one seed, not produced by `run.sh` and never reproduced. It motivates the
ladder; it decides nothing on its own.

**Desk audit.** X4a's Stage 1 (B-full, `experiments/2026-11-28-object-encoder/src/model.py` and
`train.py` at main fe5ac56) against the recipes the KB records. Each row is a difference and the
collapse hypothesis it raises.

| item | X4a | DINOSAUR ([[seitzer2023bridging]]) / VideoSAUR ([[zadaianchuk2023videosaur]]) / others | hypothesis |
|---|---|---|---|
| steps, schedule | S = 115 (probe over the first 10 steps, CUDA start-up included); lr 4e-7..4e-6 for steps 0-9, then 4e-4 at step 10, cosine to 0 by 115 | DINOSAUR 500k steps, 10k warm-up, exponential decay (half-life 100k); VideoSAUR 100k, warm-up 2.5k; SAVi ([[kipf2022conditional]]) 100k-200k, warm-up 2.5k; no warm-up lowers ARI ([[locatello2020slot#C11]]) | H1: far too short to leave the symmetric start; the step jump and the decay to 0 make it worse |
| slot init | per-slot learned table, `randn(K, D)/sqrt(D)` (norm about 1), K fixed | sampled from a learned Gaussian shared over slots (DINOSAUR, VideoSAUR, Slot Attention); per-slot init "slightly hurts" discovery ([[locatello2020slot#C13]]) and is worse in mBO and fixes K ([[didolkar2025transfer#C16]]) | H4: small, nearly isotropic init vectors give near-identical slots after the first iteration; no noise to break ties |
| slot-attention input | scratch conv encoder on RGB + scroll-compensated diff, stride 4, 80x56 = 4,480 tokens | the frozen ViT's features (MLP on them) are the input and the target (DINOSAUR); a scratch ResNet34 works but over 500k steps ([[seitzer2023bridging#C6]]); scratch training "without collapse" needed the improved recipe ([[didolkar2025transfer#C6]]) | H5: an untrained encoder gives the slots nothing to separate on early in training |
| decoder position code | a learned per-position table (4,480 x 64) at std 0.02 | DINOSAUR's MLP decoder adds a learned position embedding over 196-784 tokens | H2: the tiny table leaves every slot's alpha the same at every position; it is also a slot-free path that can fit the mean target per position |
| K and token count | K = 128 over 4,480 tokens | K = 6-24 over 196-784 tokens; too many slots over-segment ([[fan2024adaptive#C3]]), K = 11 vs 7 "slightly harmful" ([[locatello2020slot#C13]]) | H3: K dilution; also K x positions sets the decoder's cost |
| slot dim, iterations | 128, 3 | 128/256 (DINOSAUR; 64/128 "can collapse", [[seitzer2023bridging#C8]], for the Transformer decoder); 3, then 2 on later frames (VideoSAUR) | minor; the MLP decoder is reported robust |
| decoder size | hidden 64, 2 layers | hidden 1024-2048, 4 layers (DINOSAUR; AdaSlot) | H10: too little capacity per slot (cost grows with K x positions x hidden) |
| loss balance | feat MSE (PCA-64, unwhitened, about 4) x1, motion L1 x1, pixels x0.1 | feature reconstruction only (DINOSAUR); plus a temporal similarity loss (VideoSAUR, whose Mixer decoder is unstable without it, [[zadaianchuk2023videosaur#C12]]) | H6: one term dominates the gradient. Measured by the bug check: the **motion** L1 term (about 70% of its target cells are 0, so one slot predicting 0 everywhere is a cheap minimum) has about 70x the gradient norm of feat and pix on slot attention at init, and the global clip to 1 scales the rest down about 12x; X4a's feat loss rose from 3.98 to 4.91 after the lr jump |
| batch, clip, precision | 16 clips, clip 1.0, fp32 | DINOSAUR 64, clip 1, 16-bit; VideoSAUR 128, clip 0.05; SAVi 64, clip 0.05 | H9: noisier gradients; secondary |
| throughput | 295 s of the pilot's 472 s waiting for data; steady 4.1 s/step | - | H7: the GPU idles, so a time budget buys few steps |
| mask grid | 80x56 (4 native px) | the 14-16 px patch grid | H8: fine masks need more steps to organise; kept on purpose (bullets are 2-6 px) |

**CPU diagnostics** (`src/diagnose/collapse.py`, committed; exploratory). It imports X4a's model,
motion and shard code unchanged and swaps one factor per variant. Inputs: 16 clips (4 per shard,
minutes 0-8) from the four 2026-11-27 v2 attract and random-play shards on the Mac, because X4a's
feature cache and re-exported shards are gone (the Mac worktree was removed after the merge; on
TheaterPC only the shards, shifts and the DINOv2 weights remain, not the cache). The feature
target is a **proxy**: a fixed, seeded random conv projection of RGB to 64-d at stride 4, scaled
to X4a's initial feature-loss level; not DINOv2. Batch 4, AdamW 4e-4 after a 25-step linear
warm-up (variant `x4a` replays X4a's realised schedule), grad clip 1.0, seed 0. Logged on 8 fixed
clips: `top_share` (share of last-frame cells the most-used slot owns by argmax), `distinct`
(argmax slots in use per frame), `spread_slot` and `spread_pos` (standard deviation of the
centred alpha log-masks across slots, and across positions), `slot_cos` (mean pairwise cosine of
the last-frame slots, diagonal included), and per-module gradient norms. Peak RSS (`/usr/bin/time -l`)
was at most 4.6 GB per process. One lapse: the first training batch (x4a, base, sampled) ran
three processes in parallel, each peaking at about 4.1 GB, and the script's own sampler (current
RSS at log steps) under-read the peak at 1.5 GB, so their combined peak may have passed the 6 GB
cap the brief set; the Mac stayed up. The sampler was switched to the getrusage high-water mark
and the rest ran one process at a time. Wall clock about 31 of the 45 minutes allowed; no
downloads; no MPS.

At initialisation (step 0, mean over 8 clips):

| variant | change from X4a | top_share | distinct | spread_slot | slot_cos |
|---|---|---|---|---|---|
| base | none | 0.998 | 2.9 | 0.0015 | 0.9994 |
| pos_std1 | position table at std 1 | 0.21 | 69 | - | 0.9994 |
| fourier | Fourier position code (8 frequencies) through a linear map | 0.17 | 66 | - | 0.9994 |
| sampled | shared Gaussian init, learned mean, sigma 1 | 0.85 | - | 0.0071 | 0.986 |
| init_std1 | per-slot table at std 1 | 0.89 | - | - | 0.986 |
| k32 | K = 32 | 0.46 | 4 | 0.0010 | 0.9994 |
| hid256 | decoder hidden 256 | 0.94 | - | - | 0.9994 |
| featin | proxy features as slot-attention input (MLP), no conv encoder | 0.77 | 7.8 | 0.0020 | 0.9984 |
| fourier_sampled | fourier + sampled | 0.26 | 61 | 0.0088 | 0.985 |

Training (same 16 clips, values at the last logged step):

| variant | steps | top_share | distinct | spread_slot | slot_cos |
|---|---|---|---|---|---|
| x4a (X4a's schedule) | 115 | 1.000 | 1.0 | 0.0008 | 1.000 |
| base | 150 | 0.877 | 1.9 | 0.0016 | 1.000 |
| sampled | 150 | 0.834 | 2.8 | 0.0201 | 0.997 |
| featin | 100 | 0.937 | 2.1 | 0.0064 | 0.994 |
| k32 | 100 | 0.904 | 2.3 | 0.0010 | 1.000 |
| fourier_sampled | 100 | 0.408 | 51 | 0.0040 | 0.995 |

What it shows:

- **The collapse is present at initialisation and is a symmetry, not a learned merge.** Slots are
  nearly identical after slot attention (cosine 0.9994), and the alpha log-masks differ across
  slots by about 1e-3, so the argmax mask, and X4a's metrics on it, are decided by noise; the
  argmax picks one slot almost everywhere because one slot's decoded logit is marginally larger
  at every position (spread across positions is about 1e-4). This is X4a's pilot signature
  (merge_rate 1.0, all 128 slots "active" by soft alpha mass).
- **Changes that spread the position code (pos_std1, fourier) change the argmax picture, not the
  slots**: distinct argmax slots go from 3 to 60-70 with slot_cos unchanged, i.e. masks become a
  position-driven tiling. Argmax counts are therefore not a collapse measure on their own;
  `spread_slot` and `slot_cos` are.
- **Training does not leave the symmetric state within 100-150 steps** under any single change:
  slot_cos stays at or above 0.997 in every variant. Sampled init is the only one whose
  across-slot spread grows (0.007 to 0.020 at step 150), still far from separated masks.
- **X4a's realised schedule ends exactly in X4a's state** (top_share 1.0, one slot) once the lr
  decays to 0, so the reproduced signature needs no bug in the evaluation.
- **The slot-init parameters get almost no gradient**: about 1e-3 against several units for
  slot attention and the decoder MLP (the per-position table gets about 5e-4). By symmetry each
  slot's gradient is nearly the same, so they move together.
- **K = 32 collapses the same way** (H3 not supported as the cause), and runs about 2.9x faster
  per step on the CPU (0.87 s vs 2.5 s for fourier_sampled at K = 128, batch 4, 8 threads),
  consistent with the decoder's cost scaling with K.
- **Frozen features as the input (featin) don't break the symmetry in 100 steps either** (proxy
  features, slot_cos 0.994); the Fourier position code with sampled init keeps 50 argmax slots in
  use, but as a position tiling (slot_cos 0.995), not as separated slots.
- **The CPU cannot separate H1 from H2, H4 and H5**: the published recipes leave the symmetric
  start over thousands of steps, which this budget cannot reach on the CPU, and the proxy target
  is not DINOv2. Hence the GPU ladder below (the brief's step 3).

**On adaptive slot counts (the user's question).** Over-provisioned K does not look like the cause:
K=32 collapses too, and AdaSlot's keep/drop MLP maps each slot to keep-drop logits, so identical
slots get identical keep probabilities and the zero-mask decoder renormalises over identical
masks. AdaSlot itself starts from a fixed-K_max model trained 200k steps (paper Sec. 4, as the
note records), and its own ablation shows that the wrong drop mechanics collapse to one group
([[fan2024adaptive#C9]]). What K=128 does cost is speed, and with a working recipe, over-
segmentation ([[fan2024adaptive#C3]]), which is what an adaptive count addresses. So the
adaptive stage (Stage 3) follows a passing fixed-K recipe and starts from its checkpoint (Options,
D3).

### Background: why X4a ran only 115 steps

X4a's plan boxed training by wall clock, not by step count or convergence: the pilot was to run
S = floor(15 min / step time) steps, with the step time measured over the first 10 steps and the
warm-up set to min(1000, 0.1 S). Two things made S small. The K=128 model is slow (a steady
4.1 s/step on the RTX 3080, since the per-slot decoder runs K x 4,480 positions), so even the full
15 min is about 220 steps. And the probe timed CUDA start-up and the loaders' first batches
(7.77 s per step over steps 0-9), so S came out at 115 and the pilot trained 472 s, half its
budget, with the warm-up recomputed at step 10 (lr jumped from 4e-6 to 4e-4) and a cosine to 0 by
step 115 (X4a results.md, Deviations and Notes). A time box sized from a single step-time
estimate fixes the step count before anything is known about how long the model needs; X4b's
ladder stops on what the model does instead (Stage L), under one overall cap.

### Background: the bug check (exploratory)

Prompted by the user's question whether identical slots point to an undiscovered bug: the
diagnostics above replay X4a's own code, so they cannot rule one out. Code in `src/check/`
(committed): `refsa.py` (the reference, written from the papers: every op spelled out, LayerNorm,
GRU gates and softmax included, not calling the modules under test), `reference.py` (checks 1, 2,
4) and `known_answer.py` (check 3). Mac CPU, one process at a time, no downloads, no MPS.

1. **Reference comparison** (float64, `reference.py`, 7.6 s, peak RSS 2.17 GB): X4a's
   SlotAttention at K = 7 and 128 (slots, attention, gradients of inputs, slots and every
   parameter), the Decoder in its chunked, checkpointed training path (alpha, recon, velocity and
   gradients, with and without the feature outputs), and the whole SlotVideoModel + `losses` on
   2 real clips at X4a's resolution (K = 20; slots, alpha and recon per frame, the loss and all 55
   parameter gradients), the predictor being torch's own layer in both. **136 comparisons, 0
   mismatches**; the worst relative error is 4e-4 of a 4e-16 value (absolute 4e-16).
2. **Symmetry at init** (random weights, 3 seeds, 4 real frames through X4a's random-weight
   encoder, or Gaussian inputs; off-diagonal slot cosine):

   | init | inputs | K | cos before | after 1 iteration | after 3 |
   |---|---|---|---|---|---|
   | X4a per-slot, `randn/sqrt(D)` | X4a encoder, real frames | 128 | 0.00 | 0.90 | 0.98 |
   | reference shared Gaussian (Glorot mu, log sigma) | X4a encoder, real frames | 128 | 0.02 | 0.10 | 0.54 |
   | X4a per-slot | Gaussian inputs | 128 | 0.00 | 0.43 | 0.73 |
   | reference shared Gaussian | Gaussian inputs | 128 | 0.02 | 0.07 | 0.34 |

   K = 7 gives the same values to 0.01. Two things make X4a's start more symmetric than the
   reference's: the init vectors are small (norm about 1 against about 11), so the GRU's output is
   dominated by the update, which is the same for every slot while attention is near uniform;
   and the random-weight encoder's tokens are themselves similar (mean cosine 0.87), so attention
   has little to discriminate on. Neither is a bug; check 3 shows the state is left in training.
3. **Known answer** (`known_answer.py`, 18 min each, peak RSS 1.09 / 0.87 GB): X4a's encoder,
   SlotAttention and Decoder (no predictor, single frames, pixel MSE only, K = 6, stride-4 grid
   of 16x16, AdamW 4e-4 with a 500-step warm-up, clip 1.0, batch 32) on 64x64 synthetic sprites
   (2-4 flat-coloured squares and discs on black), evaluated on 256 fixed held-out images:

   | impl | steps | left symmetry (slot_cos < 0.9) | FG-ARI | recall at IoU 0.5 | slot_cos | spread_slot |
   |---|---|---|---|---|---|---|
   | X4a (per-slot init) | 14,678 | by step 1,500 | 0.62 | 0.80 | 0.43 | 7.4 |
   | reference (shared Gaussian init) | 14,233 | at about step 6,000 | 0.79 | 0.03 | 0.46 | 0.99 |

   Both leave the symmetric state and group the sprites. X4a's path segments them (recall 0.80);
   the reference with the shared sampled init groups foreground well (FG-ARI 0.79) but its slots
   also take large parts of the background, so few masks reach IoU 0.5 with an object, and it
   left the symmetric start 4x later. This bears on rung R1 (D2).
4. **Pipeline audit** (`reference.py`): consecutive frames differ (mean absolute difference
   0.033-0.036); frame 0's diff map is 0 and the others equal current minus the compensated
   previous frame (max error 6e-8), 18-19% of their pixels non-zero; the RGB targets are the 4x4
   averages, y-major like every other flattening; displacements non-zero in 30% of cells (max 6
   px); a constructed feature cache shows `feature_targets` maps target ids to rows and keeps the
   y and x orientation through the resampling; clip target ids address the cache row of the clip's
   last frame (`data.py`, `base + j`). All 55 parameters, `init` included, are in AdamW (weight
   decay 0.01, which also decays `init`; negligible at 4e-4 x 0.01 per step) and receive finite,
   non-zero gradients; the per-slot `init` gradients are nearly parallel (mean cosine 0.89),
   which is the symmetry, not a fault. Loss parts at init: feat 1.01 (random target), motion
   0.26, pix 0.19; gradient norm on slot attention 0.14 (feat), 9.7 (motion), 0.06 (pix x0.1);
   global norm before clipping 11.9. The schedule function does what its docstring says (the
   step jump X4a's pilot saw came from S = 115, not from `lr_at`). Not checkable here: the real
   DINOv2 PCA targets, since the cache is gone (X4a recorded the PCA's explained variance; the
   rebuilt cache's per-channel std is checked in Stage B, below).

### Games, data and what is reused from X4a

- Train and evaluate on gunbird and s1945 (Psikyo), X4a's four recordings, X4a's time split
  (minutes 0-8 train, 8.5-10 evaluation) and X4a's evaluation sampling. X4a's re-exported masked
  shards (v5, `--sprite-masks yes`) on TheaterPC at `D:\research\object-encoder\repo\runs\`
  (about 1.44 GB) are reused as a read-only input outside the run's clone: `run.sh` takes their
  directory from `X4B_SHARDS`, checks every file against a sha256 manifest committed in
  `src/data/shards.sha256` (hashes only, nothing ROM-derived), and records the manifest's hash in
  `results.json`. A clone without them re-exports with the harness as X4a did (same commands).
- The DINOv2 weights (`dinov2_vits14_reg`) and the pinned hub code from X4a's PC clone are used
  through `TORCH_HOME` pointing outside the clone (sha256 checked); otherwise downloaded (about
  90 MB).
- **The feature cache must be rebuilt**: it was deleted after X4a's run. It is rebuilt on the GPU
  as in X4a (fp16, memory-mapped, about 4.5 GB, deleted at the end), now for every clip frame,
  not only the last, because rungs R2-R3 feed the recognizer features to slot attention.
- **Stage 0 is not re-run as X4a's Stage 0**: its M0, M0-raw and `dino_fg_probe_auc` results are
  X4a's and are cited from X4a's `results.json`. X4b's Stage 0 is the checks below plus the
  oracle.
- The agent never reads game RAM: sprite lists and owner planes are evaluation targets (and
  A-ref's targets) only, as in X4a.

### Engineering fixes carried over from X4a's follow-up list

- **Step-time probe after start-up**: the step time is the median of steps 20-50 (after CUDA
  start-up and the loaders' first batches), not steps 0-9. The ladder no longer uses it to set a
  step count (Stage L stops on convergence); Stage P and Stage 2's S (under D1 b) do.
- **Schedule**: in the ladder, a linear warm-up of 1,000 steps, then constant lr, halved only
  after separation on a held-out plateau (Stage L); no fixed-length decay. For Stage 2, linear
  warm-up then cosine to 10% of the peak, never to 0. The realised lr per step is logged, and a
  check asserts the warm-up has no jump and the ladder's lr is never below half the peak.
- **Throughput**: decoded frames and shifts are memory-mapped in `runs/` and the loader uses
  prefetching workers; data wait per step is logged and a rung warns if it exceeds 20% of the
  step time.
- **Collapse logging during training**: every 250 steps on the 64 fixed held-out validation clips
  (Stage L), `top_share`, `distinct`, `spread_slot`, `spread_pos`, `slot_cos`, the validation loss
  and per-module gradient norms (`src/diagnose/collapse.py`'s definitions, moved into `src/`,
  computed in fp32 whatever Stage P picks), written to `runs/.../<rung>/collapse.jsonl` and
  summarised in `results.json`.
- **Checkpoints and resume**: every 250 steps or 15 min of wall clock, whichever comes first, and
  at every rung's end (`runs/.../<rung>/ckpt_*.pt`; the last two kept, plus each rung's final
  one). A checkpoint holds the model, the optimizer, the lr state, the RNG states, the loader's
  position and the ladder controller's state (rung, outcomes so far, the loss EMA and the
  windows' histories, the cap time used). `run.sh` resumes from the latest one, so a crash loses
  at most 15 min of training plus a restart of about 5 min. Rung checkpoints also let a failure
  be diagnosed from the trained model.
- **Oracle in `src/checks/`**: the stride-4 majority-owner oracle through `evaluate.score` and
  `train.native` (X4a diagnosis: 0.756 `obj_recall_all`, 0.967 large on 40 evaluation clips) and
  the one-label prediction (exactly 0.000, merge_rate 1.0) on a smoke fixture; on the real
  evaluation frames in the full run, where the oracle must reach `obj_recall_large` >= 0.9.
- **Preflight vs actual VRAM**: the estimate and the measured peak per stage, logged side by side;
  a warning when the measurement is higher; the training terms recalibrated with the
  autograd-saved activations (X4a: 5.44 GB estimated vs 7.16 GB measured).
- **RAM cap basis**: min(50% of physical RAM, available at start minus 2 GB); on macOS the smoke
  run also samples the physical footprint.
- **Guard robustness**: the RAM guard stops the run after 3 consecutive sampling failures instead
  of continuing unguarded; a clear refusal when free VRAM is under the 0.3 GB margin, instead of a
  bare ValueError from `set_per_process_memory_fraction`.
- **LF writes**: `results.json`, `results.md` and the logs opened with `newline="\n"` and
  `encoding="utf-8"`.
- **Install logs**: `uv pip install` without `--quiet`, so the run's downloads can be read from
  its log.
- **Provenance**: `src/data/roles_gunbird.json`'s loader says it is a byte copy of X3's file.

### Model: the parts every rung shares

X4a's B-full as committed (stride-4 grid of 80x56, clip of 4 samples at frameskip 2, SAVi-style
1-layer transformer predictor, per-slot MLP broadcast decoder with alpha softmax over slots and
one velocity per slot, losses feat MSE x1 / motion L1 x1 / pixel MSE x0.1, AdamW lr 4e-4,
batch 16, clip 1.0, fp32 unless Stage P picks otherwise), changed only as each rung says. Collapse
metrics and the stopping rules on the validation split (Stage L); the confirming G1 metrics on 500
evaluation frames (125 per recording, evenly spaced; the full 2,000 in Stage 2).

### Stage B: implementation checks (Mac CPU, before any GPU step; must pass)

`run.sh` runs these first and stops with a non-zero exit, before the ladder, if one fails.

- **B1, reference comparison**: `src/check/reference.py` against the code the ladder trains (X4a's
  model plus every rung's changes: the sampled init, the Fourier position code, the feature input
  path, each compared with its reference counterpart), float64. Passes if every comparison is
  within 1e-5 relative (or 1e-8 absolute) and the pipeline audit's assertions hold (optimizer
  coverage, non-zero finite gradients for every parameter, target alignment, feature layout).
  About 1 min.
- **B2, known answer**: `src/check/known_answer.py`, 18 min each, seed 0, for X4a's path and for
  the R1 recipe's slot init. Each passes if, at its end, `slot_cos` <= 0.7 and `spread_slot` >=
  0.5 (left the symmetric state) and FG-ARI >= 0.5. Object recall at IoU 0.5 is reported, not
  gated (the reference's sampled init reached 0.03 with FG-ARI 0.79 in the bug check). A failure
  stops the run; it means the code that would run on the GPU cannot separate sprites.
- **B3, feature cache**: after the rebuild, per-channel std of the PCA targets over 1,000 rows
  must be above 1e-3 for every channel (targets not constant), logged with the explained variance.

These are decision rules, not claim criteria, and get no tolerance. Thresholds were set after the
exploratory bug check above (X4a's path: slot_cos 0.43, spread_slot 7.4, FG-ARI 0.62), with
margin.

### Stage P: performance settings for the PC (TheaterPC CUDA, inside the GPU slot, before the ladder)

The user asked to optimise for the PC's hardware (RTX 3080 10 GB, Ampere) before the ladder.
Stage P runs after Stage B passes and the feature cache is rebuilt, outside the ladder's 12 h
cap, and picks one setting that every rung then uses. It changes speed and memory only; the
numeric check below guards the results. Built-in tools only, nothing installed: torch's own
switches and profiler, and `nvidia-smi`.

- **Switches** (flags in X4b's `train.py`, written in the run, each logged in `results.json`):
  `--precision fp32 | tf32 | bf16` (`tf32` sets `torch.backends.cuda.matmul.allow_tf32` and
  `torch.backends.cudnn.allow_tf32`; `bf16` is `torch.autocast("cuda", torch.bfloat16)` with TF32
  on, the slot-attention softmax, the decoder's online-softmax accumulators and every loss kept in
  fp32); `--recompute on | off` (the decoder's activation checkpointing); `--dec-chunk N`;
  `--compile on | off` (`torch.compile`); `--workers N`, `--pin-memory on | off`;
  `cudnn.benchmark` on for every setting. Collapse metrics and the G1 evaluation always cast to
  fp32.
- **Measurements**, all on X4a's B-full at K=128 (rung R0's model, batch 16, the real loader and
  feature cache): per setting, 20 steps of warm-up and 40 timed steps; median step time, data wait
  per step (time blocked on the loader), peak VRAM (`max_memory_allocated` and
  `max_memory_reserved`), and GPU utilisation and memory from `nvidia-smi
  --query-gpu=utilization.gpu,memory.used,power.draw --format=csv -l 1` logged alongside (GPU
  idle time = the share of samples at 0% utilisation).
  - P1 fp32, recompute on, chunk 16 (X4a's setting; the baseline). P2 tf32. P3 bf16.
  - P4-P6 the same three with recompute off, each only if a 3-step probe's peak reserved VRAM
    is at most 8.5 GB (1.5 GB of the 10 GB left); otherwise recorded as `skipped: VRAM`. (X4a
    measured 7.16 GB with recompute on in fp32, so at K=128 it may fit only in bf16.)
  - P7 the fastest of P1-P6 at chunk 32 and 64 (recompute on only; with recompute off the chunk
    size doesn't change the stored activations' total).
  - P8 `torch.compile` on the fastest so far, only if `import triton` works in the run's venv
    (Inductor needs Triton for CUDA, which the Windows wheel of torch 2.10 doesn't bundle);
    otherwise `skipped: no triton`, nothing installed.
  - Loader: the fastest compute setting with X4a's 3 workers and no pinned memory, then 6
    workers with pinned memory; if data wait is still above 10% of the step time, 8 workers.
- **Profiling** (built-in only; Nsight is out of scope unless the user installs it later): for P1
  and the chosen setting, `torch.profiler` with CPU and CUDA activities over
  `schedule(skip_first=10, wait=2, warmup=3, active=5)`, saving a Chrome/Perfetto trace and the
  `key_averages()` table sorted by CUDA time; and one `torch.cuda.memory._record_memory_history`
  snapshot over 5 steps of the chosen setting's model with recompute off and with the chosen chunk
  size, to size the VRAM headroom (pickle for the memory viz). The traces and the snapshot stay
  under the clone's `runs/` (tens to hundreds of MB, not committed); the top 30 rows of each
  `key_averages` table and the headroom numbers go into `results.json`'s `stage_p` block and
  `results.md`.
- **Numeric check (decision rule, fixed now, before any measurement):** P1's fp32 run is extended
  to 200 steps from seed 0, and the candidate setting runs the same 200 steps on the same batches.
  The candidate passes if no loss or gradient is non-finite and, for each of the four 50-step
  blocks, the block mean of the training loss is within 2% (relative) of fp32's, and the block
  mean of `spread_slot` on the validation clips at step 200 is within a factor 2 of fp32's (both
  are near their symmetric values this early; the check is that precision doesn't move them).
  A candidate that fails is replaced by the next fastest, at most twice; then fp32 with TF32
  off is used. The 2% is a guess at what bf16 noise looks like on this loss, not a measured fp32
  run-to-run spread (a second fp32 run would cost another 14 min).
- **Pick**: the fastest setting that fits in VRAM with 1.5 GB to spare and passes the numeric
  check. All settings' measurements, the pick and the reason are recorded in `results.json`
  (`stage_p`). R2 (feature input) and R3 (K=32) inherit the pick; their own step time, data wait
  and peak VRAM are logged per rung, and a rung whose peak would leave less than 1.5 GB falls back
  to recompute on. The run is exploratory under D1 a, and the pick changes no claim criterion.

### Stage L: the gated ladder (TheaterPC CUDA, inside the supervisor's GPU slot)

Rungs run in order; each is a fresh model from seed 0, with Stage P's setting. A rung's changes
are cumulative on the previous rung's (R0 is X4a's recipe). The changes are ordered by the
audit's evidence: R1 the two cheap changes that touch the symmetry (position code and loss
balance, plus the init under D2 b), R2 the DINOSAUR route (features as input), R3 the speed lever
(K). The four rungs share **one 12 h cap** (the user's choice: "Run the whole ladder within 12
hours"); there is no fixed length per rung and no separate R-long.

| rung | changes |
|---|---|
| R0 control | X4a's B-full; only the probe, the schedule and the loader fixed (above) |
| R1 | + a Fourier position code (8 frequencies, linear map) in the decoder instead of the per-position table (H2); + the motion weight set so its gradient norm on slot attention at init equals the feature term's (H6, D5 a); the slot init per D2 (recommended: X4a's per-slot init kept) |
| R2 | + frozen DINOv2 features (the rebuilt cache, PCA-64, at 80x56) as slot-attention input through LayerNorm + 2-layer MLP, with the scroll-compensated diff map (pooled to stride 4) concatenated, instead of the scratch conv encoder (H5, DINOSAUR's main route); targets unchanged |
| R3 | + K = 32 (cost; H3 as a lever, not a cause) |

**Splits.** The stopping rules run on a held-out **validation split**: minutes 8.0-8.5 of each
recording, the gap X4a left between training (0-8) and evaluation (8.5-10), so no training clip
is removed and the evaluation frames that decide G1 stay untouched by the stopping rules. From it,
64 fixed clips (16 per recording) for the loss and collapse metrics, and 200 frames (50 per
recording, evenly spaced) for the G1 check. `run.sh` checks that the shards' owner planes cover
those minutes; if they don't, the validation split is minutes 7.5-8.0, removed from training, and
`results.json` says so. The confirming G1 evaluation is X4a's: 500 evaluation frames, 125 per
recording.

**Schedule.** AdamW, peak lr 4e-4 (X4a's), linear warm-up over 1,000 steps from 0, then
constant. The literature's warm-ups are 2,500 steps (VideoSAUR, SAVi, batch 64-128) to 10,000
(DINOSAUR, Slot Attention, batch 64), 2-10% of 100k-500k-step runs; at 4.1 s/step (fp32, before
Stage P) 2,500 steps would be 2.8 h, most of a rung's share. 1,000 steps covers the time constant
of Adam's second-moment estimate (beta2 = 0.999, about 1,000 steps), which is what warm-up guards
early on; it's the shortest warm-up with that property, and it's the same for every rung so the
rungs compare. The known-answer test (500-step warm-up) left the symmetric state at step 1,000-
1,500. After separation (below), the lr is halved once on the first validation plateau; it never
goes below 2e-4 in the ladder.

**Evaluation interval.** Every 250 steps: the validation loss (the training loss on the 64 fixed
validation clips, no gradient) and the collapse metrics on the same clips, about 0.5 min at fp32
K=128 (4 forward batches). When the rung is separated: the G1 check on the 200 validation frames
every 1,000 steps and before any plateau decision, about 2 min. After a validation pass: the
confirming G1 evaluation on the 500 evaluation frames, about 5 min. All of it counts against the
12 h. Definitions, on the latest evaluation unless stated:

- **separated**: `slot_cos` <= 0.8 and `spread_slot` >= 0.5 and `top_share` < 0.8, at two
  consecutive evaluations. (Known-answer trace: X4a's path at step 1,000 had slot_cos 0.70,
  spread_slot 0.30, leaving; at 1,250, 0.46 and 1.2, separated; the reference at step 6,250 had
  0.79 and 0.96.) Otherwise the rung is **collapsed**.
- **loss EMA**: exponential moving average of the validation loss over the 250-step evaluations
  with a half-life of 500 steps (factor 2^-0.5 per evaluation). The validation clips are fixed, so
  this smooths the model's own step-to-step swings (the known-answer loss moved between 0.0027 and
  0.0064 at consecutive 250-step evaluations), not sampling noise.

**Rung outcomes, checked at every evaluation:**

1. **pass**: separated and the 200-frame validation `obj_recall_large` >= 0.3 (X4a's G1
   threshold), then confirmed on the 500 evaluation frames at >= 0.3 with `merge_rate` < 0.8
   reported. The ladder ends; this rung's recipe is B-full for Stages 2-3. If the confirmation
   fails, the rung goes on (logged `val-pass-unconfirmed`) and the G1 check repeats 1,000 steps
   later.
2. **converged-fail**: separated, and the loss EMA improved by less than 1% over the last
   W_p = 1,000 steps (a plateau), without a pass. The first plateau runs a G1 check and, if it
   doesn't pass, halves the lr and restarts the window; a second plateau with a failed G1 check
   ends the rung as `converged-fail`. Why 1,000 steps and 1%: in the known-answer trace after
   separation (step 1,250) the loss fell 65%, 24%, 30% and 7% in successive 1,000-step windows and
   was flat within its noise after about step 5,000, while FG-ARI and recall had levelled off by
   about step 3,500 (recall 0.82). A 1% threshold over 1,000 steps fires only on that flat part,
   so it doesn't cut a still-improving rung; a shorter window would sit inside the noise.
3. **stuck**: collapsed, at step >= 2,500 (warm-up + W_s), and `spread_slot` has not grown: the
   median of the last 3 evaluations is below 1.5x the minimum over the evaluations in the last
   W_s = 1,500 steps. **A loss plateau alone never stops a collapsed rung**: the symmetric state
   is a saddle on which the loss can go flat, or keep falling, while the slots stay identical. In
   the known-answer test, the reference's loss fell 70% (0.042 to 0.013) over its 6,000 symmetric
   steps, and X4a's path had its flattest stretch (0.0389 to 0.0383 between steps 500 and 750)
   just before it left the symmetric state at step 1,000, so a loss-delta rule would have stopped
   there. Why these numbers: leaving the saddle shows as roughly exponential growth of
   `spread_slot` (the reference's grew 2-2.5x per 1,000 steps from step 1,000 to 6,000: 0.005,
   0.010 at 2,250, 0.024 at 3,000, 0.055 at 4,000, 0.13 at 5,000, 0.41 at 6,000), after an early
   dip (0.027 at step 0 to 0.005 at step 1,000). Replayed on that trace, the rule's statistic
   (median of the last 3 over the window's minimum) was 1.97 at step 2,500 and 2.3-4.2 at every
   later evaluation until the trace separated at step 6,250, so it would never have stopped it;
   1.5x leaves margin for slower growth on the real task, the minimum as the baseline makes the
   dip harmless, and the first check at step 2,500 skips it. At fp32 K=128
   (4.1 s/step) 1,500 steps is about 1.7 h of training, about 2 GPU-h with the evaluations; at K=32,
   or after Stage P's speed-up, proportionally less. The windows are in steps, not time, because
   the trace they come from is in steps; they come from one toy run (batch 32, sprites), which is
   why the timeout path below keeps a slowly growing rung as a candidate rather than dropping it.
4. **timeout (share)**: the rung reached its time share (below) without 1-3. It gets a final
   evaluation (collapse metrics and the 500-frame G1 evaluation, about 6 min, inside the share)
   and is recorded with its state (separated or collapsed) and its `spread_slot` growth over the
   last W_s.

**Time allotment.** At its start a rung's share is (12 h minus the cap time used) / (rungs not
yet run), so R0 gets 3 h, and time a rung doesn't use (it passed, failed or got stuck early)
passes to the later rungs. R0 always runs (the control that says whether length alone was the
problem); if R0 passes, X4a failed for length and schedule only and the ladder ends. If R3 ends
with time left and no rung passed, the rest goes to **continuing** the most promising rung that
timed out: the separated one with the highest validation `obj_recall_large`, else the collapsed
one with the largest `spread_slot` growth over its last W_s; it resumes from its last checkpoint
with its lr, EMA and windows, under the same outcomes, until the cap. If no rung timed out, the
ladder ends early and the slot is released.

**The cap.** The 12 h counts the ladder's wall clock inside the slot across resumes (training,
evaluations, checkpoints; the time between a crash and its resume is not counted, but the
restart is). Training stops at 12 h minus 6 min so the running rung gets its final evaluation;
it's recorded as `timeout (cap)` with its state, and every rung's outcome, step count, collapse
trace and G1 numbers are reported. With no pass, every claim is `inconclusive`, and the report
lists the rungs' collapse traces for the user to choose among the remedies X4a listed (grid-cell
or SPACE-style discovery, tiling, aggregate slots, VideoSAUR's similarity target).

**Step counts this buys** (fp32 at X4a's 4.1 s/step for K=128; Stage P's setting scales them):
1,000 steps of training plus 4 collapse evaluations, one G1 check and the checkpoints take about
72 min, so the 12 h is about 10,000 K=128 steps for the whole ladder, R0's 3 h share about 2,500.
At K=128 a rung's first possible `stuck` decision (step 2,500) thus falls near the end of a 3 h
share; it matters more for later rungs with larger shares and for R3 (K=32, perhaps 2.9x faster by
the CPU ratio, about 7,000 steps in 3 h). This is still far below the published 100k+ steps; if no
rung passes, the length question stays partly open, and the timeout records say which rungs were
still leaving the symmetric state.

Per rung, `results.json` records the outcome, its step and cap time, the steps to separation and
to pass, the median step time and data wait, peak VRAM against the estimate, the collapse metrics
and validation loss at each evaluation, the lr changes, and the G1 metrics (`obj_recall_large`,
`obj_recall_all`, `merge_rate`, `split_rate`) on validation and, where run, on the evaluation
frames.

### Stage 2: X4a's arms on the passing recipe (run only under scope D1 b)

X4a's Stage 2 design, unchanged in arms and metrics, on the passing recipe: B-full x3 seeds,
B-norecog (no recognizer target; if the recipe takes the recognizer as input, B-norecog also
returns to the scratch conv encoder, so `recog_gain_recall` measures what the recognizer buys as
input and target together; reported as such), B-nomotion, B-Khalf (K/2: 64 if K=128, 16 if
K=32; it replaces B-K64 for [[seitzer2023bridging#C9]]), A-ref, and B-full@2K at test time
(possible now that slot init is sampled). Every arm the same S = floor(60 min / step time),
capped at 20,000, from the probe above with Stage P's setting (a fixed step count, so the arms
compare at equal steps; the passing rung's steps to pass are reported next to S). The breakdown table, the matching rules, the bootstrap
and the metric definitions are X4a's. The atlas and the GW baseline stay with X4a's Stage 2
re-plan (not in X4b).

### Stage 3: adaptive slot count (AdaSlot), from B-full seed 0 (run only under scope D1 b)

- **AdaSlot** on B-full seed 0's checkpoint, K_max = B-full's K: a 2-layer MLP (hidden 4 x slot
  dim) maps each slot of every clip frame to keep/drop logits; straight-through Gumbel-Softmax
  (temperature 1) gives a hard keep mask Z; the decoder zeroes dropped slots' alpha masks and
  renormalises (the "zero mask" of Eq. 11, delta 1e-8); loss = B-full's loss + lambda x the mean
  keep probability over slots, lambda = 0.1 (the MOVi value; [[fan2024adaptive#C10]] shows a
  narrow good range). Trained S/2 further steps.
- **B-cont**: B-full seed 0 continued S/2 steps without the adaptive parts, so both have the same
  total steps.
- At evaluation the kept slots (Z = 1) are AdaSlot's slots; matching and metrics as in X4a.
- Metrics: `ada_gain_recall` = obj_recall_all(AdaSlot) - obj_recall_all(B-cont);
  `ada_split_gain` = split_rate(B-cont) - split_rate(AdaSlot); `ada_tiny_gap` =
  obj_recall_tiny(AdaSlot) - obj_recall_tiny(B-cont); `ada_count_corr` = Pearson correlation of
  the per-frame kept-slot count with the per-frame visible ground-truth count, within recording
  (each recording's means removed), pooled. All with the paired stratified bootstrap. Reported,
  no criterion: the kept-count distribution, `track_consistency` of kept slots, and the merge
  rate.
- Assumptions: [[fan2024adaptive#A1]] (K_max >= the largest count) met at K=128 for most frames
  and not at K=32 (s1945 averages 56-73 sprites), so if R3 is the passing rung, A1 is **broken**
  and C11 is tested under it (said in the results); [[fan2024adaptive#A2]] (frozen DINO features
  as target and input) partly met: DINOv2 ViT-S/14 instead of DINO ViT-B/16, as input only on
  R2-R3; [[fan2024adaptive#A3]] (large objects) and [[fan2024adaptive#A4]] (up to 23 objects)
  **broken on purpose**: 2-6 px bullets and 30-70 sprites are the question; [[fan2024adaptive#A5]]
  (mixture decoder) met; [[fan2024adaptive#A6]] (still images, 3 seeds) broken: video clips with
  the temporal predictor, 1 seed.

### Assumptions of X4a's claims

As in X4a's plan (unchanged): [[locatello2020slot#A1]] broken on purpose (30-70 sprites);
[[locatello2020slot#A2]] and [[seitzer2023bridging#A4]] met except where motion is used
(B-nomotion meets A4); [[locatello2020slot#A4]] and [[seitzer2023bridging#A2]] met in kind (K
fixed per arm); [[delfosse2023continuity#A1]] broken on purpose (scrolling background, static
objects); [[delfosse2023continuity#A2]] partly met; [[delfosse2023continuity#A3]] changed (all
visible sprites); [[delfosse2023continuity#A4]] exceeded; [[delfosse2023continuity#A5]] and
[[delfosse2023continuity#A7]] not met (one setting, slot attention rather than SPACE);
[[delfosse2023continuity#A6]] steps from the probe; [[cheng2022masked#A1]] and
[[cheng2022masked#A2]] broken, [[cheng2022masked#A3]] met by A-ref.

### Metrics

X4a's definitions, unchanged (its plan, "Metrics"): `obj_recall_*`, `recall_count_slope`,
`merge_rate`, `split_rate`, `k_merge_gain`, `k_split_gain` (now B-full vs B-Khalf),
`recog_gain_recall`, `motion_gain_recall`, `small_gap_ref`, `hidden_fp_rate`,
`track_consistency`; the stratified bootstrap over evaluation frames (strata: recording; 2,000
resamples, `numpy.random.default_rng(20261129)`). Collapse metrics as in the Background, on the 64
fixed validation clips (Stage L). Adaptive metrics as in Stage 3.

### Correctness checks (`src/checks/`, run by `./run.sh` and `--smoke`)

- X4a's checks, carried over: permutation invariance of matching, recall 1 / 0 on constructed
  cases, merge and split rates, scroll compensation, block-matching displacement, gradchecks on
  the mask loss and the motion reconstruction, bootstrap determinism.
- New: Stage B's reference comparison and pipeline audit (`src/check/reference.py`, B1); the
  oracle check (above); the schedule check (no jump in the warm-up, lr never below half the peak
  in a rung); the **ladder controller** on recorded traces: the two known-answer traces from the
  bug check (step, validation loss, `slot_cos`, `spread_slot`, `top_share`; committed as a small
  JSON fixture in `src/checks/`) must never give `stuck`, and must give `separated` at X4a's step
  1,250 and the reference's 6,500; a constructed flat collapsed trace must give `stuck` at step
  2,500; a separated trace with a flat loss must halve the lr at the first plateau and give
  `converged-fail` at the second; the time shares and the continuation pick on constructed rung
  outcomes; a resume from a mid-rung checkpoint reproduces the controller state exactly. Stage P's
  switches on the CPU: every flag combination runs a forward and backward step on the smoke model;
  recompute on and off, and dec-chunk 4, 16 and K, give the same values and gradients in float64
  (X4a's `check_model` extended); CPU bf16 autocast matches fp32 within 5e-2 relative on the smoke
  model's loss, with the softmax and loss outputs in fp32; the numeric-check and pick logic on
  constructed timing and loss tables; the collapse metrics on constructed alpha tensors (identical slots give `spread_slot` 0
  and `slot_cos` 1; one-hot masks give `top_share` 1/K); the sampled init's statistics (mean and
  sigma of drawn slots within 5% of the parameters over 10,000 draws); AdaSlot's zero-mask
  decoding (masks of dropped slots are 0, kept masks sum to 1 per position, Hypothesis) and the
  straight-through gradient (`gradcheck` in float64 on the soft path); the memory guard
  (`check_memguard`, as in X4a, plus the repeated-sampling-failure stop).

### Smoke mode

`./run.sh --smoke`: X4a's synthetic frames and owner planes, a random tiny conv net standing in
for DINOv2 (no download), Stage P on the CPU with the CUDA-only settings skipped (fp32 vs CPU
bf16, recompute on and off, 3+5 steps each; the profiler and memory snapshot are CUDA-only and
skipped), the ladder controller with scaled-down numbers (warm-up 4 steps, evaluation every 5,
W_s and W_p 10 steps, a 90 s cap) over every rung, every Stage 2-3 arm 20 steps, evaluation on the
synthetic set, the checks. CPU, under 2 minutes, writes
only under `runs/2026-11-29-object-encoder-x4b/smoke/`. CI runs it (`ci_smoke: true`).

### Domain repo

No new harness code. Re-export (only if the shards are missing) uses the harness at c9b779a or a
later main commit, as in X4a.

### Options for the user

- **D1, scope.**
  - (a) **Recommended: Stage 0 checks, Stage B, Stage P and the ladder now; Stages 2-3 later.** The run is
    exploratory (`exploratory: true` in `results.json`): every claim `inconclusive`, no 7a
    reproduction, a decision for the user at the end (which rung passed, its step time).
    Stages 2-3 then run as an amendment approved with measured step times and steps-to-pass,
    with the criteria above unchanged. Why: X4a's budget rested on an unmeasured step time and
    was wrong by 2x; the ladder's outcome decides whether Stages 2-3 and their reproduction, about 23 h of GPU, are
    worth running at all, and what S should be. Budget 925 min, 150 MB (this frontmatter).
  - (b) Everything in one run (ladder, then Stages 2-3 automatically if a rung passes),
    reproducible, with the 7a reproduction. Budget 2,850 min and 300 MB (below), with the 12 h
    ladder run twice (two slot holds of about 13.5 h for the ladder parts). Fewer approval
    rounds; most of the budget rides on the ladder's outcome and on step times not yet measured.
- **D2, ladder order and R1's slot init.** (a) **Recommended: as above, with X4a's per-slot
  init kept in R1** (position code and loss balance first, then features as input, then K). The
  bug check's known-answer test is the reason: X4a's per-slot init left the symmetric start 4x
  sooner than the shared sampled init and segmented the sprites (recall 0.80 vs 0.03), against
  the published preference for sampled init ([[locatello2020slot#C13]], on CLEVR). (b) R1 with the
  shared sampled init (learned mean and log sigma, sigma initialised to 1) as first planned,
  testing H4 directly. (c) Features as input first (R2 before R1): DINOSAUR's main lever, but it
  changes the most at once and hides whether the cheap fixes were enough.
- **D5, the loss balance (H6).** (a) **Recommended: in R1, scale the motion term** so its
  gradient norm on slot attention at init matches the feature term's (computed on the first
  batch by the Stage B audit code and recorded; about 1/70 at X4a's init), keeping the clip at
  1.0. (b) Keep X4a's weights (motion stays a confound for every rung). (c) Replace the global
  clip with a per-loss normalisation: more change than a diagnostic rung needs.
- **D3, the adaptive count.**
  - (a) **Recommended: after a passing fixed-K recipe, from its checkpoint** (Stage 3), because
    AdaSlot cannot separate identical slots and starts from a trained fixed-K_max model in the
    paper.
  - (b) An adaptive rung inside the ladder (AdaSlot from step 0 on R1's recipe), as a collapse
    remedy in its own right: a fifth rung inside the same 12 h, which cuts every rung's share
    from 3 h to 2.4 h; the diagnosis predicts it collapses like R1 or worse, so it would mostly
    confirm that.
  - (c) Leave adaptive counts to a separate experiment.
  The order under (a): ladder, then Stage 2's B-full seed 0, then Stage 3.
- **D4, K in Stage 3.** If R3 (K=32) is the passing rung, K_max = 32 is below most s1945 frames'
  counts, which breaks [[fan2024adaptive#A1]]. (a) **Recommended: also train R2's recipe at
  K=128 for S steps when R3 passes, and run AdaSlot from that** (K_max = 128, about 60 min
  more, under D1 b); (b) accept K_max = 32 and say A1 is broken.

## Budget

- **Run split (the user's request at approval):** the run stops after Stage P at a supervisor gate;
  Stage L (the 12 h hold) starts only on the supervisor's go, after the optimisation results and the
  papers being read in parallel are in. The budget numbers are unchanged.
- `gpu: yes`, TheaterPC (RTX 3080 10 GB, CUDA), inside the supervisor's GPU slot. The CPU cannot
  reach the step counts that matter (above); the Mac's MPS is off the table (X4a crashed the Mac).
  Smoke and the checks run on the Mac CPU.
- **Wall clock, 925 min (scope D1 a, exploratory, so no 7a reproduction share).**
  - **Stage B, 40**, on the Mac CPU: B1 1 and B2's two known-answer runs of 18 min (one process
    at a time, peak RSS about 1.1 GB, measured), overhead 3; the PC's bundle, clone, venv from its
    uv cache and shard manifest check (20) run at the same time, so they add nothing;
  - feature-cache rebuild (DINOv2 on about 14,000 frames, every clip frame) 25, B3 and the checks
    and oracle on real frames 10: **35**;
  - **Stage P, 55**: the fp32 baseline extended to the 200-step numeric reference (about 14 at
    4.1 s/step), the other precision and recompute settings at 60 steps (about 10), the chunk
    sizes 4, `torch.compile` 4 (if Triton is there; compile time included), the loader settings
    4, the candidate's 200-step numeric check 7, profiling (two profiler runs with trace export
    and one memory snapshot) 6, process start-up per setting 5. This is above the supervisor's
    15-30 min guess because the fp32 reference alone runs 200 steps at 4.1 s; dropping the
    200-step check would save about 20 min but leave the precision change unguarded;
  - **ladder, 720**: the hard 12 h cap (Stage L), including its evaluations, checkpoints and the
    final evaluation; it can end earlier if a rung passes or every rung ends before its share;
  - smoke runs and debugging while developing 40; margin 35.
  The GPU slot is held once, for about 810 min (13.5 h): the cache rebuild, the real-frame checks,
  Stage P and the 12 h ladder, back to back.
- **Scope D1 b, 2,850 min** (2,970 with D4 a): the run's share 1,470, that is the 925 above with
  its 35 margin replaced by 50, plus Stage 2's 7 runs x 60 min = 420 and its evaluation 40, plus
  Stage 3's AdaSlot and B-cont at 30 min each = 60 and evaluation 10 (D4 a adds 60); the
  reproduction's share 1,380 (1,440 with D4 a), the same run in a fresh clone (Stage B, Stage P
  and the full 12 h ladder included, since the convergence rules may end it at a different
  point) without the development time and the margin. The ladder's 12 h is thus spent twice,
  24 h of GPU, in two slot holds of about 13.5 h, plus Stages 2-3 (about 9 h each run).
- **Downloads, 150 MB (D1 a)**: the DINOv2 weights and hub code, about 90 MB, if `TORCH_HOME`
  outside the clone doesn't serve them; small wheels the PC's uv cache lacks, about 20 MB (torch
  2.10.0+cu128 is cached there); margin 40. Under D1 b, 300 MB (the reproduction's fresh clone
  counted again). Under 1 GB either way; no data downloads (the shards are reused; ROMs are the
  user's and stay on the PC).
- **Disk**: about 7 GB under the clone's `runs/` (feature cache about 5 GB with every clip frame,
  memory-mapped frames about 1.5 GB, checkpoints about 50 MB each with at most 2 + 4 kept,
Stage P's profiler traces and memory snapshot up to about 1 GB); the cache is deleted at
  the end.
- **Mac memory**: only `--smoke` and the checks run on the Mac (peak well under 2 GB).
