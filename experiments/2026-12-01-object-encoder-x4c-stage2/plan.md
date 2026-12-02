---
id: 2026-12-01-object-encoder-x4c-stage2
title: X4c stage 2 - remedy round (a) on X4c's R3, sampled slot init and annealed query noise, on lib/gthrun
claims: [didolkar2025transfer#C16, jia2023improving#C12]
assumptions: [didolkar2025transfer#A1, didolkar2025transfer#A2, didolkar2025transfer#A5, didolkar2025transfer#A7, jia2023improving#A1, jia2023improving#A2, jia2023improving#A3]
status: approved
gpu: yes
budget_wall_min: 490
budget_downloads_mb: 0
ci_smoke: true
uses_lib: [gthrun]
approved: Zoey 2026-12-01
---

# X4c stage 2 - remedy round (a) on X4c's R3, sampled slot init and annealed query noise, on lib/gthrun

## Hypothesis

This plan is stage 2 of X4c ([2026-11-30-object-encoder-x4c](../2026-11-30-object-encoder-x4c/plan.md),
approved by the user on 2026-11-30), restated in its own directory. Its arms, claims, criteria,
tolerances, gates and budget are copied from X4c's plan unchanged. Only two things are new: the
run machinery (`lib/gthrun`, which X4c's plan required for stage 2 and which X4c's own `src/`
can't import without invalidating stage 1's recorded results), and where the R3 baseline comes
from (below, "R3 baseline").

**Approval.** `approved:` records two decisions:
- the user's approval of X4c's plan on 2026-11-30, which included stage 2 as round (a);
- the user's decision X4C-S2 b on 2026-12-01, which runs round (a) and overrides Gate S1.

The supervisor ruled on 2026-12-02 (decisions S2-DIR and S2-BASE) that these cover this
restatement, since it changes only the run machinery and the baseline source. `kb.py` takes one
user and one date in `approved:`, so the field gives the later decision's date.

**Gate S1 override (user-approved, X4C-S2 b, 2026-12-01).** X4c's stage 1 ended Gate S1 with
R3's confirmation `obj_recall_large` 0.0484 [0.0419, 0.0555], under the 0.1 gate, so under X4c's
plan stage 2 would not run. The user decided to run it anyway. X4c's remedy trigger picked (a)
(`merge_rate` 0.802 >= 0.5). Gate S2 then decides as pre-committed.

Expected (X4c's text): the remedy the table points at raises `obj_recall_large`. A sampled
(shared-Gaussian) slot init beats X4b's learned per-slot table ([[didolkar2025transfer#C16]];
also [[locatello2020slot#C13]], not tested here, which says per-slot init slightly hurts
discovery). Annealed zero-mean noise on the learned queries helps ([[jia2023improving#C12]]).
Given stage 1's 0.048 baseline and its 0.80 merge rate, the prior is that neither arm reaches
Gate S2's 0.3.

## Success criteria

The metric definitions are X4c's (its plan, Method, "Metrics"). Every metric is computed on the
**500 confirmation frames** (minutes 8.5-10, 125 per recording). Intervals are paired
stratified-bootstrap 95% intervals: strata are the recordings, 2,000 resamples,
`numpy.random.default_rng(20261130)`. Bounds are recorded as `<metric>_ci_low` /
`<metric>_ci_high`. "R3" is X4c stage 1's retrain (below, "R3 baseline").

- didolkar2025transfer#C16: supports if sampled_init_gain_large >= 0.05 and sampled_init_gain_large_ci_low > 0; contradicts if sampled_init_gain_large <= 0; otherwise inconclusive.
- jia2023improving#C12: supports if noise_gain_large >= 0.05 and noise_gain_large_ci_low > 0; contradicts if noise_gain_large <= 0; otherwise inconclusive.
- tolerance obj_recall_large: 0.03
- tolerance sampled_init_gain_large: 0.05
- tolerance sampled_init_gain_large_ci_low: 0.05
- tolerance noise_gain_large: 0.05
- tolerance noise_gain_large_ci_low: 0.05

The tolerances are X4c's, unchanged: stage-2 gains take X4a's 0.05 for gains between two
trained arms. `obj_recall_large` (of the picked arm) keeps its tolerance because Gate S2 uses it.

**Gate S2 (decision rule, X4c's, unchanged):** the picked arm is the one with the higher
`obj_recall_large` on the 200 validation frames, then confirmed on the 500. If its confirmation
`obj_recall_large` is < 0.3 (X4a's G1), the track stops and pauses until X20. If it is >= 0.3
(with `merge_rate` < 0.8 reported, as in X4b), the arm is a slot model that X20's arm (vi) may
use. There is no second remedy round either way.

## Method

### Context

X4c's plan holds the context (X4a, X4b, TU1 a), the data, the splits and the evaluation-only
rule. They are unchanged here. **The agent never reads game RAM:** the Psikyo owner plane is
used only to score (ground-truth sprite masks), never as an input or a training target.

X4c stage 1 (results at merged `d8c06c5`) ran as follows:
- R3 retrained with X4b's recipe: converged-fail at step 18,500, separated from step 3,000.
- Confirmation `obj_recall_large` 0.0484, `merge_rate` 0.802.
- The 7a reproduction matched every metric exactly.

### R3 baseline (a deviation from X4c's plan, supervisor decision S2-BASE)

X4c's plan made the stage-1 retrain the R3 of every stage-2 gain. Here R3 is that same model,
**loaded** rather than retrained: stage 1's final checkpoint on TheaterPC,
`D:\research\object-encoder-x4c\run-3857a94\runs\2026-11-30-object-encoder-x4c\ladder\ckpt_R3.pt`
(5,421,324 B, sha256 `ac54affd55ea97819831ae1bbfdbda0b921b80b92388819f4f85c946bfc0b915`, read
2026-12-02).

The run checks the sha256 and stops on a mismatch or a missing file. It then rescores R3 with this
experiment's scorer on the same 500 frames, so each gain is a paired difference within one code
base and one feature cache.

Why it is loaded:
- Retraining R3 would add 60-90 min to both the run and the reproduction, which breaks the
  490 min cap.
- Stage 1's training reproduced exactly at the metric level.

The reproduction's `ckpt_R3.pt` (`repro-827a898`) has a different file sha256 (`e34b3f82…`).
The device checks compare the two state dicts tensor by tensor, and the result is reported as
informational. The rescored R3 numbers are checked against stage 1's recorded `obj_recall_large`
(0.0484): a difference above 0.005 stops the run, since it would mean the scorer or the features
differ from stage 1's.

### Arms (X4c's round (a), unchanged)

Each arm is R3's recipe on T4's run library with the one change below. Every arm uses:
- seed 0;
- X4c's Stage L rules (`separated`, the plateau rule with one lr halving, `converged-fail` at the
  second plateau);
- a **90 min cap per arm**.

Each arm is scored like R3 on the 500 confirmation frames, and each gain is a paired difference
on those frames. The feature cache is stage 1's kept cache if it still matches its manifest
(the done-marker's sha256 `18e1259d…`, recorded in X4c's `results.json`); otherwise it is rebuilt
with X4c's recipe.

- **a1 sampled init**: slots are drawn per sample from a learned shared Gaussian (mean and
  log-sigma learned, as in Slot Attention, DINOSAUR and FT-DINOSAUR) instead of the per-slot
  table. `sampled_init_gain_large` = `obj_recall_large`(a1) - `obj_recall_large`(R3), for
  [[didolkar2025transfer#C16]].
- **a2 annealed query noise**: the per-slot learned table is kept, and zero-mean Gaussian noise
  is added to the initial queries in training. Its standard deviation is scaled by a cosine from
  1 to 0 over the first 10,000 steps (jia2023improving's 30,000, scaled to X4b's runs of about
  20,000 steps), times the table's per-dimension std at init. `noise_gain_large` =
  `obj_recall_large`(a2) - `obj_recall_large`(R3), for [[jia2023improving#C12]].
- The arm picked for Gate S2 is the one with the higher validation `obj_recall_large`.

Rounds (b) and (c) are not run, so zadaianchuk2023videosaur#C12 keeps X4c's `inconclusive`.

**Code.** This experiment's `src/` holds the experiment-specific modules carried over from X4c's
`src/` (model, training step, ladder controller, metrics, scoring, motion, feature cache). It
changes only what the arms need and takes the generic machinery from `lib/gthrun`:
- shard reading;
- memory caps with the measured worker charge;
- `make_loader` and `replay_loader`;
- `resume` with deterministic kernels, so an interrupted arm resumes bit-exactly from its last
  checkpoint (X4c stage 1 had to restart from step 0);
- the stratified bootstrap;
- the results writer.

This is a stated difference from R3's run, not a deviation: X4c's plan specifies "R3's recipe on
T4's run library". R3 trained under X4c's own code with `cudnn.benchmark` on, and the arms train
with gthrun's deterministic kernels. The R3 recipe's other settings carry over:
- bf16, recompute on, dec_chunk 32, 3 workers, no pin;
- batch 16, clips of 4 at frameskip 2;
- AdamW, peak lr 4e-4, 1,000-step warm-up, then constant;
- K=32.

### Assumptions of the tested claims (X4c's text)

- [[didolkar2025transfer#A1]] is partly met: evaluation is single-frame, but training is on clips
  with a predictor.
- [[didolkar2025transfer#A2]] is met: K is fixed.
- [[didolkar2025transfer#A5]] is met in kind: DINOv2 ViT-S/14, but frozen, not fine-tuned.
  C16's comparison is inside FT-DINOSAUR.
- [[didolkar2025transfer#A7]] is broken: one domain, no zero-shot transfer. The comparison is on
  held-out minutes of the training recordings.
- [[jia2023improving#A1]] is broken: K=32, clips, 320x224.
- [[jia2023improving#A2]] is broken: frozen DINOv2 input, not a 4-layer CNN.
- [[jia2023improving#A3]] is partly met: the training is unsupervised reconstruction, but runs
  about 20,000 steps at batch 16, not 250k at 128, hence the scaled anneal.

### Correctness checks (`src/checks/`, run by `./run.sh` and `--smoke`)

- X4c's checks for the carried-over code: metrics, motion, model, ladder controller on the
  known-answer traces, the paired bootstrap, the evaluation-only rule (no owner-plane arrays in
  training or inference batches), and the checkpoint loader (a sha256 mismatch or missing file
  stops the run).
- X4c's stage-2 checks:
  - the sampled init's statistics (as X4b's);
  - the noise schedule (1 at step 0, 0 from step 10,000, a cosine in between).
- The resume of an interrupted arm: it continues at the right step, and on the smoke's CPU it
  gives the same losses as an uninterrupted run.
- The 90 min cap ends the arm, and the final model is still scored.
- Gate S2 and the validation pick on constructed tables, including ties.
- **On the PC's GPU before the full run:**
  - checkpoint save, load and resume with `map_location`, including a bit-exact replay of a few
    steps after a resume;
  - bf16 autocast against fp32 on a batch;
  - data loading into the device with 3 workers;
  - loading the pinned `ckpt_R3.pt` on CUDA and scoring 4 frames;
  - the state-dict comparison with the reproduction's checkpoint (informational).

### Smoke mode

`./run.sh --smoke` runs on the CPU in under a minute (docs/experiments.md) and writes only under
`runs/2026-12-01-object-encoder-x4c-stage2/smoke/`. It runs:
- X4c's synthetic frames and owner planes;
- a random tiny conv net standing in for DINOv2 (no download);
- a randomly initialised R3 standing in for the pinned checkpoint, written and pinned by the
  smoke itself;
- both arms for 20 steps each under the ladder controller with scaled-down numbers;
- a simulated interruption and resume;
- scoring, the gains, Gate S2 and the checks.

CI runs it (`ci_smoke: true`).

### How it runs on TheaterPC

The launcher is merged (docs/pc-launcher.md). Everything goes through
`python3 tools/pc/launch.py submit` as resumable jobs: the arms resume from their last
checkpoint with gthrun's exact replay. The run is clone `D:\research\object-encoder-x4c-stage2\run-<sha7>`
from a bundle. The R3 checkpoint and the stage-1 cache are passed in as paths outside the clone.

### Domain repo

None.

## Budget

`gpu: yes`, TheaterPC (RTX 3080 10 GB, CUDA), under the GPU slot. Downloads: **0 MB** (the shards,
the DINOv2 weights and the cache are on the PC, and the wheels are in the uv caches). A download
that turns out to be needed stops the run.

**Wall clock, 490 min in total** (X4c's stage-2 budget, unchanged):

- **Run share, 270 min** (worst case, round (a) with two arms):
  - adapting the arms to T4 and their smoke on the Mac: 30;
  - PC checks: 10;
  - two arms at 90 min each: 180;
  - scoring (R3 rescored, both arms) and the validation pick: 30;
  - margin: 20.
- **Reproduction share, 220 min**:
  - checks: 10;
  - the cache rebuild: 32 (fresh clone; it may reuse stage 1's kept cache if the supervisor
    points it there, which saves the 32);
  - the arms: 180;
  - scoring, inside the slack of the arms' caps.
- GPU slot holds: the run about 4 h, the reproduction about 3.5 h.
- **Memory:** `--ram-cap-gb 24` on the PC, as X4b needed. The Mac runs only the smoke and the
  checks, under its 6 GB cap.
