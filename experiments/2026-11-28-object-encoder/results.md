# Results: 2026-11-28-object-encoder (Stages 0-1, partial and exploratory)

## Verdicts

Every claim is `inconclusive`: the user approved Stages 0 and 1 only, and every criterion needs Stage 2's arms (B-full's 3 seeds, B-norecog, B-nomotion, B-K64, A-ref). `exploratory: true` as the run brief asks for a partial run.

- locatello2020slot#C10: inconclusive (partial run: Stages 0-1 only (the user approved these; Stage 2, which every criterion needs, was not run); pilot obj_recall_large 0.000, gate G1 failed on a 115-step / 472 s pilot (plan: 15 min; the S-probe defect and the short-pilot warm-up schedule, see results.md Deviations))
- seitzer2023bridging#C4: inconclusive (partial run: Stages 0-1 only (the user approved these; Stage 2, which every criterion needs, was not run); pilot obj_recall_large 0.000, gate G1 failed on a 115-step / 472 s pilot (plan: 15 min; the S-probe defect and the short-pilot warm-up schedule, see results.md Deviations))
- seitzer2023bridging#C9: inconclusive (partial run: Stages 0-1 only (the user approved these; Stage 2, which every criterion needs, was not run); pilot obj_recall_large 0.000, gate G1 failed on a 115-step / 472 s pilot (plan: 15 min; the S-probe defect and the short-pilot warm-up schedule, see results.md Deviations))
- delfosse2023continuity#C2: inconclusive (partial run: Stages 0-1 only (the user approved these; Stage 2, which every criterion needs, was not run); pilot obj_recall_large 0.000, gate G1 failed on a 115-step / 472 s pilot (plan: 15 min; the S-probe defect and the short-pilot warm-up schedule, see results.md Deviations))
- cheng2022masked#C12: inconclusive (partial run: Stages 0-1 only (the user approved these; Stage 2, which every criterion needs, was not run); pilot obj_recall_large 0.000, gate G1 failed on a 115-step / 472 s pilot (plan: 15 min; the S-probe defect and the short-pilot warm-up schedule, see results.md Deviations))

**Gate G1** (pilot `obj_recall_large` >= 0.3): failed, `pilot_obj_recall_large` = 0.000 [0.000, 0.000], n = 20625 sprites, on a pilot that didn't run as approved: 115 steps in 472 s, not the plan's 15 min, with the learning-rate schedule cut short (see Deviations). The stop is the rule's action either way, since every verdict is inconclusive.

## Metrics

Pooled over the evaluation clips' last frames (500 per recording, minutes 8.5-10), 95% stratified-bootstrap intervals (strata: recording, 2,000 resamples, seed 20261128). `pilot_` is B-full seed 0 after the Stage 1 pilot, `m0_` the motion-only baseline, `m0raw_` M0 without scroll compensation.

| metric | pilot (B-full s0) | M0 | M0-raw |
|---|---|---|---|
| obj_recall_all | 0.000 [0.000, 0.000] | 0.146 [0.140, 0.152] | 0.117 [0.112, 0.121] |
| obj_recall_tiny | 0.000 [0.000, 0.000] | 0.291 [0.275, 0.307] | 0.252 [0.238, 0.267] |
| obj_recall_small | 0.000 [0.000, 0.000] | 0.126 [0.119, 0.133] | 0.096 [0.091, 0.102] |
| obj_recall_large | 0.000 [0.000, 0.000] | 0.051 [0.048, 0.055] | 0.031 [0.028, 0.034] |
| obj_recall_moving | 0.000 [0.000, 0.000] | 0.250 [0.241, 0.259] | 0.206 [0.198, 0.213] |
| obj_recall_static | 0.000 [0.000, 0.000] | 0.013 [0.011, 0.014] | 0.002 [0.001, 0.003] |
| obj_recall_bullets | 0.001 [0.000, 0.002] | 0.554 [0.528, 0.578] | 0.523 [0.498, 0.547] |
| obj_recall_hud | 0.000 [0.000, 0.000] | 0.007 [0.005, 0.011] | 0.001 [0.000, 0.002] |
| merge_rate | 1.000 [1.000, 1.000] | 0.202 [0.193, 0.210] | 0.198 [0.190, 0.207] |
| split_rate | 0.000 [0.000, 0.000] | 0.048 [0.045, 0.051] | 0.049 [0.046, 0.051] |
| hidden_fp_rate | 1.000 [1.000, 1.000] | 0.490 [0.472, 0.509] | 0.507 [0.490, 0.525] |
| recall_count_slope | -0.000 [-0.000, 0.000] | 0.005 [0.003, 0.007] | 0.007 [0.005, 0.008] |
| track_consistency | - | - | - |

Pilot training and the run-brief numbers:

- `pilot_steps`: 115.000 steps (n = 1)
- `pilot_step_s`: 4.104 s (n = 115)
- `pilot_train_wall_s`: 472.013 s (n = 1)
- `pilot_data_wait_s`: 294.521 s (n = 115)
- `pilot_peak_mem_gb`: 7.162 GB (n = 115)
- `pilot_loss_first`: 5.651 loss (n = 2)
- `pilot_loss_tail_mean`: 4.687 loss (n = 23)
- `pilot_loss_slope_per_1k`: -11.492 loss per 1k steps (n = 23)
- `pilot_ms_per_frame`: 6.606 ms (n = 8000)
- `pilot_active_slots_mean`: 128.000 slots (n = 2000)
- `pilot_mean_visible_per_frame`: 43.696 sprites (n = 2000)

Stage 0:

- `dino_fg_probe_auc_s5`: 0.960 (n = 5632000)
- `dino_fg_probe_auc_s10`: 0.949 (n = 1408000)
- `dino_fg_patch_share_s5`: 0.336 (n = 5632000)
- `dino_fg_patch_share_s10`: 0.413 (n = 1408000)
- `pca_explained_var`: 0.806 (n = 64000)
- `scroll_fp_share`: 0.620 (n = 26273824)
- `m0_mean_visible_per_frame`: 43.696 (n = 2000)

### Breakdown (recall by per-frame visible count x size x motion)

| count bin | size | motion | pilot matched/sprites (frames) | M0 matched/sprites |
|---|---|---|---|---|
| [0,20) | tiny | moving | 0/59 = 0.000 (28) | 9/59 = 0.153 |
| [0,20) | tiny | static | 0/333 = 0.000 (63) | 3/333 = 0.009 |
| [0,20) | small | moving | 0/363 = 0.000 (123) | 29/363 = 0.080 |
| [0,20) | small | static | 0/768 = 0.000 (185) | 4/768 = 0.005 |
| [0,20) | large | moving | 0/1073 = 0.000 (186) | 28/1073 = 0.026 |
| [0,20) | large | static | 0/1433 = 0.000 (262) | 19/1433 = 0.013 |
| [20,40) | tiny | moving | 2/1974 = 0.001 (362) | 1063/1974 = 0.539 |
| [20,40) | tiny | static | 0/625 = 0.000 (122) | 3/625 = 0.005 |
| [20,40) | small | moving | 0/4948 = 0.000 (466) | 1388/4948 = 0.281 |
| [20,40) | small | static | 0/4233 = 0.000 (530) | 69/4233 = 0.016 |
| [20,40) | large | moving | 0/2279 = 0.000 (433) | 225/2279 = 0.099 |
| [20,40) | large | static | 0/3552 = 0.000 (507) | 91/3552 = 0.026 |
| [40,60) | tiny | moving | 2/4873 = 0.000 (497) | 2112/4873 = 0.433 |
| [40,60) | tiny | static | 0/975 = 0.000 (146) | 15/975 = 0.015 |
| [40,60) | small | moving | 1/8098 = 0.000 (501) | 2305/8098 = 0.285 |
| [40,60) | small | static | 0/7252 = 0.000 (530) | 71/7252 = 0.010 |
| [40,60) | large | moving | 0/3237 = 0.000 (511) | 319/3237 = 0.099 |
| [40,60) | large | static | 0/3242 = 0.000 (458) | 116/3242 = 0.036 |
| [60,inf) | tiny | moving | 0/8107 = 0.000 (384) | 2582/8107 = 0.318 |
| [60,inf) | tiny | static | 0/2971 = 0.000 (178) | 2/2971 = 0.001 |
| [60,inf) | small | moving | 1/10963 = 0.000 (413) | 1979/10963 = 0.181 |
| [60,inf) | small | static | 0/10225 = 0.000 (441) | 62/10225 = 0.006 |
| [60,inf) | large | moving | 0/3190 = 0.000 (369) | 231/3190 = 0.072 |
| [60,inf) | large | static | 0/2619 = 0.000 (383) | 28/2619 = 0.011 |

Not defined in this run (no data, n = 0), so left out of `results.json`: `pilot_track_consistency`.

### Memory (per stage)

Caps: RAM cap 17.14 GB (50% of physical RAM; physical 34.3 GB), VRAM cap 9.13 GB (min(85% of VRAM, free at start - 0.3 GB); device 10.7 GB, free at start 9.5 GB). Preflight estimate: host peak 10.65 GB (worst stage stage0_m0), device peak 5.44 GB (worst stage stage1_train). Peak RSS counts this process and its loader workers. The guard books samples taken between stages to its "start" label, shown here as "between stages". Its 9.78 GB is the window right after stage1_train (loader teardown and evaluation set-up, workers still alive), not start-up.

| stage | peak RSS (GB) | peak VRAM allocated (GB) |
|---|---|---|
| between stages (not start-up) | 9.78 | - |
| checks | 1.54 | 0.00 |
| stage0_shifts | 2.23 | 0.00 |
| stage0_m0 | 3.54 | 0.11 |
| stage0_probe | 4.40 | 1.74 |
| feature_cache | 3.61 | 1.74 |
| stage1_train | 9.89 | 7.16 |
| stage1_eval | 4.00 | 1.90 |

## Checks

- check_metrics: Hypothesis: matching invariant to segment ids, recall 1 on identity and 0 on empty, constructed merge/split, centroid rule, bins; ok
- check_motion: Hypothesis: phase correlation recovers integer shifts exactly; block matching gives a pasted sprite's motion and 0 on the background; M0 separates two movers; ok
- check_model: chunked checkpointed decoder = naive (values, gradients, float64); gradcheck of the motion reconstruction; full-model forward/backward; ok
- check_bootstrap: same seed same interval; resampling within strata; fixed-effect slope; ok
- check_memguard: a smoke run with a 0.05 GB RAM cap is refused by the preflight (exit 4) and, with the preflight skipped, stopped by the runtime guard (exit 3), each with its message; a simulated trip in training raises at the next step and writes the checkpoint; the feature cache round-trips and refuses non-finite rows; the PCA refuses non-finite input; ok

## Deviations

- Partial run by the user's approval: Stages 0-1 only; every claim `inconclusive`, `exploratory: true`.
- Machine: TheaterPC's RTX 3080 (CUDA, Windows, Git Bash), not the Mac (plan.md amendment 2026-11-29, the user's direction after the first full run took the Mac down at the start of the pilot). The environment moved with it: Python 3.12 and torch 2.10.0 (cu128 on the PC), numpy 2.4.1, scikit-learn 1.9.1, instead of the Mac's Python 3.9 and torch 2.5.1.
- Memory safeguards added before this run (plan.md amendment 2026-11-29): caps from the machine, a preflight estimate, a runtime RSS guard over the process and its loader workers, a CUDA allocator cap, the feature cache read from disk per batch, and finite checks on every recognizer feature and PCA projection. Per-stage peaks are in `env.memory`.
- Recordings re-captured with the pinned harness (c9b779a) instead of re-exported from the old local rec/: those were made with an older core (9ee23cb) the pinned harness refuses. Inputs, start state and checks streams are byte-identical to the old recordings', so the emulation is the same and the X3 role table applies.
- DINOv2 hub code pinned at 9c7e3245 (2023-10-27, the commit that added the register backbones), not main: main's code needed Python >= 3.10 on the Mac's first environment. `dinov2_vits14_reg` exists there, so no fallback to `dinov2_vits14` was needed.
- The feature cache is stored on the 64x44 patch grid and resampled to 80x56 per batch (bilinear), not stored at 80x56, to fit the planned ~4.5 GB.
- Stage 0 (M0, the probe) and the feature cache ran on the GPU inside the slot, not CPU: block matching and DINOv2 at 896x616 are too slow on CPU for the budget.
- Warm-up min(1000, 0.1 S) instead of 1,000 steps, and S = floor(15 min / step time over the first 10 steps): the pilot is too short for the plan's 1k warm-up. Steps 0-9 ran with the warm-up computed against max_steps (lr 4e-7 to 4e-6). At step 10 S became 115 and the warm-up 11, so lr jumped to the full 4e-4 and then decayed on a cosine to 0 by step 115, not the plan's schedule. The S probe also timed start-up (7.77 s per step, against a steady 4.1 s), so the pilot trained 472 s, not 15 min (see Notes).
- M0 groups the last clip pair (t-1, t) rather than all 4 samples; the static flag uses all 3 pairs of the clip.
- Bootstrap: frame-level percentile intervals implemented here (stats.py) with the plan's strata, resamples and seed; the harness's `stratified_bootstrap_ci` works on per-run scores, not per-frame ratios.
- No AUC interval for the probe (millions of patches; reported with n only), and no figures.

## Figures

None committed. The pilot's loss curve (about 200 rows: step, seconds, total, feat, motion, pix) and the breakdown tables are written to `runs/2026-11-28-object-encoder/pilot_loss_curve.csv` and `breakdown.json` by `./run.sh`.

## Reproduce

```
# TheaterPC, Git Bash, in a clone of this commit:
UV=/d/research/tools/bin/uv.exe PYTHON_BASE="$(cat /d/research/tools/python312.txt)" UV_CACHE_DIR=D:/research/nitrogen/cache/uv \
  GTH_HARNESS=/d/research/gth GTH_ROM_DIR=D:/research/roms ./run.sh
```

Needs CUDA (the full run refuses to start without it) and the user's gunbird and s1945 ROMs (or the four masked shards copied into runs/2026-11-28-object-encoder/shards/). Expected wall clock about 69 min (this run), plus captures, export and the venv on a fresh clone.

Tolerances (plan.md, unchanged):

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

None of these metrics is produced by a partial run (they need Stage 2); the reproduction of this partial run compares the pilot numbers only informally, since CUDA training is not bit-deterministic.

## Notes

- B-full@K192 (Stage 2) with learned first-frame slot init may be undefined: learned initial slots are a fixed set of K=128 vectors, so raising K to 192 at test time has no init for the extra 64 slots (didolkar2025transfer#C16). Stage 2's re-plan has to pick sampled init or another remedy.
- Run-brief note (zadaianchuk2023videosaur#C11, #C19): the loss slope at the cap and Stage 1 peak memory at K=128 with the MLP decoder are the `pilot_loss_slope_per_1k` and `pilot_peak_mem_gb` metrics above.
- The plan's "papers the KB doesn't have" list is stale: all 11 papers are in the KB now; see trajectory-review §1.1 for the claim ids (fan2024adaptive, didolkar2025transfer#C12/#C16, zadaianchuk2023videosaur#C5/#C6/#C11/#C15/#C19, elsayed2022savi#C4, jiang2020scalor#C2/#C3, crawford2019spatially#C1/#C3, choudhury2022guess#C6, yang2021grouping#C4, darcet2024registers#C2/#C13, oquab2024dinov2#C6, kipf2022conditional#C15).
- Diagnosis of the pilot's 0.000 recall (after the run, on the Mac CPU, with throwaway scripts outside this experiment; nothing below comes from `run.sh`). It's a real outcome, not an evaluation bug. The scoring path (`evaluate.score` over `train.native` grids) gives a stride-4 majority-owner oracle 0.756 `obj_recall_all` / 0.967 large on 40 real evaluation clips, and a one-label prediction exactly 0.000 with merge_rate 1.0. An untrained B-full (seed 0, K=128) on real clips gives one slot 99.8% of the cells, recall 0.000, merge_rate 1.0 and hidden_fp 1.0. That is the pilot's signature (merge_rate 1.000, hidden_fp 0.9996, all 128 slots active), so, by inference from the untrained model (the pilot checkpoint wasn't kept, and its alpha maps weren't inspected), the 115 steps didn't move the decoder's alpha off its position-independent initial state. The decoder's position embedding starts at 0.02 noise, so every slot's alpha logit is close to constant across the frame.
- Pilot length, a defect: S came from the step time over the first 10 steps (7.77 s, CUDA start-up and the loaders' first batches), so the steady 4.1 s/step pilot stopped at S = 115 steps after 472 s, about half the plan's 15 min. At 4.1 s/step the full 15 min would have been about 220 steps. That they would still be near initialisation is an extrapolation from the untrained model's signature, not measured: G1 failed on a 115-step / 472 s pilot, and a measured 15-min pilot is X4b's item. Stage 2's S comes from the same probe and needs the fix (time the steps after the start-up) before any rerun.
- Follow-ups for X4b (from the review of these results; not implemented here):
  - Preflight vs actual: the device estimate for stage1_train was 5.44 GB, against 7.16 GB measured. Log measured against estimated per stage, warn when the measurement is higher, and recalibrate the training terms (autograd-saved tensors).
  - Diagnosis in the repo: promote the majority-owner oracle (through `evaluate.score` and `train.native`) to a check in src/checks, save the pilot checkpoint, and log the top-slot share and distinct argmax slots during training.
  - RAM cap basis: 50% of physical RAM regardless of what is free, unlike the VRAM cap. Use min(50% of total, available at start minus a margin), and on macOS also sample the physical footprint, since RSS leaves out compressed pages. This matters if non-smoke runs return to the Mac.
  - Guard robustness: stop after repeated sampling failures, rather than logging and running unguarded. Refuse clearly when free VRAM is under the 0.3 GB margin; today the fraction goes negative and set_per_process_memory_fraction raises a bare ValueError.
  - Provenance: src/data/roles_gunbird.json is a byte copy of experiments/2026-11-27-sprite-grouping/src/labels/roles_gunbird.json; say so in its loader's docstring.
  - Line endings: on Windows, main.py writes results.json and results.md with CRLF. Open them with newline="\n". This commit normalises them to LF, the repo's convention; the content is unchanged apart from the review edits.
  - Install logs: drop `--quiet` on `uv pip install` so a run's downloads can be checked from its log. For this run, a read-only listing of the PC's uv cache shows the torch 2.10.0+cu128 archive cached on 2026-11-25. On 2026-11-29 only the zstandard 0.25.0 archive (plus index metadata) was added, which fits the report's figure of about 89 MB of PC downloads (DINOv2 weights and the small wheels).
