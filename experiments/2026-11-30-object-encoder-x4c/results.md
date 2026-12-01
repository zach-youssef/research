# Results: 2026-11-30-object-encoder-x4c, stage 1

Experiment `2026-11-30-object-encoder-x4c`, run on 2026-11-30 at research `3857a94` (code id `inputs.src` `330c84b`). Plan:
[plan.md](plan.md). Machine-readable results: [results.json](results.json).

## Verdicts

| claim | verdict | evidence |
|---|---|---|
| locatello2020slot#C10 | inconclusive | recall_count_slope -0.0002 [-0.0012, 0.0005] per +10 sprites, obj_recall_all 0.0156 (n 21651 sprites, 500 frames) |
| seitzer2023bridging#C1 | contradicts | slot_kmeans_gain_large -0.0720 [-0.0841, -0.0598] (R3 0.0484 vs K-Means 0.1204, n 5142 large sprites) |
| didolkar2025transfer#C16 | inconclusive | stage 2 not run: Gate S1 failed (R3 obj_recall_large 0.0484) |
| jia2023improving#C12 | inconclusive | stage 2 not run: Gate S1 failed (R3 obj_recall_large 0.0484) |
| zadaianchuk2023videosaur#C12 | inconclusive | stage 2 not run: Gate S1 failed (R3 obj_recall_large 0.0484) |

Gate S1: **stop** (R3 confirmation obj_recall_large 0.0484 [0.0419, 0.0555]; the gate is 0.1). Remedy trigger: round (a), merge_rate 0.802 >= 0.5.

## Metrics

On the 500 confirmation frames, with 95% paired stratified-bootstrap intervals (2,000 resamples, seed 20261130).

| metric | R3 (retrain) | K-Means | X4b ckpt_R3 | X4b ckpt_R2 (K=128) |
|---|---|---|---|---|
| obj_recall_large | 0.0484 [0.0419, 0.0555] | 0.1204 [0.1095, 0.1315] | 0.0441 [0.0383, 0.0505] | 0.0634 [0.0561, 0.0703] |
| obj_recall_small | 0.0057 [0.0044, 0.0071] | 0.0022 [0.0013, 0.0030] | 0.0055 [0.0042, 0.0068] | 0.0175 [0.0152, 0.0201] |
| obj_recall_tiny | 0.0046 [0.0028, 0.0066] | 0.0022 [0.0010, 0.0036] | 0.0026 [0.0013, 0.0040] | 0.0162 [0.0127, 0.0202] |
| obj_recall_all | 0.0156 [0.0138, 0.0176] | 0.0303 [0.0276, 0.0330] | 0.0140 [0.0123, 0.0157] | 0.0281 [0.0257, 0.0308] |
| obj_recall_moving | 0.0099 [0.0079, 0.0119] | 0.0226 [0.0198, 0.0256] | 0.0086 [0.0070, 0.0104] | 0.0192 [0.0166, 0.0220] |
| obj_recall_static | 0.0230 [0.0197, 0.0266] | 0.0402 [0.0353, 0.0459] | 0.0210 [0.0178, 0.0245] | 0.0397 [0.0349, 0.0450] |
| merge_rate | 0.8018 [0.7894, 0.8139] | 0.8753 [0.8662, 0.8838] | 0.7897 [0.7769, 0.8027] | 0.4947 [0.4755, 0.5152] |
| split_rate | 0.0602 [0.0552, 0.0654] | 0.0584 [0.0540, 0.0630] | 0.0673 [0.0620, 0.0726] | 0.1349 [0.1276, 0.1419] |
| split_rate_large | 0.1785 [0.1656, 0.1917] | 0.1727 [0.1594, 0.1862] | 0.1919 [0.1786, 0.2059] | 0.3263 [0.3122, 0.3401] |
| hidden_fp_rate | 0.7862 [0.7712, 0.8004] | 0.7258 [0.7108, 0.7404] | 0.7620 [0.7475, 0.7759] | 0.7934 [0.7804, 0.8063] |
| recall_count_slope | -0.0002 [-0.0012, 0.0005] | -0.0102 [-0.0128, -0.0078] | -0.0007 [-0.0014, -0.0001] | -0.0004 [-0.0019, 0.0007] |
| active_slots_median | 32.0000 | 32.0000 | 32.0000 | 123.0000 |

- slot_kmeans_gain_large: -0.0720 [-0.0841, -0.0598] (n 5142 large sprites)
- slot_kmeans_gain_all: -0.0146 [-0.0177, -0.0117]
- R3 retrain minus X4b's ckpt_R3, obj_recall_large: 0.0043 [-0.0020, 0.0109] (informational only: X4b's ckpt_R3 saw this run's refit PCA, which doesn't match X4b's basis (min |cos| 0.9999, 1 sign flips), so this is not the recipe's run-to-run spread)
- R3 rung: converged-fail at step 18500 after 3250 s, separated at step 3000; 1 restart(s); motion weight 0.04787
- X4b ckpt_R3: ok
- X4b ckpt_R2: ok
- PCA refit vs X4b's: min |cos| 0.9999, median 1.0000, 1 sign flips

### Breakdown (recall by count bin x size x motion; matched / ground truth)

R3 (retrain):

| count bin | size | motion | matched / sprites | recall |
|---|---|---|---|---|
| [0,20) | tiny | moving | 0 / 12 | 0.000 |
| [0,20) | tiny | static | 0 / 88 | 0.000 |
| [0,20) | small | moving | 0 / 83 | 0.000 |
| [0,20) | small | static | 0 / 176 | 0.000 |
| [0,20) | large | moving | 6 / 265 | 0.023 |
| [0,20) | large | static | 10 / 345 | 0.029 |
| [20,40) | tiny | moving | 1 / 505 | 0.002 |
| [20,40) | tiny | static | 1 / 148 | 0.007 |
| [20,40) | small | moving | 3 / 1243 | 0.002 |
| [20,40) | small | static | 8 / 1080 | 0.007 |
| [20,40) | large | moving | 13 / 593 | 0.022 |
| [20,40) | large | static | 47 / 870 | 0.054 |
| [40,60) | tiny | moving | 6 / 1205 | 0.005 |
| [40,60) | tiny | static | 2 / 272 | 0.007 |
| [40,60) | small | moving | 6 / 2046 | 0.003 |
| [40,60) | small | static | 19 / 1751 | 0.011 |
| [40,60) | large | moving | 31 / 848 | 0.037 |
| [40,60) | large | static | 67 / 801 | 0.084 |
| [60,inf) | tiny | moving | 8 / 1992 | 0.004 |
| [60,inf) | tiny | static | 5 / 769 | 0.007 |
| [60,inf) | small | moving | 8 / 2640 | 0.003 |
| [60,inf) | small | static | 22 / 2499 | 0.009 |
| [60,inf) | large | moving | 39 / 796 | 0.049 |
| [60,inf) | large | static | 36 / 624 | 0.058 |

By count bin: merge, split and hidden-FP rates (pooled, 95% bootstrap CI) and the active slots per frame (labels with any argmax pixel):

| count bin | frames | merge_rate | split_rate | hidden_fp_rate | active slots median |
|---|---|---|---|---|---|
| [0,20) | 100 | 0.5077 [0.4569, 0.5612] | 0.2208 [0.1864, 0.2549] | 0.7874 [0.7415, 0.8285] | 31.0 |
| [20,40) | 146 | 0.6817 [0.6605, 0.7035] | 0.0926 [0.0798, 0.1053] | 0.7738 [0.7466, 0.8012] | 32.0 |
| [40,60) | 143 | 0.7995 [0.7838, 0.8151] | 0.0519 [0.0443, 0.0592] | 0.7788 [0.7574, 0.7983] | 32.0 |
| [60,inf) | 111 | 0.8912 [0.8807, 0.9014] | 0.0343 [0.0300, 0.0389] | 0.8111 [0.7894, 0.8314] | 32.0 |

K-Means:

| count bin | size | motion | matched / sprites | recall |
|---|---|---|---|---|
| [0,20) | tiny | moving | 0 / 12 | 0.000 |
| [0,20) | tiny | static | 0 / 88 | 0.000 |
| [0,20) | small | moving | 0 / 83 | 0.000 |
| [0,20) | small | static | 1 / 176 | 0.006 |
| [0,20) | large | moving | 21 / 265 | 0.079 |
| [0,20) | large | static | 64 / 345 | 0.186 |
| [20,40) | tiny | moving | 1 / 505 | 0.002 |
| [20,40) | tiny | static | 4 / 148 | 0.027 |
| [20,40) | small | moving | 5 / 1243 | 0.004 |
| [20,40) | small | static | 3 / 1080 | 0.003 |
| [20,40) | large | moving | 67 / 593 | 0.113 |
| [20,40) | large | static | 127 / 870 | 0.146 |
| [40,60) | tiny | moving | 0 / 1205 | 0.000 |
| [40,60) | tiny | static | 0 / 272 | 0.000 |
| [40,60) | small | moving | 3 / 2046 | 0.001 |
| [40,60) | small | static | 6 / 1751 | 0.003 |
| [40,60) | large | moving | 85 / 848 | 0.100 |
| [40,60) | large | static | 107 / 801 | 0.134 |
| [60,inf) | tiny | moving | 4 / 1992 | 0.002 |
| [60,inf) | tiny | static | 2 / 769 | 0.003 |
| [60,inf) | small | moving | 3 / 2640 | 0.001 |
| [60,inf) | small | static | 4 / 2499 | 0.002 |
| [60,inf) | large | moving | 87 / 796 | 0.109 |
| [60,inf) | large | static | 61 / 624 | 0.098 |

By count bin: merge, split and hidden-FP rates (pooled, 95% bootstrap CI) and the active slots per frame (labels with any argmax pixel):

| count bin | frames | merge_rate | split_rate | hidden_fp_rate | active slots median |
|---|---|---|---|---|---|
| [0,20) | 100 | 0.5511 [0.5038, 0.6021] | 0.1971 [0.1675, 0.2253] | 0.7466 [0.6994, 0.7900] | 32.0 |
| [20,40) | 146 | 0.8250 [0.8042, 0.8455] | 0.0752 [0.0636, 0.0876] | 0.7192 [0.6935, 0.7457] | 32.0 |
| [40,60) | 143 | 0.8833 [0.8716, 0.8946] | 0.0527 [0.0453, 0.0602] | 0.7177 [0.6982, 0.7360] | 32.0 |
| [60,inf) | 111 | 0.9270 [0.9201, 0.9340] | 0.0401 [0.0359, 0.0445] | 0.7261 [0.7035, 0.7469] | 32.0 |

X4b ckpt_R3:

| count bin | size | motion | matched / sprites | recall |
|---|---|---|---|---|
| [0,20) | tiny | moving | 0 / 12 | 0.000 |
| [0,20) | tiny | static | 0 / 88 | 0.000 |
| [0,20) | small | moving | 0 / 83 | 0.000 |
| [0,20) | small | static | 0 / 176 | 0.000 |
| [0,20) | large | moving | 3 / 265 | 0.011 |
| [0,20) | large | static | 12 / 345 | 0.035 |
| [20,40) | tiny | moving | 2 / 505 | 0.004 |
| [20,40) | tiny | static | 2 / 148 | 0.014 |
| [20,40) | small | moving | 5 / 1243 | 0.004 |
| [20,40) | small | static | 15 / 1080 | 0.014 |
| [20,40) | large | moving | 15 / 593 | 0.025 |
| [20,40) | large | static | 50 / 870 | 0.057 |
| [40,60) | tiny | moving | 3 / 1205 | 0.002 |
| [40,60) | tiny | static | 0 / 272 | 0.000 |
| [40,60) | small | moving | 2 / 2046 | 0.001 |
| [40,60) | small | static | 19 / 1751 | 0.011 |
| [40,60) | large | moving | 28 / 848 | 0.033 |
| [40,60) | large | static | 54 / 801 | 0.067 |
| [60,inf) | tiny | moving | 5 / 1992 | 0.003 |
| [60,inf) | tiny | static | 1 / 769 | 0.001 |
| [60,inf) | small | moving | 4 / 2640 | 0.002 |
| [60,inf) | small | static | 18 / 2499 | 0.007 |
| [60,inf) | large | moving | 38 / 796 | 0.048 |
| [60,inf) | large | static | 27 / 624 | 0.043 |

By count bin: merge, split and hidden-FP rates (pooled, 95% bootstrap CI) and the active slots per frame (labels with any argmax pixel):

| count bin | frames | merge_rate | split_rate | hidden_fp_rate | active slots median |
|---|---|---|---|---|---|
| [0,20) | 100 | 0.5459 [0.4948, 0.5982] | 0.2105 [0.1739, 0.2453] | 0.7928 [0.7503, 0.8328] | 31.0 |
| [20,40) | 146 | 0.6592 [0.6371, 0.6806] | 0.0957 [0.0831, 0.1076] | 0.7581 [0.7342, 0.7818] | 32.0 |
| [40,60) | 143 | 0.7835 [0.7673, 0.8001] | 0.0615 [0.0536, 0.0695] | 0.7423 [0.7200, 0.7633] | 32.0 |
| [60,inf) | 111 | 0.8819 [0.8715, 0.8921] | 0.0431 [0.0374, 0.0491] | 0.7649 [0.7423, 0.7865] | 32.0 |

X4b ckpt_R2 (K=128):

| count bin | size | motion | matched / sprites | recall |
|---|---|---|---|---|
| [0,20) | tiny | moving | 1 / 12 | 0.083 |
| [0,20) | tiny | static | 1 / 88 | 0.011 |
| [0,20) | small | moving | 0 / 83 | 0.000 |
| [0,20) | small | static | 1 / 176 | 0.006 |
| [0,20) | large | moving | 1 / 265 | 0.004 |
| [0,20) | large | static | 12 / 345 | 0.035 |
| [20,40) | tiny | moving | 2 / 505 | 0.004 |
| [20,40) | tiny | static | 6 / 148 | 0.041 |
| [20,40) | small | moving | 15 / 1243 | 0.012 |
| [20,40) | small | static | 41 / 1080 | 0.038 |
| [20,40) | large | moving | 28 / 593 | 0.047 |
| [20,40) | large | static | 41 / 870 | 0.047 |
| [40,60) | tiny | moving | 23 / 1205 | 0.019 |
| [40,60) | tiny | static | 5 / 272 | 0.018 |
| [40,60) | small | moving | 20 / 2046 | 0.010 |
| [40,60) | small | static | 58 / 1751 | 0.033 |
| [40,60) | large | moving | 49 / 848 | 0.058 |
| [40,60) | large | static | 74 / 801 | 0.092 |
| [60,inf) | tiny | moving | 35 / 1992 | 0.018 |
| [60,inf) | tiny | static | 8 / 769 | 0.010 |
| [60,inf) | small | moving | 19 / 2640 | 0.007 |
| [60,inf) | small | static | 48 / 2499 | 0.019 |
| [60,inf) | large | moving | 42 / 796 | 0.053 |
| [60,inf) | large | static | 79 / 624 | 0.127 |

By count bin: merge, split and hidden-FP rates (pooled, 95% bootstrap CI) and the active slots per frame (labels with any argmax pixel):

| count bin | frames | merge_rate | split_rate | hidden_fp_rate | active slots median |
|---|---|---|---|---|---|
| [0,20) | 100 | 0.2693 [0.2187, 0.3192] | 0.2766 [0.2487, 0.3078] | 0.7976 [0.7579, 0.8350] | 120.0 |
| [20,40) | 146 | 0.3645 [0.3399, 0.3890] | 0.1640 [0.1500, 0.1787] | 0.7914 [0.7674, 0.8156] | 123.0 |
| [40,60) | 143 | 0.4680 [0.4408, 0.4966] | 0.1288 [0.1199, 0.1383] | 0.7881 [0.7707, 0.8040] | 123.0 |
| [60,inf) | 111 | 0.5999 [0.5713, 0.6268] | 0.1107 [0.1017, 0.1204] | 0.7992 [0.7805, 0.8176] | 125.0 |

## Checks

- check_metrics: Hypothesis: matching invariant to segment ids, recall 1 on identity and 0 on empty, constructed merge/split, centroid rule, bins; ok
- check_motion: Hypothesis: phase correlation recovers integer shifts exactly; block matching gives a pasted sprite's motion and 0 on the background; M0 separates two movers; ok
- check_model: chunked checkpointed decoder = naive (float64, both position codes); recompute on/off and dec-chunk 4/16/K equal in float64; every Stage P flag combination runs forward and backward; CPU bf16 loss within 5e-2 of fp32; the sampled init's statistics; the micro-batched (1, 2, 4 parts), two-pass, recomputed motion balance equals the single full-batch retain_graph pass (float64, each init and input kind, RNG left as one pass leaves it); gradcheck of the motion reconstruction; ok
- check_bootstrap: same seed same interval; resampling within strata; fixed-effect slope; ok
- check_ladder: the controller on the known-answer traces (never stuck; separated at 1,500 and 6,500), a flat collapsed trace (stuck at 2,500), a separated flat trace (halve, then converged-fail); shares, the continuation pick, a mid-rung resume (the checkpoint loaded onto the CPU), the device freed before every rung and continuation and after every evaluation, the RNG state restored from accelerator tensors; the schedule (no warm-up jump, never below half the peak); the collapse metrics on constructed alphas; ok (resume on cpu, cuda; rng cross-device: cuda)
- check_shard_io: the single-call zstd chunk decode returns the original bytes with or without a content size in the header, and refuses a missing or wrong expected size; a read whose CRC check fails once is retried on a reopened zip and logged, a member corrupt on disk raises after one logged retry; ok
- check_stagep: the numeric check, the fit rule, the pick and the 8-worker gate on constructed tables; error, timeout (our watchdog, torch's timeout unused), oom (incl. cuBLAS ALLOC_FAILED) and memory-guard-trip rows (real spawned workers, the guard killing them and the wait ending within the production grace time, on Windows too) each end only their setting, with their peak private memory; Stage P's extras fail the same way; a loader row is pre-skipped only above the guard's hard ceiling; on a fixture, a failing setting is recorded and the stage goes on, a P1 failure stops the stage, and rows.jsonl makes a rerun re-measure only failed rows and an interrupted run resume; every rung row runs the rung's real start (the motion balance) and one of each evaluation, and a rung that runs out of VRAM there, or whose peak allocated VRAM isn't 1 GiB under the run's cap, fails the stage after stage_p.json is written; ok
- check_oracle: the one-label prediction scores recall 0.000 and merge_rate 1.0, the majority oracle 1.0 on cell-aligned sprites, on a fixture; ok (synthetic oracle obj_recall_all 0.851)
- check_x4c: K-Means recall 1 on a constructed map; the paired bootstrap deterministic and recovering a constructed difference; the remedy trigger, Gate S1/S2 and the verdict rules on every branch and tie; overlay export (file count, size, colour table); the checkpoint loader (sha, missing, mismatched, keys); batches carry no owner plane; the restart path (step 0, cache kept, attempts stop past 2); the cap ends the rung and the model is still scored; ok (constructed gain 0.2 -> 0.199 [0.124, 0.279]; 8 overlays; restart attempts 1; cap: timeout (cap) at step 4)
- check_memguard: a smoke run with a 0.05 GB RAM cap is refused by the preflight (exit 4) and, with the preflight skipped, stopped by the runtime guard (exit 3); a simulated trip in the ladder raises at the next step and writes the checkpoint; 3 sampling failures stop the run; the private-memory measure ignores a touched 256 MB file map and counts a 256 MB array; recover clears a trip only once back under the cap; a trip with no clean stop hard-exits (exit 3); the feature cache round-trips and refuses non-finite rows; the PCA refuses non-finite input; ok
- device checks on cuda (run in prep): loader with 3 workers, 3 batches equal to the cache rows on the device; bf16 loss rel diff 7.4e-05 vs fp32 (< 5e-2); checkpoint save/load (map_location cpu) params, optimizer and RNG equal, resumed step loss rel diff 0; X4b ckpt_R3 on the device: ok, obj_recall_all 0.016 on 4 frames
- oracle on the confirmation frames (stride-4 majority): obj_recall_large 0.9734 (floor 0.9)
- B3: 0 dead PCA channels over 1000 rows; displacement cache equal to on-the-fly block matching on 8 batches

## Deviations from the plan

- The oracle sanity check runs on the 500 confirmation frames (X4b ran it on the 2,000 evaluation frames); the confirmation frames are the ones scored.
- X4b's Stage B and Stage P are not rerun: R3 uses X4b's Stage P pick for R3 (bf16, recompute on, dec_chunk 32, 3 workers, no pin, no compile), as the plan says.
- The smoke takes about 7.2 min on the Mac, not the plan's 'under 3 minutes': it runs X4b's checks unchanged (check_stagep alone takes about 205 s), and it runs the three phases twice, in one process (--phase all) and as separate processes with a real process exit between two training attempts (src/smoke_phases.py, as on the PC).
- X4b's two checkpoints are scored on features from this run's refit PCA-64, not X4b's own basis (only the refit is cached). results.md reports how the two bases match (pca_match); R3 minus X4b's ckpt_R3 is read as the recipe's run-to-run spread only when they agree (min |cos| >= 0.99, no sign flips), and as informational otherwise.
- --device-checks (run.sh) is an addition: the device checks alone on synthetic frames on the PC's GPU before code review, so they didn't need the 45 min cache rebuild; the prep phase runs the same checks again on the real data.
- On CI (CI=true) run.sh gives the smoke --ram-cap-gb 4 unless a cap is passed: the macos-15 runner leaves about 3.3 GB available, so the default cap (available - 2 GB) is 1.34 GB, under the preflight's fixed 1.5 GB for the interpreter and libraries alone. The full run's caps are unchanged.
- The smoke's memory preflight counts its tiny conv recognizer (weights, input, conv output), not DINOv2's attention matrices and input, which it never allocates (0.76 GB of the smoke's 2.58 GB estimate); the full run's terms are unchanged.
- The smoke's interrupted training attempt runs with no time cap (the restart keeps the smoke's 14 s cap): on a slow runner the cap stopped the rung at step 5, before the interruption at step 6, so whether the restart path ran depended on machine speed. X4C_SMOKE_STEP_SLEEP_S (smoke only) slows each step, to check that.

## Figures

None committed. 48 overlay PNGs of 24 confirmation frames (R3 and K-Means) are under `runs/2026-11-30-object-encoder-x4c/overlays` (game imagery, never committed).

## Reproduce

```
# TheaterPC, Git Bash, in a fresh clone of this commit (three detached phases, each restartable):
export UV=/d/research/tools/bin/uv.exe PYTHON_BASE="$(cat /d/research/tools/python312.txt)" UV_CACHE_DIR=D:/research/nitrogen/cache/uv
export X4C_SHARDS=<X4a shards dir> X4C_DINOV2=<X4a runs dir>/dinov2 X4C_X4B_LADDER=<X4b runs dir>/ladder X4C_X4B_RUN=<X4b runs dir>
./run.sh --ram-cap-gb 24 --phase prep
./run.sh --ram-cap-gb 24 --phase train
./run.sh --ram-cap-gb 24 --phase score
```

Expected wall clock about 117 min (prep 38, train 76, score 2). Tolerances (plan.md, unchanged):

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

## Notes

- Stage 2 is not part of this run (the brief: stage 1 only); its claims are `inconclusive` here whatever Gate S1 says.
- Run log (TheaterPC): the PC rebooted (cause unconfirmed: the checkpoints record only the reboot, uptime 14.8 s at 22:41:42; Windows Update is suspected because updates weren't paused) at about 22:41 during R3's first training attempt (step 6,750, 1,279 s used). As planned, the rung restarted from step 0 with the caches kept (attempts.json: 2 attempts; attempt 1's ladder set aside as `ladder.attempt1`). The first relaunch, 5 min after boot, failed before the attempt began (`git rev-parse HEAD` exited 0xC0000142, a Windows DLL-init failure shortly after boot), so it isn't counted as an attempt; the immediate retry ran. Phase wall clock: prep 2,297 s, train 3,281 s (plus attempt 1's 1,279 s), score 140 s.
- Scope of the seitzer2023bridging#C1 `contradicts`: it holds only for this setup. This R3 (converged-fail, never reaching G1 on validation; K=32; PCA-64 DINOv2 ViT-S/14 features on an 80x56 grid at stride 4; motion target; learned per-slot init) is beaten by per-frame K-Means (K=32) on the same features in large-sprite recall (obj_recall_large), on two Psikyo games (gunbird, s1945; 4 recordings; 500 held-out frames). It is not a test of DINOSAUR (ViT-B/8, MLP decoder) against K-Means on DINO features in mBO on MOVi-C/E: A4 and A5 are broken on purpose in this plan (plan.md:239-244). Don't read it as evidence that DINOSAUR-style slots don't beat feature clustering in general.
- Reproducibility: the 7a reproduction reproduced every metric bit-exactly (|d| = 0, the same g1 trajectory), from a fresh clone and a rebuilt cache, although the run's R3 came from attempt 2. The plan's "not bit-exact on CUDA" (plan.md:80-83) didn't show up in a from-scratch run; X4b's non-bit-exactness came from its resumed training (loader reseeding), not from fresh runs. The tolerances above are loose but harmless.
- Score phase: the 140 s of score wall clock is included in wall_clock_s (6,994.6 s = prep 2,296.7 + train 4,557.9 + score 140) but not in results.json's stage1.phase_wall_s, which lists only prep and train.
- Next: remedy (a) is triggered (merge_rate 0.802 >= 0.5), but Gate S1 stops it, so overriding the stop is the user's call. X4b's ckpt_R2 (K=128) does better than R3 on small and tiny recall (0.0175 and 0.0162 vs 0.0057 and 0.0046).
