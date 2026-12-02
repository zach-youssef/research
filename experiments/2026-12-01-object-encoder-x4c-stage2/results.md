# X4c stage 2: remedy round (a), sampled slot init and annealed query noise: results

Experiment `2026-12-01-object-encoder-x4c-stage2`, run on 2026-12-02 at research `e869b41b7726` (code id `inputs.src` `402576dddbd2`). Plan: [plan.md](plan.md). Machine-readable results: [results.json](results.json).

## Verdicts

| Claim | Verdict | Evidence |
|---|---|---|
| didolkar2025transfer#C16 | contradicts | sampled_init_gain_large -0.0171 [-0.0236, -0.0108] (a1 0.0313 vs R3 0.0484, n 5142 large sprites on 500 frames; this setup only, see Notes) |
| jia2023improving#C12 | contradicts | noise_gain_large -0.0152 [-0.0215, -0.0086] (a2 0.0333 vs R3 0.0484, n 5142 large sprites on 500 frames; this setup only, see Notes) |

## Metrics

| Metric | Value | Unit | n | CI |
|---|---|---|---|---|
| r3_obj_recall_all | 0.0157 | 1 | 21651 |  |
| r3_obj_recall_all_ci_low | 0.01386 | 1 | 21651 |  |
| r3_obj_recall_all_ci_high | 0.0177 | 1 | 21651 |  |
| r3_obj_recall_tiny | 0.004809 | 1 | 4991 |  |
| r3_obj_recall_tiny_ci_low | 0.002978 | 1 | 4991 |  |
| r3_obj_recall_tiny_ci_high | 0.006827 | 1 | 4991 |  |
| r3_obj_recall_small | 0.005817 | 1 | 11518 |  |
| r3_obj_recall_small_ci_low | 0.004488 | 1 | 11518 |  |
| r3_obj_recall_small_ci_high | 0.007266 | 1 | 11518 |  |
| r3_obj_recall_large | 0.04842 | 1 | 5142 |  |
| r3_obj_recall_large_ci_low | 0.04171 | 1 | 5142 |  |
| r3_obj_recall_large_ci_high | 0.05547 | 1 | 5142 |  |
| r3_obj_recall_static | 0.02313 | 1 | 9423 |  |
| r3_obj_recall_static_ci_low | 0.01975 | 1 | 9423 |  |
| r3_obj_recall_static_ci_high | 0.02666 | 1 | 9423 |  |
| r3_obj_recall_moving | 0.009977 | 1 | 12228 |  |
| r3_obj_recall_moving_ci_low | 0.007984 | 1 | 12228 |  |
| r3_obj_recall_moving_ci_high | 0.01209 | 1 | 12228 |  |
| r3_merge_rate | 0.8015 | 1 | 21651 |  |
| r3_merge_rate_ci_low | 0.7892 | 1 | 21651 |  |
| r3_merge_rate_ci_high | 0.8137 | 1 | 21651 |  |
| r3_split_rate | 0.06041 | 1 | 21651 |  |
| r3_split_rate_ci_low | 0.05536 | 1 | 21651 |  |
| r3_split_rate_ci_high | 0.06561 | 1 | 21651 |  |
| r3_hidden_fp_rate | 0.7862 | 1 | 15999 |  |
| r3_hidden_fp_rate_ci_low | 0.7714 | 1 | 15999 |  |
| r3_hidden_fp_rate_ci_high | 0.8004 | 1 | 15999 |  |
| r3_recall_count_slope | -0.000213 | recall per +10 sprites | 482 |  |
| r3_recall_count_slope_ci_low | -0.001169 | recall per +10 sprites | 482 |  |
| r3_recall_count_slope_ci_high | 0.0005898 | recall per +10 sprites | 482 |  |
| r3_split_rate_large | 0.1787 | 1 | 5142 |  |
| r3_split_rate_large_ci_low | 0.1657 | 1 | 5142 |  |
| r3_split_rate_large_ci_high | 0.1918 | 1 | 5142 |  |
| r3_active_slots_median | 32 | slots | 500 |  |
| r3_val_obj_recall_large | 0.04502 | 1 | 2110 |  |
| a1_obj_recall_all | 0.01067 | 1 | 21651 |  |
| a1_obj_recall_all_ci_low | 0.009305 | 1 | 21651 |  |
| a1_obj_recall_all_ci_high | 0.0122 | 1 | 21651 |  |
| a1_obj_recall_tiny | 0.003005 | 1 | 4991 |  |
| a1_obj_recall_tiny_ci_low | 0.001561 | 1 | 4991 |  |
| a1_obj_recall_tiny_ci_high | 0.004578 | 1 | 4991 |  |
| a1_obj_recall_small | 0.004775 | 1 | 11518 |  |
| a1_obj_recall_small_ci_low | 0.00365 | 1 | 11518 |  |
| a1_obj_recall_small_ci_high | 0.00598 | 1 | 11518 |  |
| a1_obj_recall_large | 0.03131 | 1 | 5142 |  |
| a1_obj_recall_large_ci_low | 0.0265 | 1 | 5142 |  |
| a1_obj_recall_large_ci_high | 0.03687 | 1 | 5142 |  |
| a1_obj_recall_static | 0.01634 | 1 | 9423 |  |
| a1_obj_recall_static_ci_low | 0.01358 | 1 | 9423 |  |
| a1_obj_recall_static_ci_high | 0.01941 | 1 | 9423 |  |
| a1_obj_recall_moving | 0.006297 | 1 | 12228 |  |
| a1_obj_recall_moving_ci_low | 0.004865 | 1 | 12228 |  |
| a1_obj_recall_moving_ci_high | 0.007733 | 1 | 12228 |  |
| a1_merge_rate | 0.7946 | 1 | 21651 |  |
| a1_merge_rate_ci_low | 0.7815 | 1 | 21651 |  |
| a1_merge_rate_ci_high | 0.8071 | 1 | 21651 |  |
| a1_split_rate | 0.06572 | 1 | 21651 |  |
| a1_split_rate_ci_low | 0.06039 | 1 | 21651 |  |
| a1_split_rate_ci_high | 0.07102 | 1 | 21651 |  |
| a1_hidden_fp_rate | 0.7859 | 1 | 15998 |  |
| a1_hidden_fp_rate_ci_low | 0.771 | 1 | 15998 |  |
| a1_hidden_fp_rate_ci_high | 0.8001 | 1 | 15998 |  |
| a1_recall_count_slope | -0.001696 | recall per +10 sprites | 482 |  |
| a1_recall_count_slope_ci_low | -0.002806 | recall per +10 sprites | 482 |  |
| a1_recall_count_slope_ci_high | -0.00074 | recall per +10 sprites | 482 |  |
| a1_split_rate_large | 0.1982 | 1 | 5142 |  |
| a1_split_rate_large_ci_low | 0.1839 | 1 | 5142 |  |
| a1_split_rate_large_ci_high | 0.2124 | 1 | 5142 |  |
| a1_active_slots_median | 32 | slots | 500 |  |
| a1_val_obj_recall_large | 0.03934 | 1 | 2110 |  |
| a2_obj_recall_all | 0.01122 | 1 | 21651 |  |
| a2_obj_recall_all_ci_low | 0.009785 | 1 | 21651 |  |
| a2_obj_recall_all_ci_high | 0.01266 | 1 | 21651 |  |
| a2_obj_recall_tiny | 0.003406 | 1 | 4991 |  |
| a2_obj_recall_tiny_ci_low | 0.001968 | 1 | 4991 |  |
| a2_obj_recall_tiny_ci_high | 0.005063 | 1 | 4991 |  |
| a2_obj_recall_small | 0.004775 | 1 | 11518 |  |
| a2_obj_recall_small_ci_low | 0.00352 | 1 | 11518 |  |
| a2_obj_recall_small_ci_high | 0.005979 | 1 | 11518 |  |
| a2_obj_recall_large | 0.03326 | 1 | 5142 |  |
| a2_obj_recall_large_ci_low | 0.02767 | 1 | 5142 |  |
| a2_obj_recall_large_ci_high | 0.03887 | 1 | 5142 |  |
| a2_obj_recall_static | 0.01518 | 1 | 9423 |  |
| a2_obj_recall_static_ci_low | 0.0126 | 1 | 9423 |  |
| a2_obj_recall_static_ci_high | 0.01799 | 1 | 9423 |  |
| a2_obj_recall_moving | 0.008178 | 1 | 12228 |  |
| a2_obj_recall_moving_ci_low | 0.006565 | 1 | 12228 |  |
| a2_obj_recall_moving_ci_high | 0.00981 | 1 | 12228 |  |
| a2_merge_rate | 0.7965 | 1 | 21651 |  |
| a2_merge_rate_ci_low | 0.7838 | 1 | 21651 |  |
| a2_merge_rate_ci_high | 0.8086 | 1 | 21651 |  |
| a2_split_rate | 0.06734 | 1 | 21651 |  |
| a2_split_rate_ci_low | 0.06161 | 1 | 21651 |  |
| a2_split_rate_ci_high | 0.0734 | 1 | 21651 |  |
| a2_hidden_fp_rate | 0.7903 | 1 | 16000 |  |
| a2_hidden_fp_rate_ci_low | 0.7764 | 1 | 16000 |  |
| a2_hidden_fp_rate_ci_high | 0.8044 | 1 | 16000 |  |
| a2_recall_count_slope | -7.716e-05 | recall per +10 sprites | 482 |  |
| a2_recall_count_slope_ci_low | -0.0006533 | recall per +10 sprites | 482 |  |
| a2_recall_count_slope_ci_high | 0.0005166 | recall per +10 sprites | 482 |  |
| a2_split_rate_large | 0.2019 | 1 | 5142 |  |
| a2_split_rate_large_ci_low | 0.1863 | 1 | 5142 |  |
| a2_split_rate_large_ci_high | 0.2184 | 1 | 5142 |  |
| a2_active_slots_median | 32 | slots | 500 |  |
| a2_val_obj_recall_large | 0.03934 | 1 | 2110 |  |
| sampled_init_gain_large | -0.01711 | 1 | 5142 |  |
| sampled_init_gain_large_ci_low | -0.02356 | 1 | 5142 |  |
| sampled_init_gain_large_ci_high | -0.01077 | 1 | 5142 |  |
| noise_gain_large | -0.01517 | 1 | 5142 |  |
| noise_gain_large_ci_low | -0.02154 | 1 | 5142 |  |
| noise_gain_large_ci_high | -0.0086 | 1 | 5142 |  |
| sampled_init_gain_all | -0.005034 | 1 | 21651 |  |
| sampled_init_gain_all_ci_low | -0.007061 | 1 | 21651 |  |
| sampled_init_gain_all_ci_high | -0.003144 | 1 | 21651 |  |
| noise_gain_all | -0.00448 | 1 | 21651 |  |
| noise_gain_all_ci_low | -0.006452 | 1 | 21651 |  |
| noise_gain_all_ci_high | -0.002554 | 1 | 21651 |  |
| obj_recall_large | 0.03131 | 1 | 5142 |  |
| obj_recall_large_ci_low | 0.0265 | 1 | 5142 |  |
| obj_recall_large_ci_high | 0.03687 | 1 | 5142 |  |
| merge_rate | 0.7946 | 1 | 21651 |  |
| merge_rate_ci_low | 0.7815 | 1 | 21651 |  |
| merge_rate_ci_high | 0.8071 | 1 | 21651 |  |
| a1_steps | 1.775e+04 | steps | 1 |  |
| a1_used_s | 3879 | s | 1 |  |
| a1_lost_s | 7.243 | s | 1 |  |
| a1_steps_to_separation | 3500 | steps | 1 |  |
| a2_steps | 1.675e+04 | steps | 1 |  |
| a2_used_s | 3653 | s | 1 |  |
| a2_lost_s | 38.86 | s | 1 |  |
| a2_steps_to_separation | 3250 | steps | 1 |  |

## Gate S2

Gate S2: **stop**. Picked arm a1 (validation obj_recall_large a1 0.0393, a2 0.0393 on 2110 large sprites of the 200 G1 frames; a tie goes to a1, the code's rule, fixed before the run: the plan doesn't specify one); its confirmation obj_recall_large 0.0313 [0.0265, 0.0369], merge_rate 0.7946 (the gate is 0.3: the track stops and pauses until X20).

R3 is stage 1's checkpoint, rescored here: obj_recall_large 0.0484 (stage 1 recorded 0.0484).

## Arms

Each arm trains under its own 90 min cap; training stops 6 min before it (stop_margin_s) for the final evaluation, so an arm that hits the cap trains about 84 min of wall clock. "used" counts training from the arm's checkpoints; "lost" is wall clock an interruption threw away after the last checkpoint (ladder_run), not counted in "used" or against the cap.

| arm | outcome | steps | used (s) | lost (s) | separated | first separated | motion weight | confirm obj_recall_large at the end (ladder) |
|---|---|---|---|---|---|---|---|---|
| a1 | converged-fail | 17750 | 3879 | 7 (1) | True | 3500 | 0.08069 | - |
| a2 | converged-fail | 16750 | 3653 | 39 (1) | True | 3250 | 0.04738 | - |

## Breakdown

Recall by count bin x size x motion (matched / ground truth), and per count bin the merge, split and hidden-FP rates with 95% bootstrap intervals, on the confirmation frames.

R3 (stage 1's checkpoint):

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
| [60,inf) | tiny | moving | 9 / 1992 | 0.005 |
| [60,inf) | tiny | static | 5 / 769 | 0.007 |
| [60,inf) | small | moving | 8 / 2640 | 0.003 |
| [60,inf) | small | static | 23 / 2499 | 0.009 |
| [60,inf) | large | moving | 39 / 796 | 0.049 |
| [60,inf) | large | static | 36 / 624 | 0.058 |

| count bin | frames | merge_rate | split_rate | hidden_fp_rate | active slots median |
|---|---|---|---|---|---|
| [0,20) | 100 | 0.5088 [0.4577, 0.5633] | 0.2208 [0.1864, 0.2549] | 0.7871 [0.7416, 0.8287] | 31.0 |
| [20,40) | 146 | 0.6817 [0.6606, 0.7039] | 0.0928 [0.0800, 0.1056] | 0.7740 [0.7470, 0.8012] | 32.0 |
| [40,60) | 143 | 0.7994 [0.7833, 0.8151] | 0.0519 [0.0444, 0.0591] | 0.7788 [0.7574, 0.7983] | 32.0 |
| [60,inf) | 111 | 0.8906 [0.8799, 0.9008] | 0.0347 [0.0303, 0.0392] | 0.8111 [0.7900, 0.8311] | 32.0 |

a1 sampled init:

| count bin | size | motion | matched / sprites | recall |
|---|---|---|---|---|
| [0,20) | tiny | moving | 0 / 12 | 0.000 |
| [0,20) | tiny | static | 0 / 88 | 0.000 |
| [0,20) | small | moving | 0 / 83 | 0.000 |
| [0,20) | small | static | 0 / 176 | 0.000 |
| [0,20) | large | moving | 2 / 265 | 0.008 |
| [0,20) | large | static | 19 / 345 | 0.055 |
| [20,40) | tiny | moving | 3 / 505 | 0.006 |
| [20,40) | tiny | static | 3 / 148 | 0.020 |
| [20,40) | small | moving | 3 / 1243 | 0.002 |
| [20,40) | small | static | 22 / 1080 | 0.020 |
| [20,40) | large | moving | 10 / 593 | 0.017 |
| [20,40) | large | static | 24 / 870 | 0.028 |
| [40,60) | tiny | moving | 2 / 1205 | 0.002 |
| [40,60) | tiny | static | 2 / 272 | 0.007 |
| [40,60) | small | moving | 2 / 2046 | 0.001 |
| [40,60) | small | static | 11 / 1751 | 0.006 |
| [40,60) | large | moving | 17 / 848 | 0.020 |
| [40,60) | large | static | 37 / 801 | 0.046 |
| [60,inf) | tiny | moving | 5 / 1992 | 0.003 |
| [60,inf) | tiny | static | 0 / 769 | 0.000 |
| [60,inf) | small | moving | 4 / 2640 | 0.002 |
| [60,inf) | small | static | 13 / 2499 | 0.005 |
| [60,inf) | large | moving | 29 / 796 | 0.036 |
| [60,inf) | large | static | 23 / 624 | 0.037 |

| count bin | frames | merge_rate | split_rate | hidden_fp_rate | active slots median |
|---|---|---|---|---|---|
| [0,20) | 100 | 0.5170 [0.4682, 0.5644] | 0.1920 [0.1649, 0.2191] | 0.7806 [0.7350, 0.8231] | 32.0 |
| [20,40) | 146 | 0.6632 [0.6438, 0.6833] | 0.1066 [0.0946, 0.1184] | 0.7755 [0.7496, 0.8007] | 32.0 |
| [40,60) | 143 | 0.7867 [0.7703, 0.8029] | 0.0621 [0.0544, 0.0702] | 0.7840 [0.7640, 0.8017] | 32.0 |
| [60,inf) | 111 | 0.8918 [0.8817, 0.9015] | 0.0358 [0.0310, 0.0412] | 0.8069 [0.7824, 0.8302] | 32.0 |

a2 annealed query noise:

| count bin | size | motion | matched / sprites | recall |
|---|---|---|---|---|
| [0,20) | tiny | moving | 0 / 12 | 0.000 |
| [0,20) | tiny | static | 0 / 88 | 0.000 |
| [0,20) | small | moving | 0 / 83 | 0.000 |
| [0,20) | small | static | 2 / 176 | 0.011 |
| [0,20) | large | moving | 3 / 265 | 0.011 |
| [0,20) | large | static | 10 / 345 | 0.029 |
| [20,40) | tiny | moving | 2 / 505 | 0.004 |
| [20,40) | tiny | static | 0 / 148 | 0.000 |
| [20,40) | small | moving | 4 / 1243 | 0.003 |
| [20,40) | small | static | 5 / 1080 | 0.005 |
| [20,40) | large | moving | 13 / 593 | 0.022 |
| [20,40) | large | static | 27 / 870 | 0.031 |
| [40,60) | tiny | moving | 6 / 1205 | 0.005 |
| [40,60) | tiny | static | 2 / 272 | 0.007 |
| [40,60) | small | moving | 5 / 2046 | 0.002 |
| [40,60) | small | static | 8 / 1751 | 0.005 |
| [40,60) | large | moving | 19 / 848 | 0.022 |
| [40,60) | large | static | 47 / 801 | 0.059 |
| [60,inf) | tiny | moving | 5 / 1992 | 0.003 |
| [60,inf) | tiny | static | 2 / 769 | 0.003 |
| [60,inf) | small | moving | 12 / 2640 | 0.005 |
| [60,inf) | small | static | 19 / 2499 | 0.008 |
| [60,inf) | large | moving | 31 / 796 | 0.039 |
| [60,inf) | large | static | 21 / 624 | 0.034 |

| count bin | frames | merge_rate | split_rate | hidden_fp_rate | active slots median |
|---|---|---|---|---|---|
| [0,20) | 100 | 0.5181 [0.4642, 0.5707] | 0.2198 [0.1841, 0.2599] | 0.7931 [0.7500, 0.8328] | 31.0 |
| [20,40) | 146 | 0.6702 [0.6500, 0.6908] | 0.1084 [0.0935, 0.1235] | 0.7778 [0.7532, 0.8037] | 32.0 |
| [40,60) | 143 | 0.7924 [0.7776, 0.8072] | 0.0605 [0.0531, 0.0681] | 0.7837 [0.7646, 0.8011] | 32.0 |
| [60,inf) | 111 | 0.8886 [0.8782, 0.8985] | 0.0370 [0.0324, 0.0417] | 0.8125 [0.7894, 0.8339] | 32.0 |


## Checks

- check_metrics: Hypothesis: matching invariant to segment ids, recall 1 on identity and 0 on empty, constructed merge/split, centroid rule, bins; ok
- check_motion: Hypothesis: phase correlation recovers integer shifts exactly; block matching gives a pasted sprite's motion and 0 on the background; ok
- check_model: chunked checkpointed decoder = naive (float64); recompute and dec-chunk equal in float64; CPU bf16 loss within 5e-2 of fp32; the sampled init's statistics; the micro-batched motion balance equals the single pass; gradcheck of the motion reconstruction; ok
- check_bootstrap: same seed same interval; resampling within strata; fixed-effect slope; ok
- check_ladder: the controller on the known-answer traces, a flat collapsed trace (stuck), a separated flat trace (halve, then converged-fail); shares, the schedule; a mid-rung resume loaded onto the CPU; the collapse metrics; ok (resume on cpu, cuda; rng cross-device: cuda)
- check_x4c: the paired bootstrap; Gate S2, the stage-2 verdict rule and the validation pick on every branch and tie; the checkpoint loader (missing, sha, state dict); batches carry no owner plane; the cap ends the arm and the model is still scored; ok (constructed gain 0.2 -> 0.199 [0.124, 0.279]; cap: timeout (cap) at step 4)
- check_shard_io: stage 1's shard reader: the single-call zstd chunk decode returns the original bytes with or without a content size in the header, and refuses a missing or wrong expected size; a read whose CRC check fails once is retried on a reopened zip and logged, a member corrupt on disk raises after one logged retry; ok
- check_stage2: the noise schedule; an interrupted arm resumes at its checkpoint, replays bit-exactly and books the time past it as lost; a guard trip writes the checkpoint at its step and stops; a CUDA OOM (recompute on) stops the arm without a checkpoint, the last one stands and the resume replays bit-exactly; an OOM, a guard trip and non-finite features map to their exit codes; a stuck loader raises LoaderTimeout; the R3 rescore check; ok (resume bit-exact for learned_noise; guard trip checkpoint at step 2; loader timeout after 5.0 s)
- device checks on cuda (prep): loader with 3 workers, 5 batches equal to the cache rows; bf16 loss rel diff 7.4e-05 vs fp32 (< 5e-2); resume from a checkpoint loaded onto the CPU replays a step bit-exactly for a1 and a2 (losses, parameters, optimizer); the R3 checkpoint loaded on the device: ok
- B3: 0 dead PCA channels over 1000 rows; displacement cache equal to on-the-fly block matching on 8 batches
- R3 vs the 7a reproduction's R3 (informational, plan.md "R3 baseline"): 47 of 47 state-dict tensors equal (results.json stage2.device_checks.r3_vs_repro)
- R3 rescore (prep, before any arm): obj_recall_large 0.048425, |diff| 0.000000 from stage 1's (<= 0.005)

## Deviations from the plan

- From X4c's plan: stage 2 runs although stage 1 ended Gate S1 under its 0.1 gate (R3 obj_recall_large 0.0484); the user overrode Gate S1 (decision X4C-S2 b, 2026-12-01; plan.md, "Gate S1 override").
- R3 is stage 1's final checkpoint, loaded (sha256-pinned) and rescored on the same 500 frames, not retrained (plan.md, "R3 baseline", supervisor decision S2-BASE).
- Shards are read through stage 1's shard_io (carried byte-identical, with its check), not lib/gthrun's reader: gthrun.shards needs the maturin-built harness module, which this run's environment doesn't install (code review 1, H1). The reads and the row order are stage 1's.
- The smoke takes minutes, not the plan's "under a minute" (Mac CPU about 4.5 min, TheaterPC about 7.5 min): it trains both arms, an uninterrupted a1 reference and the two-process resume (supervisor, 2026-12-02).
- Downloads: 10.1 MiB, not the plan's 0 MB: the maturin wheel, fetched by uv on TheaterPC for the PC smoke at the first code commit (efba806), before the unused pin was dropped (supervisor, 2026-12-02).
- Wall clock: the run's share is 270 of the plan's 490 min; the supervisor approved going past it up to 540 min (the 2x stop), about 400 min projected, after the clean code review (supervisor, 2026-12-02). Spent: the run about 390 of its 270 min share (three launcher invocations, 131 min of PC time, the rest setup, smoke and scoring checks), the 7a reproduction about 140 of its 220 min share, about 530 min in all against `budget_wall_min: 490`: over the budget key, under the 540 min stop.
- On CI (CI=true) run.sh gives the smoke --ram-cap-gb 4 unless a cap is passed (the macos-15 runner leaves about 3.3 GB available); the full run's caps are unchanged.

## Figures

- none

## Reproduce

On TheaterPC, from a fresh clone of this commit made from a git bundle (the run used `D:\research\object-encoder-x4c-s2\run-e869b41`, not plan.md's `object-encoder-x4c-stage2\run-<sha7>`; the 7a reproduction `D:\research\object-encoder-x4c-s2\repro-80c7d24`), with a wrapper script outside the clone that sets the environment and calls `./run.sh "$@"`. The run's wrapper was `D:/research/object-encoder-x4c-s2/s2_job.sh` (not in the repo); its environment:

```sh
export UV=/d/research/tools/bin/uv.exe
export PYTHON_BASE='D:\research\tools\python\cpython-3.12.16-windows-x86_64-none\python.exe'   # what /d/research/tools/python312.txt holds
export UV_CACHE_DIR=D:/research/nitrogen/cache/uv     # the wheel cache: nothing is downloaded
A=/d/research/object-encoder/repo/runs/2026-11-28-object-encoder
S1=/d/research/object-encoder-x4c/run-3857a94/runs/2026-11-30-object-encoder-x4c
export X4C_SHARDS=$A/shards                           # X4a's masked shards
export X4C_DINOV2=$A/dinov2                           # used only when the cache is rebuilt
export X4C_CACHE=$S1/cache                            # stage 1's kept cache; unset, a fresh clone rebuilds it in about 32 min
export X4C_R3_CKPT=$S1/ladder/ckpt_R3.pt              # stage 1's R3, sha256-pinned
export X4C_R3_REPRO=/d/research/object-encoder-x4c/repro-827a898/runs/2026-11-30-object-encoder-x4c/ladder/ckpt_R3.pt   # optional, informational
```

Submitted from the Mac as one resumable launcher job (docs/pc-launcher.md), working directory the clone's experiment folder:

```sh
python3 tools/pc/launch.py submit --name x4cs2-full \
    --cwd 'D:\research\object-encoder-x4c-s2\run-<sha7>\experiments\2026-12-01-object-encoder-x4c-stage2' \
    --resume-cmd 'C:\Program Files\Git\bin\bash.exe' D:/research/object-encoder-x4c-s2/s2_job.sh --resume --ram-cap-gb 24 --end-resume --max-resumes 3 \
    -- 'C:\Program Files\Git\bin\bash.exe' D:/research/object-encoder-x4c-s2/s2_job.sh --ram-cap-gb 24
```

A job that ends rc 1 on a transient "Bad CRC-32" shard read (see Notes) is resubmitted unchanged with the `--resume` command as its main command; the arms resume from their last checkpoint.

Expected wall clock: about 2.2 h.
Tolerances (plan.md): `obj_recall_large: 0.03`; `sampled_init_gain_large: 0.05`; `sampled_init_gain_large_ci_low: 0.05`; `noise_gain_large: 0.05`; `noise_gain_large_ci_low: 0.05`.
A rerun reproduces when every criterion's verdict is unchanged and each toleranced metric is within its tolerance.

## Notes

- The arms train with gthrun's deterministic kernels (results.json stage2.kernels); stage 1's R3 trained with cudnn.benchmark on. plan.md states this as a difference from R3's run, not a deviation.
- a1's sampled init draws its evaluation noise from a generator seeded per call (model.EVAL_NOISE_SEED), so the same clips get the same slots in every evaluation.
- Rounds (b) and (c) were not run, so zadaianchuk2023videosaur#C12 keeps X4c stage 1's inconclusive.
- The full run took three launcher invocations on TheaterPC. Twice a DataLoader worker's read of a shard member failed its zip CRC check, and shard_io's retry on a reopened zip failed too, which ended the invocation: a1 at step 12036 (frames_00004.zst of gunbird-…85625) and a2 at step 6444 (frames_00038.zst of s1945-…86104). A third bad read (frames_00017.zst of s1945-…86023) passed on its retry. After each failure `zipfile.testzip` passed on all four shards, so the files on disk are intact. These are transient bad reads on the machine (X4b phase 2 had one too), possibly faulty RAM. Each resume replayed from the arm's last checkpoint, and the lost time is the "lost" column in Arms. A memory fault outside the CRC-checked reads would not be detected by the run itself; the reproduction below is the check.
- The 7a reproduction (a fresh clone at 80c7d24 on TheaterPC) matched every toleranced metric with |d| = 0, both verdicts, Gate S2 and the a1 pick; all metrics but four timing ones (the arms' used and lost seconds) were identical. It hit one more transient bad read (frames_00044.zst of s1945-…86104, a1 at step 16712) and was resumed once. No silent corruption reached these numbers. A memory test on TheaterPC is still pending.
- Scope of the verdicts. Both contradicts hold only for this setup: a frozen DINOv2-S/14 at PCA-64, K=32, a motion target, clips, about 17k steps, large-sprite obj_recall on two Psikyo shmups. They aren't tests of FT-DINOSAUR on COCO (didolkar2025transfer#C16) or of BO-QSA's learned queries on static images (jia2023improving#C12). plan.md "Assumptions of the tested claims" lists what this setup breaks: didolkar A7 and jia A1 and A2 are broken, didolkar A1 and jia A3 are only partly met, and didolkar A5 is met only in kind (frozen, not fine-tuned).
- Shared confound in both gains. Each gain is arm − R3, and R3 was trained under stage 1's code with cudnn.benchmark on, while both arms trained on this code base (gthrun's deterministic kernels, the replay loader). R3 wasn't retrained on that machinery, so both gains also contain any effect of the change. The two different interventions reach exactly the same validation score (83/2110 = 0.0393 each, against R3's 0.0450) and similar confirmation deficits, which fits such a shared cause as well as an effect of the arms; this run can't tell them apart. Don't read the verdicts as evidence that sampled init or query noise hurts slot discovery in general.
