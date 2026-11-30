# Results: 2026-11-29-object-encoder-x4b (scope D1 a, exploratory)

## Verdicts

Every claim is `inconclusive` (scope D1 a: Stage B, Stage P and the ladder only; every criterion needs Stages 2-3, which were not run).

- locatello2020slot#C10: inconclusive
- seitzer2023bridging#C4: inconclusive
- seitzer2023bridging#C9: inconclusive
- delfosse2023continuity#C2: inconclusive
- cheng2022masked#C12: inconclusive
- fan2024adaptive#C6: inconclusive
- fan2024adaptive#C11: inconclusive
- fan2024adaptive#C15: inconclusive

## Metrics

Repeats `results.json` `metrics` (generated from it, not typed). Intervals: none recorded.

| Metric | Value | Unit | n | CI |
|---|---|---|---|---|
| oracle_obj_recall_large | 0.972558 | 1 | 20625 |  |
| oracle_obj_recall_all | 0.78498 | 1 | 87392 |  |
| oracle_merge_rate | 0.170908 | 1 | 87392 |  |
| ladder_cap_used_s | 16326.2 | s | 1 |  |
| r0_steps | 4250 | steps | 1 |  |
| r0_used_s | 2745.82 | s | 1 |  |
| r0_final_slot_cos | 0.99584 | 1 | 1 |  |
| r0_final_spread_slot | 0.0572322 | 1 | 1 |  |
| r0_final_top_share | 0.823183 | 1 | 1 |  |
| r0_final_val_loss | 2.71242 | 1 | 1 |  |
| r1_steps | 2500 | steps | 1 |  |
| r1_used_s | 1149.41 | s | 1 |  |
| r1_final_slot_cos | 0.966886 | 1 | 1 |  |
| r1_final_spread_slot | 0.0896096 | 1 | 1 |  |
| r1_final_top_share | 0.617972 | 1 | 1 |  |
| r1_final_val_loss | 2.9885 | 1 | 1 |  |
| r2_steps | 20000 | steps | 1 |  |
| r2_used_s | 8966.1 | s | 1 |  |
| r2_steps_to_separation | 3250 | steps | 1 |  |
| r2_final_slot_cos | 0.650452 | 1 | 1 |  |
| r2_final_spread_slot | 6.67715 | 1 | 1 |  |
| r2_final_top_share | 0.0286795 | 1 | 1 |  |
| r2_final_val_loss | 1.13672 | 1 | 1 |  |
| r3_steps | 19000 | steps | 1 |  |
| r3_used_s | 3354.57 | s | 1 |  |
| r3_steps_to_separation | 3250 | steps | 1 |  |
| r3_final_slot_cos | 0.650385 | 1 | 1 |  |
| r3_final_spread_slot | 5.10217 | 1 | 1 |  |
| r3_final_top_share | 0.0916295 | 1 | 1 |  |
| r3_final_val_loss | 1.30231 | 1 | 1 |  |

## Ladder

| rung | outcome | steps | cap time (s) | separated | confirm obj_recall_large | confirm merge_rate |
|---|---|---|---|---|---|---|
| R0 | stuck | 4250 | 2746 | False | - | - |
| R1 | stuck | 2500 | 1149 | False | - | - |
| R2 | converged-fail | 20000 | 8966 | True | - | - |
| R3 | converged-fail | 19000 | 3355 | True | - | - |

## Shard read retries

Shard member reads retried once after a failed CRC check (shard_io), by outcome of the retry:

- the ladder, all its invocations (resumes included): 0 retries, 0 ok, 0 failed (read_retries.jsonl)
- before the ladder, in the invocation that wrote these results: 0 retries, 0 ok, 0 failed (read_retries-20261130T125410.jsonl)

## Checks

- check_metrics: Hypothesis: matching invariant to segment ids, recall 1 on identity and 0 on empty, constructed merge/split, centroid rule, bins; ok
- check_motion: Hypothesis: phase correlation recovers integer shifts exactly; block matching gives a pasted sprite's motion and 0 on the background; M0 separates two movers; ok
- check_model: chunked checkpointed decoder = naive (float64, both position codes); recompute on/off and dec-chunk 4/16/K equal in float64; every Stage P flag combination runs forward and backward; CPU bf16 loss within 5e-2 of fp32; the sampled init's statistics; the micro-batched (1, 2, 4 parts), two-pass, recomputed motion balance equals the single full-batch retain_graph pass (float64, each init and input kind, RNG left as one pass leaves it); gradcheck of the motion reconstruction; ok
- check_bootstrap: same seed same interval; resampling within strata; fixed-effect slope; ok
- check_ladder: the controller on the known-answer traces (never stuck; separated at 1,500 and 6,500), a flat collapsed trace (stuck at 2,500), a separated flat trace (halve, then converged-fail); shares, the continuation pick, a mid-rung resume (the checkpoint loaded onto the CPU), the device freed before every rung and continuation and after every evaluation, the RNG state restored from accelerator tensors; the schedule (no warm-up jump, never below half the peak); the collapse metrics on constructed alphas; ok (resume on cpu, cuda; rng cross-device: cuda)
- check_shard_io: the single-call zstd chunk decode returns the original bytes with or without a content size in the header, and refuses a missing or wrong expected size; a read whose CRC check fails once is retried on a reopened zip and logged, a member corrupt on disk raises after one logged retry; ok
- check_stagep: the numeric check, the fit rule, the pick and the 8-worker gate on constructed tables; error, timeout (our watchdog, torch's timeout unused), oom (incl. cuBLAS ALLOC_FAILED) and memory-guard-trip rows (real spawned workers, the guard killing them and the wait ending within the production grace time, on Windows too) each end only their setting, with their peak private memory; Stage P's extras fail the same way; a loader row is pre-skipped only above the guard's hard ceiling; on a fixture, a failing setting is recorded and the stage goes on, a P1 failure stops the stage, and rows.jsonl makes a rerun re-measure only failed rows and an interrupted run resume; every rung row runs the rung's real start (the motion balance) and one of each evaluation, and a rung that runs out of VRAM there, or whose peak allocated VRAM isn't 1 GiB under the run's cap, fails the stage after stage_p.json is written; ok
- check_oracle: the one-label prediction scores recall 0.000 and merge_rate 1.0, the majority oracle 1.0 on cell-aligned sprites, on a fixture; ok (synthetic oracle obj_recall_all 0.851)
- check_memguard: a smoke run with a 0.05 GB RAM cap is refused by the preflight (exit 4) and, with the preflight skipped, stopped by the runtime guard (exit 3); a simulated trip in the ladder raises at the next step and writes the checkpoint; 3 sampling failures stop the run; the private-memory measure ignores a touched 256 MB file map and counts a 256 MB array; recover clears a trip only once back under the cap; a trip with no clean stop hard-exits (exit 3); the feature cache round-trips and refuses non-finite rows; the PCA refuses non-finite input; ok

## Deviations from the plan

- Scope D1 a: Stage B, Stage P and the ladder; Stages 2-3 not run; every claim `inconclusive`, `exploratory: true`.
- The feature cache holds every frame of every clip the run reads (training, validation, G1 and confirmation clips; about 48k rows on X4a's 44x64 stride-5 grid, about 17 GB fp16), not the plan's estimate of 14k frames and 5 GB: R2 feeds all T frames' features to slot attention. It is kept between phase 1 and phase 2 (done-marker) and resampled to 56x80 per batch.
- The PCA is refit with X4a's probe recipe (250 frames per recording evenly from the training clip ends, 64 random stride-5 patches per frame); the probe classifier is not rerun (X4a's AUC is cited).
- The motion weight (R1+, D5 a) is balanced on the first validation batch at init.
- A step with a non-finite loss or gradient norm skips the optimizer step and is counted.
- **RAM cap 24 GB, not the plan's default.** Stage P and phase 2 ran with `--ram-cap-gb 24` (results.json `env.memory.caps`: `ram_cap_source "--ram-cap-gb"`, cap 24.0 GB; host 34.28 GB). The plan's default, min(50% of RAM, available - 2 GB), was 17.14 GB on this machine. The run's peak private (commit-charge) memory was 21.71 GB (`env.memory.peak_private_bytes`; peak RSS 6.79 GB), above that default: the picked setting commits about 19.4 GB (supervisor's figure from the Stage P rows), and the default cap trips the guard on the ladder's own loader. The preflight projected 11.52 GB host and 7.22 GB device (`env.memory.preflight`), which the measured private peak exceeds by about 10 GB: the preflight underestimates the loader's commit charge, a follow-up.
- **Per-rung records are partial.** The plan (Stage L) asks each rung to record median step time, data wait, peak VRAM against its estimate and the lr changes. The ladder's records hold peak VRAM and the lr log, but not the median step time or the data wait. These come from Stage P's rung rows (the picked setting's real rung start; `stage_p.json` of the PC run at this commit, not committed: a copy is in the supervisor's scratch, `/tmp/x/stage_p-0c94f3a.json`, and the original is in the PC clone's `runs/`) and from the ladder's own `used_s / steps`, which includes evaluations and checkpoints:

| rung | Stage P s/step | Stage P data wait (s/step) | data share | steps timed | ladder used_s / steps (s/step, evals included) | peak allocated (GiB) | VRAM estimate (GiB) |
|---|---|---|---|---|---|---|---|
| R0 | 0.663 | 0.0030 | 0.005 | 20 | 0.646 | 5.54 | 7.80 |
| R1 | 0.502 | 0.0030 | 0.006 | 20 | 0.460 | 5.00 | 7.79 |
| R2 | 0.478 | 0.0050 | 0.010 | 20 | 0.448 | 4.62 | 7.79 |
| R3 | 0.175 | 0.0050 | 0.029 | 20 | 0.177 | 3.48 | 6.02 |


  Stage P's timings are medians over 20 timed steps; the data wait is the value as logged. The ladder's `peak allocated` is `peak_vram[0]` of results.json; its second entry (peak reserved) is larger because of blocks cached by the evaluations. Writing the per-rung median step time and data wait in the ladder itself is a follow-up (changing `src/` would change `inputs`).

## Figures

- none. This is an exploratory run with no figure generator in `src/`; the numbers are in the tables above and in `results.json` (per-rung traces: `ladder.records.<rung>.trace`).

## Reproduce

```
# Mac CPU, at this commit: Stage B (writes runs/2026-11-29-object-encoder-x4b/stage_b.json)
X4B_CLIPS=<npz of 16 real clips> ./run.sh --stage-b
# TheaterPC, Git Bash, in a clone of this commit. Copy that stage_b.json to the PC and point X4B_STAGE_B at it
# (the recorded run used D:/research/object-encoder-x4b/stage_b.json), then:
export UV=/d/research/tools/bin/uv.exe PYTHON_BASE="$(cat /d/research/tools/python312.txt)" UV_CACHE_DIR=D:/research/nitrogen/cache/uv
export X4B_SHARDS=<X4a's shards> X4B_DINOV2=<X4a's dinov2 dir> X4B_STAGE_B=<the stage_b.json>
./run.sh --stop-after stage_p --keep-cache --ram-cap-gb 24   # checks, feature-cache rebuild, Stage P
./run.sh --ram-cap-gb 24                                     # phase 2: the ladder (deletes the cache at the end)
```

`--ram-cap-gb 24` is needed: the run's peak private memory was 21.71 GB, above the default cap of 17.14 GB on a 34.28 GB machine (see Deviations). Disk: the feature cache is about 18.4 GB on D:.

Expected wall clock for the PC part about 254 min (phase 2's last invocation, as `wall_clock_s` records). A full reproduction also needs Stage B on the Mac (about 36 min), and on the PC the start-up checks, the feature-cache rebuild (about 32 min, 18.4 GB) and Stage P (about 28 min once the cache exists), then the ladder. Tolerances (plan.md, unchanged):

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

## Notes

- **Phase 2 ran in two invocations.** The first (2026-11-30 10:40, at this commit) was killed at about 11:20, at R0 step ~2550, when TheaterPC rebooted (likely a forced Windows update; the boot time is from MSYS `/proc/uptime`, since the run account can't read the event log). The log showed no error. A resume at 12:52 failed at start-up, before any training: `git rev-parse` exited 0xC0000142 (STATUS_DLL_INIT_FAILED), a transient Windows process-start failure. The next resume (launched 12:54) continued at 13:04 from the last checkpoint (`ckpt_R0.pt`, R0 step 2500, 1691 s used in the rung), with the same commit and inputs. The ladder's cap time counts both invocations. `wall_clock_s` and the "Expected wall clock" under Reproduce cover only the last one: a full reproduction also needs Stage B on the Mac (about 36 min) and phase 1 on the PC (about 28 min for Stage P with a kept cache, about 32 min for the feature-cache rebuild, plus the checks at start-up).
- **The resume isn't bit-exact, by design:** R0's training loss at step 2550 was 3.109 before the reboot and 3.022 after resuming from step 2500. A resume does not replay the batches already seen: `src/data.py` reseeds each loader worker with (seed, worker, start step), a fresh deterministic stream. And `train.py` turns on `cudnn.benchmark`, so even an uninterrupted CUDA run is not bit-exact. R0 ended `stuck` (collapsed) either way, and every verdict is `inconclusive` by scope. Follow-up: decide whether resumes must replay the uninterrupted stream (and use deterministic kernels) before a run whose verdicts count.
- **Every rung failed the ladder:** R0 and R1 stayed collapsed (`stuck` at 4,250 and 2,500 steps), and R2 (`feat_in`) and R3 (K=32) both separated at step 3,250, but ended `converged-fail`. No rung reached its confirmation evaluation, so no slot model went on to Stages 2-3.
- Stage P (rung rule on peak allocated VRAM plus 1 GiB, cap 8.50 GiB): every rung fit. R0 peaked at 5.54 GiB allocated (8.39 reserved, cached blocks from the evaluations).
- **Budget against the plan's 925 min (D1 a).** The run spent well over it, across reruns the supervisor accepted one by one. Sourced figures:
  - Elapsed, run mode start to the results: 2026-11-29 about 09:27 to 2026-11-30 17:08 (the task file's checkpoint clocks, Mac and PC), about 1,900 min. That is about 2.05x the plan and about 50 min past the 2x mark (1,850 min). It includes waiting for reviews and supervisor decisions, so it is not machine time.
  - Machine time that the logs and reports give: Stage B on the Mac, 6 passing runs of about 36 min each (logs 20261129T124242, 133938, 185103, 212915, 20261130T081336, 093521: 2,181 / 2,180 / 2,175 / 2,174 / 2,175 / 2,175 s), about 217 min, one run per src change; Stage P on the PC, about 28 min in the final pass, 26 min twice before it, plus the earlier first passes; phase 2, three launches: the first at f34dc9e (stopped on a resume bug), the second at 1e82b99 (R1 ran out of VRAM, fixed in 86aff81), the third at 0c94f3a (killed by the reboot after 40 min, resumed for 254 min). Sums for the earlier attempts and for development were not recorded per attempt, so no machine-time total is claimed.
  - Why: X4a's feature cache was gone and was rebuilt for every frame (about 32 min instead of the planned 25, 18.4 GB instead of about 5 GB); code-review rounds that changed `src/`, each needing a Stage B rerun (the fingerprint rule); the R1 VRAM fix; the data-path work (zstd decode 2.6 s per chunk on Windows). The user un-timeboxed the data-path, guard-fix and Stage P work on 2026-11-29 ("Lets not timebox the loading proof improvement or bug work") and extended phase 1 by about 40 min for the Stage B rerun; the plan's other caps (150 MB downloads, 25 GB D:, 6 GB Mac) held. The ladder used 16,326 s (272 min) of its 720-min cap.
- **Known defect, not fixed:** `stagep.profile` sums `self_device_time` over `key_averages()`, which includes the `ProfilerStep*` annotation rows, so the GPU time is counted twice and the logged GPU-idle share is wrong (the recorded run's Stage P log printed -128% for P1 and -99% for the pick). No gate, pick or recorded number uses it (results.json `stage_p` holds only the pick, its name and the reason), and the real idle shares, recomputed offline with a throwaway script from an earlier Stage P pass's traces (not this run's), were 7.0% and 4.0%. Fixing it changes `src/`, so it is a follow-up.
- **Follow-ups:** results.md's Reproduce template in `src/main.py` should print `--ram-cap-gb` and the cache rebuild; the writer should emit Metrics, Figures and the per-rung median step time and data wait; the preflight underestimates the loader's commit charge (11.52 GB projected, 21.71 GB measured).
