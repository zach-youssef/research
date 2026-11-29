# JOWA-150M zero-shot on MsPacman with Berzerk's task embedding: results

Experiment `2026-11-29-jowa-mspacman-borrow`, run on 2026-11-29 at research `f72ac3c` (code id `inputs.src` `d205664`). Plan:
[plan.md](plan.md). Machine-readable results: [results.json](results.json).

## Verdicts

No claim is tested (`claims: []`); the plan's pre-registered decision rules give these
decisions. Intervals are 95% percentile bootstrap intervals over each arm's 32 episodes (10,000
resamples; seed 0 for the means, 1 for the differences). The plan's null mask (all 18 actions)
is spelled `mask_game="atari_full"`; the policy id spells it `-maskall`.

| Decision | Outcome | Evidence |
|---|---|---|
| R1 borrowing, 9-action mask | borrowing helps | `diff_berzerk_mask9_vs_mspacman_mask9` 249.7, 95% CI 180.0 to 328.8 |
| R2 borrowing, all 18 vs MsPacman's own | borrowing helps | `diff_berzerk_full18_vs_mspacman_mask9` 311.2, 95% CI 245.0 to 383.8 |
| R3 the mask, borrowed embedding | no detectable difference | `diff_berzerk_mask9_vs_berzerk_full18` -61.6, 95% CI -161.9 to 40.6 |
| R4 above random: berzerk_full18 | above random | `diff_berzerk_full18_vs_random_full18` 138.4, 95% CI 67.5 to 214.4 |
| R4 above random: berzerk_mask9 | above random | `diff_berzerk_mask9_vs_random_full18` 76.9, 95% CI 1.6 to 159.4 |
| R4 above random: mspacman_mask9 | below random | `diff_mspacman_mask9_vs_random_full18` -172.8, 95% CI -202.5 to -147.5 |

So Berzerk's borrowed row plays MsPacman better than MsPacman's own untrained row, under either
mask (as H1 expected); the 9-action mask's effect on the borrowed row isn't detectable at n = 32 (H2's
"about equal" isn't contradicted, though B is lower by 61.6); and both borrowed arms
are above uniform random play, while MsPacman's own row is below it.

## Metrics

Decision metrics (toleranced):

| Metric | Value | Unit | n | CI |
|---|---|---|---|---|
| mean_score_berzerk_full18 | 374.4 | points | 32 | [307.8, 448.1] at 0.95 |
| mean_score_berzerk_mask9 | 312.8 | points | 32 | [244.1, 394.1] at 0.95 |
| mean_score_mspacman_mask9 | 63.1 | points | 32 | [60.0, 67.8] at 0.95 |
| mean_score_random_full18 | 235.9 | points | 32 | [210.3, 263.8] at 0.95 |
| diff_berzerk_mask9_vs_mspacman_mask9 | 249.7 | points | 64 | [180.0, 328.8] at 0.95 |
| diff_berzerk_full18_vs_mspacman_mask9 | 311.2 | points | 64 | [245.0, 383.8] at 0.95 |
| diff_berzerk_mask9_vs_berzerk_full18 | -61.6 | points | 64 | [-161.9, 40.6] at 0.95 |
| diff_berzerk_full18_vs_random_full18 | 138.4 | points | 64 | [67.5, 214.4] at 0.95 |
| diff_berzerk_mask9_vs_random_full18 | 76.9 | points | 64 | [1.6, 159.4] at 0.95 |
| diff_mspacman_mask9_vs_random_full18 | -172.8 | points | 64 | [-202.5, -147.5] at 0.95 |

Reported, not in a rule:

| Metric | Value | Unit | n | CI |
|---|---|---|---|---|
| fire_variant_share_berzerk_full18 | 0.9989 | 1 | 19556 |  |
| steps_per_episode_berzerk_full18 | 611.1 | steps | 32 |  |
| steps_per_episode_berzerk_mask9 | 680.6 | steps | 32 |  |
| steps_per_episode_mspacman_mask9 | 432.4 | steps | 32 |  |
| steps_per_episode_random_full18 | 478.4 | steps | 32 |  |
| recon_ratio_seaquest | 0.0121 | 1 | 64 |  |
| recon_ratio_noise | 1.9745 | 1 | 64 |  |
| recon_ratio_ms_pacman | 1.3392 | 1 | 64 |  |
| peak_rss_gb | 1.45 | GiB | 7 |  |

(`peak_rss_gb` is the largest process-tree RSS the guard's 2 s sampler saw over the
7 guarded steps; `fire_variant_share_berzerk_full18`'s n is arm A's agent steps.)

Generated tables (`src/aggregate.py`, from the `episodes.jsonl` files, the action logs and the
gate's JSON):

### Scores (32 chained episodes of atari-ms-pacman per arm)

| Arm | Episodes | Truncated | Mean | 95% CI | SD | Median | Min-max | Steps/episode | Policy ms/step | DQN-normalised (C18 refs, context) |
|---|---|---|---|---|---|---|---|---|---|---|
| `berzerk_full18` | 32 | 0 | 374.4 | 307.8 to 448.1 | 204.3 | 320.0 | 80-920 | 611.1 | 14.90 | 0.024 |
| `berzerk_mask9` | 32 | 0 | 312.8 | 244.1 to 394.1 | 220.1 | 180.0 | 180-790 | 680.6 | 15.67 | 0.002 |
| `mspacman_mask9` | 32 | 0 | 63.1 | 60.0 to 67.8 | 12.3 | 60.0 | 60-110 | 432.4 | 15.73 | -0.088 |
| `random_full18` | 32 | 0 | 235.9 | 210.3 to 263.8 | 80.1 | 220.0 | 100-540 | 478.4 | 0.01 | -0.026 |

### Differences and decision rules

| Rule | Metric | Difference | 95% CI | Outcome |
|---|---|---|---|---|
| R1 borrowing, 9-action mask | `diff_berzerk_mask9_vs_mspacman_mask9` | 249.7 | 180.0 to 328.8 | **borrowing helps** |
| R2 borrowing, all 18 vs MsPacman's own | `diff_berzerk_full18_vs_mspacman_mask9` | 311.2 | 245.0 to 383.8 | **borrowing helps** |
| R3 the mask, borrowed embedding | `diff_berzerk_mask9_vs_berzerk_full18` | -61.6 | -161.9 to 40.6 | **no detectable difference** |
| R4 above random: berzerk_full18 | `diff_berzerk_full18_vs_random_full18` | 138.4 | 67.5 to 214.4 | **above random** |
| R4 above random: berzerk_mask9 | `diff_berzerk_mask9_vs_random_full18` | 76.9 | 1.6 to 159.4 | **above random** |
| R4 above random: mspacman_mask9 | `diff_mspacman_mask9_vs_random_full18` | -172.8 | -202.5 to -147.5 | **below random** |

### Action shares by effect on Ms. Pac-Man (FIRE = NOOP, DIR+FIRE = DIR)

| Arm | NOOP | UP | RIGHT | LEFT | DOWN | UPRIGHT | UPLEFT | DOWNRIGHT | DOWNLEFT | FIRE | any fire variant |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `berzerk_full18` | 0.001 | 0.102 | 0.316 | 0.000 | 0.580 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.999 |
| `berzerk_mask9` | 0.445 | 0.000 | 0.502 | 0.000 | 0.044 | 0.000 | 0.000 | 0.008 | 0.000 | 0.000 | 0.000 |
| `mspacman_mask9` | 0.000 | 0.000 | 0.986 | 0.013 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `random_full18` | 0.111 | 0.114 | 0.108 | 0.106 | 0.113 | 0.112 | 0.113 | 0.111 | 0.113 | 0.056 | 0.501 |

ALE action shares (0-17, NOOP, FIRE, UP, RIGHT, LEFT, DOWN, UPRIGHT, UPLEFT, DOWNRIGHT, DOWNLEFT, UPFIRE, RIGHTFIRE, LEFTFIRE, DOWNFIRE, UPRIGHTFIRE, UPLEFTFIRE, DOWNRIGHTFIRE, DOWNLEFTFIRE):

- `berzerk_full18`: 0.000 0.001 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.102 0.316 0.000 0.580 0.000 0.000 0.000 0.000
- `berzerk_mask9`: 0.445 0.000 0.000 0.502 0.000 0.044 0.000 0.000 0.008 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000
- `mspacman_mask9`: 0.000 0.000 0.000 0.986 0.013 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000
- `random_full18`: 0.055 0.056 0.056 0.055 0.054 0.056 0.058 0.057 0.055 0.054 0.058 0.053 0.052 0.057 0.055 0.055 0.056 0.058

### Tokenizer reconstruction (MSE / pixel variance, mean over frames)

- `recon_ratio_seaquest` (load gate, < 0.1): 0.0121 over 64 frames (0 flat left out)
- uniform noise (load gate, > 0.5): 1.9745
- `recon_ratio_ms_pacman` (arm R's first episode): 1.3392 over 64 frames (0 flat left out; per-frame range 1.3250-1.3786)

### Task embedding rows (JOWA-150M)

- act_tokens table: pretraining rows' L2 norm 2.420 (1.829-3.147); rows of the 45 games never pretrained on, mean 0.554
  - Berzerk: norm 1.829, nearest pretraining row Seaquest (cosine 0.097), a pretraining game
  - MsPacman: norm 0.556, nearest pretraining row Seaquest (cosine 0.067)
- obs_tokens table: pretraining rows' L2 norm 1.295 (0.905-1.632); rows of the 45 games never pretrained on, mean 0.554
  - Berzerk: norm 1.144, nearest pretraining row TimePilot (cosine 0.108), a pretraining game
  - MsPacman: norm 0.536, nearest pretraining row StarGunner (cosine 0.059)

### Peak RSS (GiB, process tree, sampled every 2 s)

- gate_frames 0.01, gate 1.39, berzerk_full18 1.45, berzerk_mask9 1.00, mspacman_mask9 1.01, random_full18 0.11, recon_ms_pacman 0.92

## Checks

- `src/protocols.py --check` (load and compare): the protocol file loads with `gtharness.protocol` (sha1 `6856a0e1c65607e5cd81fc16ba90a7eed1a8671a`) and differs from `jowa2025-v2` at harness b2d8aa3 only in `games`, `action_set` and `episodes_per_seed` (`policy_seeds = [0]` is already the preset's); passed.
- src/checks/check_masks.py (Z3): B's and C's masks equal `atari-ms-pacman`'s minimal set [0, 2-9], A's and R's are 0-17, and the effect map is total on 0-17, onto the 9, two preimages each; passed.
- src/checks/check_random.py (Hypothesis, derandomized): `atari_random` returns only 0-17, repeats under one seed, and each action's share over 18,000 draws is within 0.01 of 1/18; passed.
- src/checks/check_bootstrap.py: the bootstrap's mean and difference intervals cover the known values of synthetic scores, and repeat under one seed; passed.
- Load gate (src/gate.py, full run only, before any arm): `recon_ratio_seaquest` 0.0121 < 0.1 and uniform noise 1.9745 > 0.5; passed.
- The harness's own `check_results` on each arm's output; passed for all four.

## Deviations from the plan

- Downloads: the shallow fetch of upstream JOWA 8cb02c5 was 131 MB, not "a few MB" (its tree commits `static/*.mp4`, 104 MB for one, and `fine_tuning_dataset.zip`, 29 MB), against the plan's 40 MB. The run stopped there; the user raised the cap to 300 MB (`budget_downloads_mb: 300`), and nothing else was downloaded.
- The JOWA arms play through `logged_jowa:LoggedJowaPolicy` (in `src/`), a subclass of `gthbaselines.jowa_policy:JowaPolicy` that only appends each ALE action to a log, because `gth evaluate` records no actions and the plan reports action shares. Its kwargs, policy id and play are JowaPolicy's.
- The first full attempt stopped at the load gate, before any arm: the gate protocol's frame cap (64 x frameskip) gave 63 acts, since the reset takes the first frame. The cap became 72 acts (f72ac3c); these results are from the rerun at that commit.
- The smoke plays 49 agent steps per arm, not 50, for the same reason.
- plan.md's Method places the protocol check at `src/checks/check_protocol.py`; it is `src/protocols.py --check`. The check is the one the plan describes.

## Figures

- none

## Reproduce

```sh
GTH_ROM_DIR=<ale-py 0.12.1 venv>/lib/python3.12/site-packages/ale_py/roms \
GTH_ALE_CORE=<harness fork ef6d7ff>/ale_libretro.dylib \
GTH_HARNESS_URL=<harness clone with b2d8aa3> \
GTHB_JOWA_URL=<clone of github.com/CJReinforce/JOWA with 8cb02c5> \
experiments/2026-11-29-jowa-mspacman-borrow/run.sh
```

Run `lib/gthbaselines/check.sh --setup` once first (offline, from the uv cache): without it, `run.sh` and `run.sh --smoke` fall back to a `python3.12` the Mac doesn't have and exit 127. The smoke (`run.sh --smoke`) takes about a minute.

Expected wall clock about 16 min on the M4 Mac's MPS (this run: 15.5 min), after the
offline setup. `GTHB_JOWA_URL` is optional: on the Mac the run's clone is at
`~/code/.supervisor/tmp/exp-jowa-mspacman-borrow/JOWA` (no download); without it, `check.sh`
fetches 8cb02c5 from GitHub (about 131 MB). The weights must already be in `~/.cache/jowa` (or
`$JOWA_WEIGHTS_DIR`); the run downloads none. `run.sh` refuses to run unless `HEAD:lib/gthbaselines`
is the pinned tree and the core's SHA-256 matches. Tolerances from plan.md:

- tolerance mean_score_berzerk_full18: 20%
- tolerance mean_score_berzerk_mask9: 20%
- tolerance mean_score_mspacman_mask9: 20%
- tolerance mean_score_random_full18: 20%
- tolerance diff_berzerk_mask9_vs_mspacman_mask9: 150
- tolerance diff_berzerk_full18_vs_mspacman_mask9: 150
- tolerance diff_berzerk_mask9_vs_berzerk_full18: 150
- tolerance diff_berzerk_full18_vs_random_full18: 150
- tolerance diff_berzerk_mask9_vs_random_full18: 150
- tolerance diff_mspacman_mask9_vs_random_full18: 150

A rerun reproduces when every decision rule's outcome is unchanged and each toleranced metric is
within its tolerance.

## Notes

- Context only, not a comparison under one protocol: cheng2025jointly#C18 reports 2016.7 for
  JOWA-150M on MsPacman after fine-tuning and with planning, with references random 307.3 and
  DQN 3085.6. On those references the arms' DQN-normalised scores are the table's last column;
  every arm is far below the fine-tuned figure (H3). (#C18's random reference, 307.3, is higher
  than this run's uniform random arm, 235.9, under different settings.)
- The intervals cover the evaluation's randomness for this one checkpoint and one policy seed
  (`seeds_are = "sampling_seeds"`), not training variance. Episodes are chained (one env seed, the
  next episode starts where the last ended), so an arm's 32 episodes aren't strictly independent;
  the bootstrap treats them as exchangeable.
- Arm C (MsPacman's own row) is nearly deterministic: it plays RIGHT 98.6% of the time and scores
  60-110. MsPacman's embedding rows have the untrained rows' norm (act table 0.556 against the
  untrained mean 0.554 and the pretraining rows' 1.83-3.15), which supports H1's premise that the
  row never got a gradient.
- Arm A plays a fire variant 99.9% of the time (Berzerk shoots with them);
  on Ms. Pac-Man they move like their directions, so A is in effect a policy over few directions (mostly
  DOWN 58.0%, RIGHT 31.6%, UP 10.2%). B, under the 9-action mask, plays NOOP 44.5% of the time instead, which may be why
  it scores lower than A, though R3 doesn't detect the difference.
- The frozen tokenizer doesn't reconstruct MsPacman: `recon_ratio_ms_pacman` is
  1.34, closer to uniform noise (1.97) than to Seaquest (0.012). The borrowed
  arms beat random despite that. MsPacman is outside the frames the VQ-VAE was trained on
  (cheng2025jointly#A5), and this measures how far.
- `peak_rss_gb` (1.45 GiB) misses short spikes: `/usr/bin/time -l` over the whole
  run gave a 2.08 GB maximum RSS for one process (about the same as a lone 49-step MPS probe of arm A), well
  under the 6 GB cap either way.
- R4 for `berzerk_mask9` is near its boundary (CI lower bound 1.6): a
  reproduction that doesn't repeat the episodes bit for bit could give "not distinguishable from
  random" within the 150-point tolerance.
- Worth running next: the same arms with JOWA's other pretraining rows (all 15, to see whether
  Berzerk is special or any trained row beats the untrained one); more episodes or env seeds to
  resolve R3; and fine-tuning only MsPacman's embedding row.
