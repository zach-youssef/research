# Do the released AdaWorld latent actions encode shmup actions within a game and transfer across shmups?: results

Experiment `2026-11-25-adaworld-shmup-latents`, run on 2026-11-28 at research `de524ee` (code id `inputs.src` `c4908a4`). Plan:
[plan.md](plan.md). Machine-readable results: [results.json](results.json).

## Verdicts

| Claim | Verdict | Evidence |
|---|---|---|
| gao2025adaworld#C3 | inconclusive | xgame_f1_adaworld 0.106, knn_xgame_action_acc_adaworld 0.174, within_f1_adaworld 0.312; criterion: supports if both cross-game metrics >= 0.40, contradicts if within >= 0.40 and either cross-game metric < 0.25 (chance about 0.167) |
| jiang2026olaf#C4 | inconclusive | proto_offdiag_cos_adaworld 0.917, proto_match_acc_adaworld 0.181; the criterion maps this to 'supports', recorded as inconclusive by the plan's cap (released Retro-pretrained checkpoint on Atari sprite controls, not the MiraData retrain on MIND camera controls: assumptions A1 and A5 broken on purpose) |

## Metrics

Criterion metrics first, then the comparison across feature sets (rows: feature set; every value is in `results.json`), then all metrics.

| Metric | Value | Unit | n | CI |
|---|---|---|---|---|
| within_f1_adaworld | 0.3119 | 1 | 8000 | [0.2975, 0.3242] at 0.95 |
| xgame_f1_adaworld | 0.1058 | 1 | 8000 | [0.1022, 0.1089] at 0.95 |
| knn_xgame_action_acc_adaworld | 0.1744 | 1 | 8000 | [0.1672, 0.1815] at 0.95 |
| proto_offdiag_cos_adaworld | 0.9167 | 1 | 72 | [0.7372, 0.9609] at 0.95 |
| proto_match_acc_adaworld | 0.1806 | 1 | 72 | [0.1389, 0.2361] at 0.95 |

| Feature set | within_f1 | xgame_f1 | logo_f1 | within_move_f1 | xgame_move_f1 | within_fire_f1 | xgame_fire_f1 | knn_xgame_action_acc | knn_game_acc | within_f1_shuffled |
|---|---|---|---|---|---|---|---|---|---|---|
| AdaWorld z_mu | 0.3119 | 0.1058 | 0.1516 | 0.6086 | 0.2523 | 0.5070 | 0.4018 | 0.1744 | 1.0000 | 0.1669 |
| AdaWorld z_mu (centre crop) | 0.2954 | 0.1118 |  |  |  |  |  | 0.1800 | 0.9699 |  |
| Wan2.1 VAE diff | 0.3492 | 0.2055 | 0.2143 | 0.6997 | 0.3989 | 0.5335 | 0.5011 | 0.1675 | 0.6284 | 0.1508 |
| Pixel diff | 0.2842 | 0.1858 | 0.2146 | 0.5688 | 0.3740 | 0.5112 | 0.5035 | 0.1848 | 0.5180 | 0.1650 |

<details><summary>All metrics</summary>

| Metric | Value | Unit | n | CI |
|---|---|---|---|---|
| episodes_ended_early | 0.0000 | 1 | 120 |  |
| knn_game_acc_adaworld | 1.0000 | 1 | 8000 | [1.0000, 1.0000] at 0.95 |
| knn_game_acc_adaworld_crop | 0.9699 | 1 | 8000 | [0.9659, 0.9739] at 0.95 |
| knn_game_acc_pixdiff | 0.5180 | 1 | 8000 | [0.5000, 0.5350] at 0.95 |
| knn_game_acc_wanvae | 0.6284 | 1 | 8000 | [0.6126, 0.6424] at 0.95 |
| knn_xgame_action_acc_adaworld | 0.1744 | 1 | 8000 | [0.1672, 0.1815] at 0.95 |
| knn_xgame_action_acc_adaworld_crop | 0.1800 | 1 | 8000 | [0.1726, 0.1879] at 0.95 |
| knn_xgame_action_acc_pixdiff | 0.1848 | 1 | 8000 | [0.1749, 0.1943] at 0.95 |
| knn_xgame_action_acc_wanvae | 0.1675 | 1 | 8000 | [0.1607, 0.1743] at 0.95 |
| lam_recon_psnr_gain | -0.0719 | dB | 256 |  |
| lam_sd5_add_psnr_cost | 2.2040 | dB | 256 |  |
| lam_sd5_replace_psnr_cost | 2.9281 | dB | 256 |  |
| logo_f1_adaworld | 0.1516 | 1 | 8000 | [0.1458, 0.1569] at 0.95 |
| logo_f1_pixdiff | 0.2146 | 1 | 8000 | [0.2053, 0.2238] at 0.95 |
| logo_f1_wanvae | 0.2143 | 1 | 8000 | [0.2038, 0.2241] at 0.95 |
| proto_centred_diag_cos_adaworld | -0.0165 | 1 | 72 | [-0.0965, 0.0929] at 0.95 |
| proto_centred_diag_cos_pixdiff | 0.0663 | 1 | 72 | [0.0247, 0.0663] at 0.95 |
| proto_centred_diag_cos_wanvae | 0.1389 | 1 | 72 | [0.0710, 0.1368] at 0.95 |
| proto_centred_match_acc_adaworld | 0.2500 | 1 | 72 | [0.1528, 0.3056] at 0.95 |
| proto_centred_match_acc_pixdiff | 0.2083 | 1 | 72 | [0.1250, 0.3194] at 0.95 |
| proto_centred_match_acc_wanvae | 0.3056 | 1 | 72 | [0.1944, 0.3611] at 0.95 |
| proto_centred_offdiag_cos_adaworld | 0.0026 | 1 | 72 | [-0.0196, 0.0230] at 0.95 |
| proto_centred_offdiag_cos_pixdiff | -0.0128 | 1 | 72 | [-0.0132, -0.0048] at 0.95 |
| proto_centred_offdiag_cos_wanvae | -0.0265 | 1 | 72 | [-0.0271, -0.0139] at 0.95 |
| proto_diag_cos_adaworld | 0.9174 | 1 | 72 | [0.7369, 0.9619] at 0.95 |
| proto_diag_cos_pixdiff | 0.0705 | 1 | 72 | [0.0282, 0.0681] at 0.95 |
| proto_diag_cos_wanvae | 0.1470 | 1 | 72 | [0.0776, 0.1408] at 0.95 |
| proto_match_acc_adaworld | 0.1806 | 1 | 72 | [0.1389, 0.2361] at 0.95 |
| proto_match_acc_pixdiff | 0.2500 | 1 | 72 | [0.1524, 0.3333] at 0.95 |
| proto_match_acc_wanvae | 0.3333 | 1 | 72 | [0.2083, 0.4028] at 0.95 |
| proto_offdiag_cos_adaworld | 0.9167 | 1 | 72 | [0.7372, 0.9609] at 0.95 |
| proto_offdiag_cos_pixdiff | -0.0106 | 1 | 72 | [-0.0120, -0.0023] at 0.95 |
| proto_offdiag_cos_wanvae | -0.0189 | 1 | 72 | [-0.0225, -0.0068] at 0.95 |
| within_f1_adaworld | 0.3119 | 1 | 8000 | [0.2975, 0.3242] at 0.95 |
| within_f1_adaworld_crop | 0.2954 | 1 | 8000 | [0.2806, 0.3086] at 0.95 |
| within_f1_adaworld_shuffled | 0.1669 | 1 | 8000 | [0.1579, 0.1747] at 0.95 |
| within_f1_pixdiff | 0.2842 | 1 | 8000 | [0.2731, 0.2951] at 0.95 |
| within_f1_pixdiff_shuffled | 0.1650 | 1 | 8000 | [0.1562, 0.1739] at 0.95 |
| within_f1_wanvae | 0.3492 | 1 | 8000 | [0.3347, 0.3640] at 0.95 |
| within_f1_wanvae_shuffled | 0.1508 | 1 | 8000 | [0.1435, 0.1582] at 0.95 |
| within_fire_f1_adaworld | 0.5070 | 1 | 8000 | [0.4938, 0.5201] at 0.95 |
| within_fire_f1_pixdiff | 0.5112 | 1 | 8000 | [0.5008, 0.5215] at 0.95 |
| within_fire_f1_wanvae | 0.5335 | 1 | 8000 | [0.5224, 0.5447] at 0.95 |
| within_move_f1_adaworld | 0.6086 | 1 | 8000 | [0.5888, 0.6295] at 0.95 |
| within_move_f1_pixdiff | 0.5688 | 1 | 8000 | [0.5529, 0.5837] at 0.95 |
| within_move_f1_wanvae | 0.6997 | 1 | 8000 | [0.6792, 0.7187] at 0.95 |
| xgame_f1_adaworld | 0.1058 | 1 | 8000 | [0.1022, 0.1089] at 0.95 |
| xgame_f1_adaworld_crop | 0.1118 | 1 | 8000 | [0.1087, 0.1142] at 0.95 |
| xgame_f1_adaworld_crop_to_galaxian | 0.0747 | 1 | 8000 | [0.0704, 0.0778] at 0.95 |
| xgame_f1_adaworld_to_galaxian | 0.1065 | 1 | 8000 | [0.1001, 0.1126] at 0.95 |
| xgame_f1_pixdiff | 0.1858 | 1 | 8000 | [0.1815, 0.1899] at 0.95 |
| xgame_f1_pixdiff_to_galaxian | 0.2055 | 1 | 8000 | [0.1986, 0.2125] at 0.95 |
| xgame_f1_wanvae | 0.2055 | 1 | 8000 | [0.1997, 0.2114] at 0.95 |
| xgame_f1_wanvae_to_galaxian | 0.2172 | 1 | 8000 | [0.2038, 0.2305] at 0.95 |
| xgame_fire_f1_adaworld | 0.4018 | 1 | 8000 | [0.3956, 0.4069] at 0.95 |
| xgame_fire_f1_adaworld_to_galaxian | 0.3795 | 1 | 8000 | [0.3730, 0.3854] at 0.95 |
| xgame_fire_f1_pixdiff | 0.5035 | 1 | 8000 | [0.4981, 0.5086] at 0.95 |
| xgame_fire_f1_pixdiff_to_galaxian | 0.5005 | 1 | 8000 | [0.4876, 0.5131] at 0.95 |
| xgame_fire_f1_wanvae | 0.5011 | 1 | 8000 | [0.4952, 0.5068] at 0.95 |
| xgame_fire_f1_wanvae_to_galaxian | 0.4957 | 1 | 8000 | [0.4852, 0.5070] at 0.95 |
| xgame_move_f1_adaworld | 0.2523 | 1 | 8000 | [0.2469, 0.2579] at 0.95 |
| xgame_move_f1_adaworld_to_galaxian | 0.2669 | 1 | 8000 | [0.2583, 0.2756] at 0.95 |
| xgame_move_f1_pixdiff | 0.3740 | 1 | 8000 | [0.3669, 0.3815] at 0.95 |
| xgame_move_f1_pixdiff_to_galaxian | 0.4226 | 1 | 8000 | [0.4002, 0.4453] at 0.95 |
| xgame_move_f1_wanvae | 0.3989 | 1 | 8000 | [0.3893, 0.4078] at 0.95 |
| xgame_move_f1_wanvae_to_galaxian | 0.4190 | 1 | 8000 | [0.3955, 0.4418] at 0.95 |

</details>

Per-pair cross-game macro-F1 (train -> test) for AdaWorld:

| Pair | macro-F1 |
|---|---|
| SpaceInvaders->SpaceInvaders | 0.2785 |
| SpaceInvaders->DemonAttack | 0.0960 |
| SpaceInvaders->Phoenix | 0.0844 |
| SpaceInvaders->Galaxian | 0.0987 |
| DemonAttack->SpaceInvaders | 0.0762 |
| DemonAttack->DemonAttack | 0.3228 |
| DemonAttack->Phoenix | 0.1466 |
| DemonAttack->Galaxian | 0.0837 |
| Phoenix->SpaceInvaders | 0.0634 |
| Phoenix->DemonAttack | 0.1630 |
| Phoenix->Phoenix | 0.2505 |
| Phoenix->Galaxian | 0.1372 |
| Galaxian->SpaceInvaders | 0.0884 |
| Galaxian->DemonAttack | 0.0782 |
| Galaxian->Phoenix | 0.1544 |
| Galaxian->Galaxian | 0.3958 |

## Checks

- src/checks/probe_vs_sklearn.py (reference comparison): PyTorch L-BFGS multinomial L2 probe vs scikit-learn LogisticRegression (lbfgs, C = 1/(lam n)) on seeded synthetic data, predicted probabilities; max abs probability difference 1.5e-04 over 12 fits (float64 and float32), tolerance 0.001
- src/checks/metrics_props.py (property-based, Hypothesis): macro-F1 equals scikit-learn's; kNN predictions invariant to reference order; proto_match_acc 1 for identical orthogonal prototypes and 0 for a cyclic permutation; bootstrap interval contains the estimate; 4 properties, 200 examples each, all passed
- src/checks/action_map_z3.py (Z3): per game, the sampled ALE actions -> 6 shared labels map is total and injective, and label = 3*fire + move agrees with the ALE action names; 4 games (SpaceInvaders, DemonAttack, Phoenix, Galaxian): total, injective, movement x fire consistent
- src/checks/adaworld_port.py (equivalence): on a small randomly initialised model, lam_z_mu equals LatentActionModel.encode()['z_mu'] exactly (within 1e-5 when split into batches); preprocessing equals AdaWorld's dataset.py recipe clamped to [0, 1], with shape (B, 2, 256, 256, 3); the config matches lam.yaml; z_mu identical (max diff 0) on 4 pairs in one batch, 2e-07 with split batches; crop preprocessing identical to AdaWorld's recipe clamped to [0, 1] (recipe overshoot on random frames 0.24), shapes (B, 2, 256, 256, 3), values in [0, 1], config = lam.yaml

## Deviations from the plan

- Tier 1: the load sanity gate follows plan.md amendment 1 (approved by the user): replacing every latent with 5 * sd(z_mu) must cost more than 1 dB PSNR (`lam_sd5_replace_psnr_cost`); the original shuffle gate (`lam_recon_psnr_gain` > 0) failed at 7f22c4e and is now informational, as is `lam_sd5_add_psnr_cost`. The ALE episodes were played on the Mac by `run.sh --generate` with the one shared ale-py 0.12.1 install (its wheel ships the ROMs, so it is in no venv here) and read back from `.npz` files on TheaterPC (SHA-256 in `details.frames`); episodes, seeds and settings are the plan's. The correctness check `adaworld_port` also compares `z_mu` computed in split batches (equal within 1e-5, float summation order), beyond the plan's single-batch exact comparison.
- requirements.txt no longer pins `cloudpickle` (a hard dependency of joblib) or `colorama` (Windows only) since 55949f4: uv resolves them freely, so the header's "full resolution pinned" is not exact for those two. The recorded versions are in `env.packages` (cloudpickle 3.1.3 in both runs). They only serve joblib/scikit-learn here and don't affect the numbers; the pin comes back with the next code change (re-adding it now would change `inputs` and force a 48-min rerun).
- Wall clock: the TheaterPC run took about 180 min against its 100-min share (under the 2x cap; the supervisor approved the rerun), plus about 50 min for the reproduction, so about 230 min in total against `budget_wall_min: 200`.
- Tier 2 (only if run): episode seeds are s = 1000 * (10 + g) + e instead of 1000 * g + e, so they never coincide with tier 1's seeds.

## Figures

- ![Within-game and cross-game macro-F1 per feature set, 95% bootstrap intervals](figures/f1_by_feature.png)
- ![Cosine similarity of AdaWorld per-(game, action) prototypes](figures/proto_cos_adaworld.png)
- ![PCA of AdaWorld test latents, colour = action, marker = game](figures/pca_adaworld.png)

## Reproduce

```sh
experiments/2026-11-25-adaworld-shmup-latents/run.sh
```

Expected wall clock about 50 min on TheaterPC's RTX 3080 with warm caches (this run: 48 min on NVIDIA GeForce RTX 3080, 621.01 (torch 2.10.0+cu128, CUDA 12.8)), plus about 1 min on the Mac. Two machines, because ale-py (whose wheel ships the Atari ROMs) is installed only once, on the Mac, and never into this experiment's venvs:

1. On the Mac, at the same commit, play the episodes: `ALE_PY_SITE=<site-packages of the shared ale-py 0.12.1 install> experiments/2026-11-25-adaworld-shmup-latents/run.sh --generate` (about 30 s; writes `runs/2026-11-25-adaworld-shmup-latents/frames/*.npz`, 16 MB, fingerprinted with the commit's `inputs`).
2. Copy those four files to the same path in the TheaterPC clone (scp). They are ROM-derived: never commit or upload them.
3. On TheaterPC, under Git Bash, with `UV`, `PYTHON_BASE`, `UV_CACHE_DIR` and `HF_HOME` set as in plan.md "Compute", run the command above. It refuses frames whose `inputs` differ from the checkout's. The first run also builds the venv and downloads about 2.4 GB of weights into `HF_HOME`.

The full run is deterministic: this run and the one at 55949f4, which failed afterwards while writing this file, gave bit-identical values for all metrics.

Tolerances from plan.md's success criteria:

- tolerance within_f1_adaworld: 0.02
- tolerance xgame_f1_adaworld: 0.02
- tolerance knn_xgame_action_acc_adaworld: 0.02
- tolerance proto_offdiag_cos_adaworld: 0.02
- tolerance proto_match_acc_adaworld: 0.03

A rerun reproduces when every criterion's verdict is unchanged and each toleranced metric is within its tolerance.

## Notes

- C3: the AdaWorld latents carry within-game action information (within_f1_adaworld 0.312 against 0.167 with shuffled labels; movement 0.609, fire 0.507), but below the plan's 0.40, and nearly none of it transfers across games (xgame_f1_adaworld 0.106, knn_xgame_action_acc_adaworld 0.174; chance about 0.167). Both cross-game metrics are below 0.25, but within-game is under 0.40, so the criterion gives inconclusive rather than contradicts.
- The latents identify the game, not the action: knn_game_acc_adaworld 1.000 (pixel diff 0.518, Wan VAE 0.628). The simple baselines transfer better than AdaWorld (xgame_f1 pixel diff 0.186, Wan VAE 0.205). The centre crop doesn't change this (xgame_f1_adaworld_crop 0.112).
- C4: raw prototypes are almost collinear (proto_offdiag_cos_adaworld 0.917, diagonal 0.917), which is what the criterion maps to 'supports' (capped at inconclusive). After centring per game the structure is gone (proto_centred_offdiag_cos_adaworld 0.003, proto_centred_match_acc_adaworld 0.250). The high raw cosine is therefore a shared offset, not a shared action code.
- Load gate (amendment 1): replacing the latents costs 2.928 dB, so the decoder uses them; shuffling them across pairs costs nothing (-0.072 dB), so on these Atari frames the latent says little about the specific transition. The Airstriker control in plan.md shows the port responds to motion, so this is a property of the frames, not a port bug.
- Next: tier 2 (Thunder Force III, Gradius, Truxton; the plan's optional tier) on 16-bit shmups closer to AdaWorld's Retro pretraining; a per-game linear probe on centred latents; a fine-tuned or MiraData-retrained LAM, for C4's stated conditions.
- The 95% intervals of three informational prototype metrics (proto_diag_cos_pixdiff, proto_diag_cos_wanvae, proto_centred_diag_cos_wanvae) exclude their own point estimates. Resampling episodes with replacement leaves fewer distinct episodes, so the bootstrapped prototypes are noisier and their cosines shrink: the percentile interval is biased low for prototype cosines. Read those intervals as indicative only. No verdict depends on them (C4's criterion metric has an interval that contains its estimate). A bias-corrected (BCa) or basic interval is a follow-up.
- Limitations of the checks: the `adaworld_port` z_mu comparison is close to a tautology (`lam_z_mu` wraps `model.encode`, so it tests only batching and autocast; the crop-preprocessing comparison is the real check). `lam_recon_psnr` reimplements `LatentActionModel.forward` for the amendment 1 gate and no check compares the two; the reviewer read both and they match. A later change should assert, on the small random model, that `lam_recon_psnr(model, v)` equals the PSNR from `model.forward({"videos": v})["recon"]`.
