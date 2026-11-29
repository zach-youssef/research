---
id: 2026-11-25-adaworld-shmup-latents
title: Do the released AdaWorld latent actions encode shmup actions within a game and transfer across shmups?
claims: [gao2025adaworld#C3, jiang2026olaf#C4]
assumptions: [gao2025adaworld#A1, gao2025adaworld#A2, gao2025adaworld#A9, gao2025adaworld#A10, jiang2026olaf#A1, jiang2026olaf#A2, jiang2026olaf#A5, jiang2026olaf#A6]
status: approved
gpu: yes
budget_wall_min: 200
budget_downloads_mb: 3500
ci_smoke: false
approved: user 2026-11-25
---

# Do the released AdaWorld latent actions encode shmup actions within a game and transfer across shmups?

## Hypothesis

AdaWorld's latent action encoder is trained to put the dominant change between two frames into
a 32-d latent, and the paper reports that the same actions cluster together across environments
(gao2025adaworld#C3, a UMAP of Habitat, Minecraft and DMLab). Olaf-World reports the opposite
tendency for an AdaWorld-style model: per-action prototypes are similar across domains whatever
the action, so they are not diagonal-dominant (jiang2026olaf#C4). That AdaWorld was retrained by
the Olaf authors on MiraData and probed on two MIND viewpoints; it is **not** the released
checkpoint tested here. The abstract of "Decodable, Not Transferable" (NeurIPS 2026, not in the
KB) reports weak linear separability of AdaWorld latents across 193 Retro games and the strongest
within-game signal from a generic video tokenizer.

Shoot-'em-ups are a clean case: fixed shooters share one control scheme (move left or right,
fire), so the same action has the same meaning across games while sprites, enemies and colours
differ. We expect the released `lam.ckpt` to decode the action well within a game (the player's
sprite moving is a visible change), but less well across games, and we test whether same-action
latents line up across four Atari fixed shooters, against two baselines (a generic pretrained
video VAE's frame-difference features, and raw pixel differences as a floor).

## Success criteria

Metrics are on the primary preprocessing (full frame resized to 256 × 256, below), the 6-class
shared action label, and the held-out test episodes. Chance macro-F1 and kNN accuracy are about
0.167 (balanced classes).

- gao2025adaworld#C3: supports if xgame_f1_adaworld >= 0.40 and knn_xgame_action_acc_adaworld >= 0.40; contradicts if within_f1_adaworld >= 0.40 and (xgame_f1_adaworld < 0.25 or knn_xgame_action_acc_adaworld < 0.25); otherwise inconclusive.
- jiang2026olaf#C4: supports if proto_offdiag_cos_adaworld >= 0.50 and proto_match_acc_adaworld <= 0.50; contradicts if proto_offdiag_cos_adaworld < 0.30 and proto_match_acc_adaworld >= 0.80; otherwise inconclusive. (Capped: the claim is about a MiraData-retrained AdaWorld on MIND camera controls, and this setup breaks its assumptions A1 and A5 on purpose, so the recorded verdict is `inconclusive` whichever way it falls; the outcome the criterion maps to is stated in the verdict's evidence.)
- tolerance within_f1_adaworld: 0.02
- tolerance xgame_f1_adaworld: 0.02
- tolerance knn_xgame_action_acc_adaworld: 0.02
- tolerance proto_offdiag_cos_adaworld: 0.02
- tolerance proto_match_acc_adaworld: 0.03

The guard `within_f1_adaworld >= 0.40` in the contradicts branch keeps a latent that doesn't
encode the action at all (for instance because enemies, not the player, dominate the frame
change: gao2025adaworld#A10) from counting as a failure to transfer. The tolerances allow for
fp16 non-determinism on the GPU; the data are deterministic given the seeds. `proto_match_acc`
is a mean over 72 items, so 0.03 is about two items.

Metric definitions:
- `within_f1_adaworld`: for each game, a linear probe trained on that game's 20 training
  episodes and scored (macro-F1, 6 classes) on its 10 test episodes; mean over the 4 games.
- `xgame_f1_adaworld`: for each ordered pair (A, B) of different games, a probe trained on A's
  training episodes and scored on B's test episodes; mean over the 12 pairs.
- `knn_xgame_action_acc_adaworld`: for each test transition of game g, the k = 10 nearest test
  transitions of the other three games (Euclidean, features standardised over the pooled test
  set); accuracy of their majority action (ties go to the nearest) against the true action; mean
  over the 4 games. The clustering measure in the spirit of C3's UMAP, without UMAP's
  stochasticity.
- `proto_offdiag_cos_adaworld`, `proto_match_acc_adaworld`: per game and action, the prototype
  is the mean `z_mu` over all 30 episodes (as Olaf-World's class prototypes). For each ordered
  pair of different games, the 6 × 6 cosine matrix between their prototypes (raw, not centred,
  as Olaf-World's Fig. 5); `proto_offdiag_cos` is the mean of the off-diagonal entries over the
  12 pairs, `proto_match_acc` the fraction of (pair, action) whose most similar prototype in the
  other game is the same action (chance 1/6).

Every metric gets a 95% bootstrap interval (1000 resamples of test episodes, stratified by game,
probes not refitted; prototypes resampled over all episodes), reported in `results.json` `ci`.

## Method

**Tier 1 (default, ROM-free, runs without waiting on anything).**

- **Games.** Four Atari 2600 fixed shooters from `ale-py` (which ships the ROMs): Space
  Invaders, Demon Attack, Phoenix and Galaxian. Each has NOOP, FIRE, LEFT, RIGHT, LEFTFIRE and
  RIGHTFIRE in its minimal action set (ALE `src/ale/games/supported/*.cpp`); Phoenix's DOWN
  (shield) actions are never sampled. Space Invaders, Demon Attack and Phoenix are integrated in
  gym-retro, from whose ROM list AdaWorld drew its 1000 Retro games (`sample_retro.py`), so they
  were probably in its pretraining data; Galaxian is not in gym-retro, so it is the one game
  certainly unseen (pairs with Galaxian as the test game are also reported separately, as
  `xgame_f1_adaworld_to_galaxian`). Beam Rider (lane-snapping movement) is left for a follow-up.
- **Shared labels.** 6 classes: {none, left, right} × {no fire, fire}, mapped from ALE action
  meanings (the mapping is checked, below). Informational factorised labels: movement (3 classes)
  and fire (2 classes), each with its own probe.
- **Data.** Gymnasium `ALE/<Game>-v5` with `frameskip=4`, `repeat_action_probability=0.0`
  (exact labels, no sticky actions), `full_action_space=False`, RGB 210 × 160 observations. The
  4-frame gap matches AdaWorld's Retro sampling (`frame_skip = 4` at 60 Hz in `lam/lam/dataset.py`),
  and the action is held for the whole gap, so each pair (f_t, f_t+1) carries exactly one action.
  Policy: uniform random over the 6 shared actions, i.i.d. per step (AdaWorld used biased random
  per-frame presses: gao2025adaworld#A1; uniform keeps classes balanced and independent of the
  state). Each episode: reset with seed s, a random 0–30 NOOP steps (not recorded), then 200
  recorded steps, ending early at game over (reported). 30 episodes per game, seeds
  s = 1000·g + e (g the game index 0–3, e the episode 0–29), also seeding the policy's
  `numpy.random.Generator`. Episodes 0–19 train, 20–29 test. About 6000 transitions per game,
  24000 in total.
- **Preprocessing.** AdaWorld's encoder takes two frames, channel-last, values in [0, 1],
  256 × 256 (`lam.yaml`, `dataset.py`). AdaWorld centre-cropped Retro frames to a square before
  resizing; for Atari's 210 × 160 that keeps rows 25–184 and cuts off or clips the player's ship
  at the bottom of these games. Primary: the full frame resized to 256 × 256 (bicubic, aspect not
  kept), so the player is always visible. Secondary, informational: AdaWorld's centre crop
  (`within_f1_adaworld_crop`, `xgame_f1_adaworld_crop`, `knn_xgame_action_acc_adaworld_crop`).
- **AdaWorld features.** `lam.ckpt` from `Little-Podi/AdaWorld` on Hugging Face (1899 MB,
  Apache-2.0). The model code, `lam/lam/modules/{__init__,lam,blocks,embeddings}.py` from
  github.com/Little-Podi/AdaWorld at commit `fe3701e607d025376b54aad28d04121f592ddbb3`
  (Apache-2.0), is vendored into `src/vendor/adaworld/` with its LICENSE, so `inputs` fingerprints
  it; the Lightning wrapper isn't needed. Config from `lam/config/lam.yaml`: model dim 1024,
  latent 32, patch 16, 16 + 16 blocks, 16 heads. The checkpoint is loaded with
  `torch.load(weights_only=True)`, allowing only the specific non-tensor globals its error names
  if needed; never `weights_only=False`. Feature: the posterior mean `z_mu` (32-d) in eval mode,
  CUDA fp16 autocast (the model was trained in 16-mixed). Load sanity in the full run: on 256
  test pairs, the decoder's reconstruction PSNR with each pair's own latent must beat that with
  latents shuffled across pairs (`lam_recon_psnr_gain` > 0 dB), or the run stops.
- **Amendment 1 (2026-11-25, approved by the user on 2026-11-25: "Control, then new gate").**
  The shuffle gate above stopped the full run at 7f22c4e (`lam_recon_psnr_gain` −0.072 dB on
  256 pairs): the latents barely vary between Atari pairs, so a shuffle swaps nearly equal
  vectors, which is latent collapse on these frames rather than a broken load (positive control
  below). The gate is now: on the same 256 test pairs, replacing every pair's latent with the
  vector 5·sd(`z_mu`) per dimension (sd over those pairs) must cost more than 1 dB of the
  decoder's frame t+1 PSNR (`lam_sd5_replace_psnr_cost` > 1 dB), or the run stops.
  `lam_recon_psnr_gain` and `lam_sd5_add_psnr_cost` (`z_mu` + 5·sd) are recorded as
  informational metrics, named by no criterion. Nothing else changes: hypothesis, claims,
  criteria, tolerances and metrics are as approved.
- **Positive control (exploratory, run before amendment 1; not a result).**
  `src/diagnostics/control.py` ran on TheaterPC's CPU from the 7f22c4e clone (35 min, the
  released `lam.ckpt`, sha256 `2c9fdb41…`), on Airstriker-Genesis, the shmup ROM bundled with
  stable-retro and close to AdaWorld's Retro data (2 episodes × 50 pairs, seeds 21000 and
  21001, frames from `tier2/generate.py`). Outcome:

  | Airstriker, 100 pairs | full | crop |
  |---|---|---|
  | PSNR own / shuffled latent (dB) | 26.04 / 25.37 | 28.42 / 25.38 |
  | shuffle gain (dB) | +0.67 | +3.04 |
  | copy frame t as the prediction (dB) | 26.28 | 24.94 |
  | 5·sd-replace cost / 5·sd-add cost (dB) | 19.9 / 13.6 | 23.4 / 23.0 |
  | `z_mu` sd per dimension | 0.047 | 0.058 |
  | shuffle gain with RGB → BGR (dB) | +0.05 | +0.90 |

  8-pixel shift probe (8 real frames, each shifted up, down, left and right; leave-one-frame-out
  nearest-centroid direction accuracy, chance 0.25): the released LAM scores 0.94 and 0.97
  (Airstriker full and crop) and 1.00, 0.94, 1.00, 1.00 (Space Invaders, Demon Attack, Phoenix,
  Galaxian, full frame), with between/within-direction distance ratios of 4.4 to 75; an untrained
  LAM of the same config scores 0.69 and 0.84, ratio about 1.4. Reading: in AdaWorld's own
  domain and preprocessing the latent carries the pair-specific change (+3 dB shuffle gain), the
  trained channel order is the one we use (BGR loses most of the gain), and the encoder separates
  motion directions on Atari frames too, so the port is right; the near-collapse on Atari random
  play is a property of those frames.
- **Frame generation on the Mac (2026-11-28; execution only, no change to what is measured).**
  The `ale-py` wheel ships the Atari ROMs, and the user's rule is one shared install of it
  outside the experiment, never one per venv. So `ale-py` is no longer in `requirements.txt`:
  `./run.sh --generate` builds a small venv from `src/requirements-generate.txt` and imports
  `ale_py` 0.12.1 (the version checked at import) from the site-packages directory named by
  `ALE_PY_SITE`, writes each game's frames, labels, seeds and ALE action meanings to
  `runs/<id>/frames/<Game>.npz` with the code's `inputs` fingerprint, and these are copied to
  the TheaterPC clone. The full run refuses frames whose fingerprint differs from its own, records
  each file's SHA-256, and runs the Z3 action-map check on the stored meanings. Episodes, seeds,
  policy and environment settings are unchanged.
- **Baseline: generic video tokenizer.** The Wan2.1 video VAE (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`,
  `vae/`, 508 MB, Apache-2.0, via `diffusers.AutoencoderKLWan`): a causal 3D VAE (8× spatial,
  4× temporal) used by an open video model, small enough to run quickly, openly licensed, and
  loaded through a maintained library. Chosen over Cosmos tokenizers (NVIDIA Open Model License,
  not OSI) and image-only VAEs (SD-VAE): the abstract's strong baseline was a video tokenizer.
  Each frame is encoded as a one-frame clip (the causal VAE encodes a first frame on its own), so
  it sees exactly the two frames AdaWorld sees; feature = posterior mean of f_t+1 minus that of
  f_t (16 × 32 × 32), 2 × 2 average-pooled to 4096-d. Same 256 × 256 frames, fp32.
- **Floor: raw pixel difference.** Both frames greyscale, area-resized to 64 × 64, difference
  flattened (4096-d).
- **Probe.** Multinomial logistic regression with L2 penalty, features standardised with the
  training set's mean and standard deviation, fitted full-batch with L-BFGS in PyTorch on the GPU
  (max 500 iterations). The penalty is chosen from {1e-4, 1e-3, 1e-2, 1e-1, 1} by 3-fold
  cross-validation grouped by episode on the training set only, by macro-F1 (a cross-game probe
  never sees the test game). Same protocol for all three feature sets. Informational:
  `logo_f1_*` (train on three games, test on the fourth), a shuffled-label control
  (`within_f1_*_shuffled`, expected near chance), and `knn_game_acc_*` (kNN predicting the game,
  to show whether latents cluster by game rather than by action).
- **Metrics recorded.** The criterion metrics above for AdaWorld; the same metrics with suffixes
  `_wanvae` and `_pixdiff` for the baselines; the movement and fire factorised F1s; the crop
  variant; `proto_diag_cos_adaworld` and the game-mean-centred prototype metrics; per-game and
  per-pair tables; `lam_recon_psnr_gain`; episodes ended early.
- **Figures** (from the run, PNG, under 500 KB each): within/cross-game macro-F1 per feature set
  with bootstrap intervals; the AdaWorld prototype cosine matrices (4 × 4 game blocks of 6 × 6);
  a 2-D PCA of AdaWorld latents coloured by action, marker by game.
- **Seeds.** Episode and policy seeds s = 1000·g + e above; probe cross-validation folds,
  kNN tie-breaking and bootstrap from seed 0; `torch.manual_seed(0)`. `results.json` `seeds`
  lists the 120 episode seeds and 0.
- **Repetitions.** One data set of 120 episodes; uncertainty from the episode bootstrap. Probe
  fits are deterministic given the data.

**How the setup meets the assumptions.**
- gao2025adaworld#A1 (random-policy game data): met in kind; random play, though uniform per
  step rather than AdaWorld's biased per-frame presses.
- gao2025adaworld#A2 (the pretraining corpus): met; the released encoder is the one pretrained on
  it. Three of the four games were probably in it (above), which makes support easier and a
  failure to transfer stronger evidence.
- gao2025adaworld#A9 (two consecutive frames): met, at AdaWorld's Retro frame gap.
- gao2025adaworld#A10 (the agent's action drives the dominant change): at risk by design. In
  fixed shooters the player's ship is a small sprite while enemies, bullets and explosions also
  move. That is part of what the experiment asks; the criterion's within-game guard keeps it
  from being read as a transfer failure, and the factorised F1s show whether movement or fire is
  what's decodable.
- jiang2026olaf#A1 (MiraData-retrained model, MIND subsets): broken on purpose. The question is
  whether the released Retro-pretrained checkpoint behaves like Olaf-World's retrained baseline;
  hence the `inconclusive` cap on jiang2026olaf#C4.
- jiang2026olaf#A2 (a shared label space across domains): met with a 6-action space shared by
  the four games.
- jiang2026olaf#A5 (camera or locomotion controls): broken; the actions move a sprite and fire.
- jiang2026olaf#A6 (latent 32, β = 2×10⁻⁴): met by the released checkpoint (`lam.yaml`); the
  16-frame clip window doesn't apply to AdaWorld's two-frame encoder.

**Correctness checks** (`src/checks/`, run first in the full and smoke modes):
- `probe_vs_sklearn` (reference comparison): the PyTorch L-BFGS probe against scikit-learn's
  `LogisticRegression` (multinomial, matched L2 scaling, float64) on seeded synthetic data;
  max absolute difference of predicted probabilities < 1e-3.
- `metrics_props` (Hypothesis, `derandomize=True`): macro-F1 equals scikit-learn's
  `f1_score(average="macro")`; kNN accuracy is invariant to the order of the reference set;
  `proto_match_acc` is 1 when every game's prototypes are the same orthogonal vectors and 0 when
  one game's are a cyclic permutation of another's; the bootstrap interval contains the point estimate.
- `action_map_z3` (Z3): for each game, the map from the sampled ALE actions to the 6 shared
  labels is total and injective, and decomposes into movement × fire consistently.
- `adaworld_port` (equivalence): on a small randomly initialised model with the vendored code,
  the feature extractor's `z_mu` equals `LatentActionModel.encode(...)["z_mu"]` exactly, and the
  preprocessing gives shape (B, 2, 256, 256, 3) with values in [0, 1].

**Smoke mode** (`./run.sh --smoke`, CPU, under a minute, no downloads beyond the pinned
requirements): the checks, 2 games × 2 episodes × 20 steps, a small randomly initialised
AdaWorld model and the pixel floor (no Wan VAE), probes and metrics end to end, written under
`runs/<id>/smoke/` only.

**Compute.** TheaterPC (RTX 3080 10 GB, Windows, user `claude`, Git Bash at
`C:\Program Files\Git\bin\bash.exe`, `D:\research\` with about 850 GB free). Why not the Mac: the
M4 has 16 GB and about 5 GB of free disk, too little for the weights (2.4 GB) plus two venvs
with torch (the run's and the reproduction's), MPS is several times slower for a 270M-parameter
encoder, and it holds the shared GPU slot. The code is device-agnostic (CUDA, MPS, CPU), so the
Mac stays a fallback if disk is freed. Workflow: the committed branch goes to TheaterPC as a
`git bundle` over scp and is cloned at the commit into `D:\research\adaworld-shmup\run-<sha7>`
(so the run is from a clean tree), `run.sh` runs there under Git Bash, and `results.json`,
`results.md` and `figures/` are copied back to the worktree, where `inputs` is checked against
HEAD before committing. Caches outside the clone: `HF_HOME=D:\research\hf`,
`UV_CACHE_DIR=D:\research\nitrogen\cache\uv` (it already holds the `torch==2.10.0+cu128` wheel,
2.87 GB). The venv is built with the existing CPython 3.12.16 at
`D:\research\nitrogen\python\cpython-3.12.16-windows-x86_64-none\python.exe -m venv` (uv's
junctions fail for a non-admin user), and `uv` does the installs, with the CUDA 12.8 index for
torch on CUDA hosts. The reproduction clones the same bundle into a fresh
`D:\research\adaworld-shmup\repro-<sha7>` with an empty `runs/`, not `$TMPDIR` on the Mac.
The GPU step is score-only (no timing), about 3 GB of GPU memory.

**Domain-repo code:** none. **Vendored:** the AdaWorld LAM modules above (Apache-2.0).

**Tier 2 (optional, gated on the user's ROM dumps; informational only).**

Runs only if the user supplies the dumps below and asks for it at approval or later; tier 1
doesn't wait for it. Its metrics are recorded with a `t2_` prefix and named by no criterion: they
don't change either verdict and aren't compared in the reproduction (which runs tier 1). If tier
2 is interesting, it gets its own plan with its own criteria. ROMs are never downloaded and never
committed.

- **Why.** Console shmups add what the Atari tier lacks: scrolling backgrounds (the strongest
  threat to gao2025adaworld#A10), 8-way movement, vertical and horizontal scrollers, three
  platforms, and series and studio structure (Toaplan's Truxton). All six are gym-retro
  integrations, so they were probably in AdaWorld's pretraining data, like the Atari games.
- **ROMs needed** (stable-retro 1.0.1 integrations; the SHA-1 is the file
  `stable_retro/data/stable/<integration>/rom.sha`, and `python -m stable_retro.import <folder>`
  accepts only a dump whose hash matches it; region and revision are the likely release, not
  verified, and the hash decides):

| Integration | Game | Platform | Likely release | Type | SHA-1 stable-retro expects |
|---|---|---|---|---|---|
| `Truxton-Genesis-v0` | Truxton (Toaplan) | Mega Drive / Genesis | USA/World cartridge (JP: Tatsujin) | vertical | `90039844478e7cb99951fdff1979c3bda04d080a` |
| `ThunderForceIII-Genesis-v0` | Thunder Force III (Technosoft) | Mega Drive / Genesis | USA cartridge | horizontal | `9eadee76eb0509d5a0f16372fc9eac7a883e5f2d` |
| `PowerStrike-Sms-v0` | Power Strike (Compile; JP: Aleste) | Master System | USA/Europe cartridge | vertical | `f6f245c41163b15bce95368e4684b045790a1148` |
| `RType-Sms-v0` | R-Type (Irem/Sega) | Master System | World cartridge | horizontal | `08ec70a2cd98fcb2645f59857f845d41b0045115` |
| `1943-Nes-v0` | 1943: The Battle of Midway (Capcom) | NES | USA cartridge | vertical | `1e76a86398f069da43b25351ef419be664d630c5` |
| `Gradius-Nes-v0` | Gradius (Konami) | NES | USA cartridge | horizontal | `9282e87c643557682aee674174821bf3a0fe3876` |

  Alternates with the same role, if a dump above isn't available: `ZeroWing-Genesis-v0`
  (Toaplan, horizontal, `98335b97c5e21f7f8c5436427621836660b91075`), `TwinCobra-Nes-v0`
  (Toaplan, vertical, `834bf676be8761585d72b05e14b44afb8f5a0f90`). Dumps from re-release
  collections and emulation packages usually don't match cartridge hashes; arcade boards
  (Toaplan, Raizing, Cave, Psikyo) aren't supported by stable-retro at all and wait for the
  harness task (research-shmup-harness-survey).
- **Data.** Each integration's default start state (`Level1`, `Level1.Easy` or `StageHydra`),
  4-frame gap with the action held, the same seeding scheme, 30 episodes × 200 steps after
  0–30 random no-op steps. Labels: movement in 5 classes {none, up, down, left, right}
  (diagonals never sampled), uniform; the other non-system buttons (not START, SELECT, MODE)
  pressed independently with probability 0.5, unlabelled, so each game's fire mapping needn't
  be known. Frames resized to 256 × 256 as in tier 1.
- **Where.** stable-retro 1.0.1 has macOS arm64 and Linux wheels but none for Windows, so the
  frames are generated on the Mac (CPU, `./run.sh --tier2-generate`; ROMs imported into the
  tier-2 venv's package data, outside the repo), saved as compressed uint8 `.npz` under `runs/`,
  copied to TheaterPC, and encoded and probed there (`./run.sh --tier2`), with each `.npz`'s
  SHA-256 recorded in `results.json`.
- **Metrics (informational).** For the three feature sets: `t2_within_move_f1_*`,
  `t2_xgame_move_f1_*` (30 ordered pairs), `t2_knn_xgame_move_acc_*`, split by vertical and
  horizontal scrollers and by platform; and cross-tier transfer on the shared {none, left, right}
  movement labels (Atari → console and back). Read with the tier-1 thresholds (0.40 / 0.25 on a
  chance of 0.2), as description, not as a verdict.

## Budget

- **GPU:** yes, TheaterPC's RTX 3080 only (CUDA); the supervisor's go-ahead before the first GPU
  step. The Mac does tier 2's frame generation on CPU and needs no slot.
- **Downloads, 3500 MB in total** (over 1 GB: needs the user's OK at approval).
  - Run, tier 1: `lam.ckpt` 1899 MB, Wan2.1 VAE 508 MB (both into `HF_HOME` on D:, outside the
    clone), wheels besides torch about 250 MB (diffusers, scikit-learn, scipy, z3-solver,
    hypothesis, ale-py, gymnasium, matplotlib, einops, safetensors). The `torch==2.10.0+cu128`
    wheel (2.87 GB) is served by the existing uv cache on D:; if it isn't, the experimenter stops
    before that download and asks (it would take the total to about 6.4 GB). Share: 2700 MB.
  - Tier 2, if run: stable-retro 89 MB and a small Mac venv (numpy, pillow) about 60 MB; the
    frames (about 1 GB) move over the LAN by scp, which isn't a download. Share: 300 MB.
  - Reproduction: weights and wheels come from the caches outside the clone; a margin for
    anything re-fetched. Share: 500 MB.
- **Wall clock, 200 min in total.**
  - Run, tier 1: 100 min. Setup and downloads about 15 min; ALE generation of 24000 steps about
    3 min; AdaWorld encoding of 24000 pairs about 280 GFLOP each (270M-parameter encoder, 514
    tokens), about 7 PFLOP, 10–15 min on the 3080 in fp16, doubled for the centre-crop variant;
    Wan VAE on about 24000 frames 5–10 min; probes on the GPU and the bootstrap about 5 min;
    transfer and bookkeeping 10 min; the rest is debugging slack.
  - Tier 2, if run: 50 min (Mac generation about 10 min, copy 5 min, encoding of 36000 pairs
    and probes about 30 min).
  - Reproduction (tier 1, warm caches): 50 min.
