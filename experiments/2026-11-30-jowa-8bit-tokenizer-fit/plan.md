---
id: 2026-11-30-jowa-8bit-tokenizer-fit
title: JOWA's frozen VQ-VAE on harness frames - the Assault anomaly settled, 12 Atari calibration games, and NES, PCE and Genesis shooters under variants A, B-squash, B-letterbox and C (Stage 0, gate G0)
claims: []
assumptions: [cheng2025jointly#A1, cheng2025jointly#A5]
status: approved
gpu: no
budget_wall_min: 120
budget_downloads_mb: 0
ci_smoke: true
approved: zach-youssef 2026-11-30
---

# JOWA's frozen VQ-VAE on harness frames - the Assault anomaly settled, 12 Atari calibration games, and NES, PCE and Genesis shooters under variants A, B-squash, B-letterbox and C (Stage 0, gate G0)

Stage 0 of the JOWA 8-bit plan (`~/code/.supervisor/plans/res/jowa-8bit.md`, Q7, row S0; task
J8-1 in `jowa-8bit-tasks.md`; gate G0 in `jowa-8bit-gates.md`, which defers to Q7). It
measures how well JOWA's released tokenizer (`tokenizer.pt`, an IRIS-style VQ-VAE: an 84x84
gray frame to 36 tokens from 2048 codes, trained on the pretraining games' frames and then
frozen, cheng2025jointly#A5) reconstructs frames the harness produces. The result decides
whether the 8-bit work can go straight to Stage 3 or needs a tokenizer stage first.

**No KB claim is under test.** The paper reports no tokenizer reconstruction numbers
(cheng2025jointly, C1-C21), so `claims` is empty, as in `2026-11-29-jowa-mspacman-borrow`.
`## Success criteria` holds pre-registered decision rules over named metrics, with tolerances,
so the supervisor's reproduction is still checked.

**Why Assault first.** In `2026-11-24-jowa-mac-smoke`, the tokenizer didn't reconstruct
Assault, one of JOWA's 15 pretraining games (upstream `eval/JOWA_150M_raw_scores.json`). The
ratio was 1.04, the mean over 8 frames of MSE divided by frame variance
(`diagnostics.json`, `reconstruction/Assault`). Seaquest's was 0.004. The cause is
unexplained (KB note, Implementation notes). Those frames didn't come through the harness:
they came from gymnasium `ALE/Assault-v5` (ale-py, frameskip 1, sticky 0) through
**upstream's own** `AtariPreprocessing`, which uses `getScreenGrayscale`, the max of the last
2 frames, and `cv2.resize` INTER_AREA to 84x84 (`src/jowa_patch.py`). An RGB-to-gray
alternative gave 1.09, so the gray conversion isn't the cause either. The anomaly is
therefore not a harness bug, but it is still unexplained. If the cause also affects the
harness path (ROM or emulator version, the frames random play reaches, or the tokenizer
itself), every number below inherits it. So this experiment measures the harness path and an
upstream-faithful ale-py path side by side on all 6 pretraining games the harness has, and
checks whether they produce the same pixels, before any non-Atari number is read.

## Hypothesis

Expectations (mine, except where cited):

- **H1, the harness path is faithful.** On the same emulator states, the harness's
  `jowa2025-v2` observation pipeline gives the same 84x84 frames as upstream's preprocessing,
  to within a gray level or two of rounding. The harness's pipeline is BT.601 gray with
  integer weights, the max of 2 frames, and an area resize with `fast_image_resize`
  (harness `docs/architecture.md`). Upstream's is ALE's grayscale table, the max of 2 frames,
  and `cv2` INTER_AREA (upstream `src/envs/atari_env_wrapper.py:200-260`). Both run ALE on the
  same ROM, and the harness's core runs ALE's `reset_game()` at load, as ale-py does.
- **H2, Assault is a property of the frames or the tokenizer, not of either path.** Assault's
  ratio stays near 1 on both paths over 256 frames, while the other 5 pretraining games are
  below 0.1. One candidate: random play from the reset sees only Assault's opening, a dark
  screen with small sprites (frame variance about 0.007, against Seaquest's 0.028), which may
  be rare in DQN-Replay's agent-played data. If so, the G0 rule "the 6 pretraining games below
  0.1" fails for a reason that isn't the port. The rules below keep those two cases apart.
- **H3, the non-pretraining Atari games** span the bands: some partial, and MsPacman near 1.3
  as in `2026-11-29-jowa-mspacman-borrow` (1.3392 over 64 frames).
- **H4, the 8-bit and 16-bit shooters** (Zanac, Gradius, Gunhed, and Thunder Force III as a
  16-bit contrast) are above 1 under plain squash (variant A), as the scope study expects
  (`plans/jowa-non-atari-scope.md` §3). Cropping and letterboxing (B) lower that, and the
  histogram match (C) lowers it a little. Whether any variant reaches below 0.5 is the open
  question G0 answers.

## Success criteria

No claim is tested, so there are no verdict lines. The decision rules below are fixed now.
`results.md` records the outcome each one gives, and the tolerances apply to every metric they
name.

Names. Games, by harness id with `-` as `_` and without the `atari-` prefix:
- pretraining set P: `assault`, `demon_attack`, `phoenix`, `seaquest`, `space_invaders`,
  `star_gunner`;
- held-out Atari set N: `alien`, `gravitar`, `ms_pacman`, `pong`, `robotank`,
  `yars_revenge`;
- shooters S, by platform: NES `zanac`, `gradius`; PCE `gunhed`; Genesis (the contrast)
  `thunder_force_iii`.

Variants (defined under `## Method`): `a`, `b_squash`, `b_letterbox`, `c`. Paths: the harness
path (no suffix) and, for Atari only, the upstream path (`_upstream`).

Metrics:
- `recon_ratio_<game>_<variant>`: the mean over the game's 256 frames of each frame's
  reconstruction MSE divided by its pixel variance. This is `recon_ratio` from
  `2026-11-29-jowa-mspacman-borrow/src/gate.py:38-58`: pixels in [0, 1], a frame of zero
  variance is left out and counted. Each comes with a 95% percentile bootstrap CI over frames
  (10,000 resamples, `numpy.random.default_rng(0)`). Consecutive sampled frames are
  correlated, so the CI understates the uncertainty; `results.md` says so.
- `recon_ratio_<game>_upstream`: the same, on the upstream path's 256 frames (variant A
  only), for every Atari game.
- `pixel_maxdiff_<game>_attract`: for every Atari game, the largest absolute difference in
  gray levels (0-255) between the two paths' 84x84 frames over the first 64 agent steps of
  a no-input sequence from the reset. That is the harness's `attract` script, and on the
  upstream side NOOP for 64 x 4 frames. It is taken at the frame phase offset in {-3..3} that
  minimises it, and the offset is reported as `pixel_offset_<game>_attract`.
- `best_ratio_<game>`: for each shooter, the minimum over the 4 variants of
  `recon_ratio_<game>_<variant>`. The variant that attains it is reported.
- `platform_ratio_<platform>`: for `nes`, `pce` and `genesis`, the maximum over the
  platform's shooters of `best_ratio_<game>`: the worst game decides, since every target game
  must fit.

Decision rules (the boundaries are on the means; a mean within 10% of a boundary is flagged
"near the boundary" in `results.md` without changing the outcome):

- **R1, same pixels.** For each game in P, **the paths agree** if
  `pixel_maxdiff_<game>_attract` <= 2; otherwise **the paths differ**.
- **R2, the port check (G0's first half).** For each game g in P:
  - **passes** if `recon_ratio_<g>_a` < 0.1;
  - **fails, port suspect** if `recon_ratio_<g>_a` >= 0.1 and either
    `recon_ratio_<g>_upstream` < 0.1 or R1 says the paths differ for g;
  - **fails on both paths** if `recon_ratio_<g>_a` >= 0.1, `recon_ratio_<g>_upstream` >= 0.1
    and R1 says the paths agree for g.
- **R3, G0's port outcome.**
  - **Port confirmed** if R2 passes for all 6 games and R1 agrees for all 6.
  - **Port suspect, stop and fix** (Q7's "else the port is suspect") if any game is "fails,
    port suspect", or if R1 differs for any game in P.
  - Otherwise, **pretraining calibration fails on the upstream path too**: some game "fails on
    both paths" and none is "port suspect". The port isn't implicated, but G0's rule as
    written ("the 6 pretraining games below 0.1") isn't met. `results.md` reports the failing
    games and the diagnostics below, and the go or no-go goes to the user, since this plan
    doesn't redefine G0.

  The bands in R4 are computed and reported whatever R3 says. They count towards G0 only
  under "port confirmed", or under the third outcome if the user accepts it.
- **R4, per-platform band (G0's second half),** for each of `platform_ratio_nes`,
  `platform_ratio_pce` and `platform_ratio_genesis`:
  - below 0.5 → **S3 as is**;
  - 0.5 to 1 inclusive → **S2 needed**;
  - above 1 → **S2, then JX10**.

  Genesis is the 16-bit contrast: its band is reported with the same mapping and decides no
  stage. SMS and arcade frames come later (task J8-1b appends them to this experiment), so
  G0's SMS and arcade bands aren't decided here.

Reported, not in a rule: every `recon_ratio_<game>_<variant>` of the 12 Atari games, the
scope study's descriptive bands per game and variant (below 0.1 compatible, 0.1-0.5 partial,
0.5-1 poor, above 1 blind), and the diagnostics under `## Method`.

Every outcome holds only for this setting: the released `tokenizer.pt`, CPU float32, the
frame sources and seeds below. `results.md` says so next to the tables.

**Amendment (pre-registered before the full run; Supervisor, 2026-11-30, from code review
round 1, finding 1).** The real smoke showed the harness's `area` resize is fast_image_resize's
Box convolution, not OpenCV INTER_AREA (`pixel_maxdiff_seaquest_attract` = 55 at the best
offset), so R1 as written would read the resizer, not the emulation. R1 is split by cause:
- **R1-native** decides "the paths agree" or "the paths differ" with R1's threshold (<= 2).
  It reads the new metric `pixel_maxdiff_<game>_attract_native`: the largest absolute
  gray-level difference between the harness's native-size attract frames (max-pooled and
  gray, before any resize) and upstream's native NOOP screens pooled the same way (`np.maximum`
  of the step's last 2 gray frames), over the same 64 steps, at the offset in {-3..3} that
  minimises it (`pixel_offset_<game>_attract_native`). R2 and R3 read R1-native wherever they
  read R1.
- **R1-resize** is the original 84x84 comparison, `pixel_maxdiff_<game>_attract`, unchanged.
  It is its own named result: <= 2 → "preprocessing agrees"; otherwise "preprocess differs:
  Box vs INTER_AREA". If it differs for any game in P, `results.md` gives a separate verdict
  line, **"preprocessing mismatch: harness follow-up required before J8-2"**. That is not "port
  suspect", and R3 doesn't read it.
- `results.md` shows both comparisons per game, and the table of `recon_ratio_<game>_a`
  against `recon_ratio_<game>_a_cv2` (cv2 INTER_AREA of the harness's native export: a
  diagnostic, in no rule).

- tolerance pixel_maxdiff_assault_attract: 1
- tolerance pixel_maxdiff_demon_attack_attract: 1
- tolerance pixel_maxdiff_phoenix_attract: 1
- tolerance pixel_maxdiff_seaquest_attract: 1
- tolerance pixel_maxdiff_space_invaders_attract: 1
- tolerance pixel_maxdiff_star_gunner_attract: 1
- tolerance pixel_maxdiff_assault_attract_native: 1
- tolerance pixel_maxdiff_demon_attack_attract_native: 1
- tolerance pixel_maxdiff_phoenix_attract_native: 1
- tolerance pixel_maxdiff_seaquest_attract_native: 1
- tolerance pixel_maxdiff_space_invaders_attract_native: 1
- tolerance pixel_maxdiff_star_gunner_attract_native: 1
- tolerance recon_ratio_assault_a: 5%
- tolerance recon_ratio_demon_attack_a: 5%
- tolerance recon_ratio_phoenix_a: 5%
- tolerance recon_ratio_seaquest_a: 5%
- tolerance recon_ratio_space_invaders_a: 5%
- tolerance recon_ratio_star_gunner_a: 5%
- tolerance recon_ratio_assault_upstream: 5%
- tolerance recon_ratio_demon_attack_upstream: 5%
- tolerance recon_ratio_phoenix_upstream: 5%
- tolerance recon_ratio_seaquest_upstream: 5%
- tolerance recon_ratio_space_invaders_upstream: 5%
- tolerance recon_ratio_star_gunner_upstream: 5%
- tolerance recon_ratio_zanac_a: 5%
- tolerance recon_ratio_zanac_b_squash: 5%
- tolerance recon_ratio_zanac_b_letterbox: 5%
- tolerance recon_ratio_zanac_c: 5%
- tolerance recon_ratio_gradius_a: 5%
- tolerance recon_ratio_gradius_b_squash: 5%
- tolerance recon_ratio_gradius_b_letterbox: 5%
- tolerance recon_ratio_gradius_c: 5%
- tolerance recon_ratio_gunhed_a: 5%
- tolerance recon_ratio_gunhed_b_squash: 5%
- tolerance recon_ratio_gunhed_b_letterbox: 5%
- tolerance recon_ratio_gunhed_c: 5%
- tolerance recon_ratio_thunder_force_iii_a: 5%
- tolerance recon_ratio_thunder_force_iii_b_squash: 5%
- tolerance recon_ratio_thunder_force_iii_b_letterbox: 5%
- tolerance recon_ratio_thunder_force_iii_c: 5%
- tolerance best_ratio_zanac: 5%
- tolerance best_ratio_gradius: 5%
- tolerance best_ratio_gunhed: 5%
- tolerance best_ratio_thunder_force_iii: 5%
- tolerance platform_ratio_nes: 5%
- tolerance platform_ratio_pce: 5%
- tolerance platform_ratio_genesis: 5%

The rerun uses the same Mac, CPU, seeds, ROMs and cores, and the emulators are deterministic,
so it should repeat every frame exactly. The ratios may move only through float summation
order (thread count). 5% leaves room for that and for a different torch thread split, and a
pixel difference may move by 1 through the resizers' rounding. A reproduction also needs every
rule's outcome to be the same.

## Method

### Setup and inputs (all on hand; nothing is downloaded)

- **Venv.** `lib/gthbaselines/check.sh --setup`, run offline as in
  `2026-11-29-jowa-mspacman-borrow`: `UV_OFFLINE=1`, `CARGO_NET_OFFLINE=true` and
  `PIP_NO_INDEX=1`, so a cache miss fails instead of downloading. `GTH_HARNESS_URL` names a
  clone holding the pinned harness commit b2d8aa3, which has every game entry used here
  except Gradius and Thunder Force III. `GTHB_JOWA_URL` names the local upstream clone at
  8cb02c5 (`~/code/.supervisor/tmp/exp-jowa-mspacman-borrow/JOWA`). The venv gives torch
  2.14.1, opencv-python-headless 5.0.0.93, numpy 2.5.4 and `gtharness`. `run.sh` pins
  `git rev-parse HEAD:lib/gthbaselines` and refuses another tree.
- **Tokenizer.** `tokenizer.pt` from `~/.cache/jowa`, checked against `jowa_weights.FILES`
  and loaded the way `JowaPolicy` loads it. Only the encoder, the codebook and the decoder are
  used, under `torch.no_grad()`, on the CPU in float32 with `torch.set_num_threads(4)`, in
  batches of 64 frames, using `encode(..., should_preprocess=True)` and
  `decode(..., should_postprocess=True).clamp(0, 1)` as `gate.py` does.
- **Atari ROMs.** The pinned ale-py 0.12.1 venv's `ale_py/roms` (`GTH_ROM_DIR`), whose 12
  ROMs match the harness entries' hashes. The ALE libretro core is fork ef6d7ff, with the
  SHA-256 `2026-11-29-jowa-mspacman-borrow/run.sh` pins (`GTH_ALE_CORE`).
- **Upstream path.** That same ale-py venv (`GTH_ALE_PY`, numpy and ale-py only) drives
  `ale_py.ALEInterface` directly: `repeat_action_probability` 0, frameskip 1, the default
  mode and difficulty, and the minimal action set. It writes each agent step's raw 210x160
  frames (`getScreenGrayscale` and `getScreenRGB` of the step's last 2 frames) to `.npy`. The
  gthbaselines venv then applies upstream's preprocessing: `np.maximum` of the 2 gray frames,
  then `cv2.resize(..., (84, 84), interpolation=cv2.INTER_AREA)`. This reimplements
  `AtariPreprocessing._pool_and_resize`, and `src/checks/` tests it against upstream's source
  (below).
- **Shooter ROMs** in `~/roms`, hashed in `~/roms/manifest.md`:
  - `Zanac (Project Egg).nes` and `Gunhed (Japan) (En).pce` through their harness entries;
  - `Gradius (USA).nes` (SHA-1 92645fe1...) and
    `Thunder Force III (US) (1990) (Scrolling Shooter) (Sega Genesis).md` (SHA-1
    9eadee76...), which have no harness entry. The experiment ships minimal `game.toml` files
    for those two in `src/games/` (the core, `[content]` hashes from the manifest,
    `orientation = 0`, an empty `[reset]` script, no buttons), shaped like the
    `lightening-force` stub. They are passed to `gtharness.capture.capture` and
    `export_shards` as `games_dir`, and nothing goes into the harness repo.
- **Cores.** fceumm (SHA-256 ba23d4c3..., the b2d8aa3 `cores.lock` artifact),
  mednafen_pce_fast and genesis_plus_gx from the files on hand. Each is pinned by SHA-256 in
  `run.sh`, which refuses others.

### Frames (256 per game per source; seeds fixed)

- **Atari, harness path.** `gtharness.capture.capture(<game>, script="random-play",
  frameskip=1, seed=0, frames=<enough>)`, then two exports of the same recording.
  `export_shards` exports at the `jowa2025-v2` observation: `--obs-size 84 84 --crop game
  --orientation game --frameskip 4 --maxpool yes --grayscale yes`, with the default
  interpolation, area. A second export is at the native size (`--obs-size 210 160`, the rest
  the same), for variants B and C. 256 frames: every 8th agent step from step 8, through
  episode ends as the script continues them, so they span about 2,048 agent steps.
- **Atari, upstream path.** The same game, random actions drawn uniformly from the minimal
  set (`numpy.random.default_rng(0)`), 4 frames per agent step, sampled at the same steps,
  and a new game on game over. These frames aren't the same states as the harness path's:
  its random-play draws differ. They are compared as a distribution, and the pixel check uses
  the no-input sequence instead.
- **Atari, no-input sequence.** The harness's `attract` script (no inputs) for 64 x 4 frames
  from the load, exported at the 84x84 observation. On the upstream side, NOOP for 64 x 4
  frames from `reset_game()`. Both run ALE from the same reset with no input, so their
  emulator states should match frame for frame. This gives `pixel_maxdiff_<game>_attract`.
- **Zanac, Gunhed.** `script="random-play"`, `seed=0`. Each entry's `[reset]` script reaches
  play. Exported at 84x84 (`--crop game`, which is `none` for both) and at the native size, at
  frameskip 4 with maxpool and gray, as for Atari. 256 frames, every 8th agent step from step
  64.
- **Gradius, Thunder Force III.** `script="attract"`, since the stubs have no reset script
  and no buttons. 10,812 frames (3 minutes and 12 frames: FRAMESKIP x (2,700 + MAX_GAP 2 + 1), so the last target has its step). The first 30 s, the title, are skipped, and 256
  frames are sampled evenly from agent steps 450-2,700: the games' own demo loops, at
  frameskip 4.
- A contact sheet per game (16 of its frames, small PNG) is committed with the results, so
  the reviewer can see that the frames show play rather than a title or black screens. A game
  with more than 10% of its frames flat (zero variance) is flagged.
- **Noise and the load check.** Before anything else, 64 frames of uniform noise
  (`default_rng(1)`, `recon_ratio_noise`, must be > 0.5) and the first 64 harness-path
  Seaquest frames (`recon_ratio_seaquest_gate`, must be < 0.1), as `gate.py` does. These
  aren't G0 rules: a failure means the tokenizer didn't load correctly, and the run stops
  with exit 3.

### Variants (applied in `src/variants.py` to the native-size gray frames)

- **A, plain squash.** The harness's own 84x84 export: crop `game` (none for these entries),
  gray, area resize. This is the harness path that R1-R3 test.
- **B-squash.** Crop the HUD and borders with a fixed box per game, then `cv2.resize` to 84x84
  with INTER_AREA.
- **B-letterbox.** The same crop, scaled with INTER_AREA so that its longer side is 84 and its
  aspect (square pixels) is kept, then centred in 84x84 with black (0) bars.
- **C, histogram match.** Variant A's frame with its gray histogram matched, by CDF, to the
  reference histogram: the pooled 256-bin gray histogram of the 6 pretraining games' upstream
  path frames (6 x 256). Those frames are the closest thing on hand to what the tokenizer was
  trained on (#A5). C keeps A's geometry, so C against A isolates the contrast change.
- **Crop boxes** are `(x, y, w, h)` in native pixels, one per game, for all 16 games, in
  `src/crops.py`. I choose them from the smoke's contact sheets while writing the code. They
  are fixed when the code is committed and reviewed at `code-ready`, before the full run, and
  never changed after it starts. `results.md` lists them.
- **Guard.** `cv2` INTER_AREA on the harness's native export must reproduce the harness's own
  84x84 export to within 2 gray levels (`resize_maxdiff_<game>`), so that B and C are
  measured on the same pixels as A. Otherwise the run stops, as a pipeline mismatch.

### Diagnostics for Assault (reported, no rule)

These are on all 6 pretraining games, so Assault can be compared with them:
- `recon_ratio_<g>_upstream_nopool`: the upstream path without the max of 2 frames, which is
  what `ALE/*-v5`'s own observation gives.
- `recon_ratio_<g>_upstream_bt601`: the upstream path with gray taken as BT.601 of
  `getScreenRGB` instead of ALE's table, to separate the gray conversion from the rest of
  the path.
- `recon_ratio_<g>_early` and `recon_ratio_<g>_late`: the ratio on the frames from agent
  steps below 256 and from 256 on. The mac-smoke's frames were all within 500 steps of a reset.
- A per-frame scatter of the ratio against frame variance, for Assault and Seaquest (1 PNG).
- A reconstruction grid of 8 original and reconstructed frames per game and variant (PNGs,
  committed as the docs allow).
- `recon_ratio_assault_macsmoke`: the mac-smoke's recipe repeated on the upstream path: 8
  frames, at steps 20, 60, 100, 150, 200, 300, 400 and 500 of seeded random play. It should
  land near 1.04 if the setting reproduces.

### Correctness checks (`src/checks/`, run first by `./run.sh` and `--smoke`)

- `test_ratio.py` (Hypothesis):
  - `recon_ratio` of a frame against itself is 0;
  - against its own frame mean it is 1;
  - it is invariant to adding a constant to both frame and reconstruction;
  - zero-variance frames are counted and left out.
- `test_variants.py` (Hypothesis, on random arrays):
  - the letterbox output is 84x84 and keeps the crop's aspect within one pixel;
  - its bars are 0, and the content is centred within one pixel;
  - histogram matching is monotone in input gray;
  - histogram matching of the reference to itself is the identity;
  - the matched histogram's CDF is within 1/256 of the reference's at every level, for frames
    with at least 64 distinct levels;
  - a crop box outside the frame raises.
- `test_upstream_preprocess.py`:
  - the reimplemented pool and resize equals upstream's `_pool_and_resize` on random frames,
    with upstream's method run from the clone's source (a small shim object supplies
    `screen_buffer`, `screen_size` and the cv2 call), and with the line range checked
    against the pinned commit;
  - the bootstrap is reproducible under its seed.
- `test_sampling.py`:
  - frame indices are every 8th step from the stated start;
  - 256 frames per game;
  - the attract offsets search covers {-3..3}.

### Run

`./run.sh` takes `GTH_ROM_DIR`, `GTH_ALE_CORE`, `GTH_ALE_PY`, `GTH_HARNESS_URL`,
`GTHB_JOWA_URL`, `GTH_CORE_DIR` (the 3 pinned shooter cores) and `GTH_SHOOTER_ROMS`
(`~/roms`). It checks every hash, then runs these steps:
1. setup;
2. the checks;
3. the load check;
4. captures and exports (per game, written as each finishes, so a rerun resumes);
5. the upstream path;
6. reconstruction per game, source and variant (one JSON per item under
   `runs/<id>/recon/`, so a rerun resumes);
7. aggregation into `results.json` (no `eval` block: no policy is evaluated) and the figures.

Everything is on the CPU. A memory guard samples the process tree's peak RSS every 2 s and
kills it above 6 GB. The frames are at most 16 x 256 x 320 x 240 bytes native (about 300 MB)
plus the 84x84 sets, processed one game at a time. The expected peak is under 2 GB, and the
measured peak goes in `results.md`.

### Smoke

`./run.sh --smoke` runs in under a minute and writes only `runs/<id>/smoke/`. Once the setup
has run and the ROMs and weights are present, it runs the checks, the load check, one Atari
game per path (Seaquest, 16 frames, both paths and the attract check), and one shooter (Zanac,
16 frames, all 4 variants), and it produces the contact sheets used to set the crops. In CI
there are no ROMs, weights or harness, so it runs the checks and the variants and aggregation
on synthetic frames, with a random-weight stand-in tokenizer of the same interface, and says
what it skipped. It exercises every stage the full run takes, as well as these failure paths:
- the guard trip (a forced 1 MB cap);
- a failed load check (exit 3);
- a resize mismatch;
- a missing ROM or core hash;
- a resumed half-finished `recon/`.

### Assumptions

- #A1 (84x84 gray input, sticky actions off): met. Every frame is 84x84 gray before the
  tokenizer, and both Atari paths use sticky 0. The 18-action part doesn't apply, since no
  policy acts here.
- #A5 (the VQ-VAE trained on the pretraining frames, then frozen): relied on. It is why the 6
  pretraining games are the calibration, and why C's reference is their frames. The
  tokenizer is used frozen, as released.

### Domain-repo code

None. Gradius and Thunder Force III are read through the experiment's own stub `game.toml`
files. If J8-H6 (`gp-game-gradius-nes`) merges a real Gradius entry before this run, the stub
stays: changing the frame source after approval would change the method.

## Budget

`gpu: no`: the tokenizer has 4.0M parameters at inference (mac-smoke `diagnostics.json`), so
about 30k frames run in minutes on the CPU, and the Mac's MPS slot isn't needed. The run still
asks the supervisor for the Mac before the full run (the shared machine's memory cap).

Wall clock, from mspacman-borrow's measured setup and the harness's emulator speeds. ALE runs
at thousands of frames a second; the NES, PCE and Genesis cores headless are above 1,000 a
second (unmeasured for this run; the 2x stop catches a miss).

| Part | Run (min) | Reproduction (min) |
|---|---|---|
| `check.sh --setup` from the caches (venv, upstream JOWA from the local clone, harness build) | 15 | 15 |
| Smoke, checks, setting the crops, debugging while writing `src/` | 20 | 1 |
| Captures and exports: 12 Atari x about 8,200 frames (plus attract), Zanac and Gunhed x about 8,700, Gradius and Thunder Force III x 10,812 | 8 | 8 |
| Upstream path (12 games x about 8,200 frames plus NOOP sequences and the diagnostics) | 3 | 3 |
| Reconstruction: about 16 x 4 x 256 + 12 x 256 x 3 + 6 x 64 + noise, about 26k frames at about 10 ms each on the CPU | 6 | 6 |
| Aggregation, figures, `results.md`, `kb.py` | 8 | 4 |
| Total | 60 | 37 |

`budget_wall_min: 120`, the brief's 1 h + 1 h. My share is 60 minutes, so the 2x stop is at
120 minutes of my own time. The reproduction's share is under its hour.

Downloads: 0 MB for the run and 0 MB for the reproduction.
- The weights are in `~/.cache/jowa`, outside the checkout.
- Upstream JOWA comes from the local clone through `GTHB_JOWA_URL`.
- The ROMs and cores are files on hand outside the checkout.
- Packages and crates come from the uv, pip and cargo caches, with offline flags, so a miss
  fails instead of fetching. A miss stops the run as `blocked`, not a download.
