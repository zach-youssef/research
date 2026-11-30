# gthbaselines

Baseline policies for the game-transformer-harness evaluation runner (`gth evaluate`) that live
here rather than in the harness, because their code or licence must stay out of it. Each one
implements `gtharness.policies.Policy` and is named on the runner's command line as
`gthbaselines.<module>:<Class>` with `lib/` on `PYTHONPATH`.

This package is not one of the repo's `tools/`: it has pinned third-party dependencies
(`requirements.txt`, Python 3.12), and the stdlib-only, Python 3.9 rule doesn't apply to it.

## Licences

| Part | Licence | Where it lives |
|---|---|---|
| This package's code | the research repo's (no LICENSE file yet) | here |
| BC-CNN checkpoints | ours; trained on whatever shards they name (check those shards' licences before sharing one) | the run's directory under `runs/`, never committed |
| Upstream JOWA code ([CJReinforce/JOWA](https://github.com/CJReinforce/JOWA) at `8cb02c5`) | GPL-3.0 | a clone under `runs/gthbaselines/JOWA`, fetched by `check.sh`, never vendored or edited |
| JOWA weights (`tokenizer.pt`, `JOWA_40M.pt`, `JOWA_150M.pt`, from the README's Google Drive folder) | **unknown**: the upstream repo states none for them | `$JOWA_WEIGHTS_DIR` (default `~/.cache/jowa`), outside the checkout |

`jowa_policy.py` imports and runs the GPL-3.0 upstream code, so a program that loads it is a
GPL-3.0 combination: keep it in this repo, and don't import it from the harness (decision 6a of
the baseline-comparison plan). Never commit or upload the weights, and don't publish anything
that redistributes them; results and scores are fine.

## JOWA (`jowa_policy.JowaPolicy`)

JOWA-40M or -150M (Cheng et al. 2025) with the paper's evaluation settings as explicit
arguments. Every argument except `beam_width` and `horizon` is required, because each changes
what is played. The values that reproduce upstream's evaluation:

| Argument | Upstream's value | Other values |
|---|---|---|
| `size` | `JOWA_40M` or `JOWA_150M` | |
| `task_game` (the task embedding) | the game's `GAME_NAMES` entry (`Assault`) | any entry, for games JOWA never saw |
| `mask_game` (the valid actions) | `task_game`'s value (its ALE minimal set, upstream's mask) | another `GAME_NAMES` entry (that game's minimal set), or `atari_full` (the 18) |
| `context_steps` | per game: `buffer_size` in `eval/JOWA_<size>_raw_scores.json` (Assault: 3 for 40M, 4 for 150M) | 1..8; 8 is only `config/eval.yaml`'s default, which the jowa smoke's greedy runs used |
| `epsilon` | 0.001 | any in [0, 1) |
| `q_dropout` | `upstream` (the Q heads' dropout is live at evaluation) | `off` (deterministic heads) |
| `action_set` | the protocol's: `atari_minimal` (the v2 presets, each game's minimal set) | `atari_full` (ALE's 18) |
| `planning` | `beam_search`, with `beam_width` and `horizon` from `eval/JOWA_<size>_raw_scores.json` (it needs `mask_game` = `task_game`: upstream's world model plans over the task game's minimal set only) | `greedy` |
| `precision` | `bfloat16_autocast` (upstream's `torch.cuda.amp.autocast`, bfloat16 on CUDA, a no-op elsewhere) | `float32`; `bfloat16_autocast` runs `torch.autocast` on the device (works on the CPU and MPS) |
| `device`, `threads` | | `cpu`, `mps` or `cuda` (refused when torch reports it unavailable); torch's CPU threads |

Observations: 84x84 gray, max-pooled, frame skip 4. Actions: JOWA picks an ALE action, and
`act` returns it as the protocol's `action_set` wants it: the ALE number under `atari_full`,
its index in the runner's `GameInfo.atari_actions` (the game's minimal set) under
`atari_minimal`; the runner maps it onto the pad with `GameConfig.from_atari`. The mask
(`mask_game`) is set on upstream's agent in place of the task game's, so it limits the Q
head's choice, the epsilon draws and beam search alike (tested: Berzerk's embedding masked
with MsPacman's set plays only MsPacman's actions). Under `atari_minimal` every valid action
must be in the game's set, so `reset` refuses `mask_game="atari_full"` and a `mask_game` whose
set doesn't fit the game's (the harness's minimal sets are upstream's masks for the games both
have, tested). Of upstream's borrowed embeddings for held-out games
(`map_test_env_to_similar_train_env`), MsPacman's, Berzerk (18 actions), doesn't fit
`atari-ms-pacman`'s 9 with its own mask, but plays there with `mask_game="MsPacman"`, or with
`mask_game="atari_full"` under the `atari_full` action set (tested); Gravitar's (TimePilot),
Robotank's (Phoenix) and YarsRevenge's (ChopperCommand) fit with their own masks (tested).
The policy id names both games (`-task<T>-mask<M>`, `maskall` for `atari_full`; id version
`v2` since that format, `v1` ids had `-task<T>-<all|task_game>`) but not the action set: the
same frames play the same ALE actions under either, and the protocol's SHA-1 records it. JOWA reads only the newest frame of the stack and keeps its own context of image
and action tokens, so the policy asks for no particular stack depth. The weights are checked
against `jowa_weights.FILES` (SHA-256) before loading, and `checkpoint_sha256` is the model
file's. The policy id names every setting that changes play, the device included (CPU and MPS
differ numerically).

JOWA's published scores, the held-out games' included, are with planning (beam search, paper
Sec. 5.1; `kb/papers/cheng2025jointly.md` C17), so greedy runs compare with them only as
baselines, not as reproductions.

Speed (Mac, M-series, JOWA-40M, greedy, 8-step context, the testcore smoke, 199 steps):

| Device | `float32` | `bfloat16_autocast` |
|---|---|---|
| CPU | about 35 ms a step | about 450 ms a step |
| MPS (`check.sh --mps`, 2026-11-27) | 27.2 ms | 49.3 ms |

bfloat16 autocast works on MPS (the tokenizer's layers run in bfloat16 there, checked with a
forward hook) but is slower than float32 on both Mac devices; it matches upstream's precision,
which is what the PC (CUDA) runs should use. Beam search costs one world-model rollout per beam and step (1-2 s a
step on the Mac, the `2026-11-24-jowa-mac-smoke` experiment), so it's for the PC.

On TheaterPC (RTX 3080, `check.sh --cuda`'s smokes, 2026-11-28): greedy 24.4 ms a step in
`float32` and 32.4 ms in `bfloat16_autocast` (199 steps); beam search with 2 beams and horizon
2 in `bfloat16_autocast`, 989 ms a step.

Attention: upstream's CUDA evaluation ran with flash-attn, which isn't in either venv here, so
JOWA prints "using slow attention" and takes its masked-attention path on every device. The
results are close to the flash path's but not bit-identical, so CUDA runs here aren't exact
reproductions of upstream's numerics.

Fetch the weights (151 MB for the tokenizer and 40M, plus 511 MB for 150M):

    PYTHONPATH=lib runs/gthbaselines/.venv/bin/python -m gthbaselines.jowa_weights ~/.cache/jowa JOWA_40M

`jowa_smoke.py` runs `gth evaluate` on the harness's test core under the `jowa2025-v2` protocol
(only the game, episode length and count changed; the action set stays `atari_minimal`), as
the end-to-end check, greedy or (`--planning beam_search --beam-width W --horizon H`) beam
search over Assault's minimal set. The test core has no minimal set, so the smoke plays a copy
of its game.toml given `atari-assault`'s (`--games-dir`); greedy play over all 18 actions is
covered by the policy's tests.

### Fine-tuning pieces (`_jowa_upstream`)

For the JOWA-8bit fine-tunes (they import upstream's GPL code too, so they live here):

- **The tokenizer's LPIPS loss.** `build_tokenizer` and `load_tokenizer` build and load the
  tokenizer alone; `tokenizer.pt` holds the LPIPS VGG16 features and `lin` layers
  (`lpips.*`), so `compute_loss`'s perceptual term is upstream's trained LPIPS and nothing
  is fetched (upstream's constructor downloads about 0.5 GB of VGG weights; patch 3 skips
  it). The LPIPS weights stay frozen, gradients reach the reconstructions. Its `lin` layers
  have dropout (p = 0.5) that upstream's `tokenizer.train()` turns on, so
  `set_lpips_dropout(tokenizer, mode)` is a choice the trainer makes: `upstream` (follows the
  tokenizer's mode, as upstream trained) or `off` (eval mode always, a deterministic loss; a
  deepcopy or pickle of the tokenizer keeps `off` for itself and leaves the original alone,
  tested).
  The tests compare it on fixed frames with a functional reimplementation from the raw keys,
  with every socket refused.
- **Task rows (`TaskRows`).** The task-embedding tables have `max_tasks` rows (60 in every
  released config), named by upstream's `GAME_NAMES`; only the 15 `PRETRAINED_GAMES` rows
  were trained (their norms stand out in both checkpoints: tested on JOWA-40M's).
  `TaskRows.from_model` reads the row count from the model and places the pretrained games. `add(names, row=...)`
  gives an Atari name its `GAME_NAMES` row and any other name the lowest free row, refusing
  taken rows, repeats and a full table. `row` (required) places upstream's four held-out
  games (`HELD_OUT_GAMES`): `"upstream"` shares their similar pretrained game's trained row
  (MsPacman→Berzerk, Gravitar→TimePilot, Robotank→Phoenix, YarsRevenge→ChopperCommand), as
  upstream's `batch_tokenize_envs` does (tested for every `GAME_NAMES` game), and `"fresh"`
  their own untrained rows. The constructor, so `from_json` too, refuses an Atari name off
  those rows and any other shared row. New names take the untrained Atari rows from the
  bottom (AirRaid, Alien, Amidar, ...), so a later arm that adds those Atari games is
  refused. `to_json`/`from_json` store the assignment with a checkpoint, checked against the
  model's row count.

## BC-CNN (`bc_cnn.BcCnnPolicy`)

The baseline-comparison plan's D6 baseline: behaviour cloning with a CNN over the last `k`
observations, per frame, with one flat head of 144 logits (the harness's flat actions,
`direction * 16 + buttons`, harness docs/actions.md) and cross-entropy. Pure PyTorch, no
upstream code. The model (`bc_cnn.build_model`):

| Part | What |
|---|---|
| Input | `uint8[k, H, W, C]`, oldest first (the runner's stack and a `Windows` window), scaled to [0, 1] and stacked on the channel axis: `k * C` channels |
| Torso `nature` | Mnih et al. 2015's DQN: conv 32x8x8 stride 4, 64x4x4/2, 64x3x3/1, linear 512, ReLUs |
| Torso `impala` | Espeholt et al. 2018's ResNet: three stacks (16, 32, 32 channels) of conv 3x3, max-pool 3/2 and two residual blocks, then linear 256 |
| Head | linear to 144 logits |
| Mask | `mapped_slots`, explicit: a flat action pressing a slot outside them gets logit -inf |

Any observation size works (the torso's output size is measured at construction). A
checkpoint (`bc_cnn.save`) is one `torch.save` file, loaded with `weights_only=True`: the
`ModelConfig` (torso, `frame_stack`, and the training shards' `obs_size`, `channels`,
`grayscale`, `maxpool`, `frameskip`, `crop`, `orientation` and `interpolation`), the weights
and the trainer's summary. The policy's `obs_requirements` carry all but `crop`, `orientation`
and `interpolation`, which the harness's `ObsRequirements` has no fields for: evaluate under a
protocol whose `obs.crop`, `obs.orientation` and `obs.interpolation` give the checkpoint's
(every preset resizes with `area`, as the shards' default is; with `crop` and `orientation`
`game` on both sides they match per game).

The policy's keywords, all required:

| Keyword | Values |
|---|---|
| `checkpoints` | `{"<policy seed>": path}`: one checkpoint per training run (the protocol's policy seeds stand for runs) |
| `action_set` | `harness` (flat actions, any game) or `atari_full` (ALE's 18: the head's logits at the 18 flat actions ALE's actions map to, direction and `shot` only, `bc_cnn.ATARI_FLAT`; it returns the ALE number) |
| `mask` | `game` (only the actions within the game's `GameInfo.mapped_slots`) or `none`; under `atari_full` the 18 actions are the mask, so `none` |
| `sampling` | `greedy` (argmax) or `sample` (the masked softmax, numpy PCG64 seeded at each seeded reset) |
| `device`, `threads` | `cpu` or `mps`; torch's CPU threads |

A checkpoint trained with a mask never had its masked actions' logits trained, so the policy
refuses to play it with `mask="none"`, on a game that maps a slot the training mask lacked, or
under `atari_full` when that mask lacks `shot`. `obs_requirements` are the checkpoint's: its
observation settings, `frame_stack = k` and the `action_set`, so the runner refuses a protocol
the model wasn't trained for. The policy id names the torso, `k`, the action set, mask,
sampling and device, as JOWA's does: CPU and MPS differ numerically, so one checkpoint played
on each is two policies in the results; `checkpoint_sha256` is the checkpoint file's.

### Training (`bc_train`)

    PYTHONPATH=lib runs/gthbaselines/.venv/bin/python -m gthbaselines.bc_train --out runs/bc/RUN \
        --shards S1.npz S2.npz --torso nature --frame-stack 4 --mapped-slots shot \
        --reward dataset_reward --batch-size 32 --steps 10000 --lr 2.5e-4 --weight-decay 0 \
        --buffer-chunks 8 --seed 0 --device mps --threads 1

Every setting is required. The trainer reads the shards through the harness's
`gtharness.train.Windows` (harness docs/training.md): windows of `k` samples within one
segment, stride 1, shuffled by `batches` (`--buffer-chunks` groups at a time); the frames are
the input and the last sample's flat action the target, so each sample with `k - 1` samples
before it in its segment is a target once per pass. Windows aren't padded, so a segment's
first `k - 1` samples are context only (the runner pads an episode's first stack with its
first observation instead). The last batch of a pass is smaller. It trains with AdamW for
`--steps` optimiser steps, as many passes as that takes.

- `--mapped-slots` is the mask (comma-separated slots, or `all` for 144 actions). A target
  outside it stops the run, so a mask never silently drops labels.
- `--reward` exists because `Windows` computes rewards from every shard; BC reads none.
  `score_delta` for recorded shards, `dataset_reward` for imported ones (DQN-Replay).
  Imported Atari frames are ALE's gray palette, not `RetroEnv`'s BT.601 luma (harness
  docs/recording-format.md), so a checkpoint trained on them sees shifted gray levels when
  `gth evaluate` plays the `atari-` games: a low score there may be that shift.
- All shards must share `obs_size`, `channels`, `grayscale`, `maxpool`, `frameskip`, `crop`,
  `orientation` and `interpolation`; the checkpoint records them (all but the last three
  become the policy's `obs_requirements`). Labels' `confidence` (IDM
  shards) isn't used yet.
- `--seed` seeds torch and the window order: a CPU run is repeatable (tested).

It writes `RUN/model.pt` (never commit it) and `RUN/train.json`: the config, the settings, the
loss and batch accuracy every 50 steps, and `samples_per_s` from the first batch on, with
`data_s` the time spent waiting for batches. The rate includes the device's warm-up (MPS
compiles its kernels in the first steps), so short runs understate the steady rate a little.

### The testcore smoke (`bc_smoke`)

`bc_smoke` records a scripted expert on the harness's test core (the white square swept 8
steps right holding `bomb`, 8 steps left, tracked from the actions played, never from RAM),
exports it as an 84x84 gray max-pooled shard at frame skip 4 (the Atari presets'
observations), trains each torso, checks the clone closed-loop against the expert, and plays
it with `gth evaluate` (`jowa2025-v2` on the test core with the `harness` action set). It prints
one JSON line per torso: the training rate, the final loss and accuracy, the closed-loop
agreement and the evaluation's ms per step, and exits 1 when a torso's agreement is below
95%. The CPU tests train the Nature torso to clone the expert and play it through
`gth evaluate`; `check.sh --mps` runs the smoke on MPS.

The smoke's 300 training steps don't settle the loss either (the CPU clone test's fragility,
see "Testing" below), but its check doesn't depend on it: it gates on closed-loop agreement,
not on a loss. Measured on MPS with `bc_settle` (2026-11-29, under the Mac GPU slot; the
smoke's settings, batch 64, seeds 0-7, both torsos; peak RSS 0.6 GB):

    PYTHONPATH=lib runs/gthbaselines/.venv/bin/python -m gthbaselines.bc_settle --out DIR \
        --core-path LIB --device mps --torsos nature impala --steps 300 600 --seeds 8 --threads 1

At 300 steps the second half still spikes (worst logged loss 0.072 for Nature, 0.097
for IMPALA) while the final loss is at most 0.0035 and every run's agreement is 1.0; at 600
steps the worst second-half loss is 0.0035 (Nature) and 0.0001 (IMPALA). So the smoke keeps
300 steps, which its speed table is measured at, and its agreement check.

Speed (Mac, M-series, torch 2.14.1, 84x84 gray, k = 4, 300 steps; training samples per
second, warm-up included, measured by `bc_smoke` on 2,000 expert samples):

| Device, batch | `nature` | `impala` |
|---|---|---|
| CPU (4 threads), 32 | about 1,950 | about 300 |
| MPS, 32 | about 2,300 | about 1,800 |
| MPS, 64 (`check.sh --mps`) | about 7,000 | about 2,400 |
| MPS, 128 | about 12,000 | about 2,400 |
| MPS, 256 | about 15,700 | about 2,500 |

On MPS the Nature torso scales with the batch and IMPALA is bound at about 2,500 samples/s
from batch 64 on; waiting for batches (`data_s`) is under 10% of the time. Playing costs
about 1.2 ms a step on MPS and 0.2 ms (Nature) or 0.9 ms (IMPALA) on the CPU.

## Testing

The research repo has no CI, so `check.sh` is the check: run it on every commit that touches
`lib/gthbaselines`, from the repo root:

    lib/gthbaselines/check.sh           # set up if needed, then the CPU tests (~50 s once set up)
    lib/gthbaselines/check.sh --mps     # also the testcore smokes on MPS: needs the Mac GPU slot
    lib/gthbaselines/check.sh --cuda    # also the JOWA smokes on CUDA: Windows, TheaterPC's GPU slot
    lib/gthbaselines/check.sh --setup   # set up only

It builds everything under the git-ignored `runs/gthbaselines/`: a pinned uv, the venv from
`requirements.txt` on macOS or `requirements-windows-cuda.txt` on Windows (rebuilt when the
file changes), upstream JOWA and the harness at their pinned commits (`GTHB_JOWA_URL` and
`GTH_HARNESS_URL` override their remotes, for a local clone or an offline setup; the pinned
commit must be in it), the harness's extension module and test
core. It fetches the tokenizer and JOWA-40M into `$JOWA_WEIGHTS_DIR` when missing. The first
run takes about 10 minutes and 1.5 GB on macOS (more on Windows, where CUDA torch's wheel
alone is about 2 GB; see "Windows and CUDA" below). `--cuda` is refused on macOS, and `--mps`
on Windows.

The BC-CNN tests check the mask, the Atari table against the harness's
`GameConfig.from_atari`, both torsos' shapes, checkpoints, the policy's refusals, masking,
sampling and action sets, and train on a testcore expert's shard on the CPU (the smoke above):
the Nature torso clones it and plays through `gth evaluate`, IMPALA trains, training is
repeatable, and the trainer's refusals. Runs on different platforms part after about 70
steps (CPU float rounding), so the clone test trains until the loss has settled (600 steps) and
checks every loss logged in the second half, not just the last: at 300 steps it still spiked,
and passed or failed by the platform's luck. `--mps` also runs the BC-CNN smoke on MPS.

The JOWA tests (`tests/`) check the weights' hashes, loading upstream JOWA, the LPIPS loss and
the task-row registry (above), the argument refusals,
and the real JOWA-40M on the CPU: the same actions as upstream's own `Agent.act` loop,
determinism, the seeded epsilon and dropout draws, the action mask, the sliding
context, beam search, bfloat16 autocast, and the testcore smoke through `gth evaluate`
(greedy, and a few steps of beam search, with the smoke's refusals of mismatched beam flags).
`--mps` runs the JOWA smoke on MPS in both precisions. Without CUDA, a test checks that
`device="cuda"` is refused; `--cuda` runs the JOWA smoke on CUDA, greedy in both precisions and
beam search (2 beams, horizon 2) in bfloat16 autocast.

To move a pin: change `JOWA_COMMIT` in both `check.sh` and `_jowa_upstream.py`, or
`HARNESS_COMMIT` in `check.sh`, and rerun `check.sh`. To change a dependency, edit the direct
list in `requirements.txt`'s header and regenerate it, then `requirements-windows-cuda.txt`,
with the commands written in their headers.

### Windows and CUDA (TheaterPC)

`check.sh` also runs in Git Bash on Windows, where the venv is `requirements-windows-cuda.txt`'s:
the same pins with torch's cu130 build (about 2 GB) and the torchvision that index has. It needs
`GTHB_PYTHON`, a CPython 3.12 `python.exe`, because a non-admin can't use the junction uv's own
Python install makes (os error 448); on TheaterPC that interpreter's path is in
`D:\research\tools\python312.txt` (`D:\research\tools\setup.ps1` installs it, with uv and Rust).
Check the repo out with `core.autocrlf=false` (Git for Windows defaults it to true, and bash
can't run a CRLF `check.sh`), and set `JOWA_WEIGHTS_DIR` to a directory on D: there.
Git for Windows has git-lfs, which smudges LFS pointers whenever files are checked out, so
`check.sh` sets `GIT_LFS_SKIP_SMUDGE=1` on its checkout (and fetch) of upstream JOWA, whose
checkpoints are pointers into a repository with LFS disabled (the weights come from
`jowa_weights.py`); set it on clone and checkout for a manual clone too.

    GTHB_PYTHON="$(cat /d/research/tools/python312.txt)" JOWA_WEIGHTS_DIR=D:/research/jowa \
        lib/gthbaselines/check.sh --cuda
