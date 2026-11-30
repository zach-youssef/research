"""The upstream path's raw frames for one Atari game (the pinned ale-py venv: numpy and ale-py
only; plan.md, "Atari, upstream path").

    python src/launch.py upstream --game G --rom-dir R --out DIR --n N

`ale_py.ALEInterface` directly: repeat_action_probability 0, frameskip 1, the default mode and
difficulty, the minimal action set. Writes DIR/<game>.npz, atomically:
- `gray`, `rgb`: each sampled agent step's last 2 frames (`getScreenGrayscale`,
  `getScreenRGB`), for random play (actions uniform over the minimal set,
  `numpy.random.default_rng(0)`, 4 frames a step, a new game on game over) at the steps
  config.target_steps gives;
- `noop_gray`: the screens after 0, 1, ..., 4 x 64 + 8 NOOP frames from `reset_game()`, for
  the pixel check;
- `macsmoke_gray`: the mac-smoke recipe's 8 steps (20, 60, ..., 500) of seeded random play
  (`numpy.random.RandomState(0)`), last 2 frames each.
Pooling and the resize are done later, in the experiment's venv (prep.py), as upstream's
`AtariPreprocessing._pool_and_resize` does them.
"""

import argparse
import os
import sys

import numpy as np

import config as C


def make_ale(rom):
    from ale_py import ALEInterface

    ale = ALEInterface()
    ale.setInt("random_seed", 0)
    ale.setFloat("repeat_action_probability", 0.0)
    ale.setInt("frame_skip", 1)
    ale.setLoggerMode(__import__("ale_py").LoggerMode.Error)
    ale.loadROM(rom)
    return ale


def step(ale, action, gray, rgb):
    """One agent step of 4 frames; fills gray/rgb (2, ...) with its last 2 frames, as upstream's
    step loop does (it stops at a terminal frame, keeping what it fetched)."""
    for t in range(C.FRAMESKIP):
        ale.act(action)
        if t >= C.FRAMESKIP - 2:
            ale.getScreenGrayscale(gray[t - (C.FRAMESKIP - 2)])
            if rgb is not None:
                ale.getScreenRGB(rgb[t - (C.FRAMESKIP - 2)])
        if ale.game_over():
            break


def random_play(ale, pick, targets):
    actions = ale.getMinimalActionSet()
    h, w = ale.getScreenDims()
    want = set(targets)
    gray = np.zeros((len(targets), 2, h, w), np.uint8)
    rgb = np.zeros((len(targets), 2, h, w, 3), np.uint8)
    buf_g = np.zeros((2, h, w), np.uint8)
    buf_c = np.zeros((2, h, w, 3), np.uint8)
    ale.reset_game()
    k, games = 0, 1
    for s in range(1, max(targets) + 1):
        step(ale, actions[pick(len(actions))], buf_g, buf_c)
        if s in want:
            gray[k], rgb[k] = buf_g, buf_c
            k += 1
        if ale.game_over():
            ale.reset_game()
            games += 1
    return gray, rgb, games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--rom-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=C.N_FRAMES)
    a = ap.parse_args()
    path = os.path.join(a.out, a.game + ".npz")
    if os.path.exists(path):
        print("upstream %s: already written, skipped" % a.game)
        return 0
    os.makedirs(a.out, exist_ok=True)
    rom = os.path.join(a.rom_dir, a.game + ".bin")
    from ale_py import Action

    ale = make_ale(rom)  # each sequence on a freshly loaded ALE, as the harness core starts
    h, w = ale.getScreenDims()
    ale.reset_game()
    noop = np.zeros((C.FRAMESKIP * C.ATTRACT_STEPS + 9, h, w), np.uint8)
    ale.getScreenGrayscale(noop[0])
    for i in range(1, len(noop)):
        ale.act(Action.NOOP)
        ale.getScreenGrayscale(noop[i])

    targets = C.target_steps(a.game, a.n)
    rng = np.random.default_rng(C.UPSTREAM_SEED)
    gray, rgb, games = random_play(make_ale(rom), lambda k: int(rng.integers(k)), targets)

    rs = np.random.RandomState(0)
    mg, _, _ = random_play(make_ale(rom), lambda k: int(rs.randint(k)), list(C.MACSMOKE_STEPS))
    tmp = path + ".tmp.npz"
    np.savez(tmp, gray=gray, rgb=rgb, steps=np.asarray(targets), noop_gray=noop,
             macsmoke_gray=mg, games=games)
    os.replace(tmp, path)
    print("upstream %s: %d steps sampled over %d game(s)" % (a.game, len(targets), games))
    return 0


if __name__ == "__main__":
    sys.exit(main())
