"""ALE data: labelled transitions from four Atari fixed shooters under a uniform random policy."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GAMES = ["SpaceInvaders", "DemonAttack", "Phoenix", "Galaxian"]

# Shared 6-class label: {none, left, right} x {no fire, fire}. label = 3 * fire + move.
MOVES = ["none", "left", "right"]
LABEL_NAMES = ["NOOP", "LEFT", "RIGHT", "FIRE", "LEFTFIRE", "RIGHTFIRE"]
N_CLASSES = 6


def label_of(move: int, fire: int) -> int:
    return 3 * fire + move


# ALE action meaning -> (move, fire); every other meaning (UP, DOWN, DOWNFIRE, ...) is never sampled.
MEANING_MOVE_FIRE = {
    "NOOP": (0, 0), "LEFT": (1, 0), "RIGHT": (2, 0),
    "FIRE": (0, 1), "LEFTFIRE": (1, 1), "RIGHTFIRE": (2, 1),
}


def move_fire_of_meaning(meaning: str) -> tuple[int, int] | None:
    return MEANING_MOVE_FIRE.get(meaning)


def action_map(meanings: list[str]) -> dict[int, int]:
    """Map shared label -> ALE action index, from the env's minimal action set meanings."""
    out: dict[int, int] = {}
    for idx, m in enumerate(meanings):
        mf = move_fire_of_meaning(m)
        if mf is None:
            continue
        lab = label_of(*mf)
        if lab in out:
            raise ValueError(f"two ALE actions map to label {lab}: {meanings}")
        out[lab] = idx
    if sorted(out) != list(range(N_CLASSES)):
        raise ValueError(f"missing shared actions in {meanings}")
    return out


def make_env(game: str):
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    return gym.make(
        f"ALE/{game}-v5",
        obs_type="rgb",
        frameskip=4,
        repeat_action_probability=0.0,
        full_action_space=False,
    )


def game_meanings(game: str) -> list[str]:
    env = make_env(game)
    try:
        return list(env.unwrapped.get_action_meanings())
    finally:
        env.close()


@dataclass
class Episode:
    game: int          # game index
    episode: int       # episode index within the game
    seed: int
    frames: np.ndarray  # (T+1, 210, 160, 3) uint8
    labels: np.ndarray  # (T,) int64 shared labels; pair i is (frames[i], frames[i+1])
    n_noop: int
    ended_early: bool


def episode_seed(game_idx: int, ep: int) -> int:
    return 1000 * game_idx + ep


def generate_episode(env, amap: dict[int, int], game_idx: int, ep: int, steps: int) -> Episode:
    seed = episode_seed(game_idx, ep)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    n_noop = int(rng.integers(0, 31))
    noop = amap[label_of(0, 0)]
    for _ in range(n_noop):
        obs, _, term, trunc, _ = env.step(noop)
        if term or trunc:
            obs, _ = env.reset(seed=seed + 100000)
    frames = [obs]
    labels = []
    ended = False
    for _ in range(steps):
        lab = int(rng.integers(0, N_CLASSES))
        obs, _, term, trunc, _ = env.step(amap[lab])
        frames.append(obs)
        labels.append(lab)
        if term or trunc:
            ended = True
            break
    return Episode(game_idx, ep, seed, np.stack(frames).astype(np.uint8), np.asarray(labels, np.int64),
                   n_noop, ended)


def generate_game(game_idx: int, n_episodes: int, steps: int):
    """Yield the episodes of one game, in order."""
    game = GAMES[game_idx]
    env = make_env(game)
    try:
        amap = action_map(list(env.unwrapped.get_action_meanings()))
        for ep in range(n_episodes):
            yield generate_episode(env, amap, game_idx, ep, steps)
    finally:
        env.close()
