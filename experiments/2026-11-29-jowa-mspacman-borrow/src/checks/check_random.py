"""check_random (Hypothesis, derandomize=True): atari_random returns only 0-17, repeats under
the same seed, and over 18,000 draws each action's share is within 0.01 of 1/18."""

from collections import namedtuple

import numpy as np
from hypothesis import given, settings, strategies as st

from atari_random import AtariRandomPolicy

Game = namedtuple("Game", "game_id n_actions atari_actions mapped_slots")
FULL = Game("atari-ms-pacman", 18, tuple(range(18)), ("shot",))


def draws(seed, n, policy_seed=0):
    p = AtariRandomPolicy(policy_seed=policy_seed)
    p.reset(seed, FULL)
    obs = np.zeros((4, 84, 84, 1), dtype=np.uint8)
    return [p.act(obs) for _ in range(n)]


@settings(derandomize=True, max_examples=50, deadline=None, database=None)
@given(seed=st.integers(0, 2**63 - 1), policy_seed=st.integers(0, 2**31 - 1))
def check_range_and_repeat(seed, policy_seed):
    a = draws(seed, 200, policy_seed)
    assert all(isinstance(x, int) and 0 <= x <= 17 for x in a), a
    assert a == draws(seed, 200, policy_seed + 1), "the seeded reset must decide the stream"


@settings(derandomize=True, max_examples=10, deadline=None, database=None)
@given(seed=st.integers(0, 2**63 - 1))
def check_uniform(seed):
    counts = np.bincount(draws(seed, 18000), minlength=18)
    shares = counts / 18000.0
    assert counts.size == 18 and np.all(np.abs(shares - 1 / 18) <= 0.01), shares


def check_refuses_minimal():
    p = AtariRandomPolicy(policy_seed=0)
    try:
        p.reset(0, Game("atari-ms-pacman", 9, (0, 2, 3, 4, 5, 6, 7, 8, 9), ("shot",)))
    except ValueError:
        return
    raise AssertionError("atari_random accepted a 9-action game")


def main():
    check_range_and_repeat()
    check_uniform()
    check_refuses_minimal()
    print("check_random: ok (range 0-17, repeatable, shares within 0.01 of 1/18 over 18,000)")


if __name__ == "__main__":
    main()
