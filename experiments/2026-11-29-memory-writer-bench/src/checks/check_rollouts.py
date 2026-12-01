"""The R0 rollout code without the harness or ROMs (``rollouts.policy``, ``rollouts.games``
and ``rollouts.play``'s loop on synthetic input): the generated reset replaces only a stub's
`[reset]` and `[episode]` and refuses anything else; the policies' seeds follow the plan
(``1000 + 8 h + a``, top-ups ``2000 + 8 h + a - 8``) and replay; the scripted policy's chunks
tap the shot, hold the ship down but for the bob, bomb on its timer and dodge motion, and the
bob changes only the vertical part of each move; `upright` and `scroll_residual` on hand-made
frames; the episode loop's game-over tail on a fake env."""

import numpy as np

import _util  # noqa: F401

from rollouts import games, play
from rollouts import policy as P

STUB = """[game]
id = "demo"

[ram]
lives = { address = "0x10", type = "u8" }

[reset]
script = [{ press = [], frames = 1 }]

[episode]
terminate = "0"
"""


class _Game:
    def __init__(self, game_id: str = "gunbird", n_actions: int = 144) -> None:
        self.game_id, self.n_actions = game_id, n_actions


def _configs() -> None:
    text = games.config_text(STUB)
    head = STUB[:STUB.index("\n[reset]") + 1]
    assert text.startswith(head), "the sections before [reset] changed"
    assert text.count("[reset]") == 1 and text.count("[episode]") == 1
    assert '{ press = ["select"], frames = 8 }' in text and '{ press = ["b"], frames = 8 }' in text
    assert 'terminate = "0"' in text
    for bad in (STUB.replace('terminate = "0"', 'terminate = "lives == 0"'),   # not a stub
                STUB + "\n[extra]\nx = 1\n",                                    # a new section
                STUB.replace("[reset]", "[start]")):                            # no [reset]
        try:
            games.config_text(bad)
        except ValueError:
            continue
        raise AssertionError("config_text accepted %r" % bad[-40:])


def _random() -> None:
    assert [P.attempt_seed(h, a) for h, a in ((0, 0), (0, 7), (1, 0), (5, 7), (0, 8), (5, 15))] \
        == [1000, 1007, 1008, 1047, 2000, 2047]
    seeds = [P.attempt_seed(h, a) for h in range(6) for a in range(P.MAX_ATTEMPTS)]
    assert len(set(seeds)) == len(seeds), "two attempts share a seed"
    for bad in (-1, P.MAX_ATTEMPTS):
        try:
            P.attempt_seed(0, bad)
        except ValueError:
            continue
        raise AssertionError("attempt_seed took attempt %d" % bad)
    top = P.RandomPolicy(policy_seed=3, first_attempt=8)
    top.reset(None, _Game(n_actions=144))
    assert [top.act(None) for _ in range(50)] == \
        np.random.default_rng(2024).integers(144, size=50).tolist(), "top-up attempt 8's seed"
    runs = []
    for _ in range(2):
        pol = P.RandomPolicy(policy_seed=3)
        seqs = []
        for _attempt in range(2):
            pol.reset(12345, _Game(n_actions=144))   # the runner's seed doesn't matter
            seqs.append([pol.act(None) for _ in range(500)])
        runs.append(seqs)
    assert runs[0] == runs[1], "RandomPolicy doesn't replay"
    assert runs[0][0] != runs[0][1], "two attempts drew the same inputs"
    flat = np.array(runs[0][0])
    assert flat.min() >= 0 and flat.max() < 144
    first = np.random.default_rng(P.attempt_seed(3, 0)).integers(144, size=500).tolist()
    assert runs[0][0] == first, "attempt 0 isn't seeded 1000 + 8 h"


def _frames(n: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    h, w = P.OBS_SIZE
    return [rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8) for _ in range(n)]


def _scripted() -> None:
    frames = _frames(300, 7)
    outs = []
    for _ in range(2):
        pol = P.ScriptedPolicy(policy_seed=1)
        pol.reset(None, _Game())
        outs.append([pol.act(f[None]) for f in frames])
    assert outs[0] == outs[1], "ScriptedPolicy doesn't replay"
    bombs = 0
    for chunk in outs[0]:
        assert len(chunk) == P.DECISION
        on, off = chunk[0], chunk[-1]
        assert chunk[:P.TAP] == [on] * P.TAP and chunk[P.TAP:] == [off] * (P.DECISION - P.TAP)
        assert on & P.SHOT and not off & 0xF, "the shot isn't tapped"
        assert on >> 4 == off >> 4
        bombs += bool(on & P.BOMB)
    for t, chunk in enumerate(outs[0]):
        want = (P.UP_LEFT, P.UP, P.UP_RIGHT) if t % P.BOB_EVERY == 0 else \
            (P.DOWN_LEFT, P.DOWN, P.DOWN_RIGHT)
        assert chunk[0] >> 4 in want, "decision %d: direction %d off the bob cycle" % (
            t, chunk[0] >> 4)
    period = P.BOMB_S * P.FPS / P.DECISION
    n = len(outs[0])
    assert n // int(1.5 * period) <= bombs <= n // int(0.5 * period) + 1, bombs


def _x_move(direction: int) -> int:
    return {P.UP_LEFT: -1, P.DOWN_LEFT: -1, P.UP: 0, P.DOWN: 0, P.UP_RIGHT: 1,
            P.DOWN_RIGHT: 1}[direction]


def _bob() -> None:
    """The bob leaves the x moves, shots and bombs as they were without it."""
    frames = _frames(300, 11)
    runs = []
    every = P.BOB_EVERY
    try:
        for bob_every in (every, 10 ** 9):          # 10 ** 9: a bob only at decision 0
            P.BOB_EVERY = bob_every
            pol = P.ScriptedPolicy(policy_seed=2)
            pol.reset(None, _Game())
            runs.append([pol.act(f[None]) for f in frames])
    finally:
        P.BOB_EVERY = every
    bobbed, plain = runs
    assert [_x_move(c[0] >> 4) for c in bobbed] == [_x_move(c[0] >> 4) for c in plain]
    assert [[a & 0xF for a in c] for c in bobbed] == [[a & 0xF for a in c] for c in plain]
    ups = sum(c[0] >> 4 in (P.UP_LEFT, P.UP, P.UP_RIGHT) for c in bobbed)
    assert ups == -(-len(bobbed) // every), ups


def _geometry() -> None:
    raw = np.zeros((4, 6, 3), np.uint8)
    raw[1, 5] = 255                       # the game's up is raw +x
    up = P.upright(raw)
    assert up.shape == (6, 4, 3) and up[0, 1, 0] == 255, "upright doesn't put raw +x on top"
    rng = np.random.default_rng(0)
    prev = rng.integers(0, 256, size=(40, 30, 3)).astype(np.uint8)
    cur = np.zeros_like(prev)
    cur[3:] = prev[:-3]                   # the background scrolled down 3 px
    assert P.scroll_residual(prev, cur).sum() == 0, "a pure scroll leaves a residual"
    cur[20:24, 10:14] = 255 - cur[20:24, 10:14]   # and something moved
    res = P.scroll_residual(prev, cur)
    assert (res[20:24, 10:14] > 0).all() and res.sum() == res[20:24, 10:14].sum()


def _dodge() -> None:
    pol = P.ScriptedPolicy(policy_seed=0)
    pol.reset(None, _Game())
    w = pol._w
    col = np.zeros(w)
    x = int(pol._x)
    col[x + 4:x + 30] = 50.0                # danger right of the ship
    assert pol._choose(col) == -1
    col = np.zeros(w)
    col[x - 30:x - 4] = 50.0                # danger left of the ship
    assert pol._choose(col) == 1
    assert pol._choose(np.zeros(w)) == 0    # nothing moving at the centre: stay


class _FakeEnv:
    """``lives`` drops to 0 at step ``die_at`` (from 1 at reset); ``truncated`` at step
    ``cap``. Records the actions it was given."""

    def __init__(self, die_at: int, cap: int) -> None:
        self.die_at, self.cap, self.t, self.actions = die_at, cap, 0, []

    def info(self) -> dict:
        return {"ram": {"lives": 0 if self.t >= self.die_at else 1, "score": self.t},
                "episode_frame": self.t}

    def step(self, action: int):
        self.t += 1
        self.actions.append(action)
        return np.zeros((1, 1, 3), np.uint8), 0.0, False, self.t >= self.cap, self.info()


class _ChunkPolicy:
    def act(self, obs) -> list:
        return [7, 7, 7]


def _loop() -> None:
    """The game-over tail: ``tail`` neutral frames after lives reach 0, none counted before;
    lives 0 at the reset itself doesn't end an episode before a step; the cap cuts the tail."""
    tail = play.GAME_OVER_TAIL
    env = _FakeEnv(die_at=10, cap=10 ** 6)
    ep = play.run_episode(env, _ChunkPolicy(), np.zeros((1, 1, 3)), env.info())
    assert (ep["steps"], ep["tail"], ep["terminated"], ep["truncated"]) == \
        (10 + tail, tail, True, False), ep
    assert env.actions == [7] * 10 + [0] * tail, env.actions[:12]
    env = _FakeEnv(die_at=0, cap=10 ** 6)       # a game-over screen at the reset
    ep = play.run_episode(env, _ChunkPolicy(), np.zeros((1, 1, 3)), env.info())
    assert ep["steps"] == 1 + tail and env.actions[0] == 7, ep
    env = _FakeEnv(die_at=10, cap=30)          # the cap inside the tail
    ep = play.run_episode(env, _ChunkPolicy(), np.zeros((1, 1, 3)), env.info())
    assert (ep["steps"], ep["tail"], ep["terminated"], ep["truncated"]) == \
        (30, 20, False, True), ep
    env = _FakeEnv(die_at=10 ** 6, cap=25)     # the cap before any game over
    ep = play.run_episode(env, _ChunkPolicy(), np.zeros((1, 1, 3)), env.info())
    assert (ep["steps"], ep["tail"], ep["truncated"]) == (25, 0, True), ep


def run() -> str:
    _configs()
    _random()
    _scripted()
    _bob()
    _geometry()
    _dodge()
    _loop()
    return ("stub reset replaced, 3 bad configs refused; seeds 1000 + 8 h + a (top-ups 2000 + "
            "8 h + a - 8) distinct and replay; "
            "scripted chunks tap, hold down with a bob that leaves x, shot and bomb alone, bomb on "
            "the timer and dodge; the play loop's tail, guard and cap on a fake env")
