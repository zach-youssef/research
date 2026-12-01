"""The R0 rollout policies `rollouts.play` plays (plan "R0 rollouts"): `ScriptedPolicy` (fire
held, a dodge heuristic over screen pixels, a bomb on a timer) and `RandomPolicy` (uniform
flat actions). Both take only observations, never RAM, as the harness requires.

Seeds: the protocol's policy seed is the history index ``h``; the policy counts its episodes,
and attempt ``a`` (0-based) of history ``h`` draws from ``numpy.random.default_rng(1000 + 8 h
+ a)`` (the plan's rollout seed), whatever seed the runner passes to ``reset``. So an attempt's
inputs depend only on (h, a) and the frames, and a rerun replays it. A history tops up
attempts the player fit drops (``rollouts.driver``) with attempts 8-15, seeded ``2000 + 8 h +
(a - 8)``: ``1000 + 8 h + a`` would reuse history ``h + 1``'s seeds (a deviation from the plan,
which has 8 attempts per history). ``first_attempt`` starts the count at ``a``.

`ScriptedPolicy`, per decision (every `DECISION` frames, played as a chunk):

- **Shot**: tapped, `TAP` frames on and `TAP` off (both games fire once on a held button, so
  "fire held" is a tap; games/<g>/README.md "Buttons").
- **Ship position**: dead reckoning. The ship is held against the bottom edge (every move but
  the bob has a down component), so only its x is estimated, from the moves made and the game's ship
  speed (`SHIP_SPEED`, px per frame at native resolution, measured once from the sprite
  stream: 2 on both boards, ``extract.roles`` on the first scripted histories; it is a constant
  of the game, not a policy input). Every `RESYNC_S` seconds the
  ship runs to the left edge, where the estimate is exact again (a death or the intro moves
  the ship without the policy knowing).
- **Dodge**: the danger is motion. The previous decision's frame is shifted down by the
  vertical scroll that best explains the current one (the background), and what still differs
  in a band above the ship is a moving thing: an enemy or a bullet. Columns within
  `OWN_SHOT_HALF` px of the ship are left out (its own shots stream there). The policy moves
  to whichever of left, stay or right has the least danger around where the ship would end
  up, with a pull toward the centre and a seeded wander so attempts differ.
- **Bob**: one decision in every `BOB_EVERY` moves up instead of down (the x move is kept), and
  the next one brings the ship back to the edge: about `DECISION` x 2 native px, well inside
  the danger band. Pinned against the edge, a down input moves nothing, and `extract.r0`'s
  player fit (``roles.controlled``) then can't tell a short attempt is driven by the inputs.
- **Bomb**: on a timer, every `BOMB_S` seconds with seeded jitter.

Observations: the raw screen, RGB, at `OBS_SIZE` (the protocol must keep the board's
orientation, 0 in the harness's stub configs, where the game's up is raw +x); the policy turns
it upright itself (`upright`).
"""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np

try:  # the harness's types under its Python; a stand-in for the CPU checks (3.9)
    from gtharness.policies import ObsRequirements
except ImportError:  # pragma: no cover - only outside the harness env
    class ObsRequirements:  # type: ignore[no-redef]
        def __init__(self, **kw: Any) -> None:
            self.__dict__.update(kw)

__all__ = ["ScriptedPolicy", "RandomPolicy", "OBS_SIZE", "attempt_seed", "upright"]

OBS_SIZE = (112, 160)
"""(height, width) of the policy's observation: the raw 224x320 screen at half size."""
NATIVE_WIDTH = 224
"""The upright screen's native width (px), the unit of `SHIP_SPEED`."""

UP, UP_RIGHT, RIGHT, DOWN_RIGHT, DOWN, DOWN_LEFT, LEFT, UP_LEFT = 1, 2, 3, 4, 5, 6, 7, 8
SHOT, BOMB = 1, 2

DECISION = 6
"""Frames per decision (one chunk); also the shot's tap period."""
TAP = 3
"""Frames the shot is held, then released, in each decision."""
SHIP_SPEED = {"gunbird": 2.0, "s1945": 2.0}
"""The ship's speed (native px per frame) along x, measured from the sprite stream."""
RESYNC_S = 8.0
"""Seconds between runs to the left edge."""
BOMB_S = 12.0
"""Mean seconds between bombs; each gap is uniform in [0.5, 1.5] x this."""
WANDER_P = 0.15
"""Chance per decision to start a wander: a random direction for 2-6 decisions."""
OWN_SHOT_HALF = 4
"""Half-width (obs px) of the column above the ship that its own shots fill."""
BAND = (8, 56)
"""Rows (obs px above the bottom) the danger is read from."""
DIFF_THRESHOLD = 48
"""A pixel moved when its summed RGB difference after scroll compensation exceeds this."""
MAX_SCROLL = 6
"""Largest vertical scroll (obs px per decision) the compensation tries."""
BOB_EVERY = 4
"""Decisions per bob cycle: the first moves up, the rest down."""
FPS = 60


ATTEMPTS = 8
"""Attempts per history in the plan; the seeds of attempts ``ATTEMPTS`` to ``MAX_ATTEMPTS - 1``
(top-ups) come from a second range."""
MAX_ATTEMPTS = 16


def attempt_seed(history: int, attempt: int) -> int:
    """The rollout seed for attempt ``attempt`` (0-based) of history ``history``: the plan's
    ``1000 + 8 h + a`` for the first ``ATTEMPTS``, then ``2000 + 8 h + (a - ATTEMPTS)``."""
    if not 0 <= attempt < MAX_ATTEMPTS:
        raise ValueError("attempt %d outside 0..%d" % (attempt, MAX_ATTEMPTS - 1))
    if attempt < ATTEMPTS:
        return 1000 + 8 * history + attempt
    return 2000 + 8 * history + attempt - ATTEMPTS


class RandomPolicy:
    """A uniformly random flat action every frame, seeded per attempt (`attempt_seed`)."""

    checkpoint_sha256 = None
    obs_requirements = ObsRequirements(size=None, grayscale=None, maxpool=None,
                                       frame_stack=None, frameskip=1, action_set="harness")

    def __init__(self, *, policy_seed: int, first_attempt: int = 0) -> None:
        self.history = int(policy_seed)
        self.id = "r0-random-v1 h=%d" % self.history
        self._attempt = int(first_attempt) - 1
        self._rng = np.random.default_rng(attempt_seed(self.history, 0))
        self._n = 144

    def reset(self, seed: Optional[int], game: Any) -> None:
        del seed
        self._attempt += 1
        self._rng = np.random.default_rng(attempt_seed(self.history, self._attempt))
        self._n = int(game.n_actions)

    def act(self, obs: np.ndarray) -> int:
        del obs
        return int(self._rng.integers(self._n))


def upright(frame: np.ndarray) -> np.ndarray:
    """A raw frame ([h, w, c], the game's up to the right) turned a quarter left: upright."""
    return np.rot90(frame, k=1)


def scroll_residual(prev: np.ndarray, cur: np.ndarray, max_scroll: int = MAX_SCROLL) -> np.ndarray:
    """Per-pixel summed |RGB difference| between ``cur`` and ``prev`` shifted down by the
    scroll in 0..max_scroll that minimises the total (int32 [h, w]; the top rows the shift
    uncovers are 0)."""
    p = prev.astype(np.int16)
    c = cur.astype(np.int16)
    best, best_total = None, None
    for s in range(max_scroll + 1):
        d = np.zeros(c.shape[:2], dtype=np.int32)
        d[s:] = np.abs(c[s:] - p[:c.shape[0] - s]).sum(axis=2)
        total = int(d[s:].sum()) // max(1, c.shape[0] - s)
        if best_total is None or total < best_total:
            best, best_total = d, total
    assert best is not None
    return best


class ScriptedPolicy:
    """Fire held (tapped), a pixel dodge and a bomb timer; see the module docstring."""

    checkpoint_sha256 = None
    obs_requirements = ObsRequirements(size=OBS_SIZE, grayscale=False, maxpool=False,
                                       frame_stack=1, frameskip=1, action_set="harness")

    def __init__(self, *, policy_seed: int, first_attempt: int = 0) -> None:
        self.history = int(policy_seed)
        self.id = "r0-scripted-v2 h=%d" % self.history
        self._attempt = int(first_attempt) - 1
        self._start_episode(None)

    def _start_episode(self, game_id: Optional[str]) -> None:
        self._rng = np.random.default_rng(attempt_seed(self.history, max(self._attempt, 0)))
        self._game = game_id
        w = OBS_SIZE[0]                                       # upright width
        self._w = w
        speed = SHIP_SPEED.get(game_id or "", 2.0)
        self._step_px = speed * DECISION * w / NATIVE_WIDTH   # obs px per decision
        self._x = w / 2.0
        self._prev: Optional[np.ndarray] = None
        self._t = 0                                           # decisions this episode
        self._resync_at = int(RESYNC_S * FPS / DECISION)
        self._resync_left = 0
        self._bomb_at = self._next_bomb(0)
        self._wander_dir = 0
        self._wander_left = 0

    def _next_bomb(self, t: int) -> int:
        return t + int(BOMB_S * FPS / DECISION * self._rng.uniform(0.5, 1.5))

    def reset(self, seed: Optional[int], game: Any) -> None:
        del seed
        self._attempt += 1
        self._start_episode(str(game.game_id))

    def _danger(self, residual: np.ndarray) -> np.ndarray:
        """Moving pixels per column in the band above the ship, own-shot columns zeroed."""
        h = residual.shape[0]
        band = residual[h - BAND[1]:h - BAND[0]] > DIFF_THRESHOLD
        col = band.sum(axis=0).astype(np.float64)
        x = int(round(self._x))
        col[max(0, x - OWN_SHOT_HALF):x + OWN_SHOT_HALF + 1] = 0.0
        return col

    def _choose(self, col: np.ndarray) -> int:
        """-1, 0 or +1: the x move with the least danger around where the ship ends up."""
        w = self._w
        half = max(4, int(self._step_px * 1.5))
        costs = []
        for m in (-1, 0, 1):
            x = min(max(self._x + m * self._step_px, 0.0), w - 1.0)
            lo, hi = int(max(0, x - half)), int(min(w, x + half + 1))
            centre = abs(x - w / 2.0) / (w / 2.0)
            costs.append(float(col[lo:hi].sum()) + 2.0 * centre + 0.01 * abs(m))
        return (-1, 0, 1)[int(np.argmin(costs))]

    def act(self, obs: np.ndarray) -> List[int]:
        frame = upright(obs[-1])
        move = 0
        if self._resync_left > 0:
            self._resync_left -= 1
            move = -1
        elif self._t >= self._resync_at:
            self._resync_left = int(np.ceil(self._w / self._step_px)) + 1
            self._resync_at = self._t + int(RESYNC_S * FPS / DECISION)
            move = -1
        elif self._wander_left > 0:
            self._wander_left -= 1
            move = self._wander_dir
        elif self._rng.random() < WANDER_P:
            self._wander_dir = int(self._rng.choice((-1, 1)))
            self._wander_left = int(self._rng.integers(2, 7)) - 1
            move = self._wander_dir
        elif self._prev is not None:
            move = self._choose(self._danger(scroll_residual(self._prev, frame)))
        self._prev = frame
        self._x = min(max(self._x + move * self._step_px, 0.0), self._w - 1.0)
        if self._t % BOB_EVERY == 0:
            direction = {-1: UP_LEFT, 0: UP, 1: UP_RIGHT}[move]
        else:
            direction = {-1: DOWN_LEFT, 0: DOWN, 1: DOWN_RIGHT}[move]
        buttons_on = SHOT
        if self._t >= self._bomb_at:
            buttons_on |= BOMB
            self._bomb_at = self._next_bomb(self._t)
        self._t += 1
        on = direction * 16 + buttons_on
        off = direction * 16
        return [on] * TAP + [off] * (DECISION - TAP)
