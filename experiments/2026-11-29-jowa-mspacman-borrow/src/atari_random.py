"""Arm R's policy, ``atari-random-full18-v1``: uniform over ALE's 18 actions.

The harness's ``random-v1`` draws flat harness actions only (``action_set="harness"``), so it
can't play the experiment's ``atari_full`` protocol next to the JOWA arms. This one draws each
step's ALE action uniformly from 0..17 with numpy's PCG64, reseeded at every seeded `reset`
(the harness seeds a pair's first episode; chained later episodes continue the stream).

Two side outputs, both off unless their environment variable is set, neither changing an
action: the action log (`action_log`), and EXP_CAPTURE_FRAMES, a ``.npy`` path that receives
the newest 84x84 frame of the first RECON_FRAMES `act` calls of the first episode (for the
tokenizer's reconstruction ratio: arm R's MsPacman frames, the load gate's Seaquest frames).
"""

import os

import numpy as np

import action_log
from config import RECON_FRAMES

try:  # the checks import this module in the experiment's venv, which has no harness
    from gtharness.policies import ObsRequirements
except ImportError:  # pragma: no cover
    ObsRequirements = None

ATARI_ACTIONS = 18


class AtariRandomPolicy:
    id = "atari-random-full18-v1"
    """Bumped whenever the actions drawn for the same seed change."""
    checkpoint_sha256 = None
    obs_requirements = (
        ObsRequirements(
            size=None,
            grayscale=None,
            maxpool=None,
            frame_stack=None,
            frameskip=None,
            action_set="atari_full",
        )
        if ObsRequirements is not None
        else None
    )

    def __init__(self, *, policy_seed):
        self._rng = np.random.Generator(np.random.PCG64(policy_seed))
        self._log = None
        self._episode = 0
        self._frames = []
        self._capture = os.environ.get("EXP_CAPTURE_FRAMES")

    def reset(self, seed, game):
        if seed is not None:
            self._rng = np.random.Generator(np.random.PCG64(seed))
        if game.atari_actions != tuple(range(ATARI_ACTIONS)):
            raise ValueError("%s: %s ALE actions; atari-random-full18-v1 plays all 18 (atari_full)"
                             % (game.game_id, game.atari_actions))
        self._episode += 1
        if self._log is None:
            self._log = action_log.open_log()
        if self._log is not None:
            self._log.write(bytes([action_log.EPISODE]))

    def act(self, obs):
        if self._capture and self._episode == 1 and len(self._frames) < RECON_FRAMES:
            self._frames.append(np.array(obs[-1, :, :, 0], dtype=np.uint8))
            # Saved at every frame, since an episode may end (or hit a cap) before 64.
            np.save(self._capture, np.stack(self._frames))
        action = int(self._rng.integers(ATARI_ACTIONS))
        if self._log is not None:
            self._log.write(bytes([action]))
        return action
