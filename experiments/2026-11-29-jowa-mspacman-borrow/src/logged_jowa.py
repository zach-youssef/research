"""`gthbaselines.jowa_policy.JowaPolicy` with the action log (`action_log`) added.

Same kwargs, id, checkpoint and actions as JowaPolicy: it only appends each step's ALE action
(JowaPolicy's ``_last``, before its index map) to EXP_ACTION_LOG, so the run can report each
arm's action shares, which `gth evaluate` doesn't record.
"""

import action_log
from gthbaselines.jowa_policy import JowaPolicy


class LoggedJowaPolicy(JowaPolicy):
    def reset(self, seed, game):
        super().reset(seed, game)
        if getattr(self, "_action_log", None) is None:
            self._action_log = action_log.open_log()
        if self._action_log is not None:
            self._action_log.write(bytes([action_log.EPISODE]))

    def act(self, obs):
        index = super().act(obs)
        log = getattr(self, "_action_log", None)
        if log is not None:
            log.write(bytes([self._last]))
        return index
