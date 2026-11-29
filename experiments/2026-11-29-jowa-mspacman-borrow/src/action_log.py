"""Per-step ALE actions of a `gth evaluate` worker, for the action shares results.md reports.

`gth evaluate` writes no actions (episodes.jsonl has scores and step counts only), so the
experiment's policies append one byte per `act` (the ALE action, 0-17) and 0xFF at every
`reset` (an episode's start) to the file EXP_ACTION_LOG names, unbuffered, since the worker
process exits without running atexit hooks. Unset (the policy check, the tests), nothing is
written. Logging changes no action.
"""

import os

EPISODE = 0xFF


def open_log():
    path = os.environ.get("EXP_ACTION_LOG")
    return open(path, "ab", buffering=0) if path else None


def read_log(path):
    """The actions per episode: a list of lists of ALE action numbers."""
    with open(path, "rb") as f:
        data = f.read()
    episodes = []
    for b in data:
        if b == EPISODE:
            episodes.append([])
        elif not episodes:
            raise ValueError("%s: an action before the first episode marker" % path)
        else:
            episodes[-1].append(int(b))
    return episodes
