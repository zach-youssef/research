"""The R0 data stage: rollouts on the Mac (``rollouts.driver``) and extraction
(``extract.r0``), shared by the pilot and the full run, all under ``runs/<experiment>/``.

Both outputs carry the ``inputs`` fingerprint of the code that made them
(``units.write_fingerprint``) and are reused only by the same code: the rollouts directory and
each game's tier directory are refused on a mismatch (delete them to regenerate). A
``done.json`` per history makes the rollouts resumable; a tier directory counts as done once
its ``fingerprint.json`` is written, which happens after ``extract.r0`` exits 0.

Settings (the plan's, as W6 and W8 ran them): histories 0-3 scripted and 4-5 random, 8
controlled attempts each (topped up to 16 tries), 4 jobs; extraction ``--seed 0
--min-frames 60 --max-clusters 40 --pickup-min-collects 3``. Rollout seeds are
``rollouts.policy.attempt_seed``; ``seeds_used`` lists the ones the histories played.

Room for the rollouts (``rollout_room``): before rollouts start, the outputs plus what the
rollouts still need (``ROLLOUT_PEAK_GB`` per game, W6/W8's measured 7.1 GB peak for both games,
less what the rollouts directory already holds) must fit under the cap, or ``DiskBudget`` is
raised and nothing is written: the run stops cleanly (exit 5) instead of tripping the cap
watcher half way through.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

from bench import units
from rollouts import policy as policies

SCRIPTED = (0, 1, 2, 3)
RANDOM = (4, 5)
JOBS = 4
EXTRACT_ARGS = ["--seed", "0", "--min-frames", "60", "--max-clusters", "40",
                "--pickup-min-collects", "3"]
ROLLOUT_PEAK_GB = 3.55          # per game: 7.1 GB at the peak for both (W6/W8)
SRC = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def module_cmd(module: str, args: Sequence[str]) -> List[str]:
    """``python -I -m <module> args`` with ``src/`` on the path: ``-I`` leaves the working
    directory off ``sys.path``, so ``-m`` alone can't find the package."""
    boot = ("import runpy, sys; sys.path.insert(0, %r); "
            "runpy.run_module(%r, run_name='__main__', alter_sys=True)" % (SRC, module))
    return [sys.executable, "-I", "-B", "-X", "utf8", "-u", "-c", boot] + list(args)


def rollouts_dir(runs: str) -> str:
    return os.path.join(runs, "rollouts")


def tier_root(runs: str) -> str:
    return os.path.join(runs, "tiers", "r0")


def _fingerprint_ok(d: str, inputs: Mapping[str, str]) -> bool:
    """True when ``d`` was made by these inputs; False when it has no fingerprint yet."""
    if not os.path.exists(os.path.join(d, units.FINGERPRINT)):
        return False
    units.check_fingerprint(d, inputs)          # raises on a mismatch
    return True


def _done(runs: str, game: str, h: int) -> Dict[str, Any]:
    with open(os.path.join(rollouts_dir(runs), game, "h%d" % h, "done.json"),
              encoding="utf-8") as f:
        return json.load(f)


def shard_paths(runs: str, game: str) -> List[str]:
    """The game's shards, history by history in done.json's attempt order."""
    out = []
    for h in units.R0_HISTORIES:
        d = _done(runs, game, h)
        hdir = os.path.join(rollouts_dir(runs), game, "h%d" % h)
        out += [os.path.join(hdir, p) for p in d["shards"]]
    return out


def seeds_used(runs: str, games: Sequence[str] = units.R0_GAMES) -> List[int]:
    s = set()
    for g in games:
        for h in units.R0_HISTORIES:
            s.update(policies.attempt_seed(h, a) for a in range(_done(runs, g, h)["attempts"]))
    return sorted(s)


class DiskBudget(RuntimeError):
    pass


def rollout_room(runs: str, games: Sequence[str], cap_gb: float) -> Dict[str, float]:
    """Refuse (``DiskBudget``) when the rollouts of ``games`` wouldn't fit under ``cap_gb``."""
    from bench import macguard
    used = macguard.dir_bytes(runs) / 2 ** 30
    have = sum(macguard.dir_bytes(os.path.join(rollouts_dir(runs), g)) for g in games) / 2 ** 30
    need = max(ROLLOUT_PEAK_GB * len(games) - have, 0.0)
    res = {"used_gb": round(used, 2), "rollouts_need_gb": round(need, 2), "cap_gb": cap_gb}
    if used + need > cap_gb:
        raise DiskBudget("the rollouts of %s need about %.1f GB more; with %.2f GB used that "
                         "passes the %.1f GB output cap (D6-DISK): not starting them"
                         % (", ".join(games), need, used, cap_gb))
    return res


def ensure(runs: str, inputs: Mapping[str, str], harness: str, rom_dir: str, uv_bin: str,
           games: Sequence[str] = units.R0_GAMES, log=print,
           cap_gb: Optional[float] = None) -> Dict[str, Any]:
    """Rollouts then extraction for ``games``, skipping what's done. Returns the per-game
    extraction stats. With ``cap_gb``, ``rollout_room`` runs before any rollout."""
    todo = [g for g in games if not _fingerprint_ok(os.path.join(tier_root(runs), g), inputs)]
    if todo and cap_gb is not None:
        log("rollout room:", rollout_room(runs, todo, cap_gb))
    rd = rollouts_dir(runs)
    os.makedirs(rd, exist_ok=True)
    fp_path = os.path.join(rd, units.FINGERPRINT)
    if os.path.exists(fp_path):
        units.check_fingerprint(rd, inputs)
    else:
        units.write_fingerprint(rd, inputs)     # before any history, so a mix can't happen
    env = dict(os.environ)
    env["PATH"] = uv_bin + os.pathsep + env.get("PATH", "")
    if todo:
        args = ["--harness", harness, "--rom-dir", rom_dir, "--out", rd, "--games", *todo,
                "--scripted", *map(str, SCRIPTED), "--random", *map(str, RANDOM),
                "--jobs", str(JOBS)]
        log("rollouts: " + " ".join(args))
        cmd = module_cmd("rollouts.driver", args)
        subprocess.run(cmd, cwd=SRC, env=env, check=True)
    stats = {}
    for g in games:
        td = os.path.join(tier_root(runs), g)
        if not _fingerprint_ok(td, inputs):
            shards = shard_paths(runs, g)
            log("extract %s: %d shards" % (g, len(shards)))
            cmd = module_cmd("extract.r0", ["--out", td] + EXTRACT_ARGS + shards)
            subprocess.run(cmd, cwd=SRC, env=env, check=True)
            units.write_fingerprint(td, inputs)
        with open(os.path.join(td, "stats.json"), encoding="utf-8") as f:
            stats[g] = json.load(f)
    return stats
