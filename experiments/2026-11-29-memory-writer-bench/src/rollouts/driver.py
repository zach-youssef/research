"""Record the R0 rollouts and export them as native shards for `extract.r0` (plan "R0
rollouts").

Per game and history ``h``: `rollouts.play` runs of recorded episodes (attempt ``a`` draws from
`policy.attempt_seed`; `gth evaluate` can't play arcade content at the pinned harness, see
`rollouts.play`), each followed by `gth export-shards` with sprites and sprite masks at the
native screen; the recordings are deleted once each shard opens and holds the sprite stream.
The first run plays ``--attempts`` (8, the plan's); an attempt the player fit doesn't find
controlled (``roles.controlled``, the test `extract.r0` drops it by) is topped up by further
runs from attempt 8 on, until ``--attempts`` are controlled or ``--max-tries`` (16) were
played. Outputs (all under ``runs/``, ROM-derived):

    <out>/games/<game>/game.toml          rollouts.games: the harness config with a credit
    <out>/<game>/h<h>/play[<r>]/episodes.jsonl one row per attempt of run r (evaluate's fields)
    <out>/<game>/h<h>/shards/*.npz        one shard per attempt
    <out>/<game>/h<h>/done.json           per attempt in attempt order: shard, frames,
                                          controlled; kept, bytes, wall time

A history whose ``done.json`` is complete (enough controlled attempts, or no tries left) is
skipped, and one written before the top-up is topped up, so a rerun resumes.

Usage (from ``src/``, under the experiment's venv; `uv` on PATH runs the harness):
    python -m rollouts.driver --harness HARNESS \\
        --rom-dir ~/roms --out ../../../runs/<exp>/rollouts --games gunbird s1945 \\
        --scripted 0 1 2 3 --random 4 5 [--attempts 8] [--max-tries 16] [--max-frames 36000]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from extract import events, guard, observe, roles, shard  # noqa: E402
from rollouts import games  # noqa: E402
from rollouts import policy as policies  # noqa: E402

LICENSE = "CC-BY-NC-4.0"
CHECKS_EVERY = 600

EXPORT = ["--obs-size", "224", "320", "--crop", "none", "--orientation", "0",
          "--frameskip", "1", "--filter", "all", "--chunk-samples", "256",
          "--sprites", "yes", "--sprite-masks", "yes", "--maxpool", "no", "--grayscale", "no"]
"""Native shards as `extract.r0` reads them (src/README.md, "Extraction (R0)")."""

PER_ATTEMPT = ("frames", "terminated", "truncated", "scores", "shards", "controlled")


def _uv(harness: str, args: List[str], env: Dict[str, str]) -> None:
    cmd = ["uv", "run", "--project", harness] + args
    print("+ " + " ".join(args), flush=True)
    subprocess.run(cmd, check=True, env=env)


def _du(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total


def is_controlled(path: str) -> bool:
    """Whether the shard's attempt is one `extract.r0` keeps: a whole run (ending in a game
    over) that the player fit finds driven by the inputs."""
    with shard.Shard(path) as sh:
        o = observe.observe(sh)
    spans, _ = events.attempt_spans(o)
    return any(roles.controlled(o, sp) for sp in spans)


def _run(*, harness: str, rom_dir: str, out: str, game: str, h: int, kind: str, first: int,
         n: int, max_frames: int, jobs: int, hdir: str, env: Dict[str, str]) -> Dict[str, Any]:
    """One play run of ``n`` attempts from ``first``, exported, checked and its recordings
    deleted; returns its attempts' per-attempt lists and the recordings' bytes.

    Not resumable between the export and the history's ``done.json``: a run interrupted after
    ``gth export-shards`` wrote its shards replays the play, and the rerun then stops with
    "shards already exist". Delete that history's ``shards/`` (or the files it names) and run
    again."""
    data = os.path.join(harness, "data")
    ev = os.path.join(hdir, "play" if first == 0 else "play%d" % first)
    if os.path.exists(ev):
        shutil.rmtree(ev)            # a run cut short starts over
    _uv(harness, ["python", "-m", "rollouts.play", "--data", data, "--rom-dir", rom_dir,
                  "--games-dir", os.path.join(out, "games"), "--game", game,
                  "--history", str(h), "--policy", kind, "--attempts", str(n),
                  "--first-attempt", str(first), "--max-frames", str(max_frames),
                  "--license", LICENSE, "--checks-every", str(CHECKS_EVERY), "--out", ev], env)
    with open(os.path.join(ev, "episodes.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows.sort(key=lambda r: int(r["episode"]))
    recs = [os.path.join(ev, r["recording"]) for r in rows]
    rec_bytes = sum(_du(r) for r in recs)
    sdir = os.path.join(hdir, "shards")
    names = [os.path.splitext(os.path.basename(os.path.normpath(r)))[0] + ".npz" for r in recs]
    clash = [nm for nm in names if os.path.exists(os.path.join(sdir, nm))]
    if clash:
        raise RuntimeError("%s: shards already exist: %s" % (sdir, clash))
    _uv(harness, ["gth", "export-shards", data, *recs, "--out", sdir, "--jobs", str(jobs),
                   "--rom-dir", rom_dir] + EXPORT, env)
    run: Dict[str, Any] = {k: [] for k in PER_ATTEMPT}
    for r, nm in zip(rows, names):
        p = os.path.join(sdir, nm)
        with shard.Shard(p) as sh:       # refuses a shard without sprites or the RAM map
            if sh.n_samples == 0:
                raise RuntimeError("%s: empty shard" % p)
        run["shards"].append(os.path.relpath(p, hdir))
        run["controlled"].append(is_controlled(p))
        run["frames"].append(int(r["frames"]))
        run["terminated"].append(bool(r["terminated"]))
        run["truncated"].append(bool(r["truncated"]))
        run["scores"].append(r.get("score"))
    for r in recs:
        shutil.rmtree(r)
    run["recording_bytes"] = rec_bytes
    return run


def history(*, harness: str, rom_dir: str, out: str, game: str, h: int, kind: str,
            attempts: int, max_tries: int, max_frames: int, jobs: int) -> Dict[str, Any]:
    """Records, exports and checks one history, topping it up (see the module docstring);
    returns its done.json."""
    if not 0 < attempts <= max_tries <= policies.MAX_ATTEMPTS:
        raise ValueError("need 0 < attempts <= max_tries <= %d" % policies.MAX_ATTEMPTS)
    hdir = os.path.join(out, game, "h%d" % h)
    done_path = os.path.join(hdir, "done.json")
    done = None
    if os.path.exists(done_path):
        with open(done_path, encoding="utf-8") as f:
            done = json.load(f)
        if "controlled" not in done:     # written before the top-up: check its attempts
            done["controlled"] = [is_controlled(os.path.join(hdir, p)) for p in done["shards"]]
            # ... and drop the game-over tail its frames counted (play.GAME_OVER_TAIL then too)
            done["frames"] = [f - 60 if t else f
                              for f, t in zip(done["frames"], done["terminated"])]
    elif os.path.exists(hdir):
        shutil.rmtree(hdir)              # a history cut short starts over
    if done is None:
        done = {"game": game, "history": h, "policy": kind, "recording_bytes": 0,
                "wall_s": 0.0, "marker": guard.MARKER}
        done.update({k: [] for k in PER_ATTEMPT})
    os.makedirs(hdir, exist_ok=True)
    src = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    while True:
        tried, kept = len(done["shards"]), sum(done["controlled"])
        if kept >= attempts or tried >= max_tries:
            break
        n = attempts if tried == 0 else min(attempts - kept, max_tries - tried)
        t0 = time.time()
        run = _run(harness=harness, rom_dir=rom_dir, out=out, game=game, h=h, kind=kind,
                   first=tried, n=n, max_frames=max_frames, jobs=jobs, hdir=hdir, env=env)
        for k in PER_ATTEMPT:
            done[k] += run[k]
        done["recording_bytes"] += run["recording_bytes"]
        done["wall_s"] = round(done["wall_s"] + time.time() - t0, 1)
        _write(done, hdir, done_path)
    _write(done, hdir, done_path)
    return done


def _write(done: Dict[str, Any], hdir: str, path: str) -> None:
    done["attempts"] = len(done["shards"])
    done["kept"] = sum(done["controlled"])
    done["shard_bytes"] = _du(os.path.join(hdir, "shards"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(done, f, indent=1)


def main(argv: List[str] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--harness", required=True)
    ap.add_argument("--rom-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", nargs="+", default=list(games.GAMES))
    ap.add_argument("--scripted", nargs="*", type=int, default=[])
    ap.add_argument("--random", nargs="*", type=int, default=[])
    ap.add_argument("--attempts", type=int, default=policies.ATTEMPTS,
                    help="controlled attempts wanted per history")
    ap.add_argument("--max-tries", type=int, default=policies.MAX_ATTEMPTS)
    ap.add_argument("--max-frames", type=int, default=36000)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    out = guard.out_dir(a.out)
    games.write(os.path.join(a.harness, "games"), os.path.join(out, "games"), a.games)
    plan = [(h, "scripted") for h in a.scripted] + [(h, "random") for h in a.random]
    for g in a.games:
        for h, kind in plan:
            d = history(harness=a.harness, rom_dir=a.rom_dir, out=out, game=g, h=h, kind=kind,
                        attempts=a.attempts, max_tries=a.max_tries, max_frames=a.max_frames,
                        jobs=a.jobs)
            print("%s h%d %s: %d tried, %d controlled, frames %s, shards %.0f MB, %.0f s" % (
                g, h, kind, d["attempts"], d["kept"], d["frames"], d["shard_bytes"] / 1e6,
                d["wall_s"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
