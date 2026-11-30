"""The harness path for one game (gthbaselines' venv, which has gtharness; plan.md, "Frames").

    python src/launch.py harness --game G --out DIR --n N --rom-dir R --core C --data D

Captures with `gtharness.capture.capture` at frameskip 1 and exports each recording with
`export_shards` (frameskip 4, maxpool, gray, area): A at the jowa2025-v2 84x84 observation, the
core's native size (config.NATIVE), and variant B's two crops (crops.py) at 84x84 and at the
letterbox size; seed 0 also gives the guard's full-frame-box export and the bilinear native
check. Writes DIR/<game>.npz (`a84`, `native`, `b_squash84`, `b_letterbox_raw`, `steps`,
`episode_frame`, `episode`; Atari also `attract84`, `attract_native` and `attract_frame`) and
DIR/<game>.json (episodes, seeds, the terminal signal, the checks), atomically, so a rerun
skips a game already written.

Episodes (the approved deviation, results.md): random-play from the reset with seeds 0, 1, ...,
each its own capture, each cut before the frame where the game's own `[episode] terminate`
first holds: the samples kept have `episode_frame` < that frame (`Replayer.run_until_terminated`), concatenated in
seed order. RAM only decides the cut; nothing from it reaches the frames. The demo-loop games
(`attract`, terminate "0") are one capture. Each target step takes the nearest labelled sample
(the shard leaves out the credit-pulse steps), within MAX_GAP agent steps (`stitch`, `nearest`).
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

import config as C
from crops import CROPS, letterbox_size

MAX_GAP = C.MAX_GAP


def options(obs_size, interpolation="area", crop="game"):
    """`crop` is "game" (no game.toml here has a crop: the whole frame) or (x, y, w, h) in the
    source frame's pixels, the same as the native export's (config.CROPS)."""
    from gtharness.shards import ShardOptions

    return ShardOptions(obs_size=obs_size, crop=crop, orientation="game", frameskip=C.FRAMESKIP,
                        filter="all", chunk_samples=256, interpolation=interpolation, maxpool=True,
                        grayscale=True, sprites=False, sprite_masks=False)


def export(rec, out, data, opts, rom_dir, core):
    from gtharness.shards import Shard, export_shards

    r = export_shards([rec], out, data, opts, jobs=1, rom_dir=rom_dir, core_path=core)
    if r[0].error is not None:
        raise SystemExit("export of %s failed: %s" % (rec, r[0].error))
    s = Shard(r[0].shard)
    frames = np.concatenate([s.frames(c) for c in range(s.frame_chunks)])[..., 0]
    return frames, np.asarray(s.label("episode_frame"), dtype=np.int64), r[0].summary


def terminal_frame(rec, data, rom_dir, core):
    """The first frame after which the recording's own `episode.terminate` holds, or None."""
    from gtharness import _native
    from gtharness.env import find_content

    cfg = _native.GameConfig.load(rec / "game.toml")
    content = find_content(cfg, cfg.core, rom_dir)
    replay = _native.Replayer(rec, Path(core), content, Path(data) / "system", 1, 1, None, 0, "area")
    try:
        frames, _, terminated = replay.run_until_terminated(cfg, 1 << 62)
    finally:
        replay.close()
    return int(frames) if terminated else None


def terminate_expr(game_dir):
    for line in open(game_dir / "game.toml", encoding="utf-8"):
        if line.strip().startswith("terminate"):
            return line.split("=", 1)[1].split("#")[0].strip().strip('"')
    return None


def stitch(episodes):
    """Back-to-back episodes as one step sequence. `episodes` is a list of (episode_frame,
    terminal frame or None, frames captured). Returns, per episode, the mask of samples kept
    (episode_frame < terminal frame) and its length in agent steps, and the concatenated
    steps (offset by the earlier episodes' lengths). Raises if the steps aren't increasing,
    an episode ends before its first sample, or a kept sample is at or past its terminal."""
    keeps, lengths, steps, offset = [], [], [], 0
    for ef, term, frames in episodes:
        ef = np.asarray(ef, dtype=np.int64)
        keep = ef < term if term is not None else np.ones(len(ef), bool)
        if term is not None and term <= 0:
            raise ValueError("terminal frame %d: the episode ends before it starts" % term)
        length = (term if term is not None else frames) // C.FRAMESKIP
        keeps.append(keep)
        lengths.append(length)
        steps.append(offset + ef[keep] // C.FRAMESKIP)
        offset += length
    allsteps = np.concatenate(steps) if steps else np.zeros(0, np.int64)
    if len(allsteps) > 1 and not (np.diff(allsteps) > 0).all():
        raise ValueError("the stitched steps aren't increasing")
    return keeps, lengths, allsteps, offset


def nearest(steps, targets):
    """Index into `steps` (sorted) of the sample nearest each target; raises past MAX_GAP."""
    steps = np.asarray(steps)
    idx = np.searchsorted(steps, targets)
    out = []
    for t, i in zip(targets, idx):
        cands = [j for j in (i - 1, i) if 0 <= j < len(steps)]
        j = min(cands, key=lambda j: (abs(steps[j] - t), steps[j]))
        if abs(int(steps[j]) - t) > MAX_GAP:
            raise ValueError("no labelled sample within %d steps of step %d (nearest %d)"
                             % (MAX_GAP, t, steps[j]))
        out.append(j)
    return np.asarray(out)


def run_game(game, out_dir, n, rom_dir, core, data, work):
    from gtharness.capture import capture

    hid = C.harness_id(game)
    stub = game in ("gradius", "thunder_force_iii")
    games_dir = Path(C.STUB_GAMES) if stub else Path(os.environ["GTH_HARNESS_GAMES"])
    script = C.SHOOTERS[game][2] if game in C.SHOOTERS else "random-play"
    targets = C.target_steps(game, n)
    native = C.NATIVE[game]
    meta = {"game": game, "harness_id": hid, "script": script, "targets": targets,
            "terminate": terminate_expr(games_dir / hid), "episodes": []}
    box = tuple(CROPS[game])
    lb_size = letterbox_size(box[3], box[2])
    a84, nat, bsq, blb, ef_all, ep_all, episodes = [], [], [], [], [], [], []
    offset = 0
    seed = 0
    frames_per = (C.DEMO_FRAMES if script == "attract"
                  else C.FRAMESKIP * (targets[-1] + 2 * C.STRIDE) + 600)
    while offset <= targets[-1] + MAX_GAP:
        if seed >= C.MAX_EPISODES or (script == "attract" and seed > 0):
            meta["shortfall"] = "episodes end before step %d (%d steps after %d episodes)" % (
                targets[-1], offset, seed)
            break
        rec = capture(hid, data, work / "rec", script=script, frames=frames_per, frameskip=1,
                      seed=None if script == "attract" else seed, license="private",
                      checks_every=600, rom_dir=rom_dir, core_path=core, games_dir=games_dir)
        f84, ef, summary = export(rec, work / ("sh84-%d" % seed), data, options((84, 84)),
                                  rom_dir, core)
        fnat, ef2, _ = export(rec, work / ("shnat-%d" % seed), data, options(native), rom_dir, core)
        # Variant B through the harness's own resize (Supervisor, 2026-11-30: the plan's cv2
        # guard was hit, the harness's "area" is fast_image_resize's Box convolution).
        fsq, ef3, _ = export(rec, work / ("shsq-%d" % seed), data, options((84, 84), crop=box),
                             rom_dir, core)
        flb, ef4, _ = export(rec, work / ("shlb-%d" % seed), data, options(lb_size, crop=box),
                             rom_dir, core)
        if not (np.array_equal(ef, ef2) and np.array_equal(ef, ef3) and np.array_equal(ef, ef4)) \
                or fnat.shape[1:] != native or flb.shape[1:] != lb_size:
            raise SystemExit("%s: the exports disagree (labels or shapes %s, %s)"
                             % (game, fnat.shape, flb.shape))
        if seed == 0:  # the native size is the core's own: an area and a bilinear export agree
            fbil, _, _ = export(rec, work / "shbil", data, options(native, "bilinear"), rom_dir, core)
            meta["native_maxdiff"] = int(np.abs(fbil.astype(int) - fnat.astype(int)).max())
            if meta["native_maxdiff"] != 0:
                raise SystemExit("%s: %s isn't the native size (area and bilinear differ by %d)"
                                 % (game, native, meta["native_maxdiff"]))
            # The guard: an explicit full-frame box gives A's pixels exactly, so B's crop path
            # is A's resize on a smaller source (checked again in prep.py).
            ffull, _, _ = export(rec, work / "shfull", data,
                                 options((84, 84), crop=(0, 0, native[1], native[0])), rom_dir, core)
            meta["resize_maxdiff"] = int(np.abs(ffull.astype(int) - f84.astype(int)).max())
        term = terminal_frame(rec, data, rom_dir, core) if meta["terminate"] not in (None, "0") \
            else None
        (keep,), (length,), _, _ = stitch([(ef, term, frames_per)])
        if not keep.any():
            raise SystemExit("%s seed %s: no sample before the terminal frame %s"
                             % (game, seed, term))
        meta["episodes"].append({"seed": None if script == "attract" else seed,
                                 "frames": frames_per, "terminal_frame": term,
                                 "length_steps": length, "samples": int(keep.sum()),
                                 "unlabelled": int(summary["unlabelled"])})
        a84.append(f84[keep])
        nat.append(fnat[keep])
        bsq.append(fsq[keep])
        blb.append(flb[keep])
        episodes.append((ef, term, frames_per))
        ef_all.append(ef[keep])
        ep_all.append(np.full(int(keep.sum()), seed))
        offset += length
        seed += 1
        shutil.rmtree(work / "rec")
    try:  # the concatenated steps come from stitch itself (it checks they increase)
        _, _, steps, total = stitch(episodes)
    except ValueError as e:
        raise SystemExit("%s: %s" % (game, e))
    assert total == offset, (total, offset)
    if "shortfall" in meta:
        targets = [t for t in targets if t <= steps[-1]]
    pick = nearest(steps, targets)
    arrays = {"a84": np.concatenate(a84)[pick], "native": np.concatenate(nat)[pick],
              "b_squash84": np.concatenate(bsq)[pick], "b_letterbox_raw": np.concatenate(blb)[pick],
              "steps": steps[pick], "target_steps": np.asarray(targets),
              "episode_frame": np.concatenate(ef_all)[pick], "episode": np.concatenate(ep_all)[pick]}
    meta["n"] = int(len(pick))
    meta["crop"] = list(box)
    meta["letterbox_size"] = list(lb_size)
    if game in C.ATARI:  # the no-input sequence from the load, for the pixel check
        rec = capture(hid, data, work / "rec", script="attract",
                      frames=C.FRAMESKIP * (C.ATTRACT_STEPS + 1), frameskip=1, seed=None,
                      license="private", checks_every=600, rom_dir=rom_dir, core_path=core,
                      games_dir=games_dir)
        f84, ef, _ = export(rec, work / "sh-attract", data, options((84, 84)), rom_dir, core)
        fna, efn, _ = export(rec, work / "sh-attract-nat", data, options(native), rom_dir, core)
        if not np.array_equal(ef, efn):
            raise SystemExit("%s: the attract exports disagree" % game)
        first = ef <= C.FRAMESKIP * C.ATTRACT_STEPS
        arrays["attract84"], arrays["attract_frame"] = f84[first], ef[first]
        arrays["attract_native"] = fna[first]  # R1-native (plan amendment, 2026-11-30)
    write(out_dir, game, arrays, meta)
    return meta


def write(out_dir, game, arrays, meta):
    tmp = out_dir / (game + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, out_dir / (game + ".npz"))
    with open(out_dir / (game + ".json.tmp"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    os.replace(out_dir / (game + ".json.tmp"), out_dir / (game + ".json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=C.N_FRAMES)
    ap.add_argument("--rom-dir", required=True)
    ap.add_argument("--core", required=True)
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / (a.game + ".json")).exists():
        print("harness %s: already written, skipped" % a.game)
        return 0
    work = Path(tempfile.mkdtemp(prefix="work-%s-" % a.game, dir=out))
    try:
        meta = run_game(a.game, out, a.n, Path(a.rom_dir), Path(a.core), Path(a.data), work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print("harness %s: %d frames from %d episode(s) %s%s" % (
        a.game, meta["n"], len(meta["episodes"]),
        [(e["seed"], e["length_steps"]) for e in meta["episodes"]],
        "; SHORTFALL " + meta["shortfall"] if "shortfall" in meta else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
