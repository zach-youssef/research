"""Synthetic shards for --smoke and the checks: the harness's shard format (npz of stored
members, zstd chunks, 18-byte sprite records) with planted objects, and labels made from the
planted truth. No ROM data."""

import io
import json
import os
import zipfile

import numpy as np
import zstandard

from shard_io import FLAG_VISIBLE, SPRITE_DTYPE

W, H = 320, 224


def _npy(arr):
    b = io.BytesIO()
    np.save(b, arr, allow_pickle=False)
    return b.getvalue()


class World:
    """A deterministic scene: list index t -> records and, per record, a truth object id
    (None for hidden) and role."""

    def __init__(self, seed, n_frames):
        self.rng = np.random.default_rng(seed)
        self.n = n_frames
        self.seed = seed

    def frame(self, t):
        rng = np.random.default_rng((self.seed, t))
        recs, truth = [], []

        def add(x, y, code, pal, obj, role, cols=1, rows=1, prio=2, vis=True):
            flags = FLAG_VISIBLE if vis else 0
            recs.append((x, y, 16 * cols, 16 * rows, code, pal, cols, rows, prio, flags))
            truth.append((obj, role))

        # player: two sprites touching, moving together
        px = 100 + int(40 * np.sin(t / 15.0))
        py = 150 + int(10 * np.cos(t / 11.0))
        add(px, py, 100, 1, "player", "player")
        add(px, py + 16, 101, 1, "player", "player")
        # option pod, same palette, 8 px away
        add(px + 24, py + 8, 110, 1, "pod", "player")
        # a fan of touching bullets with different velocities (spatial merges, motion separates)
        age = t % 30  # stays on screen: real lists have no listed-visible sprite fully off screen
        for k in range(5):
            add(120 + k * 16 + (k - 2) * 2 * age, 20 + 2 * age, 200, 5, "bullet%d" % k, "enemy_bullet")
        # two bullets crossing: their boxes touch for several frames (spatial merges them), their
        # displacements differ by 4 px a frame (motion keeps them apart)
        cross = t % 40
        add(100 + 2 * cross, 130, 210, 5, "cross_a", "enemy_bullet")
        add(180 - 2 * cross, 131, 210, 5, "cross_b", "enemy_bullet")
        # a two-palette hull moving together (motion splits it; a merge rule rejoins it)
        hx = 40 + (t % 120)
        add(hx, 60, 400, 9, "hull", "enemy")
        add(hx + 16, 60, 401, 10, "hull", "enemy")
        # a formation: two enemies touching, same palette, same motion (motion merges; split rule)
        fx = 220 - (t % 100)
        add(fx, 100, 500, 12, "form_a", "enemy")
        add(fx + 16, 100, 501, 12, "form_b", "enemy")
        # a sprite that shows nothing (user marks it hidden)
        add(10, 10 + (t % 50), 600, 3, None, None)
        # hud: static
        add(290, 4, 900, 31, "hud_score", "hud")
        add(290, 20, 901, 31, "hud_lives", "hud")
        # a pickup now and then
        if (t // 25) % 2:
            add(60, 30 + (t % 25), 700, 14, "pickup", "pickup")
        # an off-screen sprite (not visible)
        add(-100, -100, 800, 2, None, None, vis=False)
        # background clutter: up to 2 small effects
        for k in range(int(rng.integers(0, 3))):
            add(int(rng.integers(0, 300)), int(rng.integers(0, 200)), 300 + k, 20, "fx%d" % k, "effect")
        arr = np.array(recs, dtype=SPRITE_DTYPE)
        return arr, truth


def render(world_recs, bg):
    img = bg.copy()
    for r in world_recs:
        if not (r["flags"] & FLAG_VISIBLE):
            continue
        x0, y0 = max(int(r["x"]), 0), max(int(r["y"]), 0)
        x1, y1 = min(int(r["x"]) + int(r["width"]), W), min(int(r["y"]) + int(r["height"]), H)
        if x1 > x0 and y1 > y0:
            c = (int(r["code"]) * 37 % 200 + 40, int(r["palette"]) * 53 % 200 + 40, 128)
            img[y0:y1, x0:x1] = c
    return img


def write_shard(path, game, kind, seed, n_frames=480, chunk_samples=64, sprite_chunk_frames=128,
                plant_offset=0, drop_every=0):
    w = World(seed, n_frames + 4)
    lists = [w.frame(t)[0] for t in range(n_frames)]
    bg = (np.random.default_rng(seed + 1000).integers(0, 30, size=(H, W, 3))).astype(np.uint8)
    first = 1 if kind == "attract" else 9
    eps = [f for f in range(first, n_frames) if not (drop_every and f % drop_every == 0)]
    episode_frame = np.array(eps, np.uint64)
    cctx = zstandard.ZstdCompressor(level=3)
    members = {}
    for c in range(0, len(eps), chunk_samples):
        imgs = []
        for f in eps[c:c + chunk_samples]:
            li = f - 1 + plant_offset
            li = min(max(li, 0), n_frames - 1)
            imgs.append(render(lists[li], bg))
        members["frames_%05d.zst" % (c // chunk_samples)] = cctx.compress(np.stack(imgs).tobytes())
    counts = np.array([len(a) for a in lists], np.uint64)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint64)
    n_sc = (n_frames + sprite_chunk_frames - 1) // sprite_chunk_frames
    for c in range(n_sc):
        a = np.concatenate(lists[c * sprite_chunk_frames:(c + 1) * sprite_chunk_frames])
        members["sprites_%05d.zst" % c] = cctx.compress(a.tobytes())
    members["sprite_offsets.npy"] = _npy(offsets)
    members["episode_frame.npy"] = _npy(episode_frame)
    sid = os.path.basename(path)[: -len(".npz")] + ".gthrec"
    meta = {
        "shard_version": 2, "source_id": sid, "episode_id": 0, "game_id": game, "fps": 59.29, "frameskip": 1,
        "obs_size": [H, W], "crop": None, "orientation": 0, "samples": len(eps), "frames": n_frames,
        "chunk_samples": chunk_samples, "frame_chunks": (len(eps) + chunk_samples - 1) // chunk_samples,
        "sprite_hw": "psikyo", "sprite_screen": [W, H], "sprite_chunk_frames": sprite_chunk_frames,
        "sprite_chunks": n_sc, "recording": {"player": "attract-v1" if kind == "attract" else "random-play-v1 seed=0"},
    }
    members["meta.json"] = json.dumps(meta).encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for k, v in members.items():
            z.writestr(k, v)
    return w


def make_smoke_shards(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    worlds = {}
    specs = [("gunbird", "attract", 11), ("gunbird", "random-play", 12), ("s1945", "attract", 21), ("s1945", "random-play", 22)]
    for game, kind, seed in specs:
        p = os.path.join(out_dir, "%s-smoke-%s.npz" % (game, kind))
        worlds["%s-smoke-%s.gthrec" % (game, kind)] = write_shard(p, game, kind, seed, drop_every=0 if kind == "attract" else 37)
    return worlds


def truth_label(world, capture, li, sha, repeat=False, practice=False, drawn_every=3):
    recs, truth = world.frame(li)
    ids = {}
    sprites, objects = [], []
    for i, (r, (obj, role)) in enumerate(zip(recs, truth)):
        if not (r["flags"] & FLAG_VISIBLE):
            continue
        if obj is None:
            sprites.append({"i": i, "object": None, "hidden": True})
            continue
        if obj not in ids:
            ids[obj] = len(ids) + 1
            objects.append({"id": ids[obj], "role": role})
        sprites.append({"i": i, "object": ids[obj], "hidden": False})
    drawn = [{"box": [5, 200, 20, 12], "role": "enemy"}] if li % drawn_every == 0 else []
    return {"capture": capture, "shard_sha256": sha, "list_index": int(li), "repeat": repeat, "practice": practice,
            "seconds": 30.0, "sprites": sprites, "objects": objects, "drawn": drawn}


def smoke_labels(worlds, frames_json):
    sha = {s["source_id"]: s["sha256"] for s in frames_json["shards"]}
    out = []
    for it in frames_json["order"]:
        out.append(truth_label(worlds[it["capture"]], it["capture"], it["list_index"], sha[it["capture"]],
                               repeat=it["repeat"], practice=it["practice"]))
    return {"version": 1, "frames": out}
