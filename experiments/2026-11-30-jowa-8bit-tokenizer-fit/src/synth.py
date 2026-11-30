"""Synthetic stand-ins for the harness and upstream outputs (CI and the smoke's failure paths;
the experiment's venv). They have the same files, keys and shapes as harness.py and
upstream.py write, built from seeded random shapes, so prep.py, recon.py and aggregate.py run
unchanged on them. Nothing here comes from a ROM."""

import json
import os

import numpy as np

import config as C
import variants as V


def scene(rng, h, w):
    f = np.full((h, w), rng.integers(0, 60), np.uint8)
    for _ in range(int(rng.integers(4, 12))):
        y, x = int(rng.integers(0, h - 8)), int(rng.integers(0, w - 8))
        f[y:y + int(rng.integers(4, h // 4)), x:x + int(rng.integers(4, w // 4))] = rng.integers(60, 256)
    return f


def harness_like(out, game, n, seed):
    rng = np.random.default_rng(seed)
    h, w = C.NATIVE[game]
    native = np.stack([scene(rng, h, w) for _ in range(n)])
    targets = C.target_steps(game, n)
    box = C.CROPS[game]
    arrays = {"a84": np.stack([V.area(f) for f in native]), "native": native,
              "b_squash84": np.stack([V.squash(f, box) for f in native]),
              "b_letterbox_raw": np.stack([V.area(V.crop(f, box), V.letterbox_size(box[3], box[2]))
                                           for f in native]),
              "steps": np.asarray(targets), "target_steps": np.asarray(targets),
              "episode_frame": C.FRAMESKIP * np.asarray(targets), "episode": np.zeros(n, int)}
    meta = {"game": game, "harness_id": C.harness_id(game), "script": "synthetic",
            "targets": targets, "terminate": "synthetic", "n": n, "native_maxdiff": 0,
            "resize_maxdiff": 0, "crop": list(box),
            "episodes": [{"seed": 0, "frames": C.FRAMESKIP * (targets[-1] + 1),
                          "terminal_frame": None, "length_steps": targets[-1] + 1,
                          "samples": n, "unlabelled": 0}]}
    if game in C.ATARI:
        noop = np.stack([scene(rng, h, w) for _ in range(C.FRAMESKIP * C.ATTRACT_STEPS + 9)])
        fr = np.arange(1, C.ATTRACT_STEPS + 1) * C.FRAMESKIP
        arrays["attract84"] = np.stack([V.pool_resize((noop[f - 1], noop[f])) for f in fr])
        arrays["attract_frame"] = fr
        arrays["attract_native"] = np.stack([np.maximum(noop[f - 1], noop[f]) for f in fr])
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, game + ".npz"), **arrays)
    with open(os.path.join(out, game + ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return noop if game in C.ATARI else None


def upstream_like(out, game, n, seed, noop):
    rng = np.random.default_rng(seed + 100)
    h, w = C.NATIVE[game]
    gray = np.stack([np.stack([scene(rng, h, w), scene(rng, h, w)]) for _ in range(n)])
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    mg = np.stack([np.stack([scene(rng, h, w), scene(rng, h, w)]) for _ in C.MACSMOKE_STEPS])
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, game + ".npz"), gray=gray, rgb=rgb,
             steps=np.asarray(C.target_steps(game, n)), noop_gray=noop, macsmoke_gray=mg, games=1)


def build(frames_dir, upstream_dir, games, n):
    for i, g in enumerate(games):
        noop = harness_like(frames_dir, g, n, i)
        if g in C.ATARI:
            upstream_like(upstream_dir, g, n, i, noop)
