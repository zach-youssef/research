"""A small simulated vertical shmup for the smoke mode: sprite lists with known roles.

Two variants share the dynamics and differ in tile codes (and the seed of their random
play), as gunbird and s1945 share a board and differ in art. Nothing here is ROM-derived.
"""
import numpy as np

from shards import SPRITE_DTYPE, VISIBLE

W, H = 224, 320  # vertical screen, as the Psikyo shmups' playfield (native 320 x 224 rotated)
SIZES = {"player": (32, 32), "player_shot": (8, 16), "enemy": (32, 32),
         "enemy_bullet": (8, 8), "pickup": (16, 16), "other": (64, 16)}


def _codes(variant):
    base = {"player": 100, "player_shot": 200, "enemy": 300, "enemy_bullet": 400,
            "pickup": 500, "other": 600}
    return {r: base[r] * (variant + 1) + 7 * variant for r in base}


def roles_table(variant, game):
    codes = _codes(variant)
    return {"version": 1, "game": game, "capture": f"synthetic-{game}", "coverage": 1.0,
            "entries": [{"code": codes[r], "palette": variant, "role": r, "x6_role": r,
                         "instances": 0, "source": "synthetic"} for r in codes]}


def simulate(frames, variant, seed):
    """Per-frame sprite record arrays, frame directions and buttons."""
    rng = np.random.default_rng(seed)
    codes = _codes(variant)
    px, py = W / 2, H - 40.0
    objs = []  # [role, x, y, vx, vy]
    lists, dirs, buttons = [], [], []
    direction, hold = 0, 0
    ang = np.deg2rad(np.arange(8) * 45.0)
    for f in range(frames):
        if hold <= 0:
            direction = int(rng.integers(0, 9))
            hold = int(rng.integers(8, 49))
            shoot = rng.random() < 0.8
        hold -= 1
        if direction:
            px = float(np.clip(px + 2.0 * np.sin(ang[direction - 1]), 16, W - 16))
            py = float(np.clip(py - 2.0 * np.cos(ang[direction - 1]), H / 2, H - 16))
        if shoot and f % 6 == 0:
            objs.append(["player_shot", px - 6, py - 20, 0.0, -8.0])
            objs.append(["player_shot", px + 6, py - 20, 0.0, -8.0])
        if rng.random() < 0.03:
            objs.append(["enemy", float(rng.uniform(20, W - 20)), -16.0,
                         float(rng.uniform(-0.5, 0.5)), float(rng.uniform(0.6, 1.4))])
        for o in list(objs):
            if o[0] == "enemy" and rng.random() < 0.01:
                dx, dy = px - o[1], py - o[2]
                n = max(np.hypot(dx, dy), 1e-6)
                objs.append(["enemy_bullet", o[1], o[2], 2.5 * dx / n, 2.5 * dy / n])
        if rng.random() < 0.003:
            objs.append(["pickup", float(rng.uniform(20, W - 20)), -8.0, 0.0, 0.5])
        for o in objs:
            o[1] += o[3]
            o[2] += o[4]
        objs = [o for o in objs if -40 < o[1] < W + 40 and -40 < o[2] < H + 40]
        sprites = [("player", px, py)] + [(o[0], o[1], o[2]) for o in objs]
        sprites += [("other", 40.0, 10.0), ("other", W - 40.0, 10.0)]
        order = rng.permutation(len(sprites))  # list order carries no meaning
        rec = np.zeros(len(sprites), dtype=SPRITE_DTYPE)
        for j, s in enumerate(order):
            role, cx, cy = sprites[s]
            w, h = SIZES[role]
            rec[j]["x"] = int(round(cx - w / 2))
            rec[j]["y"] = int(round(cy - h / 2))
            rec[j]["width"], rec[j]["height"] = w, h
            rec[j]["code"] = codes[role]
            rec[j]["palette"] = variant
            rec[j]["cols"], rec[j]["rows"] = max(w // 16, 1), max(h // 16, 1)
            on = -w < rec[j]["x"] < W and -h < rec[j]["y"] < H
            rec[j]["flags"] = VISIBLE if on else 0
        lists.append(rec)
        dirs.append(direction)
        buttons.append(1 if shoot else 0)
    return lists, np.array(dirs), np.array(buttons)
