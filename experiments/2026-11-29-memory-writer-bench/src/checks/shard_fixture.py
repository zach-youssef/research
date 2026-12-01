"""A synthetic v5 shard for the extraction checks: invented sprite codes, flat colours, a
scripted attempt. Nothing in it comes from a ROM.

The screen is 160x120 and the playfield sideways on it, as a vertical shooter's is on Psikyo's
landscape screen: the game's up input moves the player +x on the native screen, right moves it
+y. One credit with one life, a game-over stretch, an attract demo, another game-over stretch,
then a second credit the recording cuts off (``attempts_cut`` 1). The first credit:

1. frames 1..WALK: a seeded random walk with the shot slot held in bursts; shots spawn at the
   player and fly up (native +x). This is what ``roles.identify`` learns the player, the shots
   and the game frame from;
2. ``KILL``: the player stops below an enemy ("enemy", stationary 30 px up); its shots hit it
   ``HITS`` times. The game tests a hit before drawing, so a hitting shot is removed one step
   short of the enemy and no shot is ever drawn over it; the enemy is drawn ``KILL_HOLD``
   frames after the last hit, then vanishes, and the score rises 2 frames later;
3. ``PICKUP``: an item drifts onto the player and vanishes after 2 frames of contact; no score,
   no life lost. It animates: its code switches to "item_b" (same palette and size) after the
   first contact frame, so the contact starts on one cluster and vanishes on another;
4. an animated sprite (two codes, "anim_a"/"anim_b", alternating every ``ANIM_EVERY`` frames)
   drifts onto the player, sits on it for ``ANIM_STAY`` frames (blinking out for ``BLINK``
   frames: visible flag off) and leaves through the screen's bottom edge: one contact, no
   vanish, no pickup;
5. ``DEATH``: a bullet flies into the player; the player sprite vanishes 2 frames into the
   overlap (an explosion sprite takes its place) and RAM's lives drop ``RAM_LAG`` frames later.

The attract demo shows lives 3 and the player flying a circle whatever the inputs, then lives
drop 3 -> 0: it is no attempt (``attempts_uncontrolled`` 1) and no death. A "decoy" drifts
along the screen edge the whole time and touches nothing.
"""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any, Dict, List, Tuple

import numpy as np
import zstandard

W, H = 160, 120
FPS = 60.0
CHUNK = 256
ROLE_CODES = {"player": 11, "shot": 12, "enemy": 21, "item": 22, "bullet": 23, "explosion": 24,
              "decoy": 25, "anim_a": 26, "anim_b": 27, "item_b": 28}
COLOURS = {"player": (40, 60, 230), "shot": (250, 250, 250), "enemy": (30, 200, 40),
           "item": (240, 220, 30), "bullet": (230, 20, 20), "explosion": (250, 140, 0),
           "decoy": (128, 128, 128), "anim_a": (160, 40, 200), "anim_b": (160, 40, 200),
           "item_b": (240, 220, 30)}
SIZES = {"player": (12, 12), "shot": (4, 4), "enemy": (14, 14), "item": (8, 8),
         "bullet": (5, 5), "explosion": (14, 14), "decoy": (10, 10), "anim_a": (8, 8),
         "anim_b": (8, 8), "item_b": (8, 8)}
SPEED = 2              # player px per frame
SHOT_SPEED = 6
SHOT_EVERY = 4
WALK = 400
KILL = 420             # the player parks here; the enemy appears
HITS = 3
KILL_HOLD = 2
ANIM_EVERY = 3
ANIM_STAY = 40
BLINK = 2
GAME_OVER = 60         # frames of lives 0 before and after the demo
DEMO = 150
CREDIT2 = 150
RAM_LAG = 20
SCORE = 100

# The game frame on the native screen: up = +x, right = +y.
GAME_TO_NATIVE = np.array([[0, -1], [1, 0]])     # native = M @ game (game y is down)
DIR_VEC = np.array([[0, 0], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0],
                    [-1, -1]])


def key(role: str) -> int:
    return ROLE_CODES[role] * 65536


def _npy(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, a, allow_pickle=False)
    return b.getvalue()


def script(seed: int = 0) -> Tuple[List[List[Tuple[str, int, int, bool]]],
                                   Dict[str, np.ndarray], Dict[str, Any]]:
    """Per frame: the sprites ``(role, x, y, visible)`` in list order, the per-sample arrays,
    and the frames of the scripted events."""
    rng = np.random.default_rng(seed)
    frames: List[List[Tuple[str, int, int, bool]]] = []
    direction, buttons, lives, score, stage = [], [], [], [], []
    px, py = 30.0, 54.0
    shots: List[List[float]] = []
    pw, ph = SIZES["player"]
    st: Dict[str, Any] = {}
    enemy = None
    enemy_hits = 0
    enemy_gone = None
    item = None
    anim = None
    bullet = None
    expl_until = -1
    alive = True
    cur_lives, cur_score = 1, 1000
    death_frame = None
    held = False
    d = 0

    def decoy_pos(f):
        return 4 + (f * 1) % 140, 104

    f = 0
    total = 10 ** 9
    while f < total:
        f += 1
        sprites: List[Tuple[str, int, int, bool]] = []
        # After the game over: lives 0, the attract demo (lives 3, no control), lives 0, then
        # a new credit cut off by the recording's end.
        demo = False
        if "lives_drop" in st:
            g = f - st["lives_drop"]
            if g < GAME_OVER:
                cur_lives = 0
            elif g < GAME_OVER + DEMO:
                cur_lives, demo = 3, True
                st.setdefault("demo_start", f)
                ang = (g - GAME_OVER) / 15.0
                px, py, alive = 60 + 30 * np.cos(ang), 50 + 30 * np.sin(ang), True
            elif g < 2 * GAME_OVER + DEMO:
                cur_lives, alive = 0, False
                st.setdefault("demo_end", f)
            else:
                cur_lives = 3
                if "credit2" not in st:
                    st["credit2"] = f
                    total = f + CREDIT2 - 1
                    alive, px, py = True, 30.0, 54.0
        if alive:
            sprites.append(("player", int(px), int(py), True))
        for s in shots:
            sprites.append(("shot", int(s[0]), int(s[1]), True))
        if enemy is not None:
            sprites.append(("enemy", enemy[0], enemy[1], True))
        if item is not None:
            sprites.append(("item_b" if f > st.get("item_touch", f + 1) else "item", int(item[0]),
                            int(item[1]), True))
        if anim is not None:
            role = "anim_a" if (f // ANIM_EVERY) % 2 == 0 else "anim_b"
            blink = st.get("blink", -10) <= f < st.get("blink", -10) + BLINK
            sprites.append((role, int(anim[0]), int(anim[1]), not blink))
        if bullet is not None:
            sprites.append(("bullet", int(bullet[0]), int(bullet[1]), True))
        if f <= expl_until:
            sprites.append(("explosion", st["expl_xy"][0], st["expl_xy"][1], True))
        dx, dy = decoy_pos(f)
        sprites.append(("decoy", dx, dy, True))
        frames.append(sprites)
        lives.append(cur_lives)
        score.append(cur_score)
        # A persisting counter (attempts start mid-count) that game-over screens show as 0.
        stage.append(4 if cur_lives > 0 else 0)

        # The action held during the frame after this observation, then the world advances.
        if f <= WALK or demo or "credit2" in st:
            if f % 8 == 1:
                d = int(rng.integers(0, 9))
                held = bool(rng.uniform() < 0.6)
        else:
            d, held = 0, f < st.get("kill_frame", 10 ** 9) and f >= KILL
        direction.append(d)
        buttons.append(1 if held else 0)
        if alive and cur_lives > 0 and not demo:
            v = GAME_TO_NATIVE @ DIR_VEC[d] * SPEED
            px = float(np.clip(px + v[0], 0, W - pw))
            py = float(np.clip(py + v[1], 0, H - ph))
        for s in shots:
            s[0] += SHOT_SPEED
        # The hit is tested before drawing: a shot that reaches the enemy is never drawn on it.
        if enemy is not None and enemy_gone is None:
            ew, eh = SIZES["enemy"]
            keep = []
            for s in shots:
                if s[0] + 4 > enemy[0] and s[0] < enemy[0] + ew and s[1] + 4 > enemy[1] \
                        and s[1] < enemy[1] + eh:
                    enemy_hits += 1
                else:
                    keep.append(s)
            shots = keep
            if enemy_hits >= HITS:
                enemy_gone = f + 1 + KILL_HOLD
                st["kill_frame"] = enemy_gone         # the first frame without the enemy
        if enemy_gone is not None and f + 1 == enemy_gone:
            enemy = None
        if alive and held and not demo and f % SHOT_EVERY == 0:
            shots.append([px + pw / 2 - 2, py + ph / 2 - 2])
        shots = [s for s in shots if s[0] < W]
        if f == KILL - 1:
            px, py = 30.0, 54.0
            enemy = (int(px) + 30 + pw, int(py) - 1)
        if "kill_frame" in st and f == st["kill_frame"] + 1:
            cur_score += SCORE
            st["score_frame"] = f + 1
        if "kill_frame" in st and f == st["kill_frame"] + 20:
            item = [px + 40.0, py + 2]
            st["item_start"] = f + 1
        if item is not None:
            item[0] -= 2
            if item[0] < px + pw:
                st.setdefault("item_touch", f + 1)
            if "item_touch" in st and f + 1 >= st["item_touch"] + 2:
                item = None
                st["item_gone"] = f + 1
                st["anim_start"] = f + 10
        if st.get("anim_start") == f:
            anim = [px + 50.0, py + 2]
        if anim is not None:
            if "anim_touch" not in st:
                anim[0] -= 2
                if anim[0] < px + pw:
                    st["anim_touch"] = f + 1
                    st["blink"] = f + 1 + ANIM_STAY // 2
            elif f + 1 >= st["anim_touch"] + ANIM_STAY:
                anim[1] += 3                         # leaves through the bottom edge
                if anim[1] >= H:
                    anim = None
                    st["anim_gone"] = f + 1
                    st["bullet_start"] = f + 30
        if st.get("bullet_start") == f:
            bullet = [px + 50.0, py + 4]
        if bullet is not None:
            bullet[0] -= 3
            if alive and bullet[0] < px + pw and "bullet_touch" not in st:
                st["bullet_touch"] = f + 1
            if bullet[0] < 0:
                bullet = None
        if "bullet_touch" in st and "player_gone" not in st and f + 1 >= st["bullet_touch"] + 2:
            alive = False
            st["player_gone"] = f + 1
            st["expl_xy"] = (int(px), int(py))
            expl_until = f + 1 + 40
            death_frame = f + 1 + RAM_LAG
        if death_frame is not None and f + 1 == death_frame:
            cur_lives -= 1
            st["lives_drop"] = f + 1
            death_frame = None
    arrays = {"direction": np.array(direction, np.uint8), "buttons": np.array(buttons, np.uint8),
              "lives": np.array(lives), "score": np.array(score), "stage": np.array(stage)}
    return frames, arrays, st


def write(path: str, seed: int = 0, game_id: str = "synthetic-shmup") -> Dict[str, Any]:
    frames, arr, st = script(seed)
    n = len(frames)
    recs, offsets = [], [0]
    planes = np.zeros((n, H, W), dtype="<u2")
    rgb = np.zeros((n, H, W, 3), dtype=np.uint8)
    for i, sprites in enumerate(frames):
        for j, (role, x, y, vis) in enumerate(sprites):
            w, h = SIZES[role]
            recs.append((x, y, w, h, ROLE_CODES[role], 0, 1, 1, 0, 4 if vis else 0))
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
            if vis and x1 > x0 and y1 > y0:
                planes[i, y0:y1, x0:x1] = 1 + j
                rgb[i, y0:y1, x0:x1] = COLOURS[role]
        offsets.append(len(recs))
    from extract.shard import SPRITE_DTYPE
    rec_arr = np.array(recs, dtype=SPRITE_DTYPE)
    zc = zstandard.ZstdCompressor(level=3)
    ram = np.stack([arr["lives"], arr["score"], arr["stage"]], axis=1).astype(np.int64)
    meta = {"shard_version": 5, "game_id": game_id, "source_id": "fixture-%d" % seed,
            "fps": FPS, "frameskip": 1, "obs_size": [H, W], "crop": None, "orientation": 0,
            "interpolation": "area", "maxpool": False, "grayscale": False, "channels": 3,
            "ram_names": ["lives", "score", "stage"], "samples": n, "frames": n,
            "chunk_samples": CHUNK, "sprite_hw": "synthetic", "sprite_screen": [W, H],
            "sprite_chunk_frames": 4096, "sprite_chunks": 1,
            "sprite_mask_codes": {"backdrop": 0, "first_sprite": 1, "layers": {}},
            "recording": {"player": "fixture"}, "terminated": False}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("meta.json", json.dumps(meta))
        z.writestr("direction.npy", _npy(arr["direction"]))
        z.writestr("buttons.npy", _npy(arr["buttons"]))
        z.writestr("ram.npy", _npy(ram))
        z.writestr("episode_frame.npy", _npy(np.arange(1, n + 1, dtype=np.int64)))
        z.writestr("sprite_offsets.npy", _npy(np.array(offsets, dtype=np.uint64)))
        z.writestr("sprites_00000.zst", zc.compress(rec_arr.tobytes()))
        for c in range(0, n, CHUNK):
            z.writestr("frames_%05d.zst" % (c // CHUNK), zc.compress(rgb[c:c + CHUNK].tobytes()))
            z.writestr("spritemask_%05d.zst" % (c // CHUNK),
                       zc.compress(planes[c:c + CHUNK].tobytes()))
    return st
