"""The Lv frame path (``bench.vision``) on the synthetic shard, whose playfield is sideways as a
vertical shooter's is on Psikyo's screen (the game's up is native +x):

- ``quarter_turns`` for each of the four quarter turns, and its refusals (a diagonal up, a
  mirrored right);
- ``turn_xy`` against ``np.rot90`` on a marked pixel, for each turn;
- ``frame_items`` end to end: the PNG is the frame turned upright (the fixture's up at the
  top), and the player's position and every truth object in the turned frame fall on their
  sprites' colours there.
"""

from __future__ import annotations

import io
import json
import os
import tempfile

import _util  # noqa: F401
import numpy as np

import shard_fixture as fx
from bench import vision
from extract import r0, shard


def _turns() -> None:
    up, right = np.array([0.0, -1.0]), np.array([1.0, 0.0])        # screen up and right
    for k in range(4):
        # The native frame whose np.rot90(k) is upright: up and right turned back by k.
        u, r = up, right
        for _ in range(k):
            u, r = np.array([-u[1], u[0]]), np.array([-r[1], r[0]])
        assert vision.quarter_turns(u, r) == k, (k, u, r)
    for bad_up, bad_right in (([0.7, -0.7], [0.7, 0.7]), ([0.0, -1.0], [-1.0, 0.0])):
        try:
            vision.quarter_turns(bad_up, bad_right)
        except ValueError:
            continue
        raise AssertionError("accepted up %s right %s" % (bad_up, bad_right))
    h, w = 5, 8
    for k in range(4):
        for x, y in ((0, 0), (7, 1), (3, 4)):
            a = np.zeros((h, w), dtype=np.uint8)
            a[y, x] = 1
            b = np.rot90(a, k)
            (yy,), (xx,) = np.nonzero(b)
            got = vision.turn_xy(np.array([[x + 0.5, y + 0.5]]), k, w, h)[0]
            assert np.allclose(got, [xx + 0.5, yy + 0.5]), (k, x, y, got, xx, yy)


def _colour_at(img: np.ndarray, xy, colour) -> bool:
    x, y = int(np.floor(xy[0])), int(np.floor(xy[1]))
    win = img[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].reshape(-1, 3)
    return any(tuple(int(c) for c in px) == tuple(colour) for px in win)


def run() -> str:
    from PIL import Image
    _turns()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "fixture.npz")
        fx.write(path)
        out = r0.build([path], seed=0, min_frames=1, max_clusters=40, pickup_min_collects=1)
        rp = os.path.join(d, "roles.json")
        with open(rp, "w", encoding="utf-8") as f:
            json.dump(out["roles"], f)
        rl = vision.load_roles(rp)
        assert rl["turns"] == 1, rl["turns"]     # up native +x: a quarter turn left
        with shard.Shard(path) as sh:
            native = {s: np.array(sh.frame(s)) for s in range(0, sh.n_samples, 7)}
        items = vision.frame_items(path, sorted(native), rl)
        colours = [fx.COLOURS[r] for r in fx.COLOURS if r not in ("player", "shot")]
        with_truth = 0
        for s, it in items.items():
            img = np.array(Image.open(io.BytesIO(it["png"])).convert("RGB"))
            assert np.array_equal(img, np.rot90(native[s], 1)), s
            assert (it["w"], it["h"]) == (img.shape[1], img.shape[0]) == \
                (native[s].shape[0], native[s].shape[1]), s
            if not _colour_at(img, it["player"], fx.COLOURS["player"]):
                continue                        # the player is off screen or exploding here
            for t in it["truth"]:
                assert any(_colour_at(img, t, c) for c in colours), (s, t)
            with_truth += bool(it["truth"])
        assert with_truth >= 3, with_truth
    return ("quarter turns and refusals, turn_xy against rot90; %d fixture frames turned "
            "upright, %d with truth objects on their sprites" % (len(items), with_truth))
