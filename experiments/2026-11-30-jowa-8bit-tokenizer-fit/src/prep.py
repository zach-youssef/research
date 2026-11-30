"""The tokenizer's inputs, one item per game, source and variant, from the harness and upstream
frames (the experiment's venv: numpy and cv2; plan.md, "Variants" and "Diagnostics").

    python src/launch.py prep --frames DIR --upstream DIR --items DIR --report J
        [--games g1,g2,...] [--stage load|all]

Writes ITEMS/<item>.npy (uint8, n x 84 x 84) and the report J: the resize guard
(`resize_maxdiff_<game>`: the harness's full-frame-box export against A, from harness.py; the
run stops with exit 4 unless it is 0, Supervisor 2026-11-30), cv2 INTER_AREA of the native
export against A (`cv2_maxdiff`, a diagnostic, and item <game>_a_cv2), the pixel check
(`pixel_maxdiff_<game>_attract` at each phase offset), the reference histogram's source, and
each game's flat-frame count. `--stage load` writes only the load check's items.
"""

import argparse
import json
import os
import sys

import numpy as np

import config as C
import variants as V

RESIZE_EXIT = 4


def load_items(frames_dir):
    rng = np.random.default_rng(C.NOISE_SEED)
    noise = rng.integers(0, 256, size=(C.GATE_FRAMES, 84, 84), dtype=np.uint8)
    sea = np.load(os.path.join(frames_dir, "seaquest.npz"))["a84"][:C.GATE_FRAMES]
    return {"noise": noise, "seaquest_gate": sea}


def upstream_items(game, up):
    g, rgb = up["gray"], up["rgb"]
    items = {game + "_upstream": np.stack([V.pool_resize(p) for p in g])}
    if game in C.PRETRAIN:
        items[game + "_upstream_nopool"] = np.stack([V.area(p[1]) for p in g])
        items[game + "_upstream_bt601"] = np.stack(
            [V.pool_resize(np.stack([V.bt601(c) for c in p])) for p in rgb])
    if game == "assault":
        items["assault_macsmoke"] = np.stack([V.pool_resize(p) for p in up["macsmoke_gray"]])
    return items


def attract_maxdiff(h84, hframe, noop, resize=True):
    """The largest gray-level difference between the harness's no-input frames (the max of
    episode frames f-1 and f) and upstream's NOOP screens pooled the same way, at each phase
    offset: both resized to 84x84 (R1-resize, `resize`), or both at native size before any
    resize (R1-native, the plan's amendment of 2026-11-30)."""
    out = {}
    for o in C.OFFSETS:
        worst = 0
        for img, f in zip(h84, hframe):
            i, j = f - 1 + o, f + o
            if i < 0 or j >= len(noop):
                continue
            up = V.pool_resize((noop[i], noop[j])) if resize else np.maximum(noop[i], noop[j])
            worst = max(worst, int(np.abs(up.astype(int) - img.astype(int)).max()))
        out[o] = worst
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--games", default=",".join(C.games()))
    ap.add_argument("--stage", choices=("load", "all"), default="all")
    a = ap.parse_args()
    os.makedirs(a.items, exist_ok=True)

    def save(name, arr):
        assert arr.dtype == np.uint8 and arr.shape[1:] == (84, 84), (name, arr.shape)
        np.save(os.path.join(a.items, name + ".tmp.npy"), arr)
        os.replace(os.path.join(a.items, name + ".tmp.npy"), os.path.join(a.items, name + ".npy"))

    if a.stage == "load":
        for k, v in load_items(a.frames).items():
            save(k, v)
        print("prep: load-check items written")
        return 0

    games = a.games.split(",")
    report = {"resize_maxdiff": {}, "cv2_maxdiff": {}, "attract": {}, "attract_native": {}, "flat_frames": {}, "n": {}, "crops": {},
              "steps": {}, "reference": []}
    ups = {}
    for g in games:
        if g in C.ATARI and os.path.exists(os.path.join(a.upstream, g + ".npz")):
            ups[g] = np.load(os.path.join(a.upstream, g + ".npz"))
    ref_games = [g for g in C.PRETRAIN if g in ups]
    if not ref_games:
        raise SystemExit("no pretraining game's upstream frames for variant C's reference")
    ref_frames = []
    for g in games:
        if g not in ups:
            continue
        for k, v in upstream_items(g, ups[g]).items():
            save(k, v)
            if k == g + "_upstream" and g in C.PRETRAIN:
                ref_frames.append(v)
        report["n"][g + "_upstream"] = int(len(ups[g]["gray"]))
        report["upstream_games"] = report.get("upstream_games", {})
        report["upstream_games"][g] = int(ups[g]["games"])
    ref = V.histogram(np.concatenate(ref_frames))
    report["reference"] = ref_games

    for g in games:
        d = np.load(os.path.join(a.frames, g + ".npz"))
        with open(os.path.join(a.frames, g + ".json"), encoding="utf-8") as f:
            meta = json.load(f)
        a84, nat = d["a84"], d["native"]
        rmax = int(meta["resize_maxdiff"])
        report["resize_maxdiff"][g] = rmax
        box = tuple(meta["crop"])
        if rmax > C.RESIZE_MAX or box != tuple(C.CROPS[g]) \
                or d["b_letterbox_raw"].shape[1:] != V.letterbox_size(box[3], box[2]):
            with open(a.report, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=1)
            print("prep: RESIZE MISMATCH for %s: the harness's full-frame-box export differs "
                  "from A by %d gray levels (> %d), or the crop or letterbox size isn't %s's"
                  % (g, rmax, C.RESIZE_MAX, box))
            return RESIZE_EXIT
        a_cv2 = np.stack([V.area(f) for f in nat])
        report["cv2_maxdiff"][g] = int(np.abs(a_cv2.astype(int) - a84.astype(int)).max())
        report["crops"][g] = list(box)
        save(g + "_a", a84)
        save(g + "_a_cv2", a_cv2)
        save(g + "_b_squash", d["b_squash84"])
        save(g + "_b_letterbox", V.pad(d["b_letterbox_raw"]))
        save(g + "_c", np.stack([V.hist_match(f, ref) for f in a84]))
        steps = d["steps"]
        report["steps"][g] = [int(steps[0]), int(steps[-1])]
        if g in C.PRETRAIN:  # by the step within the frame's own episode (review round 1)
            early = d["episode_frame"] // C.FRAMESKIP < 256
            report.setdefault("early_late", {})[g] = [int(early.sum()), int((~early).sum())]
            if early.any():
                save(g + "_early", a84[early])
            if (~early).any():
                save(g + "_late", a84[~early])
        var = a84.reshape(len(a84), -1).astype(np.float64).var(axis=1)
        report["flat_frames"][g] = int((var == 0).sum())
        report["n"][g] = int(len(a84))
        if g in ups and "attract84" in d:
            report["attract"][g] = attract_maxdiff(d["attract84"], d["attract_frame"],
                                                   ups[g]["noop_gray"])
            report["attract_native"][g] = attract_maxdiff(d["attract_native"], d["attract_frame"],
                                                          ups[g]["noop_gray"], resize=False)
        att = (", attract %s, native %s" % (report["attract"][g], report["attract_native"][g])
               if g in report["attract"] else "")
        print("prep %s: %d frames, resize maxdiff %d, cv2 maxdiff %d%s"
              % (g, len(a84), rmax, report["cv2_maxdiff"][g], att), flush=True)
    with open(a.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
