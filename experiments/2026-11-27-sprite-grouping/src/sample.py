"""Frame sampling (plan.md, "Frame sampling"): writes src/labels/frames.json."""

import os

import numpy as np

from labels import dump_json
from shard_io import FLAG_VISIBLE, sha256_file

MIN_VISIBLE = 8
MAX_RECORDS = 1000
PER_TERTILE = 4
MIN_SEP = 600
N_PRACTICE = 2
REPEATS_PER_GAME = 3
REPEAT_TAIL = 18  # repeats are mixed into the last 18 positions
FRAMES_VERSION = 1


def list_stats(shard):
    """visible count and record count of every list index."""
    n_rec = np.diff(shard.sprite_offsets)
    vis = np.zeros(shard.n_lists, np.int64)
    cf = shard.sprite_chunk_frames
    for c in range(int(shard.meta["sprite_chunks"])):
        recs = shard.sprite_chunk(c)
        lo = c * cf
        hi = min(lo + cf, shard.n_lists)
        base = shard.sprite_offsets[lo]
        frame_of = np.repeat(np.arange(lo, hi), n_rec[lo:hi])
        v = (recs["flags"] & FLAG_VISIBLE) != 0
        np.add.at(vis, frame_of[v], 1)
        assert len(recs) == shard.sprite_offsets[hi] - base
    return vis, n_rec


def candidates(shard):
    vis, n_rec = list_stats(shard)
    present = np.zeros(shard.n_lists, bool)
    for li in shard.sample_of_list:
        if 0 <= li < shard.n_lists:
            present[li] = True
    ok = (vis >= MIN_VISIBLE) & (n_rec < MAX_RECORDS)
    ok[:2] = False
    ok[2:] &= present[2:] & present[1:-1] & present[:-2]
    c = np.nonzero(ok)[0]
    return c, vis[c]


def draw_spread(rng, pool, k, taken, min_sep):
    out = []
    pool = list(pool)
    while len(out) < k:
        if not pool:
            raise RuntimeError("not enough candidate frames %d apart" % min_sep)
        j = int(rng.integers(0, len(pool)))
        f = pool.pop(j)
        if all(abs(f - t) >= min_sep for t in taken):
            out.append(f)
            taken.append(f)
    return out


def sample_frames(shards, min_sep=MIN_SEP, per_tertile=PER_TERTILE, repeats_per_game=REPEATS_PER_GAME,
                  repeat_tail=REPEAT_TAIL, n_practice=N_PRACTICE, hash_files=True):
    shards = sorted(shards, key=lambda s: (s.game_id, s.capture_kind))
    rng = np.random.default_rng(0)
    frames = []
    practice = []
    shard_info = []
    for s in shards:
        shard_info.append({
            "source_id": s.source_id,
            "game": s.game_id,
            "capture": s.capture_kind,
            "file": os.path.basename(s.path),
            "sha256": sha256_file(s.path) if hash_files else None,
        })
        c, v = candidates(s)
        order = np.lexsort((c, v))  # by visible count, then list index
        c, v = c[order], v[order]
        thirds = np.array_split(np.arange(len(c)), 3)
        taken = []
        for t, part in enumerate(thirds):
            for f in draw_spread(rng, c[part].tolist(), per_tertile, taken, min_sep):
                frames.append({"capture": s.source_id, "game": s.game_id, "kind": s.capture_kind,
                               "list_index": int(f), "visible": _vis_of(c, v, f),
                               "tertile": t})
        if s.game_id == "gunbird" and s.capture_kind == "random-play":
            pool = [int(f) for f in c.tolist() if f not in taken]
            for f in draw_spread(rng, pool, n_practice, list(taken), min_sep):
                practice.append({"capture": s.source_id, "game": s.game_id, "kind": s.capture_kind,
                                 "list_index": int(f), "visible": _vis_of(c, v, f)})
    frames.sort(key=lambda d: (d["game"], d["kind"], d["list_index"]))
    rng2 = np.random.default_rng(2)
    repeats = []
    for g in sorted({d["game"] for d in frames}):
        idx = [k for k, d in enumerate(frames) if d["game"] == g]
        pick = sorted(rng2.choice(idx, size=repeats_per_game, replace=False).tolist())
        repeats += [frames[k] for k in pick]
    rng1 = np.random.default_rng(1)
    perm = rng1.permutation(len(frames)).tolist()
    main = [frames[k] for k in perm]
    n_tail = repeat_tail - len(repeats)
    head, tail = main[: len(main) - n_tail], main[len(main) - n_tail:]
    tail_items = [(d, False) for d in tail] + [(d, True) for d in repeats]
    while True:
        p = rng1.permutation(len(tail_items)).tolist()
        cand = [tail_items[k] for k in p]
        pos = {}
        okk = True
        for n, (d, rep) in enumerate(cand):
            key = (d["capture"], d["list_index"])
            if rep:
                if key in pos or any(key == (h["capture"], h["list_index"]) for h in head):
                    continue
                okk = False
                break
            pos[key] = n
        if okk:
            break
    order = [{"capture": d["capture"], "list_index": d["list_index"], "practice": True, "repeat": False} for d in practice]
    order += [{"capture": d["capture"], "list_index": d["list_index"], "practice": False, "repeat": False} for d in head]
    order += [{"capture": d["capture"], "list_index": d["list_index"], "practice": False, "repeat": rep} for d, rep in cand]
    return {
        "version": FRAMES_VERSION,
        "seeds": {"sampling": 0, "order": 1, "repeats": 2},
        "params": {"min_visible": MIN_VISIBLE, "max_records": MAX_RECORDS, "per_tertile": per_tertile,
                   "min_sep": min_sep, "practice": n_practice, "repeats_per_game": repeats_per_game},
        "shards": shard_info,
        "frames": frames,
        "practice": practice,
        "repeats": [{"capture": d["capture"], "list_index": d["list_index"]} for d in repeats],
        "order": order,
    }


def _vis_of(c, v, f):
    return int(v[int(np.nonzero(c == f)[0][0])])


def write_frames(shards, path, **kw):
    fj = sample_frames(shards, **kw)
    dump_json(fj, path)
    return fj
