"""The X6 role gallery's data: (code, palette) instance counts over a capture, example
occurrences, pre-fills from the frame labels, and the roles_<game>.json export."""

import numpy as np

from labels import ROLES, ROLES_VERSION, X6_MAP

N_EXAMPLES = 3


def pair_table(shard):
    """Visible (code, palette) pairs of every list of the capture: dict with arrays
    code, palette, instances (sorted by instances desc, then code, palette), and per pair
    up to N_EXAMPLES (list index, record index) examples from distinct sample frames."""
    n_rec = np.diff(shard.sprite_offsets)
    cf = shard.sprite_chunk_frames
    keys, frames, recidx = [], [], []
    for c in range(int(shard.meta["sprite_chunks"])):
        recs = shard.sprite_chunk(c)
        lo, hi = c * cf, min((c + 1) * cf, shard.n_lists)
        frame_of = np.repeat(np.arange(lo, hi), n_rec[lo:hi])
        start = np.repeat(shard.sprite_offsets[lo:hi] - shard.sprite_offsets[lo], n_rec[lo:hi])
        within = np.arange(len(recs)) - start
        v = (recs["flags"] & 4) != 0
        keys.append(recs["code"][v].astype(np.int64) * 65536 + recs["palette"][v].astype(np.int64))
        frames.append(frame_of[v])
        recidx.append(within[v])
    keys = np.concatenate(keys)
    frames = np.concatenate(frames)
    recidx = np.concatenate(recidx)
    u, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    order = np.lexsort((u, -cnt))
    present = np.zeros(shard.n_lists, bool)
    for li in shard.sample_of_list:
        if 0 <= li < shard.n_lists:
            present[li] = True
    # examples: occurrences in sample frames, one per frame, at evenly spaced quantiles
    srt = np.lexsort((recidx, frames, inv))
    inv_s, fr_s, ri_s = inv[srt], frames[srt], recidx[srt]
    starts = np.searchsorted(inv_s, np.arange(len(u)))
    ends = np.searchsorted(inv_s, np.arange(len(u)), side="right")
    rows = []
    for k in order.tolist():
        fr = fr_s[starts[k]:ends[k]]
        ri = ri_s[starts[k]:ends[k]]
        ok = present[fr]
        fr, ri = fr[ok], ri[ok]
        _, first = np.unique(fr, return_index=True)
        fr, ri = fr[first], ri[first]
        ex = []
        if len(fr):
            qs = np.unique(np.floor((np.arange(N_EXAMPLES) + 0.5) / N_EXAMPLES * len(fr)).astype(int))
            ex = [(int(fr[q]), int(ri[q])) for q in qs]
        rows.append({"code": int(u[k] // 65536), "palette": int(u[k] % 65536), "instances": int(cnt[k]), "examples": ex})
    return {"rows": rows, "total": int(cnt.sum())}


def majority(votes):
    """votes: list of roles; majority, ties broken by ROLES order."""
    if not votes:
        return None
    c = {r: votes.count(r) for r in set(votes)}
    best = max(c.values())
    return [r for r in ROLES if c.get(r) == best][0]


def prefill_from_frames(frame_labels, shards_by_id):
    """(code, palette) -> majority role over the game's labelled sprites in objects."""
    votes = {}
    for fl in frame_labels:
        if fl.get("practice"):
            continue
        sh = shards_by_id[fl["capture"]]
        recs = sh.sprites(int(fl["list_index"]))
        role_of = {o["id"]: o["role"] for o in fl["objects"]}
        for s in fl["sprites"]:
            if s.get("object") is None:
                continue
            r = recs[int(s["i"])]
            votes.setdefault((int(r["code"]), int(r["palette"])), []).append(role_of[s["object"]])
    return {k: majority(v) for k, v in votes.items()}


def roles_file(game, shard, sha256, table, state):
    """state: {"code,palette": {"role", "source"}} of confirmed rows."""
    entries = []
    covered = 0
    for row in table["rows"]:
        k = "%d,%d" % (row["code"], row["palette"])
        if k in state:
            e = state[k]
            entries.append({"code": row["code"], "palette": row["palette"], "role": e["role"],
                            "x6_role": X6_MAP[e["role"]], "instances": row["instances"], "source": e["source"]})
            covered += row["instances"]
    return {
        "version": ROLES_VERSION,
        "game": game,
        "capture": shard.source_id,
        "shard_sha256": sha256,
        "coverage": covered / table["total"] if table["total"] else 0.0,
        "entries": entries,
    }


def coverage_of(roles, table):
    have = {(e["code"], e["palette"]) for e in roles["entries"]}
    c = sum(r["instances"] for r in table["rows"] if (r["code"], r["palette"]) in have)
    return c / table["total"] if table["total"] else 0.0
