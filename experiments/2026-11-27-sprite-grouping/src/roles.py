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
    return {k: majority(v) for k, v in frame_votes(frame_labels, shards_by_id).items()}


def strict_majority(votes):
    """votes: list of roles; the most common role, or None when two roles tie for it."""
    if not votes:
        return None
    c = {r: votes.count(r) for r in set(votes)}
    best = max(c.values())
    top = [r for r in c if c[r] == best]
    return top[0] if len(top) == 1 else None


HIDDEN = "hidden"


def frame_votes(frame_labels, shards_by_id, hidden=False):
    """(code, palette) -> roles of the labelled sprites in objects, over non-practice frames;
    with hidden, sprites marked as showing nothing vote HIDDEN."""
    votes = {}
    for fl in frame_labels:
        if fl.get("practice"):
            continue
        recs = shards_by_id[fl["capture"]].sprites(int(fl["list_index"]))
        role_of = {o["id"]: o["role"] for o in fl["objects"]}
        for s in fl["sprites"]:
            if s.get("object") is None:
                if hidden and s.get("hidden"):
                    r = recs[int(s["i"])]
                    votes.setdefault((int(r["code"]), int(r["palette"])), []).append(HIDDEN)
                continue
            r = recs[int(s["i"])]
            votes.setdefault((int(r["code"]), int(r["palette"])), []).append(role_of[s["object"]])
    return votes


def sprite_suggestions(frame_labels, shards_by_id, gallery):
    """Role suggestions for the frame labeller: (code, palette) -> the strict majority role of the
    user's frame labels (ties: none). Her H marks (shows nothing) vote too, so a code she
    mostly marks H gets no suggestion (H itself is never suggested). Where the frames have no
    vote, the role confirmed in the gallery (gallery: {(code, palette): role})."""
    votes = frame_votes(frame_labels, shards_by_id, hidden=True)
    out = {}
    for k, v in votes.items():
        r = strict_majority(v)
        if r is not None and r != HIDDEN:
            out[k] = r
    for k, r in gallery.items():
        if k not in votes:
            out[k] = r
    return out


def group_spans(frame_labels, shards_by_id):
    """The user's multi-sprite objects as (palette, lo code, hi code, role) spans."""
    spans = []
    for fl in frame_labels:
        if fl.get("practice"):
            continue
        recs = shards_by_id[fl["capture"]].sprites(int(fl["list_index"]))
        role_of = {o["id"]: o["role"] for o in fl["objects"]}
        mem = {}
        for s in fl["sprites"]:
            if s.get("object") is not None:
                mem.setdefault(s["object"], []).append(recs[int(s["i"])])
        for oid, rs in mem.items():
            if len(rs) < 2:
                continue
            for pal in sorted({int(r["palette"]) for r in rs}):
                codes = [int(r["code"]) for r in rs if int(r["palette"]) == pal]
                spans.append((pal, min(codes), max(codes), role_of[oid]))
    return spans


def neighbour_suggestions(keys, known, spans, reach=2):
    """Gallery suggestions for rows with no role yet. keys: the (code, palette) rows to suggest
    for; known: {(code, palette): role} from confirmed rows and frame pre-fills. A row takes the
    role of a user group of the same palette whose code span covers its code, else of the
    nearest known code of the same palette within +/-reach; disagreeing candidates at the same
    step give no suggestion. Returns {(code, palette): (role, why)}."""
    out = {}
    for code, pal in keys:
        if (code, pal) in known:
            continue
        cand = {r for p, lo, hi, r in spans if p == pal and lo <= code <= hi}
        if len(cand) == 1:
            out[(code, pal)] = (cand.pop(), "in a group's code span")
            continue
        if cand:
            continue
        for d in range(1, reach + 1):
            near = {(c, known[(c, pal)]) for c in (code - d, code + d) if (c, pal) in known}
            if len({r for _, r in near}) == 1:
                out[(code, pal)] = (next(iter(near))[1], "like code %s" % "/".join(str(c) for c, _ in sorted(near)))
                break
            if near:
                break
    return out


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
