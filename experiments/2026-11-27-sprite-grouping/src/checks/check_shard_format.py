"""check_shard_format (format): decoded sprite chunks hold exactly the records the offsets give,
records are 18 bytes, flags use bits 0-3 only, Psikyo palette <= 31 and cols, rows in 1-8 (on
lists of fewer than 1000 records; boot frames hold uninitialised ones); frame chunks decode to
[n, 224, 320, 3] with n as meta.json says."""

import numpy as np

from shard_io import FLAG_VISIBLE, SPRITE_DTYPE


def run(shards):
    out = []
    for sh in shards:
        m = sh.meta
        n_rec = np.diff(sh.sprite_offsets)
        cf = sh.sprite_chunk_frames
        n_chunks = int(m["sprite_chunks"])
        assert n_chunks == (sh.n_lists + cf - 1) // cf, "sprite chunk count"
        assert sh.n_lists == int(m["frames"]), "offsets length != frames + 1"
        assert SPRITE_DTYPE.itemsize == 18
        total = 0
        bad_range = 0
        for c in range(n_chunks):
            recs = sh.sprite_chunk(c)
            lo, hi = c * cf, min((c + 1) * cf, sh.n_lists)
            assert len(recs) == sh.sprite_offsets[hi] - sh.sprite_offsets[lo], "chunk %d record count" % c
            assert np.all(recs["flags"] <= 0xF), "flags beyond bit 3"
            ok_list = np.repeat(n_rec[lo:hi] < 1000, n_rec[lo:hi])
            v = ok_list & ((recs["flags"] & FLAG_VISIBLE) != 0)
            r = recs[v]
            bad_range += int(np.count_nonzero((r["palette"] > 31) | (r["cols"] < 1) | (r["cols"] > 8) | (r["rows"] < 1) | (r["rows"] > 8)))
            total += len(recs)
        assert total == int(sh.sprite_offsets[-1]), "total records"
        assert bad_range == 0, "%d visible records out of Psikyo ranges" % bad_range
        h, w = m["obs_size"]
        cs = int(m["chunk_samples"])
        n_fc = int(m["frame_chunks"])
        got = 0
        for c in range(n_fc):
            fr = sh.frame_chunk(c)
            want = cs if c < n_fc - 1 else int(m["samples"]) - cs * (n_fc - 1)
            assert fr.shape == (want, h, w, 3), "frame chunk %d shape %s" % (c, fr.shape)
            got += fr.shape[0]
        assert got == int(m["samples"]) == len(sh.episode_frame), "samples"
        out.append("%s: %d lists, %d records, %d frame chunks" % (sh.source_id, sh.n_lists, total, n_fc))
    return "; ".join(out)
