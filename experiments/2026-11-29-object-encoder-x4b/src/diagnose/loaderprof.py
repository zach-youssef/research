"""Where a training batch's time goes (phase-1 rerun, the data-path profile).

Diagnostic only, not part of any result: times each stage of the data path one at a time, in
the main process, on the real shards and feature cache, and measures what the memory guard
counts per process.

Usage: python -I -B -X utf8 loaderprof.py <src dir> <runs dir (holds cache/)> <shard dir> <out json>
       [--workers N] [--path old|new] [--batches N]
"""

import argparse
import json
import os
import statistics
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("runs")
    ap.add_argument("shards")
    ap.add_argument("out")
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sections", default="machine,shards,decode,batch,feat,h2d,gpu,memory")
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import numpy as np
    import psutil
    import torch

    import data as D
    import main as M
    import shard_io
    import train as TR
    from featcache import FeatureCache

    secs = set(a.sections.split(","))
    out = {}
    cuda = torch.cuda.is_available()
    dev = "cuda" if cuda else "cpu"

    def med(xs):
        return statistics.median(xs) if xs else None

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def log(k, v):
        out[k] = v
        print(k, json.dumps(v, default=float), flush=True)
        json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1, default=float)

    if "machine" in secs:
        vm = psutil.virtual_memory()
        log("machine", {"ram_total": vm.total, "ram_available": vm.available, "cpus_logical": psutil.cpu_count(), "cpus_physical": psutil.cpu_count(False), "disk_free": psutil.disk_usage(a.runs).free, "gpu": torch.cuda.get_device_name(0) if cuda else None})

    sources = D.open_sources(a.shards, os.path.join(a.src, "data", "roles_gunbird.json"))
    cfg = M.FULL
    cache_dir = os.path.join(a.runs, "cache")
    shifts = [D.source_shifts(s, os.path.join(cache_dir, "shifts_%s.npy" % s.name)) for s in sources]
    sp = M.splits(sources, cfg)
    rowmaps, order = D.row_index(sources, [sp["train"], sp["val"], sp["g1"], sp["confirm"]])
    cache = FeatureCache(os.path.join(cache_dir, "feats_s5_pca%d.npy" % cfg["pca_dim"]))

    if "shards" in secs:
        info = []
        for s in sources:
            z = s.shard._zip
            fr = [i for i in z.infolist() if i.filename.startswith("frames_")]
            h, w = s.shard.meta["obs_size"]
            info.append({"name": s.name, "n": s.n, "chunk": s.chunk, "obs": [h, w], "file_bytes": os.path.getsize(s.path), "frame_chunks": len(fr), "frames_compressed_bytes": sum(i.compress_size for i in fr), "frames_raw_bytes": s.n * h * w * 3, "train_clips": len(sp["train"][len(info)])})
        log("shards", {"sources": info, "rows": len(order), "feat_row_bytes": cache.row_bytes, "feat_rows": len(cache)})

    rng = np.random.default_rng(1)
    if "decode" in secs:
        s = sources[0]
        z = s.shard._zip
        import zstandard

        rd, dc, rd2 = [], [], []
        chunks = rng.choice(s.n // s.chunk, size=8, replace=False)
        for c in chunks:
            t0 = time.perf_counter()
            b = z.read("frames_%05d.zst" % c)
            t1 = time.perf_counter()
            raw = zstandard.ZstdDecompressor().decompressobj().decompress(b)
            t2 = time.perf_counter()
            z.read("frames_%05d.zst" % c)
            t3 = time.perf_counter()
            rd.append(t1 - t0)
            dc.append(t2 - t1)
            rd2.append(t3 - t2)
        # Per-frame zstd of the same frames: what a frame-granular cache would cost.
        h, w = s.shard.meta["obs_size"]
        frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
        cctx = zstandard.ZstdCompressor(level=3)
        dctx = zstandard.ZstdDecompressor()
        comp = [cctx.compress(f.tobytes()) for f in frames]
        t0 = time.perf_counter()
        for cb in comp:
            dctx.decompress(cb)
        per_frame_dec = (time.perf_counter() - t0) / len(comp)
        log("decode", {"chunk_frames": len(frames), "chunk_compressed_mb": len(b) / 1e6, "chunk_raw_mb": len(raw) / 1e6, "zip_read_s_first": med(rd), "zip_read_s_again": med(rd2), "zstd_chunk_s": med(dc), "zstd_per_frame_level3_ratio": frames.nbytes / sum(len(x) for x in comp), "zstd_per_frame_decode_ms": 1e3 * per_frame_dec})

    if "batch" in secs:
        # One process, as a worker produces batches: how many chunk decodes per batch, and their share.
        stats = {"decodes": 0, "decode_s": 0.0}
        orig = shard_io.Shard.frame_chunk

        def counted(self, c):
            if c in self._frame_cache:
                return orig(self, c)
            t0 = time.perf_counter()
            r = orig(self, c)
            stats["decodes"] += 1
            stats["decode_s"] += time.perf_counter() - t0
            return r

        shard_io.Shard.frame_chunk = counted
        ds = D.ClipStream(sources, sp["train"], shifts, rowmaps, cfg["batch"], cfg["group"], 0)
        it = iter(ds)
        ts = []
        for _ in range(a.batches):
            t0 = time.perf_counter()
            next(it)
            ts.append(time.perf_counter() - t0)
        shard_io.Shard.frame_chunk = orig
        log("batch_one_process", {"batch": cfg["batch"], "group": cfg["group"], "s_per_batch_median": med(ts), "s_per_batch_mean": float(np.mean(ts)), "decodes_per_batch": stats["decodes"] / a.batches, "decode_share": stats["decode_s"] / sum(ts)})

    if "feat" in secs:
        res = {}
        for n in (16, 64):
            for srt in (False, True):
                ts = []
                for _ in range(10):
                    ids = rng.choice(len(cache), size=n, replace=False)
                    if srt:
                        ids = np.sort(ids)
                    t0 = time.perf_counter()
                    cache.rows(ids)
                    ts.append(time.perf_counter() - t0)
                res["rows%d%s" % (n, "_sorted" if srt else "")] = {"s_median": med(ts), "mb_per_s": n * cache.row_bytes / 1e6 / med(ts)}
        log("feat_read", res)

    if "h2d" in secs and cuda:
        h, w = sources[0].shard.meta["obs_size"]
        res = {}
        for name, shape, dt in (("frames_u8", (cfg["batch"], 4, h, w, 3), torch.uint8), ("feat16_last", (cfg["batch"], 44, 64, 64), torch.float16), ("feat64_all", (cfg["batch"] * 4, 44, 64, 64), torch.float16)):
            for pin in (False, True):
                x = torch.empty(shape, dtype=dt).pin_memory() if pin else torch.empty(shape, dtype=dt)
                ts = []
                for _ in range(10):
                    sync()
                    t0 = time.perf_counter()
                    x.to("cuda", non_blocking=pin)
                    sync()
                    ts.append(time.perf_counter() - t0)
                res["%s%s" % (name, "_pinned" if pin else "")] = {"mb": x.numel() * x.element_size() / 1e6, "s_median": med(ts), "gb_per_s": x.numel() * x.element_size() / 1e9 / med(ts)}
        log("h2d", res)

    if "gpu" in secs and cuda:
        # The input preparation train_step runs before the forward: prepare (motion targets) and the
        # feature-row gather + interpolation, timed apart.
        ds = D.ClipStream(sources, sp["train"], shifts, rowmaps, cfg["batch"], cfg["group"], 0)
        it = iter(ds)
        c = {"feat_in": False, "grid": (56, 80)}
        tp, tf, tf_all = [], [], []
        for i in range(8):
            frames, sh, rows = next(it)
            sync()
            t0 = time.perf_counter()
            TR.prepare(frames, sh, "cuda")
            sync()
            t1 = time.perf_counter()
            TR.cache_feats(cache, rows.numpy()[:, -1:], c["grid"], "cuda")
            sync()
            t2 = time.perf_counter()
            TR.cache_feats(cache, rows.numpy(), c["grid"], "cuda")
            sync()
            t3 = time.perf_counter()
            if i >= 2:
                tp.append(t1 - t0)
                tf.append(t2 - t1)
                tf_all.append(t3 - t2)
        log("inputs_main_thread", {"prepare_s": med(tp), "feats_last_frame_s": med(tf), "feats_all_frames_s": med(tf_all)})

    if "memory" in secs:
        # What the guard counts: rss (working set on Windows) vs private bytes, per process, with
        # the X4b DataLoader's workers after some batches; and a memory map's touched pages.
        def mem(p):
            mi = p.memory_info()
            d = {"rss": mi.rss}
            for k in ("private", "vms", "uss"):
                if hasattr(mi, k):
                    d[k] = getattr(mi, k)
            try:
                d["uss"] = p.memory_full_info().uss
            except Exception:
                pass
            return d

        me = psutil.Process()
        ds = D.ClipStream(sources, sp["train"], shifts, rowmaps, cfg["batch"], cfg["group"], 0)
        dl = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=a.workers, persistent_workers=True, prefetch_factor=2)
        it = iter(dl)
        t0 = time.perf_counter()
        ts = []
        for _ in range(a.batches * 2):
            t1 = time.perf_counter()
            next(it)
            ts.append(time.perf_counter() - t1)
        procs = {"main": mem(me)}
        for i, ch in enumerate(me.children(recursive=True)):
            try:
                procs["child%d" % i] = mem(ch)
            except psutil.Error:
                pass
        log("workers", {"workers": a.workers, "s_per_batch_from_loader_median": med(ts[a.batches:]), "per_process": procs, "tree_rss": sum(v["rss"] for v in procs.values()), "tree_private": sum(v.get("private", v.get("uss", 0)) for v in procs.values())})
        it._shutdown_workers()
        del it, dl
        mm = np.load(cache.path, mmap_mode="r")
        before = mem(me)
        ids = np.sort(rng.choice(len(mm), size=3000, replace=False))
        s = 0.0
        for i in ids:
            s += float(mm[i, 0, 0, 0])
        after = mem(me)
        log("mmap_touch", {"rows": len(ids), "bytes_touched": len(ids) * cache.row_bytes, "before": before, "after": after})


if __name__ == "__main__":
    main()
