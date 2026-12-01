"""check_x4c: X4c's new code paths (plan.md, Correctness checks, "New for X4c").

1. K-Means on a constructed feature map (one constant feature per sprite region) recovers the
   regions: obj_recall 1 on the frame.
2. The paired stratified bootstrap: the same seed gives the same interval; a constructed
   difference (a always right, b never) gives 1 with interval [1, 1]; equal inputs give 0; a
   noisy constructed gain of 0.2 lies inside its interval.
3. The remedy trigger, Gates S1/S2 and both verdict rules on every branch, ties included.
4. Overlay export: one PNG per frame and segmenter, the frame's size, a fixed table of K
   distinct colours, the picks per recording.
5. The checkpoint loader: missing, sha256 mismatch, state dict mismatch (another K), ok.
6. The evaluation-only rule: with every source's owner plane and sprite list made to raise,
   the training loader, the fixed batches and a training step still run; batches hold frames,
   shifts and rows only.
7. The restart path: an interrupted ladder dir is set aside as ladder.attempt<k> (so the rung
   restarts from step 0), the cache is untouched, a third interruption stops (TooManyRestarts),
   a finished ladder dir is reused and its attempt keeps its training time and outcome, also
   when the process died before recording them (and when attempts.json is missing).
8. The cap ends the rung (a timeout outcome with its checkpoint) and the model is still scored,
   with the merge, split and hidden-FP rates per count bin equal to the overall rates pooled
   over the bins' frames.
9. The phase records' code check (main.require): a record from other inputs, or from a dirty
   tree, is refused on a clean tree; a missing record is refused.
"""

import json
import os
import tempfile

import numpy as np
import torch

import data as D
import evaluate as E
import ladder
import ladder_run
import memguard as MG
import metrics as M
import score as SC
import stats
import synth
import train as TR
from checks import fixture


def check_kmeans():
    grid = (14, 20)
    reg = np.zeros(grid, np.int64)
    k = 4
    reg[2:6, 2:6], reg[8:12, 3:9], reg[1:5, 12:18] = 1, 2, 3
    feat = np.eye(8, dtype=np.float32)[reg.reshape(-1)] * 5.0
    feat += np.random.default_rng(0).standard_normal(feat.shape).astype(np.float32) * 0.01
    lab = SC.kmeans_grid(feat, grid, k=k)
    assert lab.shape == grid
    # each region one label, distinct labels
    ids = [np.unique(lab[reg == r]) for r in range(k)]
    assert all(len(i) == 1 for i in ids) and len({int(i[0]) for i in ids}) == k, ids
    owner = TR.native(reg.astype(np.int16))  # sprites 1..3, background 0
    r = M.evaluate_frame(TR.native(lab), owner, 3)
    assert len(r["vis_ids"]) == 3 and r["matched"].all(), r
    assert np.array_equal(SC.kmeans_grid(feat, grid, k=k), lab)  # seeded


def check_bootstrap():
    rng = np.random.default_rng(1)
    strata = np.repeat(np.arange(4), 25)
    den = rng.integers(1, 6, 100)
    na = den.copy()
    nb = np.zeros_like(den)
    p, lo, hi, n = SC.paired_diff(na, nb, den, strata)
    assert p == 1.0 and lo == 1.0 and hi == 1.0 and n == int(den.sum()), (p, lo, hi)
    p, lo, hi, _ = SC.paired_diff(na, na, den, strata)
    assert p == 0.0 and lo == 0.0 and hi == 0.0
    a = rng.binomial(den, 0.6)
    b = rng.binomial(den, 0.4)
    r1 = SC.paired_diff(a, b, den, strata)
    r2 = SC.paired_diff(a, b, den, strata)
    assert r1 == r2, (r1, r2)
    assert r1[1] < r1[0] < r1[2] and r1[1] < 0.2 < r1[2], r1
    assert stats.BOOT_SEED == 20261130 and stats.BOOT_N == 2000
    return r1


def m_of(**kw):
    base = dict(merge_rate=0.1, active_slots_median=20.0, split_rate_large=0.05, hidden_fp_rate=0.1, obj_recall_large=0.2, obj_recall_tiny=0.2)
    base.update(kw)
    return {k: {"value": v} for k, v in base.items()}


def check_rules():
    K = 32
    T = SC.trigger
    assert T(m_of(merge_rate=0.5), K)[0] == "a"  # tie: >= 0.5
    assert T(m_of(merge_rate=0.49), K)[0] == "a" and T(m_of(merge_rate=0.49), K)[1] == "none of the rules holds"
    assert T(m_of(active_slots_median=15.9), K)[0] == "a"
    assert T(m_of(active_slots_median=16.0), K)[1] == "none of the rules holds"  # tie: not < K/2
    assert T(m_of(split_rate_large=0.2), K)[0] == "b"
    assert T(m_of(hidden_fp_rate=0.5), K)[0] == "b"
    assert T(m_of(hidden_fp_rate=0.49), K)[1] == "none of the rules holds"
    assert T(m_of(obj_recall_large=0.3, obj_recall_tiny=0.09), K)[0] == "c"
    assert T(m_of(obj_recall_large=0.3, obj_recall_tiny=0.1), K)[1] == "none of the rules holds"  # tie: not < 0.1
    assert T(m_of(obj_recall_large=0.29, obj_recall_tiny=0.0), K)[1] == "none of the rules holds"
    # (a) wins over (b) and (c); (b) over (c)
    assert T(m_of(merge_rate=0.6, split_rate_large=0.5, obj_recall_large=0.5, obj_recall_tiny=0.0), K)[0] == "a"
    assert T(m_of(split_rate_large=0.5, obj_recall_large=0.5, obj_recall_tiny=0.0), K)[0] == "b"
    assert SC.gate_s1(0.1) == "stage2" and SC.gate_s1(0.0999) == "stop"
    assert SC.gate_s2(0.3) == "available" and SC.gate_s2(0.2999) == "stop"
    v = SC.verdict_c10
    assert v(-0.05, -0.001, 0.2) == "supports"
    assert v(-0.05, 0.0, 0.5) == "inconclusive"  # tie: hi not < 0
    assert v(-0.019, 0.01, 0.2) == "contradicts"
    assert v(-0.02, 0.01, 0.2) == "inconclusive"  # tie: lo not > -0.02
    assert v(-0.05, -0.01, 0.199) == "inconclusive" and v(-0.01, 0.01, 0.199) == "inconclusive"
    g = SC.verdict_gain
    assert g(0.05, 0.001, 0.1) == "supports"
    assert g(0.0499, 0.001, 0.1) == "inconclusive"
    assert g(0.05, 0.0, 0.1) == "inconclusive"  # tie: lo not > 0
    assert g(-0.05, -0.1, -0.001) == "contradicts"
    assert g(-0.05, -0.1, 0.0) == "inconclusive"  # tie: hi not < 0


def synth_gt(per=2):
    sources = synth.synth_sources()
    shifts = [D.source_shifts(s) for s in sources]
    ends = [D.even(D.split(s, 10, 4)[1], per) for s in sources]
    return E.GroundTruth(sources, ends, shifts, D.T)


def check_overlays(tmp):
    gt = synth_gt(3)
    rng = np.random.default_rng(2)
    grids = [rng.integers(0, 4, (56, 80)).astype(np.int16) for _ in gt.items]
    rows, frames, _ = SC.score_grids(gt, grids)
    picks = SC.pick_overlay_frames(frames, 2)
    assert len(picks) == 2 * len(gt.sources) and len(set(picks)) == len(picks), picks
    for s in range(len(gt.sources)):
        assert sum(1 for p in picks if gt.items[p][0] == s) == 2
    col = SC.colour_table(32)
    assert col.shape == (32, 3) and col.dtype == np.uint8 and len({tuple(c) for c in col}) == 32
    assert np.array_equal(col, SC.colour_table(32))
    out = os.path.join(tmp, "ov")
    files = SC.write_overlays(out, gt, picks, {"r3": grids, "kmeans": grids}, col)
    assert len(files) == 2 * len(picks) and sorted(os.listdir(out)) == sorted(os.path.basename(f) for f in files)
    from PIL import Image

    h, w = gt.sources[0].frame(0).shape[:2]
    for f in files:
        im = Image.open(f)
        assert im.size == (w, h) and im.mode == "RGB", (f, im.size, im.mode)
    return len(files)


def check_ckpt_loader(tmp, ctx):
    cfg = ctx.model_cfg({})
    tr = ctx.make_trainer({})
    p = os.path.join(tmp, "ckpt.pt")
    ladder_run.save_ckpt(p, tr, ladder.Controller(ladder.Rules()), {"rung_used_s": 0.0, "setting_over": {}})
    sha = SC.sha256_file(p)
    assert SC.load_ckpt_model(os.path.join(tmp, "none.pt"), sha, cfg, "cpu")[1]["status"] == "missing"
    assert SC.load_ckpt_model("", sha, cfg, "cpu")[1]["status"] == "missing"
    assert SC.load_ckpt_model(p, "0" * 64, cfg, "cpu")[1]["status"] == "sha256 mismatch"
    m, rec = SC.load_ckpt_model(p, sha, dict(cfg, K=cfg["K"] * 2), "cpu")
    assert m is None and rec["status"].startswith("state dict mismatch"), rec
    m, rec = SC.load_ckpt_model(p, sha, cfg, "cpu")
    assert rec["status"] == "ok" and rec["step"] == 0
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), tr.model.state_dict().values()))


def check_eval_only(ctx):
    """No owner plane reaches training: every source's mask() and sprites() raise."""

    def boom(*a, **k):
        raise AssertionError("training read an owner plane or sprite list")

    saved = [(s.mask, s.sprites) for s in ctx.sources]
    for s in ctx.sources:
        s.mask = boom
        s.sprites = boom
    try:
        loader, it = ctx.make_loader({"workers": 0})
        b = next(it)
        assert len(b) in (3, 5)
        assert b[0].dtype == torch.uint8 and b[0].shape[-1] == 3, b[0].shape  # RGB frames only
        tr = ctx.make_trainer({})
        tr.train_step(b)
        for vb in ctx.val_batches():
            assert len(vb) == 3 and vb[0].shape[-1] == 3
            TR.inputs(vb, ctx.cache, tr.cfg, "cpu")
    finally:
        for s, (mk, sp) in zip(ctx.sources, saved):
            s.mask, s.sprites = mk, sp


def check_restart(tmp):
    import main

    work = os.path.join(tmp, "work")
    os.makedirs(os.path.join(work, "cache"))
    marker = os.path.join(work, "cache", "feats.npy.done.json")
    open(marker, "w").write("{}")
    clock = iter(range(1000, 100000, 100))
    now = lambda: float(next(clock))
    att, fin = main.begin_attempt(work, now=now)
    assert not fin and len(att) == 1 and att[0]["attempt"] == 1
    lad = os.path.join(work, "ladder")
    for k in (1, 2):
        os.makedirs(lad)
        open(os.path.join(lad, "ckpt_R3.pt"), "wb").write(b"x")  # a mid-rung checkpoint
        att, fin = main.begin_attempt(work, now=now)
        assert not fin and not os.path.exists(lad), "the rung would resume from the old checkpoint"
        assert os.path.isdir(lad + ".attempt%d" % k) and att[k - 1]["interrupted"] and att[k - 1]["dir"] == "ladder.attempt%d" % k
        assert att[-1]["attempt"] == k + 1 and "ended" not in att[-1]
        assert os.path.exists(marker)
    os.makedirs(lad)
    try:
        main.begin_attempt(work, now=now)
        raise AssertionError("a third interruption must stop")
    except main.TooManyRestarts:
        pass
    assert os.path.exists(marker)
    # a finished ladder dir is reused, not set aside
    work2 = os.path.join(tmp, "work2")
    lad2 = os.path.join(work2, "ladder")
    os.makedirs(lad2)
    open(os.path.join(lad2, "ckpt_R3.pt"), "wb").write(b"x")
    json.dump({"done": True, "used_s": 5.0, "records": {"R3": {"outcome": ladder.TIMEOUT_CAP}}}, open(os.path.join(lad2, ladder_run.STATE), "w"))
    json.dump([{"attempt": 1, "started": 900.0}], open(os.path.join(work2, "attempts.json"), "w"))
    att, fin = main.begin_attempt(work2, now=now)
    assert fin and os.path.isdir(lad2) and not os.path.exists(lad2 + ".attempt1")
    # the process died after the rung ended: the attempt keeps the rung's training time
    assert len(att) == 1 and att[0]["used_s"] == 5.0 and att[0]["outcome"] == ladder.TIMEOUT_CAP and att[0]["ended"] is not None, att
    # with attempts.json lost too, the finished rung still gets an attempt with its time
    os.remove(os.path.join(work2, "attempts.json"))
    att, fin = main.begin_attempt(work2, now=now)
    assert fin and len(att) == 1 and att[0]["used_s"] == 5.0, att
    return len(att)


def check_require(tmp):
    import main

    work = os.path.join(tmp, "req")
    os.makedirs(work)
    real = main.provenance
    try:
        main.provenance = lambda: ("abc", False, {"src": "1"}, [])
        try:
            main.require(work, "prep", True)
            raise AssertionError("a missing prep.json must be refused")
        except SystemExit:
            pass
        refused = 0
        for rec, ok in (({"inputs": {"src": "1"}, "dirty": False}, True), ({"inputs": {"src": "2"}, "dirty": False}, False), ({"inputs": {"src": "1"}, "dirty": True}, False)):
            json.dump(rec, open(os.path.join(work, "prep.json"), "w"))
            for smoke in (True, False):
                try:
                    main.require(work, "prep", smoke)
                    assert ok, "a record from other code was accepted: %s" % rec
                except SystemExit:
                    assert not ok, "a record from this code was refused: %s" % rec
                    refused += 1
        assert refused == 4
        # from a dirty tree any record is accepted (exploratory)
        main.provenance = lambda: ("abc", True, {"src": "9"}, ["x"])
        main.require(work, "prep", False)
    finally:
        main.provenance = real


def check_cap(tmp, ctx):
    rules = ladder.Rules(warmup=2, eval_every=3, w_s=1000, w_p=1000, half_life=6, g1_every=1000, g1_min=2.0)
    out = os.path.join(tmp, "cap")
    lad = ladder_run.Ladder(ctx, [("R3", {})], ctx.model_cfg({}), rules, 3.0, out, stop_margin_s=0, ckpt_every_s=1e9, log_every=1000)
    state = lad.run()
    rec = state["records"]["R3"]
    assert rec["outcome"] in (ladder.TIMEOUT_CAP, ladder.TIMEOUT_SHARE), rec["outcome"]
    assert rec["step"] > 0 and state["done"]
    d = torch.load(os.path.join(out, "ckpt_R3.pt"), weights_only=False, map_location="cpu")
    tr = ctx.make_trainer({})
    tr.load_state_dict(d["trainer"])
    assert tr.step == rec["step"]
    gt = E.GroundTruth(ctx.sources, ctx.val, ctx.shifts, D.T)
    _, gen = D.fixed_batches(ctx.sources, ctx.val, ctx.shifts, ctx.rowmaps, 2)
    g, a, _ = SC.model_grids(tr.model, gen(), ctx.cache, tr.cfg, "cpu")
    rows, frames, n_used = SC.score_grids(gt, g, a)
    m, _, per_bin = SC.summary(rows, frames, n_used, "")
    assert 0.0 <= m["obj_recall_all"]["value"] <= 1.0
    # per count bin: the bins' pooled numerators and denominators add up to the overall rate
    for k in ("merge_rate", "split_rate", "hidden_fp_rate"):
        bins = [b[k] for b in per_bin if b[k] is not None]
        assert bins, k
        tot = sum(b["n"] for b in bins)
        assert tot == m[k]["n"], (k, tot, m[k]["n"])
        pooled = sum(b["value"] * b["n"] for b in bins) / tot
        assert abs(pooled - m[k]["value"]) < 1e-9, (k, pooled, m[k]["value"])
        for b in bins:
            assert b["ci"]["low"] <= b["value"] <= b["ci"]["high"], (k, b)
    return rec["outcome"], rec["step"]


def run():
    check_kmeans()
    gain = check_bootstrap()
    check_rules()
    with tempfile.TemporaryDirectory() as tmp:
        n_png = check_overlays(tmp)
        restarts = check_restart(tmp)
        check_require(tmp)
        guard = MG.MemoryGuard(1e15, lambda m: None, "cpu").start()
        ctx = fixture.TinyCtx(tmp, guard)
        try:
            check_ckpt_loader(tmp, ctx)
            check_eval_only(ctx)
            outcome, step = check_cap(tmp, ctx)
        finally:
            guard.stop()
            ctx.close()
    return "ok (constructed gain 0.2 -> %.3f [%.3f, %.3f]; %d overlays; restart attempts %d; cap: %s at step %d)" % (gain[0], gain[1], gain[2], n_png, restarts, outcome, step)
