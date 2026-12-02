"""check_x4c: X4c's checks for the code stage 2 carries over, and stage 2's rules (plan.md,
Correctness checks).

1. The paired stratified bootstrap: the same seed gives the same interval; a constructed
   difference (a always right, b never) gives 1 with interval [1, 1]; equal inputs give 0; a
   noisy constructed gain of 0.2 lies inside its interval.
2. Gate S2, the stage-2 verdict rule and the validation pick on every branch, ties included.
3. The checkpoint loader: missing, sha256 mismatch, state dict mismatch (another K), ok.
4. The evaluation-only rule: with every source's owner plane and sprite list made to raise,
   the training loader, the fixed batches and a training step still run; batches hold frames,
   shifts and rows only.
5. The cap ends the rung (a timeout outcome with its checkpoint) and the model is still scored,
   with the merge, split and hidden-FP rates per count bin equal to the overall rates pooled
   over the bins' frames.
"""

import os
import tempfile

import numpy as np
import torch

import data as D
import evaluate as E
import ladder
import ladder_run
import memguard as MG
import score as SC
import stats
import train as TR
from checks import fixture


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


def check_rules():
    assert SC.gate_s2(0.3) == "available" and SC.gate_s2(0.2999) == "stop"  # tie: >= 0.3
    v = SC.verdict_s2
    assert v(0.05, 0.001) == "supports"  # tie: >= 0.05
    assert v(0.0499, 0.001) == "inconclusive"
    assert v(0.05, 0.0) == "inconclusive"  # tie: low end not > 0
    assert v(0.0, -0.01) == "contradicts"  # tie: <= 0
    assert v(-0.05, -0.1) == "contradicts"
    assert v(0.0001, -0.01) == "inconclusive"
    assert v(0.2, -0.01) == "inconclusive"
    p = SC.pick_arm
    assert p({"a1": 0.2, "a2": 0.1}) == "a1" and p({"a1": 0.1, "a2": 0.2}) == "a2"
    assert p({"a1": 0.1, "a2": 0.1}) == "a1"  # tie: the first arm in the plan's order
    assert p({"a1": 0.0, "a2": 0.0}) == "a1"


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
    gain = check_bootstrap()
    check_rules()
    with tempfile.TemporaryDirectory() as tmp:
        guard = MG.MemoryGuard(1e15, lambda m: None, "cpu").start()
        ctx = fixture.TinyCtx(tmp, guard)
        try:
            check_ckpt_loader(tmp, ctx)
            check_eval_only(ctx)
            outcome, step = check_cap(tmp, ctx)
        finally:
            guard.stop()
            ctx.close()
    return "ok (constructed gain 0.2 -> %.3f [%.3f, %.3f]; cap: %s at step %d)" % (gain[0], gain[1], gain[2], outcome, step)
