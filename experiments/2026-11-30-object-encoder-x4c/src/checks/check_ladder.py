"""check_ladder: Stage L's controller and loop (plan.md, "Stage L" and its checks).

1. The known-answer traces (checks/known_answer_traces.json, X4b's bug check): neither is ever
   stuck; X4a's path is separated at step 1,500 and the reference at 6,500 (the plan's text says
   1,250 for X4a: that is its first qualifying evaluation; "separated" needs two in a row).
2. A flat collapsed trace (slot_cos 0.99, spread_slot 0.005, constant loss) is stuck at step
   2,500, the first evaluation the rule allows.
3. A separated trace whose loss is flat halves the lr at the first plateau that fails G1 (never
   below half the peak) and is converged-fail at the second; a G1 answer of 0.3 on both the
   validation and the confirming evaluation is a pass.
4. Shares, the continuation pick; the schedule: linear warm-up with no jump, constant after,
   lr_scale never below 0.5.
5. The collapse metrics on constructed alphas: identical slots give slot_cos 1, spread_slot 0;
   a one-hot partition gives top_share 1/K's share and distinct K.
6. The ladder loop on the tiny fixture: a mid-rung resume from the checkpoint continues the
   step count and the cap clock; a timed-out ladder runs every rung. The resume loads the
   checkpoint onto the CPU whatever the ladder's device (X4b's first resume at f34dc9e mapped it
   to cuda and torch.set_rng_state rejected the moved RNG state); the loop runs again on an
   accelerator when there is one (CUDA, else MPS).
7. The RNG state round-trips through set_rng_state with its tensors on an accelerator, as a
   checkpoint mapped there gives them (CUDA, else MPS; skipped on a CPU-only host): the CPU
   generator's next draws, and on CUDA the device generator's too.
"""

import json
import os
import tempfile
import time

import torch

import ladder
import ladder_run
import memguard as MG
import slotstats
import train as TR
from checks import fixture

HERE = os.path.dirname(os.path.abspath(__file__))


def drive(trace, g1=0.0, confirm=None, rules=None):
    c = ladder.Controller(rules or ladder.Rules())
    for st, loss, cos, sp in trace:
        r = c.on_eval(st, loss, cos, sp, 0.0)
        if r["outcome"]:
            break
        if r["g1"] and c.on_g1(st, g1) == "confirm":
            c.on_confirm(st, g1 if confirm is None else confirm, 0.5)
        if c.outcome:
            break
    return c


def check_known_answer():
    d = json.load(open(os.path.join(HERE, "known_answer_traces.json"), encoding="utf-8"))
    for name, sep in (("x4a", 1500), ("ref", 6500)):
        c = drive(d["traces"][name])
        assert c.outcome != ladder.STUCK, (name, c.events)
        assert c.separated_at == sep, (name, c.separated_at)


def check_flat_collapsed():
    trace = [(s, 0.04, 0.99, 0.005) for s in range(250, 6001, 250)]
    c = drive(trace)
    assert c.outcome == ladder.STUCK and c.events[-1][0] == 2500, c.events


def check_flat_separated():
    trace = [(s, 0.04, 0.3, 1.0) for s in range(250, 10001, 250)]
    c = drive(trace)
    halve = [e for e in c.events if e[1].startswith("plateau 1")]
    assert halve and halve[0][0] == 1250, c.events  # separated at 500; flat for W_p = 1,000
    assert c.outcome == ladder.CONVERGED_FAIL and c.events[-1][0] == 2250, c.events
    assert c.lr_scale == 0.5
    c = drive(trace, g1=0.3)
    assert c.outcome == ladder.PASS and c.events[-1][0] == 500, c.events
    c = drive(trace, g1=0.3, confirm=0.1)
    assert any(e[1] == "val-pass-unconfirmed" for e in c.events) and c.outcome == ladder.CONVERGED_FAIL, c.events
    c2 = ladder.Controller.from_dict(json.loads(json.dumps(c.to_dict())))
    assert c2.to_dict() == c.to_dict()


def check_time_and_schedule():
    assert ladder.share_s(43200, 0, 4) == 10800 and ladder.share_s(43200, 43200, 2) == 0
    recs = [
        {"rung": "R0", "outcome": ladder.STUCK, "separated": False, "growth": 9.0},
        {"rung": "R1", "outcome": ladder.TIMEOUT_SHARE, "separated": False, "growth": 3.0},
        {"rung": "R2", "outcome": ladder.TIMEOUT_SHARE, "separated": True, "val_recall_large": 0.1, "growth": 1.0},
        {"rung": "R3", "outcome": ladder.TIMEOUT_SHARE, "separated": True, "val_recall_large": 0.2, "growth": 1.0},
    ]
    assert ladder.pick_continuation(recs) == "R3"
    assert ladder.pick_continuation(recs[:2]) == "R1"
    assert ladder.pick_continuation(recs[:1]) is None
    lrs = [ladder.lr_at(s, 4e-4, 1000) for s in range(2000)]
    jumps = [b - a for a, b in zip(lrs, lrs[1:])]
    assert max(jumps) <= 4e-4 / 1000 + 1e-12 and lrs[999] == 4e-4 and lrs[-1] == 4e-4
    assert ladder.lr_at(5000, 4e-4, 1000, 0.5) == 2e-4
    c = ladder.Controller(ladder.Rules())
    c.plateau_pending = True
    c._plateau_action(1000)
    assert c.lr_scale == 0.5


def check_collapse_metrics():
    k, p, d = 4, 12, 6
    a = torch.full((1, k, p), 1.0 / k)
    s = torch.ones(1, k, d)
    m = slotstats.collapse_stats(a, s)
    assert abs(m["slot_cos"] - 1) < 1e-6 and m["spread_slot"] < 1e-6, m
    lab = torch.arange(p) % k
    a = torch.nn.functional.one_hot(lab, k).T[None].float() * 0.97 + 0.01
    s = torch.eye(k, d)[None]
    m = slotstats.collapse_stats(a, s)
    assert abs(m["top_share"] - 0.25) < 1e-6 and m["distinct"] == k and abs(m["slot_cos"]) < 1e-6 and m["spread_slot"] > 1, m


def check_loop_resume(tmp, device="cpu"):
    guard = MG.MemoryGuard(1e15, lambda m: None, "cpu").start()
    ctx = fixture.TinyCtx(tmp, guard)
    ctx.device = device
    try:
        rules = ladder.Rules(warmup=2, eval_every=3, w_s=6, w_p=6, half_life=6, g1_every=6)
        out = os.path.join(tmp, "lad")
        rungs = [("R0", {}), ("R1", {"pos": "fourier", "balance_motion": True})]
        lad = ladder_run.Ladder(ctx, rungs, ctx.model_cfg({}), rules, 1e9, out, stop_margin_s=0, ckpt_every_s=1e9, log_every=1000)
        # Stop R0 after 4 steps as an interruption would: run with a batch source that raises.
        make = ctx.make_loader

        class Stop(Exception):
            pass

        def interrupted(setting, start):
            ds, it = make(setting, start)

            def gen():
                for i, b in enumerate(it):
                    if i == 4:
                        lad.ctx.guard.checkpoint_fn()
                        raise Stop()
                    yield b

            return ds, gen()

        ctx.make_loader = interrupted
        try:
            lad.run()
        except Stop:
            pass
        st = torch.load(lad.ckpt_path("R0"), weights_only=False)
        assert st["trainer"]["step"] == 4 and st["trainer"]["batches"] == 4, st["trainer"]["step"]
        ctx.make_loader = make
        # Resume with 4 s of cap left: R0 continues from step 4, the ladder ends by timeout.
        used = json.load(open(os.path.join(out, ladder_run.STATE), encoding="utf-8"))["used_s"]
        assert used > 0
        # The resume must load the checkpoint onto the CPU: recorded here, since on the CPU a
        # map_location of the ladder's device would pass too; on an accelerator the resume itself fails.
        seen = []
        load = torch.load

        def recording_load(*a, **k):
            seen.append(k.get("map_location"))
            return load(*a, **k)

        ladder_run.torch.load = recording_load
        # R4-M1: every rung run from Ladder.run (a continuation included) starts right after
        # the device is freed, and every evaluation is followed by freeing it. Only top-level
        # run_rung calls are recorded (a recompute fallback calls itself), so a missing free
        # before a continuation of the rung just run shows up (Review 5 nit 2).
        order = []
        depth = [0]
        free, run_rung = ladder_run.stagep.free_device, ladder_run.Ladder.run_rung
        ev, fev = ladder_run.Ladder._evaluate, ladder_run.Ladder._final_eval

        def recording_free(d):
            order.append(("free", d))
            return free(d)

        reset = ladder_run.stagep.reset_peaks

        def recording_reset(d):
            order.append(("reset", d))
            return reset(d)

        def recording_run_rung(self, name, *a, **k):
            if depth[0] == 0:
                order.append(("rung", name, k.get("continuing", a[2] if len(a) > 2 else False)))
            depth[0] += 1
            try:
                return run_rung(self, name, *a, **k)
            finally:
                depth[0] -= 1

        def recording(fn, tag):
            def wrapped(self, *a, **k):
                try:
                    return fn(self, *a, **k)
                finally:
                    order.append((tag,))

            return wrapped

        ladder_run.stagep.free_device = recording_free
        ladder_run.stagep.reset_peaks = recording_reset
        ladder_run.Ladder.run_rung = recording_run_rung
        ladder_run.Ladder._evaluate = recording(ev, "eval")
        ladder_run.Ladder._final_eval = recording(fev, "final_eval")
        lad2 = ladder_run.Ladder(ctx, rungs, ctx.model_cfg({}), rules, used + 4.0, out, stop_margin_s=0, ckpt_every_s=1e9, log_every=1000)
        t = time.time()
        try:
            state = lad2.run()
        finally:
            ladder_run.torch.load = load
            ladder_run.stagep.free_device, ladder_run.Ladder.run_rung = free, run_rung
            ladder_run.Ladder._evaluate, ladder_run.Ladder._final_eval = ev, fev
            ladder_run.stagep.reset_peaks = reset
        # Review 6 nit 2: each rung resets the device peak stats before anything else, so its
        # rec["peak_vram"] is its own.
        rungs_at = [i for i, o in enumerate(order) if o[0] == "rung"]
        assert all(order[i + 1] == ("reset", device) for i in rungs_at), order
        order = [o for o in order if o[0] != "reset"]
        rungs_at = [i for i, o in enumerate(order) if o[0] == "rung"]
        evals_at = [i for i, o in enumerate(order) if o[0] in ("eval", "final_eval")]
        assert rungs_at and all(i > 0 and order[i - 1] == ("free", device) for i in rungs_at), order
        assert evals_at and all(i + 1 < len(order) and order[i + 1] == ("free", device) for i in evals_at), order
        assert time.time() - t < 60
        assert seen and all(m == "cpu" for m in seen), seen
        r0 = state["records"]["R0"]
        assert r0["step"] > 4 and r0["outcome"] in (ladder.TIMEOUT_SHARE, ladder.TIMEOUT_CAP, ladder.STUCK, ladder.CONVERGED_FAIL), r0["outcome"]
        assert state["done"] and state["used_s"] >= used + 4.0 - 1e-6
        if "R1" in state["records"]:
            assert "motion_balance" in state["records"]["R1"]
    finally:
        guard.stop()
        ctx.close()


def check_frees(tmp):
    """R4-M1 / Review 5 nit 2: the continuation of the rung just run is preceded by freeing the
    device (constructed state: both rungs timed out, R1 picked to continue), and Stage P's
    rung_evals frees the device after its evaluations as the ladder does."""
    guard = MG.MemoryGuard(1e15, lambda m: None, "cpu").start()
    ctx = fixture.TinyCtx(tmp, guard)
    try:
        rules = ladder.Rules(warmup=2, eval_every=3, w_s=6, w_p=6, half_life=6, g1_every=6)
        rungs = [("R0", {}), ("R1", {"pos": "fourier"})]
        lad = ladder_run.Ladder(ctx, rungs, ctx.model_cfg({}), rules, 1e9, os.path.join(tmp, "fr"), stop_margin_s=0, ckpt_every_s=1e9, log_every=1000)
        order = []
        free, run_rung, pick = ladder_run.stagep.free_device, ladder_run.Ladder.run_rung, ladder.pick_continuation

        def fake_run_rung(self, name, setting, share, continuing=False):
            order.append(("rung", name, continuing))
            rec = self.state["records"].setdefault(name, {"share_s": share})
            rec.update(outcome=ladder.TIMEOUT_SHARE)
            return rec

        ladder_run.stagep.free_device = lambda d: order.append(("free", d))
        ladder_run.Ladder.run_rung = fake_run_rung
        ladder.pick_continuation = lambda recs: "R1"
        try:
            lad.run()
            n = len(order)
            ladder_run.rung_evals(ctx, ctx.make_trainer(ctx.model_cfg({})))
        finally:
            ladder_run.stagep.free_device, ladder_run.Ladder.run_rung, ladder.pick_continuation = free, run_rung, pick
        want = [("free", "cpu"), ("rung", "R0", False), ("free", "cpu"), ("rung", "R1", False), ("free", "cpu"), ("rung", "R1", True)]
        assert order[:n] == want, order
        assert order[n:] == [("free", "cpu")], order[n:]
    finally:
        guard.stop()
        ctx.close()


def accelerator():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return None


def check_rng_state_cross_device():
    dev = accelerator()
    if dev is None:
        return "skipped (no accelerator)"
    st = TR.rng_state()
    moved = dict(st, torch=st["torch"].to(dev))
    if "cuda" in st:
        moved["cuda"] = [t.to(dev) for t in st["cuda"]]
    want = torch.rand(4)
    want_cuda = torch.rand(4, device="cuda") if "cuda" in st else None
    TR.set_rng_state(moved)
    assert torch.equal(torch.rand(4), want)
    if want_cuda is not None:
        assert torch.equal(torch.rand(4, device="cuda"), want_cuda)
    return dev


def run():
    check_known_answer()
    check_flat_collapsed()
    check_flat_separated()
    check_time_and_schedule()
    check_collapse_metrics()
    with tempfile.TemporaryDirectory() as tmp:
        check_loop_resume(tmp)
    with tempfile.TemporaryDirectory() as tmp:
        check_frees(tmp)
    dev = accelerator()
    if dev is not None:
        with tempfile.TemporaryDirectory() as tmp:
            check_loop_resume(tmp, dev)
    return "ok (resume on %s; rng cross-device: %s)" % (", ".join(["cpu"] + ([dev] if dev else [])), check_rng_state_cross_device())
