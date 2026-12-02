"""Stage 2's own checks (plan.md, Correctness checks), on the CPU with the tiny fixture:

1. the a2 noise schedule: 1 at step 0, 0 from the anneal's end on, the cosine in between, and
   the trainer's noise scale following it (and 0 for the other inits);
2. an a2 arm interrupted between two checkpoints (an exception out of a training step) resumes
   at its last checkpoint and ends bit-identical to an uninterrupted run (a1's is the smoke's
   two-process resume; both are replayed on the run's device by main.device_checks); the resume
   books the steps and time past that checkpoint in the record's `lost`;
3. a memory-guard trip mid-arm writes the checkpoint at the trip's step and stops the arm;
   the resumed arm continues from that step;
4. a CUDA OOM out of a training step (recompute on: no fallback left), through the ladder as the
   run takes it, ends the arm without a new checkpoint: the last one (step 3) stands, nothing
   else writes one (main.exit_code writes none), the resume books the OOM's step as lost and ends
   bit-identical to an uninterrupted run; main's exit mapping gives the guard's exit code for an
   OOM and a guard trip, non-finite features theirs, and other errors aren't mapped;
5. a loader worker that delivers nothing raises LoaderTimeout within its timeout;
6. the R3 rescore check passes within 0.005 of stage 1's recall and stops the run outside it.
"""

import math
import os
import tempfile
import time

import torch

import ladder
import ladder_run
import memguard as MG
import model as MD
from featcache import NonFiniteFeatures
from gthrun import loader as L

from checks import fixture

RULES = dict(warmup=2, eval_every=3, w_s=1000, w_p=1000, half_life=6, g1_every=1000, g1_min=2.0)


class Interrupt(Exception):
    pass


class SlowBatch:
    """A make_batch that never delivers in time (picklable for spawned workers)."""

    def __call__(self, k, rng):
        time.sleep(60)
        return k


def check_schedule():
    n = 10000
    assert MD.noise_scale_at(0, n) == 1.0
    assert MD.noise_scale_at(n, n) == 0.0 and MD.noise_scale_at(n + 5, n) == 0.0
    for s in (1, 2500, 5000, 7500, 9999):
        assert abs(MD.noise_scale_at(s, n) - 0.5 * (1 + math.cos(math.pi * s / n))) < 1e-12
    assert abs(MD.noise_scale_at(n // 2, n) - 0.5) < 1e-12
    xs = [MD.noise_scale_at(s, n) for s in range(0, n + 1, 100)]
    assert all(a >= b for a, b in zip(xs, xs[1:]))


def check_trainer_noise(ctx):
    tr = ctx.make_trainer({"init": "learned_noise", "noise_anneal": 10})
    assert tr.noise_scale() == 1.0
    tr.step = 5
    assert abs(tr.noise_scale() - 0.5) < 1e-12
    tr.step = 10
    assert tr.noise_scale() == 0.0
    for init in ("learned", "sampled"):
        t2 = ctx.make_trainer({"init": init})
        assert t2.noise_scale() == 0.0, init


def ladder_for(ctx, out, setting, max_steps):
    return ladder_run.Ladder(ctx, [("A", setting)], ctx.model_cfg({}), ladder.Rules(**RULES), 1e9, out, stop_margin_s=0, ckpt_every_s=1e9, log_every=1000, max_steps=max_steps)


def final_state(out):
    return torch.load(os.path.join(out, "ckpt_A.pt"), weights_only=False, map_location="cpu")["trainer"]


def same_state(a, b):
    return a["step"] == b["step"] and all(torch.equal(x, y) for x, y in zip(a["model"].values(), b["model"].values()))


def with_step_hook(ctx, hook):
    """ctx.make_trainer wrapped so `hook(trainer)` runs before every training step."""
    make = ctx.make_trainer

    def make_trainer(setting):
        tr = make(setting)
        step = tr.train_step

        def train_step(batch, **kw):
            hook(tr)
            return step(batch, **kw)

        tr.train_step = train_step
        return tr

    ctx.make_trainer = make_trainer
    return make


def check_interrupted_resume(tmp, ctx, setting, tag):
    ref = os.path.join(tmp, "ref_" + tag)
    ladder_for(ctx, ref, setting, 6).run()
    out = os.path.join(tmp, "int_" + tag)

    def hook(tr):
        if tr.step == 4:
            raise Interrupt()

    make = with_step_hook(ctx, hook)
    try:
        ladder_for(ctx, out, setting, 6).run()
        raise AssertionError("the interruption didn't happen")
    except Interrupt:
        pass
    finally:
        ctx.make_trainer = make
    assert final_state(out)["step"] == 3, final_state(out)["step"]  # the last eval checkpoint
    st = ladder_for(ctx, out, setting, 6).run()
    assert st["done"] and st["records"]["A"]["step"] == 6
    assert same_state(final_state(out), final_state(ref)), tag
    lost = st["records"]["A"]["lost"]
    assert len(lost) == 1 and lost[0]["from_step"] == 3 and lost[0]["to_step"] == 4 and lost[0]["s"] >= 0 and "Interrupt" in lost[0]["why"], lost
    assert not os.path.exists(os.path.join(out, "progress_A.json"))
    return 6


def check_guard_trip(tmp, ctx):
    out = os.path.join(tmp, "trip")

    def hook(tr):
        if tr.step == 1:
            with ctx.guard._lock:
                ctx.guard.tripped = "memory guard: test trip at step 1"
                ctx.guard.tripped_at = time.time()

    make = with_step_hook(ctx, hook)
    try:
        ladder_for(ctx, out, {}, 4).run()
        raise AssertionError("the guard trip didn't stop the arm")
    except MG.MemoryCapExceeded:
        pass
    finally:
        ctx.make_trainer = make
        with ctx.guard._lock:
            ctx.guard.tripped = None
            ctx.guard.tripped_at = None
    # the trip is seen before the step after it: the checkpoint holds step 2
    step = final_state(out)["step"]
    assert step == 2, step
    st = ladder_for(ctx, out, {}, 4).run()
    assert st["done"] and st["records"]["A"]["step"] == 4
    return step


def check_oom_and_exit_codes(tmp, ctx):
    import main

    setting = {"recompute": True}
    ref = os.path.join(tmp, "oom_ref")
    ladder_for(ctx, ref, setting, 6).run()
    out = os.path.join(tmp, "oom")

    def hook(tr):
        if tr.step == 4:
            raise torch.OutOfMemoryError("CUDA out of memory (test)")

    make = with_step_hook(ctx, hook)
    c = {"vram_cap_bytes": 8e9}
    try:
        ladder_for(ctx, out, setting, 6).run()
        raise AssertionError("the OOM didn't end the arm")
    except torch.OutOfMemoryError as e:
        ck = os.path.join(out, "ckpt_A.pt")
        before = os.path.getmtime(ck)
        assert ctx.guard.checkpoint_fn is None
        code, msg = main.exit_code(e, ctx.guard, c)  # as main takes it: no checkpoint written
        assert code == MG.GUARD_EXIT and "VRAM cap" in msg, (code, msg)
        assert os.path.getmtime(ck) == before
    finally:
        ctx.make_trainer = make
    assert final_state(out)["step"] == 3, final_state(out)["step"]  # the last eval checkpoint stands
    st = ladder_for(ctx, out, setting, 6).run()
    assert st["done"] and st["records"]["A"]["step"] == 6
    assert same_state(final_state(out), final_state(ref))
    lost = st["records"]["A"]["lost"]
    assert len(lost) == 1 and lost[0]["from_step"] == 3 and lost[0]["to_step"] == 4 and "OOM" in lost[0]["why"], lost
    code, _ = main.exit_code(MG.MemoryCapExceeded("trip"), ctx.guard, c)
    assert code == MG.GUARD_EXIT
    code, _ = main.exit_code(NonFiniteFeatures("nan"), ctx.guard, c)
    assert code == MG.NONFINITE_EXIT
    assert main.exit_code(ValueError("x"), ctx.guard, c) == (None, None)
    return main


def check_loader_timeout():
    dl, it = L.replay_loader(SlowBatch(), seed=0, start=0, workers=1, pin=False, timeout_s=2.0)
    t = time.time()
    try:
        next(it)
        raise AssertionError("no LoaderTimeout")
    except L.LoaderTimeout:
        pass
    finally:
        L.shutdown(dl)
    return time.time() - t


def check_rescore(main):
    r = main.check_rescore(main.R3_STAGE1_RECALL + 0.004)
    assert r["ok"] and abs(r["abs_diff"] - 0.004) < 1e-12
    for bad in (main.R3_STAGE1_RECALL + 0.0051, main.R3_STAGE1_RECALL - 0.0051, float("nan")):
        try:
            main.check_rescore(bad)
            raise AssertionError("rescore %r passed" % bad)
        except SystemExit:
            pass


def run():
    check_schedule()
    with tempfile.TemporaryDirectory() as tmp:
        guard = MG.MemoryGuard(1e15, lambda m: None, "cpu").start()
        ctx = fixture.TinyCtx(tmp, guard)
        try:
            check_trainer_noise(ctx)
            # a2's init here; a1's is the smoke's own process-level resume (main.smoke_resume_check),
            # and both are replayed on the run's device by main.device_checks
            check_interrupted_resume(tmp, ctx, {"init": "learned_noise", "noise_anneal": 10}, "a2")
            trip_step = check_guard_trip(tmp, ctx)
            main = check_oom_and_exit_codes(tmp, ctx)
        finally:
            guard.stop()
            ctx.close()
    waited = check_loader_timeout()
    check_rescore(main)
    return "ok (resume bit-exact for learned_noise; guard trip checkpoint at step %d; loader timeout after %.1f s)" % (trip_step, waited)
