"""X4c's Stage L loop, carried over for stage 2's arms: the rungs in order under one cap, each a
fresh model from seed 0, stopped by `ladder.Controller`, checkpointed, resumable, then the
continuation of the most promising timed-out rung. Stage 2 runs each arm as a one-rung ladder
under its own 90 min cap (main.py), so the continuation never has time left to run.

Changed from stage 1: checkpoints, the cap clock and the state file go through gthrun.resume,
and `make_loader` is gthrun.loader.replay_loader's, so a resume replays the batches the arm
would have drawn (stage 1's stream reseeded from `start` instead). Freeing and peaks are
gthrun.device's (through stagep.py).

The loop knows nothing about shards or the recognizer: main.py hands it a context with
- `make_trainer(setting)` -> train.Trainer,
- `make_loader(setting, start)` -> (DataLoader, endless batch iterator), `start` being the
  batches consumed so far (the replay restarts the stream there on a resume),
- `val_batches()` -> a fresh iterable of the validation clips,
- `g1(trainer, which)` -> {"recall_large", "merge_rate", "n", "metrics"} on the validation G1
  frames (`which="val"`) or the confirming evaluation frames (`which="confirm"`),
- `guard` (memguard.MemoryGuard; `check()` before every step; `checkpoint_fn` is the running
  rung's checkpoint while it runs, a hook for check_ladder's interrupted resume, None otherwise),
- `total_vram` (bytes; inf on the CPU), `log`.

Time: the cap counts this loop's wall clock across resumes (the state file keeps the used
seconds, written at every checkpoint); a crash loses at most the time since the last checkpoint
from the count, which the plan accepts ("the time between a crash and its resume is not
counted"). That lost time is recorded, not counted: every `log_every` steps and on any exception
out of the loop, the rung writes its progress (`progress_<rung>.json`: the rung's seconds and
step, and its last checkpoint's); a resume books the difference to the checkpoint it resumes from
in `rec["lost"]` ({from_step, to_step, s, why}). Training stops at the cap minus `stop_margin_s`
so the running rung gets its final evaluation.

Memory: a guard trip (`MemoryCapExceeded`, raised by `guard.check()` before a step, so the
trainer is consistent) writes the checkpoint at the trip's step, then re-raises. A CUDA OOM out
of a step falls back to recompute when the setting has it off; with recompute on it re-raises
without a checkpoint, because the failed step may have left the trainer half-updated (an OOM
inside the optimizer's step): the rung's last checkpoint stands, and the resume continues from it
bit-exactly (check_stage2).
"""

import os
import time

import torch
from gthrun import resume as RS
from gthrun.resume import Clock, save_json

import ladder
import memguard as MG
import stagep
import train as TR

STATE = "ladder_state.json"


def rung_settings(pick, rungs):
    """[(name, setting)]: cumulative rung overrides on Stage P's pick."""
    out = []
    cur = dict(pick)
    for name, over in rungs:
        cur = dict(cur, **over)
        out.append((name, dict(cur)))
    return out


def save_ckpt(path, trainer, ctrl, extra):
    return RS.save_ckpt(path, {"trainer": trainer.state_dict(), "ctrl": ctrl.to_dict(), **extra})


class Ladder:
    def __init__(self, ctx, rungs, pick, rules, cap_s, out_dir, stop_margin_s=360, ckpt_every_s=900, log_every=50, max_steps=None):
        self.ctx = ctx
        self.max_steps = max_steps  # the smoke's stand-in for the cap: a rung at this step ends as the cap ends it
        self.rungs = rung_settings(pick, rungs)
        self.rules = rules
        self.cap_s = cap_s
        self.stop_margin_s = stop_margin_s
        self.ckpt_every_s = ckpt_every_s
        self.log_every = log_every
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.state_path = os.path.join(out_dir, STATE)
        self.state = RS.load_json(self.state_path)
        if self.state is None:
            self.state = {"used_s": 0.0, "records": {}, "order": [n for n, _ in self.rungs], "continued": None, "done": False}
        self.clock = Clock(self.state["used_s"])

    def log(self, msg):
        self.ctx.log("ladder: " + msg)

    def persist(self):
        self.state["used_s"] = self.clock.used()
        save_json(self.state_path, self.state)

    def ckpt_path(self, name):
        return os.path.join(self.out, "ckpt_%s.pt" % name)

    def progress_path(self, name):
        return os.path.join(self.out, "progress_%s.json" % name)

    def book_lost(self, name, rec, ck_rung_s, ck_step):
        """On a resume from the checkpoint at (ck_rung_s, ck_step): the time the interrupted
        invocation ran past it (its last progress record), into rec["lost"], persisted at once."""
        pp = self.progress_path(name)
        pr = RS.load_json(pp)
        if pr is None:
            return
        if pr["ck_step"] == ck_step and abs(pr["ck_rung_s"] - ck_rung_s) < 1e-6 and pr["rung_s"] >= ck_rung_s:
            ev = {"from_step": ck_step, "to_step": pr["step"], "s": pr["rung_s"] - ck_rung_s, "why": pr["why"]}
            rec.setdefault("lost", []).append(ev)
            save_json(self.state_path, self.state)  # the record only: the clock's used_s stays the checkpoint's
            self.log("%s: %.0f s and %d steps since the checkpoint at step %d were lost (%s)" % (name, ev["s"], ev["to_step"] - ck_step, ck_step, ev["why"]))
        os.remove(pp)

    # --- one rung ------------------------------------------------------------------------------

    def run_rung(self, name, setting, share, continuing=False):
        ctx = self.ctx
        # This rung's own device peaks (rec["peak_vram"], the step-3 fallback test), not an
        # earlier rung's; after a resume or for a continuation, the peak since that start.
        stagep.reset_peaks(ctx.device)
        rec = self.state["records"].setdefault(name, {"rung": name, "setting": stagep.setting_fields(setting), "share_s": share, "used_s": 0.0, "outcome": None, "events": [], "trace": [], "g1": [], "fallback": None, "lost": []})
        if continuing:
            rec["continued_share_s"] = share
        ck = self.ckpt_path(name)
        trainer = None
        if os.path.exists(ck):
            # On the CPU: the RNG states must stay CPU ByteTensors (torch.set_rng_state rejects a
            # cuda one, which broke X4b's first resume at f34dc9e); the trainer's load_state_dict
            # moves the model and optimizer state to their device.
            d = RS.load_ckpt(ck)
            setting = dict(setting, **d.get("setting_over", {}))
            trainer = ctx.make_trainer(setting)
            trainer.load_state_dict(d["trainer"])
            ctrl = ladder.Controller.from_dict(d["ctrl"])
            rung_used = d["rung_used_s"]
            self.book_lost(name, rec, rung_used, trainer.step)
            if continuing:
                ctrl.outcome = None
            self.log("%s: resumed at step %d (%.0f s used in the rung)" % (name, trainer.step, rung_used))
        else:
            trainer = ctx.make_trainer(setting)
            ctrl = ladder.Controller(self.rules)
            rung_used = 0.0
            self.book_lost(name, rec, 0.0, 0)
            mb = stage_start(ctx, trainer, setting)
            if mb is not None:
                rec["motion_balance"] = mb
                self.log("%s: motion weight %.4g (|g_feat| %.4g, |g_motion| %.4g on slot attention)" % (name, mb["w_motion"], mb["grad_feat"], mb["grad_motion"]))
        trainer.lr_scale = ctrl.lr_scale
        loader, it = ctx.make_loader(setting, trainer.batches)
        t_rung = time.time() - rung_used
        last_ck = time.time()
        ck_at = [rung_used, trainer.step]  # the rung's seconds and step at its last checkpoint
        setting_over = {}
        limit = share if not continuing else rec.get("continued_share_s", share) + rung_used

        def rung_elapsed():
            return time.time() - t_rung

        def checkpoint():
            nonlocal last_ck
            used = rung_elapsed()
            save_ckpt(ck, trainer, ctrl, {"rung_used_s": used, "setting_over": setting_over})
            rec["used_s"] = used
            rec["step"] = trainer.step
            rec["events"] = ctrl.events
            self.persist()
            last_ck = time.time()
            ck_at[:] = [rec["used_s"], trainer.step]
            return ck

        def progress(why):
            save_json(self.progress_path(name), {"rung_s": rung_elapsed(), "step": trainer.step, "ck_rung_s": ck_at[0], "ck_step": ck_at[1], "why": why})

        ctx.guard.checkpoint_fn = checkpoint
        try:
            while True:
                cap_left = self.cap_s - self.stop_margin_s - self.clock.used()
                if cap_left <= 0 or (self.max_steps is not None and trainer.step >= self.max_steps):
                    kind = ladder.TIMEOUT_CAP
                elif rung_elapsed() >= limit:
                    kind = ladder.TIMEOUT_SHARE
                else:
                    kind = None
                if kind:
                    self.final_eval(name, trainer, ctrl, rec)
                    ctrl.timeout(trainer.step, kind)
                    break
                ctx.guard.check()
                batch = next(it)
                r = trainer.train_step(batch)
                if trainer.step == 3 and not setting["recompute"] and ctx.device == "cuda":
                    reserved = TR.device_peaks(ctx.device)[1]
                    if ctx.total_vram - reserved < stagep.FREE_MARGIN:
                        raise _Fallback("peak reserved %.2f GB leaves under 1.5 GB" % (reserved / stagep.GB))
                if trainer.step % self.log_every == 0:
                    self.log("%s step %d loss %.5f (feat %.5f motion %.5f pix %.5f) |g| %.3f lr %.2e" % (name, trainer.step, r["loss"], r["feat"], r["motion"], r["pix"], r["grad_norm"], r["lr"]))
                if trainer.step % self.rules.eval_every == 0:
                    if self.evaluate(name, trainer, ctrl, rec):
                        break
                    checkpoint()
                elif time.time() - last_ck >= self.ckpt_every_s:
                    checkpoint()
                if trainer.step % self.log_every == 0:  # after this step's checkpoint, if any
                    progress("interrupted (the last progress record at step %d)" % trainer.step)
        except MG.MemoryCapExceeded:
            checkpoint()  # the guard's clean stop: this step's state, then main exits GUARD_EXIT
            self.log("%s: memory guard stop; wrote %s at step %d" % (name, ck, trainer.step))
            raise
        except (_Fallback, torch.OutOfMemoryError) as e:
            if setting["recompute"]:
                progress("CUDA OOM at step %d with recompute on; no checkpoint written" % trainer.step)
                self.log("%s: CUDA OOM at step %d with recompute on: the run stops; the checkpoint at step %d stands" % (name, trainer.step, ck_at[1]))
                raise
            stagep.shutdown(loader)
            del trainer, loader, it
            if ctx.device == "cuda":
                torch.cuda.empty_cache()
            self.log("%s: falling back to recompute on (%s)" % (name, str(e).splitlines()[0]))
            rec["fallback"] = "recompute on: " + str(e).splitlines()[0]
            if os.path.exists(ck):
                os.remove(ck)
            self.state["records"].pop(name)
            return self.run_rung(name, dict(setting, recompute=True), share, continuing)
        except BaseException as e:
            progress("%s at step %d" % (type(e).__name__, trainer.step))
            raise
        finally:
            ctx.guard.checkpoint_fn = None
        stagep.shutdown(loader)
        rec["outcome"] = ctrl.outcome
        rec["separated"] = bool(ctrl.separated)
        rec["growth"] = ctrl.growth()
        rec["nonfinite_steps"] = trainer.nonfinite
        rec["lr_log"] = trainer.lr_log
        rec["w_motion"] = trainer.w_motion
        rec["peak_vram"] = TR.device_peaks(ctx.device)
        checkpoint()
        if os.path.exists(self.progress_path(name)):
            os.remove(self.progress_path(name))
        self.log("%s: %s at step %d after %.0f s (%s)" % (name, ctrl.outcome, trainer.step, rec["used_s"], "separated" if ctrl.separated else "collapsed"))
        return rec

    def evaluate(self, name, trainer, ctrl, rec):
        """One evaluation; True when the rung ends. The device is freed afterwards, so the
        evaluation's cached blocks (other shapes than training's) don't stay reserved."""
        try:
            return self._evaluate(name, trainer, ctrl, rec)
        finally:
            stagep.free_device(self.ctx.device)

    def _evaluate(self, name, trainer, ctrl, rec):
        ctx = self.ctx
        t = time.time()
        v = TR.val_eval(trainer, ctx.val_batches())
        res = ctrl.on_eval(trainer.step, v["val_loss"], v["slot_cos"], v["spread_slot"], v["top_share"])
        rec["trace"].append({"step": trainer.step, **v, "ema": ctrl.evals[-1]["ema"], "separated": res["separated"], "s": time.time() - t})
        self.log("%s eval step %d: val loss %.5f ema %.5f slot_cos %.3f spread_slot %.3f top_share %.3f distinct %.1f -> %s" % (name, trainer.step, v["val_loss"], ctrl.evals[-1]["ema"], v["slot_cos"], v["spread_slot"], v["top_share"], v["distinct"], "separated" if res["separated"] else "collapsed"))
        if res["outcome"]:
            return True
        if res["g1"]:
            g = ctx.g1(trainer, "val")
            rec["g1"].append({"step": trainer.step, "which": "val", "why": res["g1"], "recall_large": g["recall_large"], "merge_rate": g["merge_rate"], "n": g["n"], "metrics": g["metrics"]})
            self.log("%s G1 (%s) on the validation frames: obj_recall_large %.4f (n %d)" % (name, res["g1"], g["recall_large"], g["n"]))
            act = ctrl.on_g1(trainer.step, g["recall_large"])
            if act == "confirm":
                c = ctx.g1(trainer, "confirm")
                rec["g1"].append({"step": trainer.step, "which": "confirm", "recall_large": c["recall_large"], "merge_rate": c["merge_rate"], "n": c["n"], "metrics": c["metrics"]})
                self.log("%s confirming G1: obj_recall_large %.4f merge_rate %.4f (n %d)" % (name, c["recall_large"], c["merge_rate"], c["n"]))
                ctrl.on_confirm(trainer.step, c["recall_large"], c["merge_rate"])
                if ctrl.outcome == ladder.PASS:
                    rec["confirm_metrics"] = c["metrics"]
            trainer.lr_scale = ctrl.lr_scale
            rec["val_recall_large"] = g["recall_large"]
        return ctrl.outcome is not None

    def final_eval(self, name, trainer, ctrl, rec):
        try:
            return self._final_eval(name, trainer, ctrl, rec)
        finally:
            stagep.free_device(self.ctx.device)

    def _final_eval(self, name, trainer, ctrl, rec):
        v = TR.val_eval(trainer, self.ctx.val_batches())
        c = self.ctx.g1(trainer, "confirm")
        rec["final"] = {"step": trainer.step, **v, "confirm_recall_large": c["recall_large"], "confirm_merge_rate": c["merge_rate"], "n": c["n"]}
        rec["final_metrics"] = c["metrics"]
        if ctrl.separated:
            g = self.ctx.g1(trainer, "val")
            rec["val_recall_large"] = g["recall_large"]
        self.log("%s final: slot_cos %.3f spread_slot %.3f, confirm obj_recall_large %.4f" % (name, v["slot_cos"], v["spread_slot"], c["recall_large"]))

    # --- the ladder ----------------------------------------------------------------------------

    def run(self):
        st = self.state
        order = [n for n, _ in self.rungs]
        settings = dict(self.rungs)
        for i, name in enumerate(order):
            rec = st["records"].get(name)
            if rec and rec.get("outcome"):
                continue
            if self.cap_s - self.stop_margin_s - self.clock.used() <= 0:
                break
            share = rec["share_s"] if rec else ladder.share_s(self.cap_s, self.clock.used(), len(order) - i)
            self.log("%s: share %.0f s (cap used %.0f of %.0f s)" % (name, share, self.clock.used(), self.cap_s))
            stagep.free_device(self.ctx.device)  # each rung starts from what is live, as Stage P's rung rows do
            rec = self.run_rung(name, settings[name], share)
            self.persist()
            if rec["outcome"] == ladder.PASS:
                break
            if rec["outcome"] == ladder.TIMEOUT_CAP:
                break
        recs = [st["records"][n] for n in order if n in st["records"]]
        passed = any(r["outcome"] == ladder.PASS for r in recs)
        left = self.cap_s - self.stop_margin_s - self.clock.used()
        if not passed and left > 0 and len(recs) == len(order) and st.get("continued") in (None,):
            pick = ladder.pick_continuation(recs)
            if pick is not None:
                st["continued"] = pick
                self.persist()
        if st.get("continued") and not passed:
            name = st["continued"]
            rec = st["records"][name]
            if rec["outcome"] in (ladder.TIMEOUT_SHARE, None) or rec.get("continuing"):
                rec["continuing"] = True
                left = self.cap_s - self.stop_margin_s - self.clock.used()
                if left > 0:
                    self.log("continuing %s for the remaining %.0f s" % (name, left))
                    rec["outcome"] = None
                    stagep.free_device(self.ctx.device)
                    self.run_rung(name, settings[name], left + self.stop_margin_s, continuing=True)
                    rec["continuing"] = False
        st["done"] = True
        self.persist()
        return st


def stage_start(ctx, trainer, setting):
    """A fresh rung's once-per-rung work before its first step (today only D5 a's motion
    balance), shared with Stage P's rung rows so that each rung's start runs on the device
    before the ladder needs it. Sets the trainer's motion weight; returns the record or None."""
    if not setting.get("balance_motion"):
        return None
    x = TR.inputs(next(iter(ctx.val_batches())), trainer.cache, trainer.cfg, ctx.device)
    w, nf, nm = TR.balance_motion(trainer.model, x)
    trainer.w_motion = w
    return {"w_motion": w, "grad_feat": nf, "grad_motion": nm}


def rung_evals(ctx, trainer):
    """One of each evaluation a rung can run (validation, G1 on the validation frames), for
    Stage P's rung rows, followed by the device freeing the ladder does after an evaluation;
    returns their timings."""
    t0 = time.time()
    v = TR.val_eval(trainer, ctx.val_batches())
    t1 = time.time()
    g = ctx.g1(trainer, "val")
    stagep.free_device(ctx.device)  # as the ladder does after each evaluation
    return {"val_eval_s": t1 - t0, "g1_s": time.time() - t1, "slot_cos": v["slot_cos"], "g1_n": g["n"]}


class _Fallback(RuntimeError):
    pass
