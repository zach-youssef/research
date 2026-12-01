"""check_stagep: Stage P's decision rules on constructed tables (plan.md, "Stage P").

1. numeric_check: a candidate whose 50-step block means are within 2% of the reference's and
   whose final spread_slot is within a factor 2 passes; a 3% block, a spread ratio of 2.5, a
   non-finite step or too few steps fail.
2. fits: a row passes only when its peak reserved memory leaves 1.5 GB of the card free.
3. choose: the fastest fitting row that passes the check is picked; a failing fastest row is
   replaced by the next (at most 2 replacements, then the fp32 baseline); the baseline needs no
   check; a row that doesn't fit is never picked however fast.
4. want_w8: the 8-worker row runs only while every measured loader row waits on data for more
   than 10% of its step time.
5. measure's failure paths, each ending only that setting with a status: a worker that raises
   (a missing file) gives "error", a worker that delivers nothing within the loader timeout
   "timeout" (the watchdog kills it; the wait ends within seconds of the timeout), a CUDA
   out-of-memory error "oom" (also as a plain RuntimeError: cuBLAS ALLOC_FAILED), and a
   memory-guard trip while the main thread waits on real (spawned) workers "ram": the guard
   kills the workers, the row is recorded and the guard recovers once they're gone, well
   within the production grace time (on Windows too: run this check there, review H1). Each
   row records its peak private memory. Stage P's extras fail the same way (`attempt`).
6. The RAM pre-skip: only an estimate above the guard's hard ceiling skips a loader row; one
   between the cap and the ceiling runs (review M1).
7. run_stage_p on the tiny fixture: a setting that fails is recorded and the stage goes on; a
   loader setting whose estimate is above the hard ceiling is "skipped: RAM" without starting
   workers; a P1 failure stops the stage with its cause; every result is in rows.jsonl as it
   completes, a second run at the same inputs measures only the failed setting again (same
   block otherwise), and a run interrupted midway resumes from what it stored; another inputs
   fingerprint measures everything again.
"""

import json
import os
import tempfile
import time

import torch

import ladder_run
import memguard as MG
import stagep

from . import fixture

GB = stagep.GB


def check_numeric():
    ref = {"losses": [1.0] * 200, "finite": True, "spread_slot": 0.4}
    ok, d = stagep.numeric_check(ref, {"losses": [1.019] * 200, "finite": True, "spread_slot": 0.7})
    assert ok and len(d["blocks"]) == 4, d
    bad = [1.0] * 150 + [1.03] * 50
    assert not stagep.numeric_check(ref, {"losses": bad, "finite": True, "spread_slot": 0.4})[0]
    assert not stagep.numeric_check(ref, {"losses": [1.0] * 200, "finite": True, "spread_slot": 1.0})[0]
    assert not stagep.numeric_check(ref, {"losses": [1.0] * 200, "finite": False, "spread_slot": 0.4})[0]
    assert not stagep.numeric_check(ref, {"losses": [1.0] * 40, "finite": True, "spread_slot": 0.4})[0]


def row(name, step_s, reserved_gb, status="ok"):
    return {"name": name, "step_s": step_s, "peak_reserved": reserved_gb * GB, "status": status}


def check_fits_and_choose():
    total = 12 * GB
    assert stagep.fits(row("a", 1, 10.5), total) and not stagep.fits(row("b", 1, 10.6), total)
    assert not stagep.fits(row("c", 1, 1, status="oom"), total)
    base = row("fp32", 4.0, 8)
    rows = [base, row("bf16-norecompute", 1.0, 11), row("bf16", 2.0, 8), row("tf32", 3.0, 8), row("bf16-c64", 2.5, 9)]
    passing = {"bf16": True, "tf32": True, "bf16-c64": True}
    pick, tried, _ = stagep.choose(rows, total, lambda r: (passing.get(r["name"], False), {}), base)
    assert pick["name"] == "bf16" and [t["name"] for t in tried] == ["bf16"], (pick, tried)
    passing = {"tf32": True}
    pick, tried, _ = stagep.choose(rows, total, lambda r: (passing.get(r["name"], False), {}), base)
    assert pick["name"] == "tf32" and [t["name"] for t in tried] == ["bf16", "bf16-c64", "tf32"], (pick, tried)
    rows2 = [base] + [row("x%d" % i, 1.0 + i * 0.1, 8) for i in range(5)]
    pick, tried, why = stagep.choose(rows2, total, lambda r: (False, {}), base)
    assert pick is base and len(tried) == 1 + stagep.MAX_REPLACEMENTS, (tried, why)
    pick, tried, _ = stagep.choose([base, row("slow", 9.0, 8)], total, lambda r: (True, {}), base)
    assert pick is base and tried == []


def check_want_w8():
    assert stagep.want_w8([{"status": "ok", "data_share": 0.2}, {"status": "ok", "data_share": 0.11}])
    assert not stagep.want_w8([{"status": "ok", "data_share": 0.2}, {"status": "ok", "data_share": 0.05}])
    assert stagep.want_w8([{"status": "ok", "data_share": 0.3}, {"status": "skipped: RAM"}])
    assert not stagep.want_w8([{"status": "ram"}, {"status": "skipped: RAM"}])


# Datasets for real worker processes (module level, so spawn can pickle them).
class MissingFile(torch.utils.data.IterableDataset):
    def __iter__(self):
        open(os.path.join(tempfile.gettempdir(), "x4b-check-no-such-shard.zip"), "rb")
        yield None


class Slow(torch.utils.data.IterableDataset):
    def __init__(self, delay_s):
        self.delay_s = delay_s

    def __iter__(self):
        time.sleep(self.delay_s)
        while True:
            yield None


class NoTrainer:
    """A trainer that never gets a batch in these checks."""

    def train_step(self, batch):
        raise AssertionError("no batch should arrive")


def check_measure_failures():
    import data as D

    def loader(ds, timeout_s=D.LOADER_TIMEOUT_S):
        return lambda setting: D.make_loader(ds, 1, False, timeout_s=timeout_s)

    def go(make_loader, make_trainer=lambda s: NoTrainer(), guard=None, test_cap=None):
        return stagep.measure("x", fixture.TinyCtx.model_cfg(None, {"workers": 1}), make_trainer, make_loader, "cpu", 1, 1, guard=guard, test_cap=test_cap)

    r = go(loader(MissingFile()))
    assert r["status"] == "error" and "FileNotFoundError" in r["error"], r
    t0 = time.time()
    r = go(loader(Slow(60), timeout_s=2))
    # Ends within torch's 5 s worker-status interval after the 2 s watchdog (plus start-up).
    assert r["status"] == "timeout" and "no batch within 2 s" in r["error"], r
    assert time.time() - t0 < 25, "the loader timeout didn't end the wait (%.0f s)" % (time.time() - t0)

    def oom(setting):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    r = go(loader(MissingFile()), make_trainer=oom)
    assert r["status"] == "oom", r

    def alloc_failed(setting):
        raise RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`")

    r = go(loader(MissingFile()), make_trainer=alloc_failed)
    assert r["status"] == "oom", r
    assert stagep.failure(D.LoaderTimeout("DataLoader timed out: x"))[0] == "timeout"
    assert stagep.failure(RuntimeError("DataLoader timed out after 300 seconds"))[0] == "error"  # torch's own timeout is never used
    msgs = []
    # The production grace time: if the main thread's wait didn't end when the guard kills the
    # workers (review H1, Windows), this process would hard-exit here.
    guard = MG.MemoryGuard(64 * MG.GB, msgs.append, "cpu", poll_s=0.05, grace_s=MG.GRACE_S).start()
    try:
        t0 = time.time()
        r = go(loader(Slow(120)), guard=guard, test_cap=1)
        took = time.time() - t0
        assert r["status"] == "ram" and r["recovered"] and "exceeded the RAM cap" in r["error"], r
        assert took < MG.GRACE_S - 5, "the trip took %.0f s to end the wait on the workers" % took
        assert guard.tripped is None and guard.cap == 64 * MG.GB and guard.on_trip is None
        assert any("under the cap again" in m for m in msgs), msgs
        assert r["peak_private_bytes"] > 0 and r["peak_rss_bytes"] > 0, r
        # The extras: a failure is a status, a guard trip recovers.
        assert stagep.attempt("x", lambda: alloc_failed(None), guard) == {"status": "oom", "error": "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"}

        def trips():
            with guard.test_cap(1):
                guard.sample()
                guard.check()

        out = stagep.attempt("y", trips, guard)
        assert out["status"] == "ram" and guard.tripped is None, (out, guard.tripped)
    finally:
        guard.stop()
    print("check_stagep: loader timeout and guard-trip rows ended in %.0f s (trip)" % took)


def check_ram_skip():
    g = MG.MemoryGuard(10 * MG.GB, lambda m: None, "cpu")
    assert g.hard == int(1.25 * 10 * MG.GB + 1.5 * MG.GB)
    assert not stagep.ram_skip(11 * MG.GB, g.hard)  # over the cap, under the ceiling: the guard decides
    assert stagep.ram_skip(g.hard + 1, g.hard)
    assert not stagep.ram_skip(None, g.hard)


COUNTS = {"warm": 1, "timed": 2, "numeric": 4, "block": 2, "chunks": (4,), "probe": 1, "rung_timed": 1}


def stage(ctx, out, inputs, make_trainer=None, ram_fn=None, guard=None, log=lambda m: None, rung_start=None, vram_cap=None):
    base = ctx.model_cfg({})
    start = rung_start or (lambda tr, s: ladder_run.stage_start(ctx, tr, s))
    return stagep.run_stage_p(base, make_trainer or ctx.make_trainer, ctx.make_loader, ctx.val_batches, "cpu", out, log, COUNTS, rung_cfgs={"R0": {}, "R1": {"K": 3, "balance_motion": True}}, guard=guard, ram_fn=ram_fn or (lambda s: 99 * MG.GB if s["workers"] else 0), inputs=inputs, rung_start=start, rung_after=lambda tr: ladder_run.rung_evals(ctx, tr), vram_cap=vram_cap)


def check_rung_fit():
    """R4-M1: a rung row passes only if it ran and its peak allocated VRAM is RUNG_HEADROOM
    (1 GiB) under the run's cap; reserved memory is information only; off CUDA (no cap) only
    the status counts."""
    G = stagep.GB
    cap = int(8.5 * G)  # the 3080 run's cap
    assert stagep.RUNG_HEADROOM == 1.0 * G
    # d5da9b6's Stage P R0 row: 5.54 GiB allocated, 8.39 reserved (the evaluations' cache): fits.
    assert stagep.rung_fit({"status": "ok", "peak_alloc": int(5.54 * G), "peak_reserved": int(8.39 * G)}, cap) == (True, None)
    # A 1e82b99-style real need (86aff81's probe: R1's balance allocated 8.22 GiB): fails.
    f, d = stagep.rung_fit({"status": "ok", "peak_alloc": int(8.22 * G), "peak_reserved": int(8.74 * G)}, cap)
    assert not f and d == "headroom: peak allocated 8.22 GiB + 1.0 GiB > VRAM cap 8.50 GiB (reserved 8.74 GiB)", d
    # The boundary: exactly 1 GiB under the cap fits, a little more doesn't.
    assert stagep.rung_fit({"status": "ok", "peak_alloc": cap - int(G), "peak_reserved": cap}, cap)[0]
    assert not stagep.rung_fit({"status": "ok", "peak_alloc": cap - int(G) + 1, "peak_reserved": 0}, cap)[0]
    assert stagep.rung_fit({"status": "ok", "peak_alloc": int(9 * G), "peak_reserved": int(9 * G)}, None) == (True, None)
    f, d = stagep.rung_fit({"status": "oom", "error": "CUDA out of memory"}, None)
    assert not f and d == "oom (CUDA out of memory)", d


def strip(block):
    """The block as stage_p.json holds it (tuples become lists), without the measured memory of
    failed rows (measured again on a rerun)."""
    b = json.loads(json.dumps(block, default=float))
    for r in b["rows"]:
        if r.get("status") not in ("ok",) and not str(r.get("status")).startswith("skipped"):
            r.pop("peak_private_bytes", None)
            r.pop("peak_rss_bytes", None)
    return b


def check_run_stage_p(tmp):
    guard = MG.MemoryGuard(64 * MG.GB, lambda m: None, "cpu", poll_s=0.05).start()
    ctx = fixture.TinyCtx(tmp, guard)
    try:
        calls = []

        def counted(fail_chunk=None, stop_at=None):
            def make(setting):
                calls.append(setting["dec_chunk"])
                if stop_at is not None and len(calls) == stop_at:
                    raise KeyboardInterrupt  # the run killed midway
                if setting["dec_chunk"] == fail_chunk:
                    raise ValueError("a setting that fails")
                return ctx.make_trainer(setting)

            return make

        out = os.path.join(tmp, "sp")
        b1 = stage(ctx, out, "A", counted(fail_chunk=4), guard=guard)
        st = {r["name"]: r["status"] for r in b1["rows"]}
        assert st["P1"] == "ok" and st["P4"] == "ok" and st["P7-P1-c4"] == "error", st
        assert st["P2"].startswith("skipped") and st["P8"].startswith("skipped"), st
        lw = [r for r in b1["rows"] if r["name"].startswith("L-")]
        assert lw and all(r["status"].startswith("skipped: RAM") for r in lw), lw
        assert b1["pick"]["workers"] == 0 and [r["status"] for r in b1["rung_rows"]] == ["ok", "ok"], b1["rung_rows"]
        # Each rung row ran the rung's real start (R1: the motion balance) and its evaluations.
        r0, r1 = b1["rung_rows"]
        assert r0["start"] is None and r1["start"]["w_motion"] > 0, (r0.get("start"), r1.get("start"))
        assert "start_peak_reserved" in r1 and r1["after"]["g1_n"] == 10 and r1["after"]["val_eval_s"] >= 0, r1
        assert (ctx.g1_calls[-1][1] == "val"), ctx.g1_calls
        n_full = len(calls)
        lines = open(os.path.join(out, "rows.jsonl"), encoding="utf-8").read().splitlines()
        assert len(lines) >= 8, lines
        # A rerun at the same inputs measures only the failed setting again and returns the
        # same block (review L4: a failed row isn't reused).
        del calls[:]
        msgs = []
        b2 = stage(ctx, out, "A", counted(fail_chunk=4), guard=guard, log=msgs.append)
        assert calls == [4], calls
        assert any("P7-P1-c4 stored as error; measuring it again" in m for m in msgs), msgs
        assert strip(b2) == strip(b1)
        # Interrupted on the 5th setting, then resumed: the rerun measures only the rest.
        out2 = os.path.join(tmp, "sp2")
        del calls[:]
        try:
            stage(ctx, out2, "A", counted(fail_chunk=4, stop_at=5), guard=guard)
            raise AssertionError("not interrupted")
        except KeyboardInterrupt:
            pass
        del calls[:]
        b3 = stage(ctx, out2, "A", counted(fail_chunk=4), guard=guard)
        assert 0 < len(calls) < n_full, (len(calls), n_full)
        # The compute rows are the same settings (the pick, and so the loader rows' names, may
        # differ: the resumed run timed some settings again).
        names = lambda b: [r["name"] for r in b["rows"] if r["name"][:2] in ("P1", "P2", "P3", "P4", "P5", "P6", "P7")]
        assert names(b3) == names(b1), (names(b3), names(b1))
        # Other inputs: everything measured again (the number of settings may differ: the
        # pick, and with it the numeric checks, depends on the new timings).
        del calls[:]
        msgs = []
        stage(ctx, out, "B", counted(fail_chunk=4), guard=guard, log=msgs.append)
        assert len(calls) >= 6 and not [m for m in msgs if "reused" in m], (len(calls), [m for m in msgs if "reused" in m])
        # A rung whose start runs out of VRAM fails the stage, naming it, after stage_p.json is
        # written; the reused rows don't change.
        def start_oom(tr, setting):
            if setting.get("balance_motion"):
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 560.00 MiB")
            return ladder_run.stage_start(ctx, tr, setting)

        out4 = os.path.join(tmp, "sp4")
        try:
            stage(ctx, out4, "A", guard=guard, rung_start=start_oom)
            raise AssertionError("a rung's failed start didn't stop the stage")
        except RuntimeError as e:
            assert "rung rows failed" in str(e) and "rung-R1 oom" in str(e) and "rung-R0" not in str(e), e
        sp = json.load(open(os.path.join(out4, "stage_p.json"), encoding="utf-8"))
        assert [r["status"] for r in sp["rung_rows"]] == ["ok", "oom"], sp["rung_rows"]
        # A rung row that ran but leaves less than RUNG_HEADROOM under the VRAM cap fails the
        # stage the same way (CPU peaks are 0, so a cap under 1 GiB trips it); with room it passes.
        try:
            stage(ctx, out4, "A", guard=guard, vram_cap=int(0.5 * stagep.GB))
            raise AssertionError("a rung row without VRAM headroom didn't stop the stage")
        except RuntimeError as e:
            assert "rung-R0 headroom: peak allocated 0.00 GiB + 1.0 GiB > VRAM cap 0.50 GiB" in str(e) and "rung-R1 headroom" in str(e), e
        sp = json.load(open(os.path.join(out4, "stage_p.json"), encoding="utf-8"))
        assert [r["fits_headroom"] for r in sp["rung_rows"]] == [False, False] and sp["rung_rule"] == {"measure": "peak_alloc", "vram_cap_bytes": int(0.5 * stagep.GB), "headroom_bytes": int(stagep.GB)}, sp
        b5 = stage(ctx, out4, "A", guard=guard, vram_cap=int(2 * stagep.GB))
        assert [r["fits_headroom"] for r in b5["rung_rows"]] == [True, True], b5["rung_rows"]
        # P1 failing stops the stage with its cause.
        try:
            stage(ctx, os.path.join(tmp, "sp3"), "A", counted(fail_chunk=ctx.model_cfg({})["dec_chunk"]), guard=guard)
            raise AssertionError("P1's failure didn't stop the stage")
        except RuntimeError as e:
            assert "P1 failed (error: ValueError: a setting that fails)" in str(e), e
    finally:
        guard.stop()
        ctx.close()


def run():
    check_numeric()
    check_fits_and_choose()
    check_want_w8()
    check_measure_failures()
    check_ram_skip()
    check_rung_fit()
    with tempfile.TemporaryDirectory() as tmp:
        check_run_stage_p(tmp)
    return "ok"
