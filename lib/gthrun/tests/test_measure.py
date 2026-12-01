"""Measuring settings (X4b's check_stagep, its generic parts): every failure becomes a status,
the watchdog ends a stuck loader, a guard trip is recovered; the decision rules, with the X4b
review nit that the pick and the rungs use one VRAM rule; the row store; freeing the device
when an evaluation raises (the other X4b nit)."""

import json
import time

import pytest
import torch

from gthrun import device as D
from gthrun import loader as L
from gthrun import measure as M
from gthrun import memguard as MG
from gthrun.rowstore import RowStore
from helpers import MissingFileBatch, SlowBatch, Trainer, linear_batch

GiB = M.GiB


def loader_of(make_batch, workers=0, timeout_s=60):
    return lambda setting: L.replay_loader(make_batch, seed=0, start=0, workers=workers, pin=False, timeout_s=timeout_s)


def run(make_trainer, make_loader, **k):
    return M.measure("s", {}, {"workers": 0}, make_trainer, make_loader, "cpu", 2, 3, **k)


def test_ok_row_reports_mean_step_and_data_share():
    keep = {}
    r = run(lambda s: Trainer(), loader_of(linear_batch), keep=keep)
    assert r["status"] == "ok" and r["n_timed"] == 3 and r["nonfinite_steps"] == 0
    assert 0 <= r["data_share"] <= 1 and r["step_s"] > 0 and r["max_step_s"] >= r["step_s"]
    assert len(keep["losses"]) == 5 and keep["trainer"].steps == 5


def test_mean_not_median():
    steps = [(1.0, 0.0, 0, True)] * 4 + [(11.0, 10.0, 0, True)]
    s = M.summarise_steps(steps)
    assert s["step_s"] == pytest.approx(3.0) and s["data_share"] == pytest.approx(10 / 15) and s["max_step_s"] == 11.0


def test_failures_are_statuses():
    r = run(lambda s: Trainer(), loader_of(MissingFileBatch()))
    assert r["status"] == "error" and "FileNotFoundError" in r["error"]
    r = run(lambda s: Trainer(fail=torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")), loader_of(linear_batch))
    assert r["status"] == "oom"
    r = run(lambda s: Trainer(fail=RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate")), loader_of(linear_batch))
    assert r["status"] == "oom"
    r = run(lambda s: Trainer(fail=ValueError("bad shape")), loader_of(linear_batch))
    assert r["status"] == "error" and r["error"] == "ValueError: bad shape"
    assert not M.is_oom(MG.MemoryCapExceeded("out of memory"))


def test_stuck_loader_times_out():
    t0 = time.time()
    r = run(lambda s: Trainer(), loader_of(SlowBatch(120), workers=1, timeout_s=3))
    assert r["status"] == "timeout" and "no batch within 3 s" in r["error"], r
    assert time.time() - t0 < 25


def test_guard_trip_is_ram_and_recovers():
    """test_cap lowers the cap while the setting's workers start: the guard trips, kills them,
    the row is "ram", and once they are gone the guard recovers under the real cap."""
    logs = []
    guard = MG.MemoryGuard(64 * MG.GB, logs.append, "cpu", poll_s=0.05, grace_s=60).start()
    try:
        r = run(lambda s: Trainer(), loader_of(SlowBatch(0.5), workers=1, timeout_s=60), guard=guard, test_cap=1)
    finally:
        guard.stop()
    assert r["status"] == "ram" and "exceeded the RAM cap" in r["error"], r
    assert r["recovered"] and guard.tripped is None and r["peak_private_bytes"] > 0


def test_attempt():
    assert M.attempt("x", lambda: 5) == 5
    logs = []
    r = M.attempt("x", lambda: (_ for _ in ()).throw(L.LoaderTimeout("stuck")), log=logs.append)
    assert r == {"status": "timeout", "error": "stuck"} and logs


def test_ram_skip():
    assert not M.ram_skip(None, 10) and not M.ram_skip(10, 10) and M.ram_skip(11, 10)


def row(name, step_s, alloc, reserved=None, status="ok"):
    return {"name": name, "step_s": step_s, "peak_alloc": int(alloc * GiB), "peak_reserved": int((reserved or alloc) * GiB), "status": status}


def test_pick_and_rungs_share_the_vram_rule():
    """X4b review nit: the pick's rule (peak_reserved + 1.5 GiB <= card total, 10 GiB) admitted
    a row that every rung then refused (peak_alloc + 1 GiB <= the 8.5 GiB cap). With one rule
    the picked row passes the rung check by construction, and the fast row that only the old
    rule admitted is not picked."""
    cap, head = int(8.5 * GiB), 1 * GiB
    rows = [row("base", 2.0, 5.0), row("fast", 1.0, 7.8, 8.0), row("mid", 1.5, 7.0), row("oom", 0.5, 1.0, status="oom")]
    fast = rows[1]
    assert fast["peak_reserved"] + 1.5 * GiB <= 10 * GiB  # X4b's pick rule passed it ...
    assert not M.fits(fast, cap, head)[0]  # ... the rung rule doesn't
    pick, tried, why = M.choose(rows, lambda r: (True, None), rows[0], vram_cap=cap, headroom=head, max_replacements=2)
    assert pick["name"] == "mid" and "headroom" in why
    assert M.fits(pick, cap, head) == (True, None)  # the rung check with the same arguments
    # Whatever the rows, a picked row passes the rung check.
    for alloc in (4.0, 7.4, 7.6, 9.0):
        rs = [row("base", 2.0, 5.0), row("x", 1.0, alloc)]
        p = M.choose(rs, lambda r: (True, None), rs[0], vram_cap=cap, headroom=head, max_replacements=1)[0]
        assert M.fits(p, cap, head)[0]
    ok, why = M.fits(fast, cap, head)
    assert "peak allocated 7.80 GiB + 1.0 GiB > VRAM cap 8.50 GiB" in why
    assert M.fits(fast, None, head) == (True, None)  # off CUDA
    with pytest.raises(TypeError):
        M.fits(fast, cap)  # the headroom is the caller's choice


def test_choose_falls_back_to_the_baseline():
    rows = [row("base", 2.0, 1.0), row("a", 1.0, 1.0), row("b", 1.1, 1.0)]
    pick, tried, why = M.choose(rows, lambda r: (False, "drift"), rows[0], vram_cap=None, headroom=0, max_replacements=1)
    assert pick["name"] == "base" and [t["name"] for t in tried] == ["a", "b"] and "baseline" in why


def test_numeric_check():
    ok, d = M.numeric_check([1.0] * 8, [1.04] * 8, True, block=4, rel=0.05)
    assert ok and len(d["blocks"]) == 2
    assert not M.numeric_check([1.0] * 8, [1.1] * 8, True, block=4, rel=0.05)[0]
    assert not M.numeric_check([1.0] * 8, [1.0] * 8, False, block=4, rel=0.05)[0]


def test_want_more_workers():
    assert M.want_more_workers([{"status": "ok", "data_share": 0.3}, {"status": "ok", "data_share": 0.2}], 0.1)
    assert not M.want_more_workers([{"status": "ok", "data_share": 0.05}], 0.1)
    assert not M.want_more_workers([{"status": "oom"}], 0.1)


def test_row_store_resumes_only_successes(tmp_path):
    p = str(tmp_path / "rows.jsonl")
    s = RowStore(p, {"src": "abc"})
    s.put("compute", "a", {"k": 1}, {"status": "ok", "step_s": 1.0})
    s.put("compute", "b", {"k": 1}, {"status": "oom", "error": "x"})
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"key": "trunc')  # a line cut short by a crash
    s2 = RowStore(p, {"src": "abc"})
    assert s2.get("compute", "a", {"k": 1}) == {"status": "ok", "step_s": 1.0}
    assert s2.get("compute", "b", {"k": 1}) is None  # failed: measured again
    assert s2.get("compute", "a", {"k": 2}) is None  # other parameters
    assert RowStore(p, {"src": "def"}).get("compute", "a", {"k": 1}) is None  # other code
    assert all(json.loads(l)["kind"] == "compute" for l in open(p, encoding="utf-8").readlines()[:2])


def test_freeing_frees_on_exception(monkeypatch):
    calls = []
    monkeypatch.setattr(D, "free_device", lambda dev: calls.append(dev))
    with pytest.raises(RuntimeError):
        with D.freeing("cuda"):
            raise RuntimeError("CUDA out of memory")
    assert calls == ["cuda"]
    with D.freeing("cpu"):
        pass
    assert calls == ["cuda", "cpu"]


def test_failed_setting_frees_the_device(monkeypatch):
    calls = []
    monkeypatch.setattr(M, "free_device", lambda dev: calls.append(dev))
    r = run(lambda s: Trainer(fail=torch.OutOfMemoryError("CUDA out of memory")), loader_of(linear_batch))
    assert r["status"] == "oom" and calls == ["cpu"]


@pytest.mark.cuda
def test_freeing_returns_cached_blocks_on_cuda():
    torch.cuda.init()
    before = torch.cuda.memory_reserved()
    with pytest.raises(RuntimeError):
        with D.freeing("cuda"):
            x = torch.empty(64 * 2**20, device="cuda")
            del x
            raise RuntimeError("evaluation failed")
    assert torch.cuda.memory_reserved() <= before  # the 256 MiB block went back


class _Timers:
    """threading.Timer stand-in: records each timer's callback for the test to fire."""

    def __init__(self):
        self.made = []

    def __call__(self, interval, fn, args=()):
        test = self

        class T:
            daemon = False

            def start(self):
                test.made.append((fn, args))

            def cancel(self):
                pass

        return T()


def test_watched_iter_timer_after_the_batch_does_nothing(monkeypatch):
    """L3 of review 1: a timer that fires after next() returned (before its cancel took effect)
    neither kills the workers nor turns the next call into a LoaderTimeout."""
    timers = _Timers()
    killed = []
    monkeypatch.setattr(L.threading, "Timer", timers)
    monkeypatch.setattr(L, "kill_workers", lambda it: killed.append(it))
    w = L.WatchedIter(iter([1, 2]), 5)
    assert next(w) == 1
    fn, args = timers.made[-1]
    fn(*args)  # the race: the timer fires late
    assert not killed and not w.timed_out
    assert next(w) == 2


def test_watched_iter_timeout_kills_and_stays_timed_out(monkeypatch):
    timers = _Timers()
    monkeypatch.setattr(L.threading, "Timer", timers)

    class Stuck:
        def __next__(self):
            fn, args = timers.made[-1]
            fn(*args)  # the deadline passes while the batch is due
            raise RuntimeError("DataLoader worker (pid 1) exited unexpectedly")

    monkeypatch.setattr(L, "kill_workers", lambda it: None)
    w = L.WatchedIter(Stuck(), 5)
    with pytest.raises(L.LoaderTimeout, match="no batch within 5 s"):
        next(w)
    with pytest.raises(L.LoaderTimeout):
        next(w)  # the workers are gone
