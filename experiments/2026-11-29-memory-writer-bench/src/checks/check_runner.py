"""The runner (``bench.main``, ``bench.aggregate``) end to end with llama-server, the PC and the
R0 extraction swapped out, so that every stage, setting and failure path the real runs can take
runs here first (the research skill's "Experiment code"):

- the pilot's fallback chain (np4 slow -> np3 slow -> 9B; np4 failing to start -> 9B), the gates
  (schema-valid under 0.9 and the projected wall clock over its limit exit 4), the load check
  failing (exits 6), rollouts that wouldn't fit under the disk cap (exits 5) and an orientation
  fit Lv can't use (exits 7; the 35B full run too, the 9B's goes on), both before any server
  starts, the A/B, Lv, the projection, and a rerun making no new calls besides its load check;
- the full run's profile rule (the pilot's choice only, none after a stopped pilot) and the 9B
  path (Lv skipped, C4 reported as not run);
- the full run: both pools (Lh serial, then Lx from the stored chains), Lv on its own profile,
  the aggregation into results.json and results.md (every metric the plan's tolerances name, the
  verdicts, ``schema_valid_l`` on tier S alone, the guard on R-tier data), a server lost mid-run
  (``ServerLost``) and the rerun resuming from the stored calls, a resume refusing another
  profile, and ``aggregate`` giving the same metrics from the stores alone;
- the guards: the RSS guard tripping, the disk cap and ``rollout_room`` refusing (counting only
  the rollouts of the games still to do), the D6-DISK line built from its decision, the
  invocation log refusing a resume over other inputs and summing the wall clock; serve.ps1's
  parameters against ``Profile.serve_args`` and its ``$Message`` against
  ``server.BUDGET_MESSAGE``; ``r0data.module_cmd`` importing src/ under ``-I`` from another cwd.

The stand-ins: the transport answers each writer call with arm C's table after that attempt
(C scores 1.0 on the load check's canned game) and its decode speed per profile as the
scenario sets it; the fake R0 tier is two synth games written in ``extract.r0``'s layout,
marked as an R0 output (under a temporary directory, never the repo); the PC records the
profiles it was asked for. Bootstraps use 200 resamples here, and tier S 6 games."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Dict, List, Optional

import _util  # noqa: F401
import prompt
import synth
from bench import aggregate, calls, macguard, main as M, provenance, r0data, server, units
from bench import loadcheck, vision
from clients import local
from extract import guard
from recorded import envelope
from score import baselines, stats, tables

S_SEEDS = tuple(range(6))
INPUTS = {"src": "1" * 40, "run.sh": "2" * 40, "requirements.txt": "3" * 40}
GAME_SEEDS = {"gunbird": 101, "s1945": 102}
# The fitted directions frame_turns reads (the real ones: up = native +x, one quarter turn).
ROLES = {"provenance": guard.MARKER, "up": [1.0, 0.0], "right": [0.0, 1.0]}
KEY_RE = re.compile(r"^(L|Lload|Lp|Lh|Lx)/(S|R0)/([^/]+)/h(\d+)/([wn])/r(\d+)/k(\d+)$")


class Stub:
    """The transport: answers by call key; ``rates`` (profile -> tok/s) set the decode time."""

    def __init__(self, units_by_key: Dict[str, units.Unit]) -> None:
        self.units = units_by_key
        self.rates = {"np4": 30.0, "np3": 30.0, "9b": 40.0, "np4-nomsg": 30.0,
                      "np3-nomsg": 30.0, "9b-nomsg": 40.0, "lv": 20.0}
        self.profile = None
        self.invalid_writer = False
        self.bad_load = False
        self.lose: Optional[str] = None          # a key prefix that gets no answer
        self.vision_truth: Dict[str, List] = {}
        self.mirrored = False                    # s1945's roles.json fit mirrored
        self.rollouts_gb: Optional[float] = None  # per game, when the fake ensure must check
        self.calls = 0
        self.load_calls = 0                      # the load check's, which each start makes
        self.lock = threading.Lock()

    def output(self, key: str) -> Any:
        if key.startswith("X18/"):
            return {"edits": []}
        if key.startswith("Lv/"):
            return {"objects": [{"x": x, "y": y} for x, y in self.vision_truth[key]]}
        m = KEY_RE.match(key)
        if not m:
            raise AssertionError("unexpected key %s" % key)
        arm, tier, game, hist, k = m.group(1), m.group(2), m.group(3), int(m.group(4)), \
            int(m.group(7))
        if self.invalid_writer and arm == "L":
            return None
        u = self.units["%s/%s/h%d" % (tier, game, hist)]
        if arm == "Lload" and self.bad_load:
            return {"edits": [], "insights": []}
        t = baselines.counting_table(u.summaries[:k], u.cluster_ids)
        edits = [{"op": "set", "cluster": cid, "field": f, "value": v, "confidence": 0.9}
                 for cid, c in sorted(t["clusters"].items()) for f, v in sorted(c.items())
                 if f in ("contact", "shootable")]
        return {"edits": edits, "insights": ["stub insight for %s" % u.game]}

    def __call__(self, method, path, body, timeout_s, key, try_):
        with self.lock:
            self.calls += 1
            self.load_calls += key.startswith("Lload/")
        if self.lose and key.startswith(self.lose):
            raise local.TransportError("connection refused (stub)")
        out = self.output(key)
        content = "not json" if out is None else json.dumps(out)
        n = 400
        env = envelope(content, reasoning="stub", prompt_tokens=2000, cached_tokens=1000,
                       completion_tokens=n, prompt_ms=50.0,
                       predicted_ms=1000.0 * n / self.rates[self.profile.name])
        return 200, json.dumps(env).encode("utf-8")


class FakeSrv:
    def __init__(self, stub: Stub) -> None:
        self.stub, self.profile = stub, None
        self.healthy = True

    def wait_healthy(self, timeout_s: float = 0.0) -> bool:
        return self.healthy

    def stop(self) -> None:
        self.profile = None

    def close(self) -> None:
        pass


class FakePC:
    """Stands in for ``main.PC``: records the profiles; ``fail`` names profiles that don't
    start."""
    stub: Stub = None
    fail: set = set()
    started: List[str] = []

    def __init__(self, a) -> None:
        self.srv = FakeSrv(FakePC.stub)
        self.envs: Dict[str, Any] = {}

    def up(self, p: server.Profile) -> Dict[str, Any]:
        FakePC.started.append(p.name)
        if p.name in FakePC.fail:
            raise RuntimeError("server %s didn't become healthy (stub)" % p.name)
        self.srv.profile = p
        FakePC.stub.profile = p
        env = {"profile": {"name": p.name}, "gpu": {"name": "stub GPU", "driver": "0",
                                                  "memory_total_mib": 16384,
                                                  "memory_used_mib": 1000}}
        self.envs[p.name] = env
        return env

    def down(self) -> None:
        self.srv.profile = None

    def close(self) -> None:
        self.down()


def fake_tier(root: str) -> None:
    """Two synth games in extract.r0's layout (game, history with 6 histories of 8, oracle,
    roles, stats), marked as R0 outputs."""
    for g, seed in GAME_SEEDS.items():
        d = os.path.join(root, g)
        os.makedirs(d, exist_ok=True)
        game = dict(synth.generate_game(seed, synth.FULL), provenance=guard.MARKER, game_id=g)
        atts = []
        for h in units.R0_HISTORIES:
            hist = synth.simulate_history(synth.generate_game(seed, synth.FULL), synth.FULL)
            for i, a in enumerate(hist["attempts"]):
                atts.append(dict(a, history=h, history_attempt=i))
        priv = [a["privileged"] for a in atts]
        hist_out = {"provenance": guard.MARKER, "cluster_ids": hist["cluster_ids"],
                    "attempts": atts}
        oracle = {"provenance": guard.MARKER,
                  "table": tables.oracle_table(priv, hist["cluster_ids"])}
        for name, obj in (("game.json", game), ("history.json", hist_out),
                          ("oracle.json", oracle), ("roles.json", ROLES),
                          ("stats.json", {"provenance": guard.MARKER, "counts": {"clusters": 40}})):
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                json.dump(obj, f)


def fake_frames(stub: Stub):
    def frames(run, per_game):
        items = []
        for g in vision.GAMES:
            for i in range(per_game):
                it = M.synthetic_frame()
                it.update(game=g, key="Lv/%s/0/%d" % (g, i))
                it["truth"] = it["truth"][: 1 + i % 3]
                stub.vision_truth[it["key"]] = it["truth"]
                items.append(it)
        return items
    return frames


@contextlib.contextmanager
def patched(tmp: str, stub: Stub):
    """The module attributes the runner reads, swapped for the check's, and restored."""
    runs = os.path.join(tmp, "runs")
    exp = os.path.join(tmp, "exp")
    os.makedirs(exp, exist_ok=True)
    shutil.copy(os.path.join(provenance.EXPERIMENT, "plan.md"), exp)

    def ensure(runs_, inputs, harness, rom_dir, uv_bin, games=units.R0_GAMES, log=print,
               cap_gb=None):
        assert cap_gb == macguard.DISK_CAP_GB, cap_gb
        if stub.rollouts_gb is not None:        # the tier isn't there: rollouts would run
            saved_peak = r0data.ROLLOUT_PEAK_GB
            r0data.ROLLOUT_PEAK_GB = stub.rollouts_gb
            try:
                r0data.rollout_room(runs_, games, cap_gb)
            finally:
                r0data.ROLLOUT_PEAK_GB = saved_peak
        root = r0data.tier_root(runs_)
        if stub.mirrored:                       # a fit vision.quarter_turns refuses
            with open(os.path.join(root, "s1945", "roles.json"), "w", encoding="utf-8") as f:
                json.dump(dict(ROLES, right=[0.0, -1.0]), f)
        if not os.path.exists(os.path.join(root, "s1945", "oracle.json")):
            fake_tier(root)
        return {g: {"counts": {"clusters": 40}} for g in games}

    saved = []

    def put(obj, name, val):
        saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, val)

    put(M, "RUNS", runs)
    put(M, "PC", FakePC)
    put(M, "TRANSPORT", stub)
    put(M, "vision_frames", fake_frames(stub))
    put(r0data, "ensure", ensure)
    put(r0data, "seeds_used", lambda runs_: [1000, 1001])
    put(provenance, "require_clean", lambda: None)
    put(provenance, "inputs", lambda sha="HEAD": dict(INPUTS))
    put(provenance, "head", lambda cwd=None: "4" * 40)
    put(provenance, "commits", lambda h: [{"repo": "research", "sha": "4" * 40, "dirty": False},
                                          {"repo": "game-transformer-harness", "sha": "5" * 40,
                                           "dirty": False}])
    put(provenance, "packages", lambda: ["numpy==2.0.2"])
    put(provenance, "EXPERIMENT", exp)
    put(units, "S_SEEDS", S_SEEDS)
    put(stats, "BOOTSTRAP_RESAMPLES", 200)
    try:
        yield runs, exp
    finally:
        for obj, name, val in reversed(saved):
            setattr(obj, name, val)


def argv(cmd: str, *extra: str) -> List[str]:
    a = [cmd, "--host", "stub"]
    if cmd != "stop-server":
        a += ["--harness", "/nonexistent"]
    if cmd in ("pilot", "full"):
        a += ["--rom-dir", "/nonexistent", "--uv-bin", "/nonexistent"]
    return a + list(extra)


def quiet(fn, *a):
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*a)


def registry(tier_root: Optional[str]) -> Dict[str, units.Unit]:
    out = {u.key: u for u in (units.s_unit(s) for s in sorted(set(S_SEEDS) | set(M.PILOT_S)))}
    if tier_root:
        out.update({u.key: u for u in units.r0_units(tier_root)})
    lu = loadcheck.canned_unit()
    out[lu.key] = lu
    return out


def pilot_json(runs: str) -> Dict[str, Any]:
    with open(os.path.join(runs, "pilot", "pilot.json"), encoding="utf-8") as f:
        return json.load(f)


def scenario(name: str, setup, cmds, check) -> str:
    tmp = tempfile.mkdtemp(prefix="wb-runner-")
    try:
        root = os.path.join(tmp, "runs", "tiers", "r0")
        fake_tier(root)
        stub = Stub(registry(root))
        FakePC.stub, FakePC.fail, FakePC.started = stub, set(), []
        setup(stub)
        with patched(tmp, stub) as (runs, exp):
            codes = []
            for c in cmds:
                if callable(c):
                    c(stub)
                    continue
                try:
                    codes.append(quiet(M.main, argv(*c)))
                except (SystemExit, calls.ServerLost) as e:
                    codes.append(e)
            return check(runs, exp, stub, codes)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _pilot_fallback(runs, exp, stub, codes):
    assert codes == [0], codes
    p = pilot_json(runs)
    tried = [x["profile"] for x in p["profiles"]]
    assert tried == ["np4", "np3", "9b"], tried
    assert p["chosen"] == "9b" and p["gates"]["decode"]["fallback_applied"], p["gates"]
    assert "skipped" in p["lv"], p["lv"]
    assert p["profiles"][0]["decode"]["tok_s"] == 12.0, p["profiles"][0]["decode"]
    assert p["ab"]["nomsg"]["n_units"] == len(M.PILOT_S)
    return "fallback np4 12 -> np3 13 -> 9b"


def _pilot_ok(runs, exp, stub, codes):
    assert codes == [0, 0], codes
    p = pilot_json(runs)
    assert p["chosen"] == "np4" and p["proceed"], p
    assert p["turns"] == {"gunbird": 1, "s1945": 1}, p["turns"]
    assert p["gates"]["schema_valid"]["value"] == 1.0, p["gates"]
    assert p["lv"]["recall"] == 1.0 and p["lv"]["frames"] == 2 * vision.PILOT_PER_GAME, p["lv"]
    assert p["ab"]["msg"]["f1_at8_mean"] == p["ab"]["nomsg"]["f1_at8_mean"]
    assert FakePC.started.count("np4") == 2 and "np3" not in FakePC.started, FakePC.started
    n_r0 = len(units.R0_HISTORIES) * prompt.N_ATTEMPTS
    assert p["profiles"][0]["stats"]["L"]["stored_calls"] == \
        (len(M.PILOT_S) * prompt.N_ATTEMPTS + n_r0)
    return ("np4 chosen, A/B, Lv, rerun with %d new calls besides its load checks"
            % stub.resumed_calls)


def _pilot_ok_check(runs, exp, stub, codes):
    msg = _pilot_ok(runs, exp, stub, codes)
    assert stub.resumed_calls == 0, "the rerun made %d calls" % stub.resumed_calls
    return msg


def _gate(runs, exp, stub, codes):
    assert codes == [M.EXIT_GATE], codes
    p = pilot_json(runs)
    assert not p["gates"]["schema_valid"]["ok"] and not p["proceed"], p["gates"]
    return "schema-valid gate stops (exit 4)"


def _load(runs, exp, stub, codes):
    assert codes == [M.EXIT_LOAD], codes
    assert pilot_json(runs)["stop"].startswith("load check failed"), pilot_json(runs)
    return "load check fail (exit 6)"


def _start_fail(runs, exp, stub, codes):
    assert codes == [0], codes
    p = pilot_json(runs)
    assert [x["profile"] for x in p["profiles"]] == ["np4", "9b"], p["profiles"]
    assert "start_error" in p["profiles"][0] and p["chosen"] == "9b"
    return "np4 start failure -> 9b"


def _full(runs, exp, stub, codes):
    assert isinstance(codes[0], calls.ServerLost), codes
    assert isinstance(codes[1], SystemExit) and "np4" in str(codes[1]), codes
    assert codes[2:] == [0, 0], codes
    with open(os.path.join(exp, "results.json"), encoding="utf-8") as f:
        rj = json.load(f)
    with open(os.path.join(exp, "results.md"), encoding="utf-8") as f:
        md = f.read()
    tol = [t.split(":")[0] for t in aggregate.tolerances(os.path.join(exp, "plan.md"))]
    assert tol, "no tolerance lines parsed from plan.md"
    missing = [t for t in tol if t not in rj["metrics"]]
    assert not missing, "tolerance metrics missing from results.json: %s" % missing
    assert set(rj["verdicts"]) == set(aggregate.TESTS)
    assert rj["verdicts"]["tan2025cradle#C4"]["verdict"] == "contradicts"   # stub: recall 1
    assert rj["metrics"]["f1_at8_l"]["value"] == rj["metrics"]["f1_at8_c"]["value"]
    assert rj["metrics"]["learning_gain_l"]["n"] == len(S_SEEDS)
    n_s = len(S_SEEDS) * prompt.N_ATTEMPTS                  # L's judged rate: tier S only
    assert rj["metrics"]["schema_valid_l"]["n"] == n_s, rj["metrics"]["schema_valid_l"]
    n_r0 = 2 * len(units.R0_HISTORIES) * prompt.N_ATTEMPTS      # per repetition
    r0w, r0n = (rj["metrics"]["schema_valid_l" + suf]["n"] for suf in ("_r0w", "_r0n"))
    assert r0w == r0n and r0w % n_r0 == 0 and r0w >= n_r0, (r0w, r0n, n_r0)
    assert run_json(runs)["profile_source"].startswith("operator"), run_json(runs)
    assert rj["metrics"]["f1_at8_l_r0w"]["n"] == 2 * len(units.R0_HISTORIES)
    assert rj["metrics"]["schema_valid_lx"]["n"] == 2 * 2 * len(units.R0_HISTORIES)
    assert rj["metrics"]["schema_valid_lh"]["n"] == 2 * len(units.R0_HISTORIES) * 2 * 8, \
        rj["metrics"]["schema_valid_lh"]
    assert "reflection_gain_l" in rj["metrics"] and "transfer_gain_l" in rj["metrics"]
    assert len(rj["invocations"]) >= 2 and rj["wall_clock_s"] > 0
    assert rj["env"]["gpu"]["name"] == "stub GPU" and "lv" in rj["env"]["servers"]
    assert "Caveats for results.md" not in md and "R0 objects are merged" in md and "D6-THINK" in md
    assert not guard._TIER_RE.search(md + json.dumps(rj)) and guard.MARKER not in md
    assert stub.first_metrics == rj["metrics"], "aggregate gave other metrics than the run"
    keep = os.environ.get("WB_RUNNER_KEEP")
    if keep:
        os.makedirs(keep, exist_ok=True)
        for f_ in ("results.json", "results.md"):
            shutil.copy(os.path.join(exp, f_), keep)
    return "full run (ServerLost, resume, profile refusal, aggregate): %d metrics" % len(rj["metrics"])


def run_json(runs: str) -> Dict[str, Any]:
    with open(os.path.join(runs, "full", "run.json"), encoding="utf-8") as f:
        return json.load(f)


def _full_9b(runs, exp, stub, codes):
    assert codes[0] == 0, codes
    assert isinstance(codes[1], SystemExit) and "chose profile 9b" in str(codes[1]), codes
    assert codes[2:] == [0], codes
    with open(os.path.join(exp, "results.json"), encoding="utf-8") as f:
        rj = json.load(f)
    with open(os.path.join(exp, "results.md"), encoding="utf-8") as f:
        md = f.read()
    v = rj["verdicts"]["tan2025cradle#C4"]
    assert v["verdict"] == "inconclusive" and "Lv not run" in v["evidence"], v
    assert "vlm_loc_recall" not in rj["metrics"] and "lv" not in rj["env"]["servers"], rj["env"]
    assert "lv" not in FakePC.started[FakePC.started.index("9b"):], FakePC.started
    assert run_json(runs)["profile_source"] == "pilot" and "Lv isn't run" in md
    return "full on the 9B (pilot's choice, np4 refused): Lv skipped, C4 not run"


def _not_proceed(runs, exp, stub, codes):
    assert codes[0] == M.EXIT_GATE, codes
    assert isinstance(codes[1], SystemExit) and "didn't proceed" in str(codes[1]), codes
    return "full refused after a stopped pilot"


def _wall(runs, exp, stub, codes):
    assert codes == [M.EXIT_GATE], codes
    p = pilot_json(runs)
    w = p["gates"]["wall"]
    assert not w["ok"] and p["gates"]["schema_valid"]["ok"] and not p["proceed"], p["gates"]
    assert w["total_min"] > w["limit_min"], w
    return "wall-clock gate stops (exit 4)"


def _orient(runs, exp, stub, codes):
    assert codes == [M.EXIT_ORIENT, M.EXIT_ORIENT, 0], codes
    assert FakePC.started[0] == "9b" and "lv" not in FakePC.started, FakePC.started
    return ("a mirrored orientation fit stops the pilot and the 35B full run (exit 7) before a "
            "server; the 9B full run, without Lv, goes on")


def _disk(runs, exp, stub, codes):
    assert codes == [M.EXIT_DISK, M.EXIT_DISK], codes
    assert FakePC.started == [], FakePC.started
    return "rollouts over the disk cap stop the pilot and the full run (exit 5)"


def guards() -> str:
    g = macguard.RssGuard(limit_bytes=1, on_trip=lambda r: None, log=lambda *a: None)
    g.sample()
    try:
        g.check()
        raise AssertionError("RSS guard didn't trip")
    except macguard.RssExceeded:
        pass
    tmp = tempfile.mkdtemp(prefix="wb-guard-")
    try:
        with open(os.path.join(tmp, "blob"), "wb") as f:
            f.write(b"\0" * (2 << 20))
        try:
            macguard.disk_check(tmp, cap_gb=0.001)
            raise AssertionError("disk check accepted outputs over the cap")
        except RuntimeError:
            pass
        macguard.disk_check(tmp, cap_gb=0.01, spare_gb=0.0)
        r0data.rollout_room(tmp, ["gunbird", "s1945"], cap_gb=7.2)     # 2 MB + 7.1 GB
        for cap, games in ((7.0, ["gunbird", "s1945"]), (3.0, ["gunbird"])):
            try:
                r0data.rollout_room(tmp, games, cap_gb=cap)
                raise AssertionError("rollout_room accepted %s under %.1f GB" % (games, cap))
            except r0data.DiskBudget:
                pass
        rd = os.path.join(r0data.rollouts_dir(tmp), "gunbird")   # a game's own rollouts count
        os.makedirs(rd, exist_ok=True)
        with open(os.path.join(rd, "part"), "wb") as f:
            f.write(b"\0" * (40 << 20))
        assert r0data.rollout_room(tmp, ["gunbird"], cap_gb=3.6)["rollouts_need_gb"] < 3.55
        # ... but not toward another game still to do (gunbird done, s1945 to make)
        assert r0data.rollout_room(tmp, ["s1945"], cap_gb=3.7)["rollouts_need_gb"] == 3.55
        try:
            r0data.rollout_room(tmp, ["s1945"], cap_gb=3.56)   # 3.55 + 0.04 used
            raise AssertionError("rollout_room counted gunbird's rollouts toward s1945")
        except r0data.DiskBudget:
            pass
        saved = provenance.require_clean, provenance.inputs, provenance.head
        try:
            provenance.require_clean = lambda: None
            provenance.head = lambda cwd=None: "4" * 40
            provenance.inputs = lambda sha="HEAD": dict(INPUTS)
            d = os.path.join(tmp, "inv")
            try:
                provenance.Invocations(d, fresh=False)
                raise AssertionError("resumed an empty log")
            except SystemExit:
                pass
            a = provenance.Invocations(d, fresh=True)
            a.end("ok")
            with open(a.path, "a", encoding="utf-8") as f:
                f.write('{"id": "torn')                 # a crash mid-line
            b = provenance.Invocations(d, fresh=False)
            assert len(b.summary()) == 2 and b.total_s() >= 0
            provenance.inputs = lambda sha="HEAD": dict(INPUTS, src="9" * 40)
            try:
                provenance.Invocations(d, fresh=False)
                raise AssertionError("resumed over other inputs")
            except SystemExit:
                pass
        finally:
            provenance.require_clean, provenance.inputs, provenance.head = saved
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with open(os.path.join(r0data.SRC, "pc", "serve.ps1"), encoding="utf-8") as f:
        text = f.read()
    assert macguard.DISK_DECISION is None or macguard.DISK_CAP_GB != aggregate.PLAN_DISK_CAP_GB
    line = aggregate.disk_deviation(macguard.DISK_CAP_GB, macguard.DISK_DECISION)
    assert ("pending" in line) == (macguard.DISK_DECISION is None), line
    assert "pending" in aggregate.disk_deviation(3.0, None)
    ok = aggregate.disk_deviation(7.5, "user-approved (a), 2026-12-03")
    assert "user-approved (a), 2026-12-03" in ok and "7.5 GB" in ok and "pending" not in ok, ok
    try:
        aggregate.disk_deviation(7.5, None)
        raise AssertionError("a raised cap without a decision was accepted")
    except ValueError:
        pass
    msg = re.search(r"^\$Message = '([^']*)'$", text, re.M)
    assert msg and msg.group(1) == server.BUDGET_MESSAGE, "serve.ps1 $Message != BUDGET_MESSAGE"
    block = text[text.index("param("):text.index("\n)", text.index("param("))]
    params = set(re.findall(r"\]\$(\w+)", block))
    for p in server.PROFILES.values():
        flags = {a[1:] for a in p.serve_args() if a.startswith("-") and not a[1:].isdigit()}
        assert flags == params, "%s: serve_args %s, serve.ps1 %s" % (p.name, flags, params)
    r = subprocess.run(r0data.module_cmd("bench.loadcheck", []), cwd=tempfile.gettempdir(),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert r.returncode == 0, r.stderr.decode()[-500:]
    u = loadcheck.canned_unit()
    c = baselines.counting_table(u.summaries, u.cluster_ids)
    assert tables.f1(c, u.oracle, u.exposure) == 1.0, "C isn't 1.0 on the load check's game"
    return "guards, rollout room per game, D6-DISK line, serve.ps1 (params, message), module_cmd, load-check game"


def run() -> str:
    out = [guards()]

    def slow(stub):
        stub.rates.update(np4=12.0, np3=13.0)
    out.append(scenario("fallback", slow, [("pilot",)], _pilot_fallback))

    def rerun_marker(stub):
        stub.mark, stub.load_mark = stub.calls, stub.load_calls

    def ok_check(runs, exp, stub, codes):
        load = stub.load_calls - stub.load_mark
        assert load > 0, "the rerun replayed the load check instead of calling the server"
        stub.resumed_calls = stub.calls - stub.mark - load
        return _pilot_ok_check(runs, exp, stub, codes)
    out.append(scenario("ok", lambda s: None, [("pilot",), rerun_marker, ("pilot",)], ok_check))

    def invalid(stub):
        stub.invalid_writer = True
    out.append(scenario("gate", invalid, [("pilot",)], _gate))

    def bad_load(stub):
        stub.bad_load = True
    out.append(scenario("load", bad_load, [("pilot",)], _load))

    def nine_b(stub):
        stub.rates.update(np4=12.0, np3=13.0)
    out.append(scenario("full-9b", nine_b, [("pilot",), ("full", "--profile", "np4"),
                                            ("full", "--profile", "9b")], _full_9b))
    out.append(scenario("not-proceed", invalid, [("pilot",), ("full", "--profile", "np4")],
                        _not_proceed))

    saved_gate = M.WALL_GATE_MIN
    M.WALL_GATE_MIN = 1.0                        # FIXED_MIN alone passes it
    try:
        out.append(scenario("wall", lambda s: None, [("pilot",)], _wall))
    finally:
        M.WALL_GATE_MIN = saved_gate

    def over_cap(stub):
        stub.rollouts_gb = macguard.DISK_CAP_GB  # one game's rollouts fill the cap
    def mirror(stub):
        stub.mirrored = True

    def drop_pilot(stub):                        # the full run's own check, past the pilot's
        os.remove(os.path.join(M.RUNS, "pilot", "pilot.json"))
    out.append(scenario("orient", mirror, [("pilot",), drop_pilot,
                                           ("full", "--profile", "np4"),
                                           ("full", "--profile", "9b")], _orient))

    out.append(scenario("disk", over_cap, [("pilot",), drop_pilot, ("full", "--profile", "np4")],
                        _disk))

    def np4_fails(stub):
        FakePC.fail = {"np4"}
    out.append(scenario("start", np4_fails, [("pilot",)], _start_fail))

    def lose(stub):
        stub.lose = "Lh/R0/s1945/h3/"

    def heal(stub):
        stub.lose = None

    def snapshot(stub):
        with open(os.path.join(provenance.EXPERIMENT, "results.json"), encoding="utf-8") as f:
            stub.first_metrics = json.load(f)["metrics"]

    orig_wait = FakeSrv.wait_healthy
    FakeSrv.wait_healthy = lambda self, timeout_s=0.0: self.stub.lose is None
    try:
        out.append(scenario("full", lose, [("full", "--profile", "np4"), heal,
                                           ("full", "--profile", "np3"),
                                           ("full", "--profile", "np4"), snapshot,
                                           ("aggregate",)],
                            _full))
    finally:
        FakeSrv.wait_healthy = orig_wait
    return "; ".join(out)
