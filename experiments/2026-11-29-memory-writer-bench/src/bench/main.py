"""The runner: ``pilot``, ``full``, ``aggregate``, ``live-check`` and ``stop-server`` (run.sh's
modes). Everything is resumable: writer calls go to a per-stage ``Store`` and a rerun skips the
stored ones; the R0 data stage (``r0data``) and the vision candidates are reused when their
fingerprint matches. The PC's GPU slot is claimed by the operator before ``pilot``, ``full`` and
``live-check`` (ledger.py), not here.

Stages and their stores, under ``runs/<experiment>/``:
- ``rollouts/``, ``tiers/r0/<game>/``, ``tiers/vision/<game>.json``: shared by pilot and full.
- ``pilot/<profile>/``: the pilot's calls per server profile (discarded by the full run).
- ``full/<profile>/``: the full run's text calls (L, Lp, Lh, Lx, X18 and the load check);
  ``full/lv/``: Lv's.
- ``full/run.json``: the profile and the server envs the full run used; ``invocations.jsonl``
  per mode.

Pilot (plan "Pilot, gates and the full run", D6-THINK a and D6-FALLBACK a):
1. np4 (Qwen3.6-35B-A3B, 4 slots). If it fails to start, the 9B. Load check, then the pilot
   set: S games 0-4 and gunbird histories 0-5 (name withheld, repeat 0) through L, and 12 X18
   prompts x 3 repeats. Per-slot decode tok/s over L's calls after each worker's first 2
   (``decode_rate``). Under 15: np3 with the same L set, then (under 15 again) the 9B.
2. Gates on the chosen profile: schema-valid over its L and X18 calls (< 0.9 stops); the
   projected full run (``project``) against 2x the run share (2,712 min).
3. A/B (D6-THINK a, descriptive): the chosen profile without the budget message on the 5 S
   chains.
4. Lv on 20 frames (the first 10 of each game's draw) with the ``lv`` profile.
``pilot.json`` holds the outcome; exit 4 when a gate stops the run.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

import prompt
import schema
from bench import calls, loadcheck, macguard, provenance, r0data, server, units, vision, writer
from bench import x18run
from clients import local
from score import tables
from x18 import build as x18build

RUNS = os.path.join(provenance.REPO, "runs", provenance.EXP_ID)
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "presence_penalty": 1.5, "repeat_penalty": 1.0}
MAX_TOKENS = {"L": 4096, "Lload": 4096, "Lp": 7168, "Lh": 7168, "Lx": 4096, "X18": 4096,
              "Lv": 4096}
TIMEOUT_S = 1200.0
TOK_S_MIN = 15.0            # the fallback rule
WARMUP_PER_WORKER = 2       # "steady state": a worker's first calls are left out
SCHEMA_GATE = 0.9
RUN_SHARE_MIN = 1356.0
WALL_GATE_MIN = 2 * RUN_SHARE_MIN
FIXED_MIN = 105.0           # server starts and load checks, Lv's server swap, aggregation
LH_COST = 1.5               # an Lh call against an L call (7K max tokens, all summaries)
PILOT_S = (0, 1, 2, 3, 4)
PILOT_R0_GAME = "gunbird"
FULL_CALLS = {"L": 384 + 384, "Lp": 56, "Lh": 192, "Lx": 24, "X18": 120 * x18run.REPEATS,
              "Lv": 2 * vision.PER_GAME}
EXIT_GATE, EXIT_DISK, EXIT_LOAD, EXIT_ORIENT = 4, 5, 6, 7
# The supervisor's call (code review 1, 2026-12-01): on the 9B fallback, Lv isn't run and C4 is
# reported as not run, rather than judging it on the 35B, a model other than arm L.
LV_SKIPPED = ("arm L is the 9B fallback: Lv isn't run on another model, so C4 is reported as "
              "not run (supervisor's call, 2026-12-01)")


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- plumbing

def configs(model: str) -> Dict[str, local.ServerConfig]:
    return {arm: local.ServerConfig(base_url=server.BASE_URL, model=model,
                                    timeout_s=TIMEOUT_S, max_tokens=n, sampling=SAMPLING,
                                    enable_thinking=True)
            for arm, n in MAX_TOKENS.items()}


TRANSPORT: Optional[local.Transport] = None   # the checks' stand-in for llama-server


def make_callers(d: str, n: int, model: str, wait_healthy: Callable[[], bool]
                 ) -> List[calls.Caller]:
    store = calls.Store(os.path.join(d, "store.jsonl"))
    return [calls.Caller(configs(model), os.path.join(d, "w%d" % i), store, TRANSPORT,
                         wait_healthy) for i in range(n)]


class Replay:
    """A caller that only reads a store: replays a stage's tasks for scoring."""

    def __init__(self, store: calls.Store) -> None:
        self.store = store

    def call(self, arm, key, messages, cluster_ids, kind, repeat):
        rec = self.store.get(key)
        if rec is None:
            raise KeyError("call %s isn't in %s" % (key, self.store.path))
        return rec


def ledger_lines(d: str) -> List[List[Dict[str, Any]]]:
    """Per worker directory, its ledger lines (in order)."""
    out = []
    for w in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        p = os.path.join(d, w, "ledger.jsonl")
        if w.startswith("w") and os.path.exists(p):
            out.append(local.read_ledger(p))
    return out


def decode_rate(per_worker: Sequence[Sequence[Mapping[str, Any]]], arms: Sequence[str],
                warmup: int = WARMUP_PER_WORKER) -> Dict[str, Any]:
    """Steady-state per-slot decode speed: generated tokens over the server's decode time,
    over every try of each worker's calls of ``arms`` after its first ``warmup`` calls."""
    n, ms, used = 0, 0.0, 0
    for lines in per_worker:
        order: Dict[str, int] = {}               # key -> its place among this worker's calls
        for ln in lines:
            if ln["arm"] not in arms:
                continue
            if order.setdefault(ln["key"], len(order)) < warmup:
                continue
            if ln["predicted_ms"] and ln["completion_tokens"] is not None:
                n += ln["completion_tokens"]
                ms += ln["predicted_ms"]
                used += 1
    return {"tok_s": round(n / (ms / 1000.0), 2) if ms else None, "tries": used,
            "tokens": n}


def stage_stats(store: calls.Store, per_worker: Sequence[Sequence[Mapping[str, Any]]],
                keep: Optional[Callable[[str], bool]] = None) -> Dict[str, Any]:
    """Per arm: totals from the ledgers (``ledger_totals``), the mean wall per call and the
    truncated share, from the store's records; over the call keys ``keep`` accepts (all by
    default)."""
    flat = [ln for w in per_worker for ln in w if keep is None or keep(ln["key"])]
    tot = local.ledger_totals(flat, 0) if flat else {}
    out: Dict[str, Any] = {}
    recs = [store.get(k) for k in store.keys() if keep is None or keep(k)]
    for arm in sorted({r["arm"] for r in recs}):
        rs = [r for r in recs if r["arm"] == arm]
        out[arm] = dict(tot.get(arm, {}))
        out[arm].update(
            stored_calls=len(rs), stored_valid=sum(r["valid"] for r in rs),
            mean_wall_s=round(float(np.mean([r["wall_s"] for r in rs])), 2),
            truncated_share=round(float(np.mean([r["truncated"] for r in rs])), 4),
            mean_completion_tokens=round(float(np.mean([r["completion_tokens"] for r in rs])),
                                         1))
    return out


class Run:
    """One invocation's guards: RSS (4 GB, exits 3), the disk cap watcher (exits 5) and the
    invocation log with its heartbeat."""

    def __init__(self, mode: str, fresh: bool) -> None:
        os.makedirs(RUNS, exist_ok=True)
        self.inv = provenance.Invocations(os.path.join(RUNS, mode), fresh=fresh)
        self.inputs = provenance.inputs()
        self.rss = macguard.RssGuard(log=log).start()
        self.stop = threading.Event()
        log("disk:", macguard.disk_check(RUNS))
        macguard.watch_cap(RUNS, stop=self.stop, on_over=self._disk_over)
        threading.Thread(target=self._beat, daemon=True, name="beat").start()

    def _disk_over(self) -> None:
        log("disk cap: outputs under %s passed %.1f GB; aborting" % (RUNS, macguard.DISK_CAP_GB))
        self.rss.on_trip = lambda r: None
        for p in self.rss.proc.children(recursive=True):
            try:
                p.kill()
            except Exception:
                pass
        sys.stdout.flush()
        os._exit(EXIT_DISK)

    def _beat(self) -> None:
        while not self.stop.wait(60):
            self.inv.beat()

    def end(self, status: str) -> None:
        self.stop.set()
        self.rss.stop()
        self.inv.end(status)
        log("peak RSS %.2f GB" % (self.rss.peak / 2 ** 30))


def data(a: argparse.Namespace, run: Run) -> Dict[str, Any]:
    """The R0 tier; raises ``r0data.DiskBudget`` before any rollout that wouldn't fit the cap."""
    return r0data.ensure(RUNS, run.inputs, a.harness, a.rom_dir, a.uv_bin, log=log,
                         cap_gb=macguard.DISK_CAP_GB)


def vision_frames(run: Run, per_game: int) -> List[Dict[str, Any]]:
    """The probe frames: candidates per game (cached), the draw, then the first ``per_game``
    of each game's draw (the pilot's are the full run's first 10)."""
    vd = os.path.join(RUNS, "tiers", "vision")
    os.makedirs(vd, exist_ok=True)
    cands = {}
    for g in vision.GAMES:
        roles = os.path.join(r0data.tier_root(RUNS), g, "roles.json")
        cands[g] = vision.scan(g, r0data.shard_paths(RUNS, g), roles,
                               os.path.join(vd, g + ".json"), guard_rss=run.rss.check)
    drawn = vision.draw(cands, vision.PER_GAME)
    items = []
    for g in vision.GAMES:
        rl = vision.load_roles(os.path.join(r0data.tier_root(RUNS), g, "roles.json"))
        picks = drawn[g][:per_game]
        by_shard: Dict[int, List[int]] = {}
        for si, s in picks:
            by_shard.setdefault(si, []).append(s)
        got: Dict[tuple, Dict[str, Any]] = {}
        for si, ss in by_shard.items():
            for s, it in vision.frame_items(cands[g]["shards"][si], ss, rl).items():
                got[(si, s)] = it
            run.rss.check()
        for si, s in picks:
            items.append(dict(got[(si, s)], game=g, key="Lv/%s/%d/%d" % (g, si, s)))
    return items


def lv_task(it: Mapping[str, Any]):
    def task(c: calls.Caller) -> Dict[str, Any]:
        return c.call("Lv", it["key"], vision.build_messages(it["png"], it["w"], it["h"],
                                                             it["player"]),
                      [], "vision", 0)
    return task


def x18_tasks(prompts: Sequence[Mapping[str, Any]], tier_root: Optional[str]) -> List:
    s_ids = {s: units.s_unit(s).cluster_ids for s in x18build.S_SEEDS}
    r0_ids = units.r0_cluster_ids(tier_root) if tier_root else {}
    r0_tables = units.r0_oracles(tier_root) if tier_root else {}
    bases = x18build.run_bases(list(prompts), r0_tables)["bases"]
    out = []
    for p in prompts:
        ids = x18run.prompt_ids(p, s_ids, r0_ids)
        msgs = x18run.build_messages(ids, bases[p["id"]], p["instruction"])
        for r in range(x18run.REPEATS):
            k = x18run.key("X18", p["id"], r)
            out.append(lambda c, k=k, m=msgs, ids=ids, r=r: c.call("X18", k, m, ids, "x18", r))
    return out


_LOAD_CHECKS = [0]


def load_check(d: str, p: server.Profile, pc: "PC", run: Run) -> Dict[str, Any]:
    """The load check on the server just started: its calls go to a store of their own per
    server start (``<d>/loadcheck/<invocation>-<n>``), so a resumed run calls the new server
    instead of replaying an earlier start's answers."""
    _LOAD_CHECKS[0] += 1
    ld = os.path.join(d, "loadcheck", "%s-%d" % (run.inv.id, _LOAD_CHECKS[0]))
    cs = make_callers(ld, 1, p.model_file, pc.srv.wait_healthy)
    u = loadcheck.canned_unit()
    res = calls.run_pool([writer.l_chain(u, "w", 0, arm="Lload")], [], cs)[0]
    f1 = tables.f1(res["tables"][-1], u.oracle, u.exposure)
    out = {"f1": round(f1, 4), "min": loadcheck.F1_MIN, "ok": f1 >= loadcheck.F1_MIN,
           "dir": os.path.relpath(ld, RUNS)}
    log("load check:", out)
    return out


class PC:
    """The server, started per profile, always stopped on the way out."""

    def __init__(self, a: argparse.Namespace) -> None:
        self.srv = server.Server(a.host, provenance.REPO,
                                 os.path.join(r0data.SRC, "pc", "serve.ps1"), log=log)
        self.envs: Dict[str, Any] = {}

    def up(self, p: server.Profile) -> Dict[str, Any]:
        env = self.srv.start(p)
        env["gpu"] = gpu_info(self.srv)
        self.envs[p.name] = env
        return env

    def down(self) -> None:
        if self.srv.profile is not None:
            self.srv.stop()

    def close(self) -> None:
        try:
            self.down()
        finally:
            self.srv.close()


def gpu_info(srv: server.Server) -> Optional[Dict[str, Any]]:
    try:
        out = server._run(["ssh", "-o", "ConnectTimeout=15", srv.host, "nvidia-smi",
                           "--query-gpu=name,driver_version,memory.total,memory.used",
                           "--format=csv,noheader,nounits"], timeout=60)
    except Exception as e:                      # recorded, not fatal
        return {"error": str(e)[:200]}
    name, drv, tot, used = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    return {"name": name, "driver": drv, "memory_total_mib": int(tot),
            "memory_used_mib": int(used)}


# ----------------------------------------------------------------------------- pilot

def pilot_units() -> List[units.Unit]:
    return [units.s_unit(s) for s in PILOT_S]


def project(st: Mapping[str, Any], parallel: int, lv_wall_s: Optional[float],
            elapsed_min: float) -> Dict[str, Any]:
    """The full run's wall clock from the pilot's per-call walls: calls x mean wall / slots
    per arm (Lh at ``LH_COST`` x L, Lp and Lx as L, Lv serial), plus ``FIXED_MIN`` and what
    has run so far."""
    l_wall = st["L"]["mean_wall_s"]
    x_wall = st.get("X18", {}).get("mean_wall_s", l_wall)
    per = {"L": FULL_CALLS["L"] * l_wall, "Lp": FULL_CALLS["Lp"] * l_wall,
           "Lh": FULL_CALLS["Lh"] * l_wall * LH_COST, "Lx": FULL_CALLS["Lx"] * l_wall,
           "X18": FULL_CALLS["X18"] * x_wall}
    text_min = sum(per.values()) / parallel / 60.0
    lv_min = FULL_CALLS["Lv"] * (lv_wall_s or l_wall) / 60.0
    total = elapsed_min + text_min + lv_min + FIXED_MIN
    return {"text_min": round(text_min, 1), "lv_min": round(lv_min, 1),
            "fixed_min": FIXED_MIN, "elapsed_min": round(elapsed_min, 1),
            "total_min": round(total, 1), "limit_min": WALL_GATE_MIN,
            "ok": total <= WALL_GATE_MIN}


def run_pilot_set(pc: PC, p: server.Profile, s_units, r0, prompts, tier_root,
                  with_x18: bool, run: Run) -> Dict[str, Any]:
    d = os.path.join(RUNS, "pilot", p.name)
    pc.up(p)
    callers = make_callers(d, p.parallel, p.model_file, pc.srv.wait_healthy)
    lc = load_check(d, p, pc, run)
    if not lc["ok"]:
        return {"profile": p.name, "load_check": lc}
    tasks = [writer.l_chain(u, "w", 0) for u in s_units + r0]
    if with_x18:
        tasks += x18_tasks(prompts, tier_root)
    calls.run_pool(tasks, [], callers)
    pw = ledger_lines(d)
    st = stage_stats(callers[0].store, pw)
    return {"profile": p.name, "load_check": lc, "decode": decode_rate(pw, ["L"]),
            "stats": st, "dir": d}


def frame_turns() -> Dict[str, int]:
    """Each game's quarter turns for Lv, from its roles.json: run right after the R0 tier is
    ready, so an orientation fit Lv can't use (``vision.quarter_turns`` raises ValueError) stops
    the run before any server starts rather than at Lv, after every text call."""
    out = {}
    for g in vision.GAMES:
        with open(os.path.join(r0data.tier_root(RUNS), g, "roles.json"), encoding="utf-8") as f:
            r = json.load(f)
        out[g] = vision.quarter_turns(r["up"], r["right"])
    log("Lv quarter turns:", out)
    return out


def cmd_pilot(a: argparse.Namespace) -> int:
    provenance.require_clean()
    run = Run("pilot", fresh=a.fresh)
    t0 = time.time()
    pc = PC(a)
    out: Dict[str, Any] = {"profiles": [], "gates": {}}
    status = "error"
    try:
        try:
            out["r0_stats"] = {g: s.get("counts") for g, s in data(a, run).items()}
        except r0data.DiskBudget as e:
            log("stop:", e)
            out["stop"] = str(e)
            write_json(os.path.join(RUNS, "pilot", "pilot.json"), out)
            status = "disk"
            return EXIT_DISK
        try:
            out["turns"] = frame_turns()
        except ValueError as e:
            log("stop:", e)
            out["stop"] = "orientation fit: %s" % e
            write_json(os.path.join(RUNS, "pilot", "pilot.json"), out)
            status = "orientation"
            return EXIT_ORIENT
        tier_root = r0data.tier_root(RUNS)
        s_units = pilot_units()
        r0 = [u for u in units.r0_units(tier_root, games=(PILOT_R0_GAME,))]
        prompts = x18run.select(x18build.load(), x18run.PILOT_IDS)
        chosen = None
        res = None
        for name in server.TEXT_PROFILES:
            p = server.PROFILES[name]
            if name == "np3" and (not out["profiles"] or out["profiles"][-1].get("start_error")):
                continue                        # np3 only after np4 ran slow, not failed
            try:
                res = run_pilot_set(pc, p, s_units, r0, prompts, tier_root,
                                    with_x18=True, run=run)
            except (RuntimeError, calls.ServerLost) as e:
                out["profiles"].append({"profile": name, "start_error": str(e)[:300]})
                log("profile %s failed: %s" % (name, e))
                pc.down()
                continue
            out["profiles"].append(res)
            if not res["load_check"]["ok"]:
                pc.down()
                out["stop"] = "load check failed on %s" % name
                write_json(os.path.join(RUNS, "pilot", "pilot.json"), out)
                status = "load-check"
                return EXIT_LOAD
            tok = res["decode"]["tok_s"]
            log("%s: %s tok/s per slot" % (name, tok))
            if tok is not None and tok >= TOK_S_MIN or name == "9b":
                chosen = p
                break
            pc.down()
        if chosen is None:
            out["stop"] = "no text profile started"
            write_json(os.path.join(RUNS, "pilot", "pilot.json"), out)
            status = "no-profile"
            return EXIT_GATE
        out["chosen"] = chosen.name
        st = res["stats"]
        sv_calls = sum(st[a_]["calls"] for a_ in ("L", "X18") if a_ in st)
        sv_valid = sum(st[a_]["valid_calls"] for a_ in ("L", "X18") if a_ in st)
        sv = sv_valid / sv_calls if sv_calls else None
        out["gates"]["schema_valid"] = {"value": sv, "calls": sv_calls, "min": SCHEMA_GATE,
                                        "ok": sv is not None and sv >= SCHEMA_GATE}
        out["gates"]["decode"] = {"profile": chosen.name, "tok_s": res["decode"]["tok_s"],
                                  "min": TOK_S_MIN, "fallback_applied": chosen.name != "np4"}
        out["gates"]["truncation"] = {"share": st["L"]["truncated_share"],
                                      "over_10pct": st["L"]["truncated_share"] > 0.10}
        pc.down()
        # D6-THINK a: the A/B without the budget message, descriptive.
        nomsg = dataclasses.replace(chosen, name=chosen.name + "-nomsg", budget_message=False)
        try:
            pc.up(nomsg)
            d = os.path.join(RUNS, "pilot", nomsg.name)
            cs = make_callers(d, nomsg.parallel, nomsg.model_file, pc.srv.wait_healthy)
            calls.run_pool([writer.l_chain(u, "w", 0) for u in s_units], [], cs)
            out["ab"] = {"msg": ab_summary(os.path.join(RUNS, "pilot", chosen.name), s_units),
                         "nomsg": ab_summary(d, s_units)}
        finally:
            pc.down()
        # Lv on 20 frames.
        if chosen.model != "35b":
            out["lv"] = {"skipped": LV_SKIPPED}
        else:
            items = vision_frames(run, vision.PILOT_PER_GAME)
            lv = run_lv(pc, items, os.path.join(RUNS, "pilot", "lv"))
            out["lv"] = lv
        elapsed = (time.time() - t0) / 60.0
        lv_wall = out["lv"].get("mean_wall_s") if isinstance(out.get("lv"), dict) else None
        out["gates"]["wall"] = project(st, chosen.parallel, lv_wall, elapsed)
        out["pilot_wall_min"] = round(elapsed, 1)
        ok = out["gates"]["schema_valid"]["ok"] and out["gates"]["wall"]["ok"]
        out["proceed"] = bool(ok)
        out["servers"] = pc.envs
        write_json(os.path.join(RUNS, "pilot", "pilot.json"), out)
        log("pilot:", json.dumps(out["gates"], sort_keys=True))
        status = "ok" if ok else "gate"
        return 0 if ok else EXIT_GATE
    finally:
        pc.close()
        run.end(status)


def ab_summary(d: str, s_units: Sequence[units.Unit]) -> Dict[str, Any]:
    store = calls.Store(os.path.join(d, "store.jsonl"))
    rp = Replay(store)
    f1s = [tables.f1(writer.l_chain(u, "w", 0)(rp)["tables"][-1], u.oracle, u.exposure)
           for u in s_units]
    st = stage_stats(store, ledger_lines(d)).get("L", {})
    return {"f1_at8_mean": round(float(np.mean(f1s)), 4), "f1_at8": [round(x, 4) for x in f1s],
            "schema_valid": st.get("schema_valid"), "truncated_share": st.get("truncated_share"),
            "mean_completion_tokens": st.get("mean_completion_tokens"), "n_units": len(s_units)}


def run_lv(pc: PC, items: Sequence[Mapping[str, Any]], d: str) -> Dict[str, Any]:
    p = server.PROFILES["lv"]
    try:
        pc.up(p)
        cs = make_callers(d, p.parallel, p.model_file, pc.srv.wait_healthy)
        calls.run_pool([lv_task(it) for it in items], [], cs)
        return dict(lv_score(cs[0].store, items),
                    mean_wall_s=stage_stats(cs[0].store, ledger_lines(d))["Lv"]["mean_wall_s"],
                    vram=pc.envs["lv"].get("gpu"))
    finally:
        pc.down()


def lv_score(store: calls.Store, items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    scored = []
    for it in items:
        rec = store.get(it["key"])
        pred = rec["output"]["objects"] if rec and rec["valid"] else []
        scored.append({"game": it["game"], "truth": it["truth"], "pred": pred})
    res = vision.score(scored)
    res["invalid"] = sum(not (store.get(it["key"]) or {}).get("valid") for it in items)
    return res


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- full run

def full_units(tier_root: str) -> Dict[str, List[units.Unit]]:
    return {"S": [units.s_unit(s) for s in units.S_SEEDS], "R0": units.r0_units(tier_root)}


def probe_units(us: Mapping[str, Sequence[units.Unit]]) -> List[tuple]:
    """(unit, cond, repeat) of the zero-attempt probes: S name withheld, 1 repeat (48); R0 one
    per game (k = 0 descriptors don't depend on the history), both conditions, 2 repeats (8)."""
    out = [(u, "w", 0) for u in us["S"]]
    for g in units.R0_GAMES:
        u = next(v for v in us["R0"] if v.game == g and v.hist == 0)
        out += [(u, c, r) for c in writer.CONDS for r in range(2)]
    return out


def r0_chains(us) -> List[tuple]:
    return [(u, c, r) for u in us["R0"] for c in writer.CONDS for r in range(2)]


def lh_keys(us) -> List[tuple]:
    return [(u, "w", r, k) for u in us["R0"] for r in range(2)
            for k in range(1, prompt.N_ATTEMPTS + 1)]


def pilot_choice(profile: str) -> str:
    """The pre-committed fallback rule picks the profile, not the operator: with the pilot's
    ``pilot.json`` present, refuse a profile other than its ``chosen`` and a pilot that didn't
    proceed. Without it (the pilot's outputs deleted), the operator's choice is recorded."""
    pj = os.path.join(RUNS, "pilot", "pilot.json")
    if not os.path.exists(pj):
        log("no pilot/pilot.json: profile %s is the operator's choice (recorded)" % profile)
        return "operator (no pilot/pilot.json)"
    with open(pj, encoding="utf-8") as f:
        pilot = json.load(f)
    if not pilot.get("proceed"):
        raise SystemExit("the pilot didn't proceed (%s): no full run"
                         % (pilot.get("stop") or json.dumps(pilot.get("gates"), sort_keys=True)))
    if pilot.get("chosen") != profile:
        raise SystemExit("the pilot chose profile %s, not %s" % (pilot.get("chosen"), profile))
    return "pilot"


def cmd_full(a: argparse.Namespace) -> int:
    if a.profile not in server.TEXT_PROFILES:
        raise SystemExit("--profile must be one of %s (the pilot's choice)"
                         % ", ".join(server.TEXT_PROFILES))
    provenance.require_clean()
    p = server.PROFILES[a.profile]
    rj = os.path.join(RUNS, "full", "run.json")
    meta: Dict[str, Any] = {"servers": {}}
    if os.path.exists(rj) and not a.fresh:
        with open(rj, encoding="utf-8") as f:
            meta = json.load(f)
    if meta.get("profile", p.name) != p.name:
        raise SystemExit("the full run started with profile %s; resume it with that one"
                         % meta["profile"])
    meta["profile"] = p.name
    meta["profile_source"] = pilot_choice(p.name)
    run = Run("full", fresh=a.fresh)
    d = os.path.join(RUNS, "full", p.name)
    pc = PC(a)
    status = "error"
    try:
        try:
            data(a, run)
        except r0data.DiskBudget as e:
            log("stop:", e)
            status = "disk"
            return EXIT_DISK
        if p.model == "35b":                 # Lv runs: its frames must turn
            try:
                meta["turns"] = frame_turns()
            except ValueError as e:
                log("stop: orientation fit:", e)
                status = "orientation"
                return EXIT_ORIENT
        tier_root = r0data.tier_root(RUNS)
        us = full_units(tier_root)
        prompts = x18build.load()
        pc.up(p)
        callers = make_callers(d, p.parallel, p.model_file, pc.srv.wait_healthy)
        meta["load_check"] = load_check(d, p, pc, run)
        meta["servers"].update(pc.envs)
        write_json(rj, meta)
        if not meta["load_check"]["ok"]:
            status = "load-check"
            return EXIT_LOAD
        tasks = [writer.l_chain(u, "w", 0) for u in us["S"]]
        tasks += [writer.l_chain(u, c, r) for u, c, r in r0_chains(us)]
        tasks += [writer.probe(u, c, r) for u, c, r in probe_units(us)]
        tasks += x18_tasks(prompts, tier_root)
        serial = [writer.lh_call(u, c, r, k) for u, c, r, k in lh_keys(us)]
        log("pool 1: %d tasks, %d serial (Lh)" % (len(tasks), len(serial)))
        calls.run_pool(tasks, serial, callers)
        rp = Replay(callers[0].store)
        lx = []
        for u in us["R0"]:
            src = writer.lx_source(us["R0"], u)
            for r in range(2):
                ins = writer.l_chain(src, "w", r)(rp)["insights8"]
                lx.append(writer.lx_call(u, r, ins))
        log("pool 2: %d Lx calls" % len(lx))
        calls.run_pool(lx, [], callers)
        pc.down()
        items = None
        if p.model != "35b":
            meta["lv"] = {"skipped": LV_SKIPPED}
            log("Lv skipped:", LV_SKIPPED)
        else:
            items = vision_frames(run, vision.PER_GAME)
            meta["lv"] = run_lv(pc, items, os.path.join(RUNS, "full", "lv"))
        meta["servers"].update(pc.envs)
        write_json(rj, meta)
        status = "ok"
    finally:
        pc.close()
        run.end(status)
    from bench import aggregate
    return aggregate.main(RUNS, run.inv, harness=a.harness, items=items)


def cmd_aggregate(a: argparse.Namespace) -> int:
    from bench import aggregate
    provenance.require_clean()
    inv = provenance.Invocations(os.path.join(RUNS, "full"), fresh=False)
    try:
        return aggregate.main(RUNS, inv, harness=a.harness, items=None)
    finally:
        inv.end("aggregate")


# ----------------------------------------------------------------------------- live check

def synthetic_frame() -> Dict[str, Any]:
    """A 320 x 224 black frame with three coloured squares near the player at (160, 180)."""
    import io
    from PIL import Image
    rgb = np.zeros((224, 320, 3), dtype=np.uint8)
    truth = [(140, 170), (185, 160), (165, 205)]
    for x, y in truth:
        rgb[y - 4:y + 4, x - 4:x + 4] = (255, 64, 32)
    rgb[176:184, 156:164] = (64, 128, 255)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return {"png": buf.getvalue(), "w": 320, "h": 224, "player": [160.0, 180.0],
            "truth": [list(map(float, t)) for t in truth], "game": "synthetic",
            "key": "Lv/live/%d" % int(time.time())}


def cmd_live_check(a: argparse.Namespace) -> int:
    """A short check of both server configs on the PC before the review: the lv profile's VRAM
    and one vision call; np4's props and one writer call with its decode speed. Calls go to
    ``live/`` (not reused by any run)."""
    d = os.path.join(RUNS, "live", time.strftime("%Y%m%dT%H%M%S"))
    pc = PC(a)
    out: Dict[str, Any] = {}
    try:
        it = synthetic_frame()
        out["lv"] = run_lv(pc, [it], os.path.join(d, "lv"))
        out["lv"]["output"] = calls.Store(os.path.join(d, "lv", "store.jsonl")).get(it["key"])
        p = server.PROFILES["np4"]
        pc.up(p)
        cs = make_callers(os.path.join(d, "np4"), 1, p.model_file, pc.srv.wait_healthy)
        u = units.s_unit(0)
        rec = cs[0].call("L", writer.key("L", u, "w", 0, 1),
                         writer._msgs(u, "incremental", 1, "w", schema.empty_table()), u.cluster_ids,
                         "writer", 0)
        pw = ledger_lines(os.path.join(d, "np4"))
        out["np4"] = {"valid": rec["valid"], "wall_s": rec["wall_s"],
                      "completion_tokens": rec["completion_tokens"],
                      "truncated": rec["truncated"],
                      "decode": decode_rate(pw, ["L"], warmup=0)}
        out["servers"] = pc.envs
    finally:
        pc.close()
    write_json(os.path.join(d, "live.json"), out)
    log("live check:", json.dumps({k: v for k, v in out.items() if k != "servers"},
                                  default=str)[:2000])
    return 0


def cmd_stop_server(a: argparse.Namespace) -> int:
    srv = server.Server(a.host, provenance.REPO, os.path.join(r0data.SRC, "pc", "serve.ps1"),
                        log=log)
    srv.stop()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="bench.main")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pilot", "full", "aggregate", "live-check", "stop-server"):
        s = sub.add_parser(name)
        s.add_argument("--host", required=True)
        s.add_argument("--harness", required=name != "stop-server")
        s.add_argument("--rom-dir", required=name in ("pilot", "full"))
        s.add_argument("--uv-bin", required=name in ("pilot", "full"))
        if name == "full":
            s.add_argument("--profile", required=True)
    a = ap.parse_args(argv)
    if a.cmd in ("pilot", "full"):
        # A mode's first invocation starts its log; every later one resumes it (its stores
        # too). To start over, delete runs/<exp>/<mode>/.
        a.fresh = not os.path.exists(os.path.join(RUNS, a.cmd, "invocations.jsonl"))
    return {"pilot": cmd_pilot, "full": cmd_full, "aggregate": cmd_aggregate,
            "live-check": cmd_live_check, "stop-server": cmd_stop_server}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
