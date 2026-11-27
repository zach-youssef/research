"""X6: GW couplings between gunbird and s1945 sprite point clouds (plan.md).

  x6.py --exp-dir D --runs-dir R [--smoke] [--shards DIR]
  x6.py --cost-arm IN.npz OUT.json  (internal: the timed cost arm, run in a single-BLAS-thread
                                     subprocess by the main process)
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import features as F  # noqa: E402
import gw  # noqa: E402
from shards import SpriteShard, sha256, write_sprite_shard  # noqa: E402

EXP_ID = "2026-11-27-gw-couplings"
GAMES = ("gunbird", "s1945")
CLAIM_C2 = "fickinger2022cross#C2"
CLAIM_C10 = "fickinger2022cross#C10"

FULL = dict(windows=9, window=4000, stride=4, n=1000, Ts=(125, 250, 500, 1000), Ks=(4, 16, 64),
            reps=3, boot=10000, perms=999)
SMOKE = dict(windows=9, window=1000, stride=4, n=200, Ts=(125, 250), Ks=(4, 16, 64),
             reps=1, boot=1000, perms=99)
K_MID = 16
BOOT_SEED, PERM_SEED = 0, 1
ARM_PSIKYO, ARM_CONTROL = 0, 1


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- inputs

def load_inputs(args, cfg):
    data = os.path.join(HERE, "data")
    if args.smoke:
        sd = os.path.join(args.runs_dir, "smoke")
        os.makedirs(sd, exist_ok=True)
        import synth
        shards, tables = {}, {}
        frames = cfg["windows"] * cfg["window"]
        for v, g in enumerate(GAMES):
            lists, d, b = synth.simulate(frames, v, seed=10 + v)
            path = os.path.join(sd, f"synthetic-{g}.npz")
            write_sprite_shard(path, g, lists, d, b, screen=(synth.W, synth.H))
            shards[g] = SpriteShard(path)
            tables[g] = synth.roles_table(v, g)
        return shards, tables, {}
    pins = json.load(open(os.path.join(data, "shards.json")))
    shards, tables, provenance = {}, {}, {}
    for g in GAMES:
        role_path = os.path.join(data, f"roles_{g}.json")
        if not os.path.exists(role_path):
            sys.exit(f"missing {role_path}: the role tables come from X3's labelling (plan, Method)")
        tables[g] = json.load(open(role_path))
        pin = pins[g]
        path = os.path.join(args.shards, pin["file"])
        digest = sha256(path)
        if digest != pin["sha256"]:
            sys.exit(f"{path}: sha256 {digest} differs from the pinned {pin['sha256']}")
        shards[g] = SpriteShard(path)
        if shards[g].meta["recording"]["player"] != pin["player"]:
            sys.exit(f"{path}: player {shards[g].meta['recording']['player']!r} is not {pin['player']!r}")
        provenance[g] = {"file": pin["file"], "sha256": digest,
                         "source_id": shards[g].meta["source_id"],
                         "role_table_capture": tables[g].get("capture"),
                         "role_table_coverage": tables[g].get("coverage")}
    return shards, tables, provenance


# ---------------------------------------------------------------- C2 arm

def pair_result(wa, wb, seed_a, seed_b, n):
    ia = wa.sample(n, seed_a)
    ib = wb.sample(n, seed_b)
    za, zb, _, _ = F.pooled_zscore(wa.feats[ia], wb.feats[ib])
    C1, C2 = gw.cost_matrix(za), gw.cost_matrix(zb)
    T, cost, iters, secs, warns = gw.couple(C1, C2)
    ra, rb = wa.roles[ia], wb.roles[ib]
    M = gw.confusion(T, ra, rb)
    kappa, acc, chance, mass = gw.kappa_of(M)
    return dict(T=T, ra=ra, rb=rb, kappa=kappa, acc=acc, chance=chance, labelled_mass=mass,
                gw_cost=cost, iterations=iters, seconds=secs, warnings=warns,
                swap_mass=gw.swap_mass(M), n_a=len(ia), n_b=len(ib))


def run_c2(wins, cfg):
    n = cfg["n"]
    psikyo, control = [], []
    for k in range(cfg["windows"]):
        s = 100 * ARM_PSIKYO + k
        r = pair_result(wins["gunbird"][k], wins["s1945"][k], s, s, n)
        r["name"] = f"gunbird[{k}]~s1945[{k}]"
        psikyo.append(r)
        log(f"  psikyo {r['name']}: kappa {r['kappa']:.4f} acc {r['acc']:.4f} chance "
            f"{r['chance']:.4f} mass {r['labelled_mass']:.4f} gw {r['gw_cost']:.5f} "
            f"it {r['iterations']} {r['seconds']:.1f}s {r['warnings']}")
    ctrl_pairs = [("gunbird", k) for k in range(4)] + [("s1945", k) for k in range(5)]
    for g, k in ctrl_pairs:
        k2 = (k + 1) % cfg["windows"]
        r = pair_result(wins[g][k], wins[g][k2], 100 * ARM_CONTROL + k, 100 * ARM_CONTROL + k2, n)
        r["name"] = f"{g}[{k}]~{g}[{k2}]"
        control.append(r)
        log(f"  control {r['name']}: kappa {r['kappa']:.4f} mass {r['labelled_mass']:.4f} "
            f"gw {r['gw_cost']:.5f} it {r['iterations']} {r['seconds']:.1f}s {r['warnings']}")
    return psikyo, control


# ---------------------------------------------------------------- C10 arm

def cost_arm(in_path, out_path):
    """Timed cost arm; the parent sets BLAS to one thread in this process's environment."""
    d = np.load(in_path, allow_pickle=False)
    Ts = [int(t) for t in d["Ts"]]
    Ks = [int(k) for k in d["Ks"]]
    reps = int(d["reps"])
    sides = []
    for s in ("a", "b"):
        n_steps = int(d[f"{s}_nsteps"])
        counts = d[f"{s}_counts"]
        flat = d[f"{s}_flat"]
        bounds = np.concatenate([[0], np.cumsum(counts)])
        per_step = [flat[bounds[i]:bounds[i + 1]] for i in range(n_steps)]
        sides.append((per_step, d[f"{s}_dir"], d[f"{s}_btn"]))
    mu, sd = d["mu"], d["sd"]
    cells = []
    repeats = {}
    for K in Ks:
        vecs = [F.step_vectors(ps, di, bt, K, mu, sd) for ps, di, bt in sides]
        for s, v in zip("ab", vecs):
            repeats[f"{s}_K{K}"] = int(len(v) - len(np.unique(v, axis=0)))
        for T in Ts:
            for rep in range(reps):
                t0 = time.perf_counter()
                C1 = gw.cost_matrix(vecs[0][:T])
                C2 = gw.cost_matrix(vecs[1][:T])
                dist_s = time.perf_counter() - t0
                _, cost, iters, secs, warns = gw.couple(C1, C2)
                cells.append(dict(distance="euclidean", K=K, d=6 * K + 4, T=T, rep=rep,
                                  distance_s=dist_s, coupling_s=secs, iterations=iters,
                                  gw_cost=cost, warnings=warns))
                print(f"  cost K={K} T={T} rep={rep}: dist {dist_s:.3f}s gw {secs:.3f}s it {iters}",
                      flush=True)
    sets = [F.step_sets(ps, K_MID, mu, sd) for ps, _, _ in sides]
    for T in Ts:
        t0 = time.perf_counter()
        C1 = F.set_distance_matrix(sets[0][:T])
        C2 = F.set_distance_matrix(sets[1][:T])
        dist_s = time.perf_counter() - t0
        _, cost, iters, secs, warns = gw.couple(C1, C2)
        cells.append(dict(distance="hungarian", K=K_MID, d=6 * K_MID + 4, T=T, rep=0,
                          distance_s=dist_s, coupling_s=secs, iterations=iters, gw_cost=cost,
                          warnings=warns))
        print(f"  cost hungarian K={K_MID} T={T}: dist {dist_s:.3f}s gw {secs:.3f}s it {iters}",
              flush=True)
    json.dump({"cells": cells, "repeats": repeats}, open(out_path, "w"), indent=1)


def run_cost(wins, cfg, work):
    wa, wb = wins["gunbird"][0], wins["s1945"][0]
    _, _, mu, sd = F.pooled_zscore(wa.feats, wb.feats)
    arrays = dict(Ts=np.array(cfg["Ts"]), Ks=np.array(cfg["Ks"]), reps=np.array(cfg["reps"]),
                  mu=mu, sd=sd)
    for s, w in (("a", wa), ("b", wb)):
        arrays[f"{s}_nsteps"] = np.array(len(w.per_step))
        arrays[f"{s}_counts"] = np.array([len(f) for f in w.per_step])
        arrays[f"{s}_flat"] = np.concatenate(w.per_step) if w.per_step else np.zeros((0, 6))
        arrays[f"{s}_dir"] = w.direction
        arrays[f"{s}_btn"] = w.buttons
    inp, out = os.path.join(work, "cost_in.npz"), os.path.join(work, "cost_out.json")
    np.savez(inp, **arrays)
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = "1"
    subprocess.run([sys.executable, os.path.abspath(__file__), "--cost-arm", inp, out],
                   env=env, check=True)
    return json.load(open(out))


def cost_metrics(cost, cfg):
    cells = cost["cells"]

    def med(K, T, key="coupling_s", dist="euclidean"):
        v = [c[key] for c in cells if c["K"] == K and c["T"] == T and c["distance"] == dist]
        return float(np.median(v))

    Ts = list(cfg["Ts"])
    y = np.log([med(K_MID, T) for T in Ts])
    x = np.log(Ts)
    slope = float(np.polyfit(x, y, 1)[0])
    Tmax = Ts[-1]
    ratio = med(max(cfg["Ks"]), Tmax) / med(min(cfg["Ks"]), Tmax)
    table = []
    for K in cfg["Ks"]:
        for T in Ts:
            table.append(dict(K=K, d=6 * K + 4, T=T, distance_s=med(K, T, "distance_s"),
                              coupling_s=med(K, T),
                              iterations=med(K, T, "iterations")))
    hung = [c for c in cells if c["distance"] == "hungarian"]
    share_e = med(K_MID, Tmax, "distance_s") / (med(K_MID, Tmax, "distance_s") + med(K_MID, Tmax))
    h = [c for c in hung if c["T"] == Tmax][0]
    share_h = h["distance_s"] / (h["distance_s"] + h["coupling_s"])
    return dict(slope=slope, ratio=ratio, table=table, hungarian=hung, share_e=share_e,
                share_h=share_h, Tmax=Tmax, repeats=cost["repeats"])


# ---------------------------------------------------------------- verdicts and records

def verdict_c2(k, lo, hi, p, ck, lm):
    if k >= 0.3 and lo >= 0.1 and p < 0.01 and ck >= 0.3 and lm >= 0.8:
        return "supports"
    if hi < 0.1 and ck >= 0.3 and lm >= 0.8:
        return "contradicts"
    return "inconclusive"


def verdict_c10(slope, ratio):
    if slope >= 1.0 and 0.5 <= ratio <= 2.0:
        return "supports"
    if slope < 0.5 or ratio < 0.33 or ratio > 3.0:
        return "contradicts"
    return "inconclusive"


def git(*a, cwd):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def record_env(exp_dir):
    repo = git("rev-parse", "--show-toplevel", cwd=exp_dir)
    sha = git("rev-parse", "HEAD", cwd=repo)
    rel = os.path.relpath(exp_dir, repo)
    outputs = {f"{rel}/results.json", f"{rel}/results.md"}
    dirty_lines = []
    for line in git("status", "--porcelain", "--untracked-files=all", cwd=repo).splitlines():
        path = line[3:]
        if path in outputs or path.startswith(f"{rel}/figures/"):
            continue
        dirty_lines.append(line)
    inputs = {p: git("rev-parse", f"HEAD:{rel}/{p}", cwd=repo)
              for p in ("src", "run.sh", "requirements.txt")}
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True,
                            capture_output=True, text=True).stdout.split()
    mac = platform.mac_ver()[0]
    env = {"python": platform.python_version(),
           "os": f"macOS {mac} {platform.machine()}" if mac else f"{platform.system()} {platform.release()} {platform.machine()}",
           "packages": freeze, "gpu": None}
    return dict(sha=sha, dirty=bool(dirty_lines), dirty_lines=dirty_lines, inputs=inputs, env=env)


def fmt(v, nd=4):
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--exp-dir")
    ap.add_argument("--runs-dir")
    ap.add_argument("--shards", default=os.path.expanduser(
        os.environ.get("GTH_SHARDS", "~/code/.supervisor/scratch/attract-capture/shards")))
    ap.add_argument("--cost-arm", nargs=2)
    args = ap.parse_args()
    if args.cost_arm:
        cost_arm(*args.cost_arm)
        return
    t_start = time.perf_counter()
    cfg = SMOKE if args.smoke else FULL
    work = os.path.join(args.runs_dir, "smoke" if args.smoke else "full")
    os.makedirs(work, exist_ok=True)
    env = None if args.smoke else record_env(args.exp_dir)

    log("inputs")
    shards, tables, provenance = load_inputs(args, cfg)
    lookups = {g: F.role_lookup(tables[g]) for g in GAMES}
    log("windows")
    wins = {}
    coverage, unmatched = {}, {}
    for g in GAMES:
        wins[g] = [F.Window(shards[g], k, cfg["window"], cfg["stride"], lookups[g])
                   for k in range(cfg["windows"])]
        roles = np.concatenate([w.roles for w in wins[g]])
        matched = np.concatenate([w.matched for w in wins[g]])
        coverage[g] = float(np.mean(roles != F.UNLABELLED)) if len(roles) else float("nan")
        unmatched[g] = float(np.mean(~matched)) if len(matched) else float("nan")
        log(f"  {g}: {len(roles)} visible sprites in sampled frames, role coverage "
            f"{coverage[g]:.4f}, unmatched velocity {unmatched[g]:.4f}")

    log("C2 arm")
    psikyo, control = run_c2(wins, cfg)
    kappas = [r["kappa"] for r in psikyo]
    k_mean = float(np.mean(kappas))
    lo, hi = gw.bootstrap_mean_ci(kappas, cfg["boot"], BOOT_SEED)
    p, _, _ = gw.permutation_p([(r["T"], r["ra"], r["rb"]) for r in psikyo], cfg["perms"],
                               PERM_SEED)
    ck = float(np.mean([r["kappa"] for r in control]))
    lm = float(min(r["labelled_mass"] for r in psikyo + control))
    log(f"  role_pairing_kappa {k_mean:.4f} [{lo:.4f}, {hi:.4f}] p {p:.4f} control {ck:.4f} "
        f"labelled_mass {lm:.4f}")

    log("C10 arm")
    cm = cost_metrics(run_cost(wins, cfg, work), cfg)
    log(f"  coupling_time_slope {cm['slope']:.3f} dim_time_ratio {cm['ratio']:.3f}")

    v2 = verdict_c2(k_mean, lo, hi, p, ck, lm)
    v10 = verdict_c10(cm["slope"], cm["ratio"])
    n_pairs, n_ctrl = len(psikyo), len(control)
    n_cpl = n_pairs + n_ctrl
    metrics = {
        "role_pairing_kappa": {"value": k_mean, "unit": "1", "n": n_pairs,
                               "ci": {"low": lo, "high": hi, "level": 0.95}},
        "role_pairing_perm_p": {"value": p, "unit": "1", "n": cfg["perms"]},
        "control_kappa": {"value": ck, "unit": "1", "n": n_ctrl},
        "labelled_mass": {"value": lm, "unit": "1", "n": n_cpl},
        "coupling_time_slope": {"value": cm["slope"], "unit": "1", "n": len(cfg["Ts"])},
        "dim_time_ratio": {"value": cm["ratio"], "unit": "1", "n": cfg["reps"]},
        "role_pairing_acc": {"value": float(np.mean([r["acc"] for r in psikyo])), "unit": "1",
                             "n": n_pairs},
        "role_pairing_chance": {"value": float(np.mean([r["chance"] for r in psikyo])),
                                "unit": "1", "n": n_pairs},
        "control_acc": {"value": float(np.mean([r["acc"] for r in control])), "unit": "1",
                        "n": n_ctrl},
        "gw_cost_psikyo": {"value": float(np.mean([r["gw_cost"] for r in psikyo])), "unit": "1",
                           "n": n_pairs},
        "gw_cost_control": {"value": float(np.mean([r["gw_cost"] for r in control])),
                            "unit": "1", "n": n_ctrl},
        "swap_mass": {"value": float(np.mean([r["swap_mass"] for r in psikyo])), "unit": "1",
                      "n": n_pairs},
        "solver_iterations_c2": {"value": float(np.median([r["iterations"] for r in psikyo + control])),
                                 "unit": "1", "n": n_cpl},
        "distance_time_share_euclidean": {"value": cm["share_e"], "unit": "1", "n": cfg["reps"]},
        "distance_time_share_hungarian": {"value": cm["share_h"], "unit": "1", "n": 1},
    }
    for g in GAMES:
        metrics[f"role_coverage_{g}"] = {"value": coverage[g], "unit": "1",
                                         "n": int(sum(len(w.roles) for w in wins[g]))}
        metrics[f"unmatched_velocity_{g}"] = {"value": unmatched[g], "unit": "1",
                                              "n": int(sum(len(w.roles) for w in wins[g]))}
    evidence2 = (f"role_pairing_kappa {k_mean:.4f} (95% CI [{lo:.4f}, {hi:.4f}], n={n_pairs}), "
                 f"role_pairing_perm_p {p:.4f}, control_kappa {ck:.4f}, labelled_mass {lm:.4f}; "
                 f"supports needs kappa >= 0.3, CI low >= 0.1, p < 0.01, control >= 0.3, "
                 f"mass >= 0.8; contradicts needs CI high < 0.1 with control >= 0.3, mass >= 0.8")
    evidence10 = (f"coupling_time_slope {cm['slope']:.3f}, dim_time_ratio {cm['ratio']:.3f}; "
                  f"supports needs slope >= 1.0 and ratio in [0.5, 2.0]; contradicts needs "
                  f"slope < 0.5 or ratio outside [0.33, 3.0]")
    seeds = sorted({100 * ARM_PSIKYO + k for k in range(cfg["windows"])}
                   | {100 * ARM_CONTROL + k for k in range(cfg["windows"])}
                   | {BOOT_SEED, PERM_SEED})
    detail = dict(
        config=cfg, provenance=provenance,
        pairs=[{k: v for k, v in r.items() if k not in ("T", "ra", "rb")} for r in psikyo + control],
        cost_table=cm["table"], hungarian=cm["hungarian"], repeats=cm["repeats"],
        verdicts={CLAIM_C2: v2, CLAIM_C10: v10})
    wall = time.perf_counter() - t_start
    json.dump(dict(detail, metrics=metrics, wall_clock_s=wall), open(os.path.join(work, "detail.json"), "w"),
              indent=1)
    log(f"verdicts: C2 {v2}, C10 {v10}; wall {wall:.1f}s")
    if args.smoke:
        return
    res = {
        "schema": 1, "experiment": EXP_ID, "date": time.strftime("%Y-%m-%d"),
        "commits": [{"repo": "research", "sha": env["sha"], "dirty": env["dirty"]}],
        "inputs": env["inputs"], "exploratory": env["dirty"],
        "tests": [CLAIM_C2, CLAIM_C10],
        "verdicts": {CLAIM_C2: {"verdict": v2 if not env["dirty"] else "inconclusive",
                                "evidence": evidence2},
                     CLAIM_C10: {"verdict": v10 if not env["dirty"] else "inconclusive",
                                 "evidence": evidence10}},
        "metrics": metrics, "seeds": seeds, "wall_clock_s": round(wall, 1), "env": env["env"],
    }
    if env["dirty"]:
        log("tree is dirty: results are exploratory", env["dirty_lines"])
    json.dump(res, open(os.path.join(args.exp_dir, "results.json"), "w"), indent=2)
    write_results_md(args.exp_dir, res, detail, cm)


def write_results_md(exp_dir, res, detail, cm):
    m = res["metrics"]
    L = []
    L.append("# Gromov-Wasserstein couplings between gunbird and s1945 sprite trajectories: results\n")
    L.append(f"Experiment `{EXP_ID}`, run on {res['date']} at research `{res['commits'][0]['sha'][:7]}` "
             f"(code id `inputs.src` `{res['inputs']['src'][:7]}`). Plan: [plan.md](plan.md). "
             f"Machine-readable results: [results.json](results.json).\n")
    L.append("## Verdicts\n")
    L.append("| Claim | Verdict | Evidence |\n|---|---|---|")
    for c in res["tests"]:
        L.append(f"| {c} | {res['verdicts'][c]['verdict']} | {res['verdicts'][c]['evidence']} |")
    L.append("\n## Metrics\n")
    L.append("| Metric | Value | Unit | n | CI |\n|---|---|---|---|---|")
    for k, v in m.items():
        ci = f"[{v['ci']['low']:.4f}, {v['ci']['high']:.4f}] at {v['ci']['level']}" if "ci" in v else ""
        L.append(f"| {k} | {v['value']:.4f} | {v['unit']} | {v['n']} | {ci} |")
    L.append("\nPer window pair (C2 arm):\n")
    L.append("| Pair | kappa | accuracy | chance | labelled mass | swap mass | GW cost | iterations |\n"
             "|---|---|---|---|---|---|---|---|")
    for r in detail["pairs"]:
        L.append(f"| {r['name']} | {r['kappa']:.4f} | {r['acc']:.4f} | {r['chance']:.4f} | "
                 f"{r['labelled_mass']:.4f} | {r['swap_mass']:.4f} | {r['gw_cost']:.5f} | {r['iterations']} |")
    L.append("\nCost arm (Euclidean, median seconds of the repetitions):\n")
    L.append("| K | d | T | distance s | coupling s | iterations |\n|---|---|---|---|---|---|")
    for r in cm["table"]:
        L.append(f"| {r['K']} | {r['d']} | {r['T']} | {r['distance_s']:.4f} | {r['coupling_s']:.4f} | "
                 f"{r['iterations']:.0f} |")
    L.append("\nCost arm (Hungarian set distance, K = 16, one repetition):\n")
    L.append("| T | distance s | coupling s | iterations |\n|---|---|---|---|")
    for r in cm["hungarian"]:
        L.append(f"| {r['T']} | {r['distance_s']:.3f} | {r['coupling_s']:.3f} | {r['iterations']} |")
    rep = ", ".join(f"{k} {v}" for k, v in sorted(cm["repeats"].items()))
    L.append(f"\nRepeated state-action vectors at T = 1,000 (A6, counted, not removed): {rep}.\n")
    for sec in ("Checks", "Deviations from the plan", "Figures", "Reproduce", "Notes"):
        L.append(f"## {sec}\n\n- (written after the run)\n")
    open(os.path.join(exp_dir, "results.md"), "w").write("\n".join(L))


if __name__ == "__main__":
    main()
