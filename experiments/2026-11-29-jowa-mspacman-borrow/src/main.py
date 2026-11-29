"""The experiment's driver (its own venv), started by run.sh from the checkout's root.

    python src/launch.py main --mode full|smoke

Steps (plan.md, "Running"): the checks; in the full run the load gate; the four arms, one at a
time, each a gthbaselines-venv process under the memory guard; the MsPacman reconstruction
ratio; the aggregation. The guard samples the process tree's RSS every 2 s and kills it at
6 GB (the Mac's cap). Environment from run.sh: EXP_GPY (gthbaselines' python, or empty when
setup is absent), GTH_ROM_DIR, GTH_ALE_CORE, EXP_T0 (run.sh's start, epoch seconds),
EXP_ENV_JSON (the env record), EXP_DEVICE (the full run's device).
"""

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time

import psutil

import aggregate
from checks import check_bootstrap, check_masks, check_random
from config import (ARMS, EVAL_DIR, EXP_DIR, GATE_GAME, MEM_CAP_GB, PROTOCOL_FILE, RUNS)

LIB = "lib"
LAUNCH = EXP_DIR + "/src/launch.py"


def say(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def tree_rss(proc):
    total = 0
    for p in [proc] + proc.children(recursive=True):
        try:
            total += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


def guarded(name, cmd, log):
    """Runs `cmd` with output to `log`, under the memory guard: (exit status, peak GB)."""
    say("%s: %s (log %s)" % (name, " ".join(cmd[8:]), log))
    t = time.time()
    with open(log, "w", encoding="utf-8") as f:
        child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        proc = psutil.Process(child.pid)
        peak = 0
        killed = False
        while child.poll() is None:
            try:
                peak = max(peak, tree_rss(proc))
            except psutil.NoSuchProcess:
                pass
            if peak > MEM_CAP_GB * 2**30:
                os.killpg(child.pid, signal.SIGKILL)
                killed = True
                break
            time.sleep(2)
        status = child.wait()
    gb = peak / 2**30
    tail = open(log, encoding="utf-8", errors="replace").read().strip().splitlines()[-2:]
    say("%s: exit %d, %.0f s, peak RSS %.2f GB; %s" % (name, status, time.time() - t, gb,
                                                       " / ".join(tail)))
    if killed:
        raise SystemExit("%s: peak RSS passed the %.0f GB cap; killed (log %s)" % (name, MEM_CAP_GB, log))
    return status, gb


def gpy_cmd(gpy, module, *args):
    return [gpy, "-I", "-B", "-X", "utf8", LAUNCH, "--lib", LIB, module] + list(args)


def run_checks(gpy, smoke_protocol=None):
    check_masks.main()
    check_random.main()
    check_bootstrap.main()
    if gpy:
        args = ["--check"] + (["--smoke-out", smoke_protocol] if smoke_protocol else [])
        subprocess.run(gpy_cmd(gpy, "protocols", *args), check=True)
    else:
        say("check_protocol: skipped (no gthbaselines setup, so no gtharness)")


def play_arms(gpy, protocol, eval_dir, logs, size, device, rom_dir, core):
    peaks = {}
    for arm in ARMS:
        out = os.path.join(eval_dir, arm)
        if os.path.exists(out):
            shutil.rmtree(out)  # committed outputs: git restore brings them back
        args = ["--arm", arm, "--protocol", protocol, "--out", out, "--size", size,
                "--device", "cpu" if arm == "random_full18" else device, "--rom-dir", rom_dir,
                "--core-path", core, "--action-log", os.path.join(logs, arm + ".actions")]
        if arm == "random_full18":
            args += ["--capture", os.path.join(logs, "ms_pacman_frames.npy")]
        status, peaks[arm] = guarded("arm " + arm, gpy_cmd(gpy, "arm", *args),
                                     os.path.join(logs, arm + ".log"))
        if status != 0:
            raise SystemExit("arm %s failed (exit %d)" % (arm, status))
    return peaks


def load_arms(eval_dir, logs):
    return {a: aggregate.load_arm(os.path.join(eval_dir, a), os.path.join(logs, a + ".actions"))
            for a in ARMS}


def smoke(gpy, rom_dir, core):
    out = RUNS + "/smoke"
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    have = gpy and rom_dir and core and os.path.isdir(rom_dir) and os.path.isfile(core) \
        and os.path.isfile(RUNS + "/weights/JOWA_40M.pt")
    protocol = out + "/protocol.toml"
    if gpy:
        subprocess.run(gpy_cmd(gpy, "protocols", "--smoke-out", protocol), check=True)
    run_checks(gpy, protocol if gpy else None)
    if not have:
        say("smoke: skipped the four arms (needs gthbaselines' setup, GTH_ROM_DIR, GTH_ALE_CORE"
            " and JOWA_40M.pt); aggregating synthetic episodes instead")
        analysis = aggregate.analyse(aggregate.synthetic_arms())
        with open(out + "/tables.md", "w", encoding="utf-8") as f:
            f.write(aggregate.tables_md(analysis, {}))
        say("smoke: ok (synthetic); tables in %s/tables.md" % out)
        return 0
    logs = out + "/logs"
    os.makedirs(logs)
    peaks = play_arms(gpy, protocol, out + "/eval", logs, "JOWA_40M", "cpu", rom_dir, core)
    arms = load_arms(out + "/eval", logs)
    analysis = aggregate.analyse(arms)
    with open(out + "/results.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": analysis["metrics"], "rules": analysis["rules"],
                   "peak_rss_gb": peaks}, f, indent=1, sort_keys=True)
    with open(out + "/tables.md", "w", encoding="utf-8") as f:
        f.write(aggregate.tables_md(analysis, {}))
    say("smoke: ok; peak RSS %s GB; %s/results.json" % (
        ", ".join("%s %.2f" % kv for kv in peaks.items()), out))
    return 0


def gate_frames(gpy, rom_dir, core, logs):
    """64 atari-seaquest frames, played by atari_random under the gate protocol (runs/)."""
    gdir = RUNS + "/gate"
    if os.path.exists(gdir):
        shutil.rmtree(gdir)
    os.makedirs(gdir)
    protocol = gdir + "/protocol.toml"
    subprocess.run(gpy_cmd(gpy, "protocols", "--gate-out", protocol), check=True)
    frames = gdir + "/seaquest_frames.npy"
    status, peak = guarded("gate frames (%s)" % GATE_GAME, gpy_cmd(
        gpy, "arm", "--arm", "random_full18", "--protocol", protocol, "--out", gdir + "/eval",
        "--size", "JOWA_150M", "--device", "cpu", "--rom-dir", rom_dir, "--core-path", core,
        "--action-log", gdir + "/actions", "--capture", frames), os.path.join(logs, "gate-frames.log"))
    if status != 0:
        raise SystemExit("the gate's frame run failed")
    return frames, peak


def full(gpy, rom_dir, core, device):
    t0 = float(os.environ.get("EXP_T0") or time.time())
    if not (gpy and rom_dir and core):
        raise SystemExit("the full run needs gthbaselines' setup, GTH_ROM_DIR and GTH_ALE_CORE")
    logs = RUNS + "/logs"
    os.makedirs(logs, exist_ok=True)
    run_checks(gpy)
    peaks = {}
    frames, peaks["gate_frames"] = gate_frames(gpy, rom_dir, core, logs)
    gate_json = RUNS + "/gate/gate.json"
    status, peaks["gate"] = guarded("load gate", gpy_cmd(
        gpy, "gate", "--stage", "gate", "--frames", frames, "--size", "JOWA_150M", "--device",
        device, "--out", gate_json), os.path.join(logs, "gate.log"))
    if status != 0:
        raise SystemExit("the load gate failed (exit %d; %s): the run stops" % (status, gate_json))
    peaks.update(play_arms(gpy, PROTOCOL_FILE, EVAL_DIR, logs, "JOWA_150M", device, rom_dir, core))
    mp_json = RUNS + "/gate/ms_pacman.json"
    status, peaks["recon_ms_pacman"] = guarded("recon ms_pacman", gpy_cmd(
        gpy, "gate", "--stage", "mspacman", "--frames", os.path.join(logs, "ms_pacman_frames.npy"),
        "--size", "JOWA_150M", "--device", device, "--out", mp_json),
        os.path.join(logs, "recon-ms-pacman.log"))
    if status != 0:
        raise SystemExit("the MsPacman reconstruction failed")
    write_results(gpy, logs, gate_json, mp_json, peaks, time.time() - t0)
    return 0


def write_results(gpy, logs, gate_json, mp_json, peaks, wall):
    """results.json in the experiment, and runs/<id>/tables.md for results.md."""
    arms = load_arms(EVAL_DIR, logs)
    analysis = aggregate.analyse(arms)
    gate = json.load(open(gate_json, encoding="utf-8"))
    mp = json.load(open(mp_json, encoding="utf-8"))
    m = analysis["metrics"]
    m["recon_ratio_seaquest"] = {"value": gate["recon_seaquest"]["ratio"], "unit": "1",
                                 "n": gate["recon_seaquest"]["frames"]}
    m["recon_ratio_noise"] = {"value": gate["recon_noise"]["ratio"], "unit": "1",
                              "n": gate["recon_noise"]["frames"]}
    m["recon_ratio_ms_pacman"] = {"value": mp["recon_ms_pacman"]["ratio"], "unit": "1",
                                  "n": mp["recon_ms_pacman"]["frames"]}
    m["peak_rss_gb"] = {"value": max(peaks.values()), "unit": "GiB", "n": len(peaks)}
    env = json.loads(os.environ["EXP_ENV_JSON"])
    date = time.strftime("%Y-%m-%d")
    r = aggregate.results_json(arms, analysis, date=date, wall_clock_s=round(wall, 1), env=env)
    with open(EXP_DIR + "/results.json", "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1, sort_keys=False)
        f.write("\n")
    emb = []
    for tname, t in gate["embedding"]["tables"].items():
        emb.append("- %s table: pretraining rows' L2 norm %.3f (%.3f-%.3f); rows of the 45 games "
                   "never pretrained on, mean %.3f" % (tname, t["pretraining_norm_mean"],
                                                       t["pretraining_norm_min"],
                                                       t["pretraining_norm_max"],
                                                       t["untrained_rows_norm_mean"]))
        for g, row in t["rows"].items():
            emb.append("  - %s: norm %.3f, nearest pretraining row %s (cosine %.3f)%s" % (
                g, row["norm"], row["nearest_pretraining"], row["nearest_cosine"],
                ", a pretraining game" if row["pretrained"] else ""))
    extra = {
        "Tokenizer reconstruction (MSE / pixel variance, mean over frames)": [
            "- `recon_ratio_seaquest` (load gate, < %g): %.4f over %d frames (%d flat left out)" % (
                gate["gate_max"], gate["recon_seaquest"]["ratio"], gate["recon_seaquest"]["frames"],
                gate["recon_seaquest"]["flat_frames"]),
            "- uniform noise (load gate, > %g): %.4f" % (gate["noise_min"], gate["recon_noise"]["ratio"]),
            "- `recon_ratio_ms_pacman` (arm R's first episode): %.4f over %d frames (%d flat left "
            "out; per-frame range %.4f-%.4f)" % (
                mp["recon_ms_pacman"]["ratio"], mp["recon_ms_pacman"]["frames"],
                mp["recon_ms_pacman"]["flat_frames"], mp["recon_ms_pacman"]["ratio_min"],
                mp["recon_ms_pacman"]["ratio_max"])],
        "Task embedding rows (JOWA-150M)": emb,
        "Peak RSS (GiB, process tree, sampled every 2 s)": [
            "- " + ", ".join("%s %.2f" % kv for kv in peaks.items())],
    }
    with open(RUNS + "/tables.md", "w", encoding="utf-8") as f:
        f.write(aggregate.tables_md(analysis, extra))
    for rl in analysis["rules"]:
        say("%s: %s %.1f [%.1f, %.1f] -> %s" % (rl["rule"], rl["metric"], rl["value"], rl["low"],
                                                rl["high"], rl["outcome"]))
    say("wrote %s/results.json and %s/tables.md (wall %.0f s)" % (EXP_DIR, RUNS, wall))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("full", "smoke"), required=True)
    a = ap.parse_args()
    gpy = os.environ.get("EXP_GPY") or ""
    rom_dir = os.environ.get("GTH_ROM_DIR") or ""
    core = os.environ.get("GTH_ALE_CORE") or ""
    say("python %s on %s" % (platform.python_version(), platform.platform()))
    if a.mode == "smoke":
        return smoke(gpy, rom_dir, core)
    return full(gpy, rom_dir, core, os.environ.get("EXP_DEVICE", "mps"))


if __name__ == "__main__":
    sys.exit(main())
