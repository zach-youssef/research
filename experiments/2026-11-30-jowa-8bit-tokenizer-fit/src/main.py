"""The experiment's driver (its own venv), started by run.sh from the checkout's root.

    python src/launch.py main --mode full|smoke|sheets

Steps (plan.md, "Run"): the input hashes; the checks; the load check (harness Seaquest frames,
then the tokenizer on noise and on them; exit 3 on failure); the harness path per game; the
upstream path per Atari game; prep (the variants, the resize guard, exit 4 on a mismatch, the
pixel check); reconstruction per item; aggregation. Every stage writes per game or per item
as it finishes, so a rerun resumes. Each subprocess runs under the memory guard, which samples
the process tree's RSS every 2 s and kills it above 6 GB.

`smoke`: under runs/<id>/smoke/ only. With the setup, ROMs, cores and weights present:
Seaquest (both paths, 16 frames) and Zanac (16 frames), the real tokenizer. Without them (CI):
synthetic frames and the stand-in tokenizer. Either way it then exercises the failure paths.
`sheets`: 16 harness frames of every game into runs/<id>/sheets/ and their contact sheets,
for choosing the crop boxes (src/crops.py) before the full run.

Environment from run.sh: EXP_GPY (gthbaselines' python, or empty), EXP_ALE_PY (the ale-py
venv's python), GTH_ROM_DIR, GTH_ALE_CORE, GTH_CORE_DIR, GTH_SHOOTER_ROMS, GTH_HARNESS_GAMES,
EXP_T0, EXP_ENV_JSON.
"""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import psutil

import config as C

LIB = "lib"
LAUNCH = os.path.join(C.SRC, "launch.py")
EPY = sys.executable
GUARD_EXIT = "memory guard"

# SHA-256 of the cores (plan.md, "Cores"); run.sh refuses others through these.
CORES = {
    "ale": ("GTH_ALE_CORE", None,
            "d77c9e9c0ee24d58c8e9b358febec42c247c87dc175a9b80207485a772a649b4"),
    "fceumm": ("GTH_CORE_DIR", "fceumm_libretro.dylib",
               "ba23d4c3ca9e4127f88de83012e80728dad712463961c54f6f538c3dcdb7cab5"),
    "mednafen_pce_fast": ("GTH_CORE_DIR", "mednafen_pce_fast_libretro.dylib",
                          "5a704965a6340fe6658f1ffe99e2df937dd5f8a363aa18113f061260ab6829d3"),
    "genesis_plus_gx": ("GTH_CORE_DIR", "genesis_plus_gx_libretro.dylib",
                        "06388d4f36371c1891bae46fb31e5da3b5f0a8c4cf7329408a6d6e5304b64f37"),
}
PLATFORM_CORE = {"nes": "fceumm", "pce": "mednafen_pce_fast", "genesis": "genesis_plus_gx"}


def say(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def env(name):
    return os.environ.get(name) or ""


# ---- hashes -------------------------------------------------------------------------------

def file_hash(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_hash(path, algo, want, what):
    if not path or not os.path.isfile(path):
        raise SystemExit("%s: %s is missing" % (what, path or "(not set)"))
    got = file_hash(path, algo)
    if got != want:
        raise SystemExit("%s: %s has %s %s, not the pinned %s" % (what, path, algo, got, want))
    return got


def core_path(name):
    var, fname, _ = CORES[name]
    return env(var) if fname is None else os.path.join(env(var), fname)


def game_core(game):
    return "ale" if game in C.ATARI else PLATFORM_CORE[C.SHOOTERS[game][1]]


def games_dir(game):
    return C.STUB_GAMES if game in ("gradius", "thunder_force_iii") else env("GTH_HARNESS_GAMES")


def rom_dir(game):
    return env("GTH_ROM_DIR") if game in C.ATARI else env("GTH_SHOOTER_ROMS")


def content(game):
    """(file, sha1) from the game's entry (the harness's, or the stub in src/games/)."""
    path = os.path.join(games_dir(game), C.harness_id(game), "game.toml")
    fields, inside = {}, False
    for line in open(path, encoding="utf-8"):
        s = line.strip()
        if s.startswith("["):
            inside = s == "[content]"
        elif inside and "=" in s:
            k, v = s.split("=", 1)
            fields[k.strip()] = v.split("#")[0].strip().strip('"')
    return fields["file"], fields["sha1"]


def verify_inputs(games):
    for name in sorted({game_core(g) for g in games}):
        verify_hash(core_path(name), "sha256", CORES[name][2], "core " + name)
    for g in games:
        f, sha1 = content(g)
        verify_hash(os.path.join(rom_dir(g), f), "sha1", sha1, "ROM of " + g)
    say("inputs: %d core(s) and %d ROM(s) match their pins" % (
        len({game_core(g) for g in games}), len(games)))


# ---- the memory guard ---------------------------------------------------------------------

def tree_rss(proc):
    total = 0
    for p in [proc] + proc.children(recursive=True):
        try:
            total += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


def guarded(name, cmd, log, cap_gb=C.MEM_CAP_GB, interval=2.0):
    """Runs `cmd` with output to `log` under the memory guard: (exit status, peak GiB).
    Above `cap_gb` the process group is killed and SystemExit raised."""
    say("%s (log %s)" % (name, log))
    t = time.time()
    with open(log, "w", encoding="utf-8") as f:
        child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        proc = psutil.Process(child.pid)
        peak, killed = 0, False
        while child.poll() is None:
            try:
                peak = max(peak, tree_rss(proc))
            except psutil.NoSuchProcess:
                pass
            if peak > cap_gb * 2**30:
                os.killpg(child.pid, signal.SIGKILL)
                killed = True
                break
            time.sleep(interval)
        status = child.wait()
    gb = peak / 2**30
    tail = open(log, encoding="utf-8", errors="replace").read().strip().splitlines()[-1:]
    say("%s: exit %d, %.0f s, peak RSS %.2f GiB; %s" % (name, status, time.time() - t, gb,
                                                       " / ".join(tail)))
    if killed:
        raise SystemExit("%s: %s: peak RSS passed the %g GB cap; killed (log %s)"
                         % (GUARD_EXIT, name, cap_gb, log))
    return status, gb


class Stages:
    """One run's directories, its logs, and the peaks it records (peaks.json)."""

    def __init__(self, root, gpy, tokenizer):
        self.root, self.gpy, self.tokenizer = root, gpy, tokenizer
        self.logs = os.path.join(root, "logs")
        for d in ("logs", "frames", "upstream", "items", "recon"):
            os.makedirs(os.path.join(root, d), exist_ok=True)
        pk = os.path.join(root, "peaks.json")
        self.peaks = json.load(open(pk, encoding="utf-8")) if os.path.exists(pk) else {}

    def path(self, *p):
        return os.path.join(self.root, *p)

    def cmd(self, py, module, *args, lib=False):
        return [py, "-I", "-B", "-X", "utf8", LAUNCH] + (["--lib", LIB] if lib else []) \
            + [module] + [str(a) for a in args]

    def step(self, name, cmd, ok=(0,)):
        status, gb = guarded(name, cmd, os.path.join(self.logs, name.replace(" ", "-") + ".log"))
        self.peaks[name] = round(gb, 3)
        with open(self.path("peaks.json"), "w", encoding="utf-8") as f:
            json.dump(self.peaks, f, indent=1)
        if status not in ok:
            raise SystemExit("%s failed (exit %d); see %s" % (name, status, self.logs))
        return status

    def harness(self, game, n):
        self.step("harness " + game, self.cmd(
            self.gpy, "harness", "--game", game, "--out", self.path("frames"), "--n", n,
            "--rom-dir", rom_dir(game), "--core", core_path(game_core(game)),
            "--data", self.path("data")))

    def upstream(self, game, n):
        self.step("upstream " + game, self.cmd(
            env("EXP_ALE_PY"), "upstream", "--game", game, "--rom-dir", env("GTH_ROM_DIR"),
            "--out", self.path("upstream"), "--n", n))

    def prep(self, games=None, stage="all", py=None, frames=None, ok=(0,)):
        args = ["--frames", frames or self.path("frames"), "--upstream", self.path("upstream"),
                "--items", self.path("items"), "--report", self.path("prep.json"),
                "--stage", stage]
        if games:
            args += ["--games", ",".join(games)]
        return self.step("prep " + stage, self.cmd(py or self.gpy or EPY, "prep", *args), ok)

    def recon(self, stage="all", tokenizer=None, items=None, out=None, limit=None, ok=(0,)):
        tok = tokenizer or self.tokenizer
        args = ["--items", items or self.path("items"), "--out", out or self.path("recon"),
                "--tokenizer", tok, "--stage", stage]
        if limit is not None:
            args += ["--limit", limit]
        py = self.gpy if tok == "real" else EPY
        name = "recon %s%s" % (stage, "" if tok == self.tokenizer else " " + tok)
        return self.step(name, self.cmd(py, "recon", *args, lib=tok == "real"), ok)

    def aggregate(self, full):
        out_json = os.path.join(C.EXP_DIR, "results.json") if full else self.path("results.json")
        figs = os.path.join(C.EXP_DIR, "figures") if full else self.path("figures")
        args = ["--run", self.root, "--out-json", out_json, "--tables", self.path("tables.md"),
                "--figures", figs] + (["--full"] if full else [])
        self.step("aggregate", self.cmd(EPY, "aggregate", *args))

    def load_check(self):
        self.prep(stage="load")
        self.recon(stage="load")


# ---- checks -------------------------------------------------------------------------------

def run_checks():
    from checks import test_ratio, test_sampling, test_upstream_preprocess, test_variants
    for m in (test_ratio, test_variants, test_sampling, test_upstream_preprocess):
        m.main()


def expect_failure(name, fn, check):
    """Runs a failure path: `fn` must fail and `check(error)` must hold."""
    try:
        fn()
    except SystemExit as e:
        if check(str(e)):
            say("failure path %s: ok (%s)" % (name, str(e).splitlines()[0][:110]))
            return
        raise SystemExit("failure path %s: failed for the wrong reason: %s" % (name, e))
    raise SystemExit("failure path %s: did not fail" % name)


SMOKE_STITCH_N = 128


def check_stitched(st, game):
    """The real smoke's harness game ran 2+ episodes, each cut before its terminal frame, and
    stitched into increasing steps."""
    meta = json.load(open(st.path("frames", game + ".json"), encoding="utf-8"))
    d = np.load(st.path("frames", game + ".npz"))
    eps = meta["episodes"]
    if len(eps) < 2 or any(e["terminal_frame"] is None for e in eps[:-1]):
        raise SystemExit("smoke: %s didn't reach game over (%s)" % (game, eps))
    if not (np.diff(d["steps"]) > 0).all() or len(set(d["episode"].tolist())) < 2:
        raise SystemExit("smoke: %s's stitched samples aren't increasing or span one episode" % game)
    for e in eps:
        if e["terminal_frame"] is not None:
            kept = d["episode_frame"][d["episode"] == e["seed"]]
            if (kept >= e["terminal_frame"]).any():
                raise SystemExit("smoke: %s seed %s kept a sample past its terminal" % (game, e["seed"]))
    say("stitch: %s %d episodes (seed: steps, terminal frame) %s; %d samples from %d episodes, "
        "steps increasing" % (game, len(eps), [(e["seed"], e["length_steps"], e["terminal_frame"])
                                               for e in eps], meta["n"], len(set(d["episode"].tolist()))))


def failure_paths(st):
    """The smoke's failure paths (plan.md, "Smoke"), on the smoke's own items."""
    fp = st.path("failpaths")
    os.makedirs(fp, exist_ok=True)
    # 1. the guard trip: a forced 1 MB cap on a process that holds 64 MB.
    hog = [EPY, "-I", "-c", "import time; b = bytearray(64 << 20); time.sleep(5)"]
    expect_failure("guard trip", lambda: guarded("hog", hog, os.path.join(fp, "hog.log"),
                                                 cap_gb=1 / 1024, interval=0.2),
                   lambda e: e.startswith(GUARD_EXIT))
    # 2. a failed load check: the broken stand-in decodes every frame to its mean (ratio 1).
    lc = os.path.join(fp, "load-recon")
    shutil.rmtree(lc, ignore_errors=True)
    status = st.recon(stage="load", tokenizer="broken", out=lc, ok=(3,))
    say("failure path failed load check: ok (exit %d)" % status)
    # 3. a resize mismatch: a full-frame-box export that no longer gives A's pixels.
    bad = os.path.join(fp, "frames")
    os.makedirs(bad, exist_ok=True)
    shutil.copy(st.path("frames", "seaquest.npz"), bad)
    meta = json.load(open(st.path("frames", "seaquest.json"), encoding="utf-8"))
    meta["resize_maxdiff"] = 1
    with open(os.path.join(bad, "seaquest.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    saved = st.path("prep.json")
    keep = open(saved, encoding="utf-8").read()
    status = st.prep(games=["seaquest"], frames=bad, py=EPY, ok=(4,))
    with open(saved, "w", encoding="utf-8") as f:
        f.write(keep)
    st.prep(games=["seaquest", "zanac"])  # the good items back
    say("failure path resize mismatch: ok (exit %d)" % status)
    # 4. a missing ROM and a core with the wrong hash.
    fake = os.path.join(fp, "core.dylib")
    with open(fake, "wb") as f:
        f.write(b"not the pinned core")
    expect_failure("wrong core hash", lambda: verify_hash(fake, "sha256", CORES["ale"][2], "core ale"),
                   lambda e: "not the pinned" in e)
    expect_failure("missing ROM", lambda: verify_hash(os.path.join(fp, "seaquest.bin"), "sha1",
                                                      "0" * 40, "ROM of seaquest"),
                   lambda e: "is missing" in e)
    # 5. a resumed half-finished recon/: one item done, a stale temp file, then the rest.
    rd = os.path.join(fp, "recon")
    shutil.rmtree(rd, ignore_errors=True)
    st.recon(out=rd, limit=1)
    done = sorted(f for f in os.listdir(rd) if f.endswith(".json"))
    first = os.path.join(rd, done[0])
    stamp = os.stat(first).st_mtime_ns
    open(os.path.join(rd, "stale.json.tmp"), "w").write("{")
    st.recon(out=rd)
    items = sorted(f[:-4] for f in os.listdir(st.path("items")) if f.endswith(".npy"))
    got = sorted(f[:-5] for f in os.listdir(rd) if f.endswith(".json"))
    if got != items or os.stat(first).st_mtime_ns != stamp:
        raise SystemExit("failure path resumed recon/: %d of %d items, first rewritten: %s"
                         % (len(got), len(items), os.stat(first).st_mtime_ns != stamp))
    say("failure path resumed recon/: ok (%s kept, %d items in all)" % (done[0], len(got)))


# ---- modes --------------------------------------------------------------------------------

def have_setup():
    gpy = env("EXP_GPY")
    need = [gpy, env("EXP_ALE_PY"), env("GTH_ROM_DIR"), env("GTH_ALE_CORE"), env("GTH_CORE_DIR"),
            env("GTH_SHOOTER_ROMS"), env("GTH_HARNESS_GAMES")]
    return all(need) and os.path.isfile(os.path.join(C.RUNS, "weights", "tokenizer.pt"))


def fresh(root):
    if os.path.exists(root):
        shutil.rmtree(root)
    os.makedirs(os.path.join(root, "data", "system"))


def smoke():
    root = os.path.join(C.RUNS, "smoke")
    fresh(root)
    t = time.time()
    run_checks()
    games = ["seaquest", "zanac"]
    if have_setup():
        st = Stages(root, env("EXP_GPY"), "real")
        verify_inputs(games)
        # 128 targets reach step 1,024: past a random-play Seaquest game over, so the terminal
        # cut and the back-to-back stitching run here before the full run (review round 1).
        st.harness("seaquest", SMOKE_STITCH_N)
        check_stitched(st, "seaquest")
        st.load_check()
        st.upstream("seaquest", 16)
        st.harness("zanac", 16)
    else:
        say("smoke: no gthbaselines setup, ROMs, cores or weights (CI): synthetic frames and the "
            "pool-and-upsample stand-in tokenizer; skipped the harness, upstream and real-tokenizer "
            "stages")
        import synth
        st = Stages(root, "", "standin")
        synth.build(st.path("frames"), st.path("upstream"), games, 16)
        st.load_check()
    st.prep(games=games)
    st.recon()
    st.aggregate(full=False)
    failure_paths(st)
    say("smoke: ok in %.0f s; %s, figures in %s" % (time.time() - t, st.path("tables.md"),
                                                   st.path("figures")))
    return 0


def sheets():
    root = os.path.join(C.RUNS, "sheets")
    if not have_setup():
        raise SystemExit("sheets needs the setup, ROMs and cores")
    os.makedirs(os.path.join(root, "data", "system"), exist_ok=True)
    st = Stages(root, env("EXP_GPY"), "real")
    verify_inputs(C.games())
    import aggregate
    for g in C.games():
        st.harness(g, 16)
        aggregate.contact_sheet(np.load(st.path("frames", g + ".npz"))["native"], C.CROPS[g],
                                st.path("frames-%s.png" % g))
    say("sheets: %s/frames-*.png" % root)
    return 0


def full():
    if not have_setup():
        raise SystemExit("the full run needs gthbaselines' setup, the ale-py venv, the ROMs, the "
                         "cores and the tokenizer weights")
    root = C.RUNS
    os.makedirs(os.path.join(root, "data", "system"), exist_ok=True)
    st = Stages(root, env("EXP_GPY"), "real")
    verify_inputs(C.games())
    run_checks()
    st.harness("seaquest", C.N_FRAMES)
    st.load_check()
    for g in C.games():
        st.harness(g, C.N_FRAMES)
    for g in C.ATARI:
        st.upstream(g, C.N_FRAMES)
    st.prep()
    st.recon()
    st.aggregate(full=True)
    say("full run: done; results.json and %s" % st.path("tables.md"))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("full", "smoke", "sheets"), required=True)
    a = ap.parse_args()
    return {"full": full, "smoke": smoke, "sheets": sheets}[a.mode]()


if __name__ == "__main__":
    sys.exit(main())
