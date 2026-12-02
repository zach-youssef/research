"""The L-family model server on TheaterPC: profiles, start/stop through the launcher, the tunnel,
health, and the deployment checks (model file sha256, llama.cpp build, ``/props``).

The server is ``src/pc/serve.ps1`` (copied into the launcher job's folder with ``--file``), run
as a resumable launcher job (docs/pc-launcher.md), so a PC reboot restarts it and the runner's
``wait_healthy`` picks the run up again. Every server setting is a profile field passed
explicitly on the command line; the command is recorded in ``results.json`` ``env``.

Profiles (W3's measured setting, ``decisions/winpc.md``; the D6 user decisions):
- ``np4``: Qwen3.6-35B-A3B, 4 slots in a 64K unified KV pool (32K per slot), 29 expert layers
  on the CPU, the 2,048-token thinking budget with the budget message (D6-THINK a). The full
  run's default.
- ``np4-nomsg``: the same without the budget message, for the pilot's D6-THINK A/B only.
- ``np3``: 3 slots (D6-FALLBACK a: tried before the 9B when a slot decodes below 15 tok/s).
- ``9b``: the plan's fallback model, Qwen3.5-9B, fully on the GPU.
- ``lv``: the 35B with its vision projector (mmproj, 0.9 GB) for the Lv probe. W3 left only
  300-650 MB of VRAM free at ``np4``, so ``lv`` runs one slot in a 16K pool with more expert
  layers on the CPU (a deviation from one shared server setting, for VRAM; the live check
  measures it).

The runner reaches the server at ``127.0.0.1:8080`` through ``ssh -N -L 8080:127.0.0.1:8080
<host>`` (``Tunnel``); the server binds 127.0.0.1 on the PC (D6-D a).
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

PORT = 8080
BASE_URL = "http://127.0.0.1:%d" % PORT
PC_ROOT = "D:\\research\\llm"          # the plan's PC setup (W3); nothing of the repo's there
LLAMA_BUILD = "b12843"
LLAMA_COMMIT = "918fe468dbaae80bcdaf975c1b368023f2578ead"

MODELS = {
    "35b": "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
    "9b": "Qwen3.5-9B-Q4_K_M.gguf",
    "mmproj": "Qwen3.6-35B-A3B-mmproj-F16.gguf",
}
SHA256 = {
    "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf":
        "ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61",
    "Qwen3.5-9B-Q4_K_M.gguf":
        "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
    "Qwen3.6-35B-A3B-mmproj-F16.gguf":
        "8971ee4f331ff0a4c609374f32984b3d4e6dc086c0aa35f1d637fad1829e887f",
}
"""The files W3 downloaded and hashed (D6-A b). The pilot and the full run both refuse a file
whose sha256 differs, so the full run uses the pilot's files."""

BUDGET_MESSAGE = "Thinking budget reached. Stop thinking and answer now with the JSON object."
"""D6-THINK a: the line llama-server inserts when the 2,048-token thinking budget runs out.
serve.ps1 holds the same text (``-BudgetMessage on``), so no argument with spaces crosses the
launcher; ``checks/check_runner`` asserts the two agree."""


@dataclass(frozen=True)
class Profile:
    name: str
    model: str            # MODELS key
    parallel: int
    ctx: int
    kv_per_slot: int
    n_cpu_moe: int        # 0: every layer on the GPU
    reasoning_budget: int
    budget_message: bool
    mmproj: bool

    @property
    def model_file(self) -> str:
        return MODELS[self.model]

    def files(self) -> List[str]:
        return [self.model_file] + ([MODELS["mmproj"]] if self.mmproj else [])

    def serve_args(self) -> List[str]:
        """serve.ps1's arguments (every one explicit)."""
        return ["-Root", PC_ROOT, "-Build", LLAMA_BUILD, "-ModelFile", self.model_file,
                "-MmProjFile", MODELS["mmproj"] if self.mmproj else "none",
                "-NCpuMoe", str(self.n_cpu_moe), "-Ctx", str(self.ctx),
                "-Parallel", str(self.parallel), "-KvPerSlot", str(self.kv_per_slot),
                "-ReasoningBudget", str(self.reasoning_budget),
                "-BudgetMessage", "on" if self.budget_message else "none",
                "-Port", str(PORT)]


_B = dict(ctx=65536, kv_per_slot=32768, reasoning_budget=2048, mmproj=False)
PROFILES = {p.name: p for p in [
    Profile("np4", "35b", parallel=4, n_cpu_moe=29, budget_message=True, **_B),
    Profile("np4-nomsg", "35b", parallel=4, n_cpu_moe=29, budget_message=False, **_B),
    Profile("np3", "35b", parallel=3, n_cpu_moe=29, budget_message=True, **_B),
    Profile("9b", "9b", parallel=4, n_cpu_moe=0, budget_message=True, **_B),
    Profile("lv", "35b", parallel=1, ctx=16384, kv_per_slot=16384, n_cpu_moe=31,
            reasoning_budget=2048, budget_message=True, mmproj=True),
]}
TEXT_PROFILES = ("np4", "np3", "9b")


def _run(cmd: List[str], timeout: float = 120.0, check: bool = True) -> str:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError("%s exited %d: %s" % (cmd[:3], p.returncode,
                                                 p.stderr.decode("utf-8", "replace")[-800:]))
    return p.stdout.decode("utf-8", "replace")


def port_open(port: int = PORT) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            return True
    except OSError:
        return False


def get_json(path: str, timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    try:
        with urllib.request.urlopen(BASE_URL + path, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return None


class Tunnel:
    def __init__(self, host: str) -> None:
        self.host = host
        self.proc: Optional[subprocess.Popen] = None

    def ensure(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        if self.proc is None and port_open():
            raise RuntimeError("port %d is already in use on the Mac: close the other tunnel"
                               % PORT)
        self.proc = subprocess.Popen(
            ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
             "-o", "ServerAliveCountMax=4", "-o", "ConnectTimeout=15",
             "-L", "%d:127.0.0.1:%d" % (PORT, PORT), self.host],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(30):
            if port_open():
                return
            if self.proc.poll() is not None:
                break
            time.sleep(1)
        # The forward listens once ssh is up; a dead ssh (PC rebooting) is retried by callers.

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


class Server:
    """One profile's server as a launcher job, with the checks the plan asks for."""

    def __init__(self, host: str, repo: str, serve_ps1: str, log=print) -> None:
        self.host, self.repo, self.serve_ps1, self.log = host, repo, serve_ps1, log
        self.tunnel = Tunnel(host)
        self.profile: Optional[Profile] = None
        self.job_id: Optional[str] = None
        self._sha_cache: Dict[str, str] = {}

    # ----------------------------------------------------------------------- remote
    def ssh_ps(self, script: str, timeout: float = 600.0) -> str:
        return _run(["ssh", "-o", "ConnectTimeout=15", self.host,
                     "powershell -NoProfile -Command \"%s\"" % script], timeout=timeout)

    def launch(self, *args: str, timeout: float = 120.0) -> str:
        return _run(["python3", "-I", os.path.join(self.repo, "tools", "pc", "launch.py")]
                    + list(args), timeout=timeout)

    def jobs(self) -> List[Dict[str, Any]]:
        return json.loads(self.launch("status", "--json"))["jobs"]

    def command(self, profile: Profile) -> List[str]:
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                "serve.ps1"] + profile.serve_args()

    # ----------------------------------------------------------------------- checks
    def file_sha256(self, name: str) -> str:
        if name not in self._sha_cache:
            out = self.ssh_ps("(Get-FileHash -Algorithm SHA256 '%s\\models\\%s').Hash"
                              % (PC_ROOT, name), timeout=900)
            self._sha_cache[name] = out.strip().lower()
        return self._sha_cache[name]

    def check_files(self, profile: Profile) -> Dict[str, str]:
        got = {}
        for f in profile.files():
            h = self.file_sha256(f)
            if h != SHA256[f]:
                raise RuntimeError("%s has sha256 %s, not the pilot's %s: refusing to run"
                                   % (f, h, SHA256[f]))
            got[f] = h
        return got

    def build_version(self) -> str:
        out = _run(["ssh", "-o", "ConnectTimeout=15", self.host,
                    "%s\\llama.cpp-%s\\llama-server.exe --version" % (PC_ROOT, LLAMA_BUILD)],
                   timeout=60, check=False)
        return " ".join(out.split())[:200]

    def check_props(self, profile: Profile) -> Dict[str, Any]:
        props = get_json("/props")
        if props is None:
            raise RuntimeError("/props didn't answer")
        path = str(props.get("model_path", ""))
        if not path.replace("\\", "/").endswith("/" + profile.model_file):
            raise RuntimeError("the server runs %r, not %s" % (path, profile.model_file))
        slots = props.get("total_slots")
        if slots is not None and int(slots) != profile.parallel:
            raise RuntimeError("the server has %s slots, the profile %d" % (slots,
                                                                             profile.parallel))
        return {"model_path": path, "total_slots": slots,
                "build_info": props.get("build_info")}

    # ----------------------------------------------------------------------- lifecycle
    def healthy(self) -> bool:
        h = get_json("/health", timeout=5)
        return bool(h) and h.get("status") == "ok"

    def wait_healthy(self, timeout_s: float = 900.0) -> bool:
        """Wait for the server (and re-open the tunnel), e.g. after a PC reboot the launcher
        resumes the job: True once ``/health`` is ok."""
        t_end = time.time() + timeout_s
        while time.time() < t_end:
            self.tunnel.ensure()
            if self.healthy():
                return True
            time.sleep(10)
        return False

    def start(self, profile: Profile, max_resumes: int = 5) -> Dict[str, Any]:
        if self.profile is not None:
            raise RuntimeError("a server is already up (%s)" % self.profile.name)
        live = [j for j in self.jobs()
                if j["status"] in ("running", "queued") and "-wb-" in j["id"]]
        files = self.check_files(profile)
        cmd = self.command(profile)
        same = [j for j in live if j["id"].endswith("-wb-" + profile.name)]
        if len(live) == 1 and same:
            # A resumed run: its server from the last invocation is still up (or queued
            # behind a reboot). Adopt it; check_props below verifies what it serves.
            self.job_id = same[0]["id"]
            self.log("server %s: adopting job %s" % (profile.name, self.job_id))
        else:
            if live:
                raise RuntimeError("wb server jobs %s are queued or running: run "
                                   "stop-server first" % [j["id"] for j in live])
            out = self.launch("submit", "--name", "wb-" + profile.name, "--file",
                              self.serve_ps1, "--resume-cmd", *cmd, "--end-resume",
                              "--max-resumes", str(max_resumes), "--", *cmd)
            self.job_id = out.strip().splitlines()[-1].strip()
            self.log("server %s: job %s" % (profile.name, self.job_id))
        self.profile = profile
        if not self.wait_healthy(timeout_s=900):
            raise RuntimeError("server %s didn't become healthy in 15 min (job %s; "
                               "launch.py log %s)" % (profile.name, self.job_id, self.job_id))
        props = self.check_props(profile)
        return {"profile": asdict(profile), "job": self.job_id, "files_sha256": files,
                "props": props, "command": cmd, "llama_build": LLAMA_BUILD,
                "llama_commit": LLAMA_COMMIT}

    def stop(self) -> None:
        """Stop the job's process and llama-server (the job's child), then check none is
        left. The job ends ``failed`` a minute later and isn't resumed."""
        # Every running wb job (this one, or a crashed invocation's when job_id is None).
        pids = [int(j["job_pid"]) for j in self.jobs()
                if j["status"] == "running" and "-wb-" in j["id"] and j.get("job_pid")
                and (self.job_id is None or j["id"] == self.job_id)]
        script = ("$ErrorActionPreference='Continue'; "
                  + "".join("Stop-Process -Id %d -Force -ErrorAction SilentlyContinue; " % p
                            for p in pids)
                  + "Get-Process -Name llama-server -ErrorAction SilentlyContinue | "
                    "Stop-Process -Force; Start-Sleep 3; "
                    "@(Get-Process -Name llama-server -ErrorAction SilentlyContinue).Count")
        left = self.ssh_ps(script, timeout=60).strip().splitlines()
        if left and left[-1].strip() not in ("0", ""):
            raise RuntimeError("llama-server still running on the PC after stop")
        self.profile, self.job_id = None, None
        # Wait for the launcher to settle the job, so the next submit isn't queued behind it.
        for _ in range(30):
            if not any(j["status"] == "running" and "-wb-" in j["id"] for j in self.jobs()):
                break
            time.sleep(10)

    def close(self) -> None:
        self.tunnel.close()
