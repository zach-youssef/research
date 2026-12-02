#!/usr/bin/env python3
"""Queue runs on TheaterPC for its scheduled launcher, and check on them (docs/pc-launcher.md).

    python3 tools/pc/launch.py install
    python3 tools/pc/launch.py submit --name smoke -- cmd /c "echo hi"
    python3 tools/pc/launch.py submit --name x4b --cwd 'D:\\research\\x' \\
        --resume-cmd bash run.sh --resume --end-resume --max-resumes 3 -- bash run.sh
    python3 tools/pc/launch.py status
    python3 tools/pc/launch.py log <job id> [--stderr] [--attempt N] [--tail N]
    python3 tools/pc/launch.py fetch <job id> [--dest DIR] [--logs-only] [--partial]
    python3 tools/pc/launch.py cancel <job id>
    python3 tools/pc/launch.py prune --older-than DAYS [--dry-run]
    python3 tools/pc/launch.py run        # run the launcher by hand over ssh (dies with ssh)
    python3 tools/pc/launch.py setup      # the user's one-time admin steps

Python 3.9, standard library only. Everything remote goes through `ssh theaterpc` and
`powershell -EncodedCommand`, so no argument passes through cmd.exe's quoting.
"""

import argparse
import base64
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HOST = "theaterpc"
ROOT = r"D:\research\launch"
TASK_NAME = "research-launcher"
HERE = os.path.dirname(os.path.abspath(__file__))
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# A job id (`<UTC time>-<name>`, or `<id>-dup<k>`): launcher.ps1's $IdPattern.
ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

SETUP_STEPS = rf"""One-time setup on TheaterPC, by an administrator (Claude can't: `claude` isn't one).

1. From the Mac, Claude runs `python3 tools/pc/launch.py install` first, which copies the
   launcher and the task definition to {ROOT}.
2. At TheaterPC, open "Command Prompt" as administrator (Start, type cmd, right-click,
   "Run as administrator") and run this one line; it asks for the `claude` account's password:

   schtasks /Create /TN "{TASK_NAME}" /XML {ROOT}\task.xml /RU TheaterPC\claude /RP *

   This creates the task "{TASK_NAME}": run as `claude`, whether logged on or not, at startup
   (after 1 minute) and every minute, one instance at a time, no time limit, normal priority.
3. Check it: `schtasks /Query /TN "{TASK_NAME}" /V /FO LIST` shows "Last Result: 0" (or
   267011, not yet run) within a minute or two.

If it shows a logon failure (0x8007052E or 0x8007052F), the password was wrong or `claude`
lacks "Log on as a batch job": open secpol.msc, Local Policies, User Rights Assignment,
"Log on as a batch job", and add `claude`. To change the password later, rerun step 2 with
/F added. To remove the task: `schtasks /Delete /TN "{TASK_NAME}" /F`.

GUI alternative to step 2: Task Scheduler, Action, Import Task..., pick {ROOT}\task.xml,
"Change User or Group..." -> claude, keep "Run whether user is logged on or not", OK, and
enter claude's password.
"""


def encode_ps(script):
    """The -EncodedCommand argument for a PowerShell script: base64 of UTF-16LE."""
    return base64.b64encode(script.encode("utf-16-le")).decode("ascii")


def ps_quote(s):
    """A PowerShell single-quoted string literal."""
    return "'" + s.replace("'", "''") + "'"


def job_id(name, now=None):
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return now.strftime("%Y%m%dT%H%M%SZ") + "-" + name


def make_job(command, cwd=None, resume_command=None, max_resumes=None, output=None):
    """job.json's contents. A resumable job names both its resume command and how many times it
    may be resumed: there is no default for either. `output` is the folder `fetch` copies back
    (default: `cwd`)."""
    if not command:
        raise ValueError("a job needs a command")
    if (resume_command is None) != (max_resumes is None):
        raise ValueError("--resume-cmd and --max-resumes go together")
    if resume_command is not None and not resume_command:
        raise ValueError("--resume-cmd is empty")
    if max_resumes is not None and max_resumes < 1:
        raise ValueError("--max-resumes must be at least 1")
    job = {"command": list(command), "resume": resume_command is not None}
    if cwd:
        job["cwd"] = cwd
    if output:
        job["output"] = output
    if resume_command is not None:
        job["resume_command"] = list(resume_command)
        job["max_resumes"] = max_resumes
    return job


def split_resume(argv):
    """Pulls `--resume-cmd ARG... --end-resume` out of argv, since its args may look like flags."""
    if "--resume-cmd" not in argv:
        return argv, None
    i = argv.index("--resume-cmd")
    try:
        j = argv.index("--end-resume", i)
    except ValueError:
        raise SystemExit("launch.py: --resume-cmd needs a closing --end-resume")
    return argv[:i] + argv[j + 1:], argv[i + 1:j]


class Remote:
    """ssh/scp to TheaterPC. Tests replace it with a recorder."""

    def __init__(self, host=HOST):
        self.host = host

    def ps(self, script, check=True, capture=True):
        cmd = ["ssh", self.host, "powershell -NoProfile -NonInteractive -EncodedCommand "
               + encode_ps("$ProgressPreference='SilentlyContinue'\n" + script)]
        return subprocess.run(cmd, check=check, text=True,
                              stdout=subprocess.PIPE if capture else None)

    def launcher(self, *args, check=True, capture=True):
        """Runs launcher.ps1 itself, so its exit code is ssh's."""
        cmd = ["ssh", self.host, "powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass "
               "-File " + ROOT + "\\launcher.ps1" + "".join(" " + a for a in args)]
        return subprocess.run(cmd, check=check, text=True,
                              stdout=subprocess.PIPE if capture else None)

    def scp(self, src, dest, recursive=False):
        cmd = ["scp", "-q"] + (["-r"] if recursive else []) + [src, self.host + ":" + dest]
        subprocess.run(cmd, check=True)

    def scp_from(self, src, dest, recursive=False):
        cmd = ["scp", "-q"] + (["-r"] if recursive else []) + [self.host + ":" + src, dest]
        subprocess.run(cmd, check=True)


def remote_path(win_path):
    """scp's form of a Windows path: D:\\a\\b -> D:/a/b."""
    return win_path.replace("\\", "/")


def install(remote):
    remote.ps("foreach ($d in 'incoming','queue','running','done') { $null = New-Item -Force "
              "-ItemType Directory -Path (Join-Path %s $d) }" % ps_quote(ROOT))
    remote.scp(os.path.join(HERE, "launcher.ps1"), remote_path(ROOT + "\\launcher.ps1"))
    with open(os.path.join(HERE, "task.xml"), encoding="utf-8") as f:
        xml = f.read()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "task.xml")
        with open(path, "wb") as f:
            f.write(xml.replace("\n", "\r\n").encode("utf-16"))  # with BOM, as schtasks wants
        remote.scp(path, remote_path(ROOT + "\\task.xml"))
    return 0


def submit(remote, name, job, files=(), now=None, out=None):
    if not NAME_RE.match(name):
        raise SystemExit("launch.py: --name must match " + NAME_RE.pattern)
    jid = job_id(name, now)
    # scp -r into an existing folder would merge the two jobs, so an id that is taken anywhere
    # (two submits of one name in the same second) is refused.
    taken = remote.ps(
        "if (@('incoming','queue','running','done') | Where-Object { Test-Path -LiteralPath "
        "(Join-Path (Join-Path %s $_) %s) }) { exit 3 }" % (ps_quote(ROOT), ps_quote(jid)),
        check=False)
    if taken.returncode == 3:
        raise SystemExit("launch.py: job id %s exists on TheaterPC; submit again" % jid)
    if taken.returncode != 0:
        raise SystemExit("launch.py: checking the job id on TheaterPC failed (exit %d)"
                         % taken.returncode)
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, jid)
        os.mkdir(local)
        with open(os.path.join(local, "job.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(job, f, indent=2)
        for path in files:
            shutil.copy(path, local)
        # Copy into incoming\ and then move, so the launcher never sees a half-copied job.
        remote.scp(local, remote_path(ROOT + "\\incoming"), recursive=True)
    remote.ps("Move-Item -LiteralPath %s -Destination %s" % (
        ps_quote(ROOT + "\\incoming\\" + jid), ps_quote(ROOT + "\\queue\\" + jid)))
    print(jid, file=out or sys.stdout)
    return 0


def as_list(v):
    """A JSON list from PowerShell 5.1, which can unroll a one-element array."""
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def format_status(data):
    lines = ["launcher: " + ("running" if data.get("launcher_running") else "idle")]
    pending = as_list(data.get("requests"))
    if pending:
        lines[0] += "  (%d request%s pending)" % (len(pending), "" if len(pending) == 1 else "s")
    for j in as_list(data.get("jobs")):
        bits = ["%-40s %-12s" % (j.get("id"), j.get("status"))]
        if j.get("cancel_requested") and j.get("status") == "running":
            bits.append("cancelling")
        if j.get("attempts"):
            bits.append("attempts %s" % j["attempts"])
        if j.get("resumes"):
            bits.append("resumes %s" % j["resumes"])
        if j.get("exit_code") is not None:
            bits.append("exit %s" % j["exit_code"])
        if j.get("ended"):
            bits.append("ended " + j["ended"])
        elif j.get("started"):
            bits.append("started " + j["started"])
        if j.get("job_pid"):
            bits.append("pid %s" % j["job_pid"])
        if j.get("error"):
            bits.append("(%s)" % j["error"])
        lines.append("  ".join(bits))
    return "\n".join(lines)


def status(remote, as_json=False, out=None):
    res = remote.launcher("-Status")
    data = json.loads(res.stdout)
    print(json.dumps(data, indent=2) if as_json else format_status(data), file=out or sys.stdout)
    return 0


def check_id(jid):
    if not ID_RE.fullmatch(jid):
        raise SystemExit("launch.py: not a job id: " + jid)


def log(remote, jid, stderr=False, attempt=None, tail=None):
    if not ID_RE.fullmatch(jid):
        raise SystemExit("launch.py: not a job id: " + jid)
    which = "stderr" if stderr else "stdout"
    # The job is in running\ or done\ (or queue\, with no log yet); the latest attempt by default.
    script = (
        "$d = @('running','done','queue') | ForEach-Object { Join-Path %s (Join-Path $_ %s) } |"
        " Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1\n"
        "if (-not $d) { [Console]::Error.WriteLine('no such job'); exit 2 }\n"
        "$n = %s\n"
        "if (-not $n) { $s = Get-Content -Raw -LiteralPath (Join-Path $d 'state.json') -ErrorAction "
        "SilentlyContinue | ConvertFrom-Json; $n = if ($s) { $s.attempts } else { 0 } }\n"
        "$f = Join-Path $d ('%s-' + $n + '.log')\n"
        "if (-not (Test-Path -LiteralPath $f)) { [Console]::Error.WriteLine('no log yet'); exit 2 }\n"
        "Get-Content -LiteralPath $f %s"
    ) % (ps_quote(ROOT), ps_quote(jid), "$null" if attempt is None else int(attempt), which,
         ("-Tail %d" % tail) if tail else "")
    return remote.ps(script, check=False, capture=False).returncode


def locate(remote, jid):
    """Where the job is on TheaterPC: {folder, status, cwd, output}, or SystemExit."""
    script = (
        "foreach ($f in 'done','running','queue') {\n"
        "  $d = Join-Path (Join-Path %s $f) %s\n"
        "  if (-not (Test-Path -LiteralPath $d)) { continue }\n"
        "  $j = Get-Content -Raw -LiteralPath (Join-Path $d 'job.json') | ConvertFrom-Json\n"
        "  $s = Get-Content -Raw -LiteralPath (Join-Path $d 'state.json') -ErrorAction SilentlyContinue"
        " | ConvertFrom-Json\n"
        "  $o = [pscustomobject]@{ folder = $f; status = $(if ($s) { $s.status } else { 'queued' });"
        " cwd = $j.cwd; output = $j.output }\n"
        "  [Console]::Out.Write((ConvertTo-Json -Compress -InputObject $o)); exit 0\n"
        "}\n"
        "exit 2"
    ) % (ps_quote(ROOT), ps_quote(jid))
    res = remote.ps(script, check=False)
    if res.returncode == 2:
        raise SystemExit("launch.py: no job %s on TheaterPC" % jid)
    if res.returncode != 0:
        raise SystemExit("launch.py: finding job %s on TheaterPC failed (exit %d)"
                         % (jid, res.returncode))
    return json.loads(res.stdout)


def fetch(remote, jid, dest=".", partial=False, logs_only=False, out=None):
    """Copies the job folder (job.json, state, logs) to <dest>/<id>/, and its output folder (its
    `output`, else its `cwd`) to <dest>/<id>/output/."""
    check_id(jid)
    target = os.path.join(dest, jid)
    if os.path.exists(target):
        raise SystemExit("launch.py: %s exists; fetch into another --dest" % target)
    where = locate(remote, jid)
    if where["folder"] == "queue":
        raise SystemExit("launch.py: %s hasn't started; nothing to fetch" % jid)
    if where["folder"] == "running" and not partial:
        raise SystemExit("launch.py: %s is %s; fetch --partial copies what it has so far"
                         % (jid, where.get("status")))
    os.makedirs(dest, exist_ok=True)
    copies = [(remote_path("%s\\%s\\%s" % (ROOT, where["folder"], jid)), target)]
    output = where.get("output") or where.get("cwd")
    if output and not logs_only:
        copies.append((remote_path(output), os.path.join(target, "output")))
    for src, to in copies:
        try:
            remote.scp_from(src, to, recursive=True)
        except subprocess.CalledProcessError as e:
            # e.g. the job moved from running\ to done\ during a --partial fetch.
            raise SystemExit("launch.py: scp of %s failed (exit %d); %s may be incomplete: delete it "
                             "before fetching again" % (src, e.returncode, target))
    print(target, file=out or sys.stdout)
    return 0


def launcher_json(remote, *args):
    """Runs a launcher.ps1 request mode; its own errors (exit 2) end launch.py."""
    res = remote.launcher(*args, check=False)
    if res.returncode == 2:
        raise SystemExit(2)  # launcher.ps1 printed why on stderr
    if res.returncode != 0:
        raise SystemExit("launch.py: launcher.ps1 %s failed (exit %d)" % (args[0], res.returncode))
    return json.loads(res.stdout)


def cancel(remote, jid, out=None):
    check_id(jid)
    data = launcher_json(remote, "-Cancel", jid)
    print("cancel of %s (%s) requested as %s. The launcher kills it within about a minute; "
          "`status` then shows it cancelled." % (jid, data["folder"], data["request"]),
          file=out or sys.stdout)
    return 0


def prune(remote, days, dry_run=False, out=None):
    if days < 1:
        raise SystemExit("launch.py: --older-than is at least 1 day")
    data = launcher_json(remote, "-Prune", str(int(days)), *(["-DryRun"] if dry_run else []))
    out = out or sys.stdout
    jobs = as_list(data.get("candidates"))
    head = "would prune" if dry_run else "pruning (request %s)" % data.get("request")
    print("%s %d job%s in done\\ that ended more than %d day%s ago%s"
          % (head, len(jobs), "" if len(jobs) == 1 else "s", days, "" if days == 1 else "s",
             ":" if jobs else "."), file=out)
    for j in jobs:
        print("  %-40s ended %s" % (j.get("id"), j.get("ended")), file=out)
    return 0


def run_by_hand(remote):
    return remote.launcher(check=False, capture=False).returncode


def main(argv=None, remote=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    argv, resume_command = split_resume(argv)
    p = argparse.ArgumentParser(prog="launch.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("install", help="copy the launcher and task.xml to TheaterPC")
    s = sub.add_parser("submit", help="queue a job")
    s.add_argument("--name", required=True)
    s.add_argument("--cwd", help="the run's working directory on TheaterPC (default: the job folder)")
    s.add_argument("--max-resumes", type=int,
                   help="with --resume-cmd ... --end-resume: restarts allowed after interruptions")
    s.add_argument("--output", help="the folder fetch copies back (default: --cwd)")
    s.add_argument("--file", action="append", default=[], help="a local file to put in the job folder")
    s.add_argument("command", nargs=argparse.REMAINDER, help="-- program args...")
    st = sub.add_parser("status", help="list the jobs")
    st.add_argument("--json", action="store_true")
    lg = sub.add_parser("log", help="print a job's log")
    lg.add_argument("job")
    lg.add_argument("--stderr", action="store_true")
    lg.add_argument("--attempt", type=int)
    lg.add_argument("--tail", type=int)
    fe = sub.add_parser("fetch", help="copy a job's folder and output back to the Mac")
    fe.add_argument("job")
    fe.add_argument("--dest", default=".", help="local folder to put <job id>/ in (default: .)")
    fe.add_argument("--logs-only", action="store_true", help="only the job folder, not its output")
    fe.add_argument("--partial", action="store_true", help="also fetch a job that is still running")
    ca = sub.add_parser("cancel", help="stop a queued or running job (never resumed)")
    ca.add_argument("job")
    pr = sub.add_parser("prune", help="delete done jobs that ended more than DAYS days ago")
    pr.add_argument("--older-than", type=int, required=True, metavar="DAYS")
    pr.add_argument("--dry-run", action="store_true", help="only list what would be deleted")
    sub.add_parser("run", help="run the launcher by hand over ssh")
    sub.add_parser("setup", help="print the one-time admin setup")
    a = p.parse_args(argv)
    if resume_command is not None and a.cmd != "submit":
        p.error("--resume-cmd is for submit")
    remote = remote or Remote()
    if a.cmd == "setup":
        print(SETUP_STEPS)
        return 0
    if a.cmd == "install":
        return install(remote)
    if a.cmd == "submit":
        command = a.command[1:] if a.command[:1] == ["--"] else a.command
        try:
            job = make_job(command, a.cwd, resume_command, a.max_resumes, a.output)
        except ValueError as e:
            p.error(str(e))
        return submit(remote, a.name, job, a.file)
    if a.cmd == "status":
        return status(remote, a.json)
    if a.cmd == "log":
        if a.attempt is not None and a.attempt < 1:
            p.error("--attempt counts from 1")
        return log(remote, a.job, a.stderr, a.attempt, a.tail)
    if a.cmd == "fetch":
        return fetch(remote, a.job, a.dest, a.partial, a.logs_only)
    if a.cmd == "cancel":
        return cancel(remote, a.job)
    if a.cmd == "prune":
        if a.older_than < 1:
            p.error("--older-than is at least 1 day")
        return prune(remote, a.older_than, a.dry_run)
    return run_by_hand(remote)


if __name__ == "__main__":
    sys.exit(main())
