# TheaterPC launcher

A run started over `ssh theaterpc` belongs to the ssh session. Windows' sshd kills every process
in the session when the session ends, and TheaterPC reboots for forced Windows updates. The
`claude` account isn't an administrator, so it can't detach a process itself. Long runs therefore go
through a scheduled task that the user created once. The task runs `tools/pc/launcher.ps1` as
`claude` at startup and every minute, whether anyone is logged on or not. The launcher starts
queued jobs, so a run belongs to Windows and not to ssh, and it restarts resumable jobs that a
reboot interrupted.

Files: `tools/pc/launcher.ps1` (PC side, PowerShell 5.1), `tools/pc/task.xml` (the task
definition), `tools/pc/launch.py` (Mac side, Python 3.9 stdlib). Tests are in `tools/pc/tests`:
`test_launch.py` for the helper, and `test_launcher.py` for the launcher's lifecycle against a
temp `-Root`, which needs Windows PowerShell and skips elsewhere. CI runs both, the second on
`windows-latest`. To run it on TheaterPC, copy `tools/pc` to a scratch folder there and run
`python -m unittest discover -s <folder>\pc\tests -p test_launcher.py`.

## Using it

```sh
python3 tools/pc/launch.py install    # copy launcher.ps1 and task.xml to D:\research\launch
python3 tools/pc/launch.py submit --name x4b-phase2 --cwd 'D:\research\object-encoder-x4b\run-abc1234' \
    --resume-cmd 'C:\Program Files\Git\bin\bash.exe' run.sh --resume --end-resume --max-resumes 3 \
    -- 'C:\Program Files\Git\bin\bash.exe' run.sh
python3 tools/pc/launch.py status     # every job: queued, running, succeeded, failed, ...
python3 tools/pc/launch.py log <job id> [--stderr] [--attempt N] [--tail 50]
python3 tools/pc/launch.py fetch <job id> [--dest DIR] [--logs-only] [--partial]
python3 tools/pc/launch.py cancel <job id>
python3 tools/pc/launch.py prune --older-than DAYS [--dry-run]
python3 tools/pc/launch.py run        # run the launcher by hand over ssh (dies with ssh)
python3 tools/pc/launch.py setup      # print the user's one-time setup
```

- `submit` prints the job id (`<UTC time>-<name>`). It refuses an id that already exists (two
  submits of one name in the same second): submit again. Everything after `--` is the command's argv.
  The first element is a program, not a shell line, so run a script through its interpreter
  (`bash.exe run.sh`, `powershell -File x.ps1`, `python.exe -u x.py`). `--file` copies local
  files into the job folder. Without `--cwd`, the job folder is the working directory.
  `--output DIR` names the folder `fetch` copies back (default: `--cwd`).
- `fetch` copies the job folder (`job.json`, `state.json`, the logs) to `<dest>/<id>/`, and the
  job's output folder (`--output`, else `--cwd`) to `<dest>/<id>/output/`, with `scp -r`.
  `--logs-only` skips the output, which for a run folder can hold checkpoints. It refuses a job
  that is still queued or running (`--partial` copies a running job as it is so far) and a
  `<dest>/<id>` that already exists.
- `cancel` stops a queued or running job: it ends `cancelled` and is never resumed. The
  launcher acts on it within about a minute (at once if it is waiting on a job). Until then
  `status` shows the job `running` with the request pending, then `cancelling` until the kill
  is done.
- `prune --older-than DAYS` deletes the job folders in `done\` whose `ended` is more than DAYS
  days old (at least 1), and handled requests as old. It prints the folders first; `--dry-run`
  only prints them. Folders without an `ended`, and links, are never pruned. A job run without
  `--cwd` kept its outputs in its job folder, so pruning deletes them too. Check the list for
  other people's runs before pruning.
- **Resumable jobs.** `--resume-cmd ARGS... --end-resume` and `--max-resumes N` go together, and
  neither has a default. A job is resumed only when it was **interrupted**: its process is gone
  and no exit code was recorded (a reboot), or it exited with a code that means it was ended
  from outside (0xC000013A, 0x40010004). Any other non-zero exit is `failed` and is not resumed.
  The resume command must pick up from the run's own checkpoints.
- Each job runs with `LAUNCH_JOB_DIR` (its folder), `LAUNCH_ATTEMPT` (1, 2, ...) and
  `LAUNCH_KIND` (`start` or `resume`) in its environment.
- Logs are files, `stdout-<attempt>.log` and `stderr-<attempt>.log` in the job folder. A
  buffered process shows nothing until it flushes, so run Python with `-u`.
- **Waiting.** Don't poll the log. Add a watch on `launch.py status --json` (the job's
  `status` leaving `running`) and leave the polling to the poller.

## How it works

- `D:\research\launch\` holds `launcher.ps1`, `task.xml`, `launcher.log`, `launcher.lock`,
  `requests\` and the job folders. A job moves from `incoming\` to `queue\`, then `running\`,
  then `done\`. `submit` copies the job into `incoming\` and then moves it to `queue\`, so the
  launcher never sees a job that is still being copied.
- A job folder holds `job.json` (`command`, `cwd`, `output`, `resume`, `resume_command`,
  `max_resumes`) and the launcher's `state.json`. `state.json` has `status`, `attempts`, `resumes`,
  `exit_code`, the live wrapper's `pid` with its process start time, and a `history` entry per
  attempt. Per attempt there are also `attempt-<n>.json` (the job's own pid and start time) and
  `exit-<n>.json` (its exit code, or why it didn't start).
- **The wrapper.** Each attempt runs under a wrapper, `launcher.ps1 -JobDir ... -Attempt n`,
  which starts the command, waits for it and writes `exit-<n>.json`. The exit code therefore
  survives when no launcher is attached (a killed launcher, a hand run whose ssh dropped).
- **The exit delay.** At a shutdown Windows ends the job and its waiters in no set order, so a
  job killed by the shutdown can look like a non-zero exit. The wrapper writes a non-zero code
  only after 60 s (`-ExitDelay`). If it is killed during that wait, there is no record and the
  job counts as interrupted. A launcher that saw its wrapper die without a record exits without
  settling the job, and the next launcher does it, after the reboot if there is one. A failed
  job therefore shows `running` for a minute before `failed`.
  The final statuses are `succeeded`, `failed` (non-zero exit, or the command didn't start),
  `interrupted` (gone, and not resumable or out of resumes), `invalid` (bad `job.json`) and
  `cancelled`.
- **Requests.** `cancel` and `prune` run `launcher.ps1 -Cancel <id>` and
  `-Prune <days>`, which only check their argument and write a request file to `requests\`
  (`-Prune -DryRun` only lists). The launcher holding the lock acts on requests at the top of
  its loop and every 2 s while it waits on a job, and moves each to `requests\done\` with
  its result; a bad request is recorded there, never fatal. No deletion or kill runs over ssh:
  the launcher builds and checks every path itself.
- **Cancel.** A queued job moves straight to `done\` as `cancelled` (if the move fails, the
  next launcher moves it and never runs it). A running one gets
  `cancel_requested` in `state.json`; the launcher then kills the wrapper (first, and waits
  for it, so it records no exit), the job and both their process trees, and settles the job `cancelled`. A
  launcher that dies part way leaves `cancel_requested`, and the next one finishes the cancel
  instead of resuming. Process trees come from a Toolhelp snapshot (via `Add-Type`), since
  `taskkill /T` and `Get-CimInstance Win32_Process` go through WMI, which refuses `claude`'s
  ssh logon. A child counts only if it started after its parent, so a reused pid isn't taken
  for one; a process whose parent already exited isn't found.
- **Prune** deletes only folders directly in `done\` whose names are job ids, by a path it
  builds from `done\` and the name and checks unchanged after normalising. Links inside a job
  folder (junctions, symlinks) are removed, never followed.
- **One job at a time**, in submit order: runs share the one GPU. The launcher stays the job's
  parent and waits for it, so it records the exit code itself. It exits when the queue is
  empty. The task has no time limit, and it ignores new triggers while an instance is running.
  `launcher.lock` also keeps a hand-run launcher from racing the task.
- **After a reboot**, or when the launcher dies, the next launcher finds the job in `running\`.
  If the wrapper is still the same process (same pid and start time), it adopts it and waits
  for it. Otherwise it uses `exit-<n>.json`, or adopts the job's process if only the wrapper is
  gone. With none of these, the job was interrupted: it is resumed or ended as above.
- A launcher that dies part way is safe at each step: a job in `running\` that never started is
  started, one already settled is just moved to `done\`, and a job whose folder name is taken
  in the next folder moves as `<id>-dup<k>` rather than being nested in it.
- Windows can't move a folder while a process holds a file in it open (e.g. a job's orphaned
  child still writing the log). The launcher retries the move to `done\` for a few seconds,
  then logs `settled but can't move to done` and leaves the settled job in `running\`; the
  queue waits, and each later launcher tries the move again. State writes (`state.json`,
  `exit-<n>.json`) retry too, since a `status` reading the file at that moment blocks the
  replace.
- The task runs at normal priority (`<Priority>4`). Task Scheduler's default of 7 is below
  normal, and runs would inherit it.

## Limits

- Tasks that run "whether logged on or not" have no desktop. Runs that capture the screen or
  play a game need the user logged in at the PC, so they can't use the launcher.
- `cancel` misses a grandchild whose parent exited before the cancel (a detached daemon). Such
  a process goes on (on the GPU, unseen by `status`) while the next job starts: find it with
  `Get-Process` (name and `StartTime`) and `Stop-Process` it. `taskkill` and
  `Get-CimInstance Win32_Process` fail over ssh with "Access denied" (WMI, as above).
  `Stop-Process` of the job's own pid by hand still works, and ends the job `failed`.
- A launcher that dies between starting a wrapper and saving its pid (a few milliseconds) can
  leave a job that runs twice.

## The user's one-time setup

Printed by `launch.py setup`. It needs an administrator, which Claude isn't. Run `launch.py install`
first.

1. At TheaterPC, open "Command Prompt" as administrator (Start, type cmd, right-click, "Run as
   administrator"). Run this line; it asks for the `claude` account's password:

   ```
   schtasks /Create /TN "research-launcher" /XML D:\research\launch\task.xml /RU TheaterPC\claude /RP *
   ```

2. Check it: `schtasks /Query /TN "research-launcher" /V /FO LIST` should show "Last Result: 0"
   (or 267011, not yet run) within a minute or two.

On TheaterPC, `claude` didn't have "Log on as a batch job": schtasks warned "The task is
registered, but may fail to start. Batch logon privilege needs to be enabled for the task
principal", and the task then never started (Last Run Time stayed at 1999, Last Result 267011,
no `launcher.log`), with no error `claude` can read. A logon failure (0x8007052E or 0x8007052F)
means the same or a wrong password. To grant the right: secpol.msc, Local Policies, User Rights
Assignment, "Log on as a batch job", add `claude`; the task picks it up within a minute, with no
re-registering. If `claude`'s password is forgotten, an administrator resets it with
`net user claude *` (ssh uses a key, so that is unaffected), then reruns step 1 with `/F`.

3. Reboot test (required): submit a resumable job that outlives a restart, have the user restart
   the PC at the machine (`shutdown /r` over ssh is "Access is denied" for `claude`: the ssh
   logon lacks the remote-shutdown right), and check the job shows `attempts 2  resumes 1` and
   succeeds. Done 2026-12-02: passed. If the password changes, rerun step 1 with `/F`. To
remove the task: `schtasks /Delete /TN "research-launcher" /F`. GUI alternative to step 1:
Task Scheduler, Action, Import Task..., pick `D:\research\launch\task.xml`, "Change User or
Group..." to `claude`, keep "Run whether user is logged on or not", then OK and the password.

## PowerShell 5.1 gotchas met here

- An `[ordered]@{}` indexes an int key by position (`$d[5]` is the sixth entry, or an
  out-of-range error), so key pids in a plain `@{}`.
- A function that returns a one-element array returns the element. `$dirs[0]` of a single
  path string is its first character, so wrap the call in `@(...)`.
- `@($null)` has one element, so `@($x).Count -lt 1` never catches a missing field: check
  `-not @($x)[0]`.
- `$null` passed to a .NET `string` parameter becomes `""`. Use `[NullString]::Value`
  (`[IO.File]::Replace`'s backup path).
- Scripts don't run under the default execution policy. Call them with
  `powershell -ExecutionPolicy Bypass -File ...`, which also makes the script's exit code ssh's.
  An `-EncodedCommand` isn't subject to the policy.
- Killing the local `ssh` doesn't stop the remote command: the session lives on until the
  command ends. When it does end, sshd kills the session's other processes.
