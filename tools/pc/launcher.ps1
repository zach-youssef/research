# TheaterPC job launcher (docs/pc-launcher.md). The scheduled task `research-launcher` runs this
# at startup and every minute as `claude`, so runs belong to Windows, not to an ssh session.
#
# Jobs are folders under $Root: incoming\ (being copied) -> queue\ -> running\ -> done\.
# Each holds job.json (written by tools/pc/launch.py) and gets state.json and per-attempt
# stdout-<n>.log / stderr-<n>.log. One job runs at a time, in folder-name (= submit) order.
#
# Each attempt runs under a wrapper, this script started with -JobDir/-Attempt. The wrapper starts
# the job's command, writes attempt-<n>.json (the job's pid) and, when the command ends,
# exit-<n>.json (its exit code), so the code survives without a launcher attached. A non-zero code
# is written only after -ExitDelay seconds: at a shutdown Windows ends the job and its waiters in
# no set order, and a wrapper killed during the delay leaves no record. The launcher waits for the
# wrapper and settles the job from exit-<n>.json; it exits when the queue is empty.
#
# A job in running\ with no live wrapper, no live job process and no exit record was interrupted
# (a reboot, a killed launcher): it is restarted with its resume_command if it declares
# `resume: true` and has resumes left, and otherwise ends as `interrupted`.
#
# PowerShell 5.1, Windows' own: no newer syntax.
param(
    [string]$Root = $PSScriptRoot,
    [switch]$Status,
    # Seconds to wait before recording a non-zero exit (tests pass 0).
    [int]$ExitDelay = 60,
    # Wrapper mode, used by the launcher itself: run attempt $Attempt ($Kind) of the job in $JobDir.
    [string]$JobDir,
    [int]$Attempt,
    [string]$Kind
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Utf8 = New-Object System.Text.UTF8Encoding $false
$Self = $PSCommandPath

# Final statuses; any other status in running\ means the job is not settled yet.
$Final = @('succeeded', 'failed', 'interrupted', 'invalid')
# Exit codes of a process ended from outside rather than by itself: STATUS_CONTROL_C_EXIT
# (0xC000013A, a console's ctrl/close/shutdown event) and DBG_TERMINATE_PROCESS (0x40010004).
# A resumable job that exits with one is treated as interrupted. -1 (Stop-Process) is not one of
# them: it is the documented way to stop a job.
$Interrupts = @(-1073741510, 1073807364)

$Dirs = @{}
foreach ($d in 'incoming', 'queue', 'running', 'done') {
    $Dirs[$d] = Join-Path $Root $d
    if (-not (Test-Path -LiteralPath $Dirs[$d])) { $null = New-Item -ItemType Directory -Path $Dirs[$d] }
}
$LogPath = Join-Path $Root 'launcher.log'
$LockPath = Join-Path $Root 'launcher.lock'

function Now { (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ') }

function Log([string]$msg) {
    [IO.File]::AppendAllText($LogPath, "$(Now) [$PID] $msg`n", $Utf8)
}

# Retries, since a reader can meet the file mid-Replace (a sharing violation).
function Read-Json([string]$path) {
    for ($i = 1; ; $i++) {
        try { return [IO.File]::ReadAllText($path, $Utf8) | ConvertFrom-Json }
        catch [IO.IOException] { if ($i -ge 5) { throw }; Start-Sleep -Milliseconds 200 }
    }
}

function Read-JsonIf([string]$path) {
    if (Test-Path -LiteralPath $path) { Read-Json $path } else { $null }
}

# Atomic: a temp file named by pid (the wrapper and a launcher may both write exit-<n>.json),
# then a rename over the old file. The rename retries, since a reader (-Status) holding the file
# open makes Replace fail with a sharing violation; a write that gave up after the wrapper
# started would leave state.json without the attempt, and the job would run twice.
function Write-Json([string]$path, $obj) {
    $tmp = "$path.$PID.tmp"
    [IO.File]::WriteAllText($tmp, (ConvertTo-Json -InputObject $obj -Depth 8), $Utf8)
    for ($i = 1; ; $i++) {
        try {
            if (Test-Path -LiteralPath $path) { [IO.File]::Replace($tmp, $path, [NullString]::Value) } else { [IO.File]::Move($tmp, $path) }
            return
        } catch [IO.IOException], [UnauthorizedAccessException] { if ($i -ge 20) { throw }; Start-Sleep -Milliseconds 250 }
    }
}

# One argv element, quoted by the rules CommandLineToArgvW and the MSVC runtime parse.
function Quote-Arg([string]$a) {
    if ($a -ne '' -and $a -notmatch '[\s"]') { return $a }
    $s = '"'
    $bs = 0
    foreach ($c in $a.ToCharArray()) {
        if ($c -eq '\') { $bs++ }
        elseif ($c -eq '"') { $s += ('\' * (2 * $bs + 1)) + '"'; $bs = 0 }
        else { $s += ('\' * $bs) + $c; $bs = 0 }
    }
    $s + ('\' * (2 * $bs)) + '"'
}

# Identifies a process across pid reuse, with its pid.
function Start-Key($proc) {
    try { $proc.StartTime.ToUniversalTime().ToString('o') } catch { '' }
}

# The process with this pid and start time, with a handle open so ExitCode survives its exit;
# $null if it's gone (or the pid now belongs to another process).
function Find-Live($procId, $start) {
    if (-not $procId -or -not $start) { return $null }
    $proc = Get-Process -Id ([int]$procId) -ErrorAction SilentlyContinue
    if (-not $proc) { return $null }
    try {
        if ((Start-Key $proc) -ne [string]$start) { return $null }
        $null = $proc.Handle
    } catch { return $null }
    $proc
}

# Records attempt n's exit code in exit-<n>.json; a non-zero code only after $ExitDelay seconds
# (see the top of the file).
function Record-Exit([string]$dir, [int]$n, [int]$code) {
    if ($code -ne 0 -and $ExitDelay -gt 0) { Start-Sleep -Seconds $ExitDelay }
    Write-Json (Join-Path $dir "exit-$n.json") ([pscustomobject]@{ exit_code = $code; ended = (Now) })
}

# Wrapper mode: runs one attempt's command and records its pid and exit.
if ($JobDir) {
    try {
        $job = Read-Json (Join-Path $JobDir 'job.json')
        $argv = if ($Kind -eq 'resume') { @($job.resume_command) } else { @($job.command) }
        $env:LAUNCH_JOB_DIR = $JobDir
        $env:LAUNCH_ATTEMPT = "$Attempt"
        $env:LAUNCH_KIND = $Kind
        $p = @{
            FilePath = $argv[0]; NoNewWindow = $true; PassThru = $true
            WorkingDirectory = $(if ($job.cwd) { [string]$job.cwd } else { $JobDir })
            RedirectStandardOutput = (Join-Path $JobDir "stdout-$Attempt.log")
            RedirectStandardError = (Join-Path $JobDir "stderr-$Attempt.log")
        }
        if ($argv.Count -gt 1) {
            $p.ArgumentList = (($argv[1..($argv.Count - 1)] | ForEach-Object { Quote-Arg $_ }) -join ' ')
        }
        $proc = Start-Process @p
        $null = $proc.Handle  # keep a handle so ExitCode survives the exit
    } catch {
        Write-Json (Join-Path $JobDir "exit-$Attempt.json") ([pscustomobject]@{ error = "did not start: $_"; ended = (Now) })
        exit 1
    }
    Write-Json (Join-Path $JobDir "attempt-$Attempt.json") ([pscustomobject]@{ pid = $proc.Id; proc_start = (Start-Key $proc) })
    $proc.WaitForExit()
    Record-Exit $JobDir $Attempt $proc.ExitCode
    exit 0
}

function Load-State([string]$dir) {
    $p = Join-Path $dir 'state.json'
    $st = @{ status = 'queued'; attempts = 0; resumes = 0; history = @() }
    if (Test-Path -LiteralPath $p) {
        $o = Read-Json $p
        foreach ($prop in $o.PSObject.Properties) { $st[$prop.Name] = $prop.Value }
        $st.history = @($st.history | Where-Object { $_ -ne $null })
    }
    $st
}

function Save-State([string]$dir, $st) { Write-Json (Join-Path $dir 'state.json') $st }

# Moves the job folder into $to\. If a folder of that name is already there (two submits in one
# second, or a hand copy), the job moves as <id>-dup<k> rather than being nested inside it.
function Move-Job([string]$dir, [string]$to) {
    $leaf = Split-Path -Leaf $dir
    $dest = Join-Path $Dirs[$to] $leaf
    for ($k = 1; Test-Path -LiteralPath $dest; $k++) { $dest = Join-Path $Dirs[$to] "$leaf-dup$k" }
    if ($k -gt 1) { Log "${leaf}: $to\$leaf exists, moving it as $(Split-Path -Leaf $dest)" }
    [IO.Directory]::Move($dir, $dest)
    $dest
}

# Moves a settled job to done\. The move fails while a process holds a file in the folder open
# (e.g. a job's orphaned child still writing its log), so it retries, then leaves the settled
# job in running\ and ends this launcher's run; the next launcher moves it (Run-Running).
function Move-Done([string]$dir) {
    for ($i = 1; ; $i++) {
        try { return (Move-Job $dir 'done') }
        catch [IO.IOException], [UnauthorizedAccessException] {
            if ($i -lt 5) { Start-Sleep -Seconds 1; continue }
            Log "$(Split-Path -Leaf $dir): settled but can't move to done ($($_.Exception.Message)); a process may still hold a file in it. Leaving it in running\ for the next launcher"
            $script:Defer = $true
            return $null
        }
    }
}

function Finish-Job([string]$dir, $st, [string]$status, [string]$why) {
    $st.status = $status
    $st.ended = Now
    if ($why) { $st.error = $why }
    Save-State $dir $st
    Log "$(Split-Path -Leaf $dir): $status$(if ($why) { " ($why)" })"
    $null = Move-Done $dir
}

# Starts attempt n+1 ($kind 'start' or 'resume') under a wrapper and waits for it.
function Run-Attempt([string]$dir, $job, $st, [string]$kind) {
    $n = [int]$st.attempts + 1
    $argv = @('-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', $Self, '-Root', $Root,
        '-ExitDelay', "$ExitDelay", '-JobDir', $dir, '-Attempt', "$n", '-Kind', $kind)
    try {
        $proc = Start-Process -FilePath (Join-Path $PSHOME 'powershell.exe') -WorkingDirectory $dir `
            -ArgumentList (($argv | ForEach-Object { Quote-Arg $_ }) -join ' ') -NoNewWindow -PassThru
        $null = $proc.Handle
    } catch { Finish-Job $dir $st 'failed' "did not start: $_"; return }
    $st.attempts = $n
    if ($kind -eq 'resume') { $st.resumes = [int]$st.resumes + 1 }
    $st.status = 'running'
    $st.pid = $proc.Id
    $st.proc_start = Start-Key $proc
    $st.started = Now
    $st.Remove('exit_code')
    $st.history = @($st.history) + @([pscustomobject]@{ attempt = $n; kind = $kind; started = $st.started })
    Save-State $dir $st
    $cmd = if ($kind -eq 'resume') { $job.resume_command } else { $job.command }
    Log "$(Split-Path -Leaf $dir): attempt $n ($kind) wrapper pid $($proc.Id): $(@($cmd) -join ' ')"
    Await-Attempt $dir $job $st $proc
}

# Waits for the current attempt to end and settles the job. $wrapper is the attempt's live
# wrapper process, or $null when it is gone.
function Await-Attempt([string]$dir, $job, $st, $wrapper) {
    $id = Split-Path -Leaf $dir
    $n = [int]$st.attempts
    if ($wrapper) { $wrapper.WaitForExit() }
    $rec = Read-JsonIf (Join-Path $dir "exit-$n.json")
    if (-not $rec) {
        $a = Read-JsonIf (Join-Path $dir "attempt-$n.json")
        $child = if ($a) { Find-Live $a.pid $a.proc_start } else { $null }
        if ($child) {
            Log "${id}: the wrapper is gone, adopting job pid $($child.Id)"
            $child.WaitForExit()
            Record-Exit $dir $n $child.ExitCode
            $rec = Read-Json (Join-Path $dir "exit-$n.json")
        } elseif ($wrapper) {
            # The wrapper died with the job and wrote nothing: likely a shutdown, which may end
            # this launcher next. Don't resume now; the next launcher settles it.
            Log "${id}: attempt $n ended without an exit record, leaving it to the next launcher"
            $script:Defer = $true
            return
        }
    }
    Settle $dir $job $st $rec
}

# Ends attempt n from its exit record ($null: none, so it was interrupted): finishes the job or
# resumes it.
function Settle([string]$dir, $job, $st, $rec) {
    $id = Split-Path -Leaf $dir
    $last = $st.history[-1]
    $st.Remove('pid'); $st.Remove('proc_start')
    if ($rec -and $rec.error) {
        if ($last) { $last | Add-Member -Force ended $rec.ended }
        Finish-Job $dir $st 'failed' ([string]$rec.error)
        return
    }
    if ($rec) {
        $code = [int]$rec.exit_code
        $st.exit_code = $code
        if ($last) { $last | Add-Member -Force ended $rec.ended; $last | Add-Member -Force exit_code $code }
        if ($code -eq 0) { Finish-Job $dir $st 'succeeded' $null; return }
        if (-not ($job.resume -and $Interrupts -contains $code)) { Finish-Job $dir $st 'failed' $null; return }
        $why = "ended from outside (exit code $code)"
    } else {
        if ($last) { $last | Add-Member -Force interrupted (Now) }
        $why = 'process gone'
    }
    $max = if ($job.max_resumes -ne $null) { [int]$job.max_resumes } else { 0 }
    if (-not $job.resume) { Finish-Job $dir $st 'interrupted' "$why and the job is not resumable"; return }
    if ([int]$st.resumes -ge $max) { Finish-Job $dir $st 'interrupted' "$why and all $max resumes used"; return }
    Log "${id}: $why, resuming"
    Run-Attempt $dir $job $st 'resume'
}

function Load-Job([string]$dir) {
    $job = Read-Json (Join-Path $dir 'job.json')
    # @($null) has one element, so check the first element, not the count.
    if (-not @($job.command)[0]) { throw 'job.json: command is empty' }
    if ($job.resume -and -not @($job.resume_command)[0]) { throw 'job.json: resume is true but resume_command is empty' }
    $job
}

function Run-Running([string]$dir) {
    $id = Split-Path -Leaf $dir
    $st = Load-State $dir
    # Settled, but the launcher died before moving it.
    if ($Final -contains $st.status) { if (Move-Done $dir) { Log "${id}: already $($st.status), moved to done" }; return }
    try { $job = Load-Job $dir } catch { Finish-Job $dir $st 'invalid' "$_"; return }
    # Moved here, but the launcher died before starting it.
    if ([int]$st.attempts -eq 0) { Run-Attempt $dir $job $st 'start'; return }
    $wrapper = Find-Live $st.pid $st.proc_start
    if ($wrapper) { Log "${id}: adopting wrapper pid $($wrapper.Id)" }
    Await-Attempt $dir $job $st $wrapper
}

function Run-Queued([string]$dir) {
    $dir = Move-Job $dir 'running'
    $st = Load-State $dir
    try { $job = Load-Job $dir } catch { Finish-Job $dir $st 'invalid' "$_"; return }
    Run-Attempt $dir $job $st 'start'
}

# Callers wrap the call in @(): PowerShell unrolls a one-element array returned by a function.
function Job-Dirs([string]$which) {
    (Get-ChildItem -LiteralPath $Dirs[$which] -Directory | Sort-Object Name | ForEach-Object { $_.FullName })
}

function Lock-Held {
    try { $f = [IO.File]::Open($LockPath, 'OpenOrCreate', 'ReadWrite', 'None'); $f.Close(); $false }
    catch [IO.IOException] { $true }
}

if ($Status) {
    $rows = @()
    foreach ($which in 'incoming', 'queue', 'running', 'done') {
        foreach ($dir in @(Job-Dirs $which)) {
            $row = [ordered]@{ id = (Split-Path -Leaf $dir); folder = $which }
            try {
                $st = Load-State $dir
                $row.status = if ($which -eq 'incoming') { 'incoming' } else { $st.status }
                foreach ($k in 'attempts', 'resumes', 'exit_code', 'started', 'ended', 'error') { $row[$k] = $st[$k] }
                if ($which -eq 'running' -and $st.attempts) {
                    $a = Read-JsonIf (Join-Path $dir "attempt-$($st.attempts).json")
                    if ($a) { $row.job_pid = $a.pid }
                }
            } catch { $row.status = 'unreadable'; $row.error = "$_" }
            $rows += [pscustomobject]$row
        }
    }
    $out = [pscustomobject]@{ launcher_running = (Lock-Held); jobs = $rows }
    [Console]::Out.Write((ConvertTo-Json -InputObject $out -Depth 5 -Compress))
    exit 0
}

try {
    $lock = [IO.File]::Open($LockPath, 'OpenOrCreate', 'ReadWrite', 'None')
} catch [IO.IOException] {
    exit 0  # another launcher is running
}
$script:Defer = $false
try {
    while (-not $script:Defer) {
        $running = @(Job-Dirs 'running')
        if ($running.Count -gt 0) { Run-Running $running[0]; continue }
        $queued = @(Job-Dirs 'queue')
        if ($queued.Count -eq 0) { break }
        Run-Queued $queued[0]
    }
} catch {
    Log "launcher error: $_ $($_.ScriptStackTrace)"
    exit 1
} finally {
    $lock.Close()
}
