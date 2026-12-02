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
# Requests: -Cancel <id> and -Prune <days> only write a request file to requests\ (and -Prune
# -DryRun only lists); the launcher holding the lock acts on them, between jobs and while it
# waits on one, and moves each to requests\done\ with its result. A cancel kills the job's
# process tree and ends it `cancelled`, never resumed. A prune deletes done\ job folders that
# ended more than <days> days ago, by paths it builds and checks itself.
#
# PowerShell 5.1, Windows' own: no newer syntax.
param(
    [string]$Root = $PSScriptRoot,
    [switch]$Status,
    # Request modes: ask the launcher to cancel a job, or to prune done\ (-DryRun: list only).
    [string]$Cancel,
    [int]$Prune,
    [switch]$DryRun,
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
$Final = @('succeeded', 'failed', 'interrupted', 'invalid', 'cancelled')
# Exit codes of a process ended from outside rather than by itself: STATUS_CONTROL_C_EXIT
# (0xC000013A, a console's ctrl/close/shutdown event) and DBG_TERMINATE_PROCESS (0x40010004).
# A resumable job that exits with one is treated as interrupted. -1 (Stop-Process, or a kill) is
# not one of them, so a job stopped by hand fails rather than resumes.
$Interrupts = @(-1073741510, 1073807364)

# Job ids as launch.py makes them; also what a request may name and what a prune may delete.
$IdPattern = '^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\z'

$Dirs = @{}
foreach ($d in 'incoming', 'queue', 'running', 'done', 'requests') {
    $Dirs[$d] = Join-Path $Root $d
    if (-not (Test-Path -LiteralPath $Dirs[$d])) { $null = New-Item -ItemType Directory -Path $Dirs[$d] }
}
$Dirs.handled = Join-Path $Dirs.requests 'done'
if (-not (Test-Path -LiteralPath $Dirs.handled)) { $null = New-Item -ItemType Directory -Path $Dirs.handled }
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
            Log "$(Split-Path -Leaf $dir): settled but can't move to done ($($_.Exception.Message)); a process may still hold a file in it. Leaving it in $(Split-Path -Leaf (Split-Path -Parent $dir))\ for the next launcher"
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
    $script:Current = @{ dir = $dir; st = $st }
    if ($wrapper) { Wait-Proc $wrapper $st }
    if ($st.cancel_requested) { Cancel-Running $dir $st; return }
    $rec = Read-JsonIf (Join-Path $dir "exit-$n.json")
    if (-not $rec) {
        $a = Read-JsonIf (Join-Path $dir "attempt-$n.json")
        $child = if ($a) { Find-Live $a.pid $a.proc_start } else { $null }
        if ($child) {
            Log "${id}: the wrapper is gone, adopting job pid $($child.Id)"
            Wait-Proc $child $st
            if ($st.cancel_requested) { Cancel-Running $dir $st; return }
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

# Waits for $proc to exit, acting on requests meanwhile. Returns early once $st has a cancel
# request (Handle-Cancel sets it on this same object).
function Wait-Proc($proc, $st) {
    while (-not $proc.WaitForExit(2000)) {
        Handle-Requests
        if ($st.cancel_requested) { return }
    }
}

# -- cancel -------------------------------------------------------------------------------------

# pid -> parent pid of every process, from a Toolhelp snapshot: Get-Process has no parent in 5.1,
# and WMI (Get-CimInstance, taskkill /T) refuses claude's ssh logon.
function Get-ParentMap {
    if (-not ('LaunchToolhelp' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public static class LaunchToolhelp {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct PROCESSENTRY32W {
        public uint dwSize; public uint cntUsage; public uint th32ProcessID; public IntPtr th32DefaultHeapID;
        public uint th32ModuleID; public uint cntThreads; public uint th32ParentProcessID; public int pcPriClassBase;
        public uint dwFlags; [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 260)] public string szExeFile;
    }
    [DllImport("kernel32.dll", SetLastError = true)] static extern IntPtr CreateToolhelp32Snapshot(uint flags, uint pid);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)] static extern bool Process32FirstW(IntPtr snap, ref PROCESSENTRY32W e);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)] static extern bool Process32NextW(IntPtr snap, ref PROCESSENTRY32W e);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    public static Dictionary<int, int> Parents() {
        var map = new Dictionary<int, int>();
        IntPtr snap = CreateToolhelp32Snapshot(2, 0);  // TH32CS_SNAPPROCESS
        if (snap == new IntPtr(-1)) throw new System.ComponentModel.Win32Exception();
        try {
            var e = new PROCESSENTRY32W();
            e.dwSize = (uint)Marshal.SizeOf(typeof(PROCESSENTRY32W));
            for (bool ok = Process32FirstW(snap, ref e); ok; ok = Process32NextW(snap, ref e))
                map[(int)e.th32ProcessID] = (int)e.th32ParentProcessID;
        } finally { CloseHandle(snap); }
        return map;
    }
}
'@
    }
    , [LaunchToolhelp]::Parents()
}

# The live processes in the trees under $roots (Process objects or $null): each root, and each
# process whose parent is in a tree and that started after that parent (so a reused pid isn't
# taken for a child). A child whose parent already exited isn't found.
function Get-Tree($roots) {
    $kids = @{}
    foreach ($kv in (Get-ParentMap).GetEnumerator()) {
        if ($kv.Key -eq $kv.Value) { continue }
        if (-not $kids.ContainsKey($kv.Value)) { $kids[$kv.Value] = New-Object System.Collections.ArrayList }
        $null = $kids[$kv.Value].Add($kv.Key)
    }
    $tree = @{}  # not [ordered]: that indexes an int key by position
    $todo = New-Object System.Collections.Queue
    foreach ($r in $roots) { if ($r -and -not $tree.ContainsKey($r.Id)) { $tree[$r.Id] = $r; $todo.Enqueue($r) } }
    while ($todo.Count -gt 0) {
        $p = $todo.Dequeue()
        if (-not $kids.ContainsKey($p.Id)) { continue }
        foreach ($c in $kids[$p.Id]) {
            if ($tree.ContainsKey($c)) { continue }
            $cp = Get-Process -Id $c -ErrorAction SilentlyContinue
            if (-not $cp) { continue }
            try { if ($cp.StartTime -lt $p.StartTime) { continue } } catch { continue }
            $tree[$c] = $cp
            $todo.Enqueue($cp)
        }
    }
    @($tree.Values)
}

# Kills the current attempt's wrapper (first, so it records no exit), its job and their process
# trees. Returns the pids that are still alive afterwards.
function Stop-Attempt([string]$dir, $st) {
    $wrapper = Find-Live $st.pid $st.proc_start
    $n = [int]$st.attempts
    $a = if ($n -gt 0) { Read-JsonIf (Join-Path $dir "attempt-$n.json") } else { $null }
    $job = if ($a) { Find-Live $a.pid $a.proc_start } else { $null }
    $procs = @(Get-Tree @($wrapper, $job))
    # The wrapper first, and waited on, so it can't record an exit for a job that ends cancelled.
    if ($wrapper) {
        try { $wrapper.Kill(); $null = $wrapper.WaitForExit(10000) } catch { }
    }
    foreach ($p in $procs) {
        if ($wrapper -and $p.Id -eq $wrapper.Id) { continue }
        try { $p.Kill() } catch { }
    }
    $left = @()
    foreach ($p in $procs) {
        try { if (-not $p.WaitForExit(10000)) { $left += $p.Id } } catch { }
    }
    if ($procs.Count) { Log "$(Split-Path -Leaf $dir): stopped pids $(@($procs | ForEach-Object { $_.Id }) -join ' ')" }
    $left
}

# Ends a running\ job that has a cancel request: kills what is left of it and settles it as
# cancelled, never resumed.
function Cancel-Running([string]$dir, $st) {
    $left = @(Stop-Attempt $dir $st)
    $st.Remove('pid'); $st.Remove('proc_start')
    $last = $st.history[-1]
    if ($last) { $last | Add-Member -Force cancelled (Now) }
    $why = if ($left.Count) { "still running after the kill: pids $($left -join ' ')" } else { $null }
    Finish-Job $dir $st 'cancelled' $why
}

# A cancel request: a queued job is moved to done\ as cancelled; a running one gets
# cancel_requested, and the launcher waiting on it (Wait-Proc) or the next Run-Running ends it.
function Handle-Cancel([string]$id) {
    if ($id -notmatch $IdPattern) { return "not a job id: '$id'" }
    $q = Join-Path $Dirs.queue $id
    if (Test-Path -LiteralPath $q) {
        $st = Load-State $q
        $st.status = 'cancelled'
        $st.ended = Now
        Save-State $q $st
        Log "${id}: cancelled while queued"
        if (Move-Done $q) { return 'cancelled while queued' }
        return 'cancelled while queued; not yet moved to done'
    }
    $r = Join-Path $Dirs.running $id
    if (Test-Path -LiteralPath $r) {
        $st = if ($script:Current -and (Split-Path -Leaf $script:Current.dir) -eq $id) { $script:Current.st } else { Load-State $r }
        if ($Final -contains $st.status) { return "already $($st.status)" }
        if (-not $st.cancel_requested) {
            $st.cancel_requested = Now
            Save-State $r $st
        }
        Log "${id}: cancel requested"
        return 'cancelling'
    }
    "no queued or running job $id"
}

# -- prune --------------------------------------------------------------------------------------

function Parse-Utc([string]$s) {
    $t = [DateTime]::MinValue
    $styles = [Globalization.DateTimeStyles]'AssumeUniversal, AdjustToUniversal'
    if ([DateTime]::TryParse($s, [Globalization.CultureInfo]::InvariantCulture, $styles, [ref]$t)) { $t } else { $null }
}

# done\ job folders that ended more than $days days ago, by state.json's `ended`. A folder
# without one, a link, or a name that isn't a job id is never a candidate.
function Prune-Candidates([int]$days) {
    $cutoff = (Get-Date).ToUniversalTime().AddDays(-$days)
    foreach ($d in @(Get-ChildItem -LiteralPath $Dirs.done -Directory -Force | Sort-Object Name)) {
        if ($d.Name -notmatch $IdPattern -or ($d.Attributes -band [IO.FileAttributes]::ReparsePoint)) { continue }
        $st = $null
        try { $st = Read-JsonIf (Join-Path $d.FullName 'state.json') } catch { }
        $ended = if ($st) { Parse-Utc ([string]$st.ended) } else { $null }
        if (-not $ended -or $ended -ge $cutoff) { continue }
        [pscustomobject]@{ id = $d.Name; ended = [string]$st.ended }
    }
}

# Deletes a folder's contents and the folder. A link inside it (junction, symlink) is removed
# itself, never followed.
function Remove-Tree([string]$path) {
    foreach ($e in [IO.Directory]::GetFileSystemEntries($path)) {
        $attr = [IO.File]::GetAttributes($e)
        if ($attr -band [IO.FileAttributes]::ReparsePoint) {
            if ($attr -band [IO.FileAttributes]::Directory) { [IO.Directory]::Delete($e, $false) } else { [IO.File]::Delete($e) }
        } elseif ($attr -band [IO.FileAttributes]::Directory) {
            Remove-Tree $e
        } else {
            if ($attr -band [IO.FileAttributes]::ReadOnly) { [IO.File]::SetAttributes($e, [IO.FileAttributes]::Normal) }
            [IO.File]::Delete($e)
        }
    }
    [IO.Directory]::Delete($path, $false)
}

# Deletes the done\ job folder $id. The path is built here from done\ and a checked id, and must
# still be that after normalising (Windows drops trailing dots and spaces), so nothing outside
# done\ can be named.
function Remove-DoneJob([string]$id) {
    if ($id -notmatch $IdPattern) { throw "not a job id: '$id'" }
    $done = [IO.Path]::GetFullPath($Dirs.done).TrimEnd('\')
    $path = $done + '\' + $id
    if ([IO.Path]::GetFullPath($path) -ne $path) { throw "$path normalises to another path" }
    $item = Get-Item -LiteralPath $path -Force
    if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw "$path is not a plain folder" }
    Remove-Tree $path
}

# A prune request: deletes the candidates, and handled requests older than $days.
function Handle-Prune($days) {
    if (-not ("$days" -match '^\d+$') -or [int]$days -lt 1) { return "older_than_days must be a whole number of days, at least 1: '$days'" }
    $days = [int]$days
    $deleted = @(); $failed = @()
    foreach ($c in @(Prune-Candidates $days)) {
        try { Remove-DoneJob $c.id; $deleted += $c.id; Log "$($c.id): pruned (ended $($c.ended))" }
        catch { $failed += [pscustomobject]@{ id = $c.id; error = "$_" }; Log "$($c.id): can't prune: $_" }
    }
    $cutoff = (Get-Date).ToUniversalTime().AddDays(-$days)
    $handled = [IO.Path]::GetFullPath($Dirs.handled).TrimEnd('\')
    foreach ($f in @(Get-ChildItem -LiteralPath $handled -File -Force)) {
        if ($f.LastWriteTimeUtc -lt $cutoff -and $f.Name -like '*.json' -and $f.DirectoryName -eq $handled) {
            try { [IO.File]::Delete($f.FullName) } catch { }
        }
    }
    [pscustomobject]@{ older_than_days = $days; deleted = $deleted; failed = $failed }
}

# -- requests -----------------------------------------------------------------------------------

# Acts on each request in requests\, oldest first, and moves it to requests\done\ with its result.
# A request that fails is recorded with its error; it never stops the launcher.
function Handle-Requests {
    foreach ($f in @(Get-ChildItem -LiteralPath $Dirs.requests -File | Where-Object { $_.Name -like '*.json' } | Sort-Object Name)) {
        $req = $null
        try {
            $req = Read-Json $f.FullName
            $result = switch ([string]$req.action) {
                'cancel' { Handle-Cancel ([string]$req.job) }
                'prune' { Handle-Prune $req.older_than_days }
                default { "unknown action '$($req.action)'" }
            }
        } catch { $result = "error: $_" }
        try {
            Write-Json (Join-Path $Dirs.handled $f.Name) ([pscustomobject]@{ request = $req; handled = (Now); result = $result })
            [IO.File]::Delete($f.FullName)
            Log "request $($f.Name) handled"
        } catch { Log "request $($f.Name): can't move to requests\done: $_" }
    }
}

# Request modes write one request for the launcher to act on, named so they sort in order.
function Write-Request($req) {
    $name = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfff') + "Z-$PID-$($req.action).json"
    Write-Json (Join-Path $Dirs.requests $name) $req
    $name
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
    # Asked to cancel, but the launcher that took the request didn't finish it.
    if ($st.cancel_requested) { Cancel-Running $dir $st; return }
    try { $job = Load-Job $dir } catch { Finish-Job $dir $st 'invalid' "$_"; return }
    # Moved here, but the launcher died before starting it.
    if ([int]$st.attempts -eq 0) { Run-Attempt $dir $job $st 'start'; return }
    $wrapper = Find-Live $st.pid $st.proc_start
    if ($wrapper) { Log "${id}: adopting wrapper pid $($wrapper.Id)" }
    Await-Attempt $dir $job $st $wrapper
}

function Run-Queued([string]$dir) {
    $st = Load-State $dir
    # Cancelled while queued, but the move to done failed: never run it.
    if ($Final -contains $st.status) {
        if (Move-Done $dir) { Log "$(Split-Path -Leaf $dir): already $($st.status), moved to done" }
        return
    }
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
                foreach ($k in 'attempts', 'resumes', 'exit_code', 'started', 'ended', 'error', 'cancel_requested') { $row[$k] = $st[$k] }
                if ($which -eq 'running' -and $st.attempts) {
                    $a = Read-JsonIf (Join-Path $dir "attempt-$($st.attempts).json")
                    if ($a) { $row.job_pid = $a.pid }
                }
            } catch { $row.status = 'unreadable'; $row.error = "$_" }
            $rows += [pscustomobject]$row
        }
    }
    $pending = @(Get-ChildItem -LiteralPath $Dirs.requests -File | Where-Object { $_.Name -like '*.json' } | Sort-Object Name | ForEach-Object { $_.Name })
    $out = [pscustomobject]@{ launcher_running = (Lock-Held); jobs = $rows; requests = $pending }
    [Console]::Out.Write((ConvertTo-Json -InputObject $out -Depth 5 -Compress))
    exit 0
}

function Fail([string]$msg) { [Console]::Error.WriteLine($msg); exit 2 }

if ($Cancel) {
    if ($Cancel -notmatch $IdPattern) { Fail "not a job id: $Cancel" }
    $where = @('queue', 'running' | Where-Object { Test-Path -LiteralPath (Join-Path $Dirs[$_] $Cancel) })
    if (-not $where[0]) { Fail "no queued or running job $Cancel" }
    $name = Write-Request ([pscustomobject]@{ action = 'cancel'; job = $Cancel; requested = (Now) })
    [Console]::Out.Write((ConvertTo-Json -Compress -InputObject ([pscustomobject]@{ request = $name; folder = $where[0] })))
    exit 0
}

if ($PSBoundParameters.ContainsKey('Prune')) {
    if ($Prune -lt 1) { Fail '-Prune takes a number of days, at least 1' }
    $candidates = @(Prune-Candidates $Prune)
    $name = if ($DryRun) { $null } else { Write-Request ([pscustomobject]@{ action = 'prune'; older_than_days = $Prune; requested = (Now) }) }
    [Console]::Out.Write((ConvertTo-Json -Compress -Depth 4 -InputObject ([pscustomobject]@{ request = $name; dry_run = [bool]$DryRun; candidates = $candidates })))
    exit 0
}

try {
    $lock = [IO.File]::Open($LockPath, 'OpenOrCreate', 'ReadWrite', 'None')
} catch [IO.IOException] {
    exit 0  # another launcher is running
}
$script:Defer = $false
$script:Current = $null  # @{ dir; st } of the job being waited on, for Handle-Cancel
try {
    while (-not $script:Defer) {
        $script:Current = $null
        Handle-Requests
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
