# D6 memory-writer bench (X20): llama-server for the L-family arms, run as a TheaterPC launcher
# job (docs/pc-launcher.md). bench/server.py submits it with every setting explicit:
#   powershell -NoProfile -ExecutionPolicy Bypass -File serve.ps1 -Root D:\research\llm
#     -Build b12843 -ModelFile <gguf> -MmProjFile <gguf>|none -NCpuMoe 29 -Ctx 65536 -Parallel 4
#     -KvPerSlot 32768 -ReasoningBudget 2048 -BudgetMessage on|none -Port 8080
# The server runs in the foreground, so the job lives as long as the server; its output goes to
# the job's stdout log. The runner stops it by stopping the job's process and llama-server.
# PowerShell 5.1.
param(
  [Parameter(Mandatory)][string]$Root,
  [Parameter(Mandatory)][string]$Build,
  [Parameter(Mandatory)][string]$ModelFile,
  [Parameter(Mandatory)][string]$MmProjFile,
  [Parameter(Mandatory)][int]$NCpuMoe,
  [Parameter(Mandatory)][int]$Ctx,
  [Parameter(Mandatory)][int]$Parallel,
  [Parameter(Mandatory)][int]$KvPerSlot,
  [Parameter(Mandatory)][int]$ReasoningBudget,
  [Parameter(Mandatory)][ValidateSet('on','none')][string]$BudgetMessage,
  [Parameter(Mandatory)][int]$Port
)
$ErrorActionPreference = 'Stop'
# D6-THINK a; the same text as bench/server.py BUDGET_MESSAGE (checks/check_runner, guards).
$Message = 'Thinking budget reached. Stop thinking and answer now with the JSON object.'
$bin = Join-Path $Root "llama.cpp-$Build\llama-server.exe"
$model = Join-Path $Root "models\$ModelFile"
foreach ($f in @($bin, $model)) { if (-not (Test-Path -LiteralPath $f)) { Write-Output "missing $f"; exit 3 } }
if (@(Get-Process -Name llama-server -ErrorAction SilentlyContinue).Count -gt 0) {
  Write-Output 'a llama-server is already running: refusing to start a second one'
  exit 3
}
$sa = @('-m', $model, '--host', '127.0.0.1', '--port', "$Port", '-ngl', '99', '--flash-attn', 'on',
        '--fit', 'off', '-c', "$Ctx", '-np', "$Parallel", '--kv-unified', '--kv-unified-per-slot', "$KvPerSlot",
        '-t', '8', '--jinja', '--reasoning', 'on', '--reasoning-format', 'deepseek',
        '--reasoning-budget', "$ReasoningBudget", '--cache-prompt', '--no-webui', '--metrics')
if ($BudgetMessage -eq 'on') { $sa += @('--reasoning-budget-message', $Message) }
if ($NCpuMoe -gt 0) { $sa += @('--n-cpu-moe', "$NCpuMoe") }
if ($MmProjFile -ne 'none') {
  $mm = Join-Path $Root "models\$MmProjFile"
  if (-not (Test-Path -LiteralPath $mm)) { Write-Output "missing $mm"; exit 3 }
  $sa += @('--mmproj', $mm)
}
Write-Output "llama-server $($sa -join ' ')"
# PowerShell 5.1 turns a native program's stderr into error records; with Stop they'd end the job.
$ErrorActionPreference = 'Continue'
& $bin @sa 2>&1 | ForEach-Object { "$_" }
exit $LASTEXITCODE
