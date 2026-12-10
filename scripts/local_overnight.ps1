[CmdletBinding()]
param(
    [ValidateSet("smoke", "balanced", "max", "overnight")]
    [string]$Scale = "overnight",
    [string]$Stages = "all",
    [ValidateSet("6max", "hu", "both")]
    [string]$PsroTarget = "6max",
    [int]$Workers = 6,
    [int]$TorchThreads = 4,
    [int]$Seed = 202608,
    [double]$MaxRuntimeMin = 0,
    [switch]$Resume,
    [switch]$KeepData,
    [switch]$NoPromote
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$workDir = Join-Path $repoRoot ".train_work"
New-Item -ItemType Directory -Path $workDir -Force | Out-Null

# Keep all temp artifacts inside .train_work and prevent stale checkpoint overrides
$env:TEMP = $workDir
$env:TMP = $workDir
Remove-Item Env:POKER_CHECKPOINT_DIR -ErrorAction SilentlyContinue

$activeRunPath = Join-Path $workDir "active_run.json"
$runId = $null
if ($Resume -and (Test-Path $activeRunPath)) {
    try {
        $activeObj = Get-Content $activeRunPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($activeObj.run_id) {
            $runId = [string]$activeObj.run_id
        }
    } catch {
        $runId = $null
    }
}
if (-not $runId) {
    $runId = Get-Date -Format "yyyyMMdd_HHmmss"
}

$runDir = Join-Path (Join-Path $workDir "runs") $runId
New-Item -ItemType Directory -Path $runDir -Force | Out-Null
$logPath = Join-Path $runDir "run.log"

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

public static class PowerHelper {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);

    public static void KeepAwake() {
        SetThreadExecutionState(0x80000001u);
    }

    public static void AllowSleep() {
        SetThreadExecutionState(0x80000000u);
    }
}
"@

$pyArgs = @(
    (Join-Path $repoRoot "scripts\colab_train.py"),
    "--repo-dir", $repoRoot,
    "--work-dir", $workDir,
    "--scale", $Scale,
    "--stages", $Stages,
    "--psro-target", $PsroTarget,
    "--workers", "$Workers",
    "--torch-threads", "$TorchThreads",
    "--seed", "$Seed",
    "--max-runtime-min", "$MaxRuntimeMin",
    "--run-id", $runId,
    "--apply-latency-winner",
    "--apply-flop-winner"
)
if ($Resume) { $pyArgs += "--resume" }
if ($KeepData) { $pyArgs += "--keep-data" }
if ($NoPromote) { $pyArgs += "--no-promote" }

$exitCode = 1
try {
    [void][PowerHelper]::KeepAwake()
    $ErrorActionPreference = "Continue"
    & python @pyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $logPath -Append
    $exitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = "Stop"
    [void][PowerHelper]::AllowSleep()
}

exit $exitCode
