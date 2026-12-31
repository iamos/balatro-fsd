#requires -Version 5.1
<#
.SYNOPSIS
    Launch the Balatro FSD BalatroBot adapter on Windows 11.

.DESCRIPTION
    Resolves the repository root from this script location, detects whether PyTorch
    sees a CUDA device when -Device auto is used (falling back to CPU), and runs
    scripts/run_balatrobot_agent.py with the selected checkpoint/URL/mode.

.EXAMPLE
    .\scripts\win11\start_balatrobot_agent.ps1 `
        -Checkpoint artifacts\entity_token_v43_p3_psp_seg1.pt `
        -Url http://127.0.0.1:12346 -Mode step

.EXAMPLE
    .\scripts\win11\start_balatrobot_agent.ps1 `
        -Checkpoint artifacts\entity_token_v43_p3_psp_seg1.pt `
        -Url http://<WIN11_HOST>:12346 -Mode auto -AutoRestart -Deck RED -Stake WHITE
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,

    [string]$Url = "http://127.0.0.1:12346",

    [ValidateSet("auto", "step")]
    [string]$Mode = "step",

    [ValidateSet("auto", "cpu", "cuda", "mps")]
    [string]$Device = "auto",

    [double]$DelayMs = 300,

    [double]$TimeoutS = 30.0,

    [int]$MaxSteps = 0,

    [switch]$AutoRestart,

    [switch]$NoAutoRestart,

    [switch]$NoRepeatLastRun,

    [double]$RestartDelayS = 2.0,

    [string]$Deck = "RED",

    [string]$Stake = "WHITE",

    [string]$Seed = "",

    [string]$HudDir = "",

    [switch]$NoUseEma,

    [switch]$DryRun,

    [string]$DumpGamestate = "",

    [string]$LogJsonl = "",

    [string]$SingleInstanceLock = "",

    [ValidateSet("balatrobot", "exporter")]
    [string]$StateSource = "exporter",

    [ValidateRange(1, 65535)]
    [int]$ExporterPort = 47830,

    [string]$ExporterFallbackPath = "",

    [switch]$NoExporterFallbackBalatrobot,

    [switch]$EnableLiveOverlapPimc,

    [switch]$NoLiveOverlapPimc,

    [string]$Python = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RepoRoot

if (-not $Python) {
    $VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $VenvPython) {
        $Python = $VenvPython
    } else {
        $Python = "python"
    }
}

if (-not [System.IO.Path]::IsPathRooted($Checkpoint)) {
    $Candidate = Join-Path $RepoRoot $Checkpoint
    if (Test-Path $Candidate) {
        $Checkpoint = $Candidate
    }
}

$ResolvedDevice = $Device
if ($Device -eq "auto") {
    $ResolvedDevice = "cpu"
    try {
        $Probe = & $Python -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')" 2>$null
        if (($LASTEXITCODE -eq 0) -and $Probe -and ($Probe.Trim() -eq "cuda")) {
            $ResolvedDevice = "cuda"
        }
    } catch {
        $ResolvedDevice = "cpu"
    }
}

$env:PYTHONPATH = Join-Path $RepoRoot "src"
$env:PYTHONUTF8 = "1"

$AgentArgs = @(
    "scripts\run_balatrobot_agent.py",
    "--checkpoint", $Checkpoint,
    "--url", $Url,
    "--device", $ResolvedDevice,
    "--mode", $Mode,
    "--delay-ms", "$DelayMs",
    "--timeout-s", "$TimeoutS",
    "--max-steps", "$MaxSteps",
    "--restart-delay-s", "$RestartDelayS",
    "--deck", $Deck,
    "--stake", $Stake
)
# Default is single-run. Auto-restart is opt-in via -AutoRestart; -NoAutoRestart
# remains accepted and wins for backward compatibility.
$AutoRestartEnabled = $false
if ($PSBoundParameters.ContainsKey("AutoRestart") -and $AutoRestart) {
    $AutoRestartEnabled = $true
}
if ($NoAutoRestart) {
    $AutoRestartEnabled = $false
}
$RepeatLastRunEnabled = (-not $NoRepeatLastRun) -and $AutoRestartEnabled
if ($AutoRestartEnabled) {
    $AgentArgs += "--auto-restart"
} else {
    $AgentArgs += "--no-auto-restart"
}
if ($RepeatLastRunEnabled) {
    $AgentArgs += "--repeat-last-run"
}
if ($Seed) {
    $AgentArgs += @("--seed", $Seed)
}
if ($HudDir) {
    $AgentArgs += @("--hud-dir", $HudDir)
}
if (-not $SingleInstanceLock) {
    if ($HudDir) {
        $SingleInstanceLock = Join-Path $HudDir "fsd_agent.lock"
    } elseif ($env:APPDATA) {
        $SingleInstanceLock = Join-Path $env:APPDATA "Balatro\Mods\BalatroFSD_HUD\fsd_agent.lock"
    } else {
        $SingleInstanceLock = Join-Path $RepoRoot "artifacts\fsd_agent.lock"
    }
}
$AgentArgs += @("--single-instance-lock", $SingleInstanceLock)
if ($NoUseEma) {
    $AgentArgs += "--no-use-ema"
} else {
    $AgentArgs += "--use-ema"
}
if ($DryRun) {
    $AgentArgs += "--dry-run"
}
if ($DumpGamestate) {
    $AgentArgs += @("--dump-gamestate", $DumpGamestate)
}
if ($LogJsonl) {
    $AgentArgs += @("--log-jsonl", $LogJsonl)
}
$AgentArgs += @("--state-source", $StateSource)
$AgentArgs += @("--exporter-port", "$ExporterPort")
$LiveOverlapPimcEnabled = $false
if ($PSBoundParameters.ContainsKey("EnableLiveOverlapPimc") -and $EnableLiveOverlapPimc) {
    $LiveOverlapPimcEnabled = $true
}
if ($NoLiveOverlapPimc) {
    $LiveOverlapPimcEnabled = $false
}
if ($StateSource -ne "exporter") {
    $LiveOverlapPimcEnabled = $false
}
if ($StateSource -eq "exporter") {
    if ($ExporterFallbackPath) {
        $AgentArgs += @("--exporter-fallback-path", $ExporterFallbackPath)
    }
    if ($NoExporterFallbackBalatrobot) {
        $AgentArgs += "--no-exporter-fallback-balatrobot"
    } else {
        $AgentArgs += "--exporter-fallback-balatrobot"
    }
    # Default is OFF so Live matches Sim pure-policy 100%. Overlapped anytime
    # PIMC is opt-in via -EnableLiveOverlapPimc; -NoLiveOverlapPimc remains
    # accepted and wins for backward compatibility.
    if ($LiveOverlapPimcEnabled) {
        $AgentArgs += "--live-overlap-pimc"
    }
}

Write-Host "[win11] device=$ResolvedDevice url=$Url mode=$Mode timeout_s=$TimeoutS auto_restart=$AutoRestartEnabled repeat_last_run=$RepeatLastRunEnabled state_source=$StateSource live_overlap_pimc=$LiveOverlapPimcEnabled checkpoint=$Checkpoint"
& $Python -u @AgentArgs
exit $LASTEXITCODE
