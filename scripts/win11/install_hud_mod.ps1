#requires -Version 5.1
<#
.SYNOPSIS
    Install the BalatroFSD_HUD companion Steamodded mod into Windows 11 Balatro Mods folder.

.DESCRIPTION
    Copies mods\BalatroFSD_HUD\ to %APPDATA%\Balatro\Mods\BalatroFSD_HUD\ (or -TargetDir).
    Designed to run alongside coder/balatrobot with zero conflicts.

.EXAMPLE
    .\scripts\win11\install_hud_mod.ps1
#>
[CmdletBinding()]
param(
    [string]$TargetDir = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$SourceDir = Join-Path $RepoRoot "mods\BalatroFSD_HUD"

if (-not (Test-Path $SourceDir)) {
    throw "Source mod directory not found: $SourceDir"
}

if (-not $TargetDir) {
    if (-not $env:APPDATA) {
        throw "APPDATA environment variable is not set; specify -TargetDir explicitly."
    }
    $TargetDir = Join-Path $env:APPDATA "Balatro\Mods\BalatroFSD_HUD"
}

if (-not (Test-Path $TargetDir)) {
    New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
}

Copy-Item -Path (Join-Path $SourceDir "*") -Destination $TargetDir -Recurse -Force
Write-Host "[win11] Installed BalatroFSD_HUD to $TargetDir"
Write-Host "[win11] Restart Balatro to load the HUD mod (F8: Pause/Resume, F9: Auto-Restart)."
