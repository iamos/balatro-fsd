#requires -Version 5.1
<#
.SYNOPSIS
    Install the BalatroFSD_HUD companion Steamodded mod into Windows 11 Balatro Mods folder.

.DESCRIPTION
    Copies mods\BalatroFSD_HUD\ to %APPDATA%\Balatro\Mods\BalatroFSD_HUD\ (or -TargetDir).
    Records the repository root in fsd_hud_config.json (merged, preserving existing
    settings such as auto_launch/auto_sync_launch) and fsd_repo_root.txt so the HUD
    can start scripts\win11\sync_and_launch_live.ps1 hidden on mod load.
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
if (Test-Path -LiteralPath $RepoRoot) {
    $RepoRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
}
$SourceDir = Join-Path $RepoRoot "mods\BalatroFSD_HUD"
$LauncherScript = Join-Path $RepoRoot "scripts\win11\sync_and_launch_live.ps1"

if (-not (Test-Path $SourceDir)) {
    throw "Source mod directory not found: $SourceDir"
}
if (-not (Test-Path -LiteralPath $LauncherScript)) {
    Write-Warning "Background launcher script not found: $LauncherScript"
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

$RepoRootWin = $RepoRoot -replace "/", "\"
$ConfigPath = Join-Path $TargetDir "fsd_hud_config.json"
$Config = $null
$ConfigCorrupt = $false
if (Test-Path -LiteralPath $ConfigPath) {
    try {
        $raw = Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8
        if ($raw -and $raw.Trim().Length -gt 0) {
            $parsed = $raw | ConvertFrom-Json
            if ($parsed -is [System.Management.Automation.PSCustomObject]) {
                $Config = $parsed
            } else {
                $ConfigCorrupt = $true
            }
        } else {
            $ConfigCorrupt = $true
        }
    } catch {
        $ConfigCorrupt = $true
        $Config = $null
    }
}
if ($ConfigCorrupt) {
    $BackupPath = $ConfigPath + ".corrupt." + (Get-Date).ToString("yyyyMMddHHmmss") + ".bak"
    try {
        Copy-Item -LiteralPath $ConfigPath -Destination $BackupPath -Force
        Write-Warning ("Existing HUD config is corrupt/invalid JSON; backed up to " + $BackupPath + " and refusing to overwrite settings.")
    } catch {
        Write-Warning "Existing HUD config is corrupt/invalid JSON and could not be backed up; refusing to overwrite settings."
    }
    throw ("Existing fsd_hud_config.json is corrupt/invalid JSON; backed up to " + $BackupPath + " before failing safely.")
}
if ($null -eq $Config) {
    $Config = [pscustomobject]@{}
}

if ($Config.PSObject.Properties.Name -contains "repo_dir") {
    $Config.repo_dir = $RepoRootWin
} else {
    $Config | Add-Member -NotePropertyName "repo_dir" -NotePropertyValue $RepoRootWin -Force
}
if (-not ($Config.PSObject.Properties.Name -contains "auto_launch")) {
    $Config | Add-Member -NotePropertyName "auto_launch" -NotePropertyValue $true -Force
}
if (-not ($Config.PSObject.Properties.Name -contains "auto_sync_launch")) {
    $Config | Add-Member -NotePropertyName "auto_sync_launch" -NotePropertyValue $true -Force
}

$Utf8NoBom = New-Object -TypeName System.Text.UTF8Encoding -ArgumentList $false
$ConfigJson = $Config | ConvertTo-Json -Depth 6
[System.IO.File]::WriteAllText($ConfigPath, $ConfigJson + "`r`n", $Utf8NoBom)

$MetaPath = Join-Path $TargetDir "fsd_repo_root.txt"
[System.IO.File]::WriteAllText($MetaPath, $RepoRootWin + "`r`n", $Utf8NoBom)

Write-Host "[win11] Installed BalatroFSD_HUD to $TargetDir"
Write-Host "[win11] Wrote repo-root config: $ConfigPath (repo_dir + auto_sync_launch=true by default)"
Write-Host "[win11] Wrote repo metadata: $MetaPath"
Write-Host "[win11] Restart Balatro to load the HUD mod (F8: Pause/Resume, F9: Auto-Restart)."
