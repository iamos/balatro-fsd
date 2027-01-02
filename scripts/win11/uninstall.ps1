<#
.SYNOPSIS
    Safely uninstalls Balatro FSD Windows 11 mods and restores backed-up Lovely DLL.

.DESCRIPTION
    Reads .balatro_fsd_install_manifest.json written by scripts/win11/install.ps1,
    validates all paths against traversal, removes installed FSD mod directories
    (BalatroFSD_Exporter, BalatroFSD_HUD, BalatroFSD_ActionDispatcher, etc.),
    restores any backed-up Lovely loader DLL (or removes the installed loader DLL
    when no backup exists), and deletes the install manifest.

.EXAMPLE
    .\scripts\win11\uninstall.ps1 -DryRun
    .\scripts\win11\uninstall.ps1 -KeepBackup
#>

[CmdletBinding()]
param(
    [string]$RepoRoot = "",
    [string]$ManifestPath = "",
    [string]$ModsDir = "",
    [switch]$DryRun,
    [switch]$KeepBackup
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$script:DryRun = [bool]$DryRun
$script:KeepBackup = [bool]$KeepBackup

function Write-Step {
    param([string]$Message)
    Write-Host "[uninstall] $Message"
}

function Write-DryRun {
    param([string]$Message)
    Write-Host "[DRY-RUN] $Message"
}

function Assert-SafeLoaderDllName {
    param([string]$Name)
    if (-not $Name -or ($Name.Trim().Length -eq 0)) {
        throw "Invalid lovely_loader_dll: must not be empty."
    }
    if ($Name -match '[\\/]' -or $Name -match '\.\.') {
        throw "Invalid lovely_loader_dll '$Name': must be a bare filename without path separators."
    }
    if ($Name -notmatch '(?i)\.dll$') {
        throw "Invalid lovely_loader_dll '$Name': filename must end with .dll."
    }
}

function Assert-SafeModFolderName {
    param([string]$Name)
    if (-not $Name -or ($Name.Trim().Length -eq 0)) {
        throw "Invalid installed_mods entry: must not be empty."
    }
    if ($Name -match '[\\/]' -or $Name -match '\.\.') {
        throw "Invalid installed_mods entry '$Name': must be a bare folder name without path separators."
    }
    if ($Name -notmatch '^(?i)BalatroFSD_[A-Za-z0-9_]+$') {
        throw "Refusing to remove unexpected mod folder '$Name' (expected BalatroFSD_* prefix)."
    }
}

function Remove-InstalledMods {
    param(
        [string]$TargetModsDir,
        [string[]]$InstalledMods
    )
    if (-not $TargetModsDir) {
        if ($script:DryRun) {
            Write-DryRun "APPDATA/ModsDir not set; would remove installed mods: $($InstalledMods -join ', ')"
            return
        }
        throw "ModsDir is not set and APPDATA is empty; cannot remove installed mods."
    }
    foreach ($modName in $InstalledMods) {
        Assert-SafeModFolderName -Name $modName
        $modPath = Join-Path $TargetModsDir $modName
        if (-not (Test-Path -LiteralPath $modPath)) {
            Write-Step "Mod not present (already removed): $modPath"
            continue
        }
        if ($script:DryRun) {
            Write-DryRun "would remove mod directory: $modPath"
        } else {
            Remove-Item -LiteralPath $modPath -Recurse -Force
            Write-Step "Removed mod directory: $modPath"
        }
    }
}

function Restore-OrRemoveLovelyDll {
    param(
        [string]$BalatroDir,
        [string]$LoaderDll,
        [string]$RecordedBackup
    )
    if (-not $BalatroDir -or -not $LoaderDll) {
        Write-Step "No balatro_dir/lovely_loader_dll recorded; skipping Lovely DLL restore."
        return
    }
    Assert-SafeLoaderDllName -Name $LoaderDll
    $targetDll = Join-Path $BalatroDir $LoaderDll
    $backupPath = $null

    if ($RecordedBackup -and ($RecordedBackup.Trim().Length -gt 0)) {
        if ($RecordedBackup -match '\.\.') {
            throw "Invalid lovely_loader_backup path '$RecordedBackup': path traversal rejected."
        }
        $candidate = if ([System.IO.Path]::IsPathRooted($RecordedBackup)) {
            $RecordedBackup
        } else {
            Join-Path $BalatroDir $RecordedBackup
        }
        if (Test-Path -LiteralPath $candidate) {
            $backupPath = $candidate
        }
    }

    if (-not $backupPath -and (Test-Path -LiteralPath $BalatroDir)) {
        $pattern = "$LoaderDll.bak.*"
        $matches = @(Get-ChildItem -LiteralPath $BalatroDir -Filter $pattern -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTimeUtc -Descending)
        if ($matches.Count -gt 0) {
            $backupPath = $matches[0].FullName
        }
    }

    if ($backupPath) {
        if ($script:DryRun) {
            Write-DryRun "would restore Lovely DLL backup '$backupPath' -> '$targetDll'"
            if (-not $script:KeepBackup) {
                Write-DryRun "would remove backup file: $backupPath"
            }
        } else {
            Copy-Item -LiteralPath $backupPath -Destination $targetDll -Force
            Write-Step "Restored Lovely DLL backup '$backupPath' -> '$targetDll'"
            if (-not $script:KeepBackup) {
                Remove-Item -LiteralPath $backupPath -Force
                Write-Step "Removed restored backup file: $backupPath"
            }
        }
        return
    }

    if (Test-Path -LiteralPath $targetDll) {
        if ($script:DryRun) {
            Write-DryRun "no backup found; would remove installed Lovely DLL: $targetDll"
        } else {
            Remove-Item -LiteralPath $targetDll -Force
            Write-Step "Removed installed Lovely DLL (no backup found): $targetDll"
        }
    } else {
        Write-Step "Lovely DLL not present (already removed): $targetDll"
    }
}

# Resolve repository root and manifest path.
if (-not $RepoRoot) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
}
if (-not $ManifestPath) {
    $ManifestPath = Join-Path $RepoRoot ".balatro_fsd_install_manifest.json"
}
if (-not $ModsDir -and $env:APPDATA) {
    $ModsDir = Join-Path $env:APPDATA "Balatro\Mods"
}

if (-not (Test-Path -LiteralPath $ManifestPath)) {
    throw "Install manifest not found: $ManifestPath"
}

$raw = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8
$manifest = $raw | ConvertFrom-Json
if (-not $manifest) {
    throw "Failed to parse install manifest: $ManifestPath"
}

$expectedSchema = "balatro_fsd.win11_install_manifest/1"
if ($manifest.schema -and ($manifest.schema -ne $expectedSchema)) {
    throw "Unsupported manifest schema '$($manifest.schema)' (expected '$expectedSchema')."
}

$installedMods = @()
if ($null -ne $manifest.installed_mods) {
    $installedMods = @($manifest.installed_mods | ForEach-Object { [string]$_ })
}
$balatroDir = if ($null -ne $manifest.balatro_dir) { [string]$manifest.balatro_dir } else { "" }
$loaderDll = if ($null -ne $manifest.lovely_loader_dll) { [string]$manifest.lovely_loader_dll } else { "" }
$recordedBackup = if ($manifest.PSObject.Properties.Name -contains "lovely_loader_backup" -and $null -ne $manifest.lovely_loader_backup) {
    [string]$manifest.lovely_loader_backup
} else {
    ""
}

Write-Step "Loaded install manifest: $ManifestPath (profile=$($manifest.profile), mods=$($installedMods -join ', '))"

Remove-InstalledMods -TargetModsDir $ModsDir -InstalledMods $installedMods
Restore-OrRemoveLovelyDll -BalatroDir $balatroDir -LoaderDll $loaderDll -RecordedBackup $recordedBackup

if ($script:DryRun) {
    Write-DryRun "would remove install manifest: $ManifestPath"
} else {
    Remove-Item -LiteralPath $ManifestPath -Force
    Write-Step "Removed install manifest: $ManifestPath"
}

Write-Step "Uninstall complete."
