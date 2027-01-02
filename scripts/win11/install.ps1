<#
.SYNOPSIS
    Idempotent Windows 11 one-line installer/bootstrapper for balatro-fsd.

.DESCRIPTION
    Runs safely both from a clone:
        powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1
    and from a public one-liner (run inside a checkout or pass -Repo):
        powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/iamos/balatro-fsd/main/scripts/win11/install.ps1 | iex"

    Layers (each guarded so an already-valid install is never clobbered):
      1. Core CLI tools: git, uv, cargo/rustc (winget when missing); gh optional
      2. Repository sync: git pull --ff-only when clean, else git clone -Repo into -InstallDir
      3. External Balatro mods: Lovely Injector (default winmm.dll via -LovelyLoaderDll
         from https://github.com/ethangreen-dev/lovely-injector/releases or -LovelyZipPath);
         in -Profile dev (default) also Steamodded (smods) and coder/balatrobot;
         in -Profile standalone installs Lovely + BalatroFSD_Exporter + BalatroFSD_HUD only
         and writes .balatro_fsd_install_manifest.json
      4. Python 3.14 .venv, PyTorch, _native.pyd, GitHub Release SHA-256 checkpoint,
         and Zero-Shell HUD via scripts/win11/bootstrap_win11.py

.EXAMPLE
    .\scripts\win11\install.ps1 -DryRun

.EXAMPLE
    .\scripts\win11\install.ps1 -Profile standalone -LovelyLoaderDll version.dll -ReplaceLovely

.EXAMPLE
    .\scripts\win11\install.ps1 -Repo iamos/balatro-fsd -InstallDir C:\dev\balatro-fsd
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [string]$Repo = "iamos/balatro-fsd",
    [string]$InstallDir = "C:\dev\balatro-fsd",
    [string]$ReleaseTag = "",
    [switch]$SkipMods,
    [switch]$RebuildNative,
    [ValidateSet("dev", "standalone")]
    [string]$Profile = "dev",
    [string]$LovelyLoaderDll = "winmm.dll",
    [string]$LovelyZipPath = "",
    [switch]$ReplaceLovely
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$script:DryRun = [bool]$DryRun
$script:Profile = $Profile
$script:LovelyLoaderDll = $LovelyLoaderDll
$script:LovelyZipPath = $LovelyZipPath
$script:ReplaceLovely = [bool]$ReplaceLovely
$script:InstalledMods = New-Object System.Collections.Generic.List[string]
$script:InstalledLovelySha256 = ""
$script:InstalledLovelyBackup = ""
$script:InstalledBalatroDir = ""
# Pinned Windows 11 live-stack versions (keep in sync with docs and tests).
$script:PinnedLovelyTag = "v0.10.0"
$script:PinnedLovelyAssetName = "lovely-x86_64-pc-windows-msvc.zip"
$script:PinnedLovelyZipSha256 = "7f481f984ab8ee633c90ce18220c88a2da8f93ca86b6c3e3ff70a725c05807ab"
$script:PinnedLovelyDllSha256 = "6f707d32ff022f155584340bfb19cd93205cb47234e8bec80ccfc747222dfea2"
$script:PinnedSteamoddedRepo = "https://github.com/Steamodded/smods.git"
$script:PinnedSteamoddedTag = "26.1223.0"
$script:PinnedSteamoddedCommit = "980e5264ca22200bc219856d082e51656c1230be"
$script:PinnedBalatroBotRepo = "https://github.com/coder/balatrobot.git"
$script:PinnedBalatroBotTag = "v1.5.2"
$script:PinnedBalatroBotCommit = "9052d76f14723293f6c6b2cecaa791a5c4ae68f3"
$script:PinnedBalatroBotPackage = "balatrobot==1.5.2"
$script:PinnedTorchVersion = "2.16.0"
$script:PinnedNumpyVersion = "2.5.4"
$script:BalatroBotUrl = "http://127.0.0.1:12346"

function Write-Step {
    param([string]$Message)
    Write-Host "[win11] $Message"
}

function Write-DryRun {
    param([string]$Message)
    Write-Host "[win11][dry-run] $Message"
}

function Invoke-External {
    param(
        [string]$FilePath,
        [string[]]$Arguments = @(),
        [switch]$AllowFailure
    )
    $display = "$FilePath " + ($Arguments -join " ")
    if ($script:DryRun) {
        Write-DryRun "would run: $display"
        return 0
    }
    Write-Step "run: $display"
    & $FilePath @Arguments
    $code = $LASTEXITCODE
    if (($code -ne 0) -and (-not $AllowFailure)) {
        throw "Command failed with exit code ${code}: $display"
    }
    return $code
}

function Get-ToolPath {
    param([string]$Name)
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($null -eq $cmd) {
        return $null
    }
    if (($cmd.PSObject.Properties.Name -contains "Source") -and $cmd.Source) {
        return [string]$cmd.Source
    }
    if (($cmd.PSObject.Properties.Name -contains "Path") -and $cmd.Path) {
        return [string]$cmd.Path
    }
    return [string]$cmd.Name
}

function Test-ToolAvailable {
    param([string]$Name)
    return ($null -ne (Get-ToolPath -Name $Name))
}

function Install-WingetPackage {
    param(
        [string]$Id,
        [string]$DisplayName
    )
    if ($script:DryRun) {
        Write-DryRun "would install $DisplayName via: winget install --id $Id -e --source winget --accept-package-agreements --accept-source-agreements"
        return
    }
    if (-not (Test-ToolAvailable "winget")) {
        Write-Warning "winget not found; install $DisplayName manually (winget id: $Id)."
        return
    }
    Invoke-External -FilePath "winget" -Arguments @(
        "install", "--id", $Id, "-e", "--source", "winget",
        "--accept-package-agreements", "--accept-source-agreements"
    ) | Out-Null
}

function Ensure-CoreTools {
    if (-not (Test-ToolAvailable "git")) {
        Install-WingetPackage -Id "Git.Git" -DisplayName "Git"
    } else {
        Write-Step "git already installed (skip)"
    }

    if (-not (Test-ToolAvailable "uv")) {
        Install-WingetPackage -Id "astral-sh.uv" -DisplayName "uv"
    } else {
        Write-Step "uv already installed (skip)"
    }

    if ((-not (Test-ToolAvailable "cargo")) -or (-not (Test-ToolAvailable "rustc"))) {
        Install-WingetPackage -Id "Rustlang.Rustup" -DisplayName "Rust toolchain (cargo/rustc)"
    } else {
        Write-Step "cargo/rustc already installed (skip)"
    }

    Write-Step "gh optional (not required; HTTPS GitHub REST release updater works without it)"
}

function Get-GitTopLevel {
    param([string]$Path)
    if (-not (Test-ToolAvailable "git")) {
        return $null
    }
    if (-not (Test-Path -LiteralPath $Path)) {
        return $null
    }
    $output = & git -C $Path rev-parse --show-toplevel 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $output) {
        return $null
    }
    $first = @($output)[0]
    if ($null -eq $first) {
        return $null
    }
    return ([string]$first).Trim()
}

function Test-BalatroFsdRepo {
    param([string]$Path)
    if (-not $Path) {
        return $false
    }
    if (-not (Test-Path -LiteralPath $Path)) {
        return $false
    }
    $bootstrap = Join-Path $Path "scripts\win11\bootstrap_win11.py"
    if (Test-Path -LiteralPath $bootstrap) {
        return $true
    }
    $pyproject = Join-Path $Path "pyproject.toml"
    if (Test-Path -LiteralPath $pyproject) {
        $text = Get-Content -LiteralPath $pyproject -Raw -ErrorAction SilentlyContinue
        if ($text -match 'name\s*=\s*"balatro-fsd"') {
            return $true
        }
    }
    return $false
}

function Sync-Repository {
    param(
        [string]$RequestedRepo,
        [string]$RequestedInstallDir
    )
    $detected = $null
    $currentTop = Get-GitTopLevel -Path (Get-Location).Path
    if ($currentTop -and (Test-BalatroFsdRepo -Path $currentTop)) {
        $detected = $currentTop
    }

    $scriptRootVar = Get-Variable -Name PSScriptRoot -ErrorAction SilentlyContinue
    if ((-not $detected) -and ($null -ne $scriptRootVar) -and $scriptRootVar.Value) {
        $localScriptRoot = Split-Path -Parent (Split-Path -Parent ([string]$scriptRootVar.Value))
        if (Test-BalatroFsdRepo -Path $localScriptRoot) {
            $detected = $localScriptRoot
        }
    }

    if ((-not $detected) -and (Test-Path -LiteralPath $RequestedInstallDir)) {
        if (Test-BalatroFsdRepo -Path $RequestedInstallDir) {
            $detected = $RequestedInstallDir
        }
    }

    if ($detected) {
        $repoRoot = (Resolve-Path -LiteralPath $detected).Path
        Write-Step "Repository detected: $repoRoot"
        if (Test-ToolAvailable "git") {
            $status = & git -C $repoRoot status --porcelain 2>$null
            if ($LASTEXITCODE -eq 0 -and -not $status) {
                Invoke-External -FilePath "git" -Arguments @("-C", $repoRoot, "pull", "--ff-only") | Out-Null
            } else {
                Write-Warning "Working tree has local changes; skipping git pull --ff-only (idempotent guard)."
            }
        } else {
            Write-Warning "git is unavailable; skipping repository sync."
        }
        return $repoRoot
    }

    if (-not $RequestedRepo) {
        throw "Not inside a balatro-fsd checkout and -Repo was not provided. Re-run with -Repo iamos/balatro-fsd or -Repo https://github.com/iamos/balatro-fsd.git"
    }
    $normalizedRepo = $RequestedRepo
    if ($normalizedRepo -match '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$') {
        $normalizedRepo = "https://github.com/$normalizedRepo.git"
    }
    if (Test-Path -LiteralPath $RequestedInstallDir) {
        $existing = Get-ChildItem -LiteralPath $RequestedInstallDir -Force -ErrorAction SilentlyContinue
        if ($existing) {
            throw "InstallDir exists but is not a valid balatro-fsd checkout: $RequestedInstallDir (refusing to overwrite)."
        }
    }
    if (-not (Test-ToolAvailable "git")) {
        throw "git is required to clone $normalizedRepo."
    }
    Invoke-External -FilePath "git" -Arguments @("clone", $normalizedRepo, $RequestedInstallDir) | Out-Null
    if ($script:DryRun) {
        return $RequestedInstallDir
    }
    return (Resolve-Path -LiteralPath $RequestedInstallDir).Path
}

function Get-SteamLibraries {
    $libraries = New-Object System.Collections.Generic.List[string]
    $steamPath = $null
    $registryPaths = @(
        "HKCU:\Software\Valve\Steam",
        "HKLM:\SOFTWARE\WOW6432Node\Valve\Steam"
    )
    foreach ($registryPath in $registryPaths) {
        if (Test-Path -LiteralPath $registryPath) {
            $item = Get-ItemProperty -LiteralPath $registryPath -ErrorAction SilentlyContinue
            if ($null -ne $item) {
                $names = $item.PSObject.Properties.Name
                if (($names -contains "SteamPath") -and $item.SteamPath) {
                    $steamPath = [string]$item.SteamPath
                } elseif (($names -contains "InstallPath") -and $item.InstallPath) {
                    $steamPath = [string]$item.InstallPath
                }
            }
        }
    }
    if ($steamPath) {
        $steamPath = $steamPath -replace '/', '\'
        if (-not $libraries.Contains($steamPath)) {
            $libraries.Add($steamPath)
        }
        $vdf = Join-Path $steamPath "steamapps\libraryfolders.vdf"
        if (Test-Path -LiteralPath $vdf) {
            $text = Get-Content -LiteralPath $vdf -Raw -ErrorAction SilentlyContinue
            if ($text) {
                $pathMatches = [regex]::Matches($text, '"path"\s+"([^"]+)"')
                foreach ($match in $pathMatches) {
                    $library = $match.Groups[1].Value -replace '\\\\', '\'
                    if ($library -and (-not $libraries.Contains($library))) {
                        $libraries.Add($library)
                    }
                }
                # Legacy Steam libraryfolders.vdf format: "1"  "D:\\SteamLibrary"
                $legacyMatches = [regex]::Matches($text, '"\d+"\s+"([A-Za-z]:\\\\[^"]+)"')
                foreach ($match in $legacyMatches) {
                    $library = $match.Groups[1].Value -replace '\\\\', '\'
                    if ($library -and (-not $libraries.Contains($library))) {
                        $libraries.Add($library)
                    }
                }
            }
        }
    }
    $defaultLibrary = "C:\Program Files (x86)\Steam"
    if ((-not $libraries.Contains($defaultLibrary)) -and (Test-Path -LiteralPath $defaultLibrary)) {
        $libraries.Add($defaultLibrary)
    }
    return $libraries
}

function Find-BalatroInstallDir {
    $libraries = @(Get-SteamLibraries)
    foreach ($library in $libraries) {
        $candidate = Join-Path $library "steamapps\common\Balatro"
        if (Test-Path -LiteralPath $candidate) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    $fallback = "C:\Program Files (x86)\Steam\steamapps\common\Balatro"
    if (Test-Path -LiteralPath $fallback) {
        return $fallback
    }
    return $null
}

function Install-LovelyInjector {
    param(
        [string]$BalatroDir,
        [string]$LoaderDll = $script:LovelyLoaderDll,
        [string]$ZipOverride = $script:LovelyZipPath,
        [bool]$AllowReplace = $script:ReplaceLovely
    )
    $loaderName = [string]$LoaderDll
    Assert-SafeLoaderDllName -Name $loaderName
    $lovelyTarget = $null
    $existingTarget = $false
    if ($BalatroDir) {
        $lovelyTarget = Join-Path $BalatroDir $loaderName
    }
    if ($lovelyTarget -and (Test-Path -LiteralPath $lovelyTarget)) {
        $existingTarget = $true
        $existingLovelyHash = ""
        try {
            $existingLovelyHash = (Get-FileHash -LiteralPath $lovelyTarget -Algorithm SHA256).Hash.ToLowerInvariant()
        } catch {
            $existingLovelyHash = ""
        }
        if ($existingLovelyHash -eq $script:PinnedLovelyDllSha256) {
            $script:InstalledLovelySha256 = $existingLovelyHash
            Write-Step "Lovely Injector already present (verified pinned $($script:PinnedLovelyTag)): $lovelyTarget"
            return
        }
        if (-not $AllowReplace) {
            if ($script:DryRun) {
                Write-DryRun "Existing $loaderName SHA-256 does not match pinned $($script:PinnedLovelyTag); re-run with -ReplaceLovely to back up and replace it."
                return
            }
            throw "Existing Lovely Injector $loaderName SHA-256 does not match pinned $($script:PinnedLovelyTag) (got $existingLovelyHash). Refusing to overwrite without -ReplaceLovely."
        }
        Write-Warning "Existing Lovely Injector $loaderName SHA-256 does not match pinned $($script:PinnedLovelyTag); -ReplaceLovely set, will back up before replacing."
    }
    if (-not $BalatroDir) {
        if ($script:DryRun) {
            Write-DryRun "Balatro install directory not detected; would obtain pinned Lovely Injector $($script:PinnedLovelyTag) asset $($script:PinnedLovelyAssetName) (zip override='$ZipOverride'), verify SHA-256 $($script:PinnedLovelyZipSha256), and place $loaderName in the Balatro folder when detected"
            return
        }
        Write-Warning "Balatro install directory not found; cannot install Lovely Injector ($loaderName)."
        return
    }
    if ($script:DryRun) {
        if ($ZipOverride) {
            Write-DryRun "would use offline Lovely zip override '$ZipOverride', verify zip SHA-256 $($script:PinnedLovelyZipSha256) + $loaderName SHA-256 $($script:PinnedLovelyDllSha256), and atomically install to $lovelyTarget"
        } else {
            Write-DryRun "would fetch pinned Lovely Injector $($script:PinnedLovelyTag) asset $($script:PinnedLovelyAssetName) from https://github.com/ethangreen-dev/lovely-injector/releases, verify zip SHA-256 $($script:PinnedLovelyZipSha256) + $loaderName SHA-256 $($script:PinnedLovelyDllSha256), and atomically install to $lovelyTarget"
        }
        return
    }
    $stagingDir = $null
    $tmpLovely = $null
    $backupLovely = $null
    $replacedExisting = $false
    $installSucceeded = $false
    try {
        $stagingDir = Join-Path $env:TEMP "balatro-fsd-$([guid]::NewGuid())"
        New-Item -ItemType Directory -Path $stagingDir -Force | Out-Null
        $zipPath = Join-Path $stagingDir $script:PinnedLovelyAssetName
        if ($ZipOverride) {
            if (-not (Test-Path -LiteralPath $ZipOverride -PathType Leaf)) {
                throw "Offline Lovely zip override not found: $ZipOverride"
            }
            Copy-Item -LiteralPath $ZipOverride -Destination $zipPath -Force
            Write-Step "Using offline Lovely Injector zip override: $ZipOverride"
        } else {
            $zipUrl = "https://github.com/ethangreen-dev/lovely-injector/releases/download/$($script:PinnedLovelyTag)/$($script:PinnedLovelyAssetName)"
            $headers = @{ "User-Agent" = "balatro-fsd-win11-installer" }
            Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -Headers $headers
        }
        $zipHash = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($zipHash -ne $script:PinnedLovelyZipSha256) {
            throw "Lovely Injector zip SHA-256 mismatch for pinned $($script:PinnedLovelyTag): expected $($script:PinnedLovelyZipSha256), got $zipHash"
        }
        $extractDir = Join-Path $stagingDir "extract"
        New-Item -ItemType Directory -Path $extractDir -Force | Out-Null
        Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDir -Force
        $dll = Get-ChildItem -LiteralPath $extractDir -Recurse -Filter $loaderName -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -eq $dll) {
            # Fallback to the single proxy DLL inside the upstream release zip when renamed via -LovelyLoaderDll.
            $dll = Get-ChildItem -LiteralPath $extractDir -Recurse -Filter "*.dll" -ErrorAction SilentlyContinue | Select-Object -First 1
        }
        if (($null -eq $dll) -or ($dll.Length -le 0)) {
            throw "$loaderName (or Lovely proxy DLL) not found or empty inside Lovely Injector release zip."
        }
        $dllHash = (Get-FileHash -LiteralPath $dll.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($dllHash -ne $script:PinnedLovelyDllSha256) {
            throw "Lovely Injector $loaderName SHA-256 mismatch for pinned $($script:PinnedLovelyTag): expected $($script:PinnedLovelyDllSha256), got $dllHash"
        }
        $tmpLovely = $lovelyTarget + ".tmp." + $PID
        if (Test-Path -LiteralPath $tmpLovely) {
            Remove-Item -LiteralPath $tmpLovely -Force -ErrorAction SilentlyContinue
        }
        Copy-Item -LiteralPath $dll.FullName -Destination $tmpLovely -Force
        if (-not (Test-Path -LiteralPath $tmpLovely) -or ((Get-Item -LiteralPath $tmpLovely).Length -le 0)) {
            throw "Staged Lovely Injector $loaderName is missing or empty."
        }
        if ($existingTarget) {
            $backupLovely = $lovelyTarget + ".bak." + (Get-Date).ToString("yyyyMMddHHmmss")
            Copy-Item -LiteralPath $lovelyTarget -Destination $backupLovely -Force
            $script:InstalledLovelyBackup = $backupLovely
            Write-Step "Backed up existing $loaderName to: $backupLovely"
        }
        Move-Item -LiteralPath $tmpLovely -Destination $lovelyTarget -Force
        $replacedExisting = $existingTarget
        $installedHash = (Get-FileHash -LiteralPath $lovelyTarget -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($installedHash -ne $script:PinnedLovelyDllSha256) {
            throw "Installed Lovely Injector $loaderName post-move SHA-256 verification failed."
        }
        $script:InstalledLovelySha256 = $installedHash
        $installSucceeded = $true
        Write-Step "Installed pinned Lovely Injector $($script:PinnedLovelyTag) as ${loaderName}: $lovelyTarget"
    } catch {
        if ($replacedExisting -and $backupLovely -and (Test-Path -LiteralPath $backupLovely)) {
            try {
                Copy-Item -LiteralPath $backupLovely -Destination $lovelyTarget -Force
                Write-Warning "Rolled back $loaderName from backup: $backupLovely"
            } catch {
                Write-Warning "Failed to roll back $loaderName from backup ${backupLovely}: $($_.Exception.Message)"
            }
        }
        throw
    } finally {
        if ($tmpLovely -and (Test-Path -LiteralPath $tmpLovely)) {
            Remove-Item -LiteralPath $tmpLovely -Force -ErrorAction SilentlyContinue
        }
        if ($stagingDir -and (Test-Path -LiteralPath $stagingDir)) {
            Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        if ($installSucceeded -and $backupLovely -and (Test-Path -LiteralPath $backupLovely)) {
            Write-Step "Retained previous $loaderName backup at: $backupLovely"
        }
    }
}

function Find-ExistingSteamodded {
    param([string]$ModsDir)
    if (-not (Test-Path -LiteralPath $ModsDir)) {
        return $null
    }
    $smodsDir = Join-Path $ModsDir "smods"
    if (Test-Path -LiteralPath $smodsDir) {
        return $smodsDir
    }
    $children = @(Get-ChildItem -LiteralPath $ModsDir -Directory -ErrorAction SilentlyContinue)
    foreach ($child in $children) {
        $candidate = [string]$child.FullName
        $smodsLua = Join-Path $candidate "smods.lua"
        if (Test-Path -LiteralPath $smodsLua) {
            return $candidate
        }
        if ([string]$child.Name -match '(?i)^(smods|steamodded)') {
            $manifest = @(
                Get-ChildItem -LiteralPath $candidate -File -ErrorAction SilentlyContinue |
                    Where-Object { ($_.Extension -ieq ".lua") -or ($_.Extension -ieq ".json") }
            )
            if ($manifest.Count -gt 0) {
                return $candidate
            }
        }
    }
    return $null
}

function Test-SteamoddedPinnedVersion {
    param([string]$Path)
    if (-not $Path) { return $false }
    foreach ($relative in @("manifest.json", "version.lua")) {
        $candidate = Join-Path $Path $relative
        if (Test-Path -LiteralPath $candidate) {
            try {
                $text = Get-Content -LiteralPath $candidate -Raw -ErrorAction Stop
                if ($text -and ($text -match [regex]::Escape($script:PinnedSteamoddedTag))) {
                    return $true
                }
            } catch {
                # try next manifest candidate
            }
        }
    }
    return $false
}

function Install-Steamodded {
    if (-not $env:APPDATA) {
        if ($script:DryRun) {
            Write-DryRun "APPDATA is not set; would clone pinned Steamodded/smods $($script:PinnedSteamoddedTag) ($($script:PinnedSteamoddedCommit)) into %APPDATA%\Balatro\Mods\smods"
            return
        }
        throw "APPDATA is not set; cannot locate Balatro Mods directory."
    }
    $modsDir = Join-Path $env:APPDATA "Balatro\Mods"
    $smodsDir = Join-Path $modsDir "smods"
    $existingSmods = Find-ExistingSteamodded -ModsDir $modsDir
    if ($existingSmods) {
        if (Test-SteamoddedPinnedVersion -Path $existingSmods) {
            Write-Step "Steamodded already present (skip): $existingSmods"
            return
        }
        Write-Warning "Existing Steamodded does not match pinned $($script:PinnedSteamoddedTag); reinstalling pinned checkout."
    }
    if ($script:DryRun) {
        Write-DryRun "would clone pinned Steamodded/smods $($script:PinnedSteamoddedTag) commit $($script:PinnedSteamoddedCommit) into $smodsDir and verify HEAD"
        return
    }
    if (-not (Test-ToolAvailable "git")) {
        throw "git is required to install Steamodded (smods)."
    }
    New-Item -ItemType Directory -Path $modsDir -Force | Out-Null
    $stagingDir = $null
    try {
        $stagingDir = Join-Path $env:TEMP "balatro-fsd-$([guid]::NewGuid())"
        New-Item -ItemType Directory -Path $stagingDir -Force | Out-Null
        $stagedSmods = Join-Path $stagingDir "smods"
        Invoke-External -FilePath "git" -Arguments @("clone", "--depth", "1", "--branch", $script:PinnedSteamoddedTag, "--single-branch", $script:PinnedSteamoddedRepo, $stagedSmods) | Out-Null
        $stagedSmodsCommit = ((& git -C $stagedSmods rev-parse HEAD) | Out-String).Trim().ToLowerInvariant()
        if ($LASTEXITCODE -ne 0 -or ($stagedSmodsCommit -ne $script:PinnedSteamoddedCommit)) {
            throw "Steamodded pinned commit mismatch: expected $($script:PinnedSteamoddedCommit), got $stagedSmodsCommit"
        }
        if (-not (Test-SteamoddedPinnedVersion -Path $stagedSmods)) {
            throw "Steamodded staged checkout does not declare pinned version $($script:PinnedSteamoddedTag)"
        }
        $stagedItems = @(Get-ChildItem -LiteralPath $stagedSmods -Force -ErrorAction SilentlyContinue)
        if ($stagedItems.Count -eq 0) {
            throw "Steamodded clone produced no files: $stagedSmods"
        }
        if (-not (Test-Path -LiteralPath $smodsDir)) {
            New-Item -ItemType Directory -Path $smodsDir -Force | Out-Null
        }
        Copy-Item -Path (Join-Path $stagedSmods "*") -Destination $smodsDir -Recurse -Force
        Write-Step "Installed pinned Steamodded $($script:PinnedSteamoddedTag) (smods): $smodsDir"
    } finally {
        if ($stagingDir -and (Test-Path -LiteralPath $stagingDir)) {
            Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Test-BalatroBotPinnedVersion {
    param([string]$Dir)
    if (-not $Dir) { return $false }
    $luaPath = Join-Path $Dir "balatrobot.lua"
    if (-not (Test-Path -LiteralPath $luaPath)) { return $false }
    $markerPath = Join-Path $Dir "fsd_pinned_commit.txt"
    if (-not (Test-Path -LiteralPath $markerPath)) { return $false }
    try {
        $marker = (Get-Content -LiteralPath $markerPath -Raw -ErrorAction Stop).Trim().ToLowerInvariant()
        return ($marker -eq $script:PinnedBalatroBotCommit)
    } catch {
        return $false
    }
}

function Install-BalatroBot {
    if (-not $env:APPDATA) {
        if ($script:DryRun) {
            Write-DryRun "APPDATA is not set; would install pinned coder/balatrobot $($script:PinnedBalatroBotTag) ($($script:PinnedBalatroBotCommit)) into %APPDATA%\Balatro\Mods\balatrobot"
            return
        }
        throw "APPDATA is not set; cannot locate Balatro Mods directory."
    }
    $modsDir = Join-Path $env:APPDATA "Balatro\Mods"
    $balatrobotDir = Join-Path $modsDir "balatrobot"
    $balatrobotLua = Join-Path $balatrobotDir "balatrobot.lua"
    if (Test-Path -LiteralPath $balatrobotLua) {
        if (Test-BalatroBotPinnedVersion -Dir $balatrobotDir) {
            Write-Step "BalatroBot already present (verified pinned $($script:PinnedBalatroBotTag)): $balatrobotLua"
            return
        }
        Write-Warning "Existing BalatroBot is missing pinned version marker $($script:PinnedBalatroBotTag) ($($script:PinnedBalatroBotCommit)); reinstalling pinned checkout."
    }
    if ($script:DryRun) {
        Write-DryRun "would clone pinned coder/balatrobot $($script:PinnedBalatroBotTag) commit $($script:PinnedBalatroBotCommit) into $balatrobotDir and verify HEAD"
        return
    }
    if (-not (Test-ToolAvailable "git")) {
        throw "git is required to install BalatroBot."
    }
    New-Item -ItemType Directory -Path $modsDir -Force | Out-Null
    $stagingDir = $null
    try {
        $stagingDir = Join-Path $env:TEMP "balatro-fsd-$([guid]::NewGuid())"
        New-Item -ItemType Directory -Path $stagingDir -Force | Out-Null
        $stagedBot = Join-Path $stagingDir "balatrobot"
        Invoke-External -FilePath "git" -Arguments @("clone", "--depth", "1", "--branch", $script:PinnedBalatroBotTag, "--single-branch", $script:PinnedBalatroBotRepo, $stagedBot) | Out-Null
        $stagedBotCommit = ((& git -C $stagedBot rev-parse HEAD) | Out-String).Trim().ToLowerInvariant()
        if ($LASTEXITCODE -ne 0 -or ($stagedBotCommit -ne $script:PinnedBalatroBotCommit)) {
            throw "BalatroBot pinned commit mismatch: expected $($script:PinnedBalatroBotCommit), got $stagedBotCommit"
        }
        $stagedLua = Join-Path $stagedBot "balatrobot.lua"
        if (-not (Test-Path -LiteralPath $stagedLua)) {
            throw "BalatroBot checkout completed but balatrobot.lua is missing in staging: $stagedLua"
        }
        if (-not (Test-Path -LiteralPath $balatrobotDir)) {
            New-Item -ItemType Directory -Path $balatrobotDir -Force | Out-Null
        }
        Copy-Item -Path (Join-Path $stagedBot "*") -Destination $balatrobotDir -Recurse -Force
        if (-not (Test-Path -LiteralPath $balatrobotLua)) {
            throw "BalatroBot copy completed but balatrobot.lua is missing: $balatrobotLua"
        }
        [System.IO.File]::WriteAllText(
            (Join-Path $balatrobotDir "fsd_pinned_commit.txt"),
            $script:PinnedBalatroBotCommit + "`r`n",
            [System.Text.Encoding]::ASCII
        )
        Write-Step "Installed pinned BalatroBot $($script:PinnedBalatroBotTag) ($($script:PinnedBalatroBotCommit)): $balatrobotDir"
    } finally {
        if ($stagingDir -and (Test-Path -LiteralPath $stagingDir)) {
            Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Install-ExternalMods {
    $balatroDir = Find-BalatroInstallDir
    if ($balatroDir) {
        $script:InstalledBalatroDir = $balatroDir
        Write-Step "Balatro install detected: $balatroDir"
    } else {
        Write-Warning "Balatro install directory not detected via Steam registry/libraryfolders.vdf or fallback path."
    }
    Install-LovelyInjector -BalatroDir $balatroDir -LoaderDll $script:LovelyLoaderDll -ZipOverride $script:LovelyZipPath -AllowReplace $script:ReplaceLovely
    if ($script:Profile -eq "standalone") {
        Write-Step "Standalone profile active: skipping Steamodded and BalatroBot installation."
    } else {
        Install-Steamodded
        Install-BalatroBot
    }
    Install-BalatroFsdMods
    Write-InstallManifest -RepoRoot $RepoRoot
}

function Read-ModManifest {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "Mod manifest not found: $Path"
    }
    $raw = Get-Content -LiteralPath $Path -Raw -Encoding UTF8
    $manifest = $raw | ConvertFrom-Json
    if ($null -eq $manifest -or -not $manifest.id -or -not $manifest.version) {
        throw "Mod manifest is missing id/version: $Path"
    }
    return $manifest
}

function Test-FsdModFileContentEqual {
    param(
        [string]$SourcePath,
        [string]$TargetPath
    )
    if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) { return $false }
    if (-not (Test-Path -LiteralPath $TargetPath -PathType Leaf)) { return $false }
    try {
        $srcInfo = Get-Item -LiteralPath $SourcePath
        $dstInfo = Get-Item -LiteralPath $TargetPath
        if ($srcInfo.Length -ne $dstInfo.Length) { return $false }
        $srcHash = (Get-FileHash -LiteralPath $SourcePath -Algorithm SHA256).Hash
        $dstHash = (Get-FileHash -LiteralPath $TargetPath -Algorithm SHA256).Hash
        return ($srcHash -eq $dstHash)
    } catch {
        return $false
    }
}

function Test-FsdModDirectoryUpToDate {
    param(
        [string]$SourceDir,
        [string]$TargetDir,
        [string]$MainFile
    )
    if (-not $MainFile) { return $false }
    if (-not (Test-Path -LiteralPath (Join-Path $TargetDir $MainFile))) { return $false }
    try {
        $sourceRoot = (Resolve-Path -LiteralPath $SourceDir).Path.TrimEnd([char[]]@('\', '/'))
        $targetRoot = (Resolve-Path -LiteralPath $TargetDir).Path.TrimEnd([char[]]@('\', '/'))
        $sourceFiles = @(Get-ChildItem -LiteralPath $sourceRoot -Recurse -File)
        if ($sourceFiles.Count -eq 0) { return $false }
        foreach ($sourceFile in $sourceFiles) {
            $relPath = $sourceFile.FullName.Substring($sourceRoot.Length)
            $relPath = $relPath.TrimStart([char[]]@('\', '/'))
            $targetFile = Join-Path $targetRoot $relPath
            if (-not (Test-FsdModFileContentEqual -SourcePath $sourceFile.FullName -TargetPath $targetFile)) {
                return $false
            }
        }
        return $true
    } catch {
        return $false
    }
}

function Install-FsdModDirectory {
    param(
        [string]$RepoRoot,
        [string]$ModsDir,
        [string]$ModFolder,
        [string]$ManifestName
    )
    $sourceDir = Join-Path (Join-Path $RepoRoot "mods") $ModFolder
    $targetDir = Join-Path $ModsDir $ModFolder
    $targetManifestPath = Join-Path $targetDir $ManifestName
    if ($script:DryRun) {
        if (-not (Test-Path -LiteralPath $sourceDir)) {
            Write-DryRun "checkout not present yet; would install $ModFolder from $sourceDir into $targetDir after clone and verify manifest id/version"
            return
        }
        $dryManifestPath = Join-Path $sourceDir $ManifestName
        if (-not (Test-Path -LiteralPath $dryManifestPath)) {
            Write-DryRun "would install/verify $ModFolder from $sourceDir into $targetDir (source manifest $ManifestName missing)"
            return
        }
        try {
            $dryManifest = Read-ModManifest -Path $dryManifestPath
            Write-DryRun "would install $ModFolder version $($dryManifest.version) (id $($dryManifest.id)) from $sourceDir into $targetDir and verify manifest id/version"
        } catch {
            Write-DryRun "would install/verify $ModFolder from $sourceDir into $targetDir (source manifest unreadable: $($_.Exception.Message))"
        }
        return
    }
    if (-not (Test-Path -LiteralPath $sourceDir)) {
        throw "Repository mod directory not found: $sourceDir"
    }
    $sourceManifest = Read-ModManifest -Path (Join-Path $sourceDir $ManifestName)
    $needsCopy = $true
    if (Test-Path -LiteralPath $targetManifestPath) {
        try {
            $targetManifest = Read-ModManifest -Path $targetManifestPath
            if (([string]$targetManifest.id -eq [string]$sourceManifest.id) -and
                ([string]$targetManifest.version -eq [string]$sourceManifest.version) -and
                (Test-Path -LiteralPath (Join-Path $targetDir ($sourceManifest.main_file)))) {
                # Manifest version can stay unchanged across repo Lua fixes; compare
                # every source file by size + SHA-256 instead of trusting version alone.
                if (Test-FsdModDirectoryUpToDate -SourceDir $sourceDir -TargetDir $targetDir -MainFile ([string]$sourceManifest.main_file)) {
                    $needsCopy = $false
                } else {
                    Write-Step "$ModFolder manifest unchanged ($($sourceManifest.version)) but files changed; refreshing: $targetDir"
                }
            }
        } catch {
            $needsCopy = $true
        }
    }
    if (-not $needsCopy) {
        if (-not $script:InstalledMods.Contains($ModFolder)) {
            $script:InstalledMods.Add($ModFolder)
        }
        Write-Step "$ModFolder already installed (verified version $($sourceManifest.version), id $($sourceManifest.id), files identical): $targetDir"
        return
    }
    $stagingDir = $null
    $backupDir = $null
    $hudConfigBackup = $null
    $modMovedAside = $false
    $modInstallSucceeded = $false
    try {
        $stagingDir = Join-Path $env:TEMP "balatro-fsd-$([guid]::NewGuid())"
        $stagedMod = Join-Path $stagingDir $ModFolder
        New-Item -ItemType Directory -Path $stagedMod -Force | Out-Null
        Copy-Item -Path (Join-Path $sourceDir "*") -Destination $stagedMod -Recurse -Force
        $stagedManifest = Read-ModManifest -Path (Join-Path $stagedMod $ManifestName)
        if (([string]$stagedManifest.id -ne [string]$sourceManifest.id) -or
            ([string]$stagedManifest.version -ne [string]$sourceManifest.version)) {
            throw "Staged $ModFolder manifest mismatch: $sourceDir"
        }
        if (-not (Test-Path -LiteralPath $ModsDir)) {
            New-Item -ItemType Directory -Path $ModsDir -Force | Out-Null
        }
        $existingHudConfig = Join-Path $targetDir "fsd_hud_config.json"
        if (Test-Path -LiteralPath $existingHudConfig -PathType Leaf) {
            $hudConfigBackup = Join-Path $stagingDir "fsd_hud_config.json.bak"
            Copy-Item -LiteralPath $existingHudConfig -Destination $hudConfigBackup -Force
            Write-Step "Backed up $ModFolder fsd_hud_config.json for preservation across refresh."
        }
        if (Test-Path -LiteralPath $targetDir) {
            $backupDir = $targetDir + ".bak." + $PID
            if (Test-Path -LiteralPath $backupDir) {
                Remove-Item -LiteralPath $backupDir -Recurse -Force
            }
            Move-Item -LiteralPath $targetDir -Destination $backupDir -Force
            $modMovedAside = $true
        }
        Copy-Item -LiteralPath $stagedMod -Destination $targetDir -Recurse -Force
        $installedManifest = Read-ModManifest -Path $targetManifestPath
        if (([string]$installedManifest.id -ne [string]$sourceManifest.id) -or
            ([string]$installedManifest.version -ne [string]$sourceManifest.version)) {
            throw "Installed $ModFolder manifest verification failed: $targetDir"
        }
        if ($hudConfigBackup -and (Test-Path -LiteralPath $hudConfigBackup -PathType Leaf)) {
            Copy-Item -LiteralPath $hudConfigBackup -Destination (Join-Path $targetDir "fsd_hud_config.json") -Force
            Write-Step "Restored preserved fsd_hud_config.json into $targetDir"
        }
        $modInstallSucceeded = $true
        if (-not $script:InstalledMods.Contains($ModFolder)) {
            $script:InstalledMods.Add($ModFolder)
        }
        Write-Step "Installed $ModFolder $($installedManifest.version) (verified id/version): $targetDir"
    } catch {
        if ($modMovedAside -and $backupDir -and (Test-Path -LiteralPath $backupDir)) {
            try {
                if (Test-Path -LiteralPath $targetDir) {
                    Remove-Item -LiteralPath $targetDir -Recurse -Force -ErrorAction SilentlyContinue
                }
                Move-Item -LiteralPath $backupDir -Destination $targetDir -Force
                Write-Warning "Rolled back $ModFolder to previous directory from: $backupDir"
            } catch {
                Write-Warning "Failed to roll back $ModFolder from ${backupDir}: $($_.Exception.Message)"
            }
        }
        throw
    } finally {
        if ($modInstallSucceeded -and $backupDir -and (Test-Path -LiteralPath $backupDir)) {
            Remove-Item -LiteralPath $backupDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        if ($stagingDir -and (Test-Path -LiteralPath $stagingDir)) {
            Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Install-BalatroFsdMods {
    if (-not $env:APPDATA) {
        if ($script:DryRun) {
            Write-DryRun "APPDATA is not set; would install mods/BalatroFSD_Exporter and mods/BalatroFSD_HUD into %APPDATA%\Balatro\Mods\ and verify manifest versions"
            return
        }
        throw "APPDATA is not set; cannot locate Balatro Mods directory."
    }
    $modsDir = Join-Path $env:APPDATA "Balatro\Mods"
    Install-FsdModDirectory -RepoRoot $RepoRoot -ModsDir $modsDir -ModFolder "BalatroFSD_Exporter" -ManifestName "BalatroFSD_Exporter.json"
    Install-FsdModDirectory -RepoRoot $RepoRoot -ModsDir $modsDir -ModFolder "BalatroFSD_HUD" -ManifestName "BalatroFSD_HUD.json"
    $dispatcherSource = Join-Path $RepoRoot "mods\BalatroFSD_ActionDispatcher"
    if (Test-Path -LiteralPath $dispatcherSource) {
        Install-FsdModDirectory -RepoRoot $RepoRoot -ModsDir $modsDir -ModFolder "BalatroFSD_ActionDispatcher" -ManifestName "BalatroFSD_ActionDispatcher.json"
    }
}

function Assert-SafeLoaderDllName {
    param([string]$Name)
    if (-not $Name -or ($Name.Trim().Length -eq 0)) {
        throw "LovelyLoaderDll must not be empty."
    }
    if ($Name -match '[\\/]' -or $Name -match '\.\.') {
        throw "Invalid LovelyLoaderDll '$Name': must be a bare filename without path separators."
    }
    if ($Name -notmatch '(?i)\.dll$') {
        throw "Invalid LovelyLoaderDll '$Name': filename must end with .dll."
    }
}

function Write-InstallManifest {
    param([string]$RepoRoot)
    if (-not $RepoRoot) { return }
    $manifestPath = Join-Path $RepoRoot ".balatro_fsd_install_manifest.json"
    if ($script:DryRun) {
        Write-DryRun "would write install manifest to $manifestPath (profile=$($script:Profile), loader_dll=$($script:LovelyLoaderDll))"
        return
    }
    $payload = [ordered]@{
        schema               = "balatro_fsd.win11_install_manifest/1"
        profile              = $script:Profile
        lovely_tag           = $script:PinnedLovelyTag
        lovely_loader_dll    = $script:LovelyLoaderDll
        lovely_loader_sha256 = $script:InstalledLovelySha256
        lovely_loader_backup = $script:InstalledLovelyBackup
        balatro_dir          = $script:InstalledBalatroDir
        installed_mods       = @($script:InstalledMods)
        installed_at         = (Get-Date).ToUniversalTime().ToString("o")
    }
    $json = $payload | ConvertTo-Json -Depth 4
    $tmpPath = $manifestPath + ".tmp." + $PID
    try {
        $utf8NoBom = New-Object -TypeName System.Text.UTF8Encoding -ArgumentList $false
        [System.IO.File]::WriteAllText($tmpPath, $json + "`r`n", $utf8NoBom)
        Move-Item -LiteralPath $tmpPath -Destination $manifestPath -Force
        Write-Step "Wrote install manifest: $manifestPath"
    } finally {
        if (Test-Path -LiteralPath $tmpPath) {
            Remove-Item -LiteralPath $tmpPath -Force -ErrorAction SilentlyContinue
        }
    }
}

function Test-WindowsAppsPython {
    param([string]$Path)
    if (-not $Path) {
        return $false
    }
    return ($Path -match '(?i)[\\/]WindowsApps([\\/]|$)')
}

function Find-NonWindowsAppsPython {
    $candidates = @(
        @{ Name = "python"; Prefix = @() },
        @{ Name = "python3"; Prefix = @() },
        @{ Name = "py"; Prefix = @("-3") }
    )
    foreach ($candidate in $candidates) {
        $path = Get-ToolPath -Name ([string]$candidate.Name)
        if (-not $path) {
            continue
        }
        if (Test-WindowsAppsPython -Path $path) {
            continue
        }
        return @{ Command = $path; Prefix = @($candidate.Prefix) }
    }
    return $null
}

function Invoke-BootstrapPython {
    param([string]$RepoRoot)
    $bootstrapScript = Join-Path $RepoRoot "scripts\win11\bootstrap_win11.py"
    if (-not (Test-Path -LiteralPath $bootstrapScript)) {
        if ($script:DryRun) {
            Write-DryRun "checkout not present yet; would delegate to scripts/win11/bootstrap_win11.py --dry-run for checkpoint SHA-256 and _native.pyd dry-run checks"
            Write-DryRun "would run: uv run --no-project --python 3.14 python $bootstrapScript --repo-dir $RepoRoot --dry-run"
            return
        }
        throw "bootstrap_win11.py not found: $bootstrapScript"
    }

    $invokeCommand = $null
    $invokePrefix = @()
    $venvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $venvPython) {
        Write-Step "Using repository virtualenv Python: $venvPython"
        $invokeCommand = $venvPython
    } else {
        $uvPath = Get-ToolPath -Name "uv"
        if ($uvPath) {
            Write-Step "Using uv-managed Python 3.14 fallback (virtualenv not created yet)."
            $invokeCommand = $uvPath
            $invokePrefix = @("run", "--no-project", "--python", "3.14", "python")
        } else {
            $fallback = Find-NonWindowsAppsPython
            if ($null -ne $fallback) {
                Write-Step "Using non-WindowsApps Python fallback: $($fallback.Command)"
                $invokeCommand = [string]$fallback.Command
                $invokePrefix = @($fallback.Prefix)
            }
        }
    }
    if (-not $invokeCommand) {
        if ($script:DryRun) {
            Write-DryRun "python launcher not found (WindowsApps Store stub ignored); would delegate to scripts/win11/bootstrap_win11.py --dry-run for checkpoint SHA-256 and _native.pyd dry-run checks after installing Python 3.14 or uv"
            return
        }
        throw "No usable Python 3.14 launcher found (WindowsApps Store stub is ignored). Install Python 3.14 or uv first."
    }

    $bootstrapArgs = @($bootstrapScript, "--repo-dir", $RepoRoot)
    if ($script:DryRun) {
        $bootstrapArgs += "--dry-run"
    }
    if ($ReleaseTag) {
        $bootstrapArgs += @("--release-tag", $ReleaseTag)
    }
    if ($RebuildNative) {
        $bootstrapArgs += "--rebuild-native"
    }
    if ($script:DryRun) {
        $delegateDisplay = "$invokeCommand " + (($invokePrefix + $bootstrapArgs) -join " ")
        Write-DryRun "delegating to bootstrap_win11.py --dry-run (checkpoint SHA-256 + _native.pyd checks): $delegateDisplay"
        & $invokeCommand @($invokePrefix + $bootstrapArgs)
        $delegateCode = $LASTEXITCODE
        if ($delegateCode -ne 0) {
            throw "bootstrap_win11.py --dry-run failed with exit code $delegateCode"
        }
        return
    }
    Invoke-External -FilePath $invokeCommand -Arguments ($invokePrefix + $bootstrapArgs) | Out-Null
}

Write-Step "balatro-fsd Windows 11 bootstrap (dry-run=$($script:DryRun), profile=$($script:Profile), loader_dll=$($script:LovelyLoaderDll))"
Assert-SafeLoaderDllName -Name $script:LovelyLoaderDll

Ensure-CoreTools
$RepoRoot = Sync-Repository -RequestedRepo $Repo -RequestedInstallDir $InstallDir

if ($SkipMods) {
    Write-Step "Skipping external Balatro mods (-SkipMods)."
} else {
    Install-ExternalMods
}

Invoke-BootstrapPython -RepoRoot $RepoRoot
Write-Step "Windows 11 bootstrap finished."
