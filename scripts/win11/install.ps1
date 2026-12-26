<#
.SYNOPSIS
    Idempotent Windows 11 one-line installer/bootstrapper for balatro-fsd.

.DESCRIPTION
    Runs safely both from a clone:
        powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1
    and from a public one-liner (run inside a checkout or pass -Repo):
        powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/<owner>/balatro-fsd/main/scripts/win11/install.ps1 | iex"

    Layers (each guarded so an already-valid install is never clobbered):
      1. Core CLI tools: git, uv, cargo/rustc, gh (winget when missing)
      2. Repository sync: git pull --ff-only when clean, else git clone -Repo into -InstallDir
      3. External Balatro mods: Lovely Injector (winmm.dll via
         https://github.com/ethangreen-dev/lovely-injector/releases),
         Steamodded (smods), coder/balatrobot
      4. Python 3.14 .venv, PyTorch, _native.pyd, GitHub Release SHA-256 checkpoint,
         and Zero-Shell HUD via scripts/win11/bootstrap_win11.py

.EXAMPLE
    .\scripts\win11\install.ps1 -DryRun

.EXAMPLE
    .\scripts\win11\install.ps1 -Repo https://github.com/<owner>/balatro-fsd.git -InstallDir C:\dev\balatro-fsd
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [string]$Repo = "",
    [string]$InstallDir = "C:\dev\balatro-fsd",
    [string]$ReleaseTag = "",
    [switch]$SkipMods,
    [switch]$RebuildNative
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$script:DryRun = [bool]$DryRun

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

    if (-not (Test-ToolAvailable "gh")) {
        Install-WingetPackage -Id "GitHub.cli" -DisplayName "GitHub CLI (gh)"
    } else {
        Write-Step "gh already installed (skip)"
    }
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
        throw "Not inside a balatro-fsd checkout and -Repo was not provided. Re-run with -Repo https://github.com/<owner>/balatro-fsd.git (use your private clone URL for private repos)."
    }
    if (Test-Path -LiteralPath $RequestedInstallDir) {
        $existing = Get-ChildItem -LiteralPath $RequestedInstallDir -Force -ErrorAction SilentlyContinue
        if ($existing) {
            throw "InstallDir exists but is not a valid balatro-fsd checkout: $RequestedInstallDir (refusing to overwrite)."
        }
    }
    if (-not (Test-ToolAvailable "git")) {
        throw "git is required to clone $RequestedRepo."
    }
    Invoke-External -FilePath "git" -Arguments @("clone", $RequestedRepo, $RequestedInstallDir) | Out-Null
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
                    if (-not $libraries.Contains($library)) {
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
    param([string]$BalatroDir)
    $lovelyTarget = $null
    if ($BalatroDir) {
        $lovelyTarget = Join-Path $BalatroDir "winmm.dll"
    }
    if ($lovelyTarget -and (Test-Path -LiteralPath $lovelyTarget)) {
        Write-Step "Lovely Injector already present (skip): $lovelyTarget"
        return
    }
    if (-not $BalatroDir) {
        if ($script:DryRun) {
            Write-DryRun "Balatro install directory not detected; would fetch latest Windows release zip from https://github.com/ethangreen-dev/lovely-injector/releases and place winmm.dll in the Balatro folder when detected"
            return
        }
        Write-Warning "Balatro install directory not found; cannot install Lovely Injector (winmm.dll)."
        return
    }
    if ($script:DryRun) {
        Write-DryRun "would fetch latest Windows release zip from https://github.com/ethangreen-dev/lovely-injector/releases and extract winmm.dll to $lovelyTarget"
        return
    }
    $stagingDir = $null
    try {
        $stagingDir = Join-Path $env:TEMP "balatro-fsd-$([guid]::NewGuid())"
        New-Item -ItemType Directory -Path $stagingDir -Force | Out-Null
        $headers = @{ "User-Agent" = "balatro-fsd-win11-installer" }
        $release = Invoke-RestMethod -Uri "https://api.github.com/repos/ethangreen-dev/lovely-injector/releases/latest" -Headers $headers
        $asset = $null
        foreach ($candidate in @($release.assets)) {
            $name = [string]$candidate.name
            if (($name -match '(?i)lovely.*windows.*\.zip$') -or ($name -match '(?i)^lovely.*\.zip$')) {
                $asset = $candidate
                break
            }
        }
        if ($null -eq $asset) {
            throw "No Windows release zip asset found at https://github.com/ethangreen-dev/lovely-injector/releases"
        }
        $zipPath = Join-Path $stagingDir ([string]$asset.name)
        Invoke-WebRequest -Uri ([string]$asset.browser_download_url) -OutFile $zipPath -Headers $headers
        $extractDir = Join-Path $stagingDir "extract"
        New-Item -ItemType Directory -Path $extractDir -Force | Out-Null
        Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDir -Force
        $dll = Get-ChildItem -LiteralPath $extractDir -Recurse -Filter "winmm.dll" -ErrorAction SilentlyContinue | Select-Object -First 1
        if (($null -eq $dll) -or ($dll.Length -le 0)) {
            throw "winmm.dll not found or empty inside Lovely Injector release zip."
        }
        Copy-Item -LiteralPath $dll.FullName -Destination $lovelyTarget -Force
        Write-Step "Installed Lovely Injector: $lovelyTarget"
    } finally {
        if ($stagingDir -and (Test-Path -LiteralPath $stagingDir)) {
            Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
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

function Install-Steamodded {
    if (-not $env:APPDATA) {
        if ($script:DryRun) {
            Write-DryRun "APPDATA is not set; would clone https://github.com/Steamodded/smods into %APPDATA%\Balatro\Mods\smods"
            return
        }
        throw "APPDATA is not set; cannot locate Balatro Mods directory."
    }
    $modsDir = Join-Path $env:APPDATA "Balatro\Mods"
    $smodsDir = Join-Path $modsDir "smods"
    $existingSmods = Find-ExistingSteamodded -ModsDir $modsDir
    if ($existingSmods) {
        Write-Step "Steamodded already present (skip): $existingSmods"
        return
    }
    if ($script:DryRun) {
        Write-DryRun "would clone https://github.com/Steamodded/smods into $smodsDir"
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
        Invoke-External -FilePath "git" -Arguments @("clone", "--depth", "1", "https://github.com/Steamodded/smods.git", $stagedSmods) | Out-Null
        $stagedItems = @(Get-ChildItem -LiteralPath $stagedSmods -Force -ErrorAction SilentlyContinue)
        if ($stagedItems.Count -eq 0) {
            throw "Steamodded clone produced no files: $stagedSmods"
        }
        if (-not (Test-Path -LiteralPath $smodsDir)) {
            New-Item -ItemType Directory -Path $smodsDir -Force | Out-Null
        }
        Copy-Item -Path (Join-Path $stagedSmods "*") -Destination $smodsDir -Recurse -Force
        Write-Step "Installed Steamodded (smods): $smodsDir"
    } finally {
        if ($stagingDir -and (Test-Path -LiteralPath $stagingDir)) {
            Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Install-BalatroBot {
    if (-not $env:APPDATA) {
        if ($script:DryRun) {
            Write-DryRun "APPDATA is not set; would install https://github.com/coder/balatrobot into %APPDATA%\Balatro\Mods\balatrobot"
            return
        }
        throw "APPDATA is not set; cannot locate Balatro Mods directory."
    }
    $modsDir = Join-Path $env:APPDATA "Balatro\Mods"
    $balatrobotDir = Join-Path $modsDir "balatrobot"
    $balatrobotLua = Join-Path $balatrobotDir "balatrobot.lua"
    if (Test-Path -LiteralPath $balatrobotLua) {
        Write-Step "BalatroBot already present (skip): $balatrobotLua"
        return
    }
    if ($script:DryRun) {
        Write-DryRun "would clone https://github.com/coder/balatrobot into $balatrobotDir"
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
        Invoke-External -FilePath "git" -Arguments @("clone", "--depth", "1", "https://github.com/coder/balatrobot.git", $stagedBot) | Out-Null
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
        Write-Step "Installed BalatroBot: $balatrobotDir"
    } finally {
        if ($stagingDir -and (Test-Path -LiteralPath $stagingDir)) {
            Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Install-ExternalMods {
    $balatroDir = Find-BalatroInstallDir
    if ($balatroDir) {
        Write-Step "Balatro install detected: $balatroDir"
    } else {
        Write-Warning "Balatro install directory not detected via Steam registry/libraryfolders.vdf or fallback path."
    }
    Install-LovelyInjector -BalatroDir $balatroDir
    Install-Steamodded
    Install-BalatroBot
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

Write-Step "balatro-fsd Windows 11 bootstrap (dry-run=$($script:DryRun))"

Ensure-CoreTools
$RepoRoot = Sync-Repository -RequestedRepo $Repo -RequestedInstallDir $InstallDir

if ($SkipMods) {
    Write-Step "Skipping external Balatro mods (-SkipMods)."
} else {
    Install-ExternalMods
}

Invoke-BootstrapPython -RepoRoot $RepoRoot
Write-Step "Windows 11 bootstrap finished."
