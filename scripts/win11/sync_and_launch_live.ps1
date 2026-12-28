#requires -Version 5.1
<#
.SYNOPSIS
    Background auto-sync and live agent launcher for Windows 11 (BalatroFSD_HUD).

.DESCRIPTION
    Started hidden (via ``start /b "" powershell -NoProfile -WindowStyle Hidden``)
    when BalatroFSD_HUD loads in Balatro. It never blocks the game UI and is
    safe to run offline:

      1. Acquire a PID-backed single-instance lock
         (artifacts\live_autolaunch.lock) so Balatro restarts / Lua mode
         reloads cannot spawn duplicate run_balatrobot_agent.py processes.
      2. Best-effort ``git pull --ff-only origin main`` ONLY when the working
         tree is clean; failures/offline are logged as warnings and ignored.
      3. Resolve the latest GitHub Release tag with
         ``gh release list --limit 1 --json tagName``, locate a ``.pt`` asset,
         and download it into ``artifacts\.tmp`` when missing locally, then
         atomically rename it into ``artifacts\<asset>``. Any network/gh
         failure falls back to the newest local ``.pt`` under ``artifacts\``.
      4. Rebuild ``src\balatro_fsd\_native.pyd`` only when the combined SHA-256
         tree hash (``git rev-parse HEAD:crates`` and
         ``git rev-parse HEAD:vendor/jackdaw-balatro/crates``) differs from the
         stamp ``artifacts\.native_crates_tree`` (or when the stamp / pyd is
         missing). Unchanged crates skip the build in 0s.
      5. Launch ``scripts\run_balatrobot_agent.py --checkpoint <latest.pt>
         --device cuda --auto-joker-reorder`` in the background and keep the
         launcher lock until the agent exits.

    Progress and status are written to ``artifacts\live_autolaunch.log``.

.PARAMETER DryRun
    Print the resolved plan (repo root, release/checkpoint plan, rebuild gate,
    lock status, agent command) without acquiring the lock, touching the
    network, building, or launching the agent.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\win11\sync_and_launch_live.ps1 -DryRun
#>
[CmdletBinding()]
param(
    [switch]$DryRun,
    [string]$RepoRoot = "",
    [string]$Branch = "main",
    [string]$Remote = "origin",
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "cuda",
    [string]$Python = "",
    [string]$HudDir = "",
    [string]$LogFile = "",
    [string]$LockFile = "",
    [switch]$NoAutoRestart,
    [switch]$NoRepeatLastRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$script:DryRun = [bool]$DryRun
$script:NoAutoRestart = [bool]$NoAutoRestart
$script:NoRepeatLastRun = [bool]$NoRepeatLastRun

function Write-LiveLog {
    param(
        [string]$Level,
        [string]$Message
    )
    $stamp = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ss")
    $line = "[$stamp] [$Level] $Message"
    Write-Host $line
    if ($script:DryRun) { return }
    try {
        $dir = Split-Path -Parent $script:LogFile
        if ($dir -and -not (Test-Path -LiteralPath $dir)) {
            New-Item -ItemType Directory -Path $dir -Force | Out-Null
        }
        [System.IO.File]::AppendAllText(
            $script:LogFile,
            $line + "`r`n",
            (New-Object -TypeName System.Text.UTF8Encoding -ArgumentList $false)
        )
    } catch {
        # Logging must never break the background launcher.
    }
}

function Resolve-RepoRoot {
    param([string]$Explicit)
    if ($Explicit) {
        if (Test-Path -LiteralPath $Explicit) {
            return (Resolve-Path -LiteralPath $Explicit).Path
        }
        return $Explicit
    }
    foreach ($name in @("BALATRO_FSD_REPO", "BALATRO_FSD_REPO_DIR")) {
        $value = [Environment]::GetEnvironmentVariable($name)
        if ($value) {
            if (Test-Path -LiteralPath $value) {
                return (Resolve-Path -LiteralPath $value).Path
            }
            return $value
        }
    }
    $scriptDir = $PSScriptRoot
    if (-not $scriptDir) {
        $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    }
    return (Split-Path -Parent (Split-Path -Parent $scriptDir))
}

function Resolve-HudDir {
    param([string]$Explicit)
    if ($Explicit) {
        if (Test-Path -LiteralPath $Explicit) {
            return (Resolve-Path -LiteralPath $Explicit).Path
        }
        return $Explicit
    }
    foreach ($name in @("BALATRO_FSD_HUD_DIR")) {
        $value = [Environment]::GetEnvironmentVariable($name)
        if ($value) {
            return $value
        }
    }
    $appdata = [Environment]::GetEnvironmentVariable("APPDATA")
    if ($appdata) {
        return (Join-Path $appdata "Balatro\Mods\BalatroFSD_HUD")
    }
    return ""
}

function Resolve-VenvPython {
    param(
        [string]$Repo,
        [string]$Explicit
    )
    if ($Explicit) {
        return $Explicit
    }
    foreach ($relative in @(".venv\Scripts\python.exe", ".venv\Scripts\pythonw.exe")) {
        $candidate = Join-Path $Repo $relative
        if (Test-Path -LiteralPath $candidate) {
            return $candidate
        }
    }
    return "python"
}

function Resolve-AgentPython {
    param(
        [string]$Repo,
        [string]$Explicit
    )
    if ($Explicit) {
        return $Explicit
    }
    foreach ($relative in @(".venv\Scripts\pythonw.exe", ".venv\Scripts\python.exe")) {
        $candidate = Join-Path $Repo $relative
        if (Test-Path -LiteralPath $candidate) {
            return $candidate
        }
    }
    return "python"
}

function Get-LockInfo {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        return $null
    }
    try {
        $raw = [System.IO.File]::ReadAllText($Path)
        if (-not $raw -or $raw.Trim().Length -eq 0) {
            return $null
        }
        $obj = $raw | ConvertFrom-Json
        if ($null -eq $obj) {
            return $null
        }
        $ownerPid = 0
        if ($obj.PSObject.Properties.Name -contains "pid") {
            $ownerPid = [int]$obj.pid
        }
        return @{ Pid = $ownerPid; Raw = $raw }
    } catch {
        return $null
    }
}

function Test-ProcessAlive {
    param([int]$ProcessId)
    if ($ProcessId -le 0) {
        return $false
    }
    try {
        $proc = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
        return ($null -ne $proc)
    } catch {
        return $false
    }
}

function Get-LockStatus {
    if (-not (Test-Path -LiteralPath $script:LockPath)) {
        return @{ State = "free"; Pid = 0 }
    }
    $info = Get-LockInfo -Path $script:LockPath
    if ($null -eq $info) {
        return @{ State = "stale"; Pid = 0 }
    }
    if (Test-ProcessAlive -ProcessId $info.Pid) {
        return @{ State = "active"; Pid = $info.Pid }
    }
    return @{ State = "stale"; Pid = $info.Pid }
}

function Acquire-LauncherLock {
    $dir = Split-Path -Parent $script:LockPath
    if ($dir -and -not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
    for ($attempt = 0; $attempt -lt 3; $attempt++) {
        try {
            $stream = [System.IO.File]::Open(
                $script:LockPath,
                [System.IO.FileMode]::CreateNew,
                [System.IO.FileAccess]::ReadWrite,
                [System.IO.FileShare]::None
            )
            try {
                $payload = '{"pid":' + $PID +
                    ',"started_at":"' + (Get-Date).ToString("o") +
                    '","script":"sync_and_launch_live.ps1"}'
                $bytes = [System.Text.Encoding]::UTF8.GetBytes($payload)
                $stream.Write($bytes, 0, $bytes.Length)
                $stream.Flush()
            } finally {
                $stream.Close()
            }
            return $true
        } catch {
            $status = Get-LockStatus
            if ($status.State -eq "active") {
                Write-LiveLog "WARN" ("another launcher instance is active (pid=" + $status.Pid + "); skipping duplicate launch")
                return $false
            }
            if ($status.State -eq "stale") {
                $ageSeconds = 999
                if (Test-Path -LiteralPath $script:LockPath) {
                    try {
                        $ageSeconds = ((Get-Date) - (Get-Item -LiteralPath $script:LockPath).LastWriteTime).TotalSeconds
                    } catch {
                        $ageSeconds = 999
                    }
                }
                # A freshly created lock may still be mid-write; give it a brief grace period.
                if ($status.Pid -le 0 -and $ageSeconds -lt 2) {
                    Start-Sleep -Milliseconds 250
                    $status = Get-LockStatus
                    if ($status.State -eq "active") {
                        Write-LiveLog "WARN" ("another launcher instance is active (pid=" + $status.Pid + "); skipping duplicate launch")
                        return $false
                    }
                }
                Write-LiveLog "WARN" "reclaiming stale launcher lock"
                Remove-Item -LiteralPath $script:LockPath -Force -ErrorAction SilentlyContinue
            }
        }
    }
    Write-LiveLog "WARN" "could not acquire launcher lock after retries"
    return $false
}

function Release-LauncherLock {
    try {
        $info = Get-LockInfo -Path $script:LockPath
        if (($null -ne $info) -and ($info.Pid -eq $PID)) {
            Remove-Item -LiteralPath $script:LockPath -Force -ErrorAction SilentlyContinue
        }
    } catch {
        # Best-effort cleanup only.
    }
}

function Sync-GitRepository {
    if ($script:DryRun) {
        Write-LiveLog "DRYRUN" ("would run only if clean (git status --porcelain empty): git -C " + $script:RepoRoot + " pull --ff-only " + $Remote + " " + $Branch)
        return
    }
    if ($null -eq (Get-Command git -ErrorAction SilentlyContinue)) {
        Write-LiveLog "WARN" "git not found; skipping repository sync"
        return
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $statusOutput = @(& git -C $script:RepoRoot status --porcelain 2>$null)
        $statusExit = $LASTEXITCODE
        if ($statusExit -ne 0) {
            Write-LiveLog "WARN" ("git status failed (exit=" + $statusExit + "); skipping pull")
            return
        }
        $dirty = @($statusOutput | Where-Object { $_ -and ([string]$_).Trim().Length -gt 0 })
        if ($dirty.Count -gt 0) {
            Write-LiveLog "INFO" "working tree not clean; skipping git pull --ff-only"
            return
        }
        $pullOutput = @(& git -C $script:RepoRoot pull --ff-only $Remote $Branch 2>&1)
        $pullExit = $LASTEXITCODE
        if ($pullExit -ne 0) {
            Write-LiveLog "WARN" ("git pull --ff-only failed (offline or non-fast-forward); continuing with local checkout: " + (($pullOutput | Out-String).Trim()))
            return
        }
        Write-LiveLog "INFO" "git pull --ff-only completed"
    } catch {
        Write-LiveLog "WARN" ("git pull --ff-only failed safely (offline?); continuing: " + $_.Exception.Message)
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Test-SafeReleaseTag {
    param([string]$Tag)
    if (-not $Tag) { return $false }
    if ($Tag.StartsWith("-")) { return $false }
    if ($Tag.Contains("..")) { return $false }
    if ($Tag -match '[\\/\*\?\[\]\s\x00-\x1F]') { return $false }
    return $true
}

function Test-SafeAssetName {
    param([string]$Name)
    if (-not $Name) { return $false }
    if ($Name.StartsWith("-")) { return $false }
    if ($Name.Contains("..")) { return $false }
    if ($Name -match '[\\/\*\?\[\]\s\x00-\x1F]') { return $false }
    if (-not $Name.ToLowerInvariant().EndsWith(".pt")) { return $false }
    return $true
}

function Test-PathUnderRoot {
    param(
        [string]$Candidate,
        [string]$Root
    )
    try {
        $rootFull = [System.IO.Path]::GetFullPath($Root).TrimEnd([char[]]@('\', '/'))
        $candFull = [System.IO.Path]::GetFullPath($Candidate)
        $prefix = $rootFull + [System.IO.Path]::DirectorySeparatorChar
        return $candFull.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)
    } catch {
        return $false
    }
}

function Test-CheckpointFile {
    param(
        [string]$Path,
        [long]$ExpectedSize = 0,
        [string]$ExpectedDigest = ""
    )
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    try {
        $length = (Get-Item -LiteralPath $Path).Length
    } catch {
        return $false
    }
    if ($length -le 0) { return $false }
    if (($ExpectedSize -gt 0) -and ($length -ne $ExpectedSize)) { return $false }
    if ($ExpectedDigest) {
        try {
            $hash = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
        } catch {
            return $false
        }
        if ($hash -ne $ExpectedDigest.ToLowerInvariant()) { return $false }
    }
    return $true
}

function Get-LatestReleasePlan {
    if ($script:DryRun) {
        Write-LiveLog "DRYRUN" "would query latest private GitHub Release tag: gh release list --limit 1 --json tagName"
        Write-LiveLog "DRYRUN" "would locate .pt asset via gh release view <tag> --json assets; if missing in artifacts\, download via gh release download <tag> --pattern <asset>.pt --dir artifacts\.tmp --clobber then atomic rename to artifacts\<asset>"
        return $null
    }
    if ($null -eq (Get-Command gh -ErrorAction SilentlyContinue)) {
        Write-LiveLog "WARN" "gh not found; falling back to newest local .pt under artifacts"
        return $null
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $listOutput = @(& gh release list --limit 1 --json tagName 2>$null)
        $listExit = $LASTEXITCODE
        if ($listExit -ne 0 -or $listOutput.Count -eq 0) {
            Write-LiveLog "WARN" ("gh release list failed (exit=" + $listExit + "); falling back to newest local .pt under artifacts")
            return $null
        }
        $parsed = (($listOutput | Out-String).Trim()) | ConvertFrom-Json
        $items = @($parsed)
        if ($items.Count -eq 0) {
            Write-LiveLog "WARN" "gh release list returned no releases; falling back to newest local .pt under artifacts"
            return $null
        }
        $first = $items[0]
        $tag = ""
        if (($null -ne $first) -and ($first.PSObject.Properties.Name -contains "tagName") -and $first.tagName) {
            $tag = [string]$first.tagName
        }
        if (-not $tag) {
            Write-LiveLog "WARN" "could not parse tagName from gh release list; falling back to newest local .pt under artifacts"
            return $null
        }
        if (-not (Test-SafeReleaseTag -Tag $tag)) {
            Write-LiveLog "WARN" ("rejected unsafe/option-like release tag: " + $tag + "; falling back to newest local .pt under artifacts")
            return $null
        }
        Write-LiveLog "INFO" ("latest GitHub Release tag: " + $tag)

        $viewOutput = @(& gh release view --json assets -- $tag 2>$null)
        $viewExit = $LASTEXITCODE
        if ($viewExit -ne 0 -or $viewOutput.Count -eq 0) {
            Write-LiveLog "WARN" ("gh release view failed for " + $tag + " (exit=" + $viewExit + "); falling back to newest local .pt under artifacts")
            return $null
        }
        $view = (($viewOutput | Out-String).Trim()) | ConvertFrom-Json
        $candidates = @()
        if (($null -ne $view) -and ($view.PSObject.Properties.Name -contains "assets") -and $view.assets) {
            foreach ($asset in @($view.assets)) {
                $name = ""
                if (($null -ne $asset) -and ($asset.PSObject.Properties.Name -contains "name") -and $asset.name) {
                    $name = [string]$asset.name
                }
                if ($name -and $name.ToLowerInvariant().EndsWith(".pt")) {
                    if (-not (Test-SafeAssetName -Name $name)) {
                        Write-LiveLog "WARN" ("rejected unsafe release asset name: " + $name)
                        continue
                    }
                    $uploaded = ""
                    if (($asset.PSObject.Properties.Name -contains "uploadedAt") -and $asset.uploadedAt) {
                        $uploaded = [string]$asset.uploadedAt
                    }
                    $expectedSize = 0
                    if (($asset.PSObject.Properties.Name -contains "size") -and ($null -ne $asset.size)) {
                        try {
                            $expectedSize = [long]$asset.size
                            if ($expectedSize -lt 0) { $expectedSize = 0 }
                        } catch {
                            $expectedSize = 0
                        }
                    }
                    $expectedDigest = ""
                    if (($asset.PSObject.Properties.Name -contains "digest") -and $asset.digest) {
                        $digestText = ([string]$asset.digest).Trim()
                        if ($digestText.StartsWith("sha256:")) {
                            $digestText = $digestText.Substring(7)
                        }
                        if ($digestText -match '^[0-9a-fA-F]{64}$') {
                            $expectedDigest = $digestText.ToLowerInvariant()
                        } else {
                            Write-LiveLog "WARN" ("ignoring invalid SHA-256 digest metadata for asset: " + $name)
                        }
                    }
                    $candidates += [pscustomobject]@{
                        Name = $name
                        Uploaded = $uploaded
                        Size = $expectedSize
                        Digest = $expectedDigest
                    }
                }
            }
        }
        if ($candidates.Count -eq 0) {
            Write-LiveLog "WARN" ("no .pt asset found in release " + $tag + "; falling back to newest local .pt under artifacts")
            return $null
        }
        $selected = @($candidates | Sort-Object Uploaded, Name)[-1]
        return @{
            Tag = $tag
            Asset = [string]$selected.Name
            Size = [long]$selected.Size
            Digest = [string]$selected.Digest
        }
    } catch {
        Write-LiveLog "WARN" ("release lookup failed safely; falling back to newest local .pt under artifacts: " + $_.Exception.Message)
        return $null
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Resolve-NewestLocalCheckpoint {
    if (-not (Test-Path -LiteralPath $script:ArtifactsDir)) {
        return $null
    }
    try {
        $files = @(
            Get-ChildItem -LiteralPath $script:ArtifactsDir -File -Filter "*.pt" -ErrorAction SilentlyContinue |
                Where-Object { $_.Length -gt 0 } |
                Sort-Object LastWriteTimeUtc, Name
        )
        if ($files.Count -eq 0) {
            return $null
        }
        $artifactsRoot = [System.IO.Path]::GetFullPath($script:ArtifactsDir)
        for ($i = $files.Count - 1; $i -ge 0; $i--) {
            $candidate = [string]$files[$i].FullName
            if (-not (Test-SafeAssetName -Name ([System.IO.Path]::GetFileName($candidate)))) { continue }
            if (-not (Test-PathUnderRoot -Candidate $candidate -Root $artifactsRoot)) { continue }
            if (Test-CheckpointFile -Path $candidate) { return $candidate }
        }
        return $null
    } catch {
        return $null
    }
}

function Sync-ReleaseCheckpoint {
    param([hashtable]$ReleaseInfo)
    if ($null -eq $ReleaseInfo) {
        return (Resolve-NewestLocalCheckpoint)
    }
    $asset = [string]$ReleaseInfo.Asset
    $tag = [string]$ReleaseInfo.Tag
    if (-not (Test-SafeReleaseTag -Tag $tag) -or -not (Test-SafeAssetName -Name $asset)) {
        Write-LiveLog "WARN" ("rejected unsafe release tag/asset metadata: " + $tag + "/" + $asset + "; falling back to newest local .pt under artifacts")
        return (Resolve-NewestLocalCheckpoint)
    }
    $expectedSize = 0
    if ($ReleaseInfo.ContainsKey("Size")) {
        try { $expectedSize = [long]$ReleaseInfo.Size } catch { $expectedSize = 0 }
    }
    $expectedDigest = ""
    if ($ReleaseInfo.ContainsKey("Digest")) {
        $digestText = ([string]$ReleaseInfo.Digest).Trim()
        if ($digestText.StartsWith("sha256:")) { $digestText = $digestText.Substring(7) }
        if ($digestText -match '^[0-9a-fA-F]{64}$') { $expectedDigest = $digestText.ToLowerInvariant() }
    }
    if (-not (Test-Path -LiteralPath $script:ArtifactsDir)) {
        New-Item -ItemType Directory -Path $script:ArtifactsDir -Force | Out-Null
    }
    $artifactsRoot = [System.IO.Path]::GetFullPath($script:ArtifactsDir)
    $final = [System.IO.Path]::GetFullPath((Join-Path $artifactsRoot $asset))
    if (-not (Test-PathUnderRoot -Candidate $final -Root $artifactsRoot) -or ([System.IO.Path]::GetFileName($final) -ne $asset)) {
        Write-LiveLog "WARN" ("resolved checkpoint path escapes artifacts root: " + $asset + "; falling back to newest local .pt under artifacts")
        return (Resolve-NewestLocalCheckpoint)
    }
    if (Test-Path -LiteralPath $final) {
        if (Test-CheckpointFile -Path $final -ExpectedSize $expectedSize -ExpectedDigest $expectedDigest) {
            Write-LiveLog "INFO" ("checkpoint already present locally and validated: " + $asset)
            return $final
        }
        Write-LiveLog "WARN" ("local checkpoint failed size/SHA-256/empty validation; attempting release download: " + $asset)
        Remove-Item -LiteralPath $final -Force -ErrorAction SilentlyContinue
    }
    if ($script:DryRun) {
        Write-LiveLog "DRYRUN" ("would download release checkpoint " + $tag + "/" + $asset + " into artifacts\.tmp then atomic rename to artifacts\" + $asset + "; offline fallback newest local .pt")
        return (Resolve-NewestLocalCheckpoint)
    }
    if ($null -eq (Get-Command gh -ErrorAction SilentlyContinue)) {
        Write-LiveLog "WARN" "gh not found for checkpoint download; falling back to newest local .pt under artifacts"
        return (Resolve-NewestLocalCheckpoint)
    }
    $stagingDir = Join-Path $script:ArtifactsDir ".tmp"
    $stagingRoot = [System.IO.Path]::GetFullPath($stagingDir)
    $stagedPath = [System.IO.Path]::GetFullPath((Join-Path $stagingRoot $asset))
    if (-not (Test-PathUnderRoot -Candidate $stagedPath -Root $stagingRoot)) {
        Write-LiveLog "WARN" ("staging checkpoint path escapes staging root: " + $asset + "; falling back to newest local .pt under artifacts")
        return (Resolve-NewestLocalCheckpoint)
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if (-not (Test-Path -LiteralPath $stagingDir)) {
            New-Item -ItemType Directory -Path $stagingDir -Force | Out-Null
        }
        if (Test-Path -LiteralPath $stagedPath) {
            Remove-Item -LiteralPath $stagedPath -Force -ErrorAction SilentlyContinue
        }
        $downloadOutput = @(& gh release download --pattern $asset --dir $stagingDir --clobber -- $tag 2>&1)
        $downloadExit = $LASTEXITCODE
        if ($downloadExit -ne 0 -or -not (Test-Path -LiteralPath $stagedPath)) {
            Write-LiveLog "WARN" ("gh release download failed for " + $tag + "/" + $asset + " (exit=" + $downloadExit + "); falling back to newest local .pt under artifacts")
            return (Resolve-NewestLocalCheckpoint)
        }
        if (-not (Test-CheckpointFile -Path $stagedPath -ExpectedSize $expectedSize -ExpectedDigest $expectedDigest)) {
            Write-LiveLog "WARN" ("downloaded checkpoint failed empty/size/SHA-256 validation; discarding and falling back to newest local .pt under artifacts")
            Remove-Item -LiteralPath $stagedPath -Force -ErrorAction SilentlyContinue
            return (Resolve-NewestLocalCheckpoint)
        }
        # Atomic rename within artifacts\ (same volume): artifacts\.tmp\<asset> -> artifacts\<asset>
        if (Test-Path -LiteralPath $final) {
            Remove-Item -LiteralPath $final -Force -ErrorAction SilentlyContinue
        }
        [System.IO.File]::Move($stagedPath, $final)
        Write-LiveLog "INFO" ("downloaded checkpoint " + $asset + " from release " + $tag + " (atomic rename .tmp -> artifacts)")
        return $final
    } catch {
        Write-LiveLog "WARN" ("checkpoint download failed safely; falling back to newest local .pt under artifacts: " + $_.Exception.Message)
        return (Resolve-NewestLocalCheckpoint)
    } finally {
        $ErrorActionPreference = $prevEap
        try {
            if (Test-Path -LiteralPath $stagingDir) {
                Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
            }
        } catch {
            # Best-effort cleanup only.
        }
    }
}

function Get-CratesTreeHash {
    param([string]$Repo)
    if ($null -eq (Get-Command git -ErrorAction SilentlyContinue)) {
        return $null
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $trees = @(
            "HEAD:crates",
            "HEAD:vendor/jackdaw-balatro/crates"
        )
        $parts = New-Object System.Collections.Generic.List[string]
        foreach ($tree in $trees) {
            $output = @(& git -C $Repo rev-parse $tree 2>$null)
            $exitCode = $LASTEXITCODE
            if ($exitCode -ne 0 -or $output.Count -eq 0) {
                return $null
            }
            $line = @($output)[0]
            if ($null -eq $line) {
                return $null
            }
            $text = ([string]$line).Trim()
            if ($text.Length -eq 0) {
                return $null
            }
            $parts.Add($text)
        }
        $joined = ($parts -join ":")
        $sha = [System.Security.Cryptography.SHA256]::Create()
        try {
            $bytes = [System.Text.Encoding]::UTF8.GetBytes($joined)
            $hashBytes = $sha.ComputeHash($bytes)
            return ([System.BitConverter]::ToString($hashBytes).Replace("-", "").ToLowerInvariant())
        } finally {
            $sha.Dispose()
        }
    } catch {
        return $null
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Read-CratesStamp {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        return $null
    }
    try {
        $raw = [System.IO.File]::ReadAllText($Path)
        $lines = @($raw -split "`r?`n" | Where-Object { $_.Trim().Length -gt 0 })
        if ($lines.Count -eq 0) {
            return $null
        }
        return ([string]$lines[0]).Trim()
    } catch {
        return $null
    }
}

function Get-NativeRebuildDecision {
    param([string]$Repo)
    $artifactsDir = Join-Path $Repo "artifacts"
    $stampPath = Join-Path $artifactsDir ".native_crates_tree"
    $nativePath = Join-Path (Join-Path (Join-Path $Repo "src") "balatro_fsd") "_native.pyd"
    $cratesHash = Get-CratesTreeHash -Repo $Repo
    $stampHash = Read-CratesStamp -Path $stampPath
    $stampText = ""
    if ($null -ne $stampHash) {
        $stampText = [string]$stampHash
    }
    $nativeMissing = -not (Test-Path -LiteralPath $nativePath)
    if (-not $cratesHash) {
        if ($nativeMissing) {
            return @{
                Needed = $true
                Reason = "git-unavailable-native-missing"
                CratesHash = ""
                StampHash = $stampText
                StampPath = $stampPath
                NativePath = $nativePath
                NativeMissing = $true
            }
        }
        return @{
            Needed = $false
            Reason = "git-unavailable-or-rev-parse-failed"
            CratesHash = ""
            StampHash = $stampText
            StampPath = $stampPath
            NativePath = $nativePath
            NativeMissing = $false
        }
    }
    if ($stampText.Length -eq 0) {
        return @{
            Needed = $true
            Reason = "missing-stamp"
            CratesHash = $cratesHash
            StampHash = ""
            StampPath = $stampPath
            NativePath = $nativePath
            NativeMissing = $nativeMissing
        }
    }
    if ($stampText -ne $cratesHash) {
        return @{
            Needed = $true
            Reason = "crates-changed"
            CratesHash = $cratesHash
            StampHash = $stampText
            StampPath = $stampPath
            NativePath = $nativePath
            NativeMissing = $nativeMissing
        }
    }
    if ($nativeMissing) {
        return @{
            Needed = $true
            Reason = "native-pyd-missing"
            CratesHash = $cratesHash
            StampHash = $stampText
            StampPath = $stampPath
            NativePath = $nativePath
            NativeMissing = $true
        }
    }
    return @{
        Needed = $false
        Reason = "unchanged"
        CratesHash = $cratesHash
        StampHash = $stampText
        StampPath = $stampPath
        NativePath = $nativePath
        NativeMissing = $false
    }
}

function Invoke-ConditionalNativeRebuild {
    param(
        [string]$Repo,
        [hashtable]$Decision,
        [string]$PythonExe
    )
    if (-not $Decision.Needed) {
        if ($Decision.Reason -like "git-unavailable*") {
            Write-LiveLog "WARN" ("could not verify crates tree hash (git unavailable/rev-parse failed); keeping existing _native.pyd: reason=" + $Decision.Reason)
        } else {
            Write-LiveLog "INFO" ("native rebuild skipped (0s): reason=" + $Decision.Reason + " crates=" + $Decision.CratesHash)
        }
        return $false
    }
    if ($script:DryRun) {
        Write-LiveLog "DRYRUN" ("native rebuild needed: reason=" + $Decision.Reason + "; would run cargo build --release -p balatro-py --features pyo3/extension-module and copy target\release\_native.dll -> src\balatro_fsd\_native.pyd")
        return $false
    }
    if ($null -eq (Get-Command cargo -ErrorAction SilentlyContinue)) {
        if ($Decision.NativeMissing) {
            Write-LiveLog "WARN" "cargo not found and _native.pyd is missing; native extension cannot be rebuilt"
        } else {
            Write-LiveLog "WARN" "cargo not found; skipping native rebuild and keeping existing _native.pyd"
        }
        return $false
    }
    $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    Write-LiveLog "INFO" ("native rebuild start: reason=" + $Decision.Reason + " crates=" + $Decision.CratesHash)
    $oldPyo3 = [Environment]::GetEnvironmentVariable("PYO3_PYTHON")
    $prevEap = $ErrorActionPreference
    try {
        if ($PythonExe -and ($PythonExe -ne "python")) {
            [Environment]::SetEnvironmentVariable("PYO3_PYTHON", $PythonExe, "Process")
        }
        $ErrorActionPreference = "Continue"
        Push-Location -LiteralPath $Repo
        try {
            $buildOutput = @(& cargo build --release -p balatro-py --features pyo3/extension-module 2>&1)
            $buildExit = $LASTEXITCODE
        } finally {
            Pop-Location
            $ErrorActionPreference = $prevEap
        }
        if ($buildExit -ne 0) {
            $tail = (@($buildOutput) | Select-Object -Last 20) -join "`n"
            Write-LiveLog "WARN" ("native rebuild failed (exit=" + $buildExit + "); keeping existing _native.pyd: " + $tail)
            return $false
        }
        $builtDll = Join-Path (Join-Path (Join-Path $Repo "target") "release") "_native.dll"
        if (-not (Test-Path -LiteralPath $builtDll)) {
            Write-LiveLog "WARN" "native rebuild did not produce target\release\_native.dll; keeping existing _native.pyd"
            return $false
        }
        $nativeDir = Split-Path -Parent $Decision.NativePath
        if ($nativeDir -and -not (Test-Path -LiteralPath $nativeDir)) {
            New-Item -ItemType Directory -Path $nativeDir -Force | Out-Null
        }
        $tmpNative = $Decision.NativePath + ".tmp." + $PID
        if (Test-Path -LiteralPath $tmpNative) {
            Remove-Item -LiteralPath $tmpNative -Force -ErrorAction SilentlyContinue
        }
        Copy-Item -LiteralPath $builtDll -Destination $tmpNative -Force
        if (-not (Test-Path -LiteralPath $tmpNative) -or ((Get-Item -LiteralPath $tmpNative).Length -le 0)) {
            Write-LiveLog "WARN" "native rebuild produced empty temporary _native.pyd; keeping existing _native.pyd"
            Remove-Item -LiteralPath $tmpNative -Force -ErrorAction SilentlyContinue
            return $false
        }
        Move-Item -LiteralPath $tmpNative -Destination $Decision.NativePath -Force
        $stampDir = Split-Path -Parent $Decision.StampPath
        if ($stampDir -and -not (Test-Path -LiteralPath $stampDir)) {
            New-Item -ItemType Directory -Path $stampDir -Force | Out-Null
        }
        $tmpStamp = $Decision.StampPath + ".tmp"
        [System.IO.File]::WriteAllText(
            $tmpStamp,
            ([string]$Decision.CratesHash) + "`r`n",
            [System.Text.Encoding]::ASCII
        )
        if (Test-Path -LiteralPath $Decision.StampPath) {
            Remove-Item -LiteralPath $Decision.StampPath -Force -ErrorAction SilentlyContinue
        }
        Move-Item -LiteralPath $tmpStamp -Destination $Decision.StampPath -Force
        Write-LiveLog "INFO" ("native rebuild complete in " + [math]::Round($stopwatch.Elapsed.TotalSeconds, 1) + "s; copied target\release\_native.dll -> src\balatro_fsd\_native.pyd")
        return $true
    } catch {
        Write-LiveLog "WARN" ("native rebuild failed safely; keeping existing _native.pyd: " + $_.Exception.Message)
        return $false
    } finally {
        $ErrorActionPreference = $prevEap
        if ([string]::IsNullOrEmpty($oldPyo3)) {
            Remove-Item Env:PYO3_PYTHON -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable("PYO3_PYTHON", $oldPyo3, "Process")
        }
        $stopwatch.Stop()
    }
}

function Build-AgentArguments {
    param(
        [string]$Checkpoint,
        [string]$DeviceName,
        [string]$HudDirectory
    )
    $agentScript = Join-Path (Join-Path $script:RepoRoot "scripts") "run_balatrobot_agent.py"
    $agentArgs = @(
        $agentScript,
        "--checkpoint", $Checkpoint,
        "--device", $DeviceName,
        "--auto-joker-reorder",
        "--use-ema",
        "--mode", "auto",
        "--delay-ms", "400",
        "--wait-for-server",
        "--exit-on-disconnect"
    )
    if (-not $script:NoAutoRestart) {
        $agentArgs += "--auto-restart"
    }
    if (-not $script:NoRepeatLastRun) {
        $agentArgs += "--repeat-last-run"
    }
    if ($HudDirectory) {
        $agentArgs += @("--hud-dir", $HudDirectory)
        $agentLockPath = Join-Path $HudDirectory "fsd_agent.lock"
    } else {
        $agentLockPath = Join-Path $script:ArtifactsDir "fsd_agent.lock"
    }
    $agentArgs += @("--single-instance-lock", $agentLockPath)
    $agentLog = Join-Path $script:ArtifactsDir "live_agent.log"
    $agentArgs += @("--log-file", $agentLog)
    return $agentArgs
}

function Test-SafeLaunchPath {
    param([string]$Path)
    if (-not $Path) { return $false }
    if ($Path -match '[\r\n\x00-\x1F"]') { return $false }
    return $true
}

function Quote-ProcessArgument {
    param([string]$Value)
    $text = [string]$Value
    if ($text -match '[\r\n\x00-\x1F]') {
        throw "Unsafe control character in process argument"
    }
    if ($text -match '[\s"&|<>%^!]') {
        return ('"' + ($text -replace '"', '\"') + '"')
    }
    return $text
}

function Format-AgentCommand {
    param(
        [string]$PythonExe,
        [string[]]$AgentArgs
    )
    $parts = @()
    $parts += (Quote-ProcessArgument -Value $PythonExe)
    foreach ($arg in $AgentArgs) {
        $parts += (Quote-ProcessArgument -Value $arg)
    }
    return ($parts -join " ")
}

$script:RepoRoot = Resolve-RepoRoot -Explicit $RepoRoot
$script:ArtifactsDir = Join-Path $script:RepoRoot "artifacts"
if ($LogFile) {
    $script:LogFile = $LogFile
} else {
    $script:LogFile = Join-Path $script:ArtifactsDir "live_autolaunch.log"
}
if ($LockFile) {
    $script:LockPath = $LockFile
} else {
    $script:LockPath = Join-Path $script:ArtifactsDir "live_autolaunch.lock"
}
$script:HudDir = Resolve-HudDir -Explicit $HudDir

Write-LiveLog "INFO" ("sync_and_launch_live start (DryRun=" + $script:DryRun + ") repo=" + $script:RepoRoot)

if ($script:DryRun) {
    $lockStatus = Get-LockStatus
    Write-LiveLog "DRYRUN" ("repo root: " + $script:RepoRoot)
    Write-LiveLog "DRYRUN" ("lock status: " + $lockStatus.State + " (pid=" + $lockStatus.Pid + ")")
    [void](Get-LatestReleasePlan)
    $localCheckpoint = Resolve-NewestLocalCheckpoint
    if ($localCheckpoint) {
        Write-LiveLog "DRYRUN" ("resolved checkpoint: " + $localCheckpoint + " (local newest; release download plan above)")
    } else {
        Write-LiveLog "DRYRUN" "resolved checkpoint: none locally under artifacts\; would download latest release .pt asset (offline fallback unavailable)"
    }
    $decision = Get-NativeRebuildDecision -Repo $script:RepoRoot
    if ($decision.Needed) {
        Write-LiveLog "DRYRUN" ("native rebuild: needed (reason=" + $decision.Reason + ", crates=" + $decision.CratesHash + ", stamp=" + $decision.StampHash + ")")
        [void](Invoke-ConditionalNativeRebuild -Repo $script:RepoRoot -Decision $decision -PythonExe (Resolve-VenvPython -Repo $script:RepoRoot -Explicit $Python))
    } else {
        Write-LiveLog "DRYRUN" ("native rebuild: skipped (reason=" + $decision.Reason + ", crates=" + $decision.CratesHash + ")")
    }
    $dryRunCheckpoint = $localCheckpoint
    if (-not $dryRunCheckpoint) {
        $dryRunCheckpoint = Join-Path $script:ArtifactsDir "<latest-release-checkpoint>.pt"
    }
    $dryRunPython = Resolve-AgentPython -Repo $script:RepoRoot -Explicit $Python
    $dryRunArgs = Build-AgentArguments -Checkpoint $dryRunCheckpoint -DeviceName $Device -HudDirectory $script:HudDir
    Write-LiveLog "DRYRUN" ("agent command: " + (Format-AgentCommand -PythonExe $dryRunPython -AgentArgs $dryRunArgs))
    Write-LiveLog "DRYRUN" "dry-run complete; no network, build, lock, or launch actions performed"
    exit 0
}

$launcherLockAcquired = $false
try {
    $launcherLockAcquired = Acquire-LauncherLock
    if (-not $launcherLockAcquired) {
        Write-LiveLog "INFO" "exiting without launch: launcher already active"
    } else {
        try {
            Sync-GitRepository
            $releaseInfo = Get-LatestReleasePlan
            $resolvedCheckpoint = Sync-ReleaseCheckpoint -ReleaseInfo $releaseInfo
            if (-not $resolvedCheckpoint) {
                $resolvedCheckpoint = Resolve-NewestLocalCheckpoint
            }
            if (-not $resolvedCheckpoint) {
                Write-LiveLog "WARN" "no .pt checkpoint available locally or from release; skipping agent launch"
            } else {
                Write-LiveLog "INFO" ("resolved checkpoint: " + $resolvedCheckpoint)
                $decision = Get-NativeRebuildDecision -Repo $script:RepoRoot
                $venvPython = Resolve-VenvPython -Repo $script:RepoRoot -Explicit $Python
                $rebuildOk = Invoke-ConditionalNativeRebuild -Repo $script:RepoRoot -Decision $decision -PythonExe $venvPython
                $nativeReady = $true
                if ($decision.Needed -and (-not $rebuildOk) -and (-not (Test-Path -LiteralPath $decision.NativePath))) {
                    Write-LiveLog "ERROR" "native extension missing and rebuild failed; skipping agent launch"
                    $nativeReady = $false
                }
                if ($nativeReady) {
                    $agentScript = Join-Path (Join-Path $script:RepoRoot "scripts") "run_balatrobot_agent.py"
                    $unsafeLaunchPath = $false
                    foreach ($candidatePath in @($script:RepoRoot, $agentScript, $resolvedCheckpoint, $script:HudDir)) {
                        if ($candidatePath -and (-not (Test-SafeLaunchPath -Path ([string]$candidatePath)))) {
                            $unsafeLaunchPath = $true
                        }
                    }
                    if ($unsafeLaunchPath) {
                        Write-LiveLog "ERROR" "unsafe control/quote characters in launch paths; skipping agent launch"
                    } elseif (-not (Test-Path -LiteralPath $agentScript)) {
                        Write-LiveLog "WARN" ("agent script not found: " + $agentScript + "; skipping launch")
                    } else {
                        $agentPython = Resolve-AgentPython -Repo $script:RepoRoot -Explicit $Python
                        $agentArgs = Build-AgentArguments -Checkpoint $resolvedCheckpoint -DeviceName $Device -HudDirectory $script:HudDir
                        Write-LiveLog "INFO" ("launching agent: " + (Format-AgentCommand -PythonExe $agentPython -AgentArgs $agentArgs))
                        $quotedAgentArgs = @()
                        foreach ($arg in $agentArgs) {
                            $quotedAgentArgs += (Quote-ProcessArgument -Value $arg)
                        }
                        $startParams = @{
                            FilePath = $agentPython
                            ArgumentList = $quotedAgentArgs
                            WorkingDirectory = $script:RepoRoot
                            WindowStyle = "Hidden"
                            PassThru = $true
                        }
                        $agentProcess = Start-Process @startParams
                        Write-LiveLog "INFO" ("agent started pid=" + $agentProcess.Id + "; holding launcher lock until agent exits")
                        try {
                            $agentProcess.WaitForExit()
                            Write-LiveLog "INFO" ("agent exited code=" + $agentProcess.ExitCode)
                        } catch {
                            Write-LiveLog "WARN" ("could not wait for agent process: " + $_.Exception.Message)
                        }
                    }
                }
            }
        } finally {
            Release-LauncherLock
            $launcherLockAcquired = $false
        }
    }
} catch {
    Write-LiveLog "ERROR" ("unhandled launcher error (safe exit): " + $_.Exception.Message)
    if ($launcherLockAcquired) {
        Release-LauncherLock
    }
}
exit 0
