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
         atomically rename it into ``artifacts\<asset>``. A non-empty verified
         SHA-256 is required; fallback accepts only locally verified ``.pt``
         with a strict companion ``.pt.sha256`` under ``artifacts\``.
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
    [switch]$AutoRestart,
    [switch]$NoAutoRestart,
    [switch]$NoRepeatLastRun,
    [ValidateSet("balatrobot", "exporter")]
    [string]$StateSource = "exporter",
    [ValidateRange(1, 65535)]
    [int]$ExporterPort = 47830,
    [switch]$NoLiveOverlapPimc
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$script:DryRun = [bool]$DryRun
$script:AutoRestart = [bool]$AutoRestart
$script:NoAutoRestart = [bool]$NoAutoRestart
$script:NoRepeatLastRun = [bool]$NoRepeatLastRun
$script:StateSource = [string]$StateSource
$script:ExporterPort = [int]$ExporterPort
$script:NoLiveOverlapPimc = [bool]$NoLiveOverlapPimc
# Pinned Windows 11 live stack (keep in sync with install.ps1/docs/tests).
$script:PinnedBalatroBotPackage = "balatrobot==1.5.2"
$script:PinnedBalatroBotTag = "v1.5.2"
$script:PinnedBalatroBotCommit = "9052d76f14723293f6c6b2cecaa791a5c4ae68f3"
$script:BalatroBotUrl = "http://127.0.0.1:12346"
$script:PinnedTorchVersion = "2.16.0"
$script:PinnedNumpyVersion = "2.5.4"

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

function Test-SafeReleaseFileName {
    param(
        [string]$Name,
        [string[]]$AllowedNames
    )
    if (-not $Name) { return $false }
    if ($Name.StartsWith("-")) { return $false }
    if ($Name.Contains("..")) { return $false }
    if ($Name -match '[\\/\*\?\[\]\s\x00-\x1F]') { return $false }
    return ($AllowedNames -contains $Name)
}

function Test-SafeShaAssetName {
    param([string]$Name)
    if (-not $Name) { return $false }
    if ($Name.StartsWith("-")) { return $false }
    if ($Name.Contains("..")) { return $false }
    if ($Name -match '[\\/\*\?\[\]\s\x00-\x1F]') { return $false }
    return ($Name.ToLowerInvariant().EndsWith(".sha256"))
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

function Parse-CheckpointSha256File {
    param(
        [string]$Path,
        [string]$AssetName
    )
    if (-not $Path -or -not $AssetName) { return $null }
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    try {
        $raw = [System.IO.File]::ReadAllText($Path)
        if ($raw.EndsWith("`r`n")) {
            $line = $raw.Substring(0, $raw.Length - 2)
        } elseif ($raw.EndsWith("`n")) {
            $line = $raw.Substring(0, $raw.Length - 1)
        } else {
            $line = $raw
        }
        if (-not $line -or ($line -match '[\r\n]')) { return $null }
        $escaped = [regex]::Escape($AssetName)
        if ($line -notmatch ("^([0-9a-f]{64})  " + $escaped + "$")) { return $null }
        return $Matches[1]
    } catch {
        return $null
    }
}

function Test-CheckpointFile {
    param(
        [string]$Path,
        [long]$ExpectedSize = 0,
        [string]$ExpectedDigest = ""
    )
    if (-not $ExpectedDigest -or ($ExpectedDigest -notmatch '^[0-9a-f]{64}$')) { return $false }
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    try {
        $length = (Get-Item -LiteralPath $Path).Length
    } catch {
        return $false
    }
    if ($length -le 0) { return $false }
    if (($ExpectedSize -gt 0) -and ($length -ne $ExpectedSize)) { return $false }
    try {
        $hash = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    } catch {
        return $false
    }
    if ($hash -ne $ExpectedDigest) { return $false }
    return $true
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
            $candidateName = [System.IO.Path]::GetFileName($candidate)
            if (-not (Test-SafeAssetName -Name $candidateName)) { continue }
            if (-not (Test-PathUnderRoot -Candidate $candidate -Root $artifactsRoot)) { continue }
            $sidecarPath = $candidate + ".sha256"
            $sidecarDigest = Parse-CheckpointSha256File -Path $sidecarPath -AssetName $candidateName
            if (-not $sidecarDigest) {
                Write-LiveLog "WARN" ("refusing unverified local checkpoint without valid companion .sha256: " + $candidateName)
                continue
            }
            if (Test-CheckpointFile -Path $candidate -ExpectedDigest $sidecarDigest) {
                return $candidate
            }
            Write-LiveLog "WARN" ("refusing local checkpoint failing SHA-256 verification against companion .sha256: " + $candidateName)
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
        Write-LiveLog "WARN" ("rejected unsafe release tag/asset metadata: " + $tag + "/" + $asset + "; falling back to verified local .pt under artifacts")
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
        if ($digestText -match '^[0-9a-f]{64}$') { $expectedDigest = $digestText }
    }
    $shaAsset = ""
    if ($ReleaseInfo.ContainsKey("ShaAsset")) {
        $candidateSha = [string]$ReleaseInfo.ShaAsset
        if ($candidateSha -and (Test-SafeShaAssetName -Name $candidateSha)) {
            $shaAsset = $candidateSha
        }
    }
    if (-not (Test-Path -LiteralPath $script:ArtifactsDir)) {
        New-Item -ItemType Directory -Path $script:ArtifactsDir -Force | Out-Null
    }
    $artifactsRoot = [System.IO.Path]::GetFullPath($script:ArtifactsDir)
    $final = [System.IO.Path]::GetFullPath((Join-Path $artifactsRoot $asset))
    if (-not (Test-PathUnderRoot -Candidate $final -Root $artifactsRoot) -or ([System.IO.Path]::GetFileName($final) -ne $asset)) {
        Write-LiveLog "WARN" ("resolved checkpoint path escapes artifacts root: " + $asset + "; falling back to verified local .pt under artifacts")
        return (Resolve-NewestLocalCheckpoint)
    }
    if ($script:DryRun) {
        if ($expectedDigest) {
            Write-LiveLog "DRYRUN" ("would verify local " + $asset + " or download release checkpoint " + $tag + "/" + $asset + " into artifacts\.tmp, require SHA-256 " + $expectedDigest + ", then atomic rename to artifacts\" + $asset)
        } elseif ($shaAsset) {
            Write-LiveLog "DRYRUN" ("would download checkpoint SHA-256 asset " + $shaAsset + " and require a verified digest before installing " + $asset + "; missing/invalid digest fails this checkpoint path")
        } else {
            Write-LiveLog "ERROR" ("refusing unverified checkpoint " + $asset + " during dry-run: no release digest metadata and no valid companion .sha256 asset")
        }
        return (Resolve-NewestLocalCheckpoint)
    }
    $stagingDir = Join-Path $script:ArtifactsDir ".tmp"
    $stagingRoot = [System.IO.Path]::GetFullPath($stagingDir)
    $stagedPath = [System.IO.Path]::GetFullPath((Join-Path $stagingRoot $asset))
    if (-not (Test-PathUnderRoot -Candidate $stagedPath -Root $stagingRoot)) {
        Write-LiveLog "WARN" ("staging checkpoint path escapes staging root: " + $asset + "; falling back to verified local .pt under artifacts")
        return (Resolve-NewestLocalCheckpoint)
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if (-not (Test-Path -LiteralPath $stagingDir)) {
            New-Item -ItemType Directory -Path $stagingDir -Force | Out-Null
        }
        if (-not $expectedDigest -and $shaAsset) {
            $stagedSha = [System.IO.Path]::GetFullPath((Join-Path $stagingRoot $shaAsset))
            if (-not (Test-PathUnderRoot -Candidate $stagedSha -Root $stagingRoot)) {
                Write-LiveLog "ERROR" ("staging checksum asset path escapes staging root: " + $shaAsset)
            } else {
                if ($null -eq (Get-Command gh -ErrorAction SilentlyContinue)) {
                    Write-LiveLog "ERROR" ("gh not found; cannot fetch checksum asset " + $shaAsset + " for checkpoint " + $asset)
                } else {
                    $shaDownload = @(& gh release download --pattern $shaAsset --dir $stagingDir --clobber -- $tag 2>&1)
                    $shaExit = $LASTEXITCODE
                    if ($shaExit -ne 0 -or -not (Test-Path -LiteralPath $stagedSha)) {
                        Write-LiveLog "ERROR" ("gh release download failed for checksum asset " + $shaAsset + " (exit=" + $shaExit + ")")
                    } else {
                        $parsedSha = Parse-CheckpointSha256File -Path $stagedSha -AssetName $asset
                        if ($parsedSha) {
                            $expectedDigest = $parsedSha
                            Write-LiveLog "INFO" ("resolved checkpoint SHA-256 from release asset " + $shaAsset)
                        } else {
                            Write-LiveLog "ERROR" ("failed strict SHA-256 parse of checkpoint checksum asset " + $shaAsset + " for " + $asset)
                        }
                    }
                }
            }
        }
        if (-not $expectedDigest) {
            Write-LiveLog "ERROR" ("refusing unverified checkpoint " + $asset + ": no valid release digest metadata or .sha256 asset; not downloading, installing, or accepting unverified file")
            return (Resolve-NewestLocalCheckpoint)
        }
        if (Test-Path -LiteralPath $final) {
            if (Test-CheckpointFile -Path $final -ExpectedSize $expectedSize -ExpectedDigest $expectedDigest) {
                Write-LiveLog "INFO" ("checkpoint already present locally and SHA-256 verified: " + $asset)
                return $final
            }
            Write-LiveLog "WARN" ("existing local checkpoint failed verified size/SHA-256 validation; refusing unverified file and attempting release download: " + $asset)
        }
        if ($null -eq (Get-Command gh -ErrorAction SilentlyContinue)) {
            Write-LiveLog "WARN" "gh not found for checkpoint download; falling back to verified local .pt under artifacts"
            return (Resolve-NewestLocalCheckpoint)
        }
        if (Test-Path -LiteralPath $stagedPath) {
            Remove-Item -LiteralPath $stagedPath -Force -ErrorAction SilentlyContinue
        }
        $downloadOutput = @(& gh release download --pattern $asset --dir $stagingDir --clobber -- $tag 2>&1)
        $downloadExit = $LASTEXITCODE
        if ($downloadExit -ne 0 -or -not (Test-Path -LiteralPath $stagedPath)) {
            Write-LiveLog "WARN" ("gh release download failed for " + $tag + "/" + $asset + " (exit=" + $downloadExit + "); falling back to verified local .pt under artifacts")
            return (Resolve-NewestLocalCheckpoint)
        }
        if (-not (Test-CheckpointFile -Path $stagedPath -ExpectedSize $expectedSize -ExpectedDigest $expectedDigest)) {
            Write-LiveLog "WARN" ("downloaded checkpoint failed verified size/SHA-256 validation for " + $asset + "; discarding and falling back to verified local .pt under artifacts")
            Remove-Item -LiteralPath $stagedPath -Force -ErrorAction SilentlyContinue
            return (Resolve-NewestLocalCheckpoint)
        }
        # Atomic rename within artifacts\ (same volume): artifacts\.tmp\<asset> -> artifacts\<asset>
        if (Test-Path -LiteralPath $final) {
            Remove-Item -LiteralPath $final -Force -ErrorAction SilentlyContinue
        }
        [System.IO.File]::Move($stagedPath, $final)
        Write-LiveLog "INFO" ("downloaded verified checkpoint " + $asset + " from release " + $tag + " (SHA-256 " + $expectedDigest + "; atomic rename .tmp -> artifacts)")
        return $final
    } catch {
        Write-LiveLog "WARN" ("checkpoint download failed safely; falling back to verified local .pt under artifacts: " + $_.Exception.Message)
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

function Get-LatestReleasePlan {
    if ($script:DryRun) {
        Write-LiveLog "DRYRUN" "would query latest private GitHub Release tag: gh release list --limit 1 --json tagName"
        Write-LiveLog "DRYRUN" "would locate .pt asset via gh release view <tag> --json assets; if missing in artifacts\, download via gh release download <tag> --pattern <asset>.pt --dir artifacts\.tmp --clobber then atomic rename to artifacts\<asset>"
        return $null
    }
    if ($null -eq (Get-Command gh -ErrorAction SilentlyContinue)) {
        Write-LiveLog "WARN" "gh not found; falling back to newest local .pt search (verified companion .sha256 required) under artifacts"
        return $null
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $listOutput = @(& gh release list --limit 1 --json tagName 2>$null)
        $listExit = $LASTEXITCODE
        if ($listExit -ne 0 -or $listOutput.Count -eq 0) {
            Write-LiveLog "WARN" ("gh release list failed (exit=" + $listExit + "); falling back to newest local .pt search (verified companion .sha256 required) under artifacts")
            return $null
        }
        $parsed = (($listOutput | Out-String).Trim()) | ConvertFrom-Json
        $items = @($parsed)
        if ($items.Count -eq 0) {
            Write-LiveLog "WARN" "gh release list returned no releases; falling back to newest local .pt search (verified companion .sha256 required) under artifacts"
            return $null
        }
        $first = $items[0]
        $tag = ""
        if (($null -ne $first) -and ($first.PSObject.Properties.Name -contains "tagName") -and $first.tagName) {
            $tag = [string]$first.tagName
        }
        if (-not $tag) {
            Write-LiveLog "WARN" "could not parse tagName from gh release list; falling back to newest local .pt search (verified companion .sha256 required) under artifacts"
            return $null
        }
        if (-not (Test-SafeReleaseTag -Tag $tag)) {
            Write-LiveLog "WARN" ("rejected unsafe/option-like release tag: " + $tag + "; falling back to newest local .pt search (verified companion .sha256 required) under artifacts")
            return $null
        }
        Write-LiveLog "INFO" ("latest GitHub Release tag: " + $tag)

        $viewOutput = @(& gh release view --json assets -- $tag 2>$null)
        $viewExit = $LASTEXITCODE
        if ($viewExit -ne 0 -or $viewOutput.Count -eq 0) {
            Write-LiveLog "WARN" ("gh release view failed for " + $tag + " (exit=" + $viewExit + "); falling back to newest local .pt search (verified companion .sha256 required) under artifacts")
            return $null
        }
        $view = (($viewOutput | Out-String).Trim()) | ConvertFrom-Json
        $candidates = @()
        $nativeAssetFound = $false
        $nativeSumsFound = $false
        $shaAssets = @()
        if (($null -ne $view) -and ($view.PSObject.Properties.Name -contains "assets") -and $view.assets) {
            foreach ($asset in @($view.assets)) {
                $name = ""
                if (($null -ne $asset) -and ($asset.PSObject.Properties.Name -contains "name") -and $asset.name) {
                    $name = [string]$asset.name
                }
                if ($name -eq "_native.pyd") {
                    $nativeAssetFound = $true
                } elseif ($name -eq "SHA256SUMS.txt") {
                    $nativeSumsFound = $true
                } elseif ($name -and $name.ToLowerInvariant().EndsWith(".sha256")) {
                    if (Test-SafeShaAssetName -Name $name) {
                        $shaAssets += $name
                    }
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
                        if ($digestText -match '^[0-9a-f]{64}$') {
                            $expectedDigest = $digestText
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
            Write-LiveLog "WARN" ("no .pt asset found in release " + $tag + "; falling back to newest local .pt search (verified companion .sha256 required) under artifacts")
            return $null
        }
        $selected = @($candidates | Sort-Object Uploaded, Name)[-1]
        $selectedShaAsset = ""
        foreach ($shaName in $shaAssets) {
            if ($shaName -eq ([string]$selected.Name + ".sha256")) {
                $selectedShaAsset = $shaName
                break
            }
        }
        if (-not $selectedShaAsset) {
            foreach ($shaName in $shaAssets) {
                if ($shaName.ToLowerInvariant().StartsWith(([string]$selected.Name).ToLowerInvariant())) {
                    $selectedShaAsset = $shaName
                    break
                }
            }
        }
        if ($nativeAssetFound -and (-not $nativeSumsFound)) {
            Write-LiveLog "WARN" "release contains _native.pyd without SHA256SUMS.txt; prebuilt native skipped"
            $nativeAssetFound = $false
        }
        if ($nativeSumsFound -and (-not $nativeAssetFound)) {
            Write-LiveLog "WARN" "release contains SHA256SUMS.txt without _native.pyd; prebuilt native skipped"
            $nativeSumsFound = $false
        }
        return @{
            Tag = $tag
            Asset = [string]$selected.Name
            Size = [long]$selected.Size
            Digest = [string]$selected.Digest
            ShaAsset = $selectedShaAsset
            NativeAvailable = ($nativeAssetFound -and $nativeSumsFound)
            NativeAsset = "_native.pyd"
            NativeSumsAsset = "SHA256SUMS.txt"
        }
    } catch {
        Write-LiveLog "WARN" ("release lookup failed safely; falling back to newest local .pt search (verified companion .sha256 required) under artifacts: " + $_.Exception.Message)
        return $null
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Sync-ReleaseNative {
    param([hashtable]$ReleaseInfo)
    if ($null -eq $ReleaseInfo) {
        Write-LiveLog "WARN" "no release metadata for prebuilt _native.pyd; local rebuild gate remains available"
        return @{ Installed = $false; Verified = $false; Reason = "no-release" }
    }
    $tag = ""
    if ($ReleaseInfo.ContainsKey("Tag")) { $tag = [string]$ReleaseInfo.Tag }
    if (-not (Test-SafeReleaseTag -Tag $tag)) {
        Write-LiveLog "WARN" "rejected unsafe release tag for prebuilt native"
        return @{ Installed = $false; Verified = $false; Reason = "unsafe-tag" }
    }
    $nativeAvailable = $false
    if ($ReleaseInfo.ContainsKey("NativeAvailable")) { $nativeAvailable = [bool]$ReleaseInfo.NativeAvailable }
    if (-not $nativeAvailable) {
        Write-LiveLog "WARN" ("release " + $tag + " has no validated _native.pyd + SHA256SUMS.txt pair; falling back to local rebuild gate")
        return @{ Installed = $false; Verified = $false; Reason = "missing-release-native" }
    }
    $nativeAsset = "_native.pyd"
    $sumsAsset = "SHA256SUMS.txt"
    if (-not (Test-SafeReleaseFileName -Name $nativeAsset -AllowedNames @("_native.pyd")) -or
        -not (Test-SafeReleaseFileName -Name $sumsAsset -AllowedNames @("SHA256SUMS.txt"))) {
        Write-LiveLog "WARN" "release prebuilt native asset names failed safe-name validation"
        return @{ Installed = $false; Verified = $false; Reason = "unsafe-asset-name" }
    }
    if ($script:DryRun) {
        Write-LiveLog "DRYRUN" ("would download release prebuilt " + $tag + "/_native.pyd + SHA256SUMS.txt, verify SHA-256 + PE x86_64/PyInit__native markers, then atomically install to src\balatro_fsd\_native.pyd")
        return @{ Installed = $false; Verified = $false; DryRun = $true; Reason = "dry-run" }
    }
    if ($null -eq (Get-Command gh -ErrorAction SilentlyContinue)) {
        Write-LiveLog "WARN" "gh not found; falling back to local rebuild gate for _native.pyd"
        return @{ Installed = $false; Verified = $false; Reason = "gh-missing" }
    }
    $stagingDir = Join-Path $script:ArtifactsDir ".tmp\native"
    $stagingRoot = [System.IO.Path]::GetFullPath($stagingDir)
    $stagedPyd = [System.IO.Path]::GetFullPath((Join-Path $stagingRoot $nativeAsset))
    $stagedSums = [System.IO.Path]::GetFullPath((Join-Path $stagingRoot $sumsAsset))
    if ((-not (Test-PathUnderRoot -Candidate $stagedPyd -Root $stagingRoot)) -or (-not (Test-PathUnderRoot -Candidate $stagedSums -Root $stagingRoot))) {
        Write-LiveLog "WARN" "prebuilt native staging path escapes staging root; falling back to local rebuild gate"
        return @{ Installed = $false; Verified = $false; Reason = "unsafe-staging" }
    }
    $tmpNative = ""
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if (-not (Test-Path -LiteralPath $stagingDir)) {
            New-Item -ItemType Directory -Path $stagingDir -Force | Out-Null
        }
        foreach ($staged in @($stagedPyd, $stagedSums)) {
            if (Test-Path -LiteralPath $staged) {
                Remove-Item -LiteralPath $staged -Force -ErrorAction SilentlyContinue
            }
        }
        $pydOut = @(& gh release download --pattern $nativeAsset --dir $stagingDir --clobber -- $tag 2>&1)
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $stagedPyd)) {
            Write-LiveLog "WARN" ("gh release download failed for prebuilt native " + $tag + "/_native.pyd; falling back to local rebuild gate")
            return @{ Installed = $false; Verified = $false; Reason = "download-failed" }
        }
        $sumsOut = @(& gh release download --pattern $sumsAsset --dir $stagingDir --clobber -- $tag 2>&1)
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $stagedSums)) {
            Write-LiveLog "WARN" ("gh release download failed for " + $tag + "/SHA256SUMS.txt; falling back to local rebuild gate")
            return @{ Installed = $false; Verified = $false; Reason = "sums-download-failed" }
        }
        $expectedNativeSha = Parse-CheckpointSha256File -Path $stagedSums -AssetName $nativeAsset
        if (-not $expectedNativeSha) {
            Write-LiveLog "WARN" "release SHA256SUMS.txt failed strict single-line format validation; falling back to local rebuild gate"
            return @{ Installed = $false; Verified = $false; Reason = "bad-sums-format" }
        }
        $pydBytes = [System.IO.File]::ReadAllBytes($stagedPyd)
        $sha = [System.Security.Cryptography.SHA256]::Create()
        try {
            $actualHashBytes = $sha.ComputeHash($pydBytes)
            $actualNativeSha = ([System.BitConverter]::ToString($actualHashBytes).Replace("-", "").ToLowerInvariant())
        } finally {
            $sha.Dispose()
        }
        if ($actualNativeSha -ne $expectedNativeSha) {
            Write-LiveLog "WARN" ("release prebuilt _native.pyd SHA-256 mismatch (expected " + $expectedNativeSha + ", got " + $actualNativeSha + "); falling back to local rebuild gate")
            return @{ Installed = $false; Verified = $false; Reason = "checksum-mismatch" }
        }
        if ($pydBytes.Length -lt 64 -or $pydBytes[0] -ne 0x4D -or $pydBytes[1] -ne 0x5A) {
            Write-LiveLog "WARN" "release prebuilt _native.pyd is not a valid MZ/PE binary; falling back to local rebuild gate"
            return @{ Installed = $false; Verified = $false; Reason = "bad-pe" }
        }
        $peOffset = ([int]$pydBytes[0x3C]) + (([int]$pydBytes[0x3D]) -shl 8) + (([int]$pydBytes[0x3E]) -shl 16) + (([int]$pydBytes[0x3F]) -shl 24)
        if (($peOffset + 6 -gt $pydBytes.Length) -or
            ($pydBytes[$peOffset] -ne 0x50) -or ($pydBytes[$peOffset + 1] -ne 0x45) -or
            ($pydBytes[$peOffset + 2] -ne 0) -or ($pydBytes[$peOffset + 3] -ne 0)) {
            Write-LiveLog "WARN" "release prebuilt _native.pyd has invalid PE signature; falling back to local rebuild gate"
            return @{ Installed = $false; Verified = $false; Reason = "bad-pe" }
        }
        $machine = ([int]$pydBytes[$peOffset + 4]) + (([int]$pydBytes[$peOffset + 5]) -shl 8)
        if ($machine -ne 0x8664) {
            Write-LiveLog "WARN" ("release prebuilt _native.pyd PE machine is not x86_64: 0x" + $machine.ToString("x4") + "; falling back to local rebuild gate")
            return @{ Installed = $false; Verified = $false; Reason = "bad-machine" }
        }
        $pydText = [System.Text.Encoding]::ASCII.GetString($pydBytes)
        if (-not $pydText.Contains("PyInit__native")) {
            Write-LiveLog "WARN" "release prebuilt _native.pyd missing PyInit__native marker; falling back to local rebuild gate"
            return @{ Installed = $false; Verified = $false; Reason = "missing-pyinit" }
        }
        if ($pydText.Contains("heuristic-v3")) {
            Write-LiveLog "WARN" "release prebuilt _native.pyd contains forbidden heuristic-v3 marker; falling back to local rebuild gate"
            return @{ Installed = $false; Verified = $false; Reason = "forbidden-marker" }
        }
        $nativePath = Join-Path (Join-Path (Join-Path $script:RepoRoot "src") "balatro_fsd") "_native.pyd"
        $nativeDir = Split-Path -Parent $nativePath
        if ($nativeDir -and -not (Test-Path -LiteralPath $nativeDir)) {
            New-Item -ItemType Directory -Path $nativeDir -Force | Out-Null
        }
        $tmpNative = $nativePath + ".tmp." + $PID
        if (Test-Path -LiteralPath $tmpNative) {
            Remove-Item -LiteralPath $tmpNative -Force -ErrorAction SilentlyContinue
        }
        Copy-Item -LiteralPath $stagedPyd -Destination $tmpNative -Force
        if (-not (Test-Path -LiteralPath $tmpNative) -or ((Get-Item -LiteralPath $tmpNative).Length -le 0)) {
            Write-LiveLog "WARN" "staged release _native.pyd copy failed; falling back to local rebuild gate"
            return @{ Installed = $false; Verified = $false; Reason = "staging-copy-failed" }
        }
        Move-Item -LiteralPath $tmpNative -Destination $nativePath -Force
        $stampPath = Join-Path $script:ArtifactsDir ".native_crates_tree"
        $cratesHash = Get-CratesTreeHash -Repo $script:RepoRoot
        if ($cratesHash) {
            [System.IO.File]::WriteAllText($stampPath, ([string]$cratesHash) + "`r`n", [System.Text.Encoding]::ASCII)
        }
        try {
            if (-not (Test-Path -LiteralPath $script:ArtifactsDir)) {
                New-Item -ItemType Directory -Path $script:ArtifactsDir -Force | Out-Null
            }
            $sumsCachePath = Join-Path $script:ArtifactsDir "SHA256SUMS.txt"
            [System.IO.File]::WriteAllText($sumsCachePath, ($expectedNativeSha + "  " + $nativeAsset + "`n"), [System.Text.Encoding]::ASCII)
        } catch {
            Write-LiveLog "WARN" ("could not persist verified SHA256SUMS.txt under artifacts: " + $_.Exception.Message)
        }
        Write-LiveLog "INFO" ("installed verified release prebuilt _native.pyd from " + $tag + " (SHA-256 " + $actualNativeSha + "; atomic temp -> src\balatro_fsd\_native.pyd)")
        return @{ Installed = $true; Verified = $true; Path = $nativePath; Sha256 = $actualNativeSha; Tag = $tag }
    } catch {
        Write-LiveLog "WARN" ("prebuilt native sync failed safely; falling back to local rebuild gate: " + $_.Exception.Message)
        return @{ Installed = $false; Verified = $false; Reason = "exception" }
    } finally {
        $ErrorActionPreference = $prevEap
        try {
            if ($tmpNative -and (Test-Path -LiteralPath $tmpNative)) {
                Remove-Item -LiteralPath $tmpNative -Force -ErrorAction SilentlyContinue
            }
            if (Test-Path -LiteralPath $stagingDir) {
                Remove-Item -LiteralPath $stagingDir -Recurse -Force -ErrorAction SilentlyContinue
            }
        } catch {
            # Best-effort cleanup only.
        }
    }
}

function Test-BalatroBotServerHealth {
    param(
        [string]$Url = "http://127.0.0.1:12346",
        [int]$TimeoutSeconds = 2
    )
    try {
        $body = '{"jsonrpc":"2.0","method":"health","params":{},"id":1}'
        $response = Invoke-RestMethod -Method Post -Uri $Url -ContentType "application/json" -Body $body -TimeoutSec $TimeoutSeconds
        if ($null -eq $response) { return $false }
        if ($response.PSObject.Properties.Name -contains "error" -and $null -ne $response.error) { return $false }
        if ($response.PSObject.Properties.Name -contains "result" -and $null -ne $response.result) {
            if ($response.result.PSObject.Properties.Name -contains "status") {
                return ([string]$response.result.status -eq "ok")
            }
            return $true
        }
        return $false
    } catch {
        return $false
    }
}

function Ensure-BalatroBotServer {
    param(
        [string]$Url = "http://127.0.0.1:12346",
        [int]$TimeoutSeconds = 30
    )
    if (Test-BalatroBotServerHealth -Url $Url) {
        Write-LiveLog "INFO" ("BalatroBot server already healthy: " + $Url)
        return $true
    }
    if ($script:DryRun) {
        Write-LiveLog "DRYRUN" ("would start pinned uvx --from " + $script:PinnedBalatroBotPackage + " balatrobot serve --host 127.0.0.1 --port 12346 --fast, then wait for POST / health before launching the agent")
        return $true
    }
    if ($null -eq (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-LiveLog "WARN" "uv not found; cannot start pinned BalatroBot server"
        return $false
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $versionOutput = @(& uv run --no-project --with $script:PinnedBalatroBotPackage python -c "import importlib.metadata as m; print(m.version('balatrobot'))" 2>&1)
        $versionExit = $LASTEXITCODE
        $versionText = (($versionOutput | Out-String).Trim())
        if ($versionExit -ne 0 -or ($versionText -ne "1.5.2")) {
            Write-LiveLog "WARN" ("pinned BalatroBot package version check failed (expected 1.5.2, got " + $versionText + "); falling back to agent --wait-for-server")
            return $false
        }
        $uri = [System.Uri]$Url
        $serverArgs = @(
            "run", "--no-project", "--with", $script:PinnedBalatroBotPackage,
            "balatrobot", "serve", "--host", $uri.Host, "--port", "$($uri.Port)", "--fast"
        )
        $serverProcess = Start-Process -FilePath "uv" -ArgumentList $serverArgs -WindowStyle Hidden -PassThru
        $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
        while ((Get-Date) -lt $deadline) {
            if (Test-BalatroBotServerHealth -Url $Url) {
                Write-LiveLog "INFO" ("started pinned BalatroBot server " + $script:PinnedBalatroBotTag + " pid=" + $serverProcess.Id + " url=" + $Url)
                return $true
            }
            Start-Sleep -Milliseconds 500
        }
        Write-LiveLog "WARN" ("BalatroBot server did not become healthy within " + $TimeoutSeconds + "s; falling back to agent --wait-for-server")
        return $false
    } catch {
        Write-LiveLog "WARN" ("failed to start pinned BalatroBot server: " + $_.Exception.Message)
        return $false
    } finally {
        $ErrorActionPreference = $prevEap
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
    $tmpNative = ""
    $tmpStamp = ""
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
        try {
            if ($tmpNative -and (Test-Path -LiteralPath $tmpNative)) {
                Remove-Item -LiteralPath $tmpNative -Force -ErrorAction SilentlyContinue
            }
            if ($tmpStamp -and (Test-Path -LiteralPath $tmpStamp)) {
                Remove-Item -LiteralPath $tmpStamp -Force -ErrorAction SilentlyContinue
            }
        } catch {
            # Best-effort cleanup only.
        }
        if ([string]::IsNullOrEmpty($oldPyo3)) {
            Remove-Item Env:PYO3_PYTHON -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable("PYO3_PYTHON", $oldPyo3, "Process")
        }
        $stopwatch.Stop()
    }
}

function Get-NativeLocalCheck {
    param(
        [string]$Repo,
        [string]$PythonExe
    )
    $result = @{
        Checked = $false
        Valid = $false
        ExitCode = -1
        Message = ""
    }
    if ($script:DryRun) {
        Write-LiveLog "DRYRUN" "would run native_updater.py --check-only --json to validate existing _native.pyd (PE x86_64, required symbols, checksum/version marker)"
        return $result
    }
    $updaterScript = Join-Path (Join-Path (Join-Path (Join-Path $Repo "src") "balatro_fsd") "live") "native_updater.py"
    if (-not (Test-Path -LiteralPath $updaterScript)) {
        $result.Message = "native_updater.py missing"
        return $result
    }
    $python = Resolve-VenvPython -Repo $Repo -Explicit $PythonExe
    if (-not $python) {
        $python = "python"
    }
    if ($null -eq (Get-Command $python -ErrorAction SilentlyContinue)) {
        $result.Message = "updater python not found"
        return $result
    }
    $checkArgs = @($updaterScript, "--repo-root", $Repo, "--check-only", "--json")
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $env:PYTHONDONTWRITEBYTECODE = "1"
        $output = @(& $python @checkArgs 2>&1)
        $exitCode = $LASTEXITCODE
        $result.Checked = $true
        $result.ExitCode = $exitCode
        $jsonText = ""
        foreach ($line in @($output)) {
            if ($null -eq $line) { continue }
            $text = ([string]$line).Trim()
            if ($text.StartsWith("{") -and $text.EndsWith("}")) {
                $jsonText = $text
            }
        }
        if ($jsonText.Length -gt 0) {
            try {
                $parsed = $jsonText | ConvertFrom-Json
                if (($null -ne $parsed) -and ($parsed.PSObject.Properties.Name -contains "valid")) {
                    $result.Valid = ([bool]$parsed.valid) -and ($exitCode -eq 0)
                }
            } catch {
                $result.Message = "invalid native check JSON"
            }
        }
        if ($result.Valid) {
            $result.Message = "native local validation passed"
        } elseif (-not $result.Message) {
            $result.Message = "native local validation failed (exit=" + $exitCode + ")"
        }
        return $result
    } catch {
        $result.Message = "native local check failed safely: " + $_.Exception.Message
        return $result
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Invoke-NativeModUpdater {
    param(
        [string]$Repo,
        [string]$HudDirectory,
        [string]$PythonExe,
        [hashtable]$ReleaseInfo = $null
    )
    $result = @{
        Handled = $false
        NativeReady = $false
        RestartRequired = $false
        Message = ""
        ExitCode = -1
    }
    if ($script:DryRun) {
        Write-LiveLog "DRYRUN" "would run src\balatro_fsd\live\native_updater.py (release _native.pyd preferred; dev cargo fallback only when local source newer + cargo; mod Lua sync + atomic status JSON for HUD)"
        return $result
    }
    $updaterScript = Join-Path (Join-Path (Join-Path (Join-Path $Repo "src") "balatro_fsd") "live") "native_updater.py"
    if (-not (Test-Path -LiteralPath $updaterScript)) {
        Write-LiveLog "WARN" ("native/mod updater script missing: " + $updaterScript + "; continuing with launcher native gate")
        return $result
    }
    $python = Resolve-VenvPython -Repo $Repo -Explicit $PythonExe
    if (-not $python) {
        $python = "python"
    }
    if ($HudDirectory) {
        $statusFile = Join-Path $HudDirectory "fsd_update_status.json"
    } else {
        $statusFile = Join-Path $script:ArtifactsDir "fsd_update_status.json"
    }
    $updaterArgs = @($updaterScript, "--repo-root", $Repo, "--status-file", $statusFile)
    if ($HudDirectory) {
        $updaterArgs += @("--hud-dir", $HudDirectory)
    }
    if ($null -eq (Get-Command $python -ErrorAction SilentlyContinue)) {
        Write-LiveLog "WARN" ("updater python not found: " + $python + "; continuing with launcher native gate")
        return $result
    }
    $updaterArgs += @("--python-exe", $python)
    $tag = ""
    if (($null -ne $ReleaseInfo) -and $ReleaseInfo.ContainsKey("Tag")) {
        $candidateTag = [string]$ReleaseInfo.Tag
        if (Test-SafeReleaseTag -Tag $candidateTag) {
            $tag = $candidateTag
        }
    }
    if ($tag) {
        $updaterArgs += @("--release-tag", $tag)
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $previousSeq = [long]-1
        if (Test-Path -LiteralPath $statusFile) {
            try {
                $prevStatus = ([System.IO.File]::ReadAllText($statusFile) | ConvertFrom-Json)
                if (($null -ne $prevStatus) -and ($prevStatus.PSObject.Properties.Name -contains "seq")) {
                    $previousSeq = [long]$prevStatus.seq
                }
            } catch {
                $previousSeq = [long]-1
            }
        }
        $env:PYTHONDONTWRITEBYTECODE = "1"
        $output = @(& $python @updaterArgs 2>&1)
        $exitCode = $LASTEXITCODE
        $result.ExitCode = $exitCode
        foreach ($line in @($output)) {
            if ($null -ne $line -and ([string]$line).Trim().Length -gt 0) {
                Write-LiveLog "INFO" ("updater: " + ([string]$line).Trim())
            }
        }
        if ($exitCode -ne 0) {
            Write-LiveLog "WARN" ("native/mod updater exited with code " + $exitCode + "; launcher native fallback remains available")
        }
        if (($exitCode -eq 0) -and (Test-Path -LiteralPath $statusFile)) {
            try {
                $status = ([System.IO.File]::ReadAllText($statusFile) | ConvertFrom-Json)
                if ($null -ne $status) {
                    $statusSeq = [long]-1
                    if ($status.PSObject.Properties.Name -contains "seq") {
                        $statusSeq = [long]$status.seq
                    }
                    if ($statusSeq -gt $previousSeq) {
                        $result.Handled = $true
                        if ($status.PSObject.Properties.Name -contains "message") {
                            $result.Message = [string]$status.message
                        }
                        if ($status.PSObject.Properties.Name -contains "native_ready") {
                            $result.NativeReady = [bool]$status.native_ready
                        }
                        if ($status.PSObject.Properties.Name -contains "restart_required") {
                            $result.RestartRequired = [bool]$status.restart_required
                        }
                        if ($result.RestartRequired) {
                            Write-LiveLog "INFO" "HUD mod files changed; update applies on next Balatro restart"
                        }
                    } else {
                        Write-LiveLog "WARN" "updater status JSON was not refreshed by this run; not trusting it"
                    }
                }
            } catch {
                Write-LiveLog "WARN" ("could not parse updater status JSON: " + $_.Exception.Message)
            }
        } elseif ($exitCode -eq 0) {
            Write-LiveLog "WARN" "updater did not write status JSON; not marking native as handled"
        }
        return $result
    } catch {
        Write-LiveLog "WARN" ("native/mod updater failed safely: " + $_.Exception.Message)
        return $result
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Start-NativeModUpdaterBackground {
    param(
        [string]$Repo,
        [string]$HudDirectory,
        [string]$PythonExe,
        [hashtable]$ReleaseInfo = $null
    )
    $result = @{
        Started = $false
        Pid = 0
        StatusFile = ""
        Message = ""
    }
    if ($script:DryRun) {
        Write-LiveLog "DRYRUN" "would start background src\balatro_fsd\live\native_updater.py (non-blocking; existing native binary remains usable)"
        return $result
    }
    $updaterScript = Join-Path (Join-Path (Join-Path (Join-Path $Repo "src") "balatro_fsd") "live") "native_updater.py"
    if (-not (Test-Path -LiteralPath $updaterScript)) {
        Write-LiveLog "WARN" ("native/mod updater script missing: " + $updaterScript + "; continuing with existing native binary")
        return $result
    }
    $python = Resolve-VenvPython -Repo $Repo -Explicit $PythonExe
    if (-not $python) {
        $python = "python"
    }
    if ($null -eq (Get-Command $python -ErrorAction SilentlyContinue)) {
        Write-LiveLog "WARN" ("updater python not found: " + $python + "; continuing with existing native binary")
        return $result
    }
    if ($HudDirectory) {
        $statusFile = Join-Path $HudDirectory "fsd_update_status.json"
    } else {
        $statusFile = Join-Path $script:ArtifactsDir "fsd_update_status.json"
    }
    $updaterArgs = @(
        $updaterScript,
        "--repo-root", $Repo,
        "--status-file", $statusFile,
        "--python-exe", $python
    )
    if ($HudDirectory) {
        $updaterArgs += @("--hud-dir", $HudDirectory)
    }
    $tag = ""
    if (($null -ne $ReleaseInfo) -and $ReleaseInfo.ContainsKey("Tag")) {
        $candidateTag = [string]$ReleaseInfo.Tag
        if (Test-SafeReleaseTag -Tag $candidateTag) {
            $tag = $candidateTag
        }
    }
    if ($tag) {
        $updaterArgs += @("--release-tag", $tag)
    }
    $quotedUpdaterArgs = @()
    foreach ($arg in $updaterArgs) {
        $quotedUpdaterArgs += (Quote-ProcessArgument -Value $arg)
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $env:PYTHONDONTWRITEBYTECODE = "1"
        $startParams = @{
            FilePath = $python
            ArgumentList = $quotedUpdaterArgs
            WorkingDirectory = $Repo
            WindowStyle = "Hidden"
            PassThru = $true
        }
        $updaterProcess = Start-Process @startParams
        $result.Started = $true
        $result.Pid = $updaterProcess.Id
        $result.StatusFile = $statusFile
        Write-LiveLog "INFO" ("started background native/mod updater pid=" + $updaterProcess.Id + "; existing native binary remains usable")
        return $result
    } catch {
        Write-LiveLog "WARN" ("background native/mod updater failed to start safely: " + $_.Exception.Message)
        return $result
    } finally {
        $ErrorActionPreference = $prevEap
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
        "--exit-on-disconnect",
        "--state-source", $script:StateSource,
        "--exporter-port", "$script:ExporterPort"
    )
    if (($script:StateSource -eq "exporter") -and (-not $script:NoLiveOverlapPimc)) {
        $agentArgs += "--live-overlap-pimc"
    }
    $autoRestartEnabled = $true
    if ($script:AutoRestart) {
        $autoRestartEnabled = $true
    }
    if ($script:NoAutoRestart) {
        $autoRestartEnabled = $false
    }
    if ($autoRestartEnabled) {
        $agentArgs += "--auto-restart"
        if (-not $script:NoRepeatLastRun) {
            $agentArgs += "--repeat-last-run"
        }
    } else {
        $agentArgs += "--no-auto-restart"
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
    Write-LiveLog "DRYRUN" "native prebuilt policy: prefer release _native.pyd + SHA256SUMS.txt (SHA-256 + PE x86_64/PyInit__native verified, atomic temp -> replace); fallback to local rebuild gate only after logged failure validation"
    [void](Invoke-NativeModUpdater -Repo $script:RepoRoot -HudDirectory $script:HudDir -PythonExe $Python)
    Write-LiveLog "DRYRUN" "BalatroBot server order: verify POST / health at http://127.0.0.1:12346; if unhealthy start pinned balatrobot==1.5.2 serve and wait for health before launching agent"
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
            $existingNativeUsable = $false
            $nativeLocalCheck = Get-NativeLocalCheck -Repo $script:RepoRoot -PythonExe $Python
            if ($nativeLocalCheck.Valid) {
                $existingNativeUsable = $true
                Write-LiveLog "INFO" "existing _native.pyd passed fast local validation (PE/symbols/checksum/version)"
            } else {
                Write-LiveLog "WARN" ("existing _native.pyd failed fast local validation (" + $nativeLocalCheck.Message + "); using synchronous updater and legacy native fallback gate")
            }
            $updaterInfo = @{
                Handled = $false
                NativeReady = $false
                RestartRequired = $false
                Message = ""
                ExitCode = 0
            }
            $backgroundUpdaterStarted = $false
            if ($existingNativeUsable) {
                $backgroundUpdater = Start-NativeModUpdaterBackground -Repo $script:RepoRoot -HudDirectory $script:HudDir -PythonExe $Python -ReleaseInfo $releaseInfo
                if ($backgroundUpdater.Started) {
                    $backgroundUpdaterStarted = $true
                    $updaterInfo.Handled = $true
                    $updaterInfo.NativeReady = $true
                    $updaterInfo.Message = "existing native binary validated; updater background"
                    Write-LiveLog "INFO" ("native/mod updater running in background pid=" + $backgroundUpdater.Pid + "; launching with validated existing native binary")
                } else {
                    Write-LiveLog "WARN" "background native/mod updater failed to start; falling back to synchronous updater and legacy native gate"
                }
            }
            if (-not $backgroundUpdaterStarted) {
                $updaterInfo = Invoke-NativeModUpdater -Repo $script:RepoRoot -HudDirectory $script:HudDir -PythonExe $Python -ReleaseInfo $releaseInfo
                if (-not $updaterInfo.Handled) {
                    Write-LiveLog "WARN" "synchronous native/mod updater did not run; falling back to legacy native gate"
                }
            }
            $resolvedCheckpoint = Sync-ReleaseCheckpoint -ReleaseInfo $releaseInfo
            if (-not $resolvedCheckpoint) {
                $resolvedCheckpoint = Resolve-NewestLocalCheckpoint
            }
            if (-not $resolvedCheckpoint) {
                Write-LiveLog "WARN" "no .pt checkpoint available locally or from release; skipping agent launch"
            } else {
                Write-LiveLog "INFO" ("resolved checkpoint: " + $resolvedCheckpoint)
                $nativeReady = $true
                if ($updaterInfo.Handled -and $updaterInfo.NativeReady) {
                    Write-LiveLog "INFO" ("native/mod updater complete: " + $updaterInfo.Message + "; skipping legacy native download/rebuild gate")
                } else {
                    $prebuiltNative = Sync-ReleaseNative -ReleaseInfo $releaseInfo
                    $nativeReady = $true
                    if ($prebuiltNative.Installed) {
                        Write-LiveLog "INFO" "using verified release prebuilt _native.pyd; skipping local rebuild gate"
                    } else {
                        Write-LiveLog "INFO" "release prebuilt _native.pyd not used; falling back to local rebuild gate (logged)"
                        $decision = Get-NativeRebuildDecision -Repo $script:RepoRoot
                        $venvPython = Resolve-VenvPython -Repo $script:RepoRoot -Explicit $Python
                        $rebuildOk = Invoke-ConditionalNativeRebuild -Repo $script:RepoRoot -Decision $decision -PythonExe $venvPython
                        if ($decision.Needed -and (-not $rebuildOk) -and (-not (Test-Path -LiteralPath $decision.NativePath))) {
                            Write-LiveLog "ERROR" "native extension missing and rebuild failed; skipping agent launch"
                            $nativeReady = $false
                        }
                    }
                }
                if ($nativeReady) {
                    if (-not (Ensure-BalatroBotServer -Url $script:BalatroBotUrl)) {
                        Write-LiveLog "WARN" "BalatroBot server not healthy after start/healthcheck; continuing with agent --wait-for-server"
                    }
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
