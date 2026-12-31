#requires -Version 5.1
<#
.SYNOPSIS
    Background auto-sync and live agent launcher for Windows 11 (BalatroFSD_HUD).

.DESCRIPTION
    Started hidden/detached via a WMI Win32_Process.Create helper VBS
    (``powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden``)
    when BalatroFSD_HUD loads in Balatro. It never blocks the game UI and is
    safe to run offline:

      1. Acquire a PID-backed single-instance lock
         (artifacts\live_autolaunch.lock) so Balatro restarts / Lua mode
         reloads cannot spawn duplicate run_balatrobot_agent.py processes.
      2. Best-effort ``git pull --ff-only origin main`` ONLY when tracked
         files are clean (untracked temp files allowed); conflicting untracked
         files are preserved and offline/failures are logged as warnings.
      3. Resolve the latest GitHub Release over HTTPS REST API (``gh`` CLI not
         required; optional ``GH_TOKEN``/``GITHUB_TOKEN`` or ``gh auth token``), locate a ``.pt``
         asset, and download it via HTTPS into ``artifacts\.tmp`` when missing
         or mismatched locally, then atomically rename it into
         ``artifacts\<asset>``. A verified SHA-256 (release digest or strict
         companion ``.sha256``) is required; offline/rate-limit fallback keeps
         locally verified files and writes a HUD update notice.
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
    [string]$ReleaseTag = "",
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "cuda",
    [string]$Python = "",
    [string]$HudDir = "",
    [string]$LogFile = "",
    [string]$LockFile = "",
    [switch]$AutoRestart,
    [switch]$NoAutoRestart,
    [switch]$NoBalatroAutoRestart,
    [switch]$NoRepeatLastRun,
    [ValidateSet("balatrobot", "exporter")]
    [string]$StateSource = "exporter",
    [ValidateRange(1, 65535)]
    [int]$ExporterPort = 47830,
    [string]$Url = "http://127.0.0.1:12346",
    [ValidateRange(0, 600000)]
    [int]$DelayMs = 400,
    [string]$Deck = "RED",
    [string]$Stake = "WHITE",
    [switch]$StartPaused,
    [switch]$AutoLogRotate,
    [switch]$NoAutoLogRotate,
    [switch]$EnableLiveOverlapPimc,
    [switch]$NoLiveOverlapPimc,
    [switch]$SkipServerStart
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$script:DryRun = [bool]$DryRun
$script:AutoRestart = [bool]$AutoRestart
$script:NoAutoRestart = [bool]$NoAutoRestart
$script:NoBalatroAutoRestart = [bool]$NoBalatroAutoRestart
$script:NoRepeatLastRun = [bool]$NoRepeatLastRun
$script:StateSource = [string]$StateSource
$script:ExporterPort = [int]$ExporterPort
$script:Url = [string]$Url
$script:DelayMs = [int]$DelayMs
$script:Deck = [string]$Deck
$script:Stake = [string]$Stake
$script:StartPaused = [bool]$StartPaused
$script:AutoLogRotate = [bool]$AutoLogRotate
$script:NoAutoLogRotate = [bool]$NoAutoLogRotate
$script:EnableLiveOverlapPimc = [bool]$EnableLiveOverlapPimc
$script:NoLiveOverlapPimc = [bool]$NoLiveOverlapPimc
$script:SkipServerStart = [bool]$SkipServerStart
$script:ReleaseTag = [string]$ReleaseTag
# Pinned Windows 11 live stack (keep in sync with install.ps1/docs/tests).
$script:PinnedBalatroBotPackage = "balatrobot==1.5.2"
$script:PinnedBalatroBotTag = "v1.5.2"
$script:PinnedBalatroBotCommit = "9052d76f14723293f6c6b2cecaa791a5c4ae68f3"
$script:BalatroBotUrl = "http://127.0.0.1:12346"
$script:PinnedTorchVersion = "2.16.0"
$script:PinnedNumpyVersion = "2.5.4"
$script:GitHubAuthTokenResolved = $false
$script:GitHubAuthToken = ""
$script:NativeUpdaterWaitTimeoutMs = 30000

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

function Get-UpdateStatusPath {
    if ($script:HudDir) {
        return (Join-Path $script:HudDir "fsd_update_status.json")
    }
    return (Join-Path $script:ArtifactsDir "fsd_update_status.json")
}

function Write-UpdateStatusNotice {
    param(
        [string]$Message,
        [string]$Outcome = "fallback_offline",
        [string]$Notice = "",
        [string]$Phase = "error"
    )
    if ($script:DryRun) { return }
    try {
        $statusPath = Get-UpdateStatusPath
        $dir = Split-Path -Parent $statusPath
        if ($dir -and -not (Test-Path -LiteralPath $dir)) {
            New-Item -ItemType Directory -Path $dir -Force | Out-Null
        }
        $prev = $null
        if (Test-Path -LiteralPath $statusPath) {
            try {
                $raw = [System.IO.File]::ReadAllText($statusPath)
                if ($raw -and $raw.Trim().Length -gt 0) {
                    $prev = $raw | ConvertFrom-Json
                }
            } catch {
                $prev = $null
            }
        }
        $prevSeq = [long]0
        if (($null -ne $prev) -and ($prev.PSObject.Properties.Name -contains "seq")) {
            try { $prevSeq = [long]$prev.seq } catch { $prevSeq = [long]0 }
        }
        if ($prevSeq -lt 0) { $prevSeq = [long]0 }
        $clean = (([string]$Message) -replace '\s+', ' ').Trim()
        if ($clean.Length -gt 96) { $clean = $clean.Substring(0, 93) + "..." }
        $cleanNotice = (([string]$Notice) -replace '\s+', ' ').Trim()
        if ($cleanNotice.Length -gt 96) { $cleanNotice = $cleanNotice.Substring(0, 93) + "..." }
        $nativeReady = $false
        $nativeUpdated = $false
        $nativeSha = ""
        $releaseTag = ""
        $modsChanged = 0
        $luaChanged = $false
        # Fresh fallback/error notices must not inherit stale restart_required/notice
        # from an older status update (which would obscure the new error message).
        $restartRequired = $false
        if ($null -ne $prev) {
            if ($prev.PSObject.Properties.Name -contains "native_ready") { try { $nativeReady = [bool]$prev.native_ready } catch { $nativeReady = $false } }
            if ($prev.PSObject.Properties.Name -contains "native_sha256") { $nativeSha = [string]$prev.native_sha256 }
            if ($prev.PSObject.Properties.Name -contains "release_tag") { $releaseTag = [string]$prev.release_tag }
            if ($prev.PSObject.Properties.Name -contains "mods_changed_count") { try { $modsChanged = [int]$prev.mods_changed_count } catch { $modsChanged = 0 } }
            if ($prev.PSObject.Properties.Name -contains "lua_changed") { try { $luaChanged = [bool]$prev.lua_changed } catch { $luaChanged = $false } }
        }
        $nowUnix = [long]([System.DateTimeOffset]::UtcNow.ToUnixTimeSeconds())
        $payload = [ordered]@{
            schema = "win11_fsd_update_v1"
            seq = ($prevSeq + 1)
            updated_at = $nowUnix
            phase = $Phase
            message = $clean
            outcome = $Outcome
            source = "launcher"
            native_ready = $nativeReady
            native_updated = $nativeUpdated
            native_sha256 = $nativeSha
            release_tag = $releaseTag
            mods_changed_count = [Math]::Max(0, $modsChanged)
            lua_changed = $luaChanged
            restart_required = $restartRequired
            notice = $cleanNotice
        }
        $json = ($payload | ConvertTo-Json -Compress -Depth 4) + "`n"
        $tmpPath = $statusPath + ".tmp." + $PID
        [System.IO.File]::WriteAllText(
            $tmpPath,
            $json,
            (New-Object -TypeName System.Text.UTF8Encoding -ArgumentList $false)
        )
        Move-Item -LiteralPath $tmpPath -Destination $statusPath -Force
    } catch {
        # Best-effort HUD notice only; never break launch.
    }
}

function Test-OfflineOrRateLimitError {
    param(
        [string]$Message = "",
        [int]$StatusCode = 0
    )
    if (($StatusCode -eq 403) -or ($StatusCode -eq 429) -or ($StatusCode -ge 500)) {
        return $true
    }
    if ($Message -match '(?i)rate.?limit|offline|timed?\s*out|timeout|name resolution|no such host|connection|network|remote name|unable to connect|ssl|tls|proxy|403|429|50[234]') {
        return $true
    }
    return $false
}

function Write-UpdateFallbackNotice {
    param([string]$Reason = "offline/rate limit")
    Write-LiveLog "WARN" ("update lookup/download unavailable (" + $Reason + "); keeping local verified files; retry later or check network/manual update")
    Write-UpdateStatusNotice -Message "Offline/rate limit; local kept - retry or manual" -Outcome "fallback_offline" -Notice ("Update unavailable (" + $Reason + "); local files kept; retry later or check network") -Phase "error"
}

function Get-GitHubRepoSlug {
    param(
        [string]$Repo,
        [string]$RemoteName = "origin"
    )
    if (-not $Repo -or ($null -eq (Get-Command git -ErrorAction SilentlyContinue))) {
        return $null
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $remoteOutput = @(& git -C $Repo remote get-url $RemoteName 2>$null)
        if ($LASTEXITCODE -ne 0 -or $remoteOutput.Count -eq 0) {
            return $null
        }
        $url = (([string]$remoteOutput[0]).Trim())
        if ($url -notmatch 'github\.com[:/]([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$') {
            return $null
        }
        $owner = [string]$Matches[1]
        $repoName = [string]$Matches[2]
        if (($owner -eq ".") -or ($owner -eq "..") -or ($repoName -eq ".") -or ($repoName -eq "..")) {
            return $null
        }
        return ($owner + "/" + $repoName)
    } catch {
        return $null
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Get-GitHubAuthToken {
    $envToken = [Environment]::GetEnvironmentVariable("GH_TOKEN")
    if ($envToken) {
        $trimmed = $envToken.Trim()
        if ($trimmed) { return $trimmed }
    }
    $envToken = [Environment]::GetEnvironmentVariable("GITHUB_TOKEN")
    if ($envToken) {
        $trimmed = $envToken.Trim()
        if ($trimmed) { return $trimmed }
    }
    if ((Test-Path Variable:script:GitHubAuthTokenResolved) -and $script:GitHubAuthTokenResolved) {
        return $script:GitHubAuthToken
    }
    $token = ""
    $proc = $null
    try {
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = "gh"
        $psi.Arguments = "auth token"
        $psi.UseShellExecute = $false
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $psi.CreateNoWindow = $true
        $proc = [System.Diagnostics.Process]::Start($psi)
        if ($null -ne $proc) {
            if ($proc.WaitForExit(3000)) {
                if ($proc.ExitCode -eq 0) {
                    $stdout = $proc.StandardOutput.ReadToEnd()
                    if ($stdout) {
                        $candidate = $stdout.Trim()
                        if ($candidate -and ($candidate -notmatch '[\r\n]')) {
                            $token = $candidate
                        }
                    }
                }
            } else {
                try { $proc.Kill() } catch { }
            }
        }
    } catch {
        $token = ""
    } finally {
        if ($null -ne $proc) {
            try { $proc.Dispose() } catch { }
        }
    }
    $script:GitHubAuthTokenResolved = $true
    $script:GitHubAuthToken = $token
    return $token
}

function Get-GitHubApiHeaders {
    param([string]$Kind = "json")
    $headers = @{
        "User-Agent" = "balatro-fsd-win11-launcher"
        "X-GitHub-Api-Version" = "2022-11-28"
    }
    if ($Kind -eq "binary") {
        $headers["Accept"] = "application/octet-stream"
    } else {
        $headers["Accept"] = "application/vnd.github+json"
    }
    $token = [Environment]::GetEnvironmentVariable("GH_TOKEN")
    if (-not $token) {
        $token = [Environment]::GetEnvironmentVariable("GITHUB_TOKEN")
    }
    if (-not $token) {
        $token = Get-GitHubAuthToken
    }
    if ($token) {
        $headers["Authorization"] = "Bearer " + $token
    }
    return $headers
}

function Test-SafeGitHubApiUrl {
    param(
        [string]$Url,
        [string]$Slug = ""
    )
    if (-not $Url) { return $false }
    try {
        $uri = [System.Uri]$Url
    } catch {
        return $false
    }
    if ($uri.Scheme -ne "https" -or $uri.Host -ne "api.github.com") { return $false }
    if ($uri.Port -ne 443) { return $false }
    if (-not [string]::IsNullOrEmpty($uri.UserInfo)) { return $false }
    if ($uri.Query -or $uri.Fragment) { return $false }
    $path = $uri.AbsolutePath
    if (-not $path.StartsWith("/") -or $path.Contains("..") -or $path.Contains("//") -or ($path -match '[\\\s\x00-\x1F]')) {
        return $false
    }
    if ($Slug) {
        $prefix = "/repos/" + $Slug + "/releases/"
        if (-not $path.StartsWith($prefix, [System.StringComparison]::Ordinal)) { return $false }
        if (($path -notmatch '/releases/latest$') -and ($path -notmatch '/releases/tags/[^/]+$')) { return $false }
    } else {
        if ($path -notmatch '^/repos/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/releases/(latest|tags/[^/]+)$') { return $false }
    }
    return $true
}

function Test-SafeGitHubDownloadUrl {
    param([string]$Url)
    if (-not $Url) { return $false }
    try {
        $uri = [System.Uri]$Url
    } catch {
        return $false
    }
    if ($uri.Scheme -ne "https") { return $false }
    if ($uri.Port -ne 443) { return $false }
    if (-not [string]::IsNullOrEmpty($uri.UserInfo)) { return $false }
    if ($uri.Query -or $uri.Fragment) { return $false }
    $hostName = $uri.Host.ToLowerInvariant()
    $path = $uri.AbsolutePath
    if (-not $path.StartsWith("/") -or $path.Contains("..") -or $path.Contains("//") -or ($path -match '[\\\s\x00-\x1F]')) {
        return $false
    }
    if ($hostName -eq "github.com") {
        return ($path -match '^/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/releases/download/[^/]+/[^/]+$')
    }
    if ($hostName -eq "api.github.com") {
        return ($path -match '^/repos/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/releases/assets/[0-9]+$')
    }
    return $false
}

function Resolve-ReleaseAssetDownloadUrl {
    param(
        [hashtable]$ReleaseInfo,
        [string]$AssetName
    )
    if (($null -eq $ReleaseInfo) -or -not $AssetName) { return $null }
    if ($ReleaseInfo.ContainsKey("AssetUrls") -and ($null -ne $ReleaseInfo.AssetUrls)) {
        $assetUrls = $ReleaseInfo.AssetUrls
        if ($assetUrls.ContainsKey($AssetName)) {
            $entry = $assetUrls[$AssetName]
            $browser = ""
            $api = ""
            if ($entry.ContainsKey("BrowserUrl")) { $browser = [string]$entry.BrowserUrl }
            if ($entry.ContainsKey("ApiUrl")) { $api = [string]$entry.ApiUrl }
            if ($api -and (Get-GitHubAuthToken) -and (Test-SafeGitHubDownloadUrl -Url $api)) {
                return @{ Url = $api; Kind = "api_asset" }
            }
            if ($browser -and (Test-SafeGitHubDownloadUrl -Url $browser)) {
                return @{ Url = $browser; Kind = "download" }
            }
            if ($api -and (Test-SafeGitHubDownloadUrl -Url $api)) {
                return @{ Url = $api; Kind = "api_asset" }
            }
        }
    }
    $slug = ""
    if ($ReleaseInfo.ContainsKey("Slug")) { $slug = [string]$ReleaseInfo.Slug }
    $tag = ""
    if ($ReleaseInfo.ContainsKey("Tag")) { $tag = [string]$ReleaseInfo.Tag }
    if ($slug -and ($slug -match '^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$') -and (Test-SafeReleaseTag -Tag $tag)) {
        $constructed = "https://github.com/" + $slug + "/releases/download/" + $tag + "/" + $AssetName
        if (Test-SafeGitHubDownloadUrl -Url $constructed) {
            return @{ Url = $constructed; Kind = "download" }
        }
    }
    return $null
}

function Invoke-GitHubReleaseAssetDownload {
    param(
        [hashtable]$ReleaseInfo,
        [string]$AssetName,
        [string]$Destination
    )
    if (-not $AssetName -or -not $Destination) { return $false }
    $resolved = Resolve-ReleaseAssetDownloadUrl -ReleaseInfo $ReleaseInfo -AssetName $AssetName
    if ($null -eq $resolved) {
        Write-LiveLog "WARN" ("no validated HTTPS download URL for release asset: " + $AssetName)
        return $false
    }
    $kind = "json"
    if ($resolved.Kind -eq "api_asset") { $kind = "binary" }
    $headers = Get-GitHubApiHeaders -Kind $kind
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Stop"
    try {
        if (Test-Path -LiteralPath $Destination) {
            Remove-Item -LiteralPath $Destination -Force -ErrorAction SilentlyContinue
        }
        Invoke-WebRequest -UseBasicParsing -Uri $resolved.Url -OutFile $Destination -Headers $headers -TimeoutSec 120 -ErrorAction Stop | Out-Null
        if (-not (Test-Path -LiteralPath $Destination) -or ((Get-Item -LiteralPath $Destination).Length -le 0)) {
            Write-LiveLog "WARN" ("HTTPS release download produced no/empty file for " + $AssetName)
            return $false
        }
        return $true
    } catch {
        $detail = $_.Exception.Message
        $status = 0
        try {
            if ($null -ne $_.Exception.Response -and $null -ne $_.Exception.Response.StatusCode) {
                $status = [int]$_.Exception.Response.StatusCode
            }
        } catch {
            $status = 0
        }
        if ($_.ErrorDetails -and $_.ErrorDetails.Message) {
            $detail = $detail + " " + [string]$_.ErrorDetails.Message
        }
        Write-LiveLog "WARN" ("HTTPS release download failed for " + $AssetName + ": " + $detail)
        if (Test-OfflineOrRateLimitError -Message $detail -StatusCode $status) {
            Write-UpdateFallbackNotice -Reason "network/rate limit"
        }
        try {
            if (Test-Path -LiteralPath $Destination) {
                Remove-Item -LiteralPath $Destination -Force -ErrorAction SilentlyContinue
            }
        } catch {
            # Best-effort cleanup only.
        }
        return $false
    } finally {
        $ErrorActionPreference = $prevEap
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

function Get-ProcessIdentity {
    param([int]$ProcessId)
    $result = @{
        Alive = $false
        Name = ""
        CommandLine = ""
        CommandLineKnown = $false
        NameKnown = $false
    }
    if ($ProcessId -le 0) {
        return $result
    }
    if (-not (Test-ProcessAlive -ProcessId $ProcessId)) {
        return $result
    }
    $result.Alive = $true
    try {
        $cim = Get-CimInstance -ClassName Win32_Process -Filter ("ProcessId = " + $ProcessId) -ErrorAction Stop
        if ($null -ne $cim) {
            if ($cim.PSObject.Properties.Name -contains "Name") {
                $result.Name = [string]$cim.Name
                $result.NameKnown = ($result.Name.Length -gt 0)
            }
            if ($cim.PSObject.Properties.Name -contains "CommandLine") {
                $result.CommandLine = [string]$cim.CommandLine
                $result.CommandLineKnown = ($result.CommandLine.Length -gt 0)
            }
        }
    } catch {
        # CIM may be unavailable/denied; fall back to process name only below.
    }
    if ((-not $result.NameKnown) -or (-not $result.CommandLineKnown)) {
        try {
            $proc = Get-Process -Id $ProcessId -ErrorAction Stop
            if ($null -ne $proc) {
                if (-not $result.NameKnown) {
                    $procName = [string]$proc.ProcessName
                    if ($procName.Length -gt 0) {
                        $result.Name = $procName
                        $result.NameKnown = $true
                    }
                }
            }
        } catch {
            # Process exited or inaccessible; identity remains unknown.
        }
    }
    return $result
}

function Test-ProcessIdentityMarker {
    param(
        [int]$ProcessId,
        [string]$Marker,
        [switch]$RequireStrong
    )
    $result = @{
        Alive = $false
        Matches = $false
        Strong = $false
    }
    if (($ProcessId -le 0) -or (-not $Marker)) {
        return $result
    }
    $info = Get-ProcessIdentity -ProcessId $ProcessId
    if (-not $info.Alive) {
        return $result
    }
    $result.Alive = $true
    if ($info.CommandLineKnown -and $info.CommandLine) {
        $result.Strong = $true
        $result.Matches = ($info.CommandLine.IndexOf($Marker, [System.StringComparison]::OrdinalIgnoreCase) -ge 0)
        return $result
    }
    if ($RequireStrong) {
        return $result
    }
    if ($info.NameKnown -and $info.Name) {
        $nameLower = $info.Name.ToLowerInvariant()
        $markerLower = $Marker.ToLowerInvariant()
        if ($markerLower -eq "sync_and_launch_live.ps1") {
            $result.Matches = (($nameLower -eq "powershell") -or ($nameLower -eq "pwsh") -or ($nameLower -eq "powershell.exe") -or ($nameLower -eq "pwsh.exe"))
        } elseif ($markerLower -eq "run_balatrobot_agent.py") {
            $result.Matches = (($nameLower -eq "python") -or ($nameLower -eq "pythonw") -or ($nameLower -like "python*"))
        } else {
            $result.Matches = $true
        }
        return $result
    }
    # Identity cannot be disproved; keep conservative ownership match.
    $result.Matches = $true
    return $result
}

function Get-LockStatus {
    param(
        [string]$Path = "",
        [string]$ExpectedMarker = ""
    )
    if (-not $Path) {
        $Path = $script:LockPath
    }
    if (-not (Test-Path -LiteralPath $Path)) {
        return @{ State = "free"; Pid = 0; Reason = "missing"; OwnerMatches = $false }
    }
    $info = Get-LockInfo -Path $Path
    if ($null -eq $info) {
        return @{ State = "stale"; Pid = 0; Reason = "invalid-lock"; OwnerMatches = $false }
    }
    if (-not (Test-ProcessAlive -ProcessId $info.Pid)) {
        return @{ State = "stale"; Pid = $info.Pid; Reason = "dead-pid"; OwnerMatches = $false }
    }
    if ($ExpectedMarker) {
        $identity = Test-ProcessIdentityMarker -ProcessId $info.Pid -Marker $ExpectedMarker
        if (-not $identity.Alive) {
            return @{ State = "stale"; Pid = $info.Pid; Reason = "dead-pid"; OwnerMatches = $false }
        }
        if (-not $identity.Matches) {
            return @{ State = "stale"; Pid = $info.Pid; Reason = "pid-reused"; OwnerMatches = $false }
        }
    }
    return @{ State = "active"; Pid = $info.Pid; Reason = "active"; OwnerMatches = $true }
}

function Get-AgentLockPath {
    param([string]$HudDirectory = "")
    if ($HudDirectory) {
        return (Join-Path $HudDirectory "fsd_agent.lock")
    }
    return (Join-Path $script:ArtifactsDir "fsd_agent.lock")
}

function Get-AgentLockStatus {
    param([string]$Path)
    $status = Get-LockStatus -Path $Path -ExpectedMarker "run_balatrobot_agent.py"
    if (($status.State -eq "stale") -and ($status.Reason -eq "invalid-lock") -and (Test-Path -LiteralPath $Path)) {
        $ageSeconds = 999
        try {
            $ageSeconds = ((Get-Date) - (Get-Item -LiteralPath $Path).LastWriteTime).TotalSeconds
        } catch {
            $ageSeconds = 999
        }
        if ($ageSeconds -lt 2) {
            Start-Sleep -Milliseconds 250
            $status = Get-LockStatus -Path $Path -ExpectedMarker "run_balatrobot_agent.py"
        }
    }
    return $status
}

function Remove-AgentLockIfOwner {
    param(
        [string]$Path,
        [int]$ExpectedPid
    )
    try {
        if (-not (Test-Path -LiteralPath $Path)) {
            return $true
        }
        $info = Get-LockInfo -Path $Path
        if (($null -ne $info) -and ($ExpectedPid -gt 0) -and ($info.Pid -ne $ExpectedPid)) {
            return $false
        }
        if (($ExpectedPid -gt 0) -and ($null -eq $info)) {
            return $false
        }
        Remove-Item -LiteralPath $Path -Force -ErrorAction Stop
        return $true
    } catch {
        return $false
    }
}

function Stop-AgentLockOwner {
    param(
        [string]$AgentLockPath,
        [int]$ProcessId
    )
    $result = @{
        Stopped = $false
        Message = ""
    }
    if ($ProcessId -le 0) {
        $result.Message = "invalid agent pid"
        return $result
    }
    $current = Get-LockInfo -Path $AgentLockPath
    if (($null -eq $current) -or ($current.Pid -ne $ProcessId)) {
        $result.Message = "agent lock is no longer owned by pid=" + $ProcessId + "; refusing to terminate"
        return $result
    }
    $identity = Test-ProcessIdentityMarker -ProcessId $ProcessId -Marker "run_balatrobot_agent.py" -RequireStrong
    if (-not $identity.Alive) {
        $removed = Remove-AgentLockIfOwner -Path $AgentLockPath -ExpectedPid $ProcessId
        $result.Stopped = $true
        if ($removed) {
            $result.Message = "recorded agent pid=" + $ProcessId + " is already gone; reclaimed stale agent lock"
        } else {
            $result.Message = "recorded agent pid=" + $ProcessId + " is already gone; agent lock changed before reclaim"
        }
        return $result
    }
    if (-not ($identity.Strong -and $identity.Matches)) {
        $result.Message = "refusing to terminate pid=" + $ProcessId + ": process identity is not strongly validated as run_balatrobot_agent.py"
        return $result
    }
    try {
        Stop-Process -Id $ProcessId -Force -ErrorAction Stop
    } catch {
        if (Test-ProcessAlive -ProcessId $ProcessId) {
            $result.Message = "Stop-Process failed for agent pid=" + $ProcessId + ": " + $_.Exception.Message
            return $result
        }
    }
    $deadline = (Get-Date).AddSeconds(5)
    while ((Get-Date) -lt $deadline) {
        if (-not (Test-ProcessAlive -ProcessId $ProcessId)) {
            break
        }
        Start-Sleep -Milliseconds 100
    }
    if (Test-ProcessAlive -ProcessId $ProcessId) {
        $result.Message = "agent pid=" + $ProcessId + " still alive after bounded stop wait"
        return $result
    }
    $removed = Remove-AgentLockIfOwner -Path $AgentLockPath -ExpectedPid $ProcessId
    $result.Stopped = $true
    if ($removed) {
        $result.Message = "terminated unresponsive agent pid=" + $ProcessId + " and reclaimed fsd_agent.lock"
    } else {
        $result.Message = "terminated unresponsive agent pid=" + $ProcessId + "; agent lock was already replaced"
    }
    return $result
}

function Resolve-AgentLaunchPreflight {
    param(
        [string]$AgentLockPath,
        [string]$ServerUrl = "http://127.0.0.1:12346",
        [int]$HealthRetries = 2,
        [int]$HealthRetryDelayMs = 750
    )
    $decision = @{
        Action = "launch"
        Pid = 0
        HealthOk = $false
        Message = ""
    }
    $status = Get-AgentLockStatus -Path $AgentLockPath
    if ($status.State -eq "free") {
        $decision.Action = "launch"
        $decision.Message = "no existing agent lock; launching agent"
        return $decision
    }
    if ($status.State -eq "stale") {
        if ($status.Reason -eq "pid-reused") {
            $removed = Remove-AgentLockIfOwner -Path $AgentLockPath -ExpectedPid $status.Pid
            if ($removed) {
                Write-LiveLog "WARN" ("existing agent lock pid=" + $status.Pid + " is alive but not run_balatrobot_agent.py (PID reuse/stale); reclaimed stale agent lock without terminating unrelated process")
                $decision.Action = "launch"
                $decision.Message = "reclaimed PID-reused stale agent lock without killing unrelated process"
                return $decision
            }
            $status = Get-AgentLockStatus -Path $AgentLockPath
            if ($status.State -ne "active") {
                $decision.Action = "launch"
                $decision.Message = "stale PID-reused agent lock changed during reclaim; letting agent SingleInstanceLock reclaim"
                return $decision
            }
        } else {
            Write-LiveLog "INFO" ("stale agent lock (reason=" + $status.Reason + ", pid=" + $status.Pid + "); new agent will reclaim via single-instance lock")
            $decision.Action = "launch"
            $decision.Message = "stale agent lock; launching agent"
            return $decision
        }
    }
    $decision.Pid = $status.Pid
    $healthy = Test-BalatroBotServerHealth -Url $ServerUrl
    if (-not $healthy) {
        $retries = [Math]::Max(0, $HealthRetries)
        for ($i = 0; $i -lt $retries; $i++) {
            if ($HealthRetryDelayMs -gt 0) {
                Start-Sleep -Milliseconds $HealthRetryDelayMs
            }
            if (Test-BalatroBotServerHealth -Url $ServerUrl) {
                $healthy = $true
                break
            }
        }
    }
    if ($healthy) {
        $decision.Action = "adopt"
        $decision.HealthOk = $true
        $decision.Message = "existing agent pid=" + $status.Pid + " holds fsd_agent.lock and BalatroBot RPC is healthy; adopting running agent without duplicate launch"
        Write-LiveLog "INFO" $decision.Message
        return $decision
    }
    Write-LiveLog "WARN" ("existing agent pid=" + $status.Pid + " holds fsd_agent.lock but BalatroBot RPC health failed at " + $ServerUrl + " after " + (1 + [Math]::Max(0, $HealthRetries)) + " checks; attempting safe recovery")
    $stopResult = Stop-AgentLockOwner -AgentLockPath $AgentLockPath -ProcessId $status.Pid
    if ($stopResult.Stopped) {
        $decision.Action = "launch"
        $decision.Message = $stopResult.Message
        Write-LiveLog "WARN" ("recovered unresponsive existing agent: " + $stopResult.Message)
        return $decision
    }
    $decision.Action = "blocked"
    $decision.Message = "existing agent pid=" + $status.Pid + " holds fsd_agent.lock, RPC unhealthy, and safe recovery failed: " + $stopResult.Message
    Write-LiveLog "WARN" $decision.Message
    return $decision
}

function Wait-ExistingAgentProcess {
    param(
        [int]$ProcessId,
        [string]$AgentLockPath
    )
    if ($ProcessId -le 0) {
        return
    }
    $pollCount = 0
    while ($true) {
        if (-not (Test-ProcessAlive -ProcessId $ProcessId)) {
            Write-LiveLog "INFO" ("existing agent pid=" + $ProcessId + " exited")
            return
        }
        $status = Get-LockStatus -Path $AgentLockPath
        if (($status.State -eq "active") -and ($status.Pid -ne $ProcessId)) {
            Write-LiveLog "INFO" ("agent lock owner changed to pid=" + $status.Pid + "; stopping wait for pid=" + $ProcessId)
            return
        }
        if (($status.State -eq "stale") -and ($status.Pid -eq $ProcessId)) {
            Write-LiveLog "INFO" ("agent lock for pid=" + $ProcessId + " became stale/removed; stopping wait")
            return
        }
        if (($pollCount % 10) -eq 0) {
            $identity = Test-ProcessIdentityMarker -ProcessId $ProcessId -Marker "run_balatrobot_agent.py"
            if (-not $identity.Alive) {
                Write-LiveLog "INFO" ("existing agent pid=" + $ProcessId + " is no longer alive")
                return
            }
            if (-not $identity.Matches) {
                Write-LiveLog "WARN" ("pid=" + $ProcessId + " no longer matches run_balatrobot_agent.py (PID reuse?); stopping wait")
                return
            }
        }
        $pollCount++
        Start-Sleep -Milliseconds 1000
    }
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
            $status = Get-LockStatus -Path $script:LockPath -ExpectedMarker "sync_and_launch_live.ps1"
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
                    $status = Get-LockStatus -Path $script:LockPath -ExpectedMarker "sync_and_launch_live.ps1"
                    if ($status.State -eq "active") {
                        Write-LiveLog "WARN" ("another launcher instance is active (pid=" + $status.Pid + "); skipping duplicate launch")
                        return $false
                    }
                }
                try {
                    $agentStatus = Get-LockStatus -Path (Get-AgentLockPath -HudDirectory $script:HudDir) -ExpectedMarker "run_balatrobot_agent.py"
                    if ($agentStatus.State -eq "active") {
                        Write-LiveLog "WARN" ("stale launcher lock reclaimed while existing agent pid=" + $agentStatus.Pid + " still holds fsd_agent.lock; pre-launch check will adopt or safely recover without duplicate agent")
                    }
                } catch {
                    # Best-effort diagnostic only; pre-launch check remains authoritative.
                }
                Write-LiveLog "WARN" ("reclaiming stale launcher lock (reason=" + $status.Reason + ", pid=" + $status.Pid + ")")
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
        Write-LiveLog "DRYRUN" ("would run only when tracked files are clean (git diff --quiet and git diff --cached --quiet; untracked temp files allowed): git -C " + $script:RepoRoot + " pull --ff-only " + $Remote + " " + $Branch)
        return
    }
    if ($null -eq (Get-Command git -ErrorAction SilentlyContinue)) {
        Write-LiveLog "WARN" "git not found; skipping repository sync"
        return
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $unstagedOutput = @(& git -C $script:RepoRoot diff --quiet 2>$null)
        $unstagedExit = $LASTEXITCODE
        $stagedOutput = @(& git -C $script:RepoRoot diff --cached --quiet 2>$null)
        $stagedExit = $LASTEXITCODE
        if (($unstagedExit -gt 1) -or ($stagedExit -gt 1)) {
            Write-LiveLog "WARN" ("git diff --quiet failed (unstaged=" + $unstagedExit + ", staged=" + $stagedExit + "); skipping pull")
            return
        }
        if (($unstagedExit -eq 1) -or ($stagedExit -eq 1)) {
            Write-LiveLog "INFO" "tracked local changes present; skipping git pull --ff-only"
            return
        }
        $pullOutput = @(& git -C $script:RepoRoot pull --ff-only $Remote $Branch 2>&1)
        $pullExit = $LASTEXITCODE
        if ($pullExit -ne 0) {
            $pullText = (($pullOutput | Out-String).Trim())
            if ($pullText -match '(?i)untracked working tree files? would be (overwritten|removed)') {
                Write-LiveLog "WARN" ("git pull --ff-only refused to overwrite conflicting untracked files; preserving local files and continuing with local checkout: " + $pullText)
            } else {
                Write-LiveLog "WARN" ("git pull --ff-only failed (offline or non-fast-forward); continuing with local checkout: " + $pullText)
                if (Test-OfflineOrRateLimitError -Message $pullText) {
                    Write-UpdateFallbackNotice -Reason "git pull offline"
                }
            }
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
    if ($Tag -match '[\\/\*\?\[\]\s#%\x00-\x1F]') { return $false }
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

function Write-CheckpointSha256Sidecar {
    param(
        [string]$CheckpointPath,
        [string]$AssetName,
        [string]$Digest,
        [string]$Root = ""
    )
    if (-not $CheckpointPath -or -not $AssetName -or -not $Digest) { return $false }
    if (-not (Test-SafeAssetName -Name $AssetName)) { return $false }
    $digestLower = ([string]$Digest).Trim().ToLowerInvariant()
    if ($digestLower -notmatch '^[0-9a-f]{64}$') { return $false }
    try {
        $sidecarPath = [System.IO.Path]::GetFullPath($CheckpointPath + ".sha256")
        if ($Root) {
            $rootFull = [System.IO.Path]::GetFullPath($Root)
            if (-not (Test-PathUnderRoot -Candidate $sidecarPath -Root $rootFull)) { return $false }
        }
        $sidecarDir = Split-Path -Parent $sidecarPath
        if ($sidecarDir -and -not (Test-Path -LiteralPath $sidecarDir)) {
            New-Item -ItemType Directory -Path $sidecarDir -Force | Out-Null
        }
        $payload = ($digestLower + "  " + $AssetName + "`n")
        $tmpPath = $sidecarPath + ".tmp." + $PID
        [System.IO.File]::WriteAllText($tmpPath, $payload, [System.Text.Encoding]::ASCII)
        if (Test-Path -LiteralPath $sidecarPath) {
            $backupPath = $sidecarPath + ".bak." + $PID
            if (Test-Path -LiteralPath $backupPath) {
                Remove-Item -LiteralPath $backupPath -Force -ErrorAction SilentlyContinue
            }
            Move-Item -LiteralPath $sidecarPath -Destination $backupPath -Force
            try {
                [System.IO.File]::Move($tmpPath, $sidecarPath)
            } catch {
                if (Test-Path -LiteralPath $backupPath) {
                    Move-Item -LiteralPath $backupPath -Destination $sidecarPath -Force -ErrorAction SilentlyContinue
                }
                throw
            }
            Remove-Item -LiteralPath $backupPath -Force -ErrorAction SilentlyContinue
        } else {
            [System.IO.File]::Move($tmpPath, $sidecarPath)
        }
        return $true
    } catch {
        try {
            $tmpCleanup = [System.IO.Path]::GetFullPath($CheckpointPath + ".sha256") + ".tmp." + $PID
            if (Test-Path -LiteralPath $tmpCleanup) {
                Remove-Item -LiteralPath $tmpCleanup -Force -ErrorAction SilentlyContinue
            }
        } catch {
            # Best-effort cleanup only.
        }
        return $false
    }
}

function Install-VerifiedCheckpointAtomic {
    param(
        [string]$StagedPath,
        [string]$FinalPath,
        [string]$AssetName,
        [string]$Digest,
        [string]$Root
    )
    if (-not $StagedPath -or -not $FinalPath -or -not $AssetName -or -not $Digest -or -not $Root) {
        return $false
    }
    $rootFull = [System.IO.Path]::GetFullPath($Root)
    if (-not (Test-PathUnderRoot -Candidate $FinalPath -Root $rootFull)) { return $false }
    $sidecarPath = $FinalPath + ".sha256"
    if (-not (Test-PathUnderRoot -Candidate $sidecarPath -Root $rootFull)) { return $false }
    if (-not (Test-Path -LiteralPath $StagedPath)) { return $false }
    $backupPath = $FinalPath + ".bak." + $PID
    $sidecarBackup = $sidecarPath + ".bak." + $PID
    $hadFinal = $false
    $hadSidecar = $false
    $newFinalInstalled = $false
    $sidecarPrepared = $false
    try {
        if (Test-Path -LiteralPath $backupPath) {
            Remove-Item -LiteralPath $backupPath -Force -ErrorAction SilentlyContinue
        }
        if (Test-Path -LiteralPath $sidecarBackup) {
            Remove-Item -LiteralPath $sidecarBackup -Force -ErrorAction SilentlyContinue
        }
        if (Test-Path -LiteralPath $FinalPath) {
            Move-Item -LiteralPath $FinalPath -Destination $backupPath -Force
            $hadFinal = $true
        }
        if (Test-Path -LiteralPath $sidecarPath) {
            Move-Item -LiteralPath $sidecarPath -Destination $sidecarBackup -Force
            $hadSidecar = $true
        }
        $sidecarPrepared = $true
        [System.IO.File]::Move($StagedPath, $FinalPath)
        $newFinalInstalled = $true
        if (-not (Write-CheckpointSha256Sidecar -CheckpointPath $FinalPath -AssetName $AssetName -Digest $Digest -Root $rootFull)) {
            throw "failed to persist verified checkpoint SHA-256 sidecar"
        }
        if (Test-Path -LiteralPath $backupPath) {
            Remove-Item -LiteralPath $backupPath -Force -ErrorAction SilentlyContinue
        }
        if (Test-Path -LiteralPath $sidecarBackup) {
            Remove-Item -LiteralPath $sidecarBackup -Force -ErrorAction SilentlyContinue
        }
        return $true
    } catch {
        try {
            if ($newFinalInstalled -and (Test-Path -LiteralPath $FinalPath)) {
                Remove-Item -LiteralPath $FinalPath -Force -ErrorAction SilentlyContinue
            }
            if (Test-Path -LiteralPath $backupPath) {
                if ($hadFinal -or (Test-Path -LiteralPath $FinalPath)) {
                    Move-Item -LiteralPath $backupPath -Destination $FinalPath -Force
                } else {
                    Remove-Item -LiteralPath $backupPath -Force -ErrorAction SilentlyContinue
                }
            }
            if ($sidecarPrepared) {
                if (Test-Path -LiteralPath $sidecarPath) {
                    Remove-Item -LiteralPath $sidecarPath -Force -ErrorAction SilentlyContinue
                }
                if (Test-Path -LiteralPath $sidecarBackup) {
                    if ($hadSidecar) {
                        Move-Item -LiteralPath $sidecarBackup -Destination $sidecarPath -Force
                    } else {
                        Remove-Item -LiteralPath $sidecarBackup -Force -ErrorAction SilentlyContinue
                    }
                }
            }
        } catch {
            # Best-effort rollback only.
        }
        return $false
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
        $digestText = ([string]$ReleaseInfo.Digest).Trim().ToLowerInvariant()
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
            Write-LiveLog "DRYRUN" ("would verify local " + $asset + " or download release checkpoint " + $tag + "/" + $asset + " via HTTPS REST asset URL into artifacts\.tmp, require SHA-256 " + $expectedDigest + ", then atomic backup-swap to artifacts\" + $asset + " and persist verified " + $asset + ".sha256 sidecar")
        } elseif ($shaAsset) {
            Write-LiveLog "DRYRUN" ("would download checkpoint SHA-256 asset " + $shaAsset + " via HTTPS REST and require a verified digest before installing " + $asset + "; missing/invalid digest fails this checkpoint path")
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
                if (-not (Invoke-GitHubReleaseAssetDownload -ReleaseInfo $ReleaseInfo -AssetName $shaAsset -Destination $stagedSha)) {
                    Write-LiveLog "ERROR" ("release HTTPS download failed for checksum asset " + $shaAsset)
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
        if (-not $expectedDigest) {
            Write-LiveLog "ERROR" ("refusing unverified checkpoint " + $asset + ": no valid release digest metadata or .sha256 asset; not downloading, installing, or accepting unverified file")
            return (Resolve-NewestLocalCheckpoint)
        }
        if (Test-Path -LiteralPath $final) {
            if (Test-CheckpointFile -Path $final -ExpectedSize $expectedSize -ExpectedDigest $expectedDigest) {
                Write-LiveLog "INFO" ("checkpoint already present locally and SHA-256 verified: " + $asset)
                if (-not (Write-CheckpointSha256Sidecar -CheckpointPath $final -AssetName $asset -Digest $expectedDigest -Root $artifactsRoot)) {
                    Write-LiveLog "WARN" ("verified local checkpoint installed but SHA-256 sidecar persistence failed: " + $asset + ".sha256")
                }
                return $final
            }
            Write-LiveLog "WARN" ("existing local checkpoint failed verified size/SHA-256 validation; refusing unverified file and attempting release download: " + $asset)
        }
        if (Test-Path -LiteralPath $stagedPath) {
            Remove-Item -LiteralPath $stagedPath -Force -ErrorAction SilentlyContinue
        }
        $downloaded = Invoke-GitHubReleaseAssetDownload -ReleaseInfo $ReleaseInfo -AssetName $asset -Destination $stagedPath
        if (-not $downloaded -or -not (Test-Path -LiteralPath $stagedPath)) {
            Write-LiveLog "WARN" ("release HTTPS download failed for " + $tag + "/" + $asset + "; falling back to verified local .pt under artifacts")
            return (Resolve-NewestLocalCheckpoint)
        }
        if (-not (Test-CheckpointFile -Path $stagedPath -ExpectedSize $expectedSize -ExpectedDigest $expectedDigest)) {
            Write-LiveLog "WARN" ("downloaded checkpoint failed verified size/SHA-256 validation for " + $asset + "; discarding and falling back to verified local .pt under artifacts")
            Remove-Item -LiteralPath $stagedPath -Force -ErrorAction SilentlyContinue
            return (Resolve-NewestLocalCheckpoint)
        }
        # Backup/swap install within artifacts\ (same volume), preserving the old
        # checkpoint until the new file and its verified SHA-256 sidecar are in place.
        if (-not (Install-VerifiedCheckpointAtomic -StagedPath $stagedPath -FinalPath $final -AssetName $asset -Digest $expectedDigest -Root $artifactsRoot)) {
            Write-LiveLog "WARN" ("atomic checkpoint install failed for " + $asset + "; previous local checkpoint preserved, falling back to verified local .pt under artifacts")
            return (Resolve-NewestLocalCheckpoint)
        }
        Write-LiveLog "INFO" ("downloaded verified checkpoint " + $asset + " from release " + $tag + " (SHA-256 " + $expectedDigest + "; atomic backup swap .tmp -> artifacts + verified .sha256 sidecar)")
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
        Write-LiveLog "DRYRUN" "would resolve owner/repo from git remote origin and query GitHub Release REST API over HTTPS: https://api.github.com/repos/iamos/balatro-fsd/releases/latest (or /releases/tags/<tag> when -ReleaseTag is set); optional GH_TOKEN/GITHUB_TOKEN/gh auth token Authorization header"
        Write-LiveLog "DRYRUN" "would select .pt model asset (size/digest/.sha256 companion) plus _native.pyd + SHA256SUMS.txt and download assets via HTTPS into artifacts\.tmp then atomic rename; gh CLI not required"
        return $null
    }
    $slug = Get-GitHubRepoSlug -Repo $script:RepoRoot -RemoteName $Remote
    if (-not $slug) {
        Write-LiveLog "WARN" ("could not resolve GitHub owner/repo from git remote " + $Remote + "; falling back to newest local .pt search (verified companion .sha256 required) under artifacts")
        return $null
    }
    $tag = [string]$script:ReleaseTag
    if ($tag -and (-not (Test-SafeReleaseTag -Tag $tag))) {
        Write-LiveLog "WARN" ("rejected unsafe/option-like release tag: " + $tag + "; falling back to newest local .pt search (verified companion .sha256 required) under artifacts")
        return $null
    }
    if ($tag) {
        $apiUrl = "https://api.github.com/repos/" + $slug + "/releases/tags/" + $tag
    } else {
        $apiUrl = "https://api.github.com/repos/" + $slug + "/releases/latest"
    }
    if (-not (Test-SafeGitHubApiUrl -Url $apiUrl -Slug $slug)) {
        Write-LiveLog "WARN" ("rejected unsafe GitHub REST API URL: " + $apiUrl)
        return $null
    }
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $headers = Get-GitHubApiHeaders -Kind "json"
        $response = Invoke-RestMethod -Method Get -Uri $apiUrl -Headers $headers -TimeoutSec 30 -ErrorAction Stop
        if ($null -eq $response) {
            Write-LiveLog "WARN" ("GitHub Release REST lookup returned empty response for " + $apiUrl + "; falling back to newest local .pt search")
            return $null
        }
        $parsedTag = ""
        if ($response.PSObject.Properties.Name -contains "tag_name") { $parsedTag = [string]$response.tag_name }
        if (-not $parsedTag -and ($response.PSObject.Properties.Name -contains "tagName")) { $parsedTag = [string]$response.tagName }
        if (-not $parsedTag -or (-not (Test-SafeReleaseTag -Tag $parsedTag))) {
            Write-LiveLog "WARN" ("could not parse safe release tag from GitHub REST response; falling back to newest local .pt search")
            return $null
        }
        $tag = $parsedTag
        Write-LiveLog "INFO" ("latest GitHub Release tag: " + $tag)

        $candidates = @()
        $assetUrls = @{}
        $nativeAssetFound = $false
        $nativeSumsFound = $false
        $shaAssets = @()
        $assetsProperty = $response.PSObject.Properties["assets"]
        if ($null -ne $assetsProperty) {
            foreach ($asset in @($assetsProperty.Value)) {
                if ($null -eq $asset) { continue }
                $name = ""
                if ($asset.PSObject.Properties.Name -contains "name") { $name = [string]$asset.name }
                if (-not $name) { continue }
                $browserUrl = ""
                if ($asset.PSObject.Properties.Name -contains "browser_download_url") { $browserUrl = [string]$asset.browser_download_url }
                $apiAssetUrl = ""
                if ($asset.PSObject.Properties.Name -contains "url") { $apiAssetUrl = [string]$asset.url }
                $size = [long]0
                if ($asset.PSObject.Properties.Name -contains "size") {
                    try {
                        $size = [long]$asset.size
                        if ($size -lt 0) { $size = [long]0 }
                    } catch {
                        $size = [long]0
                    }
                }
                $digest = ""
                if ($asset.PSObject.Properties.Name -contains "digest" -and $asset.digest) {
                    $digestText = ([string]$asset.digest).Trim().ToLowerInvariant()
                    if ($digestText.StartsWith("sha256:")) { $digestText = $digestText.Substring(7) }
                    if ($digestText -match '^[0-9a-f]{64}$') {
                        $digest = $digestText
                    } else {
                        Write-LiveLog "WARN" ("ignoring invalid SHA-256 digest metadata for asset: " + $name)
                    }
                }
                $uploaded = ""
                foreach ($uploadedProp in @("uploaded_at", "uploadedAt", "updated_at", "updatedAt")) {
                    if ($uploaded -eq "" -and ($asset.PSObject.Properties.Name -contains $uploadedProp)) {
                        if ($asset.$uploadedProp) { $uploaded = [string]$asset.$uploadedProp }
                    }
                }
                if ($name -eq "_native.pyd") {
                    $nativeAssetFound = $true
                    if (Test-SafeReleaseFileName -Name $name -AllowedNames @("_native.pyd")) {
                        $assetUrls[$name] = @{ BrowserUrl = $browserUrl; ApiUrl = $apiAssetUrl }
                    }
                } elseif ($name -eq "SHA256SUMS.txt") {
                    $nativeSumsFound = $true
                    if (Test-SafeReleaseFileName -Name $name -AllowedNames @("SHA256SUMS.txt")) {
                        $assetUrls[$name] = @{ BrowserUrl = $browserUrl; ApiUrl = $apiAssetUrl }
                    }
                } elseif ($name.ToLowerInvariant().EndsWith(".sha256")) {
                    if (Test-SafeShaAssetName -Name $name) {
                        $shaAssets += $name
                        $assetUrls[$name] = @{ BrowserUrl = $browserUrl; ApiUrl = $apiAssetUrl }
                    } else {
                        Write-LiveLog "WARN" ("rejected unsafe release checksum asset name: " + $name)
                    }
                } elseif ($name.ToLowerInvariant().EndsWith(".pt")) {
                    if (-not (Test-SafeAssetName -Name $name)) {
                        Write-LiveLog "WARN" ("rejected unsafe release asset name: " + $name)
                        continue
                    }
                    $assetUrls[$name] = @{ BrowserUrl = $browserUrl; ApiUrl = $apiAssetUrl }
                    $candidates += [pscustomobject]@{
                        Name = $name
                        Uploaded = $uploaded
                        Size = $size
                        Digest = $digest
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
            Slug = $slug
            Asset = [string]$selected.Name
            Size = [long]$selected.Size
            Digest = [string]$selected.Digest
            ShaAsset = $selectedShaAsset
            AssetUrls = $assetUrls
            NativeAvailable = ($nativeAssetFound -and $nativeSumsFound)
            NativeAsset = "_native.pyd"
            NativeSumsAsset = "SHA256SUMS.txt"
        }
    } catch {
        $detail = $_.Exception.Message
        $status = 0
        try {
            if ($null -ne $_.Exception.Response -and $null -ne $_.Exception.Response.StatusCode) {
                $status = [int]$_.Exception.Response.StatusCode
            }
        } catch {
            $status = 0
        }
        if ($_.ErrorDetails -and $_.ErrorDetails.Message) {
            $detail = $detail + " " + [string]$_.ErrorDetails.Message
        }
        if (Test-OfflineOrRateLimitError -Message $detail -StatusCode $status) {
            Write-UpdateFallbackNotice -Reason "offline/rate limit"
        }
        Write-LiveLog "WARN" ("GitHub Release REST lookup failed safely; keeping local verified model/binary and falling back to newest local .pt search (verified companion .sha256 required) under artifacts: " + $detail)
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
        Write-LiveLog "DRYRUN" ("would download release prebuilt " + $tag + "/_native.pyd + SHA256SUMS.txt via HTTPS REST asset URLs, verify SHA-256 + PE x86_64/PyInit__native markers, then atomically install to src\balatro_fsd\_native.pyd")
        return @{ Installed = $false; Verified = $false; DryRun = $true; Reason = "dry-run" }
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
        $pydDownloaded = Invoke-GitHubReleaseAssetDownload -ReleaseInfo $ReleaseInfo -AssetName $nativeAsset -Destination $stagedPyd
        if (-not $pydDownloaded -or -not (Test-Path -LiteralPath $stagedPyd)) {
            Write-LiveLog "WARN" ("release HTTPS download failed for prebuilt native " + $tag + "/_native.pyd; falling back to local rebuild gate")
            return @{ Installed = $false; Verified = $false; Reason = "download-failed" }
        }
        $sumsDownloaded = Invoke-GitHubReleaseAssetDownload -ReleaseInfo $ReleaseInfo -AssetName $sumsAsset -Destination $stagedSums
        if (-not $sumsDownloaded -or -not (Test-Path -LiteralPath $stagedSums)) {
            Write-LiveLog "WARN" ("release HTTPS download failed for " + $tag + "/SHA256SUMS.txt; falling back to local rebuild gate")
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
    if ($script:SkipServerStart) {
        Write-LiveLog "INFO" "skipping balatrobot serve spawn (-SkipServerStart): in-game HUD launch relies on the running Steam Balatro mod + agent --wait-for-server"
        return $false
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
        $versionOutput = @(& uv run --quiet --no-project --with $script:PinnedBalatroBotPackage python -c "import importlib.metadata as m; print(m.version('balatrobot'))" 2>$null)
        $versionExit = $LASTEXITCODE
        $versionLine = ""
        foreach ($versionRawLine in @($versionOutput)) {
            if ($null -eq $versionRawLine) { continue }
            $versionTrimmed = ([string]$versionRawLine).Trim()
            if ($versionTrimmed.Length -gt 0) {
                $versionLine = $versionTrimmed
            }
        }
        if ($versionExit -ne 0 -or ($versionLine -ne "1.5.2")) {
            Write-LiveLog "WARN" ("pinned BalatroBot package version check failed (expected 1.5.2, got " + $versionLine + "); falling back to agent --wait-for-server")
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

function Wait-BalatroBotServerHealthAfterRestart {
    param(
        [string]$Url = "http://127.0.0.1:12346",
        [int]$TimeoutSeconds = 30
    )
    if ($script:DryRun) {
        Write-LiveLog "DRYRUN" ("would wait up to " + $TimeoutSeconds + "s for BalatroBot server health after Balatro relaunch at " + $Url + " before agent launch")
        return $false
    }
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (Test-BalatroBotServerHealth -Url $Url) {
            Write-LiveLog "INFO" ("BalatroBot server healthy after Balatro relaunch: " + $Url)
            return $true
        }
        Start-Sleep -Milliseconds 500
    }
    Write-LiveLog "WARN" ("BalatroBot server not healthy within " + $TimeoutSeconds + "s after Balatro relaunch; continuing with agent --wait-for-server")
    return $false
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
        ModsChangedFiles = @()
        BalatroRestarted = $false
        RestartAction = ""
        Message = ""
        ExitCode = -1
    }
    if ($script:DryRun) {
        Write-LiveLog "DRYRUN" "would run src\balatro_fsd\live\native_updater.py (release _native.pyd preferred; dev cargo fallback only when local source newer + cargo; unconditional SHA-256 mod Lua sync + auto Balatro restart/cooldown + atomic status JSON for HUD)"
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
        $modsRoot = Split-Path -Parent $HudDirectory
        if ($modsRoot) {
            $updaterArgs += @("--mods-root", $modsRoot)
        }
    }
    if ((-not $script:NoBalatroAutoRestart) -and (-not $script:NoAutoRestart)) {
        $updaterArgs += "--auto-restart-balatro"
    } else {
        $updaterArgs += "--no-auto-restart-balatro"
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
                        if ($status.PSObject.Properties.Name -contains "mods_changed_files") {
                            try {
                                $result.ModsChangedFiles = @($status.mods_changed_files | Where-Object { $null -ne $_ } | ForEach-Object { [string]$_ })
                            } catch {
                                $result.ModsChangedFiles = @()
                            }
                        }
                        if ($status.PSObject.Properties.Name -contains "balatro_restarted") {
                            try { $result.BalatroRestarted = [bool]$status.balatro_restarted } catch { $result.BalatroRestarted = $false }
                        }
                        if ($status.PSObject.Properties.Name -contains "balatro_restart_action") {
                            $result.RestartAction = [string]$status.balatro_restart_action
                        }
                        if (@($result.ModsChangedFiles).Count -gt 0) {
                            Write-LiveLog "INFO" ("mod files updated (" + @($result.ModsChangedFiles).Count + "): " + (@($result.ModsChangedFiles) -join ", "))
                        }
                        if ($result.BalatroRestarted) {
                            Write-LiveLog "INFO" "HUD mod files changed while Balatro running; Balatro terminated and relaunched via Steam"
                        } elseif ($result.RestartRequired) {
                            Write-LiveLog "INFO" ("HUD mod files changed (" + $result.RestartAction + "); update applies on next Balatro restart")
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
        Process = $null
        StatusFile = ""
        PreviousSeq = [long]-1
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
        $modsRoot = Split-Path -Parent $HudDirectory
        if ($modsRoot) {
            $updaterArgs += @("--mods-root", $modsRoot)
        }
    }
    if ((-not $script:NoBalatroAutoRestart) -and (-not $script:NoAutoRestart)) {
        $updaterArgs += "--auto-restart-balatro"
    } else {
        $updaterArgs += "--no-auto-restart-balatro"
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
        $result.PreviousSeq = $previousSeq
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
        $result.Process = $updaterProcess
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

function Wait-NativeModUpdaterBackground {
    param(
        $Process = $null,
        [int]$ProcessId = 0,
        [string]$StatusFile = "",
        [long]$PreviousSeq = -1,
        [int]$TimeoutMs = 30000
    )
    $result = @{
        Completed = $false
        TimedOut = $false
        Stopped = $false
        StatusRefreshed = $false
        Phase = ""
        TerminalStatus = $false
        Handled = $false
        NativeReady = $false
        RestartRequired = $false
        ModsChangedFiles = @()
        BalatroRestarted = $false
        RestartAction = ""
        Message = ""
    }
    if ($TimeoutMs -lt 1) {
        $TimeoutMs = 30000
    }
    if ($script:DryRun) {
        return $result
    }
    $proc = $Process
    if ($null -eq $proc -and $ProcessId -gt 0) {
        $proc = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    }
    if ($null -ne $proc) {
        $exited = $false
        try {
            $exited = [bool]$proc.WaitForExit($TimeoutMs)
        } catch {
            $exited = ($null -eq (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue))
        }
        if (-not $exited) {
            if ($proc.HasExited) {
                $result.Completed = $true
            } else {
                $result.TimedOut = $true
                Write-LiveLog "WARN" ("background native/mod updater pid=" + $ProcessId + " exceeded " + $TimeoutMs + "ms; stopping it before agent launch to avoid a native binary replacement race")
                try {
                    # Stop the updater parent; an orphaned cargo child cannot install
                    # _native.pyd without this parent, and the existing native binary
                    # is revalidated/restored from .bak below before launch.
                    Stop-Process -Id $ProcessId -Force -ErrorAction SilentlyContinue
                    [void]$proc.WaitForExit(3000)
                    if (-not $proc.HasExited) {
                        try { $proc.Kill() } catch { }
                        [void]$proc.WaitForExit(2000)
                    }
                } catch {
                    Write-LiveLog "WARN" ("could not stop timed-out background updater safely: " + $_.Exception.Message)
                }
                $result.Stopped = $true
            }
        } else {
            $result.Completed = $true
        }
    } else {
        $result.Completed = $true
    }
    if ($StatusFile -and (Test-Path -LiteralPath $StatusFile)) {
        try {
            $raw = [System.IO.File]::ReadAllText($StatusFile)
            if ($raw -and $raw.Trim().Length -gt 0) {
                $status = $raw | ConvertFrom-Json
                if ($null -ne $status) {
                    $statusSeq = [long]-1
                    if ($status.PSObject.Properties.Name -contains "seq") {
                        try { $statusSeq = [long]$status.seq } catch { $statusSeq = [long]-1 }
                    }
                    if ($statusSeq -gt $PreviousSeq) {
                        $result.StatusRefreshed = $true
                        $result.Handled = $true
                        if ($status.PSObject.Properties.Name -contains "phase") {
                            try { $result.Phase = ([string]$status.phase).ToLowerInvariant() } catch { $result.Phase = "" }
                        }
                        if (($result.Phase -eq "updated") -or ($result.Phase -eq "error") -or ($result.Phase -eq "idle")) {
                            $result.TerminalStatus = $true
                        }
                        if ($status.PSObject.Properties.Name -contains "message") {
                            $result.Message = [string]$status.message
                        }
                        if ($status.PSObject.Properties.Name -contains "native_ready") {
                            $result.NativeReady = [bool]$status.native_ready
                        }
                        if ($status.PSObject.Properties.Name -contains "restart_required") {
                            $result.RestartRequired = [bool]$status.restart_required
                        }
                        if ($status.PSObject.Properties.Name -contains "mods_changed_files") {
                            try {
                                $result.ModsChangedFiles = @($status.mods_changed_files | Where-Object { $null -ne $_ } | ForEach-Object { [string]$_ })
                            } catch {
                                $result.ModsChangedFiles = @()
                            }
                        }
                        if ($status.PSObject.Properties.Name -contains "balatro_restarted") {
                            try { $result.BalatroRestarted = [bool]$status.balatro_restarted } catch { $result.BalatroRestarted = $false }
                        }
                        if ($status.PSObject.Properties.Name -contains "balatro_restart_action") {
                            $result.RestartAction = [string]$status.balatro_restart_action
                        }
                        if (@($result.ModsChangedFiles).Count -gt 0) {
                            Write-LiveLog "INFO" ("mod files updated (" + @($result.ModsChangedFiles).Count + "): " + (@($result.ModsChangedFiles) -join ", "))
                        }
                        if ($result.BalatroRestarted) {
                            Write-LiveLog "INFO" "HUD mod files changed while Balatro running; Balatro terminated and relaunched via Steam"
                        } elseif ($result.RestartRequired) {
                            Write-LiveLog "INFO" ("HUD mod files changed (" + $result.RestartAction + "); update applies on next Balatro restart")
                        }
                    } else {
                        Write-LiveLog "WARN" "background updater status JSON was not refreshed by this run; not trusting it"
                    }
                }
            }
        } catch {
            Write-LiveLog "WARN" ("could not parse background updater status JSON: " + $_.Exception.Message)
        }
    }
    return $result
}

function Get-ValidatedExistingNativeFallback {
    param(
        [string]$Repo,
        [string]$PythonExe
    )
    $nativePath = Join-Path (Join-Path (Join-Path $Repo "src") "balatro_fsd") "_native.pyd"
    $check = Get-NativeLocalCheck -Repo $Repo -PythonExe $PythonExe
    if ($check.Valid) {
        return $check
    }
    $backupPath = $nativePath + ".bak"
    if (Test-Path -LiteralPath $backupPath) {
        try {
            Write-LiveLog "WARN" "validated existing native was unavailable after updater stop; restoring .bak fallback"
            Copy-Item -LiteralPath $backupPath -Destination $nativePath -Force
            $restoredCheck = Get-NativeLocalCheck -Repo $Repo -PythonExe $PythonExe
            if ($restoredCheck.Valid) {
                Remove-Item -LiteralPath $backupPath -Force -ErrorAction SilentlyContinue
                return $restoredCheck
            }
            return $restoredCheck
        } catch {
            Write-LiveLog "WARN" ("could not restore existing native .bak fallback safely: " + $_.Exception.Message)
        }
    }
    return $check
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
        "--url", $script:Url,
        "--device", $DeviceName,
        "--auto-joker-reorder",
        "--use-ema",
        "--mode", "auto",
        "--delay-ms", "$script:DelayMs",
        "--deck", $script:Deck,
        "--stake", $script:Stake,
        "--wait-for-server",
        "--exit-on-disconnect",
        "--state-source", $script:StateSource,
        "--exporter-port", "$script:ExporterPort"
    )
    if (($script:StateSource -eq "exporter") -and $script:EnableLiveOverlapPimc -and (-not $script:NoLiveOverlapPimc)) {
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
    if ($script:StartPaused) {
        $agentArgs += "--start-paused"
    }
    if ($script:NoAutoLogRotate) {
        $agentArgs += "--no-auto-log-rotate"
    } elseif ($script:AutoLogRotate) {
        $agentArgs += "--auto-log-rotate"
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
                ModsChangedFiles = @()
                BalatroRestarted = $false
                RestartAction = ""
                Message = ""
                ExitCode = 0
            }
            $backgroundUpdaterStarted = $false
            if ($existingNativeUsable) {
                $backgroundUpdater = Start-NativeModUpdaterBackground -Repo $script:RepoRoot -HudDirectory $script:HudDir -PythonExe $Python -ReleaseInfo $releaseInfo
                if ($backgroundUpdater.Started) {
                    $backgroundUpdaterStarted = $true
                    Write-LiveLog "INFO" ("native/mod updater running in background pid=" + $backgroundUpdater.Pid + "; waiting up to " + $script:NativeUpdaterWaitTimeoutMs + "ms before agent launch to avoid native binary replacement race")
                    $backgroundWait = Wait-NativeModUpdaterBackground -Process $backgroundUpdater.Process -ProcessId $backgroundUpdater.Pid -StatusFile $backgroundUpdater.StatusFile -PreviousSeq $backgroundUpdater.PreviousSeq -TimeoutMs $script:NativeUpdaterWaitTimeoutMs
                    $updaterInfo.Handled = $true
                    if ($backgroundWait.StatusRefreshed -and $backgroundWait.TerminalStatus -and (-not $backgroundWait.TimedOut)) {
                        $updaterInfo.NativeReady = $backgroundWait.NativeReady
                        $updaterInfo.RestartRequired = $backgroundWait.RestartRequired
                        $updaterInfo.ModsChangedFiles = @($backgroundWait.ModsChangedFiles)
                        $updaterInfo.BalatroRestarted = [bool]$backgroundWait.BalatroRestarted
                        $updaterInfo.RestartAction = [string]$backgroundWait.RestartAction
                        $updaterInfo.Message = $backgroundWait.Message
                        if (@($updaterInfo.ModsChangedFiles).Count -gt 0) {
                            Write-LiveLog "INFO" ("background updater synced mod files (" + @($updaterInfo.ModsChangedFiles).Count + "): " + (@($updaterInfo.ModsChangedFiles) -join ", "))
                        }
                        if ($updaterInfo.BalatroRestarted) {
                            Write-LiveLog "INFO" "native/mod update applied; Balatro was terminated and relaunched via Steam to load updated Lua"
                        } elseif ($updaterInfo.RestartRequired) {
                            Write-LiveLog "INFO" ("native/mod update applied (" + $updaterInfo.RestartAction + "); restart Balatro to load changes")
                        }
                        Write-LiveLog "INFO" ("background native/mod updater completed: " + $updaterInfo.Message + "; proceeding before agent launch")
                    } else {
                        $fallbackNativeCheck = Get-ValidatedExistingNativeFallback -Repo $script:RepoRoot -PythonExe $Python
                        if ($fallbackNativeCheck.Valid) {
                            $updaterInfo.NativeReady = $true
                            if ($backgroundWait.TimedOut) {
                                $updaterInfo.Message = "background updater timed out; using validated existing native binary"
                                Write-LiveLog "WARN" ("background native/mod updater timed out after " + $script:NativeUpdaterWaitTimeoutMs + "ms and was stopped; continuing with validated existing native binary")
                            } elseif ($backgroundWait.StatusRefreshed) {
                                $updaterInfo.Message = "background updater ended without terminal status; using validated existing native binary"
                                Write-LiveLog "WARN" ("background native/mod updater ended in non-terminal phase '" + $backgroundWait.Phase + "'; continuing with validated existing native binary")
                            } else {
                                $updaterInfo.Message = "background updater did not report status; using validated existing native binary"
                                Write-LiveLog "WARN" "background native/mod updater exited without refreshed status; continuing with validated existing native binary"
                            }
                        } else {
                            $updaterInfo.NativeReady = $false
                            $updaterInfo.Message = "background updater fallback native validation failed"
                            Write-LiveLog "WARN" "background updater timeout/failure left no validated existing native; falling back to legacy native gate"
                        }
                    }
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
                if ($nativeReady -and $updaterInfo.BalatroRestarted) {
                    [void](Wait-BalatroBotServerHealthAfterRestart -Url $script:BalatroBotUrl -TimeoutSeconds 30)
                }
                if ($nativeReady) {
                    if (-not (Ensure-BalatroBotServer -Url $script:BalatroBotUrl)) {
                        Write-LiveLog "WARN" "BalatroBot server not healthy after start/healthcheck; continuing with agent --wait-for-server"
                    }
                }
                if ($nativeReady) {
                    $agentLockPath = Get-AgentLockPath -HudDirectory $script:HudDir
                    $preflight = Resolve-AgentLaunchPreflight -AgentLockPath $agentLockPath -ServerUrl $script:BalatroBotUrl
                    if ($preflight.Action -eq "adopt") {
                        Write-LiveLog "INFO" ("holding launcher lock while adopting existing agent pid=" + $preflight.Pid)
                        Wait-ExistingAgentProcess -ProcessId $preflight.Pid -AgentLockPath $agentLockPath
                        Write-LiveLog "INFO" ("existing agent pid=" + $preflight.Pid + " finished; no duplicate agent launched")
                    } elseif ($preflight.Action -eq "blocked") {
                        Write-LiveLog "WARN" ("skipping agent launch: " + $preflight.Message)
                    } elseif ($preflight.Action -eq "launch") {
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
