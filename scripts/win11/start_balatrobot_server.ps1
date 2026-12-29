#requires -Version 5.1
<#
.SYNOPSIS
    Start the pinned coder/balatrobot server for Windows 11 and wait for health.

.DESCRIPTION
    Uses the pinned PyPI package ``balatrobot==1.5.2`` (matching BalatroBot
    v1.5.2 commit 9052d76f14723293f6c6b2cecaa791a5c4ae68f3) via ``uv run``.
    The server must pass the JSON-RPC ``health`` method at POST / before the FSD
    agent is launched. If a healthy server already answers at ``-Url``, this
    script exits 0 without spawning another process.

.EXAMPLE
    .\scripts\win11\start_balatrobot_server.ps1 -DryRun

.EXAMPLE
    .\scripts\win11\start_balatrobot_server.ps1 -Url http://127.0.0.1:12346
#>
[CmdletBinding()]
param(
    [string]$Url = "http://127.0.0.1:12346",
    [int]$TimeoutSeconds = 30,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$script:PinnedBalatroBotPackage = "balatrobot==1.5.2"
$script:PinnedBalatroBotTag = "v1.5.2"
$script:PinnedBalatroBotCommit = "9052d76f14723293f6c6b2cecaa791a5c4ae68f3"

function Test-BalatroBotServerHealth {
    param(
        [string]$TargetUrl = $Url,
        [int]$TimeoutSec = 2
    )
    try {
        $body = '{"jsonrpc":"2.0","method":"health","params":{},"id":1}'
        $response = Invoke-RestMethod -Method Post -Uri $TargetUrl -ContentType "application/json" -Body $body -TimeoutSec $TimeoutSec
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

if ($DryRun) {
    Write-Host "[balatrobot-server][dry-run] url=$Url pinned=$($script:PinnedBalatroBotPackage) tag=$($script:PinnedBalatroBotTag)"
    Write-Host "[balatrobot-server][dry-run] would check POST / health; if unhealthy run: uv run --no-project --with $($script:PinnedBalatroBotPackage) balatrobot serve --host 127.0.0.1 --port 12346 --fast"
    Write-Host "[balatrobot-server][dry-run] would wait up to ${TimeoutSeconds}s for health=ok before returning success"
    exit 0
}

if (Test-BalatroBotServerHealth -TargetUrl $Url) {
    Write-Host "[balatrobot-server] healthy already: $Url"
    exit 0
}

if ($null -eq (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv is required to run pinned $($script:PinnedBalatroBotPackage). Install with: winget install --id astral-sh.uv -e"
    exit 1
}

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
    Write-Error "Pinned BalatroBot package version check failed (expected 1.5.2, got $versionLine)."
    exit 1
}

$uri = [System.Uri]$Url
$serverArgs = @(
    "run", "--no-project", "--with", $script:PinnedBalatroBotPackage,
    "balatrobot", "serve", "--host", $uri.Host, "--port", "$($uri.Port)", "--fast"
)
$serverProcess = Start-Process -FilePath "uv" -ArgumentList $serverArgs -WindowStyle Hidden -PassThru
$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
while ((Get-Date) -lt $deadline) {
    if (Test-BalatroBotServerHealth -TargetUrl $Url) {
        Write-Host "[balatrobot-server] started pinned $($script:PinnedBalatroBotPackage) ($($script:PinnedBalatroBotTag)) pid=$($serverProcess.Id) url=$Url"
        exit 0
    }
    Start-Sleep -Milliseconds 500
}
Write-Error "BalatroBot server did not become healthy within ${TimeoutSeconds}s at $Url."
exit 1
