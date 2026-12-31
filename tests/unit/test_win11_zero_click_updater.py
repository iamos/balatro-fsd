"""Regression tests for Win11 zero-click Steam detach, REST release updater,
uv version check robustness, temp cleanup, and tracked-only git sync gate."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.live import native_updater as nu
from tests.unit.test_win11_live_autolaunch import (
    CONFIG_PATH,
    HUD_LOG_PATH,
    MOD_DIR,
    REPO_A,
    ROOT,
    _assert_ps_delimiters_balanced,
    _extract_ps_function,
    _load_setup_zero_shell,
    _ps_main,
    _run_hud_lua,
    _script_path,
)

REPO = ROOT
LAUNCHER_PATH = REPO / "scripts" / "win11" / "sync_and_launch_live.ps1"
SERVER_PATH = REPO / "scripts" / "win11" / "start_balatrobot_server.ps1"
BOOTSTRAP_PATH = REPO / "scripts" / "win11" / "bootstrap_win11.py"
GITIGNORE_PATH = REPO / ".gitignore"


class _FakeResponse:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._offset = 0

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_exc: Any) -> bool:
        return False

    def read(self, size: int = -1) -> bytes:
        if self._offset >= len(self._data):
            return b""
        if size is None or size < 0:
            chunk = self._data[self._offset :]
            self._offset = len(self._data)
            return chunk
        chunk = self._data[self._offset : self._offset + size]
        self._offset += len(chunk)
        return chunk


class _Completed:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _pe_bytes(*, extra: bytes = b"") -> bytes:
    data = bytearray(2048)
    data[0:2] = b"MZ"
    pe_offset = 128
    struct.pack_into("<I", data, 0x3C, pe_offset)
    data[pe_offset : pe_offset + 4] = b"PE\0\0"
    struct.pack_into("<H", data, pe_offset + 4, 0x8664)
    payload = bytearray(b"\x00" * 8)
    for symbol in (
        b"PyInit__native",
        b"AnytimePimcSession",
        b"PimcCancelHandle",
        b"balatro_fsd._native",
    ):
        payload += symbol + b"\x00\x00"
    payload += extra
    start = pe_offset + 32
    data[start : start + len(payload)] = payload
    return bytes(data)


def _assert_vbs_structure(test: unittest.TestCase, vbs: str) -> None:
    lines = [line.rstrip() for line in vbs.replace("\r\n", "\n").split("\n")]
    test.assertTrue(lines[0].startswith("Option Explicit"))
    test.assertNotIn("inParams.EnvironmentVariables", vbs)
    for raw_line in vbs.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("inParams.ProcessStartupInformation"):
            test.fail(f"ProcessStartupInformation must be assigned with Set: {stripped}")
    test.assertIn("startup.EnvironmentVariables = envVars", vbs)
    test.assertIn("Set inParams.ProcessStartupInformation = startup", vbs)
    test.assertIn("startup.CreateFlags = 1024", vbs)
    func_depth = 0
    if_depth = 0
    for_depth = 0
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("'"):
            continue
        lower = line.lower()
        if lower.startswith("function "):
            func_depth += 1
        elif lower == "end function":
            func_depth -= 1
        if lower.startswith("if ") and lower.endswith(" then"):
            if_depth += 1
        elif lower == "end if":
            if_depth -= 1
        if lower.startswith("for "):
            for_depth += 1
        elif lower == "next":
            for_depth -= 1
        test.assertGreaterEqual(func_depth, 0, line)
        test.assertGreaterEqual(if_depth, 0, line)
        test.assertGreaterEqual(for_depth, 0, line)
    test.assertEqual(func_depth, 0)
    test.assertEqual(if_depth, 0)
    test.assertEqual(for_depth, 0)
    test.assertIn("Function BuildEnvVars(shell, srcPath)", vbs)
    test.assertIn('Set procEnv = shell.Environment("PROCESS")', vbs)
    test.assertIn("For Each item In procEnv", vbs)
    test.assertIn("envVars = BuildEnvVars(shell,", vbs)


class DetachmentVbsTest(unittest.TestCase):
    def test_setup_zero_shell_vbs_uses_wmi_detached_hidden_create(self) -> None:
        mod = _load_setup_zero_shell()
        cfg = {
            "repo_dir": "C:/Repo",
            "pythonw_exe": r"C:\Repo\.venv\Scripts\pythonw.exe",
            "checkpoint": r"C:\Repo\artifacts\ckpt.pt",
            "url": "http://127.0.0.1:12346",
            "device": "cpu",
            "delay_ms": 400,
            "deck": "RED",
            "stake": "WHITE",
            "state_source": "exporter",
            "exporter_port": 47830,
            "auto_restart": True,
            "auto_log_rotate": True,
        }
        vbs = mod.build_launch_vbs(cfg, r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD")
        _assert_vbs_structure(self, vbs)
        for needle in (
            "Function BuildEnvVars(shell, srcPath)",
            'Set shell = CreateObject("WScript.Shell")',
            'shell.CurrentDirectory = "C:\\Repo"',
            'Set env = shell.Environment("PROCESS")',
            'env("PYTHONPATH") = "C:\\Repo\\src"',
            'env("PYTHONUTF8") = "1"',
            "envVars = BuildEnvVars(shell, \"C:\\Repo\\src\")",
            'Set wmi = GetObject("winmgmts:',
            'wmi.Get("Win32_Process")',
            "startup.ShowWindow = 0",
            "startup.CreateFlags = 1024",
            "startup.EnvironmentVariables = envVars",
            "inParams.CommandLine = cmd",
            'inParams.CurrentDirectory = "C:\\Repo"',
            "Set inParams.ProcessStartupInformation = startup",
            'ExecMethod_("Create", inParams)',
            "--checkpoint",
            "--wait-for-server",
            "--exit-on-disconnect",
        ):
            self.assertIn(needle, vbs, needle)
        self.assertNotIn("inParams.EnvironmentVariables", vbs)
        self.assertNotIn("\ninParams.ProcessStartupInformation =", vbs)
        self.assertNotIn("shell.Run cmd", vbs)
        self.assertIn(
            '""C:\\Repo\\.venv\\Scripts\\pythonw.exe""',
            vbs,
        )
        self.assertIn('""C:\\Repo\\artifacts\\ckpt.pt""', vbs)

    def test_hud_lua_launch_agent_vbs_matches_detached_wmi_contract(self) -> None:
        vbs_path = MOD_DIR + r"\launch_agent.vbs"
        cfg = json.dumps(
            {
                "repo_dir": REPO_A,
                "pythonw_exe": "pythonw.exe",
                "checkpoint": "ckpt.pt",
                "device": "cpu",
                "auto_launch": False,
                "auto_sync_launch": False,
            }
        )
        res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={CONFIG_PATH: cfg, vbs_path: "Option Explicit\r\n' stale\r\n"},
            windows=True,
        )
        res["lua"].eval("function() return BalatroFSD_HUD.launch_agent(true) end")()
        entries = res["lua"].globals().MOCK_LOGS[vbs_path]
        lua_vbs = "".join(str(entries[i]) for i in range(1, len(entries) + 1))
        _assert_vbs_structure(self, lua_vbs)
        for needle in (
            "Function BuildEnvVars(shell, srcPath)",
            'Set shell = CreateObject("WScript.Shell")',
            'Set env = shell.Environment("PROCESS")',
            'env("PYTHONPATH") =',
            'env("PYTHONUTF8") = "1"',
            "envVars = BuildEnvVars(shell,",
            'Set wmi = GetObject("winmgmts:',
            'wmi.Get("Win32_Process")',
            "startup.ShowWindow = 0",
            "startup.CreateFlags = 1024",
            "startup.EnvironmentVariables = envVars",
            "inParams.CommandLine = cmd",
            "Set inParams.ProcessStartupInformation = startup",
            'ExecMethod_("Create", inParams)',
            "WScript.Quit 1",
        ):
            self.assertIn(needle, lua_vbs, needle)
        self.assertNotIn("shell.Run", lua_vbs)
        self.assertNotIn("start /b", lua_vbs)
        # Python and Lua launcher generators share the same detached template.
        mod = _load_setup_zero_shell()
        py_vbs = mod.build_launch_vbs(
            mod.build_hud_config(REPO, device="cpu"),
            r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD",
        )
        _assert_vbs_structure(self, py_vbs)
        for shared in (
            "Function BuildEnvVars(shell, srcPath)",
            "startup.ShowWindow = 0",
            "startup.CreateFlags = 1024",
            "startup.EnvironmentVariables = envVars",
            'Set wmi = GetObject("winmgmts:',
            'wmi.Get("Win32_Process")',
            "Set inParams.ProcessStartupInformation = startup",
            "If outParams.ReturnValue <> 0 Then WScript.Quit 1",
            "For Each essential In essentialNames",
        ):
            self.assertIn(shared, py_vbs, shared)
            self.assertIn(shared, lua_vbs, shared)
        # Non-ASCII paths stay pure ASCII inside VBS via ChrW codepoints.
        unicode_vbs = mod.build_launch_vbs(
            {
                **json.loads(cfg),
                "repo_dir": "C:/Repo-한글",
                "pythonw_exe": "C:/Repo-한글/.venv/Scripts/pythonw.exe",
                "checkpoint": "C:/Repo-한글/artifacts/ckpt.pt",
            },
            r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD",
        )
        self.assertTrue(all(ord(ch) < 128 for ch in unicode_vbs))
        self.assertIn("ChrW(&HD55C)", unicode_vbs)
        _assert_vbs_structure(self, unicode_vbs)

        lua_unicode_res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={
                CONFIG_PATH: json.dumps(
                    {
                        "repo_dir": "C:/Repo-한글",
                        "pythonw_exe": "pythonw.exe",
                        "checkpoint": "ckpt.pt",
                        "device": "cpu",
                        "auto_launch": False,
                        "auto_sync_launch": False,
                    }
                ),
                vbs_path: "Option Explicit\r\n' stale\r\n",
            },
            windows=True,
        )
        lua_unicode_res["lua"].eval(
            "function() return BalatroFSD_HUD.launch_agent(true) end"
        )()
        entries = lua_unicode_res["lua"].globals().MOCK_LOGS[vbs_path]
        lua_unicode_vbs = "".join(str(entries[i]) for i in range(1, len(entries) + 1))
        self.assertTrue(all(ord(ch) < 128 for ch in lua_unicode_vbs))
        self.assertIn("ChrW(&HD55C)", lua_unicode_vbs)
        _assert_vbs_structure(self, lua_unicode_vbs)

    def test_hud_auto_sync_launches_detached_wscript_helper_not_start_b(self) -> None:
        res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={
                CONFIG_PATH: json.dumps(
                    {
                        "repo_dir": REPO_A,
                        "auto_launch": True,
                        "state_source": "exporter",
                        "exporter_port": 47830,
                        "auto_restart": False,
                    }
                ),
                _script_path(REPO_A): "-- launcher script",
            },
            windows=True,
        )
        self.assertEqual(len(res["launches"]), 1, res)
        launch = res["launches"][0]
        self.assertTrue(launch.startswith("wscript.exe //B //Nologo "))
        self.assertIn("launch_auto_sync.vbs", launch)
        helper_path = MOD_DIR + r"\launch_auto_sync.vbs"
        self.assertIn(helper_path, res["logs"])
        helper = res["logs"][helper_path]
        self.assertIn("Win32_Process", helper)
        self.assertIn("ShowWindow = 0", helper)
        self.assertIn("inParams.CommandLine", helper)
        self.assertNotIn("shell.Run", helper)
        self.assertNotIn("start /b", helper)
        self.assertIn("powershell.exe", helper)
        self.assertIn("-NoProfile", helper)
        self.assertIn("-ExecutionPolicy", helper)
        self.assertIn("Bypass", helper)
        self.assertIn("-WindowStyle", helper)
        self.assertIn("Hidden", helper)
        self.assertIn(_script_path(REPO_A), helper)
        self.assertNotIn(".bat", helper)
        self.assertIn("auto_sync target:", res["logs"].get(HUD_LOG_PATH, ""))

    def test_hud_direct_fallback_uses_detached_wmi_helper(self) -> None:
        res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={
                CONFIG_PATH: json.dumps(
                    {
                        "repo_dir": REPO_A,
                        "pythonw_exe": "pythonw.exe",
                        "checkpoint": "ckpt.pt",
                        "device": "cpu",
                        "auto_launch": False,
                        "auto_sync_launch": False,
                        "state_source": "exporter",
                        "exporter_port": 47830,
                    }
                )
            },
            windows=True,
        )
        res["lua"].eval("function() return BalatroFSD_HUD.launch_agent(true) end")()
        launches_table = res["lua"].globals().MOCK_LAUNCHES
        self.assertEqual(len(launches_table), 1)
        self.assertIn("wscript.exe //B //Nologo", str(launches_table[1]))
        self.assertIn("launch_agent_direct.vbs", str(launches_table[1]))
        helper_path = MOD_DIR + r"\launch_agent_direct.vbs"
        entries = res["lua"].globals().MOCK_LOGS[helper_path]
        helper = "".join(str(entries[i]) for i in range(1, len(entries) + 1))
        self.assertIn("Win32_Process", helper)
        self.assertIn("ShowWindow = 0", helper)
        self.assertIn('dict("PYTHONPATH") = srcPath', helper)
        self.assertIn('env("PYTHONPATH") =', helper)
        self.assertNotIn("shell.Run", helper)
        self.assertNotIn("start /b", helper)
        log_entries = res["lua"].globals().MOCK_LOGS[HUD_LOG_PATH]
        log_text = "".join(
            str(log_entries[i]) for i in range(1, len(log_entries) + 1)
        )
        self.assertIn("launcher script not found at repo-relative", log_text)
        self.assertIn("using direct fallback", log_text)


class LauncherRestReleaseStaticTest(unittest.TestCase):
    def setUp(self) -> None:
        self.text = LAUNCHER_PATH.read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(self.text)

    def test_rest_api_default_remote_slug_token_and_no_gh_requirement(self) -> None:
        release_fn = _extract_ps_function(self.text, "Get-LatestReleasePlan")
        slug_fn = _extract_ps_function(self.text, "Get-GitHubRepoSlug")
        headers_fn = _extract_ps_function(self.text, "Get-GitHubApiHeaders")
        self.assertIn("git -C $Repo remote get-url $RemoteName", slug_fn)
        self.assertIn("github\\.com", slug_fn)
        self.assertIn("Invoke-RestMethod -Method Get -Uri $apiUrl", release_fn)
        self.assertIn('"https://api.github.com/repos/" + $slug + "/releases/latest"', release_fn)
        self.assertIn('"/releases/tags/" + $tag', release_fn)
        self.assertIn("Test-SafeGitHubApiUrl", release_fn)
        token_fn = _extract_ps_function(self.text, "Get-GitHubAuthToken")
        self.assertIn("GH_TOKEN", token_fn)
        self.assertIn("GITHUB_TOKEN", token_fn)
        self.assertLess(token_fn.index("GH_TOKEN"), token_fn.index("GITHUB_TOKEN"))
        self.assertLess(token_fn.index("GITHUB_TOKEN"), token_fn.index("auth token"))
        self.assertIn('$psi.FileName = "gh"', token_fn)
        self.assertIn('$psi.Arguments = "auth token"', token_fn)
        self.assertIn("WaitForExit(3000)", token_fn)
        self.assertIn("$script:GitHubAuthTokenResolved", token_fn)
        self.assertIn("$script:GitHubAuthToken", token_fn)
        self.assertNotIn("Write-LiveLog", token_fn)
        self.assertNotIn("Write-Host", token_fn)
        self.assertIn("$token = Get-GitHubAuthToken", headers_fn)
        self.assertIn('headers["Authorization"] = "Bearer " + $token', headers_fn)
        self.assertIn("application/vnd.github+json", headers_fn)
        self.assertIn("application/octet-stream", headers_fn)
        resolve_fn = _extract_ps_function(self.text, "Resolve-ReleaseAssetDownloadUrl")
        self.assertIn("(Get-GitHubAuthToken)", resolve_fn)
        self.assertIn('Kind = "api_asset"', resolve_fn)
        self.assertLess(
            resolve_fn.index('Kind = "api_asset"'),
            resolve_fn.index('Kind = "download"'),
        )
        self.assertIn("browser_download_url", release_fn)
        self.assertIn("$asset.digest", release_fn)
        self.assertIn('"sha256:"', release_fn)
        self.assertIn("EndsWith(\".pt\")", release_fn)
        self.assertIn("_native.pyd", release_fn)
        self.assertIn("SHA256SUMS.txt", release_fn)
        self.assertIn(".sha256", release_fn)
        self.assertNotIn("gh release", self.text)
        self.assertNotIn("Get-Command gh", self.text)
        # No personal owner hardcoded; repository resolved from git origin.
        self.assertNotIn(
            "github.com/",
            release_fn.split("Invoke-RestMethod")[0].split("Write-LiveLog")[-1],
        )

    def test_download_via_https_to_staging_atomic_and_preserves_validation(self) -> None:
        download_fn = _extract_ps_function(self.text, "Invoke-GitHubReleaseAssetDownload")
        self.assertIn("Invoke-WebRequest -UseBasicParsing", download_fn)
        self.assertIn("-OutFile $Destination", download_fn)
        self.assertIn("-Headers $headers", download_fn)
        self.assertIn("Test-SafeGitHubDownloadUrl", self.text)
        self.assertIn("Write-UpdateFallbackNotice", download_fn)
        self.assertIn("Resolve-ReleaseAssetDownloadUrl", download_fn)

        sync_fn = _extract_ps_function(self.text, "Sync-ReleaseCheckpoint")
        self.assertIn("Invoke-GitHubReleaseAssetDownload", sync_fn)
        self.assertIn("Parse-CheckpointSha256File", sync_fn)
        self.assertIn("Test-PathUnderRoot", sync_fn)
        self.assertIn("Test-CheckpointFile", sync_fn)
        self.assertIn("Install-VerifiedCheckpointAtomic", sync_fn)
        self.assertIn("refusing unverified checkpoint", sync_fn)
        self.assertIn("no valid release digest metadata or .sha256 asset", sync_fn)
        # Skip download when existing local model matches verified size+SHA-256.
        skip_block = (
            "if (Test-CheckpointFile -Path $final -ExpectedSize $expectedSize "
            "-ExpectedDigest $expectedDigest) {"
        )
        self.assertIn(skip_block, sync_fn)
        download_call = (
            "Invoke-GitHubReleaseAssetDownload -ReleaseInfo $ReleaseInfo -AssetName $asset"
        )
        self.assertLess(sync_fn.index(skip_block), sync_fn.index(download_call))
        self.assertIn("checkpoint already present locally and SHA-256 verified", sync_fn)
        # Mismatched existing local model warns, refuses, and downloads replacement.
        mismatch_block = "existing local checkpoint failed verified size/SHA-256 validation"
        self.assertIn(mismatch_block, sync_fn)
        self.assertLess(
            sync_fn.index(mismatch_block),
            sync_fn.index(download_call),
        )
        # Asset name change resolves a different final path so missing -> download.
        self.assertIn(
            "$final = [System.IO.Path]::GetFullPath((Join-Path $artifactsRoot $asset))",
            sync_fn,
        )

        native_fn = _extract_ps_function(self.text, "Sync-ReleaseNative")
        self.assertIn("Invoke-GitHubReleaseAssetDownload", native_fn)
        self.assertIn("Parse-CheckpointSha256File", native_fn)
        self.assertIn("ReadAllBytes($stagedPyd)", native_fn)
        self.assertIn('$pydText.Contains("PyInit__native")', native_fn)
        self.assertIn('$pydText.Contains("heuristic-v3")', native_fn)
        self.assertIn(
            "Move-Item -LiteralPath $tmpNative -Destination $nativePath -Force",
            native_fn,
        )

    def test_offline_rate_limit_writes_hud_status_notice_and_keeps_local_files(self) -> None:
        status_fn = _extract_ps_function(self.text, "Write-UpdateStatusNotice")
        fallback_fn = _extract_ps_function(self.text, "Write-UpdateFallbackNotice")
        classifier_fn = _extract_ps_function(self.text, "Test-OfflineOrRateLimitError")
        release_fn = _extract_ps_function(self.text, "Get-LatestReleasePlan")
        download_fn = _extract_ps_function(self.text, "Invoke-GitHubReleaseAssetDownload")
        path_fn = _extract_ps_function(self.text, "Get-UpdateStatusPath")
        self.assertIn('Join-Path $script:HudDir "fsd_update_status.json"', path_fn)
        self.assertIn('Join-Path $script:ArtifactsDir "fsd_update_status.json"', path_fn)
        self.assertIn('schema = "win11_fsd_update_v1"', status_fn)
        self.assertIn("seq = ($prevSeq + 1)", status_fn)
        self.assertIn("updated_at = $nowUnix", status_fn)
        self.assertIn("phase = $Phase", status_fn)
        self.assertIn("notice = $cleanNotice", status_fn)
        self.assertIn("restart_required = $restartRequired", status_fn)
        self.assertIn("$restartRequired = $false", status_fn)
        # Fresh fallback/error notice must not inherit stale restart_required or native_updated.
        self.assertNotIn('prev.restart_required', status_fn)
        self.assertNotIn('prev.native_updated', status_fn)
        self.assertIn("ConvertTo-Json -Compress", status_fn)
        self.assertIn("Move-Item -LiteralPath $tmpPath -Destination $statusPath -Force", status_fn)
        self.assertIn("403", classifier_fn)
        self.assertIn("429", classifier_fn)
        self.assertIn("offline", classifier_fn.lower())
        self.assertIn("Offline/rate limit; local kept - retry or manual", fallback_fn)
        self.assertLessEqual(
            len("Offline/rate limit; local kept - retry or manual"), 56
        )
        self.assertIn("retry later or check network", fallback_fn)
        self.assertIn("Test-OfflineOrRateLimitError", release_fn)
        self.assertIn("Write-UpdateFallbackNotice", release_fn)
        self.assertIn("keeping local verified model/binary", release_fn)
        self.assertIn("Test-OfflineOrRateLimitError", download_fn)
        self.assertIn("Write-UpdateFallbackNotice", download_fn)
        # Failure paths fall back to local verified checkpoint and continue launch.
        sync_fn = _extract_ps_function(self.text, "Sync-ReleaseCheckpoint")
        self.assertIn(
            "checkpoint download failed safely; falling back to verified local .pt",
            sync_fn,
        )
        self.assertIn("return (Resolve-NewestLocalCheckpoint)", sync_fn)
        main = _ps_main(self.text)
        self.assertLess(
            main.index("Sync-ReleaseCheckpoint -ReleaseInfo"),
            main.index("Start-Process @startParams"),
        )

    def test_model_sidecar_persisted_and_atomic_checkpoint_swap(self) -> None:
        sidecar_fn = _extract_ps_function(self.text, "Write-CheckpointSha256Sidecar")
        atomic_fn = _extract_ps_function(self.text, "Install-VerifiedCheckpointAtomic")
        sync_fn = _extract_ps_function(self.text, "Sync-ReleaseCheckpoint")
        local_fn = _extract_ps_function(self.text, "Resolve-NewestLocalCheckpoint")

        self.assertIn(
            '$sidecarPath = [System.IO.Path]::GetFullPath($CheckpointPath + ".sha256")',
            sidecar_fn,
        )
        self.assertIn('$payload = ($digestLower + "  " + $AssetName + "`n")', sidecar_fn)
        self.assertIn("[System.Text.Encoding]::ASCII", sidecar_fn)
        self.assertIn("Test-PathUnderRoot -Candidate $sidecarPath -Root $rootFull", sidecar_fn)
        self.assertIn('$tmpPath = $sidecarPath + ".tmp." + $PID', sidecar_fn)
        self.assertIn("[System.IO.File]::Move($tmpPath, $sidecarPath)", sidecar_fn)

        # Verified local checkpoint must also persist/repair its sidecar.
        verified_branch = sync_fn[
            sync_fn.index("checkpoint already present locally and SHA-256 verified") :
        ]
        self.assertIn(
            "Write-CheckpointSha256Sidecar -CheckpointPath $final -AssetName $asset "
            "-Digest $expectedDigest -Root $artifactsRoot",
            verified_branch,
        )
        # Downloaded model installs via backup/swap helper + sidecar, no remove-before-move.
        self.assertIn("Install-VerifiedCheckpointAtomic", sync_fn)
        self.assertNotIn("Remove-Item -LiteralPath $final", sync_fn)
        self.assertIn(
            "Install-VerifiedCheckpointAtomic -StagedPath $stagedPath -FinalPath $final "
            "-AssetName $asset -Digest $expectedDigest -Root $artifactsRoot",
            sync_fn,
        )
        self.assertIn("Test-PathUnderRoot -Candidate $FinalPath -Root $rootFull", atomic_fn)
        self.assertIn("Test-PathUnderRoot -Candidate $sidecarPath -Root $rootFull", atomic_fn)
        backup_move = "Move-Item -LiteralPath $FinalPath -Destination $backupPath -Force"
        staged_move = "[System.IO.File]::Move($StagedPath, $FinalPath)"
        restore_move = "Move-Item -LiteralPath $backupPath -Destination $FinalPath -Force"
        self.assertIn(backup_move, atomic_fn)
        self.assertIn(staged_move, atomic_fn)
        self.assertIn(restore_move, atomic_fn)
        self.assertLess(atomic_fn.index(backup_move), atomic_fn.index(staged_move))
        self.assertLess(atomic_fn.index(staged_move), atomic_fn.index(restore_move))
        self.assertIn(
            "Write-CheckpointSha256Sidecar -CheckpointPath $FinalPath "
            "-AssetName $AssetName -Digest $Digest -Root $rootFull",
            atomic_fn,
        )
        self.assertLess(
            atomic_fn.index(staged_move),
            atomic_fn.index("Write-CheckpointSha256Sidecar -CheckpointPath $FinalPath"),
        )
        self.assertIn("$newFinalInstalled = $false", atomic_fn)
        self.assertIn("$newFinalInstalled = $true", atomic_fn)
        self.assertIn("if ($newFinalInstalled -and (Test-Path -LiteralPath $FinalPath))", atomic_fn)
        # Local offline resolution requires the same strict companion sidecar.
        self.assertIn('$sidecarPath = $candidate + ".sha256"', local_fn)
        self.assertIn(
            "Parse-CheckpointSha256File -Path $sidecarPath -AssetName $candidateName",
            local_fn,
        )
        self.assertIn(
            "Test-CheckpointFile -Path $candidate -ExpectedDigest $sidecarDigest",
            local_fn,
        )
        # Offline fallback path still continues to normal launch.
        main = _ps_main(self.text)
        self.assertLess(
            main.index("Sync-ReleaseCheckpoint -ReleaseInfo"),
            main.index("Start-Process @startParams"),
        )

    def test_native_updater_offline_notice_runtime_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            old_pe = _pe_bytes(extra=b"OLD")
            native_path = repo / "src" / "balatro_fsd" / "_native.pyd"
            native_path.parent.mkdir(parents=True, exist_ok=True)
            native_path.write_bytes(old_pe)
            (repo / "artifacts").mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(old_pe).hexdigest()
            (repo / "artifacts" / "SHA256SUMS.txt").write_text(
                f"{digest}  _native.pyd\n", encoding="ascii"
            )
            (repo / "artifacts" / "native_update_state.json").write_text(
                json.dumps(
                    {
                        "schema": nu.NATIVE_STATE_SCHEMA,
                        "sha256": digest,
                        "version_marker": nu.NATIVE_VERSION_MARKER,
                    }
                ),
                encoding="utf-8",
            )

            def offline_lookup(_repo: Path, _tag: str | None) -> Any:
                raise RuntimeError("HTTP 403 rate limit exceeded; offline")

            result = nu.run_update(
                repo,
                release_lookup=offline_lookup,
                sync_mods_enabled=False,
                allow_dev_build=False,
                which=lambda _name: None,
                now_fn=lambda: 1000.0,
                sleep_fn=lambda _s: None,
            )
            self.assertEqual(result["phase"], "error")
            self.assertEqual(result["message"], nu.OFFLINE_FALLBACK_NOTICE)
            self.assertIn("retry", result["message"].lower())
            self.assertFalse(result["restart_required"])
            self.assertEqual(result["notice"], "")
            self.assertTrue(result["native_ready"])
            self.assertEqual(native_path.read_bytes(), old_pe)
            saved = nu.read_status(repo / "artifacts" / nu.DEFAULT_STATUS_FILENAME)
            assert saved is not None
            self.assertEqual(saved["schema"], nu.STATUS_SCHEMA)
            self.assertEqual(saved["seq"], 2)
            self.assertFalse(saved["restart_required"])
            self.assertEqual(saved["notice"], "")
            self.assertEqual(saved["message"], nu.OFFLINE_FALLBACK_NOTICE)


class InstallerOptionalGhTest(unittest.TestCase):
    def test_install_ps1_does_not_require_or_install_gh_as_core(self) -> None:
        install = (REPO / "scripts" / "win11" / "install.ps1").read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(install)
        self.assertIn("gh optional", install)
        self.assertNotIn('Test-ToolAvailable "gh"', install)
        self.assertNotIn('Install-WingetPackage -Id "GitHub.cli"', install)
        self.assertNotIn(
            'Install-WingetPackage -Id "GitHub.cli" -DisplayName "GitHub CLI (gh)"',
            install,
        )
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        readme_ko = (REPO / "README.ko.md").read_text(encoding="utf-8")
        adapter = (REPO / "docs" / "WINDOWS11_BALATROBOT_ADAPTER.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("`gh` CLI is optional", readme)
        self.assertIn("gh` CLI는 선택", readme_ko)
        self.assertIn("gh`는 선택", adapter)
        self.assertNotIn("`gh` 누락 시 `winget install`", readme)
        self.assertNotIn("`gh` 누락 시 `winget install`", readme_ko)
        bootstrap = (REPO / "scripts" / "win11" / "bootstrap_win11.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn('"gh"', bootstrap.split("CORE_TOOLS =", 1)[1].splitlines()[0])


class GitSyncGuardStaticTest(unittest.TestCase):
    def test_tracked_dirty_guard_untracked_temp_allowed_and_safe_conflict(self) -> None:
        text = LAUNCHER_PATH.read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(text)
        git_fn = _extract_ps_function(text, "Sync-GitRepository")
        self.assertIn("git -C $script:RepoRoot diff --quiet", git_fn)
        self.assertIn("git -C $script:RepoRoot diff --cached --quiet", git_fn)
        self.assertIn("$unstagedExit -eq 1", git_fn)
        self.assertIn("$stagedExit -eq 1", git_fn)
        self.assertIn("tracked local changes present; skipping git pull --ff-only", git_fn)
        self.assertNotIn("status --porcelain", git_fn)
        self.assertNotIn("ls-files --others", git_fn)
        self.assertLess(git_fn.index("diff --quiet"), git_fn.index("pull --ff-only"))
        self.assertLess(git_fn.index("diff --cached --quiet"), git_fn.index("pull --ff-only"))
        # Only tracked changes block; no check rejecting untracked files.
        self.assertIn("untracked temp files allowed", git_fn)
        conflict_branch = "untracked working tree files? would be (overwritten|removed)"
        self.assertIn(conflict_branch, git_fn)
        self.assertIn("refused to overwrite conflicting untracked files", git_fn)
        self.assertIn("preserving local files and continuing with local checkout", git_fn)
        # Never clobber local files via destructive git commands.
        for destructive in (
            "git reset --hard",
            "git checkout --",
            "git checkout -f",
            "git clean",
            "Remove-Item -LiteralPath $script:RepoRoot",
        ):
            self.assertNotIn(destructive, git_fn)


class UvVersionCheckStaticTest(unittest.TestCase):
    def test_uv_version_check_is_quiet_and_parses_last_nonempty_line(self) -> None:
        launcher = LAUNCHER_PATH.read_text(encoding="utf-8")
        server = SERVER_PATH.read_text(encoding="utf-8")
        ensure_fn = _extract_ps_function(launcher, "Ensure-BalatroBotServer")
        for name, block in (("launcher", ensure_fn), ("server", server)):
            self.assertIn(
                "uv run --quiet --no-project --with $script:PinnedBalatroBotPackage",
                block,
                name,
            )
            self.assertIn("2>$null", block, name)
            self.assertIn("$versionLine = $versionTrimmed", block, name)
            self.assertIn('$versionLine -ne "1.5.2"', block, name)
            self.assertNotIn("$versionText = (($versionOutput | Out-String).Trim())", block, name)
            self.assertIn("if ($versionTrimmed.Length -gt 0)", block, name)


class GitignoreHygieneTest(unittest.TestCase):
    def test_native_tmp_and_uv_lock_entries(self) -> None:
        lines = {
            line.strip()
            for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        for required in (
            "src/balatro_fsd/_native.pyd.tmp.*",
            "*.pyd.tmp.*",
            "uv.lock",
        ):
            self.assertIn(required, lines)
        self.assertIn("src/balatro_fsd/_native*.pyd", lines)


class NativeUpdaterRestAndCleanupTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def _git_runner(self, remote: str = "git@github.com:owner/repo.git") -> Any:
        calls: list[list[str]] = []

        class _Runner:
            def __call__(self, cmd: list[str], **_kwargs: Any) -> _Completed:
                calls.append([str(part) for part in cmd])
                if "remote" in cmd and "get-url" in cmd:
                    return _Completed(0, remote + "\n", "")
                if "gh" in str(cmd[0]).lower() or "gh" in cmd:
                    raise AssertionError(f"gh must not be invoked: {cmd}")
                return _Completed(1, "", "")

        runner = _Runner()
        runner.calls = calls  # type: ignore[attr-defined]
        return runner

    def test_fetch_latest_release_uses_rest_even_when_gh_exists(self) -> None:
        captured: list[Any] = []

        def fake_open(request: Any, timeout: float | None = None) -> _FakeResponse:
            captured.append((request, timeout))
            return _FakeResponse(
                json.dumps(
                    {
                        "tag_name": "v9",
                        "assets": [
                            {
                                "name": "_native.pyd",
                                "size": 10,
                                "digest": "sha256:" + "a" * 64,
                                "browser_download_url": (
                                    "https://github.com/owner/repo/releases/download/v9/_native.pyd"
                                ),
                            }
                        ],
                    }
                ).encode("utf-8")
            )

        runner = self._git_runner()
        payload = nu.fetch_latest_release(
            self.tmp,
            runner=runner,
            which=lambda name: "/fake/gh" if name == "gh" else None,
            urlopen=fake_open,
        )
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(payload["tagName"], "v9")
        self.assertEqual(
            captured[-1][0].full_url,
            "https://api.github.com/repos/owner/repo/releases/latest",
        )
        self.assertFalse(any("gh" in " ".join(call) for call in runner.calls))
        self.assertTrue(all("remote" in call for call in runner.calls))
        self.assertEqual(
            nu.extract_asset_digest(payload["assets"][0]), "a" * 64
        )

    def test_download_release_asset_uses_https_even_when_gh_exists(self) -> None:
        captured: list[Any] = []

        def fake_open(request: Any, timeout: float | None = None) -> _FakeResponse:
            captured.append(request)
            return _FakeResponse(b"direct-payload")

        def fail_runner(cmd: list[str], **_kwargs: Any) -> Any:
            raise AssertionError(f"runner must not be called: {cmd}")

        dest = self.tmp / "asset.bin"
        nu.download_release_asset(
            self.tmp,
            "v9",
            {
                "name": "_native.pyd",
                "browser_download_url": (
                    "https://github.com/owner/repo/releases/download/v9/_native.pyd"
                ),
            },
            dest,
            runner=fail_runner,
            which=lambda name: "/fake/gh" if name == "gh" else None,
            urlopen=fake_open,
        )
        self.assertEqual(dest.read_bytes(), b"direct-payload")
        self.assertEqual(
            captured[-1].full_url,
            "https://github.com/owner/repo/releases/download/v9/_native.pyd",
        )

    def test_sync_release_native_accepts_validated_asset_digest_without_sums(self) -> None:
        repo = self.tmp / "repo-digest"
        pe = _pe_bytes(extra=b"DIGEST")
        digest = hashlib.sha256(pe).hexdigest()
        release = {
            "tagName": "v-digest",
            "assets": [
                {
                    "name": "_native.pyd",
                    "size": len(pe),
                    "digest": f"sha256:{digest}",
                }
            ],
        }
        calls: list[str] = []

        def download(asset: dict[str, Any], dest: Path) -> None:
            calls.append(str(asset["name"]))
            dest.write_bytes(pe)

        result = nu.sync_release_native(
            repo,
            release,
            fetch_asset_text=lambda _name: (_ for _ in ()).throw(
                AssertionError("sums asset absent")
            ),
            download_asset=download,
            sleep_fn=lambda _s: None,
            log=lambda _line: None,
        )
        self.assertTrue(result["ok"], result)
        self.assertTrue(result["updated"])
        self.assertEqual(result["sha256"], digest)
        self.assertEqual(calls, ["_native.pyd"])
        self.assertEqual(
            (repo / "src" / "balatro_fsd" / "_native.pyd").read_bytes(), pe
        )

    def test_sync_release_native_rejects_asset_digest_mismatch(self) -> None:
        repo = self.tmp / "repo-bad-digest"
        old_pe = _pe_bytes(extra=b"OLD")
        native = repo / "src" / "balatro_fsd" / "_native.pyd"
        native.parent.mkdir(parents=True, exist_ok=True)
        native.write_bytes(old_pe)
        bad_pe = _pe_bytes(extra=b"BAD")
        release = {
            "tagName": "v-digest",
            "assets": [
                {
                    "name": "_native.pyd",
                    "size": len(bad_pe),
                    "digest": "sha256:" + "b" * 64,
                }
            ],
        }
        result = nu.sync_release_native(
            repo,
            release,
            fetch_asset_text=lambda _name: "",
            download_asset=lambda _asset, dest: dest.write_bytes(bad_pe),
            sleep_fn=lambda _s: None,
            log=lambda _line: None,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "checksum-mismatch")
        self.assertEqual(native.read_bytes(), old_pe)

    def test_cleanup_stale_tmp_at_start_and_end_but_not_dry_run_or_check_only(self) -> None:
        repo = self.tmp / "repo-clean"
        native_dir = repo / "src" / "balatro_fsd"
        native_dir.mkdir(parents=True, exist_ok=True)
        active_native = native_dir / "_native.pyd"
        active_native.write_bytes(b"active")
        stale_tmp = native_dir / "_native.pyd.tmp.999999"
        stale_download = native_dir / "_native.pyd.download.999999.tmp"
        current_tmp = native_dir / f"_native.pyd.tmp.{os.getpid()}"
        current_download = native_dir / f"_native.pyd.download.{os.getpid()}.tmp"
        pid_prefix_tmp = native_dir / f"_native.pyd.tmp.{os.getpid()}9"
        pid_prefix_download = native_dir / f"_native.pyd.download.{os.getpid()}9.tmp"
        unrelated = native_dir / "_native.abi3.so"
        for path in (
            stale_tmp,
            stale_download,
            current_tmp,
            current_download,
            pid_prefix_tmp,
            pid_prefix_download,
            unrelated,
        ):
            path.write_bytes(b"temp")

        # Dry run has no side effects.
        plan = nu.run_update(
            repo,
            dry_run=True,
            sync_mods_enabled=False,
            sync_native=False,
            allow_release=False,
            allow_dev_build=False,
            which=lambda _name: None,
            log=lambda _line: None,
        )
        self.assertEqual(plan["outcome"], "dry_run")
        for path in (
            stale_tmp,
            stale_download,
            current_tmp,
            current_download,
            pid_prefix_tmp,
            pid_prefix_download,
            unrelated,
        ):
            self.assertTrue(path.exists(), path.name)

        # --check-only also performs no cleanup side effects.
        out: list[str] = []
        with mock.patch("builtins.print", side_effect=lambda *a, **k: out.append(" ".join(a))):
            code = nu.main(["--repo-root", str(repo), "--check-only", "--json"])
        self.assertIn(code, (0, 1))
        self.assertTrue(stale_tmp.exists())
        self.assertTrue(stale_download.exists())

        result = nu.run_update(
            repo,
            sync_mods_enabled=False,
            sync_native=False,
            allow_release=False,
            allow_dev_build=False,
            which=lambda _name: None,
            now_fn=lambda: 1000.0,
            sleep_fn=lambda _s: None,
            log=lambda _line: None,
        )
        self.assertEqual(result["outcome"], "up_to_date")
        self.assertFalse(stale_tmp.exists())
        self.assertFalse(stale_download.exists())
        self.assertFalse(pid_prefix_tmp.exists(), "pid-prefix stale temp must be cleaned")
        self.assertFalse(
            pid_prefix_download.exists(), "pid-prefix stale download temp must be cleaned"
        )
        self.assertTrue(current_tmp.exists(), "active current-pid temp must not be deleted")
        self.assertTrue(current_download.exists(), "active current-pid temp must not be deleted")
        self.assertTrue(active_native.exists())
        self.assertTrue(unrelated.exists())

    def test_cleanup_never_raises_on_unlink_error(self) -> None:
        repo = self.tmp / "repo-err"
        native_dir = repo / "src" / "balatro_fsd"
        native_dir.mkdir(parents=True, exist_ok=True)
        stale = native_dir / "_native.pyd.tmp.424242"
        stale.write_bytes(b"temp")
        with mock.patch.object(Path, "unlink", side_effect=OSError("locked")):
            removed = nu.cleanup_stale_native_temp_files(repo, current_pid=1)
        self.assertEqual(removed, [])
        self.assertTrue(stale.exists())


class BootstrapRestFirstTest(unittest.TestCase):
    def setUp(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "win11_bootstrap_rest_test", BOOTSTRAP_PATH
        )
        assert spec is not None and spec.loader is not None
        self.mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.mod
        spec.loader.exec_module(self.mod)

    def test_fetch_release_json_rest_primary_even_when_gh_present(self) -> None:
        calls: list[list[str]] = []

        def runner(cmd: list[str], **_kwargs: Any) -> _Completed:
            calls.append([str(part) for part in cmd])
            if "remote" in cmd and "get-url" in cmd:
                return _Completed(0, "https://github.com/owner/repo.git\n", "")
            raise AssertionError(f"gh must not be required: {cmd}")

        captured: list[Any] = []

        def fake_open(request: Any, timeout: float | None = None) -> _FakeResponse:
            captured.append(request)
            return _FakeResponse(
                json.dumps(
                    {
                        "tag_name": "v1",
                        "body": "notes",
                        "assets": [
                            {
                                "name": "entity_token_v36a_seg6.pt",
                                "size": 12,
                                "digest": "sha256:" + "a" * 64,
                            }
                        ],
                    }
                ).encode("utf-8")
            )

        payload = self.mod.fetch_release_json(
            self.tmp_dir(),
            runner=runner,
            which=lambda name: "/fake/gh" if name == "gh" else None,
            urlopen=fake_open,
        )
        self.assertEqual(payload["tagName"], "v1")
        self.assertEqual(
            captured[-1].full_url,
            "https://api.github.com/repos/owner/repo/releases/latest",
        )
        self.assertTrue(all("gh" not in " ".join(call) for call in calls))

    def tmp_dir(self) -> Path:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        return Path(d.name)

    def test_download_release_asset_rest_first_and_url_validation(self) -> None:
        captured: list[Any] = []

        def fail_runner(cmd: list[str], **_kwargs: Any) -> Any:
            raise AssertionError(f"gh must not be required: {cmd}")

        def fake_open(request: Any, timeout: float | None = None) -> _FakeResponse:
            captured.append(request)
            return _FakeResponse(b"asset-bytes")

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "asset.pt"
            self.mod.download_release_asset(
                tmp,
                "v1",
                {
                    "name": "entity_token.pt",
                    "browser_download_url": (
                        "https://github.com/owner/repo/releases/download/v1/entity_token.pt"
                    ),
                },
                dest,
                runner=fail_runner,
                which=lambda name: "/fake/gh" if name == "gh" else None,
                urlopen=fake_open,
            )
            self.assertEqual(dest.read_bytes(), b"asset-bytes")
            self.assertEqual(
                captured[-1].full_url,
                "https://github.com/owner/repo/releases/download/v1/entity_token.pt",
            )

            bad_dest = Path(tmp) / "bad.pt"
            with self.assertRaises(ValueError):
                self.mod.download_release_asset(
                    tmp,
                    "v1",
                    {
                        "name": "entity_token.pt",
                        "browser_download_url": "http://evil.example/entity_token.pt",
                    },
                    bad_dest,
                    runner=fail_runner,
                    which=lambda name: "/fake/gh" if name == "gh" else None,
                    urlopen=fake_open,
                )
            self.assertFalse(bad_dest.exists())

    def test_core_tools_no_longer_require_gh(self) -> None:
        self.assertNotIn("gh", self.mod.CORE_TOOLS)
        missing = self.mod.print_tool_report(
            {
                "git": "/usr/bin/git",
                "uv": "/usr/bin/uv",
                "cargo": "/usr/bin/cargo",
                "rustc": "/usr/bin/rustc",
            },
            log=lambda _line: None,
        )
        self.assertEqual(missing, [])

    def test_sync_checkpoint_persists_verified_sidecar_and_live_update_accepts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            payload = b"verified-model-payload"
            digest = hashlib.sha256(payload).hexdigest()
            release = {
                "tagName": "v1",
                "body": f"checkpoint checkpoint.pt: {digest}",
                "assets": [{"name": "checkpoint.pt", "size": len(payload)}],
            }
            calls: list[Path] = []

            def download(_asset: dict[str, Any], dest: Path) -> None:
                calls.append(dest)
                dest.write_bytes(payload)

            info = self.mod.sync_checkpoint_from_release(
                repo,
                release,
                download_asset=download,
                log=lambda _line: None,
            )
            self.assertTrue(info["verified"])
            self.assertTrue(info["downloaded"])
            checkpoint = repo / "artifacts" / "checkpoint.pt"
            sidecar = repo / "artifacts" / "checkpoint.pt.sha256"
            self.assertEqual(checkpoint.read_bytes(), payload)
            self.assertEqual(sidecar.read_bytes(), f"{digest}  checkpoint.pt\n".encode("ascii"))
            self.assertEqual(info["sidecar_path"], str(sidecar))
            self.assertEqual(len(calls), 1)

            # Existing verified model (without sidecar) repairs/persists sidecar on normal sync.
            sidecar.unlink()
            info2 = self.mod.sync_checkpoint_from_release(
                repo,
                release,
                download_asset=lambda _a, _d: (_ for _ in ()).throw(
                    AssertionError("must not download")
                ),
                log=lambda _line: None,
            )
            self.assertTrue(info2["verified"])
            self.assertFalse(info2["downloaded"])
            self.assertEqual(sidecar.read_bytes(), f"{digest}  checkpoint.pt\n".encode("ascii"))

            # Dry-run/check-only never mutate or create sidecars.
            sidecar.unlink()
            info3 = self.mod.sync_checkpoint_from_release(
                repo,
                release,
                check_only=True,
                download_asset=lambda _a, _d: None,
                log=lambda _line: None,
            )
            self.assertTrue(info3["verified"])
            self.assertFalse(sidecar.exists())
            info4 = self.mod.sync_checkpoint_from_release(
                repo,
                release,
                dry_run=True,
                download_asset=lambda _a, _d: None,
                log=lambda _line: None,
            )
            self.assertTrue(info4["verified"])
            self.assertFalse(sidecar.exists())



if __name__ == "__main__":
    unittest.main()
