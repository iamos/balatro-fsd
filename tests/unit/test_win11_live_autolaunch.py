"""CPU-only tests for Windows 11 background auto-sync/launch + HUD Lua hook."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import socket
import tempfile
import unittest
from pathlib import Path

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime in non-venv environments
    LuaRuntime = None  # type: ignore[assignment,misc]

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER_PATH = ROOT / "scripts" / "win11" / "sync_and_launch_live.ps1"
INSTALL_HUD_PATH = ROOT / "scripts" / "win11" / "install_hud_mod.ps1"
SETUP_ZERO_SHELL_PATH = ROOT / "scripts" / "win11" / "setup_zero_shell.py"
INSTALL_PS1_PATH = ROOT / "scripts" / "win11" / "install.ps1"
LUA_PATH = ROOT / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
HUD_JSON_PATH = ROOT / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.json"
README_PATH = ROOT / "README.md"
ADAPTER_DOC_PATH = ROOT / "docs" / "WINDOWS11_BALATROBOT_ADAPTER.md"

MOD_DIR = r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD"
CONFIG_PATH = MOD_DIR + r"\fsd_hud_config.json"
META_PATH = MOD_DIR + r"\fsd_repo_root.txt"
HUD_LOG_PATH = MOD_DIR + r"\fsd_hud_launch.log"
REPO_A = "C:/repo/balatro-fsd"
REPO_B = "C:/repo/env-repo"
REPO_META = "D:/repos/balatro-fsd"
SCRIPT_REL = r"scripts\win11\sync_and_launch_live.ps1"


def _win_path(path: str) -> str:
    out = path.replace("/", "\\")
    while len(out) > 3 and out.endswith("\\"):
        out = out[:-1]
    return out


def _script_path(repo: str) -> str:
    return _win_path(repo) + "\\" + SCRIPT_REL


def _extract_ps_function(text: str, name: str) -> str:
    """Return the full body of a unique PowerShell top-level function (brace-balanced)."""
    matches = list(re.finditer(rf"(?m)^function\s+{re.escape(name)}\s*\{{", text))
    if not matches:
        raise AssertionError(f"PowerShell function not found: {name}")
    if len(matches) > 1:
        raise AssertionError(
            f"Duplicate PowerShell top-level function definitions: {name} ({len(matches)})"
        )
    match = matches[0]
    start = match.start()
    brace_start = text.index("{", match.start())
    depth = 0
    i = brace_start
    in_single = False
    in_double = False
    in_block_comment = False
    in_line_comment = False
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "#" and nxt == ">":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_single:
            if ch == "'":
                if nxt == "'":
                    i += 2
                    continue
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "`":
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "#":
            in_line_comment = True
            i += 1
            continue
        if ch == "<" and nxt == "#":
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1
    raise AssertionError(f"Unbalanced braces in PowerShell function: {name}")


def _ps_main(text: str) -> str:
    marker = "$script:RepoRoot = Resolve-RepoRoot -Explicit $RepoRoot"
    return text[text.index(marker) :]


def _extract_ps_block(text: str, start_marker: str) -> str:
    """Extract a brace-balanced block beginning at *start_marker*."""
    start = text.index(start_marker)
    brace_start = text.index("{", start)
    depth = 0
    i = brace_start
    in_single = False
    in_double = False
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if in_single:
            if ch == "'":
                if nxt == "'":
                    i += 2
                    continue
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "`":
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1
    raise AssertionError(f"Unbalanced braces at marker: {start_marker}")


def _assert_ps_delimiters_balanced(text: str) -> None:
    """Static sanity check for quotes/comments/bracket nesting in the script."""
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    i = 0
    in_single = False
    in_double = False
    in_block_comment = False
    in_line_comment = False
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "#" and nxt == ">":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_single:
            if ch == "'":
                if nxt == "'":
                    i += 2
                    continue
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "`":
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "#":
            in_line_comment = True
            i += 1
            continue
        if ch == "<" and nxt == "#":
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != pairs[ch]:
                raise AssertionError(f"Unmatched PowerShell delimiter {ch!r}")
            stack.pop()
        i += 1
    if in_single or in_double or in_block_comment:
        raise AssertionError("Unterminated PowerShell string/comment")
    if stack:
        raise AssertionError(f"Unclosed PowerShell delimiters: {stack}")


def _lua_static_syntax_check(source: str) -> None:
    """Lightweight Lua structural validation (strings/comments stripped)."""
    tokens: list[str] = []
    i = 0
    length = len(source)
    while i < length:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < length else ""
        if ch == "-" and nxt == "-":
            # line or long comment
            if i + 3 < length and source[i + 2 : i + 4] == "[[":
                end = source.find("]]", i + 4)
                if end < 0:
                    raise AssertionError("Unterminated Lua long comment")
                i = end + 2
                continue
            end = source.find("\n", i + 2)
            i = length if end < 0 else end + 1
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < length:
                cur = source[i]
                if cur == "\\":
                    i += 2
                    continue
                if cur == quote:
                    i += 1
                    break
                if cur == "\n":
                    raise AssertionError("Unterminated Lua string literal")
                i += 1
            else:
                raise AssertionError("Unterminated Lua string literal")
            continue
        if ch == "[" and nxt == "[":
            end = source.find("]]", i + 2)
            if end < 0:
                raise AssertionError("Unterminated Lua long string")
            i = end + 2
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < length and (source[j].isalnum() or source[j] == "_"):
                j += 1
            tokens.append(source[i:j])
            i = j
            continue
        if ch in "()[]{}":
            tokens.append(ch)
        i += 1

    # Check bracket matching outside strings/comments.
    bracket_stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for token in tokens:
        if token in "([{":
            bracket_stack.append(token)
        elif token in ")]}":
            if not bracket_stack or bracket_stack[-1] != pairs[token]:
                raise AssertionError(f"Unmatched Lua delimiter: {token}")
            bracket_stack.pop()
    if bracket_stack:
        raise AssertionError(f"Unclosed Lua delimiters: {bracket_stack}")

    # Check block keyword balance (ignoring 'local' prefix etc.).
    openers = {"function", "if", "for", "while"}
    depth = 0
    for token in tokens:
        if token in openers:
            depth += 1
        elif token == "do":
            # 'for ... do' / 'while ... do' already counted by opener; skip.
            pass
        elif token == "repeat":
            depth += 1
        elif token == "end":
            depth -= 1
        elif token == "until":
            depth -= 1
        if depth < 0:
            raise AssertionError("Extra Lua 'end'/'until'")
    if depth != 0:
        raise AssertionError(f"Unbalanced Lua blocks: depth={depth}")


def _load_setup_zero_shell():
    spec = importlib.util.spec_from_file_location("setup_zero_shell_test", SETUP_ZERO_SHELL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_hud_lua(
    *,
    env_vars: dict[str, str] | None = None,
    files: dict[str, str] | None = None,
    windows: bool = True,
) -> dict:
    """Execute BalatroFSD_HUD.lua in a mocked Lupa environment."""
    if LuaRuntime is None:
        raise unittest.SkipTest("lupa Lua runtime not available")
    source = LUA_PATH.read_text(encoding="utf-8")
    lua = LuaRuntime(unpack_returned_tuples=True)
    lua.globals().MOCK_ENV = lua.table_from(dict(env_vars or {}))
    lua.globals().MOCK_FILES = lua.table_from(dict(files or {}))
    lua.globals().MOCK_WINDOWS = bool(windows)
    lua.execute(
        r"""
local real_os = os
MOCK_LAUNCHES = {}
MOCK_LOGS = {}
local files = {}
for k, v in pairs(MOCK_FILES) do
  files[k] = v
end
local function make_file(path)
  return {
    read = function(self, fmt)
      local data = files[path] or ""
      if fmt == "*l" then
        local line = data:match("^([^\r\n]*)")
        if line == nil then return nil end
        local rest = data:sub(#line + 1)
        rest = rest:gsub("^[\r\n]+", "")
        files[path] = rest
        return line
      end
      files[path] = ""
      return data
    end,
    write = function(self, s)
      local arr = MOCK_LOGS[path]
      if not arr then
        arr = {}
        MOCK_LOGS[path] = arr
      end
      arr[#arr + 1] = tostring(s)
    end,
    close = function(self) end,
  }
end
os = {
  time = real_os.time,
  rename = real_os.rename,
  remove = real_os.remove,
  date = real_os.date,
  difftime = real_os.difftime,
  getenv = function(name)
    local v = MOCK_ENV[name]
    if v == nil then return nil end
    return v
  end,
  execute = function(cmd)
    MOCK_LAUNCHES[#MOCK_LAUNCHES + 1] = cmd
    return 0
  end,
}
io = {
  open = function(path, mode)
    if mode == "ab" or mode == "wb" then
      return make_file(path)
    end
    if files[path] ~= nil then
      return make_file(path)
    end
    return nil
  end,
}
package = { config = (MOCK_WINDOWS and "\\") or "/" }
love = nil
SMODS = nil
"""
    )
    lua.execute(source)
    launches_table = lua.globals().MOCK_LAUNCHES
    launches = [str(launches_table[i]) for i in range(1, len(launches_table) + 1)]
    logs: dict[str, str] = {}
    logs_table = lua.globals().MOCK_LOGS
    for key in logs_table.keys():
        entries = logs_table[key]
        logs[str(key)] = "".join(str(entries[i]) for i in range(1, len(entries) + 1))
    hud = lua.globals().BalatroFSD_HUD
    return {
        "lua": lua,
        "hud": hud,
        "launches": launches,
        "logs": logs,
    }


class Win11LiveAutolaunchLauncherTest(unittest.TestCase):
    def setUp(self) -> None:
        self.text = LAUNCHER_PATH.read_text(encoding="utf-8")

    def test_launcher_structure_and_powershell_delimiters(self) -> None:
        _assert_ps_delimiters_balanced(self.text)
        self.assertIn("#requires -Version 5.1", self.text)
        self.assertIn("[switch]$DryRun", self.text)
        self.assertIn('[string]$Remote = "origin"', self.text)
        self.assertIn('[string]$Branch = "main"', self.text)
        self.assertIn('[ValidateSet("auto", "cpu", "cuda")]', self.text)
        self.assertIn('[string]$Device = "cuda"', self.text)
        for func in (
            "Write-LiveLog",
            "Resolve-RepoRoot",
            "Resolve-HudDir",
            "Acquire-LauncherLock",
            "Release-LauncherLock",
            "Sync-GitRepository",
            "Get-LatestReleasePlan",
            "Resolve-NewestLocalCheckpoint",
            "Sync-ReleaseCheckpoint",
            "Get-CratesTreeHash",
            "Read-CratesStamp",
            "Get-NativeRebuildDecision",
            "Invoke-ConditionalNativeRebuild",
            "Build-AgentArguments",
            "Format-AgentCommand",
        ):
            self.assertIn(f"function {func}", self.text)

    def test_dry_run_plan_prints_all_sections_and_guards_side_effects(self) -> None:
        main = _ps_main(self.text)
        dry_block = _extract_ps_block(main, "if ($script:DryRun) {")
        for needle in (
            "repo root:",
            "lock status:",
            "Get-LatestReleasePlan",
            "resolved checkpoint:",
            "native rebuild:",
            "needed",
            "skipped",
            "agent command:",
            "dry-run complete",
            "exit 0",
        ):
            self.assertIn(needle, dry_block, needle)
        for forbidden in (
            "Acquire-LauncherLock",
            "Sync-GitRepository",
            "Sync-ReleaseCheckpoint",
            "Start-Process",
            "Invoke-ConditionalNativeRebuild -Repo",
        ):
            if forbidden == "Invoke-ConditionalNativeRebuild -Repo":
                # Guarded helper call is allowed for printing the rebuild plan; it returns early.
                self.assertIn(
                    "if ($script:DryRun)",
                    _extract_ps_function(self.text, "Invoke-ConditionalNativeRebuild"),
                )
                continue
            self.assertNotIn(forbidden, dry_block, forbidden)

        # Each helper must guard its own side effects under DryRun.
        write_log = _extract_ps_function(self.text, "Write-LiveLog")
        self.assertLess(write_log.index("if ($script:DryRun)"), write_log.index("AppendAllText"))
        git_fn = _extract_ps_function(self.text, "Sync-GitRepository")
        self.assertLess(git_fn.index("if ($script:DryRun)"), git_fn.index("diff --quiet"))
        self.assertLess(git_fn.index("if ($script:DryRun)"), git_fn.index("diff --cached --quiet"))
        release_fn = _extract_ps_function(self.text, "Get-LatestReleasePlan")
        self.assertLess(
            release_fn.index("if ($script:DryRun)"),
            release_fn.index("Invoke-RestMethod"),
        )
        checkpoint_fn = _extract_ps_function(self.text, "Sync-ReleaseCheckpoint")
        self.assertLess(
            checkpoint_fn.index("if ($script:DryRun)"),
            checkpoint_fn.index("Invoke-GitHubReleaseAssetDownload"),
        )
        rebuild_fn = _extract_ps_function(self.text, "Invoke-ConditionalNativeRebuild")
        self.assertLess(rebuild_fn.index("if ($script:DryRun)"), rebuild_fn.index("& cargo build"))
        self.assertIn(
            "dry-run complete; no network, build, lock, or launch actions performed", main
        )

    def test_repo_root_and_hud_dir_resolution(self) -> None:
        repo_fn = _extract_ps_function(self.text, "Resolve-RepoRoot")
        self.assertIn("[string]$Explicit", repo_fn)
        self.assertIn("BALATRO_FSD_REPO", repo_fn)
        self.assertIn("BALATRO_FSD_REPO_DIR", repo_fn)
        self.assertIn("$PSScriptRoot", repo_fn)
        self.assertIn("Split-Path -Parent (Split-Path -Parent $scriptDir)", repo_fn)
        self.assertLess(repo_fn.index("BALATRO_FSD_REPO"), repo_fn.index("$PSScriptRoot"))

        hud_fn = _extract_ps_function(self.text, "Resolve-HudDir")
        self.assertIn("BALATRO_FSD_HUD_DIR", hud_fn)
        self.assertIn("APPDATA", hud_fn)
        self.assertIn(r"Balatro\Mods\BalatroFSD_HUD", hud_fn)

        main = _ps_main(self.text)
        self.assertIn("$script:RepoRoot = Resolve-RepoRoot -Explicit $RepoRoot", main)
        self.assertIn(
            '$script:LogFile = Join-Path $script:ArtifactsDir "live_autolaunch.log"', main
        )
        self.assertIn(
            '$script:LockPath = Join-Path $script:ArtifactsDir "live_autolaunch.lock"', main
        )

    def test_release_lookup_download_tmp_atomic_rename_and_offline_fallback(self) -> None:
        release_fn = _extract_ps_function(self.text, "Get-LatestReleasePlan")
        self.assertIn("Get-GitHubRepoSlug", release_fn)
        self.assertIn("Invoke-RestMethod", release_fn)
        self.assertIn("/releases/latest", release_fn)
        self.assertIn("/releases/tags/", release_fn)
        self.assertIn("Get-GitHubApiHeaders", release_fn)
        self.assertIn("tag_name", release_fn)
        self.assertIn("Test-SafeGitHubApiUrl", release_fn)
        self.assertIn("Test-SafeReleaseTag", release_fn)
        self.assertIn("Test-SafeAssetName", release_fn)
        self.assertIn("browser_download_url", release_fn)
        self.assertIn("digest", release_fn.lower())
        self.assertIn("size", release_fn.lower())
        self.assertIn('EndsWith(".pt")', release_fn)
        self.assertIn("return $null", release_fn)
        self.assertIn("falling back to newest local .pt", release_fn)
        self.assertIn("Test-OfflineOrRateLimitError", release_fn)
        self.assertIn("Write-UpdateFallbackNotice", release_fn)
        self.assertLess(
            release_fn.index("Get-GitHubRepoSlug"),
            release_fn.index("Invoke-RestMethod"),
        )
        # gh CLI is no longer required anywhere in the launcher.
        self.assertNotIn("gh release", self.text)
        self.assertNotIn("Get-Command gh", self.text)

        helpers = (
            "Get-GitHubRepoSlug",
            "Get-GitHubApiHeaders",
            "Test-SafeGitHubApiUrl",
            "Test-SafeGitHubDownloadUrl",
            "Resolve-ReleaseAssetDownloadUrl",
            "Invoke-GitHubReleaseAssetDownload",
            "Test-OfflineOrRateLimitError",
            "Write-UpdateFallbackNotice",
            "Write-UpdateStatusNotice",
        )
        for helper in helpers:
            self.assertIn(f"function {helper}", self.text)
        headers_fn = _extract_ps_function(self.text, "Get-GitHubApiHeaders")
        self.assertIn("GH_TOKEN", headers_fn)
        self.assertIn("GITHUB_TOKEN", headers_fn)
        self.assertIn("Authorization", headers_fn)
        self.assertIn("Bearer ", headers_fn)
        slug_fn = _extract_ps_function(self.text, "Get-GitHubRepoSlug")
        self.assertIn("remote get-url", slug_fn)
        self.assertIn("github\\.com", slug_fn)
        notice_fn = _extract_ps_function(self.text, "Write-UpdateStatusNotice")
        self.assertIn("fsd_update_status.json", self.text)
        self.assertIn("win11_fsd_update_v1", notice_fn)
        self.assertIn("seq = ($prevSeq + 1)", notice_fn)
        self.assertIn("updated_at", notice_fn)
        self.assertIn("ConvertTo-Json -Compress", notice_fn)
        fallback_fn = _extract_ps_function(self.text, "Write-UpdateFallbackNotice")
        self.assertIn("Offline/rate limit; local kept - retry or manual", fallback_fn)
        self.assertIn("retry later or check network", fallback_fn)
        download_fn = _extract_ps_function(self.text, "Invoke-GitHubReleaseAssetDownload")
        self.assertIn("Invoke-WebRequest -UseBasicParsing", download_fn)
        self.assertIn("Test-SafeGitHubDownloadUrl", self.text)

        newest_fn = _extract_ps_function(self.text, "Resolve-NewestLocalCheckpoint")
        self.assertIn(
            'Get-ChildItem -LiteralPath $script:ArtifactsDir -File -Filter "*.pt"', newest_fn
        )
        self.assertIn("$_.Length -gt 0", newest_fn)
        self.assertIn("Sort-Object LastWriteTimeUtc, Name", newest_fn)
        self.assertIn("Test-PathUnderRoot", newest_fn)
        self.assertIn("Test-CheckpointFile", newest_fn)

        sync_fn = _extract_ps_function(self.text, "Sync-ReleaseCheckpoint")
        self.assertIn("if ($null -eq $ReleaseInfo)", sync_fn)
        self.assertLess(
            sync_fn.index("if ($null -eq $ReleaseInfo)"),
            sync_fn.index("Resolve-NewestLocalCheckpoint"),
        )
        self.assertIn('Join-Path $script:ArtifactsDir ".tmp"', sync_fn)
        self.assertIn(
            "Invoke-GitHubReleaseAssetDownload -ReleaseInfo $ReleaseInfo -AssetName $shaAsset",
            sync_fn,
        )
        self.assertIn(
            "Invoke-GitHubReleaseAssetDownload -ReleaseInfo $ReleaseInfo -AssetName $asset",
            sync_fn,
        )
        self.assertNotIn("gh release", sync_fn)
        self.assertIn("Test-PathUnderRoot", sync_fn)
        self.assertIn("Test-CheckpointFile", sync_fn)
        self.assertIn("Install-VerifiedCheckpointAtomic", sync_fn)
        self.assertIn("return (Resolve-NewestLocalCheckpoint)", sync_fn)
        self.assertGreaterEqual(sync_fn.count("Resolve-NewestLocalCheckpoint"), 5)
        self.assertNotIn("throw ", sync_fn)
        self.assertLess(
            sync_fn.index(
                "Invoke-GitHubReleaseAssetDownload -ReleaseInfo $ReleaseInfo -AssetName $asset"
            ),
            sync_fn.index("Install-VerifiedCheckpointAtomic"),
        )
        # Skip download when local verified file matches; mismatch/missing downloads.
        self.assertIn(
            "Test-CheckpointFile -Path $final -ExpectedSize $expectedSize "
            "-ExpectedDigest $expectedDigest",
            sync_fn,
        )
        self.assertIn("checkpoint already present locally and SHA-256 verified", sync_fn)
        self.assertIn("existing local checkpoint failed verified size/SHA-256 validation", sync_fn)
        # Download failure/empty branches must fall back without crashing.
        self.assertIn("checkpoint download failed safely", sync_fn)
        for helper in (
            "Test-SafeReleaseTag",
            "Test-SafeAssetName",
            "Test-PathUnderRoot",
            "Test-CheckpointFile",
        ):
            self.assertIn(f"function {helper}", self.text)
        checkpoint_fn = _extract_ps_function(self.text, "Test-CheckpointFile")
        self.assertIn("Get-FileHash -LiteralPath $Path -Algorithm SHA256", checkpoint_fn)
        self.assertIn("$length -le 0", checkpoint_fn)
        self.assertIn("$ExpectedSize", checkpoint_fn)
        self.assertIn("$ExpectedDigest", checkpoint_fn)

    def test_crates_tree_hash_rebuild_gating(self) -> None:
        hash_fn = _extract_ps_function(self.text, "Get-CratesTreeHash")
        self.assertIn('"HEAD:crates"', hash_fn)
        self.assertIn('"HEAD:vendor/jackdaw-balatro/crates"', hash_fn)
        self.assertIn("git -C $Repo rev-parse $tree", hash_fn)
        self.assertIn('$parts -join ":"', hash_fn)
        self.assertIn("[System.Security.Cryptography.SHA256]::Create()", hash_fn)
        self.assertIn("return $null", hash_fn)

        stamp_fn = _extract_ps_function(self.text, "Read-CratesStamp")
        self.assertIn("[System.IO.File]::ReadAllText", stamp_fn)

        decision_fn = _extract_ps_function(self.text, "Get-NativeRebuildDecision")
        self.assertIn('Join-Path $artifactsDir ".native_crates_tree"', decision_fn)
        self.assertIn('"balatro_fsd") "_native.pyd"', decision_fn)
        self.assertIn('Reason = "missing-stamp"', decision_fn)
        self.assertIn('Reason = "crates-changed"', decision_fn)
        self.assertIn('Reason = "native-pyd-missing"', decision_fn)
        self.assertIn('Reason = "unchanged"', decision_fn)
        self.assertIn("Needed = $false", decision_fn)
        self.assertIn("Needed = $true", decision_fn)
        self.assertIn("$stampText -ne $cratesHash", decision_fn)
        self.assertLess(
            decision_fn.index("if ($stampText.Length -eq 0)"),
            decision_fn.index("$stampText -ne $cratesHash"),
        )
        self.assertLess(
            decision_fn.index("$stampText -ne $cratesHash"),
            decision_fn.rindex("if ($nativeMissing)"),
        )

        rebuild_fn = _extract_ps_function(self.text, "Invoke-ConditionalNativeRebuild")
        self.assertIn("if (-not $Decision.Needed)", rebuild_fn)
        self.assertIn("native rebuild skipped (0s)", rebuild_fn)
        self.assertIn(
            "& cargo build --release -p balatro-py --features pyo3/extension-module", rebuild_fn
        )
        self.assertIn(
            'Join-Path (Join-Path (Join-Path $Repo "target") "release") "_native.dll"', rebuild_fn
        )
        self.assertIn('$tmpNative = $Decision.NativePath + ".tmp." + $PID', rebuild_fn)
        self.assertIn("Copy-Item -LiteralPath $builtDll -Destination $tmpNative -Force", rebuild_fn)
        self.assertIn(
            "Move-Item -LiteralPath $tmpNative -Destination $Decision.NativePath -Force", rebuild_fn
        )
        self.assertNotIn(
            "Copy-Item -LiteralPath $builtDll -Destination $Decision.NativePath -Force", rebuild_fn
        )
        self.assertIn("native rebuild failed", rebuild_fn)
        self.assertIn("git-unavailable-native-missing", decision_fn)
        self.assertIn("NativeMissing = $nativeMissing", decision_fn)
        self.assertLess(
            rebuild_fn.index("if (-not $Decision.Needed)"), rebuild_fn.index("if ($script:DryRun)")
        )
        self.assertLess(
            rebuild_fn.index("if ($buildExit -ne 0)"),
            rebuild_fn.index("Copy-Item -LiteralPath $builtDll"),
        )
        self.assertLess(
            rebuild_fn.index("Copy-Item -LiteralPath $builtDll"),
            rebuild_fn.index("Move-Item -LiteralPath $tmpNative -Destination $Decision.NativePath"),
        )
        self.assertLess(
            rebuild_fn.index("Move-Item -LiteralPath $tmpNative -Destination $Decision.NativePath"),
            rebuild_fn.index("Move-Item -LiteralPath $tmpStamp"),
        )
        self.assertIn('$tmpStamp = $Decision.StampPath + ".tmp"', rebuild_fn)
        self.assertIn('SetEnvironmentVariable("PYO3_PYTHON"', rebuild_fn)
        self.assertIn("git unavailable", rebuild_fn.lower())
        self.assertIn("_native.pyd is missing", rebuild_fn)
        main = _ps_main(self.text)
        self.assertIn("native extension missing and rebuild failed; skipping agent launch", main)

    def test_single_instance_lock_and_clean_tree_git_pull_gate(self) -> None:
        acquire_fn = _extract_ps_function(self.text, "Acquire-LauncherLock")
        self.assertIn("[System.IO.FileMode]::CreateNew", acquire_fn)
        self.assertIn("$PID", acquire_fn)
        self.assertIn("sync_and_launch_live.ps1", acquire_fn)
        self.assertIn("Get-LockStatus", acquire_fn)
        self.assertIn('$status.State -eq "active"', acquire_fn)
        self.assertIn("skipping duplicate launch", acquire_fn)
        self.assertIn('$status.State -eq "stale"', acquire_fn)
        self.assertIn("reclaiming stale launcher lock", acquire_fn)
        self.assertIn("Remove-Item -LiteralPath $script:LockPath -Force", acquire_fn)
        self.assertIn("Start-Sleep -Milliseconds 250", acquire_fn)

        release_fn = _extract_ps_function(self.text, "Release-LauncherLock")
        self.assertIn("Get-LockInfo -Path $script:LockPath", release_fn)
        self.assertIn("$info.Pid -eq $PID", release_fn)
        self.assertIn("Remove-Item -LiteralPath $script:LockPath -Force", release_fn)

        alive_fn = _extract_ps_function(self.text, "Test-ProcessAlive")
        self.assertIn("Get-Process -Id $ProcessId", alive_fn)
        self.assertIn("$ProcessId -le 0", alive_fn)

        git_fn = _extract_ps_function(self.text, "Sync-GitRepository")
        self.assertIn("git -C $script:RepoRoot diff --quiet", git_fn)
        self.assertIn("git -C $script:RepoRoot diff --cached --quiet", git_fn)
        self.assertIn("$unstagedExit -eq 1", git_fn)
        self.assertIn("$stagedExit -eq 1", git_fn)
        self.assertIn("tracked local changes present; skipping git pull --ff-only", git_fn)
        self.assertNotIn("status --porcelain", git_fn)
        self.assertNotIn("git status", git_fn)
        self.assertIn("& git -C $script:RepoRoot pull --ff-only $Remote $Branch", git_fn)
        self.assertIn("git pull --ff-only failed", git_fn)
        self.assertIn("continuing with local checkout", git_fn)
        self.assertIn("refused to overwrite conflicting untracked files", git_fn)
        self.assertIn("preserving local files and continuing with local checkout", git_fn)
        self.assertLess(git_fn.index("diff --quiet"), git_fn.index("pull --ff-only"))
        self.assertLess(git_fn.index("diff --cached --quiet"), git_fn.index("pull --ff-only"))

        main = _ps_main(self.text)
        dry_index = main.index("if ($script:DryRun)")
        acquire_index = main.index("$launcherLockAcquired = Acquire-LauncherLock")
        sync_index = main.index("Sync-GitRepository")
        launch_index = main.index("Start-Process @startParams")
        self.assertLess(dry_index, acquire_index)
        self.assertLess(acquire_index, sync_index)
        self.assertLess(sync_index, launch_index)
        self.assertIn("if (-not $launcherLockAcquired)", main)
        self.assertIn("Release-LauncherLock", main)
        self.assertIn("finally {", main)
        self.assertIn("exiting without launch: launcher already active", main)

    def test_agent_command_background_launch_and_logging(self) -> None:
        args_fn = _extract_ps_function(self.text, "Build-AgentArguments")
        for needle in (
            "run_balatrobot_agent.py",
            '"--checkpoint", $Checkpoint',
            '"--device", $DeviceName',
            '"--auto-joker-reorder"',
            '"--mode", "auto"',
            '"--wait-for-server"',
            '"--exit-on-disconnect"',
            '"--hud-dir", $HudDirectory',
            '"--single-instance-lock"',
            "fsd_agent.lock",
            '"--log-file", $agentLog',
            '"live_agent.log"',
        ):
            self.assertIn(needle, args_fn, needle)

        main = _ps_main(self.text)
        self.assertIn('WindowStyle = "Hidden"', main)
        self.assertIn("WorkingDirectory = $script:RepoRoot", main)
        self.assertIn("PassThru = $true", main)
        self.assertIn("$agentProcess.WaitForExit()", main)
        self.assertIn("agent started pid=", main)
        self.assertIn("holding launcher lock until agent exits", main)
        self.assertIn("live_autolaunch.log", main)
        self.assertTrue(main.rstrip().endswith("exit 0"))

    def test_no_pii_or_personal_absolute_paths_in_new_assets(self) -> None:
        files = [
            LAUNCHER_PATH,
            INSTALL_HUD_PATH,
            SETUP_ZERO_SHELL_PATH,
            LUA_PATH,
            HUD_JSON_PATH,
            README_PATH,
            ADAPTER_DOC_PATH,
        ]
        hardcoded_patterns = [
            re.compile(r"/Users/[A-Za-z0-9._-]+"),
            re.compile(r"/home/[A-Za-z0-9._-]+"),
            re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+"),
            re.compile(r"\b7656119\d{10}\b"),
            re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            re.compile(r"github\.com/(?!iamos/)[A-Za-z0-9_.-]+/balatro-fsd"),
            re.compile(r"raw\.githubusercontent\.com/(?!iamos/)[A-Za-z0-9_.-]+/balatro-fsd"),
            re.compile(r"\b[A-Za-z0-9-]+\.local\b"),
        ]
        allowed_ips = {"127.0.0.1", "0.0.0.0"}
        sensitive_literals: set[str] = set()
        for key in ("USER", "USERNAME", "LOGNAME"):
            value = os.environ.get(key, "").strip().lower()
            if len(value) >= 4 and value not in {"root", "runner", "user", "admin", "iamos"}:
                sensitive_literals.add(value)
        hostname = socket.gethostname().strip().lower()
        if len(hostname) >= 6 and hostname not in {"localhost"}:
            sensitive_literals.add(hostname)
        for path in files:
            text = path.read_text(encoding="utf-8")
            lowered = text.lower()
            for pattern in hardcoded_patterns:
                self.assertIsNone(
                    pattern.search(text), f"PII pattern {pattern.pattern!r} in {path}"
                )
            for literal in sensitive_literals:
                self.assertNotIn(literal, lowered, f"Personal literal in {path}")
            for ip_match in re.finditer(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text):
                ip = ip_match.group(0)
                octets = [int(part) for part in ip.split(".")]
                if all(octet <= 255 for octet in octets) and ip not in allowed_ips:
                    self.fail(f"Non-loopback IP address {ip} found in {path}")


class Win11HudInstallHookTest(unittest.TestCase):
    def test_setup_zero_shell_writes_repo_meta_and_auto_sync_flag(self) -> None:
        mod = _load_setup_zero_shell()
        cfg = mod.build_hud_config(ROOT)
        self.assertIn("auto_sync_launch", cfg)
        self.assertTrue(cfg["auto_sync_launch"])
        cfg_off = mod.build_hud_config(ROOT, auto_sync_launch=False)
        self.assertFalse(cfg_off["auto_sync_launch"])

        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "BalatroFSD_HUD"
            rc = mod.main(
                [
                    "--repo-dir",
                    str(ROOT),
                    "--target-dir",
                    str(dst),
                    "--no-auto-sync-launch",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(rc, 0)
            written = json.loads((dst / "fsd_hud_config.json").read_text(encoding="utf-8"))
            self.assertEqual(written["repo_dir"], str(ROOT.resolve()))
            self.assertFalse(written["auto_sync_launch"])
            self.assertTrue(written["auto_launch"])
            meta = (dst / "fsd_repo_root.txt").read_text(encoding="utf-8").strip()
            self.assertEqual(meta, str(ROOT.resolve()))

    def test_install_hud_mod_writes_merges_repo_root_config_and_metadata(self) -> None:
        text = INSTALL_HUD_PATH.read_text(encoding="utf-8")
        for needle in (
            "install_hud_mod.ps1",
            "fsd_hud_config.json",
            "fsd_repo_root.txt",
            '"repo_dir"',
            '"auto_sync_launch"',
            '"auto_launch"',
            "ConvertFrom-Json",
            "ConvertTo-Json",
            'Add-Member -NotePropertyName "repo_dir"',
            'Add-Member -NotePropertyName "auto_sync_launch"',
            'Add-Member -NotePropertyName "auto_launch"',
            "sync_and_launch_live.ps1",
            'Copy-Item -Path (Join-Path $SourceDir "*")',
        ):
            self.assertIn(needle, text, needle)
        # Existing config must be merged (not overwritten blindly).
        self.assertIn("Get-Content -LiteralPath $ConfigPath -Raw", text)
        self.assertIn('if ($Config.PSObject.Properties.Name -contains "repo_dir")', text)
        self.assertIn("$Config.repo_dir = $RepoRootWin", text)
        self.assertNotIn("Remove-Item -LiteralPath $ConfigPath", text)

    def test_install_ps1_chain_and_setup_zero_shell_hook(self) -> None:
        install = INSTALL_PS1_PATH.read_text(encoding="utf-8")
        self.assertIn("bootstrap_win11.py", install)
        self.assertIn("git pull --ff-only", install)
        bootstrap = (ROOT / "scripts" / "win11" / "bootstrap_win11.py").read_text(encoding="utf-8")
        self.assertIn("setup_zero_shell.py", bootstrap)
        setup = SETUP_ZERO_SHELL_PATH.read_text(encoding="utf-8")
        self.assertIn("auto_sync_launch", setup)
        self.assertIn("fsd_repo_root.txt", setup)


class Win11HudLuaAutoSyncTest(unittest.TestCase):
    def test_lua_syntax_and_static_hook_contract(self) -> None:
        source = LUA_PATH.read_text(encoding="utf-8")
        _lua_static_syntax_check(source)
        if LuaRuntime is not None:
            lua = LuaRuntime(unpack_returned_tuples=True)
            compile_fn = lua.eval(
                "function(src) local f, err = load(src, 'BalatroFSD_HUD.lua'); return f ~= nil, err end"  # noqa: E501
            )
            ok, err = compile_fn(source)
            self.assertTrue(ok, f"Lua compile error: {err}")

        for needle in (
            'HUD.AUTO_SYNC_SCRIPT_REL = "scripts\\\\win11\\\\sync_and_launch_live.ps1"',
            'HUD.AUTO_SYNC_VBS_FILE = "launch_auto_sync.vbs"',
            'HUD.MANUAL_SYNC_VBS_FILE = "launch_manual_sync.vbs"',
            'HUD.DIRECT_LAUNCH_VBS_FILE = "launch_agent_direct.vbs"',
            'HUD.REPO_META_FILE = "fsd_repo_root.txt"',
            "BALATRO_FSD_REPO",
            "BALATRO_FSD_REPO_DIR",
            "LOCALAPPDATA",
            "fsd_hud_config.json repo_dir",
            "auto_sync_launch == false",
            "auto_launch == false",
            "auto_sync skip: non-Windows environment",
            '"-NoProfile"',
            '"-ExecutionPolicy"',
            '"Bypass"',
            '"-WindowStyle"',
            '"Hidden"',
            "write_detached_wmi_vbs",
            "build_detached_wmi_vbs",
            'Set wmi = GetObject("winmgmts:',
            'wmi.Get("Win32_Process")',
            "startup.ShowWindow = 0",
            "startup.CreateFlags = 1024",
            "startup.EnvironmentVariables = envVars",
            "Set inParams.ProcessStartupInformation = startup",
            "Function BuildEnvVars(shell, srcPath)",
            "HUD._auto_sync_handled and cfg.auto_sync_launch ~= false",
            "auto_launch delegated to sync_and_launch_live.ps1",
            "pcall(maybe_launch_auto_sync)",
        ):
            self.assertIn(needle, source, needle)
        self.assertNotIn("start /b", source)
        self.assertNotIn("shell.Run", source)
        self.assertNotIn("inParams.EnvironmentVariables", source)
        self.assertLess(
            source.index("install_hooks()"), source.rindex("pcall(maybe_launch_auto_sync)")
        )
        # Existing HUD fallback launcher path is preserved (now detached via WMI).
        self.assertIn("wscript.exe //B //Nologo", source)
        self.assertIn("launch_agent.vbs", source)
        self.assertNotIn("/Users/", source)
        self.assertNotIn(r"C:\Users\\", source)

        hud_json = json.loads(HUD_JSON_PATH.read_text(encoding="utf-8"))
        self.assertEqual(hud_json["main_file"], "BalatroFSD_HUD.lua")
        self.assertTrue(hud_json["version"])

    @unittest.skipIf(LuaRuntime is None, "lupa Lua runtime not available")
    def test_lua_default_on_windows_hidden_nonblocking_launch(self) -> None:
        files = {
            CONFIG_PATH: json.dumps({"repo_dir": REPO_A, "auto_launch": True}),
            _script_path(REPO_A): "-- launcher script",
        }
        result = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"}, files=files, windows=True
        )
        self.assertEqual(len(result["launches"]), 1, result)
        cmd = result["launches"][0]
        self.assertTrue(cmd.startswith("wscript.exe //B //Nologo "))
        self.assertIn("launch_auto_sync.vbs", cmd)
        log_text = result["logs"].get(HUD_LOG_PATH, "")
        self.assertIn("auto_sync launch:", log_text)
        self.assertIn("auto_sync target:", log_text)
        self.assertIn(
            "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ",
            log_text,
        )
        self.assertIn(_script_path(REPO_A), log_text)
        self.assertIn('-RepoRoot "C:\\repo\\balatro-fsd"', log_text)
        self.assertIn('-HudDir "C:\\BalatroData\\Roaming\\Balatro\\Mods\\BalatroFSD_HUD"', log_text)
        self.assertIn("auto_sync return=0", log_text)
        helper_path = MOD_DIR + r"\launch_auto_sync.vbs"
        helper_text = result["logs"].get(helper_path, "")
        self.assertIn("Win32_Process", helper_text)
        self.assertIn("ShowWindow = 0", helper_text)
        self.assertIn("inParams.CommandLine", helper_text)
        self.assertNotIn("shell.Run", helper_text)
        self.assertIn("powershell.exe", helper_text)
        self.assertIn(_script_path(REPO_A), helper_text)

        # Calling the exposed hook again must be guarded (no duplicate launch on reload).
        call_again = result["lua"].eval("function() BalatroFSD_HUD.maybe_launch_auto_sync() end")
        call_again()
        launches_table = result["lua"].globals().MOCK_LAUNCHES
        self.assertEqual(len(launches_table), 1)

    @unittest.skipIf(LuaRuntime is None, "lupa Lua runtime not available")
    def test_lua_f10_manual_launch_routes_through_sync_launcher_when_available(self) -> None:
        cfg = {
            "repo_dir": REPO_A,
            "pythonw_exe": "pythonw.exe",
            "checkpoint": "stale-ckpt.pt",
            "url": "http://127.0.0.1:47999",
            "device": "cpu",
            "delay_ms": 750,
            "deck": "BLUE",
            "stake": "GREEN",
            "start_paused": True,
            "auto_log_rotate": False,
            "no_repeat_last_run": True,
            "auto_launch": True,
            "auto_sync_launch": False,
            "state_source": "balatrobot",
            "exporter_port": 47899,
            "auto_restart": True,
            "live_overlap_pimc": False,
        }
        res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={CONFIG_PATH: json.dumps(cfg), _script_path(REPO_A): "-- launcher script"},
            windows=True,
        )
        # Auto-sync opt-out means module load does not launch anything.
        self.assertEqual(res["launches"], [], res)
        res["lua"].eval("function() return BalatroFSD_HUD.launch_agent(true) end")()
        launches_table = res["lua"].globals().MOCK_LAUNCHES
        self.assertEqual(len(launches_table), 1, res)
        cmd = str(launches_table[1])
        self.assertTrue(cmd.startswith("wscript.exe //B //Nologo "))
        self.assertIn("launch_manual_sync.vbs", cmd)
        self.assertNotIn("launch_agent_direct.vbs", cmd)
        logs_table = res["lua"].globals().MOCK_LOGS
        helper_path = MOD_DIR + r"\launch_manual_sync.vbs"
        helper_entries = logs_table[helper_path]
        helper = "".join(str(helper_entries[i]) for i in range(1, len(helper_entries) + 1))
        self.assertIn("Win32_Process", helper)
        self.assertIn("ShowWindow = 0", helper)
        self.assertIn("sync_and_launch_live.ps1", helper)
        self.assertIn(_script_path(REPO_A), helper)
        self.assertIn('-RepoRoot ""C:\\repo\\balatro-fsd""', helper)
        self.assertIn('-HudDir ""C:\\BalatroData\\Roaming\\Balatro\\Mods\\BalatroFSD_HUD""', helper)
        self.assertIn("-SkipServerStart", helper)
        self.assertIn('-StateSource ""balatrobot""', helper)
        self.assertIn("-ExporterPort 47899", helper)
        self.assertIn('-Url ""http://127.0.0.1:47999""', helper)
        self.assertIn("-DelayMs 750", helper)
        self.assertIn('-Deck ""BLUE""', helper)
        self.assertIn('-Stake ""GREEN""', helper)
        self.assertIn('-Device ""cpu""', helper)
        self.assertIn("-StartPaused", helper)
        self.assertIn("-NoAutoLogRotate", helper)
        self.assertIn("-NoRepeatLastRun", helper)
        self.assertIn("-AutoRestart", helper)
        self.assertNotIn("-NoAutoRestart", helper)
        self.assertIn("-NoLiveOverlapPimc", helper)
        # Manual launch delegates latest checkpoint/native/mod sync to launcher;
        # it must not embed the stale cfg.checkpoint or run the agent directly.
        self.assertNotIn("stale-ckpt.pt", helper)
        self.assertNotIn("run_balatrobot_agent.py", helper)
        log_entries = logs_table[HUD_LOG_PATH]
        log_text = "".join(str(log_entries[i]) for i in range(1, len(log_entries) + 1))
        self.assertIn("launch_manual_sync launch:", log_text)
        self.assertIn("launch_manual_sync target:", log_text)
        self.assertIn("launch(manual) delegated to sync_and_launch_live.ps1", log_text)
        self.assertNotIn("launch(manual) fallback", log_text)

    @unittest.skipIf(LuaRuntime is None, "lupa Lua runtime not available")
    def test_lua_auto_sync_forwards_agent_launch_config_fields(self) -> None:
        cfg = {
            "repo_dir": REPO_A,
            "url": "http://127.0.0.1:47997",
            "device": "cpu",
            "delay_ms": 850,
            "deck": "BLUE",
            "stake": "GREEN",
            "start_paused": True,
            "auto_log_rotate": True,
            "no_repeat_last_run": True,
            "auto_launch": True,
            "auto_sync_launch": True,
            "state_source": "exporter",
            "exporter_port": 47832,
            "auto_restart": True,
            "live_overlap_pimc": False,
        }
        res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={CONFIG_PATH: json.dumps(cfg), _script_path(REPO_A): "-- launcher script"},
            windows=True,
        )
        self.assertEqual(len(res["launches"]), 1, res)
        self.assertIn("launch_auto_sync.vbs", res["launches"][0])
        logs_table = res["lua"].globals().MOCK_LOGS
        helper_entries = logs_table[MOD_DIR + r"\launch_auto_sync.vbs"]
        helper = "".join(str(helper_entries[i]) for i in range(1, len(helper_entries) + 1))
        for needle in (
            '-Url ""http://127.0.0.1:47997""',
            "-DelayMs 850",
            '-Deck ""BLUE""',
            '-Stake ""GREEN""',
            '-Device ""cpu""',
            "-StartPaused",
            "-AutoLogRotate",
            "-NoRepeatLastRun",
            "-NoLiveOverlapPimc",
            "-AutoRestart",
        ):
            self.assertIn(needle, helper, needle)
        self.assertNotIn("-NoAutoLogRotate", helper)
        self.assertNotIn("-NoAutoRestart", helper)

    @unittest.skipIf(LuaRuntime is None, "lupa Lua runtime not available")
    def test_lua_f10_manual_launch_falls_back_to_direct_only_without_launcher_script(self) -> None:
        cfg = {
            "repo_dir": REPO_A,
            "pythonw_exe": "pythonw.exe",
            "checkpoint": "fallback-ckpt.pt",
            "url": "http://127.0.0.1:47998",
            "device": "cpu",
            "delay_ms": 650,
            "deck": "BLUE",
            "stake": "GREEN",
            "start_paused": True,
            "auto_log_rotate": False,
            "auto_launch": False,
            "auto_sync_launch": False,
            "state_source": "exporter",
            "exporter_port": 47831,
            "auto_restart": False,
        }
        res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={CONFIG_PATH: json.dumps(cfg)},
            windows=True,
        )
        res["lua"].eval("function() return BalatroFSD_HUD.launch_agent(true) end")()
        launches_table = res["lua"].globals().MOCK_LAUNCHES
        self.assertEqual(len(launches_table), 1, res)
        self.assertIn("launch_agent_direct.vbs", str(launches_table[1]))
        logs_table = res["lua"].globals().MOCK_LOGS
        helper_entries = logs_table[MOD_DIR + r"\launch_agent_direct.vbs"]
        helper = "".join(str(helper_entries[i]) for i in range(1, len(helper_entries) + 1))
        self.assertIn("fallback-ckpt.pt", helper)
        self.assertIn('--url ""http://127.0.0.1:47998""', helper)
        self.assertIn("--delay-ms 650", helper)
        self.assertIn('--deck ""BLUE""', helper)
        self.assertIn('--stake ""GREEN""', helper)
        self.assertIn("--start-paused", helper)
        self.assertIn("--no-auto-log-rotate", helper)
        self.assertIn("--state-source exporter", helper)
        self.assertIn("--exporter-port 47831", helper)
        self.assertIn("--no-auto-restart", helper)
        log_entries = logs_table[HUD_LOG_PATH]
        log_text = "".join(str(log_entries[i]) for i in range(1, len(log_entries) + 1))
        self.assertIn("using direct fallback", log_text)

    @unittest.skipIf(LuaRuntime is None, "lupa Lua runtime not available")
    def test_lua_off_flags_and_default_on_without_config(self) -> None:
        off_files = {
            CONFIG_PATH: json.dumps({"repo_dir": REPO_A, "auto_sync_launch": False}),
            _script_path(REPO_A): "-- launcher script",
        }
        off = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"}, files=off_files, windows=True
        )
        self.assertEqual(off["launches"], [])
        self.assertIn("auto_sync skip: auto_sync_launch=false", off["logs"].get(HUD_LOG_PATH, ""))

        auto_off_files = {
            CONFIG_PATH: json.dumps({"repo_dir": REPO_A, "auto_launch": False}),
            _script_path(REPO_A): "-- launcher script",
        }
        auto_off = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"}, files=auto_off_files, windows=True
        )
        self.assertEqual(auto_off["launches"], [])
        self.assertIn("auto_sync skip: auto_launch=false", auto_off["logs"].get(HUD_LOG_PATH, ""))

        # Missing config defaults to ON and resolves repo via env var.
        env_files = {_script_path(REPO_B): "-- launcher script"}
        env_res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming", "BALATRO_FSD_REPO": REPO_B},
            files=env_files,
            windows=True,
        )
        self.assertEqual(len(env_res["launches"]), 1, env_res)
        self.assertIn("launch_auto_sync.vbs", env_res["launches"][0])
        self.assertIn(_script_path(REPO_B), env_res["logs"].get(HUD_LOG_PATH, ""))

    @unittest.skipIf(LuaRuntime is None, "lupa Lua runtime not available")
    def test_lua_repo_root_precedence_metadata_fallback_and_non_windows_guard(self) -> None:
        # Env var wins over config repo_dir.
        files = {
            CONFIG_PATH: json.dumps({"repo_dir": REPO_A}),
            _script_path(REPO_A): "-- launcher A",
            _script_path(REPO_B): "-- launcher B",
        }
        env_res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming", "BALATRO_FSD_REPO": REPO_B},
            files=files,
            windows=True,
        )
        self.assertEqual(len(env_res["launches"]), 1, env_res)
        env_log = env_res["logs"].get(HUD_LOG_PATH, "")
        self.assertIn(_script_path(REPO_B), env_log)
        self.assertNotIn(_script_path(REPO_A), env_log)

        # Metadata file fallback when config/env repo_dir is absent.
        meta_files = {
            META_PATH: _win_path(REPO_META) + "\r\n",
            _script_path(REPO_META): "-- launcher meta",
        }
        meta_res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"}, files=meta_files, windows=True
        )
        self.assertEqual(len(meta_res["launches"]), 1, meta_res)
        self.assertIn(_script_path(REPO_META), meta_res["logs"].get(HUD_LOG_PATH, ""))

        # Missing launcher script -> safe skip log, no launch.
        missing_res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming", "BALATRO_FSD_REPO": REPO_B},
            files={},
            windows=True,
        )
        self.assertEqual(missing_res["launches"], [])
        self.assertIn("launcher script not found", missing_res["logs"].get(HUD_LOG_PATH, ""))

        # Non-Windows (no APPDATA / linux package.config) -> no launch at all.
        nonwin_files = {
            CONFIG_PATH: json.dumps({"repo_dir": REPO_A}),
            _script_path(REPO_A): "-- launcher A",
            "fsd_hud_launch.log": "",
        }
        nonwin = _run_hud_lua(env_vars={}, files=nonwin_files, windows=False)
        self.assertEqual(nonwin["launches"], [])
        self.assertIn(
            "auto_sync skip: non-Windows environment", nonwin["logs"].get("fsd_hud_launch.log", "")
        )


class Win11DocsTest(unittest.TestCase):
    def test_readme_and_adapter_doc_document_auto_sync_setup_dryrun_and_opt_out(self) -> None:
        readme = README_PATH.read_text(encoding="utf-8")
        doc = ADAPTER_DOC_PATH.read_text(encoding="utf-8")
        for name, text in (("README.md", readme), ("adapter doc", doc)):
            self.assertIn("sync_and_launch_live.ps1", text, name)
            self.assertIn("auto_sync_launch", text, name)
            self.assertIn("live_autolaunch.log", text, name)
            self.assertIn("-DryRun", text, name)
            self.assertIn(".native_crates_tree", text, name)
            self.assertIn("vendor/jackdaw-balatro/crates", text, name)
        self.assertIn("fsd_repo_root.txt", doc)
        self.assertIn("BALATRO_FSD_REPO", doc)
        self.assertIn("offline", doc.lower())
        self.assertIn("fallback", doc.lower())
        self.assertIn("--no-auto-sync-launch", doc)
        for name, text in (("README.md", readme), ("adapter doc", doc)):
            self.assertIn("restart_required", text, name)
            self.assertIn("F10", text, name)
            self.assertIn("sync_and_launch_live.ps1", text, name)
            self.assertIn("cargo", text, name)
            self.assertIn("delay_ms", text, name)
            self.assertIn("auto_log_rotate", text, name)
        # README.md is English while the adapter doc is Korean; match each
        # document's wording for the auto-sync wait and restart guidance.
        self.assertIn("waits up to 30 seconds", readme)
        self.assertIn("Native binary updated - applies on next restart", readme)
        self.assertIn("최대 30초", doc)
        self.assertIn("Balatro 재시작", doc)
        self.assertIn("Native binary updated - applies on next restart", doc)


if __name__ == "__main__":
    unittest.main()
