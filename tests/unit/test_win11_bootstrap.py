"""CPU-only tests for the Windows 11 bootstrap installer and Python helper."""

from __future__ import annotations

import importlib.util
import os
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_PATH = ROOT / "scripts" / "win11" / "bootstrap_win11.py"
INSTALL_PS1_PATH = ROOT / "scripts" / "win11" / "install.ps1"
README_PATH = ROOT / "README.md"
ADAPTER_DOC_PATH = ROOT / "docs" / "WINDOWS11_BALATROBOT_ADAPTER.md"

SHA_A = "a" * 64
SHA_B = "b" * 64
ASSET_NAME = "entity_token_v36a_seg6.pt"


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location("win11_bootstrap_mod", BOOTSTRAP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_release(sha_hex: str, asset_name: str = ASSET_NAME, body: str | None = None) -> dict:
    return {
        "tagName": "v0.0.0-test",
        "body": body if body is not None else f"Checkpoint SHA-256: {sha_hex}",
        "assets": [{"name": asset_name, "size": 16}],
    }


class Win11BootstrapTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_bootstrap()

    def test_parse_sha256_from_release_body_and_sha_asset(self) -> None:
        body = f"- {ASSET_NAME}: {SHA_A}\n- other_checkpoint.pt: {SHA_B}"
        self.assertEqual(self.mod.parse_sha256_from_text(body, ASSET_NAME), SHA_A)
        self.assertEqual(self.mod.parse_sha256_from_text(body, "other_checkpoint.pt"), SHA_B)
        self.assertEqual(self.mod.parse_sha256_from_text(f"SHA-256: {SHA_B}"), SHA_B)
        sha_asset_text = f"{SHA_A}  {ASSET_NAME}\n"
        self.assertEqual(self.mod.parse_sha256_from_text(sha_asset_text, ASSET_NAME), SHA_A)
        self.assertIsNone(self.mod.parse_sha256_from_text(f"{SHA_A} {SHA_B}", "unknown.pt"))
        self.assertIsNone(self.mod.parse_sha256_from_text("no digest here"))

    def test_local_sha_match_skips_download(self) -> None:
        import hashlib

        payload = b"verified-checkpoint-payload"
        expected = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            artifacts = repo / "artifacts"
            artifacts.mkdir()
            checkpoint = artifacts / ASSET_NAME
            checkpoint.write_bytes(payload)
            calls: list[tuple[dict, Path]] = []
            logs: list[str] = []
            info = self.mod.sync_checkpoint_from_release(
                repo,
                _make_release(expected),
                download_asset=lambda asset, dest: calls.append((asset, dest)),
                log=logs.append,
            )
            self.assertTrue(info["verified"])
            self.assertTrue(info["skipped"])
            self.assertFalse(info["downloaded"])
            self.assertEqual(info["expected_sha256"], expected)
            self.assertEqual(info["local_sha256"], expected)
            self.assertEqual(calls, [])
            self.assertTrue(any("skipping download" in line for line in logs))

    def test_mismatch_triggers_download_and_reverify(self) -> None:
        good_payload = b"replacement-good-checkpoint"
        import hashlib

        expected = hashlib.sha256(good_payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            artifacts = repo / "artifacts"
            artifacts.mkdir()
            checkpoint = artifacts / ASSET_NAME
            checkpoint.write_bytes(b"stale-local-copy")
            calls: list[Path] = []
            logs: list[str] = []

            def _download(_asset: dict, dest: Path) -> None:
                calls.append(dest)
                dest.write_bytes(good_payload)

            info = self.mod.sync_checkpoint_from_release(
                repo,
                _make_release(expected),
                download_asset=_download,
                log=logs.append,
            )
            self.assertTrue(info["verified"])
            self.assertTrue(info["downloaded"])
            self.assertFalse(info["skipped"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(checkpoint.read_bytes(), good_payload)
            self.assertFalse(checkpoint.with_name(checkpoint.name + ".part").exists())

    def test_missing_local_checkpoint_downloads_and_verifies(self) -> None:
        good_payload = b"fresh-checkpoint"
        import hashlib

        expected = hashlib.sha256(good_payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            calls: list[Path] = []

            def _download(_asset: dict, dest: Path) -> None:
                calls.append(dest)
                dest.write_bytes(good_payload)

            info = self.mod.sync_checkpoint_from_release(
                repo,
                _make_release(expected),
                download_asset=_download,
                log=lambda _line: None,
            )
            self.assertEqual(info["local_sha256"], expected)
            self.assertTrue(info["downloaded"])
            self.assertTrue(info["verified"])
            self.assertEqual(len(calls), 1)
            self.assertEqual((repo / "artifacts" / ASSET_NAME).read_bytes(), good_payload)

    def test_sha256_asset_is_used_when_release_body_has_no_hash(self) -> None:
        payload = b"sha-asset-checkpoint"
        import hashlib

        expected = hashlib.sha256(payload).hexdigest()
        release = {
            "tagName": "v0.0.0-test",
            "body": "See attached checksum asset.",
            "assets": [
                {"name": ASSET_NAME, "size": len(payload)},
                {"name": f"{ASSET_NAME}.sha256", "size": 80},
            ],
        }
        fetched: list[str] = []

        def _fetch_text(name: str) -> str:
            fetched.append(name)
            return f"{expected}  {ASSET_NAME}\n"

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            artifacts = repo / "artifacts"
            artifacts.mkdir()
            (artifacts / ASSET_NAME).write_bytes(payload)
            calls: list[dict] = []
            info = self.mod.sync_checkpoint_from_release(
                repo,
                release,
                download_asset=lambda asset, _dest: calls.append(asset),
                fetch_asset_text=_fetch_text,
                log=lambda _line: None,
            )
            self.assertTrue(info["verified"])
            self.assertFalse(info["downloaded"])
            self.assertEqual(calls, [])
            self.assertEqual(fetched, [f"{ASSET_NAME}.sha256"])
            self.assertEqual(info["expected_sha256"], expected)

    def test_corrupted_download_raises_and_preserves_existing_file(self) -> None:
        good_payload = b"expected-good-payload"
        import hashlib

        expected = hashlib.sha256(good_payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            artifacts = repo / "artifacts"
            artifacts.mkdir()
            checkpoint = artifacts / ASSET_NAME
            original = b"original-mismatched-local"
            checkpoint.write_bytes(original)
            calls: list[Path] = []

            def _corrupt_download(_asset: dict, dest: Path) -> None:
                calls.append(dest)
                dest.write_bytes(b"corrupted-download")

            with self.assertRaises(self.mod.ChecksumMismatchError):
                self.mod.sync_checkpoint_from_release(
                    repo,
                    _make_release(expected),
                    download_asset=_corrupt_download,
                    log=lambda _line: None,
                )
            self.assertEqual(len(calls), 1)
            self.assertEqual(checkpoint.read_bytes(), original)
            self.assertFalse(checkpoint.with_name(checkpoint.name + ".part").exists())

    def test_corrupted_download_leaves_no_checkpoint_when_initially_missing(self) -> None:
        expected = "c" * 64
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)

            with self.assertRaises(self.mod.ChecksumMismatchError):
                self.mod.sync_checkpoint_from_release(
                    repo,
                    _make_release(expected),
                    download_asset=lambda _asset, dest: dest.write_bytes(b"corrupt"),
                    log=lambda _line: None,
                )
            checkpoint = repo / "artifacts" / ASSET_NAME
            self.assertFalse(checkpoint.exists())
            self.assertFalse(checkpoint.with_name(checkpoint.name + ".part").exists())

    def test_missing_expected_sha_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                self.mod.sync_checkpoint_from_release(
                    Path(tmp),
                    _make_release(SHA_A, body="No checksum in this release body."),
                    download_asset=lambda _asset, _dest: None,
                    log=lambda _line: None,
                )

    def test_dry_run_and_check_only_modes_do_not_mutate_and_report_missing_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            env = os.environ.copy()
            env["PATH"] = ""
            env["CUDA_VISIBLE_DEVICES"] = ""
            dry = subprocess.run(
                [sys.executable, str(BOOTSTRAP_PATH), "--repo-dir", str(repo), "--dry-run"],
                capture_output=True,
                text=True,
                env=env,
                timeout=60,
                check=False,
            )
            self.assertEqual(dry.returncode, 0, dry.stdout + dry.stderr)
            output = dry.stdout + dry.stderr
            self.assertIn("[dry-run]", output)
            self.assertIn("uv: missing", output)
            self.assertIn("would run: uv venv --python 3.14", output)
            self.assertIn("PYO3_PYTHON=", output)
            self.assertIn("would query GitHub Release", output)
            self.assertFalse((repo / ".venv").exists())
            self.assertFalse((repo / "src").exists())
            self.assertFalse((repo / "artifacts").exists())

            check = subprocess.run(
                [sys.executable, str(BOOTSTRAP_PATH), "--repo-dir", str(repo), "--check-only"],
                capture_output=True,
                text=True,
                env=env,
                timeout=60,
                check=False,
            )
            self.assertEqual(check.returncode, 1, check.stdout + check.stderr)
            self.assertIn("[check]", check.stdout)
            self.assertIn("venv python: missing", check.stdout)
            self.assertIn("native extension:", check.stdout)
            self.assertIn("setup_zero_shell:", check.stdout)
            self.assertFalse((repo / ".venv").exists())
            self.assertFalse((repo / "src").exists())
            self.assertEqual(list(repo.iterdir()), [])

    def test_tool_report_lists_missing_tools(self) -> None:
        logs: list[str] = []
        missing = self.mod.print_tool_report(
            {"git": "/usr/bin/git", "uv": None, "cargo": None, "gh": None},
            log=logs.append,
        )
        self.assertEqual(missing, ["uv", "cargo", "gh"])
        self.assertTrue(any("git: found" in line for line in logs))
        self.assertTrue(any("uv: missing" in line for line in logs))

    def test_detect_torch_backend_uses_nvidia_smi_and_cpu_fallback(self) -> None:
        class _Result:
            def __init__(self, returncode: int, stdout: str) -> None:
                self.returncode = returncode
                self.stdout = stdout

        cuda, cuda_index = self.mod.detect_torch_backend(
            which=lambda name: "/fake/nvidia-smi" if name == "nvidia-smi" else None,
            runner=lambda *_args, **_kwargs: _Result(0, "GPU 0: fake\n"),
        )
        self.assertEqual(cuda, "cuda")
        self.assertIn("download.pytorch.org/whl/cu", cuda_index)

        cpu, cpu_index = self.mod.detect_torch_backend(
            which=lambda _name: None,
            runner=lambda *_args, **_kwargs: _Result(1, ""),
        )
        self.assertEqual(cpu, "cpu")
        self.assertEqual(cpu_index, self.mod.CPU_INDEX_URL)

    def test_native_build_is_idempotent_and_rebuild_switch_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            native_path = repo / "src" / "balatro_fsd" / "_native.pyd"
            native_path.parent.mkdir(parents=True)
            native_path.write_bytes(b"existing-native")
            logs: list[str] = []

            def _fail_runner(*_args, **_kwargs):
                raise AssertionError("runner must not be called when _native.pyd already exists")

            info = self.mod.bootstrap_native(
                repo,
                "venv-python",
                log=logs.append,
                runner=_fail_runner,
                which=lambda _name: "/fake/cargo",
            )
            self.assertTrue(info["skipped"])
            self.assertFalse(info["built"])
            self.assertTrue(any("Already present" in line for line in logs))

            logs.clear()
            rebuild_info = self.mod.bootstrap_native(
                repo,
                "venv-python",
                rebuild_native=True,
                dry_run=True,
                log=logs.append,
            )
            self.assertTrue(rebuild_info["dry_run"])
            self.assertTrue(any("PYO3_PYTHON=venv-python" in line for line in logs))
            self.assertTrue(any("target" in line and "*.dll" in line for line in logs))

    def test_install_ps1_static_contract_and_idempotent_guards(self) -> None:
        text = INSTALL_PS1_PATH.read_text(encoding="utf-8")
        required_substrings = [
            "Set-StrictMode -Version Latest",
            '$ErrorActionPreference = "Stop"',
            "[switch]$DryRun",
            "[string]$Repo",
            "[string]$InstallDir",
            "[string]$ReleaseTag",
            "[switch]$SkipMods",
            "[switch]$RebuildNative",
            "winget install --id",
            'if (-not (Test-ToolAvailable "git"))',
            'if (-not (Test-ToolAvailable "uv"))',
            'if ((-not (Test-ToolAvailable "cargo")) -or (-not (Test-ToolAvailable "rustc")))',
            'Write-Step "gh optional',
            "HKCU:\\Software\\Valve\\Steam",
            "libraryfolders.vdf",
            "C:\\Program Files (x86)\\Steam\\steamapps\\common\\Balatro",
            "winmm.dll",
            "https://github.com/ethangreen-dev/lovely-injector/releases",
            "https://github.com/Steamodded/smods",
            "https://github.com/coder/balatrobot",
            "balatrobot.lua",
            "if ($lovelyTarget -and (Test-Path -LiteralPath $lovelyTarget))",
            "if (Test-Path -LiteralPath $smodsDir)",
            "if (Test-Path -LiteralPath $balatrobotLua)",
            "git pull --ff-only",
            "git clone",
            "bootstrap_win11.py",
        ]
        for needle in required_substrings:
            self.assertIn(needle, text)
        self.assertNotIn('Install-WingetPackage -Id "GitHub.cli"', text)

    def test_install_ps1_steamodded_subdir_detection_and_windowsapps_python_guard(self) -> None:
        text = INSTALL_PS1_PATH.read_text(encoding="utf-8")

        # Fix 1: detect Steamodded/smods* installs in immediate Mods subdirectories.
        self.assertIn("function Find-ExistingSteamodded", text)
        self.assertIn("smods.lua", text)
        self.assertIn("Get-ChildItem -LiteralPath $ModsDir -Directory", text)
        self.assertIn("'(?i)^(smods|steamodded)'", text)
        self.assertIn("Find-ExistingSteamodded -ModsDir $modsDir", text)
        self.assertIn("Steamodded already present (skip)", text)
        self.assertIn('if ($existingSmods)', text)

        # Fix 2: never select the Microsoft Store WindowsApps python stub.
        self.assertIn("function Test-WindowsAppsPython", text)
        self.assertIn("function Find-NonWindowsAppsPython", text)
        helper_start = text.index("function Find-NonWindowsAppsPython")
        helper_end = text.index("function Invoke-BootstrapPython", helper_start)
        helper = text[helper_start:helper_end]
        self.assertIn("Test-WindowsAppsPython -Path $path", helper)
        self.assertIn('Name = "python"', helper)
        self.assertIn('Name = "py"', helper)
        self.assertIn('Prefix = @("-3")', helper)

        invoke_start = text.index("function Invoke-BootstrapPython")
        invoke_end = text.index('Write-Step "balatro-fsd Windows 11 bootstrap', invoke_start)
        invoke_body = text[invoke_start:invoke_end]
        self.assertIn(".venv\\Scripts\\python.exe", invoke_body)
        self.assertIn('@("run", "--no-project", "--python", "3.14", "python")', invoke_body)
        self.assertIn("Find-NonWindowsAppsPython", invoke_body)
        self.assertIn('$bootstrapArgs += "--dry-run"', invoke_body)
        self.assertIn("delegating to bootstrap_win11.py --dry-run", invoke_body)
        self.assertIn("WindowsApps Store stub", invoke_body)
        resolution = invoke_body[invoke_body.index("$venvPython = Join-Path"):]
        self.assertLess(
            resolution.index(".venv\\Scripts\\python.exe"),
            resolution.index("--no-project"),
        )
        self.assertLess(
            resolution.index("--no-project"),
            resolution.index("Find-NonWindowsAppsPython"),
        )

    def test_install_ps1_mod_compare_detects_changed_lua_same_manifest_version(self) -> None:
        from tests.unit.test_win11_live_autolaunch import _extract_ps_block, _extract_ps_function

        text = INSTALL_PS1_PATH.read_text(encoding="utf-8")
        file_cmp = _extract_ps_function(text, "Test-FsdModFileContentEqual")
        self.assertIn("Get-Item -LiteralPath $SourcePath", file_cmp)
        self.assertIn("Get-Item -LiteralPath $TargetPath", file_cmp)
        self.assertIn("$srcInfo.Length -ne $dstInfo.Length", file_cmp)
        self.assertIn("Get-FileHash -LiteralPath $SourcePath -Algorithm SHA256", file_cmp)
        self.assertIn("Get-FileHash -LiteralPath $TargetPath -Algorithm SHA256", file_cmp)
        dir_cmp = _extract_ps_function(text, "Test-FsdModDirectoryUpToDate")
        self.assertIn("Get-ChildItem -LiteralPath $sourceRoot -Recurse -File", dir_cmp)
        self.assertIn("$sourceFile.FullName.Substring($sourceRoot.Length)", dir_cmp)
        self.assertIn("Join-Path $targetRoot $relPath", dir_cmp)
        self.assertIn(
            "Test-FsdModFileContentEqual -SourcePath $sourceFile.FullName -TargetPath $targetFile",
            dir_cmp,
        )
        self.assertIn(
            "if (-not (Test-Path -LiteralPath (Join-Path $TargetDir $MainFile))) { return $false }",
            dir_cmp,
        )
        mod_fn = _extract_ps_function(text, "Install-FsdModDirectory")
        self.assertIn("Read-ModManifest -Path (Join-Path $sourceDir $ManifestName)", mod_fn)
        self.assertIn("Read-ModManifest -Path $targetManifestPath", mod_fn)
        skip_block = _extract_ps_block(
            mod_fn,
            "if (([string]$targetManifest.id -eq [string]$sourceManifest.id) -and",
        )
        self.assertIn(
            "Test-FsdModDirectoryUpToDate -SourceDir $sourceDir -TargetDir $targetDir",
            skip_block,
        )
        self.assertIn("$needsCopy = $false", skip_block)
        self.assertIn("manifest unchanged", skip_block)
        self.assertIn("files changed; refreshing", skip_block)
        # Old buggy behavior: same manifest id/version + main file skipped all
        # copy without hashing/reading changed Lua or other files.
        old_skip = mod_fn.index("$needsCopy = $false")
        self.assertGreater(old_skip, mod_fn.index("Test-FsdModDirectoryUpToDate"))
        self.assertIn(
            "$ModFolder already installed (verified version $($sourceManifest.version), "
            "id $($sourceManifest.id), files identical): $targetDir",
            mod_fn,
        )
        self.assertIn("catch {\n            $needsCopy = $true\n        }", mod_fn)

    def test_install_ps1_temp_staging_atomic_and_finally_cleanup(self) -> None:
        text = INSTALL_PS1_PATH.read_text(encoding="utf-8")
        staging_literal = 'Join-Path $env:TEMP "balatro-fsd-$([guid]::NewGuid())"'
        self.assertGreaterEqual(text.count(staging_literal), 3)
        self.assertNotIn('("lovely-injector-" + [guid]', text)
        self.assertNotIn('("balatrobot-" + [guid]', text)

        functions = (
            ("Install-LovelyInjector", "Find-ExistingSteamodded"),
            ("Install-Steamodded", "Install-BalatroBot"),
            ("Install-BalatroBot", "Install-ExternalMods"),
        )
        bodies: dict[str, str] = {}
        for func_name, next_func in functions:
            start = text.index(f"function {func_name}")
            end = text.index(f"\nfunction {next_func}", start)
            body = text[start:end]
            bodies[func_name] = body
            self.assertIn(staging_literal, body, func_name)
            self.assertIn("finally {", body, func_name)
            self.assertIn("if ($stagingDir -and (Test-Path -LiteralPath $stagingDir))", body)
            self.assertIn("Remove-Item -LiteralPath $stagingDir -Recurse -Force", body)

        lovely_body = bodies["Install-LovelyInjector"]
        self.assertIn('$extractDir = Join-Path $stagingDir "extract"', lovely_body)
        self.assertIn(
            "Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDir -Force",
            lovely_body,
        )
        self.assertIn(
            "Copy-Item -LiteralPath $dll.FullName -Destination $tmpLovely -Force",
            lovely_body,
        )
        self.assertIn(
            "Move-Item -LiteralPath $tmpLovely -Destination $lovelyTarget -Force",
            lovely_body,
        )
        self.assertIn("$zipHash -ne $script:PinnedLovelyZipSha256", lovely_body)
        self.assertIn("$dllHash -ne $script:PinnedLovelyDllSha256", lovely_body)
        self.assertIn("$lovelyTarget + \".tmp.\" + $PID", lovely_body)
        self.assertLess(
            lovely_body.index("$dll.Length -le 0"),
            lovely_body.index("Copy-Item -LiteralPath $dll.FullName"),
        )
        self.assertLess(
            lovely_body.index("Copy-Item -LiteralPath $dll.FullName"),
            lovely_body.index("Move-Item -LiteralPath $tmpLovely"),
        )

        steamodded_body = bodies["Install-Steamodded"]
        self.assertLess(
            steamodded_body.index("$stagedItems.Count -eq 0"),
            steamodded_body.index("Copy-Item -Path"),
        )
        balatrobot_body = bodies["Install-BalatroBot"]
        self.assertLess(
            balatrobot_body.index("$stagedLua"),
            balatrobot_body.index("Copy-Item -Path"),
        )

    def test_zero_pii_guard_across_installer_helper_readme_and_doc(self) -> None:
        files = [INSTALL_PS1_PATH, BOOTSTRAP_PATH, README_PATH, ADAPTER_DOC_PATH]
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
                    pattern.search(text),
                    f"Potential PII pattern {pattern.pattern!r} in {path}",
                )
            for literal in sensitive_literals:
                self.assertNotIn(literal, lowered, f"Potential personal literal in {path}")
            for ip_match in re.finditer(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text):
                ip = ip_match.group(0)
                octets = [int(part) for part in ip.split(".")]
                if all(octet <= 255 for octet in octets) and ip not in allowed_ips:
                    self.fail(f"Non-loopback IP address {ip} found in {path}")

    def test_readme_and_doc_have_windows11_quick_start(self) -> None:
        readme = README_PATH.read_text(encoding="utf-8")
        doc = ADAPTER_DOC_PATH.read_text(encoding="utf-8")
        for name, text in (("README.md", readme), ("adapter doc", doc)):
            self.assertIn("Windows 11 Quick Start", text, name)
            self.assertIn(
                "powershell -ExecutionPolicy Bypass -File .\\scripts\\win11\\install.ps1",
                text,
                name,
            )
            self.assertIn(
                "irm https://raw.githubusercontent.com/iamos/balatro-fsd/main/"
                "scripts/win11/install.ps1 | iex",
                text,
                name,
            )
            self.assertIn("-DryRun", text, name)
            self.assertIn("winmm.dll", text, name)
            self.assertIn("smods", text, name)
            self.assertIn("balatrobot", text, name)
            self.assertIn("SHA-256", text, name)
            self.assertIn("F7", text, name)
            self.assertIn("F8", text, name)
            self.assertIn("F9", text, name)
            self.assertIn("F10", text, name)


if __name__ == "__main__":
    unittest.main()
