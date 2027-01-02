"""Pure-stdlib unit tests for Win11 standalone profile, loader DLL override,
Steam 1.0.1 Lovely anchor validation, and install.ps1 static checks.

No torch/numpy/cargo/pwsh dependencies.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
INSTALL_PS1 = ROOT / "scripts" / "win11" / "install.ps1"
PREFLIGHT_PY = ROOT / "scripts" / "win11" / "preflight_win11.py"
ANCHOR_PY = ROOT / "scripts" / "win11" / "lovely_anchor.py"
ANCHORS_JSON = ROOT / "scripts" / "win11" / "steam_1_0_1_anchors.json"
EXPORTER_TOML = ROOT / "mods" / "BalatroFSD_Exporter" / "lovely.toml"
HUD_TOML = ROOT / "mods" / "BalatroFSD_HUD" / "lovely.toml"

FAKE_RUNTIME_NO_BOT = {
    "python_version": "3.14.0",
    "torch": {
        "import_ok": True,
        "version": "2.16.0",
        "cuda_available": True,
        "cuda_version": "13.2",
        "cuda_device_count": 1,
    },
    "numpy": {"import_ok": True, "version": "2.5.4"},
    "balatrobot_package_version": "9.9.9",
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _scan_ps_delimiters(text: str) -> tuple[int, int, bool]:
    """Return (brace_depth, paren_depth, unclosed_quote) ignoring comments/here-strings."""
    i = 0
    n = len(text)
    braces = 0
    parens = 0
    in_dq = False
    in_sq = False
    # Stack of paren depths where a $(...) subexpression started inside double quotes.
    dq_subexpr_stack: list[int] = []
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_sq:
            if ch == "'" and nxt == "'":
                i += 2
                continue
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if in_dq:
            if ch == "`" and i + 1 < n:
                i += 2
                continue
            if ch == "$" and nxt == "(":
                dq_subexpr_stack.append(parens)
                parens += 1
                in_dq = False
                i += 2
                continue
            if ch == '"':
                in_dq = False
            i += 1
            continue
        # Block comment <# ... #>
        if ch == "<" and nxt == "#":
            end = text.find("#>", i + 2)
            if end == -1:
                raise AssertionError("unclosed PowerShell block comment <#")
            i = end + 2
            continue
        # Single-line comment #
        if ch == "#":
            end = text.find("\n", i)
            i = n if end == -1 else end + 1
            continue
        # Here-strings @' ... '@ and @" ... "@
        if ch == "@" and nxt in ("'", '"') and (i + 2 < n and text[i + 2] in ("\r", "\n")):
            quote = nxt
            end_marker = f"\n{quote}@"
            end = text.find(end_marker, i + 2)
            if end == -1:
                raise AssertionError(f"unclosed PowerShell here-string @{quote}")
            i = end + len(end_marker)
            continue
        if ch == "'":
            in_sq = True
            i += 1
            continue
        if ch == '"':
            in_dq = True
            i += 1
            continue
        if ch == "{":
            braces += 1
        elif ch == "}":
            braces -= 1
            if braces < 0:
                raise AssertionError(f"unmatched closing '}}' near offset {i}")
        elif ch == "(":
            parens += 1
        elif ch == ")":
            parens -= 1
            if parens < 0:
                raise AssertionError(f"unmatched closing ')' near offset {i}")
            if dq_subexpr_stack and parens == dq_subexpr_stack[-1]:
                dq_subexpr_stack.pop()
                in_dq = True
        i += 1
    return braces, parens, (in_dq or in_sq or bool(dq_subexpr_stack))


def _extract_ps_function(text: str, name: str) -> str:
    match = re.search(rf"^function\s+{re.escape(name)}\s*\{{", text, flags=re.MULTILINE)
    if match is None:
        raise AssertionError(f"function {name} not found in install.ps1")
    start = match.start()
    idx = match.end() - 1
    depth = 0
    while idx < len(text):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
        idx += 1
    raise AssertionError(f"unclosed function {name}")


class Win11StandaloneFinishAnchorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.anchor = _load_module("win11_lovely_anchor_test_mod", ANCHOR_PY)
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_anchor_manifest_unpinned_sha256_and_real_lovely_tomls_pass(self) -> None:
        data = self.anchor.load_anchor_manifest(ANCHORS_JSON)
        self.assertEqual(data["target_version"], "1.0.1")
        self.assertEqual(data["target_file"], "main.lua")
        # Must stay null until captured from a real Steam 1.0.1 archive.
        self.assertIsNone(data["expected_sha256"])

        res = self.anchor.validate_all_manifests(repo_root=ROOT, anchors_path=ANCHORS_JSON)
        self.assertTrue(res.ok, res.as_dict())
        self.assertEqual(res.errors, [])
        self.assertEqual(
            set(res.details["checked_manifests"]),
            {"BalatroFSD_Exporter", "BalatroFSD_HUD"},
        )

    def test_main_lua_text_file_archive_and_dir_validation(self) -> None:
        valid_lua = (
            "-- Balatro 1.0.1 fixture\n"
            "function love.update(dt)\n"
            "end\n"
            "function love.load()\n"
            "    print('boot')\n"
            "end\n"
        )
        res_text = self.anchor.validate_main_lua_text(valid_lua, anchors_path=ANCHORS_JSON)
        self.assertTrue(res_text.ok, res_text.as_dict())
        self.assertEqual(res_text.details["anchor_counts"]["love_load_entry"], 1)
        self.assertTrue(any(w.code == "sha256_unpinned" for w in res_text.warnings))

        lua_file = self.tmp / "main.lua"
        lua_file.write_text(valid_lua, encoding="utf-8")
        res_file = self.anchor.validate_main_lua_path(lua_file, anchors_path=ANCHORS_JSON)
        self.assertTrue(res_file.ok, res_file.as_dict())

        archive = self.tmp / "Balatro.love"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("main.lua", valid_lua)
        res_zip = self.anchor.validate_main_lua_path(archive, anchors_path=ANCHORS_JSON)
        self.assertTrue(res_zip.ok, res_zip.as_dict())
        self.assertEqual(res_zip.details["source"], "Balatro.love!main.lua")

        game_dir = self.tmp / "BalatroGame"
        game_dir.mkdir()
        shutil.copyfile(archive, game_dir / "Balatro.love")
        res_dir = self.anchor.validate_main_lua_path(game_dir, anchors_path=ANCHORS_JSON)
        self.assertTrue(res_dir.ok, res_dir.as_dict())

    def test_main_lua_missing_and_duplicate_anchor_fail_safe(self) -> None:
        missing_res = self.anchor.validate_main_lua_text(
            "function love.update(dt) end\n", anchors_path=ANCHORS_JSON
        )
        self.assertFalse(missing_res.ok)
        self.assertEqual(missing_res.errors[0].code, "anchor_missing")
        self.assertIn("version mismatch", missing_res.errors[0].message)

        dup_res = self.anchor.validate_main_lua_text(
            "function love.load()\nend\nfunction love.load()\nend\n",
            anchors_path=ANCHORS_JSON,
        )
        self.assertFalse(dup_res.ok)
        self.assertEqual(dup_res.errors[0].code, "anchor_count_mismatch")
        self.assertIn("2 times", dup_res.errors[0].message)

    def test_main_lua_pinned_sha256_mismatch_fails(self) -> None:
        custom_manifest = json.loads(ANCHORS_JSON.read_text(encoding="utf-8"))
        custom_manifest["expected_sha256"] = "a" * 64
        manifest_path = self.tmp / "pinned_anchors.json"
        manifest_path.write_text(json.dumps(custom_manifest), encoding="utf-8")

        res = self.anchor.validate_main_lua_text(
            "function love.load()\nend\n", anchors_path=manifest_path
        )
        self.assertFalse(res.ok)
        self.assertEqual(res.errors[0].code, "sha256_mismatch")

    def test_lovely_toml_validation_rejects_bad_times_and_missing_pattern(self) -> None:
        bad_toml = self.tmp / "lovely.toml"
        bad_toml.write_text(
            '[manifest]\nversion = "1.0.0"\ndump_lua = true\npriority = 100\n\n'
            '[[patches]]\n[patches.module]\nsource = "Mod.lua"\nbefore = "main.lua"\nname = "mod"\n\n'  # noqa: E501
            '[[patches]]\n[patches.pattern]\ntarget = "main.lua"\npattern = "function love.draw()"\n'  # noqa: E501
            'position = "after"\npayload = "require(\\"mod\\")"\ntimes = 2\n',
            encoding="utf-8",
        )
        res = self.anchor.validate_lovely_toml(
            bad_toml,
            expected_module_source="Mod.lua",
            expected_module_name="mod",
            required_patterns=("function love.load()",),
            expected_times=1,
        )
        self.assertFalse(res.ok)
        self.assertTrue(any(e.code == "anchor_pattern_missing" for e in res.errors))

        bad_times = self.tmp / "lovely_times.toml"
        bad_times.write_text(
            bad_toml.read_text(encoding="utf-8").replace("love.draw()", "love.load()"),
            encoding="utf-8",
        )
        res_times = self.anchor.validate_lovely_toml(
            bad_times,
            expected_module_source="Mod.lua",
            expected_module_name="mod",
            required_patterns=("function love.load()",),
            expected_times=1,
        )
        self.assertFalse(res_times.ok)
        self.assertTrue(any(e.code == "anchor_times_mismatch" for e in res_times.errors))

    def test_lovely_anchor_cli_pass_and_fail(self) -> None:
        good_lua = self.tmp / "good_main.lua"
        good_lua.write_text("function love.load()\nend\n", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = self.anchor.main(
                ["--repo-root", str(ROOT), "--balatro-main-lua", str(good_lua), "--json"]
            )
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["manifests"]["ok"])
        self.assertTrue(payload["main_lua"]["ok"])

        bad_lua = self.tmp / "bad_main.lua"
        bad_lua.write_text("-- missing hook\n", encoding="utf-8")
        out_bad = io.StringIO()
        with contextlib.redirect_stdout(out_bad):
            code_bad = self.anchor.main(
                ["--repo-root", str(ROOT), "--balatro-main-lua", str(bad_lua), "--json"]
            )
        self.assertEqual(code_bad, 1)
        payload_bad = json.loads(out_bad.getvalue())
        self.assertFalse(payload_bad["ok"])
        self.assertFalse(payload_bad["main_lua"]["ok"])


class Win11StandaloneFinishPreflightTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_module("win11_preflight_standalone_test_mod", PREFLIGHT_PY)
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

        self.native_bytes = b"fake-native-pyd"
        self.native_path = self.tmp / "src" / "balatro_fsd" / "_native.pyd"
        self.native_path.parent.mkdir(parents=True)
        self.native_path.write_bytes(self.native_bytes)
        self.sums_path = self.tmp / "SHA256SUMS.txt"
        self.sums_path.write_bytes(f"{_sha(self.native_bytes)}  _native.pyd\n".encode())

        self.ckpt_bytes = b"fake-ckpt"
        self.ckpt_path = self.tmp / "artifacts" / "model.pt"
        self.ckpt_path.parent.mkdir(parents=True)
        self.ckpt_path.write_bytes(self.ckpt_bytes)
        self.ckpt_path.with_name(self.ckpt_path.name + ".sha256").write_bytes(
            f"{_sha(self.ckpt_bytes)}  {self.ckpt_path.name}\n".encode()
        )

        # Standalone Mods dir: deliberately NO smods/ and NO balatrobot/
        self.mods_dir = self.tmp / "Mods"
        self.mods_dir.mkdir()
        for folder, manifest_name in (
            ("BalatroFSD_Exporter", "BalatroFSD_Exporter.json"),
            ("BalatroFSD_HUD", "BalatroFSD_HUD.json"),
        ):
            source = ROOT / "mods" / folder / manifest_name
            manifest = json.loads(source.read_text(encoding="utf-8"))
            target = self.mods_dir / folder
            target.mkdir()
            shutil.copyfile(source, target / manifest_name)
            (target / manifest["main_file"]).write_text("-- lua\n", encoding="utf-8")

        self.balatro_dir = self.tmp / "Balatro"
        self.balatro_dir.mkdir()
        self.dll_bytes = b"fake-lovely-dll"
        self.dll_sha = _sha(self.dll_bytes)
        (self.balatro_dir / "winmm.dll").write_bytes(self.dll_bytes)

        self.closed_bot_port = _free_port()
        self.exporter_port = _free_port()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _config(self, **overrides):
        values = dict(
            repo_root=ROOT,
            native_path=self.native_path,
            native_sums=self.sums_path,
            checkpoint=self.ckpt_path,
            mods_dir=self.mods_dir,
            balatro_dir=self.balatro_dir,
            balatrobot_host="127.0.0.1",
            balatrobot_port=self.closed_bot_port,
            exporter_host="127.0.0.1",
            exporter_port=self.exporter_port,
            port_timeout_s=0.2,
            pinned_lovely_dll_sha256=self.dll_sha,
        )
        values.update(overrides)
        return self.mod.PreflightConfig(**values)

    def _run(self, cfg):
        return self.mod.run_preflight(
            cfg,
            native_importer=lambda _p: {"module": "balatro_fsd._native", "file": "_native.pyd"},
            checkpoint_loader=lambda _p: {"obs_version": "v11_zero_drop_p2", "weights": "ema"},
            runtime_probe=lambda: FAKE_RUNTIME_NO_BOT,
        )

    @staticmethod
    def _by_name(report: dict) -> dict[str, dict]:
        return {item["name"]: item for item in report["checks"]}

    def test_dev_profile_blocks_without_smods_balatrobot_and_port(self) -> None:
        report = self._run(self._config(profile="dev"))
        self.assertFalse(report["ok"])
        checks = self._by_name(report)
        self.assertEqual(checks["balatrobot_mod"]["status"], "fail")
        self.assertEqual(checks["steamodded"]["status"], "fail")
        self.assertEqual(checks["tcp_balatrobot_port"]["status"], "fail")
        self.assertEqual(checks["runtime_balatrobot_package"]["status"], "fail")

    def test_standalone_profile_skips_smods_balatrobot_and_validates_anchors(self) -> None:
        report = self._run(self._config(profile="standalone"))
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["profile"], "standalone")
        self.assertEqual(report["status"], "pass", report)
        checks = self._by_name(report)
        self.assertEqual(checks["balatrobot_mod"]["status"], "skip")
        self.assertEqual(checks["steamodded"]["status"], "skip")
        self.assertEqual(checks["tcp_balatrobot_port"]["status"], "skip")
        self.assertEqual(checks["runtime_balatrobot_package"]["status"], "skip")
        self.assertEqual(checks["lovely_injector"]["status"], "pass")
        self.assertEqual(checks["mod_balatrofsd_exporter"]["status"], "pass")
        self.assertEqual(checks["mod_balatrofsd_hud"]["status"], "pass")
        self.assertEqual(checks["lovely_anchor_manifests"]["status"], "pass")
        self.assertEqual(checks["lovely_main_lua_anchors"]["status"], "skip")
        self.assertEqual(checks["tcp_exporter_port"]["status"], "pass")

    def test_standalone_profile_with_balatro_main_lua_pass_and_fail(self) -> None:
        good_lua = self.tmp / "main.lua"
        good_lua.write_text("function love.load()\nend\n", encoding="utf-8")
        report_ok = self._run(self._config(profile="standalone", balatro_main_lua=good_lua))
        self.assertTrue(report_ok["ok"], report_ok)
        self.assertEqual(self._by_name(report_ok)["lovely_main_lua_anchors"]["status"], "pass")

        bad_lua = self.tmp / "bad_main.lua"
        bad_lua.write_text("-- no love.load\n", encoding="utf-8")
        report_fail = self._run(self._config(profile="standalone", balatro_main_lua=bad_lua))
        self.assertFalse(report_fail["ok"])
        check = self._by_name(report_fail)["lovely_main_lua_anchors"]
        self.assertEqual(check["status"], "fail")
        self.assertTrue(check["blocking"])

    def test_lovely_loader_dll_default_env_and_cli_override(self) -> None:
        self.assertEqual(self.mod.LOVELY_LOADER_DLL, "winmm.dll")
        parser = self.mod.build_parser()

        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = self.mod.config_from_args(parser.parse_args([]))
            self.assertEqual(cfg.profile, "dev")
            self.assertEqual(cfg.lovely_loader_dll, "winmm.dll")
            self.assertEqual(cfg.lovely_loader_dll_source, "default")

        with mock.patch.dict(
            os.environ, {self.mod.LOVELY_LOADER_DLL_ENV: "version.dll"}, clear=True
        ):
            cfg_env = self.mod.config_from_args(parser.parse_args(["--profile", "standalone"]))
            self.assertEqual(cfg_env.profile, "standalone")
            self.assertEqual(cfg_env.lovely_loader_dll, "version.dll")
            self.assertEqual(cfg_env.lovely_loader_dll_source, "env")

            # Explicit CLI overrides env var.
            cfg_cli = self.mod.config_from_args(
                parser.parse_args(["--lovely-loader-dll", "dinput8.dll"])
            )
            self.assertEqual(cfg_cli.lovely_loader_dll, "dinput8.dll")
            self.assertEqual(cfg_cli.lovely_loader_dll_source, "cli")

        # Unsafe path traversal or non-DLL names rejected.
        for bad_name in ("../winmm.dll", "sub/version.dll", "winmm.exe", ""):
            with self.subTest(bad_name=bad_name), self.assertRaises(ValueError):
                self.mod.validate_lovely_loader_dll_name(bad_name)

    def test_lovely_loader_diagnostics_missing_mismatch_override_and_conflict(self) -> None:
        # Missing default DLL when version.dll exists gives remediation hinting override.
        alt_dir = self.tmp / "AltBalatro"
        alt_dir.mkdir()
        (alt_dir / "version.dll").write_bytes(self.dll_bytes)

        missing_res = self.mod._check_lovely(
            self._config(balatro_dir=alt_dir, lovely_loader_dll="winmm.dll"),
            alt_dir,
        )
        self.assertEqual(missing_res.status, "fail")
        self.assertIn("version.dll", missing_res.message)
        self.assertIn(
            "BALATRO_FSD_LOVELY_LOADER_DLL=version.dll", missing_res.details["remediation"]
        )

        # Using version.dll override passes primary check and emits non-default override warn.
        report_alt = self._run(
            self._config(
                profile="standalone",
                balatro_dir=alt_dir,
                lovely_loader_dll="version.dll",
                lovely_loader_dll_source="env",
            )
        )
        self.assertTrue(report_alt["ok"], report_alt)
        checks_alt = self._by_name(report_alt)
        self.assertEqual(checks_alt["lovely_injector"]["status"], "pass")
        self.assertEqual(checks_alt["lovely_loader_override"]["status"], "warn")
        self.assertEqual(checks_alt["lovely_loader_override"]["details"]["loader_source"], "env")
        self.assertNotIn("lovely_loader_conflict", checks_alt)

        # Adding conflicting winmm.dll triggers lovely_loader_conflict warning.
        (alt_dir / "winmm.dll").write_bytes(b"other-proxy")
        report_conflict = self._run(
            self._config(
                profile="standalone",
                balatro_dir=alt_dir,
                lovely_loader_dll="version.dll",
                lovely_loader_dll_source="cli",
            )
        )
        self.assertTrue(report_conflict["ok"], report_conflict)
        conflict = self._by_name(report_conflict)["lovely_loader_conflict"]
        self.assertEqual(conflict["status"], "warn")
        self.assertIn("winmm.dll", conflict["details"]["conflicting_dlls"])
        self.assertIn("remove duplicate loader DLL", conflict["details"]["remediation"])

        # Hash mismatch gives -ReplaceLovely remediation.
        (alt_dir / "version.dll").write_bytes(b"corrupted-lovely")
        mismatch_res = self.mod._check_lovely(
            self._config(balatro_dir=alt_dir, lovely_loader_dll="version.dll"),
            alt_dir,
        )
        self.assertEqual(mismatch_res.status, "fail")
        self.assertIn("-ReplaceLovely", mismatch_res.details["remediation"])
        self.assertIn("-LovelyLoaderDll version.dll", mismatch_res.details["remediation"])


class Win11InstallPs1StaticTest(unittest.TestCase):
    def setUp(self) -> None:
        self.text = INSTALL_PS1.read_text(encoding="utf-8")

    def test_delimiters_balanced(self) -> None:
        braces, parens, unclosed_quote = _scan_ps_delimiters(self.text)
        self.assertEqual(braces, 0)
        self.assertEqual(parens, 0)
        self.assertFalse(unclosed_quote)

    def test_required_parameters_and_features_present(self) -> None:
        for needle in (
            '[ValidateSet("dev", "standalone")]',
            '[string]$Profile = "dev"',
            '[string]$LovelyLoaderDll = "winmm.dll"',
            '[string]$LovelyZipPath = ""',
            "[switch]$ReplaceLovely",
            ".balatro_fsd_install_manifest.json",
            "fsd_hud_config.json",
            "Assert-SafeLoaderDllName",
            "Write-InstallManifest",
            r'"\d+"\s+"([A-Za-z]:\\\\[^"]+)"',
        ):
            self.assertIn(needle, self.text, needle)

    def test_no_hardcoded_winmm_inside_helper_functions(self) -> None:
        for fn_name in (
            "Install-LovelyInjector",
            "Install-ExternalMods",
            "Install-FsdModDirectory",
            "Write-InstallManifest",
            "Assert-SafeLoaderDllName",
        ):
            body = _extract_ps_function(self.text, fn_name)
            self.assertNotIn("winmm.dll", body.lower(), f"hardcoded winmm.dll in {fn_name}")

    def test_lovely_and_mod_rollback_guards_and_standalone_branch(self) -> None:
        lovely_fn = _extract_ps_function(self.text, "Install-LovelyInjector")
        self.assertIn("Refusing to overwrite without -ReplaceLovely", lovely_fn)
        self.assertIn("Offline Lovely zip override not found", lovely_fn)
        self.assertIn("Rolled back $loaderName from backup", lovely_fn)
        self.assertIn("post-move SHA-256 verification failed", lovely_fn)

        ext_fn = _extract_ps_function(self.text, "Install-ExternalMods")
        self.assertIn('if ($script:Profile -eq "standalone")', ext_fn)
        self.assertIn("Write-InstallManifest -RepoRoot $RepoRoot", ext_fn)

        mod_fn = _extract_ps_function(self.text, "Install-FsdModDirectory")
        self.assertIn("fsd_hud_config.json.bak", mod_fn)
        self.assertIn("Restored preserved fsd_hud_config.json", mod_fn)
        self.assertIn("Rolled back $ModFolder to previous directory", mod_fn)


if __name__ == "__main__":
    unittest.main()
