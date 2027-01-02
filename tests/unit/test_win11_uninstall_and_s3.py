"""CPU-only unit tests for Win11 Standalone S2/S3 uninstall.ps1, install.ps1, and preflight."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WIN11_DIR = ROOT / "scripts" / "win11"
INSTALL_PS1 = WIN11_DIR / "install.ps1"
UNINSTALL_PS1 = WIN11_DIR / "uninstall.ps1"
PREFLIGHT_PY = WIN11_DIR / "preflight_win11.py"
ANCHORS_JSON = WIN11_DIR / "steam_1_0_1_anchors.json"


def _load_preflight():
    spec = importlib.util.spec_from_file_location("_test_preflight_s3", PREFLIGHT_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestWin11UninstallAndS3(unittest.TestCase):
    def test_uninstall_ps1_contract_and_safety_guards(self) -> None:
        self.assertTrue(UNINSTALL_PS1.is_file())
        text = UNINSTALL_PS1.read_text(encoding="utf-8")
        for required in (
            "[switch]$DryRun",
            "[switch]$KeepBackup",
            ".balatro_fsd_install_manifest.json",
            "balatro_fsd.win11_install_manifest/1",
            "Assert-SafeLoaderDllName",
            "Assert-SafeModFolderName",
            "lovely_loader_backup",
            "BalatroFSD_",
            "[DRY-RUN]",
            "Remove-InstalledMods",
            "Restore-OrRemoveLovelyDll",
        ):
            self.assertIn(required, text, msg=f"Missing {required!r} in uninstall.ps1")

    def test_install_ps1_wires_s3_dispatcher_and_backup_manifest(self) -> None:
        text = INSTALL_PS1.read_text(encoding="utf-8")
        self.assertIn("BalatroFSD_Exporter", text)
        self.assertIn("BalatroFSD_HUD", text)
        self.assertIn("BalatroFSD_ActionDispatcher", text)
        self.assertIn("BalatroFSD_ActionDispatcher.json", text)
        self.assertIn("lovely_loader_backup", text)
        self.assertIn("$script:InstalledLovelyBackup", text)

    def test_anchors_json_remains_unpinned(self) -> None:
        data = json.loads(ANCHORS_JSON.read_text(encoding="utf-8"))
        self.assertIsNone(data.get("expected_sha256"))

    def test_preflight_s3_action_dispatcher_optional_check(self) -> None:
        preflight = _load_preflight()
        with tempfile.TemporaryDirectory() as td:
            mods_dir = Path(td) / "Mods"
            mods_dir.mkdir()

            # Absent -> skip (preserves S2-only standalone installs).
            res_skip = preflight._check_s3_action_dispatcher(mods_dir, ROOT)
            self.assertEqual(res_skip.status, "skip")

            # Present with matching manifest -> pass.
            folder, manifest_name = preflight.S3_OPTIONAL_MOD
            src_manifest = ROOT / "mods" / folder / manifest_name
            meta = json.loads(src_manifest.read_text(encoding="utf-8"))
            target_dir = mods_dir / folder
            target_dir.mkdir()
            shutil.copyfile(src_manifest, target_dir / manifest_name)
            (target_dir / meta["main_file"]).write_text("-- lua\n", encoding="utf-8")

            res_pass = preflight._check_s3_action_dispatcher(mods_dir, ROOT)
            self.assertEqual(res_pass.status, "pass")

            # Version mismatch -> warn (never breaks S2 exporter).
            bad_meta = dict(meta)
            bad_meta["version"] = "0.0.0-mismatch"
            (target_dir / manifest_name).write_text(
                json.dumps(bad_meta), encoding="utf-8"
            )
            res_warn = preflight._check_s3_action_dispatcher(mods_dir, ROOT)
            self.assertEqual(res_warn.status, "warn")


if __name__ == "__main__":
    unittest.main()
