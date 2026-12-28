"""CPU-only tests for scripts/win11/preflight_win11.py."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import shutil
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PREFLIGHT_PATH = ROOT / "scripts" / "win11" / "preflight_win11.py"
PINNED_BALATROBOT_COMMIT = "9052d76f14723293f6c6b2cecaa791a5c4ae68f3"

FAKE_RUNTIME = {
    "python_version": "3.14.0",
    "torch": {
        "import_ok": True,
        "version": "2.16.0",
        "cuda_available": True,
        "cuda_version": "13.2",
        "cuda_device_count": 1,
    },
    "numpy": {"import_ok": True, "version": "2.5.4"},
    "balatrobot_package_version": "1.5.2",
}


def _load_preflight():
    spec = importlib.util.spec_from_file_location("win11_preflight_mod", PREFLIGHT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Listener:
    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(2)
        self.port = int(self.sock.getsockname()[1])

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.sock.close()


class Win11PreflightTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_preflight()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.native_bytes = b"fake-windows-native-pyd-payload"
        self.native_path = self.tmp / "src" / "balatro_fsd" / "_native.pyd"
        self.native_path.parent.mkdir(parents=True)
        self.native_path.write_bytes(self.native_bytes)
        self.sums_path = self.tmp / "SHA256SUMS.txt"
        self.sums_path.write_bytes(
            f"{_sha(self.native_bytes)}  _native.pyd\r\n".encode()
        )
        self.ckpt_bytes = b"fake-checkpoint-payload"
        self.ckpt_path = self.tmp / "artifacts" / "test_ckpt.pt"
        self.ckpt_path.parent.mkdir(parents=True)
        self.ckpt_path.write_bytes(self.ckpt_bytes)
        self.sidecar_path = self.ckpt_path.with_name(self.ckpt_path.name + ".sha256")
        self.sidecar_path.write_bytes(
            f"{_sha(self.ckpt_bytes)}  {self.ckpt_path.name}\n".encode()
        )
        self.mods_dir = self.tmp / "Mods"
        self.mods_dir.mkdir()
        self.balatro_dir = self.tmp / "Balatro"
        self.balatro_dir.mkdir()
        self.winmm = self.balatro_dir / "winmm.dll"
        self.winmm.write_bytes(b"fake-lovely-winmm")
        self.lovely_sha = _sha(self.winmm.read_bytes())
        self._make_mods_fixture()
        self._listener = _Listener()
        self.exporter_port = _free_port()

    def tearDown(self) -> None:
        self._listener.close()
        self._tmp.cleanup()

    def _make_mods_fixture(self) -> None:
        br = self.mods_dir / "balatrobot"
        br.mkdir()
        (br / "balatrobot.lua").write_text("-- mod\n", encoding="utf-8")
        (br / "fsd_pinned_commit.txt").write_text(
            PINNED_BALATROBOT_COMMIT + "\n", encoding="utf-8"
        )
        smods = self.mods_dir / "smods"
        smods.mkdir()
        (smods / "smods.lua").write_text("-- smods\n", encoding="utf-8")
        (smods / "manifest.json").write_text(
            json.dumps({"id": "Steamodded", "version": "26.1223.0"}), encoding="utf-8"
        )
        (smods / "version.lua").write_text(
            'return { version = "26.1223.0" }\n', encoding="utf-8"
        )
        for folder, manifest_name in (
            ("BalatroFSD_Exporter", "BalatroFSD_Exporter.json"),
            ("BalatroFSD_HUD", "BalatroFSD_HUD.json"),
        ):
            source = ROOT / "mods" / folder / manifest_name
            manifest = json.loads(source.read_text(encoding="utf-8"))
            target = self.mods_dir / folder
            target.mkdir()
            shutil.copyfile(source, target / manifest_name)
            (target / manifest["main_file"]).write_text("-- mod\n", encoding="utf-8")

    def _config(self, **overrides):
        values = dict(
            repo_root=ROOT,
            native_path=self.native_path,
            native_sums=self.sums_path,
            checkpoint=self.ckpt_path,
            expected_obs_version="v9_all_deck",
            mods_dir=self.mods_dir,
            balatro_dir=self.balatro_dir,
            balatrobot_host="127.0.0.1",
            balatrobot_port=self._listener.port,
            exporter_host="127.0.0.1",
            exporter_port=self.exporter_port,
            port_timeout_s=0.3,
            pinned_lovely_dll_sha256=self.lovely_sha,
        )
        values.update(overrides)
        return self.mod.PreflightConfig(**values)

    def _run(self, config, **hooks):
        defaults = dict(
            native_importer=lambda _path: {
                "module": "balatro_fsd._native",
                "file": "_native.pyd",
            },
            checkpoint_loader=lambda _path: {
                "obs_version": "v9_all_deck",
                "weights": "ema",
            },
            runtime_probe=lambda: FAKE_RUNTIME,
        )
        defaults.update(hooks)
        return self.mod.run_preflight(config, **defaults)

    @staticmethod
    def _by_name(report: dict) -> dict[str, dict]:
        return {item["name"]: item for item in report["checks"]}

    def test_preflight_all_pass_json_and_table_summary(self) -> None:
        report = self._run(self._config())
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["status"], "pass", report)
        self.assertEqual(report["blocking_failures"], 0)
        checks = self._by_name(report)
        for name in (
            "native_sha256",
            "native_import",
            "checkpoint_sha256",
            "checkpoint_load",
            "checkpoint_obs_version",
            "runtime_torch",
            "runtime_numpy",
            "runtime_cuda",
            "runtime_balatrobot_package",
            "mods_directory",
            "balatrobot_mod",
            "steamodded",
            "lovely_injector",
            "mod_balatrofsd_exporter",
            "mod_balatrofsd_hud",
            "tcp_balatrobot_port",
            "tcp_exporter_port",
        ):
            self.assertIn(name, checks)
            self.assertEqual(checks[name]["status"], "pass", (name, checks[name]))
        json.dumps(report)
        table = self.mod.format_table(report)
        self.assertIn("Windows 11 Live Preflight", table)
        self.assertIn("STATUS", table)
        self.assertIn("Overall: PASS", table)
        out_path = self.tmp / "reports" / "preflight.json"
        self.mod.write_json_report(out_path, report)
        self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), report)
        self.assertFalse(list(out_path.parent.glob("*.tmp.*")))

    def test_native_sha_strict_lone_cr_and_mismatch_and_import_failure(self) -> None:
        digest = _sha(self.native_bytes)
        for valid in ("\n", "\r\n", ""):
            self.sums_path.write_bytes(f"{digest}  _native.pyd{valid}".encode())
            report = self._run(
                self._config(include_mods=False, include_runtime=False, include_ports=False)
            )
            self.assertEqual(
                self._by_name(report)["native_sha256"]["status"], "pass", valid
            )

        self.sums_path.write_bytes(f"{digest}  _native.pyd\r".encode())
        report = self._run(
            self._config(include_mods=False, include_runtime=False, include_ports=False)
        )
        checks = self._by_name(report)
        self.assertEqual(checks["native_sha256"]["status"], "fail")
        self.assertTrue(checks["native_sha256"]["blocking"])
        self.assertIn("invalid native checksum file", checks["native_sha256"]["message"])
        self.assertEqual(checks["native_import"]["status"], "skip")
        self.assertEqual(report["status"], "fail")
        self.assertFalse(report["ok"])

        # Wrong digest blocks import of an unverified binary.
        self.sums_path.write_bytes(f"{'0' * 64}  _native.pyd\n".encode())
        called = []
        report = self._run(
            self._config(include_mods=False, include_runtime=False, include_ports=False),
            native_importer=lambda path: called.append(path) or {},
        )
        checks = self._by_name(report)
        self.assertEqual(checks["native_sha256"]["status"], "fail")
        self.assertIn("mismatch", checks["native_sha256"]["message"])
        self.assertEqual(checks["native_import"]["status"], "skip")
        self.assertEqual(called, [])

    def test_native_missing_checksum_source_and_missing_hash_failures(self) -> None:
        repo = self.tmp / "empty_repo"
        repo.mkdir()
        report = self._run(
            self.mod.PreflightConfig(
                repo_root=repo,
                native_path=self.native_path,
                checkpoint=self.ckpt_path,
                mods_dir=self.mods_dir,
                balatro_dir=self.balatro_dir,
                include_runtime=False,
                include_mods=False,
                include_ports=False,
            ),
            native_importer=lambda _path: {},
        )
        checks = self._by_name(report)
        self.assertEqual(checks["native_sha256"]["status"], "fail")
        self.assertIn("no native checksum source", checks["native_sha256"]["message"])
        self.assertEqual(checks["native_import"]["status"], "skip")

        # Explicit invalid uppercase hash is rejected.
        report_bad = self._run(
            self._config(
                repo_root=repo,
                native_sha256=_sha(self.native_bytes).upper(),
                include_mods=False,
                include_runtime=False,
                include_ports=False,
            )
        )
        self.assertEqual(
            self._by_name(report_bad)["native_sha256"]["status"], "fail"
        )

        report_missing = self._run(
            self._config(
                native_path=self.tmp / "missing" / "_native.pyd",
                include_mods=False,
                include_runtime=False,
                include_ports=False,
            )
        )
        self.assertIn(
            "missing native extension",
            self._by_name(report_missing)["native_sha256"]["message"],
        )

    def test_native_import_failure_after_verified_hash(self) -> None:
        def _boom(_path):
            raise ImportError("synthetic import failure")

        report = self._run(
            self._config(include_mods=False, include_runtime=False, include_ports=False),
            native_importer=_boom,
        )
        checks = self._by_name(report)
        self.assertEqual(checks["native_sha256"]["status"], "pass")
        self.assertEqual(checks["native_import"]["status"], "fail")
        self.assertTrue(checks["native_import"]["blocking"])
        self.assertIn("synthetic import failure", checks["native_import"]["message"])

    def test_checkpoint_sidecar_lone_cr_hash_mismatch_and_load_obs(self) -> None:
        digest = _sha(self.ckpt_bytes)
        for valid in ("\n", "\r\n", ""):
            self.sidecar_path.write_bytes(
                f"{digest}  {self.ckpt_path.name}{valid}".encode()
            )
            report = self._run(
                self._config(include_mods=False, include_runtime=False, include_ports=False)
            )
            self.assertEqual(
                self._by_name(report)["checkpoint_sha256"]["status"], "pass", valid
            )

        self.sidecar_path.write_bytes(
            f"{digest}  {self.ckpt_path.name}\r".encode()
        )
        report = self._run(
            self._config(include_mods=False, include_runtime=False, include_ports=False)
        )
        checks = self._by_name(report)
        self.assertEqual(checks["checkpoint_sha256"]["status"], "fail")
        self.assertIn("invalid checkpoint companion", checks["checkpoint_sha256"]["message"])
        self.assertEqual(checks["checkpoint_load"]["status"], "skip")

        self.sidecar_path.write_bytes(
            f"{'1' * 64}  {self.ckpt_path.name}\n".encode()
        )
        report = self._run(
            self._config(include_mods=False, include_runtime=False, include_ports=False)
        )
        self.assertEqual(
            self._by_name(report)["checkpoint_sha256"]["status"], "fail"
        )
        self.assertEqual(self._by_name(report)["checkpoint_load"]["status"], "skip")

        self.sidecar_path.unlink()
        report = self._run(
            self._config(include_mods=False, include_runtime=False, include_ports=False)
        )
        self.assertIn(
            "missing checkpoint companion", self._by_name(report)["checkpoint_sha256"]["message"]
        )
        self.sidecar_path.write_bytes(
            f"{digest}  {self.ckpt_path.name}\n".encode()
        )

        def _load_fail(_path):
            raise RuntimeError("synthetic checkpoint failure")

        report = self._run(
            self._config(include_mods=False, include_runtime=False, include_ports=False),
            checkpoint_loader=_load_fail,
        )
        checks = self._by_name(report)
        self.assertEqual(checks["checkpoint_load"]["status"], "fail")
        self.assertIn("synthetic checkpoint failure", checks["checkpoint_load"]["message"])
        self.assertEqual(checks["checkpoint_obs_version"]["status"], "skip")

        report = self._run(
            self._config(include_mods=False, include_runtime=False, include_ports=False),
            checkpoint_loader=lambda _path: {"obs_version": "v11_zero_drop_p2"},
        )
        checks = self._by_name(report)
        self.assertEqual(checks["checkpoint_load"]["status"], "pass")
        self.assertEqual(checks["checkpoint_obs_version"]["status"], "fail")
        self.assertIn("obs_version mismatch", checks["checkpoint_obs_version"]["message"])

        report = self._run(
            self._config(
                expected_obs_version="v11_zero_drop_p2",
                include_mods=False,
                include_runtime=False,
                include_ports=False,
            ),
            checkpoint_loader=lambda _path: {"obs_version": "v11_zero_drop_p2"},
        )
        self.assertTrue(report["ok"], report)

    def test_checkpoint_auto_discovers_latest_pt(self) -> None:
        repo = self.tmp / "auto_repo"
        artifacts = repo / "artifacts"
        artifacts.mkdir(parents=True)
        older = artifacts / "older.pt"
        newer = artifacts / "newer.pt"
        older.write_bytes(b"older")
        newer.write_bytes(b"newer")
        (artifacts / "older.pt.sha256").write_text(
            f"{_sha(b'older')}  older.pt\n", encoding="utf-8"
        )
        (artifacts / "newer.pt.sha256").write_text(
            f"{_sha(b'newer')}  newer.pt\n", encoding="utf-8"
        )
        # Ensure deterministic mtime ordering even on coarse filesystems.
        import os

        os.utime(older, (1000, 1000))
        os.utime(newer, (2000, 2000))
        report = self._run(
            self.mod.PreflightConfig(
                repo_root=repo,
                native_path=self.native_path,
                native_sums=self.sums_path,
                mods_dir=self.mods_dir,
                balatro_dir=self.balatro_dir,
                include_runtime=False,
                include_mods=False,
                include_ports=False,
                pinned_lovely_dll_sha256=self.lovely_sha,
            )
        )
        checks = self._by_name(report)
        self.assertEqual(checks["checkpoint_sha256"]["status"], "pass")
        self.assertEqual(
            checks["checkpoint_sha256"]["details"]["path"], "artifacts/newer.pt"
        )

    def test_manifest_supplied_hashes_and_invalid_manifest(self) -> None:
        manifest = self.tmp / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "native_sha256": _sha(self.native_bytes),
                    "checkpoint_sha256": _sha(self.ckpt_bytes),
                    "obs_version": "v9_all_deck",
                }
            ),
            encoding="utf-8",
        )
        report = self._run(
            self._config(
                native_sums=None,
                checkpoint_sha256=None,
                expected_obs_version=None,
                manifest=manifest,
                include_mods=False,
                include_runtime=False,
                include_ports=False,
            )
        )
        self.assertTrue(report["ok"], report)
        checks = self._by_name(report)
        self.assertEqual(checks["manifest"]["status"], "pass")
        self.assertEqual(checks["native_sha256"]["details"]["source"], "manifest")
        self.assertEqual(checks["checkpoint_sha256"]["details"]["source"], "manifest")

        manifest.write_text(
            json.dumps({"native_sha256": "NOT-A-HASH"}), encoding="utf-8"
        )
        report = self._run(
            self._config(
                manifest=manifest,
                include_mods=False,
                include_runtime=False,
                include_ports=False,
            )
        )
        checks = self._by_name(report)
        self.assertEqual(checks["manifest"]["status"], "fail")
        self.assertTrue(checks["manifest"]["blocking"])
        self.assertIn("invalid manifest", checks["manifest"]["message"])

        missing_manifest = self.tmp / "missing_manifest.json"
        report = self._run(
            self._config(
                manifest=missing_manifest,
                include_mods=False,
                include_runtime=False,
                include_ports=False,
            )
        )
        checks = self._by_name(report)
        self.assertEqual(checks["manifest"]["status"], "fail")
        self.assertIn("manifest file not found", checks["manifest"]["message"])

    def test_default_native_importer_if_worktree_native_present(self) -> None:
        suffix = ".abi3.so" if sys.platform != "win32" else ".pyd"
        native = ROOT / "src" / "balatro_fsd" / f"_native{suffix}"
        if not native.is_file():
            self.skipTest("ignored local native extension not present")
        info = self.mod.default_native_importer(native)
        self.assertEqual(info["module"], "balatro_fsd._native")
        self.assertEqual(info["file"], native.name)
        self.assertGreaterEqual(int(info["hybrid_obs_dim"]), 0)

    def test_mods_pass_and_missing_manifest_version_mismatch(self) -> None:
        checks = {
            item.name: item
            for item in self.mod.check_mods(self._config())
        }
        self.assertEqual(checks["mods_directory"].status, "pass")
        self.assertEqual(checks["balatrobot_mod"].status, "pass")
        self.assertEqual(checks["steamodded"].status, "pass")
        self.assertEqual(checks["lovely_injector"].status, "pass")
        self.assertEqual(checks["mod_balatrofsd_exporter"].status, "pass")
        self.assertEqual(checks["mod_balatrofsd_hud"].status, "pass")

        # Missing installed manifest.
        hud_manifest = self.mods_dir / "BalatroFSD_HUD" / "BalatroFSD_HUD.json"
        original_hud = hud_manifest.read_text(encoding="utf-8")
        hud_manifest.unlink()
        checks = {item.name: item for item in self.mod.check_mods(self._config())}
        self.assertEqual(checks["mod_balatrofsd_hud"].status, "fail")
        self.assertTrue(checks["mod_balatrofsd_hud"].blocking)
        self.assertIn("not installed", checks["mod_balatrofsd_hud"].message)

        # Version mismatch in installed manifest.
        manifest = json.loads(original_hud)
        manifest["version"] = "9.9.9"
        hud_manifest.write_text(json.dumps(manifest), encoding="utf-8")
        checks = {item.name: item for item in self.mod.check_mods(self._config())}
        self.assertEqual(checks["mod_balatrofsd_hud"].status, "fail")
        self.assertIn("manifest mismatch", checks["mod_balatrofsd_hud"].message)
        self.assertEqual(
            checks["mod_balatrofsd_hud"].details["installed_version"], "9.9.9"
        )
        hud_manifest.write_text(original_hud, encoding="utf-8")

        # Steamodded version mismatch.
        smods_manifest = self.mods_dir / "smods" / "manifest.json"
        smods_manifest.write_text(
            json.dumps({"id": "Steamodded", "version": "0.9.9"}), encoding="utf-8"
        )
        checks = {item.name: item for item in self.mod.check_mods(self._config())}
        self.assertEqual(checks["steamodded"].status, "fail")
        self.assertIn("version mismatch", checks["steamodded"].message)

        # BalatroBot pinned commit mismatch.
        marker = self.mods_dir / "balatrobot" / "fsd_pinned_commit.txt"
        marker.write_text("deadbeef\n", encoding="utf-8")
        checks = {item.name: item for item in self.mod.check_mods(self._config())}
        self.assertEqual(checks["balatrobot_mod"].status, "fail")
        self.assertIn("commit mismatch", checks["balatrobot_mod"].message)

        # Lovely mismatch / missing dll.
        self.winmm.write_bytes(b"different")
        checks = {item.name: item for item in self.mod.check_mods(self._config())}
        self.assertEqual(checks["lovely_injector"].status, "fail")
        self.assertIn("does not match pinned", checks["lovely_injector"].message)
        self.winmm.unlink()
        checks = {item.name: item for item in self.mod.check_mods(self._config())}
        self.assertEqual(checks["lovely_injector"].status, "fail")
        self.assertIn("not installed", checks["lovely_injector"].message)

        missing_mods = self.tmp / "NoMods"
        checks = {
            item.name: item
            for item in self.mod.check_mods(self._config(mods_dir=missing_mods))
        }
        self.assertEqual(checks["mods_directory"].status, "fail")

    def test_runtime_reports_versions_cuda_and_package_pin(self) -> None:
        report = self._run(
            self._config(include_mods=False, include_ports=False),
            native_importer=lambda _p: {},
            checkpoint_loader=lambda _p: {"obs_version": "v9_all_deck"},
        )
        runtime = {
            item["name"]: item
            for item in report["checks"]
            if item["name"].startswith("runtime_")
        }
        self.assertEqual(runtime["runtime_torch"]["status"], "pass")
        self.assertEqual(runtime["runtime_numpy"]["status"], "pass")
        self.assertEqual(runtime["runtime_cuda"]["status"], "pass")
        self.assertEqual(runtime["runtime_balatrobot_package"]["status"], "pass")

        base = dict(FAKE_RUNTIME)
        no_cuda_runtime = dict(base)
        no_cuda_runtime["torch"] = {
            **base["torch"],
            "cuda_available": False,
            "cuda_device_count": 0,
        }
        report = self._run(
            self._config(include_mods=False, include_ports=False),
            runtime_probe=lambda: no_cuda_runtime,
        )
        checks = self._by_name(report)
        self.assertEqual(checks["runtime_cuda"]["status"], "warn")
        self.assertTrue(report["ok"])
        self.assertEqual(report["status"], "warn")

        report = self._run(
            self._config(
                include_mods=False, include_ports=False, require_cuda=True
            ),
            runtime_probe=lambda: no_cuda_runtime,
        )
        checks = self._by_name(report)
        self.assertEqual(checks["runtime_cuda"]["status"], "fail")
        self.assertTrue(checks["runtime_cuda"]["blocking"])
        self.assertFalse(report["ok"])

        missing_torch = {
            "python_version": "3.14.0",
            "torch": {"import_ok": False, "error": "ModuleNotFoundError: torch"},
            "numpy": {"import_ok": True, "version": "2.5.4"},
            "balatrobot_package_version": "1.6.0",
        }
        report = self._run(
            self._config(include_mods=False, include_ports=False),
            runtime_probe=lambda: missing_torch,
        )
        checks = self._by_name(report)
        self.assertEqual(checks["runtime_torch"]["status"], "fail")
        self.assertEqual(checks["runtime_cuda"]["status"], "skip")
        self.assertEqual(checks["runtime_balatrobot_package"]["status"], "fail")

        drift_runtime = {
            "python_version": "3.14.0",
            "torch": {
                "import_ok": True,
                "version": "2.15.0",
                "cuda_available": True,
                "cuda_version": "12.6",
                "cuda_device_count": 1,
            },
            "numpy": {"import_ok": True, "version": "2.4.0"},
            "balatrobot_package_version": None,
        }
        report = self._run(
            self._config(include_mods=False, include_ports=False),
            runtime_probe=lambda: drift_runtime,
        )
        checks = self._by_name(report)
        self.assertEqual(checks["runtime_torch"]["status"], "warn")
        self.assertEqual(checks["runtime_numpy"]["status"], "warn")
        self.assertEqual(checks["runtime_balatrobot_package"]["status"], "warn")
        self.assertTrue(report["ok"])

    def test_tcp_port_checks_listening_closed_and_exporter_states(self) -> None:
        cfg = self._config(port_timeout_s=0.2)
        checks = {item.name: item for item in self.mod.check_ports(cfg)}
        self.assertEqual(checks["tcp_balatrobot_port"].status, "pass")
        self.assertEqual(checks["tcp_exporter_port"].status, "pass")
        self.assertEqual(checks["tcp_exporter_port"].details["state"], "available")

        closed_port = _free_port()
        checks = {
            item.name: item
            for item in self.mod.check_ports(
                self._config(balatrobot_port=closed_port, port_timeout_s=0.2)
            )
        }
        self.assertEqual(checks["tcp_balatrobot_port"].status, "fail")
        self.assertTrue(checks["tcp_balatrobot_port"].blocking)
        self.assertEqual(checks["tcp_balatrobot_port"].details["state"], "closed_or_unreachable")

        occupied_exporter = _Listener()
        try:
            checks = {
                item.name: item
                for item in self.mod.check_ports(
                    self._config(
                        exporter_port=occupied_exporter.port, port_timeout_s=0.2
                    )
                )
            }
        finally:
            occupied_exporter.close()
        self.assertEqual(checks["tcp_exporter_port"].status, "warn")
        self.assertFalse(checks["tcp_exporter_port"].blocking)
        self.assertEqual(checks["tcp_exporter_port"].details["state"], "in_use")

    def test_cli_json_out_table_exit_codes_and_allow_blocking_flag(self) -> None:
        failing_report = {
            "schema": "test",
            "status": "fail",
            "ok": False,
            "blocking_failures": 1,
            "warnings": 0,
            "passed": 0,
            "failed": 1,
            "skipped": 0,
            "checks": [
                {
                    "name": "native_sha256",
                    "status": "fail",
                    "message": "boom",
                    "blocking": True,
                    "details": {},
                }
            ],
        }
        out_path = self.tmp / "out" / "preflight.json"
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.object(self.mod, "run_preflight", return_value=failing_report),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = self.mod.main(
                [
                    "--native-path",
                    str(self.native_path),
                    "--checkpoint",
                    str(self.ckpt_path),
                    "--json-out",
                    str(out_path),
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("Overall: FAIL", stdout.getvalue())
        self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), failing_report)
        self.assertEqual(stderr.getvalue(), "")

        stdout = io.StringIO()
        with (
            mock.patch.object(self.mod, "run_preflight", return_value=failing_report),
            contextlib.redirect_stdout(stdout),
        ):
            code = self.mod.main(["--allow-blocking-failures", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), failing_report)

        stdout = io.StringIO()
        with (
            mock.patch.object(self.mod, "run_preflight", return_value=failing_report),
            contextlib.redirect_stdout(stdout),
        ):
            code = self.mod.main(["--allow-blocking-failures"])
        self.assertEqual(code, 0)
        self.assertIn("Windows 11 Live Preflight", stdout.getvalue())

        # Invalid CLI values exit 2 via argparse.
        for bad_argv in (
            ["--exporter-port", "0"],
            ["--balatrobot-url", "ftp://127.0.0.1:12346"],
            ["--balatrobot-url", "http://192.0.2.1:12346"],
            ["--port-timeout-s", "0"],
        ):
            with self.subTest(bad_argv=bad_argv):
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as ctx,
                ):
                    self.mod.main(bad_argv)
                self.assertEqual(ctx.exception.code, 2)

    def test_docs_mention_preflight_and_state_source_contract(self) -> None:
        adapter_doc = (ROOT / "docs" / "WINDOWS11_BALATROBOT_ADAPTER.md").read_text(
            encoding="utf-8"
        )
        exporter_doc = (ROOT / "docs" / "PHASE4_LUA_COMPANION_EXPORTER.md").read_text(
            encoding="utf-8"
        )
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("preflight_win11.py", adapter_doc)
        self.assertIn("--state-source", adapter_doc)
        self.assertIn("--exporter-fallback-balatrobot", adapter_doc)
        self.assertIn("--json-out", adapter_doc)
        self.assertIn("--allow-blocking-failures", adapter_doc)
        self.assertIn("preflight_win11.py", exporter_doc)
        self.assertIn("--state-source exporter", exporter_doc)
        self.assertIn("preflight_win11.py", readme)


if __name__ == "__main__":
    unittest.main()
