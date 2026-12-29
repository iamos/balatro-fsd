"""CPU-only tests for Windows 11 release packaging, pins, checksums, and smoke gates."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_PATH = ROOT / "scripts" / "win11" / "bootstrap_win11.py"
INSTALL_PS1 = ROOT / "scripts" / "win11" / "install.ps1"
LAUNCHER_PS1 = ROOT / "scripts" / "win11" / "sync_and_launch_live.ps1"
SERVER_PS1 = ROOT / "scripts" / "win11" / "start_balatrobot_server.ps1"
INSTALL_HUD_PS1 = ROOT / "scripts" / "win11" / "install_hud_mod.ps1"
RELEASE_WORKFLOW = ROOT / ".github" / "workflows" / "release-native.yml"
RELEASE_DOC = ROOT / "docs" / "RELEASE.md"
ADAPTER_DOC = ROOT / "docs" / "WINDOWS11_BALATROBOT_ADAPTER.md"
README = ROOT / "README.md"

ASSET_NAME = "entity_token_v36a_seg6.pt"
CHECKPOINT_BYTES = b"verified-checkpoint-bytes-v36a"
CHECKPOINT_SHA = hashlib.sha256(CHECKPOINT_BYTES).hexdigest()
SHA_A = "a" * 64
SHA_B = "b" * 64


def _raise_download(_asset, _destination) -> None:
    raise AssertionError("download must not be called")


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location("win11_bootstrap_release_mod", BOOTSTRAP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _pe_bytes(
    *, marker: bytes = b"PyInit__native", machine: int = 0x8664, extra: bytes = b""
) -> bytes:
    data = bytearray(1024)
    data[0:2] = b"MZ"
    pe_offset = 128
    struct.pack_into("<I", data, 0x3C, pe_offset)
    data[pe_offset : pe_offset + 4] = b"PE\0\0"
    struct.pack_into("<H", data, pe_offset + 4, machine)
    payload = b"\x00" * 8 + marker + b"\x00" * 8 + extra + b"\x00"
    data[pe_offset + 32 : pe_offset + 32 + len(payload)] = payload
    return bytes(data)


def _native_release(native_bytes: bytes):
    digest = hashlib.sha256(native_bytes).hexdigest()
    sums = f"{digest}  _native.pyd\n"
    release = {
        "tagName": "v1.2.3-release-test",
        "body": "",
        "assets": [
            {"name": "_native.pyd", "size": len(native_bytes)},
            {"name": "SHA256SUMS.txt", "size": len(sums)},
        ],
    }
    return release, sums, digest


def _checkpoint_release(*, include_native: bool = False, native_bytes: bytes = b""):
    release = {
        "tagName": "v1.2.3-release-test",
        "body": "",
        "assets": [
            {"name": ASSET_NAME, "size": len(CHECKPOINT_BYTES)},
            {"name": f"{ASSET_NAME}.sha256", "size": 100},
        ],
    }
    sums = None
    if include_native:
        release, sums, _digest = _native_release(native_bytes)
        release["assets"] = list(release["assets"]) + [
            {"name": ASSET_NAME, "size": len(CHECKPOINT_BYTES)},
            {"name": f"{ASSET_NAME}.sha256", "size": 100},
        ]
    return release, sums


class _Completed:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class NativeReleasePrebuiltTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_bootstrap()

    def test_parse_sha256sums_strict_success_and_failure(self) -> None:
        digest = hashlib.sha256(b"x").hexdigest()
        self.assertEqual(
            self.mod.parse_sha256sums_text(f"{digest}  _native.pyd\n", "_native.pyd"),
            digest,
        )
        self.assertEqual(
            self.mod.parse_sha256sums_text(f"{digest}  _native.pyd\r\n", "_native.pyd"),
            digest,
        )
        self.assertEqual(
            self.mod.parse_sha256sums_text(f"{digest}  _native.pyd", "_native.pyd"),
            digest,
        )
        for bad in (
            "",
            "\n",
            "not a checksum line\n",
            f"{digest} _native.pyd\n",
            f"{digest} *_native.pyd\n",
            f"{digest}  other.pyd\n",
            f"{digest.upper()}  _native.pyd\n",
            f"\n{digest}  _native.pyd\n",
            f"{digest}  _native.pyd\n\n",
            f"{digest}  _native.pyd\n{('c' * 64)}  other.pyd\n",
            f"{digest}  _native.pyd\n{digest}  _native.pyd\n",
            f"{digest}  _native.pyd\n{('c' * 64)}  _native.pyd\n",
            f"{digest}  _native.pyd\r",
            f"{digest}  _native.pyd\r\r\n",
            f"{digest}  _native.pyd\n\r",
            f"{digest}\r  _native.pyd",
        ):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.mod.parse_sha256sums_text(bad, "_native.pyd")

    def test_fetch_release_asset_text_preserves_lone_cr_bytes(self) -> None:
        digest = hashlib.sha256(b"native").hexdigest()
        lone_cr = f"{digest}  _native.pyd\r".encode()
        valid_crlf = f"{digest}  _native.pyd\r\n".encode()

        def _fake_download(_repo, _tag, _asset, destination: Path, **_kwargs) -> None:
            destination.write_bytes(lone_cr)

        with mock.patch.object(self.mod, "download_release_asset", side_effect=_fake_download):
            fetched = self.mod.fetch_release_asset_text("/tmp/repo", "v-test", "SHA256SUMS.txt")
        self.assertTrue(fetched.endswith("\r"))
        self.assertNotIn("\n", fetched)
        with self.assertRaises(ValueError):
            self.mod.parse_sha256sums_text(fetched, "_native.pyd")

        def _fake_download_valid(_repo, _tag, _asset, destination: Path, **_kwargs) -> None:
            destination.write_bytes(valid_crlf)

        with mock.patch.object(
            self.mod, "download_release_asset", side_effect=_fake_download_valid
        ):
            fetched_valid = self.mod.fetch_release_asset_text(
                "/tmp/repo", "v-test", "SHA256SUMS.txt"
            )
        self.assertEqual(fetched_valid, valid_crlf.decode())
        self.assertEqual(self.mod.parse_sha256sums_text(fetched_valid, "_native.pyd"), digest)

    def test_validate_native_binary_policy_markers(self) -> None:
        good = _pe_bytes()
        self.mod.validate_native_binary_bytes(good)
        with self.assertRaises(ValueError):
            self.mod.validate_native_binary_bytes(b"not-a-pe")
        with self.assertRaises(ValueError):
            self.mod.validate_native_binary_bytes(_pe_bytes(marker=b"OtherInit"))
        with self.assertRaises(ValueError):
            self.mod.validate_native_binary_bytes(_pe_bytes(machine=0xAA64))
        with self.assertRaises(ValueError):
            self.mod.validate_native_binary_bytes(_pe_bytes(extra=b"heuristic-v3"))

    def test_prebuilt_download_checksum_atomic_install_and_reverify(self) -> None:
        native_bytes = _pe_bytes()
        release, sums, digest = _native_release(native_bytes)
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            downloaded: list[Path] = []

            def _download(_asset: dict, dest: Path) -> None:
                downloaded.append(dest)
                dest.write_bytes(native_bytes)

            info = self.mod.sync_native_from_release(
                repo,
                release,
                download_asset=_download,
                fetch_asset_text=lambda name: sums if name == "SHA256SUMS.txt" else "",
                log=lambda _line: None,
            )
            native_path = repo / "src" / "balatro_fsd" / "_native.pyd"
            self.assertTrue(info["verified"])
            self.assertTrue(info["downloaded"])
            self.assertEqual(info["source"], "release")
            self.assertEqual(info["expected_sha256"], digest)
            self.assertEqual(native_path.read_bytes(), native_bytes)
            self.assertFalse(native_path.with_name("_native.pyd.part").exists())
            persisted_sums = repo / "artifacts" / "SHA256SUMS.txt"
            self.assertEqual(
                persisted_sums.read_bytes(), f"{digest}  _native.pyd\n".encode("ascii")
            )
            self.assertEqual(info["sha256sums_path"], str(persisted_sums))
            self.assertEqual(len(downloaded), 1)
            self.assertTrue(str(downloaded[0]).endswith(".part"))

            # Local matching file skips download (idempotent re-run).
            called = []
            again = self.mod.sync_native_from_release(
                repo,
                release,
                download_asset=lambda asset, dest: called.append((asset, dest)),
                fetch_asset_text=lambda _name: sums,
                log=lambda _line: None,
            )
            self.assertTrue(again["verified"])
            self.assertTrue(again["skipped"])
            self.assertFalse(again["downloaded"])
            self.assertEqual(called, [])

    def test_prebuilt_checksum_mismatch_and_corrupt_artifact_preserve_existing(self) -> None:
        good = _pe_bytes()
        release, sums, _digest = _native_release(good)
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            native_path = repo / "src" / "balatro_fsd" / "_native.pyd"
            native_path.parent.mkdir(parents=True)
            original = _pe_bytes(extra=b"old")
            native_path.write_bytes(original)
            with self.assertRaises(self.mod.ChecksumMismatchError):
                self.mod.sync_native_from_release(
                    repo,
                    release,
                    download_asset=lambda _asset, dest: dest.write_bytes(_pe_bytes(extra=b"evil")),
                    fetch_asset_text=lambda _name: sums,
                    log=lambda _line: None,
                )
            self.assertEqual(native_path.read_bytes(), original)
            self.assertFalse(native_path.with_name("_native.pyd.part").exists())

            # Correct checksum but invalid PE/x86_64 policy is rejected and preserves old file.
            bad = _pe_bytes(machine=0xAA64)
            bad_release, bad_sums, _bad_digest = _native_release(bad)
            with self.assertRaises(ValueError):
                self.mod.sync_native_from_release(
                    repo,
                    bad_release,
                    download_asset=lambda _asset, dest: dest.write_bytes(bad),
                    fetch_asset_text=lambda _name: bad_sums,
                    log=lambda _line: None,
                )
            self.assertEqual(native_path.read_bytes(), original)
            self.assertFalse(native_path.with_name("_native.pyd.part").exists())

    def test_prebuilt_missing_metadata_assets_raise(self) -> None:
        native_bytes = _pe_bytes()
        release, sums, _digest = _native_release(native_bytes)
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            with self.assertRaises(self.mod.ReleaseAssetMissingError):
                self.mod.sync_native_from_release(
                    repo,
                    {"tagName": "v", "body": "", "assets": [{"name": "_native.pyd"}]},
                    download_asset=lambda _asset, _dest: None,
                    fetch_asset_text=lambda _name: sums,
                    log=lambda _line: None,
                )
            with self.assertRaises(self.mod.ReleaseAssetMissingError):
                self.mod.sync_native_from_release(
                    repo,
                    {"tagName": "v", "body": "", "assets": [{"name": "SHA256SUMS.txt"}]},
                    download_asset=lambda _asset, _dest: None,
                    fetch_asset_text=lambda _name: sums,
                    log=lambda _line: None,
                )
            with self.assertRaises(ValueError):
                self.mod.sync_native_from_release(
                    repo,
                    release,
                    download_asset=lambda _asset, _dest: None,
                    fetch_asset_text=lambda _name: "bad sums",
                    log=lambda _line: None,
                )

    def test_prebuilt_dry_run_and_check_only_do_not_mutate(self) -> None:
        native_bytes = _pe_bytes()
        release, sums, _digest = _native_release(native_bytes)
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            logs: list[str] = []
            dry = self.mod.sync_native_from_release(
                repo,
                release,
                dry_run=True,
                download_asset=_raise_download,
                fetch_asset_text=lambda _name: sums,
                log=logs.append,
            )
            self.assertTrue(dry["dry_run"])
            self.assertFalse((repo / "src").exists())
            self.assertTrue(any("atomic" in line for line in logs))
            check = self.mod.sync_native_from_release(
                repo,
                release,
                check_only=True,
                download_asset=_raise_download,
                fetch_asset_text=lambda _name: sums,
                log=lambda _line: None,
            )
            self.assertEqual(check["reason"], "missing")
            self.assertFalse((repo / "src").exists())

    def test_checkpoint_sha_asset_preferred_over_release_body(self) -> None:
        release = {
            "tagName": "v-test",
            "body": f"checkpoint {ASSET_NAME} SHA-256: {SHA_B}",
            "assets": [
                {"name": ASSET_NAME, "size": len(CHECKPOINT_BYTES)},
                {"name": f"{ASSET_NAME}.sha256", "size": 100},
            ],
        }
        fetched: list[str] = []

        def _fetch(name: str) -> str:
            fetched.append(name)
            return f"{CHECKPOINT_SHA}  {ASSET_NAME}\n"

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            artifacts = repo / "artifacts"
            artifacts.mkdir()
            (artifacts / ASSET_NAME).write_bytes(CHECKPOINT_BYTES)
            info = self.mod.sync_checkpoint_from_release(
                repo,
                release,
                download_asset=_raise_download,
                fetch_asset_text=_fetch,
                log=lambda _line: None,
            )
            self.assertTrue(info["verified"])
            self.assertFalse(info["downloaded"])
            self.assertEqual(info["expected_sha256"], CHECKPOINT_SHA)
            self.assertEqual(fetched, [f"{ASSET_NAME}.sha256"])

    def test_companion_checksum_failure_does_not_silently_fallback_to_body(self) -> None:
        release = {
            "tagName": "v-test",
            "body": f"checkpoint {ASSET_NAME} SHA-256: {CHECKPOINT_SHA}",
            "assets": [
                {"name": ASSET_NAME, "size": len(CHECKPOINT_BYTES)},
                {"name": f"{ASSET_NAME}.sha256", "size": 100},
            ],
        }
        logs: list[str] = []
        with self.assertRaises(ValueError) as ctx:
            self.mod.extract_expected_sha256(
                release,
                ASSET_NAME,
                fetch_asset_text=lambda _name: "malformed checksum text",
                log=logs.append,
            )
        self.assertIn("Companion SHA-256 asset verification failed", str(ctx.exception))
        self.assertTrue(any("companion checksum rejected" in line for line in logs))

        logs.clear()
        with self.assertRaises(ValueError) as ctx2:
            self.mod.extract_expected_sha256(
                release,
                ASSET_NAME,
                fetch_asset_text=lambda _name: (_ for _ in ()).throw(RuntimeError("offline")),
                log=logs.append,
            )
        self.assertIn("download failed", str(ctx2.exception))
        self.assertTrue(any("download failed" in line for line in logs))

        # Companion asset present but no fetch callback also refuses body fallback.
        with self.assertRaises(ValueError) as ctx3:
            self.mod.extract_expected_sha256(release, ASSET_NAME)
        self.assertIn("refusing release-body fallback", str(ctx3.exception))

        # Valid strict companion checksum is accepted and logged.
        logs.clear()
        expected = self.mod.extract_expected_sha256(
            release,
            ASSET_NAME,
            fetch_asset_text=lambda _name: f"{CHECKPOINT_SHA}  {ASSET_NAME}\n",
            log=logs.append,
        )
        self.assertEqual(expected, CHECKPOINT_SHA)
        self.assertTrue(
            any("SHA-256 verified from companion checksum asset" in line for line in logs)
        )

    def test_sync_checkpoint_fails_when_companion_sha_asset_invalid(self) -> None:
        release = {
            "tagName": "v-test",
            "body": f"checkpoint {ASSET_NAME} SHA-256: {CHECKPOINT_SHA}",
            "assets": [
                {"name": ASSET_NAME, "size": len(CHECKPOINT_BYTES)},
                {"name": f"{ASSET_NAME}.sha256", "size": 100},
            ],
        }
        logs: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            with self.assertRaises(ValueError):
                self.mod.sync_checkpoint_from_release(
                    repo,
                    release,
                    download_asset=_raise_download,
                    fetch_asset_text=lambda _name: f"{CHECKPOINT_SHA} *_native-downloaded.pt\n",
                    log=logs.append,
                )
            self.assertFalse((repo / "artifacts" / ASSET_NAME).exists())
            self.assertTrue(any("companion checksum rejected" in line for line in logs))

    def test_bootstrap_dry_run_native_source_release_prints_release_plan_only(self) -> None:
        import os
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            env = os.environ.copy()
            env["PATH"] = ""
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(BOOTSTRAP_PATH),
                    "--repo-dir",
                    str(repo),
                    "--dry-run",
                    "--native-source",
                    "release",
                ],
                capture_output=True,
                text=True,
                env=env,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            output = proc.stdout + proc.stderr
            self.assertIn("--native-source release", output)
            self.assertIn("no local cargo build fallback", output)
            self.assertIn("would download release prebuilt _native.pyd", output)
            self.assertNotIn("PYO3_PYTHON=", output)
            self.assertFalse((repo / ".venv").exists())
            self.assertFalse((repo / "src").exists())

    def test_pinned_runtime_versions_and_verify_failures(self) -> None:
        self.assertEqual(self.mod.PYTHON_VERSION, "3.14")
        self.assertEqual(self.mod.TORCH_VERSION, "2.16.0")
        self.assertEqual(self.mod.NUMPY_VERSION, "2.5.4")
        self.assertIn("download.pytorch.org/whl/cu", self.mod.CUDA_INDEX_URL)
        self.assertIn("cu132", self.mod.CUDA_INDEX_URL)

        def _runner(torch_version: str, numpy_version: str, cuda: bool = False):
            payload = json.dumps(
                {"torch": torch_version, "numpy": numpy_version, "cuda": cuda}
            )
            return lambda *_a, **_kw: _Completed(0, payload + "\n")

        info = self.mod.verify_runtime_pins(
            "venv-python", runner=_runner("2.16.0+cpu", "2.5.4")
        )
        self.assertEqual(info["torch"], "2.16.0+cpu")
        self.assertEqual(info["numpy"], "2.5.4")
        with self.assertRaises(RuntimeError):
            self.mod.verify_runtime_pins(
                "venv-python", runner=_runner("2.15.0+cpu", "2.5.4")
            )
        with self.assertRaises(RuntimeError):
            self.mod.verify_runtime_pins(
                "venv-python", runner=_runner("2.16.0+cpu", "2.5.3")
            )
        with self.assertRaises(RuntimeError):
            self.mod.verify_runtime_pins(
                "venv-python", want_cuda=True, runner=_runner("2.16.0+cpu", "2.5.4", False)
            )
        self.assertTrue(
            self.mod.torch_is_usable(
                "venv-python",
                want_cuda=True,
                runner=_runner("2.16.0+cu132", "2.5.4", True),
            )
        )
        self.assertFalse(
            self.mod.torch_is_usable(
                "venv-python",
                want_cuda=False,
                runner=_runner("2.15.0+cpu", "2.5.4"),
            )
        )

    def test_bootstrap_venv_dry_run_and_install_use_pinned_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            logs: list[str] = []
            info = self.mod.bootstrap_venv(
                repo,
                dry_run=True,
                log=logs.append,
                which=lambda name: "/fake/uv" if name == "uv" else None,
            )
            text = "\n".join(logs)
            self.assertIn("torch==2.16.0", text)
            self.assertIn("numpy==2.5.4", text)
            self.assertEqual(info["pins"], {"torch": "2.16.0", "numpy": "2.5.4"})
            self.assertFalse((repo / ".venv").exists())

            venv_python = repo / ".venv" / "Scripts" / "python.exe"
            venv_python.parent.mkdir(parents=True)
            venv_python.write_bytes(b"")
            commands: list[list[str]] = []
            inspect_calls = {"count": 0}

            def _runner(args, **_kwargs):
                commands.append([str(part) for part in args])
                if "-c" in args and any("importlib.metadata" in str(part) for part in args):
                    inspect_calls["count"] += 1
                    if inspect_calls["count"] == 1:
                        return _Completed(1, "")
                    return _Completed(
                        0,
                        json.dumps({"torch": "2.16.0+cpu", "numpy": "2.5.4", "cuda": False}) + "\n",
                    )
                return _Completed(0, "")

            info2 = self.mod.bootstrap_venv(
                repo,
                log=lambda _line: None,
                runner=_runner,
                which=lambda name: "/fake/uv" if name == "uv" else None,
            )
            flat = [" ".join(command) for command in commands]
            self.assertTrue(any("torch==2.16.0" in line for line in flat), flat)
            self.assertTrue(any("numpy==2.5.4" in line for line in flat), flat)
            self.assertTrue(any("-e" in line and str(repo) in line for line in flat), flat)
            self.assertTrue(info2["installed"])
            self.assertEqual(info2["runtime"]["numpy"], "2.5.4")

    def test_main_prefers_prebuilt_native_and_explicit_logged_local_fallback(self) -> None:
        native_bytes = _pe_bytes()
        release, sums, _digest = _native_release(native_bytes)
        release["assets"] = list(release["assets"]) + [
            {"name": ASSET_NAME, "size": len(CHECKPOINT_BYTES)},
            {"name": f"{ASSET_NAME}.sha256", "size": 100},
        ]

        def _fake_fetch_text(_repo, _tag, asset_name, **_kwargs):
            if asset_name == "SHA256SUMS.txt":
                return sums
            if asset_name == f"{ASSET_NAME}.sha256":
                return f"{CHECKPOINT_SHA}  {ASSET_NAME}\n"
            raise AssertionError(asset_name)

        def _fake_download(_repo, _tag, asset, destination, **_kwargs):
            Path(destination).write_bytes(
                native_bytes if asset["name"] == "_native.pyd" else CHECKPOINT_BYTES
            )

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            logs: list[str] = []
            with (
                mock.patch.object(
                    self.mod,
                    "bootstrap_venv",
                    return_value={"python": "/fake/venv/python"},
                ),
                mock.patch.object(self.mod, "fetch_release_json", return_value=release),
                mock.patch.object(
                    self.mod, "fetch_release_asset_text", side_effect=_fake_fetch_text
                ),
                mock.patch.object(
                    self.mod, "download_release_asset", side_effect=_fake_download
                ),
                mock.patch.object(
                    self.mod, "run_setup_zero_shell", return_value={"ran": True}
                ),
                mock.patch.object(
                    self.mod,
                    "bootstrap_native",
                    side_effect=AssertionError("local build must not run for valid prebuilt"),
                ),
            ):
                rc = self.mod.main(
                    ["--repo-dir", str(repo)],
                    log=logs.append,
                    which=lambda name: f"/fake/{name}",
                    runner=lambda *_a, **_kw: _Completed(0, ""),
                )
            self.assertEqual(rc, 0)
            self.assertEqual(
                (repo / "src" / "balatro_fsd" / "_native.pyd").read_bytes(), native_bytes
            )
            self.assertEqual(
                (repo / "artifacts" / ASSET_NAME).read_bytes(), CHECKPOINT_BYTES
            )
            self.assertTrue(
                any("Downloaded and verified release prebuilt" in line for line in logs)
            )

        # Missing prebuilt asset: auto logs WARN and falls back to local build.
        release_no_native, _ = _checkpoint_release(include_native=False)
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            native_path = repo / "src" / "balatro_fsd" / "_native.pyd"
            logs = []
            called: list[dict] = []

            def _fake_local_native(_repo, _python, **kwargs):
                called.append(kwargs)
                native_path.parent.mkdir(parents=True, exist_ok=True)
                native_path.write_bytes(_pe_bytes(extra=b"local"))
                return {"built": True, "path": str(native_path), "source": "local"}

            with (
                mock.patch.object(
                    self.mod,
                    "bootstrap_venv",
                    return_value={"python": "/fake/venv/python"},
                ),
                mock.patch.object(
                    self.mod, "fetch_release_json", return_value=release_no_native
                ),
                mock.patch.object(
                    self.mod, "fetch_release_asset_text", side_effect=_fake_fetch_text
                ),
                mock.patch.object(
                    self.mod, "download_release_asset", side_effect=_fake_download
                ),
                mock.patch.object(
                    self.mod, "run_setup_zero_shell", return_value={"ran": True}
                ),
                mock.patch.object(
                    self.mod, "bootstrap_native", side_effect=_fake_local_native
                ),
            ):
                rc = self.mod.main(
                    ["--repo-dir", str(repo)],
                    log=logs.append,
                    which=lambda name: f"/fake/{name}",
                    runner=lambda *_a, **_kw: _Completed(0, ""),
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(called), 1)
            self.assertTrue(called[0].get("rebuild_native"))
            self.assertTrue(
                any("WARN release prebuilt unavailable/invalid" in line for line in logs)
            )
            self.assertTrue(any("falling back to local build" in line for line in logs))

        # Strict release-only policy fails instead of silently using local build.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            with (
                mock.patch.object(
                    self.mod,
                    "bootstrap_venv",
                    return_value={"python": "/fake/venv/python"},
                ),
                mock.patch.object(
                    self.mod, "fetch_release_json", return_value=release_no_native
                ),
                mock.patch.object(
                    self.mod, "fetch_release_asset_text", side_effect=_fake_fetch_text
                ),
                mock.patch.object(
                    self.mod,
                    "bootstrap_native",
                    side_effect=AssertionError("strict release policy must not build locally"),
                ),
            ):
                with self.assertRaises(self.mod.ReleaseAssetMissingError):
                    self.mod.main(
                        ["--repo-dir", str(repo), "--native-source", "release"],
                        log=lambda _line: None,
                        which=lambda name: f"/fake/{name}",
                        runner=lambda *_a, **_kw: _Completed(0, ""),
                    )


class Win11PackagingPinsAndContractsTest(unittest.TestCase):
    def test_pinned_versions_are_documented_and_scripts_are_unpinned_free(self) -> None:
        install = INSTALL_PS1.read_text(encoding="utf-8")
        launcher = LAUNCHER_PS1.read_text(encoding="utf-8")
        server = SERVER_PS1.read_text(encoding="utf-8")
        release_doc = RELEASE_DOC.read_text(encoding="utf-8")
        adapter_doc = ADAPTER_DOC.read_text(encoding="utf-8")
        readme = README.read_text(encoding="utf-8")

        for needle in (
            '$script:PinnedLovelyTag = "v0.10.0"',
            '$script:PinnedLovelyAssetName = "lovely-x86_64-pc-windows-msvc.zip"',
            "7f481f984ab8ee633c90ce18220c88a2da8f93ca86b6c3e3ff70a725c05807ab",
            "6f707d32ff022f155584340bfb19cd93205cb47234e8bec80ccfc747222dfea2",
            '$script:PinnedSteamoddedTag = "26.1223.0"',
            "980e5264ca22200bc219856d082e51656c1230be",
            '$script:PinnedBalatroBotTag = "v1.5.2"',
            "9052d76f14723293f6c6b2cecaa791a5c4ae68f3",
            '$script:PinnedBalatroBotPackage = "balatrobot==1.5.2"',
            '$script:PinnedTorchVersion = "2.16.0"',
            '$script:PinnedNumpyVersion = "2.5.4"',
        ):
            self.assertIn(needle, install, needle)
        self.assertNotIn("releases/latest", install)
        self.assertRegex(install, r'git.*clone.*--branch.*PinnedSteamoddedTag')
        self.assertRegex(install, r'git.*clone.*--branch.*PinnedBalatroBotTag')
        self.assertIn('"--branch", $script:PinnedSteamoddedTag', install)
        self.assertIn('"--branch", $script:PinnedBalatroBotTag', install)
        self.assertIn("PinnedSteamoddedCommit", install)
        self.assertIn("PinnedBalatroBotCommit", install)

        for needle in (
            '$script:PinnedBalatroBotPackage = "balatrobot==1.5.2"',
            '$script:PinnedTorchVersion = "2.16.0"',
            '$script:PinnedNumpyVersion = "2.5.4"',
        ):
            self.assertIn(needle, launcher, needle)
        self.assertIn("Sync-ReleaseNative", launcher)
        self.assertIn("Ensure-BalatroBotServer", launcher)
        self.assertIn("SHA256SUMS.txt", launcher)
        self.assertIn("Test-SafeReleaseFileName", launcher)
        self.assertIn("Test-SafeShaAssetName", launcher)
        self.assertIn("Test-BalatroBotServerHealth", launcher)
        self.assertIn("balatrobot serve", launcher)
        self.assertNotRegex(launcher, r"uvx\s+balatrobot")
        self.assertIn("releases/latest", launcher)
        self.assertNotIn("gh release", launcher)
        self.assertNotIn("Get-Command gh", launcher)
        self.assertIn(r'Join-Path $script:ArtifactsDir ".tmp\native"', launcher)
        # Main flow order: prebuilt native sync -> server health/start -> agent launch.
        main_marker = "$script:RepoRoot = Resolve-RepoRoot -Explicit $RepoRoot"
        main_text = launcher[launcher.index(main_marker) :]
        self.assertLess(
            main_text.index("Sync-ReleaseNative -ReleaseInfo"),
            main_text.index("Ensure-BalatroBotServer -Url"),
        )
        self.assertLess(
            main_text.index("Ensure-BalatroBotServer -Url"),
            main_text.index("Start-Process @startParams"),
        )
        self.assertIn(
            "BalatroBot server not healthy after start/healthcheck; "
            "continuing with agent --wait-for-server",
            main_text,
        )

        for needle in (
            '$script:PinnedBalatroBotPackage = "balatrobot==1.5.2"',
            "Test-BalatroBotServerHealth",
            "balatrobot\", \"serve\"",
            "method\":\"health\"",
            "Start-Process",
            "PinnedBalatroBotCommit",
        ):
            self.assertIn(needle, server, needle)
        self.assertNotRegex(server, r"uvx\s+balatrobot")

        # Lua Exporter + HUD installed and version-checked alongside external mods.
        self.assertIn("Install-BalatroFsdMods", install)
        self.assertIn("Install-FsdModDirectory", install)
        self.assertIn("Read-ModManifest", install)
        self.assertIn("BalatroFSD_Exporter", install)
        self.assertIn("BalatroFSD_HUD", install)
        self.assertIn("BalatroFSD_Exporter.json", install)
        self.assertIn("BalatroFSD_HUD.json", install)
        external_fn = install[install.index("function Install-ExternalMods") :]
        self.assertIn("Install-BalatroFsdMods", external_fn)
        self.assertIn("Test-SteamoddedPinnedVersion", install)
        self.assertIn("Test-BalatroBotPinnedVersion", install)
        self.assertIn("fsd_pinned_commit.txt", install)

        # Docs reflect release asset alignment, pins, and start order.
        for doc_name, text in (
            ("RELEASE.md", release_doc),
            ("adapter doc", adapter_doc),
            ("README.md", readme),
        ):
            self.assertIn("SHA256SUMS.txt", text, doc_name)
            self.assertIn("_native.pyd", text, doc_name)
            self.assertIn(".sha256", text, doc_name)
            self.assertIn("balatrobot==1.5.2", text, doc_name)
        self.assertIn("26.1223.0", release_doc)
        self.assertIn("v0.10.0", release_doc)
        self.assertIn(
            "7f481f984ab8ee633c90ce18220c88a2da8f93ca86b6c3e3ff70a725c05807ab", release_doc
        )
        self.assertIn("980e5264ca22200bc219856d082e51656c1230be", release_doc)
        self.assertIn("9052d76f14723293f6c6b2cecaa791a5c4ae68f3", release_doc)
        self.assertIn("start_balatrobot_server.ps1", adapter_doc)
        self.assertIn("start_balatrobot_server.ps1", readme)
        self.assertIn("health", adapter_doc.lower())

    def test_checkpoint_integrity_powershell_strict_contracts(self) -> None:
        from tests.unit.test_win11_live_autolaunch import _extract_ps_function

        launcher = LAUNCHER_PS1.read_text(encoding="utf-8")
        install = INSTALL_PS1.read_text(encoding="utf-8")
        release_doc = RELEASE_DOC.read_text(encoding="utf-8")

        checkpoint_fn = _extract_ps_function(launcher, "Test-CheckpointFile")
        guard = (
            "if (-not $ExpectedDigest -or "
            "($ExpectedDigest -notmatch '^[0-9a-f]{64}$')) { return $false }"
        )
        self.assertIn(guard, checkpoint_fn)
        self.assertLess(checkpoint_fn.index(guard), checkpoint_fn.index("Get-FileHash"))
        self.assertIn("Get-FileHash -LiteralPath $Path -Algorithm SHA256", checkpoint_fn)
        self.assertIn("$hash -ne $ExpectedDigest", checkpoint_fn)
        self.assertNotIn("[0-9a-fA-F]", checkpoint_fn)

        parse_fn = _extract_ps_function(launcher, "Parse-CheckpointSha256File")
        self.assertIn('if ($raw.EndsWith("`r`n")) {', parse_fn)
        self.assertIn('} elseif ($raw.EndsWith("`n")) {', parse_fn)
        self.assertIn("if (-not $line -or ($line -match '[\\r\\n]')) { return $null }", parse_fn)
        self.assertIn(
            'if ($line -notmatch ("^([0-9a-f]{64})  " + $escaped + "$")) { return $null }',
            parse_fn,
        )
        self.assertNotIn("TrimEnd", parse_fn)
        self.assertNotIn("[0-9a-fA-F]", parse_fn)

        local_fn = _extract_ps_function(launcher, "Resolve-NewestLocalCheckpoint")
        self.assertIn("$sidecarPath = $candidate + \".sha256\"", local_fn)
        self.assertIn(
            "Parse-CheckpointSha256File -Path $sidecarPath -AssetName $candidateName",
            local_fn,
        )
        self.assertIn(
            "refusing unverified local checkpoint without valid companion .sha256",
            local_fn,
        )
        self.assertIn(
            "refusing local checkpoint failing SHA-256 verification against companion .sha256",
            local_fn,
        )
        self.assertIn(
            "Test-CheckpointFile -Path $candidate -ExpectedDigest $sidecarDigest", local_fn
        )
        self.assertNotIn("Test-CheckpointFile -Path $candidate)", local_fn)

        sync_fn = _extract_ps_function(launcher, "Sync-ReleaseCheckpoint")
        self.assertIn("Parse-CheckpointSha256File -Path $stagedSha -AssetName $asset", sync_fn)
        self.assertIn("release HTTPS download failed for checksum asset", sync_fn)
        self.assertIn(
            "Invoke-GitHubReleaseAssetDownload -ReleaseInfo $ReleaseInfo -AssetName $shaAsset",
            sync_fn,
        )
        self.assertIn("failed strict SHA-256 parse of checkpoint checksum asset", sync_fn)
        self.assertIn("refusing unverified checkpoint", sync_fn)
        self.assertIn(
            "no valid release digest metadata or .sha256 asset; not downloading, "
            "installing, or accepting unverified file",
            sync_fn,
        )
        self.assertIn(
            "existing local checkpoint failed verified size/SHA-256 validation; "
            "refusing unverified file",
            sync_fn,
        )
        self.assertIn("checkpoint already present locally and SHA-256 verified", sync_fn)
        self.assertIn("downloaded checkpoint failed verified size/SHA-256 validation", sync_fn)
        self.assertIn("downloaded verified checkpoint", sync_fn)
        # Refusal on missing digest precedes any release .pt download/move.
        refusal_index = sync_fn.index("if (-not $expectedDigest) {")
        download_call = (
            "Invoke-GitHubReleaseAssetDownload -ReleaseInfo $ReleaseInfo -AssetName $asset"
        )
        self.assertLess(refusal_index, sync_fn.index(download_call))
        self.assertIn("return (Resolve-NewestLocalCheckpoint)", sync_fn[refusal_index:])
        self.assertIn(
            "Test-CheckpointFile -Path $final -ExpectedSize $expectedSize "
            "-ExpectedDigest $expectedDigest",
            sync_fn,
        )
        self.assertIn(
            "Test-CheckpointFile -Path $stagedPath -ExpectedSize $expectedSize "
            "-ExpectedDigest $expectedDigest",
            sync_fn,
        )
        self.assertNotIn("Test-CheckpointFile -Path $final)", sync_fn)
        self.assertNotIn("Test-CheckpointFile -Path $stagedPath)", sync_fn)
        self.assertNotIn("Remove-Item -LiteralPath $final", sync_fn)
        self.assertIn("Install-VerifiedCheckpointAtomic", sync_fn)
        self.assertIn("Write-CheckpointSha256Sidecar", sync_fn)
        self.assertIn(
            "no release digest metadata and no valid companion .sha256 asset",
            sync_fn,
        )
        self.assertIn(
            "checkpoint download failed safely; falling back to verified local .pt", sync_fn
        )
        launch_fn = _extract_ps_function(launcher, "Get-LatestReleasePlan")
        self.assertNotIn(".sha256.txt", launch_fn)
        self.assertIn('$selected.Name + ".sha256"', launch_fn)

        native_fn = _extract_ps_function(launcher, "Sync-ReleaseNative")
        self.assertIn('$tmpNative = ""', native_fn)
        self.assertLess(native_fn.index('$tmpNative = ""'), native_fn.index("try {"))
        self.assertIn(
            "Move-Item -LiteralPath $tmpNative -Destination $nativePath -Force", native_fn
        )
        self.assertIn("if ($tmpNative -and (Test-Path -LiteralPath $tmpNative))", native_fn)
        self.assertGreater(
            native_fn.index("if ($tmpNative -and (Test-Path -LiteralPath $tmpNative))"),
            native_fn.index("Move-Item -LiteralPath $tmpNative -Destination $nativePath -Force"),
        )
        self.assertIn(
            "$expectedNativeSha = Parse-CheckpointSha256File "
            "-Path $stagedSums -AssetName $nativeAsset",
            native_fn,
        )
        self.assertIn(
            "release SHA256SUMS.txt failed strict single-line format validation", native_fn
        )
        self.assertNotIn("TrimEnd", native_fn)
        self.assertNotIn("rawSumsText", native_fn)
        self.assertNotIn("[0-9a-fA-F]", native_fn)
        self.assertIn('Join-Path $script:ArtifactsDir "SHA256SUMS.txt"', native_fn)
        self.assertIn("WriteAllText($sumsCachePath", native_fn)

        rebuild_fn = _extract_ps_function(launcher, "Invoke-ConditionalNativeRebuild")
        self.assertIn('$tmpNative = ""', rebuild_fn)
        self.assertIn('$tmpStamp = ""', rebuild_fn)
        move_native = "Move-Item -LiteralPath $tmpNative -Destination $Decision.NativePath -Force"
        move_stamp = "Move-Item -LiteralPath $tmpStamp -Destination $Decision.StampPath -Force"
        self.assertIn(move_native, rebuild_fn)
        self.assertIn(move_stamp, rebuild_fn)
        self.assertIn("if ($tmpNative -and (Test-Path -LiteralPath $tmpNative))", rebuild_fn)
        self.assertIn("if ($tmpStamp -and (Test-Path -LiteralPath $tmpStamp))", rebuild_fn)
        self.assertGreater(
            rebuild_fn.index("if ($tmpNative -and (Test-Path -LiteralPath $tmpNative))"),
            rebuild_fn.index(move_native),
        )
        self.assertGreater(
            rebuild_fn.index("if ($tmpStamp -and (Test-Path -LiteralPath $tmpStamp))"),
            rebuild_fn.index(move_stamp),
        )

        mod_fn = _extract_ps_function(install, "Install-FsdModDirectory")
        dry_index = mod_fn.index("if ($script:DryRun) {")
        self.assertLess(dry_index, mod_fn.index("Read-ModManifest"))
        self.assertLess(dry_index, mod_fn.index('throw "Repository mod directory not found'))
        self.assertIn("checkout not present yet; would install $ModFolder", mod_fn)
        self.assertLess(
            mod_fn.index("checkout not present yet"),
            mod_fn.index("Read-ModManifest"),
        )

        lovely_fn = _extract_ps_function(install, "Install-LovelyInjector")
        self.assertIn("$tmpLovely = $null", lovely_fn)
        staging_decl = lovely_fn.index("$stagingDir = $null")
        self.assertGreater(lovely_fn.index("$tmpLovely = $null"), staging_decl)
        self.assertLess(
            lovely_fn.index("$tmpLovely = $null"),
            lovely_fn.index("try {", staging_decl),
        )
        self.assertIn(
            "Move-Item -LiteralPath $tmpLovely -Destination $lovelyTarget -Force", lovely_fn
        )
        self.assertIn(
            "if ($tmpLovely -and (Test-Path -LiteralPath $tmpLovely))",
            lovely_fn,
        )
        self.assertGreater(
            lovely_fn.index("if ($tmpLovely -and (Test-Path -LiteralPath $tmpLovely))"),
            lovely_fn.index("Move-Item -LiteralPath $tmpLovely -Destination $lovelyTarget -Force"),
        )
        self.assertIn(
            "gh release create <tag> artifacts/<checkpoint>.pt "
            "artifacts/<checkpoint>.pt.sha256",
            release_doc,
        )
        self.assertIn("Exactly one entry is required", release_doc)
        self.assertIn("refuses that checkpoint path", release_doc)
        self.assertIn("at most a single trailing LF or CRLF", release_doc)
        self.assertNotIn(".Trim()", release_doc)
        self.assertNotIn(".strip()", release_doc)
        workflow = RELEASE_WORKFLOW.read_text(encoding="utf-8")
        self.assertIn('if raw.endswith("\\r\\n"):', workflow)
        self.assertIn('if not line or "\\r" in line or "\\n" in line:', workflow)
        self.assertIn(
            'raw = (root / "SHA256SUMS.txt").read_bytes().decode("utf-8")', workflow
        )
        self.assertNotIn('SHA256SUMS.txt").read_text(', workflow)
        self.assertNotIn(".splitlines()", workflow)
        self.assertIn(
            'raw = pathlib.Path("SHA256SUMS.txt").read_bytes().decode("utf-8")',
            release_doc,
        )
        self.assertNotIn('SHA256SUMS.txt").read_text(', release_doc)

    def test_powershell_top_level_functions_are_unique_in_every_script(self) -> None:
        from tests.unit.test_win11_live_autolaunch import _extract_ps_function

        script_paths = sorted((ROOT / "scripts" / "win11").glob("*.ps1"))
        self.assertTrue(script_paths)
        for path in script_paths:
            text = path.read_text(encoding="utf-8")
            names = re.findall(r"(?m)^function\s+([A-Za-z0-9_-]+)\s*\{", text)
            if not names:
                continue
            duplicates = sorted({name for name in names if names.count(name) > 1})
            self.assertEqual(duplicates, [], f"duplicate functions in {path}: {duplicates}")
            for name in sorted(set(names)):
                _extract_ps_function(text, name)
        with self.assertRaises(AssertionError):
            _extract_ps_function("function Foo {\n}\nfunction Foo {\n}\n", "Foo")

    def test_release_workflow_windows_import_smoke_and_docs(self) -> None:
        workflow = RELEASE_WORKFLOW.read_text(encoding="utf-8")
        release_doc = RELEASE_DOC.read_text(encoding="utf-8")
        self.assertIn("runs-on: windows-latest", workflow)
        self.assertIn("Import smoke test built _native.pyd on Windows runner", workflow)
        self.assertIn("PYTHONPATH: ${{ github.workspace }}\\src", workflow)
        self.assertIn('"numpy==2.5.4"', workflow)
        self.assertIn("from balatro_fsd import _native", workflow)
        self.assertIn("_native.hybrid_obs_dim()", workflow)
        self.assertIn("if ($LASTEXITCODE -ne 0)", workflow)
        self.assertIn("throw \"Windows _native.pyd import smoke failed", workflow)
        smoke_index = workflow.index("Import smoke test built _native.pyd")
        upload_index = workflow.index("Upload Windows native artifact")
        stage_index = workflow.index("Stage _native.pyd, verify policy")
        self.assertLess(stage_index, smoke_index)
        self.assertLess(smoke_index, upload_index)
        for needle in (
            ".pt.sha256",
            "Required Release Note Fields",
            "release notes",
            "Windows install precedence",
            "GOLD_BENCH_0..499",
            "WHITE_100",
            "privileged=None",
            "numpy==2.5.4",
            "torch==2.16.0",
        ):
            self.assertIn(needle.lower(), release_doc.lower(), needle)
        self.assertIn("Import smoke", release_doc) if "Import smoke" in release_doc else None
        self.assertIn("import smoke", release_doc.lower())


if __name__ == "__main__":
    unittest.main()
