"""CPU-only tests for Windows 11 auto native binary + mod sync updater."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.live import native_updater as nu
from tests.unit.test_win11_live_autolaunch import (
    _assert_ps_delimiters_balanced,
    _extract_ps_block,
    _extract_ps_function,
    _lua_static_syntax_check,
    _ps_main,
)

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

REPO = Path(__file__).resolve().parents[2]
LAUNCHER_PATH = REPO / "scripts" / "win11" / "sync_and_launch_live.ps1"
HUD_LUA_PATH = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
RESTART_NOTICE = "Mod updated - applies on next restart"
DEFAULT_PE_SYMBOLS = (
    b"PyInit__native",
    b"AnytimePimcSession",
    b"PimcCancelHandle",
    b"AnytimePimcResult",
    b"NativeHybridVecEnv",
    b"NativeEvalArena",
    b"balatro_fsd._native",
)


class _Completed:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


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


def _pe_bytes(
    *,
    symbols: tuple[bytes, ...] = DEFAULT_PE_SYMBOLS,
    extra: bytes = b"",
    machine: int = 0x8664,
) -> bytes:
    data = bytearray(2048)
    data[0:2] = b"MZ"
    pe_offset = 128
    struct.pack_into("<I", data, 0x3C, pe_offset)
    data[pe_offset : pe_offset + 4] = b"PE\0\0"
    struct.pack_into("<H", data, pe_offset + 4, machine)
    payload = bytearray(b"\x00" * 8)
    for symbol in symbols:
        payload += symbol + b"\x00\x00"
    if extra:
        payload += extra
    start = pe_offset + 32
    end = start + len(payload)
    if end > len(data):
        data.extend(b"\x00" * (end - len(data)))
    data[start:end] = payload
    return bytes(data)


def _release(
    pe_bytes: bytes = b"",
    *,
    tag: str = "v-test-release",
    published: str = "2026-01-01T00:00:00Z",
    include_native: bool = True,
    include_sums: bool = True,
    sums_text: str | None = None,
) -> tuple[dict[str, Any], str, str]:
    digest = hashlib.sha256(pe_bytes).hexdigest()
    sums = f"{digest}  _native.pyd\n" if sums_text is None else sums_text
    assets: list[dict[str, Any]] = []
    if include_native:
        assets.append({"name": "_native.pyd", "size": len(pe_bytes)})
    if include_sums:
        assets.append({"name": "SHA256SUMS.txt", "size": len(sums)})
    return (
        {"tagName": tag, "publishedAt": published, "assets": assets},
        sums,
        digest,
    )


def _callbacks(
    pe_bytes: bytes,
    sums_text: str | None,
    *,
    fetch_error: Exception | None = None,
    download_error: Exception | None = None,
) -> tuple[Any, Any, dict[str, list[Any]]]:
    calls: dict[str, list[Any]] = {"fetch": [], "download": []}

    def fetch(name: str) -> str:
        calls["fetch"].append(name)
        if fetch_error is not None:
            raise fetch_error
        if sums_text is None:
            raise FileNotFoundError("SHA256SUMS.txt")
        return sums_text

    def download(asset: Any, destination: Path) -> None:
        calls["download"].append((dict(asset), Path(destination)))
        if download_error is not None:
            raise download_error
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(pe_bytes)

    return fetch, download, calls


def _write_native(repo: Path, data: bytes) -> Path:
    path = repo / "src" / "balatro_fsd" / "_native.pyd"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _make_mods(repo: Path) -> None:
    exporter = repo / "mods" / "BalatroFSD_Exporter"
    hud = repo / "mods" / "BalatroFSD_HUD"
    exporter.mkdir(parents=True, exist_ok=True)
    hud.mkdir(parents=True, exist_ok=True)
    (exporter / "BalatroFSD_Exporter.lua").write_text("return 'exporter-v1'\n", encoding="utf-8")
    (exporter / "BalatroFSD_Exporter.json").write_text('{"version":"0.1.0"}\n', encoding="utf-8")
    (hud / "BalatroFSD_HUD.lua").write_text("return 'hud-v1'\n", encoding="utf-8")
    (hud / "BalatroFSD_HUD.json").write_text('{"version":"0.2.0"}\n', encoding="utf-8")


def _record_statuses() -> tuple[list[dict[str, Any]], Any]:
    statuses: list[dict[str, Any]] = []
    original = nu.write_status

    def spy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        payload = original(*args, **kwargs)
        statuses.append(payload)
        return payload

    return statuses, mock.patch.object(nu, "write_status", side_effect=spy)


def _run_native(
    repo: Path,
    release: dict[str, Any] | None,
    fetch: Any,
    download: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    return nu.run_update(
        repo,
        release=release,
        fetch_asset_text=fetch,
        download_asset=download,
        sync_mods_enabled=kwargs.pop("sync_mods_enabled", False),
        allow_dev_build=kwargs.pop("allow_dev_build", False),
        which=kwargs.pop("which", lambda _name: None),
        now_fn=kwargs.pop("now_fn", lambda: 1_700_000_000.0),
        sleep_fn=kwargs.pop("sleep_fn", lambda _seconds: None),
        **kwargs,
    )


class ReleaseNativeUpdateTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_release_download_verify_and_atomic_replace_success(self) -> None:
        repo = self.tmp / "repo"
        old_pe = _pe_bytes(extra=b"OLD-BINARY")
        _write_native(repo, old_pe)
        new_pe = _pe_bytes(extra=b"NEW-BINARY")
        release, sums, digest = _release(new_pe)
        fetch, download, calls = _callbacks(new_pe, sums)
        statuses, patcher = _record_statuses()
        with patcher:
            result = _run_native(repo, release, fetch, download)
        self.assertEqual(result["phase"], "updated")
        self.assertEqual(result["outcome"], "updated_restart_required")
        self.assertTrue(result["native_updated"])
        self.assertTrue(result["native_ready"])
        self.assertTrue(result["restart_required"])
        self.assertEqual(result["notice"], nu.NATIVE_RESTART_NOTICE)
        self.assertEqual(result["source"], "release")
        self.assertEqual(
            result["message"],
            "Native binary updated - applies on next restart",
        )
        self.assertEqual(result["native_sha256"], digest)
        phases = [item["phase"] for item in statuses]
        for needed in ("checking", "downloading", "verifying", "copying", "updated"):
            self.assertIn(needed, phases)
        self.assertEqual(calls["fetch"], ["SHA256SUMS.txt"])
        self.assertEqual(len(calls["download"]), 1)
        asset, dest = calls["download"][0]
        self.assertEqual(asset["name"], "_native.pyd")
        native_path = repo / "src" / "balatro_fsd" / "_native.pyd"
        self.assertEqual(dest.parent.resolve(), native_path.parent.resolve())
        self.assertNotEqual(dest.resolve(), native_path.resolve())
        self.assertEqual(native_path.read_bytes(), new_pe)
        self.assertFalse(list(native_path.parent.glob("*.tmp*")))
        self.assertFalse(list(native_path.parent.glob("*.bak")))

        status_file = repo / "artifacts" / nu.DEFAULT_STATUS_FILENAME
        saved = nu.read_status(status_file)
        self.assertIsNotNone(saved)
        assert saved is not None
        self.assertEqual(saved["schema"], nu.STATUS_SCHEMA)
        self.assertEqual(saved["phase"], "updated")
        self.assertEqual(saved["native_sha256"], digest)
        self.assertEqual(saved["notice"], nu.NATIVE_RESTART_NOTICE)
        self.assertTrue(saved["restart_required"])
        self.assertEqual(
            (repo / "artifacts" / "SHA256SUMS.txt").read_text(encoding="ascii"),
            f"{digest}  _native.pyd\n",
        )
        state = json.loads(
            (repo / "artifacts" / "native_update_state.json").read_text(encoding="utf-8")
        )
        self.assertEqual(state["schema"], nu.NATIVE_STATE_SCHEMA)
        self.assertEqual(state["sha256"], digest)
        self.assertEqual(state["source"], "release")
        local = nu.check_local_native(repo)
        self.assertTrue(local["valid"], local)
        self.assertEqual(local["sha256"], digest)
        self.assertTrue(local["sha_match"])

    def test_release_preferred_even_when_local_source_is_newer(self) -> None:
        repo = self.tmp / "repo"
        _write_native(repo, _pe_bytes(extra=b"OLD"))
        new_pe = _pe_bytes(extra=b"NEW")
        release, sums, _digest = _release(new_pe)
        fetch, download, _calls = _callbacks(new_pe, sums)
        cargo_calls: list[Any] = []

        def git_runner(cmd: list[str], **_kwargs: Any) -> _Completed:
            if "rev-list" in cmd:
                return _Completed(0, "5\n", "")
            return _Completed(1, "", "")

        def cargo_runner(cmd: list[str], **_kwargs: Any) -> _Completed:
            cargo_calls.append(cmd)
            return _Completed(0, "", "")

        result = _run_native(
            repo,
            release,
            fetch,
            download,
            allow_dev_build=True,
            which=lambda name: "/fake/cargo" if name == "cargo" else None,
            git_runner=git_runner,
            cargo_runner=cargo_runner,
        )
        self.assertEqual(result["phase"], "updated")
        self.assertEqual(result["source"], "release")
        self.assertEqual(cargo_calls, [])

    def test_atomic_replace_retries_and_fallback_backup_swap(self) -> None:
        target = self.tmp / "native.bin"
        real_replace = os.replace
        target.write_bytes(b"old")
        direct_calls = {"n": 0}

        def flaky(src: Any, dst: Any) -> None:
            if Path(dst) == target and Path(src).name.startswith(target.name + ".tmp."):
                direct_calls["n"] += 1
                if direct_calls["n"] <= 1:
                    raise PermissionError("locked")
            real_replace(src, dst)

        with mock.patch.object(nu.os, "replace", side_effect=flaky):
            nu._atomic_install_bytes(b"new", target, retries=3, sleep_fn=lambda _s: None)
        self.assertEqual(target.read_bytes(), b"new")
        self.assertGreaterEqual(direct_calls["n"], 2)
        self.assertFalse(list(self.tmp.glob("*.tmp*")))
        self.assertFalse(list(self.tmp.glob("*.bak")))

        # Fallback: direct replace onto an existing target keeps failing; move
        # old aside to backup, install, then remove backup.
        target.write_bytes(b"old2")
        direct_calls["n"] = 0

        def locked_while_target_exists(src: Any, dst: Any) -> None:
            if (
                Path(dst) == target
                and Path(src).name.startswith(target.name + ".tmp.")
                and target.exists()
            ):
                direct_calls["n"] += 1
                raise PermissionError("sharing violation")
            real_replace(src, dst)

        with mock.patch.object(
            nu.os, "replace", side_effect=locked_while_target_exists
        ):
            nu._atomic_install_bytes(b"new2", target, retries=2, sleep_fn=lambda _s: None)
        self.assertEqual(target.read_bytes(), b"new2")
        self.assertGreaterEqual(direct_calls["n"], 2)
        self.assertFalse(list(self.tmp.glob("*.bak")))

    def test_atomic_replace_failure_restores_old_binary(self) -> None:
        target = self.tmp / "native.bin"
        target.write_bytes(b"old")
        real_replace = os.replace

        def fail_install_and_restore(src: Any, dst: Any) -> None:
            if (
                Path(dst) == target
                and Path(src).name.startswith(target.name + ".tmp.")
            ):
                raise PermissionError("install blocked")
            real_replace(src, dst)

        with mock.patch.object(nu.os, "replace", side_effect=fail_install_and_restore):
            with self.assertRaises(PermissionError):
                nu._atomic_install_bytes(
                    b"new", target, retries=2, sleep_fn=lambda _s: None
                )
        self.assertEqual(target.read_bytes(), b"old")
        self.assertFalse(target.with_name(target.name + ".bak").exists())
        self.assertFalse(list(self.tmp.glob("*.tmp*")))

    def test_release_up_to_date_skips_download_and_refreshes_markers(self) -> None:
        repo = self.tmp / "repo"
        pe = _pe_bytes(extra=b"CURRENT")
        native_path = _write_native(repo, pe)
        release, sums, digest = _release(pe)
        fetch, download, calls = _callbacks(pe, sums)
        result = _run_native(repo, release, fetch, download)
        self.assertEqual(result["phase"], "idle")
        self.assertEqual(result["outcome"], "up_to_date")
        self.assertEqual(result["message"], "Up to date")
        self.assertTrue(result["native_ready"])
        self.assertFalse(result["native_updated"])
        self.assertFalse(result["restart_required"])
        self.assertEqual(result["notice"], "")
        self.assertEqual(calls["fetch"], ["SHA256SUMS.txt"])
        self.assertEqual(calls["download"], [])
        self.assertEqual(native_path.read_bytes(), pe)
        local = nu.check_local_native(repo)
        self.assertTrue(local["valid"], local)
        self.assertEqual(local["sha256"], digest)

    def test_release_same_binary_with_stale_state_repairs_sidecars_without_notice(
        self,
    ) -> None:
        repo = self.tmp / "repo-stale-state"
        pe = _pe_bytes(extra=b"ALREADY-INSTALLED")
        native_path = _write_native(repo, pe)
        artifacts = repo / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        (artifacts / "native_update_state.json").write_text(
            json.dumps(
                {
                    "schema": nu.NATIVE_STATE_SCHEMA,
                    "sha256": "0" * 64,
                    "version_marker": nu.NATIVE_VERSION_MARKER,
                    "source": "release",
                    "tag": "v-stale",
                    "updated_at": 1,
                }
            ),
            encoding="utf-8",
        )
        release, sums, digest = _release(pe)
        fetch, download, calls = _callbacks(pe, sums)
        result = _run_native(repo, release, fetch, download)
        self.assertEqual(result["phase"], "idle")
        self.assertEqual(result["outcome"], "up_to_date")
        self.assertEqual(result["message"], "Up to date")
        self.assertTrue(result["native_ready"])
        self.assertFalse(result["native_updated"])
        self.assertFalse(result["restart_required"])
        self.assertEqual(result["notice"], "")
        self.assertEqual(calls["download"], [])
        self.assertEqual(native_path.read_bytes(), pe)
        local = nu.check_local_native(repo)
        self.assertTrue(local["valid"], local)
        self.assertEqual(local["sha256"], digest)

    def test_sequential_launches_show_native_notice_only_on_update_launch(self) -> None:
        repo = self.tmp / "repo-seq"
        old_pe = _pe_bytes(extra=b"OLD-V1")
        _write_native(repo, old_pe)
        new_pe = _pe_bytes(extra=b"NEW-V2")
        release, sums, _digest = _release(new_pe)
        fetch, download, calls = _callbacks(new_pe, sums)

        first = _run_native(repo, release, fetch, download)
        self.assertTrue(first["native_updated"])
        self.assertTrue(first["restart_required"])
        self.assertEqual(first["notice"], nu.NATIVE_RESTART_NOTICE)
        self.assertEqual(len(calls["download"]), 1)

        second = _run_native(repo, release, fetch, download)
        self.assertEqual(second["phase"], "idle")
        self.assertEqual(second["outcome"], "up_to_date")
        self.assertEqual(second["message"], "Up to date")
        self.assertFalse(second["native_updated"])
        self.assertFalse(second["restart_required"])
        self.assertEqual(second["notice"], "")
        self.assertEqual(len(calls["download"]), 1)

    def test_release_missing_required_symbols_rejected_before_replace(self) -> None:
        repo = self.tmp / "repo"
        old_pe = _pe_bytes(extra=b"OLD")
        native_path = _write_native(repo, old_pe)
        old_sha = hashlib.sha256(old_pe).hexdigest()
        artifacts = repo / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        old_sums_bytes = f"{old_sha}  _native.pyd\n".encode("ascii")
        (artifacts / "SHA256SUMS.txt").write_bytes(old_sums_bytes)
        old_state_bytes = json.dumps(
            {
                "schema": nu.NATIVE_STATE_SCHEMA,
                "sha256": old_sha,
                "version_marker": nu.NATIVE_VERSION_MARKER,
                "source": "release",
                "tag": "v-old",
                "updated_at": 1,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8") + b"\n"
        (artifacts / "native_update_state.json").write_bytes(old_state_bytes)

        bad_pe = _pe_bytes(symbols=(b"PyInit__native",), extra=b"MISSING-SYMBOLS")
        release, sums, _digest = _release(bad_pe)
        fetch, download, calls = _callbacks(bad_pe, sums)
        statuses, patcher = _record_statuses()
        with patcher:
            result = _run_native(repo, release, fetch, download)
        self.assertEqual(result["phase"], "error")
        self.assertTrue(result["native_ready"])
        self.assertEqual(result["outcome"], "fallback_existing")
        self.assertEqual(result["message"], "Native update failed; existing binary kept")
        # Download + checksum can pass, but symbol policy must reject before replace.
        self.assertEqual(calls["fetch"], ["SHA256SUMS.txt"])
        self.assertEqual(len(calls["download"]), 1)
        self.assertEqual(native_path.read_bytes(), old_pe)
        self.assertEqual((artifacts / "SHA256SUMS.txt").read_bytes(), old_sums_bytes)
        self.assertEqual(
            (artifacts / "native_update_state.json").read_bytes(), old_state_bytes
        )
        self.assertFalse(list(native_path.parent.glob("*.tmp*")))
        self.assertFalse(list(native_path.parent.glob("*.bak")))
        phases = [item["phase"] for item in statuses]
        self.assertIn("verifying", phases)
        self.assertEqual(phases[-1], "error")

    def test_release_post_check_failure_restores_old_binary_and_markers(self) -> None:
        repo = self.tmp / "repo"
        old_pe = _pe_bytes(extra=b"OLD")
        native_path = _write_native(repo, old_pe)
        old_sha = hashlib.sha256(old_pe).hexdigest()
        artifacts = repo / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        old_sums = f"{old_sha}  _native.pyd\n".encode("ascii")
        old_state = json.dumps(
            {
                "schema": nu.NATIVE_STATE_SCHEMA,
                "sha256": old_sha,
                "version_marker": nu.NATIVE_VERSION_MARKER,
                "source": "release",
                "tag": "v-old",
                "updated_at": 1,
            }
        ).encode("utf-8")
        (artifacts / "SHA256SUMS.txt").write_bytes(old_sums)
        (artifacts / "native_update_state.json").write_bytes(old_state)

        new_pe = _pe_bytes(extra=b"NEW")
        release, sums, _digest = _release(new_pe)
        fetch, download, _calls = _callbacks(new_pe, sums)
        real_check = nu.check_local_native
        calls = {"n": 0}

        def flaky_check(*args: Any, **kwargs: Any) -> dict[str, Any]:
            calls["n"] += 1
            if calls["n"] == 2:
                return {
                    "valid": False,
                    "sha256": "",
                    "required_symbols_ok": True,
                    "issues": ["simulated post-check failure"],
                }
            return real_check(*args, **kwargs)

        with mock.patch.object(nu, "check_local_native", side_effect=flaky_check):
            result = nu.sync_release_native(
                repo,
                release,
                fetch_asset_text=fetch,
                download_asset=download,
                sleep_fn=lambda _s: None,
            )
        self.assertFalse(result["ok"])
        self.assertFalse(result["updated"])
        self.assertEqual(result["reason"], "post-check-failed")
        self.assertEqual(calls["n"], 2)
        self.assertEqual(native_path.read_bytes(), old_pe)
        self.assertEqual((artifacts / "SHA256SUMS.txt").read_bytes(), old_sums)
        self.assertEqual((artifacts / "native_update_state.json").read_bytes(), old_state)
        self.assertFalse(list(native_path.parent.glob("*.tmp*")))
        self.assertFalse(list(native_path.parent.glob("*.bak")))

    def test_run_update_does_not_mask_invalid_local_check_after_update(self) -> None:
        repo = self.tmp / "repo"
        old_pe = _pe_bytes(extra=b"OLD")
        _write_native(repo, old_pe)
        new_pe = _pe_bytes(extra=b"NEW")
        release, sums, _digest = _release(new_pe)
        fetch, download, _calls = _callbacks(new_pe, sums)
        real_check = nu.check_local_native
        calls = {"n": 0}

        def final_invalid_check(*args: Any, **kwargs: Any) -> dict[str, Any]:
            calls["n"] += 1
            if calls["n"] == 4:
                return {
                    "valid": False,
                    "sha256": "",
                    "required_symbols_ok": False,
                    "issues": ["simulated final local check failure"],
                }
            return real_check(*args, **kwargs)

        with mock.patch.object(nu, "check_local_native", side_effect=final_invalid_check):
            result = _run_native(repo, release, fetch, download)
        self.assertEqual(result["phase"], "error")
        self.assertFalse(result["native_ready"])
        self.assertFalse(result["native_updated"])
        self.assertFalse(result["restart_required"])
        self.assertEqual(result["notice"], "")
        self.assertNotEqual(calls["n"], 0)

    def test_corrupt_hash_preserves_existing_binary(self) -> None:
        repo = self.tmp / "repo"
        old_pe = _pe_bytes(extra=b"OLD")
        native_path = _write_native(repo, old_pe)
        good_pe = _pe_bytes(extra=b"GOOD")
        bad_pe = _pe_bytes(extra=b"TAMPERED")
        release, sums, _digest = _release(good_pe)
        fetch, download, _calls = _callbacks(bad_pe, sums)
        statuses, patcher = _record_statuses()
        with patcher:
            result = _run_native(repo, release, fetch, download)
        self.assertEqual(result["phase"], "error")
        self.assertEqual(result["outcome"], "fallback_existing")
        self.assertTrue(result["native_ready"])
        self.assertEqual(result["message"], "Native update failed; existing binary kept")
        self.assertLessEqual(len(result["message"]), nu.MAX_STATUS_MESSAGE_LEN)
        self.assertNotIn("\n", result["message"])
        self.assertEqual(native_path.read_bytes(), old_pe)
        self.assertFalse(list(native_path.parent.glob("*.tmp*")))
        phases = [item["phase"] for item in statuses]
        self.assertIn("verifying", phases)
        self.assertEqual(phases[-1], "error")

    def test_missing_or_malformed_sha_sums_preserves_existing_binary(self) -> None:
        old_pe = _pe_bytes(extra=b"OLD")
        good_pe = _pe_bytes(extra=b"GOOD")
        scenarios = [
            ("missing-asset", _release(good_pe, include_sums=False), None, 0, 0),
            ("malformed", _release(good_pe, sums_text="not-a-checksum\n"), None, 0, 0),
            ("fetch-error", _release(good_pe), FileNotFoundError("offline"), 0, 0),
        ]
        for name, (release, _sums, _digest), fetch_error, _fc, _dc in scenarios:
            with self.subTest(name=name):
                repo = self.tmp / f"repo-{name}"
                native_path = _write_native(repo, old_pe)
                fetch, download, calls = _callbacks(good_pe, "x", fetch_error=fetch_error)
                result = _run_native(repo, release, fetch, download)
                self.assertEqual(result["phase"], "error")
                self.assertTrue(result["native_ready"])
                self.assertEqual(native_path.read_bytes(), old_pe)
                self.assertEqual(calls["download"], [])
                if name == "missing-asset":
                    self.assertEqual(calls["fetch"], [])
                else:
                    self.assertEqual(calls["fetch"], ["SHA256SUMS.txt"])
                self.assertFalse(list(native_path.parent.glob("*.tmp*")))

    def test_download_failure_and_replace_failure_preserve_existing_binary(self) -> None:
        old_pe = _pe_bytes(extra=b"OLD")
        new_pe = _pe_bytes(extra=b"NEW")
        release, sums, _digest = _release(new_pe)

        repo = self.tmp / "repo-download-fail"
        native_path = _write_native(repo, old_pe)
        fetch, download, _calls = _callbacks(
            new_pe, sums, download_error=OSError("network offline")
        )
        result = _run_native(repo, release, fetch, download)
        self.assertEqual(result["phase"], "error")
        self.assertTrue(result["native_ready"])
        self.assertEqual(native_path.read_bytes(), old_pe)
        self.assertFalse(list(native_path.parent.glob("*.tmp*")))

        repo2 = self.tmp / "repo-replace-fail"
        native_path2 = _write_native(repo2, old_pe)
        fetch2, download2, _calls2 = _callbacks(new_pe, sums)

        def always_blocked(_src: Any, _dst: Any) -> None:
            raise PermissionError("file locked")

        with mock.patch.object(nu.os, "replace", side_effect=always_blocked):
            result2 = _run_native(repo2, release, fetch2, download2)
        self.assertEqual(result2["phase"], "error")
        self.assertEqual(native_path2.read_bytes(), old_pe)
        self.assertFalse(list(native_path2.parent.glob("*.tmp*")))
        self.assertFalse(list(native_path2.parent.glob("*.bak")))


class DevCargoFallbackTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def _git_runner(self, ahead: str) -> Any:
        def runner(cmd: list[str], **_kwargs: Any) -> _Completed:
            joined = " ".join(str(part) for part in cmd)
            if "rev-list" in joined:
                return _Completed(0, ahead + "\n", "")
            if "describe" in joined:
                return _Completed(1, "", "")
            return _Completed(1, "", "")

        return runner

    def _cargo_runner(self, built: bytes | None, code: int = 0) -> tuple[Any, list[Any]]:
        calls: list[Any] = []

        def runner(cmd: list[str], **kwargs: Any) -> _Completed:
            calls.append(list(cmd))
            if built is not None:
                repo = Path(str(kwargs.get("cwd") or "."))
                target = repo / "target" / "release" / "_native.dll"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(built)
            return _Completed(code, "", "" if code == 0 else "build failed")

        return runner, calls

    def test_dev_cargo_fallback_requires_newer_source_and_cargo_then_atomic_copy(self) -> None:
        repo = self.tmp / "repo"
        old_pe = _pe_bytes(extra=b"OLD")
        native_path = _write_native(repo, old_pe)
        release, _sums, _digest = _release(include_native=False, include_sums=False)
        built_pe = _pe_bytes(extra=b"DEVELOPER-BUILD")
        cargo_runner, cargo_calls = self._cargo_runner(built_pe)
        statuses, patcher = _record_statuses()
        with patcher:
            result = _run_native(
                repo,
                release,
                lambda _name: "",
                lambda _asset, _dest: None,
                allow_dev_build=True,
                which=lambda name: "/fake/cargo" if name == "cargo" else None,
                git_runner=self._git_runner("1"),
                cargo_runner=cargo_runner,
            )
        self.assertEqual(len(cargo_calls), 1)
        self.assertEqual(cargo_calls[0], list(nu.DEV_CARGO_BUILD_COMMAND))
        self.assertIn("--locked", cargo_calls[0])
        self.assertEqual(result["phase"], "updated")
        self.assertEqual(result["outcome"], "updated_restart_required")
        self.assertEqual(result["source"], "local-cargo")
        self.assertTrue(result["native_updated"])
        self.assertTrue(result["restart_required"])
        self.assertEqual(result["notice"], nu.NATIVE_RESTART_NOTICE)
        self.assertEqual(
            result["message"],
            "Native binary updated - applies on next restart",
        )
        self.assertEqual(native_path.read_bytes(), built_pe)
        phases = [item["phase"] for item in statuses]
        for needed in ("building", "copying", "updated"):
            self.assertIn(needed, phases)
        state = json.loads(
            (repo / "artifacts" / "native_update_state.json").read_text(encoding="utf-8")
        )
        self.assertEqual(state["source"], "local-cargo")
        self.assertEqual(state["sha256"], hashlib.sha256(built_pe).hexdigest())
        self.assertFalse(list(native_path.parent.glob("*.bak")))

    def test_dev_cargo_fallback_identical_binary_does_not_emit_restart_notice(self) -> None:
        repo = self.tmp / "repo-cargo-same"
        existing_pe = _pe_bytes(extra=b"SAME-CARGO-BUILD")
        native_path = _write_native(repo, existing_pe)
        release, _sums, _digest = _release(include_native=False, include_sums=False)
        cargo_runner, cargo_calls = self._cargo_runner(existing_pe)
        result = _run_native(
            repo,
            release,
            lambda _name: "",
            lambda _asset, _dest: None,
            allow_dev_build=True,
            which=lambda name: "/fake/cargo" if name == "cargo" else None,
            git_runner=self._git_runner("2"),
            cargo_runner=cargo_runner,
        )
        self.assertEqual(len(cargo_calls), 1)
        self.assertEqual(result["phase"], "idle")
        self.assertEqual(result["outcome"], "up_to_date")
        self.assertEqual(result["message"], "Up to date")
        self.assertTrue(result["native_ready"])
        self.assertFalse(result["native_updated"])
        self.assertFalse(result["restart_required"])
        self.assertEqual(result["notice"], "")
        self.assertEqual(native_path.read_bytes(), existing_pe)
        local = nu.check_local_native(repo)
        self.assertTrue(local["valid"], local)
        self.assertEqual(local["sha256"], hashlib.sha256(existing_pe).hexdigest())

    def test_dev_cargo_fallback_gate_blocks_when_source_not_newer_or_cargo_missing(self) -> None:
        old_pe = _pe_bytes(extra=b"OLD")
        release, _sums, _digest = _release(include_native=False, include_sums=False)
        for name, ahead, which_fn in (
            ("source-not-newer", "0", lambda name: "/fake/cargo" if name == "cargo" else None),
            ("cargo-missing", "1", lambda _name: None),
        ):
            with self.subTest(name=name):
                repo = self.tmp / f"repo-{name}"
                native_path = _write_native(repo, old_pe)
                cargo_runner, cargo_calls = self._cargo_runner(_pe_bytes(extra=b"X"))
                result = _run_native(
                    repo,
                    release,
                    lambda _name: "",
                    lambda _asset, _dest: None,
                    allow_dev_build=True,
                    which=which_fn,
                    git_runner=self._git_runner(ahead),
                    cargo_runner=cargo_runner,
                )
                self.assertEqual(cargo_calls, [])
                self.assertEqual(result["phase"], "error")
                self.assertTrue(result["native_ready"])
                self.assertEqual(native_path.read_bytes(), old_pe)

    def test_dev_cargo_fallback_build_failure_or_missing_artifact_preserves_old(self) -> None:
        old_pe = _pe_bytes(extra=b"OLD")
        release, _sums, _digest = _release(include_native=False, include_sums=False)
        for name, built, code in (
            ("build-fails", None, 1),
            ("missing-artifact", None, 0),
            ("invalid-empty-artifact", b"", 0),
        ):
            with self.subTest(name=name):
                repo = self.tmp / f"repo-{name}"
                native_path = _write_native(repo, old_pe)
                cargo_runner, cargo_calls = self._cargo_runner(built, code)
                if name == "invalid-empty-artifact":

                    calls_ref = cargo_calls

                    def empty_runner(
                        cmd: list[str],
                        _calls: list[Any] = calls_ref,
                        **kwargs: Any,
                    ) -> _Completed:
                        _calls.append(list(cmd))
                        target = (
                            Path(str(kwargs.get("cwd")))
                            / "target"
                            / "release"
                            / "_native.dll"
                        )
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(b"")
                        return _Completed(0, "", "")

                    cargo_runner = empty_runner
                result = _run_native(
                    repo,
                    release,
                    lambda _name: "",
                    lambda _asset, _dest: None,
                    allow_dev_build=True,
                    which=lambda name: "/fake/cargo" if name == "cargo" else None,
                    git_runner=self._git_runner("1"),
                    cargo_runner=cargo_runner,
                )
                self.assertEqual(len(cargo_calls), 1)
                self.assertEqual(result["phase"], "error")
                self.assertTrue(result["native_ready"])
                self.assertEqual(result["message"], "Native build failed; existing binary kept")
                self.assertEqual(native_path.read_bytes(), old_pe)
                self.assertFalse(list(native_path.parent.glob("*.bak")))

    def test_dev_cargo_missing_required_symbols_rejected_preserves_old(self) -> None:
        old_pe = _pe_bytes(extra=b"OLD")
        release, _sums, _digest = _release(include_native=False, include_sums=False)
        bad_builds = [
            ("missing-symbols", _pe_bytes(symbols=(b"PyInit__native",), extra=b"DEV")),
            ("forbidden-marker", _pe_bytes(extra=b"DEVheuristic-v3")),
            ("bad-machine", _pe_bytes(extra=b"DEV", machine=0xAA64)),
            ("not-pe", b"not-a-pe-binary" * 20),
        ]
        for name, built in bad_builds:
            with self.subTest(name=name):
                repo = self.tmp / f"repo-dev-bad-{name}"
                native_path = _write_native(repo, old_pe)
                artifacts = repo / "artifacts"
                artifacts.mkdir(parents=True, exist_ok=True)
                old_sums = f"{hashlib.sha256(old_pe).hexdigest()}  _native.pyd\n".encode(
                    "ascii"
                )
                (artifacts / "SHA256SUMS.txt").write_bytes(old_sums)
                cargo_runner, cargo_calls = self._cargo_runner(built)
                result = _run_native(
                    repo,
                    release,
                    lambda _name: "",
                    lambda _asset, _dest: None,
                    allow_dev_build=True,
                    which=lambda tool: "/fake/cargo" if tool == "cargo" else None,
                    git_runner=self._git_runner("1"),
                    cargo_runner=cargo_runner,
                )
                self.assertEqual(len(cargo_calls), 1)
                self.assertEqual(result["phase"], "error")
                self.assertTrue(result["native_ready"])
                self.assertEqual(
                    result["message"], "Native build failed; existing binary kept"
                )
                self.assertEqual(native_path.read_bytes(), old_pe)
                self.assertEqual((artifacts / "SHA256SUMS.txt").read_bytes(), old_sums)
                self.assertFalse(list(native_path.parent.glob("*.tmp*")))
                self.assertFalse(list(native_path.parent.glob("*.bak")))

    def test_dev_cargo_build_sets_pyo3_python_env_explicit_and_venv(self) -> None:
        built_pe = _pe_bytes(extra=b"DEV-ENV")

        def make_runner(capture: dict[str, Any]) -> Any:
            def runner(cmd: list[str], **kwargs: Any) -> _Completed:
                capture["cmd"] = list(cmd)
                capture["env"] = dict(kwargs.get("env") or {})
                repo = Path(str(kwargs.get("cwd") or "."))
                target = repo / "target" / "release" / "_native.dll"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(built_pe)
                return _Completed(0, "", "")

            return runner

        repo = self.tmp / "repo-explicit-python"
        _write_native(repo, _pe_bytes(extra=b"OLD"))
        capture: dict[str, Any] = {}
        with mock.patch.dict(os.environ, {"FSD_TEST_INHERITED": "1"}):
            result = nu.sync_dev_cargo_native(
                repo,
                cargo_runner=make_runner(capture),
                python_exe="C:/venv/Scripts/python.exe",
                sleep_fn=lambda _s: None,
            )
        self.assertTrue(result["ok"], result)
        self.assertEqual(capture["cmd"], list(nu.DEV_CARGO_BUILD_COMMAND))
        self.assertEqual(capture["env"]["PYO3_PYTHON"], "C:/venv/Scripts/python.exe")
        self.assertEqual(capture["env"]["FSD_TEST_INHERITED"], "1")

        repo2 = self.tmp / "repo-auto-venv"
        _write_native(repo2, _pe_bytes(extra=b"OLD"))
        venv_python = repo2 / ".venv" / "Scripts" / "python.exe"
        venv_python.parent.mkdir(parents=True, exist_ok=True)
        venv_python.write_bytes(b"")
        capture2: dict[str, Any] = {}
        result2 = nu.sync_dev_cargo_native(
            repo2,
            cargo_runner=make_runner(capture2),
            sleep_fn=lambda _s: None,
        )
        self.assertTrue(result2["ok"], result2)
        self.assertEqual(capture2["env"]["PYO3_PYTHON"], str(venv_python))

        # run_update threads python_exe into the developer cargo build env.
        repo3 = self.tmp / "repo-run-update-env"
        _write_native(repo3, _pe_bytes(extra=b"OLD"))
        release, _sums, _digest = _release(include_native=False, include_sums=False)
        capture3: dict[str, Any] = {}

        def capturing_runner(cmd: list[str], **kwargs: Any) -> _Completed:
            capture3["cmd"] = list(cmd)
            capture3["env"] = dict(kwargs.get("env") or {})
            target = Path(str(kwargs.get("cwd"))) / "target" / "release" / "_native.dll"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(built_pe)
            return _Completed(0, "", "")

        result3 = _run_native(
            repo3,
            release,
            lambda _name: "",
            lambda _asset, _dest: None,
            allow_dev_build=True,
            which=lambda tool: "/fake/cargo" if tool == "cargo" else None,
            git_runner=self._git_runner("1"),
            cargo_runner=capturing_runner,
            python_exe=r"D:\repo\.venv\Scripts\python.exe",
        )
        self.assertEqual(result3["phase"], "updated")
        self.assertEqual(
            capture3["env"]["PYO3_PYTHON"], r"D:\repo\.venv\Scripts\python.exe"
        )

    def test_dev_cargo_post_check_failure_restores_old_binary(self) -> None:
        repo = self.tmp / "repo-dev-post-check"
        old_pe = _pe_bytes(extra=b"OLD")
        native_path = _write_native(repo, old_pe)
        artifacts = repo / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        old_sums = f"{hashlib.sha256(old_pe).hexdigest()}  _native.pyd\n".encode(
            "ascii"
        )
        (artifacts / "SHA256SUMS.txt").write_bytes(old_sums)
        cargo_runner, _calls = self._cargo_runner(_pe_bytes(extra=b"DEV-NEW"))
        with mock.patch.object(
            nu,
            "check_local_native",
            return_value={
                "valid": False,
                "sha256": "",
                "required_symbols_ok": True,
                "issues": ["simulated post-check failure"],
            },
        ):
            result = nu.sync_dev_cargo_native(
                repo, cargo_runner=cargo_runner, sleep_fn=lambda _s: None
            )
        self.assertFalse(result["ok"])
        self.assertEqual(result["reason"], "build-post-check-failed")
        self.assertEqual(native_path.read_bytes(), old_pe)
        self.assertEqual((artifacts / "SHA256SUMS.txt").read_bytes(), old_sums)
        self.assertFalse(list(native_path.parent.glob("*.tmp*")))
        self.assertFalse(list(native_path.parent.glob("*.bak")))

    def test_dev_build_disabled_never_runs_cargo(self) -> None:
        repo = self.tmp / "repo"
        old_pe = _pe_bytes(extra=b"OLD")
        _write_native(repo, old_pe)
        release, _sums, _digest = _release(include_native=False, include_sums=False)
        cargo_runner, cargo_calls = self._cargo_runner(_pe_bytes(extra=b"X"))
        result = _run_native(
            repo,
            release,
            lambda _name: "",
            lambda _asset, _dest: None,
            allow_dev_build=False,
            which=lambda name: "/fake/cargo" if name == "cargo" else None,
            git_runner=self._git_runner("1"),
            cargo_runner=cargo_runner,
        )
        self.assertEqual(cargo_calls, [])
        self.assertEqual(result["phase"], "error")
        self.assertEqual((repo / "src" / "balatro_fsd" / "_native.pyd").read_bytes(), old_pe)


class GitHubUrlSafetyTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.repo = self.tmp / "repo"
        self.repo.mkdir(parents=True, exist_ok=True)

    def _git_runner(self, remote: str) -> Any:
        def runner(cmd: list[str], **_kwargs: Any) -> _Completed:
            joined = " ".join(str(part) for part in cmd)
            if "remote" in joined and "get-url" in joined:
                return _Completed(0, remote + "\n", "")
            return _Completed(1, "", "")

        return runner

    def test_validate_github_url_rejects_bad_scheme_host_path_credentials(self) -> None:
        good_urls = [
            (
                "https://api.github.com/repos/owner/repo/releases/latest",
                "api_release",
                None,
            ),
            (
                "https://api.github.com/repos/owner/repo/releases/assets/42",
                "api_asset",
                None,
            ),
            (
                "https://github.com/owner/repo/releases/download/v1/_native.pyd",
                "download",
                "_native.pyd",
            ),
        ]
        for url, kind, asset in good_urls:
            self.assertEqual(nu._validate_github_url(url, kind=kind, asset_name=asset), url)
        bad = [
            ("http://github.com/o/r/releases/download/v1/_native.pyd", "download"),
            ("https://evil.example/o/r/releases/download/v1/_native.pyd", "download"),
            ("https://github.com.evil.example/o/r/releases/download/v1/_native.pyd", "download"),
            ("https://api.github.com.evil/repos/o/r/releases/latest", "api_release"),
            ("https://api.github.com/repos/o/r/../../evil", "api_release"),
            ("https://user:pass@github.com/o/r/releases/download/v1/_native.pyd", "download"),
            ("https://github.com:8443/o/r/releases/download/v1/_native.pyd", "download"),
            ("https://github.com/o/r/releases/download/v1/_native.pyd?x=1", "download"),
            ("https://github.com/o/r/not-releases/_native.pyd", "download"),
        ]
        for url, kind in bad:
            with self.subTest(url=url):
                with self.assertRaises(nu.UpdateError):
                    nu._validate_github_url(url, kind=kind, asset_name="_native.pyd")
        with self.assertRaises(nu.UpdateError):
            nu._validate_github_url(
                "https://github.com/o/r/releases/download/v1/other.pyd",
                kind="download",
                asset_name="_native.pyd",
            )
        with self.assertRaises(nu.UpdateError):
            nu._validate_github_url(
                "https://github.com/o/r/releases/download/v1/_native.pyd",
                kind="api_asset",
            )

    def test_download_release_asset_rejects_untrusted_urls_without_token_leak(self) -> None:
        fake_open_calls: list[Any] = []

        def fail_open(*args: Any, **kwargs: Any) -> Any:
            fake_open_calls.append((args, kwargs))
            raise AssertionError("untrusted URL must never reach urlopen")

        def fail_runner(*_args: Any, **_kwargs: Any) -> _Completed:
            raise AssertionError("gh must not be invoked when which() is None")

        bad_assets = [
            {
                "name": "_native.pyd",
                "browser_download_url": "http://github.com/o/r/releases/download/v1/_native.pyd",
            },
            {
                "name": "_native.pyd",
                "browser_download_url": "https://evil.example/o/r/releases/download/v1/_native.pyd",
            },
            {
                "name": "_native.pyd",
                "browser_download_url": "https://github.com.evil.example/o/r/releases/download/v1/_native.pyd",
            },
            {
                "name": "_native.pyd",
                "browser_download_url": "https://github.com/o/r/releases/download/v1/other.pyd",
            },
            {
                "name": "_native.pyd",
                "url": "https://evil.example/repos/o/r/releases/assets/1",
            },
            {
                "name": "_native.pyd",
                "url": "https://api.github.com/repos/o/r/releases/assets/1?x=1",
            },
            {
                "name": "_native.pyd",
                "browser_download_url": "https://user:pass@github.com/o/r/releases/download/v1/_native.pyd",
            },
            {
                "name": "_native.pyd",
                "browser_download_url": 123,
            },
        ]
        with mock.patch.dict(
            os.environ, {"GH_TOKEN": "super-secret-token", "GITHUB_TOKEN": ""}
        ):
            for index, asset in enumerate(bad_assets):
                with self.subTest(asset=asset):
                    dest = self.tmp / f"out-{index}.pyd"
                    with self.assertRaises(nu.UpdateError):
                        nu.download_release_asset(
                            self.repo,
                            "v1",
                            asset,
                            dest,
                            runner=fail_runner,
                            which=lambda _name: None,
                            urlopen=fail_open,
                        )
                    self.assertFalse(dest.exists())
        self.assertEqual(fake_open_calls, [])

    def test_download_release_asset_allowed_hosts_and_token_scope(self) -> None:
        captured: list[Any] = []

        def fake_open(request: Any, timeout: float | None = None) -> _FakeResponse:
            captured.append((request, timeout))
            return _FakeResponse(b"native-payload")

        with mock.patch.dict(
            os.environ, {"GH_TOKEN": "secret-token", "GITHUB_TOKEN": ""}
        ):
            dest = self.tmp / "native.pyd"
            nu.download_release_asset(
                self.repo,
                "v-test",
                {"name": "_native.pyd"},
                dest,
                runner=self._git_runner("https://github.com/owner/repo.git"),
                which=lambda _name: None,
                urlopen=fake_open,
            )
            request, _timeout = captured[-1]
            self.assertEqual(
                request.full_url,
                "https://github.com/owner/repo/releases/download/v-test/_native.pyd",
            )
            self.assertEqual(request.get_header("Authorization"), "Bearer secret-token")
            self.assertEqual(dest.read_bytes(), b"native-payload")

            dest2 = self.tmp / "native-api.pyd"
            nu.download_release_asset(
                self.repo,
                "v-test",
                {
                    "name": "_native.pyd",
                    "browser_download_url": (
                        "https://github.com/owner/repo/releases/download/v-test/_native.pyd"
                    ),
                },
                dest2,
                runner=self._git_runner("https://github.com/owner/repo.git"),
                which=lambda _name: None,
                urlopen=fake_open,
            )
            request2, _timeout2 = captured[-1]
            self.assertEqual(request2.get_header("Authorization"), "Bearer secret-token")
            self.assertEqual(dest2.read_bytes(), b"native-payload")

            dest3 = self.tmp / "native-api-asset.pyd"
            nu.download_release_asset(
                self.repo,
                "v-test",
                {
                    "name": "_native.pyd",
                    "url": "https://api.github.com/repos/owner/repo/releases/assets/42",
                },
                dest3,
                runner=self._git_runner("https://github.com/owner/repo.git"),
                which=lambda _name: None,
                urlopen=fake_open,
            )
            request3, _timeout3 = captured[-1]
            self.assertEqual(
                request3.full_url,
                "https://api.github.com/repos/owner/repo/releases/assets/42",
            )
            self.assertEqual(request3.get_header("Authorization"), "Bearer secret-token")
            self.assertEqual(request3.get_header("Accept"), "application/octet-stream")
            self.assertEqual(dest3.read_bytes(), b"native-payload")

        # No Authorization header when no token exists.
        captured.clear()
        with mock.patch.dict(os.environ, {"GH_TOKEN": "", "GITHUB_TOKEN": ""}):
            nu.download_release_asset(
                self.repo,
                "v-test",
                {
                    "name": "_native.pyd",
                    "browser_download_url": (
                        "https://github.com/owner/repo/releases/download/v-test/_native.pyd"
                    ),
                },
                self.tmp / "no-token.pyd",
                runner=self._git_runner("https://github.com/owner/repo.git"),
                which=lambda _name: None,
                urlopen=fake_open,
            )
        self.assertIsNone(captured[-1][0].get_header("Authorization"))

    def test_fetch_latest_release_uses_restricted_api_host_and_token(self) -> None:
        captured: list[Any] = []

        def fake_open(request: Any, timeout: float | None = None) -> _FakeResponse:
            captured.append(request)
            return _FakeResponse(
                json.dumps(
                    {"tagName": "v9", "assets": [{"name": "_native.pyd"}]}
                ).encode("utf-8")
            )

        with mock.patch.dict(
            os.environ, {"GH_TOKEN": "api-secret", "GITHUB_TOKEN": ""}
        ):
            payload = nu.fetch_latest_release(
                self.repo,
                runner=self._git_runner("git@github.com:owner/repo.git"),
                which=lambda _name: None,
                urlopen=fake_open,
            )
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(payload["tagName"], "v9")
        self.assertEqual(
            captured[-1].full_url,
            "https://api.github.com/repos/owner/repo/releases/latest",
        )
        self.assertEqual(captured[-1].get_header("Authorization"), "Bearer api-secret")

        with mock.patch.dict(os.environ, {"GH_TOKEN": "", "GITHUB_TOKEN": ""}):
            payload2 = nu.fetch_latest_release(
                self.repo,
                "v9",
                runner=self._git_runner("https://github.com/owner/repo.git"),
                which=lambda _name: None,
                urlopen=fake_open,
            )
        self.assertIsNotNone(payload2)
        self.assertEqual(
            captured[-1].full_url,
            "https://api.github.com/repos/owner/repo/releases/tags/v9",
        )
        self.assertIsNone(captured[-1].get_header("Authorization"))


class LocalNativeCheckTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_missing_binary_is_invalid(self) -> None:
        result = nu.check_local_native(self.tmp)
        self.assertFalse(result["exists"])
        self.assertFalse(result["valid"])
        self.assertIn("native binary missing", result["issues"])

    def test_valid_binary_symbols_sha_sums_and_version_marker(self) -> None:
        repo = self.tmp
        pe = _pe_bytes()
        native_path = _write_native(repo, pe)
        digest = hashlib.sha256(pe).hexdigest()
        artifacts = repo / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        (artifacts / "SHA256SUMS.txt").write_text(
            f"{digest}  _native.pyd\n", encoding="ascii"
        )
        result = nu.check_local_native(repo)
        self.assertTrue(result["valid"], result)
        self.assertTrue(result["required_symbols_ok"])
        self.assertTrue(result["sha_match"])
        self.assertTrue(result["version_marker_ok"])
        self.assertEqual(result["sha256"], digest)
        self.assertEqual(result["pe_machine"], "0x8664")

        marker = artifacts / "native_update_state.json"
        marker.write_text(
            json.dumps(
                {
                    "schema": nu.NATIVE_STATE_SCHEMA,
                    "sha256": digest,
                    "version_marker": nu.NATIVE_VERSION_MARKER,
                    "source": "release",
                    "tag": "v-test",
                }
            ),
            encoding="utf-8",
        )
        result2 = nu.check_local_native(repo)
        self.assertTrue(result2["valid"], result2)
        self.assertEqual(result2["version_marker"], nu.NATIVE_VERSION_MARKER)

        # Version marker corrupted / stale hash rejects the local binary.
        marker.write_text(
            json.dumps(
                {
                    "schema": "wrong-schema",
                    "sha256": digest,
                }
            ),
            encoding="utf-8",
        )
        result3 = nu.check_local_native(repo)
        self.assertFalse(result3["valid"])
        self.assertIn("version marker schema mismatch", " ".join(result3["issues"]))
        marker.write_text(
            json.dumps(
                {
                    "schema": nu.NATIVE_STATE_SCHEMA,
                    "sha256": "0" * 64,
                }
            ),
            encoding="utf-8",
        )
        result4 = nu.check_local_native(repo)
        self.assertFalse(result4["valid"])
        self.assertIn("version marker SHA-256 mismatch", " ".join(result4["issues"]))
        self.assertTrue(native_path.is_file())

    def test_missing_required_symbol_forbidden_marker_bad_pe_and_bad_sha(self) -> None:
        repo = self.tmp
        native_path = _write_native(repo, _pe_bytes())
        missing = _pe_bytes(symbols=(b"PyInit__native", b"AnytimePimcSession"))
        native_path.write_bytes(missing)
        result = nu.check_local_native(repo)
        self.assertFalse(result["valid"])
        self.assertIn("PimcCancelHandle", result["missing_symbols"])
        self.assertFalse(result["required_symbols_ok"])

        native_path.write_bytes(_pe_bytes(extra=b"heuristic-v3"))
        result = nu.check_local_native(repo)
        self.assertFalse(result["valid"])
        self.assertIn("heuristic-v3", " ".join(result["issues"]))

        native_path.write_bytes(_pe_bytes(machine=0xAA64))
        result = nu.check_local_native(repo)
        self.assertFalse(result["valid"])
        self.assertIn("0x8664", " ".join(result["issues"]))

        pe = _pe_bytes()
        native_path.write_bytes(pe)
        artifacts = repo / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        (artifacts / "SHA256SUMS.txt").write_text(
            f"{'f' * 64}  _native.pyd\n", encoding="ascii"
        )
        result = nu.check_local_native(repo)
        self.assertFalse(result["valid"])
        self.assertFalse(result["sha_match"])
        self.assertIn("SHA-256 mismatch", " ".join(result["issues"]))

    def test_check_only_cli_rejects_non_empty_invalid_binaries(self) -> None:
        module_path = (
            REPO / "src" / "balatro_fsd" / "live" / "native_updater.py"
        )
        cases: list[tuple[str, bytes, dict[str, Any]]] = [
            ("non-empty-corrupt", b"NOT-A-PE-OR-NATIVE-BINARY" * 40, {}),
            ("wrong-arch", _pe_bytes(machine=0xAA64), {}),
            ("legacy-heuristic-v3", _pe_bytes(extra=b"heuristic-v3"), {}),
            (
                "missing-symbol",
                _pe_bytes(symbols=(b"PyInit__native", b"AnytimePimcSession")),
                {},
            ),
            (
                "wrong-checksum",
                _pe_bytes(extra=b"CHECKSUM"),
                {"wrong_sums": True},
            ),
            (
                "wrong-version-marker",
                _pe_bytes(extra=b"MARKER"),
                {"wrong_marker": True},
            ),
            (
                "valid",
                _pe_bytes(extra=b"VALID"),
                {"valid_markers": True},
            ),
        ]
        for name, data, flags in cases:
            with self.subTest(name=name):
                repo = self.tmp / f"cli-{name}"
                native_path = _write_native(repo, data)
                assert native_path.is_file()
                if flags.get("wrong_sums") or flags.get("valid_markers"):
                    digest = hashlib.sha256(data).hexdigest()
                    expected = "f" * 64 if flags.get("wrong_sums") else digest
                    artifacts = repo / "artifacts"
                    artifacts.mkdir(parents=True, exist_ok=True)
                    (artifacts / "SHA256SUMS.txt").write_text(
                        f"{expected}  _native.pyd\n", encoding="ascii"
                    )
                if flags.get("wrong_marker") or flags.get("valid_markers"):
                    digest = hashlib.sha256(data).hexdigest()
                    artifacts = repo / "artifacts"
                    artifacts.mkdir(parents=True, exist_ok=True)
                    marker = artifacts / "native_update_state.json"
                    marker.write_text(
                        json.dumps(
                            {
                                "schema": (
                                    nu.NATIVE_STATE_SCHEMA
                                    if flags.get("valid_markers")
                                    else "wrong-schema"
                                ),
                                "sha256": digest,
                                "version_marker": nu.NATIVE_VERSION_MARKER,
                            }
                        ),
                        encoding="utf-8",
                    )
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(module_path),
                        "--repo-root",
                        str(repo),
                        "--check-only",
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                payload = json.loads(completed.stdout.strip())
                if name == "valid":
                    self.assertEqual(completed.returncode, 0, payload)
                    self.assertTrue(payload["valid"], payload)
                    self.assertTrue(payload["required_symbols_ok"])
                    self.assertTrue(payload["sha_match"])
                    self.assertTrue(payload["version_marker_ok"])
                else:
                    self.assertNotEqual(completed.returncode, 0, payload)
                    self.assertFalse(payload["valid"], payload)
                    self.assertTrue(payload["issues"], payload)

    def test_parse_sha256sums_strict_and_cli_check_only(self) -> None:
        digest = hashlib.sha256(b"x").hexdigest()
        self.assertEqual(
            nu.parse_sha256sums_text(f"{digest}  _native.pyd\n"), digest
        )
        self.assertEqual(
            nu.parse_sha256sums_text(f"{digest}  _native.pyd\r\n"), digest
        )
        for bad in (
            "",
            "garbage\n",
            f"{digest} _native.pyd\n",
            f"{digest}  other.pyd\n",
            f"\n{digest}  _native.pyd\n",
            f"{digest}  _native.pyd\n\n",
        ):
            with self.assertRaises(ValueError, msg=repr(bad)):
                nu.parse_sha256sums_text(bad)

        repo = self.tmp / "cli-repo"
        _write_native(repo, _pe_bytes())
        out: list[str] = []
        with mock.patch("builtins.print", side_effect=lambda *a, **k: out.append(" ".join(a))):
            code = nu.main(["--repo-root", str(repo), "--check-only", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out[-1])
        self.assertTrue(payload["valid"])


class ModLuaSyncTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.repo = self.tmp / "repo"
        self.appdata = self.tmp / "appdata"
        self.appdata.mkdir(parents=True, exist_ok=True)
        _make_mods(self.repo)
        self.mods_root = self.appdata / "Balatro" / "Mods"

    def _run_mods(
        self, hud_dir: Path | None = None, now: float = 1_700_000_000.0
    ) -> dict[str, Any]:
        return nu.run_update(
            self.repo,
            hud_dir=hud_dir,
            appdata=self.appdata,
            sync_native=False,
            sync_mods_enabled=True,
            allow_release=False,
            allow_dev_build=False,
            now_fn=lambda: now,
            sleep_fn=lambda _s: None,
        )

    def test_mod_sync_copies_only_changed_files_and_sets_restart_only_for_lua(self) -> None:
        hud_dir = self.tmp / "hud"
        first = self._run_mods(hud_dir=hud_dir, now=1000.0)
        self.assertEqual(first["phase"], "updated")
        self.assertEqual(first["outcome"], "updated_restart_required")
        self.assertEqual(first["mods_changed_count"], 4)
        self.assertTrue(first["lua_changed"])
        self.assertTrue(first["restart_required"])
        self.assertEqual(first["notice"], RESTART_NOTICE)
        self.assertIn("restart", first["message"])
        self.assertLessEqual(len(first["message"]), nu.MAX_STATUS_MESSAGE_LEN)
        self.assertEqual(
            (self.mods_root / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua").read_text(
                encoding="utf-8"
            ),
            "return 'hud-v1'\n",
        )
        self.assertEqual(
            (self.mods_root / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.json").read_text(
                encoding="utf-8"
            ),
            '{"version":"0.1.0"}\n',
        )
        self.assertFalse(list(self.mods_root.rglob("*.tmp*")))
        self.assertFalse(list(self.mods_root.rglob("*.bak")))
        status_file = hud_dir / nu.DEFAULT_STATUS_FILENAME
        saved = nu.read_status(status_file)
        assert saved is not None
        # "checking" then final "updated" status writes.
        self.assertEqual(saved["seq"], 2)
        self.assertTrue(saved["restart_required"])
        self.assertEqual(saved["notice"], RESTART_NOTICE)

        mtimes = {
            path: path.stat().st_mtime_ns
            for path in self.mods_root.rglob("*")
            if path.is_file()
        }
        second = self._run_mods(hud_dir=hud_dir, now=1001.0)
        self.assertEqual(second["phase"], "idle")
        self.assertEqual(second["message"], "Up to date")
        self.assertEqual(second["mods_changed_count"], 0)
        self.assertFalse(second["lua_changed"])
        self.assertFalse(second["restart_required"])
        self.assertEqual(second["notice"], "")
        self.assertEqual(second["seq"], 5)
        for path, mtime in mtimes.items():
            self.assertEqual(path.stat().st_mtime_ns, mtime)

        # Only the changed Lua file is copied; restart notice is set again.
        (self.repo / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua").write_text(
            "return 'hud-v2'\n", encoding="utf-8"
        )
        third = self._run_mods(hud_dir=hud_dir, now=1002.0)
        self.assertEqual(third["phase"], "updated")
        self.assertEqual(third["mods_changed_count"], 1)
        self.assertTrue(third["lua_changed"])
        self.assertTrue(third["restart_required"])
        self.assertEqual(third["notice"], RESTART_NOTICE)
        self.assertEqual(
            (self.mods_root / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua").read_text(
                encoding="utf-8"
            ),
            "return 'hud-v2'\n",
        )
        self.assertEqual(third["seq"], 8)

        # JSON-only change updates files but does NOT require restart.
        (self.repo / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.json").write_text(
            '{"version":"0.2.0"}\n', encoding="utf-8"
        )
        fourth = self._run_mods(hud_dir=hud_dir, now=1003.0)
        self.assertEqual(fourth["phase"], "updated")
        self.assertEqual(fourth["mods_changed_count"], 1)
        self.assertFalse(fourth["lua_changed"])
        self.assertFalse(fourth["restart_required"])
        self.assertEqual(fourth["notice"], "")
        self.assertEqual(fourth["message"], "mod updated")
        self.assertEqual(fourth["seq"], 11)

    def test_lua_changed_with_native_failure_emits_error_restart_notice(self) -> None:
        repo = self.tmp / "repo-lua-native-fail"
        old_pe = _pe_bytes(extra=b"OLD")
        native_path = _write_native(repo, old_pe)
        _make_mods(repo)
        hud_dir = self.tmp / "hud-lua-native-fail"

        def offline_lookup(_repo: Path, _tag: str | None) -> Any:
            raise RuntimeError("offline 403 rate limit")

        result = nu.run_update(
            repo,
            hud_dir=hud_dir,
            appdata=self.appdata,
            release_lookup=offline_lookup,
            sync_mods_enabled=True,
            allow_dev_build=False,
            which=lambda _name: None,
            now_fn=lambda: 2000.0,
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(result["phase"], "error")
        self.assertEqual(result["outcome"], "fallback_with_mod_restart")
        self.assertTrue(result["restart_required"])
        self.assertTrue(result["lua_changed"])
        self.assertEqual(result["notice"], RESTART_NOTICE)
        self.assertEqual(result["message"], nu.OFFLINE_FALLBACK_NOTICE)
        self.assertTrue(result["native_ready"])
        self.assertTrue(result["phase"] != "updated")
        self.assertEqual(native_path.read_bytes(), old_pe)
        saved = nu.read_status(hud_dir / nu.DEFAULT_STATUS_FILENAME)
        assert saved is not None
        self.assertEqual(saved["phase"], "error")
        self.assertTrue(saved["restart_required"])
        self.assertEqual(saved["notice"], RESTART_NOTICE)
        self.assertEqual(saved["message"], nu.OFFLINE_FALLBACK_NOTICE)

    def test_exception_after_lua_sync_preserves_error_restart_notice(self) -> None:
        repo = self.tmp / "repo-exception-lua"
        old_pe = _pe_bytes(extra=b"OLD")
        _write_native(repo, old_pe)
        _make_mods(repo)
        hud_dir = self.tmp / "hud-exception-lua"
        release = {
            "tagName": "v-test-exception",
            "publishedAt": "2026-01-01T00:00:00Z",
            "assets": [],
        }
        with mock.patch.object(
            nu, "sync_release_native", side_effect=RuntimeError("boom")
        ):
            result = nu.run_update(
                repo,
                hud_dir=hud_dir,
                appdata=self.appdata,
                release=release,
                sync_mods_enabled=True,
                allow_dev_build=False,
                which=lambda _name: None,
                now_fn=lambda: 2200.0,
                sleep_fn=lambda _s: None,
            )
        self.assertEqual(result["phase"], "error")
        self.assertEqual(result["outcome"], "error")
        self.assertEqual(result["message"], "Update error: RuntimeError")
        self.assertTrue(result["lua_changed"])
        self.assertTrue(result["restart_required"])
        self.assertEqual(result["notice"], RESTART_NOTICE)
        saved = nu.read_status(hud_dir / nu.DEFAULT_STATUS_FILENAME)
        assert saved is not None
        self.assertEqual(saved["phase"], "error")
        self.assertTrue(saved["restart_required"])
        self.assertEqual(saved["notice"], RESTART_NOTICE)
        self.assertEqual(saved["message"], "Update error: RuntimeError")

    def test_native_and_lua_update_sets_combined_restart_notice(self) -> None:
        repo = self.tmp / "repo-both"
        old_pe = _pe_bytes(extra=b"OLD")
        _write_native(repo, old_pe)
        _make_mods(repo)
        new_pe = _pe_bytes(extra=b"NEW")
        release, sums, _digest = _release(new_pe)
        fetch, download, _calls = _callbacks(new_pe, sums)
        hud_dir = self.tmp / "hud-both"
        result = nu.run_update(
            repo,
            hud_dir=hud_dir,
            appdata=self.appdata,
            release=release,
            fetch_asset_text=fetch,
            download_asset=download,
            sync_mods_enabled=True,
            allow_dev_build=False,
            which=lambda _name: None,
            now_fn=lambda: 2100.0,
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(result["phase"], "updated")
        self.assertEqual(result["outcome"], "updated_restart_required")
        self.assertTrue(result["native_updated"])
        self.assertTrue(result["lua_changed"])
        self.assertTrue(result["restart_required"])
        self.assertEqual(result["notice"], nu.COMBINED_RESTART_NOTICE)
        self.assertEqual(
            result["message"],
            "Native binary updated + mods updated - applies on next restart",
        )
        saved = nu.read_status(hud_dir / nu.DEFAULT_STATUS_FILENAME)
        assert saved is not None
        self.assertTrue(saved["restart_required"])
        self.assertEqual(saved["notice"], nu.COMBINED_RESTART_NOTICE)

    def test_sync_mods_changed_only_and_atomic_failure_preserves_old_file(self) -> None:
        first = nu.sync_mods(self.repo, appdata=self.appdata, sleep_fn=lambda _s: None)
        self.assertTrue(first["ok"], first)
        self.assertEqual(first["changed_count"], 4)
        self.assertEqual(first["skipped_count"], 0)
        self.assertTrue(first["lua_changed"])
        self.assertEqual(
            first["changed_files"],
            [
                "BalatroFSD_Exporter/BalatroFSD_Exporter.json",
                "BalatroFSD_Exporter/BalatroFSD_Exporter.lua",
                "BalatroFSD_HUD/BalatroFSD_HUD.json",
                "BalatroFSD_HUD/BalatroFSD_HUD.lua",
            ],
        )
        second = nu.sync_mods(self.repo, appdata=self.appdata, sleep_fn=lambda _s: None)
        self.assertTrue(second["ok"])
        self.assertEqual(second["changed_count"], 0)
        self.assertEqual(second["skipped_count"], 4)
        self.assertFalse(second["lua_changed"])

        source_lua = self.repo / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
        source_lua.write_text("return 'hud-v2'\n", encoding="utf-8")
        target_lua = self.mods_root / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
        real_replace = os.replace

        def block_target(src: Any, dst: Any) -> None:
            if Path(dst) == target_lua:
                raise PermissionError("HUD file in use")
            real_replace(src, dst)

        with mock.patch.object(nu.os, "replace", side_effect=block_target):
            failed = nu.sync_mods(
                self.repo, appdata=self.appdata, sleep_fn=lambda _s: None
            )
        self.assertFalse(failed["ok"])
        self.assertTrue(failed["errors"])
        self.assertEqual(target_lua.read_text(encoding="utf-8"), "return 'hud-v1'\n")
        self.assertFalse(list(self.mods_root.rglob("*.tmp*")))
        self.assertEqual(
            self.mods_root / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua",
            target_lua,
        )

    def test_sync_mods_injected_mods_root_override(self) -> None:
        custom = self.tmp / "custom-mods"
        result = nu.sync_mods(
            self.repo, mods_root=custom, sleep_fn=lambda _s: None
        )
        self.assertTrue(result["ok"], result)
        self.assertTrue((custom / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua").is_file())
        self.assertFalse((self.appdata / "Balatro").exists())

    def test_mod_sync_failure_reports_concise_error_status(self) -> None:
        source_lua = self.repo / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
        target_lua = self.mods_root / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
        source_lua.write_text("return 'hud-v2'\n", encoding="utf-8")
        real_replace = os.replace

        def block_target(src: Any, dst: Any) -> None:
            if Path(dst) == target_lua:
                raise PermissionError("locked")
            real_replace(src, dst)

        with mock.patch.object(nu.os, "replace", side_effect=block_target):
            result = self._run_mods(hud_dir=self.tmp / "hud-fail", now=1000.0)
        self.assertEqual(result["phase"], "error")
        self.assertIn("Mod sync failed", result["message"])
        self.assertLessEqual(len(result["message"]), nu.MAX_STATUS_MESSAGE_LEN)


class ModLuaAutoRestartAndRuntimePreservationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.repo = self.tmp / "repo"
        self.appdata = self.tmp / "appdata"
        self.appdata.mkdir(parents=True, exist_ok=True)
        _make_mods(self.repo)
        self.mods_root = self.appdata / "Balatro" / "Mods"
        self.marker = self.repo / "artifacts" / "mod_auto_restart.json"

    def _seed_target(self) -> None:
        first = nu.sync_mods(self.repo, appdata=self.appdata, sleep_fn=lambda _s: None)
        self.assertTrue(first["ok"], first)
        self.assertEqual(first["changed_count"], 4)

    def test_release_tag_up_to_date_still_syncs_modified_local_lua(self) -> None:
        pe = _pe_bytes(extra=b"INSTALLED")
        _write_native(self.repo, pe)
        release, sums, _digest = _release(pe, tag="model-v43-best-gold")
        fetch, download, calls = _callbacks(pe, sums)
        self._seed_target()
        target_lua = self.mods_root / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
        target_lua.write_text("return 'stale-hud'\n", encoding="utf-8")
        self.assertNotEqual(
            target_lua.read_bytes(),
            (self.repo / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua").read_bytes(),
        )
        logs: list[str] = []
        result = nu.run_update(
            self.repo,
            appdata=self.appdata,
            release=release,
            fetch_asset_text=fetch,
            download_asset=download,
            sync_native=True,
            sync_mods_enabled=True,
            allow_dev_build=False,
            which=lambda _name: None,
            auto_restart_balatro=False,
            now_fn=lambda: 1_700_000_000.0,
            sleep_fn=lambda _s: None,
            log=logs.append,
        )
        # Release/native is reported up-to-date, yet mod hash sync still happens.
        self.assertEqual(result["release_tag"], "model-v43-best-gold")
        self.assertFalse(result["native_updated"])
        self.assertEqual(result["mods_changed_count"], 1)
        self.assertEqual(result["mods_changed_files"], ["BalatroFSD_HUD/BalatroFSD_HUD.lua"])
        self.assertTrue(result["lua_changed"])
        self.assertEqual(result["phase"], "updated")
        self.assertTrue(result["restart_required"])
        self.assertEqual(result["notice"], RESTART_NOTICE)
        self.assertEqual(calls["download"], [])
        self.assertEqual(
            target_lua.read_text(encoding="utf-8"),
            (self.repo / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua").read_text(
                encoding="utf-8"
            ),
        )
        self.assertTrue(any("BalatroFSD_HUD/BalatroFSD_HUD.lua" in line for line in logs))

    def test_identical_hashes_do_not_overwrite_or_restart(self) -> None:
        self._seed_target()
        before = {
            path: (path.stat().st_mtime_ns, path.read_bytes())
            for path in self.mods_root.rglob("*")
            if path.is_file()
        }
        stop_calls: list[int] = []
        launch_calls: list[int] = []

        def fail_running() -> bool:
            raise AssertionError("running check must not run when no mod files changed")

        result = nu.run_update(
            self.repo,
            appdata=self.appdata,
            sync_native=False,
            sync_mods_enabled=True,
            allow_release=False,
            allow_dev_build=False,
            now_fn=lambda: 1_700_000_000.0,
            sleep_fn=lambda _s: None,
            balatro_running_fn=fail_running,
            stop_balatro_fn=lambda: stop_calls.append(1) or True,
            launch_balatro_fn=lambda: launch_calls.append(1) or True,
            restart_marker_path=self.marker,
        )
        self.assertEqual(result["phase"], "idle")
        self.assertEqual(result["message"], "Up to date")
        self.assertEqual(result["mods_changed_count"], 0)
        self.assertEqual(stop_calls, [])
        self.assertEqual(launch_calls, [])
        self.assertFalse(result["balatro_restarted"])
        self.assertFalse(self.marker.exists())
        for path, (mtime, data) in before.items():
            self.assertEqual(path.stat().st_mtime_ns, mtime)
            self.assertEqual(path.read_bytes(), data)

    def test_runtime_files_preserved_and_never_copied_from_source(self) -> None:
        self._seed_target()
        hud_target = self.mods_root / "BalatroFSD_HUD"
        runtime = {
            "fsd_hud_config.json": '{"repo_dir":"C:/repo","auto_launch":true}\n',
            "fsd_hud_state.json": '{"state":"keep"}\n',
            "fsd_hud_control.json": '{"pause":false}\n',
            "fsd_agent.lock": '{"pid":4242}\n',
            "fsd_update_status.json": '{"seq":9}\n',
            "fsd_custom_runtime.json": '{"keep":true}\n',
            "fsd_hud_launch.log": "log-sentinel\n",
            "launch_auto_sync.vbs": "vbs-sentinel\n",
            "fsd_repo_root.txt": "C:/repo\n",
        }
        for name, text in runtime.items():
            (hud_target / name).write_text(text, encoding="utf-8")
        (hud_target / "BalatroFSD_HUD.lua").write_text("return 'stale'\n", encoding="utf-8")
        # Even if a runtime-named file appears in the repo source dir it must be skipped.
        (self.repo / "mods" / "BalatroFSD_HUD" / "fsd_hud_config.json").write_text(
            '{"repo_dir":"C:/evil"}\n', encoding="utf-8"
        )
        (self.repo / "mods" / "BalatroFSD_HUD" / "fsd_custom_runtime.json").write_text(
            '{"keep":false}\n', encoding="utf-8"
        )
        # Target Lua is read-only to simulate Windows attribute issues.
        target_lua = hud_target / "BalatroFSD_HUD.lua"
        os.chmod(target_lua, 0o444)
        result = nu.run_update(
            self.repo,
            appdata=self.appdata,
            sync_native=False,
            sync_mods_enabled=True,
            allow_release=False,
            allow_dev_build=False,
            auto_restart_balatro=False,
            now_fn=lambda: 1_700_000_000.0,
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(result["phase"], "updated")
        self.assertTrue(result["lua_changed"])
        self.assertEqual(result["mods_changed_files"], ["BalatroFSD_HUD/BalatroFSD_HUD.lua"])
        self.assertEqual(
            target_lua.read_text(encoding="utf-8"),
            (self.repo / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua").read_text(
                encoding="utf-8"
            ),
        )
        for name, text in runtime.items():
            self.assertEqual((hud_target / name).read_text(encoding="utf-8"), text, name)
        self.assertFalse(list(self.mods_root.rglob("*.tmp*")))

    def test_lua_update_restarts_running_balatro_and_cooldown_blocks_loop(self) -> None:
        self._seed_target()
        hud_target = self.mods_root / "BalatroFSD_HUD"
        target_lua = hud_target / "BalatroFSD_HUD.lua"
        target_lua.write_text("return 'stale-v0'\n", encoding="utf-8")
        source_lua = self.repo / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
        source_lua.write_text("return 'hud-v2'\n", encoding="utf-8")
        stop_calls: list[int] = []
        launch_calls: list[int] = []
        logs: list[str] = []

        def stop_balatro() -> bool:
            stop_calls.append(1)
            return True

        def launch_balatro() -> bool:
            launch_calls.append(1)
            return True

        first = nu.run_update(
            self.repo,
            appdata=self.appdata,
            sync_native=False,
            sync_mods_enabled=True,
            allow_release=False,
            allow_dev_build=False,
            auto_restart_balatro=True,
            restart_cooldown_s=45.0,
            restart_marker_path=self.marker,
            now_fn=lambda: 10_000.0,
            sleep_fn=lambda _s: None,
            balatro_running_fn=lambda: True,
            stop_balatro_fn=stop_balatro,
            launch_balatro_fn=launch_balatro,
            log=logs.append,
        )
        self.assertEqual(first["phase"], "updated")
        self.assertEqual(first["mods_changed_count"], 1)
        self.assertTrue(first["balatro_restarted"])
        self.assertEqual(first["balatro_restart_action"], "restarted")
        self.assertEqual(first["mod_restart_result"]["action"], "restarted")
        self.assertIn("Balatro restarted", first["message"])
        self.assertEqual(stop_calls, [1])
        self.assertEqual(launch_calls, [1])
        self.assertTrue(self.marker.is_file())
        self.assertEqual(target_lua.read_text(encoding="utf-8"), "return 'hud-v2'\n")
        self.assertTrue(any("steam://rungameid/2379780" in line for line in logs))
        saved = nu.read_status(
            self.repo / "artifacts" / nu.DEFAULT_STATUS_FILENAME
        )
        assert saved is not None
        self.assertTrue(saved["balatro_restarted"])
        self.assertEqual(saved["balatro_restart_action"], "restarted")

        # Second update inside the cooldown window: file synced, no kill/relaunch.
        source_lua.write_text("return 'hud-v3'\n", encoding="utf-8")
        logs2: list[str] = []
        second = nu.run_update(
            self.repo,
            appdata=self.appdata,
            sync_native=False,
            sync_mods_enabled=True,
            allow_release=False,
            allow_dev_build=False,
            auto_restart_balatro=True,
            restart_cooldown_s=45.0,
            restart_marker_path=self.marker,
            now_fn=lambda: 10_005.0,
            sleep_fn=lambda _s: None,
            balatro_running_fn=lambda: True,
            stop_balatro_fn=stop_balatro,
            launch_balatro_fn=launch_balatro,
            log=logs2.append,
        )
        self.assertEqual(second["mods_changed_count"], 1)
        self.assertEqual(target_lua.read_text(encoding="utf-8"), "return 'hud-v3'\n")
        self.assertFalse(second["balatro_restarted"])
        self.assertEqual(second["balatro_restart_action"], "cooldown_blocked")
        self.assertEqual(second["mod_restart_result"]["action"], "cooldown_blocked")
        self.assertEqual(stop_calls, [1])
        self.assertEqual(launch_calls, [1])
        self.assertTrue(any("cooldown" in line for line in logs2))
        # After cooldown expires a new mod change may relaunch again.
        source_lua.write_text("return 'hud-v4'\n", encoding="utf-8")
        third = nu.run_update(
            self.repo,
            appdata=self.appdata,
            sync_native=False,
            sync_mods_enabled=True,
            allow_release=False,
            allow_dev_build=False,
            auto_restart_balatro=True,
            restart_cooldown_s=45.0,
            restart_marker_path=self.marker,
            now_fn=lambda: 10_100.0,
            sleep_fn=lambda _s: None,
            balatro_running_fn=lambda: True,
            stop_balatro_fn=stop_balatro,
            launch_balatro_fn=launch_balatro,
        )
        self.assertTrue(third["balatro_restarted"])
        self.assertEqual(stop_calls, [1, 1])
        self.assertEqual(launch_calls, [1, 1])

    def test_dry_run_performs_no_copy_kill_or_relaunch(self) -> None:
        self._seed_target()
        hud_target = self.mods_root / "BalatroFSD_HUD"
        target_lua = hud_target / "BalatroFSD_HUD.lua"
        target_lua.write_text("return 'stale'\n", encoding="utf-8")
        source_lua = self.repo / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
        source_lua.write_text("return 'hud-dryrun-new'\n", encoding="utf-8")
        calls: list[str] = []
        logs: list[str] = []

        def forbid(name: str):
            def _inner() -> bool:
                calls.append(name)
                raise AssertionError(f"dry-run must not call {name}")

            return _inner

        result = nu.run_update(
            self.repo,
            appdata=self.appdata,
            sync_native=False,
            sync_mods_enabled=True,
            allow_release=False,
            allow_dev_build=False,
            dry_run=True,
            auto_restart_balatro=True,
            restart_marker_path=self.marker,
            balatro_running_fn=forbid("running"),
            stop_balatro_fn=forbid("stop"),
            launch_balatro_fn=forbid("launch"),
            log=logs.append,
        )
        self.assertEqual(result["outcome"], "dry_run")
        self.assertEqual(result["mods_planned_count"], 1)
        self.assertEqual(result["mods_planned_changes"], ["BalatroFSD_HUD/BalatroFSD_HUD.lua"])
        self.assertTrue(result["would_restart_balatro"])
        self.assertEqual(calls, [])
        self.assertEqual(target_lua.read_text(encoding="utf-8"), "return 'stale'\n")
        self.assertFalse(self.marker.exists())
        self.assertTrue(any("DRYRUN" in line for line in logs))
        self.assertTrue(any("steam://rungameid/2379780" in line for line in logs))


class StatusAndUxTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_offline_lookup_failure_is_non_blocking_concise_and_preserves_binary(self) -> None:
        repo = self.tmp / "repo"
        old_pe = _pe_bytes(extra=b"OLD")
        native_path = _write_native(repo, old_pe)

        def failing_lookup(_repo: Path, _tag: str | None) -> Any:
            raise RuntimeError("offline\n" + ("x" * 300))

        result = nu.run_update(
            repo,
            release_lookup=failing_lookup,
            sync_mods_enabled=False,
            allow_dev_build=False,
            which=lambda _name: None,
            now_fn=lambda: 1000.0,
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(result["phase"], "error")
        self.assertEqual(result["outcome"], "fallback_existing")
        self.assertTrue(result["native_ready"])
        self.assertEqual(result["message"], nu.OFFLINE_FALLBACK_NOTICE)
        self.assertLessEqual(len(result["message"]), nu.MAX_STATUS_MESSAGE_LEN)
        self.assertNotIn("\n", result["message"])
        self.assertEqual(native_path.read_bytes(), old_pe)
        self.assertIn(result["phase"], nu.PHASES)
        status_file = repo / "artifacts" / nu.DEFAULT_STATUS_FILENAME
        saved = nu.read_status(status_file)
        assert saved is not None
        # "checking" then final "error" status writes.
        self.assertEqual(saved["seq"], 2)
        self.assertEqual(saved["phase"], "error")
        reloaded = nu.run_update(
            repo,
            release_lookup=failing_lookup,
            sync_mods_enabled=False,
            allow_dev_build=False,
            which=lambda _name: None,
            now_fn=lambda: 1001.0,
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(reloaded["seq"], 4)
        self.assertFalse(list((repo / "artifacts").glob("*.tmp*")))

    def test_offline_missing_binary_is_safe_and_never_raises(self) -> None:
        repo = self.tmp / "repo"

        def failing_lookup(_repo: Path, _tag: str | None) -> Any:
            raise OSError("network offline")

        result = nu.run_update(
            repo,
            release_lookup=failing_lookup,
            sync_mods_enabled=False,
            allow_dev_build=False,
            which=lambda _name: None,
            now_fn=lambda: 1000.0,
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(result["phase"], "error")
        self.assertEqual(result["outcome"], "fallback_missing")
        self.assertFalse(result["native_ready"])
        self.assertEqual(result["message"], "Native update failed; native binary missing")
        self.assertLessEqual(len(result["message"]), nu.MAX_STATUS_MESSAGE_LEN)

    def test_write_status_concise_phases_and_seq_dedupe(self) -> None:
        status_file = self.tmp / "status.json"
        first = nu.write_status(
            status_file,
            phase="checking",
            message="line1\nline2   " + "y" * 200,
            now_fn=lambda: 100.0,
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(first["seq"], 1)
        self.assertNotIn("\n", first["message"])
        self.assertLessEqual(len(first["message"]), nu.MAX_STATUS_MESSAGE_LEN)
        self.assertIn(first["phase"], nu.PHASES)
        second = nu.write_status(
            status_file,
            phase="updated",
            message="Native binary updated",
            now_fn=lambda: 101.0,
            sleep_fn=lambda _s: None,
        )
        self.assertEqual(second["seq"], 2)
        self.assertEqual(second["updated_at"], 101)
        saved = nu.read_status(status_file)
        assert saved is not None
        self.assertEqual(saved["seq"], 2)
        self.assertFalse(list(self.tmp.glob("*.tmp*")))

    def test_dry_run_plan_has_no_side_effects(self) -> None:
        repo = self.tmp / "repo"
        old_pe = _pe_bytes(extra=b"OLD")
        _write_native(repo, old_pe)
        called = {"fetch": 0, "download": 0}

        def fail_fetch(_name: str) -> str:
            called["fetch"] += 1
            raise AssertionError("dry-run must not fetch")

        def fail_download(_asset: Any, _dest: Path) -> None:
            called["download"] += 1
            raise AssertionError("dry-run must not download")

        result = nu.run_update(
            repo,
            release=_release(_pe_bytes())[0],
            fetch_asset_text=fail_fetch,
            download_asset=fail_download,
            dry_run=True,
            log=lambda _line: None,
        )
        self.assertEqual(result["outcome"], "dry_run")
        self.assertEqual(called, {"fetch": 0, "download": 0})
        self.assertEqual((repo / "src" / "balatro_fsd" / "_native.pyd").read_bytes(), old_pe)
        self.assertFalse((repo / "artifacts").exists())


@unittest.skipIf(LuaRuntime is None, "lupa Lua runtime not available")
class HudUpdateStatusLuaTest(unittest.TestCase):
    def _load(self) -> Any:
        from tests.unit.test_win11_live_perf_fixes import (
            _hud_open_count,
            _hud_set_file,
            _load_hud_lua,
        )

        self._hud_open_count = _hud_open_count
        self._hud_set_file = _hud_set_file
        return _load_hud_lua()

    def test_hud_shows_update_progress_completion_restart_and_expires(self) -> None:
        lua = self._load()
        path = "M:/hud/fsd_update_status.json"
        now = int(time.time())
        status = {
            "schema": nu.STATUS_SCHEMA,
            "seq": 1,
            "updated_at": now,
            "phase": "downloading",
            "message": "Downloading native binary",
            "notice": "",
            "restart_required": False,
            "native_ready": False,
        }
        self._hud_set_file(lua, path, json.dumps(status), modtime=100.0)
        lua.globals().MOCK_TIME = 10.0
        lua.execute(
            "BalatroFSD_HUD._update_last_poll_t = -1; "
            "BalatroFSD_HUD._poll_update_status()"
        )
        line_fn = lua.eval("function() return BalatroFSD_HUD._update_status_line() end")
        self.assertEqual(str(line_fn()), "Downloading native binary")
        self.assertEqual(str(lua.globals().BalatroFSD_HUD.update.phase), "downloading")
        self.assertEqual(self._hud_open_count(lua, path), 1)

        # Same mtime/size skips file reads (no flicker / no repeated I/O).
        lua.globals().MOCK_TIME = 11.0
        lua.execute("BalatroFSD_HUD._poll_update_status()")
        self.assertEqual(self._hud_open_count(lua, path), 1)

        # Completion notice updates on new signature.
        status["seq"] = 2
        status["phase"] = "updated"
        status["message"] = "Native binary updated"
        self._hud_set_file(lua, path, json.dumps(status), modtime=101.0)
        lua.globals().MOCK_TIME = 12.0
        lua.execute("BalatroFSD_HUD._poll_update_status()")
        self.assertEqual(str(line_fn()), "Native binary updated")
        self.assertEqual(self._hud_open_count(lua, path), 2)

        # Stale transient status expires after TTL.
        status["seq"] = 3
        status["updated_at"] = now - int(nu.MAX_STATUS_MESSAGE_LEN) - 1000
        self._hud_set_file(lua, path, json.dumps(status), modtime=102.0)
        lua.globals().MOCK_TIME = 13.0
        lua.execute("BalatroFSD_HUD._poll_update_status()")
        self.assertIsNone(line_fn())

        # Restart-required notice persists for the longer restart TTL and logs once.
        status["seq"] = 4
        status["updated_at"] = now
        status["restart_required"] = True
        status["notice"] = RESTART_NOTICE
        self._hud_set_file(lua, path, json.dumps(status), modtime=103.0)
        lua.globals().MOCK_TIME = 14.0
        lua.execute("BalatroFSD_HUD._poll_update_status()")
        self.assertEqual(str(line_fn()), RESTART_NOTICE)
        log_path = "M:/hud/fsd_hud_launch.log"
        writes = lua.globals().MOCK_WRITES[log_path]
        first_count = len(writes)
        lua.globals().MOCK_TIME = 15.0
        lua.execute("BalatroFSD_HUD._poll_update_status()")
        self.assertEqual(len(lua.globals().MOCK_WRITES[log_path]), first_count)
        log_text = "".join(str(writes[i]) for i in range(1, len(writes) + 1))
        self.assertIn("update[4]", log_text)

        # Removing the status file clears the line (no residual ghost).
        del lua.globals().MOCK_INFO[path]
        del lua.globals().MOCK_FILES[path]
        lua.globals().MOCK_TIME = 16.0
        lua.execute("BalatroFSD_HUD._poll_update_status()")
        self.assertIsNone(line_fn())
        self.assertFalse(bool(lua.globals().BalatroFSD_HUD.update.restart_required))

    def test_hud_native_restart_and_error_precedence_over_restart_notice(self) -> None:
        lua = self._load()
        path = "M:/hud/fsd_update_status.json"
        now = int(time.time())
        lua.globals().MOCK_TIME = 20.0
        line_fn = lua.eval("function() return BalatroFSD_HUD._update_status_line() end")
        color_fn = lua.eval("function() return BalatroFSD_HUD.update.color end")

        # Native-only update shows restart guidance, not generic green updated.
        status = {
            "schema": nu.STATUS_SCHEMA,
            "seq": 10,
            "updated_at": now,
            "phase": "updated",
            "message": "Native binary updated - applies on next restart",
            "notice": nu.NATIVE_RESTART_NOTICE,
            "restart_required": True,
        }
        self._hud_set_file(lua, path, json.dumps(status), modtime=110.0)
        lua.globals().MOCK_TIME = 21.0
        lua.execute("BalatroFSD_HUD._update_last_poll_t = -1; BalatroFSD_HUD._poll_update_status()")
        self.assertEqual(str(line_fn()), nu.NATIVE_RESTART_NOTICE)
        self.assertEqual(str(color_fn()), "restart")

        # phase=error must never be hidden by restart_required/notice.
        status.update(
            seq=11,
            phase="error",
            message="Offline/rate limit; local kept - retry or manual",
            notice=RESTART_NOTICE,
            restart_required=True,
        )
        self._hud_set_file(lua, path, json.dumps(status), modtime=111.0)
        lua.globals().MOCK_TIME = 22.0
        lua.execute("BalatroFSD_HUD._poll_update_status()")
        error_line = str(line_fn())
        self.assertIn("Offline/rate limit", error_line)
        self.assertNotEqual(error_line, RESTART_NOTICE)
        self.assertEqual(str(color_fn()), "error")

        # Short error + restart notice fit within HUD max length: both shown, error primary.
        status.update(
            seq=12,
            message="Native failed",
            notice=RESTART_NOTICE,
            restart_required=True,
        )
        self._hud_set_file(lua, path, json.dumps(status), modtime=112.0)
        lua.globals().MOCK_TIME = 23.0
        lua.execute("BalatroFSD_HUD._poll_update_status()")
        combined = str(line_fn())
        self.assertTrue(combined.startswith("Native failed"))
        self.assertIn(RESTART_NOTICE, combined)
        self.assertEqual(str(color_fn()), "error")

        # Error without restart still shows error message and error color.
        status.update(
            seq=13,
            message="Update failed",
            notice="",
            restart_required=False,
        )
        self._hud_set_file(lua, path, json.dumps(status), modtime=113.0)
        lua.globals().MOCK_TIME = 24.0
        lua.execute("BalatroFSD_HUD._poll_update_status()")
        self.assertEqual(str(line_fn()), "Update failed")
        self.assertEqual(str(color_fn()), "error")


class Win11UpdaterStaticIntegrationTest(unittest.TestCase):
    def test_ps1_invokes_updater_preserves_contracts_and_dry_run_guard(self) -> None:
        text = LAUNCHER_PATH.read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(text)
        updater_fn = _extract_ps_function(text, "Invoke-NativeModUpdater")
        self.assertIn("native_updater.py", updater_fn)
        self.assertIn('"live"', updater_fn)
        for needle in (
            "--repo-root",
            "--hud-dir",
            "--status-file",
            "--release-tag",
            "--python-exe",
            "fsd_update_status.json",
            "Test-SafeReleaseTag",
            "Resolve-VenvPython",
            "native fallback remains available",
            "could not parse updater status JSON",
        ):
            self.assertIn(needle, updater_fn, needle)
        self.assertLess(
            updater_fn.index("if ($script:DryRun)"),
            updater_fn.index("& $python @updaterArgs"),
        )
        bg_fn = _extract_ps_function(text, "Start-NativeModUpdaterBackground")
        for needle in (
            "native_updater.py",
            "--python-exe",
            "Quote-ProcessArgument",
            "Start-Process @startParams",
            'WindowStyle = "Hidden"',
            "PassThru = $true",
            "existing native binary remains usable",
        ):
            self.assertIn(needle, bg_fn, needle)
        self.assertNotIn("WaitForExit", bg_fn)
        self.assertLess(
            bg_fn.index("if ($script:DryRun)"),
            bg_fn.index("Start-Process @startParams"),
        )
        main = _ps_main(text)
        check_fn = _extract_ps_function(text, "Get-NativeLocalCheck")
        for needle in (
            "native_updater.py",
            "--check-only",
            "--json",
            "ConvertFrom-Json",
            "PSObject.Properties.Name -contains \"valid\"",
            "[bool]$parsed.valid",
            "$exitCode -eq 0",
            "Valid = $false",
            "Resolve-VenvPython",
        ):
            self.assertIn(needle, check_fn, needle)
        self.assertLess(
            check_fn.index("if ($script:DryRun)"),
            check_fn.index("--check-only"),
        )
        exec_part = main[main.index("$launcherLockAcquired = $false") :]
        self.assertNotIn("(Get-Item -LiteralPath $nativePath).Length -gt 0", exec_part)
        self.assertIn(
            "$nativeLocalCheck = Get-NativeLocalCheck -Repo $script:RepoRoot -PythonExe $Python",
            exec_part,
        )
        self.assertLess(
            exec_part.index("$existingNativeUsable = $false"),
            exec_part.index("Get-NativeLocalCheck"),
        )
        valid_check_block = _extract_ps_block(
            exec_part, "if ($nativeLocalCheck.Valid) {"
        )
        self.assertIn("$existingNativeUsable = $true", valid_check_block)
        existing_block = _extract_ps_block(exec_part, "if ($existingNativeUsable) {")
        self.assertIn("Start-NativeModUpdaterBackground", existing_block)
        self.assertNotIn("Invoke-NativeModUpdater", existing_block)
        started_block = _extract_ps_block(
            existing_block, "if ($backgroundUpdater.Started) {"
        )
        self.assertIn("$backgroundUpdaterStarted = $true", started_block)
        self.assertIn("$updaterInfo.Handled = $true", started_block)
        self.assertIn("$updaterInfo.NativeReady = $true", started_block)
        self.assertIn("Wait-NativeModUpdaterBackground -Process", started_block)
        self.assertIn("validated existing native binary", started_block)
        self.assertIn("before agent launch to avoid native binary replacement race", started_block)
        bg_fallback_block = existing_block[
            existing_block.index(started_block) + len(started_block) :
        ]
        self.assertNotIn("$updaterInfo.Handled = $true", bg_fallback_block)
        self.assertNotIn("$updaterInfo.NativeReady = $true", bg_fallback_block)
        self.assertIn("background native/mod updater failed to start", bg_fallback_block)
        self.assertEqual(exec_part.count("$updaterInfo.Handled = $true"), 1)
        self.assertEqual(exec_part.count("$updaterInfo.NativeReady = $true"), 1)
        sync_fallback = _extract_ps_block(
            exec_part, "if (-not $backgroundUpdaterStarted) {"
        )
        self.assertIn(
            "$updaterInfo = Invoke-NativeModUpdater -Repo $script:RepoRoot", sync_fallback
        )
        legacy_if = exec_part[
            exec_part.index("if ($updaterInfo.Handled -and $updaterInfo.NativeReady) {") :
        ]
        self.assertIn("$prebuiltNative = Sync-ReleaseNative -ReleaseInfo $releaseInfo", legacy_if)
        self.assertIn("Invoke-ConditionalNativeRebuild", legacy_if)
        self.assertEqual(sync_fallback.count("NativeReady = $true"), 0)
        self.assertLess(
            main.index("Start-NativeModUpdaterBackground -Repo"),
            main.index("Start-Process @startParams"),
        )
        self.assertIn('$updaterInfo = Invoke-NativeModUpdater -Repo $script:RepoRoot', main)
        exec_part = main[main.index("$launcherLockAcquired = $false") :]
        self.assertLess(
            exec_part.index("Sync-GitRepository"),
            exec_part.index("Invoke-NativeModUpdater"),
        )
        self.assertLess(
            exec_part.index("Invoke-NativeModUpdater"),
            exec_part.index("Sync-ReleaseCheckpoint -ReleaseInfo"),
        )
        self.assertLess(
            main.index("Sync-ReleaseNative -ReleaseInfo"),
            main.index("Ensure-BalatroBotServer -Url"),
        )
        self.assertIn("native extension missing and rebuild failed; skipping agent launch", main)
        dry_block = _extract_ps_block(main, "if ($script:DryRun) {")
        self.assertIn("Invoke-NativeModUpdater", dry_block)
        self.assertIn("NativeModUpdater", updater_fn)
        self.assertNotIn("/Users/", text)

    def _ps_decision_parts(self) -> tuple[str, str, str, str]:
        text = LAUNCHER_PATH.read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(text)
        main = _ps_main(text)
        exec_part = main[main.index("$launcherLockAcquired = $false") :]
        existing_block = _extract_ps_block(exec_part, "if ($existingNativeUsable) {")
        started_block = _extract_ps_block(
            existing_block, "if ($backgroundUpdater.Started) {"
        )
        sync_fallback = _extract_ps_block(
            exec_part, "if (-not $backgroundUpdaterStarted) {"
        )
        return text, exec_part, existing_block, started_block + "\n---\n" + sync_fallback

    def test_ps1_invalid_existing_native_uses_sync_fallback_and_legacy_gate(self) -> None:
        text, exec_part, existing_block, _rest = self._ps_decision_parts()
        check_fn = _extract_ps_function(text, "Get-NativeLocalCheck")
        self.assertIn("--check-only", check_fn)
        self.assertIn("--json", check_fn)
        self.assertIn("[bool]$parsed.valid", check_fn)
        self.assertIn("$exitCode -eq 0", check_fn)
        # Length-only usability is gone; only the real local check sets usable.
        self.assertNotIn("Length -gt 0", exec_part)
        self.assertEqual(exec_part.count("$existingNativeUsable = $true"), 1)
        valid_block = _extract_ps_block(
            exec_part, "if ($nativeLocalCheck.Valid) {"
        )
        self.assertIn("$existingNativeUsable = $true", valid_block)
        self.assertIn(
            "existing _native.pyd failed fast local validation", exec_part
        )
        # Invalid existing -> existingNativeUsable stays false -> background is
        # skipped -> backgroundUpdaterStarted stays false -> sync Invoke runs.
        self.assertIn("Start-NativeModUpdaterBackground", existing_block)
        self.assertIn("$backgroundUpdaterStarted = $false", exec_part)
        sync_fallback = _extract_ps_block(
            exec_part, "if (-not $backgroundUpdaterStarted) {"
        )
        self.assertIn(
            "$updaterInfo = Invoke-NativeModUpdater -Repo $script:RepoRoot",
            sync_fallback,
        )
        # Legacy Sync-ReleaseNative + rebuild gate sit in the else branch when
        # updater did not prove Handled AND NativeReady.
        legacy_anchor = "if ($updaterInfo.Handled -and $updaterInfo.NativeReady) {"
        self.assertIn(legacy_anchor, exec_part)
        legacy_tail = exec_part[exec_part.index(legacy_anchor) :]
        self.assertIn(
            "$prebuiltNative = Sync-ReleaseNative -ReleaseInfo $releaseInfo",
            legacy_tail,
        )
        self.assertIn("Invoke-ConditionalNativeRebuild", legacy_tail)
        self.assertIn(
            "native extension missing and rebuild failed; skipping agent launch",
            legacy_tail,
        )

    def test_ps1_background_start_failure_runs_sync_fallback_not_skipping_legacy(self) -> None:
        _text, exec_part, existing_block, _rest = self._ps_decision_parts()
        started_block = _extract_ps_block(
            existing_block, "if ($backgroundUpdater.Started) {"
        )
        after_started = existing_block[
            existing_block.index(started_block) + len(started_block) :
        ]
        # False Started path must not mark handled/nativeReady.
        self.assertIn(
            "background native/mod updater failed to start", after_started
        )
        self.assertNotIn("$backgroundUpdaterStarted = $true", after_started)
        self.assertNotIn("$updaterInfo.Handled = $true", after_started)
        self.assertNotIn("$updaterInfo.NativeReady = $true", after_started)
        # Since backgroundUpdaterStarted remains false, sync fallback executes.
        sync_fallback = _extract_ps_block(
            exec_part, "if (-not $backgroundUpdaterStarted) {"
        )
        self.assertIn("Invoke-NativeModUpdater", sync_fallback)
        self.assertIn(
            "synchronous native/mod updater did not run; falling back to legacy native gate",
            sync_fallback,
        )
        # Invoke-NativeModUpdater only reports Handled on refreshed status JSON.
        check_fn = _extract_ps_function(
            LAUNCHER_PATH.read_text(encoding="utf-8"), "Invoke-NativeModUpdater"
        )
        self.assertIn("$statusSeq -gt $previousSeq", check_fn)
        self.assertIn("not marking native as handled", check_fn)
        self.assertLess(
            check_fn.index("$statusSeq -gt $previousSeq"),
            check_fn.index("$result.Handled = $true"),
        )
        self.assertIn(
            "if ($updaterInfo.Handled -and $updaterInfo.NativeReady) {",
            exec_part,
        )

    def test_ps1_valid_existing_waits_bounded_for_background_updater_before_launch(self) -> None:
        text, exec_part, existing_block, _rest = self._ps_decision_parts()
        started_block = _extract_ps_block(
            existing_block, "if ($backgroundUpdater.Started) {"
        )
        self.assertIn("$backgroundUpdaterStarted = $true", started_block)
        self.assertIn("$updaterInfo.Handled = $true", started_block)
        self.assertIn("$updaterInfo.NativeReady = $true", started_block)
        self.assertIn("Wait-NativeModUpdaterBackground -Process", started_block)
        self.assertIn("validated existing native binary", started_block)
        self.assertIn("before agent launch to avoid native binary replacement race", started_block)
        # Bounded wait (never WaitForExit() without a timeout) before agent launch.
        wait_fn = _extract_ps_function(text, "Wait-NativeModUpdaterBackground")
        self.assertIn("$proc.WaitForExit($TimeoutMs)", wait_fn)
        self.assertIn("Stop-Process -Id $ProcessId -Force", wait_fn)
        self.assertIn("exceeded", wait_fn)
        self.assertIn("$TimeoutMs = 30000", wait_fn)
        self.assertIn("$script:NativeUpdaterWaitTimeoutMs = 30000", text)
        self.assertNotIn("WaitForExit()", wait_fn)
        self.assertLess(
            started_block.index("Wait-NativeModUpdaterBackground -Process"),
            started_block.index("$updaterInfo.NativeReady = $backgroundWait.NativeReady"),
        )
        bg_fn = _extract_ps_function(text, "Start-NativeModUpdaterBackground")
        self.assertIn("Start-Process @startParams", bg_fn)
        self.assertIn('WindowStyle = "Hidden"', bg_fn)
        self.assertNotIn("WaitForExit", bg_fn)
        # Background path skips sync Invoke and legacy gate; launch still runs.
        self.assertNotIn(
            "$updaterInfo = Invoke-NativeModUpdater", started_block
        )
        main = _ps_main(text)
        self.assertIn("Start-Process @startParams", exec_part)
        self.assertLess(
            main.index("Wait-NativeModUpdaterBackground -Process $backgroundUpdater.Process"),
            main.index("Start-Process @startParams"),
        )
        self.assertLess(
            exec_part.index("$backgroundUpdaterStarted = $true"),
            exec_part.index("Start-Process @startParams"),
        )

    def test_ps1_background_updater_timeout_and_status_fallback_keep_validated_native(self) -> None:
        text, exec_part, existing_block, _rest = self._ps_decision_parts()
        started_block = _extract_ps_block(
            existing_block, "if ($backgroundUpdater.Started) {"
        )
        for needle in (
            "if ($backgroundWait.StatusRefreshed -and $backgroundWait.TerminalStatus "
            "-and (-not $backgroundWait.TimedOut)) {",
            "background updater timed out; using validated existing native binary",
            "background native/mod updater timed out after ",
            "and was stopped; continuing with validated existing native binary",
            "$updaterInfo.RestartRequired = $backgroundWait.RestartRequired",
            "background native/mod updater ended in non-terminal phase",
            "background native/mod updater exited without refreshed status",
        ):
            self.assertIn(needle, started_block, needle)
        wait_fn = _extract_ps_function(text, "Wait-NativeModUpdaterBackground")
        for needle in (
            "StatusFile",
            "PreviousSeq",
            "$statusSeq -gt $PreviousSeq",
            "StatusRefreshed = $true",
            "TerminalStatus = $false",
            "if (($result.Phase -eq \"updated\") -or ($result.Phase -eq \"error\") "
            "-or ($result.Phase -eq \"idle\")) {",
            "NativeReady = [bool]$status.native_ready",
            "RestartRequired = [bool]$status.restart_required",
            "$proc.WaitForExit($TimeoutMs)",
            "Stop-Process -Id $ProcessId -Force",
            "[void]$proc.WaitForExit(3000)",
        ):
            self.assertIn(needle, wait_fn, needle)
        # Start records previous status seq so wait only trusts newly written status.
        bg_fn = _extract_ps_function(text, "Start-NativeModUpdaterBackground")
        self.assertIn("PreviousSeq = [long]-1", bg_fn)
        self.assertIn("$result.PreviousSeq = $previousSeq", bg_fn)
        self.assertIn("$result.Process = $updaterProcess", bg_fn)
        # Timeout branch still sets Handled/NativeReady for validated existing native,
        # and agent launch remains after wait.
        self.assertIn("$updaterInfo.Handled = $true", started_block)
        self.assertIn("$updaterInfo.NativeReady = $true", started_block)
        self.assertIn("Get-ValidatedExistingNativeFallback -Repo $script:RepoRoot", started_block)
        fallback_fn = _extract_ps_function(text, "Get-ValidatedExistingNativeFallback")
        self.assertIn("Get-NativeLocalCheck", fallback_fn)
        self.assertIn('$nativePath + ".bak"', fallback_fn)
        self.assertIn(
            "Copy-Item -LiteralPath $backupPath -Destination $nativePath -Force",
            fallback_fn,
        )
        self.assertLess(
            exec_part.index("$backgroundWait = Wait-NativeModUpdaterBackground"),
            exec_part.index("Get-ValidatedExistingNativeFallback"),
        )
        self.assertLess(
            exec_part.index("Get-ValidatedExistingNativeFallback"),
            exec_part.index("Start-Process @startParams"),
        )

    def test_hud_lua_update_status_hook_preserves_controls_and_schema(self) -> None:
        source = HUD_LUA_PATH.read_text(encoding="utf-8")
        _lua_static_syntax_check(source)
        for needle in (
            'HUD.UPDATE_STATUS_FILE = "fsd_update_status.json"',
            "HUD.UPDATE_STATUS_TTL_S",
            "HUD.UPDATE_RESTART_TTL_S",
            "HUD.UPDATE_STATUS_MAX_LEN",
            "poll_update_status()",
            "restart_required",
            "notice",
            "update_line",
            'if key == "f6" then',
            'if key == "f7" then',
            'if key == "f8" then',
            'if key == "f9" then',
            'if key == "f10" then',
            "[F7] Mini  [F8] Pause  [F9] Auto  [F10] Run",
        ):
            self.assertIn(needle, source, needle)
        update_block = source[
            source.index("local prev_update = love.update") : source.index(
                "local prev_draw = love.draw"
            )
        ]
        draw_block = source[
            source.index("local function draw_hud()") : source.index(
                "local function handle_keypressed"
            )
        ]
        self.assertIn("poll_update_status()", update_block)
        self.assertNotIn("poll_update_status()", draw_block)
        self.assertIn("update_line", draw_block)

    def test_hud_status_thresholds_match_updater_contract(self) -> None:
        self.assertEqual(nu.RESTART_NOTICE, RESTART_NOTICE)
        self.assertIn("restart", RESTART_NOTICE.lower())
        self.assertIn("Mod updated - applies on next restart", RESTART_NOTICE)
        self.assertIn("restart", nu.NATIVE_RESTART_NOTICE.lower())
        self.assertLessEqual(len(nu.NATIVE_RESTART_NOTICE), 56)
        self.assertLessEqual(len(nu.COMBINED_RESTART_NOTICE), 56)
        self.assertEqual(nu.restart_notice_for(True, False), nu.RESTART_NOTICE)
        self.assertEqual(nu.restart_notice_for(False, True), nu.NATIVE_RESTART_NOTICE)
        self.assertEqual(nu.restart_notice_for(True, True), nu.COMBINED_RESTART_NOTICE)
        self.assertEqual(nu.restart_notice_for(False, False), "")
        self.assertEqual(
            nu.resolve_mods_root(appdata="C:/AppData"),
            Path("C:/AppData") / "Balatro" / "Mods",
        )
        self.assertEqual(
            nu.resolve_mods_root(mods_root="custom-mods"), Path("custom-mods")
        )

    def test_ps1_wires_mods_root_auto_restart_and_health_wait(self) -> None:
        text = LAUNCHER_PATH.read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(text)
        self.assertIn("[switch]$NoBalatroAutoRestart", text)
        self.assertIn("$script:NoBalatroAutoRestart = [bool]$NoBalatroAutoRestart", text)
        updater_fn = _extract_ps_function(text, "Invoke-NativeModUpdater")
        bg_fn = _extract_ps_function(text, "Start-NativeModUpdaterBackground")
        for name, body in (("Invoke", updater_fn), ("Background", bg_fn)):
            self.assertIn("--mods-root", body, name)
            self.assertIn("Split-Path -Parent $HudDirectory", body, name)
            self.assertIn("--auto-restart-balatro", body, name)
            self.assertIn("--no-auto-restart-balatro", body, name)
            self.assertIn("$script:NoBalatroAutoRestart", body, name)
        for name in ("Invoke-NativeModUpdater", "Wait-NativeModUpdaterBackground"):
            body = _extract_ps_function(text, name)
            for needle in (
                "mods_changed_files",
                "balatro_restarted",
                "balatro_restart_action",
                "mod files updated (",
                "Balatro terminated and relaunched via Steam",
            ):
                self.assertIn(needle, body, (name, needle))
        wait_fn = _extract_ps_function(
            text, "Wait-BalatroBotServerHealthAfterRestart"
        )
        self.assertIn("Test-BalatroBotServerHealth", wait_fn)
        self.assertIn("Start-Sleep -Milliseconds 500", wait_fn)
        self.assertIn("if ($script:DryRun)", wait_fn)
        main = _ps_main(text)
        self.assertIn(
            "Wait-BalatroBotServerHealthAfterRestart -Url $script:BalatroBotUrl",
            main,
        )
        self.assertLess(
            main.index("Wait-BalatroBotServerHealthAfterRestart -Url $script:BalatroBotUrl"),
            main.index("Start-Process @startParams"),
        )
        self.assertIn("$updaterInfo.BalatroRestarted = [bool]$backgroundWait.BalatroRestarted", main)


class GitHubAuthTokenFallbackTest(unittest.TestCase):
    def setUp(self) -> None:
        nu._reset_github_auth_token_cache()
        self.addCleanup(nu._reset_github_auth_token_cache)

    def test_token_priority_env_over_gh_auth_token(self) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **_kwargs: Any) -> _Completed:
            calls.append(list(cmd))
            return _Completed(0, "gh-cli-token\n", "")

        tok = nu._get_github_auth_token(
            env={"GH_TOKEN": "gh-env", "GITHUB_TOKEN": "github-env"},
            runner=fake_run,
            which=lambda name: "/usr/bin/gh" if name == "gh" else None,
        )
        self.assertEqual(tok, "gh-env")
        self.assertEqual(calls, [])

        tok = nu._get_github_auth_token(
            env={"GITHUB_TOKEN": "github-env"},
            runner=fake_run,
            which=lambda name: "/usr/bin/gh" if name == "gh" else None,
        )
        self.assertEqual(tok, "github-env")
        self.assertEqual(calls, [])

        tok = nu._get_github_auth_token(
            env={},
            runner=fake_run,
            which=lambda name: "/usr/bin/gh" if name == "gh" else None,
        )
        self.assertEqual(tok, "gh-cli-token")
        self.assertEqual(calls, [["/usr/bin/gh", "auth", "token"]])

    def test_gh_auth_token_cached_once_when_env_unset(self) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> _Completed:
            calls.append(list(cmd))
            self.assertEqual(kwargs.get("timeout"), 3.0)
            self.assertFalse(kwargs.get("check", True))
            return _Completed(0, "cached-secret-token\n", "")

        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(nu.shutil, "which", return_value="/fake/gh"),
            mock.patch.object(nu.subprocess, "run", side_effect=fake_run),
        ):
            self.assertEqual(nu._get_github_auth_token(), "cached-secret-token")
            self.assertEqual(nu._get_github_auth_token(), "cached-secret-token")
        self.assertEqual(len(calls), 1)

    def test_gh_auth_token_missing_failure_timeout_and_multiline_fallback_none(self) -> None:
        tok = nu._get_github_auth_token(
            env={},
            runner=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no run")),
            which=lambda _name: None,
        )
        self.assertIsNone(tok)

        tok = nu._get_github_auth_token(
            env={},
            runner=lambda *_a, **_k: _Completed(1, "not logged in\n", "err"),
            which=lambda _name: "/fake/gh",
        )
        self.assertIsNone(tok)

        def timeout_run(*_a: Any, **_k: Any) -> _Completed:
            raise subprocess.TimeoutExpired(cmd=["gh", "auth", "token"], timeout=3.0)

        tok = nu._get_github_auth_token(
            env={},
            runner=timeout_run,
            which=lambda _name: "/fake/gh",
        )
        self.assertIsNone(tok)

        tok = nu._get_github_auth_token(
            env={},
            runner=lambda *_a, **_k: _Completed(0, "line1\nline2\n", ""),
            which=lambda _name: "/fake/gh",
        )
        self.assertIsNone(tok)

    def test_api_asset_download_uses_bearer_and_octet_stream_without_leaking_token(self) -> None:
        secret = "ghp_" + "super_secret_test_value_12345"
        captured: list[Any] = []

        def fake_open(request: Any, timeout: float | None = None) -> _FakeResponse:
            captured.append(request)
            return _FakeResponse(b"private-asset-bytes")

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "_native.pyd"
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(nu.shutil, "which", return_value="/fake/gh"),
                mock.patch.object(
                    nu.subprocess,
                    "run",
                    return_value=_Completed(0, f"{secret}\n", ""),
                ),
            ):
                with mock.patch("builtins.print") as mock_print:
                    nu.download_release_asset(
                        tmp,
                        "v1",
                        {
                            "name": "_native.pyd",
                            "browser_download_url": (
                                "https://github.com/owner/repo/releases/download/v1/_native.pyd"
                            ),
                            "url": "https://api.github.com/repos/owner/repo/releases/assets/987654",
                        },
                        dest,
                        urlopen=fake_open,
                    )
                    self.assertEqual(mock_print.call_count, 0)
            self.assertEqual(dest.read_bytes(), b"private-asset-bytes")
            self.assertEqual(len(captured), 1)
            req = captured[0]
            self.assertEqual(
                req.full_url,
                "https://api.github.com/repos/owner/repo/releases/assets/987654",
            )
            self.assertEqual(req.get_header("Authorization"), f"Bearer {secret}")
            self.assertEqual(req.get_header("Accept"), "application/octet-stream")


if __name__ == "__main__":
    unittest.main()
