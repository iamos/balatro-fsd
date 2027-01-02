"""Windows 11 auto native binary and Steamodded mod sync updater.

Stdlib-only, CPU-only, and safe to run on Windows 11 or in tests on macOS:
  * Fast local check of ``src/balatro_fsd/_native.pyd`` (existence, required
    native symbols / version marker, SHA-256 against local sidecars).
  * Non-developer default: download the prebuilt Windows x86_64 ``_native.pyd``
    plus ``SHA256SUMS.txt`` from the GitHub Release, verify SHA-256 and PE
    policy, then atomically replace the local binary while keeping the previous
    binary on any failure or when offline.
  * Developer fallback: only when local git source is newer than the release
    AND ``cargo`` is installed, run ``cargo build --locked --release -p
    balatro-py --features pyo3/extension-module`` and atomically install
    ``target/release/_native.dll`` as ``src/balatro_fsd/_native.pyd``.
  * Sync only changed files from ``mods/BalatroFSD_Exporter`` and
    ``mods/BalatroFSD_HUD`` into ``%APPDATA%\\Balatro\\Mods`` (injectable for
    tests); changed Lua files set a single restart-required notice.
  * Emit concise, structured, atomic status JSON for the HUD with phase, seq,
    and TTL-friendly fields; failures never raise out of ``run_update`` and
    never block agent launch.

No personal paths, secrets, or network calls in tests. All network, command,
and filesystem side effects are injectable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)

NATIVE_FILENAME = "_native.pyd"
NATIVE_ASSET_NAME = "_native.pyd"
NATIVE_SUMS_ASSET_NAME = "SHA256SUMS.txt"
NATIVE_DLL_REL = Path("target") / "release" / "_native.dll"
NATIVE_STATE_REL = Path("artifacts") / "native_update_state.json"
NATIVE_SUMS_REL = Path("artifacts") / NATIVE_SUMS_ASSET_NAME
DEFAULT_STATUS_FILENAME = "fsd_update_status.json"
STATUS_SCHEMA = "win11_fsd_update_v1"
NATIVE_STATE_SCHEMA = "win11_native_update_v1"
NATIVE_VERSION_MARKER = "balatro_fsd._native"
FORBIDDEN_NATIVE_MARKERS = ("heuristic-v3",)
MOD_DIRS = ("BalatroFSD_Exporter", "BalatroFSD_HUD")
# Only source payload/metadata files are ever copied into the live Mods tree.
# Runtime state files written by the HUD/agent/launcher are never source-synced
# and are never deleted or overwritten by the mod sync.
MOD_PAYLOAD_SUFFIXES = (".lua", ".json", ".toml")
PROTECTED_RUNTIME_FILES = frozenset(
    {
        "fsd_hud_config.json",
        "fsd_hud_config.json.bak",
        "fsd_hud_state.json",
        "fsd_hud_control.json",
        "fsd_agent.lock",
        "fsd_update_status.json",
        "fsd_agent.log",
        "fsd_hud_launch.log",
        "live_autolaunch.log",
        "fsd_repo_root.txt",
        "launch_agent.vbs",
        "launch_auto_sync.vbs",
        "launch_manual_sync.vbs",
        "launch_agent_direct.vbs",
    }
)
BALATRO_STEAM_APP_ID = "2379780"
BALATRO_STEAM_URL = f"steam://rungameid/{BALATRO_STEAM_APP_ID}"
BALATRO_PROCESS_IMAGE = "Balatro.exe"
MOD_AUTO_RESTART_COOLDOWN_S = 45.0
MOD_AUTO_RESTART_MARKER_REL = Path("artifacts") / "mod_auto_restart.json"
MOD_AUTO_RESTART_MARKER_SCHEMA = "win11_mod_auto_restart_v1"
RESTART_NOTICE = "Mod updated - applies on next restart"
NATIVE_RESTART_NOTICE = "Native binary updated - applies on next restart"
COMBINED_RESTART_NOTICE = "Native binary + mods updated - applies on next restart"
OFFLINE_FALLBACK_NOTICE = "Offline/rate limit; local kept - retry or manual"
MAX_STATUS_MESSAGE_LEN = 96
PHASES = (
    "idle",
    "checking",
    "downloading",
    "verifying",
    "building",
    "copying",
    "updated",
    "error",
)

# Required live PyO3 exports. ``OverlapPimcScheduler`` is a pure-Python live
# scheduler (``balatro_fsd.live.overlap_scheduler``) layered on top of the
# native ``AnytimePimcSession`` / ``PimcCancelHandle`` bindings, so only the
# actual compiled exports are matched in the native binary bytes.
REQUIRED_NATIVE_SYMBOLS = (
    "PyInit__native",
    "AnytimePimcSession",
    "PimcCancelHandle",
)
RECOMMENDED_NATIVE_SYMBOLS = (
    "AnytimePimcResult",
    "NativeHybridVecEnv",
    "NativeEvalArena",
    "NativeClosedLoopRollout",
    "NativeClosedLoopTask",
    "NativeClosedLoopPool",
    "NativePoolStepReport",
    "physics_summary_version",
    "hybrid_obs_dim",
    "num_macro_actions",
)
DEV_CARGO_BUILD_COMMAND = (
    "cargo",
    "build",
    "--locked",
    "--release",
    "-p",
    "balatro-py",
    "--features",
    "pyo3/extension-module",
)
SHA256_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class UpdateError(RuntimeError):
    """Base error for updater failures (kept non-fatal at the orchestration layer)."""


class ChecksumMismatchError(UpdateError):
    """Raised when a downloaded or local native binary fails SHA-256 verification."""


class ReleaseLookupError(UpdateError):
    """Raised when the GitHub release API lookup fails (offline/rate limit/etc.)."""


def _concise(text: Any, limit: int = MAX_STATUS_MESSAGE_LEN) -> str:
    """Collapse whitespace to one line and bound status message length."""
    out = " ".join(str(text or "").split())
    if len(out) > limit:
        out = out[: max(0, limit - 3)].rstrip() + "..."
    return out


def restart_notice_for(lua_changed: bool, native_updated: bool) -> str:
    """Return the HUD restart-required notice for the files actually updated."""
    if lua_changed and native_updated:
        return COMBINED_RESTART_NOTICE
    if lua_changed:
        return RESTART_NOTICE
    if native_updated:
        return NATIVE_RESTART_NOTICE
    return ""


def _safe_filename(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Release asset name must be non-empty")
    if (
        "/" in name
        or "\\" in name
        or ".." in name
        or name.startswith("-")
        or any(ord(ch) < 32 or ch.isspace() for ch in name)
    ):
        raise ValueError(f"Unsafe release asset name: {name!r}")
    return name


def _safe_tag(tag: Any) -> str:
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError("Release tag must be non-empty")
    if (
        tag.startswith("-")
        or ".." in tag
        or any(ch in "/\\*?[] \t\r\n" for ch in tag)
        or any(ord(ch) < 32 for ch in tag)
    ):
        raise ValueError(f"Unsafe release tag: {tag!r}")
    return tag


_GITHUB_API_HOST = "api.github.com"
_GITHUB_DOWNLOAD_HOST = "github.com"
_GITHUB_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_GITHUB_API_RELEASE_PATH_RE = re.compile(
    r"^/repos/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/releases"
    r"(?:/(?:latest|tags/[^/]+))?$"
)
_GITHUB_API_ASSET_PATH_RE = re.compile(
    r"^/repos/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/releases/assets/[0-9]+$"
)
_GITHUB_DOWNLOAD_PATH_RE = re.compile(
    r"^/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/releases/download/([^/]+)/([^/]+)$"
)


def _validate_github_repo_slug(slug: Any) -> str:
    if not isinstance(slug, str):
        raise UpdateError("invalid GitHub repository slug")
    parts = slug.split("/")
    if len(parts) != 2:
        raise UpdateError("invalid GitHub repository slug")
    for part in parts:
        if not _GITHUB_SEGMENT_RE.fullmatch(part) or part in (".", ".."):
            raise UpdateError("invalid GitHub repository slug")
    return slug


def _validate_github_url(
    url: str,
    *,
    kind: str,
    asset_name: str | None = None,
) -> str:
    """Restrict release/API URLs to expected HTTPS GitHub hosts and paths."""
    if not isinstance(url, str) or not url.strip():
        raise UpdateError("empty GitHub URL")
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme != "https":
        raise UpdateError("GitHub URL must use https")
    if parsed.username is not None or parsed.password is not None:
        raise UpdateError("GitHub URL must not contain credentials")
    if parsed.port not in (None, 443):
        raise UpdateError("GitHub URL must not use a custom port")
    if parsed.query or parsed.fragment:
        raise UpdateError("GitHub URL must not contain query/fragment")
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if (
        not path.startswith("/")
        or "//" in path
        or "\\" in path
        or ".." in path
        or any(ord(ch) < 32 or ch.isspace() for ch in path)
    ):
        raise UpdateError("unsafe GitHub URL path")
    if kind == "api_release":
        if host != _GITHUB_API_HOST:
            raise UpdateError("GitHub API URL host not allowed")
        if _GITHUB_API_RELEASE_PATH_RE.fullmatch(path) is None:
            raise UpdateError("unexpected GitHub API release path")
    elif kind == "api_asset":
        if host != _GITHUB_API_HOST:
            raise UpdateError("GitHub API asset URL host not allowed")
        if _GITHUB_API_ASSET_PATH_RE.fullmatch(path) is None:
            raise UpdateError("unexpected GitHub API asset path")
    elif kind == "download":
        if host != _GITHUB_DOWNLOAD_HOST:
            raise UpdateError("GitHub download URL host not allowed")
        match = _GITHUB_DOWNLOAD_PATH_RE.fullmatch(path)
        if match is None:
            raise UpdateError("unexpected GitHub release download path")
        if asset_name is not None and urllib.parse.unquote(match.group(4)) != asset_name:
            raise UpdateError("GitHub download URL asset name mismatch")
    else:
        raise UpdateError(f"unknown GitHub URL kind: {kind}")
    return parsed.geturl()


_GH_TOKEN_CACHE: dict[str, Any] = {"resolved": False, "token": None}


def _reset_github_auth_token_cache() -> None:
    _GH_TOKEN_CACHE["resolved"] = False
    _GH_TOKEN_CACHE["token"] = None


def _get_github_auth_token(
    *,
    env: Mapping[str, str] | None = None,
    runner: Callable[..., Any] | None = None,
    which: Callable[[str], str | None] | None = None,
    use_cache: bool = True,
) -> str | None:
    """Resolve optional GitHub token: GH_TOKEN > GITHUB_TOKEN > gh auth token > None."""
    environ = os.environ if env is None else env
    gh_token = (environ.get("GH_TOKEN") or "").strip()
    if gh_token:
        return gh_token
    github_token = (environ.get("GITHUB_TOKEN") or "").strip()
    if github_token:
        return github_token
    should_cache = use_cache and env is None and runner is None and which is None
    if should_cache and _GH_TOKEN_CACHE["resolved"]:
        cached = _GH_TOKEN_CACHE["token"]
        return cached if isinstance(cached, str) and cached else None
    find_tool = which or shutil.which
    run = runner or subprocess.run
    token: str | None = None
    try:
        gh = find_tool("gh")
        if gh:
            completed = run(
                [gh, "auth", "token"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if getattr(completed, "returncode", 1) == 0:
                raw = str(getattr(completed, "stdout", "") or "").strip()
                if raw and "\n" not in raw and "\r" not in raw:
                    token = raw
    except Exception:  # noqa: BLE001 - optional gh auth fallback must never crash
        token = None
    if should_cache:
        _GH_TOKEN_CACHE["resolved"] = True
        _GH_TOKEN_CACHE["token"] = token
    return token


def _github_request_headers(
    url: str,
    *,
    kind: str,
    accept: str = "",
    asset_name: str | None = None,
    token: str | None = None,
    which: Callable[[str], str | None] | None = None,
) -> dict[str, str]:
    _validate_github_url(url, kind=kind, asset_name=asset_name)
    headers = {"User-Agent": "balatro-fsd-win11-native-updater"}
    if accept:
        headers["Accept"] = accept
    resolved_token = _get_github_auth_token(which=which) if token is None else token
    if resolved_token:
        host = (urllib.parse.urlsplit(url).hostname or "").lower()
        if host in (_GITHUB_API_HOST, _GITHUB_DOWNLOAD_HOST):
            headers["Authorization"] = f"Bearer {resolved_token}"
    return headers


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_sha256sums_text(text: str, asset_name: str = NATIVE_ASSET_NAME) -> str:
    """Parse strict single-line ``<sha256>  <asset_name>`` SHA256SUMS.txt."""
    asset_name = _safe_filename(asset_name)
    if not isinstance(text, str) or not text:
        raise ValueError("SHA256SUMS.txt is empty or unreadable")
    normalized = text.replace("\r\n", "\n")
    if normalized.endswith("\n"):
        normalized = normalized[:-1]
    if not normalized or "\r" in normalized or "\n" in normalized:
        raise ValueError("SHA256SUMS.txt must contain exactly one non-empty line")
    match = SHA256_LINE_RE.fullmatch(normalized)
    if match is None:
        raise ValueError(f"Malformed SHA256SUMS.txt line: {normalized!r}")
    if match.group(2) != asset_name:
        raise ValueError(
            f"SHA256SUMS.txt entry is for {match.group(2)!r}, expected {asset_name!r}"
        )
    return match.group(1)


def extract_asset_digest(asset: Mapping[str, Any]) -> str | None:
    """Return a validated lowercase SHA-256 hex digest from GitHub asset metadata."""
    if not isinstance(asset, Mapping):
        return None
    raw = asset.get("digest")
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.lower().startswith("sha256:"):
        text = text[7:]
    text = text.lower()
    if not SHA256_HEX_RE.fullmatch(text):
        return None
    return text


def cleanup_stale_native_temp_files(
    repo_dir: Path | str,
    *,
    current_pid: int | None = None,
    log: Callable[[str], None] | None = None,
) -> list[str]:
    """Best-effort removal of stale ``_native.pyd`` temp files.

    Never raises and never removes temp files tagged with the current process
    PID (which may be actively staging an atomic update).
    """
    repo = Path(repo_dir)
    native_dir = repo / "src" / "balatro_fsd"
    pid = os.getpid() if current_pid is None else int(current_pid)
    skip_names = {
        f"_native.pyd.tmp.{pid}",
        f"_native.pyd.download.{pid}.tmp",
    }
    removed: list[str] = []
    try:
        if not native_dir.is_dir():
            return removed
        candidates = sorted(native_dir.iterdir(), key=lambda item: item.name)
    except OSError:
        return removed
    for path in candidates:
        try:
            name = path.name
            if not path.is_file():
                continue
            if not (
                name.startswith("_native.pyd.tmp.")
                or (
                    name.startswith("_native.pyd.download.")
                    and name.endswith(".tmp")
                )
            ):
                continue
            if name in skip_names:
                continue
            path.unlink()
            removed.append(name)
            if log is not None:
                log(f"[native] removed stale temp file: {name}")
        except OSError:
            continue
        except Exception as _exc:  # noqa: BLE001 - cleanup must never break launch
            _LOG.debug("suppressed non-fatal error at L439: %s", _exc)
            continue
    return removed


def _looks_offline_or_rate_limit(text: Any) -> bool:
    lowered = str(text or "").lower()
    patterns = (
        "offline",
        "rate limit",
        "rate-limit",
        "403",
        "429",
        "timed out",
        "timeout",
        "name resolution",
        "no such host",
        "connection",
        "network",
        "unreachable",
        "ssl",
        "tls",
    )
    return any(token in lowered for token in patterns)


def validate_native_binary(
    data: bytes,
    *,
    asset_name: str = NATIVE_ASSET_NAME,
    required_symbols: Sequence[str] = ("PyInit__native",),
    forbid_markers: Sequence[str] = FORBIDDEN_NATIVE_MARKERS,
) -> dict[str, Any]:
    """Validate the Windows x86_64 PE PyO3 extension policy and markers."""
    if len(data) < 64:
        raise UpdateError(f"{asset_name} is unexpectedly small ({len(data)} bytes)")
    if data[:2] != b"MZ":
        raise UpdateError(f"{asset_name} does not start with an MZ/PE header")
    pe_offset = int.from_bytes(data[0x3C:0x40], "little")
    if pe_offset + 6 > len(data) or data[pe_offset : pe_offset + 4] != b"PE\0\0":
        raise UpdateError(f"Invalid PE signature in {asset_name}")
    machine = int.from_bytes(data[pe_offset + 4 : pe_offset + 6], "little")
    if machine != 0x8664:
        raise UpdateError(
            f"Expected x86_64 PE machine 0x8664 in {asset_name}, got 0x{machine:04x}"
        )
    missing = [symbol for symbol in required_symbols if symbol.encode() not in data]
    if missing:
        raise UpdateError(
            f"Missing required native symbol marker(s) in {asset_name}: {', '.join(missing)}"
        )
    forbidden = [marker for marker in forbid_markers if marker.encode() in data]
    if forbidden:
        raise UpdateError(
            f"Forbidden marker(s) present in {asset_name}: {', '.join(forbidden)}"
        )
    return {
        "asset_name": asset_name,
        "size_bytes": len(data),
        "sha256": sha256_bytes(data),
        "pe_machine": f"0x{machine:04x}",
        "required_symbols_ok": True,
        "version_marker_present": NATIVE_VERSION_MARKER.encode() in data,
    }


def _state_path_for(repo: Path) -> Path:
    return repo / NATIVE_STATE_REL


def _sums_candidates(repo: Path, binary_path: Path) -> list[Path]:
    return [
        repo / NATIVE_SUMS_REL,
        binary_path.parent / NATIVE_SUMS_ASSET_NAME,
        binary_path.with_name(binary_path.name + ".sha256"),
        repo / NATIVE_SUMS_ASSET_NAME,
    ]


def _read_local_state(
    repo: Path, state_path: Path | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    path = state_path if state_path is not None else _state_path_for(repo)
    if not path.is_file():
        return None, None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"version marker unreadable: {type(exc).__name__}"
    if not isinstance(raw, dict):
        return None, "version marker must be a JSON object"
    if raw.get("schema") != NATIVE_STATE_SCHEMA:
        return raw, "version marker schema mismatch"
    return raw, None


def check_local_native(
    repo_dir: Path | str,
    *,
    binary_path: Path | str | None = None,
    expected_sha256: str | None = None,
    sums_path: Path | str | None = None,
    state_path: Path | str | None = None,
    required_symbols: Sequence[str] = REQUIRED_NATIVE_SYMBOLS,
) -> dict[str, Any]:
    """Fast local check of ``_native.pyd`` existence, symbols, SHA-256, marker."""
    repo = Path(repo_dir)
    path = (
        Path(binary_path)
        if binary_path is not None
        else repo / "src" / "balatro_fsd" / NATIVE_FILENAME
    )
    marker_path = Path(state_path) if state_path is not None else _state_path_for(repo)
    result: dict[str, Any] = {
        "path": str(path),
        "exists": False,
        "size_bytes": 0,
        "sha256": None,
        "expected_sha256": None,
        "sums_path": None,
        "sha_match": None,
        "pe_machine": None,
        "required_symbols": list(required_symbols),
        "missing_symbols": [],
        "required_symbols_ok": False,
        "version_marker_ok": False,
        "version_marker": NATIVE_VERSION_MARKER,
        "state_path": str(marker_path),
        "issues": [],
        "valid": False,
    }
    issues: list[str] = result["issues"]
    if not path.is_file():
        issues.append("native binary missing")
        return result
    result["exists"] = True
    try:
        data = path.read_bytes()
    except OSError as exc:
        issues.append(f"native binary unreadable: {type(exc).__name__}")
        return result
    result["size_bytes"] = len(data)
    actual_sha = sha256_bytes(data)
    result["sha256"] = actual_sha
    try:
        info = validate_native_binary(data, required_symbols=required_symbols)
    except UpdateError as exc:
        issues.append(str(exc))
        present = [
            symbol
            for symbol in required_symbols
            if symbol.encode() in data
        ]
        result["missing_symbols"] = [
            symbol for symbol in required_symbols if symbol not in present
        ]
    else:
        result["required_symbols_ok"] = True
        result["pe_machine"] = info["pe_machine"]
        result["version_marker"] = (
            NATIVE_VERSION_MARKER
            if info["version_marker_present"]
            else "PyInit__native"
        )

    expected: str | None = None
    candidates: list[Path] = []
    if expected_sha256 is not None:
        if not SHA256_HEX_RE.fullmatch(expected_sha256):
            issues.append("invalid explicit expected SHA-256")
        else:
            expected = expected_sha256
    elif sums_path is not None:
        candidates = [Path(sums_path)]
    else:
        candidates = _sums_candidates(repo, path)
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8")
            parsed = parse_sha256sums_text(text, path.name)
        except (OSError, ValueError) as exc:
            issues.append(f"invalid SHA-256 file {candidate.name}: {_concise(exc, 64)}")
            result["sums_path"] = str(candidate)
            expected = ""
            break
        expected = parsed
        result["sums_path"] = str(candidate)
        break
    result["expected_sha256"] = expected if expected is not None else None
    if expected:
        if actual_sha == expected:
            result["sha_match"] = True
        else:
            result["sha_match"] = False
            issues.append("native binary SHA-256 mismatch")

    marker, marker_issue = _read_local_state(repo, marker_path)
    if marker_issue:
        issues.append(marker_issue)
    elif marker is not None:
        marker_sha = marker.get("sha256")
        if not isinstance(marker_sha, str) or not SHA256_HEX_RE.fullmatch(marker_sha):
            issues.append("version marker missing SHA-256")
        elif marker_sha != actual_sha:
            issues.append("version marker SHA-256 mismatch")
        else:
            result["version_marker_ok"] = True
            result["version_marker"] = str(
                marker.get("version_marker") or NATIVE_VERSION_MARKER
            )
    else:
        # No sidecar yet (legacy/dev binary): binary marker check alone is ok.
        result["version_marker_ok"] = bool(result["required_symbols_ok"])
    result["valid"] = bool(result["required_symbols_ok"]) and not issues
    return result


def persist_native_state(
    repo_dir: Path | str,
    *,
    sha256: str,
    source: str,
    tag: str = "",
    version_marker: str = NATIVE_VERSION_MARKER,
    now_fn: Callable[[], float] = time.time,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    repo = Path(repo_dir)
    payload = {
        "schema": NATIVE_STATE_SCHEMA,
        "sha256": sha256,
        "version_marker": version_marker,
        "source": source,
        "tag": tag,
        "updated_at": int(now_fn()),
    }
    return _write_json_atomic(_state_path_for(repo), payload, sleep_fn=sleep_fn)


def persist_native_sums(
    repo_dir: Path | str,
    sha256: str,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    repo = Path(repo_dir)
    target = repo / NATIVE_SUMS_REL
    payload = f"{sha256}  {NATIVE_ASSET_NAME}\n".encode("ascii")
    try:
        if target.is_file() and target.read_bytes() == payload:
            return True
        _atomic_install_bytes(payload, target, sleep_fn=sleep_fn)
        return True
    except OSError:
        return False


def _snapshot_optional_file(path: Path) -> bytes | None:
    try:
        return path.read_bytes() if path.is_file() else None
    except OSError:
        return None


def _restore_optional_file(
    path: Path,
    data: bytes | None,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    try:
        if data is None:
            if path.exists():
                path.unlink()
            return True
        _atomic_install_bytes(data, path, sleep_fn=sleep_fn)
        return True
    except OSError:
        return False


def _snapshot_native_outputs(repo: Path, native_path: Path) -> dict[str, bytes | None]:
    return {
        "native": _snapshot_optional_file(native_path),
        "state": _snapshot_optional_file(_state_path_for(repo)),
        "sums": _snapshot_optional_file(repo / NATIVE_SUMS_REL),
    }


def _restore_native_outputs(
    repo: Path,
    native_path: Path,
    snapshot: Mapping[str, bytes | None],
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    ok_native = _restore_optional_file(
        native_path, snapshot.get("native"), sleep_fn=sleep_fn
    )
    ok_state = _restore_optional_file(
        _state_path_for(repo), snapshot.get("state"), sleep_fn=sleep_fn
    )
    ok_sums = _restore_optional_file(
        repo / NATIVE_SUMS_REL, snapshot.get("sums"), sleep_fn=sleep_fn
    )
    return ok_native and ok_state and ok_sums


def resolve_pyo3_python(
    repo_dir: Path | str,
    python_exe: Path | str | None = None,
) -> str:
    """Resolve the Windows venv interpreter for PYO3_PYTHON consistently."""
    if python_exe is not None:
        text = str(python_exe).strip()
        if text and text.lower() not in ("python", "python.exe", "pythonw", "pythonw.exe"):
            return text
    repo = Path(repo_dir)
    for relative in (
        Path(".venv") / "Scripts" / "python.exe",
        Path(".venv") / "Scripts" / "pythonw.exe",
        Path(".venv") / "bin" / "python",
    ):
        candidate = repo / relative
        if candidate.is_file():
            return str(candidate)
    return ""


def _cargo_build_env(
    repo: Path,
    python_exe: Path | str | None,
) -> dict[str, str]:
    env = os.environ.copy()
    pyo3_python = resolve_pyo3_python(repo, python_exe)
    if pyo3_python:
        env["PYO3_PYTHON"] = pyo3_python
    return env


def _clear_readonly_best_effort(path: Path) -> None:
    """Clear a Windows read-only attribute (safe no-op on non-Windows/absent)."""
    try:
        if path.exists():
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    except OSError:
        pass
    except Exception as _exc:  # noqa: BLE001 - best-effort attribute reset
        _LOG.debug("suppressed non-fatal error at L788: %s", _exc)


def _replace_file_with_backup(
    tmp: Path,
    target: Path,
    *,
    retries: int = 3,
    retry_delay_s: float = 0.05,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Windows-safe replace: retry os.replace, then backup/swap/restore."""
    last_exc: OSError | None = None
    attempts = max(1, int(retries))
    _clear_readonly_best_effort(target)
    for attempt in range(attempts):
        try:
            os.replace(tmp, target)
            return
        except OSError as exc:
            last_exc = exc
            _clear_readonly_best_effort(target)
            if attempt + 1 < attempts:
                sleep_fn(retry_delay_s)
    backup = target.with_name(target.name + ".bak")
    moved_old = False
    if target.exists():
        try:
            if backup.exists():
                _clear_readonly_best_effort(backup)
                backup.unlink()
            os.replace(target, backup)
            moved_old = True
        except OSError:
            moved_old = False
    if moved_old:
        try:
            _clear_readonly_best_effort(target)
            os.replace(tmp, target)
            try:
                if backup.exists():
                    _clear_readonly_best_effort(backup)
                    backup.unlink()
            except OSError:
                pass
            return
        except OSError as exc:
            last_exc = exc
            restored = False
            try:
                _clear_readonly_best_effort(target)
                os.replace(backup, target)
                restored = True
            except OSError:
                try:
                    shutil.copy2(backup, target)
                    restored = True
                except OSError:
                    pass
            if restored:
                try:
                    if backup.exists():
                        _clear_readonly_best_effort(backup)
                        backup.unlink()
                except OSError:
                    pass
            raise last_exc from None
    raise last_exc if last_exc is not None else OSError("could not replace file")


def _atomic_install_bytes(
    data: bytes,
    target: Path | str,
    *,
    retries: int = 3,
    retry_delay_s: float = 0.05,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_path.with_name(f"{target_path.name}.tmp.{os.getpid()}")
    try:
        if tmp.exists():
            _clear_readonly_best_effort(tmp)
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        _replace_file_with_backup(
            tmp,
            target_path,
            retries=retries,
            retry_delay_s=retry_delay_s,
            sleep_fn=sleep_fn,
        )
    finally:
        try:
            if tmp.exists():
                _clear_readonly_best_effort(tmp)
                tmp.unlink()
        except OSError:
            pass


def atomic_install_file(
    source: Path | str,
    target: Path | str,
    *,
    retries: int = 3,
    retry_delay_s: float = 0.05,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    data = Path(source).read_bytes()
    _atomic_install_bytes(
        data,
        target,
        retries=retries,
        retry_delay_s=retry_delay_s,
        sleep_fn=sleep_fn,
    )


def _write_json_atomic(
    path: Path | str,
    payload: Mapping[str, Any],
    *,
    retries: int = 3,
    retry_delay_s: float = 0.05,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    target = Path(path)
    tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        data = (
            json.dumps(dict(payload), sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        tmp.write_bytes(data)
        attempts = max(1, int(retries))
        for attempt in range(attempts):
            try:
                os.replace(tmp, target)
                return True
            except OSError:
                if attempt + 1 < attempts:
                    sleep_fn(retry_delay_s)
        return False
    except OSError:
        return False
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def read_status(status_path: Path | str) -> dict[str, Any] | None:
    path = Path(status_path)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def write_status(
    status_path: Path | str | None,
    *,
    phase: str,
    message: str,
    outcome: str = "",
    source: str = "",
    native_ready: bool = False,
    native_updated: bool = False,
    native_sha256: str = "",
    release_tag: str = "",
    mods_changed_count: int = 0,
    mods_changed_files: Sequence[str] | None = None,
    lua_changed: bool = False,
    restart_required: bool = False,
    balatro_restarted: bool = False,
    balatro_restart_action: str = "",
    notice: str = "",
    now_fn: Callable[[], float] = time.time,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    if phase not in PHASES:
        phase = "error"
    previous = read_status(status_path) if status_path else None
    prev_seq = 0
    if isinstance(previous, dict):
        try:
            prev_seq = max(0, int(previous.get("seq") or 0))
        except (TypeError, ValueError):
            prev_seq = 0
    payload: dict[str, Any] = {
        "schema": STATUS_SCHEMA,
        "seq": prev_seq + 1,
        "updated_at": int(now_fn()),
        "phase": phase,
        "message": _concise(message),
        "outcome": _concise(outcome, 48),
        "source": _concise(source, 32),
        "native_ready": bool(native_ready),
        "native_updated": bool(native_updated),
        "native_sha256": str(native_sha256 or ""),
        "release_tag": _concise(release_tag, 64),
        "mods_changed_count": max(0, int(mods_changed_count)),
        "mods_changed_files": [
            str(item) for item in (mods_changed_files or []) if str(item)
        ],
        "lua_changed": bool(lua_changed),
        "restart_required": bool(restart_required),
        "balatro_restarted": bool(balatro_restarted),
        "balatro_restart_action": _concise(balatro_restart_action, 48),
        "notice": _concise(notice),
    }
    if status_path:
        _write_json_atomic(status_path, payload, sleep_fn=sleep_fn)
    return payload


def resolve_mods_root(
    *,
    mods_root: Path | str | None = None,
    appdata: Path | str | None = None,
) -> Path | None:
    if mods_root is not None:
        return Path(mods_root)
    if appdata is not None:
        return Path(appdata) / "Balatro" / "Mods"
    env_appdata = os.environ.get("APPDATA")
    if env_appdata:
        return Path(env_appdata) / "Balatro" / "Mods"
    return None


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    return True


def _is_protected_runtime_file(rel: Path) -> bool:
    """True for HUD/agent/launcher runtime state that must never be overwritten."""
    lowered = [part.lower() for part in rel.parts]
    if not lowered:
        return False
    name = lowered[-1]
    if name in PROTECTED_RUNTIME_FILES:
        return True
    if name.startswith("fsd_") and name.endswith((".json", ".lock", ".log")):
        return True
    if name.endswith((".tmp", ".bak")) or ".tmp." in name or ".bak." in name:
        return True
    return any(part in PROTECTED_RUNTIME_FILES for part in lowered)


def _is_syncable_mod_payload(rel: Path) -> bool:
    if _is_protected_runtime_file(rel):
        return False
    return rel.suffix.lower() in MOD_PAYLOAD_SUFFIXES


def sync_mods(
    repo_dir: Path | str,
    *,
    mods_root: Path | str | None = None,
    appdata: Path | str | None = None,
    mod_dirs: Sequence[str] = MOD_DIRS,
    retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] | None = None,
    apply: bool = True,
) -> dict[str, Any]:
    """Copy changed source mod files from repo ``mods/`` into the target Mods root.

    Hash comparison is unconditional: it never depends on the GitHub Release tag
    or manifest ``version`` fields. Runtime files are never overwritten/deleted.
    """
    repo = Path(repo_dir)
    source_root = repo / "mods"
    target_root = resolve_mods_root(mods_root=mods_root, appdata=appdata)
    result: dict[str, Any] = {
        "ok": False,
        "applied": bool(apply),
        "mods_root": str(target_root) if target_root is not None else "",
        "changed_files": [],
        "skipped_files": [],
        "protected_files": [],
        "changed_count": 0,
        "skipped_count": 0,
        "lua_changed": False,
        "errors": [],
    }
    if target_root is None:
        result["errors"].append("mods root unavailable (APPDATA not set)")
        return result
    if not source_root.is_dir():
        result["errors"].append("mods source directory missing")
        return result

    changed: list[str] = result["changed_files"]
    skipped: list[str] = result["skipped_files"]
    protected: list[str] = result["protected_files"]
    errors: list[str] = result["errors"]
    for mod_name in mod_dirs:
        src_mod = source_root / mod_name
        if not src_mod.is_dir():
            errors.append(f"mod source missing: {mod_name}")
            continue
        files = sorted(p for p in src_mod.rglob("*") if p.is_file())
        for src in files:
            rel = src.relative_to(src_mod)
            if any(part == ".." for part in rel.parts):
                errors.append(f"unsafe mod path: {mod_name}/{rel.as_posix()}")
                continue
            key = f"{mod_name}/{rel.as_posix()}"
            if _is_protected_runtime_file(rel):
                protected.append(key)
                if log is not None:
                    log(f"[mods] preserved runtime file (not synced): {key}")
                continue
            if not _is_syncable_mod_payload(rel):
                skipped.append(key)
                if log is not None:
                    log(f"[mods] skipped non-payload file: {key}")
                continue
            target = target_root / mod_name / rel
            if not _is_within_root(target, target_root):
                errors.append(f"mod target escapes root: {mod_name}/{rel.as_posix()}")
                continue
            try:
                data = src.read_bytes()
                src_sha = sha256_bytes(data)
            except OSError as exc:
                errors.append(f"mod read failed {key}: {type(exc).__name__}")
                continue
            if target.is_file():
                try:
                    if sha256_file(target) == src_sha:
                        skipped.append(key)
                        continue
                except OSError as exc:
                    errors.append(f"mod hash failed {key}: {type(exc).__name__}")
                    continue
            if not apply:
                changed.append(key)
                if rel.suffix.lower() == ".lua":
                    result["lua_changed"] = True
                if log is not None:
                    log(f"[mods] DRYRUN would update {key}")
                continue
            try:
                _atomic_install_bytes(
                    data, target, retries=retries, sleep_fn=sleep_fn
                )
            except OSError as exc:
                errors.append(f"mod copy failed {key}: {type(exc).__name__}")
                continue
            changed.append(key)
            if rel.suffix.lower() == ".lua":
                result["lua_changed"] = True
            if log is not None:
                log(f"[mods] updated {key}")
    result["changed_count"] = len(changed)
    result["skipped_count"] = len(skipped)
    if changed and log is not None:
        verb = "synced" if apply else "would sync"
        log(f"[mods] {verb} {len(changed)} file(s): " + ", ".join(changed))
    result["ok"] = not errors
    return result


def _iso_to_epoch(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _run_git(
    repo: Path,
    args: Sequence[str],
    runner: Callable[..., Any],
) -> tuple[int, str]:
    try:
        completed = runner(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 1, ""
    return int(getattr(completed, "returncode", 1)), str(
        getattr(completed, "stdout", "") or ""
    )


def _git_commit_timestamp(
    repo: Path, rev: str, runner: Callable[..., Any]
) -> float | None:
    code, out = _run_git(repo, ["log", "-1", "--format=%ct", rev], runner)
    if code != 0:
        return None
    text = out.strip()
    if not text.isdigit():
        return None
    return float(text)


def _is_safe_git_ref(value: str) -> bool:
    return bool(value) and not value.startswith("-") and not any(
        ch in value for ch in ("\n", "\r", "\x00", " ", "..")
    )


def local_source_newer_than_release(
    repo_dir: Path | str,
    release: Mapping[str, Any] | None = None,
    *,
    release_tag: str | None = None,
    runner: Callable[..., Any] = subprocess.run,
) -> tuple[bool, str]:
    """Return True only when local git source is provably newer than release."""
    repo = Path(repo_dir)
    tag = release_tag or ""
    if not tag and isinstance(release, Mapping):
        tag = str(release.get("tagName") or release.get("tag_name") or "")
    if tag and _is_safe_git_ref(tag):
        code, out = _run_git(repo, ["rev-list", "--count", f"{tag}..HEAD"], runner)
        if code == 0 and out.strip().isdigit():
            if int(out.strip()) > 0:
                return True, f"ahead-of-tag:{tag}"
            return False, f"not-ahead-of-tag:{tag}"

    local_ts = _git_commit_timestamp(repo, "HEAD", runner)
    release_ts: float | None = None
    if isinstance(release, Mapping):
        for key in ("publishedAt", "published_at", "createdAt", "created_at"):
            if key in release:
                release_ts = _iso_to_epoch(release.get(key))
                if release_ts is not None:
                    break
    if release_ts is None and tag and _is_safe_git_ref(tag):
        release_ts = _git_commit_timestamp(repo, tag, runner)
    if local_ts is not None and release_ts is not None:
        return local_ts > release_ts, f"timestamp:{int(local_ts)}>{int(release_ts)}"
    if not release and not tag:
        code, out = _run_git(repo, ["describe", "--tags", "--abbrev=0"], runner)
        local_tag = out.strip() if code == 0 else ""
        if local_tag and _is_safe_git_ref(local_tag):
            tag_ts = _git_commit_timestamp(repo, local_tag, runner)
            if local_ts is not None and tag_ts is not None:
                return local_ts > tag_ts, f"timestamp>localtag:{local_tag}"
    return False, "unknown-release-reference"


def _github_slug_from_remote(
    repo_dir: Path, *, runner: Callable[..., Any] | None = None
) -> str | None:
    git_runner = runner or subprocess.run
    code, out = _run_git(repo_dir, ["remote", "get-url", "origin"], git_runner)
    if code != 0:
        return None
    match = re.search(
        r"github\.com[:/]([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$",
        out.strip(),
    )
    if not match:
        return None
    try:
        return _validate_github_repo_slug(f"{match.group(1)}/{match.group(2)}")
    except UpdateError:
        return None


def fetch_latest_release(
    repo_dir: Path | str,
    tag: str | None = None,
    *,
    runner: Callable[..., Any] | None = None,
    which: Callable[[str], str | None] | None = None,
    urlopen: Callable[..., Any] | None = None,
    fail_on_error: bool = False,
) -> dict[str, Any] | None:
    """Resolve release metadata via GitHub REST API (``gh`` optional fallback)."""
    repo = Path(repo_dir)
    run = runner or subprocess.run
    find_tool = which or shutil.which
    opener = urlopen or urllib.request.urlopen
    if tag is not None:
        tag = _safe_tag(tag)

    api_error: Exception | None = None
    slug = _github_slug_from_remote(repo, runner=run)
    if slug:
        if tag:
            api_url = f"https://api.github.com/repos/{slug}/releases/tags/{tag}"
        else:
            api_url = f"https://api.github.com/repos/{slug}/releases/latest"
        try:
            api_url = _validate_github_url(api_url, kind="api_release")
            headers = _github_request_headers(
                api_url,
                kind="api_release",
                accept="application/vnd.github+json",
                which=which,
            )
            request = urllib.request.Request(api_url, headers=headers)
            with opener(request, timeout=15) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("assets"), list):
                if "tagName" not in payload and isinstance(payload.get("tag_name"), str):
                    payload["tagName"] = payload["tag_name"]
                return payload
            api_error = UpdateError("invalid GitHub release payload")
        except Exception as exc:  # noqa: BLE001 - offline/network errors are safe fallback
            api_error = exc

    # Optional authenticated fallback when REST is unavailable and gh exists.
    gh = find_tool("gh")
    if gh:
        command = [gh, "release", "view", "--json", "tagName,publishedAt,assets"]
        if tag:
            command += ["--", tag]
        try:
            completed = run(
                command, cwd=str(repo), capture_output=True, text=True, check=False
            )
        except (OSError, subprocess.SubprocessError):
            completed = None
        if completed is not None and completed.returncode == 0 and completed.stdout.strip():
            try:
                payload = json.loads(completed.stdout)
            except ValueError:
                payload = None
            if isinstance(payload, dict) and isinstance(payload.get("assets"), list):
                if "tagName" not in payload and isinstance(payload.get("tag_name"), str):
                    payload["tagName"] = payload["tag_name"]
                return payload

    if fail_on_error and api_error is not None:
        raise ReleaseLookupError(
            f"offline or rate limited: {_concise(api_error, 80)}"
        ) from api_error
    return None


def _resolve_release_asset_url(
    repo: Path,
    tag: str,
    asset: Mapping[str, Any],
    name: str,
    *,
    runner: Callable[..., Any],
    prefer_api_asset: bool = False,
) -> tuple[str, str]:
    browser = asset.get("browser_download_url")
    api_asset = asset.get("url")
    if prefer_api_asset and api_asset is not None and api_asset != "":
        if not isinstance(api_asset, str):
            raise UpdateError(f"Invalid API URL for release asset: {name}")
        return _validate_github_url(api_asset, kind="api_asset"), "api_asset"
    if browser is not None and browser != "":
        if not isinstance(browser, str):
            raise UpdateError(f"Invalid download URL for release asset: {name}")
        return (
            _validate_github_url(browser, kind="download", asset_name=name),
            "download",
        )
    if api_asset is not None and api_asset != "":
        if not isinstance(api_asset, str):
            raise UpdateError(f"Invalid API URL for release asset: {name}")
        return _validate_github_url(api_asset, kind="api_asset"), "api_asset"
    slug = _github_slug_from_remote(repo, runner=runner)
    if not slug:
        raise UpdateError(f"Cannot determine download URL for release asset: {name}")
    try:
        slug = _validate_github_repo_slug(slug)
    except UpdateError as exc:
        raise UpdateError(
            f"Cannot determine download URL for release asset: {name}"
        ) from exc
    constructed = f"https://github.com/{slug}/releases/download/{tag}/{name}"
    return (
        _validate_github_url(constructed, kind="download", asset_name=name),
        "download",
    )


def download_release_asset(
    repo_dir: Path | str,
    tag: str,
    asset: Mapping[str, Any],
    destination: Path | str,
    *,
    runner: Callable[..., Any] | None = None,
    which: Callable[[str], str | None] | None = None,
    urlopen: Callable[..., Any] | None = None,
) -> None:
    """Download one release asset via validated HTTPS (``gh`` optional fallback)."""
    repo = Path(repo_dir)
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tag = _safe_tag(tag)
    if not isinstance(asset, Mapping):
        raise UpdateError("Release asset must be an object")
    name = _safe_filename(asset.get("name"))
    run = runner or subprocess.run
    find_tool = which or shutil.which
    opener = urlopen or urllib.request.urlopen

    token = _get_github_auth_token(which=which)
    url, kind = _resolve_release_asset_url(
        repo,
        tag,
        asset,
        name,
        runner=run,
        prefer_api_asset=bool(token),
    )
    accept = "application/octet-stream" if kind == "api_asset" else ""
    headers = _github_request_headers(
        url,
        kind=kind,
        accept=accept,
        asset_name=name if kind == "download" else None,
        token=token or "",
    )
    request = urllib.request.Request(url, headers=headers)
    try:
        with opener(request, timeout=60) as response:
            with dest.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        return
    except Exception as direct_exc:  # noqa: BLE001 - optional gh fallback
        try:
            if dest.exists():
                dest.unlink()
        except OSError:
            pass
        gh = find_tool("gh")
        if gh:
            with tempfile.TemporaryDirectory(prefix="balatro-fsd-gh-") as tmp_dir:
                command = [
                    gh,
                    "release",
                    "download",
                    "--pattern",
                    name,
                    "--dir",
                    tmp_dir,
                    "--clobber",
                    "--",
                    tag,
                ]
                try:
                    completed = run(
                        command, cwd=str(repo), capture_output=True, text=True, check=False
                    )
                except (OSError, subprocess.SubprocessError):
                    completed = None
                if completed is not None and completed.returncode == 0:
                    downloaded = Path(tmp_dir) / name
                    if downloaded.is_file():
                        shutil.copyfile(downloaded, dest)
                        return
        raise direct_exc


def fetch_release_asset_text(
    repo_dir: Path | str,
    tag: str,
    asset_name: str,
    *,
    runner: Callable[..., Any] | None = None,
    which: Callable[[str], str | None] | None = None,
    urlopen: Callable[..., Any] | None = None,
) -> str:
    asset_name = _safe_filename(asset_name)
    with tempfile.TemporaryDirectory(prefix="balatro-fsd-sha-") as tmp_dir:
        destination = Path(tmp_dir) / asset_name
        download_release_asset(
            repo_dir,
            tag,
            {"name": asset_name},
            destination,
            runner=runner,
            which=which,
            urlopen=urlopen,
        )
        return destination.read_bytes().decode("utf-8")


def _release_assets(release: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(release, Mapping):
        return []
    assets = release.get("assets")
    if not isinstance(assets, list):
        return []
    return [dict(asset) for asset in assets if isinstance(asset, Mapping)]


def _find_release_asset(
    assets: Sequence[Mapping[str, Any]], name: str
) -> dict[str, Any] | None:
    for asset in assets:
        if str(asset.get("name") or "") == name:
            return dict(asset)
    return None


def sync_release_native(
    repo_dir: Path | str,
    release: Mapping[str, Any] | None,
    *,
    fetch_asset_text: Callable[[str], str],
    download_asset: Callable[[Mapping[str, Any], Path], None],
    on_phase: Callable[[str, str], Any] | None = None,
    now_fn: Callable[[], float] = time.time,
    sleep_fn: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Download/verify/atomically install release prebuilt ``_native.pyd``."""
    repo = Path(repo_dir)
    native_path = repo / "src" / "balatro_fsd" / NATIVE_FILENAME
    result: dict[str, Any] = {
        "ok": False,
        "updated": False,
        "up_to_date": False,
        "reason": "",
        "sha256": "",
        "tag": "",
        "error": "",
    }
    if not isinstance(release, Mapping):
        result["reason"] = "no-release"
        result["error"] = "release unavailable"
        return result
    tag = ""
    try:
        tag = _safe_tag(str(release.get("tagName") or release.get("tag_name") or ""))
    except ValueError:
        result["reason"] = "unsafe-tag"
        result["error"] = "unsafe release tag"
        return result
    result["tag"] = tag
    assets = _release_assets(release)
    native_asset = _find_release_asset(assets, NATIVE_ASSET_NAME)
    sums_asset = _find_release_asset(assets, NATIVE_SUMS_ASSET_NAME)
    asset_digest = extract_asset_digest(native_asset) if native_asset else None
    if native_asset is None or (sums_asset is None and not asset_digest):
        result["reason"] = "missing-release-native"
        result["error"] = "release has no _native.pyd + SHA256SUMS.txt/digest"
        return result
    expected = ""
    if sums_asset is not None:
        try:
            sums_text = fetch_asset_text(NATIVE_SUMS_ASSET_NAME)
            expected = parse_sha256sums_text(sums_text, NATIVE_ASSET_NAME)
        except Exception as exc:  # noqa: BLE001 - logged/safe fallback
            result["reason"] = "bad-sums"
            result["error"] = _concise(f"invalid SHA256SUMS.txt: {exc}", 80)
            return result
        if asset_digest and asset_digest != expected:
            result["reason"] = "bad-sums"
            result["error"] = "release asset digest does not match SHA256SUMS.txt"
            return result
    else:
        expected = asset_digest or ""
        if log is not None:
            log("[native] using verified release asset digest metadata")

    local = check_local_native(repo, binary_path=native_path, expected_sha256=expected)
    local_sha = local.get("sha256")
    if (
        local.get("exists")
        and isinstance(local_sha, str)
        and local_sha == expected
        and local.get("required_symbols_ok")
    ):
        state_ok = persist_native_state(
            repo,
            sha256=expected,
            source="release",
            tag=tag,
            now_fn=now_fn,
            sleep_fn=sleep_fn,
        )
        sums_ok = persist_native_sums(repo, expected, sleep_fn=sleep_fn)
        rechecked = (
            local
            if local.get("valid")
            else check_local_native(
                repo, binary_path=native_path, expected_sha256=expected
            )
        )
        if state_ok and sums_ok and rechecked.get("valid"):
            result.update(
                ok=True,
                up_to_date=True,
                reason="up-to-date",
                sha256=expected,
            )
            if log is not None:
                log(
                    f"[native] verified local release binary up to date "
                    f"({expected[:12]}...)"
                )
            return result

    native_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = native_path.with_name(f"{native_path.name}.download.{os.getpid()}.tmp")
    try:
        if temp_path.exists():
            temp_path.unlink()
        if on_phase is not None:
            on_phase("downloading", "Downloading native binary")
        download_asset(native_asset, temp_path)
        if not temp_path.is_file():
            raise UpdateError("download did not create native temp file")
        data = temp_path.read_bytes()
        if len(data) <= 0:
            raise UpdateError("downloaded native binary is empty")
        if on_phase is not None:
            on_phase("verifying", "Verifying native binary")
        actual = sha256_bytes(data)
        if actual != expected:
            raise ChecksumMismatchError(
                f"SHA-256 mismatch: expected {expected}, got {actual}"
            )
        validate_native_binary(
            data,
            required_symbols=REQUIRED_NATIVE_SYMBOLS,
            forbid_markers=FORBIDDEN_NATIVE_MARKERS,
        )
        if on_phase is not None:
            on_phase("copying", "Installing native binary")
        snapshot = _snapshot_native_outputs(repo, native_path)
        _replace_file_with_backup(temp_path, native_path, sleep_fn=sleep_fn)
        state_ok = persist_native_state(
            repo,
            sha256=actual,
            source="release",
            tag=tag,
            now_fn=now_fn,
            sleep_fn=sleep_fn,
        )
        sums_ok = persist_native_sums(repo, actual, sleep_fn=sleep_fn)
        post = check_local_native(repo, binary_path=native_path)
        if not (
            state_ok
            and sums_ok
            and post.get("valid")
            and post.get("sha256") == actual
            and post.get("required_symbols_ok")
        ):
            restored = _restore_native_outputs(
                repo, native_path, snapshot, sleep_fn=sleep_fn
            )
            result.update(
                reason="post-check-failed",
                error=(
                    "installed release binary failed local validation"
                    if restored
                    else "installed release binary failed local validation; rollback incomplete"
                ),
            )
            if log is not None:
                log(f"[native] WARN {result['error']}")
            return result
        result.update(ok=True, updated=True, reason="installed", sha256=actual)
        if log is not None:
            log(f"[native] installed verified release binary ({actual[:12]}...)")
        return result
    except Exception as exc:  # noqa: BLE001 - keep old binary and report safely
        reason = "download-failed"
        if isinstance(exc, ChecksumMismatchError):
            reason = "checksum-mismatch"
        elif isinstance(exc, UpdateError):
            reason = "validation-failed"
        elif isinstance(exc, OSError):
            reason = "replace-failed"
        result.update(
            reason=reason,
            error=_concise(f"{type(exc).__name__}: {exc}", 80),
        )
        if log is not None:
            log(f"[native] WARN release prebuilt skipped ({reason}): {result['error']}")
        return result
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass


def sync_dev_cargo_native(
    repo_dir: Path | str,
    *,
    cargo_runner: Callable[..., Any] | None = None,
    python_exe: Path | str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_phase: Callable[[str, str], Any] | None = None,
    now_fn: Callable[[], float] = time.time,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the locked cargo build and atomically install the built DLL."""
    repo = Path(repo_dir)
    runner = cargo_runner or subprocess.run
    result: dict[str, Any] = {
        "ok": False,
        "updated": False,
        "up_to_date": False,
        "reason": "",
        "sha256": "",
        "error": "",
    }
    native_path = repo / "src" / "balatro_fsd" / NATIVE_FILENAME
    previous_sha = ""
    if native_path.is_file():
        try:
            previous_local = check_local_native(repo, binary_path=native_path)
            if previous_local.get("required_symbols_ok"):
                previous_sha = str(previous_local.get("sha256") or "")
        except Exception:  # noqa: BLE001 - best-effort change detection
            previous_sha = ""
    if on_phase is not None:
        on_phase("building", "Building native from source")
    build_env = _cargo_build_env(repo, python_exe)
    try:
        completed = runner(
            list(DEV_CARGO_BUILD_COMMAND),
            cwd=str(repo),
            env=build_env,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - build failures keep old binary
        result.update(
            reason="build-failed",
            error=_concise(f"{type(exc).__name__}: {exc}", 80),
        )
        if log is not None:
            log(f"[native] WARN cargo build failed: {result['error']}")
        return result
    returncode = int(getattr(completed, "returncode", 1))
    if returncode != 0:
        result.update(reason="build-failed", error=f"cargo build exited {returncode}")
        if log is not None:
            log(f"[native] WARN {result['error']}; keeping existing binary")
        return result
    built_dll = repo / NATIVE_DLL_REL
    if not built_dll.is_file():
        result.update(reason="missing-artifact", error="target/release/_native.dll missing")
        if log is not None:
            log(f"[native] WARN {result['error']}; keeping existing binary")
        return result
    snapshot = _snapshot_native_outputs(repo, native_path)
    try:
        data = built_dll.read_bytes()
        validate_native_binary(
            data,
            asset_name="_native.dll",
            required_symbols=REQUIRED_NATIVE_SYMBOLS,
            forbid_markers=FORBIDDEN_NATIVE_MARKERS,
        )
        actual = sha256_bytes(data)
        if previous_sha and actual == previous_sha:
            state_ok = persist_native_state(
                repo,
                sha256=actual,
                source="local-cargo",
                tag="",
                now_fn=now_fn,
                sleep_fn=sleep_fn,
            )
            sums_ok = persist_native_sums(repo, actual, sleep_fn=sleep_fn)
            post = check_local_native(repo, binary_path=native_path)
            if (
                state_ok
                and sums_ok
                and post.get("valid")
                and post.get("sha256") == actual
                and post.get("required_symbols_ok")
            ):
                result.update(
                    ok=True,
                    updated=False,
                    up_to_date=True,
                    reason="up-to-date",
                    sha256=actual,
                )
                if log is not None:
                    log(
                        f"[native] local cargo build matches installed binary "
                        f"({actual[:12]}...); no restart required"
                    )
                return result
        if on_phase is not None:
            on_phase("copying", "Installing built native binary")
        _atomic_install_bytes(data, native_path, sleep_fn=sleep_fn)
        state_ok = persist_native_state(
            repo,
            sha256=actual,
            source="local-cargo",
            tag="",
            now_fn=now_fn,
            sleep_fn=sleep_fn,
        )
        sums_ok = persist_native_sums(repo, actual, sleep_fn=sleep_fn)
        post = check_local_native(repo, binary_path=native_path)
        if not (
            state_ok
            and sums_ok
            and post.get("valid")
            and post.get("sha256") == actual
            and post.get("required_symbols_ok")
        ):
            restored = _restore_native_outputs(
                repo, native_path, snapshot, sleep_fn=sleep_fn
            )
            result.update(
                reason="build-post-check-failed",
                error=(
                    "installed local build failed local validation"
                    if restored
                    else "installed local build failed local validation; rollback incomplete"
                ),
            )
            if log is not None:
                log(f"[native] WARN {result['error']}")
            return result
        result.update(ok=True, updated=True, reason="installed", sha256=actual)
        if log is not None:
            log(f"[native] installed locally built binary ({actual[:12]}...)")
        return result
    except Exception as exc:  # noqa: BLE001 - keep old binary on failure
        reason = (
            "build-validation-failed" if isinstance(exc, UpdateError) else "copy-failed"
        )
        if isinstance(exc, OSError) and not isinstance(exc, UpdateError):
            restored = _restore_native_outputs(
                repo, native_path, snapshot, sleep_fn=sleep_fn
            )
            if not restored:
                reason = "rollback-incomplete"
        result.update(
            reason=reason,
            error=_concise(f"{type(exc).__name__}: {exc}", 80),
        )
        if log is not None:
            log(f"[native] WARN local build install failed ({reason}): {result['error']}")
        return result


def is_balatro_running(
    *,
    runner: Callable[..., Any] = subprocess.run,
    timeout_s: float = 10.0,
) -> bool:
    """Return True when a Balatro.exe process is currently running (Windows)."""
    if os.name != "nt":
        return False
    try:
        completed = runner(
            [
                "tasklist",
                "/FI",
                f"IMAGENAME eq {BALATRO_PROCESS_IMAGE}",
                "/FO",
                "CSV",
                "/NH",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception:  # noqa: BLE001 - process probe must never break update
        return False
    stdout = str(getattr(completed, "stdout", "") or "")
    return BALATRO_PROCESS_IMAGE.lower() in stdout.lower()


def stop_balatro_process(
    *,
    timeout_s: float = 5.0,
    running_fn: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    runner: Callable[..., Any] = subprocess.run,
) -> bool:
    """Force-stop Balatro.exe and wait up to ``timeout_s`` for exit (Windows)."""
    if os.name != "nt":
        return False
    check_running = running_fn or is_balatro_running
    try:
        runner(
            ["taskkill", "/IM", BALATRO_PROCESS_IMAGE, "/F"],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
    except Exception as _exc:  # noqa: BLE001 - fall through to bounded wait check
        _LOG.debug("suppressed non-fatal error at L1912: %s", _exc)
    steps = max(1, int(round(max(0.0, timeout_s) / 0.25)))
    for _ in range(steps):
        try:
            if not check_running():
                return True
        except Exception:  # noqa: BLE001
            return False
        sleep_fn(0.25)
    try:
        return not check_running()
    except Exception:  # noqa: BLE001
        return False


def launch_balatro_steam(*, runner: Callable[..., Any] = subprocess.run) -> bool:
    """Relaunch Balatro through the Steam protocol URL (Windows)."""
    if os.name != "nt":
        return False
    try:
        startfile = getattr(os, "startfile", None)
        if callable(startfile):
            startfile(BALATRO_STEAM_URL)
            return True
    except Exception as _exc:  # noqa: BLE001 - fallback to cmd start below
        _LOG.debug("suppressed non-fatal error at L1937: %s", _exc)
    try:
        completed = runner(
            ["cmd", "/c", "start", "", BALATRO_STEAM_URL],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        return int(getattr(completed, "returncode", 1)) == 0
    except Exception:  # noqa: BLE001
        return False


def read_mod_restart_marker(marker_path: Path | str) -> float | None:
    """Read the last automatic Balatro relaunch timestamp (unix seconds)."""
    path = Path(marker_path)
    if not path.is_file():
        return None
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        for key in ("last_restart_unix", "restarted_at", "timestamp"):
            value = payload.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def write_mod_restart_marker(
    marker_path: Path | str,
    *,
    now_unix: float,
    updated_files: Sequence[str] = (),
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    payload = {
        "schema": MOD_AUTO_RESTART_MARKER_SCHEMA,
        "last_restart_unix": float(now_unix),
        "updated_files": [str(item) for item in updated_files],
    }
    return _write_json_atomic(Path(marker_path), payload, sleep_fn=sleep_fn)


def maybe_restart_balatro_for_mod_updates(
    updated_files: Sequence[str],
    *,
    marker_path: Path | str,
    auto_restart_enabled: bool = True,
    dry_run: bool = False,
    cooldown_s: float = MOD_AUTO_RESTART_COOLDOWN_S,
    now_fn: Callable[[], float] = time.time,
    running_fn: Callable[[], bool] | None = None,
    stop_fn: Callable[[], bool] | None = None,
    launch_fn: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Terminate and Steam-relaunch Balatro once after mod payload updates.

    Guarded by: updated file count > 0, DryRun off, auto-restart enabled, a
    running Balatro process, and a timestamped cooldown marker (at most one
    automatic relaunch per ``cooldown_s`` window).
    """
    files = [str(item) for item in updated_files if str(item)]
    result: dict[str, Any] = {
        "attempted": False,
        "restarted": False,
        "stopped": False,
        "launched": False,
        "action": "no_mod_update",
        "reason": "",
        "cooldown_remaining_s": 0.0,
        "updated_files": files,
        "marker_path": str(marker_path),
    }
    if not files:
        return result
    if dry_run:
        result["action"] = "dry_run"
        if log is not None:
            log(
                "[mods] DRYRUN would terminate/relaunch running Balatro via "
                + BALATRO_STEAM_URL
                + " if cooldown allows after updating "
                + str(len(files))
                + " mod file(s)"
            )
        return result
    if not auto_restart_enabled:
        result["action"] = "disabled"
        result["reason"] = "auto-restart disabled"
        if log is not None:
            log("[mods] automatic Balatro relaunch disabled; updated mods apply on next restart")
        return result
    now_value = float(now_fn())
    last_restart = read_mod_restart_marker(marker_path)
    if last_restart is not None:
        elapsed = now_value - last_restart
        if elapsed < float(cooldown_s):
            remaining = max(0.0, float(cooldown_s) - elapsed)
            result["action"] = "cooldown_blocked"
            result["reason"] = f"cooldown active ({remaining:.1f}s remaining)"
            result["cooldown_remaining_s"] = remaining
            if log is not None:
                log(
                    "[mods] WARN skipping automatic Balatro restart: cooldown active "
                    f"({remaining:.1f}s remaining, cooldown={float(cooldown_s):.0f}s); "
                    "continuing without terminate/relaunch"
                )
            return result
    check_running = running_fn or is_balatro_running
    try:
        running = bool(check_running())
    except Exception:  # noqa: BLE001
        running = False
    if not running:
        result["action"] = "not_running"
        result["reason"] = "Balatro process not running"
        if log is not None:
            log("[mods] Balatro is not running; synced mods will load on next launch")
        return result
    result["attempted"] = True
    marker_ok = write_mod_restart_marker(
        marker_path,
        now_unix=now_value,
        updated_files=files,
        sleep_fn=sleep_fn,
    )
    if not marker_ok and log is not None:
        log("[mods] WARN could not write auto-restart cooldown marker; continuing once")
    if log is not None:
        log(
            "[mods] detected running Balatro with "
            + str(len(files))
            + " updated mod file(s): "
            + ", ".join(files)
            + "; terminating to reload Lovely Lua mods"
        )
    resolver = stop_fn
    if resolver is None:
        resolver = lambda: stop_balatro_process(  # noqa: E731
            timeout_s=5.0,
            running_fn=check_running,
            sleep_fn=sleep_fn,
        )
    try:
        stopped = bool(resolver())
    except Exception:  # noqa: BLE001
        stopped = False
    result["stopped"] = stopped
    if not stopped:
        result["action"] = "stop_failed"
        result["reason"] = "Balatro did not exit within bounded wait"
        if log is not None:
            log(
                "[mods] WARN failed to stop Balatro within 5s bounded wait; "
                "skipping Steam relaunch to avoid duplicate instances"
            )
        return result
    launcher = launch_fn or launch_balatro_steam
    if log is not None:
        log("[mods] Balatro stopped; relaunching via " + BALATRO_STEAM_URL)
    try:
        launched = bool(launcher())
    except Exception:  # noqa: BLE001
        launched = False
    result["launched"] = launched
    if not launched:
        result["action"] = "relaunch_failed"
        result["reason"] = "Steam relaunch failed"
        if log is not None:
            log("[mods] WARN Steam relaunch failed for " + BALATRO_STEAM_URL)
        return result
    result["restarted"] = True
    result["action"] = "restarted"
    if log is not None:
        log(
            "[mods] Balatro terminated and relaunched via Steam ("
            + BALATRO_STEAM_URL
            + "); updated mods load in the new session"
        )
    return result


def run_update(
    repo_dir: Path | str,
    *,
    hud_dir: Path | str | None = None,
    mods_root: Path | str | None = None,
    appdata: Path | str | None = None,
    status_path: Path | str | None = None,
    release: Mapping[str, Any] | None = None,
    release_tag: str | None = None,
    release_lookup: Callable[[Path, str | None], Mapping[str, Any] | None] | None = None,
    fetch_asset_text: Callable[[str], str] | None = None,
    download_asset: Callable[[Mapping[str, Any], Path], None] | None = None,
    cargo_runner: Callable[..., Any] | None = None,
    python_exe: Path | str | None = None,
    git_runner: Callable[..., Any] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    now_fn: Callable[[], float] = time.time,
    sleep_fn: Callable[[float], None] = time.sleep,
    sync_native: bool = True,
    sync_mods_enabled: bool = True,
    allow_release: bool = True,
    allow_dev_build: bool = True,
    dry_run: bool = False,
    auto_restart_balatro: bool = True,
    restart_cooldown_s: float = MOD_AUTO_RESTART_COOLDOWN_S,
    restart_marker_path: Path | str | None = None,
    balatro_running_fn: Callable[[], bool] | None = None,
    stop_balatro_fn: Callable[[], bool] | None = None,
    launch_balatro_fn: Callable[[], bool] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run mod sync + native sync and write concise structured status JSON."""
    repo = Path(repo_dir).resolve()
    if status_path is None:
        if hud_dir is not None:
            status_path = Path(hud_dir) / DEFAULT_STATUS_FILENAME
        else:
            status_path = repo / "artifacts" / DEFAULT_STATUS_FILENAME
    status_file = Path(status_path)

    def emit(phase: str, message: str, **updates: Any) -> dict[str, Any]:
        state.update(updates)
        payload = write_status(
            status_file,
            phase=phase,
            message=message,
            outcome=str(state.get("outcome") or ""),
            source=str(state.get("source") or ""),
            native_ready=bool(state.get("native_ready")),
            native_updated=bool(state.get("native_updated")),
            native_sha256=str(state.get("native_sha256") or ""),
            release_tag=str(state.get("release_tag") or ""),
            mods_changed_count=int(state.get("mods_changed_count") or 0),
            mods_changed_files=list(state.get("mods_changed_files") or []),
            lua_changed=bool(state.get("lua_changed")),
            restart_required=bool(state.get("restart_required")),
            balatro_restarted=bool(state.get("balatro_restarted")),
            balatro_restart_action=str(state.get("balatro_restart_action") or ""),
            notice=str(state.get("notice") or ""),
            now_fn=now_fn,
            sleep_fn=sleep_fn,
        )
        if state.get("mod_restart_result") is not None:
            payload = dict(payload)
            payload["mod_restart_result"] = state["mod_restart_result"]
        if log is not None:
            log(f"[native-updater] [{phase}] {payload['message']}")
        return payload

    state: dict[str, Any] = {
        "outcome": "",
        "source": "",
        "native_ready": False,
        "native_updated": False,
        "native_sha256": "",
        "release_tag": "",
        "mods_changed_count": 0,
        "mods_changed_files": [],
        "lua_changed": False,
        "restart_required": False,
        "balatro_restarted": False,
        "balatro_restart_action": "",
        "notice": "",
    }
    local_initial = check_local_native(repo)
    state["native_ready"] = bool(local_initial.get("valid"))
    state["native_sha256"] = str(local_initial.get("sha256") or "")

    if dry_run:
        planned_mods: dict[str, Any] = {"changed_files": [], "errors": []}
        resolved_plan_root = resolve_mods_root(mods_root=mods_root, appdata=appdata)
        if sync_mods_enabled and resolved_plan_root is not None:
            try:
                planned_mods = sync_mods(
                    repo,
                    mods_root=resolved_plan_root,
                    mod_dirs=MOD_DIRS,
                    sleep_fn=sleep_fn,
                    log=log,
                    apply=False,
                )
            except Exception:  # noqa: BLE001 - dry run must never fail
                planned_mods = {"changed_files": [], "errors": ["dry-run plan error"]}
        planned_files = list(planned_mods.get("changed_files") or [])
        plan = {
            "phase": "idle",
            "message": "Dry run: no changes",
            "outcome": "dry_run",
            "native_ready": state["native_ready"],
            "native_local_valid": bool(local_initial.get("valid")),
            "mods_root": str(resolved_plan_root or ""),
            "mods_planned_changes": planned_files,
            "mods_planned_count": len(planned_files),
            "would_restart_balatro": bool(planned_files and auto_restart_balatro),
            "auto_restart_balatro": bool(auto_restart_balatro),
            "status_path": str(status_file),
        }
        if log is not None:
            if planned_files:
                log(
                    "[native-updater] DRYRUN would sync "
                    + str(len(planned_files))
                    + " mod file(s): "
                    + ", ".join(planned_files)
                )
            else:
                log("[native-updater] DRYRUN mod files already up to date (no copy)")
            log(
                "[native-updater] DRYRUN would terminate/relaunch Balatro via "
                + BALATRO_STEAM_URL
                + " only if running and cooldown allows (auto_restart_balatro="
                + str(bool(auto_restart_balatro))
                + ")"
            )
            log(
                "[native-updater] dry-run plan: check local native, prefer release "
                + NATIVE_ASSET_NAME
                + " + "
                + NATIVE_SUMS_ASSET_NAME
                + ", dev cargo fallback only if source newer, sync mods atomically"
            )
        return plan

    try:
        cleanup_stale_native_temp_files(repo, log=log)
    except Exception as _exc:  # noqa: BLE001 - cleanup must never block update
        _LOG.debug("suppressed non-fatal error at L2280: %s", _exc)

    try:
        emit("checking", "Checking updates")

        mods_result: dict[str, Any] | None = None
        mods_error = ""
        if sync_mods_enabled:
            resolved_root = resolve_mods_root(mods_root=mods_root, appdata=appdata)
            if resolved_root is None:
                # Still emit one phase to keep HUD informed of sync attempt.
                mods_result = {
                    "ok": False,
                    "changed_files": [],
                    "changed_count": 0,
                    "lua_changed": False,
                    "errors": ["mods root unavailable (APPDATA not set)"],
                }
            else:
                if resolved_root.parent.exists() or resolved_root.exists():
                    emit("copying", "Syncing mod files")
                mods_result = sync_mods(
                    repo,
                    mods_root=resolved_root,
                    sleep_fn=sleep_fn,
                    log=log,
                )
            state["mods_changed_count"] = int(mods_result.get("changed_count") or 0)
            state["mods_changed_files"] = list(mods_result.get("changed_files") or [])
            state["lua_changed"] = bool(mods_result.get("lua_changed"))
            if mods_result.get("errors"):
                mods_error = str(mods_result["errors"][0])
                if log is not None:
                    log(f"[mods] WARN {mods_error}")
            if state["mods_changed_count"] > 0:
                marker = (
                    Path(restart_marker_path)
                    if restart_marker_path is not None
                    else repo / MOD_AUTO_RESTART_MARKER_REL
                )
                try:
                    restart_result = maybe_restart_balatro_for_mod_updates(
                        state["mods_changed_files"],
                        marker_path=marker,
                        auto_restart_enabled=bool(auto_restart_balatro),
                        dry_run=False,
                        cooldown_s=float(restart_cooldown_s),
                        now_fn=now_fn,
                        running_fn=balatro_running_fn,
                        stop_fn=stop_balatro_fn,
                        launch_fn=launch_balatro_fn,
                        sleep_fn=sleep_fn,
                        log=log,
                    )
                except Exception as exc:  # noqa: BLE001 - restart never blocks update
                    restart_result = {
                        "attempted": False,
                        "restarted": False,
                        "action": "error",
                        "reason": _concise(f"{type(exc).__name__}: {exc}", 80),
                    }
                    if log is not None:
                        log(f"[mods] WARN auto-restart failed safely: {restart_result['reason']}")
                state["balatro_restarted"] = bool(restart_result.get("restarted"))
                state["balatro_restart_action"] = str(restart_result.get("action") or "")
                state["mod_restart_result"] = restart_result

        native_error = ""
        native_reason = ""
        native_updated = False
        native_up_to_date = False
        source = ""
        release_info: Mapping[str, Any] | None = None
        release_lookup_error = ""
        if sync_native:
            if release is not None:
                release_info = release if isinstance(release, Mapping) else None
            elif allow_release:
                if release_lookup is not None:
                    try:
                        release_info = release_lookup(repo, release_tag)
                    except Exception as exc:  # noqa: BLE001 - offline safe
                        release_lookup_error = _concise(
                            f"{type(exc).__name__}: {exc}", 64
                        )
                else:
                    try:
                        release_info = fetch_latest_release(
                            repo,
                            release_tag,
                            runner=git_runner or subprocess.run,
                            which=which,
                            fail_on_error=True,
                        )
                    except Exception as exc:  # noqa: BLE001 - offline safe
                        release_lookup_error = _concise(
                            f"{type(exc).__name__}: {exc}", 64
                        )
            else:
                release_lookup_error = "release lookup disabled"
            tag = release_tag or ""
            if isinstance(release_info, Mapping):
                tag = str(
                    release_info.get("tagName")
                    or release_info.get("tag_name")
                    or tag
                    or ""
                )
            state["release_tag"] = _concise(tag, 64)

            def _default_fetch(asset_name: str) -> str:
                if fetch_asset_text is not None:
                    return fetch_asset_text(asset_name)
                return fetch_release_asset_text(
                    repo,
                    tag,
                    asset_name,
                    runner=git_runner or subprocess.run,
                    which=which,
                )

            def _default_download(asset: Mapping[str, Any], dest: Path) -> None:
                if download_asset is not None:
                    download_asset(asset, dest)
                    return
                download_release_asset(
                    repo,
                    tag,
                    asset,
                    dest,
                    runner=git_runner or subprocess.run,
                    which=which,
                )

            def _phase(phase_name: str, text: str) -> None:
                emit(phase_name, text)

            release_result: dict[str, Any] = {
                "ok": False,
                "updated": False,
                "up_to_date": False,
                "reason": "no-release",
                "error": release_lookup_error or "release unavailable",
                "sha256": "",
                "tag": tag,
            }
            if release_info is None:
                native_reason = "release-unavailable"
                native_error = release_lookup_error or "release unavailable"
            else:
                release_result = sync_release_native(
                    repo,
                    release_info,
                    fetch_asset_text=_default_fetch,
                    download_asset=_default_download,
                    on_phase=_phase,
                    now_fn=now_fn,
                    sleep_fn=sleep_fn,
                    log=log,
                )
                if release_result.get("ok"):
                    native_up_to_date = bool(release_result.get("up_to_date"))
                    native_updated = bool(release_result.get("updated"))
                    source = "release"
                    sha = str(release_result.get("sha256") or "")
                    if sha:
                        state["native_sha256"] = sha
                else:
                    native_reason = str(release_result.get("reason") or "release-failed")
                    native_error = str(
                        release_result.get("error") or "release native unavailable"
                    )
                    if log is not None:
                        log(
                            f"[native] release prebuilt unavailable ({native_reason}): "
                            f"{native_error}"
                        )

            if not native_updated and not native_up_to_date:
                dev_attempt_reason = ""
                dev_allowed = allow_dev_build
                newer = False
                gate_reason = ""
                if dev_allowed:
                    newer, gate_reason = local_source_newer_than_release(
                        repo,
                        release_info,
                        release_tag=tag or None,
                        runner=git_runner or subprocess.run,
                    )
                    cargo_present = which("cargo") is not None
                    if not newer:
                        dev_attempt_reason = f"source-not-newer:{gate_reason}"
                    elif not cargo_present:
                        dev_attempt_reason = "cargo-missing"
                else:
                    dev_attempt_reason = "dev-build-disabled"
                if dev_allowed and newer and which("cargo") is not None:
                    dev_result = sync_dev_cargo_native(
                        repo,
                        cargo_runner=cargo_runner,
                        python_exe=python_exe,
                        sleep_fn=sleep_fn,
                        on_phase=_phase,
                        now_fn=now_fn,
                        log=log,
                    )
                    if dev_result.get("ok"):
                        native_updated = bool(dev_result.get("updated"))
                        native_up_to_date = bool(dev_result.get("up_to_date")) or not native_updated
                        source = "local-cargo"
                        native_error = ""
                        native_reason = ""
                        sha = str(dev_result.get("sha256") or "")
                        if sha:
                            state["native_sha256"] = sha
                    else:
                        native_reason = str(dev_result.get("reason") or "build-failed")
                        native_error = str(dev_result.get("error") or "cargo build failed")
                        if log is not None:
                            log(
                                f"[native] WARN developer fallback failed "
                                f"({native_reason}): {native_error}"
                            )
                else:
                    if log is not None:
                        log(f"[native] developer build fallback skipped ({dev_attempt_reason})")
                    if not native_error:
                        native_error = (
                            "local source not newer/cargo unavailable "
                            f"({dev_attempt_reason})"
                        )

            state["source"] = source or "existing"
            state["native_updated"] = native_updated

        local_after = check_local_native(repo) if sync_native else local_initial
        if sync_native:
            if local_after.get("sha256"):
                state["native_sha256"] = str(local_after.get("sha256"))
            if native_updated and not local_after.get("valid"):
                native_updated = False
                native_error = native_error or "post-install local native validation failed"
            elif (
                native_updated
                and local_initial.get("required_symbols_ok")
                and local_initial.get("sha256")
                and local_after.get("sha256") == local_initial.get("sha256")
            ):
                # Same symbol-valid binary bytes before and after: no restart needed.
                native_updated = False
                native_up_to_date = True
            elif native_up_to_date and not local_after.get("valid"):
                native_up_to_date = False
                native_error = native_error or "local native validation failed"
            native_ready = bool(local_after.get("valid"))
            state["native_ready"] = native_ready
            state["native_updated"] = native_updated
        else:
            state["native_ready"] = bool(local_initial.get("valid"))

        lua_changed = bool(state.get("lua_changed"))
        balatro_restarted = bool(state.get("balatro_restarted"))
        pending_lua = bool(lua_changed and not balatro_restarted)
        restart_required = bool(pending_lua or native_updated)
        state["restart_required"] = restart_required
        state["notice"] = restart_notice_for(pending_lua, native_updated)

        if sync_native and not native_updated and not native_up_to_date and native_error:
            if mods_error:
                final_message = "Native/mod sync failed; existing files kept"
            elif native_ready:
                if _looks_offline_or_rate_limit(release_lookup_error or native_error):
                    final_message = OFFLINE_FALLBACK_NOTICE
                elif native_reason in (
                    "build-failed",
                    "missing-artifact",
                    "copy-failed",
                    "build-validation-failed",
                    "build-post-check-failed",
                    "rollback-incomplete",
                ):
                    final_message = "Native build failed; existing binary kept"
                else:
                    final_message = "Native update failed; existing binary kept"
            else:
                final_message = "Native update failed; native binary missing"
            final_message = _concise(final_message)
            if lua_changed:
                state["outcome"] = "fallback_with_mod_restart"
            else:
                state["outcome"] = "fallback_existing" if native_ready else "fallback_missing"
            return emit("error", final_message)

        if mods_error:
            state["outcome"] = "mods_failed"
            message = "Mod sync failed"
            if sync_native:
                if state.get("native_ready"):
                    message = "Mod sync failed; native ready"
                else:
                    message = "Mod and native sync failed"
            state["restart_required"] = bool(pending_lua or native_updated)
            state["notice"] = restart_notice_for(pending_lua, native_updated)
            return emit("error", message)

        if native_updated or state["mods_changed_count"]:
            parts: list[str] = []
            if native_updated:
                parts.append("Native binary updated")
            if state["mods_changed_count"]:
                parts.append(
                    "mod updated" if state["mods_changed_count"] == 1 else "mods updated"
                )
            if restart_required:
                message = " + ".join(parts) + " - applies on next restart"
                state["outcome"] = "updated_restart_required"
            else:
                message = " + ".join(parts)
                state["outcome"] = "updated"
            if balatro_restarted:
                message = _concise(" + ".join(parts) + " - Balatro restarted", 96)
            return emit("updated", message)

        state["outcome"] = "up_to_date"
        if sync_native and not state.get("native_ready"):
            state["outcome"] = "missing"
            return emit("error", "Native binary missing")
        return emit("idle", "Up to date")
    except Exception as exc:  # noqa: BLE001 - never block agent launch
        lua_changed = bool(state.get("lua_changed"))
        native_updated = bool(state.get("native_updated"))
        balatro_restarted = bool(state.get("balatro_restarted"))
        pending_lua = bool(lua_changed and not balatro_restarted)
        state["restart_required"] = bool(pending_lua or native_updated)
        state["notice"] = restart_notice_for(pending_lua, native_updated)
        state["outcome"] = "error"
        return emit(
            "error",
            f"Update error: {type(exc).__name__}",
        )
    finally:
        try:
            cleanup_stale_native_temp_files(repo, log=log)
        except Exception as _exc:  # noqa: BLE001 - cleanup must never block update
            _LOG.debug("suppressed non-fatal error at L2625: %s", _exc)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Balatro FSD Windows 11 native binary and mod updater"
    )
    parser.add_argument("--repo-root", default="", help="Repository root directory")
    parser.add_argument("--hud-dir", default="", help="HUD mod directory for status JSON")
    parser.add_argument("--mods-root", default="", help="Target Mods directory (overrides APPDATA)")
    parser.add_argument("--status-file", default="", help="Explicit status JSON path")
    parser.add_argument("--release-tag", default="", help="Pinned release tag to inspect")
    parser.add_argument("--check-only", action="store_true", help="Read-only local native check")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without changes")
    parser.add_argument("--skip-native", action="store_true", help="Sync mods only")
    parser.add_argument("--skip-mods", action="store_true", help="Sync native only")
    parser.add_argument("--no-dev-build", action="store_true", help="Disable cargo fallback")
    parser.add_argument("--python-exe", default="", help="Interpreter for PYO3_PYTHON")
    restart_group = parser.add_mutually_exclusive_group()
    restart_group.add_argument(
        "--auto-restart-balatro",
        dest="auto_restart_balatro",
        action="store_true",
        default=True,
        help="Terminate and Steam-relaunch running Balatro when mod files update (default)",
    )
    restart_group.add_argument(
        "--no-auto-restart-balatro",
        dest="auto_restart_balatro",
        action="store_false",
        help="Do not terminate/relaunch Balatro when mod files update",
    )
    parser.add_argument(
        "--restart-cooldown-seconds",
        type=float,
        default=MOD_AUTO_RESTART_COOLDOWN_S,
        help="Minimum seconds between automatic Balatro relaunches",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON result")
    args = parser.parse_args(argv)

    repo = (
        Path(args.repo_root).resolve()
        if args.repo_root
        else Path(__file__).resolve().parents[3]
    )
    if args.check_only:
        result = check_local_native(repo)
        if args.json:
            print(json.dumps(result, sort_keys=True))
        else:
            state = "valid" if result["valid"] else "invalid"
            print(f"native check: {state} ({result.get('sha256') or 'missing'})")
            for issue in result.get("issues", []):
                print(f"  issue: {issue}")
        return 0 if result["valid"] else 1

    result = run_update(
        repo,
        hud_dir=args.hud_dir or None,
        mods_root=args.mods_root or None,
        status_path=args.status_file or None,
        release_tag=args.release_tag or None,
        python_exe=args.python_exe or None,
        sync_native=not args.skip_native,
        sync_mods_enabled=not args.skip_mods,
        allow_dev_build=not args.no_dev_build,
        dry_run=bool(args.dry_run),
        auto_restart_balatro=bool(args.auto_restart_balatro),
        restart_cooldown_s=float(args.restart_cooldown_seconds),
        log=(lambda line: print(line, flush=True)),
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
