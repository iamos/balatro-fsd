#!/usr/bin/env python3
"""Windows 11 Python/native/Release-SHA/HUD bootstrap for balatro-fsd.

This script intentionally uses only the Python standard library so it can run
before the project virtualenv exists.  The PowerShell installer (``install.ps1``)
delegates the Python, PyTorch, native-extension, signed-checkpoint, and Zero-Shell
HUD setup to this module.

All GitHub repository identities are resolved from the local git remote (or an
explicit ``--release-tag``/asset name); no personal account name is hardcoded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

PYTHON_VERSION = "3.14"
NATIVE_FILENAME = "_native.pyd"
NATIVE_ASSET_NAME = "_native.pyd"
NATIVE_SHA256SUMS_NAME = "SHA256SUMS.txt"
TORCH_VERSION = "2.16.0"
NUMPY_VERSION = "2.5.4"
CUDA_INDEX_URL = "https://download.pytorch.org/whl/cu132"
CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
CORE_TOOLS = ("git", "uv", "cargo", "rustc", "nvidia-smi")
SHA256_HEX_RE = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{64})(?![0-9a-fA-F])")
SHA256SUMS_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")


class ChecksumMismatchError(RuntimeError):
    """Raised when a checkpoint does not match the release SHA-256."""


class MissingToolError(RuntimeError):
    """Raised when a required command-line tool is not installed."""


class ReleaseAssetMissingError(RuntimeError):
    """Raised when a required release asset is absent from release metadata."""


def _require_release_mapping(release: Any) -> dict[str, Any]:
    if not isinstance(release, dict):
        raise ValueError(
            "GitHub release metadata must be a JSON object, "
            f"got {type(release).__name__}"
        )
    return release


def _require_release_assets(release: dict[str, Any]) -> list[dict[str, Any]]:
    assets = release.get("assets")
    if not isinstance(assets, list):
        raise ValueError("GitHub release 'assets' must be a list")
    out: list[dict[str, Any]] = []
    for index, asset in enumerate(assets):
        if not isinstance(asset, dict):
            raise ValueError(
                f"GitHub release asset[{index}] must be an object, "
                f"got {type(asset).__name__}"
            )
        name = asset.get("name")
        if name is not None and not isinstance(name, str):
            raise ValueError(
                f"GitHub release asset[{index}].name must be a string, "
                f"got {type(name).__name__}"
            )
        size = asset.get("size")
        if size is not None and (
            isinstance(size, bool) or not isinstance(size, (int, float))
        ):
            raise ValueError(
                f"GitHub release asset[{index}].size must be numeric, "
                f"got {type(size).__name__}"
            )
        digest = asset.get("digest")
        if digest is not None and not isinstance(digest, str):
            raise ValueError(
                f"GitHub release asset[{index}].digest must be a string, "
                f"got {type(digest).__name__}"
            )
        out.append(asset)
    return out


def _validate_asset_name(asset_name: Any) -> str:
    if not isinstance(asset_name, str) or not asset_name.strip():
        raise ValueError("Release asset name must be a non-empty string")
    if (
        "/" in asset_name
        or "\\" in asset_name
        or ".." in asset_name
        or asset_name.startswith("-")
        or any(ord(ch) < 32 for ch in asset_name)
    ):
        raise ValueError(f"Unsafe release asset name: {asset_name!r}")
    return asset_name


def _validate_release_tag(tag: Any) -> str:
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError("Release tag must be a non-empty string")
    if (
        tag.startswith("-")
        or ".." in tag
        or any(ch in "/\\*?[] \t\r\n" for ch in tag)
        or any(ord(ch) < 32 for ch in tag)
    ):
        raise ValueError(f"Unsafe release tag: {tag!r}")
    return tag


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of *path*."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_sha256_from_text(text: str, asset_name: str | None = None) -> str | None:
    """Extract a single SHA-256 hex digest from release notes or a ``.sha256`` asset."""
    if not text:
        return None
    lines = text.splitlines()

    if asset_name:
        needle = asset_name.lower()
        for index, line in enumerate(lines):
            if needle in line.lower():
                match = SHA256_HEX_RE.search(line)
                if match:
                    return match.group(1).lower()
                for nearby in (index + 1, index - 1):
                    if 0 <= nearby < len(lines):
                        match = SHA256_HEX_RE.search(lines[nearby])
                        if match:
                            return match.group(1).lower()

    for index, line in enumerate(lines):
        lowered = line.lower()
        if "sha256" in lowered or "sha-256" in lowered or "sha 256" in lowered:
            match = SHA256_HEX_RE.search(line)
            if match:
                return match.group(1).lower()
            for nearby in (index + 1, index - 1):
                if 0 <= nearby < len(lines):
                    match = SHA256_HEX_RE.search(lines[nearby])
                    if match:
                        return match.group(1).lower()

    found = {match.group(1).lower() for match in SHA256_HEX_RE.finditer(text)}
    if len(found) == 1:
        return next(iter(found))
    return None


def parse_sha256sums_text(text: str, asset_name: str) -> str:
    """Parse SHA256SUMS.txt: exactly one lowercase ``<sha256>  <asset_name>`` line.

    The contract matches the release workflow and PowerShell launcher: one
    LF-terminated (or final-line) entry, lowercase hex, two spaces, no extra
    blank lines, unknown entries, or ``*`` binary markers.
    """
    asset_name = _validate_asset_name(asset_name)
    if not isinstance(text, str) or not text:
        raise ValueError("SHA256SUMS.txt is empty or unreadable")
    normalized = text.replace("\r\n", "\n")
    if normalized.endswith("\n"):
        normalized = normalized[:-1]
    if not normalized or "\r" in normalized or "\n" in normalized:
        raise ValueError("SHA256SUMS.txt must contain exactly one non-empty line")
    match = SHA256SUMS_LINE_RE.fullmatch(normalized)
    if match is None:
        raise ValueError(f"Malformed SHA256SUMS.txt line: {normalized!r}")
    if match.group(2) != asset_name:
        raise ValueError(
            f"SHA256SUMS.txt entry is for {match.group(2)!r}, expected {asset_name!r}"
        )
    return match.group(1)


def persist_verified_native_sums(repo_dir: Path | str, expected_sha256: str) -> Path | None:
    """Persist a canonical verified SHA256SUMS.txt under ``artifacts/`` for preflight."""
    try:
        repo = Path(repo_dir)
        artifacts = repo / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        target = artifacts / NATIVE_SHA256SUMS_NAME
        payload = f"{expected_sha256}  {NATIVE_ASSET_NAME}\n".encode("ascii")
        if target.is_file() and target.read_bytes() == payload:
            return target
        tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
        try:
            tmp.write_bytes(payload)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink()
        return target
    except OSError:
        return None


def persist_checkpoint_sidecar(
    repo_dir: Path | str, asset_name: str, expected_sha256: str
) -> Path | None:
    """Persist the verified ``<asset>.sha256`` companion next to ``artifacts/<asset>``."""
    try:
        asset = _validate_asset_name(asset_name)
        sha = str(expected_sha256 or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            return None
        repo = Path(repo_dir)
        artifacts = repo / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        target = artifacts / f"{asset}.sha256"
        payload = f"{sha}  {asset}\n".encode("ascii")
        if target.is_file():
            try:
                if target.read_bytes() == payload:
                    return target
            except OSError:
                pass
        tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
        try:
            tmp.write_bytes(payload)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink()
        return target
    except (OSError, ValueError):
        return None


def validate_native_binary_bytes(data: bytes, *, asset_name: str = NATIVE_ASSET_NAME) -> None:
    """Validate the Windows x86_64 PyO3 extension header and policy markers."""
    if len(data) < 64:
        raise ValueError(f"{asset_name} is unexpectedly small ({len(data)} bytes)")
    if data[:2] != b"MZ":
        raise ValueError(f"{asset_name} does not start with an MZ/PE header")
    pe_offset = int.from_bytes(data[0x3C:0x40], "little")
    if pe_offset + 6 > len(data) or data[pe_offset : pe_offset + 4] != b"PE\0\0":
        raise ValueError(f"Invalid PE signature in {asset_name}")
    machine = int.from_bytes(data[pe_offset + 4 : pe_offset + 6], "little")
    if machine != 0x8664:
        raise ValueError(
            f"Expected x86_64 PE machine 0x8664 in {asset_name}, got 0x{machine:04x}"
        )
    if b"PyInit__native" not in data:
        raise ValueError(f"PyInit__native entry point marker missing from {asset_name}")
    if b"heuristic-v3" in data:
        raise ValueError(f"heuristic-v3 must not appear in release {asset_name}")


def _select_release_asset_by_name(release: dict[str, Any], asset_name: str) -> dict[str, Any]:
    release = _require_release_mapping(release)
    assets = _require_release_assets(release)
    for asset in assets:
        if str(asset.get("name") or "") == asset_name:
            return asset
    raise ReleaseAssetMissingError(f"GitHub release asset not found: {asset_name}")


def sync_native_from_release(
    repo_dir: Path | str,
    release: dict[str, Any],
    *,
    dry_run: bool = False,
    check_only: bool = False,
    download_asset: Callable[[dict[str, Any], Path], None] | None = None,
    fetch_asset_text: Callable[[str], str] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Verify or download the prebuilt ``_native.pyd`` using ``SHA256SUMS.txt``."""
    repo = Path(repo_dir)
    release = _require_release_mapping(release)
    native_asset = _select_release_asset_by_name(release, NATIVE_ASSET_NAME)
    _select_release_asset_by_name(release, NATIVE_SHA256SUMS_NAME)
    native_path = repo / "src" / "balatro_fsd" / NATIVE_FILENAME
    expected: str | None = None
    if fetch_asset_text is not None:
        sums_text = fetch_asset_text(NATIVE_SHA256SUMS_NAME)
        expected = parse_sha256sums_text(sums_text, NATIVE_ASSET_NAME)

    local_sha = sha256_file(native_path) if native_path.is_file() else None
    base_info: dict[str, Any] = {
        "asset_name": NATIVE_ASSET_NAME,
        "path": str(native_path),
        "native_path": str(native_path),
        "expected_sha256": expected,
        "local_sha256": local_sha,
        "verified": False,
        "downloaded": False,
        "skipped": True,
    }

    if expected is not None and local_sha is not None and local_sha.lower() == expected.lower():
        log(f"[native] release prebuilt SHA-256 verified; skipping download: {native_path}")
        persisted = persist_verified_native_sums(repo, expected)
        return {
            **base_info,
            "verified": True,
            "source": "release",
            "sha256sums_path": str(persisted) if persisted is not None else None,
        }

    if check_only:
        reason = "missing" if local_sha is None else "mismatch"
        log(f"[check] release prebuilt {NATIVE_ASSET_NAME}: {reason} (expected {expected})")
        return {**base_info, "reason": reason}

    if dry_run:
        action = "download" if local_sha is None else "replace mismatched file via download"
        log(
            f"[dry-run] would {action}: release {NATIVE_ASSET_NAME} + "
            f"{NATIVE_SHA256SUMS_NAME} -> {native_path} with SHA-256 verification and "
            "atomic temp+replace install"
        )
        return {**base_info, "dry_run": True}

    if expected is None:
        raise RuntimeError("fetch_asset_text callback is required to verify SHA256SUMS.txt")
    native_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = native_path.with_name(native_path.name + ".part")
    if temp_path.exists():
        temp_path.unlink()
    try:
        if download_asset is None:
            raise RuntimeError("download_asset callback is required when download is needed")
        download_asset(native_asset, temp_path)
        if not temp_path.is_file():
            raise ChecksumMismatchError(
                f"Downloader did not create temporary native extension: {temp_path}"
            )
        data = temp_path.read_bytes()
        downloaded_sha = hashlib.sha256(data).hexdigest()
        if downloaded_sha.lower() != expected.lower():
            raise ChecksumMismatchError(
                f"SHA-256 mismatch for {NATIVE_ASSET_NAME}: "
                f"expected {expected}, got {downloaded_sha}"
            )
        validate_native_binary_bytes(data)
        os.replace(temp_path, native_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    persisted = persist_verified_native_sums(repo, expected)
    log(
        f"[native] Downloaded and verified release prebuilt: {native_path} "
        f"(SHA-256 {downloaded_sha})"
    )
    return {
        **base_info,
        "local_sha256": downloaded_sha,
        "verified": True,
        "downloaded": True,
        "skipped": False,
        "source": "release",
        "sha256sums_path": str(persisted) if persisted is not None else None,
    }


def select_checkpoint_asset(
    release: dict[str, Any],
    preferred_name: str | None = None,
) -> dict[str, Any]:
    """Choose the checkpoint ``.pt`` release asset (optionally by explicit name)."""
    release = _require_release_mapping(release)
    assets = _require_release_assets(release)
    if not assets:
        raise ValueError("GitHub release contains no assets")
    if preferred_name is not None:
        preferred_name = _validate_asset_name(preferred_name)
        for asset in assets:
            if str(asset.get("name") or "") == preferred_name:
                return asset
        raise ValueError(f"Checkpoint asset not found in release: {preferred_name}")

    candidates = [
        asset for asset in assets if str(asset.get("name") or "").lower().endswith(".pt")
    ]
    if not candidates:
        candidates = [
            asset
            for asset in assets
            if ".pt" in str(asset.get("name") or "").lower()
            and not str(asset.get("name") or "").lower().endswith(
                (".sha256", ".sha256.txt", ".sha256sum")
            )
        ]
    if not candidates:
        raise ValueError("GitHub release contains no PyTorch checkpoint (.pt) asset")
    if len(candidates) == 1:
        return candidates[0]

    body_raw = release.get("body")
    if body_raw is not None and not isinstance(body_raw, str):
        raise ValueError("GitHub release 'body' must be a string")
    body = str(body_raw or "")
    mentioned = [asset for asset in candidates if str(asset.get("name")) in body]
    pool = mentioned or candidates

    def _sort_key(asset: dict[str, Any]) -> tuple[str, str]:
        uploaded = str(asset.get("uploadedAt") or asset.get("updatedAt") or "")
        return (uploaded, str(asset.get("name") or ""))

    return sorted(pool, key=_sort_key)[-1]


def extract_expected_sha256(
    release: dict[str, Any],
    asset_name: str,
    *,
    fetch_asset_text: Callable[[str], str] | None = None,
    log: Callable[[str], None] | None = None,
) -> str:
    """Resolve expected SHA-256 from companion ``.sha256`` asset or release body.

    Companion assets are authoritative when present: if one exists but cannot
    be fetched or fails strict parsing, raise instead of silently falling back
    to free-form release notes. Release-body parsing is only used when no
    companion checksum asset exists.
    """
    release = _require_release_mapping(release)
    asset_name = _validate_asset_name(asset_name)
    body_raw = release.get("body")
    if body_raw is not None and not isinstance(body_raw, str):
        raise ValueError("GitHub release 'body' must be a string")
    body = str(body_raw or "")
    assets = _require_release_assets(release)
    sha_suffixes = (".sha256", ".sha256.txt", ".sha256sum")
    companion_priority = [
        f"{asset_name}.sha256",
        f"{asset_name}.sha256.txt",
        f"{asset_name}.sha256sum",
    ]
    candidates: list[str] = []
    for asset in assets:
        name = str(asset.get("name") or "")
        if name in companion_priority:
            candidates.append(name)
    if not candidates:
        for asset in assets:
            name = str(asset.get("name") or "")
            lowered = name.lower()
            if lowered.endswith(sha_suffixes) and lowered.startswith(asset_name.lower()):
                candidates.append(name)
    if not candidates:
        candidates = [
            str(asset.get("name") or "")
            for asset in assets
            if str(asset.get("name") or "").lower().endswith(sha_suffixes)
        ]
    candidates = sorted(
        set(candidates),
        key=lambda name: (
            companion_priority.index(name) if name in companion_priority else 99,
            name,
        ),
    )
    if candidates:
        if fetch_asset_text is None:
            raise ValueError(
                f"Companion SHA-256 asset(s) present for {asset_name} ({', '.join(candidates)}) "
                "but no fetch callback is available; refusing release-body fallback"
            )
        failures: list[str] = []
        for name in candidates:
            try:
                text = fetch_asset_text(name)
            except Exception as exc:  # noqa: BLE001 - report every fetch failure clearly
                message = f"{name}: download failed: {type(exc).__name__}: {exc}"
                failures.append(message)
                if log is not None:
                    log(f"[release] WARN companion checksum {message}")
                continue
            try:
                expected = parse_sha256sums_text(text, asset_name)
            except ValueError as exc:
                message = f"{name}: {exc}"
                failures.append(message)
                if log is not None:
                    log(f"[release] WARN companion checksum rejected: {message}")
                continue
            if log is not None:
                log(f"[release] SHA-256 verified from companion checksum asset: {name}")
            return expected
        raise ValueError(
            f"Companion SHA-256 asset verification failed for {asset_name}: "
            + "; ".join(failures)
        )
    expected = parse_sha256_from_text(body, asset_name)
    if expected:
        if log is not None:
            log(f"[release] SHA-256 resolved from release notes for {asset_name}")
        return expected
    raise ValueError(
        f"Could not find expected SHA-256 for {asset_name} in companion .sha256 "
        "asset or release body"
    )


def sync_checkpoint_from_release(
    repo_dir: Path | str,
    release: dict[str, Any],
    *,
    preferred_asset: str | None = None,
    dry_run: bool = False,
    check_only: bool = False,
    download_asset: Callable[[dict[str, Any], Path], None] | None = None,
    fetch_asset_text: Callable[[str], str] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Verify or download ``artifacts/<asset_name>`` using a release SHA-256."""
    repo = Path(repo_dir)
    release = _require_release_mapping(release)
    asset = select_checkpoint_asset(release, preferred_asset)
    asset_name = _validate_asset_name(asset.get("name"))
    checkpoint_path = repo / "artifacts" / asset_name
    expected = extract_expected_sha256(
        release, asset_name, fetch_asset_text=fetch_asset_text, log=log
    )

    local_sha = sha256_file(checkpoint_path) if checkpoint_path.is_file() else None
    base_info: dict[str, Any] = {
        "asset_name": asset_name,
        "checkpoint_path": str(checkpoint_path),
        "expected_sha256": expected,
        "local_sha256": local_sha,
        "verified": False,
        "downloaded": False,
        "skipped": True,
    }

    if local_sha is not None and local_sha.lower() == expected.lower():
        log(f"[release] SHA-256 verified; skipping download: {checkpoint_path}")
        sidecar: Path | None = None
        if not dry_run and not check_only:
            sidecar = persist_checkpoint_sidecar(repo, asset_name, expected)
            if sidecar is None:
                log(f"[release] WARN failed to persist verified sidecar {asset_name}.sha256")
        return {
            **base_info,
            "verified": True,
            "sidecar_path": str(sidecar) if sidecar is not None else "",
        }

    if check_only:
        reason = "missing" if local_sha is None else "mismatch"
        log(f"[check] checkpoint {asset_name}: {reason} (expected {expected})")
        return {**base_info, "reason": reason}

    if dry_run:
        action = "download" if local_sha is None else "replace mismatched file via download"
        log(
            f"[dry-run] would {action}: {asset_name} -> {checkpoint_path} "
            f"(expected SHA-256 {expected})"
        )
        return {**base_info, "dry_run": True}

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = checkpoint_path.with_name(checkpoint_path.name + ".part")
    if temp_path.exists():
        temp_path.unlink()
    try:
        if download_asset is None:
            raise RuntimeError("download_asset callback is required when download is needed")
        download_asset(asset, temp_path)
        if not temp_path.is_file():
            raise ChecksumMismatchError(
                f"Downloader did not create temporary checkpoint: {temp_path}"
            )
        downloaded_sha = sha256_file(temp_path)
        if downloaded_sha.lower() != expected.lower():
            raise ChecksumMismatchError(
                f"SHA-256 mismatch for {asset_name}: expected {expected}, got {downloaded_sha}"
            )
        os.replace(temp_path, checkpoint_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    sidecar = persist_checkpoint_sidecar(repo, asset_name, expected)
    if sidecar is None:
        log(f"[release] WARN failed to persist verified sidecar {asset_name}.sha256")
    log(
        f"[release] Downloaded and verified checkpoint: {checkpoint_path} "
        f"(SHA-256 {downloaded_sha})"
    )
    return {
        **base_info,
        "local_sha256": downloaded_sha,
        "verified": True,
        "downloaded": True,
        "skipped": False,
        "sidecar_path": str(sidecar) if sidecar is not None else "",
    }


def github_slug_from_remote(
    repo_dir: Path | str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> str | None:
    """Resolve ``owner/repo`` from ``git remote get-url origin``."""
    try:
        completed = runner(
            ["git", "-C", str(repo_dir), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    url = completed.stdout.strip()
    match = re.search(
        r"github\.com[:/]([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$", url
    )
    if not match:
        return None
    owner, repo_name = match.group(1), match.group(2)
    if owner in (".", "..") or repo_name in (".", ".."):
        return None
    return f"{owner}/{repo_name}"


def _validate_download_url(url: str, tag: str, asset_name: str) -> str:
    parsed = urllib.parse.urlsplit(str(url))
    if parsed.scheme != "https":
        raise ValueError("GitHub release asset download URL must use https")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("GitHub release asset download URL must not contain credentials")
    if parsed.port not in (None, 443):
        raise ValueError("GitHub release asset download URL must not use a custom port")
    if parsed.query or parsed.fragment:
        raise ValueError("GitHub release asset download URL must not contain query/fragment")
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if "//" in path or "\\" in path or ".." in path:
        raise ValueError("Unsafe GitHub release asset download URL path")
    if host == "github.com":
        expected_prefix = f"/releases/download/{tag}/"
        pattern = (
            r"^/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+"
            + re.escape(expected_prefix)
            + re.escape(asset_name)
        )
        if not re.fullmatch(pattern, path):
            raise ValueError("Unexpected GitHub release asset download URL path")
    elif host == "api.github.com":
        if not re.fullmatch(
            r"^/repos/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/releases/assets/[0-9]+$",
            path,
        ):
            raise ValueError("Unexpected GitHub API asset URL path")
    else:
        raise ValueError("GitHub release asset download URL host not allowed")
    return parsed.geturl()


def fetch_release_json(
    repo_dir: Path | str,
    tag: str | None = None,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
    urlopen: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """Fetch release metadata via the GitHub REST API (``gh`` optional fallback)."""
    if tag is not None:
        tag = _validate_release_tag(tag)
    slug = github_slug_from_remote(repo_dir, runner=runner)
    if slug:
        if tag:
            api_url = f"https://api.github.com/repos/{slug}/releases/tags/{tag}"
        else:
            api_url = f"https://api.github.com/repos/{slug}/releases/latest"
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "balatro-fsd-win11-bootstrap",
        }
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            request = urllib.request.Request(api_url, headers=headers)
            with urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
            payload = _require_release_mapping(payload)
            _require_release_assets(payload)
            if "tagName" not in payload and isinstance(payload.get("tag_name"), str):
                payload["tagName"] = payload["tag_name"]
            return payload
        except (OSError, ValueError, RuntimeError):
            # Offline/rate-limited/invalid REST response: optional gh fallback below.
            pass

    gh = which("gh")
    if gh:
        command = [gh, "release", "view", "--json", "tagName,body,assets"]
        if tag:
            command += ["--", tag]
        completed = runner(
            command, cwd=str(repo_dir), capture_output=True, text=True, check=False
        )
        if completed.returncode == 0 and completed.stdout.strip():
            payload = json.loads(completed.stdout)
            payload = _require_release_mapping(payload)
            _require_release_assets(payload)
            if "tagName" not in payload and isinstance(payload.get("tag_name"), str):
                payload["tagName"] = payload["tag_name"]
            return payload

    if not slug:
        raise RuntimeError(
            "Cannot resolve GitHub repository from git remote; pass --release-tag with a "
            "valid origin remote or configure git origin."
        )
    raise RuntimeError(
        f"GitHub Release REST lookup failed for {slug} (offline/rate-limit?); "
        "check network connectivity or retry later."
    )


def download_release_asset(
    repo_dir: Path | str,
    tag: str,
    asset: dict[str, Any],
    destination: Path | str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
    urlopen: Callable[..., Any] = urllib.request.urlopen,
) -> None:
    """Download a release asset via validated HTTPS (``gh`` optional fallback)."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if tag is not None:
        tag = _validate_release_tag(tag)
    if not isinstance(asset, dict):
        raise ValueError("Release asset must be an object")
    asset_name = _validate_asset_name(asset.get("name"))

    url = asset.get("browser_download_url") or asset.get("url")
    if not url:
        slug = github_slug_from_remote(repo_dir, runner=runner)
        if slug:
            url = f"https://github.com/{slug}/releases/download/{tag}/{asset_name}"
    if not url:
        raise RuntimeError(f"Cannot determine download URL for release asset: {asset_name}")
    validated_url = _validate_download_url(str(url), tag, asset_name)
    headers = {
        "Accept": "application/octet-stream",
        "User-Agent": "balatro-fsd-win11-bootstrap",
    }
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(validated_url, headers=headers)
    try:
        with urlopen(request, timeout=120) as response:
            with destination.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        return
    except Exception as direct_exc:  # noqa: BLE001 - optional gh fallback
        try:
            if destination.exists():
                destination.unlink()
        except OSError:
            pass
        gh = which("gh")
        if gh and tag:
            with tempfile.TemporaryDirectory(prefix="balatro-fsd-gh-") as tmp_dir:
                command = [
                    gh,
                    "release",
                    "download",
                    "--pattern",
                    asset_name,
                    "--dir",
                    tmp_dir,
                    "--clobber",
                    "--",
                    str(tag),
                ]
                completed = runner(
                    command,
                    cwd=str(repo_dir),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if completed.returncode == 0:
                    downloaded = Path(tmp_dir) / asset_name
                    if downloaded.is_file():
                        shutil.copyfile(downloaded, destination)
                        return
        raise direct_exc


def fetch_release_asset_text(
    repo_dir: Path | str,
    tag: str,
    asset_name: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
    urlopen: Callable[..., Any] = urllib.request.urlopen,
) -> str:
    """Download a small text release asset (for example ``<checkpoint>.sha256``)."""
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
        # Byte-strict decode: do NOT use Path.read_text()/universal newlines here,
        # because a lone CR terminator would be normalized to LF and accepted by
        # parse_sha256sums_text(). SHA256SUMS.txt must be byte-strict.
        return destination.read_bytes().decode("utf-8", errors="replace")


def detect_tools(
    names: Sequence[str] = CORE_TOOLS,
    *,
    which: Callable[[str], str | None] = shutil.which,
) -> dict[str, str | None]:
    """Return a mapping of command name to resolved executable path or ``None``."""
    return {name: which(name) for name in names}


def print_tool_report(
    tools: dict[str, str | None],
    *,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Log tool availability and return the list of missing tools."""
    missing: list[str] = []
    for name, path in tools.items():
        if path:
            log(f"[tools] {name}: found ({path})")
        else:
            missing.append(name)
            log(f"[tools] {name}: missing")
    return missing


def detect_torch_backend(
    *,
    which: Callable[[str], str | None] = shutil.which,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[str, str]:
    """Detect NVIDIA CUDA availability via ``nvidia-smi`` and choose torch wheel index."""
    nvidia_smi = which("nvidia-smi")
    if nvidia_smi:
        try:
            completed = runner(
                [nvidia_smi, "-L"], capture_output=True, text=True, check=False
            )
        except (OSError, subprocess.SubprocessError):
            completed = None
        if completed is not None and completed.returncode == 0 and completed.stdout.strip():
            return "cuda", CUDA_INDEX_URL
    return "cpu", CPU_INDEX_URL


def find_venv_python(venv_dir: Path | str) -> Path | None:
    """Locate the interpreter inside a Windows or POSIX virtualenv."""
    venv = Path(venv_dir)
    for relative in ("Scripts/python.exe", "bin/python", "Scripts/pythonw.exe"):
        candidate = venv / relative
        if candidate.is_file():
            return candidate
    return None


def inspect_runtime_pins(
    python_exe: Path | str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any] | None:
    """Query torch/numpy versions and CUDA availability from the venv interpreter."""
    code = (
        "import importlib.metadata as m, json, torch; "
        "print(json.dumps({"
        "'torch': m.version('torch'), "
        "'numpy': m.version('numpy'), "
        "'cuda': bool(torch.cuda.is_available())}))"
    )
    try:
        completed = runner(
            [str(python_exe), "-c", code],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    lines = completed.stdout.strip().splitlines()
    if not lines:
        return None
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def verify_runtime_pins(
    python_exe: Path | str,
    *,
    want_cuda: bool | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Ensure torch/numpy match the pinned runtime versions (raise on drift)."""
    payload = inspect_runtime_pins(python_exe, runner=runner)
    if payload is None:
        raise RuntimeError(
            "Could not inspect installed torch/numpy runtime versions in the virtualenv"
        )
    torch_version = str(payload.get("torch") or "")
    numpy_version = str(payload.get("numpy") or "")
    if torch_version.split("+", 1)[0] != TORCH_VERSION:
        raise RuntimeError(
            f"torch version mismatch: expected {TORCH_VERSION}, got {torch_version or 'missing'}"
        )
    if numpy_version != NUMPY_VERSION:
        raise RuntimeError(
            f"numpy version mismatch: expected {NUMPY_VERSION}, got {numpy_version or 'missing'}"
        )
    if want_cuda is True and not payload.get("cuda"):
        raise RuntimeError(
            f"CUDA torch wheel required (torch=={TORCH_VERSION}) but "
            "torch.cuda.is_available() is false"
        )
    return {
        "torch": torch_version,
        "numpy": numpy_version,
        "cuda": bool(payload.get("cuda")),
    }


def torch_is_usable(
    python_exe: Path | str,
    *,
    want_cuda: bool,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> bool:
    """Return True when the venv has the pinned torch+numpy build and backend."""
    payload = inspect_runtime_pins(python_exe, runner=runner)
    if payload is None:
        return False
    torch_version = str(payload.get("torch") or "")
    numpy_version = str(payload.get("numpy") or "")
    if torch_version.split("+", 1)[0] != TORCH_VERSION:
        return False
    if numpy_version != NUMPY_VERSION:
        return False
    if want_cuda:
        return bool(payload.get("cuda"))
    return True


def bootstrap_venv(
    repo_dir: Path | str,
    *,
    dry_run: bool = False,
    check_only: bool = False,
    log: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> dict[str, Any]:
    """Create/sync the Python 3.14 ``.venv`` and install CUDA or CPU PyTorch."""
    repo = Path(repo_dir)
    venv_dir = repo / ".venv"
    uv = which("uv")
    backend, index_url = detect_torch_backend(which=which, runner=runner)
    python_exe = find_venv_python(venv_dir)
    created = False

    if python_exe is None and not dry_run and not check_only and venv_dir.exists():
        log(f"[venv] Removing incomplete virtualenv without interpreter: {venv_dir}")
        shutil.rmtree(venv_dir)

    if python_exe is None:
        create_cmd = [uv or "uv", "venv", "--python", PYTHON_VERSION, str(venv_dir)]
        if dry_run:
            log(f"[dry-run] would run: {' '.join(create_cmd)}")
        elif check_only:
            log(f"[check] venv python: missing ({venv_dir})")
        else:
            if not uv:
                raise MissingToolError(
                    "uv is required to create the Python 3.14 virtualenv. "
                    "Install with: winget install --id astral-sh.uv -e"
                )
            runner(create_cmd, cwd=str(repo), check=True)
            python_exe = find_venv_python(venv_dir)
            if python_exe is None:
                raise RuntimeError(f"uv venv did not create a Python interpreter in {venv_dir}")
            created = True
            log(f"[venv] Created Python {PYTHON_VERSION} virtualenv: {venv_dir}")
    else:
        log(f"[venv] Reusing existing virtualenv interpreter: {python_exe}")

    python_display = str(python_exe) if python_exe else str(venv_dir / "Scripts" / "python.exe")
    torch_spec = f"torch=={TORCH_VERSION}"
    numpy_spec = f"numpy=={NUMPY_VERSION}"
    torch_cmd = [
        uv or "uv",
        "pip",
        "install",
        "--python",
        python_display,
        "--index-url",
        index_url,
        torch_spec,
    ]
    numpy_cmd = [
        uv or "uv",
        "pip",
        "install",
        "--python",
        python_display,
        numpy_spec,
    ]
    project_cmd = [
        uv or "uv",
        "pip",
        "install",
        "--python",
        python_display,
        "-e",
        str(repo),
    ]

    if dry_run:
        log(f"[dry-run] pinned runtime: torch=={TORCH_VERSION} numpy=={NUMPY_VERSION}")
        log(f"[dry-run] would run: {' '.join(torch_cmd)}")
        log(f"[dry-run] would run: {' '.join(numpy_cmd)}")
        log(f"[dry-run] would run: {' '.join(project_cmd)}")
        return {
            "venv_dir": str(venv_dir),
            "python": python_display,
            "backend": backend,
            "index_url": index_url,
            "created": False,
            "installed": False,
            "pins": {"torch": TORCH_VERSION, "numpy": NUMPY_VERSION},
        }
    if check_only:
        log(f"[check] torch backend target: {backend} ({index_url})")
        log(f"[check] pinned runtime: torch=={TORCH_VERSION} numpy=={NUMPY_VERSION}")
        payload = inspect_runtime_pins(python_display, runner=runner)
        log(f"[check] installed runtime: {payload or 'unavailable'}")
        return {
            "venv_dir": str(venv_dir),
            "python": python_display,
            "backend": backend,
            "index_url": index_url,
            "created": False,
            "installed": False,
            "pins": {"torch": TORCH_VERSION, "numpy": NUMPY_VERSION},
        }

    if not uv:
        raise MissingToolError(
            "uv is required to install PyTorch and the project. "
            "Install with: winget install --id astral-sh.uv -e"
        )
    installed = False
    if (
        python_exe is not None
        and not created
        and torch_is_usable(python_exe, want_cuda=(backend == "cuda"), runner=runner)
    ):
        log(
            f"[venv] Pinned PyTorch torch=={TORCH_VERSION} and numpy=={NUMPY_VERSION} "
            f"already present ({backend}); skipping install"
        )
        runtime = verify_runtime_pins(
            python_exe, want_cuda=(backend == "cuda"), runner=runner
        )
    else:
        runner(torch_cmd, cwd=str(repo), check=True)
        runner(numpy_cmd, cwd=str(repo), check=True)
        runner(project_cmd, cwd=str(repo), check=True)
        runtime = verify_runtime_pins(
            python_display, want_cuda=(backend == "cuda"), runner=runner
        )
        installed = True
        log(
            f"[venv] Installed pinned PyTorch ({backend}) torch=={TORCH_VERSION} "
            f"numpy=={NUMPY_VERSION} from {index_url} and editable project"
        )

    return {
        "venv_dir": str(venv_dir),
        "python": python_display,
        "backend": backend,
        "index_url": index_url,
        "created": created,
        "installed": installed,
        "pins": {"torch": TORCH_VERSION, "numpy": NUMPY_VERSION},
        "runtime": runtime,
    }


def find_native_dll(release_dir: Path | str) -> Path:
    """Pick the built PyO3 ``cdylib`` from ``target/release``."""
    directory = Path(release_dir)
    for preferred in ("_native.dll", "native.dll", "lib_native.dll"):
        candidate = directory / preferred
        if candidate.is_file():
            return candidate
    dlls = sorted(path for path in directory.glob("*.dll") if path.is_file())
    if len(dlls) == 1:
        return dlls[0]
    native_matches = [path for path in dlls if "native" in path.name.lower()]
    if len(native_matches) == 1:
        return native_matches[0]
    raise RuntimeError(f"Could not locate built native DLL in {directory}")


def bootstrap_native(
    repo_dir: Path | str,
    venv_python: str | Path | None,
    *,
    rebuild_native: bool = False,
    dry_run: bool = False,
    check_only: bool = False,
    log: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> dict[str, Any]:
    """Build/copy ``_native.pyd`` only when missing or ``--rebuild-native`` is set."""
    repo = Path(repo_dir)
    native_path = repo / "src" / "balatro_fsd" / NATIVE_FILENAME
    if native_path.is_file() and not rebuild_native:
        log(f"[native] Already present (skip): {native_path}")
        return {"built": False, "skipped": True, "path": str(native_path)}
    if check_only:
        log(f"[check] native extension missing: {native_path}")
        return {"built": False, "skipped": True, "path": str(native_path), "missing": True}
    if dry_run:
        python_display = str(venv_python) if venv_python else "<venv-python>"
        log(
            f"[dry-run] would run: PYO3_PYTHON={python_display} "
            "cargo build --release -p balatro-py --features pyo3/extension-module"
        )
        log(
            f"[dry-run] would copy {repo / 'target' / 'release'}/*.dll -> {native_path}"
        )
        return {"built": False, "dry_run": True, "path": str(native_path)}

    cargo = which("cargo")
    if not cargo:
        raise MissingToolError(
            "cargo is required to build _native.pyd. Install with: "
            "winget install --id Rustlang.Rustup -e"
        )
    if not venv_python:
        raise MissingToolError("Python virtualenv interpreter is required to build _native.pyd")
    env = os.environ.copy()
    env["PYO3_PYTHON"] = str(venv_python)
    command = [
        cargo,
        "build",
        "--release",
        "-p",
        "balatro-py",
        "--features",
        "pyo3/extension-module",
    ]
    runner(command, cwd=str(repo), env=env, check=True)
    dll = find_native_dll(repo / "target" / "release")
    native_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dll, native_path)
    log(f"[native] Copied {dll.name} -> {native_path}")
    return {"built": True, "skipped": False, "path": str(native_path), "source_dll": str(dll)}


def run_setup_zero_shell(
    repo_dir: Path | str,
    checkpoint_path: Path | str,
    *,
    dry_run: bool = False,
    check_only: bool = False,
    log: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    python_exe: str | Path | None = None,
) -> dict[str, Any]:
    """Run ``scripts/win11/setup_zero_shell.py`` with the verified checkpoint path."""
    repo = Path(repo_dir)
    setup_script = repo / "scripts" / "win11" / "setup_zero_shell.py"
    python = str(python_exe or sys.executable)
    command = [
        python,
        str(setup_script),
        "--repo-dir",
        str(repo),
        "--checkpoint",
        str(checkpoint_path),
    ]
    if check_only:
        state = "present" if setup_script.is_file() else "missing"
        log(f"[check] setup_zero_shell: {setup_script} ({state})")
        return {"ran": False, "script": str(setup_script), "present": setup_script.is_file()}
    if dry_run:
        log(f"[dry-run] would run: {' '.join(command)}")
        return {"ran": False, "dry_run": True, "cmd": command}
    if not setup_script.is_file():
        raise FileNotFoundError(f"setup_zero_shell.py not found: {setup_script}")
    runner(command, cwd=str(repo), check=True)
    log(f"[zero-shell] Configured HUD with verified checkpoint: {checkpoint_path}")
    return {"ran": True, "cmd": command}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Windows 11 Python/PyTorch/native/Release-SHA/Zero-Shell HUD bootstrap "
            "for balatro-fsd (stdlib only)."
        )
    )
    parser.add_argument(
        "--repo-dir",
        default=None,
        help="Repository root (default: auto-detected from this script location).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Log the planned actions without creating, building, downloading, or "
            "installing anything."
        ),
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Report tool/venv/native/checkpoint status without modifying anything.",
    )
    parser.add_argument(
        "--release-tag",
        default="",
        help="GitHub Release tag to query (default: latest release).",
    )
    parser.add_argument(
        "--asset-name",
        default="",
        help="Optional exact checkpoint asset filename when a release has multiple .pt assets.",
    )
    parser.add_argument(
        "--rebuild-native",
        action="store_true",
        help="Build locally and overwrite src/balatro_fsd/_native.pyd (explicit local override).",
    )
    parser.add_argument(
        "--native-source",
        choices=("auto", "release", "local"),
        default="auto",
        help=(
            "Native extension policy: auto prefers release prebuilt _native.pyd + "
            "SHA256SUMS.txt and logs fallback to local build; release requires the "
            "verified prebuilt; local builds from source."
        ),
    )
    return parser


def _dry_run_plan(
    repo_dir: Path,
    args: argparse.Namespace,
    tools: dict[str, str | None],
    *,
    log: Callable[[str], None],
) -> int:
    log("[dry-run] Windows 11 bootstrap plan (no changes will be made)")
    print_tool_report(tools, log=log)
    backend, index_url = detect_torch_backend(
        which=lambda name: tools.get(name),
        runner=subprocess.run,
    )
    log(f"[dry-run] torch backend target: {backend} (index {index_url})")
    log(f"[dry-run] pinned runtime versions: torch=={TORCH_VERSION} numpy=={NUMPY_VERSION}")
    bootstrap_venv(repo_dir, dry_run=True, log=log, which=lambda name: tools.get(name))
    native_path = repo_dir / "src" / "balatro_fsd" / NATIVE_FILENAME
    log(
        "[dry-run] native policy: prefer release prebuilt _native.pyd + SHA256SUMS.txt "
        "(download temp -> SHA-256/PE verify -> atomic replace); fallback to local cargo "
        "build only when --native-source local/--rebuild-native or after logged artifact "
        "validation failure"
    )
    if args.rebuild_native or args.native_source == "local":
        bootstrap_native(
            repo_dir,
            None,
            rebuild_native=True,
            dry_run=True,
            log=log,
        )
    elif args.native_source == "release":
        log(
            "[dry-run] native policy (--native-source release): requires verified release "
            "prebuilt _native.pyd + SHA256SUMS.txt; no local cargo build fallback"
        )
        if native_path.is_file():
            log(
                f"[dry-run] existing {native_path} would only be accepted after release "
                "SHA256SUMS.txt verification"
            )
        else:
            log(
                "[dry-run] would download release prebuilt _native.pyd + SHA256SUMS.txt, "
                "verify strict single-line SHA-256 and PE x86_64 policy, then atomically "
                "install; missing/invalid artifact fails instead of building locally"
            )
    elif native_path.is_file():
        log(
            f"[dry-run] native extension already present (release prebuilt verification "
            f"still preferred; local fallback not planned): {native_path}"
        )
    else:
        log(
            "[dry-run] release prebuilt preferred; local cargo build fallback plan "
            "(logged fallback only if release artifact missing/invalid):"
        )
        bootstrap_native(
            repo_dir,
            None,
            rebuild_native=False,
            dry_run=True,
            log=log,
        )
    tag = args.release_tag or "<latest>"
    log(
        f"[dry-run] would query GitHub Release via HTTPS REST API: "
        f"https://api.github.com/repos/iamos/balatro-fsd/releases/latest (or tags/{tag}; "
        "gh optional fallback only)"
    )
    asset_name = args.asset_name or "<checkpoint>.pt"
    log(
        f"[dry-run] would verify artifacts/{asset_name} SHA-256 from release body/.sha256 asset; "
        "download from GitHub Release only if missing or mismatched, then re-verify"
    )
    artifacts_dir = repo_dir / "artifacts"
    local_pts = sorted(artifacts_dir.glob("*.pt")) if artifacts_dir.is_dir() else []
    if local_pts:
        for path in local_pts:
            log(f"[dry-run] local checkpoint candidate: {path}")
    run_setup_zero_shell(
        repo_dir,
        repo_dir / "artifacts" / asset_name,
        dry_run=True,
        log=log,
    )
    return 0


def _check_only(
    repo_dir: Path,
    tools: dict[str, str | None],
    *,
    log: Callable[[str], None],
) -> int:
    log("[check] Windows 11 bootstrap status (read-only)")
    missing_tools = print_tool_report(tools, log=log)
    venv_python = find_venv_python(repo_dir / ".venv")
    log(f"[check] venv python: {venv_python if venv_python else 'missing'}")
    native_path = repo_dir / "src" / "balatro_fsd" / NATIVE_FILENAME
    native_state = "present" if native_path.is_file() else "missing"
    log(f"[check] native extension: {native_path} ({native_state})")
    log(
        "[check] native source policy: release prebuilt _native.pyd + SHA256SUMS.txt preferred; "
        "local build fallback explicit/logged"
    )
    log(f"[check] pinned runtime: torch=={TORCH_VERSION} numpy=={NUMPY_VERSION}")
    artifacts_dir = repo_dir / "artifacts"
    local_pts = sorted(artifacts_dir.glob("*.pt")) if artifacts_dir.is_dir() else []
    if local_pts:
        for path in local_pts:
            log(f"[check] local checkpoint: {path}")
    else:
        log("[check] local checkpoint: missing")
    setup_script = repo_dir / "scripts" / "win11" / "setup_zero_shell.py"
    setup_state = "present" if setup_script.is_file() else "missing"
    log(f"[check] setup_zero_shell: {setup_script} ({setup_state})")
    complete = not missing_tools and venv_python is not None and native_path.is_file()
    return 0 if complete else 1


def main(
    argv: Sequence[str] | None = None,
    *,
    log: Callable[[str], None] = print,
    which: Callable[[str], str | None] = shutil.which,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> int:
    args = build_parser().parse_args(argv)
    repo_dir = (
        Path(args.repo_dir).resolve()
        if args.repo_dir
        else Path(__file__).resolve().parents[2]
    )
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {repo_dir}")
    tools = detect_tools(which=which)

    if args.dry_run:
        return _dry_run_plan(repo_dir, args, tools, log=log)
    if args.check_only:
        return _check_only(repo_dir, tools, log=log)

    print_tool_report(tools, log=log)
    if not tools.get("uv"):
        raise MissingToolError(
            "uv is required. Install with: winget install --id astral-sh.uv -e"
        )
    venv_info = bootstrap_venv(repo_dir, log=log, runner=runner, which=which)
    release = fetch_release_json(
        repo_dir, tag=args.release_tag or None, runner=runner, which=which
    )
    tag = str(release.get("tagName") or args.release_tag or "")

    def _fetch_text(asset_name: str) -> str:
        return fetch_release_asset_text(repo_dir, tag, asset_name, runner=runner, which=which)

    def _download(asset: dict[str, Any], destination: Path) -> None:
        download_release_asset(
            repo_dir, tag, asset, destination, runner=runner, which=which
        )

    local_only = args.rebuild_native or args.native_source == "local"
    if local_only:
        log("[native] local build explicitly requested; skipping release prebuilt sync")
        native_info = bootstrap_native(
            repo_dir,
            venv_info["python"],
            rebuild_native=True,
            log=log,
            runner=runner,
            which=which,
        )
    else:
        try:
            native_info = sync_native_from_release(
                repo_dir,
                release,
                download_asset=_download,
                fetch_asset_text=_fetch_text,
                log=log,
            )
            if not native_info.get("verified"):
                raise ChecksumMismatchError("Release prebuilt _native.pyd was not verified")
        except Exception as exc:  # noqa: BLE001 - explicit logged fallback policy
            if args.native_source == "release":
                raise
            log(
                f"[native] WARN release prebuilt unavailable/invalid "
                f"({type(exc).__name__}: {exc}); falling back to local build"
            )
            native_info = bootstrap_native(
                repo_dir,
                venv_info["python"],
                rebuild_native=True,
                log=log,
                runner=runner,
                which=which,
            )
            native_info["fallback_reason"] = f"{type(exc).__name__}: {exc}"

    release_info = sync_checkpoint_from_release(
        repo_dir,
        release,
        preferred_asset=args.asset_name or None,
        download_asset=_download,
        fetch_asset_text=_fetch_text,
        log=log,
    )
    if not release_info.get("verified"):
        raise ChecksumMismatchError(
            f"Checkpoint was not verified: {release_info.get('checkpoint_path')}"
        )
    zero_shell_info = run_setup_zero_shell(
        repo_dir,
        release_info["checkpoint_path"],
        log=log,
        runner=runner,
        python_exe=venv_info.get("python") if venv_info else None,
    )
    log(
        "[done] Windows 11 bootstrap complete: "
        f"venv={venv_info['python']} native={native_info['path']} "
        f"native_source={native_info.get('source') or 'local'} "
        f"checkpoint={release_info['checkpoint_path']} hud={zero_shell_info.get('ran')}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as exc:  # fail loudly with a clean message and nonzero exit
        print(f"[error] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
