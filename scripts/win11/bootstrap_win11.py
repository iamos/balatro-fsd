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
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

PYTHON_VERSION = "3.14"
NATIVE_FILENAME = "_native.pyd"
CUDA_INDEX_URL = "https://download.pytorch.org/whl/cu128"
CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
CORE_TOOLS = ("git", "uv", "cargo", "rustc", "gh", "nvidia-smi")
SHA256_HEX_RE = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{64})(?![0-9a-fA-F])")


class ChecksumMismatchError(RuntimeError):
    """Raised when a checkpoint does not match the release SHA-256."""


class MissingToolError(RuntimeError):
    """Raised when a required command-line tool is not installed."""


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
) -> str:
    """Resolve expected SHA-256 from release body or a companion ``.sha256`` asset."""
    release = _require_release_mapping(release)
    asset_name = _validate_asset_name(asset_name)
    body_raw = release.get("body")
    if body_raw is not None and not isinstance(body_raw, str):
        raise ValueError("GitHub release 'body' must be a string")
    body = str(body_raw or "")
    expected = parse_sha256_from_text(body, asset_name)
    if expected:
        return expected

    assets = _require_release_assets(release)
    sha_suffixes = (".sha256", ".sha256.txt", ".sha256sum")
    candidates: list[str] = []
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
    if fetch_asset_text is not None:
        for name in candidates:
            try:
                text = fetch_asset_text(name)
            except Exception:
                continue
            expected = parse_sha256_from_text(text, asset_name)
            if expected:
                return expected
    raise ValueError(
        f"Could not find expected SHA-256 for {asset_name} in release body or .sha256 asset"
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
        release, asset_name, fetch_asset_text=fetch_asset_text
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
        return {**base_info, "verified": True}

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
    match = re.search(r"github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?/?$", url)
    if not match:
        return None
    return f"{match.group(1)}/{match.group(2)}"


def fetch_release_json(
    repo_dir: Path | str,
    tag: str | None = None,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> dict[str, Any]:
    """Fetch release metadata via ``gh release view`` with a GitHub API fallback."""
    if tag is not None:
        tag = _validate_release_tag(tag)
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

    slug = github_slug_from_remote(repo_dir, runner=runner)
    if not slug:
        raise RuntimeError(
            "Cannot resolve GitHub repository from git remote; pass --release-tag with a "
            "valid origin remote or install gh and authenticate."
        )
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
    request = urllib.request.Request(api_url, headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    payload = _require_release_mapping(payload)
    _require_release_assets(payload)
    if "tagName" not in payload and isinstance(payload.get("tag_name"), str):
        payload["tagName"] = payload["tag_name"]
    return payload


def download_release_asset(
    repo_dir: Path | str,
    tag: str,
    asset: dict[str, Any],
    destination: Path | str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> None:
    """Download a release asset using ``gh release download`` or direct HTTPS."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if tag is not None:
        tag = _validate_release_tag(tag)
    if not isinstance(asset, dict):
        raise ValueError("Release asset must be an object")
    asset_name = _validate_asset_name(asset.get("name"))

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

    url = asset.get("browser_download_url") or asset.get("url")
    if not url:
        slug = github_slug_from_remote(repo_dir, runner=runner)
        if slug:
            url = f"https://github.com/{slug}/releases/download/{tag}/{asset_name}"
    if not url:
        raise RuntimeError(f"Cannot determine download URL for release asset: {asset_name}")
    headers = {"User-Agent": "balatro-fsd-win11-bootstrap"}
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(str(url), headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        with destination.open("wb") as handle:
            shutil.copyfileobj(response, handle)


def fetch_release_asset_text(
    repo_dir: Path | str,
    tag: str,
    asset_name: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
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
        )
        return destination.read_text(encoding="utf-8", errors="replace")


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


def torch_is_usable(
    python_exe: Path | str,
    *,
    want_cuda: bool,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> bool:
    """Return True when the venv can import a compatible PyTorch build."""
    code = "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')"
    try:
        completed = runner(
            [str(python_exe), "-c", code],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if completed.returncode != 0:
        return False
    lines = completed.stdout.strip().splitlines()
    if not lines:
        return False
    device = lines[-1].strip()
    if want_cuda:
        return device == "cuda"
    return device in ("cpu", "cuda")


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
    torch_cmd = [
        uv or "uv",
        "pip",
        "install",
        "--python",
        python_display,
        "--index-url",
        index_url,
        "torch",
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
        log(f"[dry-run] would run: {' '.join(torch_cmd)}")
        log(f"[dry-run] would run: {' '.join(project_cmd)}")
        return {
            "venv_dir": str(venv_dir),
            "python": python_display,
            "backend": backend,
            "index_url": index_url,
            "created": False,
            "installed": False,
        }
    if check_only:
        log(f"[check] torch backend target: {backend} ({index_url})")
        return {
            "venv_dir": str(venv_dir),
            "python": python_display,
            "backend": backend,
            "index_url": index_url,
            "created": False,
            "installed": False,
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
        log(f"[venv] Compatible PyTorch already present ({backend}); skipping install")
    else:
        runner(torch_cmd, cwd=str(repo), check=True)
        runner(project_cmd, cwd=str(repo), check=True)
        installed = True
        log(f"[venv] Installed PyTorch ({backend}) from {index_url} and editable project")

    return {
        "venv_dir": str(venv_dir),
        "python": python_display,
        "backend": backend,
        "index_url": index_url,
        "created": created,
        "installed": installed,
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
        help="Rebuild and overwrite src/balatro_fsd/_native.pyd even if it already exists.",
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
    bootstrap_venv(repo_dir, dry_run=True, log=log, which=lambda name: tools.get(name))
    native_path = repo_dir / "src" / "balatro_fsd" / NATIVE_FILENAME
    if native_path.is_file() and not args.rebuild_native:
        log(f"[dry-run] native extension already present (skip): {native_path}")
    else:
        bootstrap_native(
            repo_dir,
            None,
            rebuild_native=args.rebuild_native,
            dry_run=True,
            log=log,
        )
    tag = args.release_tag or "<latest>"
    log(
        f"[dry-run] would query GitHub Release via: gh release view {tag} "
        "--json tagName,body,assets (GitHub API fallback)"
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
    native_path = repo_dir / "src" / "balatro_fsd" / NATIVE_FILENAME
    need_build = args.rebuild_native or not native_path.is_file()
    if need_build:
        if not tools.get("cargo") or not tools.get("rustc"):
            raise MissingToolError(
                "cargo/rustc are required to build _native.pyd. "
                "Install with: winget install --id Rustlang.Rustup -e"
            )

    venv_info = bootstrap_venv(repo_dir, log=log, runner=runner, which=which)
    native_info = bootstrap_native(
        repo_dir,
        venv_info["python"],
        rebuild_native=args.rebuild_native,
        log=log,
        runner=runner,
        which=which,
    )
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
