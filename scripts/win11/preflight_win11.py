#!/usr/bin/env python3
"""One-click Windows 11 live preflight for balatro-fsd.

Checks (CPU-safe, stdlib-first, Windows commands guarded):

* ``_native.pyd`` presence, byte-strict SHA-256 (``SHA256SUMS``/manifest/explicit
  hash), and import smoke;
* checkpoint presence, byte-strict SHA-256 (companion ``.sha256``/manifest/
  explicit hash), PyTorch load, and ``obs_version`` alignment;
* Python/torch/numpy versions plus CUDA availability report;
* BalatroBot v1.5.2, Steamodded, Lovely Injector v0.10.0, BalatroFSD_HUD, and
  BalatroFSD_Exporter installed/version-manifest alignment;
* loopback TCP ports for BalatroBot JSON-RPC and the companion exporter receiver.

Outputs a human-readable table plus optional JSON (``--json-out PATH``).
Nonzero exit on any blocking failure unless ``--allow-blocking-failures`` is
passed (diagnostic mode). No secrets or environment values are emitted.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import ipaddress
import json
import math
import os
import platform
import socket
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
from balatro_fsd.training.obs_versions import OBS_VERSION_V11  # noqa: E402

PREFLIGHT_SCHEMA = "balatro_fsd.win11_preflight/1"
PREFLIGHT_PROFILES = ("dev", "standalone")
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_ASSET_NAME = "_native.pyd"
DEFAULT_EXPECTED_OBS_VERSION = OBS_VERSION_V11
DEFAULT_BALATROBOT_URL = "http://127.0.0.1:12346"
DEFAULT_EXPORTER_HOST = "127.0.0.1"
DEFAULT_EXPORTER_PORT = 47830

LOVELY_LOADER_DLL = "winmm.dll"
LOVELY_LOADER_DLL_ENV = "BALATRO_FSD_LOVELY_LOADER_DLL"
CONFLICTING_LOVELY_LOADER_DLLS = ("winmm.dll", "version.dll", "dinput8.dll")
DEFAULT_ANCHOR_MANIFEST = Path(__file__).resolve().with_name("steam_1_0_1_anchors.json")

PINNED_LOVELY_TAG = "v0.10.0"
PINNED_LOVELY_DLL_SHA256 = (
    "6f707d32ff022f155584340bfb19cd93205cb47234e8bec80ccfc747222dfea2"
)
PINNED_STEAMODDED_TAG = "26.1223.0"
PINNED_STEAMODDED_COMMIT = "980e5264ca22200bc219856d082e51656c1230be"
PINNED_BALATROBOT_TAG = "v1.5.2"
PINNED_BALATROBOT_COMMIT = "9052d76f14723293f6c6b2cecaa791a5c4ae68f3"
PINNED_BALATROBOT_VERSION = "1.5.2"
PINNED_TORCH_VERSION = "2.16.0"
PINNED_NUMPY_VERSION = "2.5.4"

FSD_MODS = (
    ("BalatroFSD_Exporter", "BalatroFSD_Exporter.json"),
    ("BalatroFSD_HUD", "BalatroFSD_HUD.json"),
)
S3_OPTIONAL_MOD = ("BalatroFSD_ActionDispatcher", "BalatroFSD_ActionDispatcher.json")


def _load_bootstrap_module():
    """Load the sibling bootstrap module without mutating sys.path."""
    path = Path(__file__).resolve().with_name("bootstrap_win11.py")
    name = "_win11_preflight_bootstrap"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load bootstrap module from {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_lovely_anchor_module():
    """Load the sibling lovely_anchor validator without mutating sys.path."""
    path = Path(__file__).resolve().with_name("lovely_anchor.py")
    name = "_win11_preflight_lovely_anchor"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load lovely_anchor module from {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_lovely_loader_dll_name(name: str) -> str:
    """Validate that a Lovely loader DLL override is a safe bare *.dll filename."""
    cleaned = str(name or "").strip()
    if not cleaned:
        raise ValueError("Lovely loader DLL name must not be empty")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or Path(cleaned).name != cleaned:
        raise ValueError(
            f"invalid Lovely loader DLL name {cleaned!r}: must be a bare filename without path separators"
        )
    if not cleaned.lower().endswith(".dll"):
        raise ValueError(
            f"invalid Lovely loader DLL name {cleaned!r}: filename must end with .dll"
        )
    return cleaned


def resolve_lovely_loader_dll(
    explicit: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Resolve the active Lovely loader DLL filename and its source (cli|env|default)."""
    if explicit is not None and str(explicit).strip():
        return validate_lovely_loader_dll_name(explicit), "cli"
    source_env = os.environ if env is None else env
    env_value = source_env.get(LOVELY_LOADER_DLL_ENV)
    if env_value is not None and str(env_value).strip():
        return validate_lovely_loader_dll_name(env_value), "env"
    return LOVELY_LOADER_DLL, "default"


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # pass | warn | fail | skip
    message: str
    blocking: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_blocking_failure(self) -> bool:
        return self.status == "fail" and self.blocking

    def as_dict(self, repo_root: Path | None = None) -> dict[str, Any]:
        payload = {
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "blocking": bool(self.blocking),
            "details": _sanitize_details(self.details, repo_root),
        }
        return payload


@dataclass
class PreflightConfig:
    repo_root: Path = DEFAULT_REPO_ROOT
    profile: str = "dev"
    native_path: Path | None = None
    native_sha256: str | None = None
    native_sums: Path | None = None
    manifest: Path | None = None
    checkpoint: Path | None = None
    checkpoint_sha256: str | None = None
    expected_obs_version: str | None = DEFAULT_EXPECTED_OBS_VERSION
    mods_dir: Path | None = None
    balatro_dir: Path | None = None
    balatrobot_host: str = "127.0.0.1"
    balatrobot_port: int = 12346
    exporter_host: str = DEFAULT_EXPORTER_HOST
    exporter_port: int = DEFAULT_EXPORTER_PORT
    port_timeout_s: float = 0.5
    require_cuda: bool = False
    include_runtime: bool = True
    include_mods: bool = True
    include_ports: bool = True
    allow_blocking_failures: bool = False
    json_out: Path | None = None
    pinned_lovely_dll_sha256: str = PINNED_LOVELY_DLL_SHA256
    lovely_loader_dll: str = LOVELY_LOADER_DLL
    lovely_loader_dll_source: str = ""
    balatro_main_lua: Path | None = None
    anchor_manifest: Path | None = None


def _sanitize_value(value: Any, repo_root: Path | None) -> Any:
    if isinstance(value, Path):
        return _display_path(value, repo_root)
    if isinstance(value, Mapping):
        return {
            str(key): _sanitize_value(item, repo_root)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item, repo_root) for item in value]
    return value


def _sanitize_details(details: Mapping[str, Any] | None, repo_root: Path | None) -> dict[str, Any]:
    if not details:
        return {}
    return {str(key): _sanitize_value(value, repo_root) for key, value in details.items()}


def _display_path(path: Path, repo_root: Path | None) -> str:
    try:
        target = path.resolve()
        root = (repo_root or DEFAULT_REPO_ROOT).resolve()
        return target.relative_to(root).as_posix()
    except (OSError, ValueError):
        return str(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256_hex(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(char in "0123456789abcdef" for char in value)


def _version_matches(actual: Any, expected: str) -> bool:
    text = str(actual or "").strip()
    return text == expected or text.split("+", 1)[0] == expected


def _read_strict_sums_file(path: Path, asset_name: str) -> str:
    """Read a checksum file byte-strictly (no universal newline translation)."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"unable to read checksum file: {exc}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("checksum file is not valid UTF-8") from exc
    bootstrap = _load_bootstrap_module()
    return bootstrap.parse_sha256sums_text(text, asset_name)


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError("manifest file not found") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"manifest is unreadable/invalid JSON: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError("manifest must be a JSON object")
    out: dict[str, Any] = {}
    for key in ("native_sha256", "checkpoint_sha256"):
        value = raw.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not _is_sha256_hex(value):
            raise ValueError(f"manifest {key} must be a 64-char lowercase SHA-256")
        out[key] = value
    obs_version = raw.get("obs_version")
    if obs_version is not None:
        if not isinstance(obs_version, str) or not obs_version.strip():
            raise ValueError("manifest obs_version must be a non-empty string")
        out["obs_version"] = obs_version.strip()
    return out


def _default_native_path(repo_root: Path) -> Path:
    native_dir = repo_root / "src" / "balatro_fsd"
    preferred = native_dir / NATIVE_ASSET_NAME
    if preferred.exists():
        return preferred
    for suffix in (".abi3.so", ".so"):
        candidate = native_dir / f"_native{suffix}"
        if candidate.exists():
            return candidate
    return preferred


def _discover_checksum_file(repo_root: Path, native_path: Path) -> tuple[Path | None, str]:
    candidates = [
        repo_root / "SHA256SUMS.txt",
        native_path.parent / "SHA256SUMS.txt",
        native_path.with_name(native_path.name + ".sha256"),
        repo_root / "artifacts" / "SHA256SUMS.txt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate, "auto-sha256sums"
    return None, ""


def default_native_importer(path: Path) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    module = importlib.import_module("balatro_fsd._native")
    module_file = Path(str(getattr(module, "__file__", ""))).resolve()
    if os.path.normcase(str(module_file)) != os.path.normcase(str(path.resolve())):
        raise RuntimeError(
            f"imported _native from {module_file.name}, expected {path.name}"
        )
    return {
        "module": "balatro_fsd._native",
        "file": module_file.name,
        "version": str(getattr(module, "__version__", "") or ""),
        "hybrid_obs_dim": int(module.hybrid_obs_dim()),
    }


def default_checkpoint_loader(path: Path) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

    policy = TokenTransformerPolicy(path, device="cpu", use_ema=True)
    return {
        "obs_version": str(policy.obs_version),
        "weights": "ema" if getattr(policy, "used_ema", False) else "weights",
        "policy_head_mode": str(getattr(policy, "policy_head_mode", "")),
        "enable_subset_scorer": bool(getattr(policy, "enable_subset_scorer", False)),
    }


def default_runtime_probe() -> dict[str, Any]:
    info: dict[str, Any] = {"python_version": platform.python_version()}
    for module_name in ("torch", "numpy"):
        entry: dict[str, Any] = {
            "module": module_name,
            "import_ok": False,
            "version": None,
            "error": None,
        }
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - report import failure
            entry["error"] = f"{type(exc).__name__}: {exc}"
        else:
            entry["import_ok"] = True
            entry["version"] = str(getattr(module, "__version__", "") or "")
            if module_name == "torch":
                try:
                    cuda_available = bool(module.cuda.is_available())
                except Exception as exc:  # noqa: BLE001
                    cuda_available = False
                    entry["cuda_error"] = f"{type(exc).__name__}: {exc}"
                entry["cuda_available"] = cuda_available
                entry["cuda_version"] = str(getattr(module.version, "cuda", "") or "")
                if cuda_available:
                    try:
                        entry["cuda_device_count"] = int(module.cuda.device_count())
                    except Exception:  # noqa: BLE001
                        entry["cuda_device_count"] = 0
                else:
                    entry["cuda_device_count"] = 0
        info[module_name] = entry
    try:
        info["balatrobot_package_version"] = importlib.metadata.version("balatrobot")
    except importlib.metadata.PackageNotFoundError:
        info["balatrobot_package_version"] = None
    except Exception as exc:  # noqa: BLE001
        info["balatrobot_package_version"] = None
        info["balatrobot_package_error"] = f"{type(exc).__name__}: {exc}"
    return info


def check_native(
    config: PreflightConfig,
    manifest: Mapping[str, Any],
    *,
    native_importer: Callable[[Path], Mapping[str, Any] | None] | None = None,
) -> list[CheckResult]:
    path = config.native_path or _default_native_path(config.repo_root)
    asset_name = path.name or NATIVE_ASSET_NAME
    checks: list[CheckResult] = []
    expected: str | None = None
    hash_source = ""

    def _fail_sha(message: str, details: dict[str, Any] | None = None) -> list[CheckResult]:
        checks.append(
            CheckResult(
                "native_sha256",
                "fail",
                message,
                blocking=True,
                details={"path": path, **(details or {})},
            )
        )
        checks.append(
            CheckResult(
                "native_import",
                "skip",
                "not imported because native SHA-256 verification failed",
            )
        )
        return checks

    if not path.is_file():
        return _fail_sha("missing native extension")
    try:
        actual = _sha256_file(path)
    except OSError as exc:
        return _fail_sha(f"unable to hash native extension: {exc}")

    if config.native_sha256 is not None:
        if not _is_sha256_hex(config.native_sha256):
            return _fail_sha("invalid --native-sha256 (expected 64 lowercase hex chars)")
        expected = config.native_sha256
        hash_source = "explicit"
    elif manifest.get("native_sha256") is not None:
        expected = str(manifest["native_sha256"])
        hash_source = "manifest"
    else:
        sums_path = config.native_sums
        if sums_path is None:
            sums_path, hash_source = _discover_checksum_file(config.repo_root, path)
        if sums_path is None:
            return _fail_sha(
                "no native checksum source (use --native-sums, --native-sha256, or --manifest)"
            )
        if not sums_path.is_file():
            return _fail_sha(
                "native checksum file not found",
                {"checksum_path": sums_path},
            )
        try:
            expected = _read_strict_sums_file(sums_path, asset_name)
        except ValueError as exc:
            return _fail_sha(
                f"invalid native checksum file: {exc}",
                {"checksum_path": sums_path},
            )
        if not hash_source:
            hash_source = "sha256sums"

    assert expected is not None
    if actual != expected:
        return _fail_sha(
            "native SHA-256 mismatch",
            {"expected_sha256": expected, "actual_sha256": actual, "source": hash_source},
        )
    checks.append(
        CheckResult(
            "native_sha256",
            "pass",
            f"{asset_name} SHA-256 verified",
            details={
                "path": path,
                "sha256": actual,
                "source": hash_source,
            },
        )
    )

    importer = native_importer or default_native_importer
    try:
        info = importer(path) or {}
        if not isinstance(info, Mapping):
            raise TypeError("native importer must return a mapping")
    except Exception as exc:  # noqa: BLE001
        checks.append(
            CheckResult(
                "native_import",
                "fail",
                f"native import failed: {type(exc).__name__}: {exc}",
                blocking=True,
                details={"path": path},
            )
        )
    else:
        checks.append(
            CheckResult(
                "native_import",
                "pass",
                "native extension imported",
                details=dict(info),
            )
        )
    return checks


def _latest_checkpoint(repo_root: Path) -> Path | None:
    artifacts = repo_root / "artifacts"
    if not artifacts.is_dir():
        return None
    candidates = [
        path
        for path in artifacts.glob("*.pt")
        if path.is_file() and not path.name.endswith(".part")
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item.stat().st_mtime, item.name))


def _normalize_obs_version_soft(value: str) -> str:
    try:
        from balatro_fsd.training.obs_versions import normalize_obs_version

        return normalize_obs_version(value)
    except Exception:  # noqa: BLE001 - offline metadata check fallback
        return str(value).strip().lower()


def check_checkpoint(
    config: PreflightConfig,
    manifest: Mapping[str, Any],
    *,
    checkpoint_loader: Callable[[Path], Mapping[str, Any] | None] | None = None,
) -> list[CheckResult]:
    path = config.checkpoint or _latest_checkpoint(config.repo_root)
    checks: list[CheckResult] = []

    def _fail_sha(message: str, details: dict[str, Any] | None = None) -> list[CheckResult]:
        checks.append(
            CheckResult(
                "checkpoint_sha256",
                "fail",
                message,
                blocking=True,
                details={"path": path, **(details or {})},
            )
        )
        checks.append(
            CheckResult(
                "checkpoint_load",
                "skip",
                "not loaded because checkpoint SHA-256 verification failed",
            )
        )
        return checks

    if path is None:
        return _fail_sha("no checkpoint provided and none found under artifacts/")
    if not path.is_file():
        return _fail_sha("checkpoint file not found")
    try:
        actual = _sha256_file(path)
    except OSError as exc:
        return _fail_sha(f"unable to hash checkpoint: {exc}")

    expected: str | None = None
    hash_source = ""
    if config.checkpoint_sha256 is not None:
        if not _is_sha256_hex(config.checkpoint_sha256):
            return _fail_sha("invalid --checkpoint-sha256 (expected 64 lowercase hex chars)")
        expected = config.checkpoint_sha256
        hash_source = "explicit"
    elif manifest.get("checkpoint_sha256") is not None:
        expected = str(manifest["checkpoint_sha256"])
        hash_source = "manifest"
    else:
        sidecar = path.with_name(path.name + ".sha256")
        if not sidecar.is_file():
            return _fail_sha(
                "missing checkpoint companion .sha256 (or use --checkpoint-sha256/--manifest)",
                {"sidecar": sidecar},
            )
        try:
            expected = _read_strict_sums_file(sidecar, path.name)
        except ValueError as exc:
            return _fail_sha(
                f"invalid checkpoint companion .sha256: {exc}",
                {"sidecar": sidecar},
            )
        hash_source = "sidecar"

    assert expected is not None
    if actual != expected:
        return _fail_sha(
            "checkpoint SHA-256 mismatch",
            {"expected_sha256": expected, "actual_sha256": actual, "source": hash_source},
        )
    checks.append(
        CheckResult(
            "checkpoint_sha256",
            "pass",
            f"{path.name} SHA-256 verified",
            details={"path": path, "sha256": actual, "source": hash_source},
        )
    )

    loader = checkpoint_loader or default_checkpoint_loader
    try:
        info = loader(path) or {}
        if not isinstance(info, Mapping):
            raise TypeError("checkpoint loader must return a mapping")
        obs_version = info.get("obs_version")
        if not isinstance(obs_version, str) or not obs_version.strip():
            raise ValueError("checkpoint loader did not report obs_version")
        obs_version = obs_version.strip()
    except Exception as exc:  # noqa: BLE001
        checks.append(
            CheckResult(
                "checkpoint_load",
                "fail",
                f"checkpoint load failed: {type(exc).__name__}: {exc}",
                blocking=True,
                details={"path": path},
            )
        )
        checks.append(
            CheckResult(
                "checkpoint_obs_version",
                "skip",
                "not checked because checkpoint load failed",
            )
        )
        return checks

    load_details = dict(info)
    load_details["obs_version"] = obs_version
    checks.append(
        CheckResult(
            "checkpoint_load",
            "pass",
            f"checkpoint loaded (obs_version={obs_version})",
            details=load_details,
        )
    )
    expected_obs = config.expected_obs_version
    if (expected_obs is None or not str(expected_obs).strip()) and manifest.get(
        "obs_version"
    ):
        expected_obs = str(manifest["obs_version"])
    if expected_obs is None or not str(expected_obs).strip():
        checks.append(
            CheckResult(
                "checkpoint_obs_version",
                "pass",
                f"obs_version={obs_version} (no expected pin specified)",
                details={"obs_version": obs_version},
            )
        )
        return checks
    expected_norm = _normalize_obs_version_soft(str(expected_obs))
    actual_norm = _normalize_obs_version_soft(obs_version)
    if actual_norm != expected_norm:
        checks.append(
            CheckResult(
                "checkpoint_obs_version",
                "fail",
                f"obs_version mismatch: expected {expected_obs}, got {obs_version}",
                blocking=True,
                details={
                    "expected_obs_version": str(expected_obs),
                    "observed_obs_version": obs_version,
                },
            )
        )
    else:
        checks.append(
            CheckResult(
                "checkpoint_obs_version",
                "pass",
                f"obs_version matches {expected_obs}",
                details={"obs_version": obs_version},
            )
        )
    return checks


def check_runtime(
    config: PreflightConfig,
    *,
    runtime_probe: Callable[[], Mapping[str, Any]] | None = None,
) -> list[CheckResult]:
    probe = runtime_probe or default_runtime_probe
    try:
        info = dict(probe() or {})
    except Exception as exc:  # noqa: BLE001
        return [
            CheckResult(
                "runtime_torch",
                "fail",
                f"runtime probe failed: {type(exc).__name__}: {exc}",
                blocking=True,
            ),
            CheckResult("runtime_numpy", "skip", "runtime probe unavailable"),
            CheckResult("runtime_cuda", "skip", "runtime probe unavailable"),
        ]
    checks: list[CheckResult] = []
    python_version = str(info.get("python_version") or platform.python_version())
    checks.append(
        CheckResult(
            "runtime_python",
            "pass",
            f"Python {python_version}",
            details={"version": python_version},
        )
    )

    for module_name, pinned, check_name in (
        ("torch", PINNED_TORCH_VERSION, "runtime_torch"),
        ("numpy", PINNED_NUMPY_VERSION, "runtime_numpy"),
    ):
        entry = info.get(module_name)
        if not isinstance(entry, Mapping):
            entry = {"import_ok": False, "error": "module probe missing"}
        version = str(entry.get("version") or "")
        if not entry.get("import_ok"):
            checks.append(
                CheckResult(
                    check_name,
                    "fail",
                    f"{module_name} import failed: {entry.get('error') or 'unknown error'}",
                    blocking=True,
                    details={"version": version or None, "expected": pinned},
                )
            )
            continue
        details: dict[str, Any] = {"version": version, "expected": pinned}
        if module_name == "torch":
            details["cuda_available"] = bool(entry.get("cuda_available", False))
            details["cuda_version"] = str(entry.get("cuda_version") or "")
            details["cuda_device_count"] = int(entry.get("cuda_device_count") or 0)
        if _version_matches(version, pinned):
            checks.append(
                CheckResult(
                    check_name,
                    "pass",
                    f"{module_name} {version} (pinned {pinned})",
                    details=details,
                )
            )
        else:
            checks.append(
                CheckResult(
                    check_name,
                    "warn",
                    f"{module_name} {version or 'unknown'} differs from pinned {pinned}",
                    details=details,
                )
            )

    torch_entry = info.get("torch")
    if not isinstance(torch_entry, Mapping) or not torch_entry.get("import_ok"):
        checks.append(
            CheckResult("runtime_cuda", "skip", "torch unavailable; CUDA status unknown")
        )
    else:
        cuda_available = bool(torch_entry.get("cuda_available", False))
        cuda_version = str(torch_entry.get("cuda_version") or "")
        cuda_details = {
            "cuda_available": cuda_available,
            "cuda_version": cuda_version,
            "cuda_device_count": int(torch_entry.get("cuda_device_count") or 0),
        }
        if cuda_available:
            checks.append(
                CheckResult(
                    "runtime_cuda",
                    "pass",
                    f"CUDA available (torch CUDA {cuda_version or 'unknown'})",
                    details=cuda_details,
                )
            )
        elif config.require_cuda:
            checks.append(
                CheckResult(
                    "runtime_cuda",
                    "fail",
                    "CUDA unavailable (--require-cuda set)",
                    blocking=True,
                    details=cuda_details,
                )
            )
        else:
            checks.append(
                CheckResult(
                    "runtime_cuda",
                    "warn",
                    "CUDA unavailable; CPU inference is permitted",
                    details=cuda_details,
                )
            )

    package_version = info.get("balatrobot_package_version")
    if config.profile == "standalone":
        checks.append(
            CheckResult(
                "runtime_balatrobot_package",
                "skip",
                "skipped in standalone profile (balatrobot package not required)",
                details={"profile": config.profile},
            )
        )
    elif package_version is None:
        checks.append(
            CheckResult(
                "runtime_balatrobot_package",
                "warn",
                "balatrobot package not installed in this interpreter "
                "(server is expected to run via pinned uvx balatrobot==1.5.2)",
                details={"expected": PINNED_BALATROBOT_VERSION},
            )
        )
    elif str(package_version) != PINNED_BALATROBOT_VERSION:
        checks.append(
            CheckResult(
                "runtime_balatrobot_package",
                "fail",
                f"balatrobot package version mismatch: expected "
                f"{PINNED_BALATROBOT_VERSION}, got {package_version}",
                blocking=True,
                details={"installed": str(package_version), "expected": PINNED_BALATROBOT_VERSION},
            )
        )
    else:
        checks.append(
            CheckResult(
                "runtime_balatrobot_package",
                "pass",
                f"balatrobot {package_version}",
                details={"installed": str(package_version), "expected": PINNED_BALATROBOT_VERSION},
            )
        )
    return checks


def _resolve_mods_dir(config: PreflightConfig) -> Path | None:
    if config.mods_dir is not None:
        return Path(config.mods_dir)
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "Balatro" / "Mods"
    return None


def _read_json_mapping(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("manifest must be a JSON object")
    return dict(raw)


def _find_steamodded_dir(mods_dir: Path) -> Path | None:
    direct = mods_dir / "smods"
    if direct.is_dir():
        return direct
    if not mods_dir.is_dir():
        return None
    try:
        children = sorted(mods_dir.iterdir(), key=lambda item: item.name.lower())
    except OSError:
        return None
    for child in children:
        if not child.is_dir():
            continue
        if (child / "smods.lua").is_file():
            return child
        if child.name.lower().startswith(("smods", "steamodded")):
            try:
                if any(
                    entry.is_file() and entry.suffix.lower() in {".lua", ".json"}
                    for entry in child.iterdir()
                ):
                    return child
            except OSError:
                continue
    return None


def _detect_steam_libraries() -> list[Path]:
    steam_roots: list[Path] = []
    if sys.platform == "win32":
        try:
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
                value, _kind = winreg.QueryValueEx(key, "SteamPath")
                if value:
                    steam_roots.append(Path(str(value)))
        except Exception:  # noqa: BLE001 - optional Windows registry probe
            pass
        default_root = Path(r"C:\Program Files (x86)\Steam")
        if default_root not in steam_roots:
            steam_roots.append(default_root)
    libraries: list[Path] = []
    for root in steam_roots:
        libraries.append(root)
        vdf = root / "steamapps" / "libraryfolders.vdf"
        if not vdf.is_file():
            continue
        try:
            text = vdf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for quoted in _iter_vdf_library_paths(text):
            candidate = Path(quoted)
            if candidate not in libraries:
                libraries.append(candidate)
    return libraries


def _iter_vdf_library_paths(text: str) -> list[str]:
    import re

    found: list[str] = []
    for pattern in (
        r'"path"\s+"([^"]+)"',
        r'"\d+"\s+"([A-Za-z]:\\\\[^"]+)"',
    ):
        for match in re.finditer(pattern, text):
            value = match.group(1).replace("\\\\", "\\")
            if value and value not in found:
                found.append(value)
    return found


def detect_balatro_dir() -> Path | None:
    for library in _detect_steam_libraries():
        for suffix in (
            Path("steamapps") / "common" / "Balatro",
            Path("common") / "Balatro",
        ):
            candidate = library / suffix
            if candidate.is_dir():
                return candidate
    return None


def _find_conflicting_loader_dlls(balatro_dir: Path, active_dll: str) -> list[str]:
    active_lower = active_dll.lower()
    conflicts: list[str] = []
    for candidate in CONFLICTING_LOVELY_LOADER_DLLS:
        if candidate.lower() == active_lower:
            continue
        if (balatro_dir / candidate).is_file():
            conflicts.append(candidate)
    return conflicts


def _effective_loader_source(config: PreflightConfig, loader_dll: str) -> str:
    if config.lovely_loader_dll_source:
        return str(config.lovely_loader_dll_source)
    return "override" if loader_dll.lower() != LOVELY_LOADER_DLL.lower() else "default"


def _check_lovely(config: PreflightConfig, balatro_dir: Path | None) -> CheckResult:
    try:
        loader_dll = validate_lovely_loader_dll_name(config.lovely_loader_dll)
    except ValueError as exc:
        return CheckResult(
            "lovely_injector",
            "fail",
            f"invalid Lovely loader DLL override: {exc}",
            blocking=True,
            details={
                "loader_dll": config.lovely_loader_dll,
                "remediation": (
                    f"pass --lovely-loader-dll {LOVELY_LOADER_DLL} or unset {LOVELY_LOADER_DLL_ENV}"
                ),
            },
        )
    loader_source = _effective_loader_source(config, loader_dll)
    if balatro_dir is None or not balatro_dir.is_dir():
        return CheckResult(
            "lovely_injector",
            "fail",
            f"Balatro install directory not found; cannot verify {loader_dll}",
            blocking=True,
            details={
                "expected_tag": PINNED_LOVELY_TAG,
                "loader_dll": loader_dll,
                "loader_source": loader_source,
                "remediation": "pass --balatro-dir <path> or set BALATRO_DIR",
            },
        )
    loader_path = balatro_dir / loader_dll
    if not loader_path.is_file():
        conflicts = _find_conflicting_loader_dlls(balatro_dir, loader_dll)
        remediation = (
            f"run scripts\\win11\\install.ps1 -LovelyLoaderDll {loader_dll} "
            f"(or override via --lovely-loader-dll / {LOVELY_LOADER_DLL_ENV})"
        )
        message = f"Lovely Injector {loader_dll} not installed"
        if conflicts:
            joined = ", ".join(conflicts)
            message = f"{message} (found other loader DLL: {joined})"
            remediation = (
                f"found {joined} instead of {loader_dll}; pass --lovely-loader-dll "
                f"{conflicts[0]} or set {LOVELY_LOADER_DLL_ENV}={conflicts[0]}, "
                f"or reinstall {loader_dll} via install.ps1 -LovelyLoaderDll {loader_dll}"
            )
        return CheckResult(
            "lovely_injector",
            "fail",
            message,
            blocking=True,
            details={
                "path": loader_path,
                "loader_dll": loader_dll,
                "loader_source": loader_source,
                "other_loader_dlls": conflicts,
                "expected_tag": PINNED_LOVELY_TAG,
                "remediation": remediation,
            },
        )
    try:
        digest = _sha256_file(loader_path)
    except OSError as exc:
        return CheckResult(
            "lovely_injector",
            "fail",
            f"unable to hash {loader_dll}: {exc}",
            blocking=True,
            details={
                "path": loader_path,
                "loader_dll": loader_dll,
                "loader_source": loader_source,
                "remediation": f"close Balatro and check read permissions on {loader_dll}",
            },
        )
    expected = config.pinned_lovely_dll_sha256
    if digest != expected:
        return CheckResult(
            "lovely_injector",
            "fail",
            f"{loader_dll} SHA-256 does not match pinned Lovely {PINNED_LOVELY_TAG}",
            blocking=True,
            details={
                "path": loader_path,
                "loader_dll": loader_dll,
                "loader_source": loader_source,
                "expected_sha256": expected,
                "actual_sha256": digest,
                "expected_tag": PINNED_LOVELY_TAG,
                "remediation": (
                    f"re-run scripts\\win11\\install.ps1 -ReplaceLovely "
                    f"-LovelyLoaderDll {loader_dll} to back up and replace it"
                ),
            },
        )
    return CheckResult(
        "lovely_injector",
        "pass",
        f"Lovely Injector {PINNED_LOVELY_TAG} {loader_dll} verified",
        details={
            "path": loader_path,
            "loader_dll": loader_dll,
            "loader_source": loader_source,
            "sha256": digest,
            "version": PINNED_LOVELY_TAG,
        },
    )


def _check_lovely_diagnostics(
    config: PreflightConfig, balatro_dir: Path | None
) -> list[CheckResult]:
    diagnostics: list[CheckResult] = []
    try:
        loader_dll = validate_lovely_loader_dll_name(config.lovely_loader_dll)
    except ValueError:
        return diagnostics
    loader_source = _effective_loader_source(config, loader_dll)
    if loader_dll.lower() != LOVELY_LOADER_DLL.lower():
        diagnostics.append(
            CheckResult(
                "lovely_loader_override",
                "warn",
                f"non-default Lovely loader DLL override active: {loader_dll} "
                f"(source={loader_source}, default={LOVELY_LOADER_DLL})",
                details={
                    "loader_dll": loader_dll,
                    "loader_source": loader_source,
                    "default_loader_dll": LOVELY_LOADER_DLL,
                    "remediation": (
                        f"ensure {LOVELY_LOADER_DLL_ENV}={loader_dll} or "
                        f"-LovelyLoaderDll {loader_dll} is used consistently across install/preflight"
                    ),
                },
            )
        )
    if balatro_dir is not None and balatro_dir.is_dir():
        conflicts = _find_conflicting_loader_dlls(balatro_dir, loader_dll)
        if conflicts:
            joined = ", ".join(conflicts)
            diagnostics.append(
                CheckResult(
                    "lovely_loader_conflict",
                    "warn",
                    f"conflicting proxy loader DLL(s) present alongside {loader_dll}: {joined}",
                    details={
                        "active_loader_dll": loader_dll,
                        "conflicting_dlls": conflicts,
                        "remediation": (
                            f"remove duplicate loader DLL(s) ({joined}) from the Balatro folder "
                            "to avoid double-injection or hook conflicts"
                        ),
                    },
                )
            )
    return diagnostics


def _check_lovely_anchors(config: PreflightConfig) -> list[CheckResult]:
    anchors_path = config.anchor_manifest or DEFAULT_ANCHOR_MANIFEST
    try:
        anchor_mod = _load_lovely_anchor_module()
    except Exception as exc:  # noqa: BLE001
        return [
            CheckResult(
                "lovely_anchor_manifests",
                "fail",
                f"unable to load lovely_anchor validator: {type(exc).__name__}: {exc}",
                blocking=True,
                details={"anchors_path": anchors_path},
            )
        ]

    checks: list[CheckResult] = []
    manifest_res = anchor_mod.validate_all_manifests(
        repo_root=config.repo_root,
        anchors_path=anchors_path,
    )
    if manifest_res.ok:
        checks.append(
            CheckResult(
                "lovely_anchor_manifests",
                "pass",
                f"lovely.toml manifests match Steam {manifest_res.target_version} anchor spec",
                details=manifest_res.details,
            )
        )
    else:
        first_err = manifest_res.errors[0].message if manifest_res.errors else "invalid anchor manifest"
        checks.append(
            CheckResult(
                "lovely_anchor_manifests",
                "fail",
                f"lovely anchor manifest validation failed: {first_err}",
                blocking=True,
                details=manifest_res.as_dict(),
            )
        )

    if config.balatro_main_lua is None:
        checks.append(
            CheckResult(
                "lovely_main_lua_anchors",
                "skip",
                "live main.lua not supplied (pass --balatro-main-lua to verify Steam 1.0.1 anchors)",
                details={"anchors_path": anchors_path},
            )
        )
        return checks

    main_res = anchor_mod.validate_main_lua_path(
        config.balatro_main_lua,
        anchors_path=anchors_path,
    )
    if main_res.ok:
        checks.append(
            CheckResult(
                "lovely_main_lua_anchors",
                "pass",
                f"Balatro {main_res.target_file} anchors verified for {main_res.target_version}",
                details=main_res.details,
            )
        )
    else:
        first_err = main_res.errors[0].message if main_res.errors else "anchor mismatch"
        checks.append(
            CheckResult(
                "lovely_main_lua_anchors",
                "fail",
                f"Steam {main_res.target_version} anchor validation failed: {first_err}",
                blocking=True,
                details=main_res.as_dict(),
            )
        )
    return checks


def _check_steamodded(mods_dir: Path) -> CheckResult:
    smods_dir = _find_steamodded_dir(mods_dir)
    if smods_dir is None:
        return CheckResult(
            "steamodded",
            "fail",
            "Steamodded (smods) directory not found",
            blocking=True,
            details={"expected_version": PINNED_STEAMODDED_TAG},
        )
    manifest_path = smods_dir / "manifest.json"
    version_lua = smods_dir / "version.lua"
    manifest_version: str | None = None
    manifest_error: str | None = None
    if manifest_path.is_file():
        try:
            manifest = _read_json_mapping(manifest_path)
            if manifest.get("version") is not None:
                manifest_version = str(manifest["version"])
        except Exception as exc:  # noqa: BLE001
            manifest_error = f"{type(exc).__name__}: {exc}"
    version_lua_text = ""
    if version_lua.is_file():
        try:
            version_lua_text = version_lua.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            manifest_error = manifest_error or f"version.lua unreadable: {exc}"
    lua_declares = PINNED_STEAMODDED_TAG in version_lua_text
    manifest_declares = (
        manifest_version is not None and PINNED_STEAMODDED_TAG in manifest_version
    )
    if manifest_error is not None and manifest_version is None and not lua_declares:
        return CheckResult(
            "steamodded",
            "fail",
            f"Steamodded manifest unreadable: {manifest_error}",
            blocking=True,
            details={"path": smods_dir},
        )
    if manifest_version is not None and not manifest_declares:
        return CheckResult(
            "steamodded",
            "fail",
            f"Steamodded version mismatch: expected {PINNED_STEAMODDED_TAG}, "
            f"got {manifest_version}",
            blocking=True,
            details={
                "path": smods_dir,
                "expected_version": PINNED_STEAMODDED_TAG,
                "installed_version": manifest_version,
            },
        )
    if manifest_declares or lua_declares:
        return CheckResult(
            "steamodded",
            "pass",
            f"Steamodded {PINNED_STEAMODDED_TAG} verified",
            details={
                "path": smods_dir,
                "version": PINNED_STEAMODDED_TAG,
                "commit": PINNED_STEAMODDED_COMMIT,
            },
        )
    return CheckResult(
        "steamodded",
        "fail",
        f"Steamodded version {PINNED_STEAMODDED_TAG} marker not found",
        blocking=True,
        details={
            "path": smods_dir,
            "expected_version": PINNED_STEAMODDED_TAG,
            "installed_version": manifest_version,
            "manifest_error": manifest_error,
        },
    )


def _check_balatrobot_mod(mods_dir: Path) -> CheckResult:
    mod_dir = mods_dir / "balatrobot"
    lua_path = mod_dir / "balatrobot.lua"
    marker_path = mod_dir / "fsd_pinned_commit.txt"
    if not lua_path.is_file():
        return CheckResult(
            "balatrobot_mod",
            "fail",
            "BalatroBot mod (balatrobot.lua) not installed",
            blocking=True,
            details={"path": lua_path, "expected_tag": PINNED_BALATROBOT_TAG},
        )
    if not marker_path.is_file():
        return CheckResult(
            "balatrobot_mod",
            "fail",
            "BalatroBot pinned commit marker missing",
            blocking=True,
            details={"path": marker_path, "expected_tag": PINNED_BALATROBOT_TAG},
        )
    try:
        marker = marker_path.read_text(encoding="utf-8").strip().lower()
    except (OSError, UnicodeDecodeError) as exc:
        return CheckResult(
            "balatrobot_mod",
            "fail",
            f"unable to read BalatroBot pinned commit marker: {exc}",
            blocking=True,
            details={"path": marker_path},
        )
    if marker != PINNED_BALATROBOT_COMMIT:
        return CheckResult(
            "balatrobot_mod",
            "fail",
            f"BalatroBot pinned commit mismatch: expected {PINNED_BALATROBOT_COMMIT}",
            blocking=True,
            details={
                "path": marker_path,
                "expected_tag": PINNED_BALATROBOT_TAG,
                "expected_commit": PINNED_BALATROBOT_COMMIT,
                "installed_commit": marker,
            },
        )
    return CheckResult(
        "balatrobot_mod",
        "pass",
        f"BalatroBot mod {PINNED_BALATROBOT_TAG} pinned commit verified",
        details={
            "path": mod_dir,
            "version": PINNED_BALATROBOT_TAG,
            "commit": PINNED_BALATROBOT_COMMIT,
        },
    )


def _check_fsd_mod(
    mods_dir: Path,
    repo_root: Path,
    folder: str,
    manifest_name: str,
) -> CheckResult:
    check_name = f"mod_{folder.lower()}"
    source_manifest = repo_root / "mods" / folder / manifest_name
    if not source_manifest.is_file():
        return CheckResult(
            check_name,
            "fail",
            f"repository mod manifest missing: mods/{folder}/{manifest_name}",
            blocking=True,
        )
    try:
        expected = _read_json_mapping(source_manifest)
        expected_id = str(expected.get("id") or "")
        expected_version = str(expected.get("version") or "")
        main_file = str(expected.get("main_file") or "")
        if not expected_id or not expected_version or not main_file:
            raise ValueError("source manifest missing id/version/main_file")
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            check_name,
            "fail",
            f"repository mod manifest invalid: {type(exc).__name__}: {exc}",
            blocking=True,
        )
    installed_dir = mods_dir / folder
    installed_manifest = installed_dir / manifest_name
    if not installed_manifest.is_file():
        return CheckResult(
            check_name,
            "fail",
            f"{folder} is not installed",
            blocking=True,
            details={
                "path": installed_dir,
                "expected_id": expected_id,
                "expected_version": expected_version,
            },
        )
    try:
        installed = _read_json_mapping(installed_manifest)
        installed_id = str(installed.get("id") or "")
        installed_version = str(installed.get("version") or "")
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            check_name,
            "fail",
            f"{folder} installed manifest unreadable: {type(exc).__name__}: {exc}",
            blocking=True,
            details={"path": installed_manifest},
        )
    if installed_id != expected_id or installed_version != expected_version:
        return CheckResult(
            check_name,
            "fail",
            f"{folder} manifest mismatch: expected {expected_id}@{expected_version}, "
            f"got {installed_id}@{installed_version}",
            blocking=True,
            details={
                "path": installed_dir,
                "expected_id": expected_id,
                "expected_version": expected_version,
                "installed_id": installed_id,
                "installed_version": installed_version,
            },
        )
    if not (installed_dir / main_file).is_file():
        return CheckResult(
            check_name,
            "fail",
            f"{folder} main file missing: {main_file}",
            blocking=True,
            details={"path": installed_dir, "main_file": main_file},
        )
    return CheckResult(
        check_name,
        "pass",
        f"{folder} {expected_version} manifest verified",
        details={
            "path": installed_dir,
            "id": installed_id,
            "version": installed_version,
        },
    )


def check_mods(
    config: PreflightConfig,
    *,
    balatro_dir_finder: Callable[[], Path | None] | None = None,
) -> list[CheckResult]:
    mods_dir = _resolve_mods_dir(config)
    if mods_dir is None or not mods_dir.is_dir():
        return [
            CheckResult(
                "mods_directory",
                "fail",
                "Balatro Mods directory not found (set APPDATA or --mods-dir)",
                blocking=True,
                details={"mods_dir": mods_dir},
            )
        ]
    balatro_dir = config.balatro_dir
    if balatro_dir is None:
        env_dir = os.environ.get("BALATRO_DIR")
        if env_dir:
            balatro_dir = Path(env_dir)
        elif balatro_dir_finder is not None:
            balatro_dir = balatro_dir_finder()
        else:
            balatro_dir = detect_balatro_dir()
    checks = [
        CheckResult(
            "mods_directory",
            "pass",
            "Balatro Mods directory found",
            details={"mods_dir": mods_dir},
        ),
    ]
    if config.profile == "standalone":
        checks.append(
            CheckResult(
                "balatrobot_mod",
                "skip",
                "skipped in standalone profile (BalatroBot not required)",
                details={"profile": config.profile},
            )
        )
        checks.append(
            CheckResult(
                "steamodded",
                "skip",
                "skipped in standalone profile (Steamodded not required)",
                details={"profile": config.profile},
            )
        )
    else:
        checks.append(_check_balatrobot_mod(mods_dir))
        checks.append(_check_steamodded(mods_dir))
    checks.append(_check_lovely(config, balatro_dir))
    checks.extend(_check_lovely_diagnostics(config, balatro_dir))
    for folder, manifest_name in FSD_MODS:
        checks.append(_check_fsd_mod(mods_dir, config.repo_root, folder, manifest_name))
    checks.append(_check_s3_action_dispatcher(mods_dir, config.repo_root))
    if config.profile == "standalone" or config.balatro_main_lua is not None:
        checks.extend(_check_lovely_anchors(config))
    return checks


def _check_s3_action_dispatcher(mods_dir: Path, repo_root: Path) -> CheckResult:
    """Optional S3 check for BalatroFSD_ActionDispatcher (preserves S2 exporter contract)."""
    folder, manifest_name = S3_OPTIONAL_MOD
    installed_dir = mods_dir / folder
    if not installed_dir.exists():
        return CheckResult(
            "fsd_mod_balatrofsd_actiondispatcher",
            "skip",
            f"optional S3 mod {folder} not installed",
            details={"folder": folder, "manifest": manifest_name},
        )
    res = _check_fsd_mod(mods_dir, repo_root, folder, manifest_name)
    if res.status == "fail":
        return CheckResult(
            res.name,
            "warn",
            f"optional S3 mod check warning: {res.message}",
            details=res.details,
        )
    return res


def _tcp_connect_probe(host: str, port: int, timeout_s: float) -> tuple[bool, str | None]:
    try:
        socket.create_connection((host, port), timeout=timeout_s).close()
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def _tcp_bind_probe(host: str, port: int, timeout_s: float) -> tuple[bool, str | None]:
    del timeout_s
    try:
        infos = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
        )
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc}"
    last_error: str | None = "no address candidates"
    for family, socktype, proto, _canon, sockaddr in infos:
        sock = socket.socket(family, socktype, proto)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                except OSError:
                    pass
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(sockaddr)
        except OSError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            continue
        else:
            return True, None
        finally:
            sock.close()
    return False, last_error


def check_ports(config: PreflightConfig) -> list[CheckResult]:
    checks: list[CheckResult] = []
    timeout_s = max(0.05, float(config.port_timeout_s))
    if config.profile == "standalone":
        checks.append(
            CheckResult(
                "tcp_balatrobot_port",
                "skip",
                "skipped in standalone profile (BalatroBot port 12346 not required)",
                details={"profile": config.profile, "port": int(config.balatrobot_port)},
            )
        )
    else:
        connected, error = _tcp_connect_probe(
            config.balatrobot_host, int(config.balatrobot_port), timeout_s
        )
        if connected:
            checks.append(
                CheckResult(
                    "tcp_balatrobot_port",
                    "pass",
                    f"BalatroBot JSON-RPC port accepting connections "
                    f"({config.balatrobot_host}:{config.balatrobot_port})",
                    details={
                        "host": config.balatrobot_host,
                        "port": int(config.balatrobot_port),
                        "state": "listening",
                    },
                )
            )
        else:
            checks.append(
                CheckResult(
                    "tcp_balatrobot_port",
                    "fail",
                    f"BalatroBot JSON-RPC port not reachable "
                    f"({config.balatrobot_host}:{config.balatrobot_port}): {error}",
                    blocking=True,
                    details={
                        "host": config.balatrobot_host,
                        "port": int(config.balatrobot_port),
                        "state": "closed_or_unreachable",
                        "error": error,
                    },
                )
            )

    exporter_port = int(config.exporter_port)
    exporter_connected, _ = _tcp_connect_probe(
        config.exporter_host, exporter_port, timeout_s
    )
    if exporter_connected:
        checks.append(
            CheckResult(
                "tcp_exporter_port",
                "warn",
                f"exporter port already in use/listening "
                f"({config.exporter_host}:{exporter_port}); stop a stale receiver "
                "or pass --exporter-port",
                details={
                    "host": config.exporter_host,
                    "port": exporter_port,
                    "state": "in_use",
                },
            )
        )
    else:
        available, bind_error = _tcp_bind_probe(
            config.exporter_host, exporter_port, timeout_s
        )
        if available:
            checks.append(
                CheckResult(
                    "tcp_exporter_port",
                    "pass",
                    f"exporter receiver port available "
                    f"({config.exporter_host}:{exporter_port})",
                    details={
                        "host": config.exporter_host,
                        "port": exporter_port,
                        "state": "available",
                    },
                )
            )
        else:
            checks.append(
                CheckResult(
                    "tcp_exporter_port",
                    "fail",
                    f"cannot bind exporter receiver port "
                    f"({config.exporter_host}:{exporter_port}): {bind_error}",
                    blocking=True,
                    details={
                        "host": config.exporter_host,
                        "port": exporter_port,
                        "state": "bind_failed",
                        "error": bind_error,
                    },
                )
            )
    return checks


def run_preflight(
    config: PreflightConfig,
    *,
    native_importer: Callable[[Path], Mapping[str, Any] | None] | None = None,
    checkpoint_loader: Callable[[Path], Mapping[str, Any] | None] | None = None,
    runtime_probe: Callable[[], Mapping[str, Any]] | None = None,
    balatro_dir_finder: Callable[[], Path | None] | None = None,
) -> dict[str, Any]:
    checks: list[CheckResult] = []
    manifest: dict[str, Any] = {}
    if config.manifest is not None:
        try:
            manifest = _load_manifest(config.manifest)
        except ValueError as exc:
            checks.append(
                CheckResult(
                    "manifest",
                    "fail",
                    f"invalid manifest: {exc}",
                    blocking=True,
                    details={"path": config.manifest},
                )
            )
        else:
            checks.append(
                CheckResult(
                    "manifest",
                    "pass",
                    "manifest loaded",
                    details={
                        "path": config.manifest,
                        "keys": sorted(manifest.keys()),
                    },
                )
            )

    checks.extend(
        check_native(config, manifest, native_importer=native_importer)
    )
    checks.extend(
        check_checkpoint(config, manifest, checkpoint_loader=checkpoint_loader)
    )
    if config.include_runtime:
        checks.extend(check_runtime(config, runtime_probe=runtime_probe))
    if config.include_mods:
        checks.extend(check_mods(config, balatro_dir_finder=balatro_dir_finder))
    if config.include_ports:
        checks.extend(check_ports(config))

    blocking_failures = sum(1 for item in checks if item.is_blocking_failure)
    warnings = sum(1 for item in checks if item.status == "warn")
    passed = sum(1 for item in checks if item.status == "pass")
    failed = sum(1 for item in checks if item.status == "fail")
    skipped = sum(1 for item in checks if item.status == "skip")
    status = "fail" if blocking_failures else ("warn" if warnings else "pass")
    report: dict[str, Any] = {
        "schema": PREFLIGHT_SCHEMA,
        "profile": config.profile,
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "status": status,
        "ok": blocking_failures == 0,
        "blocking_failures": blocking_failures,
        "warnings": warnings,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "checks": [
            item.as_dict(config.repo_root) for item in checks
        ],
    }
    return report


def format_table(report: Mapping[str, Any]) -> str:
    checks = report.get("checks") or []
    rows: list[tuple[str, str, str]] = []
    for item in checks:
        if not isinstance(item, Mapping):
            continue
        rows.append(
            (
                str(item.get("status") or "").upper(),
                str(item.get("name") or ""),
                " ".join(str(item.get("message") or "").split()),
            )
        )
    status_width = max([len("STATUS"), *(len(row[0]) for row in rows)])
    name_width = max([len("CHECK"), *(len(row[1]) for row in rows)])
    lines = [
        "Windows 11 Live Preflight",
        f"{'STATUS':<{status_width}}  {'CHECK':<{name_width}}  DETAIL",
        f"{'-' * status_width}  {'-' * name_width}  {'-' * 6}",
    ]
    for status, name, message in rows:
        lines.append(f"{status:<{status_width}}  {name:<{name_width}}  {message}")
    lines.append(
        "Summary: "
        f"{int(report.get('passed', 0))} pass, "
        f"{int(report.get('warnings', 0))} warn, "
        f"{int(report.get('failed', 0))} fail, "
        f"{int(report.get('skipped', 0))} skip "
        f"(blocking_failures={int(report.get('blocking_failures', 0))}) "
        f"Overall: {str(report.get('status', 'fail')).upper()}"
    )
    return "\n".join(lines)


def write_json_report(path: Path, report: Mapping[str, Any]) -> None:
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    tmp_path = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, path)


def _port_arg(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("port must be an integer in 1..65535") from exc
    if value < 1 or value > 65535:
        raise argparse.ArgumentTypeError("port must be in 1..65535")
    return value


def _positive_float_arg(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a finite number > 0") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("value must be a finite number > 0")
    return value


def _parse_balatrobot_url(url: str) -> tuple[str, int]:
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("--balatrobot-url must use http:// or https://")
    host = parsed.hostname
    if not host:
        raise ValueError("--balatrobot-url must include a hostname")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"--balatrobot-url has invalid port: {exc}") from exc
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    if port < 1 or port > 65535:
        raise ValueError("--balatrobot-url port must be in 1..65535")
    return host, port


def _is_loopback_host(host: str) -> bool:
    text = str(host).strip()
    if text.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-click Windows 11 live preflight for balatro-fsd."
    )
    parser.add_argument(
        "--repo-root",
        default=str(DEFAULT_REPO_ROOT),
        help="Repository root (default: detected from this script location).",
    )
    parser.add_argument(
        "--profile",
        choices=PREFLIGHT_PROFILES,
        default="dev",
        help=(
            "Preflight profile: 'dev' checks Steamodded/BalatroBot/port 12346 "
            "(default); 'standalone' skips SMODS/BalatroBot checks and validates "
            "Lovely manifests + anchor manifest."
        ),
    )
    parser.add_argument(
        "--native-path",
        default=None,
        metavar="PATH",
        help="Path to _native.pyd (default: src/balatro_fsd/_native.pyd).",
    )
    parser.add_argument(
        "--native-sha256",
        default=None,
        help="Expected 64-char lowercase SHA-256 for the native extension.",
    )
    parser.add_argument(
        "--native-sums",
        default=None,
        metavar="PATH",
        help="Path to byte-strict SHA256SUMS.txt for _native.pyd.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        metavar="JSON",
        help=(
            "Optional JSON manifest with native_sha256 / checkpoint_sha256 / "
            "obs_version."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        metavar="PATH",
        help="Checkpoint .pt path (default: newest artifacts/*.pt).",
    )
    parser.add_argument(
        "--checkpoint-sha256",
        default=None,
        help="Expected 64-char lowercase SHA-256 for the checkpoint.",
    )
    parser.add_argument(
        "--expected-obs-version",
        default=DEFAULT_EXPECTED_OBS_VERSION,
        help=(
            "Expected checkpoint obs_version (default: "
            f"{DEFAULT_EXPECTED_OBS_VERSION}; pass empty string to skip)."
        ),
    )
    parser.add_argument(
        "--mods-dir",
        default=None,
        metavar="DIR",
        help="Balatro Mods directory (default: %%APPDATA%%\\Balatro\\Mods).",
    )
    parser.add_argument(
        "--balatro-dir",
        default=None,
        metavar="DIR",
        help=(
            "Balatro install directory containing the Lovely loader DLL "
            f"(default: {LOVELY_LOADER_DLL}; auto-detected if omitted)."
        ),
    )
    parser.add_argument(
        "--lovely-loader-dll",
        default=None,
        metavar="DLL",
        help=(
            f"Lovely proxy loader DLL filename (default: {LOVELY_LOADER_DLL}; "
            f"also overridable via {LOVELY_LOADER_DLL_ENV}, e.g. version.dll)."
        ),
    )
    parser.add_argument(
        "--balatro-main-lua",
        default=None,
        metavar="PATH",
        help=(
            "Optional path to extracted main.lua, Balatro.love, Balatro.exe, "
            "or Balatro install directory for Steam 1.0.1 anchor verification."
        ),
    )
    parser.add_argument(
        "--anchor-manifest",
        default=None,
        metavar="JSON",
        help="Optional override path for steam_1_0_1_anchors.json.",
    )
    parser.add_argument(
        "--balatrobot-url",
        default=DEFAULT_BALATROBOT_URL,
        help=f"BalatroBot JSON-RPC URL for loopback TCP check (default: {DEFAULT_BALATROBOT_URL}).",
    )
    parser.add_argument(
        "--exporter-host",
        default=DEFAULT_EXPORTER_HOST,
        help=f"Exporter loopback host (default: {DEFAULT_EXPORTER_HOST}).",
    )
    parser.add_argument(
        "--exporter-port",
        type=_port_arg,
        default=DEFAULT_EXPORTER_PORT,
        help=f"Exporter loopback port (default: {DEFAULT_EXPORTER_PORT}).",
    )
    parser.add_argument(
        "--port-timeout-s",
        type=_positive_float_arg,
        default=0.5,
        help="TCP port check timeout in seconds (default: 0.5).",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Treat unavailable CUDA as a blocking failure.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        metavar="PATH",
        help="Write the full JSON preflight report atomically to PATH.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON report to stdout instead of the table summary.",
    )
    parser.add_argument(
        "--allow-blocking-failures",
        action="store_true",
        help="Diagnostic mode: exit 0 even when blocking failures are present.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> PreflightConfig:
    host, port = _parse_balatrobot_url(str(args.balatrobot_url))
    repo_root = Path(args.repo_root)
    expected_obs = args.expected_obs_version
    if expected_obs is not None and not str(expected_obs).strip():
        expected_obs = None
    loader_dll, loader_source = resolve_lovely_loader_dll(args.lovely_loader_dll)
    return PreflightConfig(
        repo_root=repo_root,
        profile=str(args.profile),
        native_path=Path(args.native_path) if args.native_path else None,
        native_sha256=args.native_sha256,
        native_sums=Path(args.native_sums) if args.native_sums else None,
        manifest=Path(args.manifest) if args.manifest else None,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        checkpoint_sha256=args.checkpoint_sha256,
        expected_obs_version=expected_obs,
        mods_dir=Path(args.mods_dir) if args.mods_dir else None,
        balatro_dir=Path(args.balatro_dir) if args.balatro_dir else None,
        balatrobot_host=host,
        balatrobot_port=port,
        exporter_host=str(args.exporter_host),
        exporter_port=int(args.exporter_port),
        port_timeout_s=float(args.port_timeout_s),
        require_cuda=bool(args.require_cuda),
        allow_blocking_failures=bool(args.allow_blocking_failures),
        json_out=Path(args.json_out) if args.json_out else None,
        lovely_loader_dll=loader_dll,
        lovely_loader_dll_source=loader_source,
        balatro_main_lua=Path(args.balatro_main_lua) if args.balatro_main_lua else None,
        anchor_manifest=Path(args.anchor_manifest) if args.anchor_manifest else None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    for label, host in (
        ("--balatrobot-url", config.balatrobot_host),
        ("--exporter-host", config.exporter_host),
    ):
        if not _is_loopback_host(host):
            parser.error(f"{label} must be a loopback host (127.0.0.1/localhost)")
    report = run_preflight(config)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        print(format_table(report))
    if config.json_out is not None:
        try:
            write_json_report(config.json_out, report)
        except OSError as exc:
            print(f"[FAIL] unable to write --json-out: {exc}", file=sys.stderr)
            return 1
    if report["ok"]:
        return 0
    return 0 if config.allow_blocking_failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
