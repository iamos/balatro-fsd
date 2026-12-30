#!/usr/bin/env python3
"""Pure-stdlib validator for Steam Balatro 1.0.1 Lovely patch anchors.

Validates:
1. ``steam_1_0_1_anchors.json`` schema consistency (target version/file,
   required anchors, expected counts, optional SHA-256 slot).
2. ``lovely.toml`` manifests for standalone FSD mods (``[manifest]``,
   ``[patches.module]``, ``[patches.pattern]``, ``target = "main.lua"``,
   expected anchor pattern string, ``times = 1``).
3. Supplied ``main.lua`` content (plain ``.lua`` file, ``.love``/``.exe``/``.zip``
   LOVE2D archive containing ``main.lua``, or Balatro install directory) against
   required anchors and exact match counts, failing safely with clear
   version-mismatch diagnostics on missing or duplicated anchors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ANCHOR_SCHEMA = "balatro_fsd.lovely_anchor_manifest/1"
DEFAULT_ANCHORS_PATH = Path(__file__).resolve().with_name("steam_1_0_1_anchors.json")
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET_FILE = "main.lua"


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


@dataclass(frozen=True)
class AnchorIssue:
    code: str
    message: str
    severity: str = "error"  # error | warning
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class AnchorValidationResult:
    ok: bool
    target_version: str
    target_file: str
    issues: tuple[AnchorIssue, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def errors(self) -> list[AnchorIssue]:
        return [item for item in self.issues if item.severity == "error"]

    @property
    def warnings(self) -> list[AnchorIssue]:
        return [item for item in self.issues if item.severity == "warning"]

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "target_version": self.target_version,
            "target_file": self.target_file,
            "errors": [item.as_dict() for item in self.errors],
            "warnings": [item.as_dict() for item in self.warnings],
            "details": dict(self.details),
        }


def load_anchor_manifest(path: Path = DEFAULT_ANCHORS_PATH) -> dict[str, Any]:
    """Load and structurally validate the Steam 1.0.1 anchor manifest JSON."""
    if not path.is_file():
        raise ValueError(f"anchor manifest not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"anchor manifest unreadable/invalid JSON: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError("anchor manifest must be a JSON object")
    if raw.get("schema") != ANCHOR_SCHEMA:
        raise ValueError(
            f"unexpected anchor manifest schema: {raw.get('schema')!r} "
            f"(expected {ANCHOR_SCHEMA!r})"
        )
    target_version = raw.get("target_version")
    target_file = raw.get("target_file")
    if not isinstance(target_version, str) or not target_version.strip():
        raise ValueError("anchor manifest target_version must be a non-empty string")
    if not isinstance(target_file, str) or not target_file.strip():
        raise ValueError("anchor manifest target_file must be a non-empty string")
    expected_sha256 = raw.get("expected_sha256")
    if expected_sha256 is not None and not _is_sha256_hex(expected_sha256):
        raise ValueError(
            "anchor manifest expected_sha256 must be null or 64 lowercase hex chars"
        )
    anchors = raw.get("anchors")
    if not isinstance(anchors, list) or not anchors:
        raise ValueError("anchor manifest anchors must be a non-empty list")
    seen_ids: set[str] = set()
    for entry in anchors:
        if not isinstance(entry, Mapping):
            raise ValueError("each anchor entry must be a JSON object")
        anchor_id = entry.get("id")
        pattern = entry.get("pattern")
        position = entry.get("position")
        expected_count = entry.get("expected_count")
        if not isinstance(anchor_id, str) or not anchor_id.strip():
            raise ValueError("anchor entry id must be a non-empty string")
        if anchor_id in seen_ids:
            raise ValueError(f"duplicate anchor id: {anchor_id}")
        seen_ids.add(anchor_id)
        if not isinstance(pattern, str) or not pattern:
            raise ValueError(f"anchor {anchor_id} pattern must be a non-empty string")
        if position not in ("before", "after", "at"):
            raise ValueError(
                f"anchor {anchor_id} position must be one of before/after/at"
            )
        if (
            not isinstance(expected_count, int)
            or isinstance(expected_count, bool)
            or expected_count < 1
        ):
            raise ValueError(
                f"anchor {anchor_id} expected_count must be a positive integer"
            )
    manifests = raw.get("manifests")
    if not isinstance(manifests, Mapping) or not manifests:
        raise ValueError("anchor manifest manifests must be a non-empty object")
    for mod_key, spec in manifests.items():
        if not isinstance(spec, Mapping):
            raise ValueError(f"manifest spec for {mod_key} must be a JSON object")
        for field_name in (
            "manifest_path",
            "module_source",
            "module_name",
            "anchor_id",
            "pattern",
            "position",
        ):
            value = spec.get(field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"manifest spec {mod_key}.{field_name} must be a non-empty string"
                )
        if spec["anchor_id"] not in seen_ids:
            raise ValueError(
                f"manifest spec {mod_key} references unknown anchor_id "
                f"{spec['anchor_id']!r}"
            )
        times = spec.get("times")
        if not isinstance(times, int) or isinstance(times, bool) or times < 1:
            raise ValueError(f"manifest spec {mod_key}.times must be a positive integer")
    return dict(raw)


def validate_lovely_toml(
    toml_path: Path,
    *,
    target_file: str = DEFAULT_TARGET_FILE,
    expected_version: str = "1.0.1",
    expected_module_source: str | None = None,
    expected_module_name: str | None = None,
    required_patterns: tuple[str, ...] = ("function love.load()",),
    expected_position: str | None = "after",
    expected_times: int = 1,
) -> AnchorValidationResult:
    """Validate a single ``lovely.toml`` manifest against anchor expectations."""
    issues: list[AnchorIssue] = []
    details: dict[str, Any] = {"manifest_path": str(toml_path)}
    if not toml_path.is_file():
        issues.append(
            AnchorIssue(
                "manifest_missing",
                f"lovely.toml not found: {toml_path.name}",
                details={"path": str(toml_path)},
            )
        )
        return AnchorValidationResult(
            ok=False,
            target_version=expected_version,
            target_file=target_file,
            issues=tuple(issues),
            details=details,
        )
    try:
        raw_text = toml_path.read_text(encoding="utf-8")
        data = tomllib.loads(raw_text)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        issues.append(
            AnchorIssue(
                "manifest_parse_error",
                f"failed to parse {toml_path.name}: {exc}",
                details={"path": str(toml_path)},
            )
        )
        return AnchorValidationResult(
            ok=False,
            target_version=expected_version,
            target_file=target_file,
            issues=tuple(issues),
            details=details,
        )

    manifest = data.get("manifest")
    if not isinstance(manifest, dict):
        issues.append(
            AnchorIssue(
                "manifest_table_missing",
                f"{toml_path.name} is missing required [manifest] table",
            )
        )
    else:
        if not isinstance(manifest.get("version"), str) or not manifest["version"].strip():
            issues.append(
                AnchorIssue(
                    "manifest_version_invalid",
                    f"{toml_path.name} [manifest].version must be a non-empty string",
                )
            )
        if not isinstance(manifest.get("priority"), int) or isinstance(
            manifest.get("priority"), bool
        ):
            issues.append(
                AnchorIssue(
                    "manifest_priority_invalid",
                    f"{toml_path.name} [manifest].priority must be an integer",
                )
            )
        if not isinstance(manifest.get("dump_lua"), bool):
            issues.append(
                AnchorIssue(
                    "manifest_dump_lua_invalid",
                    f"{toml_path.name} [manifest].dump_lua must be a boolean",
                )
            )

    patches = data.get("patches")
    if not isinstance(patches, list) or not patches:
        issues.append(
            AnchorIssue(
                "patches_missing",
                f"{toml_path.name} is missing [[patches]] entries",
            )
        )
        return AnchorValidationResult(
            ok=False,
            target_version=expected_version,
            target_file=target_file,
            issues=tuple(issues),
            details=details,
        )

    module_patches = [
        item["module"]
        for item in patches
        if isinstance(item, dict) and isinstance(item.get("module"), dict)
    ]
    pattern_patches = [
        item["pattern"]
        for item in patches
        if isinstance(item, dict) and isinstance(item.get("pattern"), dict)
    ]

    if not module_patches:
        issues.append(
            AnchorIssue(
                "module_patch_missing",
                f"{toml_path.name} is missing [patches.module] entry",
            )
        )
    else:
        matching_mod = [
            patch
            for patch in module_patches
            if patch.get("before") == target_file
            and (
                expected_module_source is None
                or patch.get("source") == expected_module_source
            )
            and (
                expected_module_name is None
                or patch.get("name") == expected_module_name
            )
        ]
        if not matching_mod:
            issues.append(
                AnchorIssue(
                    "module_patch_mismatch",
                    f"{toml_path.name} [patches.module] does not match expected "
                    f"source={expected_module_source!r}, name={expected_module_name!r}, "
                    f"before={target_file!r}",
                )
            )

    if not pattern_patches:
        issues.append(
            AnchorIssue(
                "pattern_patch_missing",
                f"{toml_path.name} is missing [patches.pattern] entry",
            )
        )
    else:
        for req_pattern in required_patterns:
            matching_pat = [
                patch
                for patch in pattern_patches
                if patch.get("target") == target_file
                and patch.get("pattern") == req_pattern
            ]
            if not matching_pat:
                issues.append(
                    AnchorIssue(
                        "anchor_pattern_missing",
                        f"{toml_path.name} does not declare [patches.pattern] for "
                        f"target={target_file!r}, pattern={req_pattern!r}",
                        details={
                            "target_file": target_file,
                            "pattern": req_pattern,
                        },
                    )
                )
                continue
            for patch in matching_pat:
                times = patch.get("times")
                if times != expected_times:
                    issues.append(
                        AnchorIssue(
                            "anchor_times_mismatch",
                            f"{toml_path.name} pattern {req_pattern!r} has "
                            f"times={times!r} (expected {expected_times})",
                            details={"pattern": req_pattern, "times": times},
                        )
                    )
                if expected_position is not None and patch.get("position") != expected_position:
                    issues.append(
                        AnchorIssue(
                            "anchor_position_mismatch",
                            f"{toml_path.name} pattern {req_pattern!r} has "
                            f"position={patch.get('position')!r} "
                            f"(expected {expected_position!r})",
                            details={
                                "pattern": req_pattern,
                                "position": patch.get("position"),
                            },
                        )
                    )
                if expected_module_name is not None:
                    payload = str(patch.get("payload", ""))
                    if expected_module_name not in payload:
                        issues.append(
                            AnchorIssue(
                                "payload_module_missing",
                                f"{toml_path.name} pattern payload does not load "
                                f"module {expected_module_name!r}",
                            )
                        )

    if expected_version not in raw_text:
        issues.append(
            AnchorIssue(
                "version_comment_missing",
                f"{toml_path.name} does not reference target Balatro version "
                f"{expected_version}",
                severity="warning",
            )
        )

    ok = not any(item.severity == "error" for item in issues)
    return AnchorValidationResult(
        ok=ok,
        target_version=expected_version,
        target_file=target_file,
        issues=tuple(issues),
        details=details,
    )


def validate_all_manifests(
    repo_root: Path = DEFAULT_REPO_ROOT,
    anchors_path: Path = DEFAULT_ANCHORS_PATH,
) -> AnchorValidationResult:
    """Validate all mod ``lovely.toml`` manifests listed in the anchor JSON."""
    try:
        manifest = load_anchor_manifest(anchors_path)
    except ValueError as exc:
        return AnchorValidationResult(
            ok=False,
            target_version="unknown",
            target_file=DEFAULT_TARGET_FILE,
            issues=(AnchorIssue("anchor_manifest_invalid", str(exc)),),
            details={"anchors_path": str(anchors_path)},
        )

    target_version = str(manifest["target_version"])
    target_file = str(manifest["target_file"])
    anchor_by_id = {entry["id"]: entry for entry in manifest["anchors"]}
    issues: list[AnchorIssue] = []
    checked: list[str] = []

    for mod_key, spec in manifest["manifests"].items():
        anchor = anchor_by_id[spec["anchor_id"]]
        if spec["pattern"] != anchor["pattern"]:
            issues.append(
                AnchorIssue(
                    "anchor_spec_mismatch",
                    f"{mod_key} pattern {spec['pattern']!r} disagrees with anchor "
                    f"{spec['anchor_id']!r} ({anchor['pattern']!r})",
                )
            )
            continue
        if spec["position"] != anchor["position"]:
            issues.append(
                AnchorIssue(
                    "anchor_position_spec_mismatch",
                    f"{mod_key} position {spec['position']!r} disagrees with anchor "
                    f"{spec['anchor_id']!r} ({anchor['position']!r})",
                )
            )
            continue
        toml_path = repo_root / str(spec["manifest_path"])
        res = validate_lovely_toml(
            toml_path,
            target_file=target_file,
            expected_version=target_version,
            expected_module_source=str(spec["module_source"]),
            expected_module_name=str(spec["module_name"]),
            required_patterns=(str(spec["pattern"]),),
            expected_position=str(spec["position"]),
            expected_times=int(spec["times"]),
        )
        issues.extend(res.issues)
        checked.append(str(mod_key))

    ok = not any(item.severity == "error" for item in issues)
    return AnchorValidationResult(
        ok=ok,
        target_version=target_version,
        target_file=target_file,
        issues=tuple(issues),
        details={
            "anchors_path": str(anchors_path),
            "checked_manifests": checked,
            "expected_sha256": manifest.get("expected_sha256"),
        },
    )


def read_main_lua_bytes(
    source_path: Path,
    *,
    archive_member: str = DEFAULT_TARGET_FILE,
) -> tuple[bytes, str]:
    """Read ``main.lua`` bytes from a file, LOVE2D archive, or Balatro directory."""
    if not source_path.exists():
        raise ValueError(f"Balatro main.lua source not found: {source_path}")
    target = source_path
    if source_path.is_dir():
        for candidate_name in (archive_member, "Balatro.love", "Balatro.exe"):
            candidate = source_path / candidate_name
            if candidate.is_file():
                target = candidate
                break
        else:
            raise ValueError(
                f"could not locate {archive_member}, Balatro.love, or Balatro.exe "
                f"inside {source_path}"
            )
    if zipfile.is_zipfile(target):
        try:
            with zipfile.ZipFile(target, "r") as zf:
                names = set(zf.namelist())
                member = archive_member
                if member not in names:
                    matches = [
                        name for name in names if name.replace("\\", "/").endswith(f"/{archive_member}")
                    ]
                    if len(matches) == 1:
                        member = matches[0]
                    else:
                        raise ValueError(
                            f"archive {target.name} does not contain {archive_member}"
                        )
                return zf.read(member), f"{target.name}!{member}"
        except (OSError, zipfile.BadZipFile, KeyError) as exc:
            raise ValueError(f"unable to read {archive_member} from {target.name}: {exc}") from exc
    try:
        return target.read_bytes(), target.name
    except OSError as exc:
        raise ValueError(f"unable to read {target.name}: {exc}") from exc


def validate_main_lua_bytes(
    payload: bytes,
    *,
    anchors_path: Path = DEFAULT_ANCHORS_PATH,
    source_label: str = DEFAULT_TARGET_FILE,
) -> AnchorValidationResult:
    """Validate raw ``main.lua`` bytes against Steam 1.0.1 anchor expectations."""
    try:
        manifest = load_anchor_manifest(anchors_path)
    except ValueError as exc:
        return AnchorValidationResult(
            ok=False,
            target_version="unknown",
            target_file=DEFAULT_TARGET_FILE,
            issues=(AnchorIssue("anchor_manifest_invalid", str(exc)),),
            details={"anchors_path": str(anchors_path)},
        )

    target_version = str(manifest["target_version"])
    target_file = str(manifest["target_file"])
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    expected_sha256 = manifest.get("expected_sha256")
    issues: list[AnchorIssue] = []

    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        issues.append(
            AnchorIssue(
                "sha256_mismatch",
                f"{source_label} SHA-256 does not match pinned Steam Balatro "
                f"{target_version} archive (version mismatch or modified main.lua)",
                details={
                    "expected_sha256": expected_sha256,
                    "actual_sha256": actual_sha256,
                },
            )
        )
    elif expected_sha256 is None:
        issues.append(
            AnchorIssue(
                "sha256_unpinned",
                f"expected_sha256 is not yet pinned for Steam Balatro {target_version}; "
                "validated structural anchors only",
                severity="warning",
                details={"actual_sha256": actual_sha256},
            )
        )

    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        text = payload.decode("utf-8", errors="replace")
        issues.append(
            AnchorIssue(
                "encoding_warning",
                f"{source_label} contains non-UTF-8 bytes; decoded with replacement",
                severity="warning",
            )
        )

    anchor_counts: dict[str, int] = {}
    for entry in manifest["anchors"]:
        anchor_id = str(entry["id"])
        pattern = str(entry["pattern"])
        expected_count = int(entry["expected_count"])
        count = text.count(pattern)
        anchor_counts[anchor_id] = count
        if count == 0:
            issues.append(
                AnchorIssue(
                    "anchor_missing",
                    f"version mismatch: required anchor {pattern!r} ({anchor_id}) "
                    f"not found in {source_label} (expected Steam Balatro {target_version})",
                    details={
                        "anchor_id": anchor_id,
                        "pattern": pattern,
                        "expected_count": expected_count,
                        "actual_count": 0,
                    },
                )
            )
        elif count != expected_count:
            issues.append(
                AnchorIssue(
                    "anchor_count_mismatch",
                    f"version mismatch: anchor {pattern!r} ({anchor_id}) appeared "
                    f"{count} times in {source_label}, expected {expected_count} "
                    f"(Steam Balatro {target_version})",
                    details={
                        "anchor_id": anchor_id,
                        "pattern": pattern,
                        "expected_count": expected_count,
                        "actual_count": count,
                    },
                )
            )

    ok = not any(item.severity == "error" for item in issues)
    return AnchorValidationResult(
        ok=ok,
        target_version=target_version,
        target_file=target_file,
        issues=tuple(issues),
        details={
            "source": source_label,
            "sha256": actual_sha256,
            "expected_sha256": expected_sha256,
            "anchor_counts": anchor_counts,
        },
    )


def validate_main_lua_text(
    text: str,
    *,
    anchors_path: Path = DEFAULT_ANCHORS_PATH,
    source_label: str = DEFAULT_TARGET_FILE,
) -> AnchorValidationResult:
    """Validate decoded ``main.lua`` text against Steam 1.0.1 anchor expectations."""
    return validate_main_lua_bytes(
        text.encode("utf-8"),
        anchors_path=anchors_path,
        source_label=source_label,
    )


def validate_main_lua_path(
    source_path: Path,
    *,
    anchors_path: Path = DEFAULT_ANCHORS_PATH,
) -> AnchorValidationResult:
    """Read and validate ``main.lua`` from a path, archive, or Balatro directory."""
    try:
        manifest = load_anchor_manifest(anchors_path)
    except ValueError as exc:
        return AnchorValidationResult(
            ok=False,
            target_version="unknown",
            target_file=DEFAULT_TARGET_FILE,
            issues=(AnchorIssue("anchor_manifest_invalid", str(exc)),),
            details={"anchors_path": str(anchors_path)},
        )
    archive_member = str(manifest.get("archive_member") or manifest["target_file"])
    try:
        payload, label = read_main_lua_bytes(source_path, archive_member=archive_member)
    except ValueError as exc:
        return AnchorValidationResult(
            ok=False,
            target_version=str(manifest["target_version"]),
            target_file=str(manifest["target_file"]),
            issues=(AnchorIssue("main_lua_unreadable", str(exc)),),
            details={"source_path": str(source_path)},
        )
    return validate_main_lua_bytes(payload, anchors_path=anchors_path, source_label=label)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate BalatroFSD lovely.toml manifests and Steam 1.0.1 main.lua anchors."
    )
    parser.add_argument(
        "--repo-root",
        default=str(DEFAULT_REPO_ROOT),
        help="Repository root containing mods/BalatroFSD_*/lovely.toml.",
    )
    parser.add_argument(
        "--anchors",
        default=str(DEFAULT_ANCHORS_PATH),
        help="Path to steam_1_0_1_anchors.json.",
    )
    parser.add_argument(
        "--balatro-main-lua",
        default=None,
        help="Optional path to extracted main.lua, Balatro.love, Balatro.exe, or Balatro dir.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit validation report as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    anchors_path = Path(args.anchors)
    repo_root = Path(args.repo_root)
    manifest_res = validate_all_manifests(repo_root=repo_root, anchors_path=anchors_path)
    main_lua_res: AnchorValidationResult | None = None
    if args.balatro_main_lua:
        main_lua_res = validate_main_lua_path(
            Path(args.balatro_main_lua), anchors_path=anchors_path
        )
    overall_ok = manifest_res.ok and (main_lua_res is None or main_lua_res.ok)
    payload = {
        "ok": overall_ok,
        "manifests": manifest_res.as_dict(),
        "main_lua": main_lua_res.as_dict() if main_lua_res is not None else None,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        print(f"manifests: {'PASS' if manifest_res.ok else 'FAIL'}")
        for issue in manifest_res.issues:
            print(f"  [{issue.severity.upper()}] {issue.code}: {issue.message}")
        if main_lua_res is not None:
            print(f"main_lua: {'PASS' if main_lua_res.ok else 'FAIL'}")
            for issue in main_lua_res.issues:
                print(f"  [{issue.severity.upper()}] {issue.code}: {issue.message}")
        else:
            print("main_lua: SKIP (pass --balatro-main-lua to verify Steam 1.0.1 anchors)")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
