#!/usr/bin/env python3
"""Diff-aware ruff ratchet: fail only on new diagnostics in changed lines.

Stdlib-only CI helper:
  1. Parses ``git diff --unified=0`` for src/, tests/, scripts/ Python files and
     extracts added/modified line ranges in the new file.
  2. Runs pinned ``uvx ruff==<version> check --output-format=json`` on changed
     files using the repository ruff config.
  3. Fails only for diagnostics whose line falls inside a changed added range,
     allowing pre-existing debt in touched files without masking new issues.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ALLOWED_PREFIXES = ("src/", "tests/", "scripts/")
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _is_python_target(path: str) -> bool:
    normalized = path.replace("\\", "/")
    return normalized.endswith(".py") and any(
        normalized.startswith(prefix) for prefix in ALLOWED_PREFIXES
    )


def parse_added_ranges(diff_text: str) -> dict[str, list[tuple[int, int]]]:
    """Parse unified=0 diff text into new-file added/modified line ranges."""
    ranges: dict[str, list[tuple[int, int]]] = {}
    current_file: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            raw = line[4:].strip()
            if raw.startswith("b/"):
                raw = raw[2:]
            if raw == "/dev/null":
                current_file = None
            else:
                current_file = raw.replace("\\", "/")
            continue
        if current_file is None or not line.startswith("@@ "):
            continue
        match = HUNK_RE.match(line)
        if match is None:
            continue
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        if count <= 0 or not _is_python_target(current_file):
            continue
        ranges.setdefault(current_file, []).append((start, start + count - 1))
    for path in list(ranges):
        merged: list[tuple[int, int]] = []
        for start, end in sorted(ranges[path]):
            if merged and start <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        ranges[path] = merged
    return ranges


def changed_files_and_ranges(
    base: str,
    head: str = "HEAD",
    *,
    repo_root: Path | str = ".",
) -> dict[str, list[tuple[int, int]]]:
    cmd = [
        "git",
        "diff",
        "--unified=0",
        "--no-color",
        "--no-ext-diff",
        "--diff-filter=ACMR",
        base,
        head,
        "--",
        "*.py",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-600:]
        raise RuntimeError(
            f"git diff failed for base={base} head={head} (exit={proc.returncode}): "
            f"{detail}"
        )
    return parse_added_ranges(proc.stdout or "")


def _normalize_filename(filename: str, repo_root: Path | str) -> str:
    root = Path(repo_root).resolve()
    path = Path(str(filename))
    if path.is_absolute():
        try:
            rel = path.resolve().relative_to(root)
        except ValueError:
            return str(filename).replace("\\", "/")
    else:
        rel = path
    return rel.as_posix().removeprefix("./")


def filter_new_diagnostics(
    diagnostics: list[dict[str, Any]],
    ranges: dict[str, list[tuple[int, int]]],
    *,
    repo_root: Path | str = ".",
) -> list[dict[str, Any]]:
    """Keep only diagnostics whose line falls in a changed added range."""
    new_diagnostics: list[dict[str, Any]] = []
    for diag in diagnostics:
        if not isinstance(diag, dict):
            continue
        rel = _normalize_filename(
            str(diag.get("filename", "")), repo_root
        )
        file_ranges = ranges.get(rel)
        if not file_ranges:
            continue
        location = diag.get("location")
        if isinstance(location, dict):
            row = location.get("row")
        else:
            row = diag.get("row")
        if isinstance(row, bool) or not isinstance(row, int):
            continue
        if not any(start <= row <= end for start, end in file_ranges):
            continue
        item = dict(diag)
        item["relative_path"] = rel
        item["line"] = int(row)
        new_diagnostics.append(item)
    return new_diagnostics


def run_ruff(
    ruff_spec: str,
    files: list[str],
    *,
    repo_root: Path | str = ".",
) -> list[dict[str, Any]]:
    cmd = [
        "uvx",
        str(ruff_spec),
        "check",
        "--no-cache",
        "--output-format=json",
        *sorted(files),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode not in (0, 1):
        detail = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise RuntimeError(
            f"ruff invocation failed (exit={proc.returncode}): {detail}"
        )
    stdout = (proc.stdout or "").strip()
    if not stdout:
        return []
    try:
        payload = json.loads(stdout)
    except (json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(
            f"ruff JSON output unreadable: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(payload, list):
        raise RuntimeError(
            f"ruff JSON output root must be a list (got {type(payload).__name__})"
        )
    return [item for item in payload if isinstance(item, dict)]


def format_diagnostic(diag: dict[str, Any]) -> str:
    rel = str(diag.get("relative_path") or diag.get("filename") or "?").replace(
        "\\", "/"
    )
    code = str(diag.get("code") or "?")
    message = str(diag.get("message") or "").strip()
    return f"{rel}:{diag.get('line')}: {code} {message}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="git base revision")
    parser.add_argument("--head", default="HEAD", help="git head revision")
    parser.add_argument(
        "--ruff-spec",
        default="ruff==0.17.8",
        help="uvx tool spec pinned to validated ruff version",
    )
    parser.add_argument(
        "--repo-root",
        default=".",
        help="repository root for git/ruff invocation",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root)
    try:
        ranges = changed_files_and_ranges(
            str(args.base), str(args.head), repo_root=repo_root
        )
        if not ranges:
            print(
                "No changed Python lines under src/ tests/ scripts/ "
                f"for {args.base}..{args.head}."
            )
            return 0
        files = sorted(ranges)
        diagnostics = run_ruff(
            str(args.ruff_spec), files, repo_root=repo_root
        )
        new_diagnostics = filter_new_diagnostics(
            diagnostics, ranges, repo_root=repo_root
        )
    except RuntimeError as exc:
        print(f"[ci-lint-ratchet] {exc}", file=sys.stderr)
        return 2
    if new_diagnostics:
        print(
            f"[ci-lint-ratchet] {len(new_diagnostics)} new ruff diagnostic(s) "
            f"in changed lines ({args.base}..{args.head}):",
            file=sys.stderr,
        )
        for diag in new_diagnostics:
            print(format_diagnostic(diag), file=sys.stderr)
        return 1
    changed_lines = sum(
        end - start + 1
        for file_ranges in ranges.values()
        for start, end in file_ranges
    )
    print(
        f"[ci-lint-ratchet] PASS: 0 new ruff diagnostics in {changed_lines} "
        f"changed line(s) across {len(files)} file(s) ({args.base}..{args.head})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
