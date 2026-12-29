"""Atomic file-replacement helpers with explicit durability semantics.

Each write creates a unique temporary file in the destination directory, flushes
and fsyncs the contents, then atomically replaces the target with ``os.replace``.
Temporary files are cleaned up on any failure. Callers choose whether to create
the temp file with ``tempfile.mkstemp`` (exclusive 0600 file) or a uuid-suffixed
sibling path, and whether to best-effort fsync the parent directory after the
rename.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any


def unique_temp_path(target: Path) -> Path:
    """Return a unique sibling temp path in the target directory."""
    return target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"


def fsync_directory(directory: str | Path) -> None:
    """Best-effort fsync of a directory after ``os.replace`` (ignore OSError)."""
    try:
        dir_fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    use_mkstemp: bool = False,
    fsync_dir: bool = False,
) -> Path:
    """Atomically write *text* to *path* with fsync + replace semantics."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if use_mkstemp:
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding=encoding) as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
            if fsync_dir:
                fsync_directory(target.parent)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    tmp_path = unique_temp_path(target)
    try:
        with tmp_path.open("w", encoding=encoding) as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        if fsync_dir:
            fsync_directory(target.parent)
    finally:
        if tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink()
    return target


def atomic_write_json(
    path: str | Path,
    payload: Any,
    *,
    indent: int | None = None,
    sort_keys: bool = False,
    ensure_ascii: bool = True,
    separators: tuple[str, str] | None = None,
    allow_nan: bool = True,
    trailing_newline: bool = False,
    use_mkstemp: bool = False,
    fsync_dir: bool = False,
) -> Path:
    """Serialize *payload* to JSON and atomically write it to *path*."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        payload,
        indent=indent,
        sort_keys=sort_keys,
        ensure_ascii=ensure_ascii,
        separators=separators,
        allow_nan=allow_nan,
    )
    if trailing_newline:
        text += "\n"
    return atomic_write_text(
        target,
        text,
        use_mkstemp=use_mkstemp,
        fsync_dir=fsync_dir,
    )
