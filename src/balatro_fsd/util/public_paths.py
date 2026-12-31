"""Helpers for keeping absolute workstation paths out of public artifacts."""

from __future__ import annotations

import re
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

PERSONAL_ABSOLUTE_PATH_RE = re.compile(
    r"(?:/Users/|/home/|[A-Za-z]:[\\/]Users[\\/])[^\s\"'<>]+"
)


def public_path_label(value: Any) -> str:
    """Return a path label safe to publish in evaluation summaries.

    Absolute POSIX/Windows paths are reduced to their basename so local
    workstation directories (for example ``/Users/<name>/...``) never leak into
    public release assets. Relative paths are preserved in POSIX form.
    """
    raw = str(value)
    if raw in ("", "None"):
        return raw
    win = PureWindowsPath(raw)
    posix = PurePosixPath(raw.replace("\\", "/"))
    if win.drive or raw.startswith(("\\\\", "//")):
        return win.name or raw
    if raw.startswith("/"):
        return posix.name or raw
    return posix.as_posix()


def find_personal_absolute_paths(text: str) -> list[str]:
    """Return any personal absolute path matches found in *text*."""
    return PERSONAL_ABSOLUTE_PATH_RE.findall(str(text))
