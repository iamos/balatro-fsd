#!/usr/bin/env python3
"""One-click Zero-Shell setup for BalatroFSD_HUD on Windows 11.

Python alternative to PowerShell installers (immune to PowerShell ExecutionPolicy).
Copies ``mods/BalatroFSD_HUD/*`` into ``%APPDATA%\\Balatro\\Mods\\BalatroFSD_HUD``
and writes ``fsd_hud_config.json`` with auto-detected paths.

Usage:
    python scripts/win11/setup_zero_shell.py
    python scripts/win11/setup_zero_shell.py --device cuda --deck RED --stake WHITE
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any


def _detect_repo_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def _detect_pythonw(repo_dir: Path) -> str:
    candidates = [
        repo_dir / ".venv" / "Scripts" / "pythonw.exe",
        repo_dir / ".venv" / "Scripts" / "python.exe",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return str(candidates[0])


def _detect_checkpoint(repo_dir: Path) -> str:
    default_ckpt = repo_dir / "artifacts" / "entity_token_v36a_seg6.pt"
    if default_ckpt.exists():
        return str(default_ckpt)
    artifacts_dir = repo_dir / "artifacts"
    if artifacts_dir.is_dir():
        pts = sorted(artifacts_dir.glob("entity_token_v*.pt"))
        if pts:
            return str(pts[-1])
    return str(default_ckpt)


def _detect_target_dir(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit)
    appdata = os.environ.get("APPDATA")
    if not appdata:
        raise SystemExit(
            "APPDATA is not set. Specify --target-dir explicitly "
            "(e.g. --target-dir <BALATRO_MODS>/BalatroFSD_HUD)."
        )
    return Path(appdata) / "Balatro" / "Mods" / "BalatroFSD_HUD"


def build_hud_config(
    repo_dir: Path | str,
    *,
    pythonw_exe: str | None = None,
    checkpoint: str | None = None,
    url: str = "http://127.0.0.1:12346",
    device: str = "auto",
    delay_ms: int = 400,
    deck: str = "RED",
    stake: str = "WHITE",
    auto_launch: bool = True,
    start_paused: bool = False,
    auto_restart: bool = True,
) -> dict[str, Any]:
    """Build the canonical ``fsd_hud_config.json`` dictionary."""
    repo = Path(repo_dir).resolve()
    return {
        "repo_dir": str(repo),
        "pythonw_exe": str(pythonw_exe) if pythonw_exe else _detect_pythonw(repo),
        "checkpoint": str(checkpoint) if checkpoint else _detect_checkpoint(repo),
        "url": str(url),
        "device": str(device),
        "delay_ms": int(delay_ms),
        "deck": str(deck),
        "stake": str(stake),
        "auto_launch": bool(auto_launch),
        "start_paused": bool(start_paused),
        "auto_restart": bool(auto_restart),
    }


def install_zero_shell(
    repo_dir: Path | str,
    target_dir: Path | str,
    config: dict[str, Any],
) -> Path:
    """Copy ``mods/BalatroFSD_HUD`` into ``target_dir`` and write ``fsd_hud_config.json``."""
    repo = Path(repo_dir).resolve()
    src_dir = repo / "mods" / "BalatroFSD_HUD"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source HUD mod directory not found: {src_dir}")
    dst_dir = Path(target_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        dst = dst_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)
    config_path = dst_dir / "fsd_hud_config.json"
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return config_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Install BalatroFSD_HUD and generate fsd_hud_config.json for Zero-Shell launch."
    )
    parser.add_argument("--repo-dir", default=None, help="Repository root (auto-detected).")
    parser.add_argument(
        "--target-dir",
        default=None,
        help="Destination mod directory (default: %%APPDATA%%\\Balatro\\Mods\\BalatroFSD_HUD).",
    )
    parser.add_argument("--pythonw-exe", default=None, help="Path to pythonw.exe (auto-detected).")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint path (default: artifacts/entity_token_v36a_seg6.pt).",
    )
    parser.add_argument("--url", default="http://127.0.0.1:12346", help="BalatroBot RPC URL.")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Inference device (default: auto).",
    )
    parser.add_argument("--delay-ms", type=int, default=400, help="Auto mode delay ms (default: 400).")
    parser.add_argument("--deck", default="RED", help="Auto-restart deck (default: RED).")
    parser.add_argument("--stake", default="WHITE", help="Auto-restart stake (default: WHITE).")
    parser.add_argument(
        "--auto-launch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-launch agent when Balatro loads (default: true).",
    )
    parser.add_argument(
        "--start-paused",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Start agent paused until F8 is pressed (default: false).",
    )
    parser.add_argument(
        "--auto-restart",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-restart new run after GAME_OVER/win (default: true).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_dir = Path(args.repo_dir).resolve() if args.repo_dir else _detect_repo_dir()
    target_dir = _detect_target_dir(args.target_dir)
    config = build_hud_config(
        repo_dir,
        pythonw_exe=args.pythonw_exe,
        checkpoint=args.checkpoint,
        url=args.url,
        device=args.device,
        delay_ms=args.delay_ms,
        deck=args.deck,
        stake=args.stake,
        auto_launch=args.auto_launch,
        start_paused=args.start_paused,
        auto_restart=args.auto_restart,
    )
    config_path = install_zero_shell(repo_dir, target_dir, config)
    print(f"[zero-shell] Installed BalatroFSD_HUD to {target_dir}")
    print(f"[zero-shell] Wrote config: {config_path}")
    print(
        "[zero-shell] Launch Balatro from Steam to auto-start "
        "(F8: Pause/Run, F9: AutoRun, F10: Launch)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
