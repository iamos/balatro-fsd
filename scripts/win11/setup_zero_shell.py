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
    default_ckpt = repo_dir / "artifacts" / "entity_token_v43_p3_psp_seg1.pt"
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
    auto_sync_launch: bool = True,
    start_paused: bool = False,
    auto_restart: bool = True,
    auto_log_rotate: bool = True,
    state_source: str = "exporter",
    exporter_port: int = 47830,
    live_overlap_pimc: bool = True,
) -> dict[str, Any]:
    """Build the canonical ``fsd_hud_config.json`` dictionary."""
    repo = Path(repo_dir).resolve()
    normalized_state_source = str(state_source).strip().lower()
    if normalized_state_source not in ("balatrobot", "exporter"):
        normalized_state_source = "exporter"
    port = int(exporter_port)
    if port < 1 or port > 65535:
        port = 47830
    normalized_overlap = bool(live_overlap_pimc) and normalized_state_source == "exporter"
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
        "auto_sync_launch": bool(auto_sync_launch),
        "start_paused": bool(start_paused),
        "auto_restart": bool(auto_restart),
        "auto_log_rotate": bool(auto_log_rotate),
        "state_source": normalized_state_source,
        "exporter_port": port,
        "live_overlap_pimc": normalized_overlap,
    }


def _to_win_path(value: str | Path) -> str:
    s = str(value).replace("/", "\\")
    while len(s) > 3 and s.endswith("\\"):
        s = s[:-1]
    return s


def _vbs_escape(value: str) -> str:
    """Escape double quotes for VBScript string literals."""
    return str(value).replace('"', '""')


def _vbs_string(value: Any) -> str:
    """Encode a Python string as a VBScript expression safe for non-ASCII paths."""
    s = str(value)
    parts: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            parts.append('"' + "".join(buf) + '"')
            buf.clear()

    for ch in s:
        cp = ord(ch)
        if cp == 34:  # double quote
            buf.append('""')
        elif 32 <= cp <= 126:
            buf.append(ch)
        elif cp <= 0xFFFF:
            flush()
            parts.append(f"ChrW(&H{cp:04X})")
        else:
            v = cp - 0x10000
            hi = 0xD800 + (v // 1024)
            lo = 0xDC00 + (v % 1024)
            flush()
            parts.append(f"ChrW(&H{hi:04X})")
            parts.append(f"ChrW(&H{lo:04X})")
    flush()
    return " & ".join(parts) if parts else '""'


_DETACHED_WMI_VBS_TEMPLATE = """Option Explicit
Function BuildEnvVars(shell, srcPath)
    Dim dict, item, pos, name, value, keys, outArr, i, essential, expanded, essentialNames, procEnv
    Set dict = CreateObject("Scripting.Dictionary")
    dict.CompareMode = 1
    dict("PYTHONPATH") = srcPath
    dict("PYTHONUTF8") = "1"
    Set procEnv = shell.Environment("PROCESS")
    On Error Resume Next
    For Each item In procEnv
        If InStr(item, "=") > 0 Then
            pos = InStr(item, "=")
            name = Left(item, pos - 1)
            value = Mid(item, pos + 1)
            If Len(name) > 0 Then dict(name) = value
        Else
            name = CStr(item)
            expanded = shell.ExpandEnvironmentStrings("%" & name & "%")
            If Len(name) > 0 And expanded <> "%" & name & "%" Then dict(name) = expanded
        End If
    Next
    essentialNames = Array( _
        "SystemRoot", "windir", "PATH", "PATHEXT", "TEMP", "TMP", _
        "USERPROFILE", "APPDATA", "LOCALAPPDATA", "ProgramData", "ProgramFiles", _
        "ProgramFiles(x86)", "ProgramW6432", "CommonProgramFiles", "COMPUTERNAME", _
        "USERNAME", "HOMEDRIVE", "HOMEPATH", "OS", "COMSPEC", "SYSTEMDRIVE", _
        "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "CUDA_PATH", "CUDA_HOME", _
        "VIRTUAL_ENV", "HF_HOME", "TORCH_HOME", "BALATRO_FSD_REPO", "BALATRO_FSD_HUD_DIR")
    For Each essential In essentialNames
        expanded = shell.ExpandEnvironmentStrings("%" & essential & "%")
        If expanded <> "%" & essential & "%" Then
            If Not dict.Exists(essential) Then dict(essential) = expanded
        End If
    Next
    On Error GoTo 0
    dict("PYTHONPATH") = srcPath
    dict("PYTHONUTF8") = "1"
    keys = dict.Keys
    ReDim outArr(dict.Count - 1)
    For i = 0 To dict.Count - 1
        outArr(i) = keys(i) & "=" & dict(keys(i))
    Next
    BuildEnvVars = outArr
End Function
Dim envVars
Dim shell, env, wmi, startup, processClass, inParams, outParams, cmd
Set shell = CreateObject("WScript.Shell")
shell.CurrentDirectory = __CWD__
Set env = shell.Environment("PROCESS")
env("PYTHONPATH") = __SRC__
env("PYTHONUTF8") = "1"
cmd = __CMD__
envVars = BuildEnvVars(shell, __SRC__)
Set wmi = GetObject("winmgmts:\\\\.\\root\\cimv2")
Set startup = wmi.Get("Win32_ProcessStartup").SpawnInstance_()
startup.ShowWindow = 0
startup.CreateFlags = 1024
startup.EnvironmentVariables = envVars
Set processClass = wmi.Get("Win32_Process")
Set inParams = processClass.Methods_("Create").InParameters.SpawnInstance_()
inParams.CommandLine = cmd
inParams.CurrentDirectory = __CWD__
Set inParams.ProcessStartupInformation = startup
Set outParams = processClass.ExecMethod_("Create", inParams)
If outParams.ReturnValue <> 0 Then WScript.Quit 1
"""


def _render_detached_wmi_vbs(cmd_line: str, cwd: str, src_path: str) -> str:
    rendered = _DETACHED_WMI_VBS_TEMPLATE
    rendered = rendered.replace("__CWD__", _vbs_string(cwd))
    rendered = rendered.replace("__SRC__", _vbs_string(src_path))
    rendered = rendered.replace("__CMD__", _vbs_string(cmd_line))
    return rendered.replace("\n", "\r\n")


def _coerce_bool(value: Any, default: bool = False) -> bool:
    """Coerce JSON/PowerShell/CLI boolean-ish values without truthy-string bugs."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) != 0.0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1", "yes", "on"):
            return True
        if text in ("false", "0", "no", "off"):
            return False
    return bool(default)


def build_launch_vbs(config: dict[str, Any], target_dir: Path | str) -> str:
    """Generate a windowless VBScript launcher (``launch_agent.vbs``) for Windows 11.

    The launcher sets the process environment and delegates process creation to
    WMI ``Win32_Process.Create`` with ``ShowWindow = 0`` so the agent is not a
    child of Balatro/Steam's Job Object, avoiding console flashes and
    ``cmd.exe`` quote-stripping.
    """
    repo_win = _to_win_path(config["repo_dir"])
    mod_win = _to_win_path(target_dir)
    pythonw_win = _to_win_path(config["pythonw_exe"])
    ckpt_win = _to_win_path(config["checkpoint"])
    script_win = f"{repo_win}\\scripts\\run_balatrobot_agent.py"
    src_win = f"{repo_win}\\src"
    log_win = f"{mod_win}\\fsd_agent.log"
    lock_win = f"{mod_win}\\fsd_agent.lock"
    url = str(config.get("url", "http://127.0.0.1:12346"))
    device = str(config.get("device", "auto"))
    delay_ms = int(config.get("delay_ms", 400))
    deck = str(config.get("deck", "RED"))
    stake = str(config.get("stake", "WHITE"))
    state_source = str(config.get("state_source", "exporter")).strip().lower()
    if state_source not in ("balatrobot", "exporter"):
        state_source = "exporter"
    try:
        exporter_port = int(config.get("exporter_port", 47830))
    except (TypeError, ValueError):
        exporter_port = 47830
    if exporter_port < 1 or exporter_port > 65535:
        exporter_port = 47830
    auto_restart = _coerce_bool(config.get("auto_restart"), False)

    args = [
        f'"{pythonw_win}"',
        "-u",
        f'"{script_win}"',
        "--checkpoint",
        f'"{ckpt_win}"',
        "--url",
        f'"{url}"',
        "--device",
        f'"{device}"',
        "--mode",
        "auto",
        "--delay-ms",
        str(delay_ms),
        "--deck",
        f'"{deck}"',
        "--stake",
        f'"{stake}"',
        "--hud-dir",
        f'"{mod_win}"',
        "--log-file",
        f'"{log_win}"',
        "--wait-for-server",
        "--exit-on-disconnect",
        "--single-instance-lock",
        f'"{lock_win}"',
        "--state-source",
        state_source,
        "--exporter-port",
        str(exporter_port),
    ]
    if state_source == "exporter" and _coerce_bool(
        config.get("live_overlap_pimc"), True
    ):
        args.append("--live-overlap-pimc")
    if auto_restart:
        args.append("--auto-restart")
        args.append("--repeat-last-run")
    else:
        args.append("--no-auto-restart")
    if _coerce_bool(config.get("start_paused"), False):
        args.append("--start-paused")
    if _coerce_bool(config.get("auto_log_rotate"), True):
        args.append("--auto-log-rotate")
    else:
        args.append("--no-auto-log-rotate")

    cmd_line = " ".join(args)
    return _render_detached_wmi_vbs(cmd_line, repo_win, src_win)


def install_zero_shell(
    repo_dir: Path | str,
    target_dir: Path | str,
    config: dict[str, Any],
) -> Path:
    """Copy ``mods/BalatroFSD_HUD`` into ``target_dir`` and write config + VBS launcher."""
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
    vbs_path = dst_dir / "launch_agent.vbs"
    vbs_path.write_bytes(build_launch_vbs(config, dst_dir).encode("utf-8"))
    repo_meta_path = dst_dir / "fsd_repo_root.txt"
    repo_meta_path.write_text(str(repo) + "\n", encoding="utf-8")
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
        help="Checkpoint path (default: artifacts/entity_token_v43_p3_psp_seg1.pt).",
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
        "--auto-sync-launch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run scripts/win11/sync_and_launch_live.ps1 in the background on HUD load "
            "(default: true)."
        ),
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
    parser.add_argument(
        "--auto-log-rotate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Pass auto-rotating JSONL live logs under artifacts/live_logs/ to the "
            "launched agent (default: true; use --no-auto-log-rotate to disable)."
        ),
    )
    parser.add_argument(
        "--state-source",
        choices=["balatrobot", "exporter"],
        default="exporter",
        help=(
            "Live agent public-state source passed by HUD/Zero-Shell auto-launch "
            "(default: exporter; exporter failures fall back to balatrobot RPC "
            "by default)."
        ),
    )
    parser.add_argument(
        "--exporter-port",
        type=int,
        default=47830,
        help="Loopback TCP port for the exporter receiver when state-source=exporter.",
    )
    parser.add_argument(
        "--live-overlap-pimc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Pass --live-overlap-pimc when state-source=exporter "
            "(default: true; use --no-live-overlap-pimc to opt out)."
        ),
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
        auto_sync_launch=args.auto_sync_launch,
        start_paused=args.start_paused,
        auto_restart=args.auto_restart,
        auto_log_rotate=args.auto_log_rotate,
        state_source=args.state_source,
        exporter_port=args.exporter_port,
        live_overlap_pimc=args.live_overlap_pimc,
    )
    config_path = install_zero_shell(repo_dir, target_dir, config)
    print(f"[zero-shell] Installed BalatroFSD_HUD to {target_dir}")
    print(f"[zero-shell] Wrote config: {config_path}")
    print(f"[zero-shell] Wrote repo metadata: {Path(target_dir) / 'fsd_repo_root.txt'}")
    print(f"[zero-shell] Wrote launcher: {Path(target_dir) / 'launch_agent.vbs'}")
    print(
        "[zero-shell] Launch Balatro from Steam to auto-start "
        "(F8: Pause/Run, F9: AutoRun, F10: Launch)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
