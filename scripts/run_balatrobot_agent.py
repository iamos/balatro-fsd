#!/usr/bin/env python3
"""Drive live Balatro on Windows 11 via the coder/balatrobot JSON-RPC 2.0 API.

Usage examples:
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> --url \
        http://127.0.0.1:12346 --device auto --mode step
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> \
        --dump-gamestate gamestate.json
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> --dry-run
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> --mode auto \
        --auto-restart --deck RED --stake WHITE
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
import traceback
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.balatrobot_adapter import (
    ActionTranslator,
    BalatroBotProtocolError,
    BalatroBotRPCClient,
    BalatroBotRPCError,
    BalatroBotTransportError,
    RPCCommand,
    StateTranslationError,
    StateTranslator,
    raw_gamestate_state,
    snapshot_has_pack_cards,
    snapshot_pack_cards,
    terminal_outcome_for_gamestate,
)
from balatro_fsd.schema import ActionDecision, OperationMode
from balatro_fsd.strategy.combat_physics import compute_physics_probe_py
from balatro_fsd.strategy.joker_reorder import (
    compute_joker_reorder,
    format_joker_reorder_log,
)

HUD_STATE_FILENAME = "fsd_hud_state.json"
HUD_CONTROL_FILENAME = "fsd_hud_control.json"
MAX_HUD_CONTROL_BYTES = 64 * 1024
REFUSAL_BACKOFF_BASE_S = 0.02
REFUSAL_BACKOFF_MAX_S = 0.25
IDLE_BACKOFF_MIN_S = 0.05


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant not allowed: {token}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BalatroBot JSON-RPC 2.0 live adapter for Balatro FSD checkpoints."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to a token-transformer checkpoint (e.g. entity_token_v36a_seg6.pt).",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:12346",
        help="BalatroBot JSON-RPC endpoint URL (default: http://127.0.0.1:12346).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Inference device (auto prefers CUDA, then MPS, then CPU).",
    )
    parser.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefer EMA weights when present in the checkpoint (default: enabled).",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "step"],
        default="step",
        help="Execution pacing: 'step' waits for Enter per action; 'auto' runs continuously.",
    )
    parser.add_argument(
        "--delay-ms",
        type=float,
        default=300.0,
        help="Delay between auto-mode steps in milliseconds (default: 300).",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=30.0,
        help="JSON-RPC connection/read timeout in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Maximum steps to execute (0 = unlimited).",
    )
    parser.add_argument(
        "--auto-restart",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Automatically start a new run via balatrobot 'start' RPC on game_over/win.",
    )
    parser.add_argument(
        "--restart-delay-s",
        type=float,
        default=2.0,
        help="Delay in seconds before calling 'start' RPC on auto-restart (default: 2.0).",
    )
    parser.add_argument(
        "--menu-wait-s",
        type=float,
        default=10.0,
        help="Max seconds to poll gamestate for MENU after menu() RPC on auto-restart (default: 10.0).",
    )
    parser.add_argument(
        "--menu-poll-s",
        type=float,
        default=0.2,
        help="Poll interval in seconds while waiting for MENU state (default: 0.2).",
    )
    parser.add_argument(
        "--menu-stable-polls",
        type=int,
        default=2,
        help=(
            "Consecutive MENU gamestate polls required before start() during a "
            "transition (default: 2)."
        ),
    )
    parser.add_argument(
        "--menu-cooldown-s",
        type=float,
        default=0.5,
        help=(
            "Minimum wall-clock cooldown in seconds after menu() before start() "
            "is allowed (default: 0.5)."
        ),
    )
    parser.add_argument(
        "--post-start-cooldown-s",
        type=float,
        default=4.5,
        help=(
            "Wall-clock cooldown in seconds after start() during which stale "
            "terminal states and duplicate transitions are ignored (default: 4.5)."
        ),
    )
    parser.add_argument(
        "--pack-wait-s",
        type=float,
        default=10.0,
        help=(
            "Max seconds to poll gamestate when pack_opening has zero materialized "
            "pack cards before logging a warning and withholding actions (default: 10.0)."
        ),
    )
    parser.add_argument(
        "--pack-poll-s",
        type=float,
        default=0.2,
        help="Poll interval in seconds while waiting for pack cards to materialize (default: 0.2).",
    )
    parser.add_argument(
        "--wait-for-server",
        action="store_true",
        help="Poll health endpoint until BalatroBot server is ready (up to --wait-for-server-timeout-s).",
    )
    parser.add_argument(
        "--wait-for-server-timeout-s",
        type=float,
        default=30.0,
        help="Max seconds to wait for server health when --wait-for-server is set (default: 30.0).",
    )
    parser.add_argument(
        "--wait-for-server-poll-s",
        type=float,
        default=0.5,
        help="Poll interval in seconds when waiting for server health (default: 0.5).",
    )
    parser.add_argument(
        "--exit-on-disconnect",
        action="store_true",
        help="Exit cleanly (code 0) after --disconnect-threshold consecutive RPC failures.",
    )
    parser.add_argument(
        "--disconnect-threshold",
        type=int,
        default=5,
        help="Consecutive RPC failures before exiting when --exit-on-disconnect is set (default: 5).",
    )
    parser.add_argument(
        "--single-instance-lock",
        default=None,
        metavar="PATH",
        help="PID lock file path to prevent duplicate agent processes (removed on exit).",
    )
    parser.add_argument(
        "--start-paused",
        action="store_true",
        help="Start in PAUSED state waiting for HUD F8 resume signal.",
    )
    parser.add_argument(
        "--deck",
        default="RED",
        help="Deck name for --auto-restart 'start' RPC (default: RED).",
    )
    parser.add_argument(
        "--stake",
        default="WHITE",
        help="Stake name for --auto-restart 'start' RPC (default: WHITE).",
    )
    parser.add_argument(
        "--seed",
        default=None,
        help="Optional fixed seed for --auto-restart 'start' RPC (default: random).",
    )
    parser.add_argument(
        "--hud-dir",
        default=None,
        metavar="DIR",
        help=(
            "Directory for BalatroFSD_HUD state/control JSON files "
            "(auto-detects %%APPDATA%%\\Balatro\\Mods\\BalatroFSD_HUD on Windows)."
        ),
    )
    parser.add_argument(
        "--hud-state-path",
        default=None,
        metavar="JSON_PATH",
        help="Explicit path for fsd_hud_state.json (control file defaults to sibling).",
    )
    parser.add_argument(
        "--dump-gamestate",
        default=None,
        metavar="JSON_PATH",
        help="Fetch the raw gamestate JSON once, write it to JSON_PATH, and exit.",
    )
    parser.add_argument(
        "--auto-joker-reorder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Automatically apply the Rust-solver parity joker reorder "
            "(rearrange RPC) immediately before PlayHand (default: enabled; "
            "use --no-auto-joker-reorder to disable)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run inference and print the chosen action/latency without sending action RPCs.",
    )
    parser.add_argument(
        "--log-jsonl",
        default=None,
        metavar="PATH",
        help="Append one JSON line per step (timestamp, state summary, action, timings).",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        metavar="PATH",
        help="Redirect stdout/stderr to a UTF-8 line-buffered log file (for pythonw.exe).",
    )
    return parser


def _configure_stdio_logging(log_file: str | None) -> tuple[Any, Any, list[Any]]:
    """Safely redirect ``sys.stdout``/``sys.stderr`` for ``pythonw.exe`` and ``--log-file``.

    Returns ``(orig_stdout, orig_stderr, handles_to_close)`` for restoration in ``finally``.
    """
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    handles: list[Any] = []
    if log_file:
        path = Path(log_file)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        fh = path.open("a", encoding="utf-8", errors="replace", buffering=1)  # noqa: SIM115
        handles.append(fh)
        sys.stdout = fh
        sys.stderr = fh
    else:
        if sys.stdout is None or sys.stderr is None:
            devnull = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
            handles.append(devnull)
            if sys.stdout is None:
                sys.stdout = devnull
            if sys.stderr is None:
                sys.stderr = devnull
    return orig_stdout, orig_stderr, handles


def _restore_stdio_logging(orig_stdout: Any, orig_stderr: Any, handles: list[Any]) -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "flush"):
            with contextlib.suppress(Exception):
                stream.flush()
    sys.stdout = orig_stdout
    sys.stderr = orig_stderr
    for fh in handles:
        with contextlib.suppress(Exception):
            fh.close()


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def resolve_hud_paths(
    hud_dir: str | None = None,
    hud_state_path: str | None = None,
) -> tuple[Path | None, Path | None]:
    """Resolve ``(state_path, control_path)`` for BalatroFSD_HUD integration."""
    if hud_state_path:
        state_path = Path(hud_state_path)
        control_path = state_path.parent / HUD_CONTROL_FILENAME
        return state_path, control_path
    if hud_dir:
        d = Path(hud_dir)
        return d / HUD_STATE_FILENAME, d / HUD_CONTROL_FILENAME
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidate = Path(appdata) / "Balatro" / "Mods" / "BalatroFSD_HUD"
        if candidate.is_dir():
            return candidate / HUD_STATE_FILENAME, candidate / HUD_CONTROL_FILENAME
    return None, None


def write_hud_state(path: Path | None, payload: dict[str, Any]) -> None:
    """Atomically write HUD state JSON; never crashes the agent loop on I/O errors."""
    if path is None:
        return
    try:
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        tmp_path.write_text(data, encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError:
        return


def read_hud_control(path: Path | None) -> dict[str, Any] | None:
    """Safely read HUD control JSON written by F8/F9 hotkeys inside Balatro."""
    if path is None:
        return None
    try:
        if not path.is_file():
            return None
        with path.open("rb") as fh:
            raw_bytes = fh.read(MAX_HUD_CONTROL_BYTES + 1)
        if len(raw_bytes) > MAX_HUD_CONTROL_BYTES:
            return None
        text = raw_bytes.decode("utf-8")
        if not text.strip():
            return None
        parsed = json.loads(text, parse_constant=_reject_json_constant)
        if isinstance(parsed, dict):
            return parsed
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        RecursionError,
        MemoryError,
    ):
        return None
    except Exception:
        return None
    return None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _append_jsonl(path: str | None, record: dict[str, Any]) -> None:
    if not path:
        return
    out = Path(path)
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def _state_summary(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "phase": snapshot.get("phase"),
        "ante": snapshot.get("ante"),
        "round": snapshot.get("round"),
        "dollars": snapshot.get("dollars"),
        "hands_left": snapshot.get("hands_left"),
        "discards_left": snapshot.get("discards_left"),
        "hand_size": len(snapshot.get("hand") or []),
        "jokers": len(snapshot.get("jokers") or []),
        "consumables": len(snapshot.get("consumables") or []),
        "shop_items": len(snapshot.get("shop_items") or []),
        "pack_cards": len(snapshot.get("pack_cards") or []),
    }


def _action_label(action: list[Any] | None) -> str:
    if not action:
        return "-"
    op = str(action[0])
    if len(action) == 1:
        return op
    if op in ("PlayHand", "Discard") and isinstance(action[1], list):
        return f"{op} {action[1]}"
    return json.dumps(action, ensure_ascii=False, separators=(",", ":"))


def _selected_hand_targets(action: list[Any] | None) -> list[int]:
    """Return explicit hand-card targets from a PickPackCard/UseConsumable action."""
    if not action or len(action) < 3:
        return []
    if str(action[0]) not in ("PickPackCard", "UseConsumable"):
        return []
    targets = action[2]
    if not isinstance(targets, (list, tuple)):
        return []
    out: list[int] = []
    for raw in targets:
        try:
            out.append(int(raw))
        except (TypeError, ValueError):
            continue
    return out


def _target_telemetry(
    action: list[Any] | None,
    model_target_info: Mapping[str, Any] | None,
    *,
    used_fallback: bool,
) -> dict[str, Any]:
    """Describe chosen hand targets and whether they came from the model head."""
    op = str(action[0]) if action else ""
    hand_targets = _selected_hand_targets(action)
    raw_mask = 0
    model_source = "none"
    model_targets: list[int] | None = None
    if isinstance(model_target_info, Mapping):
        try:
            raw_mask = int(model_target_info.get("card_target_mask", 0) or 0) & 0xFFFF
        except (TypeError, ValueError):
            raw_mask = 0
        raw_model_targets = model_target_info.get("hand_targets")
        if isinstance(raw_model_targets, (list, tuple)):
            model_targets = [int(v) for v in raw_model_targets if isinstance(v, (int, float))]
        model_source = str(model_target_info.get("target_source") or "none")
    source = "none"
    if op in ("PickPackCard", "UseConsumable"):
        if hand_targets:
            if (
                model_source == "model"
                and model_targets is not None
                and model_targets == hand_targets
            ):
                source = "model"
            elif used_fallback and model_source != "model":
                source = "fallback"
            elif used_fallback and model_targets != hand_targets:
                source = "fallback"
            else:
                source = "model"
        elif model_source == "model":
            source = "model"
    derived_mask = 0
    for idx in hand_targets:
        if 0 <= idx < 16:
            derived_mask |= 1 << idx
    if op in ("PickPackCard", "UseConsumable") and hand_targets:
        if not (
            model_source == "model"
            and model_targets is not None
            and model_targets == hand_targets
            and raw_mask != 0
        ):
            raw_mask = derived_mask
    elif raw_mask == 0 and hand_targets:
        raw_mask = derived_mask
    return {
        "hand_targets": hand_targets,
        "target_source": source,
        "target_mask": int(raw_mask),
    }


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == 259  # STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class SingleInstanceLock:
    """PID-backed single-instance lock using atomic O_CREAT|O_EXCL acquisition."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.pid = os.getpid()
        self.started_at = time.time()
        self.updated_at = self.started_at
        self._acquired = False

    def _payload(self) -> bytes:
        return json.dumps(
            {
                "pid": self.pid,
                "started_at": self.started_at,
                "updated_at": self.updated_at,
                "heartbeat_at": self.updated_at,
            },
            separators=(",", ":"),
        ).encode("utf-8")

    def _create_exclusive(self) -> bool:
        fd = os.open(
            str(self.path),
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o644,
        )
        try:
            payload = self._payload()
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        self._acquired = True
        return True

    def _read_owner(self) -> tuple[int, str | None]:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError:
            return 0, None
        try:
            existing = json.loads(raw)
            old_pid = int(existing.get("pid", 0)) if isinstance(existing, dict) else 0
        except (ValueError, TypeError, json.JSONDecodeError):
            old_pid = 0
        return old_pid, raw

    def acquire(self) -> bool:
        try:
            if self.path.parent and not self.path.parent.exists():
                self.path.parent.mkdir(parents=True, exist_ok=True)
            # First attempt is the common no-contention atomic create path.
            try:
                return self._create_exclusive()
            except FileExistsError:
                pass
            for _ in range(3):
                old_pid, raw_before = self._read_owner()
                if raw_before is None:
                    # Owner released between attempts; retry exclusive create.
                    try:
                        return self._create_exclusive()
                    except FileExistsError:
                        continue
                if old_pid and _is_pid_alive(old_pid):
                    return False
                # Stale/dead lock: serialize stale removal with a secondary atomic
                # guard so two reclaimers cannot unlink each other's fresh lock.
                reclaim_path = self.path.with_name(f".{self.path.name}.reclaim")
                try:
                    guard_fd = os.open(
                        str(reclaim_path),
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                        0o644,
                    )
                except FileExistsError:
                    return False
                except OSError:
                    return False
                try:
                    current_pid, raw_after = self._read_owner()
                    if raw_after is not None and raw_after != raw_before:
                        continue
                    if current_pid and _is_pid_alive(current_pid):
                        return False
                    try:
                        self.path.unlink()
                    except FileNotFoundError:
                        pass
                    try:
                        return self._create_exclusive()
                    except FileExistsError:
                        continue
                finally:
                    os.close(guard_fd)
                    try:
                        reclaim_path.unlink()
                    except OSError:
                        pass
            return False
        except OSError:
            return False

    def refresh(self) -> bool:
        """Refresh lock heartbeat while held; never overwrites another owner's lock."""
        if not self._acquired:
            return False
        try:
            owner, _raw = self._read_owner()
            if owner != self.pid:
                return False
            self.updated_at = time.time()
            tmp_path = self.path.with_name(f".{self.path.name}.tmp.{self.pid}")
            tmp_path.write_text(self._payload().decode("utf-8"), encoding="utf-8")
            os.replace(tmp_path, self.path)
            return True
        except OSError:
            return False

    def release(self) -> None:
        if not self._acquired:
            return
        try:
            if self.path.exists():
                owner, _raw = self._read_owner()
                if owner == self.pid:
                    self.path.unlink(missing_ok=True)
        except OSError:
            pass
        self._acquired = False


class TransitionState:
    """Single-owner transition/cooldown state machine for live auto-restart paths."""

    def __init__(self, *, post_start_cooldown_s: float = 4.5) -> None:
        self.transition_in_progress = False
        self.post_start_cooldown_s = max(0.0, float(post_start_cooldown_s))
        self.post_start_cooldown_until = 0.0
        self.last_start_at = 0.0
        self.transition_count = 0
        self.blocked_transition_count = 0

    def in_post_start_cooldown(self, now: float | None = None) -> bool:
        if self.post_start_cooldown_until <= 0.0:
            return False
        current = time.monotonic() if now is None else float(now)
        return current < self.post_start_cooldown_until

    def post_start_cooldown_remaining_s(self, now: float | None = None) -> float:
        if not self.in_post_start_cooldown(now):
            return 0.0
        current = time.monotonic() if now is None else float(now)
        return max(0.0, self.post_start_cooldown_until - current)

    def try_begin_transition(self, now: float | None = None) -> bool:
        if self.transition_in_progress or self.in_post_start_cooldown(now):
            self.blocked_transition_count += 1
            return False
        self.transition_in_progress = True
        return True

    def end_transition(self) -> None:
        self.transition_in_progress = False

    def mark_started(self, now: float | None = None) -> None:
        current = time.monotonic() if now is None else float(now)
        self.last_start_at = current
        self.post_start_cooldown_until = current + self.post_start_cooldown_s
        self.transition_count += 1

    def reset_cooldown(self) -> None:
        self.post_start_cooldown_until = 0.0


def wait_for_server(
    client: BalatroBotRPCClient,
    *,
    timeout_s: float = 30.0,
    poll_s: float = 0.5,
) -> bool:
    """Poll ``health`` endpoint until ready or ``timeout_s`` elapses."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        try:
            client.check_health()
            return True
        except (BalatroBotRPCError, BalatroBotTransportError, BalatroBotProtocolError):
            if time.monotonic() >= deadline:
                return False
            if poll_s > 0:
                time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))


def _restart_run(
    client: BalatroBotRPCClient,
    *,
    deck: str,
    stake: str,
    seed: str | None = None,
    menu_timeout_s: float = 10.0,
    menu_poll_s: float = 0.2,
    menu_stable_polls: int = 2,
    menu_cooldown_s: float = 0.5,
    transition_state: TransitionState | None = None,
) -> bool:
    """Safely restart via ``menu()`` -> stable MENU polls + cooldown -> ``start()``.

    Calling ``start()`` directly from ``GAME_OVER`` triggers a ``viewed_back`` nil
    index error inside coder/balatrobot ``endpoints/start.lua``. Requires consecutive
    ``MENU`` gamestate polls and a minimum wall-clock cooldown before start so low-FPS
    transitions cannot overlap. Returns ``False`` when blocked by an in-progress or
    post-start cooldown transition (no RPC sent).
    """
    state = transition_state
    if state is not None and not state.try_begin_transition():
        return False
    try:
        t_menu = time.monotonic()
        try:
            client.menu()
        except BalatroBotRPCError as exc:
            err_name = (exc.error_name or "").upper()
            if "INVALID_STATE" not in err_name and exc.code != -32002:
                raise

        required_stable = max(1, int(menu_stable_polls))
        min_cooldown = max(0.0, float(menu_cooldown_s))
        deadline = t_menu + max(float(menu_timeout_s), min_cooldown + 0.001)
        stable_count = 0
        in_menu = False
        while True:
            if state is not None and not state.transition_in_progress:
                return False
            gs = client.gamestate()
            cur_state = str(gs.get("state") or gs.get("phase") or "").upper()
            if cur_state == "MENU":
                stable_count += 1
            else:
                stable_count = 0
            now = time.monotonic()
            if stable_count >= required_stable and (now - t_menu) >= min_cooldown:
                in_menu = True
                break
            if now >= deadline:
                break
            remaining = max(0.0, deadline - now)
            if menu_poll_s > 0:
                time.sleep(min(menu_poll_s, remaining))
            else:
                time.sleep(min(0.01, remaining))

        if not in_menu:
            raise BalatroBotTransportError(
                f"timed out waiting for {required_stable} stable MENU poll(s) + "
                f"{min_cooldown:.2f}s cooldown after {menu_timeout_s:.1f}s before start()"
            )
        if state is not None and state.in_post_start_cooldown():
            return False
        client.start(deck=deck, stake=stake, seed=seed)
        if state is not None:
            state.mark_started()
        return True
    finally:
        if state is not None:
            state.end_transition()


_RANK_SHORT: dict[str, str] = {
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9",
    "10": "10",
    "Jack": "J",
    "Queen": "Q",
    "King": "K",
    "Ace": "A",
}
_SUIT_SHORT: dict[str, str] = {
    "Hearts": "H",
    "Diamonds": "D",
    "Clubs": "C",
    "Spades": "S",
}


def _short_card_label(card: dict[str, Any], fallback_idx: int) -> str:
    rank = str(card.get("rank") or "")
    suit = str(card.get("suit") or "")
    r = _RANK_SHORT.get(rank, "")
    s = _SUIT_SHORT.get(suit, "")
    if r and s:
        return f"{r}{s}"
    name = str(card.get("name") or card.get("key") or f"#{fallback_idx}")
    return name


def _item_display_name(items: list[dict[str, Any]], idx: int, fallback: str) -> str:
    if 0 <= idx < len(items):
        item = items[idx]
        name = str(item.get("name") or "").strip()
        if name:
            return name
        key = str(item.get("key") or "").strip()
        if key:
            return key
    return fallback


def describe_action(
    action: list[Any] | None,
    snapshot: dict[str, Any],
    *,
    joker_reorder: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return human-readable diegetic UI metadata for a canonical action.

    When ``joker_reorder`` is supplied for a PlayHand/Discard action, the plan
    (before/after order, swaps, estimated score delta, log line) is included in
    the returned metadata for logs and HUD-compatible consumers.
    """
    if not action:
        return {
            "action_kind": "other",
            "action_label": "-",
            "target_area": "none",
            "target_indices": [],
        }
    op = str(action[0])
    hand = list(snapshot.get("hand") or [])
    jokers = list(snapshot.get("jokers") or [])
    consumables = list(snapshot.get("consumables") or [])
    shop_items = list(snapshot.get("shop_items") or [])
    vouchers = list(snapshot.get("shop_vouchers") or [])
    boosters = list(snapshot.get("shop_boosters") or [])
    pack_cards = list(snapshot.get("pack_cards") or [])

    if op in ("PlayHand", "Discard"):
        indices = [int(i) for i in (action[1] if len(action) > 1 and isinstance(action[1], list) else [])]
        cards_txt = " ".join(
            _short_card_label(hand[i], i) if 0 <= i < len(hand) else f"#{i}"
            for i in indices
        )
        prefix = "Play" if op == "PlayHand" else "Discard"
        kind = "play" if op == "PlayHand" else "discard"
        result = {
            "action_kind": kind,
            "action_label": f"{prefix} {cards_txt}".strip(),
            "target_area": "hand",
            "target_indices": indices,
        }
        if joker_reorder is not None:
            result["joker_reorder"] = dict(joker_reorder)
            result["joker_reorder_log"] = format_joker_reorder_log(joker_reorder)
        return result
    if op == "SelectBlind":
        slot = str(snapshot.get("blind_on_deck") or "").strip()
        label = f"Select {slot} Blind" if slot else "Select Blind"
        return {
            "action_kind": "select",
            "action_label": label,
            "target_area": "none",
            "target_indices": [],
        }
    if op == "SkipBlind":
        return {
            "action_kind": "skip",
            "action_label": "Skip Blind",
            "target_area": "none",
            "target_indices": [],
        }
    if op == "CashOut":
        return {
            "action_kind": "cash_out",
            "action_label": "Cash Out",
            "target_area": "none",
            "target_indices": [],
        }
    if op == "Reroll":
        return {
            "action_kind": "reroll",
            "action_label": "Reroll Shop",
            "target_area": "none",
            "target_indices": [],
        }
    if op == "NextRound":
        return {
            "action_kind": "next_round",
            "action_label": "Next Round",
            "target_area": "none",
            "target_indices": [],
        }
    if op == "SkipPack":
        return {
            "action_kind": "skip",
            "action_label": "Skip Pack",
            "target_area": "none",
            "target_indices": [],
        }
    if op in ("BuyCard", "BuyAndUse") and len(action) >= 2:
        idx = int(action[1])
        name = _item_display_name(shop_items, idx, f"Item #{idx}")
        verb = "Buy & Use" if op == "BuyAndUse" else "Buy"
        return {
            "action_kind": "buy",
            "action_label": f"{verb} {name}",
            "target_area": "shop",
            "target_indices": [idx],
        }
    if op == "RedeemVoucher" and len(action) >= 2:
        idx = int(action[1])
        name = _item_display_name(vouchers, idx, f"Voucher #{idx}")
        return {
            "action_kind": "buy",
            "action_label": f"Redeem {name}",
            "target_area": "shop",
            "target_indices": [idx],
        }
    if op == "OpenBooster" and len(action) >= 2:
        idx = int(action[1])
        name = _item_display_name(boosters, idx, f"Booster #{idx}")
        return {
            "action_kind": "buy",
            "action_label": f"Open {name}",
            "target_area": "shop",
            "target_indices": [idx],
        }
    if op == "UseConsumable" and len(action) >= 2:
        idx = int(action[1])
        name = _item_display_name(consumables, idx, f"Consumable #{idx}")
        return {
            "action_kind": "use",
            "action_label": f"Use {name}",
            "target_area": "consumables",
            "target_indices": [idx],
            "hand_targets": _selected_hand_targets(action),
        }
    if op == "SellCard" and len(action) >= 3:
        area = str(action[1])
        idx = int(action[2])
        items = jokers if area == "jokers" else consumables
        name = _item_display_name(items, idx, f"{area[:-1].title()} #{idx}")
        return {
            "action_kind": "sell",
            "action_label": f"Sell {name}",
            "target_area": area if area in ("jokers", "consumables") else "none",
            "target_indices": [idx],
        }
    if op == "PickPackCard" and len(action) >= 2:
        idx = int(action[1])
        name = _item_display_name(pack_cards, idx, f"Pack #{idx}")
        return {
            "action_kind": "pack",
            "action_label": f"Pick {name}",
            "target_area": "pack",
            "target_indices": [idx],
            "hand_targets": _selected_hand_targets(action),
        }
    return {
        "action_kind": "other",
        "action_label": _action_label(action),
        "target_area": "none",
        "target_indices": [],
    }


def _action_key(action: list[Any]) -> str:
    return json.dumps(action, ensure_ascii=False, separators=(",", ":"))


def _gamestate_fingerprint(snapshot: dict[str, Any]) -> str:
    payload = {
        "phase": snapshot.get("phase"),
        "ante": snapshot.get("ante"),
        "round": snapshot.get("round"),
        "dollars": snapshot.get("dollars"),
        "hands_left": snapshot.get("hands_left"),
        "discards_left": snapshot.get("discards_left"),
        "chips": snapshot.get("chips"),
        "blind_chips": snapshot.get("blind_chips"),
        "hand": [
            (c.get("sort_id"), c.get("rank"), c.get("suit"))
            for c in (snapshot.get("hand") or [])
        ],
        "jokers": [j.get("key") for j in (snapshot.get("jokers") or [])],
        "consumables": [c.get("key") for c in (snapshot.get("consumables") or [])],
        "shop": [s.get("key") for s in (snapshot.get("shop_items") or [])],
        "pack": [p.get("key") for p in (snapshot.get("pack_cards") or [])],
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _enumerate_mask_fallbacks(
    snapshot: dict[str, Any], mask: dict[str, Any]
) -> list[list[Any]]:
    """Return ordered legal fallback actions from the canonical mask."""
    out: list[list[Any]] = []
    if mask.get("can_play_hand") and (snapshot.get("hand") or []):
        forced = list(mask.get("forced_hand_indices") or [])
        picks = forced[:5] if forced else [0]
        out.append(["PlayHand", picks])
    if mask.get("can_discard") and (snapshot.get("hand") or []):
        forced = list(mask.get("forced_hand_indices") or [])
        picks = list(forced)
        for i in range(len(snapshot.get("hand") or [])):
            if len(picks) >= 5:
                break
            if i not in picks:
                picks.append(i)
        if picks:
            out.append(["Discard", picks[:5]])
    if mask.get("can_select_blind"):
        out.append(["SelectBlind"])
    if mask.get("can_skip_blind"):
        out.append(["SkipBlind"])
    if mask.get("can_cash_out"):
        out.append(["CashOut"])
    if mask.get("can_next_round"):
        out.append(["NextRound"])
    if mask.get("can_skip_pack") and snapshot_has_pack_cards(snapshot):
        out.append(["SkipPack"])
    out.extend(["BuyCard", int(idx)] for idx in mask.get("buyable_shop_indices") or [])
    if mask.get("can_reroll"):
        out.append(["Reroll"])
    if snapshot_has_pack_cards(snapshot):
        out.extend(
            ["PickPackCard", int(choice["index"]), choice.get("targets")]
            for choice in mask.get("pickable_pack_choices") or []
            if isinstance(choice, dict) and "index" in choice
        )
    return out


def select_safe_plan(
    decision: ActionDecision,
    snapshot: dict[str, Any],
    mask: dict[str, Any],
    translator: ActionTranslator,
    *,
    rejected_actions: set[str] | None = None,
) -> tuple[list[Any] | None, list[RPCCommand] | None, bool, str | None]:
    """Pick the model action if valid & not rejected, else next legal non-rejected action.

    Returns ``(action, commands, used_fallback, note)``. The translator validates every
    candidate before any RPC command can be returned; illegal candidates are never sent.
    """
    rejected = rejected_actions or set()
    notes: list[str] = []
    candidates: list[list[Any]] = []
    if decision.action is not None:
        candidates.append(list(decision.action))
    for proposal in decision.proposals:
        act = list(proposal.action)
        if act not in candidates:
            candidates.append(act)
    for idx, candidate in enumerate(candidates):
        if _action_key(candidate) in rejected:
            notes.append(f"candidate[{idx}] previously refused")
            continue
        try:
            commands = translator.translate(candidate, snapshot=snapshot, mask=mask)
        except Exception as exc:  # ActionTranslationError subclasses
            notes.append(f"candidate[{idx}] refused: {type(exc).__name__}: {exc}")
            continue
        used_fallback = candidate != decision.action
        note = "; ".join(notes) if notes else None
        return candidate, commands, used_fallback, note

    fallback_pool: list[list[Any]] = []
    fb = translator.fallback_action(snapshot, mask)
    if fb is not None:
        fallback_pool.append(list(fb))
    for act in _enumerate_mask_fallbacks(snapshot, mask):
        if act not in fallback_pool:
            fallback_pool.append(act)
    for candidate in fallback_pool:
        if _action_key(candidate) in rejected:
            continue
        try:
            commands = translator.translate(candidate, snapshot=snapshot, mask=mask)
            notes.append("using deterministic mask fallback")
            return candidate, commands, True, "; ".join(notes)
        except Exception as exc:
            notes.append(f"fallback refused: {type(exc).__name__}: {exc}")
    return None, None, False, "; ".join(notes) if notes else "no legal action available"


def _format_commands(commands: list[RPCCommand]) -> str:
    return ", ".join(
        f"{cmd.method}({json.dumps(cmd.params, ensure_ascii=False, separators=(',', ':'))})"
        for cmd in commands
    )


def _dump_gamestate(client: BalatroBotRPCClient, out_path: str) -> int:
    try:
        gamestate = client.gamestate()
    except (BalatroBotRPCError, BalatroBotTransportError, BalatroBotProtocolError) as exc:
        print(f"[balatrobot] gamestate dump failed: {exc}", file=sys.stderr)
        return 1
    path = Path(out_path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(gamestate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[balatrobot] saved raw gamestate to {path}")
    return 0


def run_agent(argv: list[str] | None = None) -> int:
    # Ensure argparse never crashes with AttributeError when stdout/stderr are None (pythonw.exe).
    guard_orig_out, guard_orig_err, guard_handles = _configure_stdio_logging(None)
    log_orig_out: Any = None
    log_orig_err: Any = None
    log_handles: list[Any] = []
    try:
        parser = build_parser()
        args = parser.parse_args(argv)
        if args.log_file:
            log_orig_out, log_orig_err, log_handles = _configure_stdio_logging(args.log_file)
        if args.max_steps < 0:
            parser.error("--max-steps must be >= 0")
        if args.menu_stable_polls < 1:
            parser.error("--menu-stable-polls must be >= 1")
        if args.disconnect_threshold < 1:
            parser.error("--disconnect-threshold must be >= 1")

        def _validate_float_arg(flag: str, value: float, *, positive: bool) -> None:
            if not math.isfinite(value):
                parser.error(f"{flag} must be a finite number")
            if positive:
                if value <= 0:
                    parser.error(f"{flag} must be > 0")
            elif value < 0:
                parser.error(f"{flag} must be >= 0")

        _validate_float_arg("--delay-ms", args.delay_ms, positive=False)
        _validate_float_arg("--timeout-s", args.timeout_s, positive=True)
        _validate_float_arg("--restart-delay-s", args.restart_delay_s, positive=False)
        _validate_float_arg("--menu-wait-s", args.menu_wait_s, positive=False)
        _validate_float_arg("--menu-poll-s", args.menu_poll_s, positive=False)
        _validate_float_arg("--menu-cooldown-s", args.menu_cooldown_s, positive=False)
        _validate_float_arg(
            "--post-start-cooldown-s", args.post_start_cooldown_s, positive=False
        )
        _validate_float_arg("--pack-wait-s", args.pack_wait_s, positive=False)
        _validate_float_arg("--pack-poll-s", args.pack_poll_s, positive=True)
        _validate_float_arg(
            "--wait-for-server-timeout-s", args.wait_for_server_timeout_s, positive=False
        )
        _validate_float_arg(
            "--wait-for-server-poll-s", args.wait_for_server_poll_s, positive=True
        )

        lock: SingleInstanceLock | None = None
        if args.single_instance_lock:
            lock = SingleInstanceLock(args.single_instance_lock)
            if not lock.acquire():
                print(
                    f"[balatrobot] another instance holds lock {args.single_instance_lock}; exiting.",
                    flush=True,
                )
                return 0

        try:
            return _run_agent_locked(args, lock=lock)
        finally:
            if lock is not None:
                lock.release()
    except SystemExit:
        raise
    except Exception:
        if sys.stderr is not None:
            sys.stderr.write(traceback.format_exc())
            sys.stderr.flush()
        return 1
    finally:
        if log_handles:
            _restore_stdio_logging(log_orig_out, log_orig_err, log_handles)
        _restore_stdio_logging(guard_orig_out, guard_orig_err, guard_handles)


def _run_agent_locked(
    args: argparse.Namespace,
    *,
    lock: SingleInstanceLock | None = None,
) -> int:
    client = BalatroBotRPCClient(base_url=args.url, timeout=args.timeout_s)

    if args.dump_gamestate:
        return _dump_gamestate(client, args.dump_gamestate)

    hud_state_path, hud_control_path = resolve_hud_paths(
        hud_dir=args.hud_dir, hud_state_path=args.hud_state_path
    )

    if args.wait_for_server:
        ready = wait_for_server(
            client,
            timeout_s=args.wait_for_server_timeout_s,
            poll_s=args.wait_for_server_poll_s,
        )
        if not ready:
            print(
                f"[balatrobot] server not ready within {args.wait_for_server_timeout_s:.1f}s.",
                file=sys.stderr,
            )
            return 1
    else:
        try:
            client.check_health()
        except (BalatroBotRPCError, BalatroBotTransportError, BalatroBotProtocolError) as exc:
            print(f"[balatrobot] health check failed: {exc}", file=sys.stderr)
            return 1

    resolved_device = resolve_device(args.device)
    try:
        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

        policy = TokenTransformerPolicy(
            Path(args.checkpoint),
            device=resolved_device,
            use_ema=bool(args.use_ema),
        )
    except Exception as exc:
        print(
            f"[balatrobot] failed to load checkpoint: {type(exc).__name__}: {exc}", file=sys.stderr
        )
        return 1
    ema_note = "ema" if getattr(policy, "used_ema", False) else "weights"
    print(
        f"[balatrobot] connected url={args.url} device={resolved_device} "
        f"obs_version={policy.obs_version} weights={ema_note} "
        f"timeout_s={args.timeout_s} auto_restart={bool(args.auto_restart)}"
    )
    if hud_state_path is not None:
        print(f"[balatrobot] hud state={hud_state_path} control={hud_control_path}")

    state_translator = StateTranslator()
    action_translator = ActionTranslator()
    step = 0
    hud_step = 0
    wins = 0
    losses = 0
    auto_restart = bool(args.auto_restart)
    paused = bool(args.start_paused)
    consecutive_disconnects = 0
    disconnect_threshold = int(args.disconnect_threshold)
    exit_on_disconnect = bool(args.exit_on_disconnect)
    last_state_fp: str | None = None
    rejected_actions: set[str] = set()
    last_control_token: Any = None
    last_p_win: float | None = None
    last_action = "-"
    last_action_kind = "other"
    last_action_label = "-"
    last_target_area = "none"
    last_target_indices: list[int] = []
    last_hand_targets: list[int] = []
    last_target_source = "none"
    last_target_mask = 0
    last_rerolls_this_shop = 0
    last_reroll_guard_overridden = False
    top_candidates: list[dict[str, Any]] = []
    recent_actions: list[str] = []
    last_inference_ms = 0.0
    last_phase = "-"
    last_ante = 1
    last_round = 0
    run_active = False
    startup_transition_attempted = False
    transition_state = TransitionState(
        post_start_cooldown_s=float(getattr(args, "post_start_cooldown_s", 4.5))
    )
    exit_code = 0
    joker_reorder_stats: dict[str, int] = {
        "joker_reorders_attempted": 0,
        "joker_reorders_succeeded": 0,
        "joker_reorders_failed": 0,
        "joker_reorders_noop": 0,
    }
    last_reorder_state_fp: str | None = None
    reordered_this_state = False

    def _emit_hud(status: str) -> None:
        write_hud_state(
            hud_state_path,
            {
                "status": status,
                "step": hud_step,
                "p_win": round(float(last_p_win), 4) if last_p_win is not None else None,
                "last_action": last_action,
                "action_kind": last_action_kind,
                "action_label": last_action_label,
                "target_area": last_target_area,
                "target_indices": list(last_target_indices),
                "hand_targets": list(last_hand_targets),
                "target_source": last_target_source,
                "target_mask": int(last_target_mask),
                "rerolls_this_shop": int(last_rerolls_this_shop),
                "reroll_guard_overridden": bool(last_reroll_guard_overridden),
                "top_candidates": list(top_candidates),
                "recent_actions": list(recent_actions),
                "phase": last_phase,
                "ante": last_ante,
                "round": last_round,
                "wins": wins,
                "losses": losses,
                "auto_restart": auto_restart,
                "paused": paused,
                "inference_ms": round(float(last_inference_ms), 2),
                "deck": str(args.deck),
                "stake": str(args.stake),
                "joker_reorders_attempted": int(
                    joker_reorder_stats["joker_reorders_attempted"]
                ),
                "joker_reorders_succeeded": int(
                    joker_reorder_stats["joker_reorders_succeeded"]
                ),
                "joker_reorders_failed": int(
                    joker_reorder_stats["joker_reorders_failed"]
                ),
                "joker_reorders_noop": int(joker_reorder_stats["joker_reorders_noop"]),
                "updated_at": time.time(),
            },
        )

    def _sync_hud_control() -> None:
        nonlocal paused, auto_restart, last_control_token
        ctrl = read_hud_control(hud_control_path)
        if not ctrl:
            return
        token = ctrl.get("seq", ctrl.get("updated_at"))
        if "paused" in ctrl and isinstance(ctrl["paused"], bool):
            paused = bool(ctrl["paused"])
        if token != last_control_token:
            last_control_token = token
            if "auto_restart" in ctrl and isinstance(ctrl["auto_restart"], bool):
                auto_restart = bool(ctrl["auto_restart"])

    _emit_hud("PAUSED" if paused else "RUNNING")
    try:
        while args.max_steps == 0 or step < args.max_steps:
            _sync_hud_control()
            while paused:
                if lock is not None:
                    lock.refresh()
                _emit_hud("PAUSED")
                time.sleep(0.2)
                _sync_hud_control()
            if lock is not None:
                lock.refresh()

            step += 1
            t_gs0 = time.perf_counter()
            try:
                gamestate = client.gamestate()
                consecutive_disconnects = 0
            except (BalatroBotRPCError, BalatroBotTransportError, BalatroBotProtocolError) as exc:
                print(f"[balatrobot] gamestate failed: {exc}", file=sys.stderr)
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                if exit_on_disconnect:
                    consecutive_disconnects += 1
                    _emit_hud("DISCONNECTED")
                    if consecutive_disconnects >= disconnect_threshold:
                        print(
                            f"[balatrobot] disconnected {consecutive_disconnects} consecutive times; "
                            "exiting cleanly.",
                            flush=True,
                        )
                        exit_code = 0
                        break
                    retry_s = min(1.0, max(0.05, args.delay_ms / 1000.0)) if args.delay_ms > 0 else 0.0
                    if retry_s > 0:
                        time.sleep(retry_s)
                    continue
                exit_code = 1
                break
            gamestate_rpc_ms = (time.perf_counter() - t_gs0) * 1000.0
            raw_state = raw_gamestate_state(gamestate)
            if raw_state in ("MENU", "UNKNOWN"):
                in_cooldown = transition_state.in_post_start_cooldown()
                if (
                    raw_state == "MENU"
                    and not run_active
                    and not startup_transition_attempted
                    and auto_restart
                    and not args.dry_run
                    and not in_cooldown
                    and not transition_state.transition_in_progress
                ):
                    startup_transition_attempted = True
                    try:
                        started = _restart_run(
                            client,
                            deck=str(args.deck),
                            stake=str(args.stake),
                            seed=args.seed,
                            menu_timeout_s=float(args.menu_wait_s),
                            menu_poll_s=float(args.menu_poll_s),
                            menu_stable_polls=int(
                                getattr(args, "menu_stable_polls", 2)
                            ),
                            menu_cooldown_s=float(
                                getattr(args, "menu_cooldown_s", 0.5)
                            ),
                            transition_state=transition_state,
                        )
                    except (
                        BalatroBotRPCError,
                        BalatroBotTransportError,
                        BalatroBotProtocolError,
                    ) as exc:
                        print(
                            f"[balatrobot] startup restart from MENU failed: {exc}",
                            file=sys.stderr,
                        )
                        exit_code = 1
                        break
                    print(
                        f"[balatrobot] startup MENU transition started={bool(started)} "
                        f"(stable_polls={int(getattr(args, 'menu_stable_polls', 2))}, "
                        f"cooldown_s={float(getattr(args, 'menu_cooldown_s', 0.5)):.2f}).",
                        flush=True,
                    )
                    _append_jsonl(
                        args.log_jsonl,
                        {
                            "timestamp": _utc_now(),
                            "step": step,
                            "state": {"phase": raw_state.lower()},
                            "action": None,
                            "startup_transition": "menu_start",
                            "transition_started": bool(started),
                            "transition_in_progress": bool(
                                transition_state.transition_in_progress
                            ),
                            "post_start_cooldown": bool(
                                transition_state.in_post_start_cooldown()
                            ),
                            "dry_run": bool(args.dry_run),
                        },
                    )
                    continue
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "state": {"phase": raw_state.lower()},
                        "action": None,
                        "wait": f"raw_state_{raw_state.lower()}",
                        "transition_in_progress": bool(
                            transition_state.transition_in_progress
                        ),
                        "post_start_cooldown": bool(in_cooldown),
                        "dry_run": bool(args.dry_run),
                    },
                )
                if args.dry_run:
                    break
                if args.mode == "auto" and args.delay_ms > 0:
                    time.sleep(args.delay_ms / 1000.0)
                elif in_cooldown:
                    time.sleep(
                        min(
                            0.2,
                            max(
                                0.05,
                                transition_state.post_start_cooldown_remaining_s(),
                            ),
                        )
                    )
                continue
            try:
                snapshot, mask = state_translator.translate(gamestate)
            except StateTranslationError as exc:
                print(
                    f"[balatrobot] unsupported gamestate phase/state (fail-safe wait): "
                    f"raw_state={raw_state or 'UNKNOWN'}: {exc}",
                    file=sys.stderr,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "state": {"phase": raw_state.lower() if raw_state else "unknown"},
                        "action": None,
                        "wait": "unsupported_gamestate_phase",
                        "raw_state": raw_state,
                        "error": f"state_translation: {type(exc).__name__}: {exc}",
                        "dry_run": bool(args.dry_run),
                    },
                )
                if args.dry_run:
                    break
                wait_s = max(
                    IDLE_BACKOFF_MIN_S,
                    (args.delay_ms / 1000.0) if args.mode == "auto" else IDLE_BACKOFF_MIN_S,
                )
                time.sleep(min(wait_s, 1.0))
                continue
            except Exception as exc:
                print(
                    f"[balatrobot] state translation failed: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "error": f"state_translation: {type(exc).__name__}: {exc}",
                    },
                )
                exit_code = 1
                break

            if snapshot.get("phase") == "pack_opening" and not snapshot_has_pack_cards(snapshot):
                pack_wait_s = float(args.pack_wait_s)
                pack_poll_s = float(args.pack_poll_s)
                wait_t0 = time.monotonic()
                deadline = wait_t0 + max(0.0, pack_wait_s)
                polls = 0
                pack_wait_error: str | None = None
                print(
                    f"[balatrobot] pack_opening has 0 pack cards (step={step}); "
                    f"waiting up to {pack_wait_s:.1f}s for cards to materialize "
                    "(no action RPC will be sent).",
                    flush=True,
                )
                while snapshot.get("phase") == "pack_opening" and not snapshot_has_pack_cards(
                    snapshot
                ):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    time.sleep(min(pack_poll_s, remaining))
                    try:
                        gamestate = client.gamestate()
                    except (
                        BalatroBotRPCError,
                        BalatroBotTransportError,
                        BalatroBotProtocolError,
                    ) as exc:
                        pack_wait_error = f"{type(exc).__name__}: {exc}"
                        print(
                            f"[balatrobot] pack-wait gamestate failed: {pack_wait_error}",
                            file=sys.stderr,
                            flush=True,
                        )
                        break
                    try:
                        snapshot, mask = state_translator.translate(gamestate)
                    except Exception as exc:
                        pack_wait_error = f"state_translation: {type(exc).__name__}: {exc}"
                        print(
                            f"[balatrobot] pack-wait state translation failed: {pack_wait_error}",
                            file=sys.stderr,
                            flush=True,
                        )
                        break
                    polls += 1
                waited_s = max(0.0, time.monotonic() - wait_t0)
                if snapshot.get("phase") == "pack_opening" and not snapshot_has_pack_cards(
                    snapshot
                ):
                    print(
                        f"[balatrobot] warning: pack_opening still has 0 pack cards after "
                        f"{waited_s:.1f}s (step={step}, polls={polls}, "
                        f"error={pack_wait_error or 'none'}); refusing to send pack actions.",
                        file=sys.stderr,
                        flush=True,
                    )
                    _append_jsonl(
                        args.log_jsonl,
                        {
                            "timestamp": _utc_now(),
                            "step": step,
                            "state": _state_summary(snapshot),
                            "action": None,
                            "wait": "pack_cards_empty",
                            "pack_cards": 0,
                            "wait_s": round(waited_s, 3),
                            "polls": polls,
                            "error": pack_wait_error,
                            "dry_run": bool(args.dry_run),
                        },
                    )
                    if args.dry_run:
                        break
                    if args.mode == "auto" and args.delay_ms > 0:
                        time.sleep(args.delay_ms / 1000.0)
                    elif pack_poll_s > 0:
                        time.sleep(min(pack_poll_s, 1.0))
                    continue
                if snapshot.get("phase") == "pack_opening":
                    print(
                        f"[balatrobot] pack cards materialized after {waited_s:.2f}s "
                        f"(step={step}, polls={polls}, "
                        f"cards={len(snapshot_pack_cards(snapshot))}).",
                        flush=True,
                    )
                else:
                    print(
                        f"[balatrobot] pack wait ended after {waited_s:.2f}s: "
                        f"phase={snapshot.get('phase')} (step={step}, polls={polls}).",
                        flush=True,
                    )

            summary = _state_summary(snapshot)
            last_phase = str(summary.get("phase") or "-")
            last_ante = int(summary.get("ante") or 1)
            last_round = int(summary.get("round") or 0)
            terminal_outcome = terminal_outcome_for_gamestate(gamestate, snapshot)
            in_post_start_cooldown = transition_state.in_post_start_cooldown()
            if in_post_start_cooldown and (
                terminal_outcome is not None
                or snapshot.get("phase") == "game_over"
                or bool(snapshot.get("won"))
            ):
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "state": summary,
                        "action": None,
                        "wait": "post_start_cooldown_terminal_suppressed",
                        "raw_state": raw_state,
                        "terminal_outcome": terminal_outcome,
                        "transition_in_progress": bool(
                            transition_state.transition_in_progress
                        ),
                        "post_start_cooldown_remaining_s": round(
                            transition_state.post_start_cooldown_remaining_s(), 3
                        ),
                        "dry_run": bool(args.dry_run),
                    },
                )
                if args.dry_run:
                    break
                if args.mode == "auto" and args.delay_ms > 0:
                    time.sleep(args.delay_ms / 1000.0)
                else:
                    time.sleep(
                        min(
                            0.2,
                            max(
                                0.05,
                                transition_state.post_start_cooldown_remaining_s(),
                            ),
                        )
                    )
                continue
            if snapshot.get("phase") == "game_over" and terminal_outcome is None:
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "state": summary,
                        "action": None,
                        "wait": "non_terminal_game_over_phase",
                        "raw_state": raw_state,
                        "dry_run": bool(args.dry_run),
                    },
                )
                if args.dry_run:
                    break
                if args.mode == "auto" and args.delay_ms > 0:
                    time.sleep(args.delay_ms / 1000.0)
                continue

            if terminal_outcome is not None:
                if terminal_outcome == "win":
                    wins += 1
                else:
                    losses += 1
                run_outcome = terminal_outcome
                run_active = False
                last_action = f"RUN_{run_outcome.upper()}"
                print(
                    f"[balatrobot] {run_outcome} detected (phase={last_phase}, "
                    f"state={raw_state or 'UNKNOWN'}, step={step}, W={wins}/L={losses}).",
                    flush=True,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "state": summary,
                        "action": None,
                        "inference_ms": 0.0,
                        "rpc_ms": round(gamestate_rpc_ms, 3),
                        "dry_run": bool(args.dry_run),
                        "terminal": True,
                        "outcome": run_outcome,
                        "wins": wins,
                        "losses": losses,
                    },
                )
                _emit_hud("RUNNING" if auto_restart else "DISCONNECTED")
                if auto_restart and not args.dry_run:
                    if transition_state.transition_in_progress:
                        _append_jsonl(
                            args.log_jsonl,
                            {
                                "timestamp": _utc_now(),
                                "step": step,
                                "action": None,
                                "wait": "transition_in_progress",
                                "raw_state": raw_state,
                            },
                        )
                        time.sleep(IDLE_BACKOFF_MIN_S)
                        continue
                    if args.restart_delay_s > 0:
                        time.sleep(args.restart_delay_s)
                    try:
                        restarted = _restart_run(
                            client,
                            deck=str(args.deck),
                            stake=str(args.stake),
                            seed=args.seed,
                            menu_timeout_s=float(args.menu_wait_s),
                            menu_poll_s=float(args.menu_poll_s),
                            menu_stable_polls=int(
                                getattr(args, "menu_stable_polls", 2)
                            ),
                            menu_cooldown_s=float(
                                getattr(args, "menu_cooldown_s", 0.5)
                            ),
                            transition_state=transition_state,
                        )
                    except (
                        BalatroBotRPCError,
                        BalatroBotTransportError,
                        BalatroBotProtocolError,
                    ) as exc:
                        print(f"[balatrobot] auto-restart failed: {exc}", file=sys.stderr)
                        exit_code = 1
                        break
                    if not restarted:
                        _append_jsonl(
                            args.log_jsonl,
                            {
                                "timestamp": _utc_now(),
                                "step": step,
                                "action": None,
                                "wait": "restart_blocked_by_transition_guard",
                                "raw_state": raw_state,
                                "transition_in_progress": bool(
                                    transition_state.transition_in_progress
                                ),
                                "post_start_cooldown": bool(
                                    transition_state.in_post_start_cooldown()
                                ),
                            },
                        )
                        continue
                    startup_transition_attempted = True
                    last_state_fp = None
                    rejected_actions.clear()
                    print(
                        f"[balatrobot] auto-restarted run deck={args.deck} "
                        f"stake={args.stake} (W={wins}/L={losses}).",
                        flush=True,
                    )
                    continue
                break

            run_active = True
            state_fp = _gamestate_fingerprint(snapshot)
            if state_fp != last_state_fp:
                last_state_fp = state_fp
                rejected_actions.clear()
                reordered_this_state = False
                last_reorder_state_fp = None

            try:
                t_inf0 = time.perf_counter()
                physics_hint, probe_detail = compute_physics_probe_py(snapshot, mask)
                decision = policy.decide(
                    snapshot,
                    mask,
                    mode=OperationMode.FSD,
                    combat=None,
                    physics_hint=physics_hint,
                    probe_detail=probe_detail,
                )
                inference_ms = (time.perf_counter() - t_inf0) * 1000.0
            except Exception as exc:
                print(
                    f"[balatrobot] inference failed: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "state": summary,
                        "error": f"inference: {type(exc).__name__}: {exc}",
                    },
                )
                exit_code = 1
                break

            model_target_info = getattr(policy, "last_card_target_info", None)
            if isinstance(model_target_info, Mapping):
                model_target_info = dict(model_target_info)
            else:
                model_target_info = None
            reroll_guard_info = getattr(policy, "last_reroll_guard_info", None)
            if isinstance(reroll_guard_info, Mapping):
                reroll_guard_info = dict(reroll_guard_info)
            else:
                reroll_guard_info = {}
            top_candidates = [
                {
                    "label": describe_action(list(prop.action), snapshot)["action_label"],
                    "prob": round(float(prop.prob), 4),
                }
                for prop in (decision.proposals or [])[:2]
            ]

            action_succeeded = False
            transport_failed = False
            max_attempts = 8
            for _attempt in range(max_attempts):
                chosen_action, commands, used_fallback, note = select_safe_plan(
                    decision,
                    snapshot,
                    mask,
                    action_translator,
                    rejected_actions=rejected_actions,
                )
                if chosen_action is None or commands is None:
                    print(
                        f"[balatrobot] no safe non-rejected action available (step={step}): {note}",
                        file=sys.stderr,
                    )
                    _append_jsonl(
                        args.log_jsonl,
                        {
                            "timestamp": _utc_now(),
                            "step": step,
                            "state": summary,
                            "model_action": decision.action,
                            "action": None,
                            "inference_ms": round(inference_ms, 3),
                            "rpc_ms": round(gamestate_rpc_ms, 3),
                            "dry_run": bool(args.dry_run),
                            "error": note,
                        },
                    )
                    break

                target_telemetry = _target_telemetry(
                    chosen_action, model_target_info, used_fallback=used_fallback
                )
                joker_reorder_plan: dict[str, Any] | None = None
                display_commands = list(commands)
                exec_commands = list(commands)
                is_play_hand = bool(chosen_action) and str(chosen_action[0]) == "PlayHand"
                if bool(getattr(args, "auto_joker_reorder", True)) and is_play_hand:
                    if not reordered_this_state:
                        joker_reorder_plan = compute_joker_reorder(snapshot)
                        if not bool(joker_reorder_plan.get("available")):
                            joker_reorder_stats["joker_reorders_failed"] += 1
                            if joker_reorder_plan.get("error"):
                                print(
                                    "[balatrobot] joker reorder solver unavailable "
                                    f"(non-fatal, continuing PlayHand): "
                                    f"{joker_reorder_plan.get('error')}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                        elif bool(joker_reorder_plan.get("should_rearrange")):
                            print(
                                format_joker_reorder_log(joker_reorder_plan),
                                flush=True,
                            )
                            target_order = [
                                int(i) for i in joker_reorder_plan["target_order"]
                            ]
                            reorder_cmd = RPCCommand(
                                "rearrange", {"jokers": target_order}
                            )
                            display_commands = [reorder_cmd, *commands]
                            if not args.dry_run:
                                joker_reorder_stats["joker_reorders_attempted"] += 1
                                reordered_this_state = True
                                last_reorder_state_fp = state_fp
                                exec_commands = display_commands
                        else:
                            joker_reorder_stats["joker_reorders_noop"] += 1
                    elif last_reorder_state_fp == state_fp:
                        # At most one rearrange attempt per hand/state.
                        joker_reorder_plan = None
                desc = describe_action(
                    chosen_action, snapshot, joker_reorder=joker_reorder_plan
                )
                action_desc = _format_commands(display_commands)
                p_win_pct = (decision.p_win * 100.0) if decision.p_win is not None else 0.0
                line = (
                    f"[step {step}] {summary['phase']} ante={summary['ante']} "
                    f"round={summary['round']} $={summary['dollars']} "
                    f"hand={summary['hand_size']} p_win={p_win_pct:.1f}% "
                    f"action={json.dumps(chosen_action)} label={desc['action_label']!r} "
                    f"rpc={action_desc} infer={inference_ms:.1f}ms "
                    f"gamestate_rpc={gamestate_rpc_ms:.1f}ms"
                )
                if str(chosen_action[0]) in ("PickPackCard", "UseConsumable") or target_telemetry["hand_targets"]:
                    line += (
                        f" hand_targets={json.dumps(target_telemetry['hand_targets'])}"
                        f" target_source={target_telemetry['target_source']}"
                        f" target_mask={target_telemetry['target_mask']}"
                    )
                if reroll_guard_info:
                    line += (
                        f" rerolls_this_shop={int(reroll_guard_info.get('rerolls_this_shop', 0))}"
                        f" reroll_guard_overridden={bool(reroll_guard_info.get('guard_overridden', False))}"
                    )
                if used_fallback:
                    line += f" fallback=({note})"
                print(line, flush=True)

                if args.dry_run:
                    hud_step += 1
                    last_p_win = decision.p_win
                    last_action = _action_label(chosen_action)
                    last_action_kind = desc["action_kind"]
                    last_action_label = desc["action_label"]
                    last_target_area = desc["target_area"]
                    last_target_indices = desc["target_indices"]
                    last_hand_targets = list(target_telemetry["hand_targets"])
                    last_target_source = str(target_telemetry["target_source"])
                    last_target_mask = int(target_telemetry["target_mask"])
                    last_rerolls_this_shop = int(
                        reroll_guard_info.get("rerolls_this_shop", 0)
                    )
                    last_reroll_guard_overridden = bool(
                        reroll_guard_info.get("guard_overridden", False)
                    )
                    last_inference_ms = inference_ms
                    recent_actions = [last_action_label, *recent_actions][:3]
                    _emit_hud("PAUSED" if paused else "RUNNING")
                    _append_jsonl(
                        args.log_jsonl,
                        {
                            "timestamp": _utc_now(),
                            "step": step,
                            "state": summary,
                            "model_action": decision.action,
                            "action": chosen_action,
                            "method": commands[0].method,
                            "params": commands[0].params,
                            "commands": [
                                {"method": c.method, "params": c.params}
                                for c in display_commands
                            ],
                            "hand_targets": list(target_telemetry["hand_targets"]),
                            "target_source": target_telemetry["target_source"],
                            "target_mask": int(target_telemetry["target_mask"]),
                            "rerolls_this_shop": int(
                                reroll_guard_info.get("rerolls_this_shop", 0)
                            ),
                            "reroll_guard_overridden": bool(
                                reroll_guard_info.get("guard_overridden", False)
                            ),
                            "reroll_guard": reroll_guard_info,
                            "joker_reorder": joker_reorder_plan,
                            "joker_reorder_counters": dict(joker_reorder_stats),
                            "p_win": decision.p_win,
                            "inference_ms": round(inference_ms, 3),
                            "rpc_ms": round(gamestate_rpc_ms, 3),
                            "gamestate_rpc_ms": round(gamestate_rpc_ms, 3),
                            "action_rpc_ms": 0.0,
                            "dry_run": True,
                            "fallback": used_fallback,
                            "fallback_note": note,
                        },
                    )
                    print("[balatrobot] dry-run complete; no action RPC sent.")
                    action_succeeded = True
                    break

                if args.mode == "step":
                    try:
                        answer = input("Press Enter to execute (q + Enter to quit): ")
                    except (EOFError, KeyboardInterrupt):
                        print("\n[balatrobot] step aborted; exiting safely.")
                        return exit_code
                    if answer.strip().lower() in ("q", "quit", "exit"):
                        print("[balatrobot] quit requested; exiting safely.")
                        return exit_code

                t_act0 = time.perf_counter()
                refusal_error: str | None = None
                transport_error: str | None = None
                for cmd in exec_commands:
                    is_reorder_cmd = (
                        cmd.method == "rearrange"
                        and isinstance(cmd.params, Mapping)
                        and "jokers" in cmd.params
                    )
                    try:
                        client.call(cmd.method, cmd.params)
                    except BalatroBotRPCError as exc:
                        if is_reorder_cmd:
                            joker_reorder_stats["joker_reorders_failed"] += 1
                            print(
                                "[balatrobot] joker rearrange refused "
                                f"(non-fatal, continuing PlayHand): {exc}",
                                file=sys.stderr,
                                flush=True,
                            )
                            continue
                        refusal_error = f"{type(exc).__name__}: {exc}"
                        print(
                            f"[balatrobot] action refused (non-fatal): "
                            f"{json.dumps(chosen_action)} -> {refusal_error}",
                            file=sys.stderr,
                            flush=True,
                        )
                        break
                    except (BalatroBotTransportError, BalatroBotProtocolError) as exc:
                        if is_reorder_cmd:
                            joker_reorder_stats["joker_reorders_failed"] += 1
                            print(
                                "[balatrobot] joker rearrange transport/protocol failed "
                                f"(non-fatal, continuing PlayHand): {exc}",
                                file=sys.stderr,
                                flush=True,
                            )
                            continue
                        transport_error = f"{type(exc).__name__}: {exc}"
                        print(
                            f"[balatrobot] action transport failed: {transport_error}",
                            file=sys.stderr,
                            flush=True,
                        )
                        break
                    else:
                        if is_reorder_cmd:
                            joker_reorder_stats["joker_reorders_succeeded"] += 1
                action_rpc_ms = (time.perf_counter() - t_act0) * 1000.0
                total_rpc_ms = gamestate_rpc_ms + action_rpc_ms
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "state": summary,
                        "model_action": decision.action,
                        "action": chosen_action,
                        "action_label": desc["action_label"],
                        "method": commands[0].method,
                        "params": commands[0].params,
                        "commands": [
                            {"method": c.method, "params": c.params}
                            for c in exec_commands
                        ],
                        "hand_targets": list(target_telemetry["hand_targets"]),
                        "target_source": target_telemetry["target_source"],
                        "target_mask": int(target_telemetry["target_mask"]),
                        "rerolls_this_shop": int(
                            reroll_guard_info.get("rerolls_this_shop", 0)
                        ),
                        "reroll_guard_overridden": bool(
                            reroll_guard_info.get("guard_overridden", False)
                        ),
                        "reroll_guard": reroll_guard_info,
                        "joker_reorder": joker_reorder_plan,
                        "joker_reorder_counters": dict(joker_reorder_stats),
                        "p_win": decision.p_win,
                        "inference_ms": round(inference_ms, 3),
                        "rpc_ms": round(total_rpc_ms, 3),
                        "gamestate_rpc_ms": round(gamestate_rpc_ms, 3),
                        "action_rpc_ms": round(action_rpc_ms, 3),
                        "dry_run": False,
                        "fallback": used_fallback,
                        "fallback_note": note,
                        "error": refusal_error or transport_error,
                        "wins": wins,
                        "losses": losses,
                    },
                )
                if refusal_error is not None:
                    # Non-fatal RPC refusal: remember for this state and try next legal
                    # action after a short bounded backoff to avoid a hot-loop.
                    rejected_actions.add(_action_key(chosen_action))
                    backoff_s = min(
                        REFUSAL_BACKOFF_MAX_S,
                        REFUSAL_BACKOFF_BASE_S * float(_attempt + 1),
                    )
                    if backoff_s > 0:
                        time.sleep(backoff_s)
                    continue
                if transport_error is not None:
                    transport_failed = True
                    break

                # Action succeeded: update diegetic HUD state.
                hud_step += 1
                last_p_win = decision.p_win
                last_action = _action_label(chosen_action)
                last_action_kind = desc["action_kind"]
                last_action_label = desc["action_label"]
                last_target_area = desc["target_area"]
                last_target_indices = desc["target_indices"]
                last_hand_targets = list(target_telemetry["hand_targets"])
                last_target_source = str(target_telemetry["target_source"])
                last_target_mask = int(target_telemetry["target_mask"])
                last_rerolls_this_shop = int(
                    reroll_guard_info.get("rerolls_this_shop", 0)
                )
                last_reroll_guard_overridden = bool(
                    reroll_guard_info.get("guard_overridden", False)
                )
                last_inference_ms = inference_ms
                recent_actions = [last_action_label, *recent_actions][:3]
                _emit_hud("PAUSED" if paused else "RUNNING")
                action_succeeded = True
                break

            if args.dry_run and action_succeeded:
                break
            if transport_failed:
                if exit_on_disconnect:
                    consecutive_disconnects += 1
                    _emit_hud("DISCONNECTED")
                    if consecutive_disconnects >= disconnect_threshold:
                        print(
                            f"[balatrobot] action transport failed {consecutive_disconnects} "
                            "consecutive times; exiting cleanly.",
                            flush=True,
                        )
                        exit_code = 0
                        break
                    retry_s = min(1.0, max(0.05, args.delay_ms / 1000.0)) if args.delay_ms > 0 else 0.0
                    if retry_s > 0:
                        time.sleep(retry_s)
                    continue
                exit_code = 1
                break
            if not action_succeeded:
                # Exhausted non-rejected actions for this state; re-poll next tick instead of crashing.
                rejected_actions.clear()
                pacing_s = max(
                    IDLE_BACKOFF_MIN_S,
                    (args.delay_ms / 1000.0) if args.mode == "auto" else IDLE_BACKOFF_MIN_S,
                )
                time.sleep(min(pacing_s, 1.0))
                continue
            if args.mode == "auto" and args.delay_ms > 0:
                time.sleep(args.delay_ms / 1000.0)
    except KeyboardInterrupt:
        print("\n[balatrobot] interrupted; exiting safely.")
        exit_code = 130
    finally:
        _emit_hud("DISCONNECTED")
        print(
            "[JOKER_REORDER_SUMMARY] "
            + json.dumps(joker_reorder_stats, sort_keys=True, separators=(",", ":")),
            flush=True,
        )
    return exit_code


def main() -> None:
    try:
        code = run_agent()
    except SystemExit:
        raise
    except Exception:
        if sys.stderr is not None:
            try:
                sys.stderr.write(traceback.format_exc())
                sys.stderr.flush()
            except Exception:
                pass
        code = 1
    raise SystemExit(code)


if __name__ == "__main__":
    main()
