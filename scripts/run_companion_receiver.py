#!/usr/bin/env python3
"""Receive live PlayerView snapshots from the BalatroFSD_Exporter companion mod.

Listens on loopback TCP NDJSON (127.0.0.1:47830 by default), reads the atomic
JSON fallback when no TCP producer is connected, and optionally prints/writes
the converted canonical snapshot/mask or the latest raw PlayerView.

CPU-only, stdlib-only. Standard exit codes: 0 clean stop, 1 error, 2 bad CLI.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from balatro_fsd.bridge.companion_stream import (  # noqa: E402
    DEFAULT_HOST,
    DEFAULT_PORT,
    CompanionStreamConfig,
    PlayerViewStreamReceiver,
    write_atomic_json,
)
from balatro_fsd.bridge.player_view_adapter import (  # noqa: E402
    PlayerViewAdapter,
    PlayerViewTranslationError,
)


def _port_arg(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("port must be an integer in 0..65535") from exc
    if value < 0 or value > 65535:
        raise argparse.ArgumentTypeError("port must be in 0..65535")
    return value


def _finite_float_arg(text: str, name: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be a finite number") from exc
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{name} must be a finite number")
    return value


def _timeout_arg(text: str) -> float:
    value = _finite_float_arg(text, "--timeout-s")
    if value < 0:
        raise argparse.ArgumentTypeError("--timeout-s must be >= 0")
    return value


def _poll_timeout_arg(text: str) -> float:
    value = _finite_float_arg(text, "--poll-timeout-s")
    if value <= 0:
        raise argparse.ArgumentTypeError("--poll-timeout-s must be > 0")
    return value


def _max_views_arg(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--max-views must be an integer >= 0") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("--max-views must be >= 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=_port_arg, default=DEFAULT_PORT)
    parser.add_argument("--fallback", default=None, help="Atomic JSON fallback path")
    parser.add_argument(
        "--timeout-s",
        type=_timeout_arg,
        default=0.0,
        help="Stop after this many seconds (0 = run until Ctrl+C/once/max-views)",
    )
    parser.add_argument("--once", action="store_true", help="Stop after the first view")
    parser.add_argument(
        "--max-views",
        type=_max_views_arg,
        default=0,
        help="Stop after N views (0=unlimited)",
    )
    parser.add_argument("--print-json", action="store_true", help="Print full raw PlayerView JSON")
    parser.add_argument(
        "--print-snapshot",
        action="store_true",
        help="Print the translated canonical StateSnapshot + ActionMask JSON",
    )
    parser.add_argument("--save-latest", default=None, help="Atomically save latest raw PlayerView")
    parser.add_argument("--poll-timeout-s", type=_poll_timeout_arg, default=0.25)
    return parser


def _validate_cli_args(args: argparse.Namespace) -> str | None:
    if args.max_views < 0:
        return "--max-views must be >= 0"
    if not math.isfinite(args.timeout_s) or args.timeout_s < 0:
        return "--timeout-s must be a finite number >= 0"
    if not math.isfinite(args.poll_timeout_s) or args.poll_timeout_s <= 0:
        return "--poll-timeout-s must be a finite number > 0"
    if args.port < 0 or args.port > 65535:
        return "--port must be in 0..65535"
    if not isinstance(args.host, str) or not args.host.strip():
        return "--host must be a non-empty loopback host (127.0.0.1 or localhost)"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validation_error = _validate_cli_args(args)
    if validation_error is not None:
        print(f"[FAIL] invalid CLI argument: {validation_error}", file=sys.stderr)
        return 2
    try:
        config = CompanionStreamConfig(
            host=args.host,
            port=args.port,
            fallback_path=Path(args.fallback) if args.fallback else None,
        )
    except (TypeError, ValueError) as exc:
        print(f"[FAIL] invalid CLI argument: {exc}", file=sys.stderr)
        return 2
    adapter = PlayerViewAdapter()
    stop_requested = False

    def _handle_signal(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    previous_sigint = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, _handle_signal)
    except (ValueError, OSError):
        previous_sigint = None
    started = time.monotonic()
    deadline = started + args.timeout_s if args.timeout_s > 0 else None
    received = 0
    try:
        with PlayerViewStreamReceiver(config) as receiver:
            print(
                f"[companion] listening on tcp://{config.host}:{receiver.port} "
                f"fallback={config.fallback_path or '-'}",
                flush=True,
            )
            while not stop_requested:
                if args.once and received >= 1:
                    break
                if args.max_views > 0 and received >= args.max_views:
                    break
                wait_s = args.poll_timeout_s
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    wait_s = min(wait_s, remaining)
                view = receiver.receive(timeout=wait_s)
                if view is None:
                    continue
                received += 1
                phase = view.get("phase", "?")
                game = view.get("game") if isinstance(view.get("game"), dict) else {}
                run = view.get("run") if isinstance(view.get("run"), dict) else {}
                print(
                    f"[companion] view={received} source={receiver.last_source or '-'} "
                    f"phase={phase} ante={game.get('ante', '?')} "
                    f"round={game.get('round', '?')} back={run.get('back', '?')}",
                    flush=True,
                )
                if args.save_latest:
                    write_atomic_json(args.save_latest, view)
                if args.print_snapshot or args.print_json:
                    if args.print_json:
                        print(
                            json.dumps(view, sort_keys=True, separators=(",", ":")),
                            flush=True,
                        )
                    if args.print_snapshot:
                        try:
                            snapshot, mask = adapter.translate(view)
                            print(
                                json.dumps(
                                    {"snapshot": snapshot, "mask": mask},
                                    sort_keys=True,
                                    separators=(",", ":"),
                                ),
                                flush=True,
                            )
                        except PlayerViewTranslationError as exc:
                            print(f"[companion] adapter rejected view: {exc}", file=sys.stderr)
            print(f"[companion] stopped views={received} stats={receiver.stats}", flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI must exit cleanly without traceback
        print(f"[FAIL] companion receiver: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if previous_sigint is not None:
            try:
                signal.signal(signal.SIGINT, previous_sigint)
            except (ValueError, OSError):
                pass


if __name__ == "__main__":
    raise SystemExit(main())
