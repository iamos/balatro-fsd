#!/usr/bin/env python3
"""GRVC: collect greedy EXIT_TRAIN terminal-win labels and recalibrate p_win head.

Subcommands:
  collect  Play EXIT_TRAIN seeds greedily; save public observations + terminal_win.
  train    Freeze backbone/policy/value heads and fine-tune only p_win_calib_head.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from balatro_fsd.cli_presets import (  # noqa: E402
    CALIBRATE_PRESET_NAMES,
    CALIBRATE_SCRIPT,
    V39C_NUM_SEEDS,
    V39C_SEED_START,
    configure_cuda_visibility_for_argv,
    effective_config_json,
    is_v39c_preset,
    parse_args_with_preset,
    validate_v39c_grvc_seed_window,
    validate_v39c_seed_ids,
    validate_v39c_seed_window,
)

# Import-time CUDA visibility guard: exact argv/preset/device policy before
# torch/native imports (cuda/cuda:N/auto keep visibility; cpu/mps/legacy hide it).
configure_cuda_visibility_for_argv(CALIBRATE_SCRIPT, sys.argv[1:])

from balatro_fsd.review.grvc_calibration import (  # noqa: E402
    calibrate_pwin_head,
    collect_greedy_calibration,
)
from balatro_fsd.review.postgame_review import (  # noqa: E402
    EXIT_TRAIN_MAX_INDEX,
    exit_train_seeds,
)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument(
        "--preset",
        choices=CALIBRATE_PRESET_NAMES,
        default=argparse.SUPPRESS,
        help="Named CLI preset; explicit flags override preset values.",
    )
    parser.add_argument(
        "--print-effective-config",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Print final resolved config as sorted JSON and exit 0 without running.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GRVC p_win calibration utility")
    parser.add_argument(
        "--preset",
        choices=CALIBRATE_PRESET_NAMES,
        default=None,
        help="Named CLI preset (accepted before or after the subcommand).",
    )
    parser.add_argument(
        "--print-effective-config",
        action="store_true",
        default=False,
        help="Print final resolved config as sorted JSON and exit 0 without running.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="collect greedy full-game calibration NPZ")
    _add_common(collect)
    collect.add_argument("--out", required=True)
    collect.add_argument("--seeds-start", type=int, default=0)
    collect.add_argument("--num-seeds", type=int, default=50)
    collect.add_argument("--stake", type=int, default=8)
    collect.add_argument("--max-steps", type=int, default=2000)
    collect.add_argument("--n-slots", type=int, default=128)
    collect.add_argument("--n-threads", type=int, default=4)
    collect.add_argument("--max-samples-per-seed", type=int, default=64)
    collect.add_argument("--sample-every", type=int, default=1)
    collect.add_argument("--deck", default="b_red")
    collect.add_argument(
        "--decks",
        default=None,
        help="Optional multi-deck spec: 'all15' or comma-separated deck IDs (overrides --deck).",
    )
    collect.add_argument("--exit-seed-max-index", type=int, default=EXIT_TRAIN_MAX_INDEX)

    train = sub.add_parser("train", help="fine-tune only p_win_calib_head on GRVC NPZ")
    _add_common(train)
    train.add_argument("--exit-seed-max-index", type=int, default=EXIT_TRAIN_MAX_INDEX)
    train.add_argument("--train-data", required=True)
    train.add_argument("--val-data", required=True)
    train.add_argument("--out-checkpoint", required=True)
    train.add_argument("--out-report", default=None)
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--lr", type=float, default=1.0e-3)
    train.add_argument("--batch-size", type=int, default=512)
    train.add_argument("--weight-decay", type=float, default=0.0)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument(
        "--game-weighted",
        action="store_true",
        default=False,
        help="Weight BCE and calibration metrics by 1/episode_length.",
    )
    train.add_argument(
        "--fit-platt",
        action="store_true",
        default=False,
        help="Fit 0-key per-deck Platt calibrator on post-head p_win logits.",
    )
    train.add_argument(
        "--out-platt-json",
        default=None,
        help="Optional path to save 0-key per-deck Platt calibrator JSON artifact.",
    )
    train.add_argument(
        "--attach-platt-meta",
        action="store_true",
        default=False,
        help="Attach 0-key per-deck Platt calibrator metadata to output checkpoint.",
    )
    return parser


def validate_v39c_cli_args(args: argparse.Namespace) -> bool:
    """Fail-fast v39c seed-window/seed-id guards for collect/train CLI paths."""
    if not is_v39c_preset(getattr(args, "preset", None)):
        return False
    if args.command == "collect":
        seeds_start = int(args.seeds_start)
        num_seeds = int(args.num_seeds)
        exit_seed_max_index = int(args.exit_seed_max_index)
        validate_v39c_grvc_seed_window(
            seeds_start, num_seeds, exit_seed_max_index
        )
        validate_v39c_seed_ids(
            exit_train_seeds(
                seeds_start, num_seeds, max_index=exit_seed_max_index
            )
        )
    else:
        validate_v39c_seed_window(
            V39C_SEED_START,
            V39C_NUM_SEEDS,
            int(args.exit_seed_max_index),
        )
    return True


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    effective_argv = sys.argv[1:] if argv is None else list(argv)
    configure_cuda_visibility_for_argv(CALIBRATE_SCRIPT, effective_argv)
    try:
        args = parse_args_with_preset(parser, CALIBRATE_SCRIPT, argv)
    except ValueError as exc:
        print(f"[grvc] rejected: {exc}", file=sys.stderr)
        return 2
    if bool(getattr(args, "print_effective_config", False)):
        print(effective_config_json(args))
        return 0
    try:
        v39c_guard = validate_v39c_cli_args(args)
    except ValueError as exc:
        print(f"[grvc] rejected: {exc}", file=sys.stderr)
        return 2
    try:
        if args.command == "collect":
            summary: dict[str, Any] = collect_greedy_calibration(
                checkpoint=args.checkpoint,
                out_path=args.out,
                seeds_start=int(args.seeds_start),
                num_seeds=int(args.num_seeds),
                stake=int(args.stake),
                device=str(args.device),
                use_ema=bool(args.use_ema),
                max_steps=int(args.max_steps),
                n_slots=int(args.n_slots),
                n_threads=int(args.n_threads),
                torch_threads=int(args.torch_threads),
                max_samples_per_seed=int(args.max_samples_per_seed),
                sample_every=int(args.sample_every),
                deck=str(args.deck),
                decks=args.decks,
                exit_seed_max_index=int(args.exit_seed_max_index),
                v39c_guard=v39c_guard,
            )
        else:
            summary = calibrate_pwin_head(
                checkpoint=args.checkpoint,
                train_data_path=args.train_data,
                val_data_path=args.val_data,
                out_checkpoint=args.out_checkpoint,
                out_report=args.out_report,
                device=str(args.device),
                use_ema=bool(args.use_ema),
                epochs=int(args.epochs),
                lr=float(args.lr),
                batch_size=int(args.batch_size),
                weight_decay=float(args.weight_decay),
                seed=int(args.seed),
                torch_threads=int(args.torch_threads),
                exit_seed_max_index=int(args.exit_seed_max_index),
                v39c_guard=v39c_guard,
                game_weighted=bool(args.game_weighted),
                fit_platt=bool(args.fit_platt),
                out_platt_json=args.out_platt_json,
                attach_platt_meta=bool(args.attach_platt_meta),
            )
    except Exception as exc:
        print(f"[grvc] failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
