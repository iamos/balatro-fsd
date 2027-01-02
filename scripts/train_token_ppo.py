#!/usr/bin/env python3
"""CLI entrypoint for online entity-token Transformer PPO training.

Core implementation lives in `balatro_fsd.training.{hardware,native_collector,ppo_trainer}`.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

_REPO_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from balatro_fsd.cli_presets import (  # noqa: E402
    TRAIN_SCRIPT,
    effective_config_json,
    parse_args_with_preset,
)
from balatro_fsd.review.postmortem import validate_postmortem_seed  # noqa: E402
from balatro_fsd.training.hardware import *  # noqa: E402,F401,F403
from balatro_fsd.training.hardware import finalize_hardware_args  # noqa: E402
from balatro_fsd.training.native_collector import *  # noqa: E402,F401,F403
from balatro_fsd.training.native_collector import load_config_file  # noqa: E402
from balatro_fsd.training.policy_math import (  # noqa: E402
    _score_and_select_active_subsets,  # noqa: F401
    _sparse_subset_log_prob_and_entropy,  # noqa: F401
)
from balatro_fsd.training.ppo_trainer import *  # noqa: E402,F401,F403
from balatro_fsd.training.ppo_trainer import (  # noqa: E402
    _save_cycle_checkpoint,  # noqa: F401
    run_ppo,
    validate_async_prefetch_args,
    validate_l2_init_coef_arg,
    validate_macro_gate_lr_mult_arg,
    validate_public_baseline_source_args,
    validate_query_readout_cov_coef_arg,
    validate_readout_cov_coef_arg,
    validate_run_foresight_args,
    validate_v42_gate_lr_arg,
    validate_weight_decay_arg,
    validate_wth_cli_args,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the PPO training CLI parser via SSOT ``balatro_fsd.training.cli_parser``."""
    from balatro_fsd.training.cli_parser import build_parser as _build_parser

    return _build_parser(description=__doc__)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parse_args_with_preset(parser, TRAIN_SCRIPT, argv)
    except ValueError as exc:
        print(f"[train] rejected: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    try:
        validate_async_prefetch_args(args)
        validate_public_baseline_source_args(args)
        validate_v42_gate_lr_arg(args)
        validate_weight_decay_arg(args)
        validate_l2_init_coef_arg(args)
        validate_readout_cov_coef_arg(args)
        validate_macro_gate_lr_mult_arg(args)
        validate_query_readout_cov_coef_arg(args)
        validate_run_foresight_args(args)
        validate_postmortem_seed(str(getattr(args, "seed_prefix", "")))
        rg_ram = float(getattr(args, "resource_guard_max_ram_pct", 85.0))
        rg_swap = float(getattr(args, "resource_guard_max_swap_delta_gb", 2.0))
        if not math.isfinite(rg_ram) or rg_ram <= 0.0 or rg_ram > 100.0:
            raise ValueError(
                f"--resource-guard-max-ram-pct must be finite in (0, 100], got {rg_ram}"
            )
        if not math.isfinite(rg_swap) or rg_swap <= 0.0:
            raise ValueError(
                f"--resource-guard-max-swap-delta-gb must be finite and > 0, got {rg_swap}"
            )
        if bool(getattr(args, "enable_ppg_aux", False)):
            if int(args.ppg_n_pi) < 1:
                raise ValueError(f"--ppg-n-pi must be >= 1, got {args.ppg_n_pi}")
            if int(args.ppg_aux_epochs) < 1:
                raise ValueError(f"--ppg-aux-epochs must be >= 1, got {args.ppg_aux_epochs}")
            if int(args.ppg_samples_per_cycle) < 1:
                raise ValueError(
                    f"--ppg-samples-per-cycle must be >= 1, got {args.ppg_samples_per_cycle}"
                )
            if not math.isfinite(float(args.ppg_beta_clone)) or float(args.ppg_beta_clone) < 0.0:
                raise ValueError(
                    f"--ppg-beta-clone must be finite and >= 0, got {args.ppg_beta_clone}"
                )
            if not math.isfinite(float(args.ppg_aux_lr_mult)) or float(args.ppg_aux_lr_mult) <= 0.0:
                raise ValueError(
                    f"--ppg-aux-lr-mult must be finite and > 0, got {args.ppg_aux_lr_mult}"
                )
    except ValueError as exc:
        print(f"[train] rejected: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    if bool(getattr(args, "print_effective_config", False)):
        print(effective_config_json(args))
        return 0
    if (
        bool(getattr(args, "use_p_win_head", False))
        and float(getattr(args, "p_win_coef", 0.0) or 0.0) > 0.0
        and not bool(getattr(args, "stop_on_win", False))
        and not bool(getattr(args, "allow_endless_pwin_label", False))
    ):
        raise ValueError(
            "--use-p-win-head with --p-win-coef > 0 requires --stop-on-win "
            "(to prevent Endless deaths from mislabeling Ante-8 wins as 0); "
            "pass --allow-endless-pwin-label to override explicitly."
        )
    if bool(getattr(args, "init_from_ema", False)) and bool(getattr(args, "resume_partial", False)):
        raise ValueError("--init-from-ema and --resume-partial cannot be used together.")
    loss_terminal_score_coef = float(getattr(args, "loss_terminal_score_coef", 0.0) or 0.0)
    if (
        not math.isfinite(loss_terminal_score_coef)
        or loss_terminal_score_coef < 0.0
        or loss_terminal_score_coef >= 1.0
    ):
        raise ValueError(
            "--loss-terminal-score-coef must be finite with 0 <= coef < 1.0 "
            f"(to stay distinct from refused -1.0), got {loss_terminal_score_coef}"
        )
    value_v_min_arg = getattr(args, "value_v_min", None)
    if value_v_min_arg is not None:
        if not math.isfinite(float(value_v_min_arg)) or float(value_v_min_arg) >= 1.0:
            raise ValueError(f"--value-v-min must be finite and < 1.0, got {value_v_min_arg}")
    critic_warmup_updates = int(getattr(args, "critic_warmup_updates", 0) or 0)
    if critic_warmup_updates < 0:
        raise ValueError(f"--critic-warmup-updates must be >= 0, got {critic_warmup_updates}")
    score_ratio_tie_tau = getattr(args, "score_ratio_tie_tau", None)
    if score_ratio_tie_tau is not None:
        if not math.isfinite(float(score_ratio_tie_tau)) or float(score_ratio_tie_tau) <= 0.0:
            raise ValueError(
                f"--score-ratio-tie-tau must be finite and > 0, got {score_ratio_tie_tau}"
            )
    validate_wth_cli_args(args)
    auto_hw_record = finalize_hardware_args(args)
    if auto_hw_record.get("enabled"):
        detected = auto_hw_record.get("detected") or {}
        resolved = auto_hw_record.get("resolved") or {}
        print(
            "[auto-hw] "
            f"system={detected.get('system')} machine={detected.get('machine')} "
            f"hw.ncpu={detected.get('ncpu')} "
            f"hw.perflevel0.physicalcpu={detected.get('perflevel0_physicalcpu')} "
            f"hw.perflevel1.physicalcpu={detected.get('perflevel1_physicalcpu')} "
            f"mode={resolved.get('mode')} device={args.device} "
            f"amp_bf16={bool(args.amp_bf16)} torch_threads={int(args.torch_threads)} "
            f"n_threads={int(args.n_threads)} pin_memory={bool(resolved.get('pin_memory'))}",
            flush=True,
        )
    torch.set_num_threads(int(args.torch_threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            0.85,
            int(device.index) if device.index is not None else torch.cuda.current_device(),
        )
    reward_cfg, ppo_cfg = load_config_file(args.reward_config)
    if loss_terminal_score_coef > 0.0:
        reward_cfg = dict(reward_cfg)
        reward_cfg["loss_terminal_score_coef"] = loss_terminal_score_coef

    run_ppo(args, device=device, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
