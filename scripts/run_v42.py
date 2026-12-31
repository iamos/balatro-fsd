#!/usr/bin/env python3
"""Unified V42 entry point for Readout A/B Pilot and Tier-1 Multi-Deck + PLR Main.

Follows ``docs/archive/plans/V42_READOUT_AB_PILOT_PLAN.md`` strictly:
- Zero-Heuristic Pure-RL, Public-State-Only inference
- Fighting-spirit standard defaults ON
- Repo-relative paths only; Python interpreter via ``$TORCH_PY`` (or ``sys.executable``)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from balatro_fsd.eval.promotion_stats import (
    compute_promotion_statistics,
    wilson_confidence_interval,
)
from balatro_fsd.training.obs_versions import OBS_VERSION_CHOICES, OBS_VERSION_V11

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_AB_START_CHECKPOINT = "artifacts/v41_run/main/entity_token_v41_main_seg6.pt"
EXPECTED_AB_START_SHA256_PREFIX = "8ce70ae7"
DEFAULT_AB_OUT_DIR = "artifacts/v42_readout_ab"
DEFAULT_MAIN_OUT_DIR = "artifacts/v42_main"
DEFAULT_R3_PILOT_OUT_ROOT = "artifacts/v42_r3_pilot"
R3_BALANCE_GATE_DECOUPLED_DIR = "balance_gate_decoupled"
R3_BALANCE_GATE_DECOUPLED_PREFIX = "entity_token_v42_balance_gate_decoupled"
DEFAULT_GATE_LR_PILOT_OUT_ROOT = "artifacts/v42_gate_lr_pilot"
GATE_LR_PILOT_SUBDIR = "balance_gate_highlr"
GATE_LR_PILOT_PREFIX = "entity_token_v42_balance_gate_highlr"
DEFAULT_GATE_LR_PILOT = 0.003

ARM_DIRECT_POOL_REPLACE = "direct_pool_replace"
ARM_BALANCE_GATE = "balance_gate"
ARMS = (ARM_DIRECT_POOL_REPLACE, ARM_BALANCE_GATE)

DEFAULT_PRESET = "v39c-mps"
DEFAULT_OBS_VERSION = OBS_VERSION_V11
DEFAULT_PHYSICS_SUMMARY_VERSION = 2
DEFAULT_BASE_LR = 1.5e-6
DEFAULT_LR_MIN_FRAC = 1.0
DEFAULT_TARGET_KL = 0.03
DEFAULT_CLIP_RANGE = 0.2
DEFAULT_V41_NEW_FEATURE_INIT_STD = 0.02
DEFAULT_PWIN_PENDING_PER_ENV = 512
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_DECK = "b_red"
DEFAULT_STAKE_MIX = "8:1.0"
DEFAULT_FDR_MIN_ANTE = 1
DEFAULT_FDR_MAX_ANTE = 5
DEFAULT_FDR_MIX_RATIO = 0.25
DEFAULT_FDR_RING_CAP = 512
DEFAULT_FDR_MAX_REPLAYS = 4


def resolve_python() -> str:
    """Resolve Torch/Native Python interpreter via TORCH_PY or sys.executable."""
    return os.environ.get("TORCH_PY") or sys.executable


def normalize_arm_name(name: str) -> str:
    key = str(name or "").strip().lower()
    if key in ("replace", "direct_pool_replace"):
        return ARM_DIRECT_POOL_REPLACE
    if key == "balance_gate":
        return ARM_BALANCE_GATE
    if key == "both":
        return "both"
    raise ValueError(
        f"unsupported --arm {name!r}; expected one of "
        "('direct_pool_replace', 'replace', 'balance_gate', 'both')"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_start_checkpoint_sha(
    path: Path,
    *,
    expected_prefix: str = EXPECTED_AB_START_SHA256_PREFIX,
    skip_sha_check: bool = False,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification for pilot start checkpoint."""
    resolved = path if path.is_absolute() else (ROOT / path)
    if skip_sha_check:
        return {
            "path": str(path),
            "checked": False,
            "exists": resolved.exists(),
            "sha256": None,
            "expected_prefix": expected_prefix,
        }
    if not resolved.exists():
        raise FileNotFoundError(
            f"start checkpoint not found: {path} "
            "(pass --skip-sha-check only for dry-run without local artifacts)"
        )
    digest = sha256_file(resolved)
    if not digest.startswith(expected_prefix):
        raise ValueError(
            f"start checkpoint SHA-256 mismatch for {path}: "
            f"got {digest[:16]}..., expected prefix {expected_prefix!r}"
        )
    return {
        "path": str(path),
        "checked": True,
        "exists": True,
        "sha256": digest,
        "expected_prefix": expected_prefix,
    }


def _arm_config(arm: str) -> dict[str, Any]:
    if arm == ARM_DIRECT_POOL_REPLACE:
        return {
            "arm": ARM_DIRECT_POOL_REPLACE,
            "v42_readout_mode": ARM_DIRECT_POOL_REPLACE,
            "v41_cls_readout_init_std": None,
            "v42_readout_gate_init": None,
            "critic_warmup_updates": 4,
            "v42_backbone_lr_mult": 0.25,
            "v42_head_lr_mult": 5.0,
            "v41_adapter_lr_mult": 10.0,
        }
    if arm == ARM_BALANCE_GATE:
        return {
            "arm": ARM_BALANCE_GATE,
            "v42_readout_mode": ARM_BALANCE_GATE,
            "v41_cls_readout_init_std": 0.02,
            "v42_readout_gate_init": -2.0,
            "critic_warmup_updates": 2,
            "v42_backbone_lr_mult": 1.0,
            "v42_head_lr_mult": 1.0,
            "v41_adapter_lr_mult": 5.0,
        }
    raise ValueError(f"unknown arm: {arm!r}")


def build_readout_ab_command(
    *,
    arm: str,
    start_checkpoint: str,
    out_dir: str,
    segments: int,
    cycles_per_segment: int,
    python: str | None = None,
    seed_prefix: str = "TOKEN_TRAIN_V42_AB_",
    v42_decoupled_readout: bool = False,
    use_v42_layer_fused_pma: bool = False,
    v42_pma_pol_queries: int = 4,
    v42_pma_val_queries: int = 4,
    arm_subdir: str | None = None,
    artifact_prefix: str | None = None,
    v42_gate_lr: float | None = None,
    v42_sp_mode: str = "off",
    v42_sp_l0_2_lambda: float = 1.0,
    v42_sp_l3_val_lambda: float = 0.75,
    v42_sp_pol_lambda: float = 0.95,
    v42_sp_cooldown: int = 4,
    v42_sp_seed: int = 0,
) -> tuple[list[str], dict[str, Any]]:
    """Build exact ``run_v32a_converge.py`` command for one V42 Readout A/B arm."""
    cfg = _arm_config(arm)
    py = python or resolve_python()
    arm_dir = str(Path(out_dir) / (arm_subdir or arm))
    resolved_artifact_prefix = (
        artifact_prefix if artifact_prefix is not None else f"entity_token_v42_{arm}"
    )
    extra_train_tokens = [
        "--clip-range",
        repr(float(DEFAULT_CLIP_RANGE)),
        "--pwin-replay-max-pending-per-env",
        str(int(DEFAULT_PWIN_PENDING_PER_ENV)),
        "--fdr-min-ante",
        str(int(DEFAULT_FDR_MIN_ANTE)),
        "--fdr-max-ante",
        str(int(DEFAULT_FDR_MAX_ANTE)),
        "--fdr-mix-ratio",
        repr(float(DEFAULT_FDR_MIX_RATIO)),
        "--fdr-ring-cap",
        str(int(DEFAULT_FDR_RING_CAP)),
        "--fdr-max-replays",
        str(int(DEFAULT_FDR_MAX_REPLAYS)),
        "--pwin-calib-mask-fdr-replay",
        "--critic-warmup-updates",
        str(int(cfg["critic_warmup_updates"])),
        "--v41-adapter-lr-mult",
        repr(float(cfg["v41_adapter_lr_mult"])),
        "--exit-coef",
        "0.0",
        "--exit-coef-final",
        "0.0",
    ]
    cmd: list[str] = [
        py,
        "-u",
        "scripts/run_v32a_converge.py",
        "--preset",
        DEFAULT_PRESET,
        "--start-checkpoint",
        str(start_checkpoint),
        "--segments-dir",
        arm_dir,
        "--progress-out",
        str(Path(arm_dir) / "progress.json"),
        "--steering-report-out",
        str(Path(arm_dir) / "steering_report.txt"),
        "--artifact-prefix",
        resolved_artifact_prefix,
        "--start-segment",
        "1",
        "--end-segment",
        str(int(segments)),
        "--cycles-per-segment",
        str(int(cycles_per_segment)),
        "--obs-version",
        DEFAULT_OBS_VERSION,
        "--physics-summary-version",
        str(DEFAULT_PHYSICS_SUMMARY_VERSION),
        "--deck",
        DEFAULT_DECK,
        "--stake-mix",
        DEFAULT_STAKE_MIX,
        "--base-lr",
        repr(float(DEFAULT_BASE_LR)),
        "--lr-min-frac",
        repr(float(DEFAULT_LR_MIN_FRAC)),
        "--target-kl",
        repr(float(DEFAULT_TARGET_KL)),
        "--weight-decay",
        str(DEFAULT_WEIGHT_DECAY),
        "--neural-gate-mode",
        "warn",
        "--kl-beta0",
        "0.0",
        "--kl-kickstart-steps",
        "0",
        "--async-prefetch-mode",
        "lag1",
        "--public-baseline-source",
        "collector",
        "--no-start-checkpoint-use-ema",
        "--seed-prefix",
        str(seed_prefix),
        "--use-v41-new-feature-adapter",
        "--v41-new-feature-init-std",
        repr(float(DEFAULT_V41_NEW_FEATURE_INIT_STD)),
        "--v42-readout-mode",
        str(cfg["v42_readout_mode"]),
        "--reinit-v42-readout",
        "--v42-backbone-lr-mult",
        str(cfg["v42_backbone_lr_mult"]),
        "--v42-head-lr-mult",
        str(cfg["v42_head_lr_mult"]),
    ]
    if not use_v42_layer_fused_pma:
        cmd.append("--use-v41-cls-readout")
    if v42_decoupled_readout:
        cmd.append("--v42-decoupled-readout")
    if use_v42_layer_fused_pma:
        cmd.extend(
            [
                "--use-v42-layer-fused-pma",
                "--v42-pma-pol-queries",
                str(int(v42_pma_pol_queries)),
                "--v42-pma-val-queries",
                str(int(v42_pma_val_queries)),
            ]
        )
    if v42_gate_lr is not None:
        cmd.extend(["--v42-gate-lr", repr(float(v42_gate_lr))])
    if str(v42_sp_mode or "off") != "off":
        cmd.extend(
            [
                "--v42-sp-mode",
                str(v42_sp_mode),
                "--v42-sp-l0-2-lambda",
                repr(float(v42_sp_l0_2_lambda)),
                "--v42-sp-l3-val-lambda",
                repr(float(v42_sp_l3_val_lambda)),
                "--v42-sp-pol-lambda",
                repr(float(v42_sp_pol_lambda)),
                "--v42-sp-cooldown",
                str(int(v42_sp_cooldown)),
                "--v42-sp-seed",
                str(int(v42_sp_seed)),
            ]
        )
    cmd.extend(f"--extra-train-flag={tok}" for tok in extra_train_tokens)
    if cfg["v41_cls_readout_init_std"] is not None:
        cmd.extend(
            [
                "--v41-cls-readout-init-std",
                str(cfg["v41_cls_readout_init_std"]),
            ]
        )
    if cfg["v42_readout_gate_init"] is not None:
        cmd.extend(
            [
                "--v42-readout-gate-init",
                str(cfg["v42_readout_gate_init"]),
            ]
        )
    meta = {
        **cfg,
        "preset": DEFAULT_PRESET,
        "base_lr": DEFAULT_BASE_LR,
        "lr_min_frac": DEFAULT_LR_MIN_FRAC,
        "target_kl": DEFAULT_TARGET_KL,
        "clip_range": DEFAULT_CLIP_RANGE,
        "v41_new_feature_init_std": DEFAULT_V41_NEW_FEATURE_INIT_STD,
        "pwin_replay_max_pending_per_env": DEFAULT_PWIN_PENDING_PER_ENV,
        "out_dir": arm_dir,
        "artifact_prefix": resolved_artifact_prefix,
        "seed_prefix": str(seed_prefix),
        "use_v42_decoupled_readout": bool(v42_decoupled_readout),
        "use_v42_layer_fused_pma": bool(use_v42_layer_fused_pma),
        "v42_pma_pol_queries": int(v42_pma_pol_queries),
        "v42_pma_val_queries": int(v42_pma_val_queries),
        "v42_gate_lr": (float(v42_gate_lr) if v42_gate_lr is not None else None),
        "v42_sp_mode": str(v42_sp_mode or "off"),
        "start_checkpoint": str(start_checkpoint),
        "segments": int(segments),
        "cycles_per_segment": int(cycles_per_segment),
        "obs_version": DEFAULT_OBS_VERSION,
        "physics_summary_version": DEFAULT_PHYSICS_SUMMARY_VERSION,
        "deck": DEFAULT_DECK,
        "stake_mix": DEFAULT_STAKE_MIX,
        "weight_decay": DEFAULT_WEIGHT_DECAY,
        "neural_gate_mode": "warn",
        "fdr_min_ante": DEFAULT_FDR_MIN_ANTE,
        "fdr_max_ante": DEFAULT_FDR_MAX_ANTE,
        "fdr_mix_ratio": DEFAULT_FDR_MIX_RATIO,
        "fdr_ring_cap": DEFAULT_FDR_RING_CAP,
        "fdr_max_replays": DEFAULT_FDR_MAX_REPLAYS,
        "pwin_calib_mask_fdr_replay": True,
        "reinit_v42_readout": True,
        "command": cmd,
    }
    return cmd, meta


def build_r3_pilot_command(
    *,
    start_checkpoint: str,
    out_dir: str,
    segments: int,
    cycles_per_segment: int,
    python: str | None = None,
    seed_prefix: str = "TOKEN_TRAIN_V42_AB_",
) -> tuple[list[str], dict[str, Any]]:
    """Build the V42-R3 single-variable balance_gate + decoupled pilot command.

    Identical to the task-848 ``balance_gate`` readout-ab arm except for the
    ``--v42-decoupled-readout`` flag and its dedicated output dir/prefix.
    """
    cmd, meta = build_readout_ab_command(
        arm=ARM_BALANCE_GATE,
        start_checkpoint=start_checkpoint,
        out_dir=out_dir,
        segments=segments,
        cycles_per_segment=cycles_per_segment,
        python=python,
        seed_prefix=seed_prefix,
        v42_decoupled_readout=True,
        arm_subdir=R3_BALANCE_GATE_DECOUPLED_DIR,
        artifact_prefix=R3_BALANCE_GATE_DECOUPLED_PREFIX,
    )
    meta = dict(meta)
    meta["mode"] = "r3-pilot"
    meta["pilot_variant"] = R3_BALANCE_GATE_DECOUPLED_DIR
    meta["arm"] = R3_BALANCE_GATE_DECOUPLED_DIR
    meta["use_v42_decoupled_readout"] = True
    meta["command"] = cmd
    return cmd, meta


def build_gate_lr_pilot_command(
    *,
    start_checkpoint: str,
    out_dir: str,
    segments: int,
    cycles_per_segment: int,
    python: str | None = None,
    seed_prefix: str = "TOKEN_TRAIN_V42_AB_",
    v42_gate_lr: float = DEFAULT_GATE_LR_PILOT,
) -> tuple[list[str], dict[str, Any]]:
    """Build the V42 single-variable balance_gate high gate-LR pilot command.

    Identical to the task-848 ``balance_gate`` readout-ab arm (decoupled OFF)
    plus dedicated absolute ``--v42-gate-lr`` (default 0.003).
    """
    cmd, meta = build_readout_ab_command(
        arm=ARM_BALANCE_GATE,
        start_checkpoint=start_checkpoint,
        out_dir=out_dir,
        segments=segments,
        cycles_per_segment=cycles_per_segment,
        python=python,
        seed_prefix=seed_prefix,
        v42_decoupled_readout=False,
        arm_subdir=GATE_LR_PILOT_SUBDIR,
        artifact_prefix=GATE_LR_PILOT_PREFIX,
        v42_gate_lr=v42_gate_lr,
    )
    meta = dict(meta)
    meta["mode"] = "gate-lr-pilot"
    meta["pilot_variant"] = GATE_LR_PILOT_SUBDIR
    meta["arm"] = ARM_BALANCE_GATE
    meta["use_v42_decoupled_readout"] = False
    meta["v42_gate_lr"] = float(v42_gate_lr)
    meta["command"] = cmd
    return cmd, meta


def build_main_command(
    *,
    resume: str,
    out_dir: str,
    v42_readout_mode: str,
    deck_mixture: str | None,
    segments: int,
    cycles_per_segment: int,
    neural_gate_mode: str = "block",
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    fdr_weighted_selection: bool = True,
    fdr_min_ante: int = DEFAULT_FDR_MIN_ANTE,
    fdr_max_ante: int = DEFAULT_FDR_MAX_ANTE,
    fdr_mix_ratio: float = DEFAULT_FDR_MIX_RATIO,
    obs_version: str = DEFAULT_OBS_VERSION,
    physics_summary_version: int = DEFAULT_PHYSICS_SUMMARY_VERSION,
    stake_mix: str = DEFAULT_STAKE_MIX,
    python: str | None = None,
    seed_prefix: str = "TOKEN_TRAIN_V42_MAIN_",
    v42_decoupled_readout: bool = False,
    use_v42_layer_fused_pma: bool = False,
    v42_pma_pol_queries: int = 4,
    v42_pma_val_queries: int = 4,
    v42_gate_lr: float | None = None,
    v42_sp_mode: str = "off",
    v42_sp_l0_2_lambda: float = 1.0,
    v42_sp_l3_val_lambda: float = 0.75,
    v42_sp_pol_lambda: float = 0.95,
    v42_sp_cooldown: int = 4,
    v42_sp_seed: int = 0,
) -> tuple[list[str], dict[str, Any]]:
    """Build exact ``run_v32a_converge.py`` command for V42 Tier-1 multi-deck + PLR main."""
    py = python or resolve_python()
    extra_train_tokens = [
        "--clip-range",
        repr(float(DEFAULT_CLIP_RANGE)),
        "--pwin-replay-max-pending-per-env",
        str(int(DEFAULT_PWIN_PENDING_PER_ENV)),
        "--fdr-min-ante",
        str(int(fdr_min_ante)),
        "--fdr-max-ante",
        str(int(fdr_max_ante)),
        "--fdr-mix-ratio",
        repr(float(fdr_mix_ratio)),
        "--fdr-ring-cap",
        str(int(DEFAULT_FDR_RING_CAP)),
        "--fdr-max-replays",
        str(int(DEFAULT_FDR_MAX_REPLAYS)),
        "--pwin-calib-mask-fdr-replay",
        "--exit-coef",
        "0.0",
        "--exit-coef-final",
        "0.0",
    ]
    cmd: list[str] = [
        py,
        "-u",
        "scripts/run_v32a_converge.py",
        "--preset",
        DEFAULT_PRESET,
        "--start-checkpoint",
        str(resume),
        "--segments-dir",
        str(out_dir),
        "--progress-out",
        str(Path(out_dir) / "progress.json"),
        "--steering-report-out",
        str(Path(out_dir) / "steering_report.txt"),
        "--artifact-prefix",
        "entity_token_v42_main",
        "--start-segment",
        "1",
        "--end-segment",
        str(int(segments)),
        "--cycles-per-segment",
        str(int(cycles_per_segment)),
        "--obs-version",
        str(obs_version),
        "--physics-summary-version",
        str(int(physics_summary_version)),
        "--stake-mix",
        str(stake_mix),
        "--base-lr",
        repr(float(DEFAULT_BASE_LR)),
        "--lr-min-frac",
        repr(float(DEFAULT_LR_MIN_FRAC)),
        "--target-kl",
        repr(float(DEFAULT_TARGET_KL)),
        "--weight-decay",
        str(float(weight_decay)),
        "--neural-gate-mode",
        str(neural_gate_mode),
        "--kl-beta0",
        "0.0",
        "--kl-kickstart-steps",
        "0",
        "--async-prefetch-mode",
        "lag1",
        "--public-baseline-source",
        "collector",
        "--no-start-checkpoint-use-ema",
        "--seed-prefix",
        str(seed_prefix),
        "--use-v41-new-feature-adapter",
        "--v41-new-feature-init-std",
        repr(float(DEFAULT_V41_NEW_FEATURE_INIT_STD)),
        "--v42-readout-mode",
        str(v42_readout_mode),
    ]
    if v42_decoupled_readout:
        cmd.append("--v42-decoupled-readout")
    if use_v42_layer_fused_pma:
        cmd.extend(
            [
                "--use-v42-layer-fused-pma",
                "--v42-pma-pol-queries",
                str(int(v42_pma_pol_queries)),
                "--v42-pma-val-queries",
                str(int(v42_pma_val_queries)),
            ]
        )
    if v42_gate_lr is not None:
        cmd.extend(["--v42-gate-lr", repr(float(v42_gate_lr))])
    if str(v42_sp_mode or "off") != "off":
        cmd.extend(
            [
                "--v42-sp-mode",
                str(v42_sp_mode),
                "--v42-sp-l0-2-lambda",
                repr(float(v42_sp_l0_2_lambda)),
                "--v42-sp-l3-val-lambda",
                repr(float(v42_sp_l3_val_lambda)),
                "--v42-sp-pol-lambda",
                repr(float(v42_sp_pol_lambda)),
                "--v42-sp-cooldown",
                str(int(v42_sp_cooldown)),
                "--v42-sp-seed",
                str(int(v42_sp_seed)),
            ]
        )
    cmd.extend(f"--extra-train-flag={tok}" for tok in extra_train_tokens)
    if deck_mixture:
        cmd.extend(["--deck-mixture", str(deck_mixture)])
    if fdr_weighted_selection:
        cmd.append("--fdr-weighted-selection")
    meta = {
        "mode": "main",
        "preset": DEFAULT_PRESET,
        "base_lr": DEFAULT_BASE_LR,
        "lr_min_frac": DEFAULT_LR_MIN_FRAC,
        "target_kl": DEFAULT_TARGET_KL,
        "clip_range": DEFAULT_CLIP_RANGE,
        "v41_new_feature_init_std": DEFAULT_V41_NEW_FEATURE_INIT_STD,
        "pwin_replay_max_pending_per_env": DEFAULT_PWIN_PENDING_PER_ENV,
        "resume": str(resume),
        "out_dir": str(out_dir),
        "segments": int(segments),
        "cycles_per_segment": int(cycles_per_segment),
        "obs_version": str(obs_version),
        "physics_summary_version": int(physics_summary_version),
        "v42_readout_mode": str(v42_readout_mode),
        "use_v42_decoupled_readout": bool(v42_decoupled_readout),
        "use_v42_layer_fused_pma": bool(use_v42_layer_fused_pma),
        "v42_pma_pol_queries": int(v42_pma_pol_queries),
        "v42_pma_val_queries": int(v42_pma_val_queries),
        "v42_gate_lr": (float(v42_gate_lr) if v42_gate_lr is not None else None),
        "v42_sp_mode": str(v42_sp_mode or "off"),
        "deck_mixture": deck_mixture,
        "fdr_weighted_selection": bool(fdr_weighted_selection),
        "fdr_min_ante": int(fdr_min_ante),
        "fdr_max_ante": int(fdr_max_ante),
        "fdr_mix_ratio": float(fdr_mix_ratio),
        "fdr_ring_cap": DEFAULT_FDR_RING_CAP,
        "fdr_max_replays": DEFAULT_FDR_MAX_REPLAYS,
        "weight_decay": float(weight_decay),
        "neural_gate_mode": str(neural_gate_mode),
        "pwin_calib_mask_fdr_replay": True,
        "command": cmd,
    }
    return cmd, meta


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if val == val and abs(val) != float("inf") else None


def _get_nested(data: dict[str, Any], *keys: str) -> Any:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _safe_nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value) if value >= 0 else None


def _compute_wilson_safe(wins: int | None, games: int | None) -> dict[str, Any] | None:
    if wins is None or games is None or games <= 0 or wins < 0 or wins > games:
        return None
    return wilson_confidence_interval(wins, games)


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(
        (
            max(0.0, min(1.0, float(p))),
            i,
        )
        for i, p in enumerate(p_values)
    )
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (p_val, orig_idx) in enumerate(indexed):
        scaled = float(m - rank) * p_val
        if scaled > running_max:
            running_max = scaled
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


def _extract_segment_metrics(
    gold_path: Path,
    white_path: Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    gold_raw = json.loads(gold_path.read_text(encoding="utf-8"))
    gs = _get_nested(gold_raw, "results", "student") or {}
    ws: dict[str, Any] = {}
    if white_path is not None and white_path.exists():
        white_raw = json.loads(white_path.read_text(encoding="utf-8"))
        ws = _get_nested(white_raw, "results", "student") or {}

    repr_h = gs.get("repr_health") or {}
    death_b = gs.get("death_ante_buckets") or gs.get("death_buckets") or {}
    strat = gs.get("strategic_diversity") or {}
    winning_hands = strat.get("winning_hands") or {}
    spectral_used = strat.get("spectral_used")
    if spectral_used is None:
        spectral_used = _get_nested(strat, "spectral", "used")
    if spectral_used is None:
        # Sum direct-use c_* Spectral counts if reported per-card.
        cards = strat.get("cards") or {}
        if isinstance(cards, dict):
            total_spec = 0
            found_spec = False
            for k, v in cards.items():
                if str(k).startswith("c_") and isinstance(v, dict):
                    used = v.get("used")
                    if isinstance(used, int) and not isinstance(used, bool):
                        total_spec += used
                        found_spec = True
            if found_spec:
                spectral_used = total_spec
    combat_audit = gs.get("combat_audit") or gs.get("decision_audit") or {}
    effort = gs.get("effort_summary") or gs.get("effort_metrics") or {}
    gate_stats = gs.get("v42_readout_gate_stats") or {}
    sla = gs.get("sla") or {}

    d13 = death_b.get("D1-3")
    if d13 is None:
        d13 = death_b.get("d1_3")
    if d13 is None:
        d13 = death_b.get("ante_1_3")

    val_ece_pwin_g = gs.get("val_ece_pwin_g")
    if val_ece_pwin_g is None:
        val_ece_pwin_g = gs.get("val_ece_pwin_game_weighted")

    discard_over_lethal = gs.get("discard_over_lethal")
    if discard_over_lethal is None:
        discard_over_lethal = effort.get("discard_over_lethal")
    if discard_over_lethal is None:
        discard_over_lethal = combat_audit.get("discard_over_lethal")

    hl1_fatal = gs.get("hl1_fatal")
    if hl1_fatal is None:
        hl1_fatal = combat_audit.get("hl1_fatal")

    gold_wins = _safe_nonneg_int(gs.get("wins"))
    gold_games = _safe_nonneg_int(gs.get("games"))
    white_wins = _safe_nonneg_int(ws.get("wins"))
    white_games = _safe_nonneg_int(ws.get("games"))
    gold_wilson_95 = _compute_wilson_safe(gold_wins, gold_games)
    white_wilson_95 = _compute_wilson_safe(white_wins, white_games)

    metrics = {
        "readout_e90": _safe_float(
            repr_h.get("readout_e90", gs.get("readout_e90"))
        ),
        "policy_head_in_e90": _safe_float(
            repr_h.get("policy_head_in_e90", gs.get("policy_head_in_e90"))
        ),
        "value_head_in_e90": _safe_float(
            repr_h.get("value_head_in_e90", gs.get("value_head_in_e90"))
        ),
        "final_cls_e90": _safe_float(
            repr_h.get("final_cls_e90", gs.get("final_cls_e90"))
        ),
        "cls_to_pool_ratio": _safe_float(
            repr_h.get("cls_to_pool_ratio", gs.get("cls_to_pool_ratio"))
        ),
        "blind_shop_cos": _safe_float(
            repr_h.get("blind_shop_cos", gs.get("blind_shop_cos"))
        ),
        "v42_readout_gate_mean": _safe_float(gate_stats.get("mean")),
        "gold_win_pct": _safe_float(gs.get("win_rate_pct")),
        "gold_wins": gold_wins,
        "gold_games": gold_games,
        "gold_wilson_95": gold_wilson_95,
        "white_win_pct": _safe_float(ws.get("win_rate_pct")),
        "white_wins": white_wins,
        "white_games": white_games,
        "white_wilson_95": white_wilson_95,
        "mean_ante": _safe_float(gs.get("mean_ante")),
        "d1_3": d13,
        "val_ece_pwin_g": _safe_float(val_ece_pwin_g),
        "hl1_fatal": hl1_fatal,
        "discard_over_lethal": discard_over_lethal,
        "winning_hands_available": winning_hands.get("available"),
        "spectral_used": spectral_used,
        "unclassified_keys": strat.get("unclassified_keys"),
        "sla_passed": sla.get("passed"),
        "nan_count": int(gs.get("nan_count", 0) or 0),
        "inf_count": int(gs.get("inf_count", 0) or 0),
    }
    raw_outcomes = {
        "gold": {
            "games": gold_games,
            "wins": gold_wins,
            "win_rate_pct": metrics["gold_win_pct"],
            "seed_outcomes": gs.get("seed_outcomes"),
            "outcomes": gs.get("outcomes"),
        },
        "white": {
            "games": white_games,
            "wins": white_wins,
            "win_rate_pct": metrics["white_win_pct"],
            "seed_outcomes": ws.get("seed_outcomes"),
            "outcomes": ws.get("outcomes"),
        },
    }
    return metrics, raw_outcomes


def _find_arm_segments(
    arm_dir: Path, arm: str, segments: int
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    prefix = f"entity_token_v42_{arm}"
    rows: list[dict[str, Any]] = []
    outcomes_by_seg: dict[int, dict[str, Any]] = {}
    for seg in range(1, max(1, int(segments)) + 1):
        gold_path = arm_dir / f"eval_{prefix}_seg{seg}_gold500.json"
        white_path = arm_dir / f"eval_{prefix}_seg{seg}_white100.json"
        if not gold_path.exists():
            continue
        metrics, raw_outcomes = _extract_segment_metrics(gold_path, white_path)
        metrics["segment"] = seg
        rows.append(metrics)
        outcomes_by_seg[seg] = raw_outcomes
    return rows, outcomes_by_seg


def _structural_cleared(m: dict[str, Any]) -> bool:
    pol = m.get("policy_head_in_e90")
    cls_e = m.get("final_cls_e90")
    ratio = m.get("cls_to_pool_ratio")
    bcos = m.get("blind_shop_cos")
    return (
        pol is not None
        and pol >= 25.0
        and cls_e is not None
        and cls_e >= 20.0
        and ratio is not None
        and ratio >= 0.70
        and bcos is not None
        and bcos < 0.85
    )


def _perf_safety_cleared(m: dict[str, Any]) -> bool:
    gold = m.get("gold_win_pct")
    white = m.get("white_win_pct")
    sla = m.get("sla_passed")
    nan_c = int(m.get("nan_count", 0) or 0)
    inf_c = int(m.get("inf_count", 0) or 0)
    return (
        gold is not None
        and gold >= 27.2
        and (white is None or white >= 85.0)
        and sla is True
        and nan_c == 0
        and inf_c == 0
    )


def decide_readout_ab_winner(
    arm_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, str]:
    """Apply the pre-registered decision matrix from V42_READOUT_AB_PILOT_PLAN.md."""
    a_rows = arm_rows.get(ARM_DIRECT_POOL_REPLACE) or []
    b_rows = arm_rows.get(ARM_BALANCE_GATE) or []
    if not a_rows or not b_rows:
        return {
            "verdict": "INCOMPLETE",
            "reason": "Missing eval JSON outputs for one or both pilot arms.",
        }
    a_last = a_rows[-1]
    b_last = b_rows[-1]
    a_struct = _structural_cleared(a_last)
    b_struct = _structural_cleared(b_last)
    a_perf = _perf_safety_cleared(a_last)
    b_perf = _perf_safety_cleared(b_last)

    a_pol = a_last.get("policy_head_in_e90")
    b_pol = b_last.get("policy_head_in_e90")
    a_cls = a_last.get("final_cls_e90")
    b_cls = b_last.get("final_cls_e90")
    a_bcos = a_last.get("blind_shop_cos")
    b_bcos = b_last.get("blind_shop_cos")
    a_gold = a_last.get("gold_win_pct")
    b_gold = b_last.get("gold_win_pct")
    a_white = a_last.get("white_win_pct")
    a_sla = a_last.get("sla_passed") is True

    if a_struct and b_struct and a_perf and b_perf:
        return {
            "verdict": f"PROMOTE {ARM_DIRECT_POOL_REPLACE}",
            "reason": (
                "Both arms cleared structural and performance/safety targets; "
                "prefer direct_pool_replace (zero extra gate parameters)."
            ),
        }
    if (
        (not a_perf or not a_struct)
        and b_pol is not None
        and b_pol >= 22.0
        and b_gold is not None
        and b_gold >= 27.2
        and b_last.get("sla_passed") is True
    ):
        return {
            "verdict": f"PROMOTE {ARM_BALANCE_GATE}",
            "reason": (
                "direct_pool_replace did not cleanly recover within pilot budget "
                "while balance_gate lifted policy_head_in_e90 >= 22 and recovered Gold Win%."
            ),
        }
    a_slope_pos = (
        len(a_rows) >= 2
        and a_rows[0].get("gold_win_pct") is not None
        and a_gold is not None
        and a_gold > a_rows[0]["gold_win_pct"]
    )
    a_beats_b_struct = (
        a_pol is not None
        and b_pol is not None
        and a_pol >= b_pol
        and a_bcos is not None
        and b_bcos is not None
        and a_bcos <= b_bcos
    )
    if (
        a_struct
        and a_slope_pos
        and a_beats_b_struct
        and (a_white is None or a_white >= 85.0)
        and a_sla
    ):
        return {
            "verdict": f"EXTEND {ARM_DIRECT_POOL_REPLACE} (+1-2 segs)",
            "reason": (
                "direct_pool_replace cleared structural targets with positive seg1->seg2 "
                "Gold Win% slope and leads balance_gate on policy_head_in_e90/blind_shop_cos."
            ),
        }
    a_failed_lift = (a_pol is None or a_pol < 22.0) and (a_cls is None or a_cls < 20.0)
    b_failed_lift = (b_pol is None or b_pol < 22.0) and (b_cls is None or b_cls < 20.0)
    both_failed_sla = (a_last.get("sla_passed") is False) and (
        b_last.get("sla_passed") is False
    )
    if (a_failed_lift and b_failed_lift) or both_failed_sla:
        return {
            "verdict": "STOP & DIAGNOSE",
            "reason": (
                "Neither arm cleared structural lift (policy_head_in_e90 < 22 and "
                "final_cls_e90 < 20) or both failed SLA gates."
            ),
        }
    if a_struct and a_perf:
        return {
            "verdict": f"PROMOTE {ARM_DIRECT_POOL_REPLACE}",
            "reason": "direct_pool_replace cleared structural and performance/safety targets.",
        }
    if b_struct and b_perf:
        return {
            "verdict": f"PROMOTE {ARM_BALANCE_GATE}",
            "reason": "balance_gate cleared structural and performance/safety targets.",
        }
    return {
        "verdict": "STOP & DIAGNOSE",
        "reason": "No arm satisfied promotion criteria; inspect full telemetry before main.",
    }


def _fmt_cell(val: Any, fmt: str = "") -> str:
    if val is None:
        return "-"
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, float) and fmt:
        return format(val, fmt)
    return str(val)


def _fmt_rate_with_ci(rate: float | None, ci: dict[str, Any] | None) -> str:
    if rate is None:
        return "-"
    if ci is None:
        return f"{rate:.2f}"
    return f"{rate:.2f} [{ci['low_pct']:.1f}, {ci['high_pct']:.1f}]"


def _compute_paired_comparisons(
    arm_outcomes: dict[str, dict[int, dict[str, Any]]],
    *,
    baseline_arm: str = ARM_DIRECT_POOL_REPLACE,
    candidate_arm: str = ARM_BALANCE_GATE,
) -> list[dict[str, Any]]:
    base_segs = arm_outcomes.get(baseline_arm) or {}
    cand_segs = arm_outcomes.get(candidate_arm) or {}
    common_segs = sorted(set(base_segs) & set(cand_segs))
    entries: list[dict[str, Any]] = []
    p_indices: list[int] = []
    p_values: list[float] = []
    for seg in common_segs:
        for bench in ("gold", "white"):
            b_data = base_segs[seg].get(bench) or {}
            c_data = cand_segs[seg].get(bench) or {}
            if b_data.get("games") is None and c_data.get("games") is None:
                continue
            stats = compute_promotion_statistics(b_data, c_data, min_games=1)
            mcn = stats.get("paired_mcnemar") or {}
            w95 = stats.get("wilson_95") or {}
            entry: dict[str, Any] = {
                "segment": seg,
                "benchmark": bench,
                "baseline_arm": baseline_arm,
                "candidate_arm": candidate_arm,
                "available": bool(mcn.get("available")),
                "reason": mcn.get("reason"),
                "paired_mcnemar": mcn,
                "wilson_95": w95,
                "holm_p_value": None,
                "holm_significant_0_05": None,
            }
            if mcn.get("available") and mcn.get("exact_p_value") is not None:
                p_indices.append(len(entries))
                p_values.append(float(mcn["exact_p_value"]))
            entries.append(entry)
    if p_values:
        adj = holm_bonferroni_adjust(p_values)
        for entry_idx, adj_p in zip(p_indices, adj, strict=True):
            entries[entry_idx]["holm_p_value"] = round(float(adj_p), 12)
            entries[entry_idx]["holm_significant_0_05"] = bool(adj_p < 0.05)
    return entries


def render_comparison_markdown(
    out_dir: Path,
    *,
    segments: int,
) -> tuple[str, dict[str, Any]]:
    """Load arm eval JSONs under ``out_dir`` and render Markdown table + verdict."""
    arm_rows: dict[str, list[dict[str, Any]]] = {}
    arm_outcomes: dict[str, dict[int, dict[str, Any]]] = {}
    for arm in ARMS:
        rows, outcomes = _find_arm_segments(out_dir / arm, arm, segments)
        arm_rows[arm] = rows
        arm_outcomes[arm] = outcomes
    decision = decide_readout_ab_winner(arm_rows)
    paired_tests = _compute_paired_comparisons(arm_outcomes)
    headers = [
        "arm",
        "seg",
        "readout/pol/val e90",
        "final_cls_e90",
        "cls_to_pool_ratio",
        "blind_shop_cos",
        "v42_readout_gate_mean",
        "GOLD_BENCH Win% (95% CI)",
        "WHITE_100 (95% CI)",
        "mean_ante",
        "D1–3",
        "val_ece_pwin_g",
        "hl1_fatal",
        "discard_over_lethal",
        "winning_hands.available",
        "spectral_used",
        "unclassified_keys",
        "sla.passed",
    ]
    lines = [
        "# V42 Readout A/B Pilot Comparison",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for arm in ARMS:
        rows = arm_rows.get(arm) or []
        if not rows:
            lines.append(f"| {arm} | - | " + " | ".join("-" for _ in headers[2:]) + " |")
            continue
        for m in rows:
            e90_triple = (
                f"{_fmt_cell(m.get('readout_e90'), '.0f')}/"
                f"{_fmt_cell(m.get('policy_head_in_e90'), '.0f')}/"
                f"{_fmt_cell(m.get('value_head_in_e90'), '.0f')}"
            )
            cells = [
                arm,
                str(m.get("segment", "-")),
                e90_triple,
                _fmt_cell(m.get("final_cls_e90"), ".1f"),
                _fmt_cell(m.get("cls_to_pool_ratio"), ".4f"),
                _fmt_cell(m.get("blind_shop_cos"), ".4f"),
                _fmt_cell(m.get("v42_readout_gate_mean"), ".4f"),
                _fmt_rate_with_ci(m.get("gold_win_pct"), m.get("gold_wilson_95")),
                _fmt_rate_with_ci(m.get("white_win_pct"), m.get("white_wilson_95")),
                _fmt_cell(m.get("mean_ante"), ".3f"),
                _fmt_cell(m.get("d1_3")),
                _fmt_cell(m.get("val_ece_pwin_g"), ".4f"),
                _fmt_cell(m.get("hl1_fatal")),
                _fmt_cell(m.get("discard_over_lethal")),
                _fmt_cell(m.get("winning_hands_available")),
                _fmt_cell(m.get("spectral_used")),
                _fmt_cell(m.get("unclassified_keys")),
                _fmt_cell(m.get("sla_passed")),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    paired_available = [t for t in paired_tests if t.get("available")]
    lines.extend(["", "## Paired Tests (McNemar Exact & Holm-Bonferroni)", ""])
    if paired_available:
        p_headers = [
            "seg",
            "bench",
            "delta_pp",
            "newcombe_95_ci_pp",
            "b/c",
            "mcnemar_p",
            "holm_p",
            "sig_0_05",
        ]
        lines.append("| " + " | ".join(p_headers) + " |")
        lines.append("| " + " | ".join("---" for _ in p_headers) + " |")
        for t in paired_available:
            mcn = t["paired_mcnemar"]
            delta_ci = (t.get("wilson_95") or {}).get("paired_delta") or {}
            ci_str = (
                f"[{delta_ci['low_pp']:+.2f}, {delta_ci['high_pp']:+.2f}]"
                if "low_pp" in delta_ci and "high_pp" in delta_ci
                else "-"
            )
            cells = [
                str(t["segment"]),
                str(t["benchmark"]),
                f"{mcn['delta_pp']:+.2f}",
                ci_str,
                f"{mcn['discordant_b']}/{mcn['discordant_c']}",
                f"{mcn['exact_p_value']:.4g}",
                f"{t['holm_p_value']:.4g}",
                str(bool(t["holm_significant_0_05"])),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    else:
        lines.append("Paired per-seed outcomes unavailable for McNemar/Newcombe tests.")
    lines.extend(
        [
            "",
            f"## Verdict: {decision['verdict']}",
            "",
            decision["reason"],
            "",
        ]
    )
    return "\n".join(lines), {
        "arms": arm_rows,
        "paired_tests": paired_tests,
        "decision": decision,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified V42 Readout A/B & Main driver")
    p.add_argument(
        "--mode",
        choices=("readout-ab", "main", "r3-pilot", "gate-lr-pilot"),
        required=True,
        help=(
            "Execution mode: readout-ab pilot, r3-pilot (balance_gate + "
            "decoupled readout single-variable pilot), gate-lr-pilot "
            "(balance_gate high gate-LR pilot), or Tier-1 main."
        ),
    )
    p.add_argument(
        "--start-checkpoint",
        default=DEFAULT_AB_START_CHECKPOINT,
        help="Start checkpoint path (default: V41 main seg6 for readout-ab).",
    )
    p.add_argument(
        "--resume",
        default=None,
        help="Resume checkpoint path for --mode main (overrides --start-checkpoint).",
    )
    p.add_argument(
        "--skip-sha-check",
        action="store_true",
        default=False,
        help="Skip SHA-256 verification on readout-ab start checkpoint.",
    )
    p.add_argument(
        "--arm",
        type=normalize_arm_name,
        default="both",
        help="Pilot arm: direct_pool_replace (alias: replace), balance_gate, or both.",
    )
    p.add_argument("--segments", type=int, default=2)
    p.add_argument("--cycles-per-segment", type=int, default=100)
    p.add_argument("--out-dir", default=None)
    p.add_argument(
        "--obs-version", choices=OBS_VERSION_CHOICES, default=DEFAULT_OBS_VERSION
    )
    p.add_argument(
        "--physics-summary-version",
        type=int,
        choices=(1, 2),
        default=DEFAULT_PHYSICS_SUMMARY_VERSION,
    )
    p.add_argument(
        "--v42-readout-mode",
        choices=("legacy", "replace", "direct_pool_replace", "balance_gate"),
        default=ARM_DIRECT_POOL_REPLACE,
        help="Winning readout mode for --mode main.",
    )
    p.add_argument(
        "--v42-decoupled-readout",
        action="store_true",
        default=False,
        help="Pass --v42-decoupled-readout to training (readout-ab/main/r3-pilot).",
    )
    p.add_argument(
        "--use-v42-layer-fused-pma",
        action="store_true",
        default=False,
        help="Opt-in V42-R1: Layer-Fused Decoupled PMA readout (default OFF).",
    )
    p.add_argument("--v42-pma-pol-queries", type=int, default=4)
    p.add_argument("--v42-pma-val-queries", type=int, default=4)
    p.add_argument(
        "--v42-gate-lr",
        type=float,
        default=None,
        help=(
            "Opt-in absolute LR for V42 readout gate parameters in a dedicated "
            "weight-decay=0 AdamW group (default None keeps legacy grouping; "
            "gate-lr-pilot defaults to 0.003)."
        ),
    )
    p.add_argument(
        "--v42-sp-mode",
        choices=("off", "on_start", "adaptive"),
        default="off",
        help="V42-R2 asymmetric Shrink-and-Perturb mode (default: off).",
    )
    p.add_argument("--v42-sp-l0-2-lambda", type=float, default=1.0)
    p.add_argument("--v42-sp-l3-val-lambda", type=float, default=0.75)
    p.add_argument("--v42-sp-pol-lambda", type=float, default=0.95)
    p.add_argument("--v42-sp-cooldown", type=int, default=4)
    p.add_argument("--v42-sp-seed", type=int, default=0)
    p.add_argument("--deck-mixture", default=None)
    p.add_argument(
        "--fdr-weighted-selection",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--fdr-min-ante", type=int, default=DEFAULT_FDR_MIN_ANTE)
    p.add_argument("--fdr-max-ante", type=int, default=DEFAULT_FDR_MAX_ANTE)
    p.add_argument("--fdr-mix-ratio", type=float, default=DEFAULT_FDR_MIX_RATIO)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument(
        "--neural-gate-mode",
        choices=("warn", "block", "off"),
        default="block",
        help="Neural gate mode for --mode main (readout-ab is fixed to warn).",
    )
    p.add_argument("--dry-run", action="store_true", default=False)
    p.add_argument("--compare", action="store_true", default=False)
    p.add_argument(
        "--compare-only",
        action="store_true",
        default=False,
        help="Render comparison report from existing arm outputs without running training.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    py = resolve_python()

    if args.mode == "gate-lr-pilot":
        out_root = Path(args.out_dir or DEFAULT_GATE_LR_PILOT_OUT_ROOT)
        sha_info = verify_start_checkpoint_sha(
            Path(args.start_checkpoint),
            skip_sha_check=bool(args.skip_sha_check),
        )
        gate_lr = (
            DEFAULT_GATE_LR_PILOT
            if args.v42_gate_lr is None
            else float(args.v42_gate_lr)
        )
        cmd, meta = build_gate_lr_pilot_command(
            start_checkpoint=str(args.start_checkpoint),
            out_dir=str(out_root),
            segments=int(args.segments),
            cycles_per_segment=int(args.cycles_per_segment),
            python=py,
            v42_gate_lr=gate_lr,
        )
        meta["start_checkpoint_check"] = sha_info
        if args.dry_run:
            print(json.dumps(meta, indent=2), flush=True)
            return 0
        env = dict(os.environ)
        env.setdefault("PYTHONPATH", "src")
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, check=False)
        return int(proc.returncode)

    if args.mode == "r3-pilot":
        out_dir = Path(args.out_dir or DEFAULT_R3_PILOT_OUT_ROOT)
        sha_info = verify_start_checkpoint_sha(
            Path(args.start_checkpoint),
            skip_sha_check=bool(args.skip_sha_check),
        )
        cmd, meta = build_r3_pilot_command(
            start_checkpoint=str(args.start_checkpoint),
            out_dir=str(out_dir),
            segments=int(args.segments),
            cycles_per_segment=int(args.cycles_per_segment),
            python=py,
        )
        meta["start_checkpoint_check"] = sha_info
        if args.dry_run:
            print(json.dumps(meta, indent=2), flush=True)
            return 0
        env = dict(os.environ)
        env.setdefault("PYTHONPATH", "src")
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, check=False)
        return int(proc.returncode)

    if args.mode == "readout-ab":
        out_dir = Path(args.out_dir or DEFAULT_AB_OUT_DIR)
        if args.compare_only and not args.dry_run:
            md, payload = render_comparison_markdown(out_dir, segments=args.segments)
            print(md, flush=True)
            report_path = out_dir / "readout_ab_comparison.md"
            json_path = out_dir / "readout_ab_comparison.json"
            if out_dir.exists():
                report_path.write_text(md, encoding="utf-8")
                json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return 0

        sha_info = verify_start_checkpoint_sha(
            Path(args.start_checkpoint),
            skip_sha_check=bool(args.skip_sha_check),
        )
        selected_arms = list(ARMS) if args.arm == "both" else [args.arm]
        plan: dict[str, Any] = {
            "mode": "readout-ab",
            "python": py,
            "start_checkpoint_check": sha_info,
            "out_dir": str(out_dir),
            "arms": {},
        }
        cmds: list[tuple[str, list[str]]] = []
        for arm in selected_arms:
            cmd, meta = build_readout_ab_command(
                arm=arm,
                start_checkpoint=str(args.start_checkpoint),
                out_dir=str(out_dir),
                segments=int(args.segments),
                cycles_per_segment=int(args.cycles_per_segment),
                python=py,
                v42_decoupled_readout=bool(args.v42_decoupled_readout),
                use_v42_layer_fused_pma=bool(args.use_v42_layer_fused_pma),
                v42_pma_pol_queries=int(args.v42_pma_pol_queries),
                v42_pma_val_queries=int(args.v42_pma_val_queries),
                v42_gate_lr=args.v42_gate_lr,
                v42_sp_mode=str(args.v42_sp_mode),
                v42_sp_l0_2_lambda=float(args.v42_sp_l0_2_lambda),
                v42_sp_l3_val_lambda=float(args.v42_sp_l3_val_lambda),
                v42_sp_pol_lambda=float(args.v42_sp_pol_lambda),
                v42_sp_cooldown=int(args.v42_sp_cooldown),
                v42_sp_seed=int(args.v42_sp_seed),
            )
            plan["arms"][arm] = meta
            cmds.append((arm, cmd))

        if args.dry_run:
            print(json.dumps(plan, indent=2), flush=True)
            if args.compare:
                md, _ = render_comparison_markdown(out_dir, segments=args.segments)
                print(md, flush=True)
            return 0

        for arm, cmd in cmds:
            print(f"[run_v42] launching arm={arm}", flush=True)
            env = dict(os.environ)
            env.setdefault("PYTHONPATH", "src")
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, check=False)
            if proc.returncode != 0:
                print(
                    f"[run_v42] arm={arm} failed with exit code {proc.returncode}",
                    file=sys.stderr,
                    flush=True,
                )
                return int(proc.returncode)

        if args.compare or args.arm == "both":
            md, payload = render_comparison_markdown(out_dir, segments=args.segments)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "readout_ab_comparison.md").write_text(md, encoding="utf-8")
            (out_dir / "readout_ab_comparison.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )
            print(md, flush=True)
        return 0

    # --mode main
    resume = str(args.resume or args.start_checkpoint)
    out_dir_str = str(args.out_dir or DEFAULT_MAIN_OUT_DIR)
    cmd, meta = build_main_command(
        resume=resume,
        out_dir=out_dir_str,
        v42_readout_mode=str(args.v42_readout_mode),
        deck_mixture=args.deck_mixture,
        segments=int(args.segments),
        cycles_per_segment=int(args.cycles_per_segment),
        neural_gate_mode=str(args.neural_gate_mode),
        weight_decay=float(args.weight_decay),
        fdr_weighted_selection=bool(args.fdr_weighted_selection),
        fdr_min_ante=int(args.fdr_min_ante),
        fdr_max_ante=int(args.fdr_max_ante),
        fdr_mix_ratio=float(args.fdr_mix_ratio),
        obs_version=str(args.obs_version),
        physics_summary_version=int(args.physics_summary_version),
        python=py,
        v42_decoupled_readout=bool(args.v42_decoupled_readout),
        use_v42_layer_fused_pma=bool(args.use_v42_layer_fused_pma),
        v42_pma_pol_queries=int(args.v42_pma_pol_queries),
        v42_pma_val_queries=int(args.v42_pma_val_queries),
        v42_gate_lr=args.v42_gate_lr,
        v42_sp_mode=str(args.v42_sp_mode),
        v42_sp_l0_2_lambda=float(args.v42_sp_l0_2_lambda),
        v42_sp_l3_val_lambda=float(args.v42_sp_l3_val_lambda),
        v42_sp_pol_lambda=float(args.v42_sp_pol_lambda),
        v42_sp_cooldown=int(args.v42_sp_cooldown),
        v42_sp_seed=int(args.v42_sp_seed),
    )
    if args.dry_run:
        print(json.dumps(meta, indent=2), flush=True)
        return 0
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", "src")
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
