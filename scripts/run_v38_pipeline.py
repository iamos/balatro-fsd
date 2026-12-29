#!/usr/bin/env python3
"""One-command v38c pipeline: GRVC -> Pool Reanalyze -> GISE training.

Safety:
- Pure Python orchestration only.
- GRVC gate must pass before Pool Reanalyze / training proceeds:
    val_ece < 0.08, |train_ece - val_ece| <= 0.025, policy_logits_max_abs_diff == 0.0
- STANDARD_DEFAULTS is the single source of truth; CLI flags override only supplied keys.
- Seed windows are parameterized by --seeds-start / --num-seeds / --exit-seed-max-index;
  defaults reproduce the historical 0..1999 v38c plan and artifact names.
- Interpreter resolves from TORCH_PY else sys.executable; --preset propagates to all stages.
- --audit-exit-dataset is ON by default (--no-audit-exit-dataset opt-out) and enforces
  report status PASS with --fail-on-warn.
- Use --dry-run to print all resolved stage commands and resolved config without
  creating files or launching any training process.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from balatro_fsd import cli_presets  # noqa: E402
from balatro_fsd.cli_presets import (  # noqa: E402,F401
    FIGHTING_SPIRIT_DEFAULTS,
    STANDARD_DEFAULTS,
    V39C_EXIT_SEED_MAX_INDEX,
    V39C_NUM_SEEDS,
    V39C_PRESET_NAMES,
    V39C_POSITIVE_MINING,
    V39C_RESET_EXIT_SCHEDULE,
    V39C_SEED_START,
    is_v39c_preset,
    validate_v39c_seed_window,
)
from balatro_fsd.review.postgame_review import (  # noqa: E402
    CATEGORIES as REVIEW_CATEGORIES,
    DEFAULT_REVIEW_CATEGORIES,
)
from balatro_fsd.training.obs_versions import (  # noqa: E402
    OBS_VERSION_CHOICES,
    OBS_VERSION_V9,
    normalize_obs_version,
)

PIPELINE_STEPS: tuple[str, ...] = ("grvc", "reanalyze", "train")
REVIEW_PRESETS: tuple[str, ...] = (
    "v38c-auto",
    "v38c-mps",
    "v38c-cuda",
    "v38c-cpu",
    *V39C_PRESET_NAMES,
)
DEFAULT_SEEDS_START = int(STANDARD_DEFAULTS["seeds_start"])
DEFAULT_NUM_SEEDS = int(STANDARD_DEFAULTS["num_seeds"])
DEFAULT_MAX_INFLECTIONS = int(STANDARD_DEFAULTS["max_inflections"])
DEFAULT_CATEGORIES: tuple[str, ...] = tuple(DEFAULT_REVIEW_CATEGORIES)
DEFAULT_CATEGORIES_STR = ",".join(DEFAULT_CATEGORIES)
# Mirrors EXIT_TRAIN_MAX_INDEX in balatro_fsd.review.postgame_review.
DEFAULT_EXIT_SEED_MAX_INDEX = int(STANDARD_DEFAULTS["exit_seed_max_index"])
DEFAULT_OBS_VERSION = OBS_VERSION_V9
DEFAULT_GRVC_VAL_SEEDS = 200
GRVC_GATE_VAL_ECE_MAX = cli_presets.GRVC_GATE_VAL_ECE_MAX
GRVC_GATE_TRAIN_VAL_GAP_MAX = cli_presets.GRVC_GATE_ABS_TRAIN_VAL_ECE_GAP_MAX
GRVC_GATE_POLICY_LOGIT_DIFF = cli_presets.GRVC_GATE_POLICY_LOGITS_MAX_ABS_DIFF


def _bool_flag(name: str, enabled: bool) -> list[str]:
    return [f"--{name}" if enabled else f"--no-{name}"]


def _device_for_preset(preset: str, torch_module: Any | None = None) -> str:
    name = str(preset).strip().lower()
    for prefix in ("v38c-", "v39c-"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    if name == "mps":
        return "mps"
    if name == "cuda":
        return "cuda"
    if name == "cpu":
        return "cpu"
    if name == "auto":
        return cli_presets.resolve_auto_device(torch_module)
    raise ValueError(f"unknown pipeline preset: {preset!r}")


def _resolve_python_executable() -> str:
    """Resolve the training/eval interpreter consistently (TORCH_PY or sys.executable)."""
    torch_py = str(os.environ.get("TORCH_PY", "")).strip()
    return torch_py or sys.executable


def _stage_cmd(*args: str) -> list[str]:
    return [_resolve_python_executable(), *[str(a) for a in args]]


def _resolve_seed_window(
    *,
    seeds_start: int,
    num_seeds: int,
    exit_seed_max_index: int,
) -> dict[str, int]:
    """Validate the EXIT_TRAIN seed window and split GRVC train/val windows."""
    try:
        start = int(seeds_start)
        count = int(num_seeds)
        max_index = int(exit_seed_max_index)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "seeds_start, num_seeds, and exit_seed_max_index must be integers"
        ) from exc
    if start < 0:
        raise ValueError(f"seeds_start must be >= 0, got {start}")
    if count < 2:
        raise ValueError(f"num_seeds must be >= 2 (train+val), got {count}")
    if max_index < 0:
        raise ValueError(f"exit_seed_max_index must be >= 0, got {max_index}")
    review_end = start + count - 1
    if max_index < review_end:
        raise ValueError(
            f"exit_seed_max_index={max_index} below requested seed end {review_end} "
            f"(seeds_start={start}, num_seeds={count})"
        )
    # Match the historical v38c 10% validation split (200 of 2000), capped at 200.
    val_count = min(DEFAULT_GRVC_VAL_SEEDS, max(1, count // 10))
    train_count = count - val_count
    if train_count <= 0:
        raise ValueError(
            f"num_seeds={count} leaves no GRVC training seeds after {val_count} val seeds"
        )
    train_end = start + train_count - 1
    val_start = train_end + 1
    return {
        "seeds_start": start,
        "num_seeds": count,
        "exit_seed_max_index": max_index,
        "grvc_train_start": start,
        "grvc_train_count": train_count,
        "grvc_train_end": train_end,
        "grvc_val_start": val_start,
        "grvc_val_count": val_count,
        "grvc_val_end": review_end,
        "exit_start": start,
        "exit_end": review_end,
    }


def _resolve_review_categories(categories: Any) -> tuple[str, ...]:
    if categories is None:
        cats = list(DEFAULT_CATEGORIES)
    elif isinstance(categories, str):
        cats = [part.strip() for part in categories.split(",") if part.strip()]
    else:
        cats = [str(part).strip() for part in categories if str(part).strip()]
    if not cats:
        raise ValueError("review categories must be non-empty")
    unknown = [c for c in cats if c not in REVIEW_CATEGORIES]
    if unknown:
        raise ValueError(
            f"unknown review categories {unknown}; allowed: {list(REVIEW_CATEGORIES)}"
        )
    # Preserve order while deduplicating.
    seen: set[str] = set()
    out: list[str] = []
    for c in cats:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return tuple(out)


def _validate_fighting_spirit_overrides(
    *,
    loss_terminal_score_coef: float | None,
    value_v_min: float | None,
    critic_warmup_updates: int | None,
    score_ratio_tie_tau: float | None,
) -> dict[str, Any]:
    coef = float(
        STANDARD_DEFAULTS["loss_terminal_score_coef"]
        if loss_terminal_score_coef is None
        else loss_terminal_score_coef
    )
    if not math.isfinite(coef) or coef < 0.0 or coef >= 1.0:
        raise ValueError(
            "loss_terminal_score_coef must be finite with 0 <= coef < 1.0, "
            f"got {coef}"
        )
    vmin = (
        STANDARD_DEFAULTS["value_v_min"]
        if value_v_min is None
        else float(value_v_min)
    )
    if vmin is not None and (not math.isfinite(float(vmin)) or float(vmin) >= 1.0):
        raise ValueError(f"value_v_min must be finite and < 1.0, got {vmin}")
    warmup = int(
        STANDARD_DEFAULTS["critic_warmup_updates"]
        if critic_warmup_updates is None
        else critic_warmup_updates
    )
    if warmup < 0:
        raise ValueError(f"critic_warmup_updates must be >= 0, got {warmup}")
    tau = (
        STANDARD_DEFAULTS["score_ratio_tie_tau"]
        if score_ratio_tie_tau is None
        else float(score_ratio_tie_tau)
    )
    if tau is not None and (not math.isfinite(float(tau)) or float(tau) <= 0.0):
        raise ValueError(f"score_ratio_tie_tau must be finite and > 0, got {tau}")
    return {
        "loss_terminal_score_coef": coef,
        "value_v_min": None if vmin is None else float(vmin),
        "critic_warmup_updates": warmup,
        "score_ratio_tie_tau": None if tau is None else float(tau),
    }


def _train_override_flags(
    *,
    standard: dict[str, Any],
    fighting: dict[str, Any],
    pwin_tie_score_ratio: bool,
    amp_bf16: bool,
    max_index_s: str,
    exit_dataset_arg: str,
) -> list[str]:
    flags: list[str] = [
        "--policy-head-mode",
        str(standard["policy_head_mode"]),
        "--enable-subset-scorer",
        *_bool_flag("amp-bf16", bool(amp_bf16)),
        "--gae-lambda-combat",
        repr(float(standard["gae_lambda_combat"])),
        "--gae-lambda-macro",
        repr(float(standard["gae_lambda_macro"])),
        "--fdr-mix-ratio",
        repr(float(standard["fdr_mix_ratio"])),
        "--fdr-min-ante",
        str(int(standard["fdr_min_ante"])),
        "--fdr-max-ante",
        str(int(standard["fdr_max_ante"])),
        "--fdr-ring-cap",
        str(int(standard["fdr_ring_cap"])),
        "--fdr-max-replays",
        str(int(standard["fdr_max_replays"])),
        "--exit-dataset",
        exit_dataset_arg,
        "--exit-seed-max-index",
        max_index_s,
        "--loss-terminal-score-coef",
        repr(float(fighting["loss_terminal_score_coef"])),
        "--critic-warmup-updates",
        str(int(fighting["critic_warmup_updates"])),
        *_bool_flag("pwin-tie-score-ratio", bool(pwin_tie_score_ratio)),
    ]
    if fighting["value_v_min"] is not None:
        flags.extend(["--value-v-min", repr(float(fighting["value_v_min"]))])
    if fighting["score_ratio_tie_tau"] is not None:
        flags.extend(
            ["--score-ratio-tie-tau", repr(float(fighting["score_ratio_tie_tau"]))]
        )
    return flags


def _cmd_entry(cmd: list[str], *, label: str, expected_outputs: list[str]) -> dict[str, Any]:
    return {
        "label": label,
        "command": cmd,
        "command_line": shlex.join(cmd),
        "expected_outputs": expected_outputs,
    }


def build_pipeline_plan(
    *,
    checkpoint: str | Path | None = None,
    run_name: str = "v38c",
    preset: str = "v38c-auto",
    from_step: str = "grvc",
    gen_tag: str | None = None,
    deck: str | None = None,
    parent_ckpt: str | Path | None = None,
    seeds_start: int | None = None,
    num_seeds: int | None = None,
    exit_seed_max_index: int | None = None,
    prev_exit_dataset: str | Path | None = None,
    end_segment: int | None = None,
    loss_terminal_score_coef: float | None = None,
    value_v_min: float | None = None,
    critic_warmup_updates: int | None = None,
    score_ratio_tie_tau: float | None = None,
    balanced_extraction: bool | None = None,
    ante_stratified_noncombat: bool | None = None,
    noncombat_exploration_injection: bool | None = None,
    noncombat_candidates_m: int | None = None,
    max_inflections: int | None = None,
    categories: Any = None,
    pwin_tie_score_ratio: bool | None = None,
    cps_single_blind_aux: bool | None = None,
    audit_exit_dataset: bool | None = None,
    amp_bf16: bool | None = None,
    positive_mining: bool | None = None,
    reset_exit_schedule: bool | None = None,
    obs_version: str | None = None,
    allow_v9_to_v10_warmstart: bool | None = None,
    allow_v9_to_v11_warmstart: bool | None = None,
    allow_v10_to_v11_warmstart: bool | None = None,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    """Build the deterministic pipeline plan without touching disk.

    STANDARD_DEFAULTS is the single source of truth; each CLI/build argument is an
    optional override applied only when explicitly supplied (non-None / bool).
    """
    std = dict(STANDARD_DEFAULTS)
    preset_name = str(preset).strip().lower()
    if preset_name not in REVIEW_PRESETS:
        raise ValueError(
            f"unsupported preset {preset!r}; expected one of {list(REVIEW_PRESETS)}"
        )
    step = str(from_step).strip().lower()
    if step not in PIPELINE_STEPS:
        raise ValueError(
            f"unsupported from_step {from_step!r}; expected one of {list(PIPELINE_STEPS)}"
        )
    tag_source = gen_tag if gen_tag is not None else run_name
    rn = str(tag_source).strip()
    if (
        not rn
        or Path(rn).name != rn
        or rn in (".", "..")
        or "/" in rn
        or "\\" in rn
    ):
        raise ValueError(f"gen_tag/run_name must be a simple file-safe name, got {tag_source!r}")
    ckpt_source = parent_ckpt if parent_ckpt is not None else checkpoint
    if ckpt_source is None or not str(ckpt_source).strip():
        raise ValueError("parent_ckpt/checkpoint must be non-empty")
    checkpoint_s = str(ckpt_source)
    deck_s = str(deck if deck is not None else "b_red").strip()
    if not deck_s:
        raise ValueError("deck must be non-empty")
    device = _device_for_preset(preset_name, torch_module)
    if device not in ("mps", "cuda", "cpu"):
        raise ValueError(f"resolved unsupported device: {device!r}")
    try:
        resolved_obs_version = normalize_obs_version(
            DEFAULT_OBS_VERSION if obs_version is None else obs_version
        )
    except ValueError as exc:
        raise ValueError(f"unsupported obs_version: {obs_version!r}") from exc
    warm_v9_to_v10 = (
        bool(allow_v9_to_v10_warmstart)
        if allow_v9_to_v10_warmstart is not None
        else False
    )
    warm_v9_to_v11 = (
        bool(allow_v9_to_v11_warmstart)
        if allow_v9_to_v11_warmstart is not None
        else False
    )
    warm_v10_to_v11 = (
        bool(allow_v10_to_v11_warmstart)
        if allow_v10_to_v11_warmstart is not None
        else False
    )
    warm_flags = [
        *(["--allow-v9-to-v10-warmstart"] if warm_v9_to_v10 else []),
        *(["--allow-v9-to-v11-warmstart"] if warm_v9_to_v11 else []),
        *(["--allow-v10-to-v11-warmstart"] if warm_v10_to_v11 else []),
    ]

    v39c_preset = is_v39c_preset(preset_name)
    v39c_requested = bool(
        v39c_preset
        or rn.lower().startswith("v39c")
        or str(run_name).strip().lower().startswith("v39c")
    )
    default_seed_start = (
        V39C_SEED_START if v39c_preset else int(std["seeds_start"])
    )
    default_num_seeds = V39C_NUM_SEEDS if v39c_preset else int(std["num_seeds"])
    default_exit_seed_max = (
        V39C_EXIT_SEED_MAX_INDEX
        if v39c_preset
        else int(std["exit_seed_max_index"])
    )
    window = _resolve_seed_window(
        seeds_start=int(default_seed_start if seeds_start is None else seeds_start),
        num_seeds=int(default_num_seeds if num_seeds is None else num_seeds),
        exit_seed_max_index=int(
            default_exit_seed_max
            if exit_seed_max_index is None
            else exit_seed_max_index
        ),
    )
    if v39c_requested:
        validate_v39c_seed_window(
            window["seeds_start"],
            window["num_seeds"],
            window["exit_seed_max_index"],
        )
    max_index_s = str(window["exit_seed_max_index"])
    balanced = bool(
        std["balanced_extraction"] if balanced_extraction is None else balanced_extraction
    )
    ante_strat = bool(
        std["ante_stratified_noncombat"]
        if ante_stratified_noncombat is None
        else ante_stratified_noncombat
    )
    noncombat_inject = bool(
        std["noncombat_exploration_injection"]
        if noncombat_exploration_injection is None
        else noncombat_exploration_injection
    )
    noncombat_m = int(
        std["noncombat_candidates_m"]
        if noncombat_candidates_m is None
        else noncombat_candidates_m
    )
    if noncombat_m < 2:
        raise ValueError(f"noncombat_candidates_m must be >= 2, got {noncombat_m}")
    max_infl = int(
        std["max_inflections"] if max_inflections is None else max_inflections
    )
    if max_infl < 1:
        raise ValueError(f"max_inflections must be >= 1, got {max_infl}")
    categories_tuple = _resolve_review_categories(categories)
    categories_arg = ",".join(categories_tuple)
    pwin_tie = bool(
        std["pwin_tie_score_ratio"]
        if pwin_tie_score_ratio is None
        else pwin_tie_score_ratio
    )
    cps_aux = bool(
        std["cps_single_blind_aux"]
        if cps_single_blind_aux is None
        else cps_single_blind_aux
    )
    audit_enabled = bool(
        std["audit_exit_dataset"] if audit_exit_dataset is None else audit_exit_dataset
    )
    amp = bool(std["amp_bf16"] if amp_bf16 is None else amp_bf16)
    if positive_mining is None:
        positive_mining_enabled = (
            bool(V39C_POSITIVE_MINING)
            if v39c_requested
            else bool(std.get("positive_mining", False))
        )
    else:
        positive_mining_enabled = bool(positive_mining)
    if reset_exit_schedule is None:
        reset_exit_schedule_enabled = (
            bool(V39C_RESET_EXIT_SCHEDULE)
            if v39c_requested
            else bool(std.get("reset_exit_schedule", False))
        )
    else:
        reset_exit_schedule_enabled = bool(reset_exit_schedule)
    end_seg = None if end_segment is None else int(end_segment)
    if end_seg is not None and end_seg < 1:
        raise ValueError(f"end_segment must be >= 1, got {end_seg}")
    fighting = _validate_fighting_spirit_overrides(
        loss_terminal_score_coef=loss_terminal_score_coef,
        value_v_min=value_v_min,
        critic_warmup_updates=critic_warmup_updates,
        score_ratio_tie_tau=score_ratio_tie_tau,
    )
    prev_s = (
        str(prev_exit_dataset).strip()
        if prev_exit_dataset is not None and str(prev_exit_dataset).strip()
        else None
    )

    run_dir = Path("artifacts") / rn
    artifact_prefix = f"entity_token_{rn}"
    grvc_train_npz = run_dir / (
        f"grvc_train_{window['grvc_train_start']}_{window['grvc_train_end']}.npz"
    )
    grvc_val_npz = run_dir / (
        f"grvc_val_{window['grvc_val_start']}_{window['grvc_val_end']}.npz"
    )
    grvc_ckpt = run_dir / f"{rn}_grvc_calibrated.pt"
    grvc_report = run_dir / "grvc_report.json"
    exit_jsonl = run_dir / f"{rn}_exit_all_candidates.jsonl"
    exit_npz = run_dir / f"{rn}_exit_all_candidates.npz"
    review_report = run_dir / f"{rn}_review_report.json"
    exit_audit_report = run_dir / f"{rn}_exit_audit.json"
    exit_dataset_arg = f"{prev_s},{exit_jsonl}" if prev_s else str(exit_jsonl)
    if end_seg is None:
        final_ckpt = run_dir / f"{artifact_prefix}_final.pt"
        final_summary = run_dir / f"{artifact_prefix}_final.summary.json"
        final_steering = run_dir / f"{artifact_prefix}_final.steering.jsonl"
        converge_progress = None
        converge_report = None
    else:
        final_ckpt = run_dir / f"{artifact_prefix}_seg{end_seg}.pt"
        final_summary = run_dir / f"{artifact_prefix}_seg{end_seg}.summary.json"
        final_steering = run_dir / f"{artifact_prefix}_seg{end_seg}.steering.jsonl"
        converge_progress = run_dir / f"{rn}_converge_progress.json"
        converge_report = run_dir / f"{rn}_steering_report.txt"

    train_flags = _train_override_flags(
        standard=std,
        fighting=fighting,
        pwin_tie_score_ratio=pwin_tie,
        amp_bf16=amp,
        max_index_s=max_index_s,
        exit_dataset_arg=exit_dataset_arg,
    )
    direct_train_flags = list(train_flags)
    if reset_exit_schedule_enabled:
        direct_train_flags.append("--reset-exit-schedule")

    start_index = PIPELINE_STEPS.index(step)
    stages: list[dict[str, Any]] = []
    active_checkpoint = checkpoint_s if start_index <= 0 else str(grvc_ckpt)

    if start_index <= 0:
        grvc_commands = [
            _cmd_entry(
                _stage_cmd(
                    "scripts/calibrate_pwin_grvc.py",
                    "collect",
                    "--checkpoint",
                    checkpoint_s,
                    "--preset",
                    preset_name,
                    "--device",
                    device,
                    "--out",
                    str(grvc_train_npz),
                    "--seeds-start",
                    str(window["grvc_train_start"]),
                    "--num-seeds",
                    str(window["grvc_train_count"]),
                    "--exit-seed-max-index",
                    max_index_s,
                ),
                label="grvc_collect_train",
                expected_outputs=[str(grvc_train_npz)],
            ),
            _cmd_entry(
                _stage_cmd(
                    "scripts/calibrate_pwin_grvc.py",
                    "collect",
                    "--checkpoint",
                    checkpoint_s,
                    "--preset",
                    preset_name,
                    "--device",
                    device,
                    "--out",
                    str(grvc_val_npz),
                    "--seeds-start",
                    str(window["grvc_val_start"]),
                    "--num-seeds",
                    str(window["grvc_val_count"]),
                    "--exit-seed-max-index",
                    max_index_s,
                ),
                label="grvc_collect_val",
                expected_outputs=[str(grvc_val_npz)],
            ),
            _cmd_entry(
                _stage_cmd(
                    "scripts/calibrate_pwin_grvc.py",
                    "train",
                    "--checkpoint",
                    checkpoint_s,
                    "--preset",
                    preset_name,
                    "--device",
                    device,
                    "--train-data",
                    str(grvc_train_npz),
                    "--val-data",
                    str(grvc_val_npz),
                    "--out-checkpoint",
                    str(grvc_ckpt),
                    "--out-report",
                    str(grvc_report),
                    "--exit-seed-max-index",
                    max_index_s,
                ),
                label="grvc_train_head",
                expected_outputs=[str(grvc_ckpt), str(grvc_report)],
            ),
        ]
        stages.append(
            {
                "name": "grvc",
                "commands": grvc_commands,
                "expected_outputs": [
                    str(grvc_train_npz),
                    str(grvc_val_npz),
                    str(grvc_ckpt),
                    str(grvc_report),
                ],
                "gate": {
                    "report": str(grvc_report),
                    "val_ece_lt": GRVC_GATE_VAL_ECE_MAX,
                    "abs_train_val_ece_lte": GRVC_GATE_TRAIN_VAL_GAP_MAX,
                    "policy_logits_max_abs_diff": GRVC_GATE_POLICY_LOGIT_DIFF,
                },
            }
        )
        active_checkpoint = str(grvc_ckpt)

    if start_index <= 1:
        review_cmd = _stage_cmd(
            "scripts/review_lost_games.py",
            "--preset",
            preset_name,
            "--device",
            device,
            "--checkpoint",
            active_checkpoint,
            "--seeds-start",
            str(window["seeds_start"]),
            "--num-seeds",
            str(window["num_seeds"]),
            "--exit-seed-max-index",
            max_index_s,
            *_bool_flag("balanced-extraction", balanced),
            *_bool_flag("ante-stratified-noncombat", ante_strat),
            *_bool_flag("noncombat-exploration-injection", noncombat_inject),
            "--noncombat-candidates-m",
            str(noncombat_m),
            "--max-inflections",
            str(max_infl),
            "--categories",
            categories_arg,
            *_bool_flag("pwin-tie-score-ratio", pwin_tie),
            *_bool_flag("cps-single-blind-aux", cps_aux),
            *_bool_flag("positive-mining", positive_mining_enabled),
            "--out-dataset",
            str(exit_jsonl),
            "--out-report",
            str(review_report),
        )
        stages.append(
            {
                "name": "reanalyze",
                "commands": [
                    _cmd_entry(
                        review_cmd,
                        label="pool_reanalyze_review",
                        expected_outputs=[
                            str(exit_jsonl),
                            str(exit_npz),
                            str(review_report),
                        ],
                    )
                ],
                "expected_outputs": [
                    str(exit_jsonl),
                    str(exit_npz),
                    str(review_report),
                ],
            }
        )

    if audit_enabled:
        audit_cmd = _stage_cmd(
            "scripts/audit_exit_dataset.py",
            str(exit_npz),
            "--out",
            str(exit_audit_report),
            "--review-report",
            str(review_report),
            "--fail-on-warn",
            "--exit-seed-max-index",
            max_index_s,
        )
        stages.append(
            {
                "name": "audit_exit_dataset",
                "commands": [
                    _cmd_entry(
                        audit_cmd,
                        label="exit_dataset_health_gate",
                        expected_outputs=[str(exit_audit_report)],
                    )
                ],
                "expected_outputs": [str(exit_audit_report)],
                "gate": {
                    "report": str(exit_audit_report),
                    "must_pass": bool(std["audit_exit_dataset_must_pass"]),
                },
            }
        )

    if start_index <= 2:
        if end_seg is None:
            direct_train_flags = [
                *direct_train_flags,
                "--obs-version",
                resolved_obs_version,
                *(["--deck", deck_s] if deck is not None else []),
                *warm_flags,
            ]
            train_cmd = _stage_cmd(
                "scripts/train_token_ppo.py",
                "--stage",
                "ppo",
                "--preset",
                preset_name,
                "--device",
                device,
                "--checkpoint",
                active_checkpoint,
                "--out",
                str(final_ckpt),
                "--summary-out",
                str(final_summary),
                "--steering-log",
                str(final_steering),
                *direct_train_flags,
            )
            train_expected = [
                str(final_ckpt),
                str(final_summary),
                str(final_steering),
            ]
            train_label = "gise_train"
        else:
            extra = [f"--extra-train-flag={tok}" for tok in train_flags]
            converge_reset_flags = (
                ["--reset-exit-schedule-on-start"]
                if reset_exit_schedule_enabled
                else []
            )
            converge_warm_flags = list(warm_flags)
            train_cmd = _stage_cmd(
                "scripts/run_v32a_converge.py",
                "--start-segment",
                "1",
                "--end-segment",
                str(end_seg),
                "--start-checkpoint",
                active_checkpoint,
                "--artifact-prefix",
                artifact_prefix,
                "--segments-dir",
                str(run_dir),
                "--progress-out",
                str(converge_progress),
                "--steering-report-out",
                str(converge_report),
                "--preset",
                preset_name,
                "--obs-version",
                resolved_obs_version,
                "--deck",
                deck_s,
                "--seed-prefix",
                f"TOKEN_TRAIN_{rn.upper().replace('-', '_')}_",
                "--device",
                device,
                *converge_reset_flags,
                *converge_warm_flags,
                *extra,
            )
            train_expected = [
                str(final_ckpt),
                str(final_summary),
                str(final_steering),
                str(converge_progress),
                str(converge_report),
            ]
            train_label = "v32a_segment_train"
        stages.append(
            {
                "name": "train",
                "commands": [
                    _cmd_entry(
                        train_cmd,
                        label=train_label,
                        expected_outputs=train_expected,
                    )
                ],
                "expected_outputs": train_expected,
            }
        )

    paths = {
        "run_dir": str(run_dir),
        "grvc_train_npz": str(grvc_train_npz),
        "grvc_val_npz": str(grvc_val_npz),
        "grvc_checkpoint": str(grvc_ckpt),
        "grvc_report": str(grvc_report),
        "exit_dataset_jsonl": str(exit_jsonl),
        "exit_dataset_npz": str(exit_npz),
        "review_report": str(review_report),
        "final_checkpoint": str(final_ckpt),
        "final_summary": str(final_summary),
        "final_steering_log": str(final_steering),
    }
    if prev_s:
        paths["prev_exit_dataset"] = prev_s
    if audit_enabled:
        paths["exit_audit_report"] = str(exit_audit_report)
    if converge_progress is not None:
        paths["converge_progress"] = str(converge_progress)
        paths["converge_steering_report"] = str(converge_report)

    resolved = {
        **std,
        "architecture": {
            "num_layers": int(std["num_layers"]),
            "d_model": int(std["d_model"]),
            "nhead": int(std["nhead"]),
        },
        "gen_tag": rn,
        "parent_ckpt": checkpoint_s,
        "preset": preset_name,
        "resolved_device": device,
        "from_step": step,
        "seeds_start": window["seeds_start"],
        "num_seeds": window["num_seeds"],
        "exit_seed_max_index": window["exit_seed_max_index"],
        "prev_exit_dataset": prev_s,
        "end_segment": end_seg,
        "balanced_extraction": balanced,
        "ante_stratified_noncombat": ante_strat,
        "noncombat_exploration_injection": noncombat_inject,
        "noncombat_candidates_m": noncombat_m,
        "max_inflections": max_infl,
        "categories": list(categories_tuple),
        "pwin_tie_score_ratio": pwin_tie,
        "cps_single_blind_aux": cps_aux,
        "audit_exit_dataset": audit_enabled,
        "audit_exit_dataset_must_pass": bool(std["audit_exit_dataset_must_pass"]),
        "amp_bf16": amp,
        "positive_mining": positive_mining_enabled,
        "reset_exit_schedule": reset_exit_schedule_enabled,
        "obs_version": resolved_obs_version,
        "allow_v9_to_v10_warmstart": warm_v9_to_v10,
        "allow_v9_to_v11_warmstart": warm_v9_to_v11,
        "allow_v10_to_v11_warmstart": warm_v10_to_v11,
        **fighting,
        "exit_dataset_train_arg": exit_dataset_arg,
        "train_override_flags": list(direct_train_flags),
    }
    return {
        "schema": "v38c_pipeline_plan_v1",
        "checkpoint": checkpoint_s,
        "parent_ckpt": checkpoint_s,
        "gen_tag": rn,
        "run_name": rn,
        "preset": preset_name,
        "resolved_device": device,
        "from_step": step,
        "seeds_start": window["seeds_start"],
        "num_seeds": window["num_seeds"],
        "exit_seed_max_index": window["exit_seed_max_index"],
        "prev_exit_dataset": prev_s,
        "end_segment": end_seg,
        "loss_terminal_score_coef": fighting["loss_terminal_score_coef"],
        "value_v_min": fighting["value_v_min"],
        "critic_warmup_updates": fighting["critic_warmup_updates"],
        "score_ratio_tie_tau": fighting["score_ratio_tie_tau"],
        "balanced_extraction": balanced,
        "ante_stratified_noncombat": ante_strat,
        "noncombat_exploration_injection": noncombat_inject,
        "noncombat_candidates_m": noncombat_m,
        "max_inflections": max_infl,
        "categories": list(categories_tuple),
        "pwin_tie_score_ratio": pwin_tie,
        "cps_single_blind_aux": cps_aux,
        "audit_exit_dataset": audit_enabled,
        "positive_mining": positive_mining_enabled,
        "reset_exit_schedule": reset_exit_schedule_enabled,
        "obs_version": resolved_obs_version,
        "allow_v9_to_v10_warmstart": warm_v9_to_v10,
        "allow_v9_to_v11_warmstart": warm_v9_to_v11,
        "allow_v10_to_v11_warmstart": warm_v10_to_v11,
        "defaults": dict(STANDARD_DEFAULTS),
        "resolved": resolved,
        "resolved_config": resolved,
        "run_dir": str(run_dir),
        "paths": paths,
        "stages": stages,
        "expected_outputs": [p for stage in stages for p in stage["expected_outputs"]],
    }

def _finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def check_grvc_gate(
    report_path: str | Path | dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    """Check GRVC pass gate from its JSON report."""
    details: dict[str, Any] = {
        "report": str(report_path) if not isinstance(report_path, dict) else "<dict>",
        "val_ece": None,
        "train_ece": None,
        "abs_train_val_gap": None,
        "policy_logits_max_abs_diff": None,
        "reasons": [],
    }
    if isinstance(report_path, dict):
        report: Any = report_path
    else:
        path = Path(report_path)
        if not path.exists():
            details["reasons"] = ["missing_grvc_report"]
            return False, details
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            details["reasons"] = [f"invalid_grvc_report:{type(exc).__name__}"]
            return False, details
    if not isinstance(report, dict):
        details["reasons"] = ["invalid_grvc_report:not_object"]
        return False, details
    val_block = report.get("val")
    after = val_block.get("after") if isinstance(val_block, dict) else None
    val_ece = _finite_float(after.get("valECE") if isinstance(after, dict) else None)
    if val_ece is None:
        for key in ("val_ece", "valECE"):
            val_ece = _finite_float(report.get(key))
            if val_ece is not None:
                break
    if val_ece is None and isinstance(val_block, dict):
        for key in ("valECE", "ece"):
            val_ece = _finite_float(val_block.get(key))
            if val_ece is not None:
                break
    train_block = report.get("train")
    train_ece = None
    for key in ("train_ece", "trainECE"):
        train_ece = _finite_float(report.get(key))
        if train_ece is not None:
            break
    if train_ece is None and isinstance(train_block, dict):
        train_after = train_block.get("after")
        if isinstance(train_after, dict):
            train_ece = _finite_float(train_after.get("valECE"))
        if train_ece is None:
            for key in ("trainECE", "valECE", "ece"):
                train_ece = _finite_float(train_block.get(key))
                if train_ece is not None:
                    break
    raw_diff = report.get("policy_logits_max_abs_diff")
    if raw_diff is None:
        policy_block = report.get("policy_logits")
        if isinstance(policy_block, dict):
            raw_diff = policy_block.get("max_abs_diff")
    diff = _finite_float(raw_diff)
    details["val_ece"] = val_ece
    details["train_ece"] = train_ece
    details["policy_logits_max_abs_diff"] = diff
    reasons: list[str] = []
    if val_ece is None or train_ece is None or diff is None:
        reasons.append("missing_or_nonfinite_gate_metrics")
    else:
        gap = abs(float(train_ece) - float(val_ece))
        details["abs_train_val_gap"] = gap
        if not (val_ece < GRVC_GATE_VAL_ECE_MAX):
            reasons.append(f"val_ece_not_below_{GRVC_GATE_VAL_ECE_MAX}")
        if not (gap <= GRVC_GATE_TRAIN_VAL_GAP_MAX):
            reasons.append(f"train_val_gap_above_{GRVC_GATE_TRAIN_VAL_GAP_MAX}")
        if diff != GRVC_GATE_POLICY_LOGIT_DIFF:
            reasons.append("policy_logits_changed")
    details["reasons"] = reasons
    return (len(reasons) == 0), details


def _print_gate_failure(details: dict[str, Any]) -> None:
    print(
        "[pipeline] GRVC gate FAILED: "
        + json.dumps(details, sort_keys=True, ensure_ascii=False),
        file=sys.stderr,
    )


def _command_for_entry(entry: dict[str, Any]) -> list[str]:
    """Return the resolved command, keeping TORCH_PY/sys.executable consistent."""
    cmd = [str(part) for part in entry["command"]]
    if cmd and cmd[0] == "python":
        cmd[0] = _resolve_python_executable()
    return cmd


def check_must_pass_gate(stage: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Enforce a stage gate declared with ``must_pass: True`` from its JSON report."""
    gate = stage.get("gate")
    if not isinstance(gate, dict) or not bool(gate.get("must_pass")):
        return True, {}
    details: dict[str, Any] = {
        "stage": str(stage.get("name", "")),
        "report": str(gate.get("report") or ""),
        "status": None,
        "reasons": [],
    }
    raw_report = gate.get("report")
    if not raw_report:
        details["reasons"] = ["missing_gate_report_path"]
        return False, details
    path = Path(str(raw_report))
    if not path.exists():
        details["reasons"] = ["missing_gate_report"]
        return False, details
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        details["reasons"] = [f"invalid_gate_report:{type(exc).__name__}"]
        return False, details
    if not isinstance(report, dict):
        details["reasons"] = ["invalid_gate_report:not_object"]
        return False, details
    status = report.get("status")
    details["status"] = status
    reasons: list[str] = []
    if status != "PASS":
        reasons.append(f"gate_status_not_PASS:{status}")
    details["reasons"] = reasons
    return (len(reasons) == 0), details


def execute_pipeline(plan: dict[str, Any]) -> int:
    """Execute a built plan; enforce GRVC and must-pass stage gates deterministically."""
    report_path = plan["paths"]["grvc_report"]
    if plan["from_step"] != "grvc":
        ok, details = check_grvc_gate(report_path)
        if not ok:
            _print_gate_failure(details)
            return 1
    for stage in plan["stages"]:
        name = stage["name"]
        if name == "grvc":
            for entry in stage["commands"]:
                cmd = _command_for_entry(entry)
                rc = subprocess.run(cmd, check=False).returncode
                if rc != 0:
                    print(
                        f"[pipeline] stage {name} command {entry['label']} failed rc={rc}",
                        file=sys.stderr,
                    )
                    return int(rc)
            ok, details = check_grvc_gate(report_path)
            if not ok:
                _print_gate_failure(details)
                return 1
            print(
                "[pipeline] GRVC gate PASS: "
                + json.dumps(
                    {
                        "val_ece": details["val_ece"],
                        "train_ece": details["train_ece"],
                        "abs_train_val_gap": details["abs_train_val_gap"],
                        "policy_logits_max_abs_diff": details[
                            "policy_logits_max_abs_diff"
                        ],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            continue
        for entry in stage["commands"]:
            cmd = _command_for_entry(entry)
            rc = subprocess.run(cmd, check=False).returncode
            if rc != 0:
                print(
                    f"[pipeline] stage {name} command {entry['label']} failed rc={rc}",
                    file=sys.stderr,
                )
                return int(rc)
        gate_ok, gate_details = check_must_pass_gate(stage)
        if not gate_ok:
            print(
                "[pipeline] stage gate FAILED: "
                + json.dumps(gate_details, sort_keys=True, ensure_ascii=False),
                file=sys.stderr,
            )
            return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-command v38c pipeline: GRVC -> Pool Reanalyze -> GISE/segment training"
    )
    parser.add_argument("--checkpoint", default=None, help="Parent checkpoint (alias for --parent-ckpt).")
    parser.add_argument("--parent-ckpt", default=None, help="Parent checkpoint path.")
    parser.add_argument("--run-name", default=None, help="Generation run name (alias for --gen-tag).")
    parser.add_argument("--gen-tag", default=None, help="Generation tag (artifact run directory name).")
    parser.add_argument(
        "--preset",
        choices=REVIEW_PRESETS,
        default="v38c-auto",
    )
    parser.add_argument(
        "--from-step",
        choices=PIPELINE_STEPS,
        default="grvc",
    )
    parser.add_argument(
        "--obs-version",
        choices=OBS_VERSION_CHOICES,
        default=DEFAULT_OBS_VERSION,
        help="Entity-token observation layout propagated to training/converge stages.",
    )
    parser.add_argument(
        "--deck",
        default="b_red",
        help="Deck/back key propagated to converge/training stages (default b_red).",
    )
    parser.add_argument(
        "--allow-v9-to-v10-warmstart",
        action="store_true",
        help=(
            "Allow v9_all_deck checkpoint warm-start into v10_zero_drop training "
            "(zero-pads appended group projection columns)."
        ),
    )
    parser.add_argument(
        "--allow-v9-to-v11-warmstart",
        action="store_true",
        help=(
            "Allow v9_all_deck checkpoint warm-start into v11_zero_drop_p2 training "
            "(zero-pads appended group and global projection columns)."
        ),
    )
    parser.add_argument(
        "--allow-v10-to-v11-warmstart",
        action="store_true",
        help=(
            "Allow v10_zero_drop checkpoint warm-start into v11_zero_drop_p2 training "
            "(zero-pads only global_proj.0.weight columns 211..252)."
        ),
    )
    parser.add_argument(
        "--seeds-start",
        type=int,
        default=DEFAULT_SEEDS_START,
        help="First EXIT_TRAIN seed index (standard default 0).",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=DEFAULT_NUM_SEEDS,
        help="Total EXIT_TRAIN review seeds; GRVC uses 10%% (capped 200) as validation.",
    )
    parser.add_argument(
        "--exit-seed-max-index",
        type=int,
        default=DEFAULT_EXIT_SEED_MAX_INDEX,
        help="Maximum allowed EXIT_TRAIN seed index (standard default 1999).",
    )
    parser.add_argument(
        "--prev-exit-dataset",
        default=None,
        help="Previous-generation ExIt dataset path (prepended to the new dataset for training).",
    )
    parser.add_argument(
        "--end-segment",
        type=int,
        default=None,
        help="Optional final segment; when set, train stage runs run_v32a_converge.py segments 1..N.",
    )
    parser.add_argument(
        "--balanced-extraction",
        action=argparse.BooleanOptionalAction,
        default=bool(STANDARD_DEFAULTS["balanced_extraction"]),
        help="Review balanced extraction (standard default ON; opt-out with --no-balanced-extraction).",
    )
    parser.add_argument(
        "--ante-stratified-noncombat",
        action=argparse.BooleanOptionalAction,
        default=bool(STANDARD_DEFAULTS["ante_stratified_noncombat"]),
        help=(
            "Review non-combat Ante-bucket stratified extraction "
            "(standard default ON; opt-out with --no-ante-stratified-noncombat)."
        ),
    )
    parser.add_argument(
        "--noncombat-exploration-injection",
        action=argparse.BooleanOptionalAction,
        default=bool(STANDARD_DEFAULTS["noncombat_exploration_injection"]),
        help=(
            "Review non-combat legal-action exploration injection "
            "(standard default ON; opt-out with --no-noncombat-exploration-injection)."
        ),
    )
    parser.add_argument(
        "--noncombat-candidates-m",
        type=int,
        default=int(STANDARD_DEFAULTS["noncombat_candidates_m"]),
        help=(
            "Non-combat candidate budget under exploration injection "
            f"(standard default {STANDARD_DEFAULTS['noncombat_candidates_m']})."
        ),
    )
    parser.add_argument(
        "--max-inflections",
        type=int,
        default=DEFAULT_MAX_INFLECTIONS,
        help=(
            "Review inflection budget propagated to review_lost_games.py "
            f"(standard default {DEFAULT_MAX_INFLECTIONS})."
        ),
    )
    parser.add_argument(
        "--categories",
        type=str,
        default=DEFAULT_CATEGORIES_STR,
        help=(
            "Comma-separated review category filter propagated to "
            f"review_lost_games.py (default: {DEFAULT_CATEGORIES_STR})."
        ),
    )
    parser.add_argument(
        "--pwin-tie-score-ratio",
        action=argparse.BooleanOptionalAction,
        default=bool(STANDARD_DEFAULTS["pwin_tie_score_ratio"]),
        help="GISE/review p_win tie score-ratio (standard default ON; opt-out with --no-pwin-tie-score-ratio).",
    )
    parser.add_argument(
        "--cps-single-blind-aux",
        action=argparse.BooleanOptionalAction,
        default=bool(STANDARD_DEFAULTS["cps_single_blind_aux"]),
        help="Review cSell single-blind aux (standard default ON; opt-out with --no-cps-single-blind-aux).",
    )
    parser.add_argument(
        "--positive-mining",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Review winning-run positive mining (v39c preset defaults ON; "
            "legacy presets default OFF)."
        ),
    )
    parser.add_argument(
        "--reset-exit-schedule",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Reset ExIt schedule at training start (v39c preset defaults ON; "
            "propagated as --reset-exit-schedule for direct train and "
            "--reset-exit-schedule-on-start for segment converge)."
        ),
    )
    parser.add_argument(
        "--audit-exit-dataset",
        action=argparse.BooleanOptionalAction,
        default=bool(STANDARD_DEFAULTS["audit_exit_dataset"]),
        help=(
            "Standard PASS gate on scripts/audit_exit_dataset.py (--fail-on-warn + "
            "must_pass status PASS); opt-out with --no-audit-exit-dataset."
        ),
    )
    parser.add_argument(
        "--amp-bf16",
        action=argparse.BooleanOptionalAction,
        default=bool(STANDARD_DEFAULTS["amp_bf16"]),
        help="Standard AMP bf16 flag for training (default ON; --no-amp-bf16 to disable).",
    )
    parser.add_argument(
        "--loss-terminal-score-coef",
        type=float,
        default=float(FIGHTING_SPIRIT_DEFAULTS["loss_terminal_score_coef"]),
        help="Fighting-Spirit terminal-loss penalty (default from FIGHTING_SPIRIT_DEFAULTS).",
    )
    parser.add_argument(
        "--value-v-min",
        type=float,
        default=FIGHTING_SPIRIT_DEFAULTS["value_v_min"],
        help="Fighting-Spirit HL-Gauss v_min override (default from FIGHTING_SPIRIT_DEFAULTS).",
    )
    parser.add_argument(
        "--critic-warmup-updates",
        type=int,
        default=int(FIGHTING_SPIRIT_DEFAULTS["critic_warmup_updates"]),
        help="Fighting-Spirit critic warmup updates (default from FIGHTING_SPIRIT_DEFAULTS).",
    )
    parser.add_argument(
        "--score-ratio-tie-tau",
        type=float,
        default=FIGHTING_SPIRIT_DEFAULTS["score_ratio_tie_tau"],
        help="Fighting-Spirit score-ratio tie temperature (default from FIGHTING_SPIRIT_DEFAULTS).",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    explicit = cli_presets.explicit_dest_set(parser, raw_argv)
    checkpoint = args.parent_ckpt if args.parent_ckpt is not None else args.checkpoint
    if checkpoint is None or not str(checkpoint).strip():
        print(
            "[pipeline] rejected: --parent-ckpt or --checkpoint is required",
            file=sys.stderr,
        )
        return 2
    try:
        plan = build_pipeline_plan(
            checkpoint=checkpoint,
            parent_ckpt=args.parent_ckpt,
            run_name=args.run_name or "v38c",
            gen_tag=args.gen_tag,
            deck=(args.deck if "deck" in explicit else None),
            preset=args.preset,
            from_step=args.from_step,
            seeds_start=(
                args.seeds_start if "seeds_start" in explicit else None
            ),
            num_seeds=(args.num_seeds if "num_seeds" in explicit else None),
            exit_seed_max_index=(
                args.exit_seed_max_index
                if "exit_seed_max_index" in explicit
                else None
            ),
            prev_exit_dataset=args.prev_exit_dataset,
            end_segment=args.end_segment,
            balanced_extraction=bool(args.balanced_extraction),
            ante_stratified_noncombat=bool(args.ante_stratified_noncombat),
            noncombat_exploration_injection=bool(
                args.noncombat_exploration_injection
            ),
            noncombat_candidates_m=int(args.noncombat_candidates_m),
            max_inflections=int(args.max_inflections),
            categories=args.categories,
            pwin_tie_score_ratio=bool(args.pwin_tie_score_ratio),
            cps_single_blind_aux=bool(args.cps_single_blind_aux),
            audit_exit_dataset=bool(args.audit_exit_dataset),
            amp_bf16=bool(args.amp_bf16),
            positive_mining=args.positive_mining,
            reset_exit_schedule=args.reset_exit_schedule,
            obs_version=args.obs_version,
            allow_v9_to_v10_warmstart=bool(args.allow_v9_to_v10_warmstart),
            allow_v9_to_v11_warmstart=bool(
                getattr(args, "allow_v9_to_v11_warmstart", False)
            ),
            allow_v10_to_v11_warmstart=bool(
                getattr(args, "allow_v10_to_v11_warmstart", False)
            ),
            loss_terminal_score_coef=args.loss_terminal_score_coef,
            value_v_min=args.value_v_min,
            critic_warmup_updates=args.critic_warmup_updates,
            score_ratio_tie_tau=args.score_ratio_tie_tau,
        )
    except ValueError as exc:
        print(f"[pipeline] rejected: {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        payload = dict(plan)
        payload["dry_run"] = True
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    return execute_pipeline(plan)


if __name__ == "__main__":
    raise SystemExit(main())
