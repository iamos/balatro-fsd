#!/usr/bin/env python3
"""V41 staged training & pre-registered evaluation entrypoint.

Modes:
  - ``dry-run``     : validate base checkpoint SHA-256, print resolved commands
                      for pilot/main/eval-unseen and pre-registered criteria JSON.
  - ``pilot``       : 2-segment warmup via ``scripts/run_v32a_converge.py`` with
                      ``--neural-gate-mode warn`` and short KL anchor decay
                      ``0.02 -> 0.0`` completing cleanly within 200 cycles
                      (``kl_kickstart_steps = 180 * 32768 = 5,898,240`` env steps).
                      Writes ``pilot_summary.json`` and ``pilot_report.md`` with
                      all 11 required metrics.
  - ``main``        : resumes from pilot checkpoint (or ``--base-checkpoint``) with
                      ``--neural-gate-mode block``, ``--kl-beta0 0.0``,
                      ``--kl-kickstart-steps 0``, and VSR-ExIt disabled
                      (``--exit-coef 0.0 --exit-coef-final 0.0``).
  - ``eval-unseen`` : evaluates ``UNSEEN_V41_21500..22999`` (Stage 1: 500,
                      Stage 2: 1000) via ``scripts/eval_token_transformer.py`` and
                      emits a pre-registered ``PROMOTE`` / ``HOLD`` verdict.

Strict contracts:
  - Zero-Heuristic Pure-RL: never injects action-name bias filters.
  - Zero personal absolute paths: repo-relative paths + ``$TORCH_PY``.
  - Sealed holdouts (``GOLD_HOLDOUT*``, ``SEALED_HOLDOUT*``) and V40's
    ``UNSEEN_20000..21499`` are rejected as the V41 primary gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from balatro_fsd.training.obs_versions import OBS_VERSION_V11  # noqa: E402

V40_CANDIDATE_PATH = "artifacts/v40_true_win/phase3_vsr_exit/V40_CANDIDATE.pt"
V40_CANDIDATE_SHA256 = (
    "34e7a07a7a6457a8a4f149552f039557aef701d39f5303ce710d251c863bd699"
)

UNSEEN_V41_STAGE1: tuple[str, int, int] = ("UNSEEN_V41_", 21500, 500)
UNSEEN_V41_STAGE2: tuple[str, int, int] = ("UNSEEN_V41_", 22000, 1000)
V40_UNSEEN_REF: tuple[str, int, int] = ("UNSEEN_", 20000, 1500)

DEFAULT_OUT_DIR = "artifacts/v41_run"
DEFAULT_PRESET = "v39c-mps"
DEFAULT_DECK = "b_red"
DEFAULT_STAKE = 8
DEFAULT_SEED_PREFIX = "TOKEN_TRAIN_V41_"
DEFAULT_OBS_VERSION = OBS_VERSION_V11
DEFAULT_PHYSICS_SUMMARY_VERSION = 2
DEFAULT_V41_CLS_READOUT_INIT_STD = 0.0
DEFAULT_V41_NEW_FEATURE_INIT_STD = 0.01
DEFAULT_V41_ADAPTER_LR_MULT = 5.0

DEFAULT_ROLLOUT_STEPS = 32768
DEFAULT_PILOT_SEGMENTS = 2
DEFAULT_MAIN_SEGMENTS = 10
DEFAULT_CYCLES_PER_SEGMENT = 100
DEFAULT_PILOT_KL_BETA0 = 0.02
# ppo_trainer.py increments kl_kickstart_steps_done by buffer.size (~rollout_steps=32768)
# per cycle. 180 cycles * 32768 = 5,898,240 steps <= 200 cycles * 32768 = 6,553,600,
# so kl_beta decays cleanly from 0.02 -> 0.0 before the end of seg2.
DEFAULT_PILOT_KL_KICKSTART_CYCLES = 180
DEFAULT_PILOT_KL_KICKSTART_STEPS = (
    DEFAULT_PILOT_KL_KICKSTART_CYCLES * DEFAULT_ROLLOUT_STEPS
)

DEFAULT_FDR_MIN_ANTE = 1
DEFAULT_FDR_MAX_ANTE = 5
DEFAULT_FDR_MIX_RATIO = 0.25
DEFAULT_FDR_RING_CAP = 512
DEFAULT_FDR_MAX_REPLAYS = 4

DEFAULT_BASE_LR = 1.5e-6
DEFAULT_TARGET_KL = 0.02
DEFAULT_CLIP_RANGE = 0.15
DEFAULT_PWIN_PENDING_PER_ENV = 512

PILOT_11_METRIC_KEYS: tuple[str, ...] = (
    "final_cls_e90",
    "cls_to_pool_ratio",
    "active_blocks",
    "h3_masked_decision_tv",
    "missed_oneshot_total",
    "hl1_fatal",
    "discard_share",
    "d1_3_death_pct",
    "mean_ante",
    "val_ece_pwin_g",
    "gold_bench_500_win_pct",
)

PROMOTION_CRITERIA: dict[str, Any] = {
    "primary_seed_window": {
        "prefix": "UNSEEN_V41_",
        "start": 21500,
        "end_inclusive": 22999,
        "stage1": {"prefix": UNSEEN_V41_STAGE1[0], "start": UNSEEN_V41_STAGE1[1], "games": UNSEEN_V41_STAGE1[2]},
        "stage2": {"prefix": UNSEEN_V41_STAGE2[0], "start": UNSEEN_V41_STAGE2[1], "games": UNSEEN_V41_STAGE2[2]},
        "total_games": UNSEEN_V41_STAGE1[2] + UNSEEN_V41_STAGE2[2],
    },
    "reference_only_window": {
        "prefix": V40_UNSEEN_REF[0],
        "start": V40_UNSEEN_REF[1],
        "end_inclusive": V40_UNSEEN_REF[1] + V40_UNSEEN_REF[2] - 1,
        "total_games": V40_UNSEEN_REF[2],
    },
    "v39d_mcnemar_p_max": 0.01,
    "v39d_win_rate_pct_ref": 6.40,
    "v40_win_rate_pct_min_exclusive": 25.87,
    "mean_ante_min": 5.755,
    "d1_3_death_pct_max": 24.0,
    "val_ece_pwin_g_max_exclusive": 0.05,
    "neural_utilization_gate_required": "pass",
    "safety_max_nan": 0,
    "safety_max_inf": 0,
    "safety_max_refused_actions": 0,
    "safety_max_softlocks": 0,
    "require_sla_pass": True,
}

_FORBIDDEN_SEED_PREFIXES: tuple[str, ...] = (
    "GOLD_HOLDOUT",
    "SEALED_HOLDOUT",
)


def resolve_python() -> str:
    """Resolve Python interpreter via ``TORCH_PY`` env var or ``sys.executable``."""
    return os.environ.get("TORCH_PY") or sys.executable


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _rel_or_str(path: Path | str) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(p)


def verify_file_sha256(path: Path | str, expected_sha256: str) -> str:
    """Compute SHA-256 of ``path`` and fail closed on missing file or mismatch."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"checkpoint file not found: {target}")
    expected = str(expected_sha256).strip().lower()
    digest = hashlib.sha256()
    with target.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    actual = digest.hexdigest().lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {target}: expected {expected}, got {actual}"
        )
    return actual


def validate_seed_window(
    prefix: str,
    seed_start: int,
    num_games: int,
    *,
    allow_v40_reference: bool = False,
) -> None:
    """Validate seed window hygiene for V41 primary evaluation.

    Rejects sealed holdouts (``GOLD_HOLDOUT*``, ``SEALED_HOLDOUT*``) and, unless
    explicitly requested as reference-only, rejects any overlap with V40's
    ``UNSEEN_20000..21499`` window.
    """
    norm_prefix = str(prefix).strip()
    upper_prefix = norm_prefix.upper()
    if not norm_prefix:
        raise ValueError("seed prefix must be non-empty")
    if num_games <= 0:
        raise ValueError(f"num_games must be > 0, got {num_games}")
    if seed_start < 0:
        raise ValueError(f"seed_start must be >= 0, got {seed_start}")
    for forbidden in _FORBIDDEN_SEED_PREFIXES:
        if upper_prefix.startswith(forbidden):
            raise ValueError(
                f"seed prefix {norm_prefix!r} is a sealed holdout and forbidden"
            )
    if not allow_v40_reference and upper_prefix == V40_UNSEEN_REF[0].upper():
        ref_start = V40_UNSEEN_REF[1]
        ref_end = ref_start + V40_UNSEEN_REF[2] - 1
        end = seed_start + num_games - 1
        if not (end < ref_start or seed_start > ref_end):
            raise ValueError(
                f"seed window {norm_prefix}{seed_start}..{end} overlaps V40 "
                f"reference-only window {V40_UNSEEN_REF[0]}{ref_start}..{ref_end}"
            )


def _common_v41_converge_flags(
    *,
    base_checkpoint: str,
    artifact_prefix: str,
    segments_dir: str,
    progress_out: str,
    steering_report_out: str,
    start_segment: int,
    end_segment: int,
    cycles_per_segment: int,
    neural_gate_mode: str,
    kl_beta0: float,
    kl_kickstart_steps: int,
    base_lr: float = DEFAULT_BASE_LR,
    target_kl: float = DEFAULT_TARGET_KL,
    preset: str = DEFAULT_PRESET,
    deck: str = DEFAULT_DECK,
    seed_prefix: str = DEFAULT_SEED_PREFIX,
    weight_decay: float | None = None,
) -> list[str]:
    """Assemble ``scripts/run_v32a_converge.py`` flags verified against its parser."""
    if weight_decay is not None:
        if isinstance(weight_decay, bool):
            raise ValueError(
                f"--weight-decay must be finite and >= 0, got {weight_decay!r}"
            )
        wd = float(weight_decay)
        if not math.isfinite(wd) or wd < 0.0:
            raise ValueError(
                f"--weight-decay must be finite and >= 0, got {weight_decay!r}"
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
        "--allow-physics-summary-v1-to-v2-warmstart",
        "--v41-adapter-lr-mult",
        repr(float(DEFAULT_V41_ADAPTER_LR_MULT)),
        "--exit-coef",
        "0.0",
        "--exit-coef-final",
        "0.0",
    ]
    cmd = [
        "scripts/run_v32a_converge.py",
        "--start-segment",
        str(int(start_segment)),
        "--end-segment",
        str(int(end_segment)),
        "--start-checkpoint",
        str(base_checkpoint),
        "--artifact-prefix",
        str(artifact_prefix),
        "--segments-dir",
        str(segments_dir),
        "--progress-out",
        str(progress_out),
        "--steering-report-out",
        str(steering_report_out),
        "--obs-version",
        DEFAULT_OBS_VERSION,
        "--physics-summary-version",
        str(DEFAULT_PHYSICS_SUMMARY_VERSION),
        "--use-v41-cls-readout",
        "--v41-cls-readout-init-std",
        repr(float(DEFAULT_V41_CLS_READOUT_INIT_STD)),
        "--use-v41-new-feature-adapter",
        "--v41-new-feature-init-std",
        repr(float(DEFAULT_V41_NEW_FEATURE_INIT_STD)),
        "--deck",
        str(deck),
        "--preset",
        str(preset),
        "--seed-prefix",
        str(seed_prefix),
        "--base-lr",
        repr(float(base_lr)),
        *(
            ["--weight-decay", repr(float(weight_decay))]
            if weight_decay is not None
            else []
        ),
        "--lr-min-frac",
        "1.0",
        "--target-kl",
        repr(float(target_kl)),
        "--cycles-per-segment",
        str(int(cycles_per_segment)),
        "--warmup-segments",
        str(int(DEFAULT_PILOT_SEGMENTS)),
        "--white-guard-pct",
        "20",
        "--dignity-guard-mode",
        "warn",
        "--neural-gate-mode",
        str(neural_gate_mode),
        "--kl-beta0",
        repr(float(kl_beta0)),
        "--kl-kickstart-steps",
        str(int(kl_kickstart_steps)),
        *(
            ["--kl-anchor-checkpoint", str(base_checkpoint)]
            if float(kl_beta0) > 0.0
            else []
        ),
        "--async-prefetch-mode",
        "lag1",
        "--public-baseline-source",
        "collector",
        "--no-start-checkpoint-use-ema",
    ]
    cmd.extend(f"--extra-train-flag={tok}" for tok in extra_train_tokens)
    return cmd


def compute_pilot_kl_kickstart_steps(
    *,
    max_segments: int = DEFAULT_PILOT_SEGMENTS,
    cycles_per_segment: int = DEFAULT_CYCLES_PER_SEGMENT,
    rollout_steps: int = DEFAULT_ROLLOUT_STEPS,
) -> int:
    """Return env-step budget so KL decays to exact 0.0 before end of pilot."""
    total_cycles = max(1, int(max_segments) * int(cycles_per_segment))
    # Decay over 90% of pilot cycles so beta == 0.0 strictly before seg2 ends.
    decay_cycles = max(1, int(total_cycles * 0.9))
    return int(decay_cycles * int(rollout_steps))


def build_pilot_cmd(
    *,
    base_checkpoint: str = V40_CANDIDATE_PATH,
    out_dir: str = DEFAULT_OUT_DIR,
    max_segments: int = DEFAULT_PILOT_SEGMENTS,
    cycles_per_segment: int = DEFAULT_CYCLES_PER_SEGMENT,
    kl_beta0: float = DEFAULT_PILOT_KL_BETA0,
    kl_kickstart_steps: int | None = None,
    python_exe: str | None = None,
    preset: str = DEFAULT_PRESET,
    deck: str = DEFAULT_DECK,
    weight_decay: float | None = None,
) -> list[str]:
    """Build the 2-segment V41 pilot command (`--neural-gate-mode warn`)."""
    py = python_exe or resolve_python()
    pilot_dir = f"{out_dir.rstrip('/')}/pilot"
    prefix = "entity_token_v41_pilot"
    steps = (
        int(kl_kickstart_steps)
        if kl_kickstart_steps is not None
        else compute_pilot_kl_kickstart_steps(
            max_segments=max_segments,
            cycles_per_segment=cycles_per_segment,
        )
    )
    if steps <= 0:
        raise ValueError(f"pilot kl_kickstart_steps must be > 0, got {steps}")
    flags = _common_v41_converge_flags(
        base_checkpoint=base_checkpoint,
        artifact_prefix=prefix,
        segments_dir=pilot_dir,
        progress_out=f"{pilot_dir}/{prefix}_progress.json",
        steering_report_out=f"{pilot_dir}/{prefix}_steering_report.txt",
        start_segment=1,
        end_segment=int(max_segments),
        cycles_per_segment=int(cycles_per_segment),
        neural_gate_mode="warn",
        kl_beta0=float(kl_beta0),
        kl_kickstart_steps=steps,
        preset=preset,
        deck=deck,
        weight_decay=weight_decay,
    )
    return [py, "-B", "-u", *flags]


def build_main_cmd(
    *,
    base_checkpoint: str | None = None,
    out_dir: str = DEFAULT_OUT_DIR,
    max_segments: int = DEFAULT_MAIN_SEGMENTS,
    cycles_per_segment: int = DEFAULT_CYCLES_PER_SEGMENT,
    pilot_segments: int = DEFAULT_PILOT_SEGMENTS,
    neural_gate_mode: str = "block",
    python_exe: str | None = None,
    preset: str = DEFAULT_PRESET,
    deck: str = DEFAULT_DECK,
    weight_decay: float | None = None,
) -> list[str]:
    """Build the V41 main command (default ``--neural-gate-mode block``, KL strictly OFF)."""
    if neural_gate_mode not in ("warn", "block", "off"):
        raise ValueError(
            f"invalid neural_gate_mode {neural_gate_mode!r}; expected warn/block/off"
        )
    py = python_exe or resolve_python()
    base = out_dir.rstrip("/")
    pilot_ckpt = f"{base}/pilot/entity_token_v41_pilot_seg{int(pilot_segments)}.pt"
    ckpt_in = base_checkpoint or pilot_ckpt
    main_dir = f"{base}/main"
    prefix = "entity_token_v41_main"
    flags = _common_v41_converge_flags(
        base_checkpoint=ckpt_in,
        artifact_prefix=prefix,
        segments_dir=main_dir,
        progress_out=f"{main_dir}/{prefix}_progress.json",
        steering_report_out=f"{main_dir}/{prefix}_steering_report.txt",
        start_segment=1,
        end_segment=int(max_segments),
        cycles_per_segment=int(cycles_per_segment),
        neural_gate_mode=str(neural_gate_mode),
        kl_beta0=0.0,
        kl_kickstart_steps=0,
        preset=preset,
        deck=deck,
        weight_decay=weight_decay,
    )
    return [py, "-B", "-u", *flags]


def build_eval_unseen_cmd(
    *,
    checkpoint: str,
    prefix: str,
    seed_start: int,
    games: int,
    out_json: str,
    python_exe: str | None = None,
    device: str = "cpu",
    n_slots: int = 64,
    n_threads: int = 16,
    torch_threads: int = 2,
    deck: str = DEFAULT_DECK,
    stake: int = DEFAULT_STAKE,
) -> list[str]:
    """Build a pre-registered ``eval_token_transformer.py`` command."""
    validate_seed_window(prefix, seed_start, games)
    deck_s = str(deck or "").strip()
    if not deck_s:
        raise ValueError("deck must be non-empty")
    if int(stake) < 1:
        raise ValueError(f"stake must be >= 1, got {stake!r}")
    py = python_exe or resolve_python()
    return [
        py,
        "-B",
        "-u",
        "scripts/eval_token_transformer.py",
        "--checkpoint",
        str(checkpoint),
        "--obs-version",
        DEFAULT_OBS_VERSION,
        "--physics-summary-version",
        str(DEFAULT_PHYSICS_SUMMARY_VERSION),
        "--deck",
        deck_s,
        "--policy-head-mode",
        "pointer_v1",
        "--use-ema-eval",
        "--subset-select-mode",
        "--stop-on-win",
        "--stake",
        str(int(stake)),
        "--seed-prefix",
        str(prefix),
        "--seed-start",
        str(int(seed_start)),
        "--games",
        str(int(games)),
        "--device",
        str(device),
        "--n-slots",
        str(int(n_slots)),
        "--n-threads",
        str(int(n_threads)),
        "--torch-threads",
        str(int(torch_threads)),
        "--out",
        str(out_json),
    ]


def _extract_active_blocks(
    student: dict[str, Any],
    seg_entry: dict[str, Any] | None,
) -> str | None:
    """Format active new-feature adapter blocks as ``'<active>/<total>'``."""
    util: dict[str, Any] | None = None
    if isinstance(seg_entry, dict):
        health = seg_entry.get("health")
        if isinstance(health, dict) and isinstance(
            health.get("new_feature_block_utilization"), dict
        ):
            util = health["new_feature_block_utilization"]
    if util is None:
        gate = student.get("neural_utilization_gate")
        if isinstance(gate, dict):
            checks = gate.get("checks")
            if isinstance(checks, dict) and isinstance(
                checks.get("new_feature_blocks"), dict
            ):
                util = checks["new_feature_blocks"]
    if util is None:
        return None
    active = util.get("active_blocks")
    num_blocks = util.get("num_blocks")
    if isinstance(active, list):
        total = int(num_blocks) if num_blocks is not None else len(active)
        return f"{len(active)}/{total}"
    return None


def _extract_d1_3_death_pct(student: dict[str, Any]) -> float | None:
    direct = _finite_float(student.get("ante_1_3_death_pct"))
    if direct is not None:
        return round(direct, 4)
    failure = student.get("failure_telemetry") or {}
    buckets = (failure.get("death_breakdown") or {}).get("death_ante_buckets") or {}
    a13 = _finite_float(buckets.get("ante_1_3"))
    games = _finite_float(student.get("games"))
    if a13 is None or games is None or games <= 0:
        return None
    return round(100.0 * a13 / games, 4)


def extract_pilot_11_metrics(
    eval_gold_payload: dict[str, Any],
    progress_payload: dict[str, Any] | None = None,
    *,
    seg_key: str | None = None,
) -> dict[str, Any]:
    """Extract all 11 required V41 pilot metrics from eval JSON & progress JSON."""
    results = eval_gold_payload.get("results") or {}
    student = results.get("student") or eval_gold_payload
    rh = student.get("repr_health") or {}
    moa = student.get("missed_oneshot_audit") or {}
    cf_tv = student.get("counterfactual_tv") or {}

    seg_entry: dict[str, Any] | None = None
    if isinstance(progress_payload, dict):
        segments = progress_payload.get("segments") or {}
        if seg_key and isinstance(segments.get(seg_key), dict):
            seg_entry = segments[seg_key]
        elif segments:
            last_key = sorted(segments.keys())[-1]
            if isinstance(segments.get(last_key), dict):
                seg_entry = segments[last_key]

    missed_total = _finite_float(moa.get("missed_oneshot_total"))
    missed_discard = _finite_float(moa.get("missed_oneshot_macro_discard"))
    discard_share: float | None = None
    if missed_total is not None and missed_total > 0 and missed_discard is not None:
        discard_share = round(missed_discard / missed_total, 4)

    val_ece_pwin_g = _finite_float(student.get("val_ece_pwin_g"))
    if val_ece_pwin_g is None:
        val_ece_pwin_g = _finite_float(student.get("val_ece_pwin_game_weighted"))
    if val_ece_pwin_g is None:
        val_ece_pwin_g = _finite_float(rh.get("val_ece_pwin_g"))
    if val_ece_pwin_g is None:
        val_ece_pwin_g = _finite_float(rh.get("val_ece_pwin_game_weighted"))

    h3_tv = _finite_float(cf_tv.get("h3_slots"))
    hl1_fatal = moa.get("missed_oneshot_hl1_fatal")
    if hl1_fatal is None:
        hl1_fatal = moa.get("hl1_fatal")

    return {
        "final_cls_e90": int(rh["final_cls_e90"])
        if _finite_float(rh.get("final_cls_e90")) is not None
        else None,
        "cls_to_pool_ratio": _finite_float(rh.get("cls_to_pool_ratio")),
        "active_blocks": _extract_active_blocks(student, seg_entry),
        "h3_masked_decision_tv": h3_tv,
        "missed_oneshot_total": int(missed_total)
        if missed_total is not None
        else None,
        "hl1_fatal": int(hl1_fatal) if _finite_float(hl1_fatal) is not None else None,
        "discard_share": discard_share,
        "d1_3_death_pct": _extract_d1_3_death_pct(student),
        "mean_ante": _finite_float(student.get("mean_ante")),
        "val_ece_pwin_g": val_ece_pwin_g,
        "gold_bench_500_win_pct": _finite_float(student.get("win_rate_pct")),
    }


def evaluate_v41_promotion(
    metrics: dict[str, Any],
    *,
    criteria: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate pre-registered V41 ``PROMOTE`` / ``HOLD`` criteria."""
    c = criteria or PROMOTION_CRITERIA
    checks: dict[str, dict[str, Any]] = {}
    failed: list[str] = []

    def _record(name: str, passed: bool, value: Any, threshold: Any) -> None:
        checks[name] = {
            "pass": bool(passed),
            "value": value,
            "threshold": threshold,
        }
        if not passed:
            failed.append(name)

    win_pct = _finite_float(metrics.get("win_rate_pct"))
    v40_min = float(c["v40_win_rate_pct_min_exclusive"])
    _record(
        "win_rate_gt_v40",
        win_pct is not None and win_pct > v40_min,
        win_pct,
        f"> {v40_min}",
    )

    mcnemar_p = _finite_float(metrics.get("mcnemar_p_vs_v39d"))
    p_max = float(c["v39d_mcnemar_p_max"])
    _record(
        "mcnemar_p_vs_v39d",
        mcnemar_p is not None and mcnemar_p < p_max,
        mcnemar_p,
        f"< {p_max}",
    )

    mean_ante = _finite_float(metrics.get("mean_ante"))
    ante_min = float(c["mean_ante_min"])
    _record(
        "mean_ante",
        mean_ante is not None and mean_ante >= ante_min,
        mean_ante,
        f">= {ante_min}",
    )

    d1_3 = _finite_float(metrics.get("d1_3_death_pct"))
    d1_3_max = float(c["d1_3_death_pct_max"])
    _record(
        "d1_3_death_pct",
        d1_3 is not None and d1_3 <= d1_3_max,
        d1_3,
        f"<= {d1_3_max}",
    )

    ece = _finite_float(metrics.get("val_ece_pwin_g"))
    ece_max = float(c["val_ece_pwin_g_max_exclusive"])
    _record(
        "val_ece_pwin_g",
        ece is not None and ece < ece_max,
        ece,
        f"< {ece_max}",
    )

    gate_status = str(metrics.get("neural_utilization_gate_status") or "").strip().lower()
    req_gate = str(c["neural_utilization_gate_required"]).strip().lower()
    _record(
        "neural_utilization_gate",
        gate_status == req_gate,
        gate_status or None,
        req_gate,
    )

    nan_cnt = int(metrics.get("nan_count", 0) or 0)
    inf_cnt = int(metrics.get("inf_count", 0) or 0)
    refused = int(metrics.get("refused_actions", 0) or 0)
    softlocks = int(metrics.get("softlocks", 0) or 0)
    sla_pass = bool(metrics.get("sla_pass", False))
    safety_ok = (
        nan_cnt <= int(c["safety_max_nan"])
        and inf_cnt <= int(c["safety_max_inf"])
        and refused <= int(c["safety_max_refused_actions"])
        and softlocks <= int(c["safety_max_softlocks"])
        and (sla_pass or not bool(c["require_sla_pass"]))
    )
    _record(
        "safety_and_sla",
        safety_ok,
        {
            "nan_count": nan_cnt,
            "inf_count": inf_cnt,
            "refused_actions": refused,
            "softlocks": softlocks,
            "sla_pass": sla_pass,
        },
        "nan=inf=refused=softlocks=0, sla_pass=True",
    )

    verdict = "PROMOTE" if not failed else "HOLD"
    return {
        "verdict": verdict,
        "failed_gates": failed,
        "checks": checks,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_pilot_reports(
    pilot_dir: Path,
    *,
    max_segments: int,
    metrics: dict[str, Any],
    strategic_diversity: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    summary_path = pilot_dir / "pilot_summary.json"
    report_path = pilot_dir / "pilot_report.md"
    payload = {
        "schema": "v41_pilot_summary_v1",
        "segment": f"seg{int(max_segments)}",
        "required_metrics": list(PILOT_11_METRIC_KEYS),
        "metrics": metrics,
    }
    if strategic_diversity is not None:
        payload["strategic_diversity"] = strategic_diversity
    _write_json(summary_path, payload)
    lines = [
        f"# V41 Pilot Summary (`seg{int(max_segments)}`)",
        "",
        "| # | Metric | Value |",
        "|---:|---|---:|",
    ]
    for idx, key in enumerate(PILOT_11_METRIC_KEYS, start=1):
        val = metrics.get(key)
        rendered = "-" if val is None else str(val)
        lines.append(f"| {idx} | `{key}` | `{rendered}` |")
    lines.append("")
    if strategic_diversity is not None:
        from balatro_fsd.diagnostics.strategic_diversity import (
            render_strategic_diversity_markdown,
        )

        lines.extend(render_strategic_diversity_markdown(strategic_diversity))
        lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path, report_path


def _write_unseen_report(
    unseen_dir: Path,
    *,
    summary: dict[str, Any],
    scorecard: dict[str, Any],
) -> Path:
    from balatro_fsd.diagnostics.strategic_diversity import (
        render_strategic_diversity_markdown,
    )

    unseen_dir.mkdir(parents=True, exist_ok=True)
    report_path = unseen_dir / "unseen_v41_report.md"
    metrics = summary.get("metrics") if isinstance(summary, dict) else {}
    metrics = metrics if isinstance(metrics, dict) else {}
    promotion = summary.get("promotion") if isinstance(summary, dict) else {}
    promotion = promotion if isinstance(promotion, dict) else {}
    lines = [
        "# V41 Unseen Evaluation Report",
        "",
        f"- verdict: `{promotion.get('verdict', '-')}`",
        f"- failed_gates: `{promotion.get('failed_gates', [])}`",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in sorted(metrics.keys()):
        lines.append(f"| `{key}` | `{metrics[key]}` |")
    lines.append("")
    lines.extend(render_strategic_diversity_markdown(scorecard))
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _run_subprocess(cmd: list[str], *, log_path: Path | None = None) -> int:
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", "src")
    env.setdefault("PYTHONUNBUFFERED", "1")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as fh:
            fh.write(f"# cmd={' '.join(cmd)}\n")
            fh.flush()
            proc = subprocess.run(
                cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT
            )
            return int(proc.returncode)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    return int(proc.returncode)


def _check_base_sha_if_needed(args: argparse.Namespace) -> None:
    if args.allow_from_scratch:
        return
    if args.mode == "dry-run" and args.skip_sha_check:
        return
    if args.mode in ("dry-run", "pilot"):
        ckpt_path = Path(args.base_checkpoint)
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        verify_file_sha256(ckpt_path, V40_CANDIDATE_SHA256)


def _extract_sla_pass(student: dict[str, Any]) -> bool:
    """Read ``sla.passed`` consistently; fail closed when missing."""
    sla = student.get("sla")
    if not isinstance(sla, dict) or not isinstance(sla.get("passed"), bool):
        return False
    if not sla["passed"]:
        return False
    for key in ("softlocks", "refused_actions", "nan_count", "inf_count"):
        if key in sla and int(sla[key]) != 0:
            return False
    if "max_logit_diff" in sla:
        diff = _finite_float(sla["max_logit_diff"])
        if diff is None or diff != 0.0:
            return False
    if "latency_p95_ms" in sla:
        lat = _finite_float(sla["latency_p95_ms"])
        if lat is None or lat > 100.0:
            return False
    return True


def _merge_sla_reports(stages: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-stage ``sla`` dicts (fail closed if any stage lacks ``sla``)."""
    all_present = bool(stages) and all(
        isinstance(s.get("sla"), dict) and isinstance(s["sla"].get("passed"), bool)
        for s in stages
    )
    softlocks = sum(int(s.get("softlocks", 0) or 0) for s in stages)
    refused = sum(int(s.get("refused_actions", 0) or 0) for s in stages)
    nan_count = sum(int(s.get("nan_count", 0) or 0) for s in stages)
    inf_count = sum(int(s.get("inf_count", 0) or 0) for s in stages)
    diffs: list[float] = []
    lats: list[float] = []
    for s in stages:
        sla = s.get("sla") if isinstance(s.get("sla"), dict) else {}
        d = _finite_float(sla.get("max_logit_diff"))
        if d is not None:
            diffs.append(d)
        l_ms = _finite_float(sla.get("latency_p95_ms"))
        if l_ms is not None:
            lats.append(l_ms)
    max_logit_diff = max(diffs) if diffs else None
    latency_p95_ms = max(lats) if lats else None
    passed = bool(
        all_present
        and all(_extract_sla_pass(s) for s in stages)
        and softlocks == 0
        and refused == 0
        and nan_count == 0
        and inf_count == 0
        and (max_logit_diff is None or max_logit_diff == 0.0)
        and (latency_p95_ms is None or latency_p95_ms <= 100.0)
    )
    return {
        "passed": passed,
        "softlocks": softlocks,
        "refused_actions": refused,
        "max_logit_diff": max_logit_diff,
        "latency_p95_ms": latency_p95_ms,
        "nan_count": nan_count,
        "inf_count": inf_count,
    }


def _extract_seed_outcomes(student: dict[str, Any]) -> dict[str, int]:
    """Extract ``{seed_id: 0|1}`` win mapping from an eval student payload."""
    out: dict[str, int] = {}
    raw = student.get("outcomes")
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        seed = item.get("seed")
        if seed is None:
            continue
        out[str(seed)] = 1 if bool(item.get("won", False)) else 0
    return out


def _exact_two_sided_binomial_p(k: int, n: int) -> float:
    """Exact two-sided Binomial(n, 0.5) p-value using overflow-safe log-gamma."""
    if n <= 0:
        return 1.0
    k_eff = min(int(k), int(n) - int(k))
    log_half_pow_n = -float(n) * math.log(2.0)
    log_n_fact = math.lgamma(float(n) + 1.0)
    tail = 0.0
    for i in range(k_eff + 1):
        log_prob = (
            log_n_fact
            - math.lgamma(float(i) + 1.0)
            - math.lgamma(float(n - i) + 1.0)
            + log_half_pow_n
        )
        tail += math.exp(log_prob)
    return min(1.0, max(0.0, 2.0 * tail))


def compute_mcnemar_p_vs_v39d(
    candidate_outcomes: dict[str, int],
    v39d_outcomes: dict[str, int],
) -> float | None:
    """Compute exact two-sided McNemar p-value over paired seeds (None if empty)."""
    common_seeds = sorted(set(candidate_outcomes.keys()) & set(v39d_outcomes.keys()))
    if not common_seeds:
        return None
    b = 0  # candidate won, v39d lost
    c = 0  # candidate lost, v39d won
    for seed in common_seeds:
        va = candidate_outcomes[seed]
        vb = v39d_outcomes[seed]
        if va == 1 and vb == 0:
            b += 1
        elif va == 0 and vb == 1:
            c += 1
    return _exact_two_sided_binomial_p(min(b, c), b + c)


def _load_v39d_outcomes_from_paths(paths: list[str] | None) -> dict[str, int]:
    """Load merged ``{seed: 0|1}`` outcomes from one or more V39D eval JSON files."""
    merged: dict[str, int] = {}
    if not paths:
        return merged
    for raw_path in paths:
        p = Path(raw_path)
        if not p.is_absolute():
            p = ROOT / p
        data = json.loads(p.read_text(encoding="utf-8"))
        student = (data.get("results") or {}).get("student") or data
        merged.update(_extract_seed_outcomes(student))
    return merged


def _handle_eval_unseen(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    unseen_dir = out_dir / "eval_unseen"
    unseen_dir.mkdir(parents=True, exist_ok=True)
    main_segs = int(args.max_segments or DEFAULT_MAIN_SEGMENTS)
    ckpt = args.eval_checkpoint
    if not ckpt:
        ckpt = f"{args.out_dir.rstrip('/')}/main/entity_token_v41_main_seg{main_segs}.pt"

    s1_json = unseen_dir / "unseen_v41_stage1_500.json"
    s2_json = unseen_dir / "unseen_v41_stage2_1000.json"
    cmd1 = build_eval_unseen_cmd(
        checkpoint=ckpt,
        prefix=UNSEEN_V41_STAGE1[0],
        seed_start=UNSEEN_V41_STAGE1[1],
        games=UNSEEN_V41_STAGE1[2],
        out_json=_rel_or_str(s1_json),
        device=args.eval_device,
        deck=str(args.deck),
        stake=int(args.stake),
    )
    cmd2 = build_eval_unseen_cmd(
        checkpoint=ckpt,
        prefix=UNSEEN_V41_STAGE2[0],
        seed_start=UNSEEN_V41_STAGE2[1],
        games=UNSEEN_V41_STAGE2[2],
        out_json=_rel_or_str(s2_json),
        device=args.eval_device,
        deck=str(args.deck),
        stake=int(args.stake),
    )
    rc1 = _run_subprocess(cmd1, log_path=unseen_dir / "stage1.log")
    if rc1 != 0:
        return rc1
    rc2 = _run_subprocess(cmd2, log_path=unseen_dir / "stage2.log")
    if rc2 != 0:
        return rc2

    d1 = json.loads(s1_json.read_text(encoding="utf-8"))["results"]["student"]
    d2 = json.loads(s2_json.read_text(encoding="utf-8"))["results"]["student"]
    g1 = int(d1.get("games", 0) or 0)
    g2 = int(d2.get("games", 0) or 0)
    total_g = max(1, g1 + g2)
    wins_total = int(d1.get("wins", 0) or 0) + int(d2.get("wins", 0) or 0)
    win_rate_pct = 100.0 * wins_total / total_g
    mean_ante = (
        float(d1.get("mean_ante", 0.0) or 0.0) * g1
        + float(d2.get("mean_ante", 0.0) or 0.0) * g2
    ) / total_g
    d1_3_1 = _extract_d1_3_death_pct(d1) or 0.0
    d1_3_2 = _extract_d1_3_death_pct(d2) or 0.0
    d1_3_pct = (d1_3_1 * g1 + d1_3_2 * g2) / total_g

    ece1 = _finite_float(d1.get("val_ece_pwin_g")) or _finite_float(
        d1.get("val_ece_pwin_game_weighted")
    )
    ece2 = _finite_float(d2.get("val_ece_pwin_g")) or _finite_float(
        d2.get("val_ece_pwin_game_weighted")
    )
    val_ece_pwin_g = None
    if ece1 is not None and ece2 is not None:
        val_ece_pwin_g = (ece1 * g1 + ece2 * g2) / total_g

    g1_status = str((d1.get("neural_utilization_gate") or {}).get("status") or "").lower()
    g2_status = str((d2.get("neural_utilization_gate") or {}).get("status") or "").lower()
    gate_status = "pass" if (g1_status == "pass" and g2_status == "pass") else "fail"

    cand_outcomes = _extract_seed_outcomes(d1)
    cand_outcomes.update(_extract_seed_outcomes(d2))
    v39d_outcomes = _load_v39d_outcomes_from_paths(args.v39d_eval_json)
    mcnemar_p_vs_v39d = compute_mcnemar_p_vs_v39d(cand_outcomes, v39d_outcomes)

    merged_sla = _merge_sla_reports([d1, d2])
    combined_metrics = {
        "games": g1 + g2,
        "wins": wins_total,
        "win_rate_pct": round(win_rate_pct, 4),
        "mean_ante": round(mean_ante, 4),
        "d1_3_death_pct": round(d1_3_pct, 4),
        "val_ece_pwin_g": round(val_ece_pwin_g, 6) if val_ece_pwin_g is not None else None,
        "neural_utilization_gate_status": gate_status,
        "mcnemar_p_vs_v39d": mcnemar_p_vs_v39d,
        "nan_count": merged_sla["nan_count"],
        "inf_count": merged_sla["inf_count"],
        "refused_actions": merged_sla["refused_actions"],
        "softlocks": merged_sla["softlocks"],
        "sla_pass": merged_sla["passed"],
    }
    verdict = evaluate_v41_promotion(combined_metrics)
    from balatro_fsd.diagnostics.strategic_diversity import (
        combine_strategic_diversity_payloads,
    )

    strategic_diversity = combine_strategic_diversity_payloads([d1, d2])
    out_summary = {
        "schema": "v41_unseen_eval_v1",
        "checkpoint": str(ckpt),
        "criteria": PROMOTION_CRITERIA,
        "metrics": combined_metrics,
        "sla": merged_sla,
        "promotion": verdict,
        "strategic_diversity": strategic_diversity,
    }
    _write_json(unseen_dir / "unseen_v41_summary.json", out_summary)
    _write_unseen_report(
        unseen_dir, summary=out_summary, scorecard=strategic_diversity
    )
    print(json.dumps(out_summary, indent=2, sort_keys=True))
    return 0 if verdict["verdict"] == "PROMOTE" else 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=["dry-run", "pilot", "main", "eval-unseen"],
        default="dry-run",
    )
    p.add_argument("--base-checkpoint", default=V40_CANDIDATE_PATH)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--max-segments", type=int, default=None)
    p.add_argument("--cycles-per-segment", type=int, default=DEFAULT_CYCLES_PER_SEGMENT)
    p.add_argument("--preset", default=DEFAULT_PRESET)
    p.add_argument(
        "--deck",
        default=DEFAULT_DECK,
        help="Deck/back key for pilot/main/eval commands (default b_red).",
    )
    p.add_argument(
        "--stake",
        type=int,
        default=DEFAULT_STAKE,
        help="Stake level for eval-unseen commands (default 8).",
    )
    p.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help=(
            "Opt-in AdamW weight decay forwarded to train_token_ppo "
            "(default None = legacy 0.0)."
        ),
    )
    p.add_argument(
        "--neural-gate-mode",
        choices=["warn", "block", "off"],
        default=None,
        help=(
            "Optional override for --mode main neural gate mode "
            "(default: 'block' when omitted; pilot always uses 'warn')."
        ),
    )
    p.add_argument("--allow-from-scratch", action="store_true", default=False)
    p.add_argument("--skip-sha-check", action="store_true", default=False)
    p.add_argument("--eval-checkpoint", default=None)
    p.add_argument("--eval-device", default="cpu")
    p.add_argument(
        "--v39d-eval-json",
        nargs="+",
        default=None,
        help=(
            "One or more V39D baseline eval JSON files with paired seed outcomes "
            "for exact McNemar p-value calculation (fail-closed if omitted)."
        ),
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _check_base_sha_if_needed(args)

    pilot_segs = int(args.max_segments) if (args.mode == "pilot" and args.max_segments) else DEFAULT_PILOT_SEGMENTS
    main_segs = int(args.max_segments) if (args.mode == "main" and args.max_segments) else DEFAULT_MAIN_SEGMENTS
    pilot_cmd = build_pilot_cmd(
        base_checkpoint=args.base_checkpoint,
        out_dir=args.out_dir,
        max_segments=pilot_segs,
        cycles_per_segment=args.cycles_per_segment,
        preset=args.preset,
        deck=str(args.deck),
        weight_decay=args.weight_decay,
    )
    main_gate_mode = (
        str(args.neural_gate_mode) if args.neural_gate_mode is not None else "block"
    )
    main_cmd = build_main_cmd(
        base_checkpoint=None if args.mode == "dry-run" else (args.base_checkpoint if args.base_checkpoint != V40_CANDIDATE_PATH else None),
        out_dir=args.out_dir,
        max_segments=main_segs,
        cycles_per_segment=args.cycles_per_segment,
        pilot_segments=DEFAULT_PILOT_SEGMENTS,
        neural_gate_mode=main_gate_mode,
        preset=args.preset,
        deck=str(args.deck),
        weight_decay=args.weight_decay,
    )

    if args.mode == "dry-run":
        eval_ckpt = args.eval_checkpoint or (
            f"{args.out_dir.rstrip('/')}/main/entity_token_v41_main_seg{main_segs}.pt"
        )
        eval_s1 = build_eval_unseen_cmd(
            checkpoint=eval_ckpt,
            prefix=UNSEEN_V41_STAGE1[0],
            seed_start=UNSEEN_V41_STAGE1[1],
            games=UNSEEN_V41_STAGE1[2],
            out_json=f"{args.out_dir.rstrip('/')}/eval_unseen/unseen_v41_stage1_500.json",
            device=args.eval_device,
            deck=str(args.deck),
            stake=int(args.stake),
        )
        eval_s2 = build_eval_unseen_cmd(
            checkpoint=eval_ckpt,
            prefix=UNSEEN_V41_STAGE2[0],
            seed_start=UNSEEN_V41_STAGE2[1],
            games=UNSEEN_V41_STAGE2[2],
            out_json=f"{args.out_dir.rstrip('/')}/eval_unseen/unseen_v41_stage2_1000.json",
            device=args.eval_device,
            deck=str(args.deck),
            stake=int(args.stake),
        )
        payload = {
            "mode": "dry-run",
            "base_checkpoint": args.base_checkpoint,
            "expected_sha256": None if (args.allow_from_scratch or args.skip_sha_check) else V40_CANDIDATE_SHA256,
            "pilot_kl_kickstart_steps": compute_pilot_kl_kickstart_steps(
                max_segments=pilot_segs,
                cycles_per_segment=args.cycles_per_segment,
            ),
            "pilot_cmd": pilot_cmd,
            "main_cmd": main_cmd,
            "eval_unseen_stage1_cmd": eval_s1,
            "eval_unseen_stage2_cmd": eval_s2,
            "promotion_criteria": PROMOTION_CRITERIA,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    if args.mode == "pilot":
        pilot_dir = out_dir / "pilot"
        rc = _run_subprocess(pilot_cmd, log_path=pilot_dir / "pilot_driver.log")
        if rc != 0:
            return rc
        gold_path = pilot_dir / f"eval_entity_token_v41_pilot_seg{pilot_segs}_gold500.json"
        prog_path = pilot_dir / "entity_token_v41_pilot_progress.json"
        eval_data = json.loads(gold_path.read_text(encoding="utf-8"))
        prog_data = (
            json.loads(prog_path.read_text(encoding="utf-8"))
            if prog_path.exists()
            else None
        )
        metrics = extract_pilot_11_metrics(
            eval_data, prog_data, seg_key=f"seg{pilot_segs}"
        )
        from balatro_fsd.diagnostics.strategic_diversity import (
            extract_strategic_diversity_scorecard,
        )

        strategic_diversity = extract_strategic_diversity_scorecard(eval_data)
        summary_p, report_p = _write_pilot_reports(
            pilot_dir,
            max_segments=pilot_segs,
            metrics=metrics,
            strategic_diversity=strategic_diversity,
        )
        print(f"[v41 pilot] wrote {_rel_or_str(summary_p)} and {_rel_or_str(report_p)}")
        return 0

    if args.mode == "main":
        main_dir = out_dir / "main"
        return _run_subprocess(main_cmd, log_path=main_dir / "main_driver.log")

    return _handle_eval_unseen(args)


if __name__ == "__main__":
    raise SystemExit(main())
