#!/usr/bin/env python3
"""Stage v32a 10-hour local auto-convergence driver with steering diagnostics.

Chains Seg 2..10 (382 cycles = ~12.5M steps per segment) starting from
`artifacts/entity_token_v32a_seg1.pt` while preserving `online_state`
(`kl_kickstart_steps_done`, `effective_shop_ent_mult`, `ppo_cycle`).

Features:
  - Identical core flags to v32a Seg 1 (HL-Gauss 51-bin, 4-head KL kickstart,
    play_score_prior_init=10.0, Adaptive Shop Entropy Floor, pure_win, async ring).
  - LR schedule: continues 1e-4 -> 3e-5 across Seg 2..10; on Seg 3+, 3 consecutive
    non-improving segments halve LR (floor 1.5e-5).
  - Warmup protection: Seg <= 2 skips White <82% guard, BEST promotion, and
    converged_stop counting while KL kickstart finishes.
  - Convergence stop: no_improve_streak >= 4 (Seg 3+) or end_segment (Seg 10).
  - Per-segment steering diagnostics written atomically to:
      * artifacts/v32a_converge_progress.json
      * artifacts/v32a_steering_report.txt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import statistics
import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from balatro_fsd import cli_presets  # noqa: E402
from balatro_fsd.training.obs_versions import (  # noqa: E402
    OBS_VERSION_CHOICES,
    OBS_VERSION_V9,
)
from balatro_fsd.training.resource_monitor import (  # noqa: E402
    LightweightTBLogger,
    cleanup_segment_boundary,
)
from balatro_fsd.training.segment_runner import (  # noqa: E402
    V42_SP_MODES,
    CommandTimeoutError,
    SegmentSpec,
    atomic_write_json,
    build_eval_cmd,
    build_train_cmd,
    ensure_eval,
    record_segment_resource_progress,
    rel_path,
    run_train_segment,
    should_trigger_v42_asymmetric_sp,
    summary_from_eval_json,
)
from balatro_fsd.util.atomic_io import atomic_write_text  # noqa: E402

DEFAULT_START_SEGMENT = 2
DEFAULT_END_SEGMENT = 10
DEFAULT_START_CHECKPOINT = "artifacts/entity_token_v32a_seg1.pt"
DEFAULT_ARTIFACT_PREFIX = "entity_token_v32a"
DEFAULT_SEGMENTS_DIR = "artifacts"
DEFAULT_PROGRESS_OUT = "artifacts/v32a_converge_progress.json"
DEFAULT_STEERING_REPORT_OUT = "artifacts/v32a_steering_report.txt"

DEFAULT_OBS_VERSION = OBS_VERSION_V9
DEFAULT_DECK = "b_red"
DEFAULT_POLICY_HEAD_MODE = "pointer_v1"
DEFAULT_REWARD_MODE = "pure_win"
DEFAULT_REWARD_CONFIG = "configs/v15_transformer.json"
DEFAULT_STAKE_MIX = "8:0.75,7:0.15,6:0.05,1:0.05"
DEFAULT_SEED_PREFIX = "TOKEN_TRAIN_V32A_"

DEFAULT_CRITIC_MODE = "hl_gauss"
DEFAULT_CRITIC_NUM_BINS = 51
DEFAULT_CRITIC_SIGMA_RATIO = 0.75
DEFAULT_KL_ANCHOR_CHECKPOINT = "artifacts/entity_token_v31c_seg2.pt"
DEFAULT_KL_BETA0 = 0.05
DEFAULT_KL_KICKSTART_STEPS = 25_000_000
DEFAULT_PLAY_SCORE_PRIOR_INIT = 10.0
DEFAULT_SHOP_ENT_TARGET = 0.50
DEFAULT_SHOP_ENT_MULT = 1.0
DEFAULT_SHOP_ENT_LR = 0.25
DEFAULT_SHOP_ENT_MULT_MAX = 6.0

DEFAULT_N_ENVS = 256
DEFAULT_ROLLOUT_STEPS = 32768
DEFAULT_MINIBATCH_SIZE = 4096
DEFAULT_N_EPOCHS = 4
DEFAULT_GAMMA = 0.996
DEFAULT_GAE_LAMBDA = 0.96
DEFAULT_TARGET_KL = 0.03
DEFAULT_CYCLES_PER_SEGMENT = 382
DEFAULT_PPO_TOTAL_CYCLES = 3056

DEFAULT_BASE_LR = 1e-4
DEFAULT_LR_MIN_FRAC = 0.30
DEFAULT_LR_FLOOR = 1.5e-5
DEFAULT_LR_DECAY_PATIENCE = 3
DEFAULT_STOP_PATIENCE = 4
DEFAULT_WARMUP_SEGMENTS = 2
DEFAULT_WHITE_GUARD_PCT = 82.0

# Dignity-aware BEST-selection guard. Relative thresholds align with
# scripts/compare_checkpoints.py dignity axis; absolute caps are fail-closed
# safety lines for legacy eval JSON that lacks effort metrics (e.g. v39b-era).
#
# Modes:
#   - "warn"  (default): evaluate every check and record full telemetry, but
#             never block BEST promotion solely on dignity (soft warning).
#   - "block": legacy hard safety line (FAIL/missing -> promotion blocked).
#   - "off":   skip dignity checks/blocking (status "disabled").
# CLI precedence: explicit --dignity-guard-mode > legacy --dignity-guard
# (-> "block") / --no-dignity-guard (-> "off") > default "warn". Conflicting
# combinations (e.g. --dignity-guard --dignity-guard-mode off) are rejected.
DEFAULT_DIGNITY_GUARD_MODE = "warn"
DIGNITY_GUARD_MODES: tuple[str, ...] = ("warn", "block", "off")
DEFAULT_DIGNITY_GUARD = True
DEFAULT_DIGNITY_EFFORT_WARN_DROP = 0.02
DEFAULT_DIGNITY_EFFORT_FAIL_DROP = 0.05
DEFAULT_DIGNITY_JOKER_DROP_WARN_DELTA = 0.05
DEFAULT_DIGNITY_JOKER_DROP_FAIL_DELTA = 0.15
DEFAULT_DIGNITY_CSELL_WARN_DELTA = 0.02
DEFAULT_DIGNITY_CSELL_FAIL_DELTA = 0.05
DEFAULT_DIGNITY_CSELL_RUN_RATIO_CAP = 0.45
DEFAULT_DIGNITY_CSELL_EVENTS_PER_GAME_CAP = 1.5
DEFAULT_DIGNITY_JOKER_DROP_CAP = 0.80
DIGNITY_EFFORT_METRICS: tuple[str, ...] = (
    "final_blind_score_ratio",
    "final_hand_effort_current",
    "final_hand_effort_retained",
)
DIGNITY_EFFORT_METRICS_WITH_JOKER: tuple[str, ...] = DIGNITY_EFFORT_METRICS + (
    "joker_count_drop",
)
_DIGNITY_THRESHOLD_KEYS: tuple[str, ...] = (
    "effort_warn_drop",
    "effort_fail_drop",
    "joker_drop_warn_delta",
    "joker_drop_fail_delta",
    "csell_warn_delta",
    "csell_fail_delta",
    "csell_run_ratio_cap",
    "csell_events_per_game_cap",
    "joker_drop_cap",
)

_PPO_LINE_RE = re.compile(
    r"\[ppo\]\s+cycle=(\d+)\s+beta=([-\deE.+]+)\s+pre_ev=([-\deE.+]+)"
    r".*?val_mean=([-\deE.+]+)\s+approx_kl=([-\deE.+]+)"
    r".*?vf=([-\deE.+]+)(?:\s+val_calib=[-\deE.+]+)?(?:\s+aux_surv=[-\deE.+]+)?(?:\s+p_win=[-\deE.+]+)?"
    r"(?:\s+exit_ce=[-\deE.+]+\s+exit_acc=[-\deE.+]+\s+exit_beta=[-\deE.+]+)?"
    r"\s+kl_t1=([-\deE.+]+)\s+kl_t15=([-\deE.+]+)"
    r".*?macro_ent=([-\deE.+]+)\s+ptr_ent=([-\deE.+]+)"
    r".*?sub_ent=([-\deE.+]+)"
)
_PPO_LR_RE = re.compile(
    r"^\[ppo\]\s+cycle=\d+/\d+\s+progress=[-\deE.+$]+\s+"
    r"beta=[-\deE.+]+\s+lr=([-\deE.+]+)"
)
_NONFINITE_RE = re.compile(
    r"\b(nan|inf|non-finite|nonfinite)\b", re.IGNORECASE
)
_ERROR_RE = re.compile(
    r"\b(Traceback|RuntimeError|ValueError|AssertionError|ERROR)\b"
)


def parse_cutoff_time(value: str | None, *, now: float | None = None) -> float | None:
    """Parse `--cutoff-time` (ISO datetime, HH:MM, unix epoch, or seconds from now)."""
    if not value:
        return None
    text = str(value).strip()
    current = time.time() if now is None else float(now)
    if re.fullmatch(r"\d{1,2}:\d{2}", text):
        hour_s, minute_s = text.split(":")
        hour, minute = int(hour_s), int(minute_s)
        if not (0 <= hour < 24 and 0 <= minute < 60):
            raise ValueError(f"invalid cutoff time: {value!r}")
        dt_now = datetime.fromtimestamp(current)
        candidate = dt_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate.timestamp() <= current:
            candidate = candidate + timedelta(days=1)
        return candidate.timestamp()
    if re.fullmatch(r"\d+(\.\d+)?", text):
        num = float(text)
        return num if num > 1_000_000_000 else current + num
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.timestamp()
    except ValueError as exc:
        raise ValueError(f"invalid --cutoff-time value: {value!r}") from exc


def compute_segment_lr_params(
    base_lr: float,
    lr_min_frac: float,
    lr_floor: float,
    lr_decay_count: int,
) -> tuple[float, float]:
    """Return ``(seg_lr, seg_min_frac)`` with 0.5x decay clamped at ``lr_floor``.

    At decay 0 with defaults ``(1e-4, 0.30, 1.5e-5)``: returns ``(1e-4, 0.30)``,
    so `train_token_ppo.py` continues its linear decay 1e-4 -> 3e-5 across global cycles.
    At decay 1: returns ``(5e-5, 0.30)`` -> decays down to exact ``1.5e-5`` floor.
    """
    floor = float(lr_floor)
    decays = max(0, int(lr_decay_count))
    seg_lr = max(floor, float(base_lr) * (0.5 ** decays))
    seg_min_frac = min(1.0, max(floor / max(seg_lr, 1e-12), float(lr_min_frac)))
    return float(seg_lr), float(seg_min_frac)


def _finite_guard(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _finite_int_guard(value: Any) -> int | None:
    num = _finite_guard(value)
    if num is None:
        return None
    return int(num)


def _round_guard(value: Any) -> float | None:
    num = _finite_guard(value)
    if num is None:
        return None
    return round(float(num), 6)


NEURAL_GATE_MODES: tuple[str, ...] = ("warn", "block", "off")
NEURAL_GATE_BLOCK_FLAGS: frozenset[str] = frozenset(
    {
        "NEW_FEATURE_BLOCKS_DEAD",
        "COUNTERFACTUAL_TV_ZERO",
        "H3_MASKED_UNEXPECTED",
        "CLS_COLLAPSE",
        "DORMANT_HIGH",
        "FREEZE_WARN",
    }
)


def normalize_dignity_guard_mode(value: Any) -> str:
    """Validate/normalize a dignity guard mode string."""
    mode = str(value).strip().lower()
    if mode not in DIGNITY_GUARD_MODES:
        raise ValueError(
            f"invalid dignity guard mode {value!r}; expected one of "
            f"{', '.join(DIGNITY_GUARD_MODES)}"
        )
    return mode


def _legacy_dignity_mode(enabled: Any) -> str:
    """Map legacy boolean dignity-guard flags to a mode (True->block, False->off)."""
    return "block" if bool(enabled) else "off"


def resolve_dignity_guard_mode_from_args(args: argparse.Namespace) -> str:
    """Resolve effective dignity guard mode from parsed args (legacy-compatible)."""
    mode_raw = getattr(args, "dignity_guard_mode", None)
    legacy = getattr(args, "dignity_guard", None)
    if mode_raw not in (None, ""):
        return normalize_dignity_guard_mode(mode_raw)
    if legacy is not None:
        return _legacy_dignity_mode(legacy)
    return DEFAULT_DIGNITY_GUARD_MODE


def finalize_dignity_guard_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> argparse.Namespace:
    """Resolve CLI mode/legacy flags with conflict validation on the namespace."""
    mode_raw = getattr(args, "dignity_guard_mode", None)
    legacy = getattr(args, "dignity_guard", None)
    mode_val: str | None = None
    if mode_raw not in (None, ""):
        try:
            mode_val = normalize_dignity_guard_mode(mode_raw)
        except ValueError as exc:
            parser.error(str(exc))
    legacy_val = _legacy_dignity_mode(legacy) if legacy is not None else None
    if mode_val is not None and legacy_val is not None and mode_val != legacy_val:
        parser.error(
            "conflicting dignity guard flags: --dignity-guard/--no-dignity-guard "
            f"maps to mode={legacy_val!r}, but --dignity-guard-mode={mode_val!r}"
        )
    resolved = mode_val or legacy_val or DEFAULT_DIGNITY_GUARD_MODE
    args.dignity_guard_mode = resolved
    args.dignity_guard = resolved != "off"
    return args


class _ConvergeArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that resolves dignity guard mode/legacy flags post-parse."""

    def parse_args(self, args: Any = None, namespace: Any = None) -> argparse.Namespace:
        parsed = super().parse_args(args=args, namespace=namespace)
        return finalize_dignity_guard_args(self, parsed)


def default_dignity_guard_config() -> dict[str, Any]:
    """Return default dignity BEST-selection guard config (JSON-safe)."""
    return {
        "mode": DEFAULT_DIGNITY_GUARD_MODE,
        "enabled": bool(DEFAULT_DIGNITY_GUARD),
        "effort_warn_drop": float(DEFAULT_DIGNITY_EFFORT_WARN_DROP),
        "effort_fail_drop": float(DEFAULT_DIGNITY_EFFORT_FAIL_DROP),
        "joker_drop_warn_delta": float(DEFAULT_DIGNITY_JOKER_DROP_WARN_DELTA),
        "joker_drop_fail_delta": float(DEFAULT_DIGNITY_JOKER_DROP_FAIL_DELTA),
        "csell_warn_delta": float(DEFAULT_DIGNITY_CSELL_WARN_DELTA),
        "csell_fail_delta": float(DEFAULT_DIGNITY_CSELL_FAIL_DELTA),
        "csell_run_ratio_cap": float(DEFAULT_DIGNITY_CSELL_RUN_RATIO_CAP),
        "csell_events_per_game_cap": float(DEFAULT_DIGNITY_CSELL_EVENTS_PER_GAME_CAP),
        "joker_drop_cap": float(DEFAULT_DIGNITY_JOKER_DROP_CAP),
    }


def dignity_thresholds_from_args(args: argparse.Namespace) -> dict[str, float]:
    return {
        "effort_warn_drop": float(
            getattr(args, "dignity_effort_warn_drop", DEFAULT_DIGNITY_EFFORT_WARN_DROP)
        ),
        "effort_fail_drop": float(
            getattr(args, "dignity_effort_fail_drop", DEFAULT_DIGNITY_EFFORT_FAIL_DROP)
        ),
        "joker_drop_warn_delta": float(
            getattr(
                args,
                "dignity_joker_drop_warn_delta",
                DEFAULT_DIGNITY_JOKER_DROP_WARN_DELTA,
            )
        ),
        "joker_drop_fail_delta": float(
            getattr(
                args,
                "dignity_joker_drop_fail_delta",
                DEFAULT_DIGNITY_JOKER_DROP_FAIL_DELTA,
            )
        ),
        "csell_warn_delta": float(
            getattr(args, "dignity_csell_warn_delta", DEFAULT_DIGNITY_CSELL_WARN_DELTA)
        ),
        "csell_fail_delta": float(
            getattr(args, "dignity_csell_fail_delta", DEFAULT_DIGNITY_CSELL_FAIL_DELTA)
        ),
        "csell_run_ratio_cap": float(
            getattr(
                args,
                "dignity_csell_run_ratio_cap",
                DEFAULT_DIGNITY_CSELL_RUN_RATIO_CAP,
            )
        ),
        "csell_events_per_game_cap": float(
            getattr(
                args,
                "dignity_csell_events_per_game_cap",
                DEFAULT_DIGNITY_CSELL_EVENTS_PER_GAME_CAP,
            )
        ),
        "joker_drop_cap": float(
            getattr(args, "dignity_joker_drop_cap", DEFAULT_DIGNITY_JOKER_DROP_CAP)
        ),
    }


def _dignity_guard_config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    mode = resolve_dignity_guard_mode_from_args(args)
    return {
        "mode": mode,
        "enabled": mode != "off",
        **dignity_thresholds_from_args(args),
    }


def resolve_dignity_guard_config(
    conv: dict[str, Any] | None = None,
    override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = default_dignity_guard_config()

    def _apply_mode(payload: dict[str, Any]) -> None:
        if payload.get("mode") not in (None, ""):
            mode = normalize_dignity_guard_mode(payload.get("mode"))
            cfg["mode"] = mode
            cfg["enabled"] = mode != "off"
        elif "enabled" in payload:
            # Legacy state/config: boolean enabled implied hard-block semantics.
            mode = _legacy_dignity_mode(payload.get("enabled"))
            cfg["mode"] = mode
            cfg["enabled"] = mode != "off"

    if isinstance(conv, dict):
        if "dignity_guard_mode" in conv:
            _apply_mode({"mode": conv.get("dignity_guard_mode")})
        elif "dignity_guard_enabled" in conv:
            _apply_mode({"enabled": conv.get("dignity_guard_enabled")})
        stored = conv.get("dignity_thresholds")
        if isinstance(stored, dict):
            for key in _DIGNITY_THRESHOLD_KEYS:
                val = _finite_guard(stored.get(key))
                if val is not None:
                    cfg[key] = max(0.0, val)
    if isinstance(override, dict):
        if "mode" in override:
            _apply_mode({"mode": override.get("mode")})
        elif "enabled" in override:
            _apply_mode({"enabled": override.get("enabled")})
        nested = override.get("thresholds")
        for key in _DIGNITY_THRESHOLD_KEYS:
            raw_val = override.get(key)
            if raw_val is None and isinstance(nested, dict):
                raw_val = nested.get(key)
            val = _finite_guard(raw_val)
            if val is not None:
                cfg[key] = max(0.0, val)
    return cfg


def _empty_guard_values() -> dict[str, Any]:
    return {
        "games": None,
        "csell_events": None,
        "csell_runs": None,
        "csell_run_ratio": None,
        "csell_events_per_game": None,
        "effort_means": {m: None for m in DIGNITY_EFFORT_METRICS_WITH_JOKER},
        "missing_metrics": [],
        "available": False,
    }


def _extract_guard_values(raw: Any) -> dict[str, Any]:
    """Normalize candidate/baseline dignity metrics for guard checks."""
    if not isinstance(raw, dict):
        return _empty_guard_values()
    summary = raw.get("effort_summary") if isinstance(raw.get("effort_summary"), dict) else {}
    moa = (
        raw.get("missed_oneshot_audit")
        if isinstance(raw.get("missed_oneshot_audit"), dict)
        else {}
    )
    games = _finite_int_guard(raw.get("games"))
    events = _finite_int_guard(raw.get("csell_events"))
    if events is None:
        events = _finite_int_guard(summary.get("csell_events"))
    if events is None:
        events = _finite_int_guard(moa.get("combat_sell_joker_count"))
    runs = _finite_int_guard(raw.get("csell_runs"))
    if runs is None:
        runs = _finite_int_guard(summary.get("csell_runs"))
    if runs is None:
        runs = _finite_int_guard(moa.get("combat_sell_joker_runs"))
    ratio = _finite_guard(raw.get("csell_run_ratio"))
    if ratio is None and runs is not None and games is not None and games > 0:
        ratio = float(runs) / float(games)
    if ratio is None:
        ratio = _finite_guard(summary.get("csell_run_ratio"))
    epg = _finite_guard(raw.get("csell_events_per_game"))
    if epg is None and events is not None and games is not None and games > 0:
        epg = float(events) / float(games)

    effort_means: dict[str, float | None] = {}
    direct_means = raw.get("effort_means") if isinstance(raw.get("effort_means"), dict) else {}
    emo = raw.get("effort_metrics") if isinstance(raw.get("effort_metrics"), dict) else {}
    for metric in DIGNITY_EFFORT_METRICS_WITH_JOKER:
        val = _finite_guard(direct_means.get(metric))
        if val is None:
            entry = emo.get(metric)
            if isinstance(entry, dict):
                val = _finite_guard(entry.get("mean"))
            else:
                val = _finite_guard(entry)
        effort_means[metric] = _round_guard(val)
    missing: list[str] = []
    if ratio is None:
        missing.append("csell_run_ratio")
    if epg is None:
        missing.append("csell_events_per_game")
    for metric in DIGNITY_EFFORT_METRICS_WITH_JOKER:
        if effort_means.get(metric) is None:
            missing.append(metric)
    available = ratio is not None or any(
        effort_means.get(metric) is not None
        for metric in DIGNITY_EFFORT_METRICS_WITH_JOKER
    )
    return {
        "games": games,
        "csell_events": events,
        "csell_runs": runs,
        "csell_run_ratio": _round_guard(ratio),
        "csell_events_per_game": _round_guard(epg),
        "effort_means": effort_means,
        "missing_metrics": missing,
        "available": bool(available),
    }


def extract_dignity_metrics(
    eval_gold_json: Path | str | None,
    *,
    gold_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract cSell + physical-effort dignity metrics from Gold-500 eval JSON.

    Uses WT-B ``effort_metrics`` / ``effort_summary`` when present and falls back
    to ``missed_oneshot_audit.combat_sell_joker_count/runs`` for legacy eval JSON
    (v39a/v39b era). Missing fields are ``None`` and listed in ``missing_metrics``.
    """
    student: dict[str, Any] = {}
    if eval_gold_json is not None:
        p = Path(eval_gold_json)
        if p.exists():
            try:
                payload = json.loads(p.read_text(encoding="utf-8"))
                raw_student = (payload.get("results") or {}).get("student")
                if isinstance(raw_student, dict):
                    student = raw_student
            except Exception:
                student = {}
    summary = gold_summary if isinstance(gold_summary, dict) else {}
    moa = (
        student.get("missed_oneshot_audit")
        if isinstance(student.get("missed_oneshot_audit"), dict)
        else {}
    )
    es_raw = student.get("effort_summary")
    if not isinstance(es_raw, dict):
        es_raw = summary.get("effort_summary")
    es = es_raw if isinstance(es_raw, dict) else {}
    em_raw = student.get("effort_metrics")
    if not isinstance(em_raw, dict):
        em_raw = summary.get("effort_metrics")
    em = em_raw if isinstance(em_raw, dict) else {}

    games = _finite_int_guard(student.get("games"))
    if games is None:
        games = _finite_int_guard(summary.get("games"))
    events = _finite_int_guard(moa.get("combat_sell_joker_count"))
    if events is None:
        events = _finite_int_guard(es.get("csell_events"))
    runs = _finite_int_guard(moa.get("combat_sell_joker_runs"))
    if runs is None:
        runs = _finite_int_guard(es.get("csell_runs"))
    ratio = None
    if runs is not None and games is not None and games > 0:
        ratio = float(runs) / float(games)
    if ratio is None:
        ratio = _finite_guard(es.get("csell_run_ratio"))
    epg = None
    if events is not None and games is not None and games > 0:
        epg = float(events) / float(games)

    effort_metrics: dict[str, dict[str, Any]] = {}
    for metric in DIGNITY_EFFORT_METRICS_WITH_JOKER:
        entry = em.get(metric)
        if isinstance(entry, dict):
            effort_metrics[metric] = {
                "count": int(_finite_int_guard(entry.get("count")) or 0),
                "mean": _round_guard(_finite_guard(entry.get("mean"))),
                "median": _round_guard(_finite_guard(entry.get("median"))),
                "lt_0.5_ratio": _round_guard(_finite_guard(entry.get("lt_0.5_ratio"))),
            }
        else:
            val = _finite_guard(entry)
            effort_metrics[metric] = {
                "count": int(val is not None),
                "mean": _round_guard(val),
                "median": _round_guard(val),
                "lt_0.5_ratio": None,
            }

    missing: list[str] = []
    if ratio is None:
        missing.append("csell_run_ratio")
    if epg is None:
        missing.append("csell_events_per_game")
    for metric in DIGNITY_EFFORT_METRICS_WITH_JOKER:
        if effort_metrics[metric]["mean"] is None:
            missing.append(metric)
    available = ratio is not None or any(
        effort_metrics[metric]["mean"] is not None
        for metric in DIGNITY_EFFORT_METRICS_WITH_JOKER
    )
    return {
        "games": games,
        "csell_events": events,
        "csell_runs": runs,
        "csell_run_ratio": _round_guard(ratio),
        "csell_events_per_game": _round_guard(epg),
        "effort_metrics": effort_metrics,
        "effort_summary": (
            {
                "enabled": es.get("enabled"),
                "available": es.get("available"),
                "lost_records": _finite_int_guard(es.get("lost_records")),
            }
            if es
            else None
        ),
        "missing_metrics": missing,
        "available": bool(available),
    }


def evaluate_dignity_guard(
    candidate: dict[str, Any] | None,
    baseline: dict[str, Any] | None = None,
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the dignity safety line for one candidate vs current-BEST baseline.

    Mode semantics:
      * ``warn`` (default): full checks/reasons/metrics are computed and reported;
        FAIL/missing conditions yield status ``warn`` with ``would_block=True``
        but ``blocked=False`` (never blocks BEST promotion);
      * ``block``: legacy hard safety line (``blocked=True`` on FAIL/missing);
      * ``off``: checks skipped, status ``disabled``.

    Conservative missing-metric policy while checks are active:
      * missing ``csell_run_ratio`` -> FAIL (fail-closed, aligned with
        compare_checkpoints hard fail-fast);
      * missing effort metrics on a legacy eval with cSell telemetry -> non-blocking
        ``MISSING_EFFORT_METRICS`` warning, absolute cSell caps still apply;
      * all dignity metrics missing -> raw status ``missing`` (block only in
        ``block`` mode).
    """
    cfg = resolve_dignity_guard_config(None, config)
    effective_mode = str(cfg.get("mode") or DEFAULT_DIGNITY_GUARD_MODE)
    if not bool(cfg["enabled"]):
        effective_mode = "off"
    cv = _extract_guard_values(candidate)
    bv = _extract_guard_values(baseline) if baseline is not None else _empty_guard_values()
    thresholds = {key: cfg[key] for key in _DIGNITY_THRESHOLD_KEYS}
    if effective_mode == "off":
        return {
            "status": "disabled",
            "raw_status": "disabled",
            "blocked": False,
            "would_block": False,
            "enabled": False,
            "mode": "off",
            "reasons": [],
            "warnings": [],
            "checks": [],
            "metrics": cv,
            "baseline_metrics": bv if baseline is not None else None,
            "missing_metrics": list(cv["missing_metrics"]),
            "thresholds": thresholds,
        }

    checks: list[dict[str, Any]] = []
    reasons: list[str] = []
    warnings: list[str] = []

    def add_check(
        name: str,
        status: str,
        *,
        candidate_val: Any = None,
        baseline_val: Any = None,
        delta: Any = None,
        warn_threshold: Any = None,
        fail_threshold: Any = None,
        reason: str = "",
        missing: bool = False,
    ) -> None:
        checks.append(
            {
                "name": name,
                "status": status,
                "candidate": _round_guard(candidate_val),
                "baseline": _round_guard(baseline_val),
                "delta": _round_guard(delta),
                "warn_threshold": _round_guard(warn_threshold),
                "fail_threshold": _round_guard(fail_threshold),
                "reason": reason,
                "missing": bool(missing),
            }
        )

    c_ratio = _finite_guard(cv.get("csell_run_ratio"))
    if c_ratio is None:
        msg = "csell_run_ratio unavailable (fail-closed)"
        add_check("csell_run_ratio", "FAIL", reason=msg, missing=True)
        reasons.append(msg)
    else:
        ratio_cap = float(cfg["csell_run_ratio_cap"])
        if c_ratio >= ratio_cap:
            msg = f"csell_run_ratio_abs {c_ratio:.4f} >= cap {ratio_cap:.4f}"
            add_check(
                "csell_run_ratio_abs",
                "FAIL",
                candidate_val=c_ratio,
                fail_threshold=ratio_cap,
                reason=msg,
            )
            reasons.append(msg)
        else:
            add_check(
                "csell_run_ratio_abs",
                "PASS",
                candidate_val=c_ratio,
                fail_threshold=ratio_cap,
                reason=f"csell_run_ratio {c_ratio:.4f} < cap {ratio_cap:.4f}",
            )
        epg = _finite_guard(cv.get("csell_events_per_game"))
        epg_cap = float(cfg["csell_events_per_game_cap"])
        if epg is None:
            msg = "csell_events_per_game unavailable"
            add_check(
                "csell_events_per_game_abs", "MISSING", reason=msg, missing=True
            )
            warnings.append(msg)
        elif epg >= epg_cap:
            msg = f"csell_events_per_game_abs {epg:.4f} >= cap {epg_cap:.4f}"
            add_check(
                "csell_events_per_game_abs",
                "FAIL",
                candidate_val=epg,
                fail_threshold=epg_cap,
                reason=msg,
            )
            reasons.append(msg)
        else:
            add_check(
                "csell_events_per_game_abs",
                "PASS",
                candidate_val=epg,
                fail_threshold=epg_cap,
                reason=f"csell_events_per_game {epg:.4f} < cap {epg_cap:.4f}",
            )
        b_ratio = _finite_guard(bv.get("csell_run_ratio"))
        if b_ratio is None:
            add_check(
                "csell_run_ratio_delta",
                "SKIP",
                candidate_val=c_ratio,
                reason="baseline csell_run_ratio unavailable",
            )
        else:
            delta = c_ratio - b_ratio
            warn_delta = float(cfg["csell_warn_delta"])
            fail_delta = float(cfg["csell_fail_delta"])
            if delta >= fail_delta:
                msg = f"csell_run_ratio_delta +{delta:.4f} >= fail delta {fail_delta:.4f}"
                add_check(
                    "csell_run_ratio_delta",
                    "FAIL",
                    candidate_val=c_ratio,
                    baseline_val=b_ratio,
                    delta=delta,
                    warn_threshold=warn_delta,
                    fail_threshold=fail_delta,
                    reason=msg,
                )
                reasons.append(msg)
            elif delta >= warn_delta:
                msg = f"csell_run_ratio_delta +{delta:.4f} >= warn delta {warn_delta:.4f}"
                add_check(
                    "csell_run_ratio_delta",
                    "WARN",
                    candidate_val=c_ratio,
                    baseline_val=b_ratio,
                    delta=delta,
                    warn_threshold=warn_delta,
                    fail_threshold=fail_delta,
                    reason=msg,
                )
                warnings.append(msg)
            else:
                add_check(
                    "csell_run_ratio_delta",
                    "PASS",
                    candidate_val=c_ratio,
                    baseline_val=b_ratio,
                    delta=delta,
                    warn_threshold=warn_delta,
                    fail_threshold=fail_delta,
                    reason=f"csell_run_ratio delta {delta:+.4f}",
                )

    missing_effort: list[str] = []
    for metric in DIGNITY_EFFORT_METRICS_WITH_JOKER:
        c_val = _finite_guard(cv["effort_means"].get(metric))
        b_val = _finite_guard(bv["effort_means"].get(metric))
        if c_val is None:
            missing_effort.append(metric)
            add_check(
                metric,
                "MISSING",
                baseline_val=b_val,
                reason=f"{metric} mean unavailable",
                missing=True,
            )
            continue
        if metric == "joker_count_drop":
            cap = float(cfg["joker_drop_cap"])
            if c_val >= cap:
                msg = f"joker_count_drop_abs {c_val:.4f} >= cap {cap:.4f}"
                add_check(
                    "joker_count_drop_abs",
                    "FAIL",
                    candidate_val=c_val,
                    fail_threshold=cap,
                    reason=msg,
                )
                reasons.append(msg)
            else:
                add_check(
                    "joker_count_drop_abs",
                    "PASS",
                    candidate_val=c_val,
                    fail_threshold=cap,
                    reason=f"joker_count_drop {c_val:.4f} < cap {cap:.4f}",
                )
            if b_val is None:
                add_check(
                    "joker_count_drop_delta",
                    "SKIP",
                    candidate_val=c_val,
                    reason="baseline joker_count_drop unavailable",
                )
            else:
                delta = c_val - b_val
                warn_delta = float(cfg["joker_drop_warn_delta"])
                fail_delta = float(cfg["joker_drop_fail_delta"])
                if delta >= fail_delta:
                    msg = (
                        f"joker_count_drop_delta +{delta:.4f} >= fail delta "
                        f"{fail_delta:.4f}"
                    )
                    add_check(
                        "joker_count_drop_delta",
                        "FAIL",
                        candidate_val=c_val,
                        baseline_val=b_val,
                        delta=delta,
                        warn_threshold=warn_delta,
                        fail_threshold=fail_delta,
                        reason=msg,
                    )
                    reasons.append(msg)
                elif delta >= warn_delta:
                    msg = (
                        f"joker_count_drop_delta +{delta:.4f} >= warn delta "
                        f"{warn_delta:.4f}"
                    )
                    add_check(
                        "joker_count_drop_delta",
                        "WARN",
                        candidate_val=c_val,
                        baseline_val=b_val,
                        delta=delta,
                        warn_threshold=warn_delta,
                        fail_threshold=fail_delta,
                        reason=msg,
                    )
                    warnings.append(msg)
                else:
                    add_check(
                        "joker_count_drop_delta",
                        "PASS",
                        candidate_val=c_val,
                        baseline_val=b_val,
                        delta=delta,
                        warn_threshold=warn_delta,
                        fail_threshold=fail_delta,
                        reason=f"joker_count_drop delta {delta:+.4f}",
                    )
        else:
            if b_val is None:
                add_check(
                    metric,
                    "SKIP",
                    candidate_val=c_val,
                    reason=f"baseline {metric} unavailable",
                )
                continue
            delta = c_val - b_val
            warn_drop = float(cfg["effort_warn_drop"])
            fail_drop = float(cfg["effort_fail_drop"])
            if delta <= -fail_drop:
                msg = f"{metric} drop {-delta:.4f} >= fail drop {fail_drop:.4f}"
                add_check(
                    metric,
                    "FAIL",
                    candidate_val=c_val,
                    baseline_val=b_val,
                    delta=delta,
                    warn_threshold=-warn_drop,
                    fail_threshold=-fail_drop,
                    reason=msg,
                )
                reasons.append(msg)
            elif delta <= -warn_drop:
                msg = f"{metric} drop {-delta:.4f} >= warn drop {warn_drop:.4f}"
                add_check(
                    metric,
                    "WARN",
                    candidate_val=c_val,
                    baseline_val=b_val,
                    delta=delta,
                    warn_threshold=-warn_drop,
                    fail_threshold=-fail_drop,
                    reason=msg,
                )
                warnings.append(msg)
            else:
                add_check(
                    metric,
                    "PASS",
                    candidate_val=c_val,
                    baseline_val=b_val,
                    delta=delta,
                    warn_threshold=-warn_drop,
                    fail_threshold=-fail_drop,
                    reason=f"{metric} delta {delta:+.4f}",
                )
    if missing_effort:
        warnings.append("MISSING_EFFORT_METRICS: " + ",".join(missing_effort))

    any_fail = any(ch["status"] == "FAIL" for ch in checks)
    if any_fail:
        raw_status = "fail" if cv["available"] else "missing"
    elif warnings:
        raw_status = "warn"
    else:
        raw_status = "pass"
    if effective_mode == "block":
        blocked = bool(any_fail)
        status = raw_status
    else:
        blocked = False
        status = "warn" if (any_fail or warnings) else "pass"
    return {
        "status": status,
        "raw_status": raw_status,
        "blocked": bool(blocked),
        "would_block": bool(any_fail),
        "enabled": True,
        "mode": effective_mode,
        "reasons": reasons,
        "warnings": warnings,
        "checks": checks,
        "metrics": cv,
        "baseline_metrics": bv if baseline is not None else None,
        "missing_metrics": list(cv["missing_metrics"]),
        "thresholds": thresholds,
    }


def initial_v32a_convergence_state(args: argparse.Namespace) -> dict[str, Any]:
    seg_lr, seg_min_frac = compute_segment_lr_params(
        args.base_lr, args.lr_min_frac, args.lr_floor, 0
    )
    dignity_mode = resolve_dignity_guard_mode_from_args(args)
    return {
        "base_lr": float(args.base_lr),
        "lr_min_frac": float(args.lr_min_frac),
        "lr_floor": float(args.lr_floor),
        "lr_decay_count": 0,
        "lr": float(seg_lr),
        "effective_lr_min_frac": float(seg_min_frac),
        "lr_decay_patience": int(args.lr_decay_patience),
        "stop_patience": int(args.stop_patience),
        "warmup_segments": int(args.warmup_segments),
        "white_guard_pct": float(args.white_guard_pct),
        "dignity_guard_mode": dignity_mode,
        "dignity_guard_enabled": dignity_mode != "off",
        "dignity_thresholds": dignity_thresholds_from_args(args),
        "neural_gate_mode": str(
            getattr(args, "neural_gate_mode", "warn") or "warn"
        ),
        "best_gold_win_pct": None,
        "best_gold_mean_ante": None,
        "best_segment": None,
        "best_checkpoint": None,
        "best_dignity_metrics": None,
        "dignity_blocked_candidates": [],
        "neural_gate_blocked_candidates": [],
        "no_improve_streak": 0,
        "status": "running",
        "segments_evaluated": 0,
        "warnings": [],
        "events": [],
    }


def advance_v32a_convergence(
    conv: dict[str, Any],
    *,
    seg_num: int,
    checkpoint_rel: str,
    gold_win_pct: float,
    gold_mean_ante: float,
    white_win_pct: float,
    improvement_eps: float = 0.0,
    dignity_metrics: dict[str, Any] | None = None,
    dignity_config: dict[str, Any] | None = None,
    steering_flags: list[str] | None = None,
    neural_gate_mode: str | None = None,
) -> dict[str, Any]:
    """Update v32a convergence state for one finished segment.

    Dignity guard mode semantics:
      * ``warn`` (default): evaluate thresholds/checks and record full telemetry
        plus ``DIGNITY_WARN`` warnings, but a win-rate-improving segment still
        promotes to BEST (never blocked by dignity alone);
      * ``block``: legacy hard block (FAIL/missing blocks promotion and records
        ``dignity_blocked_candidates`` + no_improve_streak);
      * ``off``: guard disabled (status ``disabled``), promotion unaffected.
    White guard, LR decay, and stop-patience logic are unchanged in all modes.
    """
    warmup = int(conv.get("warmup_segments", DEFAULT_WARMUP_SEGMENTS))
    white_guard = float(conv.get("white_guard_pct", DEFAULT_WHITE_GUARD_PCT))
    decay_patience = int(conv.get("lr_decay_patience", DEFAULT_LR_DECAY_PATIENCE))
    stop_patience = int(conv.get("stop_patience", DEFAULT_STOP_PATIENCE))
    base_lr = float(conv.get("base_lr", DEFAULT_BASE_LR))
    lr_min_frac = float(conv.get("lr_min_frac", DEFAULT_LR_MIN_FRAC))
    lr_floor = float(conv.get("lr_floor", DEFAULT_LR_FLOOR))
    guard_cfg = resolve_dignity_guard_config(conv, dignity_config)
    eff_neural_gate_mode = str(
        neural_gate_mode
        if neural_gate_mode is not None
        else conv.get("neural_gate_mode", "warn")
    ).strip().lower()
    if eff_neural_gate_mode not in NEURAL_GATE_MODES:
        raise ValueError(
            f"invalid neural_gate_mode {eff_neural_gate_mode!r}; expected one of "
            f"{', '.join(NEURAL_GATE_MODES)}"
        )
    seg_flags_list = [str(f) for f in (steering_flags or [])]
    neural_fail_flags = [
        f for f in seg_flags_list if f in NEURAL_GATE_BLOCK_FLAGS
    ]

    conv["segments_evaluated"] = int(conv.get("segments_evaluated", 0)) + 1
    events = conv.setdefault("events", [])
    warnings = conv.setdefault("warnings", [])

    if int(seg_num) <= warmup:
        events.append(
            {
                "segment": int(seg_num),
                "action": "warmup_deferred",
                "gold_win_pct": float(gold_win_pct),
                "white_win_pct": float(white_win_pct),
            }
        )
        warmup_metrics = _extract_guard_values(dignity_metrics)
        return {
            "warmup_deferred": True,
            "promoted_to_best": False,
            "white_blocked": False,
            "lr_decayed": False,
            "converged_stop": False,
            "dignity_blocked": False,
            "dignity_mode": str(guard_cfg["mode"]),
            "dignity_warned": False,
            "neural_gate_mode": eff_neural_gate_mode,
            "neural_gate_blocked": False,
            "neural_gate_warned": False,
            "neural_gate_fail_flags": [],
            "dignity_guard": {
                "status": "warmup_deferred",
                "raw_status": "warmup_deferred",
                "blocked": False,
                "would_block": False,
                "enabled": bool(guard_cfg["enabled"]),
                "mode": str(guard_cfg["mode"]),
                "reasons": [],
                "warnings": [],
                "checks": [],
                "metrics": warmup_metrics,
                "baseline_metrics": None,
                "missing_metrics": list(warmup_metrics.get("missing_metrics") or []),
                "thresholds": {
                    key: guard_cfg[key] for key in _DIGNITY_THRESHOLD_KEYS
                },
            },
        }

    white_blocked = float(white_win_pct) < white_guard
    best_win = conv.get("best_gold_win_pct")
    best_ante = conv.get("best_gold_mean_ante")
    win_improved = False
    if not white_blocked:
        if best_win is None or best_ante is None:
            win_improved = True
        else:
            win_f = float(gold_win_pct)
            ante_f = float(gold_mean_ante)
            if win_f > float(best_win) + improvement_eps or (
                abs(win_f - float(best_win)) <= improvement_eps
                and ante_f > float(best_ante) + improvement_eps
            ):
                win_improved = True

    baseline_metrics = conv.get("best_dignity_metrics")
    guard = evaluate_dignity_guard(
        dignity_metrics, baseline_metrics, config=guard_cfg
    )
    guard_mode = str(guard.get("mode") or guard_cfg["mode"])
    dignity_warned = bool(
        guard_mode == "warn" and guard.get("status") == "warn"
    )
    dignity_blocked = bool(win_improved and guard.get("blocked"))
    neural_gate_warned = bool(
        eff_neural_gate_mode == "warn" and neural_fail_flags
    )
    neural_gate_blocked = bool(
        win_improved and eff_neural_gate_mode == "block" and neural_fail_flags
    )
    improved = bool(win_improved and not dignity_blocked and not neural_gate_blocked)

    def _dignity_warn_message() -> str:
        details = list(guard.get("reasons") or []) + list(
            guard.get("warnings") or []
        )
        detail_txt = "; ".join(str(d) for d in details) or "threshold warning"
        return f"seg{seg_num}: DIGNITY_WARN (mode=warn: {detail_txt})"

    lr_decayed = False
    converged_stop = False
    if improved:
        conv["best_gold_win_pct"] = float(gold_win_pct)
        conv["best_gold_mean_ante"] = float(gold_mean_ante)
        conv["best_segment"] = int(seg_num)
        conv["best_checkpoint"] = str(checkpoint_rel)
        conv["best_dignity_metrics"] = guard.get("metrics")
        conv["no_improve_streak"] = 0
        if dignity_warned:
            warnings.append(_dignity_warn_message())
        elif guard.get("warnings"):
            warnings.append(
                f"seg{seg_num}: DIGNITY_GUARD_{str(guard.get('status')).upper()} "
                f"({'; '.join(guard['warnings'])})"
            )
        if neural_gate_warned:
            warnings.append(
                f"seg{seg_num}: NEURAL_GATE_WARN (mode=warn: "
                f"{','.join(neural_fail_flags)})"
            )
        events.append(
            {
                "segment": int(seg_num),
                "action": "new_best",
                "gold_win_pct": float(gold_win_pct),
                "gold_mean_ante": float(gold_mean_ante),
                "white_win_pct": float(white_win_pct),
                "dignity_guard_status": guard.get("status"),
                "dignity_guard_mode": guard_mode,
                "dignity_warning": dignity_warned,
            }
        )
    else:
        if dignity_blocked:
            reasons_txt = "; ".join(guard.get("reasons") or []) or "unspecified"
            warnings.append(
                f"seg{seg_num}: DIGNITY_BLOCKED ({reasons_txt})"
            )
            conv.setdefault("dignity_blocked_candidates", []).append(
                {
                    "segment": int(seg_num),
                    "status": guard.get("status"),
                    "mode": guard_mode,
                    "reasons": list(guard.get("reasons") or []),
                    "warnings": list(guard.get("warnings") or []),
                    "metrics": guard.get("metrics"),
                    "baseline_metrics": guard.get("baseline_metrics"),
                }
            )
            events.append(
                {
                    "segment": int(seg_num),
                    "action": "dignity_blocked",
                    "gold_win_pct": float(gold_win_pct),
                    "gold_mean_ante": float(gold_mean_ante),
                    "white_win_pct": float(white_win_pct),
                    "reasons": list(guard.get("reasons") or []),
                    "guard_status": guard.get("status"),
                    "guard_mode": guard_mode,
                }
            )
        elif dignity_warned:
            warnings.append(_dignity_warn_message())
        if neural_gate_blocked:
            warnings.append(
                f"seg{seg_num}: NEURAL_GATE_BLOCKED "
                f"({','.join(neural_fail_flags)})"
            )
            conv.setdefault("neural_gate_blocked_candidates", []).append(
                {
                    "segment": int(seg_num),
                    "mode": eff_neural_gate_mode,
                    "flags": list(neural_fail_flags),
                }
            )
            events.append(
                {
                    "segment": int(seg_num),
                    "action": "neural_gate_blocked",
                    "gold_win_pct": float(gold_win_pct),
                    "gold_mean_ante": float(gold_mean_ante),
                    "white_win_pct": float(white_win_pct),
                    "flags": list(neural_fail_flags),
                    "neural_gate_mode": eff_neural_gate_mode,
                }
            )
        elif neural_gate_warned:
            warnings.append(
                f"seg{seg_num}: NEURAL_GATE_WARN (mode=warn: "
                f"{','.join(neural_fail_flags)})"
            )
        streak = int(conv.get("no_improve_streak", 0)) + 1
        conv["no_improve_streak"] = streak
        if white_blocked:
            warnings.append(
                f"seg{seg_num}: WHITE_REGRESSION ({white_win_pct:.1f}% < {white_guard:.1f}%)"
            )
        if streak == decay_patience:
            old_lr, old_min_frac = compute_segment_lr_params(
                base_lr, lr_min_frac, lr_floor, int(conv.get("lr_decay_count", 0))
            )
            if old_lr > lr_floor or (old_lr * old_min_frac) > lr_floor + 1e-12:
                conv["lr_decay_count"] = int(conv.get("lr_decay_count", 0)) + 1
                new_lr, new_min_frac = compute_segment_lr_params(
                    base_lr, lr_min_frac, lr_floor, int(conv["lr_decay_count"])
                )
                conv["lr"] = float(new_lr)
                conv["effective_lr_min_frac"] = float(new_min_frac)
                lr_decayed = True
                events.append(
                    {
                        "segment": int(seg_num),
                        "action": "lr_decay",
                        "streak": streak,
                        "old_lr": old_lr,
                        "new_lr": new_lr,
                        "new_lr_min_frac": new_min_frac,
                    }
                )
        if streak >= stop_patience:
            conv["status"] = "converged_stop"
            converged_stop = True
            events.append(
                {
                    "segment": int(seg_num),
                    "action": "converged_stop",
                    "streak": streak,
                    "best_segment": conv.get("best_segment"),
                    "best_gold_win_pct": conv.get("best_gold_win_pct"),
                }
            )

    return {
        "warmup_deferred": False,
        "promoted_to_best": bool(improved),
        "white_blocked": bool(white_blocked),
        "lr_decayed": bool(lr_decayed),
        "converged_stop": bool(converged_stop),
        "dignity_blocked": bool(dignity_blocked),
        "dignity_mode": guard_mode,
        "dignity_warned": bool(dignity_warned),
        "dignity_guard": guard,
        "neural_gate_mode": eff_neural_gate_mode,
        "neural_gate_blocked": bool(neural_gate_blocked),
        "neural_gate_warned": bool(neural_gate_warned),
        "neural_gate_fail_flags": list(neural_fail_flags),
    }


def extract_gold_death_metrics(eval_gold_json: Path | str) -> dict[str, float]:
    """Compute death-ante percentages and Ante 7 -> win conversion from Gold-500 JSON."""
    p = Path(eval_gold_json)
    default = {
        "ante_1_3_death_pct": 0.0,
        "ante_4_5_death_pct": 0.0,
        "ante_6_7_death_pct": 0.0,
        "ante_7_to_win_pct": 0.0,
    }
    if not p.exists():
        return default
    raw = json.loads(p.read_text(encoding="utf-8"))
    student = (raw.get("results") or {}).get("student") or {}
    outcomes = student.get("outcomes") or []
    games = int(student.get("games", len(outcomes)) or 0)
    if games <= 0:
        return default

    a13 = 0
    a45 = 0
    a67 = 0
    reached_7 = 0
    wins_from_7 = 0
    if isinstance(outcomes, list) and outcomes:
        for row in outcomes:
            won = bool(row.get("won", False))
            ante = int(row.get("ante", 0) or 0)
            if won or ante >= 7:
                reached_7 += 1
                if won:
                    wins_from_7 += 1
            if not won:
                if ante <= 3:
                    a13 += 1
                elif ante <= 5:
                    a45 += 1
                else:
                    a67 += 1
    else:
        buckets = (
            ((student.get("failure_telemetry") or {}).get("death_breakdown") or {}).get(
                "death_ante_buckets"
            )
            or {}
        )
        a13 = int(buckets.get("ante_1_3", 0) or 0)
        a45 = int(buckets.get("ante_4_5", 0) or 0)
        a67 = int(buckets.get("ante_6_7", 0) or 0)
        wins_from_7 = int(student.get("wins", 0) or 0)
        reached_7 = wins_from_7 + a67

    return {
        "ante_1_3_death_pct": round(100.0 * a13 / games, 2),
        "ante_4_5_death_pct": round(100.0 * a45 / games, 2),
        "ante_6_7_death_pct": round(100.0 * a67 / games, 2),
        "ante_7_to_win_pct": round(
            (100.0 * wins_from_7 / reached_7) if reached_7 > 0 else 0.0, 2
        ),
    }


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(statistics.mean(values)), 6)


def parse_train_log_tail(
    train_log_path: Path | str, *, tail_cycles: int = 20
) -> dict[str, Any]:
    """Parse rolling tail-N cycle PPO metrics and error/non-finite counts from train log."""
    p = Path(train_log_path)
    out: dict[str, Any] = {
        "macro_ent": None,
        "sub_ent": None,
        "ptr_ent": None,
        "kl_beta": None,
        "trainer_lr": None,
        "kl_t1": None,
        "kl_t15": None,
        "approx_kl": None,
        "vf_loss": None,
        "pre_ev": None,
        "val_mean": None,
        "cycles_parsed": 0,
        "nonfinite_count": 0,
        "error_count": 0,
    }
    if not p.exists():
        return out
    text = p.read_text(encoding="utf-8", errors="replace")
    parsed: list[dict[str, float]] = []
    lrs: list[float] = []
    nonfinite = 0
    errors = 0
    for line in text.splitlines():
        if _ERROR_RE.search(line):
            errors += 1
        lr_match = _PPO_LR_RE.search(line)
        if lr_match:
            lrs.append(float(lr_match.group(1)))
        m = _PPO_LINE_RE.search(line)
        if m:
            beta = float(m.group(2))
            kl_t1 = float(m.group(7))
            kl_t15 = float(m.group(8))
            if beta <= 0.0:
                # Anchor KL loss is inactive at beta=0; legacy logs could still
                # print stale/un-normalized values. Keep steering health at zero.
                kl_t1 = 0.0
                kl_t15 = 0.0
            parsed.append(
                {
                    "beta": beta,
                    "pre_ev": float(m.group(3)),
                    "val_mean": float(m.group(4)),
                    "approx_kl": float(m.group(5)),
                    "vf_loss": float(m.group(6)),
                    "kl_t1": kl_t1,
                    "kl_t15": kl_t15,
                    "macro_ent": float(m.group(9)),
                    "ptr_ent": float(m.group(10)),
                    "sub_ent": float(m.group(11)),
                }
            )
            if _NONFINITE_RE.search(line):
                nonfinite += 1
        elif _NONFINITE_RE.search(line) and "nonfinite" in line.lower():
            nonfinite += 1
    out["cycles_parsed"] = len(parsed)
    out["nonfinite_count"] = nonfinite
    out["error_count"] = errors
    if lrs:
        out["trainer_lr"] = round(lrs[-1], 12)
    if not parsed:
        return out
    tail = parsed[-max(1, int(tail_cycles)) :]
    out["kl_beta"] = round(tail[-1]["beta"], 6)
    for key in (
        "macro_ent",
        "sub_ent",
        "ptr_ent",
        "kl_t1",
        "kl_t15",
        "approx_kl",
        "vf_loss",
        "pre_ev",
        "val_mean",
    ):
        out[key] = _mean_or_none([r[key] for r in tail])
    return out


def parse_steering_jsonl_metrics(
    steering_path: Path | str, *, tail_cycles: int = 20
) -> dict[str, float | None]:
    """Parse s_per_cycle, collect_elapsed_s, and tail staleness_kl from steering JSONL."""
    p = Path(steering_path)
    out: dict[str, Any] = {
        "s_per_cycle": None,
        "collect_elapsed_s": None,
        "staleness_kl": None,
        "fdr_ep_total": None,
        "fdr_wins_total": None,
        "fdr_win_rate_pct": None,
    }
    if not p.exists():
        return out
    rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    if not rows:
        return out
    # Isolate the latest run if the file was appended across restarts.
    start_idx = 0
    for i, r in enumerate(rows):
        if r.get("cycle") == 1:
            start_idx = i
    cur = rows[start_idx:]
    el = [float(r["elapsed_s"]) for r in cur if r.get("elapsed_s") is not None]
    if len(el) >= 2:
        diffs = [el[i] - el[i - 1] for i in range(1, len(el)) if el[i] >= el[i - 1]]
        if diffs:
            out["s_per_cycle"] = round(float(statistics.mean(diffs)), 3)
    cs = [
        float(r["collect_elapsed_s"])
        for r in cur
        if r.get("collect_elapsed_s") is not None
    ]
    if cs:
        out["collect_elapsed_s"] = round(float(statistics.mean(cs)), 3)
    tail = cur[-max(1, int(tail_cycles)) :]
    sk = [float(r["staleness_kl"]) for r in tail if r.get("staleness_kl") is not None]
    if sk:
        out["staleness_kl"] = round(float(statistics.mean(sk)), 6)
    fdr_rows = [r for r in cur if r.get("fdr_episodes_completed") is not None]
    if fdr_rows:
        f_ep = sum(int(r.get("fdr_episodes_completed", 0) or 0) for r in fdr_rows)
        f_w = sum(int(r.get("fdr_wins", 0) or 0) for r in fdr_rows)
        out["fdr_ep_total"] = int(f_ep)
        out["fdr_wins_total"] = int(f_w)
        out["fdr_win_rate_pct"] = round(100.0 * f_w / f_ep, 2) if f_ep > 0 else 0.0
    return out


def read_checkpoint_online_state(ckpt_path: Path | str | None) -> dict[str, Any]:
    """Read v32a-relevant `online_state` fields from a checkpoint (CPU-only, lazy torch).

    ``None`` or a missing optional checkpoint path returns ``{}``. Existing corrupt
    or malformed checkpoints fail fast instead of being silently treated as empty:
    checkpoints are loaded with ``weights_only=True`` and validated as mappings.
    """
    if ckpt_path is None:
        return {}
    p = Path(ckpt_path)
    if not p.exists():
        return {}
    try:
        import torch  # lazy so lightweight python3 tests run without torch
    except ImportError as exc:
        raise RuntimeError(
            f"torch is required to read checkpoint metadata: {p.name}"
        ) from exc
    try:
        payload = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"failed to safely load checkpoint {p.name}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(
            f"checkpoint {p.name}: top-level payload must be a dict, "
            f"got {type(payload).__name__}"
        )
    online_raw = payload.get("online_state")
    if online_raw is None:
        online: dict[str, Any] = {}
    elif isinstance(online_raw, dict):
        online = online_raw
    else:
        raise ValueError(
            f"checkpoint {p.name}: online_state must be a dict, "
            f"got {type(online_raw).__name__}"
        )
    last_raw = online.get("ppo_last_metrics")
    if last_raw is None:
        last_metrics: dict[str, Any] = {}
    elif isinstance(last_raw, dict):
        last_metrics = last_raw
    else:
        raise ValueError(
            f"checkpoint {p.name}: online_state.ppo_last_metrics must be a dict, "
            f"got {type(last_raw).__name__}"
        )
    config_raw = payload.get("config")
    if config_raw is not None and not isinstance(config_raw, dict):
        raise ValueError(
            f"checkpoint {p.name}: config must be a dict, "
            f"got {type(config_raw).__name__}"
        )
    ppo_cycle = online.get("ppo_cycle")
    if ppo_cycle is None:
        ppo_cycle = payload.get("global_cycle", payload.get("cycle"))
    return {
        "ppo_cycle": int(ppo_cycle) if ppo_cycle is not None else 0,
        "kl_kickstart_steps_done": int(online.get("kl_kickstart_steps_done", 0) or 0),
        "effective_shop_ent_mult": (
            float(online["effective_shop_ent_mult"])
            if online.get("effective_shop_ent_mult") is not None
            else None
        ),
        "shop_entropy": (
            float(last_metrics["shop_entropy"])
            if last_metrics.get("shop_entropy") is not None
            else None
        ),
        "pack_entropy": (
            float(last_metrics["pack_entropy"])
            if last_metrics.get("pack_entropy") is not None
            else None
        ),
        "pre_ev_blind": (
            float(last_metrics["pre_ev_blind"])
            if last_metrics.get("pre_ev_blind") is not None
            else None
        ),
        "pre_ev_shop": (
            float(last_metrics["pre_ev_shop"])
            if last_metrics.get("pre_ev_shop") is not None
            else None
        ),
        "pre_ev_blind_priv": (
            float(last_metrics["pre_ev_blind_priv"])
            if last_metrics.get("pre_ev_blind_priv") is not None
            else None
        ),
        "pre_ev_shop_priv": (
            float(last_metrics["pre_ev_shop_priv"])
            if last_metrics.get("pre_ev_shop_priv") is not None
            else None
        ),
        "pre_ev_blind_pub": (
            float(last_metrics["pre_ev_blind_pub"])
            if last_metrics.get("pre_ev_blind_pub") is not None
            else None
        ),
        "pre_ev_shop_pub": (
            float(last_metrics["pre_ev_shop_pub"])
            if last_metrics.get("pre_ev_shop_pub") is not None
            else None
        ),
        "skip_l2_ratios": (
            dict(last_metrics["skip_l2_ratios"])
            if isinstance(last_metrics.get("skip_l2_ratios"), dict)
            else None
        ),
        "module_update_ratios": (
            dict(last_metrics["module_update_ratios"])
            if isinstance(last_metrics.get("module_update_ratios"), dict)
            else None
        ),
        "new_feature_block_utilization": (
            dict(last_metrics["new_feature_block_utilization"])
            if isinstance(last_metrics.get("new_feature_block_utilization"), dict)
            else None
        ),
        "physics_summary_version": (
            int(payload["physics_summary_version"])
            if payload.get("physics_summary_version") is not None
            else (
                int((config_raw or {})["physics_summary_version"])
                if (config_raw or {}).get("physics_summary_version") is not None
                else None
            )
        ),
        "kl_anchor_checkpoint": online.get("kl_anchor_checkpoint"),
        "obs_version": payload.get("obs_version")
        or (config_raw or {}).get("obs_version"),
    }


def extract_gold_diag_metrics(eval_gold_json: Path | str | None) -> dict[str, Any]:
    """Read missed_oneshot_audit & repr_health metrics from Gold eval JSON."""
    out: dict[str, Any] = {
        "eval_games": None,
        "missed_oneshot_total": None,
        "missed_oneshot_macro_discard": None,
        "missed_oneshot_macro_sell_joker": None,
        "missed_oneshot_macro_other": None,
        "missed_oneshot_subset": None,
        "missed_oneshot_hl1_fatal": None,
        "combat_sell_joker_count": None,
        "combat_sell_joker_runs": None,
        "combat_sell_joker_breakdown": None,
        "sell_joker_by_phase": None,
        "macro_miss_share": None,
        "hl1_fatal_rate": None,
        "final_cls_e90": None,
        "policy_head_in_e90": None,
        "value_head_in_e90": None,
        "query_readout_e90": None,
        "query_readout_eff_rank_ctr": None,
        "cls_to_pool_ratio": None,
        "blind_shop_cos": None,
        "layer_eff_ranks": None,
        "layer_e90": None,
        "dormant_pct_per_layer": None,
        "dormant_pct_mean": None,
        "val_ece": None,
        "val_ece_pwin": None,
        "val_ece_pwin_g": None,
        "val_ece_pwin_game_weighted": None,
        "val_pwin_mean_pred": None,
        "val_pwin_mean_pred_game_weighted": None,
        "val_pwin_mean_target_game_weighted": None,
        "val_pwin_reliability": None,
        "val_pwin_reliability_game_weighted": None,
        "skip_l2_ratios": None,
        "token_truncation_total": None,
        "token_truncation_delta_total": None,
        "token_truncation_telemetry": None,
        "physics_summary_version": None,
        "counterfactual_tv": None,
        "neural_utilization_gate": None,
        "diagnostic_flags": None,
    }
    if eval_gold_json is None:
        return out
    p = Path(eval_gold_json)
    if not p.exists():
        return out
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        student = (payload.get("results") or {}).get("student") or {}
    except Exception:
        return out
    out["eval_games"] = student.get("games")
    moa = student.get("missed_oneshot_audit") or {}
    if moa:
        for k in (
            "missed_oneshot_total",
            "missed_oneshot_macro_discard",
            "missed_oneshot_macro_sell_joker",
            "missed_oneshot_macro_other",
            "missed_oneshot_subset",
            "missed_oneshot_hl1_fatal",
            "combat_sell_joker_count",
            "combat_sell_joker_runs",
            "combat_sell_joker_breakdown",
            "sell_joker_by_phase",
            "macro_miss_share",
            "hl1_fatal_rate",
        ):
            if k in moa:
                out[k] = moa[k]
    rh = student.get("repr_health") or {}
    if rh:
        out["final_cls_e90"] = rh.get("final_cls_e90")
        out["policy_head_in_e90"] = rh.get("policy_head_in_e90")
        out["value_head_in_e90"] = rh.get("value_head_in_e90")
        out["query_readout_e90"] = rh.get("query_readout_e90")
        out["query_readout_eff_rank_ctr"] = rh.get("query_readout_eff_rank_ctr")
        out["cls_to_pool_ratio"] = rh.get("cls_to_pool_ratio")
        out["blind_shop_cos"] = rh.get("blind_shop_cos")
        out["layer_eff_ranks"] = rh.get("layer_eff_ranks")
        out["layer_e90"] = rh.get("layer_e90")
        out["dormant_pct_per_layer"] = rh.get("dormant_pct_per_layer")
        out["dormant_pct_mean"] = rh.get("dormant_pct_mean")
        if rh.get("val_ece") is not None:
            out["val_ece"] = rh.get("val_ece")
        if rh.get("val_ece_pwin") is not None:
            out["val_ece_pwin"] = rh.get("val_ece_pwin")
        pwin_g = rh.get("val_ece_pwin_g")
        if pwin_g is None:
            pwin_g = rh.get("val_ece_pwin_game_weighted")
        if pwin_g is not None:
            out["val_ece_pwin_g"] = pwin_g
            out["val_ece_pwin_game_weighted"] = pwin_g
        for key in (
            "val_pwin_mean_pred",
            "val_pwin_mean_pred_game_weighted",
            "val_pwin_reliability",
            "val_pwin_reliability_game_weighted",
        ):
            if rh.get(key) is not None:
                out[key] = rh.get(key)
    if out["combat_sell_joker_count"] is None and student.get("combat_sell_joker_count") is not None:
        out["combat_sell_joker_count"] = student.get("combat_sell_joker_count")
    if out["val_ece"] is None and student.get("val_ece") is not None:
        out["val_ece"] = student.get("val_ece")
    if out["val_ece_pwin_g"] is None:
        pwin_g_student = student.get("val_ece_pwin_g")
        if pwin_g_student is None:
            pwin_g_student = student.get("val_ece_pwin_game_weighted")
        if pwin_g_student is not None:
            out["val_ece_pwin_g"] = pwin_g_student
            out["val_ece_pwin_game_weighted"] = pwin_g_student
    if out["val_ece_pwin"] is None and student.get("val_ece_pwin") is not None:
        out["val_ece_pwin"] = student.get("val_ece_pwin")
    if isinstance(student.get("skip_l2_ratios"), dict):
        out["skip_l2_ratios"] = dict(student["skip_l2_ratios"])
    elif isinstance(rh.get("skip_l2_ratios"), dict):
        out["skip_l2_ratios"] = dict(rh["skip_l2_ratios"])
    for key in (
        "token_truncation_total",
        "token_truncation_delta_total",
        "physics_summary_version",
        "val_pwin_mean_target_game_weighted",
    ):
        if student.get(key) is not None:
            out[key] = student.get(key)
    for key in (
        "token_truncation_telemetry",
        "counterfactual_tv",
        "neural_utilization_gate",
    ):
        if isinstance(student.get(key), dict):
            out[key] = dict(student[key])
    if isinstance(student.get("diagnostic_flags"), list):
        out["diagnostic_flags"] = [str(f) for f in student["diagnostic_flags"]]
    return out


def compute_steering_flags(
    seg_num: int,
    metrics: dict[str, Any],
    *,
    warmup_segments: int = DEFAULT_WARMUP_SEGMENTS,
    white_guard_pct: float = DEFAULT_WHITE_GUARD_PCT,
) -> list[str]:
    """Evaluate automated v32a/v33 steering early-warning flags."""
    flags: list[str] = []
    macro_ent = metrics.get("macro_ent")
    sub_ent = metrics.get("sub_ent")
    if (macro_ent is not None and float(macro_ent) < 0.20) or (
        sub_ent is not None and float(sub_ent) < 0.50
    ):
        flags.append("ENTROPY_COLLAPSE")
    shop_mult = metrics.get("effective_shop_ent_mult")
    if shop_mult is not None and float(shop_mult) >= 5.5:
        flags.append("SHOP_FLOOR_SATURATED")
    if int(seg_num) > int(warmup_segments):
        pre_ev = metrics.get("pre_ev")
        if pre_ev is not None and float(pre_ev) < 0.50:
            flags.append("CRITIC_STALL")
        kl_beta = metrics.get("kl_beta")
        if kl_beta is not None and float(kl_beta) > 0.0:
            flags.append("KL_LEAK_AFTER_WARMUP")
        white_pct = metrics.get("white_win_pct")
        if white_pct is not None and float(white_pct) < float(white_guard_pct):
            flags.append("WHITE_REGRESSION")
        a13_pct = metrics.get("ante_1_3_death_pct")
        if a13_pct is not None and float(a13_pct) > 55.0:
            flags.append("EARLY_DEATH_SPIKE")
    # v33 mandatory diagnostic flags (evaluation-time readout, oneshot, entropy).
    cls_e90 = metrics.get("final_cls_e90")
    cls_ratio = metrics.get("cls_to_pool_ratio")
    if (cls_e90 is not None and float(cls_e90) <= 16.0) or (
        cls_ratio is not None and math.isfinite(float(cls_ratio)) and float(cls_ratio) < 0.60
    ):
        flags.append("CLS_COLLAPSE")
    mo_total = metrics.get("missed_oneshot_total")
    mo_share = metrics.get("macro_miss_share")
    if (
        mo_total is not None
        and mo_share is not None
        and int(mo_total) >= 20
        and float(mo_share) >= 0.70
    ):
        flags.append("MACRO_MISS")
    hl1_fatal = metrics.get("missed_oneshot_hl1_fatal")
    if hl1_fatal is not None:
        games = int(metrics.get("eval_games") or 500)
        hl1_thresh = max(1, round(15.0 * float(max(1, games)) / 500.0))
        if int(hl1_fatal) >= hl1_thresh:
            flags.append("HL1_FATAL")
    if sub_ent is not None and 0.50 <= float(sub_ent) < 0.80:
        flags.append("SUB_ENT_LOW")
    if "shop_ent" in metrics:
        se = metrics.get("shop_ent")
        if se is None:
            flags.append("SHOP_ENT_NULL")
        else:
            try:
                if not math.isfinite(float(se)):
                    flags.append("SHOP_ENT_NULL")
            except Exception:
                flags.append("SHOP_ENT_NULL")
    dorm = metrics.get("dormant_pct_mean")
    if dorm is not None and math.isfinite(float(dorm)) and float(dorm) >= 0.20:
        flags.append("DORMANT_HIGH")
    mod_upd = metrics.get("module_update_ratios")
    if isinstance(mod_upd, dict):
        for grp in ("readout", "macro_head"):
            uv = mod_upd.get(grp)
            if uv is not None and math.isfinite(float(uv)) and float(uv) < 1e-5:
                flags.append("FREEZE_WARN")
                break
    # V41 neural utilization, counterfactual dye, truncation, and calibration flags.
    nug = metrics.get("neural_utilization_gate")
    if isinstance(nug, dict):
        for raw_flag in nug.get("flags") or []:
            fs = str(raw_flag)
            if fs in (
                "NEW_FEATURE_BLOCKS_DEAD",
                "NEW_FEATURE_BLOCKS_PARTIAL",
                "COUNTERFACTUAL_TV_ZERO",
                "CLS_COLLAPSE",
            ) and fs not in flags:
                flags.append(fs)
    nf_util = metrics.get("new_feature_block_utilization")
    if isinstance(nf_util, dict):
        nf_status = str(nf_util.get("status") or "").lower()
        if nf_status == "fail" and "NEW_FEATURE_BLOCKS_DEAD" not in flags:
            flags.append("NEW_FEATURE_BLOCKS_DEAD")
        elif nf_status == "warn" and "NEW_FEATURE_BLOCKS_PARTIAL" not in flags:
            flags.append("NEW_FEATURE_BLOCKS_PARTIAL")
    cf_tv = metrics.get("counterfactual_tv")
    if isinstance(cf_tv, dict):
        nf_tv = cf_tv.get("new_features")
        if nf_tv is not None:
            try:
                nf_tv_f = float(nf_tv)
                if (
                    (not math.isfinite(nf_tv_f) or nf_tv_f <= 0.0)
                    and "COUNTERFACTUAL_TV_ZERO" not in flags
                ):
                    flags.append("COUNTERFACTUAL_TV_ZERO")
            except (TypeError, ValueError):
                if "COUNTERFACTUAL_TV_ZERO" not in flags:
                    flags.append("COUNTERFACTUAL_TV_ZERO")
        psv = metrics.get("physics_summary_version")
        if psv is not None and int(psv) == 2 and "h3_slots" in cf_tv:
            h3_tv = cf_tv.get("h3_slots")
            try:
                h3_tv_f = float(h3_tv) if h3_tv is not None else float("nan")
            except (TypeError, ValueError):
                h3_tv_f = float("nan")
            if (
                (not math.isfinite(h3_tv_f) or h3_tv_f <= 0.0)
                and "H3_MASKED_UNEXPECTED" not in flags
            ):
                flags.append("H3_MASKED_UNEXPECTED")
    trunc_delta = metrics.get("token_truncation_delta_total")
    trunc_total = metrics.get("token_truncation_total")
    trunc_val = trunc_delta if trunc_delta is not None else trunc_total
    if trunc_val is not None:
        try:
            if int(trunc_val) > 0 and "TRUNCATION_SPIKE" not in flags:
                flags.append("TRUNCATION_SPIKE")
        except (TypeError, ValueError):
            pass
    pwin_ece = metrics.get("val_ece_pwin_g")
    if pwin_ece is None:
        pwin_ece = metrics.get("val_ece_pwin")
    if pwin_ece is not None:
        try:
            pwin_ece_f = float(pwin_ece)
            if (
                math.isfinite(pwin_ece_f)
                and pwin_ece_f > 0.08
                and "PWIN_ECE_HIGH" not in flags
            ):
                flags.append("PWIN_ECE_HIGH")
        except (TypeError, ValueError):
            pass
    if (
        any(f in flags for f in ("DORMANT_HIGH", "CLS_COLLAPSE", "FREEZE_WARN"))
        and "FAKE_CONVERGENCE" not in flags
    ):
        flags.append("FAKE_CONVERGENCE")
    return flags


def _fmt_num(val: Any, fmt: str = ".2f", default: str = "-") -> str:
    if val is None:
        return default
    try:
        return format(float(val), fmt)
    except Exception:
        return default


def write_steering_report_txt(report_path: Path | str, progress: dict[str, Any]) -> None:
    """Atomically write a human-readable ASCII steering diagnostics table."""
    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conv = progress.get("convergence") or {}
    lines: list[str] = [
        "=== v32a Convergence Steering Report ===",
        f"Status: {progress.get('status', 'unknown')}  Updated: {progress.get('updated', '-')}",
        (
            f"Best: seg={conv.get('best_segment') or '-'}  "
            f"Gold-500={_fmt_num(conv.get('best_gold_win_pct'), '.1f')}%  "
            f"Ante={_fmt_num(conv.get('best_gold_mean_ante'), '.3f')}  "
            f"Streak={conv.get('no_improve_streak', 0)}/{conv.get('stop_patience', 4)}  "
            f"LR={_fmt_num(conv.get('lr'), '.2e')} (decays={conv.get('lr_decay_count', 0)})"
        ),
        "",
        (
            "Seg | BEST | White% (Ante) | Gold%  (Ante) | D1-3% D4-5% D6-7% A7->W% "
            "| mEnt  sEnt  pEnt  shM  shopEnt packEnt | m1sM%  hl1F cSell clsE90 polE90 valE90 clsR  bsCos "
            "| dorm%  evB   evS   valECE valECEp | fdrEp fdrW% | beta    lr      kl1   "
            "preEV  vf     valM  | s/cyc  col_s | Flags | Dignity"
        ),
        "-" * 268,
    ]
    segs = progress.get("segments") or {}
    for seg_key in sorted(segs.keys(), key=lambda k: int(segs[k].get("segment", 0))):
        s = segs[seg_key]
        best_mark = "*" if s.get("promoted_to_best") else " "
        d = s.get("deaths") or {}
        h = s.get("health") or {}
        sp = s.get("speed") or {}
        flags = ",".join(s.get("steering_flags") or []) or "OK"
        dg = s.get("dignity_guard") or {}
        dg_status = str(dg.get("status") or "-")
        if (
            dg.get("blocked")
            or s.get("dignity_blocked")
            or dg.get("reasons")
            or dg.get("warnings")
        ):
            dg_status += "!"
        m1s_pct = (
            100.0 * float(h["macro_miss_share"])
            if h.get("macro_miss_share") is not None
            else None
        )
        dorm_pct = (
            100.0 * float(h["dormant_pct_mean"])
            if h.get("dormant_pct_mean") is not None
            else None
        )
        pwin_primary = h.get("val_ece_pwin_g")
        if pwin_primary is None:
            pwin_primary = h.get("val_ece_pwin_game_weighted")
        if pwin_primary is None:
            pwin_primary = h.get("val_ece_pwin")
        lines.append(
            f"{int(s.get('segment', 0)):>3d} |  {best_mark}   "
            f"| {_fmt_num(s.get('white_win_pct'), '5.1f')}% "
            f"({_fmt_num(s.get('white_mean_ante'), '4.2f')}) "
            f"| {_fmt_num(s.get('gold_win_pct'), '5.1f')}% "
            f"({_fmt_num(s.get('gold_mean_ante'), '4.2f')}) "
            f"| {_fmt_num(d.get('ante_1_3_death_pct'), '5.1f')} "
            f"{_fmt_num(d.get('ante_4_5_death_pct'), '5.1f')} "
            f"{_fmt_num(d.get('ante_6_7_death_pct'), '5.1f')} "
            f"{_fmt_num(d.get('ante_7_to_win_pct'), '6.1f')} "
            f"| {_fmt_num(h.get('macro_ent'), '4.2f')}  "
            f"{_fmt_num(h.get('sub_ent'), '4.2f')}  "
            f"{_fmt_num(h.get('ptr_ent'), '4.3f')} "
            f"{_fmt_num(h.get('effective_shop_ent_mult'), '4.2f')} "
            f"{_fmt_num(h.get('shop_ent'), '7.3f')} "
            f"{_fmt_num(h.get('pack_ent'), '7.3f')} "
            f"| {_fmt_num(m1s_pct, '5.1f')} "
            f"{_fmt_num(h.get('missed_oneshot_hl1_fatal'), '5.0f')} "
            f"{_fmt_num(h.get('combat_sell_joker_count'), '5.0f')} "
            f"{_fmt_num(h.get('final_cls_e90'), '6.0f')} "
            f"{_fmt_num(h.get('policy_head_in_e90'), '6.0f')} "
            f"{_fmt_num(h.get('value_head_in_e90'), '6.0f')} "
            f"{_fmt_num(h.get('cls_to_pool_ratio'), '5.2f')} "
            f"{_fmt_num(h.get('blind_shop_cos'), '5.3f')} "
            f"| {_fmt_num(dorm_pct, '5.1f')} "
            f"{_fmt_num(h.get('pre_ev_blind'), '5.3f')} "
            f"{_fmt_num(h.get('pre_ev_shop'), '5.3f')} "
            f"{_fmt_num(h.get('val_ece'), '6.4f')} "
            f"{_fmt_num(pwin_primary, '6.4f')} "
            f"| {_fmt_num(h.get('fdr_ep_total'), '5.0f')} "
            f"{_fmt_num(h.get('fdr_win_rate_pct'), '5.1f')} "
            f"| {_fmt_num(h.get('kl_beta'), '6.4f')} "
            f"{_fmt_num(h.get('trainer_lr'), '.2e')} "
            f"{_fmt_num(h.get('kl_t1'), '5.3f')} "
            f"{_fmt_num(h.get('pre_ev'), '6.3f')} "
            f"{_fmt_num(h.get('vf_loss'), '6.3f')} "
            f"{_fmt_num(h.get('val_mean'), '5.3f')} "
            f"| {_fmt_num(sp.get('s_per_cycle'), '6.2f')} "
            f"{_fmt_num(sp.get('collect_elapsed_s'), '5.2f')} "
            f"| {flags} | {dg_status}"
        )
    lines.append("")
    lines.append("=== Dignity Guard (BEST selection safety) ===")
    for seg_key in sorted(segs.keys(), key=lambda k: int(segs[k].get("segment", 0))):
        s = segs[seg_key]
        dg = s.get("dignity_guard") or {}
        if not dg:
            continue
        gm = dg.get("metrics") or {}
        em = gm.get("effort_means") or {}
        reasons_txt = "; ".join(dg.get("reasons") or []) or "-"
        warn_txt = "; ".join(dg.get("warnings") or []) or "-"
        lines.append(
            f"  seg{int(s.get('segment', 0)):>2d}: "
            f"status={dg.get('status', '-')} blocked={bool(dg.get('blocked'))} "
            f"mode={dg.get('mode', s.get('dignity_guard_mode', '-'))} "
            f"cSellRatio={_fmt_num(gm.get('csell_run_ratio'), '5.4f')} "
            f"cSellEv/g={_fmt_num(gm.get('csell_events_per_game'), '5.3f')} "
            f"jokerDrop={_fmt_num(em.get('joker_count_drop'), '5.3f')} "
            f"retained={_fmt_num(em.get('final_hand_effort_retained'), '5.3f')} "
            f"reasons=[{reasons_txt}] warnings=[{warn_txt}]"
        )
    blocked_cands = (conv.get("dignity_blocked_candidates") or [])
    if blocked_cands:
        items = []
        for item in blocked_cands:
            if not isinstance(item, dict):
                continue
            seg_i = item.get("segment", "?")
            rs = "; ".join(item.get("reasons") or []) or "unspecified"
            items.append(f"seg{seg_i}: {rs}")
        lines.append("  Blocked candidates: " + " | ".join(items))
    lines.append("")
    lines.append("=== Layer E90 & Module Update Ratios ===")
    for seg_key in sorted(segs.keys(), key=lambda k: int(segs[k].get("segment", 0))):
        s = segs[seg_key]
        h = s.get("health") or {}
        le = h.get("layer_e90")
        qro_e90 = h.get("query_readout_e90")
        mu = h.get("module_update_ratios") or {}
        mu_txt = " ".join(
            f"{k}={mu[k]:.2e}" for k in ("encoder", "readout", "macro_head", "subset_head", "value_head") if k in mu
        ) or "-"
        sk = h.get("skip_l2_ratios") or {}
        sk_txt = (
            " skip_l2=[" + " ".join(f"{k}={float(sk[k]):.4f}" for k in ("pol_combat", "pol_shop", "val_combat", "val_shop") if k in sk) + "]"
            if sk
            else ""
        )
        ev_d_txt = ""
        if h.get("pre_ev_blind_priv") is not None or h.get("pre_ev_blind_pub") is not None:
            bp = _fmt_num(h.get("pre_ev_blind_priv"), "5.3f").strip()
            sp_ = _fmt_num(h.get("pre_ev_shop_priv"), "5.3f").strip()
            bq = _fmt_num(h.get("pre_ev_blind_pub"), "5.3f").strip()
            sq = _fmt_num(h.get("pre_ev_shop_pub"), "5.3f").strip()
            ev_d_txt = f" ev_priv=[B={bp} S={sp_}] ev_pub=[B={bq} S={sq}]"
        le_label = (
            f"L0..L{len(le) - 1}_e90"
            if isinstance(le, (list, tuple)) and len(le) > 0
            else "L0..L3_e90"
        )
        lines.append(
            f"  seg{int(s.get('segment', 0)):>2d}: {le_label}={le} "
            f"qro_e90={qro_e90} mod_upd=[{mu_txt}]{sk_txt}{ev_d_txt}"
        )
    lines.append("")
    lines.append("=== Neural Utilization Gate & V41 Diagnostics ===")
    for seg_key in sorted(segs.keys(), key=lambda k: int(segs[k].get("segment", 0))):
        s = segs[seg_key]
        h = s.get("health") or {}
        nug = h.get("neural_utilization_gate") or {}
        cf = h.get("counterfactual_tv") or {}
        nf_u = h.get("new_feature_block_utilization") or {}
        psv = h.get("physics_summary_version")
        trunc_v = h.get("token_truncation_delta_total")
        if trunc_v is None:
            trunc_v = h.get("token_truncation_total")
        gate_st = str(nug.get("status") or "-")
        nf_st = str(nf_u.get("status") or "-")
        cf_nf = _fmt_num(cf.get("new_features"), ".4f")
        cf_h3 = _fmt_num(cf.get("h3_slots"), ".4f")
        ng_mode = s.get("neural_gate_mode", conv.get("neural_gate_mode", "warn"))
        ng_blk = bool(s.get("neural_gate_blocked", False))
        flags_txt = ",".join(s.get("steering_flags") or []) or "OK"
        lines.append(
            f"  seg{int(s.get('segment', 0)):>2d}: "
            f"gate={gate_st}[{ng_mode}] blocked={ng_blk} "
            f"psv={psv if psv is not None else '-'} "
            f"nfUtil={nf_st} cfTV_nf={cf_nf} cfTV_h3={cf_h3} "
            f"trunc={trunc_v if trunc_v is not None else '-'} "
            f"flags=[{flags_txt}]"
        )
    lines.append("")
    atomic_write_text(target, "\n".join(lines), use_mkstemp=False, fsync_dir=False)


_PRESET_HANDLED_KEYS: frozenset[str] = frozenset(
    {
        "device",
        "obs_version",
        "deck",
        "policy_head_mode",
        "enable_subset_scorer",
        "reward_mode",
        "stake_mixture",
        "seed_prefix",
        "lr",
        "kl_beta0",
        "gamma",
        "gae_lambda",
        "shop_ent_mult",
        "play_score_prior_init",
        "n_envs",
        "rollout_steps",
        "minibatch_size",
        "n_epochs",
        "target_kl",
        "cycles",
        "ppo_total_cycles",
        "post_eval_interval",
        "critic_mode",
        "critic_num_bins",
        "critic_sigma_ratio",
        "shop_ent_target",
        "ema_decay",
        "init_from_ema",
        "torch_threads",
        "n_threads",
        "async_ring_buffer",
        "stop_on_win",
        "preset",
        "weight_decay",
    }
)

# Converge CLI dest -> train preset key mapping (explicit CLI overrides preset).
_PRESET_TO_CONVERGE_DEST: tuple[tuple[str, str], ...] = (
    ("obs_version", "obs_version"),
    ("deck", "deck"),
    ("stake_mix", "stake_mixture"),
    ("seed_prefix", "seed_prefix"),
    ("critic_mode", "critic_mode"),
    ("critic_num_bins", "critic_num_bins"),
    ("critic_sigma_ratio", "critic_sigma_ratio"),
    ("kl_beta0", "kl_beta0"),
    ("play_score_prior_init", "play_score_prior_init"),
    ("shop_ent_target", "shop_ent_target"),
    ("shop_ent_mult", "shop_ent_mult"),
    ("n_envs", "n_envs"),
    ("rollout_steps", "rollout_steps"),
    ("minibatch_size", "minibatch_size"),
    ("n_epochs", "n_epochs"),
    ("gamma", "gamma"),
    ("gae_lambda", "gae_lambda"),
    ("target_kl", "target_kl"),
    ("cycles_per_segment", "cycles"),
    ("ppo_total_cycles", "ppo_total_cycles"),
    ("base_lr", "lr"),
    ("device", "device"),
    ("ema_decay", "ema_decay"),
    ("torch_threads", "torch_threads"),
    ("n_threads", "n_threads"),
    ("async_prefetch_mode", "async_prefetch_mode"),
    ("public_baseline_source", "public_baseline_source"),
    ("weight_decay", "weight_decay"),
    ("physics_summary_version", "physics_summary_version"),
    ("v42_readout_mode", "v42_readout_mode"),
    ("use_v42_layer_fused_pma", "use_v42_layer_fused_pma"),
    ("v42_pma_pol_queries", "v42_pma_pol_queries"),
    ("v42_pma_val_queries", "v42_pma_val_queries"),
    ("v43_val_l3_grad_scale", "v43_val_l3_grad_scale"),
    ("use_v43_phase_routed_pma", "use_v43_phase_routed_pma"),
    ("use_v43_combat_macro_gate", "use_v43_combat_macro_gate"),
    ("use_deck_stake_film", "use_deck_stake_film"),
    ("num_layers", "num_layers"),
    ("d_model", "d_model"),
    ("nhead", "nhead"),
    ("dim_feedforward", "dim_feedforward"),
    ("checkpoint_schema_version", "checkpoint_schema_version"),
)

_TRAIN_PARSER_CACHE: argparse.ArgumentParser | None = None


def _load_train_parser() -> argparse.ArgumentParser:
    """Lazily load train_token_ppo.build_parser for preset key/flag validation."""
    global _TRAIN_PARSER_CACHE
    if _TRAIN_PARSER_CACHE is not None:
        return _TRAIN_PARSER_CACHE
    path = ROOT / "scripts" / "train_token_ppo.py"
    try:
        spec = importlib.util.spec_from_file_location(
            "_v32a_train_parser_mod", path
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("could not create module spec")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        parser = module.build_parser()
    except Exception as exc:
        raise ValueError(
            f"unable to load train_token_ppo parser for --preset validation: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    _TRAIN_PARSER_CACHE = parser
    return parser


def _validate_extra_train_flag_tokens(
    parser: argparse.ArgumentParser, tokens: list[str]
) -> None:
    known_options = {
        str(opt)
        for action in parser._actions  # noqa: SLF001 - argparse inspection
        for opt in action.option_strings
    }
    for raw in tokens:
        tok = str(raw)
        if not tok.startswith("--"):
            continue
        name = tok.split("=", 1)[0]
        if name not in known_options:
            raise ValueError(
                f"unsupported --extra-train-flag option for train_token_ppo: {name!r}"
            )


def resolve_converge_preset_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    argv: list[str] | None,
    *,
    torch_module: Any | None = None,
    physical_cores: int | None = None,
) -> argparse.Namespace:
    """Resolve ``--preset`` onto converge args (explicit CLI flags win)."""
    preset_name = getattr(args, "preset", None)
    explicit = cli_presets.explicit_dest_set(parser, argv)
    extra_tokens = [str(x) for x in (getattr(args, "extra_train_flag", None) or [])]
    if preset_name and str(preset_name) != "legacy":
        preset = cli_presets.get_preset(
            cli_presets.TRAIN_SCRIPT,
            str(preset_name),
            torch_module=torch_module,
            physical_cores=physical_cores,
        )
        train_parser = _load_train_parser()
        cli_presets.validate_preset_keys(
            cli_presets.TRAIN_SCRIPT, str(preset_name), preset, train_parser
        )
        for dest, key in _PRESET_TO_CONVERGE_DEST:
            if key in preset and dest not in explicit:
                setattr(args, dest, preset[key])
        if "device" not in explicit:
            args.device = str(preset.get("device", args.device)) if preset.get("device") else args.device
        # Direct-train parity for train defaults that converge historically
        # overrode with legacy values.
        if "kl_anchor_checkpoint" not in explicit:
            args.kl_anchor_checkpoint = (
                str(preset["kl_anchor_checkpoint"])
                if preset.get("kl_anchor_checkpoint") is not None
                else None
            )
        if "kl_kickstart_steps" not in explicit:
            args.kl_kickstart_steps = int(preset.get("kl_kickstart_steps", 0) or 0)
        if "lr_min_frac" not in explicit:
            args.lr_min_frac = float(preset.get("lr_min_frac", 1.0) or 1.0)
        if "lr_floor" not in explicit:
            base_lr = float(args.base_lr)
            if base_lr <= 0.0 or not math.isfinite(base_lr):
                raise ValueError(f"preset lr must be finite and > 0, got {args.base_lr!r}")
            args.lr_floor = min(DEFAULT_LR_FLOOR, base_lr * 0.15)
        if "start_checkpoint_use_ema" not in explicit:
            args.start_checkpoint_use_ema = bool(preset.get("init_from_ema", False))
        if "use_ema_eval" not in explicit:
            args.use_ema_eval = bool(
                preset.get("init_from_ema", False)
                or float(preset.get("ema_decay", 0.0) or 0.0) > 0.0
            )
        preset_extra = cli_presets.preset_to_cli_flags(
            train_parser,
            preset,
            skip_dests=_PRESET_HANDLED_KEYS,
        )
        if extra_tokens:
            _validate_extra_train_flag_tokens(train_parser, extra_tokens)
        args._resolved_preset = dict(preset)
        args._resolved_preset_name = str(preset_name)
        args._preset_extra_train_flags = list(preset_extra)
        args._explicit_dests = frozenset(explicit)
    else:
        if extra_tokens:
            train_parser = _load_train_parser()
            _validate_extra_train_flag_tokens(train_parser, extra_tokens)
        args._resolved_preset = {}
        args._resolved_preset_name = str(preset_name) if preset_name else None
        args._preset_extra_train_flags = []
        args._explicit_dests = frozenset(explicit)
    return args


def validate_weight_decay_arg(args: argparse.Namespace) -> float | None:
    """Fail fast on invalid opt-in ``--weight-decay`` values."""
    raw = getattr(args, "weight_decay", None)
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"--weight-decay must be finite and >= 0, got {raw!r}")
    wd = float(raw)
    if not math.isfinite(wd) or wd < 0.0:
        raise ValueError(f"--weight-decay must be finite and >= 0, got {raw!r}")
    return wd


def validate_l2_init_coef_arg(args: argparse.Namespace) -> float | None:
    """Fail fast on invalid opt-in ``--l2-init-coef`` values."""
    raw = getattr(args, "l2_init_coef", None)
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"--l2-init-coef must be finite and >= 0, got {raw!r}")
    coef = float(raw)
    if not math.isfinite(coef) or coef < 0.0:
        raise ValueError(f"--l2-init-coef must be finite and >= 0, got {raw!r}")
    return coef


def validate_readout_cov_coef_arg(args: argparse.Namespace) -> float | None:
    """Fail fast on invalid opt-in ``--readout-cov-coef`` values."""
    raw = getattr(args, "readout_cov_coef", None)
    if raw is None:
        return None
    if isinstance(raw, bool) or not math.isfinite(float(raw)) or float(raw) < 0.0:
        raise ValueError(f"--readout-cov-coef must be finite and >= 0, got {raw!r}")
    return float(raw)


def parse_converge_args(
    argv: list[str] | None = None,
    *,
    parser: argparse.ArgumentParser | None = None,
    torch_module: Any | None = None,
    physical_cores: int | None = None,
) -> argparse.Namespace:
    """Parse converge argv and resolve optional train preset defaults."""
    actual_parser = parser or build_parser()
    argv_list = list(sys.argv[1:] if argv is None else argv)
    args = actual_parser.parse_args(argv_list)
    if getattr(args, "dignity_guard_mode", None) is None:
        finalize_dignity_guard_args(actual_parser, args)
    validate_weight_decay_arg(args)
    validate_l2_init_coef_arg(args)
    validate_readout_cov_coef_arg(args)
    resolved = resolve_converge_preset_args(
        actual_parser,
        args,
        argv_list,
        torch_module=torch_module,
        physical_cores=physical_cores,
    )
    validate_weight_decay_arg(resolved)
    validate_l2_init_coef_arg(resolved)
    validate_readout_cov_coef_arg(resolved)
    return resolved


def _dedupe_cli_flags(tokens: list[str]) -> list[str]:
    """Deduplicate long ``--flag`` tokens keeping the last (highest-priority) value."""
    groups: list[tuple[str | None, list[str]]] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = str(tokens[i])
        if tok.startswith("--"):
            if "=" in tok:
                key = tok.split("=", 1)[0]
                groups.append((key, [tok]))
                i += 1
            elif i + 1 < n and not str(tokens[i + 1]).startswith("--"):
                groups.append((tok, [tok, str(tokens[i + 1])]))
                i += 2
            else:
                groups.append((tok, [tok]))
                i += 1
        else:
            groups.append((None, [tok]))
            i += 1
    last_idx: dict[str, int] = {}
    for idx, (key, _vals) in enumerate(groups):
        if key is not None:
            last_idx[key] = idx
    out: list[str] = []
    for idx, (key, vals) in enumerate(groups):
        if key is None or last_idx[key] == idx:
            out.extend(vals)
    return out


def resolve_v42_sp_lambdas(args: argparse.Namespace) -> dict[str, float]:
    """Resolve effective V42 asymmetric S&P lambdas, honoring extra-train-flag overrides."""
    flag_map: dict[str, str] = {
        "--v42-sp-l0-2-lambda": "l0_2_lambda",
        "--v42-sp-l3-val-lambda": "l3_val_lambda",
        "--v42-sp-pol-lambda": "pol_lambda",
    }
    resolved: dict[str, float] = {
        "l0_2_lambda": float(getattr(args, "v42_sp_l0_2_lambda", 1.0)),
        "l3_val_lambda": float(getattr(args, "v42_sp_l3_val_lambda", 0.75)),
        "pol_lambda": float(getattr(args, "v42_sp_pol_lambda", 0.95)),
    }
    tokens: list[str] = []
    tokens.extend(str(x) for x in (getattr(args, "_preset_extra_train_flags", None) or []))
    tokens.extend(str(x) for x in (getattr(args, "extra_train_flag", None) or []))
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        key_found: str | None = None
        val_raw: str | None = None
        if "=" in tok:
            head, tail = tok.split("=", 1)
            if head in flag_map:
                key_found = flag_map[head]
                val_raw = tail
        elif tok in flag_map and i + 1 < len(tokens):
            key_found = flag_map[tok]
            val_raw = tokens[i + 1]
            i += 1
        if key_found is not None and val_raw is not None:
            resolved[key_found] = float(val_raw)
        i += 1
    return resolved


def _extra_v32a_train_flags(args: argparse.Namespace) -> list[str]:
    flags = [
        "--critic-mode",
        str(args.critic_mode),
        "--critic-num-bins",
        str(int(args.critic_num_bins)),
        "--critic-sigma-ratio",
        repr(float(args.critic_sigma_ratio)),
        "--kl-kickstart-steps",
        str(int(args.kl_kickstart_steps)),
        "--shop-ent-target",
        repr(float(args.shop_ent_target)),
        "--shop-ent-lr",
        repr(float(args.shop_ent_lr)),
        "--shop-ent-mult-max",
        repr(float(args.shop_ent_mult_max)),
    ]
    if getattr(args, "kl_anchor_checkpoint", None) not in (None, ""):
        flags.extend(["--kl-anchor-checkpoint", str(args.kl_anchor_checkpoint)])
    if float(getattr(args, "ema_decay", 0.0) or 0.0) > 0.0:
        flags.extend(["--ema-decay", repr(float(args.ema_decay))])
    flags.extend(str(x) for x in getattr(args, "_preset_extra_train_flags", []) or [])
    async_prefetch_mode = getattr(args, "async_prefetch_mode", None)
    if async_prefetch_mode not in (None, ""):
        flags.extend(["--async-prefetch-mode", str(async_prefetch_mode)])
    public_baseline_source = getattr(args, "public_baseline_source", None)
    if public_baseline_source not in (None, ""):
        flags.extend(["--public-baseline-source", str(public_baseline_source)])
    weight_decay = validate_weight_decay_arg(args)
    if weight_decay is not None:
        flags.extend(["--weight-decay", repr(float(weight_decay))])
    l2_init_coef = validate_l2_init_coef_arg(args)
    if l2_init_coef is not None and l2_init_coef > 0.0:
        flags.extend(["--l2-init-coef", repr(float(l2_init_coef))])
    readout_cov_coef = validate_readout_cov_coef_arg(args)
    if readout_cov_coef is not None and readout_cov_coef > 0.0:
        flags.extend(["--readout-cov-coef", repr(float(readout_cov_coef))])
    run_foresight_coef = getattr(args, "run_foresight_coef", None)
    if run_foresight_coef is not None and float(run_foresight_coef) > 0.0:
        flags.extend(["--run-foresight-coef", repr(float(run_foresight_coef))])
    run_foresight_grad = getattr(args, "run_foresight_trunk_grad_scale", None)
    if run_foresight_grad is not None:
        flags.extend(["--run-foresight-trunk-grad-scale", repr(float(run_foresight_grad))])
    if bool(getattr(args, "pwin_game_weighted", False)):
        flags.append("--pwin-game-weighted")
    tb_log_dir = getattr(args, "tb_log_dir", None)
    if tb_log_dir not in (None, ""):
        flags.extend(["--tb-log-dir", str(tb_log_dir)])
    anchor_ckpt = getattr(args, "l2_init_anchor_checkpoint", None)
    if anchor_ckpt not in (None, ""):
        flags.extend(["--l2-init-anchor-checkpoint", str(anchor_ckpt)])
    flags.extend(str(x) for x in (args.extra_train_flag or []))
    return _dedupe_cli_flags(flags)


def build_v32a_segment_spec(
    args: argparse.Namespace,
    *,
    seg_num: int,
    lr: float,
    lr_min_frac: float,
    segments_dir: Path,
    v42_apply_asymmetric_sp: bool = False,
) -> SegmentSpec:
    prefix = str(args.artifact_prefix)
    segments_dir.mkdir(parents=True, exist_ok=True)
    if seg_num == int(args.start_segment):
        ckpt_in = Path(args.start_checkpoint)
        if not ckpt_in.is_absolute():
            ckpt_in = ROOT / ckpt_in
    else:
        ckpt_in = segments_dir / f"{prefix}_seg{seg_num - 1}.pt"
    eval_stem = f"eval_{prefix}_seg{seg_num}"
    online = read_checkpoint_online_state(ckpt_in)
    resolved_preset = getattr(args, "_resolved_preset", {}) or {}
    policy_head_mode = str(
        resolved_preset.get("policy_head_mode", DEFAULT_POLICY_HEAD_MODE)
    )
    reward_mode = str(resolved_preset.get("reward_mode", DEFAULT_REWARD_MODE))
    enable_subset_scorer = bool(
        resolved_preset.get("enable_subset_scorer", True)
    )
    async_ring_buffer = bool(resolved_preset.get("async_ring_buffer", True))
    return SegmentSpec(
        segment_index=int(seg_num),
        checkpoint_in=ckpt_in,
        checkpoint_out=segments_dir / f"{prefix}_seg{seg_num}.pt",
        summary_out=segments_dir / f"{prefix}_seg{seg_num}.summary.json",
        steering_out=segments_dir / f"{prefix}_seg{seg_num}.steering.jsonl",
        train_log=segments_dir / f"{prefix}_seg{seg_num}.log",
        eval_white_out=segments_dir / f"{eval_stem}_white100.json",
        eval_white_log=segments_dir / f"{eval_stem}_white100.log",
        eval_gold_out=segments_dir / f"{eval_stem}_gold500.json",
        eval_gold_log=segments_dir / f"{eval_stem}_gold500.log",
        cycles=int(args.cycles_per_segment),
        ppo_total_cycles=int(args.ppo_total_cycles),
        lr=float(lr),
        lr_min_frac=float(lr_min_frac),
        reward_mode=reward_mode,
        stake_mix=str(args.stake_mix),
        obs_version=str(args.obs_version),
        deck=str(args.deck),
        back=args.back,
        policy_head_mode=policy_head_mode,
        enable_subset_scorer=enable_subset_scorer,
        optimize_order=False,
        async_ring_buffer=async_ring_buffer,
        auto_hw=True,
        seed_prefix=str(args.seed_prefix),
        reward_config=str(args.reward_config),
        n_envs=int(args.n_envs),
        rollout_steps=int(args.rollout_steps),
        minibatch_size=int(args.minibatch_size),
        n_epochs=int(args.n_epochs),
        target_kl=float(args.target_kl),
        shop_ent_mult=float(args.shop_ent_mult),
        kl_beta0=float(args.kl_beta0),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        reset_online_state=False,
        play_score_prior_init=float(args.play_score_prior_init),
        resume_partial=False,
        allow_v9_to_v10_warmstart=bool(
            getattr(args, "allow_v9_to_v10_warmstart", False)
        ),
        allow_v9_to_v11_warmstart=bool(
            getattr(args, "allow_v9_to_v11_warmstart", False)
        ),
        allow_v10_to_v11_warmstart=bool(
            getattr(args, "allow_v10_to_v11_warmstart", False)
        ),
        use_v41_cls_readout=bool(getattr(args, "use_v41_cls_readout", False)),
        v41_cls_readout_init_std=getattr(args, "v41_cls_readout_init_std", None),
        use_v41_new_feature_adapter=bool(
            getattr(args, "use_v41_new_feature_adapter", False)
        ),
        v41_new_feature_init_std=getattr(args, "v41_new_feature_init_std", None),
        v42_readout_mode=getattr(args, "v42_readout_mode", None),
        v42_readout_gate_init=getattr(args, "v42_readout_gate_init", None),
        use_v42_decoupled_readout=bool(
            getattr(args, "v42_decoupled_readout", False)
        ),
        use_v42_layer_fused_pma=bool(
            getattr(args, "use_v42_layer_fused_pma", False)
        ),
        v42_pma_pol_queries=(
            int(getattr(args, "v42_pma_pol_queries", 4))
            if getattr(args, "use_v42_layer_fused_pma", False)
            else None
        ),
        v42_pma_val_queries=(
            int(getattr(args, "v42_pma_val_queries", 4))
            if getattr(args, "use_v42_layer_fused_pma", False)
            else None
        ),
        v43_val_l3_grad_scale=getattr(args, "v43_val_l3_grad_scale", None),
        use_v43_phase_routed_pma=bool(
            getattr(args, "use_v43_phase_routed_pma", False)
        ),
        use_v43_combat_macro_gate=bool(
            getattr(args, "use_v43_combat_macro_gate", False)
        ),
        use_deck_stake_film=bool(getattr(args, "use_deck_stake_film", False)),
        reinit_v42_readout=(
            bool(getattr(args, "reinit_v42_readout", False))
            and int(seg_num) == int(args.start_segment)
        ),
        v42_backbone_lr_mult=getattr(args, "v42_backbone_lr_mult", None),
        v42_head_lr_mult=getattr(args, "v42_head_lr_mult", None),
        v42_gate_lr=getattr(args, "v42_gate_lr", None),
        v42_apply_asymmetric_sp=bool(v42_apply_asymmetric_sp),
        v42_sp_l0_2_lambda=(
            float(getattr(args, "v42_sp_l0_2_lambda", 1.0))
            if v42_apply_asymmetric_sp
            else None
        ),
        v42_sp_l3_val_lambda=(
            float(getattr(args, "v42_sp_l3_val_lambda", 0.75))
            if v42_apply_asymmetric_sp
            else None
        ),
        v42_sp_pol_lambda=(
            float(getattr(args, "v42_sp_pol_lambda", 0.95))
            if v42_apply_asymmetric_sp
            else None
        ),
        v42_sp_seed=(
            int(getattr(args, "v42_sp_seed", 0))
            if v42_apply_asymmetric_sp
            else None
        ),
        deck_mixture=getattr(args, "deck_mixture", None),
        fdr_weighted_selection=bool(
            getattr(args, "fdr_weighted_selection", False)
        ),
        physics_summary_version=getattr(args, "physics_summary_version", None),
        device=args.device,
        torch_threads=(
            int(args.torch_threads) if getattr(args, "torch_threads", None) is not None else None
        ),
        n_threads=(
            int(args.n_threads) if getattr(args, "n_threads", None) is not None else None
        ),
        eval_device=str(args.eval_device),
        eval_n_slots=int(args.eval_n_slots),
        eval_n_threads=int(args.eval_n_threads),
        eval_torch_threads=int(args.eval_torch_threads),
        segment_start_global_cycle=int(online.get("ppo_cycle", 0) or 0),
        extra_train_flags=_extra_v32a_train_flags(args)
        + (
            ["--init-from-ema"]
            if (
                bool(getattr(args, "start_checkpoint_use_ema", False))
                and seg_num == int(args.start_segment)
            )
            else []
        )
        + (
            ["--reset-exit-schedule"]
            if (
                bool(getattr(args, "reset_exit_schedule_on_start", False))
                and seg_num == int(args.start_segment)
            )
            else []
        ),
        extra_eval_flags=(
            ["--use-ema-eval"] if bool(getattr(args, "use_ema_eval", False)) else []
        ),
    )


def _new_progress(args: argparse.Namespace) -> dict[str, Any]:
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    return {
        "schema_version": 1,
        "experiment": "v32a_converge",
        "status": "running",
        "created": now,
        "updated": now,
        "start_segment": int(args.start_segment),
        "end_segment": int(args.end_segment),
        "next_segment": int(args.start_segment),
        "segments": {},
        "convergence": initial_v32a_convergence_state(args),
    }


def _load_or_init_progress(args: argparse.Namespace, progress_path: Path) -> dict[str, Any]:
    if progress_path.exists():
        data = json.loads(progress_path.read_text(encoding="utf-8"))
        data.setdefault("segments", {})
        conv = data.setdefault("convergence", initial_v32a_convergence_state(args))
        explicit = set(getattr(args, "_explicit_dests", ()) or ())
        for key, cast in (
            ("base_lr", float),
            ("lr_min_frac", float),
            ("lr_floor", float),
            ("lr_decay_patience", int),
            ("stop_patience", int),
            ("warmup_segments", int),
            ("white_guard_pct", float),
        ):
            if key in explicit:
                conv[key] = cast(getattr(args, key))
        if (
            "stop_patience" in explicit
            and conv.get("status") == "converged_stop"
            and int(conv.get("stop_patience", 0)) > int(conv.get("no_improve_streak", 0))
        ):
            conv["status"] = "running"
            data["status"] = "running"
        return data
    data = _new_progress(args)
    atomic_write_json(progress_path, data)
    return data


def _collect_segment_diagnostics(
    seg_spec: SegmentSpec,
    *,
    white_summary: dict[str, Any],
    gold_summary: dict[str, Any],
    warmup_segments: int,
    white_guard_pct: float,
) -> dict[str, Any]:
    deaths = extract_gold_death_metrics(seg_spec.eval_gold_out)
    diag = extract_gold_diag_metrics(seg_spec.eval_gold_out)
    log_tail = parse_train_log_tail(seg_spec.train_log, tail_cycles=20)
    steer_m = parse_steering_jsonl_metrics(seg_spec.steering_out, tail_cycles=20)
    online = read_checkpoint_online_state(seg_spec.checkpoint_out)
    health = {
        "macro_ent": log_tail["macro_ent"],
        "sub_ent": log_tail["sub_ent"],
        "ptr_ent": log_tail["ptr_ent"],
        "shop_ent": online.get("shop_entropy"),
        "pack_ent": online.get("pack_entropy"),
        "pre_ev_blind": online.get("pre_ev_blind"),
        "pre_ev_shop": online.get("pre_ev_shop"),
        "pre_ev_blind_priv": online.get("pre_ev_blind_priv"),
        "pre_ev_shop_priv": online.get("pre_ev_shop_priv"),
        "pre_ev_blind_pub": online.get("pre_ev_blind_pub"),
        "pre_ev_shop_pub": online.get("pre_ev_shop_pub"),
        "skip_l2_ratios": online.get("skip_l2_ratios"),
        "module_update_ratios": online.get("module_update_ratios"),
        "new_feature_block_utilization": online.get("new_feature_block_utilization"),
        "physics_summary_version": online.get("physics_summary_version"),
        "effective_shop_ent_mult": online.get("effective_shop_ent_mult"),
        "kl_kickstart_steps_done": online.get("kl_kickstart_steps_done"),
        "kl_beta": log_tail["kl_beta"],
        "trainer_lr": log_tail["trainer_lr"],
        "kl_t1": log_tail["kl_t1"],
        "kl_t15": log_tail["kl_t15"],
        "approx_kl": log_tail["approx_kl"],
        "staleness_kl": steer_m["staleness_kl"],
        "fdr_ep_total": steer_m["fdr_ep_total"],
        "fdr_wins_total": steer_m["fdr_wins_total"],
        "fdr_win_rate_pct": steer_m["fdr_win_rate_pct"],
        "vf_loss": log_tail["vf_loss"],
        "pre_ev": log_tail["pre_ev"],
        "val_mean": log_tail["val_mean"],
        **diag,
    }
    speed = {
        "s_per_cycle": steer_m["s_per_cycle"],
        "collect_elapsed_s": steer_m["collect_elapsed_s"],
        "nonfinite_count": int(log_tail["nonfinite_count"])
        + int(white_summary.get("nan_count", 0) or 0)
        + int(white_summary.get("inf_count", 0) or 0)
        + int(gold_summary.get("nan_count", 0) or 0)
        + int(gold_summary.get("inf_count", 0) or 0),
        "error_count": int(log_tail["error_count"]),
        "refused_actions": int(white_summary.get("refused_actions", 0) or 0)
        + int(gold_summary.get("refused_actions", 0) or 0),
        "softlocks": int(white_summary.get("softlocks", 0) or 0)
        + int(gold_summary.get("softlocks", 0) or 0),
    }
    flag_inputs = {
        **health,
        "white_win_pct": white_summary.get("win_rate_pct"),
        "ante_1_3_death_pct": deaths["ante_1_3_death_pct"],
    }
    flags = compute_steering_flags(
        seg_spec.segment_index,
        flag_inputs,
        warmup_segments=warmup_segments,
        white_guard_pct=white_guard_pct,
    )
    return {
        "deaths": deaths,
        "health": health,
        "speed": speed,
        "steering_flags": flags,
    }


def _log(msg: str) -> None:
    print(f"[v32a {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_driver(
    args: argparse.Namespace,
    *,
    progress_path: Path,
    report_path: Path,
    segments_dir: Path,
    train_fn: Callable[..., dict[str, Any]] | None = None,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    log = log_fn or _log
    train_fn = train_fn or run_train_segment
    eval_fn = eval_fn or ensure_eval
    progress = _load_or_init_progress(args, progress_path)
    deadline = parse_cutoff_time(getattr(args, "cutoff_time", None))

    while True:
        conv = progress["convergence"]
        if conv.get("status") == "converged_stop":
            progress["status"] = "converged_stop"
            break
        seg_num = int(progress.get("next_segment", args.start_segment))
        if seg_num > int(args.end_segment):
            progress["status"] = "completed"
            break
        if deadline is not None and time.time() >= deadline:
            progress["status"] = "stopped_cutoff"
            break

        seg_lr, seg_min_frac = compute_segment_lr_params(
            float(conv.get("base_lr", args.base_lr)),
            float(conv.get("lr_min_frac", args.lr_min_frac)),
            float(conv.get("lr_floor", args.lr_floor)),
            int(conv.get("lr_decay_count", 0)),
        )
        conv["lr"] = seg_lr
        conv["effective_lr_min_frac"] = seg_min_frac

        sp_mode = str(getattr(args, "v42_sp_mode", "off") or "off")
        sp_history = list(progress.get("v42_sp_history") or [])
        trigger_sp, sp_reason = should_trigger_v42_asymmetric_sp(
            sp_mode,
            seg_num=seg_num,
            start_segment=int(args.start_segment),
            segments_history=progress.get("segments") or {},
            sp_history=sp_history,
            cooldown=int(getattr(args, "v42_sp_cooldown", 4)),
        )
        if trigger_sp:
            log(
                f"[v42-sp] triggering asymmetric S&P at seg{seg_num} "
                f"mode={sp_mode} reason={sp_reason}"
            )
        seg_spec = build_v32a_segment_spec(
            args,
            seg_num=seg_num,
            lr=seg_lr,
            lr_min_frac=seg_min_frac,
            segments_dir=segments_dir,
            v42_apply_asymmetric_sp=trigger_sp,
        )
        if seg_spec.checkpoint_in is not None and not seg_spec.checkpoint_in.exists():
            raise FileNotFoundError(
                f"missing input checkpoint for seg{seg_num}: "
                f"{rel_path(seg_spec.checkpoint_in, ROOT)}"
            )

        log(
            f"=== seg{seg_num}/{args.end_segment} lr={seg_lr:.2e} "
            f"min_frac={seg_min_frac:.3f} from={rel_path(seg_spec.checkpoint_in or '', ROOT)} ==="
        )
        remaining = None if deadline is None else max(1.0, deadline - time.time())
        try:
            train_res = train_fn(seg_spec, root=ROOT, log=log, timeout=remaining)
        except CommandTimeoutError as exc:
            progress["status"] = "stopped_cutoff"
            progress["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            log(f"cutoff timeout during seg{seg_num}: {exc}")
            atomic_write_json(progress_path, progress)
            write_steering_report_txt(report_path, progress)
            break

        white_summary = eval_fn(
            seg_spec, which="white", root=ROOT, log=log, timeout=None
        )
        gold_summary = eval_fn(
            seg_spec, which="gold", root=ROOT, log=log, timeout=None
        )
        if "win_rate_pct" not in white_summary and seg_spec.eval_white_out.exists():
            white_summary = summary_from_eval_json(seg_spec.eval_white_out)
        if "win_rate_pct" not in gold_summary and seg_spec.eval_gold_out.exists():
            gold_summary = summary_from_eval_json(seg_spec.eval_gold_out)

        white_pct = float(white_summary.get("win_rate_pct", 0.0) or 0.0)
        white_ante = float(white_summary.get("mean_ante", 0.0) or 0.0)
        gold_pct = float(gold_summary.get("win_rate_pct", 0.0) or 0.0)
        gold_ante = float(gold_summary.get("mean_ante", 0.0) or 0.0)

        diag = _collect_segment_diagnostics(
            seg_spec,
            white_summary=white_summary,
            gold_summary=gold_summary,
            warmup_segments=int(args.warmup_segments),
            white_guard_pct=float(args.white_guard_pct),
        )
        dignity_metrics = extract_dignity_metrics(
            seg_spec.eval_gold_out, gold_summary=gold_summary
        )
        decision = advance_v32a_convergence(
            conv,
            seg_num=seg_num,
            checkpoint_rel=rel_path(seg_spec.checkpoint_out, ROOT),
            gold_win_pct=gold_pct,
            gold_mean_ante=gold_ante,
            white_win_pct=white_pct,
            dignity_metrics=dignity_metrics,
            dignity_config=_dignity_guard_config_from_args(args),
            steering_flags=diag.get("steering_flags"),
            neural_gate_mode=str(getattr(args, "neural_gate_mode", "warn") or "warn"),
        )
        dg = decision.get("dignity_guard") or {}
        if dg.get("mode") == "warn" and dg.get("status") == "warn":
            seg_flags = list(diag.get("steering_flags") or [])
            if "DIGNITY_WARN" not in seg_flags:
                seg_flags.append("DIGNITY_WARN")
            diag["steering_flags"] = seg_flags

        progress.setdefault("segments", {})[f"seg{seg_num}"] = {
            "segment": seg_num,
            "checkpoint_in": rel_path(seg_spec.checkpoint_in or "", ROOT),
            "checkpoint": rel_path(seg_spec.checkpoint_out, ROOT),
            "lr": seg_lr,
            "lr_min_frac": seg_min_frac,
            "white_win_pct": white_pct,
            "white_mean_ante": white_ante,
            "gold_win_pct": gold_pct,
            "gold_mean_ante": gold_ante,
            "promoted_to_best": bool(decision["promoted_to_best"]),
            "warmup_deferred": bool(decision["warmup_deferred"]),
            "white_blocked": bool(decision["white_blocked"]),
            "dignity_blocked": bool(decision.get("dignity_blocked", False)),
            "dignity_guard_mode": dg.get("mode", decision.get("dignity_mode")),
            "dignity_warned": bool(decision.get("dignity_warned", False)),
            "dignity_metrics": dignity_metrics,
            "dignity_guard": dg,
            "neural_gate_mode": decision.get("neural_gate_mode", "warn"),
            "neural_gate_blocked": bool(decision.get("neural_gate_blocked", False)),
            "neural_gate_warned": bool(decision.get("neural_gate_warned", False)),
            "neural_gate_fail_flags": list(decision.get("neural_gate_fail_flags") or []),
            **diag,
            "complete": True,
        }
        eval_cleanup = cleanup_segment_boundary(
            os.getpid(), tracked_child_pids=[], device="cpu"
        )
        res_info = train_res.get("resource") if isinstance(train_res, dict) else None
        record_segment_resource_progress(
            progress,
            segment_key=f"seg{seg_num}",
            resource=res_info,
            cleanup=eval_cleanup,
        )
        tb_dir_eval = getattr(args, "tb_log_dir", None)
        if tb_dir_eval not in (None, ""):
            eval_tb = LightweightTBLogger(tb_dir_eval)
            try:
                eval_tb.log_scalars(
                    {
                        "eval/gold_500_wr": gold_pct,
                        "eval/white_100_wr": white_pct,
                        "eval/cls_e90": diag.get("cls_e90"),
                        "eval/pol_e90": diag.get("pol_e90"),
                        "eval/query_readout_e90": diag.get("query_readout_e90"),
                        "eval/val_ece_pwin_g": diag.get("val_ece_pwin_g"),
                    },
                    step=seg_num,
                )
            finally:
                eval_tb.close()
        if trigger_sp:
            sp_lambdas = resolve_v42_sp_lambdas(args)
            sp_entry = {
                "segment": int(seg_num),
                "mode": sp_mode,
                "reason": sp_reason,
                "l0_2_lambda": float(sp_lambdas["l0_2_lambda"]),
                "l3_val_lambda": float(sp_lambdas["l3_val_lambda"]),
                "pol_lambda": float(sp_lambdas["pol_lambda"]),
                "seed": int(getattr(args, "v42_sp_seed", 0)),
            }
            progress.setdefault("v42_sp_history", []).append(sp_entry)
            progress["segments"][f"seg{seg_num}"]["v42_asymmetric_sp_triggered"] = True
            progress["segments"][f"seg{seg_num}"]["v42_asymmetric_sp_reason"] = sp_reason
        progress["next_segment"] = seg_num + 1
        progress["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_json(progress_path, progress)
        write_steering_report_txt(report_path, progress)
        log(
            f"seg{seg_num} done: White={white_pct:.1f}% ({white_ante:.2f}) "
            f"Gold={gold_pct:.1f}% ({gold_ante:.2f}) "
            f"best={decision['promoted_to_best']} "
            f"dignity={(dg.get('status', '-'))}"
            f"[{(dg.get('mode', '-'))}] "
            f"flags={diag['steering_flags'] or ['OK']}"
        )

    progress["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(progress_path, progress)
    write_steering_report_txt(report_path, progress)
    return progress


def build_parser() -> argparse.ArgumentParser:
    p = _ConvergeArgumentParser(
        description="v32a local auto-convergence driver (Seg 2..10)"
    )
    p.add_argument("--start-segment", type=int, default=DEFAULT_START_SEGMENT)
    p.add_argument("--end-segment", type=int, default=DEFAULT_END_SEGMENT)
    p.add_argument("--start-checkpoint", default=DEFAULT_START_CHECKPOINT)
    p.add_argument("--artifact-prefix", default=DEFAULT_ARTIFACT_PREFIX)
    p.add_argument("--segments-dir", default=DEFAULT_SEGMENTS_DIR)
    p.add_argument("--progress-out", default=DEFAULT_PROGRESS_OUT)
    p.add_argument("--steering-report-out", default=DEFAULT_STEERING_REPORT_OUT)

    p.add_argument(
        "--obs-version",
        choices=OBS_VERSION_CHOICES,
        default=DEFAULT_OBS_VERSION,
    )
    p.add_argument("--deck", default=DEFAULT_DECK)
    p.add_argument("--back", default=None)
    p.add_argument("--reward-config", default=DEFAULT_REWARD_CONFIG)
    p.add_argument("--stake-mix", default=DEFAULT_STAKE_MIX)
    p.add_argument("--seed-prefix", default=DEFAULT_SEED_PREFIX)

    p.add_argument("--critic-mode", default=DEFAULT_CRITIC_MODE)
    p.add_argument("--critic-num-bins", type=int, default=DEFAULT_CRITIC_NUM_BINS)
    p.add_argument("--critic-sigma-ratio", type=float, default=DEFAULT_CRITIC_SIGMA_RATIO)
    p.add_argument("--kl-anchor-checkpoint", default=DEFAULT_KL_ANCHOR_CHECKPOINT)
    p.add_argument("--kl-beta0", type=float, default=DEFAULT_KL_BETA0)
    p.add_argument("--kl-kickstart-steps", type=int, default=DEFAULT_KL_KICKSTART_STEPS)
    p.add_argument("--play-score-prior-init", type=float, default=DEFAULT_PLAY_SCORE_PRIOR_INIT)
    p.add_argument("--allow-v9-to-v10-warmstart", action="store_true")
    p.add_argument("--allow-v9-to-v11-warmstart", action="store_true")
    p.add_argument("--allow-v10-to-v11-warmstart", action="store_true")
    p.add_argument("--use-v41-cls-readout", action="store_true", default=False)
    p.add_argument("--v41-cls-readout-init-std", type=float, default=None)
    p.add_argument("--use-v41-new-feature-adapter", action="store_true", default=False)
    p.add_argument("--v41-new-feature-init-std", type=float, default=None)
    p.add_argument(
        "--v42-readout-mode",
        type=str,
        choices=("legacy", "replace", "direct_pool_replace", "balance_gate"),
        default=None,
    )
    p.add_argument("--v42-readout-gate-init", type=float, default=None)
    p.add_argument("--v42-decoupled-readout", action="store_true", default=False)
    p.add_argument("--use-v42-layer-fused-pma", action="store_true", default=False)
    p.add_argument("--v42-pma-pol-queries", type=int, default=4)
    p.add_argument("--v42-pma-val-queries", type=int, default=4)
    p.add_argument("--v43-val-l3-grad-scale", type=float, default=None)
    p.add_argument("--use-v43-phase-routed-pma", action="store_true", default=False)
    p.add_argument("--use-v43-combat-macro-gate", action="store_true", default=False)
    p.add_argument("--use-deck-stake-film", action="store_true", default=False)
    p.add_argument("--reinit-v42-readout", action="store_true", default=False)
    p.add_argument("--v42-backbone-lr-mult", type=float, default=None)
    p.add_argument("--v42-head-lr-mult", type=float, default=None)
    p.add_argument("--v42-gate-lr", type=float, default=None)
    p.add_argument("--v42-sp-mode", choices=V42_SP_MODES, default="off")
    p.add_argument("--v42-sp-l0-2-lambda", type=float, default=1.0)
    p.add_argument("--v42-sp-l3-val-lambda", type=float, default=0.75)
    p.add_argument("--v42-sp-pol-lambda", type=float, default=0.95)
    p.add_argument("--v42-sp-cooldown", type=int, default=4)
    p.add_argument("--v42-sp-seed", type=int, default=0)
    p.add_argument("--deck-mixture", type=str, default=None)
    p.add_argument("--fdr-weighted-selection", action="store_true", default=False)
    p.add_argument(
        "--physics-summary-version",
        type=int,
        choices=[1, 2],
        default=None,
    )
    p.add_argument(
        "--neural-gate-mode",
        choices=NEURAL_GATE_MODES,
        default="warn",
        help=(
            "Neural utilization gate mode for BEST selection (default: warn). "
            "warn=record warnings/flags without blocking promotion; "
            "block=block promotion post-warmup on FAIL flags "
            "(NEW_FEATURE_BLOCKS_DEAD, COUNTERFACTUAL_TV_ZERO, "
            "H3_MASKED_UNEXPECTED, CLS_COLLAPSE, DORMANT_HIGH, FREEZE_WARN); "
            "off=disable gate enforcement."
        ),
    )
    p.add_argument("--shop-ent-target", type=float, default=DEFAULT_SHOP_ENT_TARGET)
    p.add_argument("--shop-ent-mult", type=float, default=DEFAULT_SHOP_ENT_MULT)
    p.add_argument("--shop-ent-lr", type=float, default=DEFAULT_SHOP_ENT_LR)
    p.add_argument("--shop-ent-mult-max", type=float, default=DEFAULT_SHOP_ENT_MULT_MAX)

    p.add_argument("--n-envs", type=int, default=DEFAULT_N_ENVS)
    p.add_argument("--rollout-steps", type=int, default=DEFAULT_ROLLOUT_STEPS)
    p.add_argument("--minibatch-size", type=int, default=DEFAULT_MINIBATCH_SIZE)
    p.add_argument("--n-epochs", type=int, default=DEFAULT_N_EPOCHS)
    p.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    p.add_argument("--gae-lambda", type=float, default=DEFAULT_GAE_LAMBDA)
    p.add_argument("--target-kl", type=float, default=DEFAULT_TARGET_KL)
    p.add_argument("--cycles-per-segment", type=int, default=DEFAULT_CYCLES_PER_SEGMENT)
    p.add_argument("--ppo-total-cycles", type=int, default=DEFAULT_PPO_TOTAL_CYCLES)

    p.add_argument("--base-lr", type=float, default=DEFAULT_BASE_LR)
    p.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help=(
            "Opt-in AdamW weight decay forwarded to train_token_ppo "
            "(default unset = legacy 0.0)."
        ),
    )
    p.add_argument(
        "--l2-init-coef",
        type=float,
        default=None,
        help=(
            "Opt-in decoupled L2-Init anchor coefficient forwarded to train_token_ppo "
            "(default unset = 0.0 OFF)."
        ),
    )
    p.add_argument("--readout-cov-coef", type=float, default=None, help="Opt-in VICReg readout covariance penalty coef (default unset = 0.0 OFF).")
    p.add_argument(
        "--run-foresight-coef",
        "--katago-aux-coef",  # DEPRECATED alias (24h Phase B compat)
        type=float, default=None, help="Opt-in standalone RunForesightHead loss coef forwarded to train_token_ppo (default unset = 0.0 OFF).")
    p.add_argument(
        "--run-foresight-trunk-grad-scale",
        "--katago-aux-trunk-grad-scale",  # DEPRECATED alias (24h Phase B compat)
        type=float, default=None, help="Gradient scale into trunk from RunForesightHead forwarded to train_token_ppo.")
    p.add_argument("--pwin-game-weighted", action="store_true", help="Forward --pwin-game-weighted to train_token_ppo.")
    p.add_argument("--tb-log-dir", type=str, default=None, help="Opt-in TensorBoard/JSONL log dir forwarded to train_token_ppo.")
    p.add_argument(
        "--l2-init-anchor-checkpoint",
        type=str,
        default=None,
        help=(
            "Optional fixed-origin checkpoint path forwarded to train_token_ppo "
            "for decoupled L2-Init."
        ),
    )
    p.add_argument("--lr-min-frac", type=float, default=DEFAULT_LR_MIN_FRAC)
    p.add_argument("--lr-floor", type=float, default=DEFAULT_LR_FLOOR)
    p.add_argument("--lr-decay-patience", type=int, default=DEFAULT_LR_DECAY_PATIENCE)
    p.add_argument("--stop-patience", type=int, default=DEFAULT_STOP_PATIENCE)
    p.add_argument("--warmup-segments", type=int, default=DEFAULT_WARMUP_SEGMENTS)
    p.add_argument("--white-guard-pct", type=float, default=DEFAULT_WHITE_GUARD_PCT)
    p.add_argument(
        "--dignity-guard-mode",
        choices=DIGNITY_GUARD_MODES,
        default=None,
        help=(
            "Dignity guard mode for BEST selection (default: warn). "
            "warn=evaluate + record full telemetry/DIGNITY_WARN but never block "
            "promotion; block=legacy hard safety line; off=disable checks. "
            "Explicit mismatched legacy flags are rejected."
        ),
    )
    p.add_argument(
        "--dignity-guard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Legacy alias: --dignity-guard maps to --dignity-guard-mode block; "
            "--no-dignity-guard maps to --dignity-guard-mode off. Effective "
            "default when neither is given is warn."
        ),
    )
    p.add_argument(
        "--dignity-effort-warn-drop",
        type=float,
        default=DEFAULT_DIGNITY_EFFORT_WARN_DROP,
    )
    p.add_argument(
        "--dignity-effort-fail-drop",
        type=float,
        default=DEFAULT_DIGNITY_EFFORT_FAIL_DROP,
    )
    p.add_argument(
        "--dignity-joker-drop-warn-delta",
        type=float,
        default=DEFAULT_DIGNITY_JOKER_DROP_WARN_DELTA,
    )
    p.add_argument(
        "--dignity-joker-drop-fail-delta",
        type=float,
        default=DEFAULT_DIGNITY_JOKER_DROP_FAIL_DELTA,
    )
    p.add_argument(
        "--dignity-csell-warn-delta",
        type=float,
        default=DEFAULT_DIGNITY_CSELL_WARN_DELTA,
    )
    p.add_argument(
        "--dignity-csell-fail-delta",
        type=float,
        default=DEFAULT_DIGNITY_CSELL_FAIL_DELTA,
    )
    p.add_argument(
        "--dignity-csell-run-ratio-cap",
        type=float,
        default=DEFAULT_DIGNITY_CSELL_RUN_RATIO_CAP,
    )
    p.add_argument(
        "--dignity-csell-events-per-game-cap",
        type=float,
        default=DEFAULT_DIGNITY_CSELL_EVENTS_PER_GAME_CAP,
    )
    p.add_argument(
        "--dignity-joker-drop-cap",
        type=float,
        default=DEFAULT_DIGNITY_JOKER_DROP_CAP,
    )

    p.add_argument("--device", default=None)
    p.add_argument("--torch-threads", type=int, default=None)
    p.add_argument("--n-threads", type=int, default=None)
    p.add_argument("--eval-device", default="cpu")
    p.add_argument("--eval-n-slots", type=int, default=64)
    p.add_argument("--eval-n-threads", type=int, default=16)
    p.add_argument("--eval-torch-threads", type=int, default=2)
    p.add_argument("--cutoff-time", default=None)
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--use-ema-eval", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--start-checkpoint-use-ema",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p.add_argument("--reset-exit-schedule-on-start", action="store_true", default=False)
    p.add_argument(
        "--async-prefetch-mode",
        choices=["lag0", "lag1"],
        default=None,
        help=(
            "Pass-through for train_token_ppo --async-prefetch-mode "
            "(default: unset/train default)."
        ),
    )
    p.add_argument(
        "--public-baseline-source",
        choices=["collector", "learner"],
        default=None,
        help=(
            "Pass-through for train_token_ppo --public-baseline-source "
            "(default: unset/train default)."
        ),
    )
    p.add_argument("--extra-train-flag", action="append", default=[])
    p.add_argument(
        "--preset",
        choices=cli_presets.TRAIN_PRESET_NAMES,
        default=None,
        help="Named train preset propagated to child train/eval commands.",
    )
    p.add_argument("--dry-run", action="store_true")
    return p


def _print_dry_run(args: argparse.Namespace, segments_dir: Path) -> None:
    ckpt_in = Path(args.start_checkpoint)
    if not ckpt_in.is_absolute():
        ckpt_in = ROOT / ckpt_in
    online = read_checkpoint_online_state(ckpt_in)
    seg_lr, seg_min_frac = compute_segment_lr_params(
        args.base_lr, args.lr_min_frac, args.lr_floor, 0
    )
    print(f"[dry-run] range=seg{args.start_segment}..seg{args.end_segment} "
          f"cycles/seg={args.cycles_per_segment} ppo_total_cycles={args.ppo_total_cycles}")
    print(f"[dry-run] start_checkpoint={rel_path(ckpt_in, ROOT)} exists={ckpt_in.exists()}")
    print(f"[dry-run] online_state_preview={json.dumps(online, sort_keys=True)}")
    d_cfg = _dignity_guard_config_from_args(args)
    print(
        f"[dry-run] lr_policy: base={args.base_lr:.2e} min_frac={args.lr_min_frac} "
        f"floor={args.lr_floor:.2e} decay_patience={args.lr_decay_patience} "
        f"stop_patience={args.stop_patience} warmup_segments={args.warmup_segments} "
        f"white_guard={args.white_guard_pct}%"
    )
    print(
        f"[dry-run] dignity_guard_mode={d_cfg['mode']} "
        f"dignity_guard={bool(d_cfg['enabled'])} "
        f"csell_run_ratio_cap={d_cfg['csell_run_ratio_cap']:.3f} "
        f"csell_events_per_game_cap={d_cfg['csell_events_per_game_cap']:.3f} "
        f"joker_drop_cap={d_cfg['joker_drop_cap']:.3f} "
        f"effort_fail_drop={d_cfg['effort_fail_drop']:.3f} "
        f"joker_drop_fail_delta={d_cfg['joker_drop_fail_delta']:.3f} "
        f"csell_fail_delta={d_cfg['csell_fail_delta']:.3f}"
    )
    for seg_num in range(
        int(args.start_segment),
        min(int(args.end_segment), int(args.start_segment) + 1) + 1,
    ):
        spec = build_v32a_segment_spec(
            args,
            seg_num=seg_num,
            lr=seg_lr,
            lr_min_frac=seg_min_frac,
            segments_dir=segments_dir,
        )
        train_cmd = " ".join(build_train_cmd(spec, root=ROOT))
        white_cmd = " ".join(build_eval_cmd(spec, which="white", root=ROOT))
        gold_cmd = " ".join(build_eval_cmd(spec, which="gold", root=ROOT))
        print(f"[dry-run] seg{seg_num} train: {train_cmd}")
        print(f"[dry-run] seg{seg_num} white: {white_cmd}")
        print(f"[dry-run] seg{seg_num} gold:  {gold_cmd}")


def main(argv: list[str] | None = None) -> int:
    args = parse_converge_args(argv)
    if args.end_segment < args.start_segment:
        raise ValueError("--end-segment must be >= --start-segment")
    segments_dir = Path(args.segments_dir)
    if not segments_dir.is_absolute():
        segments_dir = ROOT / segments_dir
    progress_path = Path(args.progress_out)
    if not progress_path.is_absolute():
        progress_path = ROOT / progress_path
    report_path = Path(args.steering_report_out)
    if not report_path.is_absolute():
        report_path = ROOT / report_path

    if args.dry_run:
        _print_dry_run(args, segments_dir)
        return 0

    run_driver(
        args,
        progress_path=progress_path,
        report_path=report_path,
        segments_dir=segments_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
