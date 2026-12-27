#!/usr/bin/env python3
"""CPU-only two-checkpoint comparison scorecard.

Runs two pointer_v1 checkpoints over the same seed range and reports:
  - Wins / N, mean Ante, D1-3 death ratio
  - cSell (combat panic-sell) events and run ratio
  - four postmortem physical effort metrics (mean / median / <0.5 ratio):
    final_blind_score_ratio, final_hand_effort_current,
    final_hand_effort_retained, joker_count_drop

Sealed holdout seed prefixes (SEALED_HOLDOUT*, GOLD_HOLDOUT*) are rejected using
the same guard as review.postmortem.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from balatro_fsd._native import NativeEvalArena  # noqa: E402
from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker  # noqa: E402
from balatro_fsd.review.postmortem import validate_postmortem_seed  # noqa: E402
from balatro_fsd.training.checkpoint import (  # noqa: E402
    checkpoint_obs_version,
    load_token_checkpoint,
)
from balatro_fsd.training.encoder import HYBRID_OBS_DIM  # noqa: E402
from balatro_fsd.training.policy_math import sample_pointer_policy  # noqa: E402
from balatro_fsd.training.token_encoder import (  # noqa: E402
    ENTITY_SLOTS,
    GROUP_DIMS,
    GROUP_MAX_SLOTS,
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    normalize_obs_version,
)
from balatro_fsd.training.token_model import (  # noqa: E402
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
)
from balatro_fsd.training.token_online import (  # noqa: E402
    native_token_tensors,
    slice_token_inputs_for_model,
)
from balatro_fsd.training.vocab import BOSS_BLIND_KEYS  # noqa: E402

NUM_MACRO_ACTIONS = 36
CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS
EFFORT_METRICS = (
    "final_blind_score_ratio",
    "final_hand_effort_current",
    "final_hand_effort_retained",
    "joker_count_drop",
)


def validate_compare_seed_prefix(seed_prefix: str) -> str:
    """Reject sealed holdout namespaces using the canonical postmortem guard."""
    prefix = str(seed_prefix)
    validate_postmortem_seed(prefix)
    return prefix


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _metric_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "lt_0.5_ratio": None}
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean": round(float(statistics.mean(values)), 6),
        "median": round(float(statistics.median(values)), 6),
        "lt_0.5_ratio": round(
            sum(1 for v in values if v < 0.5) / float(len(values)), 6
        ),
    }


def summarize_checkpoint_result(
    outcomes: list[dict[str, Any]],
    postmortem_records: list[dict[str, Any]],
    *,
    csell_events: int | None = None,
    csell_runs: int | None = None,
    games: int | None = None,
) -> dict[str, Any]:
    """Aggregate one checkpoint's outcomes and loss-postmortem records.

    ``postmortem_records`` is the arena capture stream; won episodes are excluded
    from the effort-metric aggregation to match the loss-episode postmortem sidecar.
    """
    rows = [o for o in outcomes if isinstance(o, dict)]
    n_games = int(games if games is not None else len(rows))
    if n_games < 0:
        raise ValueError("games must be >= 0")
    wins = 0
    ante_sum = 0.0
    d1_3 = 0
    for row in rows:
        seed_raw = row.get("seed")
        if seed_raw is not None:
            validate_postmortem_seed(str(seed_raw))
        won = bool(row.get("won", False))
        ante = _finite(row.get("ante"))
        ante_sum += float(ante) if ante is not None else 0.0
        if won:
            wins += 1
        elif ante is not None and ante <= 3.0:
            d1_3 += 1
    losses = max(0, n_games - wins)
    csell_ev = int(csell_events) if csell_events is not None else 0
    csell_run_count = int(csell_runs) if csell_runs is not None else 0
    if csell_events is None or csell_runs is None:
        # Fallback for callers passing postmortem records without tracker telemetry:
        # action_type 13 is SellJoker; count combat phase action records.
        if csell_events is None:
            csell_ev = 0
            for rec in postmortem_records:
                if not isinstance(rec, dict):
                    continue
                if bool(rec.get("won", False)):
                    continue
                for action in rec.get("action_history") or []:
                    if isinstance(action, dict) and int(action.get("action_type", -1)) == 13:
                        csell_ev += 1
        if csell_runs is None:
            csell_run_count = sum(
                1
                for rec in postmortem_records
                if isinstance(rec, dict)
                and not bool(rec.get("won", False))
                and any(
                    isinstance(action, dict)
                    and int(action.get("action_type", -1)) == 13
                    for action in (rec.get("action_history") or [])
                )
            )
    metric_values: dict[str, list[float]] = {m: [] for m in EFFORT_METRICS}
    for rec in postmortem_records:
        if not isinstance(rec, dict):
            continue
        seed_raw = rec.get("seed")
        if seed_raw is not None:
            validate_postmortem_seed(str(seed_raw))
        if bool(rec.get("won", False)):
            continue
        for metric in EFFORT_METRICS:
            val = _finite(rec.get(metric))
            if val is not None:
                metric_values[metric].append(val)
    effort = {metric: _metric_summary(metric_values[metric]) for metric in EFFORT_METRICS}
    return {
        "games": n_games,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(100.0 * wins / max(1, n_games), 2),
        "mean_ante": round(ante_sum / max(1, n_games), 3),
        "d1_3_count": d1_3,
        "d1_3_ratio": round(d1_3 / max(1, n_games), 6),
        "d1_3_pct": round(100.0 * d1_3 / max(1, n_games), 2),
        "csell_events": csell_ev,
        "csell_runs": csell_run_count,
        "csell_run_ratio": round(csell_run_count / max(1, n_games), 6),
        "csell_run_pct": round(100.0 * csell_run_count / max(1, n_games), 2),
        "effort_metrics": effort,
    }


def _fmt_num(value: Any, *, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def format_scorecard(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
) -> str:
    """Render a compact comparison table (markdown) with all required metrics."""
    b_games = int(baseline.get("games", 0) or 0)
    c_games = int(candidate.get("games", 0) or 0)
    b_effort = baseline.get("effort_metrics") or {}
    c_effort = candidate.get("effort_metrics") or {}
    lines = [
        f"# Checkpoint Comparison Scorecard",
        f"- Baseline: `{baseline_name}`",
        f"- Candidate: `{candidate_name}`",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| Wins / N | {int(baseline.get('wins', 0))}/{b_games} "
            f"({_fmt_num(baseline.get('win_rate_pct'), digits=2)}%) | "
            f"{int(candidate.get('wins', 0))}/{c_games} "
            f"({_fmt_num(candidate.get('win_rate_pct'), digits=2)}%) | "
            f"{_fmt_num((_finite(candidate.get('win_rate_pct')) or 0.0) - (_finite(baseline.get('win_rate_pct')) or 0.0), digits=2)}pp |"
        ),
        (
            f"| Mean Ante | {_fmt_num(baseline.get('mean_ante'))} | "
            f"{_fmt_num(candidate.get('mean_ante'))} | "
            f"{_fmt_num((_finite(candidate.get('mean_ante')) or 0.0) - (_finite(baseline.get('mean_ante')) or 0.0))} |"
        ),
        (
            f"| D1-3 ratio | {_fmt_num((_finite(baseline.get('d1_3_ratio')) or 0.0) * 100.0, digits=2)}% | "
            f"{_fmt_num((_finite(candidate.get('d1_3_ratio')) or 0.0) * 100.0, digits=2)}% | "
            f"{_fmt_num(((_finite(candidate.get('d1_3_ratio')) or 0.0) - (_finite(baseline.get('d1_3_ratio')) or 0.0)) * 100.0, digits=2)}pp |"
        ),
        (
            f"| cSell events | {int(baseline.get('csell_events', 0))} | "
            f"{int(candidate.get('csell_events', 0))} | "
            f"{int(candidate.get('csell_events', 0)) - int(baseline.get('csell_events', 0))} |"
        ),
        (
            f"| cSell runs | {int(baseline.get('csell_runs', 0))} | "
            f"{int(candidate.get('csell_runs', 0))} | "
            f"{int(candidate.get('csell_runs', 0)) - int(baseline.get('csell_runs', 0))} |"
        ),
        (
            f"| cSell run ratio | {_fmt_num((_finite(baseline.get('csell_run_ratio')) or 0.0) * 100.0, digits=2)}% | "
            f"{_fmt_num((_finite(candidate.get('csell_run_ratio')) or 0.0) * 100.0, digits=2)}% | "
            f"{_fmt_num(((_finite(candidate.get('csell_run_ratio')) or 0.0) - (_finite(baseline.get('csell_run_ratio')) or 0.0)) * 100.0, digits=2)}pp |"
        ),
    ]
    for metric in EFFORT_METRICS:
        b_m = b_effort.get(metric) or {}
        c_m = c_effort.get(metric) or {}
        for stat, label in (("mean", "mean"), ("median", "median"), ("lt_0.5_ratio", "<0.5 ratio")):
            b_val = _finite(b_m.get(stat))
            c_val = _finite(c_m.get(stat))
            display_b = b_val * 100.0 if stat == "lt_0.5_ratio" and b_val is not None else b_val
            display_c = c_val * 100.0 if stat == "lt_0.5_ratio" and c_val is not None else c_val
            delta = (
                (c_val - b_val) * (100.0 if stat == "lt_0.5_ratio" else 1.0)
                if b_val is not None and c_val is not None
                else None
            )
            suffix = "%" if stat == "lt_0.5_ratio" else ""
            lines.append(
                f"| {metric} {label} | {_fmt_num(display_b)}{suffix} | "
                f"{_fmt_num(display_c)}{suffix} | {_fmt_num(delta)}{suffix} |"
            )
    return "\n".join(lines)


def _model_forward(
    model: Any,
    g_t: torch.Tensor,
    grp_t: list[torch.Tensor],
    cat_t: torch.Tensor,
    pad_t: torch.Tensor,
    *,
    subset_kwargs: dict[str, torch.Tensor],
    entity_mask: torch.Tensor,
    physics_summary: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    g_s, grp_s, cat_s, pad_s = slice_token_inputs_for_model(
        model, g_t, list(grp_t), cat_t, pad_t
    )
    kwargs: dict[str, Any] = {
        **subset_kwargs,
        "entity_mask": entity_mask,
    }
    if bool(getattr(model, "use_physics_skip", False)):
        if physics_summary is None:
            raise ValueError("physics_summary is required for use_physics_skip model")
        kwargs["physics_summary"] = physics_summary
    return model(g_s, grp_s, cat_s, pad_s, **kwargs)


def evaluate_checkpoint(
    *,
    checkpoint: str | Path,
    seed_prefix: str,
    seeds_start: int,
    num_seeds: int,
    stake: int = 8,
    max_steps: int = 2000,
    n_slots: int = 8,
    n_threads: int = 4,
    torch_threads: int = 4,
    device_name: str = "cpu",
    stop_on_win: bool = True,
    optimize_order: bool = False,
    use_ema: bool = False,
) -> dict[str, Any]:
    """Run one pointer_v1 checkpoint on identical CPU seeds and summarize."""
    prefix = validate_compare_seed_prefix(seed_prefix)
    if int(num_seeds) < 1:
        raise ValueError("num_seeds must be >= 1")
    if int(seeds_start) < 0:
        raise ValueError("seeds_start must be >= 0")
    torch.set_num_threads(max(1, int(torch_threads)))
    device = torch.device(device_name)
    model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
        Path(checkpoint),
        device=device,
        dropout=0.0,
        enable_subset_scorer=True,
        policy_head_mode="pointer_v1",
        use_ema=bool(use_ema),
    )
    if str(getattr(model, "policy_head_mode", "")) != "pointer_v1":
        raise ValueError("compare_checkpoints requires pointer_v1 checkpoints")
    model.use_bf16_autocast = False
    model.eval()
    requested_version = normalize_obs_version(checkpoint_obs_version(cfg))
    slots = max(1, min(int(n_slots), int(num_seeds)))
    threads = max(1, min(int(n_threads), slots))
    arena = NativeEvalArena(
        n_games=int(num_seeds),
        seed_prefix=prefix,
        seed_offset=int(seeds_start),
        stake=int(stake),
        n_slots=slots,
        n_threads=threads,
        max_steps=int(max_steps),
        num_macro_actions=NUM_MACRO_ACTIONS,
        stop_on_win=bool(stop_on_win),
        optimize_order=bool(optimize_order),
        obs_version=requested_version,
        deck="b_red",
        back=None,
    )
    arena.enable_postmortem_capture()
    max_slots = int(arena.max_slots)
    obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
    masks = np.empty((max_slots, NUM_MACRO_ACTIONS), dtype=np.uint8)
    model_global_dim = int(getattr(model, "global_token_dim", 211))
    model_group_dims = getattr(model, "group_dims", GROUP_DIMS)
    model_group_flat_dim = sum(
        int(GROUP_MAX_SLOTS[name]) * int(model_group_dims[name]) for name in TOKEN_GROUPS
    )
    global_f = np.empty((max_slots, model_global_dim), dtype=np.float32)
    group_f = np.empty((max_slots, model_group_flat_dim), dtype=np.float32)
    cat_f = np.empty((max_slots, CAT_STRIDE), dtype=np.int64)
    pad_f = np.empty((max_slots, TOKEN_SEQ_LEN), dtype=np.uint8)
    play_m = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
    play_f = np.empty((max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    play_c = np.empty((max_slots,), dtype=np.int32)
    disc_m = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
    disc_f = np.empty((max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    disc_c = np.empty((max_slots,), dtype=np.int32)
    physics_skip = bool(getattr(model, "use_physics_skip", False))
    physics_skip_dim = int(
        getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM) if physics_skip else 0
    )
    physics_summary_f = (
        np.empty((max_slots, PHYSICS_SUMMARY_DIM), dtype=np.float32)
        if physics_skip
        else None
    )
    action_type_mask_buf = np.empty((max_slots,), dtype=np.uint32)
    entity_mask_buf = np.empty(
        (max_slots, POINTER_NUM_ACTION_TYPES), dtype=np.uint64
    )
    card_active_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_min_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_max_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_allowed_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)
    card_forced_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)
    boss_group_offset = (
        sum(
            int(GROUP_MAX_SLOTS[name]) * int(model_group_dims[name])
            for name in TOKEN_GROUPS[: TOKEN_GROUPS.index("boss")]
        )
        if "boss" in TOKEN_GROUPS
        else -1
    )
    verdant_leaf_feat_idx = (
        BOSS_BLIND_KEYS.index("bl_final_leaf")
        if "bl_final_leaf" in BOSS_BLIND_KEYS
        else -1
    )
    tracker = MissedOneshotTracker()
    while not arena.is_done:
        k = int(arena.write_batch_into(obs, masks))
        if k <= 0:
            break
        kt = int(arena.write_token_batch_into(global_f, group_f, cat_f, pad_f))
        if kt != k:
            raise RuntimeError(f"arena token batch size mismatch: {kt} != {k}")
        ps_t: torch.Tensor | None = None
        if physics_skip:
            ks = int(arena.write_physics_summary_into(physics_summary_f))
            if ks != k:
                raise RuntimeError(f"arena physics_summary batch size mismatch: {ks} != {k}")
            ps_t = torch.from_numpy(
                np.ascontiguousarray(physics_summary_f[:k, :physics_skip_dim], dtype=np.float32)
            ).to(device)
        ks = int(arena.write_combat_subsets_into(play_m, play_f, play_c, disc_m, disc_f, disc_c))
        if ks != k:
            raise RuntimeError(f"arena subset batch size mismatch: {ks} != {k}")
        kp = int(
            arena.write_pointer_mask_batch_into(
                action_type_mask_buf,
                entity_mask_buf,
                card_active_buf,
                card_min_buf,
                card_max_buf,
                card_allowed_buf,
                card_forced_buf,
            )
        )
        if kp != k:
            raise RuntimeError(f"arena pointer-mask batch size mismatch: {kp} != {k}")
        g_t, grp_t, cat_t, pad_t = native_token_tensors(
            global_f[:k], group_f[:k], cat_f[:k], pad_f[:k],
            device=device, obs_version=requested_version,
        )
        subset_kwargs = {
            "play_masks": torch.from_numpy(np.ascontiguousarray(play_m[:k], dtype=np.int64)).to(device),
            "play_feats": torch.from_numpy(play_f[:k]).to(device),
            "play_counts": torch.from_numpy(np.ascontiguousarray(play_c[:k], dtype=np.int64)).to(device),
            "disc_masks": torch.from_numpy(np.ascontiguousarray(disc_m[:k], dtype=np.int64)).to(device),
            "disc_feats": torch.from_numpy(disc_f[:k]).to(device),
            "disc_counts": torch.from_numpy(np.ascontiguousarray(disc_c[:k], dtype=np.int64)).to(device),
        }
        at_bits = np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)
        action_type_mask_t = torch.from_numpy(
            ((action_type_mask_buf[:k, None] >> at_bits[None, :]) & np.uint32(1)).astype(bool)
        ).to(device)
        ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
        entity_mask_t = torch.from_numpy(
            ((entity_mask_buf[:k, :, None] >> ent_shifts[None, None, :]) & np.uint64(1)).astype(bool)
        ).to(device)
        card_active_t = torch.from_numpy(card_active_buf[:k].astype(np.int64)).to(device)
        card_min_t = torch.from_numpy(card_min_buf[:k].astype(np.int64)).to(device)
        card_max_t = torch.from_numpy(card_max_buf[:k].astype(np.int64)).to(device)
        card_allowed_t = torch.from_numpy(card_allowed_buf[:k].astype(np.int64)).to(device)
        card_forced_t = torch.from_numpy(card_forced_buf[:k].astype(np.int64)).to(device)
        with torch.no_grad():
            out = _model_forward(
                model, g_t, grp_t, cat_t, pad_t,
                subset_kwargs=subset_kwargs,
                entity_mask=entity_mask_t,
                physics_summary=ps_t,
            )
            pointer_sample = sample_pointer_policy(
                model,
                out,
                action_type_mask=action_type_mask_t,
                entity_mask=entity_mask_t,
                pad_mask=pad_t,
                card_active=card_active_t,
                card_min=card_min_t,
                card_max=card_max_t,
                card_allowed=card_allowed_t,
                card_forced=card_forced_t,
                action_mode="argmax",
            )
            actions_np = pointer_sample["action_types"].detach().cpu().numpy().astype(np.int64, copy=False)
            entity_slots_np = pointer_sample["entity_slots"].detach().cpu().numpy().astype(np.int64, copy=False)
            card_targets_np = pointer_sample["card_targets"].detach().cpu().numpy().astype(np.int64, copy=False)
            card_masks = np.zeros(k, dtype=np.uint32)
            play_logits_np = out["play_subset_logits"].detach().float().cpu().numpy()
            disc_logits_np = out["disc_subset_logits"].detach().float().cpu().numpy()
            phases_k = global_f[:k, :6].argmax(axis=1)
            selecting = phases_k == 1
            chosen_play_slot_by_row: dict[int, int] = {}
            for row in np.nonzero(selecting & (actions_np == 3))[0]:
                cnt = int(play_c[row])
                if cnt <= 0:
                    continue
                slot = int(np.argmax(play_logits_np[row, :cnt]))
                chosen_play_slot_by_row[int(row)] = slot
                card_masks[row] = int(play_m[row, slot])
            for row in np.nonzero(selecting & (actions_np == 4))[0]:
                cnt = int(disc_c[row])
                if cnt <= 0:
                    continue
                slot = int(np.argmax(disc_logits_np[row, :cnt]))
                card_masks[row] = int(disc_m[row, slot])
            hands_left_k = np.rint(global_f[:k, 10].astype(np.float64) * 6.0).astype(np.int64)
            is_verdant_leaf_k = None
            if boss_group_offset >= 0 and verdant_leaf_feat_idx >= 0:
                is_verdant_leaf_k = (
                    group_f[:k, boss_group_offset + verdant_leaf_feat_idx] >= 0.5
                ) & (group_f[:k, boss_group_offset + 57] < 0.5)
            tracker.record_batch(
                arena.active_seeds(),
                phases_k,
                play_f[:k],
                play_c[:k],
                actions_np,
                chosen_play_slot_by_row,
                hands_left_k,
                is_verdant_leaf=is_verdant_leaf_k,
            )
            batch_ms = 0.0
        arena.step_batch_pointer(
            actions_np.astype(np.uint8),
            entity_slots_np.astype(np.uint8),
            np.ascontiguousarray(card_masks, dtype=np.uint32),
            np.ascontiguousarray(card_targets_np.astype(np.uint32)),
            batch_latency_ms=batch_ms,
        )
    summary = json.loads(arena.summary_json())
    outcomes = summary.get("outcomes") or []
    missed = tracker.finalize(outcomes)
    raw_records = json.loads(arena.take_postmortem_records_json())
    result = summarize_checkpoint_result(
        outcomes,
        raw_records,
        csell_events=int(missed.get("combat_sell_joker_count", 0)),
        csell_runs=int(missed.get("combat_sell_joker_runs", 0)),
        games=int(summary.get("games", num_seeds)),
    )
    result["checkpoint"] = str(checkpoint)
    result["seed_prefix"] = prefix
    result["seeds_start"] = int(seeds_start)
    result["num_seeds"] = int(num_seeds)
    result["stake"] = int(stake)
    result["device"] = str(device_name)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ckpt", required=True)
    parser.add_argument("--candidate-ckpt", required=True)
    parser.add_argument("--seed-prefix", default="GOLD_BENCH_")
    parser.add_argument("--seeds-start", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=50)
    parser.add_argument("--stake", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--n-slots", type=int, default=8)
    parser.add_argument("--n-threads", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--stop-on-win",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--optimize-order", action="store_true", default=False)
    parser.add_argument("--use-ema", action="store_true", default=False)
    parser.add_argument("--json", action="store_true", default=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_compare_seed_prefix(args.seed_prefix)
        common = dict(
            seed_prefix=args.seed_prefix,
            seeds_start=int(args.seeds_start),
            num_seeds=int(args.num_seeds),
            stake=int(args.stake),
            max_steps=int(args.max_steps),
            n_slots=int(args.n_slots),
            n_threads=int(args.n_threads),
            torch_threads=int(args.torch_threads),
            device_name=str(args.device),
            stop_on_win=bool(args.stop_on_win),
            optimize_order=bool(args.optimize_order),
            use_ema=bool(args.use_ema),
        )
        baseline = evaluate_checkpoint(checkpoint=args.baseline_ckpt, **common)
        candidate = evaluate_checkpoint(checkpoint=args.candidate_ckpt, **common)
    except ValueError as exc:
        print(f"[compare] rejected: {exc}", file=sys.stderr)
        return 2
    if bool(args.json):
        print(
            json.dumps(
                {"baseline": baseline, "candidate": candidate},
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
        )
    else:
        print(
            format_scorecard(
                baseline,
                candidate,
                baseline_name=Path(str(args.baseline_ckpt)).name,
                candidate_name=Path(str(args.candidate_ckpt)).name,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
