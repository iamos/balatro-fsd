#!/usr/bin/env python3
"""Evaluate a distilled entity-token Transformer against the MLP teacher.

Uses the Rust-native batched `NativeEvalArena` (fresh worktree build) with zero-copy
token buffers (`write_token_batch_into` / `write_batch_into` + `step_batch_i64`) and the
canonical dual-gate seed prefixes (`FSD_BENCH_0..499`, `BLIND_GEN{N}_0..499`).
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from balatro_fsd._native import (
    NativeEvalArena,
    encode_entity_tokens_json,
    estimate_boss_impact_json,
)

from balatro_fsd.diagnostics.eval_breakdowns import (
    MissedOneshotBreakdownTracker,
    build_pwin_reliability_from_games,
    decode_blind_type_from_boss_features,
)
from balatro_fsd.diagnostics.repr_health import (
    build_truncation_eval_telemetry,
    v42_readout_branch_norms_for_batch,
)
from balatro_fsd.diagnostics.strategic_diversity import (
    compute_strategic_diversity_scorecard,
)
from balatro_fsd.diagnostics.telemetry_sanity import telemetry_sanity_check
from balatro_fsd.review.postmortem import (
    build_postmortem_record,
    validate_postmortem_seed,
    write_postmortem_record,
)
from balatro_fsd.review.seed_registry import validate_eval_seed_window
from balatro_fsd.util.public_paths import public_path_label
from balatro_fsd.training.encoder import (
    ENTITY_DIM,
    GLOBAL_DIM,
    HYBRID_OBS_DIM,
    MAX_ENTITIES,
    encode_hybrid_obs_and_mask,
)
from balatro_fsd.training.obs_versions import (
    DEFAULT_OBS_VERSION,
    ENTITY_SLOTS,
    GLOBAL_TOKEN_DIM,
    GROUP_DIMS,
    GROUP_MAX_SLOTS,
    OBS_VERSION_CHOICES,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    normalize_obs_version,
)
from balatro_fsd.training.token_encoder import (
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
    PHYSICS_SUMMARY_VERSION_H3,
    PHYSICS_SUMMARY_VERSION_LEGACY,
    encode_entity_tokens,
)
from balatro_fsd.training.token_model import (
    POINTER_CARD_MAX_STEPS,
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
    BalatroEntityTokenTransformer,
    compute_skip_l2_ratios,
    model_kwargs_from_config,
    v41_new_feature_block_specs,
)
from balatro_fsd.training.token_online import (
    POINTER_ENTITY_ACTION_TYPES,
    ensure_obs_version_match,
    ensure_policy_head_mode_match,
    load_token_checkpoint,
    native_token_tensors,
    sample_pointer_policy,
    slice_token_inputs_for_model,
    teacher_logits_and_value,
)
from balatro_fsd.training.vocab import BOSS_BLIND_KEYS

SOLVER_START = GLOBAL_DIM + MAX_ENTITIES * ENTITY_DIM
NUM_MACRO_ACTIONS = 36
CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS
EFFORT_METRIC_KEYS = (
    "final_blind_score_ratio",
    "final_hand_effort_current",
    "final_hand_effort_retained",
    "joker_count_drop",
)


def summarize_effort_records(
    records: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    enabled: bool = True,
) -> dict[str, Any]:
    """Aggregate loss-episode physical effort/dignity metrics (stdlib-only)."""
    values: dict[str, list[float]] = {metric: [] for metric in EFFORT_METRIC_KEYS}
    lost_records = 0
    for rec in records:
        if not isinstance(rec, dict) or bool(rec.get("won", False)):
            continue
        lost_records += 1
        if not bool(enabled):
            continue
        for metric in EFFORT_METRIC_KEYS:
            raw = rec.get(metric)
            if raw is None or isinstance(raw, bool):
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val):
                values[metric].append(val)
    metrics: dict[str, dict[str, Any]] = {}
    for metric in EFFORT_METRIC_KEYS:
        vals = sorted(values[metric])
        if not vals:
            metrics[metric] = {
                "count": 0,
                "mean": None,
                "median": None,
                "lt_0.5_ratio": None,
            }
            continue
        n = len(vals)
        mean = sum(vals) / float(n)
        mid = n // 2
        median = vals[mid] if (n % 2) else 0.5 * (vals[mid - 1] + vals[mid])
        metrics[metric] = {
            "count": int(n),
            "mean": round(float(mean), 6),
            "median": round(float(median), 6),
            "lt_0.5_ratio": round(
                sum(1 for v in vals if v < 0.5) / float(n), 6
            ),
        }
    available = bool(
        enabled and lost_records > 0 and any(m["count"] > 0 for m in metrics.values())
    )
    return {
        "available": available,
        "enabled": bool(enabled),
        "lost_records": int(lost_records),
        "metrics": metrics,
    }


def load_token_model(
    path: Path, device: torch.device, *, use_ema: bool = False
) -> tuple[BalatroEntityTokenTransformer, dict[str, Any]]:
    from balatro_fsd.training.checkpoint import checkpoint_physics_summary_version

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = dict(ckpt.get("config") or {})
    cfg["physics_summary_version"] = checkpoint_physics_summary_version(
        ckpt, source=str(path)
    )
    model = BalatroEntityTokenTransformer(
        **model_kwargs_from_config(cfg, dropout=0.0, use_bf16_autocast=False)
    )
    if use_ema:
        if "ema_state_dict" not in ckpt or ckpt["ema_state_dict"] is None:
            raise ValueError(f"Checkpoint does not contain ema_state_dict: {path}")
        model.load_state_dict(ckpt["ema_state_dict"])
    else:
        model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, cfg


def _model_out(
    model: BalatroEntityTokenTransformer,
    global_feats: torch.Tensor,
    groups: list[torch.Tensor] | tuple[torch.Tensor, ...],
    cat_ids: torch.Tensor,
    pad_mask: torch.Tensor,
    *,
    play_masks: torch.Tensor | None = None,
    play_feats: torch.Tensor | None = None,
    play_counts: torch.Tensor | None = None,
    disc_masks: torch.Tensor | None = None,
    disc_feats: torch.Tensor | None = None,
    disc_counts: torch.Tensor | None = None,
    entity_mask: torch.Tensor | None = None,
    physics_summary: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Slice current token tensors (groups/slots/feature dims) for legacy checkpoints."""
    global_feats, groups, cat_ids, pad_mask = slice_token_inputs_for_model(
        model, global_feats, list(groups), cat_ids, pad_mask
    )
    extra_kwargs = {
        "play_masks": play_masks,
        "play_feats": play_feats,
        "play_counts": play_counts,
        "disc_masks": disc_masks,
        "disc_feats": disc_feats,
        "disc_counts": disc_counts,
        "entity_mask": entity_mask,
    }
    if bool(getattr(model, "use_physics_skip", False)):
        if physics_summary is None:
            raise ValueError("physics_summary is required for use_physics_skip model")
        extra_kwargs["physics_summary"] = physics_summary
    if any(v is not None for v in extra_kwargs.values()):
        return model(
            global_feats,
            groups,
            cat_ids,
            pad_mask,
            **extra_kwargs,
        )
    return model(global_feats, groups, cat_ids, pad_mask)


SLA_LATENCY_P95_LIMIT_MS = 100.0


def _sync_device(device: torch.device | str | None) -> bool:
    """Synchronize accelerator device before wall-clock timing; no-op on CPU."""
    if device is None:
        return False
    dev_type = getattr(device, "type", None)
    if dev_type is None:
        dev_type = str(device).split(":", 1)[0].lower()
    if dev_type == "mps":
        mps_mod = getattr(torch, "mps", None)
        sync_fn = getattr(mps_mod, "synchronize", None)
        if callable(sync_fn):
            sync_fn()
            return True
        return False
    if dev_type == "cuda":
        cuda_mod = getattr(torch, "cuda", None)
        sync_fn = getattr(cuda_mod, "synchronize", None)
        if callable(sync_fn):
            sync_fn()
            return True
        return False
    return False


def _percentile_ms(samples: list[float], q: float) -> float | None:
    """Compute non-negative linear-interpolated percentile in ms (or None)."""
    clean = sorted(float(v) for v in samples if math.isfinite(float(v)) and float(v) >= 0.0)
    if not clean:
        return None
    if len(clean) == 1:
        return round(clean[0], 4)
    pos = max(0.0, min(1.0, float(q))) * (len(clean) - 1)
    lo = int(math.floor(pos))
    hi = min(len(clean) - 1, lo + 1)
    frac = pos - lo
    return round(clean[lo] * (1.0 - frac) + clean[hi] * frac, 4)


def _build_arena_latency_tiers(
    *,
    mode: str = "arena_batch",
    batch_size_mean: float,
    synced: bool,
    t2_policy_ms: list[float],
    native_encode_ms: list[float],
    h2d_ms: list[float],
    model_forward_ms: list[float],
    mask_decode_ms: list[float],
    diag_overhead_excluded_ms: list[float],
) -> dict[str, Any]:
    """Build additive Section 3 ``latency_tiers`` dict for offline Arena eval."""
    t2_n = len(t2_policy_ms)
    return {
        "schema_version": "1.0.0",
        "unit": "ms",
        "mode": str(mode),
        "batch_size_mean": round(float(batch_size_mean), 4),
        "t1_rpc_p50_ms": None,
        "t1_rpc_p95_ms": None,
        "t1_rpc_p99_ms": None,
        "t1_rpc_n": 0,
        "t1_rpc_breakdown_p95_ms": {
            "lua_export_ms": None,
            "recv_wait_ms": None,
            "json_parse_ms": None,
            "adapter_translate_ms": None,
            "poll_sleep_excluded_ms": None,
        },
        "t2_policy_p50_ms": _percentile_ms(t2_policy_ms, 0.50),
        "t2_policy_p95_ms": _percentile_ms(t2_policy_ms, 0.95),
        "t2_policy_p99_ms": _percentile_ms(t2_policy_ms, 0.99),
        "t2_policy_n": int(t2_n),
        "t2_policy_synced": bool(synced),
        "t2_policy_breakdown_p95_ms": {
            "native_encode_ms": _percentile_ms(native_encode_ms, 0.95),
            "h2d_ms": _percentile_ms(h2d_ms, 0.95),
            "model_forward_ms": _percentile_ms(model_forward_ms, 0.95),
            "mask_decode_ms": _percentile_ms(mask_decode_ms, 0.95),
            "diag_overhead_excluded_ms": _percentile_ms(
                diag_overhead_excluded_ms, 0.95
            ),
        },
        "t3_pimc_compute_p50_ms": None,
        "t3_pimc_compute_p95_ms": None,
        "t3_pimc_compute_p99_ms": None,
        "t3_pimc_compute_n": 0,
        "t3_pimc_stall_p50_ms": None,
        "t3_pimc_stall_p95_ms": None,
        "t3_pimc_stall_p99_ms": None,
        "t3_pimc_stall_n": 0,
        "t3_pimc_fallback_count": 0,
        "t3_pimc_fallback_rate": 0.0,
        "t3_pimc_deadline_exceeded_count": 0,
        "t3_pimc_lock_wait_p95_ms": None,
        "t3_pimc_dwell_pad_p95_ms": None,
        "t4_action_tempo_normal_p50_ms": None,
        "t4_action_tempo_normal_p95_ms": None,
        "t4_action_tempo_normal_p99_ms": None,
        "t4_action_tempo_normal_n": 0,
        "t4_blind_boundary_p50_ms": None,
        "t4_blind_boundary_p95_ms": None,
        "t4_blind_boundary_p99_ms": None,
        "t4_blind_boundary_n": 0,
        "t4_barrier_breakdown_p95_ms": {
            "pre_dispatch_hold_ms": None,
            "debounce_sleep_ms": None,
            "rpc_ack_ms": None,
            "commit_to_settle_ms": None,
            "ui_retry_wait_ms": None,
        },
        "budget_checks_warn_only": {
            "t1_rpc_p95_ms": {"limit_ms": 5.0, "status": "SKIP"},
            "t2_policy_p95_ms": {
                "limit_ms": 20.0,
                "hard_limit_ms": float(SLA_LATENCY_P95_LIMIT_MS),
                "status": "SKIP" if mode == "arena_batch" else (
                    "WARN"
                    if (
                        (_percentile_ms(t2_policy_ms, 0.95) or 0.0) > 20.0
                        and t2_n > 0
                    )
                    else ("PASS" if t2_n > 0 else "SKIP")
                ),
                **(
                    {"note": "arena_batch mode (batched wall time, not single-step k=1)"}
                    if mode == "arena_batch"
                    else {}
                ),
            },
            "t3_pimc_stall_p95_ms": {"limit_ms": 30.0, "status": "SKIP"},
            "t4_blind_boundary_p95_ms": {"limit_ms": 80.0, "status": "SKIP"},
        },
    }


def build_sla_report(
    *,
    softlocks: int,
    refused_actions: int,
    max_logit_diff: float,
    latency_p95_ms: float,
    nan_count: int = 0,
    inf_count: int = 0,
    latency_p95_limit_ms: float = SLA_LATENCY_P95_LIMIT_MS,
) -> dict[str, Any]:
    """Build the canonical ``sla`` dict with Safety & SLA threshold checks."""
    softlocks_i = int(softlocks)
    refused_i = int(refused_actions)
    nan_i = int(nan_count)
    inf_i = int(inf_count)
    max_diff_f = float(max_logit_diff)
    lat_p95_f = float(latency_p95_ms)
    passed = bool(
        softlocks_i == 0
        and refused_i == 0
        and math.isfinite(max_diff_f)
        and max_diff_f == 0.0
        and math.isfinite(lat_p95_f)
        and lat_p95_f <= float(latency_p95_limit_ms)
        and nan_i == 0
        and inf_i == 0
    )
    return {
        "passed": passed,
        "softlocks": softlocks_i,
        "refused_actions": refused_i,
        "max_logit_diff": max_diff_f,
        "latency_p95_ms": lat_p95_f,
        "nan_count": nan_i,
        "inf_count": inf_i,
    }


def check_fixture_logit_parity(
    model: BalatroEntityTokenTransformer,
    device: torch.device,
    obs_version: str = DEFAULT_OBS_VERSION,
) -> float:
    """Deterministic inference parity gate (`max_logit_diff == 0.0`) on schema fixtures.

    Verifies Python `encode_entity_tokens` vs Rust `encode_entity_tokens_json` bit-exact
    equality (float32 bits, cat IDs, pad mask) and compares model logits from both encoders.
    """
    fixtures_dir = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
    files = sorted(fixtures_dir.glob("*.json"))[:8]
    if not files:
        return 0.0
    py_globals, py_groups, py_cats, py_pads, masks_ = [], [], [], [], []
    rs_globals, rs_groups, rs_cats, rs_pads = [], [], [], []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        snap = payload["snapshot"]
        mask = payload["mask"]
        combat = payload.get("combat")
        obs_vec, amask = encode_hybrid_obs_and_mask(snap, mask, combat)
        obs_arr = np.asarray(obs_vec, dtype=np.float32)
        boss_impact_json = estimate_boss_impact_json(json.dumps(snap))
        boss_impact = json.loads(boss_impact_json)
        tok = encode_entity_tokens(
            snap,
            global_feats=obs_arr[:GLOBAL_DIM],
            solver_feats=obs_arr[SOLVER_START : SOLVER_START + 4],
            combat=combat,
            boss_impact=boss_impact,
            obs_version=obs_version,
        )
        rs_global, rs_group, rs_cat, rs_pad, _trunc = encode_entity_tokens_json(
            json.dumps(snap),
            json.dumps(combat) if combat is not None else None,
            boss_impact_json,
            obs_version,
            None,
        )
        py_g = np.asarray(tok["global"], dtype=np.float32)
        py_grp = np.concatenate(
            [np.asarray(tok["groups"][n], dtype=np.float32).reshape(-1) for n in TOKEN_GROUPS]
        )
        py_c = np.asarray(tok["cat_ids"], dtype=np.int64).reshape(-1)
        py_p = np.asarray(tok["pad_mask"], dtype=bool)
        rs_grp = np.asarray(rs_group, dtype=np.float32)
        rs_c = np.asarray(rs_cat, dtype=np.int64)
        rs_p = np.asarray(rs_pad, dtype=bool)
        rs_global_view = np.asarray(rs_global, dtype=np.float32).view(np.uint32)
        if not np.array_equal(py_g.view(np.uint32), rs_global_view):
            raise AssertionError(f"global token parity failed on {path.name}")
        if not np.array_equal(py_grp.view(np.uint32), rs_grp.view(np.uint32)):
            raise AssertionError(f"group token parity failed on {path.name}")
        if not np.array_equal(py_c, rs_c) or not np.array_equal(py_p, rs_p):
            raise AssertionError(f"cat/pad token parity failed on {path.name}")
        py_globals.append(py_g)
        py_groups.append(tok["groups"])
        py_cats.append(tok["cat_ids"])
        py_pads.append(tok["pad_mask"])
        masks_.append(amask)
        rs_globals.append(np.asarray(rs_global, dtype=np.float32))
        rs_groups.append(rs_grp.reshape(1, -1))
        rs_cats.append(rs_c.reshape(1, -1))
        rs_pads.append(rs_p.astype(np.uint8))

    n = len(files)
    g_t = torch.tensor(np.stack(py_globals), dtype=torch.float32, device=device)
    grp_t = [
        torch.tensor(np.stack([g[name] for g in py_groups]), dtype=torch.float32, device=device)
        for name in TOKEN_GROUPS
    ]
    cat_t = torch.tensor(np.stack(py_cats), dtype=torch.long, device=device)
    pad_t = torch.tensor(np.stack(py_pads), dtype=torch.bool, device=device)
    mask_t = torch.tensor(masks_, dtype=torch.bool, device=device)

    rs_g, rs_grp_t, rs_cat_t, rs_pad_t = native_token_tensors(
        np.stack(rs_globals),
        np.concatenate(rs_groups, axis=0),
        np.concatenate(rs_cats, axis=0),
        np.stack(rs_pads),
        device=device,
        obs_version=obs_version,
    )
    rs_g = rs_g.contiguous()
    rs_grp_t = [t.contiguous() for t in rs_grp_t]
    rs_cat_t = rs_cat_t.contiguous()
    rs_pad_t = rs_pad_t.contiguous()
    ps_dim = int(getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM))
    ps_t = (
        torch.zeros((n, ps_dim), dtype=torch.float32, device=device)
        if bool(getattr(model, "use_physics_skip", False))
        else None
    )
    with torch.no_grad():
        py_logits = _model_out(
            model, g_t, grp_t, cat_t, pad_t, physics_summary=ps_t
        )["policy_logits"]
        rs_logits = _model_out(
            model, rs_g, rs_grp_t, rs_cat_t, rs_pad_t, physics_summary=ps_t
        )["policy_logits"]
        if getattr(model, "policy_head_mode", "") == "pointer_v1":
            # Pointer action-type logits are 17-way; schema fixtures carry only the
            # legacy 36-macro mask, so compare the raw type logits bit-exactly.
            out_py = py_logits.float()
            out_rs = rs_logits.float()
        else:
            out_py = py_logits.masked_fill(~mask_t, -1e9)
            out_rs = rs_logits.masked_fill(~mask_t, -1e9)
    del n
    return float((out_py - out_rs).abs().max().item())


def _run_student_native(
    *,
    model: BalatroEntityTokenTransformer,
    device: torch.device,
    args: argparse.Namespace,
    parity_model: BalatroEntityTokenTransformer | None = None,
) -> dict[str, Any]:
    subset_mode = bool(getattr(args, "subset_select_mode", False))
    if subset_mode and not bool(getattr(model, "enable_subset_scorer", False)):
        raise RuntimeError("--subset-select-mode requires a model with enable_subset_scorer=True")
    n_slots = max(1, min(int(args.n_slots), int(args.games)))
    n_threads = max(1, min(int(args.n_threads), n_slots))
    requested_version = normalize_obs_version(
        getattr(args, "obs_version", getattr(model, "obs_version", DEFAULT_OBS_VERSION))
    )
    arena = NativeEvalArena(
        n_games=int(args.games),
        seed_prefix=args.seed_prefix,
        seed_offset=int(args.seed_start),
        stake=int(args.stake),
        n_slots=n_slots,
        n_threads=n_threads,
        max_steps=int(args.max_steps),
        num_macro_actions=NUM_MACRO_ACTIONS,
        stop_on_win=bool(getattr(args, "stop_on_win", False)),
        optimize_order=bool(getattr(args, "optimize_order", False)),
        obs_version=requested_version,
        deck=str(getattr(args, "deck", "b_red") or "b_red"),
        back=getattr(args, "back", None),
    )
    if bool(getattr(args, "disable_auto_joker_swaps", False)):
        arena.disable_auto_joker_swaps()
    max_slots = int(arena.max_slots)
    obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
    masks = np.empty((max_slots, NUM_MACRO_ACTIONS), dtype=np.uint8)
    model_global_dim = int(getattr(model, "global_token_dim", GLOBAL_TOKEN_DIM))
    model_group_dims = getattr(model, "group_dims", GROUP_DIMS)
    model_group_flat_dim = sum(
        GROUP_MAX_SLOTS[name] * int(model_group_dims[name]) for name in TOKEN_GROUPS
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
        getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM)
        if physics_skip
        else 0
    )
    physics_summary_f = (
        np.empty((max_slots, PHYSICS_SUMMARY_DIM), dtype=np.float32)
        if physics_skip
        else None
    )

    t0 = time.monotonic()
    steps_done = 0
    batches = 0
    runtime_max_logit_diff = 0.0
    play_slot_counts = [0] * SUBSET_MAX
    disc_slot_counts = [0] * SUBSET_MAX
    subset_missing = 0
    play_score_ratio_sum = 0.0
    play_score_ratio_count = 0
    play_clear_opportunities = 0
    play_clear_misses = 0
    pair_play_count = 0
    pair_play_ge3_count = 0
    t2_policy_samples: list[float] = []
    t2_encode_samples: list[float] = []
    t2_h2d_samples: list[float] = []
    t2_forward_samples: list[float] = []
    t2_mask_samples: list[float] = []
    t2_diag_samples: list[float] = []
    t2_synced = False
    parity_model = parity_model if subset_mode else None
    if parity_model is not None:
        parity_model.eval()
    while not arena.is_done:
        t_enc0 = time.perf_counter()
        k = int(arena.write_batch_into(obs, masks))
        if k <= 0:
            break
        kt = int(arena.write_token_batch_into(global_f, group_f, cat_f, pad_f))
        if kt != k:
            raise RuntimeError(f"arena token batch size mismatch: {kt} != {k}")
        if physics_skip:
            ks_ps = int(arena.write_physics_summary_into(physics_summary_f))
            if ks_ps != k:
                raise RuntimeError(
                    f"arena physics_summary batch size mismatch: {ks_ps} != {k}"
                )
        play_m_k = disc_m_k = play_c_k = disc_c_k = None
        if subset_mode:
            ks = int(
                arena.write_combat_subsets_into(
                    play_m, play_f, play_c, disc_m, disc_f, disc_c
                )
            )
            if ks != k:
                raise RuntimeError(f"arena subset batch size mismatch: {ks} != {k}")
            play_m_k = play_m[:k]
            play_c_k = play_c[:k]
            disc_m_k = disc_m[:k]
            disc_c_k = disc_c[:k]
        enc_ms = max(0.0, (time.perf_counter() - t_enc0) * 1000.0)

        t_h2d0 = time.perf_counter()
        ps_t = None
        if physics_skip:
            ps_t = torch.from_numpy(
                np.ascontiguousarray(
                    physics_summary_f[:k, :physics_skip_dim], dtype=np.float32
                )
            ).to(device)
        g_t, grp_t, cat_t, pad_t = native_token_tensors(
            global_f[:k],
            group_f[:k],
            cat_f[:k],
            pad_f[:k],
            device=device,
            obs_version=requested_version,
        )
        mask_t = torch.from_numpy(masks[:k].view(np.bool_)).to(device)
        subset_kwargs: dict[str, Any] = {}
        if subset_mode:
            assert play_m_k is not None and play_c_k is not None
            assert disc_m_k is not None and disc_c_k is not None
            subset_kwargs = {
                "play_masks": torch.from_numpy(
                    np.ascontiguousarray(play_m_k, dtype=np.int64)
                ).to(device),
                "play_feats": torch.from_numpy(play_f[:k]).to(device),
                "play_counts": torch.from_numpy(
                    np.ascontiguousarray(play_c_k, dtype=np.int64)
                ).to(device),
                "disc_masks": torch.from_numpy(
                    np.ascontiguousarray(disc_m_k, dtype=np.int64)
                ).to(device),
                "disc_feats": torch.from_numpy(disc_f[:k]).to(device),
                "disc_counts": torch.from_numpy(
                    np.ascontiguousarray(disc_c_k, dtype=np.int64)
                ).to(device),
            }
        t2_synced = _sync_device(device) or t2_synced
        h2d_ms = max(0.0, (time.perf_counter() - t_h2d0) * 1000.0)
        t_dec = time.perf_counter()
        diag_ms = 0.0
        with torch.no_grad():
            t_fwd0 = time.perf_counter()
            out = _model_out(
                model, g_t, grp_t, cat_t, pad_t,
                physics_summary=ps_t, **subset_kwargs
            )
            t2_synced = _sync_device(device) or t2_synced
            fwd_ms = max(0.0, (time.perf_counter() - t_fwd0) * 1000.0)
            logits = out["policy_logits"]
            t_mask0 = time.perf_counter()
            actions_t = logits.masked_fill(~mask_t, -1e9).argmax(dim=-1)
            actions_np = actions_t.detach().cpu().numpy().astype(np.int64, copy=False)
            card_masks = np.zeros(k, dtype=np.uint32)
            if subset_mode:
                play_logits_np = out["play_subset_logits"].detach().float().cpu().numpy()
                disc_logits_np = out["disc_subset_logits"].detach().float().cpu().numpy()
                selecting = global_f[:k, :6].argmax(axis=1) == 1
                play_rows = np.nonzero(selecting & (actions_np == 3))[0]
                disc_rows = np.nonzero(selecting & (actions_np == 4))[0]
                for row in play_rows:
                    cnt = int(play_c_k[row])
                    if cnt <= 0:
                        subset_missing += 1
                        continue
                    slot = int(np.argmax(play_logits_np[row, :cnt]))
                    chosen_mask = int(play_m_k[row, slot])
                    card_masks[row] = chosen_mask
                    play_slot_counts[slot] += 1
                    top1_score = math.expm1(float(play_f[row, 0, 0]) * 20.0)
                    chosen_score = math.expm1(float(play_f[row, slot, 0]) * 20.0)
                    play_score_ratio_sum += chosen_score / max(top1_score, 1.0)
                    play_score_ratio_count += 1
                    clear_top = float(play_f[row, 0, 2]) == 1.0
                    clear_chosen = float(play_f[row, slot, 2]) == 1.0
                    if clear_top:
                        play_clear_opportunities += 1
                        if not clear_chosen:
                            play_clear_misses += 1
                    # `play_subset_features[3] == hand_type_idx / 11.0`; Pair is index 10.
                    chosen_hand_id = int(round(float(play_f[row, slot, 3]) * 11.0))
                    if chosen_hand_id == 10:
                        pair_play_count += 1
                        if chosen_mask.bit_count() >= 3:
                            pair_play_ge3_count += 1
                for row in disc_rows:
                    cnt = int(disc_c_k[row])
                    if cnt <= 0:
                        subset_missing += 1
                        continue
                    slot = int(np.argmax(disc_logits_np[row, :cnt]))
                    card_masks[row] = int(disc_m_k[row, slot])
                    disc_slot_counts[slot] += 1
            mask_ms = max(0.0, (time.perf_counter() - t_mask0) * 1000.0)
            batch_ms = (time.perf_counter() - t_dec) * 1000.0
            if parity_model is not None:
                t_diag0 = time.perf_counter()
                ref_logits = _model_out(
                    parity_model, g_t, grp_t, cat_t, pad_t,
                    physics_summary=ps_t,
                )["policy_logits"]
                diff = float((logits - ref_logits).abs().max().item())
                if diff > runtime_max_logit_diff:
                    runtime_max_logit_diff = diff
                diag_ms = max(0.0, (time.perf_counter() - t_diag0) * 1000.0)
        t2_encode_samples.append(enc_ms)
        t2_h2d_samples.append(h2d_ms)
        t2_forward_samples.append(fwd_ms)
        t2_mask_samples.append(mask_ms)
        t2_diag_samples.append(diag_ms)
        t2_policy_samples.append(enc_ms + h2d_ms + fwd_ms + mask_ms)
        if subset_mode:
            arena.step_batch_with_cards_i64(
                actions_np, np.ascontiguousarray(card_masks), batch_latency_ms=batch_ms
            )
        else:
            arena.step_batch_i64(actions_np, batch_latency_ms=batch_ms)
        steps_done += k
        batches += 1
        if batches % 200 == 0:
            print(
                f"[student] batches={batches} decisions={steps_done} active={arena.active_count} "
                f"elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )

    summary = json.loads(arena.summary_json())
    trunc, _trunc_delta, trunc_telemetry, _trunc_warning = (
        build_truncation_eval_telemetry(
            summary.get("token_truncation"),
            context=f"eval_student games={int(summary.get('games', args.games))}",
        )
    )
    attempts = int(summary.get("card_mask_attempts", 0))
    fallbacks = int(summary.get("card_mask_fallbacks", 0))
    play_total = int(sum(play_slot_counts))
    disc_total = int(sum(disc_slot_counts))
    play_nonzero_total = int(play_total - play_slot_counts[0])
    play_slot_nonzero_pct = round(100.0 * play_nonzero_total / max(1, play_total), 3)
    pair_digging_rate = (
        pair_play_ge3_count / pair_play_count if pair_play_count else 0.0
    )
    mean_score_ratio = (
        play_score_ratio_sum / play_score_ratio_count
        if play_score_ratio_count
        else 0.0
    )
    blind_clear_miss_rate_pct = (
        100.0 * play_clear_misses / play_clear_opportunities
        if play_clear_opportunities
        else 0.0
    )
    def nonzero(counts: list[int]) -> list[int]:
        return [i for i, v in enumerate(counts) if i > 0 and v > 0]

    result = {
        "player": "student",
        "games": int(summary.get("games", args.games)),
        "seed_prefix": summary.get("seed_prefix", args.seed_prefix),
        "seed_start": int(args.seed_start),
        "max_steps": int(args.max_steps),
        "stop_on_win": bool(getattr(args, "stop_on_win", False)),
        "wins": int(summary.get("wins", 0)),
        "win_rate_pct": round(100.0 * float(summary.get("win_rate", 0.0)), 2),
        "mean_ante": round(float(summary.get("mean_ante", 0.0)), 3),
        "mean_steps": round(float(summary.get("mean_episode_len", 0.0)), 1),
        "mean_blinds_beaten": round(float(summary.get("mean_blinds_beaten", 0.0)), 3),
        "refused_actions": int(summary.get("refused_actions", 0)),
        "guard_overrides": int(summary.get("guard_overrides", 0)),
        "truncated_games": int(summary.get("softlocks", 0)),
        "softlocks": int(summary.get("softlocks", 0)),
        "latency_p50_ms": round(float(summary.get("latency_p50_ms", 0.0)), 4),
        "latency_p95_ms": round(float(summary.get("latency_p95_ms", 0.0)), 4),
        "latency_p99_ms": round(
            float(summary.get("latency_p99_ms", summary.get("latency_p95_ms", 0.0))),
            4,
        ),
        "latency_mean_ms": round(float(summary.get("mean_decision_latency_ms", 0.0)), 4),
        "batch_decisions": batches,
        "batch_mean_size": round(steps_done / max(1, batches), 2),
        "elapsed_s": round(float(summary.get("elapsed_s", time.monotonic() - t0)), 2),
        "truncation": trunc,
        "token_truncation_total": int(trunc.get("total", 0)),
        "token_truncation_telemetry": trunc_telemetry,
        "card_mask_attempts": attempts,
        "card_mask_fallbacks": fallbacks,
        "card_mask_fallback_rate_pct": (
            round(100.0 * fallbacks / attempts, 4) if attempts else 0.0
        ),
        "subset_select_mode": subset_mode,
        "optimize_order": bool(getattr(args, "optimize_order", False)),
        "disable_auto_joker_swaps": bool(
            getattr(args, "disable_auto_joker_swaps", False)
        ),
        "order_optimization": summary.get("order_optimization"),
        "auto_joker_swap": summary.get("auto_joker_swap"),
        "hand_score": summary.get("hand_score"),
        "runtime_max_logit_diff": float(runtime_max_logit_diff),
        "subset_counts": {
            "play_total": play_total,
            "play_slot_counts": play_slot_counts,
            "play_nonzero": play_nonzero_total,
            "play_nonzero_indices": nonzero(play_slot_counts),
            "play_slot_nonzero_pct": play_slot_nonzero_pct,
            "discard_total": disc_total,
            "discard_slot_counts": disc_slot_counts,
            "discard_nonzero": int(disc_total - disc_slot_counts[0]),
            "discard_nonzero_indices": nonzero(disc_slot_counts),
            "subset_missing": int(subset_missing),
        },
        "play_slot_nonzero_pct": play_slot_nonzero_pct,
        "pair_digging_rate": round(pair_digging_rate, 6),
        "mean_score_ratio": round(mean_score_ratio, 6),
        "blind_clear_miss_rate_pct": round(blind_clear_miss_rate_pct, 4),
        "play_selection_telemetry": {
            "play_decisions": play_total,
            "play_slot_nonzero": play_nonzero_total,
            "play_slot_nonzero_pct": play_slot_nonzero_pct,
            "pair_plays": int(pair_play_count),
            "pair_plays_ge3": int(pair_play_ge3_count),
            "pair_digging_rate": round(pair_digging_rate, 6),
            "score_ratio_samples": int(play_score_ratio_count),
            "mean_score_ratio": round(mean_score_ratio, 6),
            "clear_opportunities": int(play_clear_opportunities),
            "clear_misses": int(play_clear_misses),
            "blind_clear_miss_rate_pct": round(blind_clear_miss_rate_pct, 4),
        },
        "failure_telemetry": summary.get("failure_telemetry"),
        "card_telemetry": summary.get("card_telemetry"),
        "winning_hand_type_counts": summary.get("winning_hand_type_counts", {}),
        "outcomes": summary.get("outcomes", []),
    }
    result["sla"] = build_sla_report(
        softlocks=int(result["softlocks"]),
        refused_actions=int(result["refused_actions"]),
        max_logit_diff=float(result["runtime_max_logit_diff"]),
        latency_p95_ms=float(result["latency_p95_ms"]),
        nan_count=int(result.get("nan_count", 0)),
        inf_count=int(result.get("inf_count", 0)),
    )
    result["latency_tiers"] = _build_arena_latency_tiers(
        mode="arena_batch",
        batch_size_mean=float(result["batch_mean_size"]),
        synced=t2_synced,
        t2_policy_ms=t2_policy_samples,
        native_encode_ms=t2_encode_samples,
        h2d_ms=t2_h2d_samples,
        model_forward_ms=t2_forward_samples,
        mask_decode_ms=t2_mask_samples,
        diag_overhead_excluded_ms=t2_diag_samples,
    )
    result["strategic_diversity"] = compute_strategic_diversity_scorecard(result)
    result["telemetry_sanity"] = telemetry_sanity_check(result, kind="eval")
    return result


COUNTERFACTUAL_DYE_MAX_STATES = 64
COUNTERFACTUAL_DYE_MAX_PER_PHASE = 16
COUNTERFACTUAL_DYE_MAX_ZERO_PER_PHASE = 4


class CounterfactualDyeCollector:
    """Stratified collector for bounded counterfactual dye probe states.

    Prevents step-0 all-zero states (e.g. ``SelectBlind``) from filling all
    ``max_states`` slots before later nonzero ``Shop``/``Pack``/``SelectingHand``
    states arrive:

      - Nonzero states (any nonzero entry in v10/v11 appended columns or
        ``physics_summary[:, 50:64]``) are prioritized and capped per phase
        (``max_per_phase``) so diverse phases/steps are sampled.
      - Zero-only rows are admitted only under a small per-phase fallback quota
        (``max_zero_per_phase``) and are evicted whenever nonzero rows arrive
        and the buffer is full.
      - When finalizing batches, if at least one nonzero row was collected,
        zero-only fallback rows are dropped so support-free rows do not mask
        sensitivity on active features.
    """

    def __init__(
        self,
        model: BalatroEntityTokenTransformer,
        *,
        max_states: int = COUNTERFACTUAL_DYE_MAX_STATES,
        max_per_phase: int = COUNTERFACTUAL_DYE_MAX_PER_PHASE,
        max_zero_per_phase: int = COUNTERFACTUAL_DYE_MAX_ZERO_PER_PHASE,
    ) -> None:
        self.max_states = max(1, int(max_states))
        self.max_per_phase = max(1, int(max_per_phase))
        self.max_zero_per_phase = max(0, int(max_zero_per_phase))
        self.specs = v41_new_feature_block_specs(model)
        self.group_index = {
            str(name): idx for idx, name in enumerate(getattr(model, "token_groups", ()))
        }
        ps_ver = int(
            getattr(model, "physics_summary_version", PHYSICS_SUMMARY_VERSION_LEGACY)
        )
        self.probe_h3 = bool(ps_ver == PHYSICS_SUMMARY_VERSION_H3)
        self._entries: list[tuple[bool, int, dict[str, Any]]] = []
        self._nonzero_by_phase: dict[int, int] = {}
        self._zero_by_phase: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def _compute_nonzero_flags(
        self,
        g_t: torch.Tensor,
        grp_t: list[torch.Tensor],
        ps_t: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = int(g_t.shape[0])
        nf_nz = torch.zeros(n, dtype=torch.bool, device=g_t.device)
        for spec in self.specs:
            start = int(spec["start"])
            end = int(spec["end"])
            if spec.get("kind") == "global":
                if start < int(g_t.shape[1]):
                    nf_nz |= (g_t[:, start : min(end, int(g_t.shape[1]))] != 0).any(dim=1)
            elif spec.get("kind") == "group":
                gi = self.group_index.get(str(spec.get("group")))
                if gi is not None and gi < len(grp_t) and start < int(grp_t[gi].shape[2]):
                    sl = grp_t[gi][:, :, start : min(end, int(grp_t[gi].shape[2]))]
                    nf_nz |= (sl != 0).any(dim=2).any(dim=1)
        h3_nz = torch.zeros(n, dtype=torch.bool, device=g_t.device)
        if self.probe_h3 and ps_t is not None and int(ps_t.shape[1]) >= PHYSICS_SUMMARY_DIM:
            h3_nz = (ps_t[:, 50:64] != 0).any(dim=1)
        return nf_nz, h3_nz

    def _extract_row(
        self,
        row_idx: int,
        g_t: torch.Tensor,
        grp_t: list[torch.Tensor],
        cat_t: torch.Tensor,
        pad_t: torch.Tensor,
        action_type_mask_t: torch.Tensor,
        ps_t: torch.Tensor | None,
    ) -> dict[str, Any]:
        return {
            "global": g_t[row_idx : row_idx + 1].detach().cpu(),
            "groups": [grp_item[row_idx : row_idx + 1].detach().cpu() for grp_item in grp_t],
            "cat_ids": cat_t[row_idx : row_idx + 1].detach().cpu(),
            "pad_mask": pad_t[row_idx : row_idx + 1].detach().cpu(),
            "action_type_mask": action_type_mask_t[row_idx : row_idx + 1].detach().cpu(),
            "physics_summary": (
                ps_t[row_idx : row_idx + 1].detach().cpu() if ps_t is not None else None
            ),
        }

    def _evict_one_zero(self) -> bool:
        if not self._zero_by_phase:
            return False
        worst_phase = max(self._zero_by_phase, key=lambda p: self._zero_by_phase[p])
        for idx, (is_nz, phase, _item) in enumerate(self._entries):
            if (not is_nz) and phase == worst_phase:
                self._entries.pop(idx)
                rem = self._zero_by_phase[worst_phase] - 1
                if rem <= 0:
                    del self._zero_by_phase[worst_phase]
                else:
                    self._zero_by_phase[worst_phase] = rem
                return True
        return False

    def record_batch(
        self,
        *,
        g_t: torch.Tensor,
        grp_t: list[torch.Tensor],
        cat_t: torch.Tensor,
        pad_t: torch.Tensor,
        action_type_mask_t: torch.Tensor,
        ps_t: torch.Tensor | None,
        phases_np: np.ndarray | None = None,
    ) -> None:
        """Record eligible rows from one eval batch using stratified phase/support quotas."""
        valid_mask = action_type_mask_t.any(dim=1)
        if not bool(valid_mask.any().item()):
            return
        nf_nz, h3_nz = self._compute_nonzero_flags(g_t, grp_t, ps_t)
        any_nz_cpu = (nf_nz | h3_nz).detach().cpu().numpy()
        valid_rows = torch.nonzero(valid_mask, as_tuple=False).reshape(-1).detach().cpu().tolist()
        for row_idx in valid_rows:
            phase = int(phases_np[row_idx]) if phases_np is not None else 0
            is_nz = bool(any_nz_cpu[row_idx])
            if is_nz:
                if self._nonzero_by_phase.get(phase, 0) >= self.max_per_phase:
                    continue
                if len(self._entries) >= self.max_states and not self._evict_one_zero():
                    continue
                item = self._extract_row(
                    row_idx, g_t, grp_t, cat_t, pad_t, action_type_mask_t, ps_t
                )
                self._entries.append((True, phase, item))
                self._nonzero_by_phase[phase] = self._nonzero_by_phase.get(phase, 0) + 1
            else:
                if len(self._entries) >= self.max_states:
                    continue
                if self._zero_by_phase.get(phase, 0) >= self.max_zero_per_phase:
                    continue
                item = self._extract_row(
                    row_idx, g_t, grp_t, cat_t, pad_t, action_type_mask_t, ps_t
                )
                self._entries.append((False, phase, item))
                self._zero_by_phase[phase] = self._zero_by_phase.get(phase, 0) + 1

    def build_batches(self) -> list[dict[str, Any]]:
        """Return collected dye batches, dropping zero-only fallbacks when nonzero rows exist."""
        nz_items = [item for is_nz, _phase, item in self._entries if is_nz]
        if nz_items:
            return nz_items
        return [item for _is_nz, _phase, item in self._entries]


def run_counterfactual_dye_probe(
    model: BalatroEntityTokenTransformer,
    device: torch.device,
    dye_batches: list[dict[str, Any]],
    *,
    repr_health: dict[str, Any] | None = None,
    checkpoint_online_state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Run a bounded device-neutral counterfactual dye probe in ``no_grad`` mode.

    Measures ``masked_decision_tv`` between base policy logits and:
      (a) ``new_features``: v10/v11 appended feature columns zeroed
      (b) ``h3_slots``: ``physics_summary[:, 50:64]`` zeroed when
          ``physics_summary_version == 2``

    Never calls ``compute_new_feature_block_utilization(model)`` in eval ``no_grad``
    mode; instead passes ``utilization_report`` read from checkpoint
    ``online_state`` (when available) or ``None``.
    """
    from balatro_fsd.diagnostics.repr_health import (
        evaluate_neural_utilization_gate,
        masked_decision_tv,
    )

    ckpt_util_report: dict[str, Any] | None = None
    if isinstance(checkpoint_online_state, dict):
        last_m = checkpoint_online_state.get("ppo_last_metrics")
        if isinstance(last_m, dict) and isinstance(
            last_m.get("new_feature_block_utilization"), dict
        ):
            ckpt_util_report = dict(last_m["new_feature_block_utilization"])

    if not dye_batches:
        gate = evaluate_neural_utilization_gate(
            repr_health=repr_health,
            utilization_report=ckpt_util_report,
            counterfactual_tv=None,
        )
        return None, gate

    g_all = torch.cat([b["global"] for b in dye_batches], dim=0).to(device)
    n_groups = len(dye_batches[0]["groups"])
    grp_all = [
        torch.cat([b["groups"][i] for b in dye_batches], dim=0).to(device)
        for i in range(n_groups)
    ]
    cat_all = torch.cat([b["cat_ids"] for b in dye_batches], dim=0).to(device)
    pad_all = torch.cat([b["pad_mask"] for b in dye_batches], dim=0).to(device)
    mask_all = torch.cat([b["action_type_mask"] for b in dye_batches], dim=0).to(device)
    ps_all: torch.Tensor | None = None
    if all(b.get("physics_summary") is not None for b in dye_batches):
        ps_all = torch.cat([b["physics_summary"] for b in dye_batches], dim=0).to(device)
    n_states = int(g_all.shape[0])

    cf_tv: dict[str, Any] = {"n_states": n_states}
    ablated_nonzero_frac: dict[str, float] = {}
    nonzero_states: dict[str, int] = {}
    specs = v41_new_feature_block_specs(model)
    ps_ver = int(getattr(model, "physics_summary_version", PHYSICS_SUMMARY_VERSION_LEGACY))
    probe_h3 = (
        ps_ver == PHYSICS_SUMMARY_VERSION_H3
        and ps_all is not None
        and int(ps_all.shape[1]) >= PHYSICS_SUMMARY_DIM
    )
    if specs or probe_h3:
        with torch.no_grad():
            base_logits = _model_out(
                model,
                g_all,
                grp_all,
                cat_all,
                pad_all,
                physics_summary=ps_all,
            )["policy_logits"].float()
            mask_np = mask_all.detach().cpu().numpy()
            base_np = base_logits.detach().cpu().numpy()

            if specs:
                g_abl = g_all.clone()
                grp_abl = [t.clone() for t in grp_all]
                nf_row_nz = torch.zeros(n_states, dtype=torch.bool, device=device)
                group_index = {
                    str(name): idx for idx, name in enumerate(model.token_groups)
                }
                for spec in specs:
                    start = int(spec["start"])
                    end = int(spec["end"])
                    if spec.get("kind") == "global":
                        if start < int(g_abl.shape[1]):
                            sl = g_abl[:, start : min(end, int(g_abl.shape[1]))]
                            nf_row_nz |= (sl != 0).any(dim=1)
                            g_abl[:, start : min(end, int(g_abl.shape[1]))] = 0.0
                    elif spec.get("kind") == "group":
                        gi = group_index.get(str(spec.get("group")))
                        if gi is not None and start < int(grp_abl[gi].shape[2]):
                            sl = grp_abl[gi][
                                :, :, start : min(end, int(grp_abl[gi].shape[2]))
                            ]
                            nf_row_nz |= (sl != 0).any(dim=2).any(dim=1)
                            grp_abl[gi][
                                :, :, start : min(end, int(grp_abl[gi].shape[2]))
                            ] = 0.0
                nf_nz_count = int(nf_row_nz.sum().item())
                nonzero_states["new_features"] = nf_nz_count
                ablated_nonzero_frac["new_features"] = (
                    round(float(nf_nz_count) / float(n_states), 6)
                    if n_states > 0
                    else 0.0
                )
                abl_nf_logits = _model_out(
                    model,
                    g_abl,
                    grp_abl,
                    cat_all,
                    pad_all,
                    physics_summary=ps_all,
                )["policy_logits"].float()
                tv_nf = masked_decision_tv(
                    base_np, abl_nf_logits.detach().cpu().numpy(), mask_np
                )
                cf_tv["new_features"] = float(tv_nf)

            if probe_h3:
                assert ps_all is not None
                ps_abl = ps_all.clone()
                h3_row_nz = (ps_abl[:, 50:64] != 0).any(dim=1)
                h3_nz_count = int(h3_row_nz.sum().item())
                nonzero_states["h3_slots"] = h3_nz_count
                ablated_nonzero_frac["h3_slots"] = (
                    round(float(h3_nz_count) / float(n_states), 6)
                    if n_states > 0
                    else 0.0
                )
                ps_abl[:, 50:64] = 0.0
                abl_h3_logits = _model_out(
                    model,
                    g_all,
                    grp_all,
                    cat_all,
                    pad_all,
                    physics_summary=ps_abl,
                )["policy_logits"].float()
                tv_h3 = masked_decision_tv(
                    base_np, abl_h3_logits.detach().cpu().numpy(), mask_np
                )
                cf_tv["h3_slots"] = float(tv_h3)

    if ablated_nonzero_frac:
        cf_tv["ablated_nonzero_frac"] = ablated_nonzero_frac
        cf_tv["nonzero_states"] = nonzero_states

    primary_tv: float | None = None
    if "new_features" in cf_tv:
        primary_tv = float(cf_tv["new_features"])
    elif "h3_slots" in cf_tv:
        primary_tv = float(cf_tv["h3_slots"])

    gate = evaluate_neural_utilization_gate(
        repr_health=repr_health,
        utilization_report=ckpt_util_report,
        counterfactual_tv=primary_tv,
    )
    return (cf_tv if (len(cf_tv) > 1) else None), gate


def attach_v42_branch_norms(
    repr_health: dict[str, Any] | None,
    v42_branch_norms: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Attach branch norm diagnostics to ``repr_health`` when available."""
    if v42_branch_norms is not None:
        if repr_health is None:
            repr_health = {}
        repr_health["v42_readout_branch_norms"] = v42_branch_norms
    return repr_health


def _run_student_pointer_native(
    *,
    model: BalatroEntityTokenTransformer,
    device: torch.device,
    args: argparse.Namespace,
    parity_model: BalatroEntityTokenTransformer | None = None,
    checkpoint_online_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a `pointer_v1` model through the native pointer arena path."""
    if not bool(getattr(model, "enable_subset_scorer", False)):
        raise RuntimeError("pointer_v1 evaluation requires a model with enable_subset_scorer=True")
    if getattr(model, "policy_head_mode", "") != "pointer_v1":
        raise RuntimeError("_run_student_pointer_native requires policy_head_mode='pointer_v1'")
    n_slots = max(1, min(int(args.n_slots), int(args.games)))
    n_threads = max(1, min(int(args.n_threads), n_slots))
    requested_version = normalize_obs_version(
        getattr(args, "obs_version", getattr(model, "obs_version", DEFAULT_OBS_VERSION))
    )
    arena = NativeEvalArena(
        n_games=int(args.games),
        seed_prefix=args.seed_prefix,
        seed_offset=int(args.seed_start),
        stake=int(args.stake),
        n_slots=n_slots,
        n_threads=n_threads,
        max_steps=int(args.max_steps),
        num_macro_actions=NUM_MACRO_ACTIONS,
        stop_on_win=bool(getattr(args, "stop_on_win", False)),
        optimize_order=bool(getattr(args, "optimize_order", False)),
        obs_version=requested_version,
        deck=str(getattr(args, "deck", "b_red") or "b_red"),
        back=getattr(args, "back", None),
    )
    if bool(getattr(args, "disable_auto_joker_swaps", False)):
        arena.disable_auto_joker_swaps()
    max_slots = int(arena.max_slots)
    obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
    masks = np.empty((max_slots, NUM_MACRO_ACTIONS), dtype=np.uint8)
    model_global_dim = int(getattr(model, "global_token_dim", GLOBAL_TOKEN_DIM))
    model_group_dims = getattr(model, "group_dims", GROUP_DIMS)
    model_group_flat_dim = sum(
        GROUP_MAX_SLOTS[name] * int(model_group_dims[name]) for name in TOKEN_GROUPS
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
        getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM)
        if physics_skip
        else 0
    )
    physics_summary_f = (
        np.empty((max_slots, PHYSICS_SUMMARY_DIM), dtype=np.float32)
        if physics_skip
        else None
    )
    c_cards = POINTER_NUM_CARD_ENTITIES
    boss_group_offset = (
        sum(
            GROUP_MAX_SLOTS[name] * int(model_group_dims[name])
            for name in TOKEN_GROUPS[: TOKEN_GROUPS.index("boss")]
        )
        if "boss" in TOKEN_GROUPS
        else -1
    )
    # Public jokers-group layout for sold-joker sticker telemetry (native token
    # buffer layout follows the requested observation version).
    from balatro_fsd.training.token_encoder import (
        group_dims_for_version,
        group_flat_offsets_for_version,
    )

    csell_group_offsets = group_flat_offsets_for_version(requested_version)
    csell_group_dims = group_dims_for_version(requested_version)
    jokers_group_offset = (
        int(csell_group_offsets[TOKEN_GROUPS.index("jokers")])
        if "jokers" in TOKEN_GROUPS
        else -1
    )
    jokers_group_dim = (
        int(csell_group_dims.get("jokers", 0))
        if "jokers" in TOKEN_GROUPS
        else 0
    )
    verdant_leaf_feat_idx = (
        BOSS_BLIND_KEYS.index("bl_final_leaf")
        if "bl_final_leaf" in BOSS_BLIND_KEYS
        else -1
    )
    action_type_mask_buf = np.empty((max_slots,), dtype=np.uint32)
    entity_mask_buf = np.empty(
        (max_slots, POINTER_NUM_ACTION_TYPES), dtype=np.uint64
    )
    card_active_buf = np.zeros((max_slots, c_cards), dtype=np.uint8)
    card_min_buf = np.zeros((max_slots, c_cards), dtype=np.uint8)
    card_max_buf = np.zeros((max_slots, c_cards), dtype=np.uint8)
    card_allowed_buf = np.zeros((max_slots, c_cards), dtype=np.uint32)
    card_forced_buf = np.zeros((max_slots, c_cards), dtype=np.uint32)

    t0 = time.monotonic()
    steps_done = 0
    batches = 0
    runtime_max_logit_diff = 0.0
    play_slot_counts = [0] * SUBSET_MAX
    disc_slot_counts = [0] * SUBSET_MAX
    subset_missing = 0
    play_score_ratio_sum = 0.0
    play_score_ratio_count = 0
    play_clear_opportunities = 0
    play_clear_misses = 0
    pair_play_count = 0
    pair_play_ge3_count = 0
    pointer_type_counts = [0] * POINTER_NUM_ACTION_TYPES
    pointer_entity_decisions = 0
    pointer_card_decisions = 0
    pointer_card_selected_total = 0
    pointer_card_max_selected = 0
    nan_count = 0
    inf_count = 0
    from balatro_fsd.diagnostics.repr_health import (
        MissedOneshotTracker,
        ReprHealthCollector,
        ValueCalibrationTracker,
        compute_eval_diagnostic_flags,
        extract_csell_public_metadata,
    )

    oneshot_tracker = MissedOneshotTracker()
    oneshot_breakdown_tracker = MissedOneshotBreakdownTracker()
    val_cal_tracker = ValueCalibrationTracker(num_bins=10)
    pwin_cal_tracker = (
        ValueCalibrationTracker(num_bins=10)
        if bool(getattr(model, "use_p_win_head", False))
        else None
    )
    want_repr_health = bool(getattr(args, "repr_health", True))
    repr_collector = (
        ReprHealthCollector(model, max_blind=512, max_shop=512)
        if want_repr_health
        else None
    )
    dye_needed = bool(
        v41_new_feature_block_specs(model)
        or (
            physics_skip
            and int(getattr(model, "physics_summary_version", PHYSICS_SUMMARY_VERSION_LEGACY))
            == PHYSICS_SUMMARY_VERSION_H3
            and physics_skip_dim >= PHYSICS_SUMMARY_DIM
        )
    )
    dye_collector = (
        CounterfactualDyeCollector(model, max_states=COUNTERFACTUAL_DYE_MAX_STATES)
        if dye_needed
        else None
    )
    parity_model = parity_model if parity_model is not None else None
    if parity_model is not None:
        if getattr(parity_model, "policy_head_mode", "") != "pointer_v1":
            raise RuntimeError(
                "--parity-checkpoint must also be a pointer_v1 checkpoint for pointer eval"
            )
        parity_model.eval()
    print(
        f"[student-pointer] games={args.games} slots={n_slots} threads={n_threads} "
        f"obs_version={requested_version}",
        flush=True,
    )
    save_postmortem = getattr(args, "save_postmortem", None)
    effort_metrics_enabled = bool(getattr(args, "effort_metrics", True))
    capture_effort = effort_metrics_enabled or bool(save_postmortem)
    v42_branch_norms: dict[str, Any] | None = None
    v42_branch_norms_attempted = False
    # Effort capture reuses the loss-only postmortem snapshot hook with compact
    # per-episode records drained incrementally each batch (no action/trajectory
    # buffering unless --save-postmortem is set), keeping 500-game overhead bounded.
    effort_records: list[dict[str, Any]] = []
    pm_fh = None
    pm_stack = contextlib.ExitStack()
    pm_states: dict[str, dict[str, Any]] = {}
    pm_written = 0
    pm_source = "p_win_prob"
    pm_phase_names = (
        "blind_select",
        "selecting_hand",
        "round_eval",
        "shop",
        "pack_opening",
        "game_over",
    )
    if save_postmortem:
        pm_path = Path(str(save_postmortem))
        if pm_path.parent != Path(""):
            pm_path.parent.mkdir(parents=True, exist_ok=True)
        pm_fh = pm_stack.enter_context(
            gzip.open(  # noqa: SIM115 - closed via ExitStack
                pm_path, "wt", encoding="utf-8"
            )
        )
    if capture_effort:
        arena.enable_postmortem_capture()

    def _drain_postmortem() -> None:
        nonlocal pm_written
        if not capture_effort:
            return
        raw_records = json.loads(arena.take_postmortem_records_json())
        for rec in raw_records:
            seed = str(rec.get("seed", ""))
            won = bool(rec.get("won", False))
            if pm_fh is not None:
                st = pm_states.pop(seed, None)
            else:
                st = None
            if won:
                continue
            if effort_metrics_enabled:
                effort_records.append(
                    {
                        "seed": seed,
                        "won": False,
                        "final_blind_score_ratio": rec.get(
                            "final_blind_score_ratio"
                        ),
                        "final_hand_effort_current": rec.get(
                            "final_hand_effort_current"
                        ),
                        "final_hand_effort_retained": rec.get(
                            "final_hand_effort_retained"
                        ),
                        "joker_count_drop": rec.get("joker_count_drop"),
                    }
                )
            if pm_fh is None:
                continue
            actions = st["actions"] if st is not None else []
            trajectory = st["trajectory"] if st is not None else []
            snapshot = rec.get("snapshot")
            if not isinstance(snapshot, dict):
                continue
            pm_record = build_postmortem_record(
                seed=seed,
                deck=str(getattr(args, "deck", "b_red") or "b_red"),
                back=getattr(args, "back", None),
                stake=int(args.stake),
                obs_version=requested_version,
                max_steps=int(args.max_steps),
                stop_on_win=bool(getattr(args, "stop_on_win", False)),
                optimize_order=bool(getattr(args, "optimize_order", False)),
                action_history=actions,
                trajectory=trajectory,
                raw_snapshot=snapshot,
                pwin_source=pm_source,
                blind_entry=rec.get("blind_entry"),
                last_hand_entry=rec.get("last_hand_entry"),
                final_blind_score_ratio=rec.get("final_blind_score_ratio"),
                final_hand_effort_current=rec.get("final_hand_effort_current"),
                final_hand_effort_retained=rec.get("final_hand_effort_retained"),
                joker_count_drop=rec.get("joker_count_drop"),
            )
            write_postmortem_record(pm_fh, pm_record)
            pm_written += 1

    pt_t2_policy_samples: list[float] = []
    pt_t2_encode_samples: list[float] = []
    pt_t2_h2d_samples: list[float] = []
    pt_t2_forward_samples: list[float] = []
    pt_t2_mask_samples: list[float] = []
    pt_t2_diag_samples: list[float] = []
    pt_t2_synced = False
    while not arena.is_done:
        t_enc0 = time.perf_counter()
        k = int(arena.write_batch_into(obs, masks))
        if k <= 0:
            break
        kt = int(arena.write_token_batch_into(global_f, group_f, cat_f, pad_f))
        if kt != k:
            raise RuntimeError(f"arena token batch size mismatch: {kt} != {k}")
        if physics_skip:
            ks_ps = int(arena.write_physics_summary_into(physics_summary_f))
            if ks_ps != k:
                raise RuntimeError(
                    f"arena physics_summary batch size mismatch: {ks_ps} != {k}"
                )
        ks = int(
            arena.write_combat_subsets_into(
                play_m, play_f, play_c, disc_m, disc_f, disc_c
            )
        )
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
        enc_ms = max(0.0, (time.perf_counter() - t_enc0) * 1000.0)

        t_h2d0 = time.perf_counter()
        ps_t = None
        if physics_skip:
            ps_t = torch.from_numpy(
                np.ascontiguousarray(
                    physics_summary_f[:k, :physics_skip_dim], dtype=np.float32
                )
            ).to(device)
        g_t, grp_t, cat_t, pad_t = native_token_tensors(
            global_f[:k],
            group_f[:k],
            cat_f[:k],
            pad_f[:k],
            device=device,
            obs_version=requested_version,
        )
        subset_kwargs = {
            "play_masks": torch.from_numpy(
                np.ascontiguousarray(play_m[:k], dtype=np.int64)
            ).to(device),
            "play_feats": torch.from_numpy(play_f[:k]).to(device),
            "play_counts": torch.from_numpy(
                np.ascontiguousarray(play_c[:k], dtype=np.int64)
            ).to(device),
            "disc_masks": torch.from_numpy(
                np.ascontiguousarray(disc_m[:k], dtype=np.int64)
            ).to(device),
            "disc_feats": torch.from_numpy(disc_f[:k]).to(device),
            "disc_counts": torch.from_numpy(
                np.ascontiguousarray(disc_c[:k], dtype=np.int64)
            ).to(device),
        }
        at_bits = np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)
        action_type_mask_t = torch.from_numpy(
            ((action_type_mask_buf[:k, None] >> at_bits[None, :]) & np.uint32(1)).astype(bool)
        ).to(device)
        ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
        entity_mask_t = torch.from_numpy(
            (
                (entity_mask_buf[:k, :, None] >> ent_shifts[None, None, :])
                & np.uint64(1)
            ).astype(bool)
        ).to(device)
        card_active_t = torch.from_numpy(card_active_buf[:k].astype(np.int64)).to(device)
        card_min_t = torch.from_numpy(card_min_buf[:k].astype(np.int64)).to(device)
        card_max_t = torch.from_numpy(card_max_buf[:k].astype(np.int64)).to(device)
        card_allowed_t = torch.from_numpy(
            card_allowed_buf[:k].astype(np.int64)
        ).to(device)
        card_forced_t = torch.from_numpy(card_forced_buf[:k].astype(np.int64)).to(device)
        pt_t2_synced = _sync_device(device) or pt_t2_synced
        h2d_ms = max(0.0, (time.perf_counter() - t_h2d0) * 1000.0)
        if not v42_branch_norms_attempted and k > 0:
            v42_branch_norms_attempted = True
            try:
                v42_branch_norms = v42_readout_branch_norms_for_batch(
                    model,
                    g_t,
                    grp_t,
                    cat_t,
                    pad_t,
                    max_batch=32,
                )
            except Exception:
                v42_branch_norms = None
        t_dec = time.perf_counter()
        with torch.no_grad():
            t_fwd0 = time.perf_counter()
            out = _model_out(
                model,
                g_t,
                grp_t,
                cat_t,
                pad_t,
                **subset_kwargs,
                entity_mask=entity_mask_t,
                physics_summary=ps_t,
            )
            pt_t2_synced = _sync_device(device) or pt_t2_synced
            fwd_ms = max(0.0, (time.perf_counter() - t_fwd0) * 1000.0)
            logits = out["policy_logits"].float()
            t_mask0 = time.perf_counter()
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
            actions_np = (
                pointer_sample["action_types"]
                .detach()
                .cpu()
                .numpy()
                .astype(np.int64, copy=False)
            )
            entity_slots_np = (
                pointer_sample["entity_slots"]
                .detach()
                .cpu()
                .numpy()
                .astype(np.int64, copy=False)
            )
            card_targets_np = (
                pointer_sample["card_targets"]
                .detach()
                .cpu()
                .numpy()
                .astype(np.int64, copy=False)
            )
            card_masks = np.zeros(k, dtype=np.uint32)
            play_logits_np = out["play_subset_logits"].detach().float().cpu().numpy()
            disc_logits_np = out["disc_subset_logits"].detach().float().cpu().numpy()
            selecting = global_f[:k, :6].argmax(axis=1) == 1
            chosen_play_slot_by_row: dict[int, int] = {}
            play_rows = np.nonzero(selecting & (actions_np == 3))[0]
            disc_rows = np.nonzero(selecting & (actions_np == 4))[0]
            for row in play_rows:
                cnt = int(play_c[row])
                if cnt <= 0:
                    subset_missing += 1
                    continue
                slot = int(np.argmax(play_logits_np[row, :cnt]))
                chosen_play_slot_by_row[int(row)] = slot
                chosen_mask = int(play_m[row, slot])
                card_masks[row] = chosen_mask
                play_slot_counts[slot] += 1
                top1_score = math.expm1(float(play_f[row, 0, 0]) * 20.0)
                chosen_score = math.expm1(float(play_f[row, slot, 0]) * 20.0)
                play_score_ratio_sum += chosen_score / max(top1_score, 1.0)
                play_score_ratio_count += 1
                clear_top = float(play_f[row, 0, 2]) == 1.0
                clear_chosen = float(play_f[row, slot, 2]) == 1.0
                if clear_top:
                    play_clear_opportunities += 1
                    if not clear_chosen:
                        play_clear_misses += 1
                chosen_hand_id = int(round(float(play_f[row, slot, 3]) * 11.0))
                if chosen_hand_id == 10:
                    pair_play_count += 1
                    if chosen_mask.bit_count() >= 3:
                        pair_play_ge3_count += 1
            for row in disc_rows:
                cnt = int(disc_c[row])
                if cnt <= 0:
                    subset_missing += 1
                    continue
                slot = int(np.argmax(disc_logits_np[row, :cnt]))
                card_masks[row] = int(disc_m[row, slot])
                disc_slot_counts[slot] += 1
            mask_ms = max(0.0, (time.perf_counter() - t_mask0) * 1000.0)
            batch_ms = (time.perf_counter() - t_dec) * 1000.0

            # Offline diagnostic / safety collectors excluded from pure t2 timing.
            t_diag0 = time.perf_counter()
            row_nan = torch.zeros(k, dtype=torch.bool, device=device)
            row_inf = torch.zeros(k, dtype=torch.bool, device=device)
            for tensor in (
                logits,
                out["pointer_entity_logits"].float(),
                out["play_subset_logits"].float(),
                out["disc_subset_logits"].float(),
                out["value"].float().reshape(k, -1),
            ):
                flat = tensor.reshape(k, -1)
                row_nan |= torch.isnan(flat).any(dim=1)
                row_inf |= torch.isinf(flat).any(dim=1)
            nan_count += int(row_nan.sum().item())
            inf_count += int(row_inf.sum().item())
            if parity_model is not None:
                ref_logits = _model_out(
                    parity_model, g_t, grp_t, cat_t, pad_t, **subset_kwargs,
                    physics_summary=ps_t,
                )["policy_logits"].float()
                diff = float((logits - ref_logits).abs().max().item())
                if diff > runtime_max_logit_diff:
                    runtime_max_logit_diff = diff
            phases_k = global_f[:k, :6].argmax(axis=1)
            hands_left_k = np.rint(global_f[:k, 10] * 6.0).astype(np.int64)
            # Default-on public-state cSell metadata: global g[6]=ante/8,
            # g[9]=dollars/25, boss token[56]=blind.is_boss, and jokers group
            # sticker flags at the selected SellJoker pointer entity slot.
            csell_meta = extract_csell_public_metadata(
                global_f,
                group_f,
                k,
                boss_group_offset=boss_group_offset,
                jokers_group_offset=jokers_group_offset,
                jokers_group_dim=jokers_group_dim,
                entity_slots_np=entity_slots_np,
                token_pad_np=pad_f,
            )
            for at_val in actions_np:
                pointer_type_counts[int(at_val)] += 1
            active_entity_rows = np.isin(
                actions_np, np.asarray(POINTER_ENTITY_ACTION_TYPES, dtype=np.int64)
            )
            pointer_entity_decisions += int(active_entity_rows.sum())
            card_target_bits = card_targets_np & 0xFFFF
            card_rows = card_target_bits != 0
            pointer_card_decisions += int(card_rows.sum())
            if card_rows.any():
                counts = np.bitwise_count(card_target_bits[card_rows].astype(np.uint32))
                pointer_card_selected_total += int(counts.sum())
                pointer_card_max_selected = max(
                    pointer_card_max_selected, int(counts.max())
                )
            active_seeds_k = arena.active_seeds()
            is_verdant_leaf_k = None
            if boss_group_offset >= 0 and verdant_leaf_feat_idx >= 0:
                is_verdant_leaf_k = (
                    group_f[:k, boss_group_offset + verdant_leaf_feat_idx] >= 0.5
                ) & (group_f[:k, boss_group_offset + 57] < 0.5)
            oneshot_tracker.record_batch(
                active_seeds_k,
                phases_k,
                play_f[:k],
                play_c[:k],
                actions_np,
                chosen_play_slot_by_row,
                hands_left_k,
                is_verdant_leaf=is_verdant_leaf_k,
                ante_np=csell_meta["ante_np"],
                dollars_np=csell_meta["dollars_np"],
                is_boss_blind=csell_meta["is_boss_blind_np"],
                sold_joker_valid_np=csell_meta["sold_joker_valid_np"],
                sold_joker_flags_np=csell_meta["sold_joker_flags_np"],
                sold_joker_perish_tally_np=csell_meta[
                    "sold_joker_perish_tally_np"
                ],
            )
            ante_arr_k = csell_meta["ante_np"]
            boss_arr_k = csell_meta["is_boss_blind_np"]
            for row_i in range(k):
                if int(phases_k[row_i]) != 1:
                    continue
                pc_i = int(play_c[row_i])
                if pc_i <= 0:
                    continue
                if not bool((play_f[row_i, :pc_i, 2] >= 0.5).any()):
                    continue
                act_i = int(actions_np[row_i])
                if act_i == 3:
                    si_i = chosen_play_slot_by_row.get(row_i, -1)
                    if 0 <= si_i < pc_i and float(play_f[row_i, si_i, 2]) >= 0.5:
                        continue
                    miss_kind_i = "subset"
                elif act_i == 4:
                    miss_kind_i = "macro_discard"
                elif act_i == 13:
                    miss_kind_i = "macro_sell_joker"
                else:
                    miss_kind_i = "macro_other"
                is_boss_i = bool(boss_arr_k[row_i]) if boss_arr_k is not None else False
                small_slot_i = False
                big_slot_i = False
                boss_slot_i = False
                if (
                    boss_group_offset >= 0
                    and boss_group_offset + 61 < int(group_f.shape[1])
                ):
                    small_slot_i = float(group_f[row_i, boss_group_offset + 59]) >= 0.5
                    big_slot_i = float(group_f[row_i, boss_group_offset + 60]) >= 0.5
                    boss_slot_i = float(group_f[row_i, boss_group_offset + 61]) >= 0.5
                oneshot_breakdown_tracker.record_miss(
                    active_seeds_k[row_i],
                    miss_kind=miss_kind_i,
                    action_type=act_i,
                    ante=(
                        int(ante_arr_k[row_i])
                        if ante_arr_k is not None
                        else None
                    ),
                    hands_left=int(hands_left_k[row_i]),
                    blind_type=decode_blind_type_from_boss_features(
                        is_boss=is_boss_i,
                        is_small_slot=small_slot_i,
                        is_big_slot=big_slot_i,
                        is_boss_slot=boss_slot_i,
                    ),
                )
            val_cal_tracker.record_batch(
                active_seeds_k,
                out["value"].detach().float().cpu().numpy(),
            )
            if pwin_cal_tracker is not None and "p_win_prob" in out:
                pwin_cal_tracker.record_batch(
                    active_seeds_k,
                    out["p_win_prob"].detach().float().cpu().numpy(),
                )
            if repr_collector is not None and not repr_collector.is_full():
                repr_collector.record_batch(out, pad_t, phases_k)
            if dye_collector is not None:
                dye_collector.record_batch(
                    g_t=g_t,
                    grp_t=grp_t,
                    cat_t=cat_t,
                    pad_t=pad_t,
                    action_type_mask_t=action_type_mask_t,
                    ps_t=ps_t,
                    phases_np=phases_k,
                )
            if pm_fh is not None:
                if "p_win_prob" in out:
                    pm_pwin = (
                        out["p_win_prob"].detach().float().cpu().numpy().reshape(-1)
                    )
                    pm_source = "p_win_prob"
                elif "value" in out:
                    pm_val = out["value"].detach().float().cpu().numpy().reshape(-1)
                    pm_pwin = pm_val[:k] if pm_val.size >= k else np.full((k,), np.nan)
                    pm_source = "value"
                else:
                    pm_pwin = np.full((k,), np.nan, dtype=np.float32)
                    pm_source = "none"
                pm_phase_idx = np.argmax(global_f[:k, :6], axis=1)
                pm_round = np.rint(
                    global_f[:k, 7].astype(np.float64) * 24.0
                ).astype(np.int64)
                for row, seed_id in enumerate(active_seeds_k):
                    st = pm_states.setdefault(
                        str(seed_id), {"actions": [], "trajectory": []}
                    )
                    step = len(st["actions"])
                    at_val = int(actions_np[row])
                    phase_val = (
                        pm_phase_names[int(pm_phase_idx[row])]
                        if 0 <= int(pm_phase_idx[row]) < len(pm_phase_names)
                        else "unknown"
                    )
                    st["trajectory"].append(
                        {
                            "step": step,
                            "phase": phase_val,
                            "round": int(pm_round[row]),
                            "p_win": float(pm_pwin[row])
                            if row < pm_pwin.size
                            else float("nan"),
                            "action_type": at_val,
                        }
                    )
                    st["actions"].append(
                        {
                            "action_type": at_val,
                            "entity_slot": int(np.uint8(entity_slots_np[row])),
                            "card_mask": int(np.uint32(card_masks[row])),
                            "target_mask": int(np.uint32(card_targets_np[row])),
                        }
                    )
            diag_ms = max(0.0, (time.perf_counter() - t_diag0) * 1000.0)
        pt_t2_encode_samples.append(enc_ms)
        pt_t2_h2d_samples.append(h2d_ms)
        pt_t2_forward_samples.append(fwd_ms)
        pt_t2_mask_samples.append(mask_ms)
        pt_t2_diag_samples.append(diag_ms)
        pt_t2_policy_samples.append(enc_ms + h2d_ms + fwd_ms + mask_ms)
        arena.step_batch_pointer(
            actions_np.astype(np.uint8),
            entity_slots_np.astype(np.uint8),
            np.ascontiguousarray(card_masks, dtype=np.uint32),
            np.ascontiguousarray(card_targets_np.astype(np.uint32)),
            batch_latency_ms=batch_ms,
        )
        if capture_effort:
            _drain_postmortem()
        steps_done += k
        batches += 1
        if batches % 200 == 0:
            print(
                f"[student-pointer] batches={batches} decisions={steps_done} "
                f"active={arena.active_count} elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )

    if capture_effort:
        _drain_postmortem()
    pm_stack.close()
    pm_fh = None
    summary = json.loads(arena.summary_json())
    outcomes_list = summary.get("outcomes") or []
    missed_oneshot_audit = oneshot_tracker.finalize(outcomes_list)
    missed_oneshot_audit.update(oneshot_breakdown_tracker.finalize(outcomes_list))
    val_metrics = val_cal_tracker.finalize_metrics(outcomes_list)
    val_ece = val_metrics["ece"]
    pwin_metrics = (
        pwin_cal_tracker.finalize_metrics(outcomes_list)
        if pwin_cal_tracker is not None
        else None
    )
    pwin_bins_payload = (
        build_pwin_reliability_from_games(
            pwin_cal_tracker._observed_games(outcomes_list),
            num_bins=10,
        )
        if pwin_cal_tracker is not None
        else {"mean_p_win": None, "pwin_reliability_bins": []}
    )
    val_ece_pwin = pwin_metrics["ece"] if pwin_metrics is not None else None
    val_ece_pwin_g = (
        pwin_metrics["ece_game_weighted"] if pwin_metrics is not None else None
    )
    skip_l2_ratios = compute_skip_l2_ratios(model)
    repr_health = repr_collector.finalize() if repr_collector is not None else None
    if repr_health is not None:
        repr_health["val_ece"] = val_ece
        repr_health["val_ece_game_weighted"] = val_metrics["ece_game_weighted"]
        repr_health["val_brier"] = val_metrics["brier"]
        repr_health["val_brier_game_weighted"] = val_metrics["brier_game_weighted"]
        if val_ece_pwin is not None:
            assert pwin_metrics is not None
            repr_health["val_ece_pwin"] = val_ece_pwin
            repr_health["val_ece_pwin_g"] = val_ece_pwin_g
            repr_health["val_ece_pwin_game_weighted"] = val_ece_pwin_g
            repr_health["val_brier_pwin"] = pwin_metrics["brier"]
            repr_health["val_brier_pwin_game_weighted"] = pwin_metrics[
                "brier_game_weighted"
            ]
            repr_health["val_pwin_mean_pred"] = pwin_metrics.get("mean_pred")
            repr_health["val_pwin_mean_pred_game_weighted"] = pwin_metrics.get(
                "mean_pred_game_weighted"
            )
            repr_health["val_pwin_mean_target"] = pwin_metrics.get("mean_target")
            repr_health["val_pwin_mean_target_game_weighted"] = pwin_metrics.get(
                "mean_target_game_weighted"
            )
            repr_health["val_pwin_reliability"] = pwin_metrics.get("reliability")
            repr_health["val_pwin_reliability_game_weighted"] = pwin_metrics.get(
                "reliability_game_weighted"
            )
            repr_health["mean_p_win"] = pwin_bins_payload["mean_p_win"]
            repr_health["pwin_reliability_bins"] = pwin_bins_payload[
                "pwin_reliability_bins"
            ]
        if skip_l2_ratios:
            repr_health["skip_l2_ratios"] = skip_l2_ratios
    repr_health = attach_v42_branch_norms(repr_health, v42_branch_norms)
    diagnostic_flags = compute_eval_diagnostic_flags(
        games=int(summary.get("games", args.games)),
        missed_oneshot_audit=missed_oneshot_audit,
        repr_health=repr_health,
    )
    dye_batches = dye_collector.build_batches() if dye_collector is not None else []
    counterfactual_tv, neural_utilization_gate = run_counterfactual_dye_probe(
        model,
        device,
        dye_batches,
        repr_health=repr_health,
        checkpoint_online_state=checkpoint_online_state,
    )
    ps_version_out = int(
        getattr(model, "physics_summary_version", PHYSICS_SUMMARY_VERSION_LEGACY)
    )
    trunc, _trunc_delta, trunc_telemetry, _trunc_warning = (
        build_truncation_eval_telemetry(
            summary.get("token_truncation"),
            context=f"eval_student_pointer games={int(summary.get('games', args.games))}",
        )
    )
    attempts = int(summary.get("card_mask_attempts", 0))
    fallbacks = int(summary.get("card_mask_fallbacks", 0))
    play_total = int(sum(play_slot_counts))
    disc_total = int(sum(disc_slot_counts))
    play_nonzero_total = int(play_total - play_slot_counts[0])
    play_slot_nonzero_pct = round(100.0 * play_nonzero_total / max(1, play_total), 3)
    pair_digging_rate = (
        pair_play_ge3_count / pair_play_count if pair_play_count else 0.0
    )
    mean_score_ratio = (
        play_score_ratio_sum / play_score_ratio_count
        if play_score_ratio_count
        else 0.0
    )
    blind_clear_miss_rate_pct = (
        100.0 * play_clear_misses / play_clear_opportunities
        if play_clear_opportunities
        else 0.0
    )
    def nonzero(counts: list[int]) -> list[int]:
        return [i for i, v in enumerate(counts) if i > 0 and v > 0]

    result = {
        "player": "student",
        "policy_head_mode": "pointer_v1",
        "games": int(summary.get("games", args.games)),
        "seed_prefix": summary.get("seed_prefix", args.seed_prefix),
        "seed_start": int(args.seed_start),
        "max_steps": int(args.max_steps),
        "stop_on_win": bool(getattr(args, "stop_on_win", False)),
        "wins": int(summary.get("wins", 0)),
        "win_rate_pct": round(100.0 * float(summary.get("win_rate", 0.0)), 2),
        "mean_ante": round(float(summary.get("mean_ante", 0.0)), 3),
        "mean_steps": round(float(summary.get("mean_episode_len", 0.0)), 1),
        "mean_blinds_beaten": round(float(summary.get("mean_blinds_beaten", 0.0)), 3),
        "refused_actions": int(summary.get("refused_actions", 0)),
        "guard_overrides": int(summary.get("guard_overrides", 0)),
        "truncated_games": int(summary.get("softlocks", 0)),
        "softlocks": int(summary.get("softlocks", 0)),
        "latency_p50_ms": round(float(summary.get("latency_p50_ms", 0.0)), 4),
        "latency_p95_ms": round(float(summary.get("latency_p95_ms", 0.0)), 4),
        "latency_p99_ms": round(
            float(summary.get("latency_p99_ms", summary.get("latency_p95_ms", 0.0))),
            4,
        ),
        "latency_mean_ms": round(float(summary.get("mean_decision_latency_ms", 0.0)), 4),
        "batch_decisions": batches,
        "batch_mean_size": round(steps_done / max(1, batches), 2),
        "elapsed_s": round(float(summary.get("elapsed_s", time.monotonic() - t0)), 2),
        "truncation": trunc,
        "token_truncation_total": int(trunc.get("total", 0)),
        "token_truncation_telemetry": trunc_telemetry,
        "card_mask_attempts": attempts,
        "card_mask_fallbacks": fallbacks,
        "card_mask_fallback_rate_pct": (
            round(100.0 * fallbacks / attempts, 4) if attempts else 0.0
        ),
        "subset_select_mode": True,
        "optimize_order": bool(getattr(args, "optimize_order", False)),
        "disable_auto_joker_swaps": bool(
            getattr(args, "disable_auto_joker_swaps", False)
        ),
        "order_optimization": summary.get("order_optimization"),
        "auto_joker_swap": summary.get("auto_joker_swap"),
        "hand_score": summary.get("hand_score"),
        "runtime_max_logit_diff": float(runtime_max_logit_diff),
        "nan_count": int(nan_count),
        "inf_count": int(inf_count),
        "missed_oneshot_audit": missed_oneshot_audit,
        "combat_sell_joker_count": int(
            missed_oneshot_audit.get("combat_sell_joker_count", 0)
        ),
        "val_ece": val_ece,
        "val_ece_game_weighted": val_metrics["ece_game_weighted"],
        "val_brier": val_metrics["brier"],
        "val_brier_game_weighted": val_metrics["brier_game_weighted"],
        "val_ece_pwin": val_ece_pwin,
        "val_ece_pwin_g": val_ece_pwin_g,
        "val_ece_pwin_game_weighted": val_ece_pwin_g,
        "val_brier_pwin": (
            pwin_metrics["brier"] if pwin_metrics is not None else None
        ),
        "val_brier_pwin_game_weighted": (
            pwin_metrics["brier_game_weighted"] if pwin_metrics is not None else None
        ),
        "val_pwin_mean_pred": (
            pwin_metrics.get("mean_pred") if pwin_metrics is not None else None
        ),
        "val_pwin_mean_pred_game_weighted": (
            pwin_metrics.get("mean_pred_game_weighted")
            if pwin_metrics is not None
            else None
        ),
        "val_pwin_mean_target": (
            pwin_metrics.get("mean_target") if pwin_metrics is not None else None
        ),
        "val_pwin_mean_target_game_weighted": (
            pwin_metrics.get("mean_target_game_weighted")
            if pwin_metrics is not None
            else None
        ),
        "val_pwin_reliability": (
            pwin_metrics.get("reliability") if pwin_metrics is not None else []
        ),
        "val_pwin_reliability_game_weighted": (
            pwin_metrics.get("reliability_game_weighted")
            if pwin_metrics is not None
            else []
        ),
        "mean_p_win": pwin_bins_payload["mean_p_win"],
        "pwin_reliability_bins": pwin_bins_payload["pwin_reliability_bins"],
        "skip_l2_ratios": skip_l2_ratios or None,
        "physics_summary_version": ps_version_out,
        "counterfactual_tv": counterfactual_tv,
        "neural_utilization_gate": neural_utilization_gate,
        "repr_health": repr_health,
        "diagnostic_flags": diagnostic_flags,
        "pointer_telemetry": {
            "action_type_counts": {
                str(i): int(v) for i, v in enumerate(pointer_type_counts) if v > 0
            },
            "entity_decisions": int(pointer_entity_decisions),
            "card_decisions": int(pointer_card_decisions),
            "card_selected_total": int(pointer_card_selected_total),
            "card_max_selected": int(pointer_card_max_selected),
            "card_max_steps": int(POINTER_CARD_MAX_STEPS),
        },
        "subset_counts": {
            "play_total": play_total,
            "play_slot_counts": play_slot_counts,
            "play_nonzero": play_nonzero_total,
            "play_nonzero_indices": nonzero(play_slot_counts),
            "play_slot_nonzero_pct": play_slot_nonzero_pct,
            "discard_total": disc_total,
            "discard_slot_counts": disc_slot_counts,
            "discard_nonzero": int(disc_total - disc_slot_counts[0]),
            "discard_nonzero_indices": nonzero(disc_slot_counts),
            "subset_missing": int(subset_missing),
        },
        "play_slot_nonzero_pct": play_slot_nonzero_pct,
        "pair_digging_rate": round(pair_digging_rate, 6),
        "mean_score_ratio": round(mean_score_ratio, 6),
        "blind_clear_miss_rate_pct": round(blind_clear_miss_rate_pct, 4),
        "play_selection_telemetry": {
            "play_decisions": play_total,
            "play_slot_nonzero": play_nonzero_total,
            "play_slot_nonzero_pct": play_slot_nonzero_pct,
            "pair_plays": int(pair_play_count),
            "pair_plays_ge3": int(pair_play_ge3_count),
            "pair_digging_rate": round(pair_digging_rate, 6),
            "score_ratio_samples": int(play_score_ratio_count),
            "mean_score_ratio": round(mean_score_ratio, 6),
            "clear_opportunities": int(play_clear_opportunities),
            "clear_misses": int(play_clear_misses),
            "blind_clear_miss_rate_pct": round(blind_clear_miss_rate_pct, 4),
        },
        "failure_telemetry": summary.get("failure_telemetry"),
        "card_telemetry": summary.get("card_telemetry"),
        "winning_hand_type_counts": summary.get("winning_hand_type_counts", {}),
        "outcomes": summary.get("outcomes", []),
    }
    result["sla"] = build_sla_report(
        softlocks=int(result["softlocks"]),
        refused_actions=int(result["refused_actions"]),
        max_logit_diff=float(result["runtime_max_logit_diff"]),
        latency_p95_ms=float(result["latency_p95_ms"]),
        nan_count=int(result.get("nan_count", 0)),
        inf_count=int(result.get("inf_count", 0)),
    )
    result["latency_tiers"] = _build_arena_latency_tiers(
        mode="arena_batch",
        batch_size_mean=float(result["batch_mean_size"]),
        synced=pt_t2_synced,
        t2_policy_ms=pt_t2_policy_samples,
        native_encode_ms=pt_t2_encode_samples,
        h2d_ms=pt_t2_h2d_samples,
        model_forward_ms=pt_t2_forward_samples,
        mask_decode_ms=pt_t2_mask_samples,
        diag_overhead_excluded_ms=pt_t2_diag_samples,
    )
    effort_payload = summarize_effort_records(
        effort_records, enabled=effort_metrics_enabled
    )
    games_n = int(summary.get("games", args.games))
    csell_events = int(
        missed_oneshot_audit.get("combat_sell_joker_count", 0)
    )
    csell_runs = int(missed_oneshot_audit.get("combat_sell_joker_runs", 0))
    result["effort_metrics"] = effort_payload["metrics"]
    result["effort_summary"] = {
        "enabled": bool(effort_metrics_enabled),
        "available": bool(effort_payload["available"]),
        "lost_records": int(effort_payload["lost_records"]),
        "csell_events": int(csell_events),
        "csell_runs": int(csell_runs),
        "csell_run_ratio": round(csell_runs / max(1, games_n), 6),
        "csell_run_pct": round(100.0 * csell_runs / max(1, games_n), 2),
    }
    if save_postmortem:
        result["postmortem"] = {
            "file": Path(str(save_postmortem)).name,
            "lost_records": int(pm_written),
        }
    result["strategic_diversity"] = compute_strategic_diversity_scorecard(result)
    result["telemetry_sanity"] = telemetry_sanity_check(result, kind="eval")
    return result


def _run_teacher_native(
    *,
    teacher: Any,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    n_slots = max(1, min(int(args.n_slots), int(args.games)))
    n_threads = max(1, min(int(args.n_threads), n_slots))
    arena = NativeEvalArena(
        n_games=int(args.games),
        seed_prefix=args.seed_prefix,
        seed_offset=int(args.seed_start),
        stake=int(args.stake),
        n_slots=n_slots,
        n_threads=n_threads,
        max_steps=int(args.max_steps),
        num_macro_actions=NUM_MACRO_ACTIONS,
        stop_on_win=bool(getattr(args, "stop_on_win", False)),
        optimize_order=bool(getattr(args, "optimize_order", False)),
        obs_version=normalize_obs_version(getattr(args, "obs_version", DEFAULT_OBS_VERSION)),
        deck=str(getattr(args, "deck", "b_red") or "b_red"),
        back=getattr(args, "back", None),
    )
    max_slots = int(arena.max_slots)
    obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
    masks = np.empty((max_slots, NUM_MACRO_ACTIONS), dtype=np.uint8)
    policy = teacher.policy
    policy.eval()
    t0 = time.monotonic()
    batches = 0
    while not arena.is_done:
        k = int(arena.write_batch_into(obs, masks))
        if k <= 0:
            break
        obs_t = torch.from_numpy(obs[:k]).to(device)
        mask_t = torch.from_numpy(masks[:k].view(np.bool_)).to(device)
        t_dec = time.perf_counter()
        with torch.no_grad():
            logits, _values = teacher_logits_and_value(policy, obs_t)
            actions_t = logits.masked_fill(~mask_t, -1e9).argmax(dim=-1)
        batch_ms = (time.perf_counter() - t_dec) * 1000.0
        actions = actions_t.detach().cpu().numpy().astype(np.int64, copy=False)
        arena.step_batch_i64(actions, batch_latency_ms=batch_ms)
        batches += 1
        if batches % 200 == 0:
            print(
                f"[teacher] batches={batches} active={arena.active_count} "
                f"elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )
    summary = json.loads(arena.summary_json())
    return {
        "player": "teacher",
        "games": int(summary.get("games", args.games)),
        "seed_prefix": summary.get("seed_prefix", args.seed_prefix),
        "seed_start": int(args.seed_start),
        "max_steps": int(args.max_steps),
        "stop_on_win": bool(getattr(args, "stop_on_win", False)),
        "wins": int(summary.get("wins", 0)),
        "win_rate_pct": round(100.0 * float(summary.get("win_rate", 0.0)), 2),
        "mean_ante": round(float(summary.get("mean_ante", 0.0)), 3),
        "mean_steps": round(float(summary.get("mean_episode_len", 0.0)), 1),
        "mean_blinds_beaten": round(float(summary.get("mean_blinds_beaten", 0.0)), 3),
        "refused_actions": int(summary.get("refused_actions", 0)),
        "guard_overrides": int(summary.get("guard_overrides", 0)),
        "truncated_games": int(summary.get("softlocks", 0)),
        "softlocks": int(summary.get("softlocks", 0)),
        "latency_p50_ms": round(float(summary.get("latency_p50_ms", 0.0)), 4),
        "latency_p95_ms": round(float(summary.get("latency_p95_ms", 0.0)), 4),
        "latency_p99_ms": round(
            float(summary.get("latency_p99_ms", summary.get("latency_p95_ms", 0.0))),
            4,
        ),
        "latency_mean_ms": round(float(summary.get("mean_decision_latency_ms", 0.0)), 4),
        "batch_decisions": batches,
        "elapsed_s": round(float(summary.get("elapsed_s", time.monotonic() - t0)), 2),
        "optimize_order": bool(getattr(args, "optimize_order", False)),
        "order_optimization": summary.get("order_optimization"),
        "truncation": {},
        "failure_telemetry": summary.get("failure_telemetry"),
        "card_telemetry": summary.get("card_telemetry"),
        "outcomes": summary.get("outcomes", []),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/entity_token_2l_distill.pt"),
    )
    parser.add_argument(
        "--obs-version",
        choices=OBS_VERSION_CHOICES,
        default=DEFAULT_OBS_VERSION,
        help=(
            f"Expected checkpoint observation layout version "
            f"(default {DEFAULT_OBS_VERSION})."
        ),
    )
    parser.add_argument(
        "--deck",
        default="b_red",
        help="Deck/back center key for native evaluation (default b_red).",
    )
    parser.add_argument(
        "--back",
        default=None,
        help="Optional back center alias overriding --deck (default None -> use --deck).",
    )
    parser.add_argument("--teacher", type=Path, default=Path("artifacts/mlp_v2_pbt_champion.zip"))
    parser.add_argument(
        "--infer-bin",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "target" / "release" / "balatro-infer",
    )
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed-prefix", default="FSD_BENCH_")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--stake", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--teacher-device", default="cpu")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--n-slots", type=int, default=64)
    parser.add_argument("--n-threads", type=int, default=16)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--compare-teacher", action="store_true")
    parser.add_argument(
        "--stop-on-win",
        action="store_true",
        help="End an episode at the Ante-8 win transition instead of playing Endless.",
    )
    parser.add_argument(
        "--subset-select-mode",
        action="store_true",
        help=(
            "Score pure-physics Play/Discard subset masks with the subset scorer and "
            "step the arena with the selected subset card mask."
        ),
    )
    parser.add_argument(
        "--policy-head-mode",
        choices=["phase_multi", "pointer_v1"],
        default="phase_multi",
        help=(
            "Expected policy head mode (default 'phase_multi'). "
            "'pointer_v1' routes through the native pointer arena (17-way action type + "
            "entity pointer + hand-card target pointer)."
        ),
    )
    parser.add_argument(
        "--parity-checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional baseline checkpoint whose macro policy logits are compared "
            "against the evaluated model each batch."
        ),
    )
    parser.add_argument(
        "--optimize-order",
        action="store_true",
        help=(
            "Enable pure-physics legal joker/card order optimization "
            "(exhaustive for <=5 jokers and 2..=5 played cards; hill-climb >5 jokers)."
        ),
    )
    parser.add_argument(
        "--disable-auto-joker-swaps",
        action="store_true",
        default=False,
        help=(
            "Audit-only: disable legacy Rust auto SwapJokersRight loop "
            "(default OFF keeps auto joker swaps ON)."
        ),
    )
    parser.add_argument(
        "--repr-health",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Collect lightweight eval-time representation/readout health probe "
            "(max 512 Blind + 512 Shop/Pack states; default True)."
        ),
    )
    parser.add_argument(
        "--use-ema-eval",
        action="store_true",
        default=False,
        help="Evaluate ema_state_dict weights instead of online state_dict.",
    )
    parser.add_argument(
        "--use-post-readout-queries",
        action="store_true",
        default=False,
        help="Override/enable post-encoder learned query readout on load (0-ULP warm-start).",
    )
    parser.add_argument(
        "--num-readout-queries",
        type=int,
        default=4,
        help="Learned readout query count when --use-post-readout-queries is set (default 4).",
    )
    parser.add_argument(
        "--use-split-phase-heads",
        action="store_true",
        default=False,
        help="Override/enable split Combat/Shop heads on load (0-ULP warm-start).",
    )
    parser.add_argument(
        "--readout-fuse-mode",
        choices=["add", "concat"],
        default=None,
        help="Override readout fusion mode ('add' or 'concat') on load.",
    )
    parser.add_argument(
        "--use-physics-skip",
        action="store_true",
        default=False,
        help="Override/enable v34 physics_summary head skip on load (0-ULP warm-start).",
    )
    parser.add_argument(
        "--physics-skip-dim",
        type=int,
        default=None,
        help="Optional physics_summary width override on load.",
    )
    parser.add_argument(
        "--physics-summary-version",
        type=int,
        choices=[PHYSICS_SUMMARY_VERSION_LEGACY, PHYSICS_SUMMARY_VERSION_H3],
        default=None,
        help=(
            "Optional physics_summary version override on load (default None preserves "
            "the checkpoint metadata; v1 legacy checkpoints mask slots 50..63)."
        ),
    )
    parser.add_argument(
        "--allow-physics-summary-v1-to-v2-warmstart",
        action="store_true",
        help=(
            "Explicitly allow a v1->v2 physics_summary warm-start on eval load."
        ),
    )
    parser.add_argument(
        "--use-v41-cls-readout",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Optional override for v41-1 multi-level CLS+mean_pool readout head "
            "(default None preserves checkpoint metadata)."
        ),
    )
    parser.add_argument(
        "--v41-cls-readout-init-std",
        type=float,
        default=None,
        help=(
            "Optional override for v41_cls_readout_init_std on load "
            "(default None preserves checkpoint metadata)."
        ),
    )
    parser.add_argument(
        "--use-v41-new-feature-adapter",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Optional override for v41-1 direct new-feature residual adapters "
            "(default None preserves checkpoint metadata)."
        ),
    )
    parser.add_argument(
        "--v41-new-feature-init-std",
        type=float,
        default=None,
        help=(
            "Optional override for v41_new_feature_init_std on load "
            "(default None preserves checkpoint metadata)."
        ),
    )
    parser.add_argument(
        "--v42-readout-mode",
        type=str,
        choices=("legacy", "replace", "direct_pool_replace", "balance_gate"),
        default=None,
        help=(
            "Optional override for v42_readout_mode on load "
            "(default None preserves checkpoint metadata)."
        ),
    )
    parser.add_argument(
        "--v42-readout-gate-init",
        type=float,
        default=None,
        help=(
            "Optional override for v42_readout_gate_init on load "
            "(default None preserves checkpoint metadata)."
        ),
    )
    parser.add_argument(
        "--save-postmortem",
        type=Path,
        default=None,
        help=(
            "Opt-in loss-episode postmortem sidecar path (.jsonl.gz); streams "
            "read-only snapshot/action-history diagnostics; default None (OFF)."
        ),
    )
    parser.add_argument(
        "--effort-metrics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Collect loss-episode physical effort/dignity metrics in eval JSON by "
            "default for pointer_v1 (final_blind_score_ratio, "
            "final_hand_effort_current/retained, joker_count_drop, cSell summary); "
            "use --no-effort-metrics to opt out."
        ),
    )
    parser.add_argument(
        "--allow-sealed-holdout-stage-d",
        action="store_true",
        help=(
            "Explicit opt-in permitting GOLD_HOLDOUT*/SEALED_HOLDOUT* seed prefixes "
            "for final Stage D evaluation only. Never allowed with --save-postmortem."
        ),
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    validate_eval_seed_window(
        str(getattr(args, "seed_prefix", "")),
        int(args.seed_start),
        int(args.games),
    )
    seed_prefix_str = str(getattr(args, "seed_prefix", ""))
    if not bool(getattr(args, "allow_sealed_holdout_stage_d", False)):
        try:
            validate_postmortem_seed(seed_prefix_str)
        except ValueError as exc:
            raise ValueError(
                f"--seed-prefix refused: {exc}; pass "
                "--allow-sealed-holdout-stage-d only for final Stage D evaluation"
            ) from exc
    if int(args.torch_threads) > 0:
        torch.set_num_threads(int(args.torch_threads))
    requested_version = normalize_obs_version(args.obs_version)
    device_name = args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    requested_head_mode = str(getattr(args, "policy_head_mode", "phase_multi"))
    if requested_head_mode not in ("phase_multi", "pointer_v1"):
        raise ValueError(
            f"Unsupported --policy-head-mode {requested_head_mode!r}; "
            "expected 'phase_multi' or 'pointer_v1'"
        )
    raw_ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    raw_cfg = dict(raw_ckpt.get("config") or {})
    del raw_ckpt
    ensure_policy_head_mode_match(
        raw_cfg, requested_head_mode, source=str(args.checkpoint)
    )
    effective_head_mode = requested_head_mode
    if getattr(args, "save_postmortem", None) and effective_head_mode != "pointer_v1":
        raise ValueError("--save-postmortem requires --policy-head-mode pointer_v1")
    if getattr(args, "save_postmortem", None):
        try:
            validate_postmortem_seed(str(getattr(args, "seed_prefix", "")))
        except ValueError as exc:
            raise ValueError(f"--save-postmortem refused: {exc}") from exc
    want_post_readout = bool(getattr(args, "use_post_readout_queries", False))
    want_num_queries = int(getattr(args, "num_readout_queries", 4) or 4)
    want_split_heads = bool(getattr(args, "use_split_phase_heads", False))
    want_readout_fuse = getattr(args, "readout_fuse_mode", None)
    want_physics_skip = bool(getattr(args, "use_physics_skip", False))
    want_physics_skip_dim = getattr(args, "physics_skip_dim", None)
    want_ps_version = getattr(args, "physics_summary_version", None)
    allow_ps_upgrade = bool(
        getattr(args, "allow_physics_summary_v1_to_v2_warmstart", False)
    )
    want_v41_cls_readout = getattr(args, "use_v41_cls_readout", None)
    want_v41_cls_readout_init_std = getattr(args, "v41_cls_readout_init_std", None)
    want_v41_new_feat_adapter = getattr(args, "use_v41_new_feature_adapter", None)
    want_v41_new_feat_init_std = getattr(args, "v41_new_feature_init_std", None)
    want_v42_readout_mode = getattr(args, "v42_readout_mode", None)
    want_v42_readout_gate_init = getattr(args, "v42_readout_gate_init", None)
    if want_physics_skip:
        want_split_heads = True
    want_ema = bool(getattr(args, "use_ema_eval", False))
    _online: dict[str, Any] | None = None
    if effective_head_mode == "pointer_v1":
        if args.subset_select_mode:
            print(
                "[eval] --subset-select-mode is implied by pointer_v1; ignoring flag",
                flush=True,
            )
        model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
            args.checkpoint,
            device=device,
            dropout=0.0,
            enable_subset_scorer=True,
            policy_head_mode="pointer_v1",
            use_post_readout_queries=True if want_post_readout else None,
            num_readout_queries=want_num_queries if want_post_readout else None,
            use_split_phase_heads=True if want_split_heads else None,
            readout_fuse_mode=(
                str(want_readout_fuse) if want_readout_fuse is not None else None
            ),
            use_physics_skip=True if want_physics_skip else None,
            physics_skip_dim=(
                int(want_physics_skip_dim) if want_physics_skip_dim is not None else None
            ),
            physics_summary_version=want_ps_version,
            allow_physics_summary_v1_to_v2_warmstart=allow_ps_upgrade,
            use_v41_cls_readout=want_v41_cls_readout,
            v41_cls_readout_init_std=want_v41_cls_readout_init_std,
            use_v41_new_feature_adapter=want_v41_new_feat_adapter,
            v41_new_feature_init_std=want_v41_new_feat_init_std,
            v42_readout_mode=want_v42_readout_mode,
            v42_readout_gate_init=want_v42_readout_gate_init,
            use_ema=want_ema,
        )
        ensure_obs_version_match(cfg, requested_version, source=str(args.checkpoint))
        model.use_bf16_autocast = False
        model.eval()
    elif args.subset_select_mode:
        model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
            args.checkpoint,
            device=device,
            dropout=0.0,
            enable_subset_scorer=True,
            use_post_readout_queries=True if want_post_readout else None,
            num_readout_queries=want_num_queries if want_post_readout else None,
            use_split_phase_heads=True if want_split_heads else None,
            readout_fuse_mode=(
                str(want_readout_fuse) if want_readout_fuse is not None else None
            ),
            use_physics_skip=True if want_physics_skip else None,
            physics_skip_dim=(
                int(want_physics_skip_dim) if want_physics_skip_dim is not None else None
            ),
            physics_summary_version=want_ps_version,
            allow_physics_summary_v1_to_v2_warmstart=allow_ps_upgrade,
            use_v41_cls_readout=want_v41_cls_readout,
            v41_cls_readout_init_std=want_v41_cls_readout_init_std,
            use_v41_new_feature_adapter=want_v41_new_feat_adapter,
            v41_new_feature_init_std=want_v41_new_feat_init_std,
            v42_readout_mode=want_v42_readout_mode,
            v42_readout_gate_init=want_v42_readout_gate_init,
            use_ema=want_ema,
        )
        ensure_obs_version_match(cfg, requested_version, source=str(args.checkpoint))
        model.use_bf16_autocast = False
        model.eval()
    else:
        if (
            want_ps_version is not None
            or allow_ps_upgrade
            or want_post_readout
            or want_split_heads
            or want_physics_skip
            or want_v41_cls_readout is not None
            or want_v41_new_feat_adapter is not None
            or want_v42_readout_mode is not None
        ):
            model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
                args.checkpoint,
                device=device,
                dropout=0.0,
                use_post_readout_queries=True if want_post_readout else None,
                num_readout_queries=want_num_queries if want_post_readout else None,
                use_split_phase_heads=True if want_split_heads else None,
                readout_fuse_mode=(
                    str(want_readout_fuse) if want_readout_fuse is not None else None
                ),
                use_physics_skip=True if want_physics_skip else None,
                physics_skip_dim=(
                    int(want_physics_skip_dim) if want_physics_skip_dim is not None else None
                ),
                physics_summary_version=want_ps_version,
                allow_physics_summary_v1_to_v2_warmstart=allow_ps_upgrade,
                use_v41_cls_readout=want_v41_cls_readout,
                v41_cls_readout_init_std=want_v41_cls_readout_init_std,
                use_v41_new_feature_adapter=want_v41_new_feat_adapter,
                v41_new_feature_init_std=want_v41_new_feat_init_std,
                v42_readout_mode=want_v42_readout_mode,
                v42_readout_gate_init=want_v42_readout_gate_init,
                use_ema=want_ema,
            )
        else:
            model, cfg = load_token_model(args.checkpoint, device, use_ema=want_ema)
        ensure_obs_version_match(cfg, requested_version, source=str(args.checkpoint))
    model_head_mode = str(getattr(model, "policy_head_mode", "phase_multi"))
    if effective_head_mode == "pointer_v1":
        if model_head_mode != "pointer_v1":
            raise RuntimeError(
                f"policy_head_mode mismatch after load: model is {model_head_mode!r} "
                "but effective mode is 'pointer_v1'"
            )
    elif (
        "policy_head_mode" in raw_cfg
        and model_head_mode != effective_head_mode
    ):
        raise RuntimeError(
            f"policy_head_mode mismatch after load: model is {model_head_mode!r} "
            f"but effective mode is {effective_head_mode!r}"
        )
    max_logit_diff = check_fixture_logit_parity(model, device, requested_version)
    parity_model = None
    if args.parity_checkpoint is not None:
        parity_model, _ = load_token_model(args.parity_checkpoint, device)
        parity_model.use_bf16_autocast = False
        parity_model.eval()
        if (
            effective_head_mode == "pointer_v1"
            and getattr(parity_model, "policy_head_mode", "") != "pointer_v1"
        ):
            raise RuntimeError(
                "--parity-checkpoint must be a pointer_v1 checkpoint when evaluating "
                "pointer_v1"
            )
    teacher = None
    if args.compare_teacher:
        from sb3_contrib import MaskablePPO

        teacher = MaskablePPO.load(str(args.teacher), device=args.teacher_device)

    results: dict[str, Any] = {}
    if effective_head_mode == "pointer_v1":
        results["student"] = _run_student_pointer_native(
            model=model,
            device=device,
            args=args,
            parity_model=parity_model,
            checkpoint_online_state=_online,
        )
    else:
        results["student"] = _run_student_native(
            model=model, device=device, args=args, parity_model=parity_model
        )
    student = results["student"]
    from balatro_fsd.diagnostics.repr_health import v42_readout_gate_stats

    student["v42_readout_gate_stats"] = v42_readout_gate_stats(model)
    combined_max_diff = max(
        float(max_logit_diff),
        float(student.get("runtime_max_logit_diff", 0.0)),
    )
    student["sla"] = build_sla_report(
        softlocks=int(student.get("softlocks", 0)),
        refused_actions=int(student.get("refused_actions", 0)),
        max_logit_diff=combined_max_diff,
        latency_p95_ms=float(student.get("latency_p95_ms", 0.0)),
        nan_count=int(student.get("nan_count", 0)),
        inf_count=int(student.get("inf_count", 0)),
    )
    if args.compare_teacher:
        assert teacher is not None
        results["teacher"] = _run_teacher_native(
            teacher=teacher, device=torch.device(args.teacher_device), args=args
        )
    summary = {
        "checkpoint": public_path_label(args.checkpoint),
        "teacher": public_path_label(args.teacher),
        "infer_bin": public_path_label(args.infer_bin),
        "max_logit_diff": max_logit_diff,
        "policy_head_mode": effective_head_mode,
        "deck": str(getattr(args, "deck", "b_red") or "b_red"),
        "back": getattr(args, "back", None),
        "config": cfg,
        "results": results,
    }
    out_path = args.out or args.checkpoint.with_suffix(".eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    compact = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("outcomes", "failure_telemetry")}
        for k, v in results.items()
    }
    print(json.dumps(compact, indent=2), flush=True)
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
