"""Single-checkpoint CPU evaluation for compare_checkpoints."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from balatro_fsd._native import NativeEvalArena
from balatro_fsd.diagnostics.eval_diversity import EvalDiversityTracker
from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker
from balatro_fsd.eval.promotion_stats import (
    SAFETY_LATENCY_P95_SLA_MS,
    _exact_nonneg_int,
    _finite,
    summarize_checkpoint_result,
    validate_compare_seed_prefix,
)
from balatro_fsd.review.seed_registry import (
    UNSEEN_PREFIX,
    SeedWindowRegistry,
    validate_eval_seed_window,
)
from balatro_fsd.training.checkpoint import (
    checkpoint_obs_version,
    load_token_checkpoint,
)
from balatro_fsd.training.encoder import HYBRID_OBS_DIM
from balatro_fsd.training.obs_versions import (
    ENTITY_SLOTS,
    GROUP_MAX_SLOTS,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_dims_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.policy_math import sample_pointer_policy
from balatro_fsd.training.token_encoder import (
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
)
from balatro_fsd.training.token_model import (
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
)
from balatro_fsd.training.token_online import (
    native_token_tensors,
    slice_token_inputs_for_model,
)
from balatro_fsd.training.vocab import BOSS_BLIND_KEYS

NUM_MACRO_ACTIONS = 36
CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS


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
    deck: str = "b_red",
    registry: SeedWindowRegistry | None = None,
) -> dict[str, Any]:
    """Run one pointer_v1 checkpoint on identical CPU seeds and summarize."""
    prefix = validate_compare_seed_prefix(seed_prefix)
    deck_key = str(deck or "").strip()
    if not deck_key:
        raise ValueError("deck must be a non-empty deck key")
    if int(num_seeds) < 1:
        raise ValueError("num_seeds must be >= 1")
    if int(seeds_start) < 0:
        raise ValueError("seeds_start must be >= 0")
    if prefix == UNSEEN_PREFIX:
        validate_eval_seed_window(
            prefix,
            int(seeds_start),
            int(num_seeds),
            registry=registry,
        )
    torch.set_num_threads(max(1, int(torch_threads)))
    device = torch.device(device_name)
    try:
        model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
            Path(checkpoint),
            device=device,
            dropout=0.0,
            enable_subset_scorer=True,
            policy_head_mode="pointer_v1",
            use_ema=bool(use_ema),
        )
    except Exception as exc:
        detail = str(exc)
        if len(detail) > 240:
            detail = detail[:240] + "..."
        raise ValueError(
            f"failed to load checkpoint {Path(str(checkpoint)).name}: "
            f"{type(exc).__name__}: {detail}"
        ) from exc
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
        deck=deck_key,
        back=None,
    )
    arena.enable_postmortem_capture()
    max_slots = int(arena.max_slots)
    obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
    masks = np.empty((max_slots, NUM_MACRO_ACTIONS), dtype=np.uint8)
    model_global_dim = int(
        getattr(
            model,
            "global_token_dim",
            global_token_dim_for_version(requested_version),
        )
    )
    model_group_dims = getattr(
        model, "group_dims", group_dims_for_version(requested_version)
    )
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
    diversity_tracker = EvalDiversityTracker()
    nan_count = 0
    inf_count = 0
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
        play_masks_t = torch.from_numpy(
            np.ascontiguousarray(play_m[:k], dtype=np.int64)
        ).to(device)
        play_counts_t = torch.from_numpy(
            np.ascontiguousarray(play_c[:k], dtype=np.int64)
        ).to(device)
        disc_masks_t = torch.from_numpy(
            np.ascontiguousarray(disc_m[:k], dtype=np.int64)
        ).to(device)
        disc_counts_t = torch.from_numpy(
            np.ascontiguousarray(disc_c[:k], dtype=np.int64)
        ).to(device)
        subset_kwargs = {
            "play_masks": play_masks_t,
            "play_feats": torch.from_numpy(play_f[:k]).to(device),
            "play_counts": play_counts_t,
            "disc_masks": disc_masks_t,
            "disc_feats": torch.from_numpy(disc_f[:k]).to(device),
            "disc_counts": disc_counts_t,
        }
        at_bits = np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)
        action_type_mask_t = torch.from_numpy(
            ((action_type_mask_buf[:k, None] >> at_bits[None, :]) & np.uint32(1)).astype(bool)
        ).to(device)
        ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
        entity_mask_t = torch.from_numpy(
            ((entity_mask_buf[:k, :, None] >> ent_shifts[None, None, :])
             & np.uint64(1)).astype(bool)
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
            row_nan = torch.zeros(k, dtype=torch.bool, device=device)
            row_inf = torch.zeros(k, dtype=torch.bool, device=device)
            for tensor in (
                out["policy_logits"].float(),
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
                .detach().cpu().numpy().astype(np.int64, copy=False)
            )
            entity_slots_np = (
                pointer_sample["entity_slots"]
                .detach().cpu().numpy().astype(np.int64, copy=False)
            )
            card_targets_np = (
                pointer_sample["card_targets"]
                .detach().cpu().numpy().astype(np.int64, copy=False)
            )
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
            active_seeds_k = arena.active_seeds()
            tracker.record_batch(
                active_seeds_k,
                phases_k,
                play_f[:k],
                play_c[:k],
                actions_np,
                chosen_play_slot_by_row,
                hands_left_k,
                is_verdant_leaf=is_verdant_leaf_k,
            )
            diversity_tracker.record_batch(
                active_seeds_k,
                actions_np,
                cat_f=cat_f[:k],
                pad_f=pad_f[:k],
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
    diversity = diversity_tracker.finalize(outcomes)
    raw_records = json.loads(arena.take_postmortem_records_json())
    refused = _exact_nonneg_int(summary.get("refused_actions"))
    softlocks = _exact_nonneg_int(summary.get("softlocks"))
    latency_p95 = _finite(summary.get("latency_p95_ms"))
    sla_passed = bool(
        latency_p95 is not None
        and latency_p95 <= SAFETY_LATENCY_P95_SLA_MS
        and refused == 0
        and softlocks == 0
        and int(nan_count) == 0
        and int(inf_count) == 0
    )
    safety = {
        "refused_actions": refused,
        "softlocks": softlocks,
        "truncated_games": softlocks,
        "nan_count": int(nan_count),
        "inf_count": int(inf_count),
        "guard_overrides": _exact_nonneg_int(summary.get("guard_overrides")),
        "upstream_panic_resets": _exact_nonneg_int(
            summary.get("upstream_panic_resets")
        ),
        "latency_p95_ms": (
            round(float(latency_p95), 4) if latency_p95 is not None else None
        ),
        "sla": {
            "name": "latency_p95_ms",
            "budget_ms": SAFETY_LATENCY_P95_SLA_MS,
            "observed_ms": (
                round(float(latency_p95), 4)
                if latency_p95 is not None
                else None
            ),
            "passed": sla_passed,
        },
        "sla_passed": sla_passed,
    }
    result = summarize_checkpoint_result(
        outcomes,
        raw_records,
        csell_events=int(missed.get("combat_sell_joker_count", 0)),
        csell_runs=int(missed.get("combat_sell_joker_runs", 0)),
        games=int(summary.get("games", num_seeds)),
        diversity=diversity,
        safety=safety,
    )
    result["checkpoint"] = str(checkpoint)
    result["seed_prefix"] = prefix
    result["seeds_start"] = int(seeds_start)
    result["num_seeds"] = int(num_seeds)
    result["stake"] = int(stake)
    result["deck"] = deck_key
    result["device"] = str(device_name)
    return result


