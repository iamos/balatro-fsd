"""Masked/pointer/subset policy sampling, KL, entropy, and GAE math helpers."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from balatro_fsd.training.encoder import ENTITY_DIM, GLOBAL_DIM, MAX_ENTITIES
from balatro_fsd.training.obs_versions import (
    DEFAULT_OBS_VERSION,
    ENTITY_SLOTS,
    GROUP_MAX_SLOTS,
    TOKEN_GROUPS,
    group_dims_for_version,
    group_flat_offsets_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.token_encoder import (
    NUM_CAT_FIELDS,
    encode_entity_tokens,
)
from balatro_fsd.training.token_model import (
    POINTER_CARD_MAX_STEPS,
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    BalatroEntityTokenTransformer,
    next_fixed_bucket,
    pad_first_dim,
)

SOLVER_START = GLOBAL_DIM + MAX_ENTITIES * ENTITY_DIM
NUM_MACRO_ACTIONS = 36

# Canonical phase one-hot order (matches encoder.py / Rust encoder):
# 0=blind_select, 1=selecting_hand, 2=round_eval, 3=shop, 4=pack_opening, 5=game_over.
PHASE_NAMES: tuple[str, ...] = (
    "blind_select",
    "selecting_hand",
    "round_eval",
    "shop",
    "pack_opening",
    "game_over",
)
CRITIC_PARAM_PREFIXES: tuple[str, ...] = (
    "value_head.",
    "value_head_combat.",
    "value_head_shop.",
    "p_win_head.",
    "ante_head.",
    "critic_mlp.",
)


POLICY_HEAD_MODES: tuple[str, ...] = ("single", "phase_multi", "pointer_v1")
POINTER_ENTITY_ACTION_TYPES: tuple[int, ...] = (5, 6, 7, 8, 11, 13, 14, 15)


def _macro_to_pointer_map() -> tuple[int, ...]:
    m = [-1] * NUM_MACRO_ACTIONS
    m[0] = 0  # SelectBlind
    m[1] = 1  # SkipBlind
    m[2] = 2  # CashOut
    m[3] = 3  # PlayHand
    m[4] = 4  # Discard
    m[5] = -1  # SwapJokersRight (not in pointer action space)
    for i in range(6, 10):
        m[i] = 5  # BuyCard
    for i in range(10, 14):
        m[i] = 6  # BuyAndUse
    for i in range(14, 16):
        m[i] = 7  # RedeemVoucher
    for i in range(16, 18):
        m[i] = 8  # OpenBooster
    m[18] = 9  # Reroll
    m[19] = 10  # NextRound
    for i in range(20, 25):
        m[i] = 11  # PickPackCard
    m[25] = 12  # SkipPack
    for i in range(26, 31):
        m[i] = 13  # SellCard jokers
    for i in range(31, 33):
        m[i] = 15  # UseConsumable
    m[33] = 16  # RerollBoss
    for i in range(34, 36):
        m[i] = 14  # SellCard consumables
    return tuple(m)


MACRO_TO_POINTER_MAP: tuple[int, ...] = _macro_to_pointer_map()


def macro_teacher_to_pointer_log_probs(
    teacher_logits: torch.Tensor,
    macro_mask: torch.Tensor,
) -> torch.Tensor:
    """Aggregate 36-macro teacher probabilities onto the 17 pointer action types."""
    device = teacher_logits.device
    t_logits = teacher_logits.float()
    mask = macro_mask.to(device=device, dtype=torch.bool)
    macro_log_probs = F.log_softmax(t_logits.masked_fill(~mask, -1e9), dim=-1)
    macro_probs = macro_log_probs.exp()
    mapping = torch.tensor(MACRO_TO_POINTER_MAP, dtype=torch.long, device=device)
    valid = mapping >= 0
    buckets = torch.zeros(
        (teacher_logits.shape[0], POINTER_NUM_ACTION_TYPES),
        dtype=torch.float32,
        device=device,
    )
    src_idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
    dst_idx = mapping[src_idx]
    buckets.index_add_(1, dst_idx, macro_probs.index_select(1, src_idx))
    safe = buckets.clamp_min(1e-12)
    return torch.where(
        buckets > 0,
        torch.log(safe),
        torch.full_like(buckets, -1e9),
    )


def safe_masked_teacher_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
    is_log_probs: bool = False,
) -> torch.Tensor:
    """Per-sample fp32 ``KL(teacher || student)`` immune to NaN/Inf/sentinels.

    Single source of truth for masked teacher KL across ``policy_math``,
    ``rollout_buffer``, and ``ppo_trainer``:
    - Enforces fp32 math internally even when callers pass bf16/fp16 tensors.
    - Aligns valid support to finite entries inside ``action_mask`` (and
      excludes teacher ``<= -1e8`` sentinels when ``is_log_probs=True`` if
      finite support exists).
    - Uses ``torch.where`` rather than ``masked_fill`` on raw inputs so masked
      ``NaN``/``Inf`` entries contribute exact ``0.0`` in both forward and
      backward (preventing ``0 * NaN`` gradients).
    - Returns exact ``0.0`` with zero gradient on empty batches or rows with no
      valid finite support.
    """
    if student_logits.shape[0] == 0:
        return student_logits.new_zeros((0,), dtype=torch.float32)
    temp = max(float(temperature), 1.0e-6)
    inv_t = 1.0 / temp
    device = student_logits.device
    mask = action_mask.to(device=device, dtype=torch.bool)
    s_raw = student_logits.to(dtype=torch.float32)
    t_raw = teacher_logits.to(device=device, dtype=torch.float32)
    valid = mask & torch.isfinite(s_raw) & torch.isfinite(t_raw)
    if is_log_probs:
        t_support = valid & (t_raw > -1.0e8)
        valid = torch.where(t_support.any(dim=-1, keepdim=True), t_support, valid)
    zeros_s = torch.zeros_like(s_raw)
    zeros_t = torch.zeros_like(t_raw)
    s_safe = torch.where(valid, s_raw, zeros_s) * inv_t
    t_safe = torch.where(valid, t_raw, zeros_t) * inv_t
    valid = valid & torch.isfinite(s_safe) & torch.isfinite(t_safe)
    has_valid = valid.any(dim=-1)
    s_safe = torch.where(valid, s_safe, zeros_s)
    t_safe = torch.where(valid, t_safe, zeros_t)
    neg_inf = -float("inf")
    s_max = s_safe.masked_fill(~valid, neg_inf).amax(dim=-1, keepdim=True)
    t_max = t_safe.masked_fill(~valid, neg_inf).amax(dim=-1, keepdim=True)
    s_max = torch.where(has_valid.unsqueeze(-1), s_max, torch.zeros_like(s_max))
    t_max = torch.where(has_valid.unsqueeze(-1), t_max, torch.zeros_like(t_max))
    s_shift = torch.where(valid, s_safe - s_max, zeros_s)
    t_shift = torch.where(valid, t_safe - t_max, zeros_t)
    s_m = torch.where(valid, s_shift, torch.full_like(s_shift, -1.0e9))
    t_m = torch.where(valid, t_shift, torch.full_like(t_shift, -1.0e9))
    log_s = F.log_softmax(s_m, dim=-1)
    log_t = F.log_softmax(t_m, dim=-1)
    p_t = torch.where(valid, log_t.exp(), zeros_t)
    kl_terms = torch.where(valid, p_t * (log_t - log_s), zeros_t)
    kl = kl_terms.sum(dim=-1) * (temp * temp)
    return torch.where(
        has_valid & torch.isfinite(kl), kl.clamp_min(0.0), torch.zeros_like(kl)
    )


def masked_type_teacher_kl(
    student_logits: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    type_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Per-sample KL(teacher || student) over the 17 pointer action types."""
    return safe_masked_teacher_kl(
        student_logits,
        teacher_log_probs,
        type_mask,
        temperature=temperature,
        is_log_probs=True,
    )


def masked_row_teacher_kl(
    student_logits: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Safe per-row ``KL(teacher || student)`` with fp32 math and all-False mask guard."""
    return safe_masked_teacher_kl(
        student_logits,
        teacher_log_probs,
        valid_mask,
        temperature=temperature,
        is_log_probs=True,
    )


def _sample_categorical_from_log_probs(
    log_probs: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    action_mode: str = "sample",
    generator: torch.Generator | None = None,
    device_generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample categorical indices (exact CPU multinomial, zero-sync Gumbel-max on GPU)."""
    if action_mode == "argmax":
        return log_probs.masked_fill(~valid_mask, -1.0e9).argmax(dim=-1)
    if log_probs.device.type == "cpu":
        probs = log_probs.exp().detach()
        return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)
    # Device-neutral Gumbel-max sampling avoids D2H syncs on MPS and CUDA.
    u = torch.empty_like(log_probs, dtype=torch.float32).uniform_(
        1.0e-6, 1.0 - 1.0e-6, generator=device_generator
    )
    gumbel = -torch.log(-torch.log(u))
    return (log_probs + gumbel).masked_fill(~valid_mask, -1.0e9).argmax(dim=-1)


def sample_pointer_policy(
    model: Any,
    out: dict[str, Any],
    *,
    action_type_mask: torch.Tensor,
    entity_mask: torch.Tensor | None,
    pad_mask: torch.Tensor,
    card_active: torch.Tensor | np.ndarray | None,
    card_min: torch.Tensor | np.ndarray | None,
    card_max: torch.Tensor | np.ndarray | None,
    card_allowed: torch.Tensor | np.ndarray | None,
    card_forced: torch.Tensor | np.ndarray | None,
    action_mode: str = "sample",
    generator: torch.Generator | None = None,
    device_generator: torch.Generator | None = None,
    need_entropy: bool = True,
    card_timer_out: list[float] | None = None,
    has_any_card_active: bool | None = None,
    precomputed_action_types: torch.Tensor | None = None,
    precomputed_type_logp: torch.Tensor | None = None,
    entity_mask_packed: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """Sample (or argmax) action type, entity slot, and card-target mask.

    When ``out`` omits ``"pointer_entity_logits"`` (rollout sparse mode), computes
    pointer entity logits only for rows whose sampled action type consumes an entity.
    When ``precomputed_action_types`` and ``precomputed_type_logp`` are supplied,
    skips re-sampling action types (used by async A/B ping-pong overlap).
    """
    device = out["policy_logits"].device
    type_logits = out["policy_logits"].float()
    if precomputed_action_types is not None and precomputed_type_logp is not None:
        action_types = precomputed_action_types.to(device=device, dtype=torch.long)
        type_logp = precomputed_type_logp.to(device=device, dtype=torch.float32)
        if need_entropy:
            at_mask = action_type_mask.to(device=device, dtype=torch.bool)
            logp_type, probs_type = masked_distribution(type_logits, at_mask)
            assert probs_type is not None
            type_entropy = -(probs_type * logp_type).sum(dim=-1)
        else:
            type_entropy = type_logits.new_zeros(type_logits.shape[0])
    else:
        at_mask = action_type_mask.to(device=device, dtype=torch.bool)
        logp_type, probs_type = masked_distribution(
            type_logits, at_mask, need_probs=need_entropy
        )
        action_types = _sample_categorical_from_log_probs(
            logp_type,
            at_mask,
            action_mode=action_mode,
            generator=generator,
            device_generator=device_generator,
        ).to(device=device, dtype=torch.long)
        type_logp = logp_type.gather(1, action_types.unsqueeze(1)).squeeze(1)
        if need_entropy:
            assert probs_type is not None
            type_entropy = -(probs_type * logp_type).sum(dim=-1)
        else:
            type_entropy = type_logits.new_zeros(type_logits.shape[0])

    bsz = type_logits.shape[0]
    row_idx = torch.arange(bsz, device=device)
    actions_cpu_cached: torch.Tensor | None = None
    act_np_cached: np.ndarray | None = None
    if entity_mask is not None:
        em = entity_mask.to(device=device, dtype=torch.bool)
    else:
        if "pointer_entity_logits" in out:
            raise ValueError("dense pointer entity sampling requires entity_mask [B,17,49]")
        if entity_mask_packed is None:
            raise ValueError("sparse pointer sampling requires entity_mask_packed or entity_mask")
        if device.type != "cpu":
            actions_cpu_cached = action_types.detach().cpu()
            act_np_cached = actions_cpu_cached.numpy()
        else:
            act_np_cached = action_types.detach().cpu().numpy()
        at_np = np.asarray(act_np_cached, dtype=np.int64).reshape(-1)
        packed = np.asarray(entity_mask_packed)
        at_clip = np.clip(at_np, 0, packed.shape[1] - 1)
        sel_u64 = packed[np.arange(bsz), at_clip]
        shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
        sel_bool = (
            (sel_u64[:, None] >> shifts[None, :]) & np.uint64(1)
        ).astype(bool)
        em = torch.from_numpy(np.ascontiguousarray(sel_bool)).to(device=device)

    if "pointer_entity_logits" in out:
        use_entity = torch.zeros(bsz, dtype=torch.bool, device=device)
        for t in POINTER_ENTITY_ACTION_TYPES:
            use_entity = use_entity | (action_types == t)
        ent_logits_all = out["pointer_entity_logits"].float()[row_idx, action_types]
        if em.ndim != 3:
            raise ValueError("dense pointer entity sampling requires entity_mask [B,17,49]")
        ent_mask_sel = em[row_idx, action_types]
        ent_logp_dist, ent_probs = masked_distribution(
            ent_logits_all, ent_mask_sel, need_probs=need_entropy
        )
        sampled_slots = _sample_categorical_from_log_probs(
            ent_logp_dist,
            ent_mask_sel,
            action_mode=action_mode,
            generator=generator,
            device_generator=device_generator,
        ).to(device=device, dtype=torch.long)
        entity_slots = torch.where(
            use_entity, sampled_slots, torch.zeros_like(sampled_slots)
        )
        entity_logp = ent_logp_dist.gather(1, sampled_slots.unsqueeze(1)).squeeze(1)
        entity_logp = entity_logp * use_entity.float()
        if need_entropy:
            assert ent_probs is not None
            entity_entropy = -(ent_probs * ent_logp_dist).sum(dim=-1) * use_entity.float()
        else:
            entity_entropy = type_logits.new_zeros(bsz)
    else:
        entity_slots = torch.zeros(bsz, dtype=torch.long, device=device)
        entity_logp = torch.zeros(bsz, dtype=torch.float32, device=device)
        entity_entropy = torch.zeros(bsz, dtype=torch.float32, device=device)
        if device.type != "cpu":
            # Avoid dynamic-shape torch.nonzero sync and dead 17-op GPU use_entity loop
            # by doing a single action_types D2H transfer and computing active rows in NumPy.
            if act_np_cached is None:
                actions_cpu_cached = action_types.detach().cpu()
                act_np_cached = actions_cpu_cached.numpy()
            use_ent_np = np.isin(act_np_cached, POINTER_ENTITY_ACTION_TYPES)
            act_rows_np = np.nonzero(use_ent_np)[0]
            act_rows = (
                torch.from_numpy(act_rows_np).to(device=device, dtype=torch.long)
                if act_rows_np.size > 0
                else None
            )
        else:
            use_entity = torch.zeros(bsz, dtype=torch.bool, device=device)
            for t in POINTER_ENTITY_ACTION_TYPES:
                use_entity = use_entity | (action_types == t)
            act_rows = torch.nonzero(use_entity, as_tuple=False).squeeze(1)
            if act_rows.numel() == 0:
                act_rows = None
        if act_rows is not None and act_rows.numel() > 0:
            k_ent = int(act_rows.numel())
            ent_bucket = next_fixed_bucket(k_ent) if device.type != "cpu" else k_ent
            cls_a = out["features"].index_select(0, act_rows)
            at_a = action_types.index_select(0, act_rows)
            enc_a = out["pointer_encoded"].index_select(0, act_rows)[
                :, :POINTER_ENTITY_SEQ_LEN, :
            ]
            if ent_bucket != k_ent:
                cls_in = pad_first_dim(cls_a, ent_bucket, 0.0)
                at_in = pad_first_dim(at_a, ent_bucket, 0)
                enc_in = pad_first_dim(enc_a, ent_bucket, 0.0)
            else:
                cls_in, at_in, enc_in = cls_a, at_a, enc_a
            type_a = model.pointer_type_embed(at_in).to(dtype=cls_in.dtype)
            q_a = model.pointer_entity_query(torch.cat([cls_in, type_a], dim=-1))
            k_a = model.pointer_entity_key(enc_in)
            sel_a = (
                torch.bmm(k_a, q_a.unsqueeze(-1)).squeeze(-1)[:k_ent].float()
                * (model.d_model ** -0.5)
            )
            if em.ndim == 2:
                em_a = em.index_select(0, act_rows)[:, :POINTER_ENTITY_SEQ_LEN]
            else:
                em_a = em.index_select(0, act_rows)[
                    torch.arange(k_ent, device=device),
                    at_a,
                    :POINTER_ENTITY_SEQ_LEN,
                ]
            ent_lp_a, ent_probs_a = masked_distribution(
                sel_a, em_a, need_probs=need_entropy
            )
            slots_a = _sample_categorical_from_log_probs(
                ent_lp_a,
                em_a,
                action_mode=action_mode,
                generator=generator,
                device_generator=device_generator,
            ).to(device=device, dtype=torch.long)
            lp_a = ent_lp_a.gather(1, slots_a.unsqueeze(1)).squeeze(1)
            entity_slots.index_copy_(0, act_rows, slots_a)
            entity_logp.index_copy_(0, act_rows, lp_a.to(dtype=entity_logp.dtype))
            if need_entropy:
                assert ent_probs_a is not None
                ent_a = -(ent_probs_a * ent_lp_a).sum(dim=-1)
                entity_entropy.index_copy_(
                    0, act_rows, ent_a.to(dtype=entity_entropy.dtype)
                )

    if card_timer_out is not None:
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        _t_card0 = time.perf_counter()
    # Exact CPU-side card-target gating: inspect (action_type, entity_slot) vs card_active
    # so we transfer only active [K, 9] rows and skip torch.nonzero sync on device.
    card_gate_active = has_any_card_active
    card_active_idx_np: np.ndarray | None = None
    card_meta_np: tuple[np.ndarray, ...] | None = None
    card_max_steps_hint: int | None = None
    entity_slots_cpu_cached: torch.Tensor | None = None
    if card_gate_active is not False and card_active is not None:
        if act_np_cached is None and device.type != "cpu" and isinstance(card_active, np.ndarray):
            actions_cpu_cached = action_types.detach().cpu()
            act_np_cached = actions_cpu_cached.numpy()
        if act_np_cached is not None:
            card_type_cand = (act_np_cached == 11) | (act_np_cached == 15)
            if not card_type_cand.any():
                card_gate_active = False
            elif isinstance(card_active, np.ndarray):
                ca_row = (
                    (card_active > 0).any(axis=1)
                    if card_active.ndim == 2
                    else (card_active.reshape(-1) > 0)
                )
                if not (card_type_cand & ca_row).any():
                    card_gate_active = False
                else:
                    entity_slots_cpu_cached = entity_slots.detach().cpu()
                    slot_np = entity_slots_cpu_cached.numpy().reshape(-1)
                    meta = np.full(slot_np.shape[0], -1, dtype=np.int64)
                    c_m = (slot_np >= 27) & (slot_np <= 30)
                    p_m = (slot_np >= 39) & (slot_np <= 43)
                    meta[c_m] = slot_np[c_m] - 27
                    meta[p_m] = (slot_np[p_m] - 39) + 4
                    row_ok = card_type_cand & (meta >= 0) & (slot_np < POINTER_ENTITY_SEQ_LEN)
                    card_width = card_active.shape[1] if card_active.ndim == 2 else 0
                    meta_s = np.clip(meta, 0, card_width - 1) if card_active.ndim == 2 else meta
                    if card_active.ndim == 2:
                        active_flag = card_active[np.arange(slot_np.shape[0]), meta_s] != 0
                    else:
                        active_flag = card_active.reshape(-1) != 0
                    card_active_idx_np = np.nonzero(row_ok & active_flag)[0].astype(
                        np.int64, copy=False
                    )
                    if card_active_idx_np.size == 0:
                        card_gate_active = False
                    elif card_active.ndim == 2 and card_width == POINTER_NUM_CARD_ENTITIES and all(
                        isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[1] == card_width
                        for x in (card_min, card_max, card_allowed, card_forced)
                    ):
                        # Resolve per-active-row card metadata on CPU where the native card
                        # buffers already live: replaces five GPU gathers/where ops and the
                        # [K, 9] metadata H2D transfer with one tiny [6, K] H2D pack.
                        rows = card_active_idx_np
                        meta_rows = meta[rows]
                        meta_clamped = np.clip(meta_rows, 0, card_width - 1)
                        allowed_np = (
                            np.asarray(card_allowed[rows, meta_clamped], dtype=np.int64)
                            & 0xFFFF
                        )
                        forced_np = (
                            np.asarray(card_forced[rows, meta_clamped], dtype=np.int64)
                            & 0xFFFF
                        )
                        min_k_np = np.asarray(card_min[rows, meta_clamped], dtype=np.int64)
                        max_k_np = np.asarray(card_max[rows, meta_clamped], dtype=np.int64)
                        atype_np = np.asarray(act_np_cached, dtype=np.int64).reshape(-1)[rows]
                        slot_c_np = np.clip(
                            slot_np[rows], 0, model.token_seq_len - 1
                        ).astype(np.int64, copy=False)
                        card_meta_np = (
                            allowed_np,
                            forced_np,
                            min_k_np,
                            max_k_np,
                            atype_np,
                            slot_c_np,
                        )
                        if max_k_np.size:
                            card_max_steps_hint = max(
                                1,
                                min(
                                    POINTER_CARD_MAX_STEPS,
                                    int(max_k_np.max()),
                                ),
                            )
    if card_gate_active is False or card_active is None:
        card_targets = torch.zeros(bsz, dtype=torch.long, device=device)
        card_logp = torch.zeros(bsz, dtype=torch.float32, device=device)
        card_entropy = torch.zeros(bsz, dtype=torch.float32, device=device)
    else:
        assert card_min is not None and card_max is not None
        assert card_allowed is not None and card_forced is not None

        def _card_to_dev(
            x: torch.Tensor | np.ndarray, *, rows: np.ndarray | None = None
        ) -> torch.Tensor:
            if isinstance(x, np.ndarray):
                arr = x[rows] if rows is not None else x
                if arr.dtype == np.uint32:
                    arr = np.ascontiguousarray(arr, dtype=np.int32)
                else:
                    arr = np.ascontiguousarray(arr)
                return torch.from_numpy(arr).to(device=device)
            return x.to(device=device)

        card_arrays = (card_active, card_min, card_max, card_allowed, card_forced)
        can_pack_cards = all(
            isinstance(x, np.ndarray) and x.ndim == 2 for x in card_arrays
        )
        precomputed_card_meta: tuple[torch.Tensor, ...] | None = None
        if card_active_idx_np is not None:
            active_idx_dev = torch.from_numpy(card_active_idx_np).to(
                device=device, dtype=torch.long
            )
            if card_meta_np is not None:
                meta_t = torch.from_numpy(
                    np.ascontiguousarray(np.stack(card_meta_np, axis=0))
                ).to(device=device)
                precomputed_card_meta = tuple(meta_t[i] for i in range(6))
                ca_t = cmin_t = cmax_t = call_t = cfor_t = None
            elif can_pack_cards:
                packed_cards = np.stack(
                    [
                        np.asarray(x, dtype=np.int32)[card_active_idx_np]
                        for x in card_arrays
                    ],
                    axis=0,
                )
                packed_t = torch.from_numpy(
                    np.ascontiguousarray(packed_cards)
                ).to(device=device)
                ca_t, cmin_t, cmax_t, call_t, cfor_t = (
                    packed_t[0],
                    packed_t[1],
                    packed_t[2],
                    packed_t[3],
                    packed_t[4],
                )
            else:
                ca_t = _card_to_dev(card_active, rows=card_active_idx_np)
                cmin_t = _card_to_dev(card_min, rows=card_active_idx_np)
                cmax_t = _card_to_dev(card_max, rows=card_active_idx_np)
                call_t = _card_to_dev(card_allowed, rows=card_active_idx_np)
                cfor_t = _card_to_dev(card_forced, rows=card_active_idx_np)
        else:
            active_idx_dev = None
            if can_pack_cards:
                packed_cards = np.stack(
                    [np.asarray(x, dtype=np.int32) for x in card_arrays], axis=0
                )
                packed_t = torch.from_numpy(
                    np.ascontiguousarray(packed_cards)
                ).to(device=device)
                ca_t, cmin_t, cmax_t, call_t, cfor_t = (
                    packed_t[0],
                    packed_t[1],
                    packed_t[2],
                    packed_t[3],
                    packed_t[4],
                )
            else:
                ca_t = _card_to_dev(card_active)
                cmin_t = _card_to_dev(card_min)
                cmax_t = _card_to_dev(card_max)
                call_t = _card_to_dev(card_allowed)
                cfor_t = _card_to_dev(card_forced)

        card_targets, card_logp, card_entropy = model.sample_pointer_card_targets(
            out["pointer_encoded"],
            out["pointer_hand_out"],
            pad_mask,
            action_types,
            entity_slots,
            ca_t,
            cmin_t,
            cmax_t,
            call_t,
            cfor_t,
            action_mode=action_mode,
            generator=generator,
            device_generator=device_generator,
            has_any_card_active=card_gate_active,
            card_active_idx=active_idx_dev,
            need_entropy=need_entropy,
            precomputed_card_meta=precomputed_card_meta,
            max_card_steps=card_max_steps_hint,
        )
    if card_timer_out is not None:
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        card_timer_out.append(time.perf_counter() - _t_card0)
    res: dict[str, torch.Tensor] = {
        "action_types": action_types,
        "entity_slots": entity_slots,
        "card_targets": card_targets.long(),
        "type_logp": type_logp.detach().float(),
        "entity_logp": entity_logp.detach().float(),
        "card_logp": card_logp.detach().float(),
        "type_entropy": type_entropy.detach().float(),
        "entity_entropy": entity_entropy.detach().float(),
        "card_entropy": card_entropy.detach().float(),
    }
    if actions_cpu_cached is not None:
        res["action_types_cpu"] = actions_cpu_cached
    if entity_slots_cpu_cached is not None:
        res["entity_slots_cpu"] = entity_slots_cpu_cached
    return res


def pointer_entity_log_prob_and_entropy(
    pointer_entity_logits: torch.Tensor,
    entity_mask: torch.Tensor,
    action_types: torch.Tensor,
    entity_slots: torch.Tensor,
    *,
    active_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row entity-pointer log-prob/entropy (0 on non-entity action types).

    Accepts either 3D ``entity_mask`` ``[B, 17, 49]`` or pre-selected 2D ``[B, 49]``.
    When ``active_idx`` is provided, computes ``log_softmax``/entropy/backward only
    on the active entity rows.
    """
    device = pointer_entity_logits.device
    bsz = pointer_entity_logits.shape[0]
    em = entity_mask.to(device=device, dtype=torch.bool)
    if active_idx is not None:
        act_rows = active_idx.to(device=device, dtype=torch.long).reshape(-1)
        out_lp = torch.zeros(bsz, dtype=torch.float32, device=device)
        out_ent = torch.zeros(bsz, dtype=torch.float32, device=device)
        use_entity = torch.zeros(bsz, dtype=torch.bool, device=device)
        if act_rows.numel() == 0:
            return out_lp, out_ent, use_entity
        use_entity.index_fill_(0, act_rows, True)
        slot_a = (
            entity_slots.to(device=device, dtype=torch.long)
            .reshape(-1)
            .index_select(0, act_rows)
        )
        at_a = (
            action_types.to(device=device, dtype=torch.long)
            .reshape(-1)
            .index_select(0, act_rows)
        )
        if pointer_entity_logits.ndim == 2:
            sel_logits = pointer_entity_logits.index_select(0, act_rows).float()
        else:
            row_a = torch.arange(act_rows.numel(), device=device)
            sel_logits = pointer_entity_logits.index_select(0, act_rows).float()[
                row_a, at_a
            ]
        if em.ndim == 2:
            sel_mask = em.index_select(0, act_rows)[:, :POINTER_ENTITY_SEQ_LEN]
        else:
            row_a = torch.arange(act_rows.numel(), device=device)
            sel_mask = em.index_select(0, act_rows)[
                row_a, at_a, :POINTER_ENTITY_SEQ_LEN
            ]
        log_probs = F.log_softmax(sel_logits.masked_fill(~sel_mask, -1e9), dim=-1)
        probs = log_probs.exp()
        slot_safe = slot_a.clamp(0, POINTER_ENTITY_SEQ_LEN - 1)
        lp_a = log_probs.gather(1, slot_safe.unsqueeze(1)).squeeze(1)
        ent_a = -(probs * log_probs).sum(dim=-1)
        out_lp = out_lp.index_copy(0, act_rows, lp_a)
        out_ent = out_ent.index_copy(0, act_rows, ent_a)
        return out_lp, out_ent, use_entity

    at = action_types.to(device=device, dtype=torch.long).reshape(-1)
    slot = entity_slots.to(device=device, dtype=torch.long).reshape(-1)
    row_idx = torch.arange(bsz, device=device)
    selected_logits = (
        pointer_entity_logits.float()
        if pointer_entity_logits.ndim == 2
        else pointer_entity_logits.float()[row_idx, at]
    )  # [B, 49]
    selected_mask = (
        em[:, :POINTER_ENTITY_SEQ_LEN] if em.ndim == 2 else em[row_idx, at]
    )  # [B, 49]
    use_entity = torch.zeros(bsz, dtype=torch.bool, device=device)
    for t in POINTER_ENTITY_ACTION_TYPES:
        use_entity = use_entity | (at == t)
    has_valid_entity = selected_mask.any(dim=-1)
    keep = use_entity & has_valid_entity
    keep_mask = selected_mask & keep.unsqueeze(-1)
    safe_logits = torch.where(
        keep_mask, selected_logits, torch.full_like(selected_logits, -1e9)
    )
    log_probs = F.log_softmax(safe_logits, dim=-1)
    probs = log_probs.exp()
    slot_safe = slot.clamp(0, POINTER_ENTITY_SEQ_LEN - 1)
    lp = log_probs.gather(1, slot_safe.unsqueeze(1)).squeeze(1)
    ent = -(probs * log_probs).sum(dim=-1)
    return (
        torch.where(keep, lp, torch.zeros_like(lp)),
        torch.where(keep, ent, torch.zeros_like(ent)),
        use_entity,
    )

def teacher_logits_and_value(
    policy: Any,
    obs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute phase-routed teacher logits and critic value from obs_v4.

    Asymmetric Actor/Critic teachers (`entity_2l_mlp_critic` PBT champion) keep a
    separate `vf_features_extractor` and `mlp_extractor.value_net`; route the critic
    explicitly through that path instead of assuming shared actor features.
    """
    features = policy.extract_features(obs)
    if isinstance(features, tuple):
        pi_features, vf_features = features
    else:
        pi_features = vf_features = features
    if hasattr(policy, "vf_features_extractor"):
        vf_features = policy.vf_features_extractor(obs)
    mlp_extractor = policy.mlp_extractor
    if hasattr(mlp_extractor, "forward_actor") and hasattr(mlp_extractor, "forward_critic"):
        latent_pi = mlp_extractor.forward_actor(pi_features)
        latent_vf = mlp_extractor.forward_critic(vf_features)
    else:
        latent_pi, latent_vf = mlp_extractor(pi_features)
    if hasattr(policy, "blind_head"):
        phase_oh = obs[:, :6]
        w_blind = (phase_oh[:, 0:1] + phase_oh[:, 2:3]).clamp(0.0, 1.0)
        w_combat = phase_oh[:, 1:2]
        w_shop = phase_oh[:, 3:4]
        w_pack = phase_oh[:, 4:5]
        w_other = (1.0 - (w_blind + w_combat + w_shop + w_pack)).clamp(0.0, 1.0)
        logits = (
            w_blind * policy.blind_head(latent_pi)
            + w_combat * policy.combat_head(latent_pi)
            + w_shop * policy.shop_head(latent_pi)
            + w_pack * policy.pack_head(latent_pi)
            + w_other * policy.action_net(latent_pi)
        )
    else:
        logits = policy.action_net(latent_pi)
    values = policy.value_net(latent_vf).squeeze(-1)
    return logits, values


def encode_step(
    snap: dict[str, Any],
    obs_vec: np.ndarray | list[float],
    amask: np.ndarray | list[bool],
    combat: dict[str, Any] | None = None,
    boss_impact: dict[str, Any] | None = None,
    obs_version: str = DEFAULT_OBS_VERSION,
    physics: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Encode one canonical snapshot into entity-token arrays plus action mask."""
    obs_arr = np.asarray(obs_vec, dtype=np.float32)
    payload = encode_entity_tokens(
        snap,
        global_feats=obs_arr[:GLOBAL_DIM],
        solver_feats=obs_arr[SOLVER_START : SOLVER_START + 4],
        combat=combat,
        boss_impact=boss_impact,
        obs_version=obs_version,
        physics=physics,
    )
    arrays = {
        "global": np.asarray(payload["global"], dtype=np.float32),
        "groups": {
            name: np.asarray(payload["groups"][name], dtype=np.float32)
            for name in TOKEN_GROUPS
        },
        "cat_ids": np.asarray(payload["cat_ids"], dtype=np.int64),
        "pad_mask": np.asarray(payload["pad_mask"], dtype=bool),
    }
    mask = np.asarray(amask, dtype=bool)
    return arrays, mask


def single_token_tensors(
    tokens: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
    g = torch.from_numpy(tokens["global"]).unsqueeze(0).to(device)
    groups = [
        torch.from_numpy(tokens["groups"][name]).unsqueeze(0).to(device)
        for name in TOKEN_GROUPS
    ]
    cats = torch.from_numpy(tokens["cat_ids"]).unsqueeze(0).to(device)
    pad = torch.from_numpy(tokens["pad_mask"]).unsqueeze(0).to(device)
    return g, groups, cats, pad


def flat_group_arrays(
    group_flat: np.ndarray, obs_version: str = DEFAULT_OBS_VERSION
) -> list[np.ndarray]:
    """Split a native `[B, group_flat_dim]` float32 buffer into per-group `[B, slots, dim]`."""
    arr = np.asarray(group_flat, dtype=np.float32)
    version = normalize_obs_version(obs_version)
    offsets = group_flat_offsets_for_version(version)
    flat_dim = offsets[-1]
    dims = group_dims_for_version(version)
    if arr.ndim != 2 or arr.shape[1] != flat_dim:
        raise ValueError(f"expected [B, {flat_dim}] group buffer, got {arr.shape}")
    out: list[np.ndarray] = []
    for i, name in enumerate(TOKEN_GROUPS):
        start, end = offsets[i], offsets[i + 1]
        slots, dim = GROUP_MAX_SLOTS[name], dims[name]
        block = arr[:, start:end].reshape(arr.shape[0], slots, dim)
        out.append(np.ascontiguousarray(block))
    return out


def slice_token_inputs_for_model(
    model: BalatroEntityTokenTransformer,
    global_feats: torch.Tensor,
    groups: list[torch.Tensor] | tuple[torch.Tensor, ...],
    cat_ids: torch.Tensor,
    pad_mask: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Adapt current rollout token tensors to a legacy token model layout.

    Older checkpoints may have fewer token groups/slots, a narrower global token
    (legacy 181 vs v7 186) and/or narrower per-group input dims (e.g. `deck_summary`
    48 vs 64, `jokers` 10 vs 11, `shop` 8 vs 12, `pack` 7 vs 11). Appended groups/slots
    are sliced away and widened inputs take their legacy feature prefix, which preserves
    the legacy function.
    """
    want_global = int(getattr(model, "global_token_dim", int(global_feats.shape[-1])))
    have_global = int(global_feats.shape[-1])
    if have_global == want_global:
        sliced_global = global_feats
    elif have_global > want_global:
        sliced_global = global_feats[..., :want_global]
    else:
        raise ValueError(
            f"model global token needs dim {want_global} but rollout tensor has {have_global}"
        )
    current_groups = tuple(TOKEN_GROUPS)
    model_groups = tuple(model.token_groups)
    missing = [name for name in model_groups if name not in current_groups]
    if missing:
        raise ValueError(
            f"model groups {missing} are not present in rollout schema {current_groups}"
        )
    sliced_groups: list[torch.Tensor] = []
    for name in model_groups:
        cur = groups[current_groups.index(name)]
        want = int(model.group_dims[name])
        have = int(cur.shape[-1])
        if have == want:
            sliced_groups.append(cur)
        elif have > want:
            sliced_groups.append(cur[..., :want])
        else:
            raise ValueError(
                f"model group {name!r} needs dim {want} but rollout tensor has {have}"
            )
    slots = int(model.token_seq_len) - 1
    if int(cat_ids.shape[1]) != slots:
        cat_ids = cat_ids[:, :slots]
    if int(pad_mask.shape[1]) != int(model.token_seq_len):
        pad_mask = pad_mask[:, : int(model.token_seq_len)]
    return sliced_global, sliced_groups, cat_ids, pad_mask


def native_token_tensors(
    global_buf: np.ndarray,
    group_buf: np.ndarray,
    cat_buf: np.ndarray,
    pad_buf: np.ndarray,
    *,
    device: torch.device,
    obs_version: str = DEFAULT_OBS_VERSION,
):
    """Convert native Rust token batch buffers (views/slices) into model input tensors."""
    g = torch.from_numpy(np.ascontiguousarray(global_buf, dtype=np.float32)).to(device)
    grp_arr = np.ascontiguousarray(group_buf, dtype=np.float32)
    version = normalize_obs_version(obs_version)
    offsets = group_flat_offsets_for_version(version)
    flat_dim = offsets[-1]
    dims = group_dims_for_version(version)
    if grp_arr.ndim != 2 or grp_arr.shape[1] != flat_dim:
        raise ValueError(f"expected [B, {flat_dim}] group buffer, got {grp_arr.shape}")
    grp_dev = torch.from_numpy(grp_arr).to(device)
    bsz = grp_dev.shape[0]
    split_sizes = [offsets[i + 1] - offsets[i] for i in range(len(TOKEN_GROUPS))]
    chunks = torch.split(grp_dev, split_sizes, dim=1)
    groups = [
        chunks[i].reshape(bsz, GROUP_MAX_SLOTS[name], dims[name])
        for i, name in enumerate(TOKEN_GROUPS)
    ]
    cats = torch.from_numpy(
        np.ascontiguousarray(cat_buf, dtype=np.int64).reshape(
            cat_buf.shape[0], ENTITY_SLOTS, NUM_CAT_FIELDS
        )
    ).to(device)
    pad_u8 = np.ascontiguousarray(pad_buf, dtype=np.uint8)
    pad = torch.from_numpy(pad_u8.view(np.bool_)).to(device)
    return g, groups, cats, pad


def phase_index_from_global(global_feats: np.ndarray | torch.Tensor) -> int:
    if isinstance(global_feats, torch.Tensor):
        return int(global_feats[:6].argmax().item())
    return int(np.asarray(global_feats)[:6].argmax())


def masked_distribution(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
    need_probs: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return fp32 ``(log_probs, probs)`` for a masked action distribution.

    The cast is deliberate: softmax/log-probability math must stay fp32 even
    when callers pass bf16 logits from a torch.amp.autocast forward pass.
    All-False mask rows return exact zeros with zero gradient.
    """
    has_valid = action_mask.any(dim=-1, keepdim=True)
    logits_f = logits.float()
    masked = torch.where(action_mask, logits_f, torch.full_like(logits_f, -1e9))
    log_probs = F.log_softmax(masked / float(temperature), dim=-1)
    log_probs = torch.where(has_valid, log_probs, torch.zeros_like(log_probs))
    if not need_probs:
        return log_probs, None
    probs = torch.where(has_valid, log_probs.exp(), torch.zeros_like(log_probs))
    return log_probs, probs


def masked_teacher_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Per-sample fp32 ``KL(teacher || student)`` with masking and temperature scaling."""
    return safe_masked_teacher_kl(
        student_logits,
        teacher_logits,
        action_mask,
        temperature=temperature,
        is_log_probs=False,
    )


def masked_entropy(logits: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    """fp32 masked categorical entropy (0 on all-False mask rows)."""
    has_valid = action_mask.any(dim=-1)
    logits_f = logits.float()
    masked = torch.where(action_mask, logits_f, torch.full_like(logits_f, -1e9))
    log_p = F.log_softmax(masked, dim=-1)
    ent = -(log_p.exp() * log_p).sum(dim=-1)
    return torch.where(has_valid, ent, torch.zeros_like(ent))


# Keep the module importable without a hard dependency on the model constants.
SUBSET_MAX = 256


def subset_entropy(logits: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Per-row Categorical entropy over valid subset slots (0 when ``counts == 0``)."""
    logits_t = logits.float()
    m = logits_t.shape[1]
    valid = torch.arange(m, device=logits_t.device).unsqueeze(0) < counts.to(
        device=logits_t.device, dtype=torch.long
    ).reshape(-1, 1)
    masked = logits_t.masked_fill(~valid, -1.0e9)
    log_probs = F.log_softmax(masked, dim=-1)
    probs = log_probs.exp()
    ent = -(probs * log_probs).sum(dim=-1)
    return torch.where(valid.any(dim=1), ent, torch.zeros_like(ent))


def sample_subset_selection(
    *,
    play_logits: torch.Tensor,
    disc_logits: torch.Tensor,
    macro_actions: torch.Tensor,
    play_counts: np.ndarray | torch.Tensor,
    disc_counts: np.ndarray | torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[np.ndarray, torch.Tensor]:
    """Sample a subset slot for macro 3 (PlayHand) / 4 (Discard) rows.

    Returns ``(subset_idx int64 [B], subset_logp float32 [B])``. Non-combat rows and
    rows with ``count == 0`` receive ``idx=0, logp=0`` so the env falls back to its
    legacy solver action for that step.
    """
    play_cpu = play_logits.detach().float().cpu()
    disc_cpu = disc_logits.detach().float().cpu()
    if play_cpu.dim() != 2 or disc_cpu.dim() != 2:
        raise ValueError("subset logits must be [B, M]")
    b = play_cpu.shape[0]
    if disc_cpu.shape[0] != b:
        raise ValueError("play/discard subset logits batch mismatch")
    actions_np = macro_actions.detach().cpu().numpy().astype(np.int64, copy=False)
    if actions_np.shape[0] != b:
        raise ValueError("macro_actions batch mismatch")
    play_counts_np = np.asarray(
        play_counts.detach().cpu() if isinstance(play_counts, torch.Tensor) else play_counts
    ).reshape(-1)
    disc_counts_np = np.asarray(
        disc_counts.detach().cpu() if isinstance(disc_counts, torch.Tensor) else disc_counts
    ).reshape(-1)
    if play_counts_np.shape[0] != b or disc_counts_np.shape[0] != b:
        raise ValueError("subset counts batch mismatch")
    idx = np.zeros(b, dtype=np.int64)
    logp = torch.zeros(b, dtype=torch.float32)

    def _sample_rows(
        rows: np.ndarray,
        logits: torch.Tensor,
        counts_np: np.ndarray,
    ) -> None:
        if rows.size == 0:
            return
        m = logits.shape[1]
        c = torch.as_tensor(counts_np[rows], dtype=torch.long)
        valid = torch.arange(m).unsqueeze(0) < c.unsqueeze(1)
        row_logits = logits[rows].masked_fill(~valid, -1.0e9)
        dist = torch.distributions.Categorical(logits=row_logits, validate_args=False)
        sampled = torch.multinomial(dist.probs, num_samples=1, generator=generator).squeeze(1)
        idx[rows] = sampled.numpy().astype(np.int64, copy=False)
        logp[rows] = dist.log_prob(sampled).detach().float().cpu()

    rows_play = np.nonzero((actions_np == 3) & (play_counts_np > 0))[0]
    _sample_rows(rows_play, play_cpu, play_counts_np)
    rows_disc = np.nonzero((actions_np == 4) & (disc_counts_np > 0))[0]
    _sample_rows(rows_disc, disc_cpu, disc_counts_np)
    return idx, logp


def subset_select_log_prob(
    play_logits: torch.Tensor,
    disc_logits: torch.Tensor,
    macro_actions: torch.Tensor,
    subset_idx: torch.Tensor,
    play_counts: torch.Tensor,
    disc_counts: torch.Tensor,
) -> torch.Tensor:
    """Factored subset log-prob for macro 3 (play) / 4 (discard) rows.

    Inactive rows (non-combat macro or ``count == 0`` or invalid selected slot)
    contribute exactly 0.
    """
    device = play_logits.device
    macro = macro_actions.to(device=device, dtype=torch.long).reshape(-1)
    idx = subset_idx.to(device=device, dtype=torch.long).reshape(-1)
    play_counts_l = play_counts.to(device=device, dtype=torch.long).reshape(-1)
    disc_counts_l = disc_counts.to(device=device, dtype=torch.long).reshape(-1)
    m = play_logits.shape[1]
    slot_idx = torch.arange(m, device=device).unsqueeze(0)
    play_valid = slot_idx < play_counts_l.unsqueeze(1)
    disc_valid = (
        torch.arange(disc_logits.shape[1], device=device).unsqueeze(0)
        < disc_counts_l.unsqueeze(1)
    )
    is_play = macro == 3
    is_disc = macro == 4
    idx_p = idx.clamp(min=0, max=max(0, play_logits.shape[1] - 1))
    idx_d = idx.clamp(min=0, max=max(0, disc_logits.shape[1] - 1))
    play_ok = play_valid.gather(1, idx_p.unsqueeze(1)).squeeze(1)
    disc_ok = disc_valid.gather(1, idx_d.unsqueeze(1)).squeeze(1)
    play_logp = F.log_softmax(
        play_logits.float().masked_fill(~play_valid, -1.0e9), dim=-1
    ).gather(1, idx_p.unsqueeze(1)).squeeze(1)
    disc_logp = F.log_softmax(
        disc_logits.float().masked_fill(~disc_valid, -1.0e9), dim=-1
    ).gather(1, idx_d.unsqueeze(1)).squeeze(1)
    active = (is_play & play_ok) | (is_disc & disc_ok)
    lp = torch.where(
        is_play,
        play_logp,
        torch.where(is_disc, disc_logp, torch.zeros_like(play_logp)),
    )
    return torch.where(active, lp, torch.zeros_like(lp))


def clipped_value_loss(
    values: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    clip_range: float,
) -> torch.Tensor:
    """PPO-style clipped value MSE (disabled when ``clip_range <= 0``)."""
    if clip_range <= 0.0:
        return F.mse_loss(values, returns)
    clipped = old_values + (values - old_values).clamp(-clip_range, clip_range)
    return torch.maximum(
        (values - returns).pow(2),
        (clipped - returns).pow(2),
    ).mean()


def public_private_consistency_loss(
    value_priv: torch.Tensor,
    value_pub: torch.Tensor,
) -> torch.Tensor:
    """fp32 MSE consistency loss pulling private critic toward detached public critic.

    Public value is the inference-consistent head; detaching it prevents private
    privileged inputs from dragging the public head while still removing private
    value drift relative to public V(s).
    """
    return F.mse_loss(
        value_priv.float().reshape(-1),
        value_pub.detach().float().reshape(-1),
    )


def linear_lr_factor(progress: float, min_frac: float) -> float:
    """Linear LR multiplier from 1.0 at progress=0 down to ``min_frac`` at progress=1."""
    p = min(1.0, max(0.0, float(progress)))
    return float(min_frac) + (1.0 - float(min_frac)) * (1.0 - p)


def phase_macro_mean(values: torch.Tensor, phase_idx: torch.Tensor) -> torch.Tensor:
    """Average per-sample values with equal weight per phase present in the batch.

    Uses fixed 6-phase vectorized scatter_add to avoid device->host sync from
    ``torch.unique`` / ``.tolist()``.
    """
    phases = phase_idx.reshape(-1).to(dtype=torch.long)
    vals = values.reshape(-1)
    if phases.numel() == 0:
        raise ValueError("phase_macro_mean requires at least one phase index")
    num_phases = 6
    sums = vals.new_zeros(num_phases)
    counts = vals.new_zeros(num_phases)
    ones = torch.ones_like(vals)
    sums.scatter_add_(0, phases, vals)
    counts.scatter_add_(0, phases, ones)
    present = counts > 0
    means = torch.where(present, sums / counts.clamp_min(1.0), torch.zeros_like(sums))
    return means.sum() / present.to(dtype=vals.dtype).sum().clamp_min(1.0)


def entropy_phase_weights(
    global_feats: torch.Tensor,
    *,
    shop_ent_mult: float = 1.5,
    combat_ent_mult: float = 1.0,
) -> torch.Tensor:
    """Match the MLP teacher's phase-weighted entropy bonus."""
    phase_oh = global_feats[:, :6].to(dtype=global_feats.dtype)
    w_blind = (phase_oh[:, 0] + phase_oh[:, 2]).clamp(0.0, 1.0)
    w_combat = phase_oh[:, 1]
    w_shop = phase_oh[:, 3]
    w_pack = phase_oh[:, 4]
    w_other = (1.0 - (w_blind + w_combat + w_shop + w_pack)).clamp(0.0, 1.0)
    return (
        w_blind
        + w_combat * float(combat_ent_mult)
        + (w_shop + w_pack) * float(shop_ent_mult)
        + w_other
    )

def update_running_std(
    state: dict[str, Any],
    values: np.ndarray,
    *,
    min_std: float = 1.0e-3,
) -> float:
    """Online Welford update of a scalar std; returns ``max(std, min_std)``.

    Used to scale raw rewards/returns into O(1) normalized units for fresh-init
    runs without a pre-calibrated distill ``value_std``.
    """
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    floor = float(min_std)
    if floor <= 0.0 or not math.isfinite(floor):
        floor = 1.0e-3
    if arr.size == 0:
        std = float(state.get("std", floor) or floor)
        return max(std, floor)
    batch_n = int(arr.size)
    batch_mean = float(arr.mean())
    batch_m2 = float(np.square(arr - batch_mean).sum())
    old_n = int(state.get("count", 0) or 0)
    old_mean = float(state.get("mean", 0.0) or 0.0)
    old_m2 = float(state.get("m2", 0.0) or 0.0)
    new_n = old_n + batch_n
    delta = batch_mean - old_mean
    new_mean = old_mean + delta * float(batch_n) / float(new_n)
    new_m2 = old_m2 + batch_m2 + delta * delta * float(old_n) * float(batch_n) / float(new_n)
    var = max(0.0, new_m2 / float(new_n))
    std = max(math.sqrt(var), floor)
    state.update(
        {
            "count": float(new_n),
            "mean": float(new_mean),
            "m2": float(new_m2),
            "var": float(var),
            "std": float(std),
        }
    )
    return float(std)


PLAY_HAND_ACTION_ID = 3


def compute_gae_2d(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_values: np.ndarray,
    *,
    gamma: float,
    gae_lambda: float,
    phase_idx: np.ndarray | None = None,
    gae_lambda_combat: float | None = None,
    gae_lambda_macro: float | None = None,
    actions_2d: np.ndarray | None = None,
    hand_consuming_2d: np.ndarray | None = None,
    play_action_id: int = PLAY_HAND_ACTION_ID,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 2D ``[n_envs, steps]`` float64 GAE (0-ULP identical to scalar loop).

    Two-timescale lambda splitting (when ``gae_lambda_combat`` /
    ``gae_lambda_macro`` differ from ``gae_lambda``) is classified by the
    hand-consumption transition class, action-agnostically:

    - ``hand_consuming_2d`` (bool) if supplied: True -> combat lambda, else macro.
    - ``actions_2d`` if supplied: hand-consuming iff action equals
      ``play_action_id`` (PlayHand=3); all other actions (including
      selecting-hand SellJoker / Discard / consumables) use macro lambda.
    - Legacy fallback: ``phase_idx == 1`` (selecting-hand) if only ``phase_idx``
      is supplied, preserving pre-transition-class behavior bit-for-bit.

    ``gamma`` is left untouched.
    """
    r2 = np.asarray(rewards, dtype=np.float64)
    v2 = np.asarray(values, dtype=np.float64)
    d2 = np.asarray(dones, dtype=bool)
    nv2 = np.asarray(next_values, dtype=np.float64)
    if r2.shape != v2.shape or r2.shape != d2.shape or r2.shape != nv2.shape:
        raise ValueError("GAE 2D inputs must share the same shape")
    n_envs, steps = r2.shape
    adv2 = np.zeros((n_envs, steps), dtype=np.float32)
    last_adv = np.zeros(n_envs, dtype=np.float64)
    g = float(gamma)
    use_split_lam = False
    lam_c = float(gae_lambda)
    lam_m = float(gae_lambda)
    if (
        gae_lambda_combat is not None or gae_lambda_macro is not None
    ) and (
        hand_consuming_2d is not None or actions_2d is not None or phase_idx is not None
    ):
        lam_c = float(gae_lambda if gae_lambda_combat is None else gae_lambda_combat)
        lam_m = float(gae_lambda if gae_lambda_macro is None else gae_lambda_macro)
        use_split_lam = not (lam_c == float(gae_lambda) and lam_m == float(gae_lambda))
    # Match exact per-step IEEE-754 float32->float64 semantics of scalar `compute_gae`.
    r_f = np.asarray(rewards, dtype=np.float32).astype(np.float64)
    v_f = np.asarray(values, dtype=np.float32).astype(np.float64)
    nv_f = np.asarray(next_values, dtype=np.float32).astype(np.float64)
    if use_split_lam:
        if hand_consuming_2d is not None:
            hand_consuming = np.asarray(hand_consuming_2d, dtype=bool)
            if hand_consuming.shape != r2.shape:
                raise ValueError(
                    "GAE 2D hand_consuming_2d shape mismatch: "
                    f"got {hand_consuming.shape}, expected {r2.shape}"
                )
        elif actions_2d is not None:
            a2 = np.asarray(actions_2d, dtype=np.int64)
            if a2.shape != r2.shape:
                raise ValueError(
                    f"GAE 2D actions_2d shape mismatch: got {a2.shape}, expected {r2.shape}"
                )
            hand_consuming = a2 == int(play_action_id)
        else:
            p2 = np.asarray(phase_idx, dtype=np.int64)
            if p2.shape != r2.shape:
                raise ValueError(
                    f"GAE 2D phase_idx shape mismatch: got {p2.shape}, expected {r2.shape}"
                )
            hand_consuming = p2 == 1
        gl_c = g * lam_c
        gl_m = g * lam_m
        for t in range(steps - 1, -1, -1):
            delta = r_f[:, t] + g * nv_f[:, t] - v_f[:, t]
            gl_t = np.where(hand_consuming[:, t], gl_c, gl_m)
            last_adv = np.where(d2[:, t], delta, delta + gl_t * last_adv)
            adv2[:, t] = last_adv.astype(np.float32)
    else:
        gl = g * float(gae_lambda)
        for t in range(steps - 1, -1, -1):
            delta = r_f[:, t] + g * nv_f[:, t] - v_f[:, t]
            last_adv = np.where(d2[:, t], delta, delta + gl * last_adv)
            adv2[:, t] = last_adv.astype(np.float32)
    returns2 = adv2 + np.asarray(values, dtype=np.float32)
    return adv2, returns2


def finalize_rollout_gae_arrays(
    *,
    rewards_raw: np.ndarray,
    values_baseline: np.ndarray,
    dones: np.ndarray,
    truncated: np.ndarray | None = None,
    truncated_values: np.ndarray | None = None,
    truncated_values_valid: np.ndarray | None = None,
    phase_idx: np.ndarray | None = None,
    actions: np.ndarray | None = None,
    n_envs: int,
    steps_per_env: int,
    bootstrap: np.ndarray,
    gamma: float,
    gae_lambda: float,
    gae_lambda_combat: float | None = None,
    gae_lambda_macro: float | None = None,
    value_std: float = 1.0,
    value_std_state: dict[str, Any] | None = None,
    value_std_min: float = 1.0e-3,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Array-level rollout GAE finalizer with public-baseline and transition-class lambda support.

    Default behavior (``actions=None``, no overridden ``values_baseline``) is
    bit-identical to the collector's ``finalize_rollout_gae`` for legacy buffers
    without a per-step ``truncated`` mask. ``values_baseline`` may be a public
    critic baseline (``V_pub(s)``) while rewards/returns/truncation semantics stay
    unchanged; ``actions`` switches two-timescale lambda splitting to the
    hand-consumption transition class (PlayHand=3 -> combat lambda, all other
    actions -> macro lambda).
    """
    env_n = int(n_envs)
    steps = int(steps_per_env)
    dones_bool = np.asarray(dones, dtype=bool).reshape(-1)
    n = int(dones_bool.shape[0])
    if env_n <= 0 or steps <= 0 or n != env_n * steps:
        raise ValueError(
            f"GAE layout mismatch: size={n} n_envs={env_n} steps_per_env={steps}"
        )
    rewards_arr = np.asarray(rewards_raw, dtype=np.float32).reshape(-1)
    values_arr = np.asarray(values_baseline, dtype=np.float32).reshape(-1)
    if rewards_arr.shape[0] != n or values_arr.shape[0] != n:
        raise ValueError(
            f"GAE rewards/values length mismatch: rewards={rewards_arr.shape[0]} "
            f"values={values_arr.shape[0]} expected={n}"
        )
    boot = np.asarray(bootstrap, dtype=np.float32).reshape(-1)
    if boot.shape[0] != env_n:
        raise ValueError(
            f"bootstrap length mismatch: got {boot.shape[0]}, expected {env_n}"
        )
    if truncated is not None:
        truncated_bool = np.asarray(truncated, dtype=bool).reshape(-1)
        if truncated_bool.shape != dones_bool.shape:
            raise ValueError(
                f"truncated mask shape {truncated_bool.shape} != dones shape "
                f"{dones_bool.shape}"
            )
    else:
        truncated_bool = np.zeros(n, dtype=bool)
    values = values_arr.astype(np.float32, copy=False)
    values_2d = values.reshape(env_n, steps)
    dones_2d = dones_bool.reshape(env_n, steps)
    truncated_2d = truncated_bool.reshape(env_n, steps)
    # TimeLimit truncation is not a true terminal: bootstrap V(s') from the next
    # recorded value (or rollout-tail bootstrap) instead of zeroing the TD target.
    terminal_2d = dones_2d & ~truncated_2d
    next_2d = np.zeros_like(values_2d)
    if steps > 1:
        next_2d[:, :-1] = np.where(terminal_2d[:, :-1], 0.0, values_2d[:, 1:])
    next_2d[:, -1] = np.where(terminal_2d[:, -1], 0.0, boot)
    if truncated_2d.any() and truncated_values is not None:
        tv_arr = np.asarray(truncated_values, dtype=np.float32).reshape(-1)
        if tv_arr.shape != dones_bool.shape:
            raise ValueError(
                f"truncated_values shape {tv_arr.shape} != dones shape "
                f"{dones_bool.shape}"
            )
        tv_2d = tv_arr.reshape(env_n, steps)
        tv_mask = dones_2d & truncated_2d & np.isfinite(tv_2d)
        if truncated_values_valid is not None:
            tv_valid = np.asarray(truncated_values_valid, dtype=bool).reshape(-1)
            if tv_valid.shape != dones_bool.shape:
                raise ValueError(
                    f"truncated_values_valid shape {tv_valid.shape} != dones shape "
                    f"{dones_bool.shape}"
                )
            tv_mask = tv_mask & tv_valid.reshape(env_n, steps)
        if tv_mask.any():
            next_2d = np.where(tv_mask, tv_2d, next_2d)
    gae_dones = dones_2d.copy()
    gae_dones[:, -1] = True
    value_std_used = float(value_std)
    mc_return_std: float | None = None
    if value_std_state is not None:
        raw_rewards_scale = np.asarray(rewards_raw, dtype=np.float32).reshape(-1)
        mc_returns = np.zeros(n, dtype=np.float32)
        future = np.zeros(env_n, dtype=np.float32)
        env_rows = np.arange(env_n, dtype=np.int64) * steps
        for t in range(steps - 1, -1, -1):
            idx_t = env_rows + t
            g_t = raw_rewards_scale[idx_t] + np.where(
                dones_2d[:, t], 0.0, float(gamma) * future
            )
            mc_returns[idx_t] = g_t
            future = g_t.astype(np.float32, copy=False)
        mc_return_std = float(np.std(mc_returns))
        value_std_used = update_running_std(
            value_std_state, mc_returns, min_std=float(value_std_min)
        )
    rewards_norm = (
        np.asarray(rewards_raw, dtype=np.float32).reshape(-1)
        / float(value_std_used)
    ).astype(np.float32)
    split_requested = gae_lambda_combat is not None or gae_lambda_macro is not None
    actions_2d = (
        np.asarray(actions, dtype=np.int64).reshape(env_n, steps)
        if (split_requested and actions is not None)
        else None
    )
    phase_2d = (
        np.asarray(phase_idx, dtype=np.int64).reshape(env_n, steps)
        if (split_requested and phase_idx is not None)
        else None
    )
    if actions_2d is None and phase_2d is None and split_requested:
        # No classifier supplied: fall back to scalar lambda exactly as legacy.
        phase_2d = None
    adv_2d, ret_2d = compute_gae_2d(
        rewards_norm.reshape(env_n, steps),
        values_2d,
        gae_dones,
        next_2d.astype(np.float32, copy=False),
        gamma=gamma,
        gae_lambda=gae_lambda,
        phase_idx=phase_2d,
        gae_lambda_combat=gae_lambda_combat,
        gae_lambda_macro=gae_lambda_macro,
        actions_2d=actions_2d,
    )
    advantages = adv_2d.reshape(-1)
    returns = ret_2d.reshape(-1)
    stats: dict[str, Any] = {
        "returns_mean_norm": round(float(np.mean(returns)), 6) if n else 0.0,
        "returns_std_norm": round(float(np.std(returns)), 6) if n else 0.0,
        "value_std_used": round(float(value_std_used), 9),
        "mc_return_std": (
            round(float(mc_return_std), 9) if mc_return_std is not None else None
        ),
        "value_std_state": (
            {k: float(v) for k, v in value_std_state.items()}
            if value_std_state is not None
            else None
        ),
    }
    return advantages, returns, stats


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_values: np.ndarray,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute GAE advantages and returns for a single rollout trajectory."""
    n = len(rewards)
    if not (len(values) == len(dones) == len(next_values) == n):
        raise ValueError("GAE inputs must have the same length")
    advantages = np.zeros(n, dtype=np.float32)
    last_adv = 0.0
    for t in range(n - 1, -1, -1):
        delta = (
            float(rewards[t])
            + float(gamma) * float(next_values[t])
            - float(values[t])
        )
        last_adv = (
            delta
            if bool(dones[t])
            else delta + float(gamma) * float(gae_lambda) * last_adv
        )
        advantages[t] = last_adv
    returns = advantages + np.asarray(values, dtype=np.float32)
    return advantages, returns


def compute_aux_survival_targets_2d(
    global_feats_2d: np.ndarray,
    dones_2d: np.ndarray,
    rewards_2d: np.ndarray,
    truncated_2d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute public-state-only survival labels `[n_envs, steps, 2]` and valid masks.

    Label 0: ``clear_blind`` (round counter advances strictly past current round, or won).
    Label 1: ``survive_next_ante`` (ante advances strictly past current ante, or won).
    Truncated rollout tails whose outcome is not yet determined receive ``valid = 0.0``.
    If ``truncated_2d`` is provided (e.g. max_steps TimeLimit), truncated steps clear
    ``ep_ended`` so their episode is masked out (``valid = 0.0``) instead of labeled as
    a loss.
    """
    gf = np.asarray(global_feats_2d, dtype=np.float32)
    dones = np.asarray(dones_2d, dtype=bool)
    rewards = np.asarray(rewards_2d, dtype=np.float32)
    truncated = (
        np.asarray(truncated_2d, dtype=bool) if truncated_2d is not None else None
    )
    if truncated is not None and truncated.shape != dones.shape:
        raise ValueError(
            f"truncated_2d shape {truncated.shape} != dones_2d shape {dones.shape}"
        )
    n_envs, steps, _ = gf.shape
    antes = np.rint(gf[:, :, 6] * 8.0).astype(np.int32)
    rounds = np.rint(gf[:, :, 7] * 24.0).astype(np.int32)

    targets = np.zeros((n_envs, steps, 2), dtype=np.float32)
    valid = np.zeros((n_envs, steps, 2), dtype=np.float32)

    max_rnd = np.full(n_envs, -1, dtype=np.int32)
    max_ante = np.full(n_envs, -1, dtype=np.int32)
    ep_ended = np.zeros(n_envs, dtype=bool)
    ep_won = np.zeros(n_envs, dtype=bool)

    for t in range(steps - 1, -1, -1):
        d_t = dones[:, t]
        if np.any(d_t):
            max_rnd[d_t] = -1
            max_ante[d_t] = -1
            if truncated is not None:
                tr_t = truncated[:, t]
                real_done = d_t & ~tr_t
                trunc_done = d_t & tr_t
                if np.any(trunc_done):
                    ep_ended[trunc_done] = False
                    ep_won[trunc_done] = False
                if np.any(real_done):
                    ep_ended[real_done] = True
                    ep_won[real_done] = rewards[real_done, t] > 0.5
            else:
                ep_ended[d_t] = True
                ep_won[d_t] = rewards[d_t, t] > 0.5
        a_t = antes[:, t]
        r_t = rounds[:, t]
        max_rnd = np.maximum(max_rnd, r_t)
        max_ante = np.maximum(max_ante, a_t)

        cleared = (max_rnd > r_t) | ep_won
        clear_v = cleared | ep_ended
        survived = (max_ante > a_t) | ep_won
        surv_v = survived | ep_ended

        targets[:, t, 0] = cleared.astype(np.float32)
        valid[:, t, 0] = clear_v.astype(np.float32)
        targets[:, t, 1] = survived.astype(np.float32)
        valid[:, t, 1] = surv_v.astype(np.float32)

    return targets, valid


def compute_aux_econ_targets_2d(gf, dones, rewards, truncated=None, horizon=8):
    gf, dones = np.asarray(gf, np.float32), np.asarray(dones, bool)
    trunc = np.asarray(truncated, bool) if truncated is not None else np.zeros_like(dones)
    e, t, _ = gf.shape
    ts, vs = compute_aux_survival_targets_2d(gf, dones, rewards, truncated_2d=trunc)
    usd, ratio = gf[:, :, 9] * 25.0, gf[:, :, 12]
    rnd = np.rint(gf[:, :, 7] * 24.0).astype(np.int32)
    pref = np.pad(np.cumsum((dones | trunc).astype(np.int32), axis=1), ((0, 0), (1, 0)))
    dmax, rmax, ev, sv = usd.copy(), ratio.copy(), np.zeros((e, t), bool), np.zeros((e, t), bool)
    for h in range(1, min(int(horizon), t) + 1):
        same = (pref[:, h:t] - pref[:, :(k := t - h)]) == 0
        dmax[:, :k] = np.where(same, np.maximum(dmax[:, :k], usd[:, h:]), dmax[:, :k])
        ev[:, :k] |= same
        sb = same & (rnd[:, h:] == rnd[:, :k])
        rmax[:, :k] = np.where(sb, np.maximum(rmax[:, :k], ratio[:, h:]), rmax[:, :k])
        sv[:, :k] |= sb
    boss, sh = gf[:, :, 78] > 0.5, gf[:, :, 1] > 0.5
    tg = [ts[:, :, 0] * boss, ((dmax - usd) >= 2.0) * ev, (rmax >= 1.0) * sv]
    vl = [vs[:, :, 0] * boss, ev, sv * sh]
    return np.stack(tg, -1).astype(np.float32), np.stack(vl, -1).astype(np.float32)


def compute_undiscounted_win_targets_2d(
    dones_2d: np.ndarray,
    rewards_2d: np.ndarray,
    truncated_2d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute undiscounted (`gamma=1.0`) binary episode win labels `[n_envs, steps]`.

    Truncated rollout tails whose episode outcome is unknown receive ``valid = 0.0``.
    If ``truncated_2d`` is provided (e.g. max_steps TimeLimit), truncated steps clear
    ``ep_ended`` so they are masked out (``valid = 0.0``) instead of labeled as losses.
    """
    dones = np.asarray(dones_2d, dtype=bool)
    rewards = np.asarray(rewards_2d, dtype=np.float32)
    truncated = (
        np.asarray(truncated_2d, dtype=bool) if truncated_2d is not None else None
    )
    if truncated is not None and truncated.shape != dones.shape:
        raise ValueError(
            f"truncated_2d shape {truncated.shape} != dones_2d shape {dones.shape}"
        )
    n_envs, steps = dones.shape
    targets = np.zeros((n_envs, steps), dtype=np.float32)
    valid = np.zeros((n_envs, steps), dtype=np.float32)
    ep_ended = np.zeros(n_envs, dtype=bool)
    ep_won = np.zeros(n_envs, dtype=bool)
    for t in range(steps - 1, -1, -1):
        d_t = dones[:, t]
        if np.any(d_t):
            if truncated is not None:
                tr_t = truncated[:, t]
                real_done = d_t & ~tr_t
                trunc_done = d_t & tr_t
                if np.any(trunc_done):
                    ep_ended[trunc_done] = False
                    ep_won[trunc_done] = False
                if np.any(real_done):
                    ep_ended[real_done] = True
                    ep_won[real_done] = rewards[real_done, t] > 0.5
            else:
                ep_ended[d_t] = True
                ep_won[d_t] = rewards[d_t, t] > 0.5
        targets[:, t] = ep_won.astype(np.float32)
        valid[:, t] = ep_ended.astype(np.float32)
    return targets, valid


@dataclass
class PwinEpisodeChunk:
    """Per-chunk full-episode p_win labels plus cross-chunk settlement events.

    ``targets``/``valid`` match :func:`compute_undiscounted_win_targets_2d` for rows
    whose episode terminates inside this chunk. ``settled_keys``/``settled_targets``
    propagate the terminal outcome backward to rows cached from earlier chunks, and
    ``discarded_keys`` drops prior rows whose episode ended with a truncated tail
    (unknown outcome, never labelled as loss). ``unresolved_mask`` marks current
    rows belonging to an episode still in progress at chunk end.
    """

    targets: np.ndarray
    valid: np.ndarray
    row_keys: np.ndarray
    settled_envs: np.ndarray
    settled_targets: np.ndarray
    settled_keys: list[np.ndarray]
    discarded_envs: np.ndarray
    discarded_keys: list[np.ndarray]
    unresolved_mask: np.ndarray


class PwinEpisodeTracker:
    """Cross-chunk undiscounted win label bridge (public-state-only bookkeeping).

    Rollout chunks contain only 128 steps per env, so episodes spanning chunks never
    receive a terminal p_win label. This tracker identifies the ongoing episode per
    env, assigns unique row keys (no state/RNG/privileged data), and reports which
    prior rows settle with a 0/1 outcome, which are discarded by truncation, and
    which current rows remain unresolved for future replay.
    """

    def __init__(self, n_envs: int, *, win_reward_threshold: float = 0.5) -> None:
        n_env = int(n_envs)
        if n_env <= 0:
            raise ValueError(f"n_envs must be > 0, got {n_envs}")
        self.n_envs = n_env
        self.win_reward_threshold = float(win_reward_threshold)
        self._pending_keys: list[list[int]] = [[] for _ in range(n_env)]
        self._next_key = 0

    @property
    def pending_rows(self) -> int:
        return int(sum(len(keys) for keys in self._pending_keys))

    def observe_chunk(
        self,
        dones_2d: np.ndarray,
        rewards_2d: np.ndarray,
        truncated_2d: np.ndarray | None = None,
    ) -> PwinEpisodeChunk:
        dones = np.asarray(dones_2d, dtype=bool)
        rewards = np.asarray(rewards_2d, dtype=np.float32)
        truncated = (
            np.asarray(truncated_2d, dtype=bool) if truncated_2d is not None else None
        )
        if dones.ndim != 2:
            raise ValueError(f"dones_2d must be 2D, got shape {dones.shape}")
        if rewards.shape != dones.shape:
            raise ValueError(
                f"rewards_2d shape {rewards.shape} != dones_2d shape {dones.shape}"
            )
        if truncated is not None and truncated.shape != dones.shape:
            raise ValueError(
                f"truncated_2d shape {truncated.shape} != dones_2d shape {dones.shape}"
            )
        n_env, steps = int(dones.shape[0]), int(dones.shape[1])
        if n_env != self.n_envs:
            raise ValueError(
                f"PwinEpisodeTracker env count mismatch: got {n_env}, expected {self.n_envs}"
            )
        targets, valid = compute_undiscounted_win_targets_2d(
            dones, rewards, truncated_2d=truncated
        )
        row_keys = np.arange(
            self._next_key, self._next_key + n_env * steps, dtype=np.int64
        ).reshape(n_env, steps)
        self._next_key += n_env * steps

        settled_envs: list[int] = []
        settled_targets: list[float] = []
        settled_keys: list[np.ndarray] = []
        discarded_envs: list[int] = []
        discarded_keys: list[np.ndarray] = []
        unresolved_mask = np.zeros((n_env, steps), dtype=bool)

        for e in range(n_env):
            pending = list(self._pending_keys[e])
            done_ts = np.nonzero(dones[e])[0]
            if pending and done_ts.size > 0:
                t_first = int(done_ts[0])
                is_trunc = bool(truncated[e, t_first]) if truncated is not None else False
                keys_arr = np.asarray(pending, dtype=np.int64)
                if is_trunc:
                    discarded_envs.append(e)
                    discarded_keys.append(keys_arr)
                else:
                    outcome = (
                        1.0
                        if float(rewards[e, t_first]) > self.win_reward_threshold
                        else 0.0
                    )
                    settled_envs.append(e)
                    settled_targets.append(outcome)
                    settled_keys.append(keys_arr)
                pending = []
            start = int(done_ts[-1]) + 1 if done_ts.size > 0 else 0
            if start < steps:
                unresolved_mask[e, start:] = True
                pending.extend(int(k) for k in row_keys[e, start:])
            self._pending_keys[e] = pending

        return PwinEpisodeChunk(
            targets=targets,
            valid=valid,
            row_keys=row_keys,
            settled_envs=np.asarray(settled_envs, dtype=np.int64),
            settled_targets=np.asarray(settled_targets, dtype=np.float32),
            settled_keys=settled_keys,
            discarded_envs=np.asarray(discarded_envs, dtype=np.int64),
            discarded_keys=discarded_keys,
            unresolved_mask=unresolved_mask,
        )


def _uniform_subsample_indices(n: int, cap: int) -> np.ndarray:
    n_i = int(n)
    cap_i = int(cap)
    if cap_i <= 0:
        raise ValueError(f"cap must be > 0, got {cap}")
    if n_i <= cap_i:
        return np.arange(max(0, n_i), dtype=np.int64)
    return np.unique(
        np.rint(np.linspace(0.0, float(n_i - 1), cap_i)).astype(np.int64)
    )


class PwinReplayCache:
    """Bounded per-env cache of public-state feature rows for full-episode p_win replay.

    Feature blocks are plain dicts of numpy arrays with a shared leading row axis
    (e.g. ``{"global": [m, D], "group.hand": [m, S, d], "cat_ids": [m, ...],
    "pad_mask": [m, T]}``). No privileged features are accepted or stored. Each env
    holds at most one ongoing episode's pending rows; settle events emit all cached
    rows for that env with the new 0/1 target, truncation discards them, and
    unresolved rows are appended (uniformly subsampled when over the per-env cap).
    The default per-env pending cap (512 rows) covers typical 150-250+ step long
    winning episodes without subsampling Ante-1/early rows; the separate global
    ``max_replay_rows`` (4096) caps total replay rows emitted per cycle across envs.
    """

    def __init__(
        self,
        n_envs: int,
        *,
        max_pending_per_env: int = 512,
        max_replay_rows: int = 4096,
    ) -> None:
        n_env = int(n_envs)
        if n_env <= 0:
            raise ValueError(f"n_envs must be > 0, got {n_envs}")
        if int(max_pending_per_env) <= 0:
            raise ValueError(
                f"max_pending_per_env must be > 0, got {max_pending_per_env}"
            )
        if int(max_replay_rows) <= 0:
            raise ValueError(f"max_replay_rows must be > 0, got {max_replay_rows}")
        self.n_envs = n_env
        self.max_pending_per_env = int(max_pending_per_env)
        self.max_replay_rows = int(max_replay_rows)
        self._pending: list[list[dict[str, np.ndarray]]] = [[] for _ in range(n_env)]
        self._pending_rows: list[int] = [0] * n_env

    @property
    def pending_rows(self) -> int:
        return int(sum(self._pending_rows))

    @staticmethod
    def _row_count(block: dict[str, np.ndarray]) -> int:
        if not block:
            return 0
        first = next(iter(block.values()))
        return int(first.shape[0])

    @staticmethod
    def _concat_blocks(
        blocks: list[dict[str, np.ndarray]],
    ) -> dict[str, np.ndarray]:
        if not blocks:
            return {}
        keys = tuple(blocks[0].keys())
        for block in blocks[1:]:
            if tuple(block.keys()) != keys:
                raise ValueError(
                    "PwinReplayCache feature keys mismatch across blocks: "
                    f"{keys} vs {tuple(block.keys())}"
                )
        out: dict[str, np.ndarray] = {}
        for k in keys:
            parts = [block[k] for block in blocks]
            out[k] = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        return out

    @classmethod
    def _concat_blocks_selected(
        cls,
        blocks: list[dict[str, np.ndarray]],
        idx: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Select sorted global row indices across blocks without full concat."""
        if not blocks:
            return {}
        keys = tuple(blocks[0].keys())
        for block in blocks[1:]:
            if tuple(block.keys()) != keys:
                raise ValueError(
                    "PwinReplayCache feature keys mismatch across blocks: "
                    f"{keys} vs {tuple(block.keys())}"
                )
        idx_arr = np.asarray(idx, dtype=np.int64).reshape(-1)
        row_counts = [cls._row_count(block) for block in blocks]
        offsets = np.cumsum([0] + row_counts, dtype=np.int64)
        bounds = np.searchsorted(idx_arr, offsets, side="left")
        pieces: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        for i, block in enumerate(blocks):
            start = int(bounds[i])
            end = int(bounds[i + 1])
            if end <= start:
                continue
            local = idx_arr[start:end] - offsets[i]
            for k in keys:
                pieces[k].append(block[k][local])
        out: dict[str, np.ndarray] = {}
        for k in keys:
            parts = pieces[k]
            if not parts:
                out[k] = blocks[0][k][np.empty(0, dtype=np.int64)]
            elif len(parts) == 1:
                out[k] = parts[0]
            else:
                out[k] = np.concatenate(parts, axis=0)
        return out

    def clear_env(self, env: int) -> None:
        e = int(env)
        if 0 <= e < self.n_envs:
            self._pending[e] = []
            self._pending_rows[e] = 0

    def append_env(self, env: int, block: dict[str, np.ndarray] | None) -> None:
        e = int(env)
        if e < 0 or e >= self.n_envs:
            raise ValueError(f"env index out of range: {env}")
        if block is None:
            return
        n_rows = self._row_count(block)
        if n_rows <= 0:
            return
        if "privileged" in block:
            raise ValueError("PwinReplayCache refuses privileged features")
        copied = {k: np.asarray(v) for k, v in block.items()}
        for k, arr in copied.items():
            if arr.shape[0] != n_rows:
                raise ValueError(
                    f"feature {k!r} row count {arr.shape[0]} != {n_rows}"
                )
        blocks = self._pending[e]
        if blocks and tuple(blocks[0].keys()) != tuple(copied.keys()):
            raise ValueError(
                "PwinReplayCache feature keys mismatch for env "
                f"{e}: {tuple(blocks[0].keys())} vs {tuple(copied.keys())}"
            )
        blocks.append(copied)
        self._pending_rows[e] += n_rows
        if self._pending_rows[e] > self.max_pending_per_env:
            n_total = sum(self._row_count(block) for block in blocks)
            idx = _uniform_subsample_indices(
                n_total, self.max_pending_per_env
            )
            sub = self._concat_blocks_selected(blocks, idx)
            self._pending[e] = [sub]
            self._pending_rows[e] = int(self._row_count(sub))

    def consume_chunk(
        self,
        *,
        settled_envs: np.ndarray,
        settled_targets: np.ndarray,
        discarded_envs: np.ndarray,
        new_env_blocks: dict[int, dict[str, np.ndarray]] | None = None,
    ) -> dict[str, np.ndarray] | None:
        s_envs = np.asarray(settled_envs, dtype=np.int64).reshape(-1)
        s_targets = np.asarray(settled_targets, dtype=np.float32).reshape(-1)
        if s_envs.shape[0] != s_targets.shape[0]:
            raise ValueError(
                f"settled_envs/settled_targets length mismatch: "
                f"{s_envs.shape[0]} vs {s_targets.shape[0]}"
            )
        replay_blocks: list[list[dict[str, np.ndarray]]] = []
        replay_row_counts: list[int] = []
        replay_target_vals: list[float] = []
        for e_raw, t_raw in zip(s_envs, s_targets, strict=False):
            e = int(e_raw)
            blocks = self._pending[e] if 0 <= e < self.n_envs else []
            if blocks:
                if len(blocks) > 1:
                    keys = tuple(blocks[0].keys())
                    for block in blocks[1:]:
                        if tuple(block.keys()) != keys:
                            raise ValueError(
                                "PwinReplayCache feature keys mismatch across blocks: "
                                f"{keys} vs {tuple(block.keys())}"
                            )
                n_rows = sum(self._row_count(block) for block in blocks)
                if n_rows > 0:
                    replay_blocks.append(list(blocks))
                    replay_row_counts.append(int(n_rows))
                    replay_target_vals.append(float(t_raw))
            self.clear_env(e)
        for e_raw in np.asarray(discarded_envs, dtype=np.int64).reshape(-1):
            self.clear_env(int(e_raw))
        if new_env_blocks:
            for e_raw, block in new_env_blocks.items():
                self.append_env(int(e_raw), block)
        if not replay_blocks:
            return None
        keys = tuple(replay_blocks[0][0].keys())
        for blocks in replay_blocks[1:]:
            block_keys = tuple(blocks[0].keys())
            if block_keys != keys:
                raise ValueError(
                    "PwinReplayCache replay feature keys mismatch: "
                    f"{keys} vs {block_keys}"
                )
        n_total = int(sum(replay_row_counts))
        flat_blocks = [block for blocks in replay_blocks for block in blocks]
        if n_total > self.max_replay_rows:
            idx = _uniform_subsample_indices(n_total, self.max_replay_rows)
            merged_features = self._concat_blocks_selected(flat_blocks, idx)
            selected_targets: list[np.ndarray] = []
            offset = 0
            for n_rows, target_val in zip(
                replay_row_counts, replay_target_vals, strict=False
            ):
                next_offset = offset + n_rows
                start = int(np.searchsorted(idx, offset, side="left"))
                end = int(np.searchsorted(idx, next_offset, side="left"))
                if end > start:
                    selected_targets.append(
                        np.full(end - start, target_val, dtype=np.float32)
                    )
                offset = next_offset
            targets = (
                np.concatenate(selected_targets, axis=0)
                if len(selected_targets) > 1
                else selected_targets[0]
            )
        else:
            merged_features = self._concat_blocks(flat_blocks)
            target_parts = [
                np.full(n_rows, target_val, dtype=np.float32)
                for n_rows, target_val in zip(
                    replay_row_counts, replay_target_vals, strict=False
                )
            ]
            targets = (
                np.concatenate(target_parts, axis=0)
                if len(target_parts) > 1
                else target_parts[0]
            )
        out: dict[str, np.ndarray] = dict(merged_features)
        out["targets"] = targets.astype(np.float32, copy=False)
        return out


def compute_mc_pwin_advantages_2d(
    dones_2d: np.ndarray,
    rewards_2d: np.ndarray,
    p_win_probs_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute phantom-free undiscounted full-MC advantage `[n_envs, steps]` in fp32.

    ``A_t = (outcome_t - clip(p_win_prob(s_t), 0, 1)) * valid_t``.
    Completed losing episodes strictly satisfy ``A_t <= 0.0`` (independent of
    ``V(s')``), and truncated rollout tails (``valid_t == 0.0``) satisfy ``A_t == 0.0``.
    """
    outcome_2d, valid_2d = compute_undiscounted_win_targets_2d(dones_2d, rewards_2d)
    p_win = np.clip(np.asarray(p_win_probs_2d, dtype=np.float32), 0.0, 1.0)
    if p_win.shape != outcome_2d.shape:
        raise ValueError(
            f"p_win_probs_2d shape {p_win.shape} != dones_2d shape {outcome_2d.shape}"
        )
    valid_f = valid_2d.astype(np.float32, copy=False)
    adv_2d = (outcome_2d.astype(np.float32, copy=False) - p_win) * valid_f
    return adv_2d.astype(np.float32, copy=False), valid_f


@dataclass
class TeacherKlSchedule:
    """Stability-gated cosine decay for the online teacher KL penalty.

    Starts decaying only after the PPO rollout looks stable, then reaches zero
    no later than ``hard_cutoff`` progress regardless of stability.
    """

    beta0: float = 0.05
    decay_fraction: float = 0.25
    hard_cutoff: float = 0.60
    stable_approx_kl: float = 0.02
    stable_ev: float = 0.60
    decay_started: bool = False
    decay_start_progress: float | None = None
    min_beta: float = 0.0

    def beta(
        self,
        progress: float,
        *,
        approx_kl: float | None = None,
        explained_variance: float | None = None,
    ) -> float:
        if self.beta0 <= 0.0:
            return 0.0
        if progress >= self.hard_cutoff:
            decayed = 0.0
        elif (
            not self.decay_started
            and approx_kl is not None
            and explained_variance is not None
            and math.isfinite(float(approx_kl))
            and math.isfinite(float(explained_variance))
            and float(approx_kl) < self.stable_approx_kl
            and float(explained_variance) >= self.stable_ev
        ):
            self.decay_started = True
            self.decay_start_progress = float(progress)
            decayed = float(self.beta0)
        elif not self.decay_started or self.decay_start_progress is None:
            decayed = float(self.beta0)
        else:
            frac = (float(progress) - self.decay_start_progress) / max(
                1e-9, self.decay_fraction
            )
            frac = min(1.0, max(0.0, frac))
            decayed = float(self.beta0) * 0.5 * (1.0 + math.cos(math.pi * frac))
        if self.min_beta > 0.0:
            decayed = max(decayed, float(self.min_beta))
        return min(float(self.beta0), decayed)

    def state_dict(self) -> dict[str, Any]:
        return {
            "beta0": self.beta0,
            "decay_fraction": self.decay_fraction,
            "hard_cutoff": self.hard_cutoff,
            "stable_approx_kl": self.stable_approx_kl,
            "stable_ev": self.stable_ev,
            "decay_started": self.decay_started,
            "decay_start_progress": self.decay_start_progress,
            "min_beta": self.min_beta,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any] | None) -> TeacherKlSchedule:
        state = state or {}
        return cls(
            beta0=float(state.get("beta0", 0.05)),
            decay_fraction=float(state.get("decay_fraction", 0.25)),
            hard_cutoff=float(state.get("hard_cutoff", 0.60)),
            stable_approx_kl=float(state.get("stable_approx_kl", 0.02)),
            stable_ev=float(state.get("stable_ev", 0.60)),
            decay_started=bool(state.get("decay_started", False)),
            decay_start_progress=(
                float(state["decay_start_progress"])
                if state.get("decay_start_progress") is not None
                else None
            ),
            min_beta=float(state.get("min_beta", 0.0)),
        )


def physical_return_value_support(
    loss_terminal_score_coef: float = 0.0,
    *,
    v_max: float = 1.0,
) -> tuple[float, float]:
    """Return the physical return support ``[-loss_terminal_score_coef, v_max]``.

    Round rewards are win ``+1.0`` or terminal-loss penalty in
    ``[-loss_terminal_score_coef, 0]`` (and zero otherwise), so discounted returns
    lie inside this interval. ``loss_terminal_score_coef`` must be finite >= 0.
    """
    coef = float(loss_terminal_score_coef)
    hi = float(v_max)
    if not math.isfinite(coef) or coef < 0.0:
        raise ValueError(
            f"loss_terminal_score_coef must be finite and >= 0, got {loss_terminal_score_coef}"
        )
    if not math.isfinite(hi) or hi <= -coef:
        raise ValueError(
            f"Invalid physical value support [{-coef}, {hi}] (v_max must be > -coef)"
        )
    return (-coef, hi)


def value_support_covers_physical_returns(
    vmin: float,
    vmax: float,
    loss_terminal_score_coef: float = 0.0,
    *,
    v_max: float = 1.0,
    atol: float = 1.0e-6,
) -> bool:
    """Whether HL-Gauss support ``[vmin, vmax]`` covers the physical return range."""
    lo = float(vmin)
    hi = float(vmax)
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        return False
    target_lo, target_hi = physical_return_value_support(
        loss_terminal_score_coef, v_max=v_max
    )
    tol = max(0.0, float(atol))
    return bool(lo <= target_lo + tol and hi >= target_hi - tol)


def hl_gauss_bin_edges_and_centers(
    num_bins: int = 51,
    vmin: float = 0.0,
    vmax: float = 1.0,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(edges [B+1], centers [B])` uniformly spanning `[vmin, vmax]`."""
    n = int(num_bins)
    if n < 2:
        raise ValueError(f"HL-Gauss num_bins must be >= 2, got {num_bins}")
    lo = float(vmin)
    hi = float(vmax)
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError(f"Invalid HL-Gauss support [{vmin}, {vmax}]")
    edges = torch.linspace(lo, hi, n + 1, device=device, dtype=dtype)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def hl_gauss_target_probs(
    targets: torch.Tensor,
    *,
    num_bins: int = 51,
    vmin: float = 0.0,
    vmax: float = 1.0,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """Project scalar targets onto HL-Gauss categorical probabilities over `[vmin, vmax]`."""
    if not (math.isfinite(float(sigma_ratio)) and float(sigma_ratio) > 0.0):
        raise ValueError(f"HL-Gauss sigma_ratio must be > 0, got {sigma_ratio}")
    if not bool(torch.isfinite(targets).all()):
        raise ValueError("hl_gauss_target_probs received non-finite target values")
    edges, _ = hl_gauss_bin_edges_and_centers(
        num_bins=num_bins,
        vmin=vmin,
        vmax=vmax,
        device=targets.device,
        dtype=torch.float32,
    )
    bin_width = (float(vmax) - float(vmin)) / float(int(num_bins))
    sigma = float(sigma_ratio) * bin_width
    denom = math.sqrt(2.0) * sigma
    y = targets.float().reshape(-1, 1).clamp(min=float(vmin), max=float(vmax))
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y) / denom))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    row_sum = probs.sum(dim=-1, keepdim=True)
    fallback = torch.full_like(probs, 1.0 / float(int(num_bins)))
    return torch.where(row_sum > 1e-12, probs / row_sum.clamp_min(1e-12), fallback)


def hl_gauss_cross_entropy_loss(
    value_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    num_bins: int = 51,
    vmin: float = 0.0,
    vmax: float = 1.0,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """Mean HL-Gauss cross-entropy loss in fp32 (device-neutral)."""
    q = hl_gauss_target_probs(
        targets,
        num_bins=num_bins,
        vmin=vmin,
        vmax=vmax,
        sigma_ratio=sigma_ratio,
    )
    log_p = F.log_softmax(value_logits.float(), dim=-1)
    return -(q * log_p).sum(dim=-1).mean()


def kl_kickstart_beta(
    steps_done: int | float,
    *,
    beta0: float,
    kickstart_steps: int | float,
) -> float:
    """Linear step-based KL decay `beta0 -> 0.0`, permanently `0.0` after `kickstart_steps`."""
    b0 = max(0.0, float(beta0))
    total = float(kickstart_steps)
    if b0 <= 0.0 or total <= 0.0:
        return 0.0
    done = max(0.0, float(steps_done))
    if done >= total:
        return 0.0
    return b0 * (1.0 - done / total)


def update_adaptive_shop_ent_mult(
    current_mult: float,
    shop_entropy: float | None,
    *,
    target_entropy: float,
    base_mult: float,
    max_mult: float,
    ent_lr: float = 0.25,
) -> float:
    """Dual-style multiplicative update keeping Shop-phase entropy >= `target_entropy`."""
    base = max(0.0, float(base_mult))
    upper = max(base, float(max_mult))
    cur = min(upper, max(base, float(current_mult)))
    if float(target_entropy) <= 0.0 or shop_entropy is None:
        return cur
    ent_val = float(shop_entropy)
    if not math.isfinite(ent_val):
        return cur
    delta = float(ent_lr) * (float(target_entropy) - ent_val)
    delta = min(2.0, max(-2.0, delta))
    nxt = cur * math.exp(delta)
    return min(upper, max(base, nxt))


def update_adaptive_sub_ent_coef(
    current_coef: float,
    subset_entropy: float | None,
    *,
    target_floor: float,
    base_coef: float,
    max_coef: float,
    ent_lr: float = 0.15,
    target_ceil: float = 0.0,
    min_coef: float | None = None,
) -> float:
    """Dual-style multiplicative update keeping subset entropy inside `[floor, ceil]`.

    When ``target_ceil <= 0.0`` (default OFF), preserves the legacy floor-only
    behavior clamped to ``[base_coef, max_coef]``. When ``target_ceil > 0.0``,
    clamps to ``[min_coef (default 0.05 * base_coef), max_coef]`` and lowers the
    coefficient smoothly whenever ``subset_entropy > target_ceil``.
    """
    base = max(0.0, float(base_coef))
    if float(target_ceil) > 0.0:
        lower = max(0.0, float(min_coef)) if min_coef is not None else max(0.0, 0.05 * base)
    else:
        lower = base
    upper = max(lower, float(max_coef))
    cur = min(upper, max(lower, float(current_coef)))
    if subset_entropy is None:
        return cur
    floor = float(target_floor)
    ceil = float(target_ceil)
    if floor <= 0.0 and ceil <= 0.0:
        return cur
    ent_val = float(subset_entropy)
    if not math.isfinite(ent_val):
        return cur
    if ceil > 0.0:
        if floor > 0.0 and ent_val < floor:
            delta = float(ent_lr) * (floor - ent_val)
        elif ent_val > ceil:
            delta = float(ent_lr) * (ceil - ent_val)
        else:
            return cur
    else:
        delta = float(ent_lr) * (floor - ent_val)
    delta = min(2.0, max(-2.0, delta))
    if cur == 0.0 and delta > 0.0:
        cur = min(upper, 1.0e-4)
    nxt = cur * math.exp(delta)
    return min(upper, max(lower, nxt))



def _score_and_select_active_subsets(
    *,
    model: Any,
    cls_out: torch.Tensor,
    hand_out: torch.Tensor,
    hand_pad_mask: torch.Tensor,
    actions_cpu: torch.Tensor,
    play_masks_np: np.ndarray,
    play_feats_np: np.ndarray,
    play_counts_np: np.ndarray,
    disc_masks_np: np.ndarray,
    disc_feats_np: np.ndarray,
    disc_counts_np: np.ndarray,
    action_mode: str,
    generator: torch.Generator | None,
    device: torch.device,
    device_generator: torch.Generator | None = None,
    return_device_tensors: bool = False,
    fixed_buckets: bool = False,
) -> tuple[np.ndarray | torch.Tensor, torch.Tensor]:
    """Run play/disc SubsetScorerHead only on active rows, zero-sync on GPU when requested."""
    n = int(actions_cpu.shape[0])
    on_gpu_fused = bool(return_device_tensors and device.type != "cpu")
    actions_np = actions_cpu.detach().cpu().numpy().astype(np.int64, copy=False)
    play_c_np = np.asarray(play_counts_np).reshape(-1)
    disc_c_np = np.asarray(disc_counts_np).reshape(-1)
    rows_play = np.nonzero((actions_np == 3) & (play_c_np > 0))[0]
    rows_disc = np.nonzero((actions_np == 4) & (disc_c_np > 0))[0]

    if on_gpu_fused:
        subset_idx_dev = torch.zeros(n, dtype=torch.long, device=device)
        subset_logp_dev = torch.zeros(n, dtype=torch.float32, device=device)
        if rows_play.size == 0 and rows_disc.size == 0:
            return subset_idx_dev, subset_logp_dev
        hand_valid = (~hand_pad_mask).to(device=device)

        def _run_branch_dev(
            rows: np.ndarray,
            scorer: Any,
            masks_np: np.ndarray,
            feats_np: np.ndarray,
            counts_np: np.ndarray,
        ) -> None:
            if rows.size == 0:
                return
            rows_t = torch.from_numpy(rows).to(device=device, dtype=torch.long)
            masks_t = torch.from_numpy(
                np.ascontiguousarray(masks_np[rows], dtype=np.int64)
            ).to(device=device)
            feats_t = torch.from_numpy(np.ascontiguousarray(feats_np[rows])).to(
                device=device
            )
            counts_t = torch.from_numpy(
                np.ascontiguousarray(counts_np[rows], dtype=np.int64)
            ).to(device=device)
            k_rows = int(rows.size)
            cls_r = cls_out.index_select(0, rows_t)
            hand_r = hand_out.index_select(0, rows_t)
            hv_r = hand_valid.index_select(0, rows_t)
            if fixed_buckets and device.type != "cpu":
                b_rows = next_fixed_bucket(k_rows)
                if b_rows > k_rows:
                    cls_r = pad_first_dim(cls_r, b_rows, 0)
                    hand_r = pad_first_dim(hand_r, b_rows, 0)
                    hv_r = pad_first_dim(hv_r, b_rows, False)
                    masks_in = pad_first_dim(masks_t, b_rows, 0)
                    feats_in = pad_first_dim(feats_t, b_rows, 0)
                    counts_in = pad_first_dim(counts_t, b_rows, 1)
                else:
                    masks_in, feats_in, counts_in = masks_t, feats_t, counts_t
                logits_r = scorer(
                    cls_r, hand_r, hv_r, masks_in, feats_in, counts_in
                )[:k_rows].float()
            else:
                logits_r = scorer(
                    cls_r, hand_r, hv_r, masks_t, feats_t, counts_t
                ).float()
            m = logits_r.shape[1]
            valid = torch.arange(m, device=device).unsqueeze(0) < counts_t.unsqueeze(1)
            log_probs = F.log_softmax(logits_r.masked_fill(~valid, -1.0e9), dim=-1)
            sampled = _sample_categorical_from_log_probs(
                log_probs,
                valid,
                action_mode=action_mode,
                generator=generator,
                device_generator=device_generator,
            ).to(device=device, dtype=torch.long)
            lp = log_probs.gather(1, sampled.unsqueeze(1)).squeeze(1)
            subset_idx_dev.index_copy_(0, rows_t, sampled)
            subset_logp_dev.index_copy_(0, rows_t, lp.to(dtype=torch.float32))

        _run_branch_dev(rows_play, model.play_scorer, play_masks_np, play_feats_np, play_c_np)
        _run_branch_dev(rows_disc, model.disc_scorer, disc_masks_np, disc_feats_np, disc_c_np)
        return subset_idx_dev, subset_logp_dev

    subset_idx_np = np.zeros(n, dtype=np.int64)
    subset_logp = torch.zeros(n, dtype=torch.float32)
    if rows_play.size == 0 and rows_disc.size == 0:
        if return_device_tensors:
            return torch.from_numpy(subset_idx_np).to(device), subset_logp.to(device)
        return subset_idx_np, subset_logp

    hand_valid = (~hand_pad_mask).to(device=device)

    def _run_branch(
        rows: np.ndarray,
        scorer: Any,
        masks_np: np.ndarray,
        feats_np: np.ndarray,
        counts_np: np.ndarray,
    ) -> None:
        if rows.size == 0:
            return
        rows_t = torch.from_numpy(rows).to(device=device, dtype=torch.long)
        masks_t = torch.from_numpy(
            np.ascontiguousarray(masks_np[rows], dtype=np.int64)
        ).to(device=device)
        feats_t = torch.from_numpy(np.ascontiguousarray(feats_np[rows])).to(
            device=device
        )
        counts_t = torch.from_numpy(
            np.ascontiguousarray(counts_np[rows], dtype=np.int64)
        ).to(device=device)
        logits_cpu = (
            scorer(
                cls_out.index_select(0, rows_t),
                hand_out.index_select(0, rows_t),
                hand_valid.index_select(0, rows_t),
                masks_t,
                feats_t,
                counts_t,
            )
            .detach()
            .float()
            .cpu()
        )
        if action_mode == "argmax":
            for i, row in enumerate(rows):
                cnt = int(counts_np[row])
                if cnt > 0:
                    subset_idx_np[row] = int(logits_cpu[i, :cnt].argmax())
        else:
            m = logits_cpu.shape[1]
            c = torch.as_tensor(counts_np[rows], dtype=torch.long)
            valid = torch.arange(m).unsqueeze(0) < c.unsqueeze(1)
            row_logits = logits_cpu.masked_fill(~valid, -1.0e9)
            dist = torch.distributions.Categorical(logits=row_logits, validate_args=False)
            sampled = torch.multinomial(
                dist.probs, num_samples=1, generator=generator
            ).squeeze(1)
            subset_idx_np[rows] = sampled.numpy().astype(np.int64, copy=False)
            subset_logp[rows] = dist.log_prob(sampled).detach().float().cpu()

    _run_branch(rows_play, model.play_scorer, play_masks_np, play_feats_np, play_c_np)
    _run_branch(rows_disc, model.disc_scorer, disc_masks_np, disc_feats_np, disc_c_np)
    if return_device_tensors:
        return torch.from_numpy(subset_idx_np).to(device), subset_logp.to(device)
    return subset_idx_np, subset_logp


def _sparse_subset_log_prob_and_entropy(
    *,
    model: Any,
    cls_out: torch.Tensor,
    hand_out: torch.Tensor,
    hand_pad_mask: torch.Tensor,
    actions: torch.Tensor,
    subset_masks: torch.Tensor | None = None,
    subset_feats: torch.Tensor | None = None,
    subset_counts: torch.Tensor | None = None,
    subset_chosen: torch.Tensor | None = None,
    play_idx: torch.Tensor | None = None,
    disc_idx: torch.Tensor | None = None,
    play_masks_act: torch.Tensor | None = None,
    play_feats_act: torch.Tensor | None = None,
    play_counts_act: torch.Tensor | None = None,
    play_chosen_act: torch.Tensor | None = None,
    disc_masks_act: torch.Tensor | None = None,
    disc_feats_act: torch.Tensor | None = None,
    disc_counts_act: torch.Tensor | None = None,
    disc_chosen_act: torch.Tensor | None = None,
    play_teacher_lp_act: torch.Tensor | None = None,
    disc_teacher_lp_act: torch.Tensor | None = None,
    play_phys_in_act: torch.Tensor | None = None,
    play_score_ratio_act: torch.Tensor | None = None,
    disc_phys_in_act: torch.Tensor | None = None,
    kl_temperature: float = 1.0,
    return_kl: bool = False,
    need_entropy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute subset log-prob per row and mean active subset entropy on active rows only.

    Accepts optional CPU-precomputed ``play_idx``/``disc_idx`` (avoiding ``torch.nonzero``
    syncs) and pre-sliced active ``play_*_act``/``disc_*_act`` tensors (avoiding transferring
    inactive rows of ``subset_feats``). When ``return_kl=True``, also returns per-row
    ``KL(teacher || student)`` over valid subsets (0 on inactive rows).
    """
    device = cls_out.device
    bsz = cls_out.shape[0]
    hand_valid = (~hand_pad_mask).to(device=device)
    if play_idx is None or disc_idx is None:
        assert subset_counts is not None
        counts_l = subset_counts.to(device=device, dtype=torch.long).reshape(-1)
        play_idx = torch.nonzero((actions == 3) & (counts_l > 0), as_tuple=False).squeeze(1)
        disc_idx = torch.nonzero((actions == 4) & (counts_l > 0), as_tuple=False).squeeze(1)
    else:
        counts_l = (
            subset_counts.to(device=device, dtype=torch.long).reshape(-1)
            if subset_counts is not None
            else None
        )
    chosen_l = (
        subset_chosen.to(device=device, dtype=torch.long).reshape(-1)
        if subset_chosen is not None
        else None
    )

    subset_lp = torch.zeros(bsz, dtype=torch.float32, device=device)
    row_ent = torch.zeros(bsz, dtype=torch.float32, device=device)
    row_subset_kl = torch.zeros(bsz, dtype=torch.float32, device=device)
    active_count = int(play_idx.numel() + disc_idx.numel())
    if active_count == 0:
        zero_ent = torch.zeros((), dtype=torch.float32, device=device)
        if return_kl:
            return subset_lp, zero_ent, row_subset_kl
        return subset_lp, zero_ent

    def _branch(
        rows: torch.Tensor,
        scorer: Any,
        masks_a: torch.Tensor | None,
        feats_a: torch.Tensor | None,
        counts_a: torch.Tensor | None,
        chosen_a: torch.Tensor | None,
        teacher_lp_a: torch.Tensor | None = None,
        phys_in_a: torch.Tensor | None = None,
        score_ratio_a: torch.Tensor | None = None,
    ) -> None:
        if rows.numel() == 0:
            return
        if masks_a is None or feats_a is None or counts_a is None or chosen_a is None:
            assert subset_masks is not None and subset_feats is not None
            assert counts_l is not None and chosen_l is not None
            masks_a = subset_masks.index_select(0, rows)
            feats_a = subset_feats.index_select(0, rows)
            counts_a = counts_l.index_select(0, rows)
            chosen_a = chosen_l.index_select(0, rows)
        else:
            if phys_in_a is None and feats_a.dtype == torch.float16:
                feats_a = feats_a.float()
        k_rows = int(rows.numel())
        bucket = next_fixed_bucket(k_rows)
        scorer_kwargs: dict[str, torch.Tensor] = {}
        if phys_in_a is not None:
            scorer_kwargs["precomputed_phys_in"] = pad_first_dim(phys_in_a, bucket, 0.0)
        if score_ratio_a is not None:
            scorer_kwargs["precomputed_score_ratio"] = pad_first_dim(
                score_ratio_a, bucket, 0.0
            )
        logits_pad = scorer(
            pad_first_dim(cls_out.index_select(0, rows), bucket, 0.0),
            pad_first_dim(hand_out.index_select(0, rows), bucket, 0.0),
            pad_first_dim(hand_valid.index_select(0, rows), bucket, False),
            pad_first_dim(masks_a, bucket, 0),
            pad_first_dim(feats_a, bucket, 0.0),
            pad_first_dim(counts_a, bucket, 1),
            **scorer_kwargs,
        )
        logits_r = logits_pad[:k_rows].float()
        m = logits_r.shape[1]
        valid = torch.arange(m, device=device).unsqueeze(0) < counts_a.unsqueeze(1)
        log_probs = F.log_softmax(logits_r.masked_fill(~valid, -1.0e9), dim=-1)
        idx_clamped = chosen_a.clamp(min=0, max=max(0, m - 1))
        ok = valid.gather(1, idx_clamped.unsqueeze(1)).squeeze(1)
        lp = log_probs.gather(1, idx_clamped.unsqueeze(1)).squeeze(1)
        lp = torch.where(ok, lp, torch.zeros_like(lp))
        subset_lp.index_copy_(0, rows, lp.to(dtype=subset_lp.dtype))
        if need_entropy:
            probs = log_probs.exp()
            ent = -(probs * log_probs).sum(dim=-1)
            ent = torch.where(valid.any(dim=1), ent, torch.zeros_like(ent))
            row_ent.index_copy_(0, rows, ent.to(dtype=row_ent.dtype))
        if return_kl and teacher_lp_a is not None:
            kl_r = masked_row_teacher_kl(
                logits_r,
                teacher_lp_a[:, :m],
                valid,
                temperature=kl_temperature,
            )
            row_subset_kl.index_copy_(0, rows, kl_r.to(dtype=row_subset_kl.dtype))

    _branch(
        play_idx,
        model.play_scorer,
        play_masks_act,
        play_feats_act,
        play_counts_act,
        play_chosen_act,
        play_teacher_lp_act,
        play_phys_in_act,
        play_score_ratio_act,
    )
    _branch(
        disc_idx,
        model.disc_scorer,
        disc_masks_act,
        disc_feats_act,
        disc_counts_act,
        disc_chosen_act,
        disc_teacher_lp_act,
        disc_phys_in_act,
        None,
    )
    mean_ent = row_ent.sum() / float(max(1, active_count))
    if return_kl:
        return subset_lp, mean_ent, row_subset_kl
    return subset_lp, mean_ent


