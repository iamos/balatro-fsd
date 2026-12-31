#!/usr/bin/env python3
"""Neural value-guided 2-ply shop & combat lookahead evaluator (public-state only).

Supports both `pointer_v1` (native 17-way action_type + 49-slot entity pointer) and legacy
`phase_multi` (36-macro) checkpoints with zero training and zero strategy heuristics:

  * baseline : greedy policy (with optional `--combat-lookahead` Phase 0 CRN search).
  * search   : at Shop-phase decisions, runs symmetric KL-regularized 1/2-ply scoring:
                 - 1-ply deterministic: V(s')  + tau * log pi(a1 | s)
                 - 2-ply deterministic: V(s'') + tau * (log pi(a1 | s) + log pi(a2 | s'))
                 - stochastic / NextRound / un-simulated: V(s) + tau * log pi(a | s)
               Combined with Top-K policy pruning (`--shop-top-k`) over deterministic 1-ply
               candidates (always keeping the baseline greedy action) and a conservative
               override margin gate (`--shop-margin`):
                 override iff best_score > base_score + margin.

All lookahead transitions run on read-only scratch clones in Rust (`crates/` untouched).
Sealed holdout seeds are never touched.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from eval_token_transformer import (  # noqa: E402
    HYBRID_OBS_DIM,
    NUM_MACRO_ACTIONS,
    _model_out,
    check_fixture_logit_parity,
)

from balatro_fsd._native import NativeEvalArena  # noqa: E402
from balatro_fsd.review.postmortem import validate_postmortem_seed  # noqa: E402
from balatro_fsd.review.seed_registry import validate_eval_seed_window  # noqa: E402
from balatro_fsd.training.obs_versions import (  # noqa: E402
    DEFAULT_OBS_VERSION,
    ENTITY_SLOTS,
    OBS_VERSION_CHOICES,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_flat_dim_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.token_encoder import (  # noqa: E402
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
)
from balatro_fsd.training.token_model import (  # noqa: E402
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
)
from balatro_fsd.training.token_online import (  # noqa: E402
    POINTER_ENTITY_ACTION_TYPES,
    load_token_checkpoint,
    native_token_tensors,
    sample_pointer_policy,
    slice_token_inputs_for_model,
)

CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS
SELECTING_HAND_PHASE = 1
SHOP_PHASE = 3

# Legal deterministic shop macro IDs. `BuyAndUse` (10..13) and `UseConsumable` (31..32) are
# filtered by the Rust lookahead to deterministic consumables only; RNG-bearing consumables
# are rejected before execution and remain in the safe stochastic prior set.
DET_SHOP_MACROS = tuple(range(6, 16)) + tuple(range(26, 33)) + (34, 35)
DET_SHOP_MACRO_SET = frozenset(DET_SHOP_MACROS)
BUYCARD_MACROS = (6, 7, 8, 9)
SELL_JOKER_MACROS = (26, 27, 28, 29, 30)
EXPAND_2PLY_FIRST_MACROS = frozenset((*SELL_JOKER_MACROS, *BUYCARD_MACROS))
STOCHASTIC_MACROS = (16, 17, 18, 19)
MAX_CANDIDATES = 64
CANDIDATE_VALUE_CHUNK = 1024

# Pointer shop constants (matching crates/balatro-core/src/pointer.rs).
PTR_PLAY_SUBSET = 3
PTR_DISCARD_SUBSET = 4
PTR_BUY_SHOP_ITEM = 5
PTR_BUY_AND_USE_SHOP_ITEM = 6
PTR_BUY_VOUCHER = 7
PTR_BUY_PACK = 8
PTR_REROLL_SHOP = 9
PTR_NEXT_ROUND = 10
PTR_SELL_JOKER = 13
PTR_SELL_CONSUMABLE = 14
PTR_USE_CONSUMABLE = 15
PTR_SHOP_ACTION_TYPES = (
    PTR_BUY_SHOP_ITEM,
    PTR_BUY_AND_USE_SHOP_ITEM,
    PTR_BUY_VOUCHER,
    PTR_BUY_PACK,
    PTR_REROLL_SHOP,
    PTR_NEXT_ROUND,
    PTR_SELL_JOKER,
    PTR_SELL_CONSUMABLE,
    PTR_USE_CONSUMABLE,
)
PTR_JOKER_TOKEN_START = 17
PTR_CONSUMABLE_TOKEN_START = 27
PTR_SHOP_TOKEN_START = 31
PTR_ENTITY_ACTION_SET = frozenset(POINTER_ENTITY_ACTION_TYPES)

# Combat Lookahead Phase 0 flag/terminal bits (matching crates/balatro-infer/src/lookahead.rs).
LA_FLAG_VALID = 1 << 0
LA_FLAG_INSTANT_WIN = 1 << 1
LA_FLAG_INSTANT_LOSS = 1 << 2
LA_FLAG_EVALUATED = 1 << 3
LA_TERMINAL_NONE = 0
LA_TERMINAL_WIN = 1
LA_TERMINAL_LOSS = 2

# Split constants keep the generated report free of local username/path literals.
_HOME_PREFIX = "/" + "Us" + "ers/"
_USER_TOKEN = "ia" + "mos"
_USER_TOKEN_RE = re.compile(re.escape(_USER_TOKEN), re.IGNORECASE)


def _scrub_text(value: str) -> str:
    repo = str(Path(__file__).resolve().parents[1])
    home = str(Path.home())
    for prefix in (repo, home, _HOME_PREFIX + _USER_TOKEN):
        if prefix and prefix in value:
            value = value.replace(prefix, "<redacted>")
    value = re.sub(r"/Us" + r"ers/[^/\s\"']+", "<redacted-home>", value)
    value = _USER_TOKEN_RE.sub("<redacted-user>", value)
    return value


def _scrub_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return _scrub_text(obj)
    if isinstance(obj, dict):
        return {str(k): _scrub_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub_obj(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


# ---------------------------------------------------------------------------
# Pure RL helper functions (unit-tested in test_shop_search_symmetric.py)
# ---------------------------------------------------------------------------


def compute_pointer_action_log_probs(
    type_logits: torch.Tensor,
    entity_logits: torch.Tensor,
    action_type_mask: torch.Tensor,
    entity_mask: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute masked 17-way type log-probs and 49-slot entity log-probs in float32."""
    at_mask = action_type_mask.to(dtype=torch.bool)
    masked_type = type_logits.float().masked_fill(~at_mask, -1e9)
    log_p_type = torch.log_softmax(masked_type, dim=-1)
    log_p_type = torch.where(at_mask, log_p_type, torch.full_like(log_p_type, -math.inf))

    ent_mask = entity_mask.to(dtype=torch.bool)
    masked_ent = entity_logits.float().masked_fill(~ent_mask, -1e9)
    log_p_ent = torch.log_softmax(masked_ent, dim=-1)
    log_p_ent = torch.where(ent_mask, log_p_ent, torch.full_like(log_p_ent, -math.inf))
    return (
        log_p_type.detach().cpu().numpy().astype(np.float32, copy=False),
        log_p_ent.detach().cpu().numpy().astype(np.float32, copy=False),
    )


def pointer_action_log_prob(
    log_p_type_row: np.ndarray,
    log_p_ent_row: np.ndarray,
    action_type: int,
    entity_slot: int,
) -> float:
    """Exact decomposed pointer_v1 log-probability: log p(type|s) + log p(entity|s, type)."""
    at = int(action_type)
    lp = float(log_p_type_row[at])
    if at in PTR_ENTITY_ACTION_SET:
        lp += float(log_p_ent_row[at, int(entity_slot)])
    return lp


def pointer_to_shop_macro_map(
    action_type_mask_row: np.ndarray,
    entity_mask_row: np.ndarray,
    legacy_mask_row: np.ndarray | None = None,
) -> tuple[dict[tuple[int, int], int], dict[int, tuple[int, int]]]:
    """Map legal shop `pointer_v1` `(action_type, entity_slot)` pairs <-> 36-macro IDs."""
    ptr_to_macro: dict[tuple[int, int], int] = {}
    macro_to_ptr: dict[int, tuple[int, int]] = {}

    def _bind(at: int, slot: int, macro_id: int) -> None:
        if legacy_mask_row is not None and not bool(legacy_mask_row[macro_id]):
            return
        ptr_to_macro[(at, slot)] = macro_id
        macro_to_ptr[macro_id] = (at, slot)

    # BuyCard (5, 31+i) <-> 6+i and BuyAndUse (6, 31+i) <-> 10+i
    for i in range(4):
        slot = PTR_SHOP_TOKEN_START + i
        if bool(action_type_mask_row[PTR_BUY_SHOP_ITEM]) and bool(
            entity_mask_row[PTR_BUY_SHOP_ITEM, slot]
        ):
            _bind(PTR_BUY_SHOP_ITEM, slot, 6 + i)
        if bool(action_type_mask_row[PTR_BUY_AND_USE_SHOP_ITEM]) and bool(
            entity_mask_row[PTR_BUY_AND_USE_SHOP_ITEM, slot]
        ):
            _bind(PTR_BUY_AND_USE_SHOP_ITEM, slot, 10 + i)

    # SellJoker (13, 17+i) <-> 26+i (slots 0..4 supported by 36-macro shop lookahead)
    if bool(action_type_mask_row[PTR_SELL_JOKER]):
        for i in range(5):
            slot = PTR_JOKER_TOKEN_START + i
            if bool(entity_mask_row[PTR_SELL_JOKER, slot]):
                _bind(PTR_SELL_JOKER, slot, 26 + i)

    # SellConsumable (14, 27+i) <-> 34+i and UseConsumable (15, 27+i) <-> 31+i
    for i in range(2):
        slot = PTR_CONSUMABLE_TOKEN_START + i
        if bool(action_type_mask_row[PTR_SELL_CONSUMABLE]) and bool(
            entity_mask_row[PTR_SELL_CONSUMABLE, slot]
        ):
            _bind(PTR_SELL_CONSUMABLE, slot, 34 + i)
        if bool(action_type_mask_row[PTR_USE_CONSUMABLE]) and bool(
            entity_mask_row[PTR_USE_CONSUMABLE, slot]
        ):
            _bind(PTR_USE_CONSUMABLE, slot, 31 + i)

    # BuyVoucher (7, slot) paired sorted 1:1 with legal voucher macros (14, 15).
    if bool(action_type_mask_row[PTR_BUY_VOUCHER]):
        v_slots = [
            int(s)
            for s in np.nonzero(entity_mask_row[PTR_BUY_VOUCHER])[0]
            if PTR_SHOP_TOKEN_START <= int(s) < PTR_SHOP_TOKEN_START + 8
        ]
        if legacy_mask_row is not None:
            v_macros = [m for m in (14, 15) if bool(legacy_mask_row[m])]
        else:
            v_macros = [14, 15][: len(v_slots)]
        for slot, macro_id in zip(v_slots, v_macros):
            ptr_to_macro[(PTR_BUY_VOUCHER, slot)] = macro_id
            macro_to_ptr[macro_id] = (PTR_BUY_VOUCHER, slot)

    return ptr_to_macro, macro_to_ptr


def legal_pointer_shop_actions(
    action_type_mask_row: np.ndarray,
    entity_mask_row: np.ndarray,
) -> list[tuple[int, int]]:
    """Enumerate every legal `pointer_v1` action `(action_type, entity_slot)` at Shop phase."""
    actions: list[tuple[int, int]] = []
    for at in range(POINTER_NUM_ACTION_TYPES):
        if not bool(action_type_mask_row[at]):
            continue
        if at in PTR_ENTITY_ACTION_SET:
            for slot in np.nonzero(entity_mask_row[at])[0]:
                actions.append((at, int(slot)))
        else:
            actions.append((at, 0))
    return actions


def prune_and_plan_shop_candidates(
    legal_det_macros: list[int],
    log_pi_by_macro: dict[int, float],
    base_macro: int | None,
    top_k: int,
    max_candidates: int = MAX_CANDIDATES,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Top-K policy pruning over deterministic 1-ply actions + 2-ply combo expansion.

    Always retains `base_macro` if it is a legal deterministic shop macro.
    """
    k_limit = max(1, int(top_k))
    ranked = sorted(
        (m for m in legal_det_macros if m in DET_SHOP_MACRO_SET),
        key=lambda m: (-float(log_pi_by_macro.get(m, -math.inf)), m),
    )
    pruned_1ply = ranked[:k_limit]
    if (
        base_macro is not None
        and base_macro in DET_SHOP_MACRO_SET
        and base_macro in legal_det_macros
        and base_macro not in pruned_1ply
    ):
        pruned_1ply.append(base_macro)

    plans: list[tuple[int, int]] = [(m, -1) for m in pruned_1ply]
    first_2ply = [m for m in pruned_1ply if m in EXPAND_2PLY_FIRST_MACROS]
    for a1 in first_2ply:
        for a2 in BUYCARD_MACROS:
            if len(plans) >= max_candidates:
                break
            plans.append((a1, a2))
        if len(plans) >= max_candidates:
            break
    return pruned_1ply, plans


def select_shop_action_symmetric(
    *,
    base_key: Any,
    base_value: float,
    base_log_pi: float,
    sim_1ply: dict[Any, float],
    sim_1ply_log_pi: dict[Any, float],
    sim_2ply: dict[tuple[Any, int], float],
    sim_2ply_log_pi: dict[tuple[Any, int], float],
    unsim_log_pi: dict[Any, float],
    tau: float,
    margin: float,
) -> tuple[Any, int, str, bool, float, float]:
    """Symmetric KL-regularized shop action selection with conservative margin gate.

    Every candidate (deterministic 1-ply, deterministic 2-ply, stochastic/NextRound) uses the
    exact same `tau * log_pi` prior term so no action class carries an artificial penalty.
    """
    tau_f = float(tau)
    margin_f = float(margin)

    if base_key in sim_1ply:
        base_score = float(sim_1ply[base_key]) + tau_f * float(sim_1ply_log_pi[base_key])
    else:
        base_score = float(base_value) + tau_f * float(base_log_pi)

    best_score = -math.inf
    best_key: Any = base_key
    best_follow = -1
    best_kind = "fallback"

    for key, val in sim_1ply.items():
        score = float(val) + tau_f * float(sim_1ply_log_pi[key])
        if score > best_score:
            best_score = score
            best_key = key
            best_follow = -1
            best_kind = "1ply"

    for (key1, macro2), val in sim_2ply.items():
        score = float(val) + tau_f * float(sim_2ply_log_pi[(key1, macro2)])
        if score > best_score:
            best_score = score
            best_key = key1
            best_follow = int(macro2)
            best_kind = "2ply"

    for key, lp in unsim_log_pi.items():
        score = float(base_value) + tau_f * float(lp)
        if score > best_score:
            best_score = score
            best_key = key
            best_follow = -1
            best_kind = "stochastic"

    if best_kind == "fallback":
        return base_key, -1, "fallback", False, base_score, base_score

    is_override = (best_key != base_key) or (best_follow >= 0)
    if is_override and not (best_score > base_score + margin_f):
        return base_key, -1, "margin_kept", False, base_score, base_score
    return best_key, best_follow, best_kind, is_override, best_score, base_score


def _estimate_followup_buy_log_pi(
    out_s1: dict[str, torch.Tensor],
    pad_s1: torch.Tensor,
    is_pointer: bool,
) -> np.ndarray:
    """Compute log pi(BuyCard(j) | s') for slots j=0..3 from batched 1-ply forward outputs."""
    b = int(out_s1["policy_logits"].shape[0])
    if is_pointer:
        type_logits = out_s1["policy_logits"].float()
        shop_mask = torch.zeros_like(type_logits, dtype=torch.bool)
        for at in PTR_SHOP_ACTION_TYPES:
            shop_mask[:, at] = True
        log_p_type = torch.log_softmax(type_logits.masked_fill(~shop_mask, -1e9), dim=-1)
        log_p_buy_type = log_p_type[:, PTR_BUY_SHOP_ITEM : PTR_BUY_SHOP_ITEM + 1]  # (B, 1)

        ent_logits = out_s1["pointer_entity_logits"][
            :, PTR_BUY_SHOP_ITEM, PTR_SHOP_TOKEN_START : PTR_SHOP_TOKEN_START + 4
        ].float()
        # Non-pad shop slots in `s'`: pad_mask == 0 means present (valid token).
        slot_valid = ~pad_s1[:, PTR_SHOP_TOKEN_START : PTR_SHOP_TOKEN_START + 4].to(
            dtype=torch.bool
        )
        # Guard against all-masked edge rows.
        any_valid = slot_valid.any(dim=-1, keepdim=True)
        safe_slot_valid = torch.where(any_valid, slot_valid, torch.ones_like(slot_valid))
        log_p_ent = torch.log_softmax(ent_logits.masked_fill(~safe_slot_valid, -1e9), dim=-1)
        lp = (log_p_buy_type + log_p_ent).clamp(max=0.0)
        lp = torch.where(torch.isfinite(lp), lp, torch.full_like(lp, -20.0))
        return lp.detach().cpu().numpy().astype(np.float32, copy=False)

    macro_logits = out_s1["policy_logits"].float()
    shop_mask = torch.zeros_like(macro_logits, dtype=torch.bool)
    for m in (*DET_SHOP_MACROS, *STOCHASTIC_MACROS):
        if m < macro_logits.shape[-1]:
            shop_mask[:, m] = True
    log_p = torch.log_softmax(macro_logits.masked_fill(~shop_mask, -1e9), dim=-1)
    lp = log_p[:, BUYCARD_MACROS[0] : BUYCARD_MACROS[-1] + 1].clamp(max=0.0)
    lp = torch.where(torch.isfinite(lp), lp, torch.full_like(lp, -20.0))
    return lp.detach().cpu().numpy().astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Model & evaluation loop
# ---------------------------------------------------------------------------


def _load_model(
    checkpoint: Path,
    device: torch.device,
    subset_mode: bool,
    use_physics_skip: bool = False,
    physics_skip_dim: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    skip_override = True if use_physics_skip else None
    dim_override = int(physics_skip_dim) if physics_skip_dim is not None else None
    if subset_mode or skip_override is not None or dim_override is not None:
        model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
            checkpoint,
            device=device,
            dropout=0.0,
            enable_subset_scorer=True if subset_mode else None,
            use_split_phase_heads=True if skip_override is not None else None,
            use_physics_skip=skip_override,
            physics_skip_dim=dim_override,
        )
        model.use_bf16_autocast = False
        model.eval()
        return model, cfg
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config") or {}
    from balatro_fsd.training.token_model import (
        BalatroEntityTokenTransformer,
        model_kwargs_from_config,
    )

    model = BalatroEntityTokenTransformer(
        **model_kwargs_from_config(cfg, dropout=0.0, use_bf16_autocast=False)
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, cfg


def _forward_tokens_opt(
    model: Any,
    global_feats: torch.Tensor,
    groups: list[torch.Tensor] | tuple[torch.Tensor, ...],
    cat_ids: torch.Tensor,
    pad_mask: torch.Tensor,
    *,
    compute_pointer_entity: bool,
    physics_summary: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Forward token batch, skipping the `(B, 17, 49)` pointer entity head when unneeded."""
    g_s, grp_s, cat_s, pad_s = slice_token_inputs_for_model(
        model, global_feats, list(groups), cat_ids, pad_mask
    )
    if getattr(model, "policy_head_mode", "") == "pointer_v1":
        fwd_kwargs: dict[str, Any] = {
            "compute_pointer_entity": compute_pointer_entity,
        }
        if bool(getattr(model, "use_physics_skip", False)):
            if physics_summary is None:
                raise ValueError("physics_summary is required for use_physics_skip model")
            fwd_kwargs["physics_summary"] = physics_summary
        return model(g_s, grp_s, cat_s, pad_s, **fwd_kwargs)
    return model(g_s, grp_s, cat_s, pad_s)


CRITIC_SOURCE_CHOICES = ("value_head", "critic_base", "p_win_prob")


def _public_values(model: Any, out: dict[str, torch.Tensor], critic_source: str) -> np.ndarray:
    """Return public-state-only critic values for the current batch."""
    if critic_source == "p_win_prob":
        p_win = out.get("p_win_prob")
        if p_win is None:
            raise ValueError(
                "critic_source='p_win_prob' requires 'p_win_prob' in model output "
                "(checkpoint must have use_p_win_head=True)"
            )
        values = p_win.detach().float().cpu().numpy().reshape(-1)
        if not np.all(np.isfinite(values)):
            raise ValueError("non-finite p_win_prob returned by model")
        return values
    if critic_source == "critic_base":
        critic = getattr(model, "critic_mlp", None)
        base = getattr(critic, "base", None) if critic is not None else None
        features = out.get("val_features")
        if features is None:
            features = out.get("features")
        if base is not None and features is not None:
            values = base(features).squeeze(-1)
            return values.detach().float().cpu().numpy()
    return out["value"].detach().float().cpu().numpy()


def _run_combat_lookahead(
    *,
    arena: NativeEvalArena,
    model: Any,
    device: torch.device,
    obs_version: str,
    critic_source: str,
    k: int,
    phases: np.ndarray,
    actions_np: np.ndarray,
    card_masks: np.ndarray,
    action_type_mask_buf: np.ndarray | None,
    play_m: np.ndarray,
    play_c: np.ndarray,
    play_logits_np: np.ndarray,
    disc_m: np.ndarray,
    disc_c: np.ndarray,
    disc_logits_np: np.ndarray,
    top_play: int,
    top_disc: int,
    k_shuffles: int,
    budget_ms: float,
    bufs: dict[str, np.ndarray],
) -> tuple[int, int, int]:
    """Run Combat Phase 0 CRN lookahead on SelectingHand rows and return (eligible, changed, fallbacks)."""
    max_cands = int(bufs["max_cands"])
    c_types = bufs["types"]
    c_masks = bufs["masks"]
    c_counts = bufs["counts"]
    c_flags = bufs["flags"]
    c_term = bufs["term"]
    c_g = bufs["g"]
    c_grp = bufs["grp"]
    c_cat = bufs["cat"]
    c_pad = bufs["pad"]
    c_ps = bufs.get("summary")
    physics_skip = bool(getattr(model, "use_physics_skip", False))
    physics_skip_dim = int(
        getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM)
        if physics_skip
        else 0
    )

    c_types.fill(0)
    c_masks.fill(0)
    c_counts.fill(0)

    row_cands: dict[int, list[tuple[int, int, float]]] = {}
    combat_rows = np.nonzero(phases == SELECTING_HAND_PHASE)[0]
    for row_np in combat_rows:
        row = int(row_np)
        base_at = int(actions_np[row])
        if base_at not in (PTR_PLAY_SUBSET, PTR_DISCARD_SUBSET):
            continue
        base_cm = int(card_masks[row])
        if base_cm == 0:
            continue
        p_cnt = int(play_c[row])
        d_cnt = int(disc_c[row])
        can_play = p_cnt > 0 and (
            action_type_mask_buf is None
            or bool((int(action_type_mask_buf[row]) >> PTR_PLAY_SUBSET) & 1)
        )
        can_disc = d_cnt > 0 and (
            action_type_mask_buf is None
            or bool((int(action_type_mask_buf[row]) >> PTR_DISCARD_SUBSET) & 1)
        )
        cands: list[tuple[int, int, float]] = [(base_at, base_cm, 0.0)]
        seen: set[tuple[int, int]] = {(base_at, base_cm)}

        if can_play and top_play > 0:
            p_scores = play_logits_np[row, :p_cnt]
            p_order = np.argsort(-p_scores, kind="mergesort")
            p_added = 1 if base_at == PTR_PLAY_SUBSET else 0
            for slot in p_order:
                if p_added >= top_play:
                    break
                cm = int(play_m[row, int(slot)])
                if cm == 0 or (PTR_PLAY_SUBSET, cm) in seen:
                    continue
                seen.add((PTR_PLAY_SUBSET, cm))
                cands.append((PTR_PLAY_SUBSET, cm, float(p_scores[int(slot)])))
                p_added += 1

        if can_disc and top_disc > 0:
            d_scores = disc_logits_np[row, :d_cnt]
            d_order = np.argsort(-d_scores, kind="mergesort")
            d_added = 1 if base_at == PTR_DISCARD_SUBSET else 0
            for slot in d_order:
                if d_added >= top_disc:
                    break
                cm = int(disc_m[row, int(slot)])
                if cm == 0 or (PTR_DISCARD_SUBSET, cm) in seen:
                    continue
                seen.add((PTR_DISCARD_SUBSET, cm))
                cands.append((PTR_DISCARD_SUBSET, cm, float(d_scores[int(slot)])))
                d_added += 1

        if len(cands) < 2:
            continue
        cands = cands[:max_cands]
        base_idx = row * max_cands
        for ci, (at, cm, _pr) in enumerate(cands):
            c_types[base_idx + ci] = at
            c_masks[base_idx + ci] = cm
        c_counts[row] = len(cands)
        row_cands[row] = cands

    if not row_cands:
        return 0, 0, 0

    written = int(
        arena.write_combat_lookahead_into(
            c_types,
            c_masks,
            c_counts,
            max_cands,
            k_shuffles,
            budget_ms,
            0,
            c_flags,
            c_term,
            c_g,
            c_grp,
            c_cat,
            c_pad,
            physics_summary=c_ps,
        )
    )
    if written != k:
        raise RuntimeError(f"combat lookahead written {written} != {k}")

    eval_flat_rows: list[int] = []
    for row, cands in row_cands.items():
        base_cand = row * max_cands
        for ci in range(len(cands)):
            cand_idx = base_cand + ci
            flag = int(c_flags[cand_idx])
            if not (flag & LA_FLAG_VALID) or not (flag & LA_FLAG_EVALUATED):
                continue
            if flag & (LA_FLAG_INSTANT_WIN | LA_FLAG_INSTANT_LOSS):
                continue
            for kk in range(k_shuffles):
                flat = cand_idx * k_shuffles + kk
                if int(c_term[flat]) == LA_TERMINAL_NONE:
                    eval_flat_rows.append(flat)

    leaf_val_map: dict[int, float] = {}
    if eval_flat_rows:
        idx = np.asarray(eval_flat_rows, dtype=np.int64)
        vals = np.empty((len(eval_flat_rows),), dtype=np.float32)
        for start in range(0, len(eval_flat_rows), CANDIDATE_VALUE_CHUNK):
            end = min(len(eval_flat_rows), start + CANDIDATE_VALUE_CHUNK)
            chunk_idx = idx[start:end]
            cg_t, cgrp_t, ccat_t, cpad_t = native_token_tensors(
                np.ascontiguousarray(c_g[chunk_idx]),
                np.ascontiguousarray(c_grp[chunk_idx]),
                np.ascontiguousarray(c_cat[chunk_idx]),
                np.ascontiguousarray(c_pad[chunk_idx]),
                device=device,
                obs_version=obs_version,
            )
            leaf_ps_t = None
            if physics_skip:
                if c_ps is None:
                    raise RuntimeError("combat lookahead physics_summary buffer missing")
                leaf_ps_t = torch.from_numpy(
                    np.ascontiguousarray(
                        c_ps[chunk_idx, :physics_skip_dim], dtype=np.float32
                    )
                ).to(device)
            with torch.no_grad():
                cout = _forward_tokens_opt(
                    model,
                    cg_t,
                    cgrp_t,
                    ccat_t,
                    cpad_t,
                    compute_pointer_entity=False,
                    physics_summary=leaf_ps_t,
                )
                vals[start:end] = _public_values(model, cout, critic_source)
        for flat, v in zip(eval_flat_rows, vals):
            fv = float(v)
            if math.isfinite(fv):
                leaf_val_map[flat] = fv

    eligible = len(row_cands)
    changed = 0
    fallbacks = 0
    for row, cands in row_cands.items():
        base_cand = row * max_cands
        best_score = -math.inf
        best_idx = 0
        any_valid = False
        for ci, (_at, _cm, prior) in enumerate(cands):
            cand_idx = base_cand + ci
            flag = int(c_flags[cand_idx])
            if not (flag & LA_FLAG_VALID) or not (flag & LA_FLAG_EVALUATED):
                continue
            if flag & LA_FLAG_INSTANT_WIN:
                score = 10.0 + 1e-3 * prior
                any_valid = True
            elif flag & LA_FLAG_INSTANT_LOSS:
                score = -10.0
                any_valid = True
            else:
                acc = 0.0
                cnt = 0
                for kk in range(k_shuffles):
                    flat = cand_idx * k_shuffles + kk
                    term = int(c_term[flat])
                    if term == LA_TERMINAL_WIN:
                        acc += 2.0
                        cnt += 1
                    elif term == LA_TERMINAL_LOSS:
                        acc -= 2.0
                        cnt += 1
                    elif flat in leaf_val_map:
                        acc += leaf_val_map[flat]
                        cnt += 1
                if cnt == 0:
                    continue
                score = acc / cnt
                any_valid = True
            if score > best_score:
                best_score = score
                best_idx = ci
        if not any_valid:
            fallbacks += 1
            continue
        if best_idx != 0:
            actions_np[row] = cands[best_idx][0]
            card_masks[row] = cands[best_idx][1]
            changed += 1
    return eligible, changed, fallbacks


def _run_eval(
    *,
    model: Any,
    device: torch.device,
    args: argparse.Namespace,
    shop_search: bool,
) -> dict[str, Any]:
    subset_mode = bool(args.subset_select_mode)
    is_pointer = getattr(model, "policy_head_mode", "") == "pointer_v1"
    physics_skip = bool(getattr(model, "use_physics_skip", False))
    physics_skip_dim = int(
        getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM)
        if physics_skip
        else 0
    )
    combat_la = bool(getattr(args, "combat_lookahead", False))
    if (subset_mode or is_pointer) and not bool(getattr(model, "enable_subset_scorer", False)):
        raise RuntimeError(
            "--subset-select-mode / pointer_v1 requires a model with enable_subset_scorer=True"
        )
    if combat_la and not (subset_mode and is_pointer):
        raise RuntimeError("--combat-lookahead currently requires pointer_v1 + --subset-select-mode")

    obs_version = normalize_obs_version(
        getattr(args, "obs_version", None) or DEFAULT_OBS_VERSION
    )
    global_token_dim = global_token_dim_for_version(obs_version)
    group_flat_dim = group_flat_dim_for_version(obs_version)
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
        stop_on_win=bool(args.stop_on_win),
        optimize_order=bool(args.optimize_order),
        obs_version=obs_version,
        deck=str(getattr(args, "deck", "b_red") or "b_red"),
        back=getattr(args, "back", None),
    )
    max_slots = int(arena.max_slots)
    obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
    masks = np.empty((max_slots, NUM_MACRO_ACTIONS), dtype=np.uint8)
    global_f = np.empty((max_slots, global_token_dim), dtype=np.float32)
    group_f = np.empty((max_slots, group_flat_dim), dtype=np.float32)
    cat_f = np.empty((max_slots, CAT_STRIDE), dtype=np.int64)
    pad_f = np.empty((max_slots, TOKEN_SEQ_LEN), dtype=np.uint8)
    play_m = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
    play_f = np.empty((max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    play_c = np.empty((max_slots,), dtype=np.int32)
    disc_m = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
    disc_f = np.empty((max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    disc_c = np.empty((max_slots,), dtype=np.int32)
    physics_summary_f = (
        np.empty((max_slots, PHYSICS_SUMMARY_DIM), dtype=np.float32)
        if physics_skip
        else None
    )

    action_type_mask_buf = entity_mask_buf = None
    card_active_buf = card_min_buf = card_max_buf = None
    card_allowed_buf = card_forced_buf = None
    if is_pointer:
        action_type_mask_buf = np.empty((max_slots,), dtype=np.uint32)
        entity_mask_buf = np.empty((max_slots, POINTER_NUM_ACTION_TYPES), dtype=np.uint64)
        card_active_buf = np.empty((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
        card_min_buf = np.empty((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
        card_max_buf = np.empty((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
        card_allowed_buf = np.empty((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)
        card_forced_buf = np.empty((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)

    # Shop lookahead buffers.
    nrows = max_slots * MAX_CANDIDATES
    la_actions = np.full((nrows, 2), -1, dtype=np.int64)
    la_actions_flat = la_actions.reshape(-1)
    la_counts = np.zeros((max_slots,), dtype=np.int64)
    la_valid = np.zeros((nrows,), dtype=np.uint8)
    la_g = np.empty((nrows, global_token_dim), dtype=np.float32)
    la_grp = np.empty((nrows, group_flat_dim), dtype=np.float32)
    la_cat = np.empty((nrows, CAT_STRIDE), dtype=np.int64)
    la_pad = np.empty((nrows, TOKEN_SEQ_LEN), dtype=np.uint8)
    la_ps = (
        np.zeros((nrows, PHYSICS_SUMMARY_DIM), dtype=np.float32)
        if physics_skip
        else None
    )

    # Combat lookahead buffers (allocated only when enabled).
    combat_bufs: dict[str, np.ndarray] | None = None
    combat_max_cands = max(2, int(args.combat_top_play) + int(args.combat_top_disc))
    combat_k = max(1, int(args.combat_k_shuffles))
    if combat_la:
        c_total = max_slots * combat_max_cands
        c_rows = c_total * combat_k
        combat_bufs = {
            "max_cands": np.int64(combat_max_cands),
            "types": np.zeros((c_total,), dtype=np.uint8),
            "masks": np.zeros((c_total,), dtype=np.uint32),
            "counts": np.zeros((max_slots,), dtype=np.uint8),
            "flags": np.zeros((c_total,), dtype=np.uint8),
            "term": np.zeros((c_rows,), dtype=np.uint8),
            "g": np.empty((c_rows, global_token_dim), dtype=np.float32),
            "grp": np.empty((c_rows, group_flat_dim), dtype=np.float32),
            "cat": np.empty((c_rows, CAT_STRIDE), dtype=np.int64),
            "pad": np.empty((c_rows, TOKEN_SEQ_LEN), dtype=np.uint8),
            "summary": (
                np.zeros((c_rows, PHYSICS_SUMMARY_DIM), dtype=np.float32)
                if physics_skip
                else None
            ),
        }

    tau = float(args.shop_tau)
    margin = float(args.shop_margin)
    shop_top_k = max(1, int(args.shop_top_k))
    shop_budget_ms = float(args.shop_budget_ms)

    t0 = time.monotonic()
    steps_done = 0
    batches = 0
    runtime_max_logit_diff = 0.0

    shop_batches = 0
    shop_decisions = 0
    lookahead_candidates_total = 0
    pruned_1ply_total = 0
    valid_1ply_total = 0
    valid_2ply_total = 0
    stochastic_candidates_total = 0
    overrides_total = 0
    margin_kept_total = 0
    chosen_1ply_total = 0
    chosen_2ply_total = 0
    chosen_2ply_executed = 0
    chosen_2ply_cancelled = 0
    chosen_stochastic_total = 0
    chosen_macro_counts: dict[str, int] = {}
    combat_eligible_total = 0
    combat_changed_total = 0
    combat_fallbacks_total = 0
    nan_found = False

    # Per-seed pending 2-ply shop follow-up `(action_type, entity_slot)` for `pointer_v1`.
    pending_followups: dict[str, tuple[int, int]] = {}
    at_bits = np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)
    ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)

    while not arena.is_done:
        k = int(arena.write_batch_into(obs, masks))
        if k <= 0:
            break
        kt = int(arena.write_token_batch_into(global_f, group_f, cat_f, pad_f))
        if kt != k:
            raise RuntimeError(f"arena token batch size mismatch: {kt} != {k}")
        ps_t = None
        if physics_skip:
            assert physics_summary_f is not None
            ks_ps = int(arena.write_physics_summary_into(physics_summary_f))
            if ks_ps != k:
                raise RuntimeError(
                    f"arena physics_summary batch size mismatch: {ks_ps} != {k}"
                )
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
            obs_version=obs_version,
        )
        mask_bool_np = masks[:k].astype(bool)
        mask_t = torch.from_numpy(np.ascontiguousarray(mask_bool_np)).to(device)
        subset_kwargs: dict[str, Any] = {}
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
            subset_kwargs = {
                "play_masks": torch.from_numpy(
                    np.ascontiguousarray(play_m_k, dtype=np.int64)
                ).to(device),
                "play_feats": torch.from_numpy(np.ascontiguousarray(play_f[:k])).to(device),
                "play_counts": torch.from_numpy(
                    np.ascontiguousarray(play_c_k, dtype=np.int64)
                ).to(device),
                "disc_masks": torch.from_numpy(
                    np.ascontiguousarray(disc_m_k, dtype=np.int64)
                ).to(device),
                "disc_feats": torch.from_numpy(np.ascontiguousarray(disc_f[:k])).to(device),
                "disc_counts": torch.from_numpy(
                    np.ascontiguousarray(disc_c_k, dtype=np.int64)
                ).to(device),
            }

        action_type_mask_t = entity_mask_t = None
        at_mask_bool_np = ent_mask_bool_np = None
        card_active_t = card_min_t = card_max_t = card_allowed_t = card_forced_t = None
        if is_pointer:
            assert (
                action_type_mask_buf is not None
                and entity_mask_buf is not None
                and card_active_buf is not None
                and card_min_buf is not None
                and card_max_buf is not None
                and card_allowed_buf is not None
                and card_forced_buf is not None
            )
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
            at_mask_bool_np = (
                (action_type_mask_buf[:k, None] >> at_bits[None, :]) & np.uint32(1)
            ).astype(bool)
            ent_mask_bool_np = (
                (entity_mask_buf[:k, :, None] >> ent_shifts[None, None, :])
                & np.uint64(1)
            ).astype(bool)
            action_type_mask_t = torch.from_numpy(at_mask_bool_np).to(device)
            entity_mask_t = torch.from_numpy(ent_mask_bool_np).to(device)
            card_active_t = torch.from_numpy(card_active_buf[:k].astype(np.int64)).to(device)
            card_min_t = torch.from_numpy(card_min_buf[:k].astype(np.int64)).to(device)
            card_max_t = torch.from_numpy(card_max_buf[:k].astype(np.int64)).to(device)
            card_allowed_t = torch.from_numpy(card_allowed_buf[:k].astype(np.int64)).to(device)
            card_forced_t = torch.from_numpy(card_forced_buf[:k].astype(np.int64)).to(device)

        active_seeds = arena.active_seeds() if (is_pointer and shop_search) else None
        phases = global_f[:k, :6].argmax(axis=1)

        t_dec = time.perf_counter()
        with torch.no_grad():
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
            logits_t = out["policy_logits"]
            if is_pointer:
                assert (
                    action_type_mask_t is not None
                    and entity_mask_t is not None
                    and card_active_t is not None
                    and card_min_t is not None
                    and card_max_t is not None
                    and card_allowed_t is not None
                    and card_forced_t is not None
                )
                ptr_sample = sample_pointer_policy(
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
                    ptr_sample["action_types"]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.int64, copy=True)
                )
                entity_slots_np = (
                    ptr_sample["entity_slots"]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.int64, copy=True)
                )
                card_targets_np = (
                    ptr_sample["card_targets"]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.int64, copy=True)
                )
                if shop_search:
                    log_p_type_np, log_p_ent_np = compute_pointer_action_log_probs(
                        logits_t,
                        out["pointer_entity_logits"],
                        action_type_mask_t,
                        entity_mask_t,
                    )
                    values_np = _public_values(model, out, args.critic_source)
                else:
                    log_p_type_np = log_p_ent_np = values_np = None
                logits_np = None
            else:
                masked_logits = logits_t.masked_fill(~mask_t, -1e9)
                actions_np = (
                    masked_logits.argmax(dim=-1)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.int64, copy=True)
                )
                entity_slots_np = None
                card_targets_np = None
                log_p_type_np = log_p_ent_np = None
                if shop_search:
                    logits_np = logits_t.detach().float().cpu().numpy()
                    values_np = _public_values(model, out, args.critic_source)
                else:
                    logits_np = values_np = None

        card_masks = np.zeros(k, dtype=np.uint32)
        play_logits_np = disc_logits_np = None
        if subset_mode:
            assert play_m_k is not None and play_c_k is not None
            assert disc_m_k is not None and disc_c_k is not None
            play_logits_np = out["play_subset_logits"].detach().float().cpu().numpy()
            disc_logits_np = out["disc_subset_logits"].detach().float().cpu().numpy()
            selecting = phases == SELECTING_HAND_PHASE
            play_rows = np.nonzero(selecting & (actions_np == PTR_PLAY_SUBSET))[0]
            disc_rows = np.nonzero(selecting & (actions_np == PTR_DISCARD_SUBSET))[0]
            for row in play_rows:
                cnt = int(play_c_k[row])
                if cnt <= 0:
                    continue
                slot = int(np.argmax(play_logits_np[row, :cnt]))
                card_masks[row] = int(play_m_k[row, slot])
            for row in disc_rows:
                cnt = int(disc_c_k[row])
                if cnt <= 0:
                    continue
                slot = int(np.argmax(disc_logits_np[row, :cnt]))
                card_masks[row] = int(disc_m_k[row, slot])

        if combat_la and combat_bufs is not None:
            assert (
                play_m_k is not None
                and play_c_k is not None
                and disc_m_k is not None
                and disc_c_k is not None
                and play_logits_np is not None
                and disc_logits_np is not None
            )
            elig, chg, fb = _run_combat_lookahead(
                arena=arena,
                model=model,
                device=device,
                obs_version=obs_version,
                critic_source=args.critic_source,
                k=k,
                phases=phases,
                actions_np=actions_np,
                card_masks=card_masks,
                action_type_mask_buf=action_type_mask_buf[:k]
                if action_type_mask_buf is not None
                else None,
                play_m=play_m_k,
                play_c=play_c_k,
                play_logits_np=play_logits_np,
                disc_m=disc_m_k,
                disc_c=disc_c_k,
                disc_logits_np=disc_logits_np,
                top_play=int(args.combat_top_play),
                top_disc=int(args.combat_top_disc),
                k_shuffles=combat_k,
                budget_ms=float(args.combat_budget_ms),
                bufs=combat_bufs,
            )
            combat_eligible_total += elig
            combat_changed_total += chg
            combat_fallbacks_total += fb

        followups = np.full(k, -1, dtype=np.int64)
        if shop_search:
            assert values_np is not None
            if not np.all(np.isfinite(values_np)):
                nan_found = True

            # Handle queued 2-ply shop follow-ups for `pointer_v1` first.
            skip_search_rows: set[int] = set()
            if is_pointer and active_seeds is not None:
                assert (
                    entity_slots_np is not None
                    and card_targets_np is not None
                    and at_mask_bool_np is not None
                    and ent_mask_bool_np is not None
                )
                for row in range(k):
                    seed = active_seeds[row]
                    if seed not in pending_followups:
                        continue
                    fu_at, fu_slot = pending_followups.pop(seed)
                    if (
                        int(phases[row]) == SHOP_PHASE
                        and bool(at_mask_bool_np[row, fu_at])
                        and bool(ent_mask_bool_np[row, fu_at, fu_slot])
                    ):
                        actions_np[row] = fu_at
                        entity_slots_np[row] = fu_slot
                        card_targets_np[row] = 0
                        skip_search_rows.add(row)
                        chosen_2ply_executed += 1
                    else:
                        chosen_2ply_cancelled += 1

            shop_rows = [
                int(r) for r in np.nonzero(phases == SHOP_PHASE)[0] if int(r) not in skip_search_rows
            ]
            if shop_rows:
                shop_batches += 1
                shop_decisions += len(shop_rows)
                la_actions.fill(-1)
                la_counts.fill(0)

                row_plans: dict[int, list[tuple[int, int]]] = {}
                row_plan_index: dict[int, dict[tuple[int, int], int]] = {}
                row_meta: dict[int, dict[str, Any]] = {}

                if not is_pointer:
                    assert logits_np is not None
                    safe_logits = np.where(mask_bool_np, logits_np, -1e9).astype(np.float32)
                    max_logits = safe_logits.max(axis=1, keepdims=True)
                    log_z = max_logits[:, 0] + np.log(
                        np.exp(safe_logits - max_logits).sum(axis=1)
                    )
                    log_pi_legacy = safe_logits - log_z[:, None]
                else:
                    log_pi_legacy = None

                for row in shop_rows:
                    legal_legacy = mask_bool_np[row]
                    if is_pointer:
                        assert (
                            at_mask_bool_np is not None
                            and ent_mask_bool_np is not None
                            and log_p_type_np is not None
                            and log_p_ent_np is not None
                            and entity_slots_np is not None
                        )
                        ptr_to_macro, macro_to_ptr = pointer_to_shop_macro_map(
                            at_mask_bool_np[row],
                            ent_mask_bool_np[row],
                            legal_legacy,
                        )
                        all_ptr_actions = legal_pointer_shop_actions(
                            at_mask_bool_np[row], ent_mask_bool_np[row]
                        )
                        lp_by_key: dict[Any, float] = {
                            (at, slot): pointer_action_log_prob(
                                log_p_type_np[row], log_p_ent_np[row], at, slot
                            )
                            for (at, slot) in all_ptr_actions
                        }
                        base_at = int(actions_np[row])
                        base_slot = (
                            int(entity_slots_np[row]) if base_at in PTR_ENTITY_ACTION_SET else 0
                        )
                        base_key: Any = (base_at, base_slot)
                        base_macro = ptr_to_macro.get(base_key)
                        legal_det_macros = list(macro_to_ptr.keys())
                        lp_by_macro = {
                            m: lp_by_key[ptr_key] for m, ptr_key in macro_to_ptr.items()
                        }
                        row_meta[row] = {
                            "ptr_to_macro": ptr_to_macro,
                            "macro_to_ptr": macro_to_ptr,
                            "lp_by_key": lp_by_key,
                            "all_keys": all_ptr_actions,
                            "base_key": base_key,
                            "base_macro": base_macro,
                        }
                    else:
                        assert log_pi_legacy is not None
                        legal_det_macros = [
                            m for m in DET_SHOP_MACROS if bool(legal_legacy[m])
                        ]
                        all_macros = [
                            m for m in range(NUM_MACRO_ACTIONS) if bool(legal_legacy[m])
                        ]
                        lp_by_key = {m: float(log_pi_legacy[row, m]) for m in all_macros}
                        base_macro = int(actions_np[row])
                        row_meta[row] = {
                            "ptr_to_macro": None,
                            "macro_to_ptr": None,
                            "lp_by_key": lp_by_key,
                            "all_keys": all_macros,
                            "base_key": base_macro,
                            "base_macro": base_macro,
                        }
                        lp_by_macro = {m: lp_by_key[m] for m in legal_det_macros}

                    pruned_1ply, plans = prune_and_plan_shop_candidates(
                        legal_det_macros=legal_det_macros,
                        log_pi_by_macro=lp_by_macro,
                        base_macro=base_macro,
                        top_k=shop_top_k,
                        max_candidates=MAX_CANDIDATES,
                    )
                    pruned_1ply_total += len(pruned_1ply)
                    base_flat = row * MAX_CANDIDATES
                    plan_idx: dict[tuple[int, int], int] = {}
                    for c, (a1, a2) in enumerate(plans):
                        la_actions[base_flat + c, 0] = a1
                        la_actions[base_flat + c, 1] = a2
                        plan_idx[(a1, a2)] = c
                    la_counts[row] = len(plans)
                    row_plans[row] = plans
                    row_plan_index[row] = plan_idx
                    lookahead_candidates_total += len(plans)

                written = int(
                    arena.write_shop_lookahead_into(
                        la_actions_flat,
                        la_counts,
                        MAX_CANDIDATES,
                        la_valid,
                        la_g,
                        la_grp,
                        la_cat,
                        la_pad,
                        budget_ms=shop_budget_ms,
                        physics_summary=la_ps,
                    )
                )
                if written != k:
                    raise RuntimeError(f"shop lookahead written {written} != {k}")

                valid_flat_rows: list[int] = []
                valid_meta: list[tuple[int, int, int]] = []
                for row in shop_rows:
                    base_flat = row * MAX_CANDIDATES
                    for c, (a1, a2) in enumerate(row_plans[row]):
                        flat = base_flat + c
                        if int(la_valid[flat]) != 0:
                            valid_flat_rows.append(flat)
                            valid_meta.append((row, a1, a2))

                valid_values = np.empty((len(valid_flat_rows),), dtype=np.float32)
                followup_lp_by_flat: dict[int, np.ndarray] = {}
                if valid_flat_rows:
                    rows_with_2ply: set[tuple[int, int]] = {
                        (r_i, a1_i) for (r_i, a1_i, a2_i) in valid_meta if a2_i >= 0
                    }
                    need_ent = bool(rows_with_2ply)
                    idx = np.asarray(valid_flat_rows, dtype=np.int64)
                    for start in range(0, len(valid_flat_rows), CANDIDATE_VALUE_CHUNK):
                        end = min(len(valid_flat_rows), start + CANDIDATE_VALUE_CHUNK)
                        chunk_idx = idx[start:end]
                        cg_t, cgrp_t, ccat_t, cpad_t = native_token_tensors(
                            np.ascontiguousarray(la_g[chunk_idx]),
                            np.ascontiguousarray(la_grp[chunk_idx]),
                            np.ascontiguousarray(la_cat[chunk_idx]),
                            np.ascontiguousarray(la_pad[chunk_idx]),
                            device=device,
                            obs_version=obs_version,
                        )
                        leaf_ps_t = None
                        if physics_skip:
                            if la_ps is None:
                                raise RuntimeError("shop lookahead physics_summary buffer missing")
                            leaf_ps_t = torch.from_numpy(
                                np.ascontiguousarray(
                                    la_ps[chunk_idx, :physics_skip_dim],
                                    dtype=np.float32,
                                )
                            ).to(device)
                        with torch.no_grad():
                            cout = _forward_tokens_opt(
                                model,
                                cg_t,
                                cgrp_t,
                                ccat_t,
                                cpad_t,
                                compute_pointer_entity=need_ent,
                                physics_summary=leaf_ps_t,
                            )
                            chunk_vals = _public_values(model, cout, args.critic_source)
                            chunk_fu_lp = (
                                _estimate_followup_buy_log_pi(
                                    cout, cpad_t, is_pointer=is_pointer
                                )
                                if need_ent
                                else None
                            )
                        valid_values[start:end] = chunk_vals
                        if chunk_fu_lp is not None:
                            for offset in range(end - start):
                                r_i, a1_i, a2_i = valid_meta[start + offset]
                                if a2_i < 0 and (r_i, a1_i) in rows_with_2ply:
                                    followup_lp_by_flat[int(chunk_idx[offset])] = (
                                        chunk_fu_lp[offset]
                                    )
                    if not np.all(np.isfinite(valid_values)):
                        nan_found = True

                value_by_flat: dict[int, float] = {}
                for i, (row_i, _a1, a2) in enumerate(valid_meta):
                    v = float(valid_values[i])
                    if not math.isfinite(v):
                        continue
                    value_by_flat[valid_flat_rows[i]] = v
                    if a2 < 0:
                        valid_1ply_total += 1
                    else:
                        valid_2ply_total += 1

                for row in shop_rows:
                    meta = row_meta[row]
                    base_val = float(values_np[row])
                    lp_by_key = meta["lp_by_key"]
                    base_key = meta["base_key"]
                    base_lp = float(lp_by_key.get(base_key, 0.0))
                    macro_to_ptr = meta["macro_to_ptr"]
                    plan_idx = row_plan_index[row]
                    base_flat = row * MAX_CANDIDATES

                    sim_1ply: dict[Any, float] = {}
                    sim_1ply_lp: dict[Any, float] = {}
                    sim_1ply_flat: dict[int, int] = {}
                    sim_1ply_macros: set[int] = set()
                    sim_2ply: dict[tuple[Any, int], float] = {}
                    sim_2ply_lp: dict[tuple[Any, int], float] = {}

                    for c, (a1, a2) in enumerate(row_plans[row]):
                        flat = base_flat + c
                        if flat not in value_by_flat:
                            continue
                        key1: Any = macro_to_ptr[a1] if is_pointer else a1
                        lp1 = float(lp_by_key.get(key1, -math.inf))
                        if not math.isfinite(lp1):
                            continue
                        if a2 < 0:
                            sim_1ply[key1] = value_by_flat[flat]
                            sim_1ply_lp[key1] = lp1
                            sim_1ply_flat[a1] = flat
                            sim_1ply_macros.add(a1)
                        else:
                            # `log_pi_2(a2 | s')` from the 1-ply `s'` forward pass (reused).
                            parent_flat = sim_1ply_flat.get(a1)
                            slot_idx = a2 - BUYCARD_MACROS[0]
                            if (
                                parent_flat is not None
                                and parent_flat in followup_lp_by_flat
                                and 0 <= slot_idx < 4
                            ):
                                lp2 = float(followup_lp_by_flat[parent_flat][slot_idx])
                            else:
                                lp2 = -math.log(4.0)
                            sim_2ply[(key1, a2)] = value_by_flat[flat]
                            sim_2ply_lp[(key1, a2)] = lp1 + lp2

                    unsim_lp: dict[Any, float] = {}
                    for key in meta["all_keys"]:
                        if key in sim_1ply:
                            continue
                        lp = float(lp_by_key.get(key, -math.inf))
                        if math.isfinite(lp):
                            unsim_lp[key] = lp
                    stochastic_candidates_total += len(unsim_lp)

                    chosen_key, chosen_follow, chosen_kind, overridden, _best_s, _base_s = (
                        select_shop_action_symmetric(
                            base_key=base_key,
                            base_value=base_val,
                            base_log_pi=base_lp,
                            sim_1ply=sim_1ply,
                            sim_1ply_log_pi=sim_1ply_lp,
                            sim_2ply=sim_2ply,
                            sim_2ply_log_pi=sim_2ply_lp,
                            unsim_log_pi=unsim_lp,
                            tau=tau,
                            margin=margin,
                        )
                    )

                    if chosen_kind == "1ply":
                        chosen_1ply_total += 1
                    elif chosen_kind == "2ply":
                        chosen_2ply_total += 1
                    elif chosen_kind == "stochastic":
                        chosen_stochastic_total += 1
                    elif chosen_kind == "margin_kept":
                        margin_kept_total += 1
                    if overridden:
                        overrides_total += 1

                    if is_pointer:
                        assert entity_slots_np is not None and card_targets_np is not None
                        c_at, c_slot = chosen_key
                        if chosen_key != base_key:
                            actions_np[row] = int(c_at)
                            entity_slots_np[row] = int(c_slot)
                            card_targets_np[row] = 0
                        if chosen_follow >= 0 and active_seeds is not None:
                            fu_slot = PTR_SHOP_TOKEN_START + (chosen_follow - BUYCARD_MACROS[0])
                            pending_followups[active_seeds[row]] = (PTR_BUY_SHOP_ITEM, fu_slot)
                        macro_key = f"p{c_at}@{c_slot}" + (
                            f"+{chosen_follow}" if chosen_follow >= 0 else ""
                        )
                    else:
                        actions_np[row] = int(chosen_key)
                        followups[row] = int(chosen_follow)
                        macro_key = f"{chosen_key}" + (
                            f"+{chosen_follow}" if chosen_follow >= 0 else ""
                        )
                    chosen_macro_counts[macro_key] = (
                        chosen_macro_counts.get(macro_key, 0) + 1
                    )

        batch_ms = (time.perf_counter() - t_dec) * 1000.0
        if is_pointer:
            assert entity_slots_np is not None and card_targets_np is not None
            arena.step_batch_pointer(
                actions_np.astype(np.uint8),
                entity_slots_np.astype(np.uint8),
                np.ascontiguousarray(card_masks, dtype=np.uint32),
                np.ascontiguousarray(card_targets_np.astype(np.uint32)),
                batch_latency_ms=batch_ms,
            )
        elif shop_search:
            arena.step_batch_with_cards_followups_i64(
                np.ascontiguousarray(actions_np, dtype=np.int64),
                np.ascontiguousarray(card_masks, dtype=np.uint32),
                np.ascontiguousarray(followups, dtype=np.int64),
                batch_latency_ms=batch_ms,
            )
        elif subset_mode:
            arena.step_batch_with_cards_i64(
                np.ascontiguousarray(actions_np, dtype=np.int64),
                np.ascontiguousarray(card_masks, dtype=np.uint32),
                batch_latency_ms=batch_ms,
            )
        else:
            arena.step_batch_i64(
                np.ascontiguousarray(actions_np, dtype=np.int64),
                batch_latency_ms=batch_ms,
            )
        steps_done += k
        batches += 1
        if batches % 200 == 0:
            print(
                f"[{'search' if shop_search else 'baseline'}] batches={batches} "
                f"decisions={steps_done} active={arena.active_count} "
                f"elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )

    summary = json.loads(arena.summary_json())
    trunc = summary.get("token_truncation") or {"total": 0, "counts": {}}
    attempts = int(summary.get("card_mask_attempts", 0))
    fallbacks = int(summary.get("card_mask_fallbacks", 0))
    result: dict[str, Any] = {
        "player": "student",
        "policy_head_mode": "pointer_v1" if is_pointer else "phase_multi",
        "obs_version": obs_version,
        "combat_lookahead_enabled": bool(combat_la),
        "shop_search_enabled": bool(shop_search),
        "games": int(summary.get("games", args.games)),
        "seed_prefix": summary.get("seed_prefix", args.seed_prefix),
        "seed_start": int(args.seed_start),
        "stake": int(args.stake),
        "max_steps": int(args.max_steps),
        "stop_on_win": bool(args.stop_on_win),
        "subset_select_mode": subset_mode,
        "optimize_order": bool(args.optimize_order),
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
        "latency_p99_ms": round(float(summary.get("latency_p99_ms", 0.0)), 4),
        "latency_mean_ms": round(
            float(summary.get("mean_decision_latency_ms", 0.0)), 4
        ),
        "batch_decisions": batches,
        "batch_mean_size": round(steps_done / max(1, batches), 2),
        "elapsed_s": round(float(summary.get("elapsed_s", time.monotonic() - t0)), 2),
        "truncation": trunc,
        "token_truncation_total": int(trunc.get("total", 0)),
        "card_mask_attempts": attempts,
        "card_mask_fallbacks": fallbacks,
        "card_mask_fallback_rate_pct": (
            round(100.0 * fallbacks / attempts, 4) if attempts else 0.0
        ),
        "order_optimization": summary.get("order_optimization"),
        "runtime_max_logit_diff": float(runtime_max_logit_diff),
        "failure_telemetry": summary.get("failure_telemetry"),
        "outcomes": summary.get("outcomes"),
    }
    if combat_la:
        result["combat_telemetry"] = {
            "combat_eligible": combat_eligible_total,
            "combat_changed": combat_changed_total,
            "combat_fallbacks": combat_fallbacks_total,
            "top_play": int(args.combat_top_play),
            "top_disc": int(args.combat_top_disc),
            "k_shuffles": combat_k,
            "budget_ms": float(args.combat_budget_ms),
        }
    if shop_search:
        result["search_telemetry"] = {
            "shop_tau": tau,
            "shop_margin": margin,
            "shop_top_k": shop_top_k,
            "shop_budget_ms": shop_budget_ms,
            "shop_batches": shop_batches,
            "shop_decisions": shop_decisions,
            "lookahead_candidates_total": lookahead_candidates_total,
            "pruned_1ply_total": pruned_1ply_total,
            "valid_1ply_total": valid_1ply_total,
            "valid_2ply_total": valid_2ply_total,
            "stochastic_candidates_total": stochastic_candidates_total,
            "overrides_total": overrides_total,
            "margin_kept_total": margin_kept_total,
            "override_rate_pct": round(
                100.0 * overrides_total / max(1, shop_decisions), 3
            ),
            "chosen_1ply_total": chosen_1ply_total,
            "chosen_2ply_total": chosen_2ply_total,
            "chosen_2ply_executed": chosen_2ply_executed,
            "chosen_2ply_cancelled": chosen_2ply_cancelled,
            "chosen_stochastic_total": chosen_stochastic_total,
            "chosen_macro_counts": dict(
                sorted(chosen_macro_counts.items(), key=lambda kv: kv[0])
            ),
            "nan_found": bool(nan_found),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/entity_token_v24_ladder_seg3.pt"),
    )
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed-prefix", default="GOLD_BENCH_")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--stake", type=int, default=8)
    parser.add_argument(
        "--deck",
        default="b_red",
        help="Deck/back center key for native arena (default b_red).",
    )
    parser.add_argument(
        "--back",
        default=None,
        help="Optional back center alias overriding --deck (default None -> use --deck).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device: auto (cpu fallback), cpu, cuda, or mps (default: auto).",
    )
    parser.add_argument(
        "--obs-version",
        choices=OBS_VERSION_CHOICES,
        default=DEFAULT_OBS_VERSION,
        help="Entity-token version for arena/token buffers.",
    )
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--n-slots", type=int, default=64)
    parser.add_argument("--n-threads", type=int, default=16)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument(
        "--stop-on-win",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "End an episode at the Ante-8 win transition (default True; opt out "
            "with --no-stop-on-win for Endless evaluation)."
        ),
    )
    parser.add_argument("--subset-select-mode", action="store_true")
    parser.add_argument("--optimize-order", action="store_true")
    parser.add_argument(
        "--mode",
        choices=("baseline", "search", "both"),
        default="both",
    )
    parser.add_argument(
        "--critic-source",
        choices=CRITIC_SOURCE_CHOICES,
        default="value_head",
        help="Public-state-only critic value source.",
    )
    parser.add_argument(
        "--shop-tau",
        "--prior-tau",
        dest="shop_tau",
        type=float,
        default=0.10,
        help="Symmetric KL-regularization weight tau on log pi(a|s) for all shop candidates.",
    )
    parser.add_argument(
        "--stoch-prior-weight",
        dest="stoch_prior_weight",
        type=float,
        default=None,
        help="Deprecated alias for --shop-tau (retained for CLI compatibility).",
    )
    parser.add_argument(
        "--shop-margin",
        type=float,
        default=0.05,
        help="Conservative override margin delta_min required to replace baseline shop action.",
    )
    parser.add_argument(
        "--shop-top-k",
        type=int,
        default=5,
        help="Top-K policy pruning for deterministic 1-ply shop candidates (keeps baseline).",
    )
    parser.add_argument(
        "--shop-budget-ms",
        type=float,
        default=12.0,
        help="Wall-clock budget (ms) passed to write_shop_lookahead_into.",
    )
    parser.add_argument(
        "--combat-lookahead",
        action="store_true",
        help="Enable Combat Phase 0 CRN lookahead (pointer_v1 + --subset-select-mode).",
    )
    parser.add_argument("--combat-top-play", type=int, default=4)
    parser.add_argument("--combat-top-disc", type=int, default=2)
    parser.add_argument("--combat-k-shuffles", type=int, default=4)
    parser.add_argument("--combat-budget-ms", type=float, default=15.0)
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
        "--out",
        type=Path,
        default=Path("artifacts/v28_shop_search_ab_report.json"),
    )
    args = parser.parse_args()

    validate_eval_seed_window(
        str(args.seed_prefix), int(args.seed_start), int(args.games)
    )
    try:
        validate_postmortem_seed(str(args.seed_prefix))
    except ValueError as exc:
        raise ValueError(f"--seed-prefix refused: {exc}") from exc

    if args.stoch_prior_weight is not None:
        args.shop_tau = float(args.stoch_prior_weight)

    if int(args.torch_threads) > 0:
        torch.set_num_threads(int(args.torch_threads))
    device_name = str(args.device).strip().lower() or "auto"
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    model, cfg = _load_model(
        args.checkpoint,
        device,
        bool(args.subset_select_mode),
        use_physics_skip=bool(args.use_physics_skip),
        physics_skip_dim=args.physics_skip_dim,
    )
    if args.critic_source == "p_win_prob" and (
        not bool(getattr(model, "use_p_win_head", False))
        or getattr(model, "p_win_calib_head", None) is None
    ):
        raise ValueError(
            "--critic-source p_win_prob requires a checkpoint with "
            "use_p_win_head=True and p_win_calib_head present"
        )
    max_logit_diff = check_fixture_logit_parity(model, device, obs_version=args.obs_version)

    results: dict[str, Any] = {}
    if args.mode in ("baseline", "both"):
        print("[shop-search] running baseline ...", flush=True)
        results["baseline"] = _run_eval(
            model=model, device=device, args=args, shop_search=False
        )
    if args.mode in ("search", "both"):
        print(
            f"[shop-search] running search (tau={args.shop_tau}, margin={args.shop_margin}, "
            f"top_k={args.shop_top_k}, combat_la={args.combat_lookahead}) ...",
            flush=True,
        )
        results["search"] = _run_eval(
            model=model, device=device, args=args, shop_search=True
        )

    report: dict[str, Any] = {
        "experiment": "symmetric_kl_shop_lookahead_ab",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoint": _scrub_text(str(args.checkpoint)),
        "constraints": {
            "public_state_only": True,
            "rng_cheat_prohibited": True,
            "zero_heuristics": True,
            "crates_unmodified": True,
        },
        "algorithm": {
            "trigger_phase": "Shop",
            "policy_head_mode": getattr(model, "policy_head_mode", "phase_multi"),
            "critic_source": args.critic_source,
            "scoring_1ply": f"V(s') + {args.shop_tau} * log pi(a1|s)",
            "scoring_2ply": f"V(s'') + {args.shop_tau} * (log pi(a1|s) + log pi(a2|s'))",
            "scoring_stochastic": f"V(s) + {args.shop_tau} * log pi(a|s)",
            "shop_top_k": int(args.shop_top_k),
            "shop_margin": float(args.shop_margin),
            "shop_budget_ms": float(args.shop_budget_ms),
            "combat_lookahead": bool(args.combat_lookahead),
            "max_candidates_per_shop_decision": MAX_CANDIDATES,
        },
        "seeds": {
            "seed_prefix": args.seed_prefix,
            "seed_start": int(args.seed_start),
            "games": int(args.games),
            "range": (
                f"{args.seed_prefix}{args.seed_start}.."
                f"{args.seed_prefix}{args.seed_start + args.games - 1}"
            ),
            "stake": int(args.stake),
        },
        "config_summary": {
            "obs_version": args.obs_version,
            "global_token_dim": global_token_dim_for_version(args.obs_version),
            "group_flat_dim": group_flat_dim_for_version(args.obs_version),
            "d_model": cfg.get("d_model"),
            "nhead": cfg.get("nhead"),
            "num_layers": cfg.get("num_layers"),
            "policy_head_mode": cfg.get("policy_head_mode"),
            "use_privileged_critic": cfg.get("use_privileged_critic"),
            "enable_subset_scorer": cfg.get("enable_subset_scorer"),
        },
        "max_logit_diff": float(max_logit_diff),
        "results": results,
    }
    if "baseline" in results and "search" in results:
        b = results["baseline"]
        s = results["search"]
        report["delta"] = {
            "wins_delta": int(s["wins"]) - int(b["wins"]),
            "win_rate_pct_delta": round(
                float(s["win_rate_pct"]) - float(b["win_rate_pct"]), 2
            ),
            "mean_ante_delta": round(
                float(s["mean_ante"]) - float(b["mean_ante"]), 3
            ),
            "mean_steps_delta": round(
                float(s["mean_steps"]) - float(b["mean_steps"]), 1
            ),
            "refused_actions_delta": int(s["refused_actions"])
            - int(b["refused_actions"]),
            "softlocks_delta": int(s["softlocks"]) - int(b["softlocks"]),
        }

    report = _scrub_obj(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {
        "mode": args.mode,
        "games": args.games,
        "seed_prefix": args.seed_prefix,
        "max_logit_diff": float(max_logit_diff),
        "results": {
            name: {
                k: v
                for k, v in res.items()
                if k
                not in (
                    "failure_telemetry",
                    "order_optimization",
                    "truncation",
                    "outcomes",
                )
            }
            for name, res in results.items()
        },
        "delta": report.get("delta"),
    }
    print(json.dumps(compact, indent=2), flush=True)
    print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
