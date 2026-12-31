#!/usr/bin/env python3
"""Public-state-only closed-loop Combat/Boss and 1-round Shop Rollout Search evaluator.

The Rust batcher simulates independent reseeded/shuffled worlds per candidate while the
PyTorch policy/Public Value network sees only public entity-token observations +
physics_summary (no privileged features) at every rollout step. Supports optional ExIt
distillation JSONL export for turns where search overrides or improves the policy.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import audit_gold_losses as agl  # noqa: E402
from balatro_fsd._native import NativeEvalArena  # noqa: E402

from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker  # noqa: E402
from balatro_fsd.review.postmortem import validate_postmortem_seed  # noqa: E402
from balatro_fsd.review.seed_registry import validate_eval_seed_window  # noqa: E402
from balatro_fsd.review.postgame_review import (  # noqa: E402
    CandidateStat,
    EXIT_TRAIN_MAX_INDEX,
    InflectionReview,
    PointerAction,
    SCHEMA_EXIT_DATASET,
    _action_policy_logp,
    _masked_log_softmax_1d,
    _sample_mean_se,
    make_public_obs,
    validate_exit_train_seed,
    write_exit_dataset,
)
from balatro_fsd.training.checkpoint import (  # noqa: E402
    checkpoint_obs_version,
    ensure_obs_version_match,
    load_token_checkpoint,
)
from balatro_fsd.training.obs_versions import (  # noqa: E402
    ENTITY_SLOTS,
    OBS_VERSION_AUTO_CHOICES,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_flat_dim_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.token_encoder import (  # noqa: E402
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
    native_token_tensors,
    sample_pointer_policy,
    slice_token_inputs_for_model,
)

CAT_STRIDE = ENTITY_SLOTS * agl.NUM_CAT_FIELDS
SELECTING_HAND_PHASE = 1
SHOP_PHASE = 3
PTR_PLAY = 3
PTR_DISCARD = 4
PTR_BUY_SHOP = 5
PTR_BUY_AND_USE = 6
PTR_BUY_VOUCHER = 7
PTR_BUY_PACK = 8
PTR_REROLL = 9
PTR_NEXT_ROUND = 10
PTR_SELL_JOKER = 13
PTR_SELL_CONSUMABLE = 14
PTR_USE_CONSUMABLE = 15
PTR_REROLL_BOSS = 16
PTR_SHOP_ENTITY_TYPES = (
    PTR_BUY_SHOP,
    PTR_BUY_AND_USE,
    PTR_BUY_VOUCHER,
    PTR_BUY_PACK,
    PTR_REROLL,
    PTR_NEXT_ROUND,
    PTR_SELL_JOKER,
    PTR_SELL_CONSUMABLE,
    PTR_REROLL_BOSS,
)

# Mirror crates/balatro-infer/src/closed_loop.rs status constants.
CL_RUNNING = 0
CL_CLEARED = 1
CL_LOST = 2
CL_ABORTED = 3
CL_INVALID = 4


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _scrub_text(value: str) -> str:
    repo = str(Path(__file__).resolve().parents[1])
    home = str(Path.home())
    for prefix in (repo, home, "/" + "Us" + "ers"):
        if prefix and prefix in value:
            value = value.replace(prefix, "<redacted>")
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


def _b64_f32(arr: np.ndarray) -> str:
    return base64.b64encode(
        np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    ).decode("ascii")


def validate_exit_record(record: dict[str, Any]) -> bool:
    """Lightweight schema gate for v35b ExIt distillation JSONL records."""
    required = {
        "schema",
        "kind",
        "seed",
        "decision_index",
        "phase",
        "public_features",
        "pi_search",
        "v_search",
        "override",
        "base_action",
        "chosen_action",
        "candidates",
    }
    if not required.issubset(record):
        return False
    if record.get("schema") != "v35b_exit_v1":
        return False
    pf = record.get("public_features")
    if not isinstance(pf, dict):
        return False
    for key in ("global_b64", "physics_summary_b64", "global_dim", "physics_summary_dim"):
        if key not in pf:
            return False
    try:
        base64.b64decode(str(pf["global_b64"]))
        base64.b64decode(str(pf["physics_summary_b64"]))
    except Exception:
        return False
    pi = record.get("pi_search")
    candidates = record.get("candidates")
    if not isinstance(pi, list) or not isinstance(candidates, list) or not pi:
        return False
    if len(pi) != len(candidates):
        return False
    if not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in pi):
        return False
    if abs(sum(float(x) for x in pi) - 1.0) > 1e-3:
        return False
    if not isinstance(record.get("v_search"), (int, float)) or not math.isfinite(
        float(record["v_search"])
    ):
        return False
    return isinstance(record.get("override"), bool)


def _load_model(
    checkpoint: Path,
    device: torch.device,
    obs_version_arg: str,
    *,
    use_ema: bool = False,
) -> tuple[Any, dict[str, Any], str, bool, int]:
    model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
        checkpoint, device=device, dropout=0.0, use_ema=use_ema
    )
    model.use_bf16_autocast = False
    model.eval()
    if str(obs_version_arg).strip().lower() == "auto":
        obs_version = checkpoint_obs_version(cfg)
    else:
        obs_version = ensure_obs_version_match(cfg, obs_version_arg, source=str(checkpoint))
    if getattr(model, "policy_head_mode", "") != "pointer_v1":
        raise RuntimeError("v35b closed-loop evaluator requires a pointer_v1 checkpoint")
    physics_skip = bool(getattr(model, "use_physics_skip", False))
    physics_skip_dim = int(
        getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM)
        if physics_skip
        else 0
    )
    return model, cfg, normalize_obs_version(obs_version), physics_skip, physics_skip_dim


def _forward_tokens(
    model: Any,
    global_feats: torch.Tensor,
    groups: list[torch.Tensor],
    cat_ids: torch.Tensor,
    pad_mask: torch.Tensor,
    *,
    physics_summary: torch.Tensor | None = None,
    entity_mask: torch.Tensor | None = None,
    compute_pointer_entity: bool = True,
    subset_kwargs: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    g, grp, c, p = slice_token_inputs_for_model(
        model, global_feats, list(groups), cat_ids, pad_mask
    )
    kwargs: dict[str, Any] = {}
    if getattr(model, "policy_head_mode", "") == "pointer_v1":
        kwargs["compute_pointer_entity"] = compute_pointer_entity
    if entity_mask is not None:
        kwargs["entity_mask"] = entity_mask
    if physics_summary is not None:
        kwargs["physics_summary"] = physics_summary
    if subset_kwargs:
        kwargs.update(subset_kwargs)
    return model(g, grp, c, p, **kwargs)


def _public_values(model: Any, out: dict[str, torch.Tensor]) -> np.ndarray:
    critic = getattr(model, "critic_mlp", None)
    base = getattr(critic, "base", None) if critic is not None else None
    features = out.get("val_features")
    if features is None:
        features = out.get("features")
    if base is not None and features is not None:
        values = base(features).squeeze(-1)
        return values.detach().float().cpu().numpy()
    return out["value"].detach().float().cpu().numpy()


def _masked_type_log_probs(
    type_logits: torch.Tensor,
    action_type_mask: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    at_mask = action_type_mask.to(dtype=torch.bool)
    masked = type_logits.float().masked_fill(~at_mask, -1e9)
    logp = torch.log_softmax(masked, dim=-1)
    logp = torch.where(at_mask, logp, torch.full_like(logp, -math.inf))
    probs = torch.softmax(masked, dim=-1)
    return logp.detach().cpu().numpy(), probs.detach().cpu().numpy()


def _pointer_log_probs(
    type_logits: torch.Tensor,
    entity_logits: torch.Tensor,
    action_type_mask: torch.Tensor,
    entity_mask: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    lp_type, _ = _masked_type_log_probs(type_logits, action_type_mask)
    em = entity_mask.to(dtype=torch.bool)
    masked_ent = entity_logits.float().masked_fill(~em, -1e9)
    lp_ent = torch.log_softmax(masked_ent, dim=-1)
    lp_ent = torch.where(em, lp_ent, torch.full_like(lp_ent, -math.inf))
    return lp_type, lp_ent.detach().cpu().numpy()


def _decode_shop_trigger_items(
    group_row: np.ndarray, cat_row: np.ndarray, pad_row: np.ndarray
) -> list[dict[str, Any]]:
    try:
        return agl._decode_shop(group_row, cat_row, pad_row)
    except Exception:
        return []


def _rollout_obs_buffers(n_worlds: int, obs_version: str) -> dict[str, np.ndarray]:
    g_dim = global_token_dim_for_version(obs_version)
    grp_dim = group_flat_dim_for_version(obs_version)
    c = POINTER_NUM_CARD_ENTITIES
    return {
        "status": np.empty((n_worlds,), dtype=np.uint8),
        "global": np.empty((n_worlds, g_dim), dtype=np.float32),
        "group": np.empty((n_worlds, grp_dim), dtype=np.float32),
        "cat": np.empty((n_worlds, CAT_STRIDE), dtype=np.int64),
        "pad": np.empty((n_worlds, TOKEN_SEQ_LEN), dtype=np.uint8),
        "physics": np.empty((n_worlds, PHYSICS_SUMMARY_DIM), dtype=np.float32),
        "at_mask": np.empty((n_worlds,), dtype=np.uint32),
        "entity_mask": np.empty((n_worlds, POINTER_NUM_ACTION_TYPES), dtype=np.uint64),
        "card_active": np.zeros((n_worlds, c), dtype=np.uint8),
        "card_min": np.zeros((n_worlds, c), dtype=np.uint8),
        "card_max": np.zeros((n_worlds, c), dtype=np.uint8),
        "card_allowed": np.zeros((n_worlds, c), dtype=np.uint32),
        "card_forced": np.zeros((n_worlds, c), dtype=np.uint32),
        "play_masks": np.empty((n_worlds, SUBSET_MAX), dtype=np.uint16),
        "play_feats": np.empty((n_worlds, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32),
        "play_counts": np.empty((n_worlds,), dtype=np.int32),
        "disc_masks": np.empty((n_worlds, SUBSET_MAX), dtype=np.uint16),
        "disc_feats": np.empty((n_worlds, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32),
        "disc_counts": np.empty((n_worlds,), dtype=np.int32),
    }


def _call_write_obs(rollout: Any, b: dict[str, np.ndarray]) -> None:
    rollout.write_obs(
        b["status"],
        b["global"],
        b["group"],
        b["cat"],
        b["pad"],
        b["physics"],
        b["at_mask"],
        b["entity_mask"],
        b["card_active"],
        b["card_min"],
        b["card_max"],
        b["card_allowed"],
        b["card_forced"],
        b["play_masks"],
        b["play_feats"].reshape(-1),
        b["play_counts"],
        b["disc_masks"],
        b["disc_feats"].reshape(-1),
        b["disc_counts"],
    )


def _evaluate_rollout(
    *,
    rollout: Any,
    model: Any,
    device: torch.device,
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    budget_ms: float,
    start_time: float,
    max_iters: int,
    nan_counter: list[int],
    parity_model: Any | None = None,
    parity_box: list[float] | None = None,
    parity_checked: list[bool] | None = None,
    leaf_value_source: str = "value",
) -> tuple[np.ndarray, np.ndarray]:
    """Drive neural greedy policy + public leaf value through one closed-loop batch.

    ``leaf_value_source='value'`` preserves the legacy discounted public critic
    behavior. ``leaf_value_source='p_win'`` uses the GRVC-calibrated undiscounted
    ``p_win_prob`` for cleared and aborted/running leaf worlds.
    """
    if leaf_value_source not in ("value", "p_win"):
        raise ValueError(f"unknown leaf_value_source: {leaf_value_source!r}")
    n = int(rollout.world_count)
    b = _rollout_obs_buffers(n, obs_version)
    at_bits = np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)
    ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
    _call_write_obs(rollout, b)
    last_global = np.zeros_like(b["global"])
    last_group = np.zeros_like(b["group"])
    last_cat = np.zeros_like(b["cat"])
    last_pad = np.zeros_like(b["pad"])
    last_physics = np.zeros_like(b["physics"])
    has_last_obs = np.zeros((n,), dtype=bool)
    init_obs_idx = np.nonzero(
        (b["status"] == CL_RUNNING) | (b["status"] == CL_CLEARED)
    )[0]
    if init_obs_idx.size:
        last_global[init_obs_idx] = b["global"][init_obs_idx]
        last_group[init_obs_idx] = b["group"][init_obs_idx]
        last_cat[init_obs_idx] = b["cat"][init_obs_idx]
        last_pad[init_obs_idx] = b["pad"][init_obs_idx]
        last_physics[init_obs_idx] = b["physics"][init_obs_idx]
        has_last_obs[init_obs_idx] = True
    iters = 0
    while iters < max_iters:
        if (time.perf_counter() - start_time) * 1000.0 >= budget_ms:
            rollout.abort_running()
            break
        status = b["status"]
        run_idx = np.nonzero(status == CL_RUNNING)[0]
        if run_idx.size == 0:
            break
        iters += 1
        idx = run_idx.astype(np.int64)
        last_global[idx] = b["global"][idx]
        last_group[idx] = b["group"][idx]
        last_cat[idx] = b["cat"][idx]
        last_pad[idx] = b["pad"][idx]
        last_physics[idx] = b["physics"][idx]
        has_last_obs[idx] = True
        g_t, grp_t, cat_t, pad_t = native_token_tensors(
            np.ascontiguousarray(b["global"][idx]),
            np.ascontiguousarray(b["group"][idx]),
            np.ascontiguousarray(b["cat"][idx]),
            np.ascontiguousarray(b["pad"][idx]),
            device=device,
            obs_version=obs_version,
        )
        ps_t = None
        if physics_skip:
            ps_t = torch.from_numpy(
                np.ascontiguousarray(b["physics"][idx, :physics_skip_dim], dtype=np.float32)
            ).to(device)
        at_mask_bool = (
            (b["at_mask"][idx, None] >> at_bits[None, :]) & np.uint32(1)
        ).astype(bool)
        ent_mask_bool = (
            (b["entity_mask"][idx, :, None] >> ent_shifts[None, None, :]) & np.uint64(1)
        ).astype(bool)
        at_mask_t = torch.from_numpy(at_mask_bool).to(device)
        ent_mask_t = torch.from_numpy(ent_mask_bool).to(device)
        card_active_t = torch.from_numpy(b["card_active"][idx].astype(np.int64)).to(device)
        card_min_t = torch.from_numpy(b["card_min"][idx].astype(np.int64)).to(device)
        card_max_t = torch.from_numpy(b["card_max"][idx].astype(np.int64)).to(device)
        card_allowed_t = torch.from_numpy(b["card_allowed"][idx].astype(np.int64)).to(device)
        card_forced_t = torch.from_numpy(b["card_forced"][idx].astype(np.int64)).to(device)
        subset_kwargs = {
            "play_masks": torch.from_numpy(
                np.ascontiguousarray(b["play_masks"][idx], dtype=np.int64)
            ).to(device),
            "play_feats": torch.from_numpy(
                np.ascontiguousarray(b["play_feats"][idx])
            ).to(device),
            "play_counts": torch.from_numpy(
                np.ascontiguousarray(b["play_counts"][idx], dtype=np.int64)
            ).to(device),
            "disc_masks": torch.from_numpy(
                np.ascontiguousarray(b["disc_masks"][idx], dtype=np.int64)
            ).to(device),
            "disc_feats": torch.from_numpy(
                np.ascontiguousarray(b["disc_feats"][idx])
            ).to(device),
            "disc_counts": torch.from_numpy(
                np.ascontiguousarray(b["disc_counts"][idx], dtype=np.int64)
            ).to(device),
        }
        with torch.no_grad():
            out = _forward_tokens(
                model,
                g_t,
                list(grp_t),
                cat_t,
                pad_t,
                physics_summary=ps_t,
                entity_mask=ent_mask_t,
                compute_pointer_entity=True,
                subset_kwargs=subset_kwargs,
            )
            finite_flags = torch.stack(
                [
                    torch.isfinite(out["policy_logits"].float()).all(),
                    torch.isfinite(out["pointer_entity_logits"].float()).all(),
                    torch.isfinite(out["value"].float().reshape(len(idx), -1)).all(),
                    torch.isfinite(out["play_subset_logits"].float()).all(),
                    torch.isfinite(out["disc_subset_logits"].float()).all(),
                ]
            )
            nan_counter[0] += int((~finite_flags).sum().item())
            if physics_skip:
                ps_np = b["physics"][idx, :physics_skip_dim]
                if not bool(np.isfinite(ps_np).all()):
                    nan_counter[0] += 1
                # H3 slots 50..63 are populated by v39b+ native physics_summary; the
                # model's v1 runtime path masks them internally. Only non-finite
                # values are counted here (version-aware slot checks live in tests).
            if (
                parity_model is not None
                and parity_box is not None
                and parity_checked is not None
                and not parity_checked[0]
            ):
                with torch.no_grad():
                    out_par = _forward_tokens(
                        parity_model,
                        g_t,
                        list(grp_t),
                        cat_t,
                        pad_t,
                        physics_summary=ps_t,
                        entity_mask=ent_mask_t,
                        compute_pointer_entity=True,
                        subset_kwargs=subset_kwargs,
                    )
                diff = float(
                    (out["policy_logits"].float() - out_par["policy_logits"].float())
                    .abs()
                    .max()
                    .item()
                )
                parity_box[0] = max(parity_box[0], diff)
                parity_checked[0] = True
            ptr = sample_pointer_policy(
                model,
                out,
                action_type_mask=at_mask_t,
                entity_mask=ent_mask_t,
                pad_mask=pad_t,
                card_active=card_active_t,
                card_min=card_min_t,
                card_max=card_max_t,
                card_allowed=card_allowed_t,
                card_forced=card_forced_t,
                action_mode="argmax",
            )
            a_types = (
                ptr["action_types"].detach().cpu().numpy().astype(np.int64, copy=False)
            )
            e_slots = (
                ptr["entity_slots"].detach().cpu().numpy().astype(np.int64, copy=False)
            )
            t_masks = (
                ptr["card_targets"].detach().cpu().numpy().astype(np.int64, copy=False)
            )
            p_logits = out["play_subset_logits"].detach().float().cpu().numpy()
            d_logits = out["disc_subset_logits"].detach().float().cpu().numpy()

        at_full = np.zeros((n,), dtype=np.uint8)
        slot_full = np.zeros((n,), dtype=np.uint8)
        cm_full = np.zeros((n,), dtype=np.uint32)
        tm_full = np.zeros((n,), dtype=np.uint32)
        for li, wi in enumerate(run_idx.tolist()):
            at = int(a_types[li])
            slot = int(e_slots[li]) if at in POINTER_ENTITY_ACTION_TYPES else 0
            cm = 0
            if at == PTR_PLAY:
                cnt = int(b["play_counts"][wi])
                if cnt > 0:
                    s = int(np.argmax(p_logits[li, :cnt]))
                    cm = int(b["play_masks"][wi, s])
            elif at == PTR_DISCARD:
                cnt = int(b["disc_counts"][wi])
                if cnt > 0:
                    s = int(np.argmax(d_logits[li, :cnt]))
                    cm = int(b["disc_masks"][wi, s])
            at_full[wi] = at
            slot_full[wi] = slot
            cm_full[wi] = cm
            tm_full[wi] = int(t_masks[li]) & 0xFFFF
        rollout.step_pointer(at_full, slot_full, cm_full, tm_full)
        _call_write_obs(rollout, b)

    # Ensure statuses are fresh after any abort/timeout.
    _call_write_obs(rollout, b)
    status = b["status"].copy()
    scores = np.full((n,), np.nan, dtype=np.float32)

    def _score_leaf_indices(
        row_idx: np.ndarray,
        *,
        global_src: np.ndarray,
        group_src: np.ndarray,
        cat_src: np.ndarray,
        pad_src: np.ndarray,
        physics_src: np.ndarray,
    ) -> np.ndarray:
        idx = np.asarray(row_idx, dtype=np.int64)
        if idx.size == 0:
            return np.zeros((0,), dtype=np.float32)
        g_t, grp_t, cat_t, pad_t = native_token_tensors(
            np.ascontiguousarray(global_src[idx]),
            np.ascontiguousarray(group_src[idx]),
            np.ascontiguousarray(cat_src[idx]),
            np.ascontiguousarray(pad_src[idx]),
            device=device,
            obs_version=obs_version,
        )
        ps_t = None
        if physics_skip:
            ps_t = torch.from_numpy(
                np.ascontiguousarray(
                    physics_src[idx, :physics_skip_dim], dtype=np.float32
                )
            ).to(device)
        with torch.no_grad():
            out_v = _forward_tokens(
                model,
                g_t,
                list(grp_t),
                cat_t,
                pad_t,
                physics_summary=ps_t,
                compute_pointer_entity=False,
            )
            if leaf_value_source == "p_win":
                if "p_win_prob" not in out_v:
                    raise RuntimeError(
                        "leaf_value_source='p_win' requires checkpoint p_win_prob head"
                    )
                vals = out_v["p_win_prob"].detach().float().cpu().numpy().reshape(-1)
            else:
                vals = _public_values(model, out_v)
        if not bool(np.isfinite(vals).all()):
            nan_counter[0] += 1
        return vals

    cleared_idx = np.nonzero(status == CL_CLEARED)[0]
    if cleared_idx.size:
        vals = _score_leaf_indices(
            cleared_idx,
            global_src=b["global"],
            group_src=b["group"],
            cat_src=b["cat"],
            pad_src=b["pad"],
            physics_src=b["physics"],
        )
        for li, wi in enumerate(cleared_idx.tolist()):
            v = float(vals[li])
            if math.isfinite(v):
                scores[wi] = v
    if leaf_value_source == "p_win":
        leaf_idx = np.nonzero(
            ((status == CL_ABORTED) | (status == CL_RUNNING)) & has_last_obs
        )[0]
        if leaf_idx.size:
            vals = _score_leaf_indices(
                leaf_idx,
                global_src=last_global,
                group_src=last_group,
                cat_src=last_cat,
                pad_src=last_pad,
                physics_src=last_physics,
            )
            for li, wi in enumerate(leaf_idx.tolist()):
                v = float(vals[li])
                if math.isfinite(v):
                    scores[wi] = v
    lost_idx = np.nonzero(status == CL_LOST)[0]
    scores[lost_idx] = 0.0
    return scores, status



def _aggregate_candidate_worlds(
    scores: np.ndarray,
    statuses: np.ndarray,
    start: int,
    worlds: int,
) -> float | None:
    """Expected value across W worlds: cleared->V, lost/aborted->0.0, invalid->None."""
    vals: list[float] = []
    for w in range(worlds):
        idx = start + w
        st = int(statuses[idx])
        if st == CL_INVALID:
            return None
        if st == CL_CLEARED:
            v = float(scores[idx])
            vals.append(v if math.isfinite(v) else 0.0)
        elif st in (CL_ABORTED, CL_RUNNING):
            # Legacy value mode leaves aborted scores NaN -> 0.0; p_win mode
            # fills calibrated leaf scores for aborted/running worlds.
            v = float(scores[idx])
            vals.append(v if math.isfinite(v) else 0.0)
        elif st == CL_LOST:
            vals.append(0.0)
        else:
            return None
    return float(np.mean(vals)) if vals else None


def _candidate_action_dict(at: int, slot: int, cm: int, tm: int) -> dict[str, int]:
    return {
        "action_type": int(at),
        "entity_slot": int(slot),
        "card_mask": int(cm),
        "target_mask": int(tm),
    }


def _make_exit_record(
    *,
    kind: str,
    seed: str,
    decision_index: int,
    phase: str,
    obs_version: str,
    global_vec: np.ndarray,
    physics_vec: np.ndarray,
    candidates: list[tuple[int, int, int, int]],
    scores: list[float | None],
    chosen_idx: int,
    base_idx: int,
    override: bool,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    valid_scores = [s for s in scores if s is not None and math.isfinite(float(s))]
    if not valid_scores:
        return None
    best = max(valid_scores)
    temp = max(1e-6, float(args.exit_temperature))
    weights = []
    for s in scores:
        if s is None or not math.isfinite(float(s)):
            weights.append(0.0)
        else:
            weights.append(math.exp((float(s) - float(best)) / temp))
    total = sum(weights)
    pi = [w / total for w in weights] if total > 0 else [1.0 / len(scores)] * len(scores)
    chosen_score = scores[chosen_idx] if chosen_idx < len(scores) else None
    v_search = float(chosen_score) if chosen_score is not None else float(best)
    record = {
        "schema": "v35b_exit_v1",
        "kind": kind,
        "seed": str(seed),
        "decision_index": int(decision_index),
        "phase": phase,
        "obs_version": obs_version,
        "public_features": {
            "global_b64": _b64_f32(global_vec),
            "physics_summary_b64": _b64_f32(physics_vec),
            "global_dim": int(np.asarray(global_vec).shape[-1]),
            "physics_summary_dim": int(np.asarray(physics_vec).shape[-1]),
        },
        "pi_search": [round(float(x), 8) for x in pi],
        "v_search": round(float(v_search), 6),
        "override": bool(override),
        "base_action": _candidate_action_dict(*candidates[base_idx]),
        "chosen_action": _candidate_action_dict(*candidates[chosen_idx]),
        "candidates": [
            {
                "action": _candidate_action_dict(*cand),
                "score": None if scores[i] is None else round(float(scores[i]), 6),
            }
            for i, cand in enumerate(candidates)
        ],
    }
    return record


def _make_v38_gise_review(
    *,
    kind: str,
    seed: str,
    stake: int,
    decision_index: int,
    phase: str,
    obs_version: str,
    row: int,
    global_f: np.ndarray,
    group_f: np.ndarray,
    cat_f: np.ndarray,
    pad_f: np.ndarray,
    physics_f: np.ndarray,
    masks: np.ndarray,
    at_buf: np.ndarray,
    ent_buf: np.ndarray,
    card_active_buf: np.ndarray,
    card_min_buf: np.ndarray,
    card_max_buf: np.ndarray,
    card_allowed_buf: np.ndarray,
    card_forced_buf: np.ndarray,
    play_m: np.ndarray,
    play_f: np.ndarray,
    play_c: np.ndarray,
    disc_m: np.ndarray,
    disc_f: np.ndarray,
    disc_c: np.ndarray,
    cands: list[tuple[int, int, int, int]],
    scores: np.ndarray,
    statuses: np.ndarray,
    sel_pos: int,
    max_c: int,
    wpc: int,
    best_idx: int,
    override: bool,
    confident_gain: bool,
    type_logp_row: np.ndarray,
    lp_ent_row: np.ndarray,
    play_logits_row: np.ndarray,
    disc_logits_row: np.ndarray,
    exit_seed_max_index: int,
) -> InflectionReview | None:
    """Convert one search-triggered decision into a GISE-compatible review."""
    try:
        seed_ok = validate_exit_train_seed(
            str(seed), max_index=int(exit_seed_max_index)
        )
    except ValueError:
        return None
    if not cands:
        return None
    p_cnt = max(0, min(int(play_c[row]), SUBSET_MAX))
    d_cnt = max(0, min(int(disc_c[row]), SUBSET_MAX))
    play_masks_row = np.asarray(play_m[row, :p_cnt], dtype=np.int64)
    disc_masks_row = np.asarray(disc_m[row, :d_cnt], dtype=np.int64)
    play_lp = (
        _masked_log_softmax_1d(
            np.asarray(play_logits_row[row, :p_cnt], dtype=np.float64),
            play_masks_row != 0,
        )
        if p_cnt > 0
        else np.zeros((0,), dtype=np.float64)
    )
    disc_lp = (
        _masked_log_softmax_1d(
            np.asarray(disc_logits_row[row, :d_cnt], dtype=np.float64),
            disc_masks_row != 0,
        )
        if d_cnt > 0
        else np.zeros((0,), dtype=np.float64)
    )
    stats: list[CandidateStat] = []
    for ci, cand in enumerate(cands):
        at, slot, cm, tm = (int(x) for x in cand)
        wb = (int(sel_pos) * int(max_c) + ci) * int(wpc)
        sl = slice(wb, wb + int(wpc))
        sc = np.asarray(scores[sl], dtype=np.float64)
        st = (
            np.asarray(statuses[sl], dtype=np.uint8)
            if statuses is not None
            else np.zeros((sc.size,), dtype=np.uint8)
        )
        finite = np.isfinite(sc)
        valid = bool(sc.size >= int(wpc) and np.all(finite))
        mean, se = _sample_mean_se(sc)
        n_cleared = int(np.sum(st == CL_CLEARED))
        n_lost = int(np.sum(st == CL_LOST))
        n_aborted = int(np.sum((st == CL_ABORTED) | (st == CL_RUNNING)))
        n_invalid = int(np.sum(st == CL_INVALID))
        aborted_frac = float(n_aborted) / float(sc.size) if sc.size > 0 else 0.0
        action = PointerAction(at, slot, cm, tm)
        prior_lp = _action_policy_logp(
            action,
            lp_type=np.asarray(type_logp_row, dtype=np.float64),
            lp_ent=np.asarray(lp_ent_row, dtype=np.float64),
            play_lp=play_lp,
            play_masks=play_masks_row,
            disc_lp=disc_lp,
            disc_masks=disc_masks_row,
        )
        stats.append(
            CandidateStat(
                action=action,
                mean_pwin=float(mean) if math.isfinite(mean) else float("nan"),
                se_pwin=float(se) if math.isfinite(se) else float("nan"),
                n_rollouts=int(sc.size),
                n_cleared=n_cleared,
                n_lost=n_lost,
                n_aborted=n_aborted,
                n_invalid=n_invalid,
                rollout_seed_ids=(),
                policy_logp=prior_lp,
                is_original=(ci == 0),
                valid=valid,
                scores=tuple(float(x) for x in sc),
                aborted_frac=float(aborted_frac),
            )
        )
    valid_idx = [i for i, c in enumerate(stats) if c.valid and math.isfinite(c.mean_pwin)]
    chosen_idx = int(best_idx) if 0 <= int(best_idx) < len(stats) else 0
    if chosen_idx not in valid_idx and valid_idx:
        chosen_idx = max(valid_idx, key=lambda i: (stats[i].mean_pwin, -i))
    orig_stat = stats[0]
    best_stat = stats[chosen_idx]
    delta = (
        float(best_stat.mean_pwin - orig_stat.mean_pwin)
        if math.isfinite(best_stat.mean_pwin) and math.isfinite(orig_stat.mean_pwin)
        else 0.0
    )
    combined_se = (
        math.sqrt(orig_stat.se_pwin**2 + best_stat.se_pwin**2)
        if math.isfinite(orig_stat.se_pwin) and math.isfinite(best_stat.se_pwin)
        else float("nan")
    )
    accepted = bool(override or confident_gain)
    public_obs = make_public_obs(
        global_obs=global_f[row],
        group_obs=group_f[row],
        cat_ids=cat_f[row],
        pad_mask=pad_f[row],
        physics_summary=physics_f[row],
        action_type_mask=int(at_buf[row]),
        entity_mask=ent_buf[row],
        card_active=card_active_buf[row],
        card_min=card_min_buf[row],
        card_max=card_max_buf[row],
        card_allowed=card_allowed_buf[row],
        card_forced=card_forced_buf[row],
        play_masks=play_m[row],
        play_feats=play_f[row],
        play_counts=int(play_c[row]),
        disc_masks=disc_m[row],
        disc_feats=disc_f[row],
        disc_counts=int(disc_c[row]),
        macro_action_mask=masks[row],
        obs_version=obs_version,
    )
    return InflectionReview(
        seed_id=seed_ok,
        stake=int(stake),
        decision_index=int(decision_index),
        phase=str(phase),
        category=f"search_{kind}",
        triggers=("search_override",) if override else ("search_confident_gain",),
        orig_action=orig_stat.action,
        best_action=best_stat.action,
        candidates=tuple(stats),
        best_index=int(chosen_idx),
        delta_pwin=float(delta),
        orig_mean_pwin=float(orig_stat.mean_pwin),
        orig_se_pwin=float(orig_stat.se_pwin),
        best_mean_pwin=float(best_stat.mean_pwin),
        best_se_pwin=float(best_stat.se_pwin),
        combined_se=float(combined_se),
        z_score=float(delta / combined_se) if combined_se and math.isfinite(combined_se) and combined_se > 1e-12 else 0.0,
        accepted=accepted,
        reject_reason="search_accepted" if accepted else "below_search_margin",
        meta={"phase": str(phase), "kind": str(kind)},
        public_obs=public_obs,
    )


def _build_combat_candidates(
    *,
    row: int,
    actions_np: np.ndarray,
    entity_slots_np: np.ndarray,
    card_targets_np: np.ndarray,
    card_masks: np.ndarray,
    play_m: np.ndarray,
    play_c: np.ndarray,
    play_feats: np.ndarray,
    play_logits: np.ndarray,
    disc_m: np.ndarray,
    disc_c: np.ndarray,
    disc_logits: np.ndarray,
    at_mask_bool: np.ndarray,
    ent_mask_bool: np.ndarray,
    type_probs: np.ndarray,
    lp_ent: np.ndarray,
    args: argparse.Namespace,
) -> list[tuple[int, int, int, int]]:
    base = (
        int(actions_np[row]),
        int(entity_slots_np[row]) if int(actions_np[row]) in POINTER_ENTITY_ACTION_TYPES else 0,
        int(card_masks[row]),
        int(card_targets_np[row]) & 0xFFFF,
    )
    cands: list[tuple[int, int, int, int]] = [base]
    seen: set[tuple[int, int, int, int]] = {base}
    p_cnt = int(play_c[row])
    d_cnt = int(disc_c[row])
    if at_mask_bool[row, PTR_PLAY] and p_cnt > 0:
        clear_flag = np.asarray(play_feats[row, :p_cnt, 2]) >= 0.5
        slots = list(range(p_cnt))
        slots.sort(
            key=lambda sl: (bool(clear_flag[sl]), float(play_logits[row, sl])),
            reverse=True,
        )
        added = 1 if base[0] == PTR_PLAY and base[2] != 0 else 0
        for slot in slots:
            if added >= int(args.combat_top_play):
                break
            cm = int(play_m[row, int(slot)])
            cand = (PTR_PLAY, 0, cm, 0)
            if cm == 0 or cand in seen:
                continue
            seen.add(cand)
            cands.append(cand)
            added += 1
    if at_mask_bool[row, PTR_DISCARD] and d_cnt > 0:
        order = np.argsort(-disc_logits[row, :d_cnt], kind="mergesort")
        added = 1 if base[0] == PTR_DISCARD and base[2] != 0 else 0
        for slot in order:
            if added >= int(args.combat_top_disc):
                break
            cm = int(disc_m[row, int(slot)])
            cand = (PTR_DISCARD, 0, cm, 0)
            if cm == 0 or cand in seen:
                continue
            seen.add(cand)
            cands.append(cand)
            added += 1
    # Add one top non-play/discard policy candidate (e.g. UseConsumable) for top_k coverage.
    other_types = [
        at
        for at in POINTER_ENTITY_ACTION_TYPES
        if at not in (PTR_PLAY, PTR_DISCARD)
        and bool(at_mask_bool[row, at])
    ]
    for at in sorted(other_types, key=lambda t: float(type_probs[row, t]), reverse=True)[:1]:
        slots = np.nonzero(ent_mask_bool[row, at])[0]
        if slots.size and len(cands) < int(args.combat_top_k):
            slot = int(max(slots.tolist(), key=lambda sl: float(lp_ent[row, at, int(sl)])))
            cand = (int(at), slot, 0, 0)
            if cand not in seen:
                seen.add(cand)
                cands.append(cand)
    return cands[: max(2, int(args.combat_top_k))]


def _build_shop_candidates(
    *,
    row: int,
    actions_np: np.ndarray,
    entity_slots_np: np.ndarray,
    card_targets_np: np.ndarray,
    at_mask_bool: np.ndarray,
    ent_mask_bool: np.ndarray,
    lp_type: np.ndarray,
    lp_ent: np.ndarray,
    args: argparse.Namespace,
) -> list[tuple[int, int, int, int]]:
    base_at = int(actions_np[row])
    base_slot = (
        int(entity_slots_np[row]) if base_at in POINTER_ENTITY_ACTION_TYPES else 0
    )
    base = (base_at, base_slot, 0, int(card_targets_np[row]) & 0xFFFF)
    scored: list[tuple[float, tuple[int, int, int, int]]] = []
    for at in PTR_SHOP_ENTITY_TYPES:
        if not bool(at_mask_bool[row, at]) or at == PTR_REROLL_BOSS:
            continue
        if at in POINTER_ENTITY_ACTION_TYPES:
            slots = np.nonzero(ent_mask_bool[row, at])[0]
            for slot in slots.tolist():
                lp = float(lp_type[row, at] + lp_ent[row, at, int(slot)])
                scored.append((lp, (int(at), int(slot), 0, 0)))
        else:
            lp = float(lp_type[row, at])
            scored.append((lp, (int(at), 0, 0, 0)))
    scored.sort(key=lambda kv: kv[0], reverse=True)
    chosen: list[tuple[int, int, int, int]] = [base]
    seen: set[tuple[int, int, int, int]] = {base}
    # Always consider NextRound and Reroll as shop-search anchors when legal.
    for anchor in ((PTR_NEXT_ROUND, 0, 0, 0), (PTR_REROLL, 0, 0, 0)):
        if bool(at_mask_bool[row, anchor[0]]) and anchor not in seen:
            seen.add(anchor)
            chosen.append(anchor)
    for _lp, cand in scored:
        if len(chosen) >= int(args.shop_top_k):
            break
        if cand in seen:
            continue
        seen.add(cand)
        chosen.append(cand)
    return chosen[: max(2, int(args.shop_top_k))]


def _should_trigger_combat_rollout(
    hands_left: int,
    is_boss: bool,
    gap_prob: float,
    *,
    combat_trigger_hands: int,
    combat_gap_threshold: float,
    combat_trigger_hands_left_max: int | None = None,
) -> bool:
    """Return True if combat closed-loop rollout should run for this decision.

    When ``combat_trigger_hands_left_max`` is ``>= 1``, it acts as a strict
    pinpoint gate (only trigger when ``hands_left <= N``; 0ms Greedy otherwise
    even on Boss blinds or small top-2 gaps). When ``None`` or ``<= 0``,
    preserves legacy ``low_hands or is_boss or gap_small`` behavior.
    """
    if combat_trigger_hands_left_max is not None and int(combat_trigger_hands_left_max) > 0:
        return int(hands_left) <= int(combat_trigger_hands_left_max)
    low_hands = int(hands_left) <= int(combat_trigger_hands)
    gap_small = float(gap_prob) <= float(combat_gap_threshold)
    return bool(low_hands or is_boss or gap_small)


def _run_eval(
    *,
    model: Any,
    cfg: dict[str, Any],
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    device: torch.device,
    args: argparse.Namespace,
    mode_name: str,
    combat_enabled: bool,
    shop_enabled: bool,
    export_path: Path | None,
    parity_model: Any | None = None,
    gise_export_path: Path | None = None,
    exit_seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
) -> dict[str, Any]:
    arena = NativeEvalArena(
        n_games=int(args.games),
        seed_prefix=str(args.seed_prefix),
        seed_offset=int(args.seed_start),
        stake=int(args.stake),
        n_slots=min(int(args.n_slots), int(args.games)),
        n_threads=min(int(args.n_threads), int(args.games)),
        max_steps=int(args.max_steps),
        num_macro_actions=36,
        stop_on_win=True,
        optimize_order=bool(args.optimize_order),
        obs_version=obs_version,
        deck=str(args.deck),
        back=args.back,
    )
    max_slots = int(arena.max_slots)
    g_dim = global_token_dim_for_version(obs_version)
    grp_dim = group_flat_dim_for_version(obs_version)
    c_cards = POINTER_NUM_CARD_ENTITIES
    obs = np.empty((max_slots, agl.HYBRID_OBS_DIM), dtype=np.float32)
    masks = np.empty((max_slots, 36), dtype=np.uint8)
    global_f = np.empty((max_slots, g_dim), dtype=np.float32)
    group_f = np.empty((max_slots, grp_dim), dtype=np.float32)
    cat_f = np.empty((max_slots, CAT_STRIDE), dtype=np.int64)
    pad_f = np.empty((max_slots, TOKEN_SEQ_LEN), dtype=np.uint8)
    physics_f = np.empty((max_slots, PHYSICS_SUMMARY_DIM), dtype=np.float32)
    play_m = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
    play_f = np.empty((max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    play_c = np.empty((max_slots,), dtype=np.int32)
    disc_m = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
    disc_f = np.empty((max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    disc_c = np.empty((max_slots,), dtype=np.int32)
    at_buf = np.empty((max_slots,), dtype=np.uint32)
    ent_buf = np.empty((max_slots, POINTER_NUM_ACTION_TYPES), dtype=np.uint64)
    card_active_buf = np.zeros((max_slots, c_cards), dtype=np.uint8)
    card_min_buf = np.zeros((max_slots, c_cards), dtype=np.uint8)
    card_max_buf = np.zeros((max_slots, c_cards), dtype=np.uint8)
    card_allowed_buf = np.zeros((max_slots, c_cards), dtype=np.uint32)
    card_forced_buf = np.zeros((max_slots, c_cards), dtype=np.uint32)
    at_bits = np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)
    ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)

    tracker = MissedOneshotTracker()
    nan_counter = [0]
    total_decisions = 0
    search_triggers = 0
    search_overrides = 0
    search_latencies: list[float] = []
    exit_records = 0
    gise_reviews: list[InflectionReview] = []
    gise_records_skipped = 0
    decision_counter = 0
    export_fh = None
    if export_path is not None:
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_fh = export_path.open("w", encoding="utf-8")
    batch_ms_list: list[float] = []
    parity_box = [0.0]
    parity_checked = [False]
    t0 = time.monotonic()
    budget_ms = float(args.search_budget_ms)
    if not math.isfinite(budget_ms) or budget_ms <= 0.0:
        raise ValueError("search_budget_ms must be finite and > 0")
    budget_ms = min(budget_ms, 1000.0)

    try:
        while not arena.is_done:
            k = int(arena.write_batch_into(obs, masks))
            if k <= 0:
                break
            kt = int(arena.write_token_batch_into(global_f[:k], group_f[:k], cat_f[:k], pad_f[:k]))
            if kt != k:
                raise RuntimeError(f"token batch mismatch {kt} != {k}")
            kps = int(arena.write_physics_summary_into(physics_f[:k]))
            if kps != k:
                raise RuntimeError(f"physics summary mismatch {kps} != {k}")
            ks = int(
                arena.write_combat_subsets_into(
                    play_m[:k], play_f[:k], play_c[:k], disc_m[:k], disc_f[:k], disc_c[:k]
                )
            )
            if ks != k:
                raise RuntimeError(f"subset batch mismatch {ks} != {k}")
            kp = int(
                arena.write_pointer_mask_batch_into(
                    at_buf[:k],
                    ent_buf[:k],
                    card_active_buf[:k],
                    card_min_buf[:k],
                    card_max_buf[:k],
                    card_allowed_buf[:k],
                    card_forced_buf[:k],
                )
            )
            if kp != k:
                raise RuntimeError(f"pointer mask mismatch {kp} != {k}")

            g_t, grp_t, cat_t, pad_t = native_token_tensors(
                global_f[:k], group_f[:k], cat_f[:k], pad_f[:k],
                device=device, obs_version=obs_version,
            )
            ps_t = (
                torch.from_numpy(
                    np.ascontiguousarray(physics_f[:k, :physics_skip_dim], dtype=np.float32)
                ).to(device)
                if physics_skip
                else None
            )
            subset_kwargs = {
                "play_masks": torch.from_numpy(
                    np.ascontiguousarray(play_m[:k], dtype=np.int64)
                ).to(device),
                "play_feats": torch.from_numpy(np.ascontiguousarray(play_f[:k])).to(device),
                "play_counts": torch.from_numpy(
                    np.ascontiguousarray(play_c[:k], dtype=np.int64)
                ).to(device),
                "disc_masks": torch.from_numpy(
                    np.ascontiguousarray(disc_m[:k], dtype=np.int64)
                ).to(device),
                "disc_feats": torch.from_numpy(np.ascontiguousarray(disc_f[:k])).to(device),
                "disc_counts": torch.from_numpy(
                    np.ascontiguousarray(disc_c[:k], dtype=np.int64)
                ).to(device),
            }
            at_mask_bool = (
                (at_buf[:k, None] >> at_bits[None, :]) & np.uint32(1)
            ).astype(bool)
            ent_mask_bool = (
                (ent_buf[:k, :, None] >> ent_shifts[None, None, :]) & np.uint64(1)
            ).astype(bool)
            at_mask_t = torch.from_numpy(at_mask_bool).to(device)
            ent_mask_t = torch.from_numpy(ent_mask_bool).to(device)
            card_active_t = torch.from_numpy(card_active_buf[:k].astype(np.int64)).to(device)
            card_min_t = torch.from_numpy(card_min_buf[:k].astype(np.int64)).to(device)
            card_max_t = torch.from_numpy(card_max_buf[:k].astype(np.int64)).to(device)
            card_allowed_t = torch.from_numpy(card_allowed_buf[:k].astype(np.int64)).to(device)
            card_forced_t = torch.from_numpy(card_forced_buf[:k].astype(np.int64)).to(device)

            t_dec = time.perf_counter()
            with torch.no_grad():
                out = _forward_tokens(
                    model,
                    g_t,
                    list(grp_t),
                    cat_t,
                    pad_t,
                    physics_summary=ps_t,
                    entity_mask=ent_mask_t,
                    compute_pointer_entity=True,
                    subset_kwargs=subset_kwargs,
                )
                logits_t = out["policy_logits"].float()
                finite_batch = (
                    torch.isfinite(logits_t).all()
                    & torch.isfinite(out["value"]).all()
                )
                if not bool(finite_batch.item()):
                    nan_counter[0] += 1
                ptr_sample = sample_pointer_policy(
                    model,
                    out,
                    action_type_mask=at_mask_t,
                    entity_mask=ent_mask_t,
                    pad_mask=pad_t,
                    card_active=card_active_t,
                    card_min=card_min_t,
                    card_max=card_max_t,
                    card_allowed=card_allowed_t,
                    card_forced=card_forced_t,
                    action_mode="argmax",
                )
                actions_np = (
                    ptr_sample["action_types"].detach().cpu().numpy().astype(np.int64, copy=True)
                )
                entity_slots_np = (
                    ptr_sample["entity_slots"].detach().cpu().numpy().astype(np.int64, copy=True)
                )
                card_targets_np = (
                    ptr_sample["card_targets"].detach().cpu().numpy().astype(np.int64, copy=True)
                )
                lp_type, lp_ent = _pointer_log_probs(
                    logits_t, out["pointer_entity_logits"], at_mask_t, ent_mask_t
                )
                type_logp, type_probs = _masked_type_log_probs(logits_t, at_mask_t)

            card_masks = np.zeros((k,), dtype=np.uint32)
            play_logits_np = out["play_subset_logits"].detach().float().cpu().numpy()
            disc_logits_np = out["disc_subset_logits"].detach().float().cpu().numpy()
            phases = global_f[:k, :6].argmax(axis=1)
            hands_left = np.rint(global_f[:k, 10] * 6.0).astype(np.int64)
            selecting = phases == SELECTING_HAND_PHASE
            for row in np.nonzero(selecting & (actions_np == PTR_PLAY))[0]:
                cnt = int(play_c[int(row)])
                if cnt > 0:
                    slot = int(np.argmax(play_logits_np[row, :cnt]))
                    card_masks[row] = int(play_m[row, slot])
            for row in np.nonzero(selecting & (actions_np == PTR_DISCARD))[0]:
                cnt = int(disc_c[int(row)])
                if cnt > 0:
                    slot = int(np.argmax(disc_logits_np[row, :cnt]))
                    card_masks[row] = int(disc_m[row, slot])

            active_seeds = arena.active_seeds()
            decision_counter += k
            top2_probs = np.sort(type_probs, axis=1)[:, -2:]
            top1_prob = top2_probs[:, 1]
            gap_prob = top2_probs[:, 1] - top2_probs[:, 0]

            # ---- Combat / Boss closed-loop rollout ----
            if combat_enabled and np.any(selecting):
                trigger_rows: list[int] = []
                for row in np.nonzero(selecting)[0].tolist():
                    dec = agl._decode_global_row(global_f[row])
                    is_boss = bool(dec.get("is_boss"))
                    if _should_trigger_combat_rollout(
                        hands_left=int(hands_left[row]),
                        is_boss=is_boss,
                        gap_prob=float(gap_prob[row]),
                        combat_trigger_hands=int(args.combat_trigger_hands),
                        combat_gap_threshold=float(args.combat_gap_threshold),
                        combat_trigger_hands_left_max=args.combat_trigger_hands_left_max,
                    ):
                        trigger_rows.append(row)
                if trigger_rows:
                    max_c = max(2, int(args.combat_top_k))
                    cand_lists: dict[int, list[tuple[int, int, int, int]]] = {}
                    flat_at = np.zeros((len(trigger_rows) * max_c,), dtype=np.uint8)
                    flat_slot = np.zeros_like(flat_at)
                    flat_cm = np.zeros((len(trigger_rows) * max_c,), dtype=np.uint32)
                    flat_tm = np.zeros_like(flat_cm)
                    counts = np.zeros((len(trigger_rows),), dtype=np.uint8)
                    for s_i, row in enumerate(trigger_rows):
                        cands = _build_combat_candidates(
                            row=row,
                            actions_np=actions_np,
                            entity_slots_np=entity_slots_np,
                            card_targets_np=card_targets_np,
                            card_masks=card_masks,
                            play_m=play_m[:k],
                            play_c=play_c[:k],
                            play_feats=play_f[:k],
                            play_logits=play_logits_np,
                            disc_m=disc_m[:k],
                            disc_c=disc_c[:k],
                            disc_logits=disc_logits_np,
                            at_mask_bool=at_mask_bool,
                            ent_mask_bool=ent_mask_bool,
                            type_probs=type_probs,
                            lp_ent=lp_ent,
                            args=args,
                        )
                        if len(cands) < 2:
                            continue
                        cand_lists[s_i] = cands
                        counts[s_i] = len(cands)
                        base = s_i * max_c
                        for ci, (at, slot, cm, tm) in enumerate(cands):
                            flat_at[base + ci] = at
                            flat_slot[base + ci] = slot
                            flat_cm[base + ci] = cm
                            flat_tm[base + ci] = tm
                    selected = [
                        i
                        for i in range(len(trigger_rows))
                        if i in cand_lists and counts[i] > 0
                    ]
                    if selected and int(counts.sum()) > 0:
                        # Compact arrays for selected rows only.
                        n_tr = len(trigger_rows)
                        sel_at = np.ascontiguousarray(
                            flat_at.reshape(n_tr, max_c)[selected].reshape(-1)
                        )
                        sel_slot = np.ascontiguousarray(
                            flat_slot.reshape(n_tr, max_c)[selected].reshape(-1)
                        )
                        sel_cm = np.ascontiguousarray(
                            flat_cm.reshape(n_tr, max_c)[selected].reshape(-1)
                        )
                        sel_tm = np.ascontiguousarray(
                            flat_tm.reshape(n_tr, max_c)[selected].reshape(-1)
                        )
                        sel_counts = np.ascontiguousarray(counts[selected])
                        sel_rows = [trigger_rows[i] for i in selected]
                        t_s0 = time.perf_counter()
                        rollout = arena.start_closed_loop_rollout(
                            "combat",
                            sel_rows,
                            sel_at,
                            sel_slot,
                            sel_cm,
                            sel_tm,
                            sel_counts,
                            max_c,
                            int(args.combat_rollout_worlds),
                            max_play_actions=int(args.rollout_max_play_actions),
                            max_steps=int(args.rollout_max_steps),
                            budget_ms=budget_ms,
                        )
                        scores, statuses = _evaluate_rollout(
                            rollout=rollout,
                            model=model,
                            device=device,
                            obs_version=obs_version,
                            physics_skip=physics_skip,
                            physics_skip_dim=physics_skip_dim,
                            budget_ms=budget_ms,
                            start_time=t_s0,
                            max_iters=int(args.rollout_max_steps),
                            nan_counter=nan_counter,
                            parity_model=parity_model,
                            parity_box=parity_box,
                            parity_checked=parity_checked,
                            leaf_value_source=str(args.leaf_value_source),
                        )
                        lat_ms = (time.perf_counter() - t_s0) * 1000.0
                        search_latencies.append(lat_ms)
                        wpc = int(args.combat_rollout_worlds)
                        for s_i, orig_row in zip(selected, sel_rows, strict=True):
                            cands = cand_lists[s_i]
                            n_c = len(cands)
                            cand_scores: list[float | None] = []
                            sel_pos_c = selected.index(s_i)
                            for ci in range(n_c):
                                world_base = (sel_pos_c * max_c + ci) * wpc
                                cand_scores.append(
                                    _aggregate_candidate_worlds(
                                        scores, statuses, world_base, wpc
                                    )
                                )
                            search_triggers += 1
                            valid_idx = [i for i, v in enumerate(cand_scores) if v is not None]
                            if not valid_idx:
                                continue
                            best_idx = max(valid_idx, key=lambda i: float(cand_scores[i]))
                            base_score = cand_scores[0]
                            best_score = float(cand_scores[best_idx])
                            threshold = (
                                float(base_score) + float(args.search_margin)
                                if base_score is not None
                                else -math.inf
                            )
                            override = best_idx != 0 and best_score > threshold
                            if override or base_score is None:
                                override = True
                                search_overrides += 1
                                at, slot, cm, tm = cands[best_idx]
                                actions_np[orig_row] = at
                                entity_slots_np[orig_row] = slot
                                card_masks[orig_row] = cm
                                card_targets_np[orig_row] = tm
                            gain = (
                                best_score - float(base_score)
                                if base_score is not None
                                else math.inf
                            )
                            confident_gain = (
                                best_score > 0.0
                                and gain > 0.0
                                and gain >= float(args.exit_min_gain)
                            )
                            if export_fh is not None and (override or confident_gain):
                                rec = _make_exit_record(
                                    kind="combat",
                                    seed=active_seeds[orig_row],
                                    decision_index=decision_counter - k + orig_row,
                                    phase="selecting_hand",
                                    obs_version=obs_version,
                                    global_vec=global_f[orig_row],
                                    physics_vec=physics_f[orig_row],
                                    candidates=cands,
                                    scores=cand_scores,
                                    chosen_idx=best_idx if override else 0,
                                    base_idx=0,
                                    override=override,
                                    args=args,
                                )
                                if rec is not None and validate_exit_record(rec):
                                    rec_json = json.dumps(
                                        _scrub_obj(rec), separators=(",", ":")
                                    )
                                    export_fh.write(rec_json + "\n")
                                    exit_records += 1
                            if gise_export_path is not None and (override or confident_gain):
                                gise_review = _make_v38_gise_review(
                                    kind="combat",
                                    seed=active_seeds[orig_row],
                                    stake=int(args.stake),
                                    decision_index=decision_counter - k + orig_row,
                                    phase="selecting_hand",
                                    obs_version=obs_version,
                                    row=orig_row,
                                    global_f=global_f,
                                    group_f=group_f,
                                    cat_f=cat_f,
                                    pad_f=pad_f,
                                    physics_f=physics_f,
                                    masks=masks,
                                    at_buf=at_buf,
                                    ent_buf=ent_buf,
                                    card_active_buf=card_active_buf,
                                    card_min_buf=card_min_buf,
                                    card_max_buf=card_max_buf,
                                    card_allowed_buf=card_allowed_buf,
                                    card_forced_buf=card_forced_buf,
                                    play_m=play_m,
                                    play_f=play_f,
                                    play_c=play_c,
                                    disc_m=disc_m,
                                    disc_f=disc_f,
                                    disc_c=disc_c,
                                    cands=cands,
                                    scores=scores,
                                    statuses=statuses,
                                    sel_pos=sel_pos_c,
                                    max_c=max_c,
                                    wpc=wpc,
                                    best_idx=best_idx,
                                    override=override,
                                    confident_gain=confident_gain,
                                    type_logp_row=type_logp[orig_row],
                                    lp_ent_row=lp_ent[orig_row],
                                    play_logits_row=play_logits_np,
                                    disc_logits_row=disc_logits_np,
                                    exit_seed_max_index=int(exit_seed_max_index),
                                )
                                if gise_review is None:
                                    gise_records_skipped += 1
                                else:
                                    gise_reviews.append(gise_review)

            # ---- 1-Round Shop closed-loop rollout ----
            if shop_enabled and np.any(phases == SHOP_PHASE):
                shop_trigger_rows: list[int] = []
                for row in np.nonzero(phases == SHOP_PHASE)[0].tolist():
                    trigger = bool(args.shop_trigger_mode == "always")
                    if not trigger:
                        items = _decode_shop_trigger_items(group_f[row], cat_f[row], pad_f[row])
                        trigger = any(
                            bool(it.get("is_target"))
                            or bool(it.get("rental"))
                            or str(it.get("sticker", "Normal")) not in ("Normal", "N/A", "None")
                            for it in items
                        )
                        if not trigger and float(top1_prob[row]) < float(
                            args.shop_uncertain_threshold
                        ):
                            trigger = bool(
                                float(gap_prob[row]) <= float(args.shop_gap_threshold)
                            )
                    if trigger:
                        shop_trigger_rows.append(row)
                if shop_trigger_rows:
                    max_c = max(2, int(args.shop_top_k))
                    cand_lists: dict[int, list[tuple[int, int, int, int]]] = {}
                    flat_at = np.zeros((len(shop_trigger_rows) * max_c,), dtype=np.uint8)
                    flat_slot = np.zeros_like(flat_at)
                    flat_cm = np.zeros((len(shop_trigger_rows) * max_c,), dtype=np.uint32)
                    flat_tm = np.zeros_like(flat_cm)
                    counts = np.zeros((len(shop_trigger_rows),), dtype=np.uint8)
                    for s_i, row in enumerate(shop_trigger_rows):
                        cands = _build_shop_candidates(
                            row=row,
                            actions_np=actions_np,
                            entity_slots_np=entity_slots_np,
                            card_targets_np=card_targets_np,
                            at_mask_bool=at_mask_bool,
                            ent_mask_bool=ent_mask_bool,
                            lp_type=lp_type,
                            lp_ent=lp_ent,
                            args=args,
                        )
                        if len(cands) < 2:
                            continue
                        cand_lists[s_i] = cands
                        counts[s_i] = len(cands)
                        base = s_i * max_c
                        for ci, (at, slot, cm, tm) in enumerate(cands):
                            flat_at[base + ci] = at
                            flat_slot[base + ci] = slot
                            flat_cm[base + ci] = cm
                            flat_tm[base + ci] = tm
                    selected = [
                        i
                        for i in range(len(shop_trigger_rows))
                        if i in cand_lists and counts[i] > 0
                    ]
                    if selected:
                        n_tr = len(shop_trigger_rows)
                        sel_at = np.ascontiguousarray(
                            flat_at.reshape(n_tr, max_c)[selected].reshape(-1)
                        )
                        sel_slot = np.ascontiguousarray(
                            flat_slot.reshape(n_tr, max_c)[selected].reshape(-1)
                        )
                        sel_cm = np.ascontiguousarray(
                            flat_cm.reshape(n_tr, max_c)[selected].reshape(-1)
                        )
                        sel_tm = np.ascontiguousarray(
                            flat_tm.reshape(n_tr, max_c)[selected].reshape(-1)
                        )
                        sel_counts = np.ascontiguousarray(counts[selected])
                        sel_rows = [shop_trigger_rows[i] for i in selected]
                        t_s0 = time.perf_counter()
                        rollout = arena.start_closed_loop_rollout(
                            "shop",
                            sel_rows,
                            sel_at,
                            sel_slot,
                            sel_cm,
                            sel_tm,
                            sel_counts,
                            max_c,
                            int(args.shop_rollout_worlds),
                            max_play_actions=int(args.rollout_max_play_actions),
                            max_steps=int(args.rollout_max_steps),
                            budget_ms=budget_ms,
                        )
                        scores, statuses = _evaluate_rollout(
                            rollout=rollout,
                            model=model,
                            device=device,
                            obs_version=obs_version,
                            physics_skip=physics_skip,
                            physics_skip_dim=physics_skip_dim,
                            budget_ms=budget_ms,
                            start_time=t_s0,
                            max_iters=int(args.rollout_max_steps),
                            nan_counter=nan_counter,
                            parity_model=parity_model,
                            parity_box=parity_box,
                            parity_checked=parity_checked,
                            leaf_value_source=str(args.leaf_value_source),
                        )
                        lat_ms = (time.perf_counter() - t_s0) * 1000.0
                        search_latencies.append(lat_ms)
                        wpc = int(args.shop_rollout_worlds)
                        for sel_pos, (s_i, orig_row) in enumerate(
                            zip(selected, sel_rows, strict=True)
                        ):
                            cands = cand_lists[s_i]
                            n_c = len(cands)
                            cand_scores: list[float | None] = []
                            for ci in range(n_c):
                                world_base = (sel_pos * max_c + ci) * wpc
                                cand_scores.append(
                                    _aggregate_candidate_worlds(
                                        scores, statuses, world_base, wpc
                                    )
                                )
                            search_triggers += 1
                            valid_idx = [i for i, v in enumerate(cand_scores) if v is not None]
                            if not valid_idx:
                                continue
                            best_idx = max(valid_idx, key=lambda i: float(cand_scores[i]))
                            base_score = cand_scores[0]
                            best_score = float(cand_scores[best_idx])
                            threshold = (
                                float(base_score) + float(args.search_margin)
                                if base_score is not None
                                else -math.inf
                            )
                            override = best_idx != 0 and best_score > threshold
                            if override or base_score is None:
                                override = True
                                search_overrides += 1
                                at, slot, cm, tm = cands[best_idx]
                                actions_np[orig_row] = at
                                entity_slots_np[orig_row] = slot
                                card_masks[orig_row] = cm
                                card_targets_np[orig_row] = tm
                            gain = (
                                best_score - float(base_score)
                                if base_score is not None
                                else math.inf
                            )
                            confident_gain = (
                                best_score > 0.0
                                and gain > 0.0
                                and gain >= float(args.exit_min_gain)
                            )
                            if export_fh is not None and (override or confident_gain):
                                rec = _make_exit_record(
                                    kind="shop",
                                    seed=active_seeds[orig_row],
                                    decision_index=decision_counter - k + orig_row,
                                    phase="shop",
                                    obs_version=obs_version,
                                    global_vec=global_f[orig_row],
                                    physics_vec=physics_f[orig_row],
                                    candidates=cands,
                                    scores=cand_scores,
                                    chosen_idx=best_idx if override else 0,
                                    base_idx=0,
                                    override=override,
                                    args=args,
                                )
                                if rec is not None and validate_exit_record(rec):
                                    rec_json = json.dumps(
                                        _scrub_obj(rec), separators=(",", ":")
                                    )
                                    export_fh.write(rec_json + "\n")
                                    exit_records += 1
                            if gise_export_path is not None and (override or confident_gain):
                                gise_review = _make_v38_gise_review(
                                    kind="shop",
                                    seed=active_seeds[orig_row],
                                    stake=int(args.stake),
                                    decision_index=decision_counter - k + orig_row,
                                    phase="shop",
                                    obs_version=obs_version,
                                    row=orig_row,
                                    global_f=global_f,
                                    group_f=group_f,
                                    cat_f=cat_f,
                                    pad_f=pad_f,
                                    physics_f=physics_f,
                                    masks=masks,
                                    at_buf=at_buf,
                                    ent_buf=ent_buf,
                                    card_active_buf=card_active_buf,
                                    card_min_buf=card_min_buf,
                                    card_max_buf=card_max_buf,
                                    card_allowed_buf=card_allowed_buf,
                                    card_forced_buf=card_forced_buf,
                                    play_m=play_m,
                                    play_f=play_f,
                                    play_c=play_c,
                                    disc_m=disc_m,
                                    disc_f=disc_f,
                                    disc_c=disc_c,
                                    cands=cands,
                                    scores=scores,
                                    statuses=statuses,
                                    sel_pos=sel_pos,
                                    max_c=max_c,
                                    wpc=wpc,
                                    best_idx=best_idx,
                                    override=override,
                                    confident_gain=confident_gain,
                                    type_logp_row=type_logp[orig_row],
                                    lp_ent_row=lp_ent[orig_row],
                                    play_logits_row=play_logits_np,
                                    disc_logits_row=disc_logits_np,
                                    exit_seed_max_index=int(exit_seed_max_index),
                                )
                                if gise_review is None:
                                    gise_records_skipped += 1
                                else:
                                    gise_reviews.append(gise_review)

            # Record chosen one-shot turns with the post-search actions.
            chosen_play_slot_by_row: dict[int, int] = {}
            for row in np.nonzero(selecting & (actions_np == PTR_PLAY))[0]:
                cnt = int(play_c[int(row)])
                if cnt > 0:
                    cm = int(card_masks[row])
                    matches = np.nonzero(play_m[int(row), :cnt] == cm)[0]
                    if matches.size:
                        chosen_play_slot_by_row[int(row)] = int(matches[0])
                    else:
                        chosen_play_slot_by_row[int(row)] = int(
                            np.argmax(play_logits_np[row, :cnt])
                        )
            tracker.record_batch(
                active_seeds,
                phases,
                play_f[:k],
                play_c[:k],
                actions_np,
                chosen_play_slot_by_row,
                hands_left,
            )
            batch_ms = (time.perf_counter() - t_dec) * 1000.0
            batch_ms_list.append(batch_ms)
            total_decisions += k
            arena.step_batch_pointer(
                actions_np.astype(np.uint8),
                entity_slots_np.astype(np.uint8),
                np.ascontiguousarray(card_masks, dtype=np.uint32),
                np.ascontiguousarray(card_targets_np.astype(np.uint32), dtype=np.uint32),
                batch_latency_ms=batch_ms,
            )
    finally:
        if export_fh is not None:
            export_fh.close()

    summary = json.loads(arena.summary_json())
    outcomes = summary.get("outcomes") or []
    missed = tracker.finalize(outcomes)
    _a13 = _a45 = _a67 = _r7 = _w7 = 0
    _games_n = max(1, int(summary.get("games", len(outcomes) or 1)))
    for _row in outcomes:
        _won = bool(_row.get("won", False))
        _ante = int(_row.get("ante", 0) or 0)
        if _won or _ante >= 7:
            _r7 += 1
            if _won:
                _w7 += 1
        if not _won:
            if _ante <= 3:
                _a13 += 1
            elif _ante <= 5:
                _a45 += 1
            else:
                _a67 += 1
    _death_buckets = {
        "ante_1_3_count": _a13,
        "ante_4_5_count": _a45,
        "ante_6_7_count": _a67,
        "reached_7_count": _r7,
        "wins_from_7_count": _w7,
        "ante_1_3_death_pct": round(100.0 * _a13 / _games_n, 2),
        "ante_4_5_death_pct": round(100.0 * _a45 / _games_n, 2),
        "ante_6_7_death_pct": round(100.0 * _a67 / _games_n, 2),
        "ante_7_to_win_pct": round(100.0 * _w7 / max(1, _r7), 2) if _r7 > 0 else 0.0,
    }
    lats = np.asarray(batch_ms_list, dtype=np.float64)
    search_lat = np.asarray(search_latencies, dtype=np.float64)
    gise_dataset_paths: dict[str, Path] | None = None
    if gise_export_path is not None:
        gise_dataset_paths = write_exit_dataset(
            gise_reviews,
            gise_export_path,
            save_all_candidates=True,
            exit_seed_max_index=int(exit_seed_max_index),
        )
    result: dict[str, Any] = {
        "mode": mode_name,
        "combat_rollout_enabled": bool(combat_enabled),
        "shop_rollout_enabled": bool(shop_enabled),
        "games": int(summary.get("games", args.games)),
        "wins": int(summary.get("wins", 0)),
        "win_rate_pct": round(100.0 * float(summary.get("win_rate", 0.0)), 2),
        "mean_ante": round(float(summary.get("mean_ante", 0.0)), 3),
        "refused_actions": int(summary.get("refused_actions", 0)),
        "softlocks": int(summary.get("softlocks", 0)),
        "nan_count": int(nan_counter[0]),
        "hl1_fatal": int(missed.get("missed_oneshot_hl1_fatal", 0)),
        "death_buckets": _death_buckets,
        "missed_oneshot_audit": missed,
        "search_triggers": int(search_triggers),
        "search_overrides": int(search_overrides),
        "search_override_rate_pct": round(
            100.0 * search_overrides / max(1, search_triggers), 2
        ),
        "override_rate_pct": round(100.0 * search_overrides / max(1, total_decisions), 3),
        "total_decisions": int(total_decisions),
        "latency_p50_ms": round(float(summary.get("latency_p50_ms", 0.0)), 3),
        "latency_p95_ms": round(float(summary.get("latency_p95_ms", 0.0)), 3),
        "latency_p99_ms": round(float(summary.get("latency_p99_ms", 0.0)), 3),
        "latency_max_ms": round(float(lats.max()), 3) if lats.size else 0.0,
        "search_latency_p50_ms": round(float(np.percentile(search_lat, 50)), 3)
        if search_lat.size
        else 0.0,
        "search_latency_p95_ms": round(float(np.percentile(search_lat, 95)), 3)
        if search_lat.size
        else 0.0,
        "search_latency_max_ms": round(float(search_lat.max()), 3)
        if search_lat.size
        else 0.0,
        "search_budget_ms": float(budget_ms),
        "leaf_value_source": str(getattr(args, "leaf_value_source", "value")),
        "exit_records_written": int(exit_records),
        "gise_exit_records_written": int(len(gise_reviews)),
        "gise_exit_records_skipped": int(gise_records_skipped),
        "gise_exit_dataset_jsonl": (
            gise_dataset_paths["jsonl"].name if gise_dataset_paths else None
        ),
        "gise_exit_dataset_npz": (
            gise_dataset_paths["npz"].name if gise_dataset_paths else None
        ),
        "gise_exit_dataset_schema": (
            SCHEMA_EXIT_DATASET if gise_export_path is not None else None
        ),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "physics_skip": bool(physics_skip),
        "obs_version": obs_version,
        "runtime_max_logit_diff": float(parity_box[0]),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/entity_token_v34_seg6.pt")
    )
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--seed-prefix", default="GOLD_BENCH_")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--stake", type=int, default=8)
    parser.add_argument("--deck", default="b_red")
    parser.add_argument("--back", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--obs-version",
        choices=OBS_VERSION_AUTO_CHOICES,
        default="auto",
    )
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--n-slots", type=int, default=10)
    parser.add_argument("--n-threads", type=int, default=8)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--optimize-order", action="store_true")
    parser.add_argument(
        "--mode",
        choices=("all", "greedy", "combat", "shop_combat"),
        default="all",
    )
    parser.add_argument(
        "--combat-rollout-worlds",
        type=int,
        default=16,
        help="Independent reshuffled worlds per combat candidate (default 16).",
    )
    parser.add_argument(
        "--shop-rollout-worlds",
        type=int,
        default=8,
        help="Independent reshuffled worlds per shop candidate (default 8).",
    )
    parser.add_argument(
        "--search-budget-ms",
        type=float,
        default=150.0,
        help="Per-decision rollout wall-clock budget in ms (clamped to hard cap 1000ms).",
    )
    parser.add_argument("--combat-top-k", type=int, default=4)
    parser.add_argument("--combat-top-play", type=int, default=3)
    parser.add_argument("--combat-top-disc", type=int, default=2)
    parser.add_argument("--combat-trigger-hands", type=int, default=2)
    parser.add_argument(
        "--combat-trigger-hands-left-max",
        type=int,
        default=None,
        help=(
            "Optional strict pinpoint gate: when >= 1, trigger combat rollout "
            "ONLY if hands_left <= N (ignores is_boss and gap_prob)."
        ),
    )
    parser.add_argument("--combat-gap-threshold", type=float, default=0.15)
    parser.add_argument("--shop-top-k", type=int, default=5)
    parser.add_argument(
        "--shop-trigger-mode",
        choices=("target_rental", "always"),
        default="target_rental",
    )
    parser.add_argument("--shop-uncertain-threshold", type=float, default=0.65)
    parser.add_argument("--shop-gap-threshold", type=float, default=0.10)
    parser.add_argument("--rollout-max-play-actions", type=int, default=4)
    parser.add_argument("--rollout-max-steps", type=int, default=48)
    parser.add_argument("--search-margin", type=float, default=0.02)
    parser.add_argument("--exit-temperature", type=float, default=0.10)
    parser.add_argument("--exit-min-gain", type=float, default=0.02)
    parser.add_argument(
        "--export-exit-dataset",
        type=Path,
        default=None,
        help="Optional JSONL path for ExIt distillation records.",
    )
    parser.add_argument(
        "--leaf-value-source",
        choices=("value", "p_win"),
        default="value",
        help=(
            "Leaf value source for PIMC rollouts: legacy discounted public value "
            "or GRVC-calibrated undiscounted p_win_prob (also used for aborted leaves)."
        ),
    )
    parser.add_argument(
        "--export-gise-dataset",
        "--export-v38-dataset",
        "--export-v38-exit-dataset",
        dest="export_gise_dataset",
        type=Path,
        default=None,
        help=(
            "Opt-in path for v38_exit_review_dataset_v1 (GISE-compatible JSONL+NPZ) "
            "export. Only EXIT_TRAIN seeds are accepted; benchmark/sealed seeds skipped."
        ),
    )
    parser.add_argument(
        "--exit-seed-max-index",
        type=int,
        default=EXIT_TRAIN_MAX_INDEX,
        help="Maximum EXIT_TRAIN seed index accepted by --export-gise-dataset.",
    )
    parser.add_argument(
        "--use-ema-eval",
        action="store_true",
        help="Evaluate ema_state_dict weights instead of online state_dict.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/v35b_closed_loop_eval_report.json"),
    )
    args = parser.parse_args()

    validate_eval_seed_window(
        str(args.seed_prefix), int(args.seed_start), int(args.games)
    )
    try:
        validate_postmortem_seed(str(args.seed_prefix))
    except ValueError as exc:
        raise ValueError(f"--seed-prefix refused: {exc}") from exc

    if int(args.torch_threads) > 0:
        torch.set_num_threads(int(args.torch_threads))
    device = torch.device(str(args.device))
    root = Path(__file__).resolve().parents[1]
    if not args.checkpoint.is_absolute():
        args.checkpoint = root / args.checkpoint
    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    if args.export_exit_dataset is not None and not args.export_exit_dataset.is_absolute():
        args.export_exit_dataset = root / args.export_exit_dataset
    if (
        args.export_gise_dataset is not None
        and not args.export_gise_dataset.is_absolute()
    ):
        args.export_gise_dataset = root / args.export_gise_dataset
    if not args.out.is_absolute():
        args.out = root / args.out

    model, cfg, obs_version, physics_skip, physics_skip_dim = _load_model(
        args.checkpoint, device, args.obs_version, use_ema=bool(args.use_ema_eval)
    )
    from eval_token_transformer import check_fixture_logit_parity

    max_logit_diff = check_fixture_logit_parity(model, device, obs_version=obs_version)
    parity_model = None
    try:
        parity_model, _pcfg, *_prest = load_token_checkpoint(
            args.checkpoint, device=device, dropout=0.0, use_ema=bool(args.use_ema_eval)
        )
        parity_model.use_bf16_autocast = False
        parity_model.eval()
    except Exception:
        parity_model = None
    _log(
        f"loaded {args.checkpoint.name} obs={obs_version} physics_skip={physics_skip} "
        f"device={device.type} max_logit_diff={max_logit_diff}"
    )
    mode_plan: list[tuple[str, bool, bool]] = []
    if args.mode in ("all", "greedy"):
        mode_plan.append(("greedy", False, False))
    if args.mode in ("all", "combat"):
        mode_plan.append(("combat", True, False))
    if args.mode in ("all", "shop_combat"):
        mode_plan.append(("shop_combat", True, True))
    export_mode = None
    if args.export_exit_dataset is not None or args.export_gise_dataset is not None:
        for m_name, c_on, s_on in reversed(mode_plan):
            if c_on or s_on:
                export_mode = m_name
                break
    results: dict[str, Any] = {}
    for m_name, c_on, s_on in mode_plan:
        exp_path = args.export_exit_dataset if m_name == export_mode else None
        gise_exp_path = (
            args.export_gise_dataset if m_name == export_mode else None
        )
        if args.export_exit_dataset is not None and exp_path is None:
            # Ensure a clean/empty dataset exists if only greedy mode was selected.
            pass
        _log(
            f"running mode={m_name} combat={c_on} shop={s_on} "
            f"combat_worlds={args.combat_rollout_worlds} shop_worlds={args.shop_rollout_worlds} "
            f"budget_ms={min(float(args.search_budget_ms), 1000.0)}"
        )
        results[m_name] = _run_eval(
            model=model,
            cfg=cfg,
            obs_version=obs_version,
            physics_skip=physics_skip,
            physics_skip_dim=physics_skip_dim,
            device=device,
            args=args,
            mode_name=m_name,
            combat_enabled=c_on,
            shop_enabled=s_on,
            export_path=exp_path,
            parity_model=parity_model,
            gise_export_path=gise_exp_path,
            exit_seed_max_index=int(args.exit_seed_max_index),
        )
        r = results[m_name]
        _log(
            f"done mode={m_name} wins={r['wins']}/{r['games']} ante={r['mean_ante']} "
            f"hl1F={r['hl1_fatal']} triggers={r['search_triggers']} "
            f"overrides={r['search_overrides']} p95={r['latency_p95_ms']}ms "
            f"search_p95={r['search_latency_p95_ms']}ms exit_records={r['exit_records_written']} "
            f"gise_exit_records={r['gise_exit_records_written']}"
        )
    if args.export_exit_dataset is not None and export_mode is None:
        args.export_exit_dataset.parent.mkdir(parents=True, exist_ok=True)
        args.export_exit_dataset.write_text("", encoding="utf-8")
    if args.export_gise_dataset is not None and export_mode is None:
        write_exit_dataset(
            [],
            args.export_gise_dataset,
            save_all_candidates=True,
            exit_seed_max_index=int(args.exit_seed_max_index),
        )

    report: dict[str, Any] = {
        "experiment": "v35b_public_state_closed_loop_rollout",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoint": _scrub_text(str(args.checkpoint.relative_to(root)))
        if args.checkpoint.is_relative_to(root)
        else args.checkpoint.name,
        "constraints": {
            "public_state_only": True,
            "privileged_actor_critic_inputs": False,
            "future_deck_cheat_prohibited": True,
            "zero_strategy_heuristics_in_crates": True,
        },
        "config": {
            "policy_head_mode": getattr(model, "policy_head_mode", "pointer_v1"),
            "obs_version": obs_version,
            "use_physics_skip": physics_skip,
            "physics_skip_dim": physics_skip_dim,
            "d_model": cfg.get("d_model"),
            "num_layers": cfg.get("num_layers"),
            "nhead": cfg.get("nhead"),
            "max_logit_diff": float(max_logit_diff),
            "runtime_max_logit_diff": float(
                max((r.get("runtime_max_logit_diff", 0.0) for r in results.values()), default=0.0)
            ),
        },
        "parameters": {
            "mode": args.mode,
            "games": int(args.games),
            "seed_prefix": args.seed_prefix,
            "seed_start": int(args.seed_start),
            "stake": int(args.stake),
            "device": str(device.type),
            "combat_rollout_worlds": int(args.combat_rollout_worlds),
            "shop_rollout_worlds": int(args.shop_rollout_worlds),
            "search_budget_ms": min(float(args.search_budget_ms), 1000.0),
            "combat_top_k": int(args.combat_top_k),
            "combat_trigger_hands_left_max": args.combat_trigger_hands_left_max,
            "shop_top_k": int(args.shop_top_k),
            "shop_trigger_mode": args.shop_trigger_mode,
            "rollout_max_play_actions": int(args.rollout_max_play_actions),
            "rollout_max_steps": int(args.rollout_max_steps),
            "leaf_value_source": str(args.leaf_value_source),
        },
        "results": results,
    }
    if args.export_gise_dataset is not None:
        report["gise_exit_export"] = {
            "path": _scrub_text(str(args.export_gise_dataset.relative_to(root)))
            if args.export_gise_dataset.is_relative_to(root)
            else args.export_gise_dataset.name,
            "mode": export_mode,
            "records": int(results[export_mode]["gise_exit_records_written"])
            if export_mode is not None
            else 0,
            "skipped_non_exit_train": int(
                results[export_mode]["gise_exit_records_skipped"]
            )
            if export_mode is not None
            else 0,
            "schema": SCHEMA_EXIT_DATASET,
        }
    if args.export_exit_dataset is not None:
        report["exit_export"] = {
            "path": _scrub_text(str(args.export_exit_dataset.relative_to(root)))
            if args.export_exit_dataset.is_relative_to(root)
            else args.export_exit_dataset.name,
            "mode": export_mode,
            "records": int(results[export_mode]["exit_records_written"])
            if export_mode is not None
            else 0,
            "schema": "v35b_exit_v1",
        }
    report = _scrub_obj(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {
        "mode": args.mode,
        "max_logit_diff": float(max_logit_diff),
        "results": {
            name: {
                k: res[k]
                for k in (
                    "games",
                    "wins",
                    "win_rate_pct",
                    "mean_ante",
                    "refused_actions",
                    "softlocks",
                    "nan_count",
                    "hl1_fatal",
                    "search_triggers",
                    "search_overrides",
                    "search_override_rate_pct",
                    "override_rate_pct",
                    "latency_p50_ms",
                    "latency_p95_ms",
                    "search_latency_p50_ms",
                    "search_latency_p95_ms",
                    "search_latency_max_ms",
                    "leaf_value_source",
                    "exit_records_written",
                    "gise_exit_records_written",
                    "gise_exit_records_skipped",
                    "runtime_max_logit_diff",
                    "elapsed_s",
                )
                if k in res
            }
            for name, res in results.items()
        },
        "exit_export": report.get("exit_export"),
    }
    print(json.dumps(compact, indent=2), flush=True)
    print(f"[saved] {_scrub_text(str(args.out))}", flush=True)


if __name__ == "__main__":
    main()
