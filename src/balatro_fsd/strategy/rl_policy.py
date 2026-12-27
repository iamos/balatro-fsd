"""Pluggable RL StrategyPolicy implementation backed by BalatroEntityTokenTransformer."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

from balatro_fsd.card_targets import (
    build_pointer_card_metadata,
    decode_target_mask,
    pointer_card_meta_index,
)
from balatro_fsd.schema import (
    SCHEMA_VERSION,
    ActionDecision,
    ActionProposal,
    OperationMode,
    PhaseKind,
)
from balatro_fsd.strategy.base import UXGuard
from balatro_fsd.strategy.combat_physics import (
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
    build_discard_subsets_py,
    build_physics_summary_py,
    build_play_subsets_py,
    estimate_boss_impact_py,
)
from balatro_fsd.training.checkpoint import checkpoint_obs_version, load_token_checkpoint
from balatro_fsd.training.encoder import (
    ENTITY_DIM,
    GLOBAL_DIM,
    MAX_ENTITIES,
    encode_hybrid_obs_and_mask,
    macro_id_to_action,
)
from balatro_fsd.training.policy_math import (
    POINTER_ENTITY_ACTION_TYPES,
    sample_pointer_policy,
)
from balatro_fsd.training.token_encoder import (
    TOKEN_GROUPS,
    encode_entity_tokens,
)
from balatro_fsd.strategy.joker_reorder import compute_joker_reorder
from balatro_fsd.training.token_model import (
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
)
from balatro_fsd.training.token_online import slice_token_inputs_for_model

_POINTER_ACTION_LABELS: tuple[str, ...] = (
    "Select Blind",
    "Skip Blind",
    "Cash Out",
    "Play Hand",
    "Discard",
    "Buy Shop Item",
    "Buy & Use",
    "Redeem Voucher",
    "Open Booster",
    "Reroll Shop",
    "Next Round",
    "Pick Pack Card",
    "Skip Pack",
    "Sell Joker",
    "Sell Consumable",
    "Use Consumable",
    "Reroll Boss ($10)",
)


def _boss_impact_for_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    try:
        from balatro_fsd._native import estimate_boss_impact_json

        return json.loads(estimate_boss_impact_json(json.dumps(snap)))
    except Exception:
        return estimate_boss_impact_py(snap)[0]


def _bitmask_to_indices(mask_u16: int) -> list[int]:
    m = int(mask_u16) & 0xFFFF
    return [i for i in range(16) if (m >> i) & 1]


def _targets_for_choice(mask: dict[str, Any], key: str, index: int) -> Any:
    for choice in mask.get(key, []) or []:
        try:
            if int(choice.get("index", -1)) == int(index):
                return choice.get("targets")
        except Exception:
            continue
    return None


def _resolve_pointer_action(
    snapshot: dict[str, Any],
    mask: dict[str, Any],
    action_type: int,
    entity_slot: int,
    *,
    play_indices: list[int] | None = None,
    disc_indices: list[int] | None = None,
    target_indices: list[int] | None = None,
) -> tuple[list[Any], str] | None:
    """Map a legal `(pointer action type, entity slot)` to a canonical action JSON."""
    at = int(action_type)
    slot = int(entity_slot)
    shop_items = snapshot.get("shop_items") or []
    vouchers = snapshot.get("shop_vouchers") or []
    if at == 0:
        return ["SelectBlind"], _POINTER_ACTION_LABELS[at]
    if at == 1:
        return ["SkipBlind"], _POINTER_ACTION_LABELS[at]
    if at == 2:
        return ["CashOut"], _POINTER_ACTION_LABELS[at]
    if at == 3:
        if play_indices:
            return ["PlayHand", list(play_indices)], _POINTER_ACTION_LABELS[at]
        return macro_id_to_action(at, snapshot, mask)
    if at == 4:
        if disc_indices:
            return ["Discard", list(disc_indices)], _POINTER_ACTION_LABELS[at]
        return macro_id_to_action(at, snapshot, mask)
    if at in (5, 6):
        idx = slot - 31
        if idx < 0 or idx >= len(shop_items):
            return None
        if at == 5:
            return ["BuyCard", idx], f"Buy Shop Item #{idx}"
        targets = _targets_for_choice(mask, "buy_and_use_choices", idx)
        return ["BuyAndUse", idx, targets], f"Buy & Use #{idx}"
    if at == 7:
        idx = slot - 31 - len(shop_items)
        if idx < 0 or idx >= len(vouchers):
            return None
        return ["RedeemVoucher", idx], f"Redeem Voucher #{idx}"
    if at == 8:
        idx = slot - 31 - len(shop_items) - len(vouchers)
        boosters = snapshot.get("shop_boosters") or []
        if idx < 0 or idx >= len(boosters):
            return None
        return ["OpenBooster", idx], f"Open Booster #{idx}"
    if at == 9:
        return ["Reroll"], _POINTER_ACTION_LABELS[at]
    if at == 10:
        return ["NextRound"], _POINTER_ACTION_LABELS[at]
    if at == 11:
        idx = slot - 39
        if idx < 0:
            return None
        targets = (
            list(target_indices)
            if target_indices is not None
            else _targets_for_choice(mask, "pickable_pack_choices", idx)
        )
        return ["PickPackCard", idx, targets], f"Pick Pack Card #{idx}"
    if at == 12:
        return ["SkipPack"], _POINTER_ACTION_LABELS[at]
    if at == 13:
        idx = slot - 17
        if idx < 0:
            return None
        return ["SellCard", "jokers", idx], f"Sell Joker #{idx}"
    if at == 14:
        idx = slot - 27
        if idx < 0:
            return None
        return ["SellCard", "consumables", idx], f"Sell Consumable #{idx}"
    if at == 15:
        idx = slot - 27
        if idx < 0:
            return None
        targets = (
            list(target_indices)
            if target_indices is not None
            else _targets_for_choice(mask, "usable_consumable_choices", idx)
        )
        return ["UseConsumable", idx, targets], f"Use Consumable #{idx}"
    if at == 16:
        return ["RerollBoss"], _POINTER_ACTION_LABELS[at]
    return None


def _pointer_legal_masks(
    snapshot: dict[str, Any], amask: list[bool] | tuple[bool, ...] | Any
) -> tuple[list[bool], list[list[bool]]]:
    """Derive pointer action-type and entity masks from the canonical 36-macro mask."""
    at_mask = [False] * POINTER_NUM_ACTION_TYPES
    ent_mask = [
        [False] * POINTER_ENTITY_SEQ_LEN for _ in range(POINTER_NUM_ACTION_TYPES)
    ]

    def bind(at: int, slot: int, macro_id: int) -> None:
        if (
            0 <= macro_id < len(amask)
            and bool(amask[macro_id])
            and 0 <= at < POINTER_NUM_ACTION_TYPES
            and 0 <= slot < POINTER_ENTITY_SEQ_LEN
        ):
            at_mask[at] = True
            ent_mask[at][slot] = True

    bind(0, 0, 0)
    bind(1, 0, 1)
    bind(2, 0, 2)
    bind(3, 0, 3)
    bind(4, 0, 4)
    for i in range(4):
        bind(5, 31 + i, 6 + i)
        bind(6, 31 + i, 10 + i)
    shop_items = snapshot.get("shop_items") or []
    vouchers = snapshot.get("shop_vouchers") or []
    boosters = snapshot.get("shop_boosters") or []
    for i in range(min(len(vouchers), 2)):
        bind(7, 31 + len(shop_items) + i, 14 + i)
    for i in range(min(len(boosters), 2)):
        slot = 31 + len(shop_items) + len(vouchers) + i
        if slot < 39:
            bind(8, slot, 16 + i)
    bind(9, 0, 18)
    bind(10, 0, 19)
    pack_cards = snapshot.get("pack_cards") or []
    for i in range(min(len(pack_cards), 5)):
        bind(11, 39 + i, 20 + i)
    bind(12, 0, 25)
    jokers = snapshot.get("jokers") or []
    for i in range(min(len(jokers), 5)):
        bind(13, 17 + i, 26 + i)
    consumables = snapshot.get("consumables") or []
    for i in range(min(len(consumables), 2)):
        bind(14, 27 + i, 34 + i)
        bind(15, 27 + i, 31 + i)
    bind(16, 0, 33)
    return at_mask, ent_mask


def _empty_subset_bundle() -> dict[str, Any]:
    return {
        "masks": [0] * SUBSET_MAX,
        "feats": [[0.0] * SUBSET_FEAT_DIM for _ in range(SUBSET_MAX)],
        "count": 0,
    }


def _subset_tensors(
    play_subsets: dict[str, Any],
    disc_subsets: dict[str, Any],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    play_masks_list = list(play_subsets.get("masks") or [])[:SUBSET_MAX]
    if len(play_masks_list) < SUBSET_MAX:
        play_masks_list.extend([0] * (SUBSET_MAX - len(play_masks_list)))
    play_feats_list = list(play_subsets.get("feats") or [])[:SUBSET_MAX]
    if len(play_feats_list) < SUBSET_MAX:
        play_feats_list.extend(
            [[0.0] * SUBSET_FEAT_DIM for _ in range(SUBSET_MAX - len(play_feats_list))]
        )
    play_cnt = int(play_subsets.get("count", 0))

    disc_masks_list = list(disc_subsets.get("masks") or [])[:SUBSET_MAX]
    if len(disc_masks_list) < SUBSET_MAX:
        disc_masks_list.extend([0] * (SUBSET_MAX - len(disc_masks_list)))
    disc_feats_list = list(disc_subsets.get("feats") or [])[:SUBSET_MAX]
    if len(disc_feats_list) < SUBSET_MAX:
        disc_feats_list.extend(
            [[0.0] * SUBSET_FEAT_DIM for _ in range(SUBSET_MAX - len(disc_feats_list))]
        )
    disc_cnt = int(disc_subsets.get("count", 0))

    return {
        "play_masks": torch.tensor([play_masks_list], dtype=torch.long, device=device),
        "play_feats": torch.tensor([play_feats_list], dtype=torch.float32, device=device),
        "play_counts": torch.tensor([play_cnt], dtype=torch.long, device=device),
        "disc_masks": torch.tensor([disc_masks_list], dtype=torch.long, device=device),
        "disc_feats": torch.tensor([disc_feats_list], dtype=torch.float32, device=device),
        "disc_counts": torch.tensor([disc_cnt], dtype=torch.long, device=device),
    }


class TokenTransformerPolicy:
    """Wrapper around an entity-token Transformer emitting canonical `ActionDecision` payloads."""

    SOLVER_START = GLOBAL_DIM + MAX_ENTITIES * ENTITY_DIM

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | None = None,
        *,
        use_ema: bool = True,
        use_nonlinear_physics_skip: bool | None = None,
        use_context_conditioned_physics_skip: bool | None = None,
        use_aux_survival_head: bool | None = None,
        use_p_win_head: bool | None = None,
        p_win_trunk_grad_scale: float | None = None,
        use_mean_pool_readout_skip: bool | None = None,
        use_l2_readout_skip: bool | None = None,
        use_dual_privileged_critic: bool | None = None,
        disable_bf16_autocast: bool = True,
    ) -> None:
        if device is None:
            device = "cpu"
        self.device = torch.device(device)
        ckpt_path = Path(checkpoint_path)
        load_kwargs: dict[str, Any] = {
            "device": self.device,
            "dropout": 0.0,
            "use_nonlinear_physics_skip": use_nonlinear_physics_skip,
            "use_context_conditioned_physics_skip": use_context_conditioned_physics_skip,
            "use_aux_survival_head": use_aux_survival_head,
            "use_p_win_head": use_p_win_head,
            "p_win_trunk_grad_scale": p_win_trunk_grad_scale,
            "use_mean_pool_readout_skip": use_mean_pool_readout_skip,
            "use_l2_readout_skip": use_l2_readout_skip,
            "use_dual_privileged_critic": use_dual_privileged_critic,
        }
        used_ema = False
        model = cfg = None
        if use_ema:
            try:
                model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
                    ckpt_path, use_ema=True, **load_kwargs
                )
                used_ema = True
            except ValueError as exc:
                if "does not contain ema_state_dict" not in str(exc):
                    raise
        if not used_ema:
            model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
                ckpt_path, use_ema=False, **load_kwargs
            )
        assert model is not None and cfg is not None
        if disable_bf16_autocast and hasattr(model, "use_bf16_autocast"):
            # Inference keeps fp32 parity across CPU / CUDA / MPS (matching eval paths).
            model.use_bf16_autocast = False
        self.model = model
        self.config = dict(cfg)
        self.used_ema = used_ema
        self.use_ema_requested = bool(use_ema)
        self.obs_version = checkpoint_obs_version(cfg)
        self.global_token_dim = int(getattr(model, "global_token_dim", 186))
        self.policy_head_mode = str(getattr(model, "policy_head_mode", "phase_multi"))
        self.enable_subset_scorer = bool(getattr(model, "enable_subset_scorer", False))
        self.critic_mode = str(getattr(model, "critic_mode", ""))
        self.use_physics_skip = bool(getattr(model, "use_physics_skip", False))
        self.physics_skip_dim = int(
            getattr(model, "physics_skip_dim", 0) if self.use_physics_skip else 0
        )
        self.use_nonlinear_physics_skip = bool(
            getattr(model, "use_nonlinear_physics_skip", False)
        )
        self.use_context_conditioned_physics_skip = bool(
            getattr(model, "use_context_conditioned_physics_skip", False)
        )
        self.use_aux_survival_head = bool(
            getattr(model, "use_aux_survival_head", False)
        )
        self.use_p_win_head = bool(getattr(model, "use_p_win_head", False))
        self.use_mean_pool_readout_skip = bool(
            getattr(model, "use_mean_pool_readout_skip", False)
        )
        self.use_l2_readout_skip = bool(
            getattr(model, "use_l2_readout_skip", False)
        )
        self.use_dual_privileged_critic = bool(
            getattr(model, "use_dual_privileged_critic", False)
        )
        # Guard against config/model flag drift for v34/v35a/v36a/v36b/v37a/v37b checkpoints.
        for flag in (
            "use_physics_skip",
            "use_nonlinear_physics_skip",
            "use_context_conditioned_physics_skip",
            "use_aux_survival_head",
            "use_p_win_head",
            "use_mean_pool_readout_skip",
            "use_l2_readout_skip",
            "use_dual_privileged_critic",
            "use_split_phase_heads",
            "enable_subset_scorer",
        ):
            if flag in cfg and bool(getattr(model, flag, False)) != bool(cfg[flag]):
                raise RuntimeError(
                    f"checkpoint config flag {flag}={cfg[flag]!r} does not match model "
                    f"({getattr(model, flag, None)!r})"
                )
        self.model.eval()
        self.last_card_target_info: dict[str, Any] = {}

    @property
    def name(self) -> str:
        return "entity-token-transformer"

    def compute_joker_reorder(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """Return the Rust-solver parity joker reorder plan for ``snapshot``."""
        return compute_joker_reorder(snapshot)

    def _p_win_from_out(self, out: dict[str, torch.Tensor]) -> float:
        if "p_win_prob" in out:
            return float(torch.clamp(out["p_win_prob"][0].float(), 0.0, 1.0).item())
        if "p_win_calib_logit" in out:
            return float(torch.sigmoid(out["p_win_calib_logit"][0].float()).item())
        if self.critic_mode == "hl_gauss":
            # Trained PPO critic outputs HL-Gauss expected win probability in [0, 1].
            # With privileged=None, value_pub equals value.
            val_t = out.get("value_pub", out["value"])[0].float()
            return float(torch.clamp(val_t, 0.0, 1.0).item())
        return float(torch.sigmoid(out["p_win_logit"][0]).item())

    def _physics_summary_tensor(
        self,
        snapshot: dict[str, Any],
        combat: dict[str, Any] | None,
        *,
        play_summary: dict[str, Any] | None = None,
        boss_detail: dict[str, Any] | None = None,
        override: list[float] | torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if not self.use_physics_skip:
            return None
        if override is not None:
            if isinstance(override, torch.Tensor):
                ps = override.to(device=self.device, dtype=torch.float32)
                if ps.ndim == 1:
                    ps = ps.unsqueeze(0)
                return ps[:, : self.physics_skip_dim]
            values = [float(x) for x in override[: self.physics_skip_dim]]
        else:
            if boss_detail is None:
                _, boss_detail = estimate_boss_impact_py(snapshot)
            raw = build_physics_summary_py(snapshot, combat, play_summary, boss_detail)
            values = [float(x) for x in raw[: self.physics_skip_dim]]
        if len(values) < self.physics_skip_dim:
            values.extend([0.0] * (self.physics_skip_dim - len(values)))
        return torch.tensor([values], dtype=torch.float32, device=self.device)

    def forward_pointer_batch(
        self,
        global_feats: torch.Tensor,
        groups: list[torch.Tensor] | tuple[torch.Tensor, ...],
        cat_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        *,
        action_type_mask: torch.Tensor,
        entity_mask: torch.Tensor,
        physics_summary: torch.Tensor | None = None,
        play_masks: torch.Tensor | None = None,
        play_feats: torch.Tensor | None = None,
        play_counts: torch.Tensor | None = None,
        disc_masks: torch.Tensor | None = None,
        disc_feats: torch.Tensor | None = None,
        disc_counts: torch.Tensor | None = None,
        card_active: torch.Tensor | None = None,
        card_min: torch.Tensor | None = None,
        card_max: torch.Tensor | None = None,
        card_allowed: torch.Tensor | None = None,
        card_forced: torch.Tensor | None = None,
        action_mode: str = "argmax",
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Run exact batched pointer_v1 + subset forward matching `eval_token_transformer.py`."""
        g_t, grp_t, cat_t, pad_t = slice_token_inputs_for_model(
            self.model, global_feats, list(groups), cat_ids, pad_mask
        )
        bsz = int(g_t.shape[0])
        fwd_kwargs: dict[str, Any] = {
            "entity_mask": entity_mask.to(device=self.device, dtype=torch.bool),
            "privileged": None,
        }
        if self.use_physics_skip:
            if physics_summary is None:
                raise ValueError("physics_summary is required for use_physics_skip model")
            fwd_kwargs["physics_summary"] = physics_summary.to(
                device=self.device, dtype=torch.float32
            )[:, : self.physics_skip_dim]
        if self.enable_subset_scorer and all(
            v is not None
            for v in (
                play_masks,
                play_feats,
                play_counts,
                disc_masks,
                disc_feats,
                disc_counts,
            )
        ):
            fwd_kwargs["play_masks"] = play_masks.to(device=self.device, dtype=torch.long)
            fwd_kwargs["play_feats"] = play_feats.to(device=self.device, dtype=torch.float32)
            fwd_kwargs["play_counts"] = play_counts.to(device=self.device, dtype=torch.long)
            fwd_kwargs["disc_masks"] = disc_masks.to(device=self.device, dtype=torch.long)
            fwd_kwargs["disc_feats"] = disc_feats.to(device=self.device, dtype=torch.float32)
            fwd_kwargs["disc_counts"] = disc_counts.to(device=self.device, dtype=torch.long)

        if card_active is None:
            card_active = torch.zeros((bsz, 9), dtype=torch.long, device=self.device)
        if card_min is None:
            card_min = torch.zeros((bsz, 9), dtype=torch.long, device=self.device)
        if card_max is None:
            card_max = torch.zeros((bsz, 9), dtype=torch.long, device=self.device)
        if card_allowed is None:
            card_allowed = torch.zeros((bsz, 9), dtype=torch.long, device=self.device)
        if card_forced is None:
            card_forced = torch.zeros((bsz, 9), dtype=torch.long, device=self.device)

        with torch.no_grad():
            out = self.model(g_t, grp_t, cat_t, pad_t, **fwd_kwargs)
            sample = sample_pointer_policy(
                self.model,
                out,
                action_type_mask=action_type_mask.to(device=self.device, dtype=torch.bool),
                entity_mask=entity_mask.to(device=self.device, dtype=torch.bool),
                pad_mask=pad_t,
                card_active=card_active.to(device=self.device, dtype=torch.long),
                card_min=card_min.to(device=self.device, dtype=torch.long),
                card_max=card_max.to(device=self.device, dtype=torch.long),
                card_allowed=card_allowed.to(device=self.device, dtype=torch.long),
                card_forced=card_forced.to(device=self.device, dtype=torch.long),
                action_mode=action_mode,
            )
        return out, sample

    def decide(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        mode: OperationMode = OperationMode.FSD,
        combat: dict[str, Any] | None = None,
        *,
        play_subsets: dict[str, Any] | None = None,
        disc_subsets: dict[str, Any] | None = None,
        physics_summary: list[float] | torch.Tensor | None = None,
        boss_impact: dict[str, Any] | None = None,
        physics_hint: dict[str, Any] | None = None,
    ) -> ActionDecision:
        t0 = time.perf_counter()
        self.last_card_target_info = {}
        phase = str(snapshot.get("phase") or "")
        is_selecting = phase == "selecting_hand"

        if is_selecting:
            if play_subsets is None and (
                combat is None or self.enable_subset_scorer or self.use_physics_skip
            ):
                play_subsets = build_play_subsets_py(snapshot, mask)
            if combat is None and play_subsets is not None:
                combat = play_subsets.get("combat")
            if disc_subsets is None and self.enable_subset_scorer:
                disc_subsets = build_discard_subsets_py(snapshot, mask)

        boss_detail: dict[str, float] | None = None
        if boss_impact is None:
            boss_impact = _boss_impact_for_snapshot(snapshot)
        if self.use_physics_skip and physics_summary is None:
            _, boss_detail = estimate_boss_impact_py(snapshot)

        obs_vec, amask = encode_hybrid_obs_and_mask(snapshot, mask, combat)
        payload = encode_entity_tokens(
            snapshot,
            global_feats=obs_vec[:GLOBAL_DIM],
            solver_feats=obs_vec[self.SOLVER_START : self.SOLVER_START + 4],
            combat=combat,
            boss_impact=boss_impact,
            physics=physics_hint,
            obs_version=self.obs_version,
        )
        play_summary = play_subsets.get("summary") if play_subsets is not None else None
        physics_t = self._physics_summary_tensor(
            snapshot,
            combat,
            play_summary=play_summary,
            boss_detail=boss_detail,
            override=physics_summary,
        )
        is_pointer = self.policy_head_mode == "pointer_v1"
        at_mask_np: list[bool] = []
        ent_mask_np: list[list[bool]] = []
        card_meta: dict[str, list[int]] | None = None
        card_meta_tensors: dict[str, torch.Tensor] | None = None
        if is_pointer:
            at_mask_np, ent_mask_np = _pointer_legal_masks(snapshot, amask)
            card_meta = build_pointer_card_metadata(snapshot, mask)
            card_meta_tensors = {
                key: torch.tensor([values], dtype=torch.long, device=self.device)
                for key, values in card_meta.items()
            }

        play_bundle = play_subsets if play_subsets is not None else _empty_subset_bundle()
        disc_bundle = disc_subsets if disc_subsets is not None else _empty_subset_bundle()
        play_count = int(play_bundle.get("count", 0))
        disc_count = int(disc_bundle.get("count", 0))

        with torch.no_grad():
            g_t = torch.tensor([payload["global"]], dtype=torch.float32, device=self.device)
            groups_t = [
                torch.tensor([payload["groups"][name]], dtype=torch.float32, device=self.device)
                for name in TOKEN_GROUPS
            ]
            cat_t = torch.tensor([payload["cat_ids"]], dtype=torch.long, device=self.device)
            pad_t = torch.tensor([payload["pad_mask"]], dtype=torch.bool, device=self.device)
            g_t, groups_t, cat_t, pad_t = slice_token_inputs_for_model(
                self.model, g_t, groups_t, cat_t, pad_t
            )
            fwd_kwargs: dict[str, Any] = {
                # Public-state-only contract: privileged stays None at inference time.
                "privileged": None,
            }
            if physics_t is not None:
                fwd_kwargs["physics_summary"] = physics_t
            if self.enable_subset_scorer:
                fwd_kwargs.update(_subset_tensors(play_bundle, disc_bundle, self.device))
            if is_pointer:
                assert card_meta is not None and card_meta_tensors is not None
                at_mask_t = torch.tensor(
                    [at_mask_np], dtype=torch.bool, device=self.device
                )
                ent_mask_t = torch.tensor(
                    [ent_mask_np], dtype=torch.bool, device=self.device
                )
                card_active_t = card_meta_tensors["card_active"]
                card_min_t = card_meta_tensors["card_min"]
                card_max_t = card_meta_tensors["card_max"]
                card_allowed_t = card_meta_tensors["card_allowed"]
                card_forced_t = card_meta_tensors["card_forced"]
                fwd_kwargs["entity_mask"] = ent_mask_t
                # Card-target metadata is public-state-only and drives the pointer card
                # head (argmax target mask) below; it never alters logits.
                fwd_kwargs["card_active"] = card_active_t
                fwd_kwargs["card_min"] = card_min_t
                fwd_kwargs["card_max"] = card_max_t
                fwd_kwargs["card_allowed"] = card_allowed_t
                fwd_kwargs["card_forced"] = card_forced_t
                out = self.model(g_t, groups_t, cat_t, pad_t, **fwd_kwargs)
                type_logits = out["policy_logits"].float()
                masked_type = type_logits.masked_fill(~at_mask_t, -1e9)
                probs_t = torch.softmax(masked_type, dim=-1)[0]
                type_probs = [float(p) for p in probs_t.detach().cpu().tolist()]
                ent_logits = out.get("pointer_entity_logits")
                if ent_logits is not None:
                    ent_logits_f = ent_logits[0].float().detach().cpu().tolist()
                else:
                    ent_logits_f = None
                p_win = self._p_win_from_out(out)
                ante_pred = float(out["ante_pred"][0].item())
            else:
                m_t = torch.tensor([amask], dtype=torch.bool, device=self.device)
                out = self.model(g_t, groups_t, cat_t, pad_t, **fwd_kwargs)
                logits = out["policy_logits"].masked_fill(~m_t, -1e9)
                probs = torch.softmax(logits, dim=-1)[0]
                p_win = self._p_win_from_out(out)
                ante_pred = float(out["ante_pred"][0].item())

            chosen_play_indices: list[int] | None = None
            chosen_disc_indices: list[int] | None = None
            if self.enable_subset_scorer and is_selecting:
                play_logits = out.get("play_subset_logits")
                if play_logits is not None and play_count > 0:
                    p_slot = int(torch.argmax(play_logits[0, :play_count]).item())
                    p_mask = int(play_bundle["masks"][p_slot])
                    decoded = _bitmask_to_indices(p_mask)
                    if decoded:
                        chosen_play_indices = decoded
                disc_logits = out.get("disc_subset_logits")
                if disc_logits is not None and disc_count > 0:
                    d_slot = int(torch.argmax(disc_logits[0, :disc_count]).item())
                    d_mask = int(disc_bundle["masks"][d_slot])
                    decoded = _bitmask_to_indices(d_mask)
                    if decoded:
                        chosen_disc_indices = decoded

        proposals: list[ActionProposal] = []
        chosen_action: list[Any] | None = None
        if is_pointer:
            ranked_types = sorted(
                (i for i in range(POINTER_NUM_ACTION_TYPES) if at_mask_np[i]),
                key=lambda i: type_probs[i],
                reverse=True,
            )
            assert card_meta is not None
            for at in ranked_types:
                if len(proposals) >= 3:
                    break
                slot = 0
                if at in POINTER_ENTITY_ACTION_TYPES:
                    legal_slots = [s for s, ok in enumerate(ent_mask_np[at]) if ok]
                    if not legal_slots:
                        continue
                    if ent_logits_f is not None:
                        slot = max(
                            legal_slots,
                            key=lambda s: float(ent_logits_f[at][s]),
                        )
                    else:
                        slot = legal_slots[0]
                target_indices: list[int] | None = None
                card_target_mask = 0
                target_source = "none"
                meta_idx = (
                    pointer_card_meta_index(slot) if at in (11, 15) else None
                )
                if (
                    meta_idx is not None
                    and 0 <= meta_idx < len(card_meta["card_active"])
                    and int(card_meta["card_active"][meta_idx]) != 0
                ):
                    at_t = torch.tensor(
                        [at], dtype=torch.long, device=self.device
                    )
                    slot_t = torch.tensor(
                        [slot], dtype=torch.long, device=self.device
                    )
                    with torch.no_grad():
                        target_bits_t, _card_lp, _card_ent = (
                            self.model.sample_pointer_card_targets(
                                out["pointer_encoded"],
                                out["pointer_hand_out"],
                                pad_t,
                                at_t,
                                slot_t,
                                card_active_t,
                                card_min_t,
                                card_max_t,
                                card_allowed_t,
                                card_forced_t,
                                action_mode="argmax",
                            )
                        )
                    card_target_mask = int(target_bits_t[0].item()) & 0xFFFF
                    target_indices = decode_target_mask(card_target_mask)
                    target_source = "model"
                resolved = _resolve_pointer_action(
                    snapshot,
                    mask,
                    at,
                    slot,
                    play_indices=chosen_play_indices,
                    disc_indices=chosen_disc_indices,
                    target_indices=target_indices,
                )
                if resolved is None:
                    continue
                act, label = resolved
                if chosen_action is None:
                    chosen_action = act
                    self.last_card_target_info = {
                        "action_type": int(at),
                        "entity_slot": int(slot),
                        "meta_index": meta_idx,
                        "card_target_mask": int(card_target_mask),
                        "hand_targets": (
                            list(target_indices)
                            if target_indices is not None
                            else []
                        ),
                        "target_source": target_source,
                    }
                proposals.append(
                    ActionProposal(
                        action=act,
                        score=ante_pred,
                        prob=float(type_probs[at]),
                        label=label,
                    )
                )
        else:
            legal_ids = [i for i, ok in enumerate(amask) if ok]
            if legal_ids:
                ranked = sorted(
                    legal_ids, key=lambda i: float(probs[i].item()), reverse=True
                )
                for rank_idx, macro_id in enumerate(ranked[:3]):
                    if macro_id == 3 and chosen_play_indices:
                        act, label = ["PlayHand", list(chosen_play_indices)], "Play Hand"
                    elif macro_id == 4 and chosen_disc_indices:
                        act, label = ["Discard", list(chosen_disc_indices)], "Discard"
                    else:
                        act, label = macro_id_to_action(macro_id, snapshot, mask)
                    if rank_idx == 0:
                        chosen_action = act
                    proposals.append(
                        ActionProposal(
                            action=act,
                            score=ante_pred,
                            prob=float(probs[macro_id].item()),
                            label=label,
                        )
                    )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        decision = ActionDecision(
            schema_version=SCHEMA_VERSION,
            mode=mode,
            should_execute=False,
            action=chosen_action,
            proposals=proposals,
            expected_score=float(combat.get("expected_score")) if combat else None,
            p_win=p_win,
            latency_ms=latency_ms,
            source=self.name,
        )
        return UXGuard.apply_mode_gate(decision, PhaseKind(snapshot["phase"]))
