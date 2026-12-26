"""Pluggable RL StrategyPolicy implementation backed by BalatroEntityTokenTransformer."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

from balatro_fsd.schema import (
    SCHEMA_VERSION,
    ActionDecision,
    ActionProposal,
    OperationMode,
    PhaseKind,
)
from balatro_fsd.strategy.base import UXGuard
from balatro_fsd.training.checkpoint import checkpoint_obs_version, load_token_checkpoint
from balatro_fsd.training.encoder import (
    ENTITY_DIM,
    GLOBAL_DIM,
    MAX_ENTITIES,
    encode_hybrid_obs_and_mask,
    macro_id_to_action,
)
from balatro_fsd.training.policy_math import POINTER_ENTITY_ACTION_TYPES
from balatro_fsd.training.token_encoder import (
    TOKEN_GROUPS,
    encode_entity_tokens,
)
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


def _boss_impact_for_snapshot(snap: dict[str, Any]) -> dict[str, Any] | None:
    try:
        from balatro_fsd._native import estimate_boss_impact_json

        return json.loads(estimate_boss_impact_json(json.dumps(snap)))
    except Exception:
        return None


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
    if at in (3, 4):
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
        targets = _targets_for_choice(mask, "pickable_pack_choices", idx)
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
        targets = _targets_for_choice(mask, "usable_consumable_choices", idx)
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
        self.use_dual_privileged_critic = bool(
            getattr(model, "use_dual_privileged_critic", False)
        )
        # Guard against config/model flag drift for v34/v35a/v36a/v36b checkpoints.
        for flag in (
            "use_physics_skip",
            "use_nonlinear_physics_skip",
            "use_context_conditioned_physics_skip",
            "use_aux_survival_head",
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

    @property
    def name(self) -> str:
        return "entity-token-transformer"

    def _physics_summary_tensor(
        self, snapshot: dict[str, Any], combat: dict[str, Any] | None
    ) -> torch.Tensor | None:
        if not self.use_physics_skip:
            return None
        values: list[float] = []
        try:
            from balatro_fsd._native import physics_summary_json

            raw = physics_summary_json(
                json.dumps(snapshot), json.dumps(combat) if combat is not None else None
            )
            values = [float(x) for x in raw[: self.physics_skip_dim]]
        except Exception:
            values = []
        if len(values) < self.physics_skip_dim:
            values.extend([0.0] * (self.physics_skip_dim - len(values)))
        return torch.tensor([values], dtype=torch.float32, device=self.device)

    def decide(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        mode: OperationMode = OperationMode.FSD,
        combat: dict[str, Any] | None = None,
    ) -> ActionDecision:
        t0 = time.perf_counter()
        obs_vec, amask = encode_hybrid_obs_and_mask(snapshot, mask, combat)
        payload = encode_entity_tokens(
            snapshot,
            global_feats=obs_vec[:GLOBAL_DIM],
            solver_feats=obs_vec[self.SOLVER_START : self.SOLVER_START + 4],
            boss_impact=_boss_impact_for_snapshot(snapshot),
            obs_version=self.obs_version,
        )
        physics_t = self._physics_summary_tensor(snapshot, combat)
        is_pointer = self.policy_head_mode == "pointer_v1"
        at_mask_np: list[bool] = []
        ent_mask_np: list[list[bool]] = []
        if is_pointer:
            at_mask_np, ent_mask_np = _pointer_legal_masks(snapshot, amask)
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
            fwd_kwargs: dict[str, Any] = {}
            if physics_t is not None:
                fwd_kwargs["physics_summary"] = physics_t
            if is_pointer:
                at_mask_t = torch.tensor(
                    [at_mask_np], dtype=torch.bool, device=self.device
                )
                ent_mask_t = torch.tensor(
                    [ent_mask_np], dtype=torch.bool, device=self.device
                )
                fwd_kwargs["entity_mask"] = ent_mask_t
                # Public-state-only contract: privileged stays None at inference time.
                fwd_kwargs["privileged"] = None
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
                p_win = float(torch.sigmoid(out["p_win_logit"][0]).item())
                ante_pred = float(out["ante_pred"][0].item())
            else:
                m_t = torch.tensor([amask], dtype=torch.bool, device=self.device)
                fwd_kwargs["privileged"] = None
                out = self.model(g_t, groups_t, cat_t, pad_t, **fwd_kwargs)
                logits = out["policy_logits"].masked_fill(~m_t, -1e9)
                probs = torch.softmax(logits, dim=-1)[0]
                p_win = float(torch.sigmoid(out["p_win_logit"][0]).item())
                ante_pred = float(out["ante_pred"][0].item())

        proposals: list[ActionProposal] = []
        chosen_action: list[Any] | None = None
        if is_pointer:
            ranked_types = sorted(
                (i for i in range(POINTER_NUM_ACTION_TYPES) if at_mask_np[i]),
                key=lambda i: type_probs[i],
                reverse=True,
            )
            for at in ranked_types:
                if len(proposals) >= 3:
                    break
                slot = 0
                if at in POINTER_ENTITY_ACTION_TYPES:
                    legal_slots = [
                        s
                        for s, ok in enumerate(ent_mask_np[at])
                        if ok
                    ]
                    if not legal_slots:
                        continue
                    if ent_logits_f is not None:
                        slot = max(
                            legal_slots,
                            key=lambda s: float(ent_logits_f[at][s]),
                        )
                    else:
                        slot = legal_slots[0]
                resolved = _resolve_pointer_action(snapshot, mask, at, slot)
                if resolved is None:
                    continue
                act, label = resolved
                if chosen_action is None:
                    chosen_action = act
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
