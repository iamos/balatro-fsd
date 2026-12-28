"""Canonical JSON schema definitions matching `balatro-core/src/schema.rs`."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

SCHEMA_VERSION = "1.0.0"


class OperationMode(StrEnum):
    ADVISOR = "advisor"
    AUTOPILOT = "autopilot"
    FSD = "fsd"


class PhaseKind(StrEnum):
    BLIND_SELECT = "blind_select"
    SELECTING_HAND = "selecting_hand"
    ROUND_EVAL = "round_eval"
    SHOP = "shop"
    PACK_OPENING = "pack_opening"
    GAME_OVER = "game_over"


@dataclass(slots=True)
class ActionProposal:
    action: list[Any]
    score: float
    prob: float
    label: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionProposal:
        return cls(
            action=list(data["action"]),
            score=float(data["score"]),
            prob=float(data["prob"]),
            label=str(data["label"]),
        )


@dataclass(slots=True)
class ActionDecision:
    schema_version: str
    mode: OperationMode
    should_execute: bool
    action: list[Any] | None
    proposals: list[ActionProposal] = field(default_factory=list)
    expected_score: float | None = None
    p_win: float | None = None
    latency_ms: float = 0.0
    source: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionDecision:
        return cls(
            schema_version=str(data["schema_version"]),
            mode=OperationMode(data["mode"]),
            should_execute=bool(data["should_execute"]),
            action=list(data["action"]) if data.get("action") is not None else None,
            proposals=[ActionProposal.from_dict(p) for p in data.get("proposals", [])],
            expected_score=(
                float(data["expected_score"]) if data.get("expected_score") is not None else None
            ),
            p_win=float(data["p_win"]) if data.get("p_win") is not None else None,
            latency_ms=float(data.get("latency_ms", 0.0)),
            source=str(data.get("source", "")),
        )


REQUIRED_SNAPSHOT_KEYS = frozenset(
    {
        "schema_version",
        "phase",
        "ante",
        "round",
        "stake",
        "won",
        "dollars",
        "interest_cap",
        "reroll_cost",
        "hands_left",
        "discards_left",
        "chips",
        "blind_chips",
        "blind",
        "hand",
        "jokers",
        "joker_limit",
        "consumables",
        "consumable_limit",
        "shop_items",
        "shop_vouchers",
        "shop_boosters",
        "pack_cards",
        "deck_remaining",
        "deck_total",
        "no_blind_reward_small",
        "stake_scaling",
        "enable_eternals_in_shop",
        "enable_perishables_in_shop",
        "enable_rentals_in_shop",
    }
)

REQUIRED_MASK_KEYS = frozenset(
    {
        "phase",
        "can_select_blind",
        "can_skip_blind",
        "can_reroll_boss",
        "can_play_hand",
        "can_discard",
        "hand_size",
        "forced_hand_indices",
        "can_cash_out",
        "can_reroll",
        "can_next_round",
        "buyable_shop_indices",
        "redeemable_voucher_indices",
        "openable_booster_indices",
        "sellable_joker_indices",
        "sellable_consumable_indices",
        "usable_consumable_indices",
        "usable_consumable_choices",
        "buy_and_use_choices",
        "pickable_pack_indices",
        "pickable_pack_choices",
        "can_skip_pack",
        "legal_action_count",
    }
)


def validate_snapshot_dict(data: dict[str, Any]) -> None:
    """Validate that a parsed JSON dict conforms to the canonical StateSnapshot contract."""
    missing = REQUIRED_SNAPSHOT_KEYS - data.keys()
    if missing:
        raise ValueError(f"StateSnapshot missing keys: {sorted(missing)}")
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {data['schema_version']!r}, expected {SCHEMA_VERSION!r}"
        )
    PhaseKind(data["phase"])


def validate_mask_dict(data: dict[str, Any]) -> None:
    """Validate that a parsed JSON dict conforms to the canonical ActionMask contract."""
    missing = REQUIRED_MASK_KEYS - data.keys()
    if missing:
        raise ValueError(f"ActionMask missing keys: {sorted(missing)}")
    PhaseKind(data["phase"])
