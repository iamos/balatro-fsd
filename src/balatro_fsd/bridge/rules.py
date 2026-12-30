"""Pure-Python public bridge rules shared by live and RPC adapters.

This module intentionally depends only on the Python standard library so
lightweight callers (``player_view_adapter``, ``rl_policy``) can share canonical
legality constants and helpers without importing the 5.2k-line
``balatrobot_adapter`` module, PyTorch, or NumPy.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

# Mirror training/eval Rust `action_map.rs::MAX_SHOP_REROLLS_SAFETY_BOUND`: the
# artificial 3-reroll cap is removed; only a high safety bound (64) guards runaway
# Reroll loops into NextRound while existing max_steps/deadline guards remain.
SHOP_REROLL_CAP: int = 64

# BalatroBot v1.5.2 has no RerollBoss RPC endpoint (vendored `balatrobot.lua`,
# `src/lua/utils/openrpc.json`, and `src/lua/endpoints/` expose no `reroll_boss`
# method).  The live mask must therefore stay RPC-legal so a mask-selected action
# never becomes an `UnsupportedActionError` drop.
REROLL_BOSS_RPC_SUPPORTED: bool = False

__all__ = (
    "REROLL_BOSS_RPC_SUPPORTED",
    "SHOP_REROLL_CAP",
    "apply_shop_reroll_guard",
    "can_reroll_boss_public",
    "normalize_key",
    "normalize_probabilities_normal",
    "pack_skip_legal",
    "snapshot_pack_cards",
)


def _to_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return int(default)
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return int(default)
    if not math.isfinite(out) or abs(out) > 1.0e12:
        return int(default)
    try:
        return int(round(out))
    except (ValueError, OverflowError):
        return int(default)


def _to_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value
    return str(value)


def normalize_key(value: Any) -> str:
    """Normalize a center/pack/tag key to lowercase ASCII alphanumerics."""
    return (
        re.sub(r"[^a-z0-9]", "", str(value).strip().lower())
        if value is not None
        else ""
    )


def normalize_probabilities_normal(raw_value: Any) -> float:
    """Return a finite positive ``probabilities_normal`` multiplier (default ``1.0``)."""
    if raw_value is None or isinstance(raw_value, bool):
        return 1.0
    try:
        value = float(raw_value)
    except (TypeError, ValueError, OverflowError):
        return 1.0
    if not math.isfinite(value) or value <= 0.0:
        return 1.0
    return value


def snapshot_pack_cards(snapshot: Mapping[str, Any] | None) -> list[Any]:
    """Return materialized pack card entries, tolerating list/dict/None values."""
    if not isinstance(snapshot, Mapping):
        return []
    raw = snapshot.get("pack_cards")
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        if "cards" in raw:
            cards = raw.get("cards")
            if isinstance(cards, (list, tuple)):
                return [card for card in cards if isinstance(card, Mapping)]
            return []
        return [value for value in raw.values() if isinstance(value, Mapping)]
    if isinstance(raw, (list, tuple)):
        return [card for card in raw if isinstance(card, Mapping)]
    return []


def can_reroll_boss_public(
    *,
    phase: str,
    dollars: int,
    bankrupt_at: int,
    used_vouchers: Iterable[str],
    boss_rerolled: bool,
) -> bool:
    """Mirror Rust ``pointer.rs`` / ``legal.rs`` canonical RerollBoss condition.

    Vanilla legal only in BlindSelect, with $10 spendable and Retcon or a fresh
    Director's Cut.  The live mask gates this through ``REROLL_BOSS_RPC_SUPPORTED``.
    """
    if str(phase) != "blind_select":
        return False
    if int(dollars) - int(bankrupt_at) - 10 < 0:
        return False
    vouchers = {str(v) for v in used_vouchers}
    if "v_retcon" in vouchers:
        return True
    return "v_directors_cut" in vouchers and not bool(boss_rerolled)


def apply_shop_reroll_guard(
    action: list[Any] | None,
    *,
    phase: str,
    rerolls_this_shop: int,
) -> tuple[list[Any] | None, bool]:
    """Force NextRound when a shop Reroll reaches the safety bound."""
    if (
        str(phase) == "shop"
        and int(rerolls_this_shop) >= SHOP_REROLL_CAP
        and action
        and str(action[0]) == "Reroll"
    ):
        return ["NextRound"], True
    return action, False


def pack_skip_legal(
    snapshot: Mapping[str, Any] | None,
    *,
    pack_kind: str = "",
) -> bool:
    """Mirror Rust ``can_skip_booster`` and PlayerView pack-kind skip rules.

    A pack with no materialized cards cannot be skipped.  Arcana/Spectral packs also
    require a dealt hand (or a hand limit of zero); Celestial/Standard/Buffoon packs
    can be skipped while the hand is empty.  When the raw view lacks a pack kind,
    infer it from the pack card's public set (Tarot/Spectral need a hand).
    """
    if not isinstance(snapshot, Mapping):
        return False
    pack_cards = snapshot_pack_cards(snapshot)
    if not pack_cards:
        return False
    hand = list(snapshot.get("hand") or [])
    hand_limit = max(0, _to_int(snapshot.get("hand_size"), 8))
    if str(pack_kind).strip():
        normalized_kind = normalize_key(pack_kind)
        needs_dealt_hand = normalized_kind in {
            "arcana",
            "tarot",
            "tarotpack",
            "spectral",
            "spectralpack",
        }
    else:
        sets = {
            _to_str(card.get("set"), "").strip().lower()
            for card in pack_cards
            if isinstance(card, Mapping)
        }
        needs_dealt_hand = bool(sets & {"tarot", "spectral"})
    if not needs_dealt_hand:
        return True
    return bool(hand) or hand_limit <= 0
