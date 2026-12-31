"""Action-Barrier State Machine for live Balatro synchronization.

Prevents racing consecutive mutating RPC commands (e.g. double ``SkipBlind``
under ``pacing_mode=turbo``) while the game engine is still committing the
previous action or running tag/pack/blind transition animations.

State lifecycle::

    IDLE_READY -> DISPATCHING -> AWAITING_COMMIT -> AWAITING_SETTLE -> IDLE_READY
                                         |                   |
                                         +---- timeout ------+-> RECOVERING -> IDLE_READY

All readiness checks are strictly public-state-only and LIVE-2 safe (blocking
events only via ``queues_pending_n`` / ``queue_summary.pending_blocking``).
When optional exporter-only fields are absent (e.g. ``state_source=balatrobot``
or simplified mock snapshots), the barrier degrades gracefully without falsely
stalling.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from balatro_fsd.bridge.phase_state_machine import normalize_session_phase

# Structural pre-dispatch readiness guard: these actions are backed by
# BalatroBot endpoints that assert ``G.GAME.blind_on_deck ~= nil`` (and the
# exporter pane/select button must be materialized) once ``G.STATE`` is
# ``BLIND_SELECT``.  The guard blocks dispatch even while the barrier FSM is
# IDLE_READY until the public snapshot is prepared.
PRE_DISPATCH_BLIND_ACTIONS = frozenset({"SelectBlind", "SkipBlind"})
PRE_DISPATCH_DIAG_INTERVAL_S = 0.5
DEFAULT_PRE_DISPATCH_MAX_HOLD_S = 1.5
# Artificial debounce is scoped to blind_boundary actions only (SelectBlind /
# SkipBlind).  Every other action (PlayHand, Discard, shop/pack/cash-out/etc.)
# must pass immediately on a structurally ready exporter snapshot so async
# state_epoch + phase_ready + Overlap PIMC dispatch keeps full "casino tempo".
BLIND_BOUNDARY_ACTION_KINDS: frozenset[str] = PRE_DISPATCH_BLIND_ACTIONS
# Backward-compatible alias; transition debounce no longer applies to normal
# actions such as NextRound/CashOut/PickPackCard/SkipPack.
TRANSITION_ACTION_KINDS: frozenset[str] = BLIND_BOUNDARY_ACTION_KINDS
VALID_BLIND_ON_DECK: frozenset[str] = frozenset({"Small", "Big", "Boss"})
DEFAULT_DEBOUNCE_NORMAL_S = 0.0
DEFAULT_DEBOUNCE_BLIND_BOUNDARY_S = 0.06
DEFAULT_DEBOUNCE_TRANSITION_S = DEFAULT_DEBOUNCE_BLIND_BOUNDARY_S
MAX_BLIND_BOUNDARY_DEBOUNCE_S = 0.08
DEFAULT_MAX_SAME_EPOCH_REFUSALS = 3
REFUSAL_BREAKER_BACKOFF_S = 0.15
_FLOAT_EPS_S = 1e-9


class BarrierState(StrEnum):
    """Explicit Action-Barrier FSM state."""

    IDLE_READY = "IDLE_READY"
    DISPATCHING = "DISPATCHING"
    AWAITING_COMMIT = "AWAITING_COMMIT"
    AWAITING_SETTLE = "AWAITING_SETTLE"
    RECOVERING = "RECOVERING"


class ActionBarrierStallError(RuntimeError):
    """Raised when bounded recovery attempts after a barrier stall are exhausted."""


@dataclass(frozen=True, slots=True)
class BarrierAnchor:
    """Pre-action public snapshot captured at ``begin_dispatch``."""

    action_seq: int
    action_kind: str
    started_at: float
    pre_phase: str | None
    pre_state_epoch: int | None
    pre_ante: int | None
    pre_round: int | None
    pre_blind_on_deck: str | None
    pre_skips: int
    pre_dollars: int | None
    pre_hands_left: int | None
    pre_discards_left: int | None
    pre_shop_fp: str | None
    pre_joker_n: int | None
    pre_consumable_n: int | None
    pre_pack_choices: int | None
    pre_state_fp: str | None = None
    pre_pack_fp: str | None = None
    pre_hand_cards_n: int | None = None
    pre_deck_remaining: int | None = None


def _opt_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text, 10)
        except ValueError:
            try:
                num = float(text)
            except ValueError:
                return None
            if num != num or num in (float("inf"), float("-inf")):
                return None
            return int(num)
    return None


def _opt_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text else None


def _opt_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _norm_blind_name(value: Any) -> str | None:
    raw = _opt_str(value)
    if raw is None:
        return None
    low = raw.lower()
    if low == "small":
        return "Small"
    if low == "big":
        return "Big"
    if low == "boss":
        return "Boss"
    return raw


def _norm_phase(value: Any) -> str | None:
    phase = normalize_session_phase(value)
    return phase.value if phase is not None else _opt_str(value)


def _mapping_len(mapping: Mapping[str, Any], key: str) -> int | None:
    if key not in mapping:
        return None
    val = mapping.get(key)
    if isinstance(val, (list, tuple)):
        return len(val)
    if isinstance(val, Mapping):
        cards = val.get("cards")
        if isinstance(cards, (list, tuple)):
            return len(cards)
        return _opt_int(val.get("count"))
    return None


_ITEM_TOKEN_FIELDS = (
    "set",
    "edition",
    "rank",
    "suit",
    "enhancement",
    "seal",
    "cost",
    "perish_tally",
    "is_playing_card",
)


def _item_token(item: Any) -> str:
    if not isinstance(item, Mapping):
        return str(item)
    base = item.get("key") or item.get("id") or item.get("name")
    extras: list[str] = []
    for field in _ITEM_TOKEN_FIELDS:
        val = item.get(field)
        if val is not None:
            extras.append(f"{field}={val}")
    if base is None:
        pairs = sorted((str(k), str(v)) for k, v in item.items())
        base = "{" + ",".join(f"{k}={v}" for k, v in pairs) + "}"
    if extras:
        return f"{base}({','.join(extras)})"
    return str(base)


def _shop_area_tokens(mapping: Mapping[str, Any], key: str) -> str | None:
    if key not in mapping:
        return None
    val = mapping.get(key)
    if not isinstance(val, (list, tuple)):
        return None
    return ",".join(_item_token(item) for item in val)


def _compute_shop_fp(obs: Mapping[str, Any]) -> str | None:
    parts: list[str] = []
    shop = obs.get("shop")
    if isinstance(shop, Mapping):
        for key in (
            "jokers",
            "vouchers",
            "boosters",
            "cards",
            "shop_items",
            "shop_jokers",
            "shop_vouchers",
            "shop_boosters",
            "shop_booster",
        ):
            tokens = _shop_area_tokens(shop, key)
            if tokens is not None:
                parts.append(f"{key}:{tokens}")
    for logical_key, aliases in (
        ("shop_items", ("shop_items", "shop_jokers")),
        ("shop_vouchers", ("shop_vouchers",)),
        ("shop_boosters", ("shop_boosters", "shop_booster")),
    ):
        for alias in aliases:
            tokens = _shop_area_tokens(obs, alias)
            if tokens is not None:
                parts.append(f"{logical_key}:{tokens}")
                break
    used_vouchers = obs.get("used_vouchers")
    if isinstance(used_vouchers, (list, tuple)) and used_vouchers:
        parts.append(
            "used_vouchers:" + ",".join(_item_token(item) for item in used_vouchers)
        )
    elif isinstance(used_vouchers, Mapping) and used_vouchers:
        parts.append(
            "used_vouchers:"
            + ",".join(str(key) for key in sorted(used_vouchers, key=str))
        )
    free_rerolls = _opt_int(obs.get("free_rerolls"))
    if free_rerolls is not None:
        parts.append(f"free_rerolls:{free_rerolls}")
    if parts:
        return "|".join(parts)
    return None


def _extract_pack_cards(obs: Mapping[str, Any], pack: Mapping[str, Any]) -> list[Any] | None:
    raw = obs.get("pack_cards")
    if isinstance(raw, (list, tuple)):
        return list(raw)
    if isinstance(raw, Mapping):
        cards = raw.get("cards")
        if isinstance(cards, (list, tuple)):
            return list(cards)
    if "pack_cards" in obs:
        return []
    raw_pack_cards = pack.get("cards")
    if isinstance(raw_pack_cards, (list, tuple)):
        return list(raw_pack_cards)
    return None


def _extract_pack_choices(
    obs: Mapping[str, Any],
    pack: Mapping[str, Any],
    game: Mapping[str, Any],
    current_round: Mapping[str, Any],
) -> int | None:
    for container, keys in (
        (
            obs,
            (
                "pack_choices_left",
                "pack_choose",
                "pack_choices",
                "pack_choices_remaining",
            ),
        ),
        (pack, ("choices_remaining", "choose", "choices_left", "choices")),
        (game, ("pack_choices_left", "pack_choices", "pack_choices_remaining")),
        (current_round, ("pack_choices_left", "pack_choices")),
    ):
        if not isinstance(container, Mapping):
            continue
        for key in keys:
            choices = _opt_int(container.get(key))
            if choices is not None:
                return choices
    return None


def _compute_pack_fp(
    obs: Mapping[str, Any],
    pack: Mapping[str, Any],
    pack_choices: int | None,
) -> str | None:
    cards = _extract_pack_cards(obs, pack)
    pack_kind = _opt_str(pack.get("kind")) or _opt_str(
        obs.get("pack_kind") or obs.get("current_pack_kind") or obs.get("booster_kind")
    )
    if cards is None:
        if not pack and pack_kind is None and pack_choices is None:
            return None
        cards = []
    tokens = ",".join(_item_token(card) for card in cards)
    fingerprint = f"cards[{len(cards)}]:{tokens}"
    if pack_choices is not None:
        fingerprint += f"|choices:{pack_choices}"
    if pack_kind:
        fingerprint += f"|kind:{pack_kind}"
    return fingerprint


def _extract_observation(
    obs: Mapping[str, Any] | None,
    fsd_meta: Mapping[str, Any] | None = None,
    *,
    source: str = "exporter",
) -> dict[str, Any]:
    obs_map = obs if isinstance(obs, Mapping) else {}
    meta_map = fsd_meta if isinstance(fsd_meta, Mapping) else None
    if meta_map is None and isinstance(obs_map.get("fsd_meta"), Mapping):
        meta_map = obs_map["fsd_meta"]
    meta = meta_map or {}
    game = obs_map.get("game") if isinstance(obs_map.get("game"), Mapping) else {}
    cr = obs_map.get("current_round") if isinstance(obs_map.get("current_round"), Mapping) else {}
    if not cr and isinstance(game.get("current_round"), Mapping):
        cr = game["current_round"]
    pack = obs_map.get("pack") if isinstance(obs_map.get("pack"), Mapping) else {}

    raw_phase = obs_map.get("phase")
    if raw_phase is None:
        raw_phase = obs_map.get("state")
    phase = _norm_phase(raw_phase)

    blind_on_deck = _norm_blind_name(
        meta.get("blind_on_deck")
        if meta.get("blind_on_deck") is not None
        else (obs_map.get("blind_on_deck") or game.get("blind_on_deck"))
    )
    blind_status_on_deck = _opt_str(
        meta.get("blind_status_on_deck")
        if meta.get("blind_status_on_deck") is not None
        else obs_map.get("blind_status_on_deck")
    )

    skips = _opt_int(meta.get("skips_count"))
    if skips is None:
        skips = _opt_int(obs_map.get("skips"))
    if skips is None:
        skips = _opt_int(game.get("skips"))

    ante = _opt_int(obs_map.get("ante"))
    if ante is None:
        ante = _opt_int(obs_map.get("ante_num"))
    if ante is None:
        ante = _opt_int(game.get("ante"))

    round_num = _opt_int(obs_map.get("round"))
    if round_num is None:
        round_num = _opt_int(obs_map.get("round_num"))
    if round_num is None:
        round_num = _opt_int(game.get("round"))

    dollars = _opt_int(obs_map.get("dollars"))
    if dollars is None:
        dollars = _opt_int(game.get("dollars"))

    hands_left = _opt_int(obs_map.get("hands_left"))
    if hands_left is None:
        hands_left = _opt_int(cr.get("hands_left"))

    discards_left = _opt_int(obs_map.get("discards_left"))
    if discards_left is None:
        discards_left = _opt_int(cr.get("discards_left"))

    hand_cards_n = _opt_int(meta.get("hand_cards_n"))
    if hand_cards_n is None:
        hand_cards_n = _mapping_len(obs_map, "hand")

    pack_cards_n = _opt_int(meta.get("pack_cards_n"))
    if pack_cards_n is None:
        pack_cards_n = _mapping_len(obs_map, "pack_cards")
    if pack_cards_n is None and isinstance(pack.get("cards"), (list, tuple)):
        pack_cards_n = len(pack["cards"])

    joker_n = _opt_int(meta.get("joker_cards_n"))
    if joker_n is None:
        joker_n = _mapping_len(obs_map, "jokers")

    consumable_n = _mapping_len(obs_map, "consumables")
    if consumable_n is None:
        consumable_n = _mapping_len(obs_map, "consumeables")

    pack_choices = _extract_pack_choices(obs_map, pack, game, cr)

    state_epoch = _opt_int(meta.get("state_epoch"))
    state_fp = _opt_str(meta.get("state_fingerprint") or meta.get("board_fingerprint"))
    shop_fp = _compute_shop_fp(obs_map)
    pack_fp = _compute_pack_fp(obs_map, pack, pack_choices)
    deck_remaining = _opt_int(obs_map.get("deck_remaining"))
    if deck_remaining is None:
        deck_remaining = _opt_int(game.get("deck_remaining"))

    qsum_raw = meta.get("queue_summary")
    queue_summary: dict[str, int] | None = None
    if isinstance(qsum_raw, Mapping):
        queue_summary = {
            "base": _opt_int(qsum_raw.get("base")) or 0,
            "main": _opt_int(qsum_raw.get("main")) or 0,
            "other": _opt_int(qsum_raw.get("other")) or 0,
            "pending_blocking": _opt_int(qsum_raw.get("pending_blocking")) or 0,
        }
    queues_pending_n = _opt_int(meta.get("queues_pending_n"))
    if queues_pending_n is None and queue_summary is not None:
        queues_pending_n = queue_summary["pending_blocking"]

    return {
        "source": source,
        "has_exporter_meta": meta_map is not None,
        "phase": phase,
        "state_epoch": state_epoch,
        "ante": ante,
        "round": round_num,
        "blind_on_deck": blind_on_deck,
        "blind_status_on_deck": blind_status_on_deck,
        "skips": skips,
        "dollars": dollars,
        "hands_left": hands_left,
        "discards_left": discards_left,
        "hand_cards_n": hand_cards_n,
        "pack_cards_n": pack_cards_n,
        "joker_n": joker_n,
        "consumable_n": consumable_n,
        "pack_choices": pack_choices,
        "pack_fp": pack_fp,
        "shop_fp": shop_fp,
        "state_fp": state_fp,
        "deck_remaining": deck_remaining,
        "controller_locked": _opt_bool(meta.get("controller_locked")),
        "state_complete": _opt_bool(meta.get("state_complete")),
        "phase_ready": _opt_bool(meta.get("phase_ready")),
        "blind_select_ready": _opt_bool(meta.get("blind_select_ready")),
        "tag_transition_pending": _opt_bool(meta.get("tag_transition_pending")),
        "pack_open": _opt_bool(meta.get("pack_open")),
        "queues_pending_n": queues_pending_n,
        "queue_summary": queue_summary,
        "overlay_open": (
            _opt_bool(meta.get("overlay_open"))
            if meta.get("overlay_open") is not None
            else _opt_bool(obs_map.get("overlay_open"))
        ),
        "settings_paused": (
            _opt_bool(meta.get("settings_paused"))
            if meta.get("settings_paused") is not None
            else _opt_bool(obs_map.get("settings_paused"))
        ),
    }


def _value_changed(pre: Any, cur: Any) -> bool:
    return pre is not None and cur is not None and cur != pre


def _commit_satisfied(anchor: BarrierAnchor, info: dict[str, Any]) -> bool:
    kind = anchor.action_kind
    phase = info["phase"]
    pre_phase = anchor.pre_phase
    skips = info["skips"]
    bod = info["blind_on_deck"]
    pack_cards_n = info["pack_cards_n"]
    hand_cards_n = info["hand_cards_n"]
    hands_left = info["hands_left"]
    discards_left = info["discards_left"]
    dollars = info["dollars"]
    joker_n = info["joker_n"]
    consumable_n = info["consumable_n"]
    pack_choices = info["pack_choices"]
    pack_fp = info["pack_fp"]
    shop_fp = info["shop_fp"]
    state_fp = info["state_fp"]
    state_epoch = info["state_epoch"]
    deck_remaining = info["deck_remaining"]

    if kind == "SkipBlind":
        if phase == "pack_opening" and (pack_cards_n or 0) > 0:
            return True
        if phase == "blind_select":
            if skips is not None and skips > anchor.pre_skips:
                return True
            if (
                bod is not None
                and anchor.pre_blind_on_deck is not None
                and bod != anchor.pre_blind_on_deck
            ):
                return True
        return False

    if kind == "SelectBlind":
        return phase == "selecting_hand" and (
            hand_cards_n is None or hand_cards_n > 0
        )

    if kind == "PlayHand":
        if phase in ("round_eval", "game_over"):
            return True
        return (
            phase == "selecting_hand"
            and hands_left is not None
            and anchor.pre_hands_left is not None
            and hands_left < anchor.pre_hands_left
        )

    if kind == "Discard":
        return (
            phase == "selecting_hand"
            and discards_left is not None
            and anchor.pre_discards_left is not None
            and discards_left < anchor.pre_discards_left
        )

    if kind == "CashOut":
        return phase == "shop"

    if kind == "NextRound":
        return phase == "blind_select"

    if kind in ("Buy", "BuyCard", "BuyAndUse"):
        if phase == "pack_opening" and (pack_cards_n or 0) > 0:
            return True
        return (
            _value_changed(anchor.pre_dollars, dollars)
            or _value_changed(anchor.pre_joker_n, joker_n)
            or _value_changed(anchor.pre_consumable_n, consumable_n)
            or _value_changed(anchor.pre_shop_fp, shop_fp)
            or _value_changed(anchor.pre_state_fp, state_fp)
        )

    if kind == "RedeemVoucher":
        return (
            _value_changed(anchor.pre_shop_fp, shop_fp)
            or (
                dollars is not None
                and anchor.pre_dollars is not None
                and dollars < anchor.pre_dollars
            )
            or _value_changed(anchor.pre_state_fp, state_fp)
        )

    if kind in ("Sell", "SellCard"):
        if (
            joker_n is not None
            and anchor.pre_joker_n is not None
            and joker_n < anchor.pre_joker_n
        ):
            return True
        if (
            consumable_n is not None
            and anchor.pre_consumable_n is not None
            and consumable_n < anchor.pre_consumable_n
        ):
            return True
        return (
            dollars is not None
            and anchor.pre_dollars is not None
            and dollars > anchor.pre_dollars
        )

    if kind in ("Use", "UseConsumable"):
        if (
            consumable_n is not None
            and anchor.pre_consumable_n is not None
            and consumable_n < anchor.pre_consumable_n
        ):
            return True
        return (
            (phase is not None and pre_phase is not None and phase != pre_phase)
            or _value_changed(anchor.pre_shop_fp, shop_fp)
            or _value_changed(anchor.pre_state_fp, state_fp)
        )

    if kind == "Reroll":
        return (
            _value_changed(anchor.pre_shop_fp, shop_fp)
            or (
                dollars is not None
                and anchor.pre_dollars is not None
                and dollars < anchor.pre_dollars
            )
            or _value_changed(anchor.pre_state_fp, state_fp)
        )

    if kind == "PickPackCard":
        if phase in ("shop", "blind_select"):
            return True
        if (
            phase == "pack_opening"
            and pack_choices is not None
            and anchor.pre_pack_choices is not None
            and pack_choices < anchor.pre_pack_choices
        ):
            return True
        if _value_changed(anchor.pre_pack_fp, pack_fp):
            return True
        if _value_changed(anchor.pre_hand_cards_n, hand_cards_n):
            return True
        if _value_changed(anchor.pre_deck_remaining, deck_remaining):
            return True
        return (
            _value_changed(anchor.pre_joker_n, joker_n)
            or _value_changed(anchor.pre_consumable_n, consumable_n)
            or _value_changed(anchor.pre_state_fp, state_fp)
        )

    if kind == "SkipPack":
        return phase in ("shop", "blind_select")

    if kind in ("SwapJokers", "SwapJokersLeft", "SwapJokersRight"):
        if _value_changed(anchor.pre_state_fp, state_fp):
            return True
        if (
            state_epoch is not None
            and anchor.pre_state_epoch is not None
            and state_epoch > anchor.pre_state_epoch
        ):
            return True
        return not info["has_exporter_meta"]

    if phase is not None and pre_phase is not None and phase != pre_phase:
        return True
    if _value_changed(anchor.pre_state_fp, state_fp):
        return True
    return (
        state_epoch is not None
        and anchor.pre_state_epoch is not None
        and state_epoch > anchor.pre_state_epoch
    )


def _structural_block_reason(
    info: dict[str, Any],
    *,
    action_kind: str | None = None,
) -> str | None:
    """Single structural pre-dispatch readiness check (public-state-only).

    Handles ``has_exporter_meta=False`` consistently: missing optional exporter
    metadata degrades gracefully without falsely stalling, while missing
    ``blind_on_deck`` on ``blind_select`` still blocks ``SelectBlind``/
    ``SkipBlind`` actions because the underlying BalatroBot endpoints assert it
    is non-nil.
    """
    is_blind_action = str(action_kind or "") in PRE_DISPATCH_BLIND_ACTIONS
    if info["phase"] == "blind_select":
        if is_blind_action and info["blind_on_deck"] is None:
            return "blind_on_deck_missing"
        if (
            info["has_exporter_meta"]
            and info["blind_on_deck"] not in VALID_BLIND_ON_DECK
        ):
            return (
                "blind_on_deck_missing"
                if info["blind_on_deck"] is None
                else "blind_on_deck_invalid"
            )
    if info["controller_locked"] is True:
        return "controller_locked"
    if info["state_complete"] is False:
        return "state_incomplete"
    if info["phase_ready"] is False:
        return "phase_not_ready"
    if info["queues_pending_n"] is not None and info["queues_pending_n"] > 0:
        return "blocking_events_pending"
    if info["tag_transition_pending"] is True:
        return "tag_transition_pending"
    if info["phase"] == "blind_select":
        if info["blind_select_ready"] is False:
            return "blind_select_not_ready"
        if info["blind_status_on_deck"] == "Skipped":
            return "blind_status_skipped"
    return None


def _overlay_block_reason(info: dict[str, Any]) -> str | None:
    """Return overlay/settings hold reason (never part of structural checks).

    Overlay/pause are transient UI holds: they must not call
    ``reset_readiness`` or invalidate the board fingerprint/state_epoch so that
    dispatching resumes immediately when the overlay closes.
    """
    if info.get("overlay_open") is True:
        return "overlay_open"
    if info.get("settings_paused") is True:
        return "settings_paused"
    return None


def _is_structurally_ready(
    info: dict[str, Any],
    *,
    action_kind: str | None = None,
) -> bool:
    return _structural_block_reason(info, action_kind=action_kind) is None


def _settle_satisfied(anchor: BarrierAnchor | None, info: dict[str, Any]) -> bool:
    # Transient overlay/settings pause holds can never settle an action.
    if _overlay_block_reason(info) is not None:
        return False
    if info["controller_locked"] is True:
        return False
    if info["state_complete"] is False:
        return False
    if info["phase_ready"] is False:
        return False
    if info["queues_pending_n"] is not None and info["queues_pending_n"] > 0:
        return False

    phase = info["phase"]
    kind = anchor.action_kind if anchor is not None else ""

    if kind == "SkipBlind":
        if phase == "pack_opening":
            return info["pack_cards_n"] is None or info["pack_cards_n"] > 0
        if phase == "blind_select":
            if info["blind_status_on_deck"] == "Skipped":
                return False
            if info["tag_transition_pending"] is True:
                return False
            if info["blind_select_ready"] is False:
                return False
        return True

    if kind == "NextRound":
        if phase == "blind_select":
            if info["tag_transition_pending"] is True:
                return False
            if info["blind_select_ready"] is False:
                return False
        return True

    if kind == "SelectBlind":
        if phase == "selecting_hand" and info["hand_cards_n"] is not None:
            return info["hand_cards_n"] > 0
        return True

    return True


class ActionBarrierFSM:
    """Bounded Action-Barrier FSM coordinating mutating RPC dispatch."""

    def __init__(
        self,
        *,
        commit_timeout_s: float = 3.0,
        settle_timeout_s: float = 5.0,
        max_recovery_attempts: int = 1,
        debounce_normal_s: float = DEFAULT_DEBOUNCE_NORMAL_S,
        debounce_transition_s: float = DEFAULT_DEBOUNCE_TRANSITION_S,
        max_same_epoch_refusals: int = DEFAULT_MAX_SAME_EPOCH_REFUSALS,
        clock: Callable[[], float] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        if commit_timeout_s <= 0.0:
            raise ValueError("commit_timeout_s must be > 0")
        if settle_timeout_s <= 0.0:
            raise ValueError("settle_timeout_s must be > 0")
        if max_recovery_attempts < 0:
            raise ValueError("max_recovery_attempts must be >= 0")
        if debounce_normal_s < 0.0:
            raise ValueError("debounce_normal_s must be >= 0")
        if debounce_transition_s < 0.0:
            raise ValueError("debounce_transition_s must be >= 0")
        if max_same_epoch_refusals < 1:
            raise ValueError("max_same_epoch_refusals must be >= 1")
        self.commit_timeout_s = float(commit_timeout_s)
        self.settle_timeout_s = float(settle_timeout_s)
        self.max_recovery_attempts = int(max_recovery_attempts)
        self.debounce_normal_s = float(debounce_normal_s)
        # Blind-boundary debounce is capped at 80ms (default 60ms) so a
        # SkipBlind/SelectBlind settle check can never reintroduce a long
        # transition stall.  Legacy constructor arg remains accepted.
        self.debounce_transition_s = min(
            float(debounce_transition_s), MAX_BLIND_BOUNDARY_DEBOUNCE_S
        )
        self.max_same_epoch_refusals = int(max_same_epoch_refusals)
        self._clock: Callable[[], float] = clock or time.monotonic
        self._log = log

        self.state: BarrierState = BarrierState.IDLE_READY
        self.action_seq: int = 0
        self.anchor: BarrierAnchor | None = None
        self.recovery_attempts: int = 0
        self.last_diagnostic: str | None = None
        self._settle_started_at: float | None = None
        self.pre_dispatch_hold_reason: str | None = None
        self.pre_dispatch_hold_started_at: float | None = None
        self.pre_dispatch_hold_wait_count: int = 0
        self._pre_dispatch_last_log_at: float | None = None
        self._ready_since: float | None = None
        self._ready_key: tuple[int | None, str | None, str | None, str | None] | None = None
        self._pending_transition_kind: str | None = None
        self._refusal_key: tuple[int | None, str | None, str | None] | None = None
        self._same_epoch_refusals: int = 0
        self.last_timing: dict[str, Any] = {}
        self._last_commit_ms: float | None = None
        self._last_pre_dispatch_hold_ms: float = 0.0
        self._last_debounce_sleep_ms: float = 0.0
        # Pause/overlay hold clock: effective time freezes while held so
        # commit/settle timeouts do not advance and resume continues cleanly.
        self._hold_clock_active: bool = False
        self._hold_started_at: float | None = None
        self._hold_offset_s: float = 0.0
        self._external_pause_active: bool = False
        self._external_pause_started_at: float | None = None

    @property
    def is_ready(self) -> bool:
        return self.state is BarrierState.IDLE_READY

    @property
    def is_blocking(self) -> bool:
        return self.state is not BarrierState.IDLE_READY

    @property
    def same_epoch_refusals(self) -> int:
        return self._same_epoch_refusals

    @property
    def hold_clock_active(self) -> bool:
        """True while an overlay/settings pause hold freezes barrier clocks."""
        return self._hold_clock_active

    @property
    def hold_offset_s(self) -> float:
        """Total held duration excluded from barrier timer progression."""
        return self._hold_offset_s

    def _apply_hold(
        self,
        info: dict[str, Any],
        raw_now: float,
        *,
        has_meta: bool,
    ) -> tuple[float, bool]:
        """Freeze/advance the barrier clock around overlay/settings holds."""
        held_now = _overlay_block_reason(info) is not None
        if held_now:
            if not self._hold_clock_active:
                self._hold_clock_active = True
                self._hold_started_at = raw_now
            started = self._hold_started_at
            if started is None:
                started = raw_now
                self._hold_started_at = raw_now
            return max(0.0, float(started) - self._hold_offset_s), True
        if self._hold_clock_active:
            started = self._hold_started_at if self._hold_started_at is not None else raw_now
            if not has_meta:
                # Metadata-less fallback during a hold stays conservatively
                # frozen until an explicit fresh exporter state clears it.
                return max(0.0, float(started) - self._hold_offset_s), True
            self._hold_offset_s += max(0.0, raw_now - float(started))
            self._hold_clock_active = False
            self._hold_started_at = None
            return max(0.0, raw_now - self._hold_offset_s), False
        return max(0.0, raw_now - self._hold_offset_s), False

    @staticmethod
    def _has_hold_metadata(info: dict[str, Any]) -> bool:
        return (
            info.get("overlay_open") is not None
            or info.get("settings_paused") is not None
        )

    def set_external_pause_hold(self, active: bool, *, now: float | None = None) -> None:
        """Pause/resume barrier clocks for agent-level F8 HUD pause.

        Kept separate from exporter overlay/settings hold state so a no-op
        resume call cannot release a metadata-driven hold.
        """
        raw_now = float(self._clock() if now is None else now)
        if active:
            if not self._external_pause_active:
                self._external_pause_active = True
                self._external_pause_started_at = raw_now
            return
        if not self._external_pause_active:
            return
        started = (
            self._external_pause_started_at
            if self._external_pause_started_at is not None
            else raw_now
        )
        self._external_pause_active = False
        self._external_pause_started_at = None
        if not self._hold_clock_active:
            self._hold_offset_s += max(0.0, raw_now - float(started))
        # If a metadata hold is currently active, its own release will include
        # the overlapping external pause duration without double counting.

    def pre_dispatch_block_reason(
        self,
        action_kind: str | None,
        obs: Mapping[str, Any] | None,
        fsd_meta: Mapping[str, Any] | None = None,
        *,
        source: str = "exporter",
    ) -> str | None:
        """Return a structural reason to hold dispatch, or ``None`` if ready.

        Public-state-only: unifies structural readiness across all actions and
        ``has_exporter_meta=False`` snapshots. ``SelectBlind``/``SkipBlind``
        additionally require a materialized ``blind_on_deck`` on
        ``blind_select`` even when exporter metadata is absent.
        """
        info = _extract_observation(obs, fsd_meta, source=source)
        reason = _structural_block_reason(info, action_kind=action_kind)
        if reason is not None:
            return reason
        return _overlay_block_reason(info)

    def _required_debounce_s(self, action_kind: str | None = None) -> float:
        """Return readiness debounce for *action_kind* (speed-first scope).

        Only blind-boundary actions (``SelectBlind`` / ``SkipBlind``) require a
        bounded continuous-readiness debounce (<= 80ms, default 60ms).
        General actions always report 0ms regardless of ``new_run`` or other
        transition notifications, preserving async casino-tempo dispatch.
        """
        if str(action_kind or "") in BLIND_BOUNDARY_ACTION_KINDS:
            return self.debounce_transition_s
        return 0.0

    def pre_dispatch_debounce_remaining_s(
        self,
        obs: Mapping[str, Any] | None,
        fsd_meta: Mapping[str, Any] | None = None,
        *,
        source: str = "exporter",
        action_kind: str | None = None,
        now: float | None = None,
    ) -> float:
        """Return remaining continuous-readiness debounce seconds (0.0 if ready).

        General actions always return ``0.0``; blind-boundary actions return at
        most ``MAX_BLIND_BOUNDARY_DEBOUNCE_S`` (80ms).
        """
        if self.state is not BarrierState.IDLE_READY:
            return 0.0
        if str(action_kind or "") not in BLIND_BOUNDARY_ACTION_KINDS:
            return 0.0
        raw_now = float(self._clock() if now is None else now)
        info = _extract_observation(obs, fsd_meta, source=source)
        t_now, _held = self._apply_hold(
            info, raw_now, has_meta=self._has_hold_metadata(info)
        )
        if _structural_block_reason(info, action_kind=action_kind) is not None:
            return 0.0
        if source == "balatrobot" or not info["has_exporter_meta"]:
            if _held:
                return self.debounce_transition_s
            return 0.0
        ready_key = (
            info["state_epoch"],
            info["phase"],
            info["blind_on_deck"],
            info["blind_status_on_deck"],
        )
        if self._ready_key != ready_key or self._ready_since is None:
            self._ready_key = ready_key
            self._ready_since = t_now
        required_s = self._required_debounce_s(action_kind)
        remaining = required_s - (t_now - self._ready_since)
        return max(0.0, remaining) if remaining > _FLOAT_EPS_S else 0.0

    def note_pre_dispatch_block(
        self,
        reason: str,
        obs: Mapping[str, Any] | None,
        fsd_meta: Mapping[str, Any] | None = None,
        *,
        source: str = "exporter",
        now: float | None = None,
    ) -> float:
        """Record one held pre-dispatch poll and return hold elapsed seconds.

        Emits a rate-limited action-barrier diagnostic while held; the caller
        remains responsible for the bounded wait/resync policy.
        """
        t_now = float(self._clock() if now is None else now)
        if self.pre_dispatch_hold_started_at is None:
            self.pre_dispatch_hold_started_at = t_now
            self.pre_dispatch_hold_wait_count = 0
        self.pre_dispatch_hold_reason = str(reason)
        self.pre_dispatch_hold_wait_count += 1
        if (
            self._pre_dispatch_last_log_at is None
            or (t_now - self._pre_dispatch_last_log_at)
            >= PRE_DISPATCH_DIAG_INTERVAL_S
        ):
            self._emit_diagnostic(
                obs,
                fsd_meta,
                source=source,
                now=t_now,
                reason=f"pre_dispatch_hold:{reason}",
            )
            self._pre_dispatch_last_log_at = t_now
        held_s = max(0.0, t_now - self.pre_dispatch_hold_started_at)
        self._last_pre_dispatch_hold_ms = held_s * 1000.0
        return held_s

    def record_debounce_sleep(self, sleep_ms: float) -> None:
        """Record bounded pre-dispatch debounce sleep duration for the next action."""
        if sleep_ms > 0.0:
            self._last_debounce_sleep_ms += float(sleep_ms)

    def clear_pre_dispatch_hold(self) -> None:
        self.pre_dispatch_hold_reason = None
        self.pre_dispatch_hold_started_at = None
        self.pre_dispatch_hold_wait_count = 0
        self._pre_dispatch_last_log_at = None

    @property
    def pre_dispatch_hold_elapsed_s(self) -> float:
        if self.pre_dispatch_hold_started_at is None:
            return 0.0
        return max(0.0, float(self._clock()) - self.pre_dispatch_hold_started_at)

    def begin_dispatch(
        self,
        action_kind: str,
        obs: Mapping[str, Any] | None,
        fsd_meta: Mapping[str, Any] | None = None,
        *,
        now: float | None = None,
    ) -> BarrierAnchor:
        if self.state is not BarrierState.IDLE_READY:
            raise RuntimeError(
                f"cannot dispatch {action_kind!r} while barrier is {self.state.value}"
            )
        raw_now = float(self._clock() if now is None else now)
        info = _extract_observation(obs, fsd_meta)
        t_now, _held = self._apply_hold(
            info, raw_now, has_meta=self._has_hold_metadata(info)
        )
        pre_hold_ms = self._last_pre_dispatch_hold_ms
        debounce_ms = self._last_debounce_sleep_ms
        self._last_pre_dispatch_hold_ms = 0.0
        self._last_debounce_sleep_ms = 0.0
        self._last_commit_ms = None
        self.clear_pre_dispatch_hold()
        self.action_seq += 1
        kind_str = str(action_kind or "")
        anchor = BarrierAnchor(
            action_seq=self.action_seq,
            action_kind=kind_str,
            started_at=t_now,
            pre_phase=info["phase"],
            pre_state_epoch=info["state_epoch"],
            pre_ante=info["ante"],
            pre_round=info["round"],
            pre_blind_on_deck=info["blind_on_deck"],
            pre_skips=info["skips"] if info["skips"] is not None else 0,
            pre_dollars=info["dollars"],
            pre_hands_left=info["hands_left"],
            pre_discards_left=info["discards_left"],
            pre_shop_fp=info["shop_fp"],
            pre_joker_n=info["joker_n"],
            pre_consumable_n=info["consumable_n"],
            pre_pack_choices=info["pack_choices"],
            pre_state_fp=info["state_fp"],
            pre_pack_fp=info["pack_fp"],
            pre_hand_cards_n=info["hand_cards_n"],
            pre_deck_remaining=info["deck_remaining"],
        )
        self.anchor = anchor
        self.recovery_attempts = 0
        self._settle_started_at = None
        self.last_timing = {
            "action_seq": int(self.action_seq),
            "action_kind": kind_str,
            "is_blind_boundary": kind_str in BLIND_BOUNDARY_ACTION_KINDS,
            "pre_dispatch_hold_ms": round(max(0.0, float(pre_hold_ms)), 3),
            "debounce_sleep_ms": round(max(0.0, float(debounce_ms)), 3),
            "commit_ms": None,
            "settle_ms": None,
            "total_tempo_ms": None,
        }
        self.state = BarrierState.DISPATCHING
        return anchor

    def mark_dispatched(self, *, now: float | None = None) -> None:
        if self.state is not BarrierState.DISPATCHING:
            raise RuntimeError(
                f"mark_dispatched called from invalid state {self.state.value}"
            )
        raw_now = float(self._clock() if now is None else now)
        t_now = max(0.0, raw_now - self._hold_offset_s)
        if self.anchor is not None:
            self.anchor = replace(self.anchor, started_at=t_now)
        self.reset_readiness()
        self.reset_refusals()
        self.state = BarrierState.AWAITING_COMMIT

    def abort_dispatch(self, *, reason: str | None = None) -> None:
        """Clear an aborted/refused dispatch back to IDLE_READY."""
        _ = reason
        self.anchor = None
        self.recovery_attempts = 0
        self._settle_started_at = None
        self._last_commit_ms = None
        self._last_pre_dispatch_hold_ms = 0.0
        self._last_debounce_sleep_ms = 0.0
        self.clear_pre_dispatch_hold()
        self.state = BarrierState.IDLE_READY

    def reset_readiness(self) -> None:
        """Clear the continuous-readiness debounce timer and state key."""
        self._ready_since = None
        self._ready_key = None

    def reset_refusals(self) -> None:
        """Clear consecutive same-epoch RPC refusal tracking."""
        self._refusal_key = None
        self._same_epoch_refusals = 0

    def notify_transition_start(
        self, kind: str = "new_run", *, now: float | None = None
    ) -> None:
        """Mark a run/transition reset for blind-boundary readiness debounce.

        Only blind-boundary actions (``SelectBlind`` / ``SkipBlind``) observe
        this reset; normal actions remain at 0ms artificial debounce.
        """
        _ = now
        self.abort_dispatch(reason=f"transition:{kind}")
        self.reset_refusals()
        self.reset_readiness()
        self._pending_transition_kind = str(kind or "new_run")

    def force_reset(self) -> None:
        """Hard reset on new run / terminal game_over."""
        self.abort_dispatch()
        self.reset_readiness()
        self.reset_refusals()
        self._pending_transition_kind = None

    def check_pre_dispatch(
        self,
        obs: Mapping[str, Any] | None,
        fsd_meta: Mapping[str, Any] | None = None,
        *,
        source: str = "exporter",
        action_kind: str | None = None,
        now: float | None = None,
    ) -> bool:
        """Enforce structural readiness and bounded debounce before RPC dispatch.

        General actions pass immediately (0ms debounce) on a structurally ready
        exporter snapshot, even immediately after ``auto_restart`` /
        ``notify_transition_start("new_run")`` or a ``state_epoch`` change.
        Only blind-boundary actions (``SelectBlind`` / ``SkipBlind``) require
        the bounded continuous-readiness window (<= 80ms, default 60ms) plus
        the ``blind_on_deck`` / ``blind_select_ready`` structural guards. When
        ``source == "balatrobot"`` (no exporter ``fsd_meta``), debounce is
        bypassed (0 ms) for backward compatibility with RPC-only mode and
        static RPC mocks.
        """
        if self.state is not BarrierState.IDLE_READY:
            return False
        raw_now = float(self._clock() if now is None else now)
        info = _extract_observation(obs, fsd_meta, source=source)
        t_now, held = self._apply_hold(
            info, raw_now, has_meta=self._has_hold_metadata(info)
        )

        if _structural_block_reason(info, action_kind=action_kind) is not None:
            self.reset_readiness()
            return False

        if source == "balatrobot" or not info["has_exporter_meta"]:
            if held or _overlay_block_reason(info) is not None:
                return False
            if str(action_kind or "") in BLIND_BOUNDARY_ACTION_KINDS:
                self._pending_transition_kind = None
            return True

        ready_key = (
            info["state_epoch"],
            info["phase"],
            info["blind_on_deck"],
            info["blind_status_on_deck"],
        )
        if self._ready_key != ready_key or self._ready_since is None:
            self._ready_key = ready_key
            self._ready_since = t_now

        # Overlay/settings hold: keep readiness anchor as-is (no reset), block
        # dispatch until the transient UI closes; resume resumes immediately.
        if held or _overlay_block_reason(info) is not None:
            return False

        required_s = self._required_debounce_s(action_kind)
        if (t_now - self._ready_since) + _FLOAT_EPS_S < required_s:
            return False

        if str(action_kind or "") in BLIND_BOUNDARY_ACTION_KINDS:
            self._pending_transition_kind = None
        return True

    def record_refusal(
        self,
        obs: Mapping[str, Any] | None,
        fsd_meta: Mapping[str, Any] | None = None,
        *,
        source: str = "exporter",
        action_kind: str | None = None,
        reason: str | None = None,
        now: float | None = None,
    ) -> bool:
        """Track consecutive RPC refusals on ``(state_epoch, phase, blind_on_deck)``.

        Returns ``True`` when ``max_same_epoch_refusals`` is reached and the
        circuit breaker trips (emitting a diagnostic line and resetting the
        debounce timer and refusal counter).
        """
        t_now = float(self._clock() if now is None else now)
        info = _extract_observation(obs, fsd_meta, source=source)
        key = (info["state_epoch"], info["phase"], info["blind_on_deck"])
        if key == self._refusal_key:
            self._same_epoch_refusals += 1
        else:
            self._refusal_key = key
            self._same_epoch_refusals = 1
        if self._same_epoch_refusals >= self.max_same_epoch_refusals:
            tripped_count = self._same_epoch_refusals
            self.reset_refusals()
            self.reset_readiness()
            trip_reason = (
                "refusal_circuit_breaker_tripped"
                f"(count={tripped_count},action={action_kind or 'unknown'})"
            )
            if reason:
                trip_reason = f"{trip_reason}:{reason}"
            self._emit_diagnostic(
                obs, fsd_meta, source=source, now=t_now, reason=trip_reason
            )
            return True
        return False

    def format_diagnostic(
        self,
        obs: Mapping[str, Any] | None = None,
        fsd_meta: Mapping[str, Any] | None = None,
        *,
        source: str = "exporter",
        now: float | None = None,
        reason: str | None = None,
    ) -> str:
        t_now = float(self._clock() if now is None else now)
        info = _extract_observation(obs, fsd_meta, source=source)
        anchor = self.anchor
        elapsed_ms = (
            round(max(0.0, (t_now - anchor.started_at) * 1000.0), 1)
            if anchor is not None
            else 0.0
        )
        parts = [
            f"action_seq={anchor.action_seq if anchor is not None else self.action_seq}",
            f"last_action={anchor.action_kind if anchor is not None else 'none'}",
            f"barrier_state={self.state.value}",
            f"pre_state_epoch={anchor.pre_state_epoch if anchor is not None else None}",
            f"state_epoch={info['state_epoch']}",
            f"phase={info['phase']}",
            f"blind_on_deck={info['blind_on_deck']}",
            f"blind_select_ready={info['blind_select_ready']}",
            f"controller_locked={info['controller_locked']}",
            f"state_complete={info['state_complete']}",
            f"phase_ready={info['phase_ready']}",
            f"queue_summary={json.dumps(info['queue_summary'], sort_keys=True)}",
            f"elapsed_ms={elapsed_ms}",
        ]
        if reason:
            parts.append(f"reason={reason}")
        return "[action-barrier] " + " ".join(parts)

    def _emit_diagnostic(
        self,
        obs: Mapping[str, Any] | None,
        fsd_meta: Mapping[str, Any] | None,
        *,
        source: str,
        now: float,
        reason: str,
    ) -> str:
        line = self.format_diagnostic(
            obs, fsd_meta, source=source, now=now, reason=reason
        )
        self.last_diagnostic = line
        if self._log is not None:
            self._log(line)
        return line

    def observe(
        self,
        obs: Mapping[str, Any] | None,
        fsd_meta: Mapping[str, Any] | None = None,
        *,
        source: str = "exporter",
        now: float | None = None,
    ) -> BarrierState:
        raw_now = float(self._clock() if now is None else now)
        if self.state is BarrierState.DISPATCHING:
            info = _extract_observation(obs, fsd_meta, source=source)
            if _overlay_block_reason(info) is not None or self._hold_clock_active:
                self._apply_hold(
                    info, raw_now, has_meta=self._has_hold_metadata(info)
                )
            return self.state
        info = _extract_observation(obs, fsd_meta, source=source)
        t_now, held = self._apply_hold(
            info, raw_now, has_meta=self._has_hold_metadata(info)
        )
        if self.state is BarrierState.IDLE_READY:
            if source != "balatrobot" and info["has_exporter_meta"]:
                if _structural_block_reason(info) is not None:
                    self.reset_readiness()
                else:
                    ready_key = (
                        info["state_epoch"],
                        info["phase"],
                        info["blind_on_deck"],
                        info["blind_status_on_deck"],
                    )
                    if self._ready_key != ready_key or self._ready_since is None:
                        self._ready_key = ready_key
                        self._ready_since = t_now
            return self.state
        anchor = self.anchor
        if anchor is None:
            self.state = BarrierState.IDLE_READY
            return self.state

        if held:
            # Freeze every timeout/promotion path while overlay/settings hold
            # is active; state and anchor remain untouched for clean resume.
            return self.state

        if self.state is BarrierState.RECOVERING:
            if _settle_satisfied(anchor, info):
                self.anchor = None
                self.recovery_attempts = 0
                self._settle_started_at = None
                self.reset_readiness()
                self.state = BarrierState.IDLE_READY
            return self.state

        if self.state is BarrierState.AWAITING_COMMIT:
            if (t_now - anchor.started_at) >= self.commit_timeout_s:
                if self.last_timing:
                    elapsed_ms = max(0.0, (t_now - anchor.started_at) * 1000.0)
                    self.last_timing["commit_ms"] = round(elapsed_ms, 3)
                    self.last_timing["total_tempo_ms"] = round(elapsed_ms, 3)
                self.state = BarrierState.RECOVERING
                self._emit_diagnostic(
                    obs, fsd_meta, source=source, now=t_now, reason="commit_timeout"
                )
                return self.state

            # An absent observation (missed poll) only advances the timeout
            # watchdog; it must never satisfy commit or settle.
            if obs is None and fsd_meta is None:
                return self.state

            # Stale snapshot rejection: same or older state_epoch with no
            # structural phase/blind/skips change cannot satisfy commit.
            if (
                info["state_epoch"] is not None
                and anchor.pre_state_epoch is not None
                and info["state_epoch"] <= anchor.pre_state_epoch
            ):
                structural_change = (
                    (
                        info["phase"] is not None
                        and anchor.pre_phase is not None
                        and info["phase"] != anchor.pre_phase
                    )
                    or (
                        info["blind_on_deck"] is not None
                        and anchor.pre_blind_on_deck is not None
                        and info["blind_on_deck"] != anchor.pre_blind_on_deck
                    )
                    or (info["skips"] is not None and info["skips"] > anchor.pre_skips)
                )
                if not structural_change:
                    return self.state

            if not _commit_satisfied(anchor, info):
                return self.state

            self._last_commit_ms = max(0.0, (t_now - anchor.started_at) * 1000.0)
            if self.last_timing:
                self.last_timing["commit_ms"] = round(self._last_commit_ms, 3)
            self.state = BarrierState.AWAITING_SETTLE
            self._settle_started_at = t_now

        if self.state is BarrierState.AWAITING_SETTLE:
            settle_start = (
                self._settle_started_at
                if self._settle_started_at is not None
                else anchor.started_at
            )
            if obs is None and fsd_meta is None:
                if (t_now - settle_start) >= self.settle_timeout_s:
                    if self.last_timing:
                        settle_ms = max(0.0, (t_now - settle_start) * 1000.0)
                        total_tempo_ms = max(0.0, (t_now - anchor.started_at) * 1000.0)
                        self.last_timing["settle_ms"] = round(settle_ms, 3)
                        self.last_timing["total_tempo_ms"] = round(total_tempo_ms, 3)
                    self.state = BarrierState.RECOVERING
                    self._emit_diagnostic(
                        obs, fsd_meta, source=source, now=t_now, reason="settle_timeout"
                    )
                return self.state
            if _settle_satisfied(anchor, info):
                settle_ms = max(0.0, (t_now - settle_start) * 1000.0)
                total_tempo_ms = max(0.0, (t_now - anchor.started_at) * 1000.0)
                if self.last_timing:
                    self.last_timing["settle_ms"] = round(settle_ms, 3)
                    self.last_timing["total_tempo_ms"] = round(total_tempo_ms, 3)
                self.anchor = None
                self.recovery_attempts = 0
                self._settle_started_at = None
                self.reset_readiness()
                self.state = BarrierState.IDLE_READY
                return self.state
            if (t_now - settle_start) >= self.settle_timeout_s:
                if self.last_timing:
                    settle_ms = max(0.0, (t_now - settle_start) * 1000.0)
                    total_tempo_ms = max(0.0, (t_now - anchor.started_at) * 1000.0)
                    self.last_timing["settle_ms"] = round(settle_ms, 3)
                    self.last_timing["total_tempo_ms"] = round(total_tempo_ms, 3)
                self.state = BarrierState.RECOVERING
                self._emit_diagnostic(
                    obs, fsd_meta, source=source, now=t_now, reason="settle_timeout"
                )
            return self.state

        return self.state

    def begin_recovery_attempt(
        self,
        obs: Mapping[str, Any] | None = None,
        fsd_meta: Mapping[str, Any] | None = None,
        *,
        source: str = "exporter",
        now: float | None = None,
    ) -> bool:
        """Record one bounded recovery attempt; returns False when exhausted."""
        t_now = float(self._clock() if now is None else now)
        self.recovery_attempts += 1
        self._emit_diagnostic(
            obs,
            fsd_meta,
            source=source,
            now=t_now,
            reason=f"recovery_attempt_{self.recovery_attempts}",
        )
        return self.recovery_attempts <= self.max_recovery_attempts
