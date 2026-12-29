"""Bridge action-mask ↔ BalatroBot RPC translator contract tests.

Covers the 6 phases × 17 pointer action types = 102-cell matrix across the raw
BalatroBot gamestate adapter, the exporter PlayerView adapter, and the RPC
translator, plus focused round-trip tests for the previously broken actions
(RerollBoss, BuyAndUse, Aura, sell/use phase gates, free rerolls, SkipPack,
Negative full-slot buy/pick).

The live adapters intentionally expose the *BalatroBot-RPC-legal* subset of the
Rust vanilla `pointer.rs` mask.  Vendor-verified structural limits (read-only):
`third_party/balatrobot/v1.5.2/balatrobot.lua`, `src/lua/endpoints/*.lua`, and
`src/lua/utils/openrpc.json` have no `RerollBoss` endpoint, `sell`/`use` require
`SELECTING_HAND`/`SHOP`, `use` cannot target Aura (no `max_highlighted`), and
`buy`/`pack` have no Negative full-slot exception.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import unittest
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.balatrobot_adapter import (
    ActionTranslator,
    IllegalActionError,
    StateTranslator,
    UnsupportedActionError,
    can_reroll_boss_public,
    pack_skip_legal,
)
from balatro_fsd.bridge.player_view_adapter import (
    PlayerViewAdapter,
    validate_player_view,
)
from balatro_fsd.card_targets import build_pointer_card_metadata

REPO = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO / "tests" / "fixtures"
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None

from tests.unit.test_balatrobot_adapter import (  # noqa: E402
    _base_gamestate,
    _bcard,
    _blinds,
    _consumable_pluto,
    _hand_cards_from_fixture,
    _joker_blueprint,
)

PHASES = (
    "blind_select",
    "selecting_hand",
    "round_eval",
    "shop",
    "pack_opening",
    "game_over",
)
ACTION_TYPES = (
    "select_blind",
    "skip_blind",
    "cash_out",
    "play_subset",
    "discard_subset",
    "buy_shop_item",
    "buy_and_use_shop_item",
    "buy_voucher",
    "buy_pack",
    "reroll_shop",
    "next_round",
    "pick_pack_item",
    "skip_pack",
    "sell_joker",
    "sell_consumable",
    "use_consumable",
    "reroll_boss",
)
assert len(PHASES) * len(ACTION_TYPES) == 102

# Rust `pointer.rs` vanilla legality for the representative rich fixtures below.
VANILLA_RUST_EXPECTED: dict[str, set[str]] = {
    "blind_select": {
        "select_blind",
        "skip_blind",
        "reroll_boss",  # Retcon + $50 + blind_select
        "sell_joker",
        "sell_consumable",
        "use_consumable",  # Pluto is target-less and usable in BlindSelect
    },
    "selecting_hand": {
        "play_subset",
        "discard_subset",
        "sell_joker",
        "sell_consumable",
        "use_consumable",
    },
    "round_eval": {
        "cash_out",
        "sell_joker",
        "sell_consumable",
        "use_consumable",
    },
    "shop": {
        "buy_shop_item",
        "buy_and_use_shop_item",
        "buy_voucher",
        "buy_pack",
        "reroll_shop",
        "next_round",
        "sell_joker",
        "sell_consumable",
        "use_consumable",
    },
    "pack_opening": {
        "pick_pack_item",
        "skip_pack",
        "sell_joker",
        "sell_consumable",
        "use_consumable",
    },
    "game_over": set(),
}

# Vendor-verified RPC structural limits (no live mask→Unsupported/Illegal drop).
GLOBAL_RPC_UNSUPPORTED = frozenset({"reroll_boss"})
PHASE_RPC_UNSUPPORTED: dict[str, frozenset[str]] = {
    "blind_select": frozenset({"sell_joker", "sell_consumable", "use_consumable"}),
    "round_eval": frozenset({"sell_joker", "sell_consumable", "use_consumable"}),
    "pack_opening": frozenset({"sell_joker", "sell_consumable", "use_consumable"}),
}

_VIEW_TEMPLATE = json.loads(
    (FIXTURES_DIR / "player_view" / "player_view_shop.json").read_text(
        encoding="utf-8"
    )
)
_VIEW_CARD_TEMPLATE = _VIEW_TEMPLATE["shop"]["jokers"][0]


def _pv_card(
    key: str,
    *,
    card_id: int,
    rank: str | None = None,
    suit: str | None = None,
    front: str | None = None,
    edition: str | None = None,
    forced: bool = False,
    cost: int = 1,
    eternal: bool = False,
) -> dict[str, Any]:
    card = copy.deepcopy(_VIEW_CARD_TEMPLATE)
    card.update(
        {
            "id": card_id,
            "key": key,
            "rank": rank,
            "suit": suit,
            "front": front,
            "edition": edition,
            "forced": forced,
            "face_down": False,
            "debuff": False,
            "cost": cost,
            "sell_cost": 1,
            "sellable": not eternal,
        }
    )
    card["stickers"]["eternal"] = eternal
    return card


def _pv_view(
    phase: str,
    *,
    hand: list[dict[str, Any]] | None = None,
    jokers: list[dict[str, Any]] | None = None,
    consumables: list[dict[str, Any]] | None = None,
    shop: dict[str, Any] | None = None,
    pack: dict[str, Any] | None = None,
    dollars: int = 50,
    joker_slots: int = 5,
    consumable_slots: int = 2,
    hand_size: int = 8,
    free_rerolls: int = 0,
    used_vouchers: list[str] | None = None,
    boss_rerolled: bool = False,
    blind_on_deck: str = "Small",
) -> dict[str, Any]:
    view = copy.deepcopy(_VIEW_TEMPLATE)
    view["phase"] = phase
    view["hand"] = list(hand or [])
    view["jokers"] = list(jokers or [])
    view["consumables"] = list(consumables or [])
    view["shop"] = shop
    view["pack"] = pack
    view["vouchers"] = list(used_vouchers or [])
    view["game"].update(
        {
            "dollars": dollars,
            "joker_slots": joker_slots,
            "consumable_slots": consumable_slots,
            "hand_size": hand_size,
            "boss_rerolled": boss_rerolled,
            "blind_on_deck": blind_on_deck,
            "last_tarot_planet": None,
        }
    )
    view["current_round"].update(
        {
            "hands_left": 4,
            "discards_left": 4,
            "reroll_cost": 5,
            "free_rerolls": free_rerolls,
        }
    )
    view["blinds"]["Small"].update({"key": "bl_small", "state": "Select", "tag": None})
    view["blinds"]["Big"].update({"key": "bl_big", "state": "Upcoming", "tag": None})
    view["blinds"]["Boss"].update({"key": "bl_goad", "state": "Upcoming", "tag": None})
    return view


def _raw_hand() -> list[dict[str, Any]]:
    return _hand_cards_from_fixture()[:2]


def _raw_state(phase: str) -> dict[str, Any]:
    state = {
        "blind_select": "BLIND_SELECT",
        "selecting_hand": "SELECTING_HAND",
        "round_eval": "ROUND_EVAL",
        "shop": "SHOP",
        "pack_opening": "SMODS_BOOSTER_OPENED",
        "game_over": "GAME_OVER",
    }[phase]
    hand = _raw_hand() if phase in ("selecting_hand", "pack_opening") else []
    shop = (
        [_joker_blueprint(sort_id=301), _consumable_pluto(sort_id=302)]
        if phase == "shop"
        else None
    )
    voucher = (
        [
            _bcard(
                "v_hone",
                sort_id=303,
                set_name="VOUCHER",
                label="Hone",
                cost={"sell": 2, "buy": 10},
            )
        ]
        if phase == "shop"
        else None
    )
    booster = (
        [
            _bcard(
                "p_arcana_normal_1",
                sort_id=304,
                set_name="BOOSTER",
                label="Arcana Pack",
                cost={"sell": 2, "buy": 4},
            )
        ]
        if phase == "shop"
        else None
    )
    pack = (
        [_joker_blueprint(sort_id=305)]
        if phase == "pack_opening"
        else None
    )
    return _base_gamestate(
        state=state,
        hand=hand,
        jokers=[_joker_blueprint()],
        consumables=[_consumable_pluto()],
        shop=shop,
        vouchers=voucher,
        packs=booster,
        pack=pack,
        blinds=_blinds(small_status="SELECT") if phase == "blind_select" else None,
        money=50,
        used_vouchers={"v_retcon": ""} if phase == "blind_select" else None,
    )


def _pv_state(phase: str) -> dict[str, Any]:
    hand = (
        [
            _pv_card("c_base", card_id=1, rank="Ace", suit="Hearts", front="H_A"),
            _pv_card("c_base", card_id=2, rank="King", suit="Hearts", front="H_K"),
        ]
        if phase in ("selecting_hand", "pack_opening")
        else []
    )
    shop = (
        {
            "jokers": [
                _pv_card("j_joker", card_id=301, cost=3),
                _pv_card("c_pluto", card_id=302, cost=3),
            ],
            "vouchers": [_pv_card("v_hone", card_id=303, cost=10)],
            "boosters": [_pv_card("p_arcana_normal_1", card_id=304, cost=4)],
        }
        if phase == "shop"
        else None
    )
    pack = (
        {
            "kind": "Buffoon",
            "choices_remaining": 1,
            "cards": [_pv_card("j_joker", card_id=305)],
        }
        if phase == "pack_opening"
        else None
    )
    view = _pv_view(
        phase,
        hand=hand,
        jokers=[_pv_card("j_joker", card_id=10)],
        consumables=[_pv_card("c_pluto", card_id=20)],
        shop=shop,
        pack=pack,
        dollars=50,
        used_vouchers=["v_retcon"] if phase == "blind_select" else [],
    )
    assert validate_player_view(view) == []
    return view


def _mask_allows(name: str, mask: dict[str, Any]) -> bool:
    if name == "select_blind":
        return bool(mask.get("can_select_blind"))
    if name == "skip_blind":
        return bool(mask.get("can_skip_blind"))
    if name == "cash_out":
        return bool(mask.get("can_cash_out"))
    if name == "play_subset":
        return bool(mask.get("can_play_hand"))
    if name == "discard_subset":
        return bool(mask.get("can_discard"))
    if name == "buy_shop_item":
        return bool(mask.get("buyable_shop_indices"))
    if name == "buy_and_use_shop_item":
        return bool(mask.get("buy_and_use_choices"))
    if name == "buy_voucher":
        return bool(mask.get("redeemable_voucher_indices"))
    if name == "buy_pack":
        return bool(mask.get("openable_booster_indices"))
    if name == "reroll_shop":
        return bool(mask.get("can_reroll"))
    if name == "next_round":
        return bool(mask.get("can_next_round"))
    if name == "pick_pack_item":
        return bool(mask.get("pickable_pack_indices"))
    if name == "skip_pack":
        return bool(mask.get("can_skip_pack"))
    if name == "sell_joker":
        return bool(mask.get("sellable_joker_indices"))
    if name == "sell_consumable":
        return bool(mask.get("sellable_consumable_indices"))
    if name == "use_consumable":
        return bool(
            mask.get("usable_consumable_choices")
            or mask.get("usable_consumable_indices")
        )
    if name == "reroll_boss":
        return bool(mask.get("can_reroll_boss"))
    raise AssertionError(name)


def _representative_action(
    name: str, snapshot: dict[str, Any], mask: dict[str, Any]
) -> list[Any]:
    if name == "select_blind":
        return ["SelectBlind"]
    if name == "skip_blind":
        return ["SkipBlind"]
    if name == "cash_out":
        return ["CashOut"]
    if name == "play_subset":
        return ["PlayHand", [0]]
    if name == "discard_subset":
        return ["Discard", [0]]
    if name == "buy_shop_item":
        idx = (mask.get("buyable_shop_indices") or [0])[0]
        return ["BuyCard", int(idx)]
    if name == "buy_and_use_shop_item":
        choices = mask.get("buy_and_use_choices") or [{"index": 0}]
        idx = int(choices[0]["index"])
        return ["BuyAndUse", idx, None]
    if name == "buy_voucher":
        idx = (mask.get("redeemable_voucher_indices") or [0])[0]
        return ["RedeemVoucher", int(idx)]
    if name == "buy_pack":
        idx = (mask.get("openable_booster_indices") or [0])[0]
        return ["OpenBooster", int(idx)]
    if name == "reroll_shop":
        return ["Reroll"]
    if name == "next_round":
        return ["NextRound"]
    if name == "pick_pack_item":
        idx = (mask.get("pickable_pack_indices") or [0])[0]
        return ["PickPackCard", int(idx), None]
    if name == "skip_pack":
        return ["SkipPack"]
    if name == "sell_joker":
        idx = (mask.get("sellable_joker_indices") or [0])[0]
        return ["SellCard", "jokers", int(idx)]
    if name == "sell_consumable":
        idx = (mask.get("sellable_consumable_indices") or [0])[0]
        return ["SellCard", "consumables", int(idx)]
    if name == "use_consumable":
        choices = mask.get("usable_consumable_choices") or [{"index": 0}]
        idx = int(choices[0]["index"])
        return ["UseConsumable", idx, None]
    if name == "reroll_boss":
        return ["RerollBoss"]
    raise AssertionError(name)


def _expected_live(phase: str) -> set[str]:
    return {
        action
        for action in VANILLA_RUST_EXPECTED[phase]
        if action not in GLOBAL_RPC_UNSUPPORTED
        and action not in PHASE_RPC_UNSUPPORTED.get(phase, frozenset())
    }


class ActionMaskRpcMatrixContractTest(unittest.TestCase):
    def test_six_phases_by_seventeen_actions_matrix_zero_mismatch(self) -> None:
        mismatches: list[str] = []
        cells = 0
        translator_cells = 0
        raw_translator = ActionTranslator()
        pv_translator = ActionTranslator()
        for phase in PHASES:
            raw_snapshot, raw_mask = StateTranslator().translate(_raw_state(phase))
            pv_snapshot, pv_mask = PlayerViewAdapter().translate(_pv_state(phase))
            expected = _expected_live(phase)
            for action_type in ACTION_TYPES:
                cells += 1
                raw_legal = _mask_allows(action_type, raw_mask)
                pv_legal = _mask_allows(action_type, pv_mask)
                expected_legal = action_type in expected
                label = f"{phase}/{action_type}"
                if raw_legal != pv_legal:
                    mismatches.append(
                        f"{label}: raw mask={raw_legal} != exporter mask={pv_legal}"
                    )
                if raw_legal != expected_legal:
                    mismatches.append(
                        f"{label}: live mask={raw_legal} != expected={expected_legal}"
                    )
                # Every cell also pins translator outcome consistency.
                translator_cells += 1
                for adapter_label, snapshot, mask, translator in (
                    ("raw", raw_snapshot, raw_mask, raw_translator),
                    ("exporter", pv_snapshot, pv_mask, pv_translator),
                ):
                    action = _representative_action(action_type, snapshot, mask)
                    if not expected_legal:
                        try:
                            translator.translate(action, snapshot=snapshot, mask=mask)
                        except IllegalActionError:
                            pass
                        except UnsupportedActionError as exc:
                            mismatches.append(
                                f"{label}/{adapter_label}: mask-illegal action raised "
                                f"Unsupported instead of Illegal: {exc}"
                            )
                        except Exception as exc:  # noqa: BLE001
                            mismatches.append(
                                f"{label}/{adapter_label}: unexpected "
                                f"{type(exc).__name__}: {exc}"
                            )
                        else:
                            mismatches.append(
                                f"{label}/{adapter_label}: translator accepted "
                                "mask-illegal action"
                            )
                    else:
                        try:
                            commands = translator.translate(
                                action, snapshot=snapshot, mask=mask
                            )
                        except Exception as exc:  # noqa: BLE001
                            mismatches.append(
                                f"{label}/{adapter_label}: mask-legal action rejected: "
                                f"{type(exc).__name__}: {exc}"
                            )
                        else:
                            if not commands:
                                mismatches.append(
                                    f"{label}/{adapter_label}: empty command list"
                                )
        self.assertEqual(cells, 102)
        self.assertEqual(translator_cells, 102)
        self.assertEqual(mismatches, [], "\n".join(mismatches))

    def test_structural_rpc_limitations_are_explicit_and_consistent(self) -> None:
        # 10 vendor-RPC structural limitation cells (vanilla Rust legal, BalatroBot RPC
        # impossible): blind_select {RerollBoss, SellJoker, SellConsumable, UseConsumable},
        # round_eval {SellJoker, SellConsumable, UseConsumable}, pack_opening
        # {SellJoker, SellConsumable, UseConsumable}.
        differences: set[tuple[str, str]] = set()
        for phase in PHASES:
            vanilla = VANILLA_RUST_EXPECTED[phase]
            live = _expected_live(phase)
            for action in vanilla - live:
                differences.add((phase, action))
        self.assertEqual(
            differences,
            {
                ("blind_select", "reroll_boss"),
                ("blind_select", "sell_joker"),
                ("blind_select", "sell_consumable"),
                ("blind_select", "use_consumable"),
                ("round_eval", "sell_joker"),
                ("round_eval", "sell_consumable"),
                ("round_eval", "use_consumable"),
                ("pack_opening", "sell_joker"),
                ("pack_opening", "sell_consumable"),
                ("pack_opening", "use_consumable"),
            },
        )
        # The live masks never claim these vendor-impossible actions.
        for phase in ("blind_select", "round_eval", "pack_opening"):
            _raw_snapshot, raw_mask = StateTranslator().translate(_raw_state(phase))
            _pv_snapshot, pv_mask = PlayerViewAdapter().translate(_pv_state(phase))
            self.assertFalse(raw_mask["sellable_joker_indices"])
            self.assertFalse(raw_mask["sellable_consumable_indices"])
            self.assertFalse(raw_mask["usable_consumable_choices"])
            self.assertFalse(pv_mask["sellable_joker_indices"])
            self.assertFalse(pv_mask["sellable_consumable_indices"])
            self.assertFalse(pv_mask["usable_consumable_choices"])


class FixedActionRoundTripTest(unittest.TestCase):
    def test_reroll_boss_public_condition_matches_rust_and_live_masks_stay_rpc_safe(self) -> None:
        self.assertTrue(
            can_reroll_boss_public(
                phase="blind_select",
                dollars=10,
                bankrupt_at=0,
                used_vouchers=["v_directors_cut"],
                boss_rerolled=False,
            )
        )
        self.assertFalse(
            can_reroll_boss_public(
                phase="blind_select",
                dollars=10,
                bankrupt_at=0,
                used_vouchers=["v_directors_cut"],
                boss_rerolled=True,
            )
        )
        self.assertTrue(
            can_reroll_boss_public(
                phase="blind_select",
                dollars=10,
                bankrupt_at=0,
                used_vouchers=["v_retcon"],
                boss_rerolled=True,
            )
        )
        self.assertFalse(
            can_reroll_boss_public(
                phase="blind_select",
                dollars=9,
                bankrupt_at=0,
                used_vouchers=["v_retcon"],
                boss_rerolled=False,
            )
        )
        self.assertFalse(
            can_reroll_boss_public(
                phase="shop",
                dollars=99,
                bankrupt_at=0,
                used_vouchers=["v_retcon"],
                boss_rerolled=False,
            )
        )
        # Retcon is owned in the representative blind_select fixture, but the live
        # BalatroBot masks stay RPC-legal (no endpoint), so can_reroll_boss == False.
        raw_snapshot, raw_mask = StateTranslator().translate(_raw_state("blind_select"))
        pv_snapshot, pv_mask = PlayerViewAdapter().translate(_pv_state("blind_select"))
        self.assertEqual(raw_snapshot["used_vouchers"], ["v_retcon"])
        self.assertEqual(pv_snapshot["used_vouchers"], ["v_retcon"])
        self.assertFalse(raw_mask["can_reroll_boss"])
        self.assertFalse(pv_mask["can_reroll_boss"])
        for snapshot, mask in ((raw_snapshot, raw_mask), (pv_snapshot, pv_mask)):
            with self.assertRaises(IllegalActionError):
                ActionTranslator().translate(
                    ["RerollBoss"], snapshot=snapshot, mask=mask
                )

    def test_buy_and_use_mask_translator_round_trip_and_no_pointer_mask_gap(self) -> None:
        shop = {
            "jokers": [_pv_card("c_pluto", card_id=401, cost=3)],
            "vouchers": [],
            "boosters": [],
        }
        view = _pv_view(
            "shop",
            hand=[],
            jokers=[_pv_card("j_joker", card_id=400)],
            consumables=[_pv_card("c_pluto", card_id=410)],
            shop=shop,
            dollars=20,
            consumable_slots=2,
        )
        pv_snapshot, pv_mask = PlayerViewAdapter().translate(view)
        self.assertEqual(
            pv_mask["buy_and_use_choices"], [{"index": 0, "targets": None}]
        )
        cmds = ActionTranslator().translate(
            ["BuyAndUse", 0, None], snapshot=pv_snapshot, mask=pv_mask
        )
        self.assertEqual(
            [(c.method, c.params) for c in cmds],
            [("buy", {"card": 0}), ("use", {"consumable": 1})],
        )

        raw_gs = _base_gamestate(
            state="SHOP",
            hand=[],
            jokers=[_joker_blueprint()],
            consumables=[_consumable_pluto()],
            shop=[_joker_blueprint(sort_id=501), _consumable_pluto(sort_id=502)],
            money=20,
            consumable_limit=2,
        )
        raw_snapshot, raw_mask = StateTranslator().translate(raw_gs)
        self.assertEqual(
            raw_mask["buy_and_use_choices"], [{"index": 1, "targets": None}]
        )
        cmds_raw = ActionTranslator().translate(
            ["BuyAndUse", 1, None], snapshot=raw_snapshot, mask=raw_mask
        )
        self.assertEqual(
            [(c.method, c.params) for c in cmds_raw],
            [("buy", {"card": 1}), ("use", {"consumable": 1})],
        )

        if HAS_TORCH and HAS_NUMPY:
            from balatro_fsd.strategy.rl_policy import (
                _pointer_legal_masks,
                _resolve_pointer_action,
            )

            at_mask, ent_mask = _pointer_legal_masks(raw_snapshot, [False] * 36, raw_mask)
            self.assertTrue(at_mask[6])
            self.assertTrue(ent_mask[6][31 + 1])
            resolved = _resolve_pointer_action(raw_snapshot, raw_mask, 6, 31 + 1)
            self.assertIsNotNone(resolved)
            assert resolved is not None
            self.assertEqual(resolved[0], ["BuyAndUse", 1, None])
            # Card-target metadata remains entity-indexed for the held consumable.
            meta = build_pointer_card_metadata(raw_snapshot, raw_mask)
            self.assertEqual(len(meta["card_active"]), 9)

    def test_aura_use_masked_out_of_both_adapters_and_pack_aura_translates(self) -> None:
        hand = [
            _pv_card("c_base", card_id=601, rank="Ace", suit="Hearts", front="H_A"),
            _pv_card("c_base", card_id=602, rank="King", suit="Hearts", front="H_K"),
        ]
        view = _pv_view(
            "selecting_hand",
            hand=hand,
            consumables=[_pv_card("c_aura", card_id=610)],
            consumable_slots=2,
        )
        pv_snapshot, pv_mask = PlayerViewAdapter().translate(view)
        self.assertEqual(pv_mask["usable_consumable_indices"], [])
        self.assertEqual(pv_mask["usable_consumable_choices"], [])
        with self.assertRaises(IllegalActionError):
            ActionTranslator().translate(
                ["UseConsumable", 0, [0]], snapshot=pv_snapshot, mask=pv_mask
            )

        raw_gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=_raw_hand(),
            consumables=[
                _bcard("c_aura", sort_id=620, set_name="SPECTRAL", label="Aura")
            ],
            consumable_limit=2,
        )
        raw_snapshot, raw_mask = StateTranslator().translate(raw_gs)
        self.assertEqual(raw_mask["usable_consumable_indices"], [])
        self.assertEqual(raw_mask["usable_consumable_choices"], [])
        with self.assertRaises(IllegalActionError):
            ActionTranslator().translate(
                ["UseConsumable", 0, [0]], snapshot=raw_snapshot, mask=raw_mask
            )

        # Pack Aura stays legal (pack.lua special-cases it) and round-trips with an
        # editionless target.
        pack_view = _pv_view(
            "pack_opening",
            hand=hand,
            pack={
                "kind": "Spectral",
                "choices_remaining": 1,
                "cards": [_pv_card("c_aura", card_id=630)],
            },
            consumable_slots=2,
        )
        pack_snapshot, pack_mask = PlayerViewAdapter().translate(pack_view)
        self.assertEqual(pack_mask["pickable_pack_indices"], [0])
        cmd = ActionTranslator().translate_one(
            ["PickPackCard", 0, [0]], snapshot=pack_snapshot, mask=pack_mask
        )
        self.assertEqual(cmd.as_tuple(), ("pack", {"card": 0, "targets": [0]}))
        # Forced editioned card means Aura has no valid target -> masked out.
        forced_ed = _pv_view(
            "pack_opening",
            hand=[
                _pv_card(
                    "c_base",
                    card_id=640,
                    rank="Ace",
                    suit="Hearts",
                    front="H_A",
                    edition="foil",
                    forced=True,
                ),
                hand[1],
            ],
            pack={
                "kind": "Spectral",
                "choices_remaining": 1,
                "cards": [_pv_card("c_aura", card_id=641)],
            },
            consumable_slots=2,
        )
        _fs, forced_mask = PlayerViewAdapter().translate(forced_ed)
        self.assertEqual(forced_mask["pickable_pack_indices"], [])
        # Forced editionless card is the only legal Aura pack target.
        forced_ok = copy.deepcopy(forced_ed)
        forced_ok["hand"][0]["edition"] = None
        forced_ok["hand"][0]["forced"] = True
        forced_ok["hand"][1]["edition"] = "foil"
        snap_ok, mask_ok = PlayerViewAdapter().translate(forced_ok)
        self.assertEqual(mask_ok["pickable_pack_indices"], [0])
        self.assertTrue(snap_ok["hand"][0]["forced_selection"])
        cmd_ok = ActionTranslator().translate_one(
            ["PickPackCard", 0, [0]], snapshot=snap_ok, mask=mask_ok
        )
        self.assertEqual(cmd_ok.as_tuple(), ("pack", {"card": 0, "targets": [0]}))

        raw_pack = _base_gamestate(
            state="SMODS_BOOSTER_OPENED",
            hand=_raw_hand(),
            pack=[
                _bcard("c_aura", sort_id=650, set_name="SPECTRAL", label="Aura")
            ],
            joker_limit=5,
            consumable_limit=2,
        )
        raw_pack_snapshot, raw_pack_mask = StateTranslator().translate(raw_pack)
        self.assertEqual(raw_pack_mask["pickable_pack_indices"], [0])
        raw_cmd = ActionTranslator().translate_one(
            ["PickPackCard", 0, [0]], snapshot=raw_pack_snapshot, mask=raw_pack_mask
        )
        self.assertEqual(raw_cmd.as_tuple(), ("pack", {"card": 0, "targets": [0]}))
        # An editioned hand card is rejected as an Aura target by the translator too.
        raw_ed = _base_gamestate(
            state="SMODS_BOOSTER_OPENED",
            hand=_raw_hand(),
            pack=[
                _bcard("c_aura", sort_id=651, set_name="SPECTRAL", label="Aura")
            ],
            joker_limit=5,
            consumable_limit=2,
        )
        raw_ed["hand"]["cards"][0]["modifier"] = {"edition": "FOIL"}
        ed_snapshot, ed_mask = StateTranslator().translate(raw_ed)
        self.assertEqual(ed_mask["pickable_pack_indices"], [0])
        with self.assertRaises(IllegalActionError):
            ActionTranslator().translate(
                ["PickPackCard", 0, [0]], snapshot=ed_snapshot, mask=ed_mask
            )

    def test_free_rerolls_and_skip_pack_dealt_or_none_rules(self) -> None:
        # free_rerolls permits Reroll without dollars in both adapters.
        raw_free = _base_gamestate(
            state="SHOP",
            hand=[],
            money=0,
            round_info={
                "hands_left": 4,
                "hands_played": 0,
                "discards_left": 4,
                "discards_used": 0,
                "reroll_cost": 5,
                "free_rerolls": 1,
                "chips": 0,
            },
        )
        _rs, raw_free_mask = StateTranslator().translate(raw_free)
        self.assertTrue(raw_free_mask["can_reroll"])
        _rs2, raw_paid_mask = StateTranslator().translate(
            _base_gamestate(state="SHOP", hand=[], money=0)
        )
        self.assertFalse(raw_paid_mask["can_reroll"])
        pv_free = _pv_view("shop", hand=[], dollars=0, free_rerolls=1)
        _ps, pv_free_mask = PlayerViewAdapter().translate(pv_free)
        self.assertTrue(pv_free_mask["can_reroll"])

        # Arcana/Spectral packs need dealt hand (or hand limit 0); target-less/planets/
        # jokers/standard can skip while hand is empty.
        for key, set_name, pack_kind, needs_hand in (
            ("c_strength", "TAROT", "Arcana", True),
            ("c_aura", "SPECTRAL", "Spectral", True),
            ("c_pluto", "PLANET", "Celestial", False),
            ("j_joker", "JOKER", "Buffoon", False),
        ):
            raw_pack = _base_gamestate(
                state="SMODS_BOOSTER_OPENED",
                hand=[],
                pack=[_bcard(key, sort_id=700, set_name=set_name, label=key)],
            )
            snap, mask = StateTranslator().translate(raw_pack)
            self.assertEqual(mask["can_skip_pack"], not needs_hand, key)
            self.assertEqual(
                pack_skip_legal(snap, pack_kind=pack_kind),
                not needs_hand,
                key,
            )

        # Direct helper parity with PlayerView hand-kind logic.
        base_snapshot = {
            "hand": [],
            "hand_size": 8,
            "pack_cards": [{"set": "Tarot"}],
        }
        self.assertFalse(pack_skip_legal(base_snapshot))
        self.assertFalse(pack_skip_legal(base_snapshot, pack_kind="Arcana"))
        self.assertFalse(pack_skip_legal(base_snapshot, pack_kind="Spectral"))
        self.assertTrue(pack_skip_legal(base_snapshot, pack_kind="Celestial"))
        self.assertTrue(
            pack_skip_legal({**base_snapshot, "hand": [{"index": 0}]}, pack_kind="Arcana")
        )
        self.assertTrue(
            pack_skip_legal({**base_snapshot, "hand_size": 0}, pack_kind="Spectral")
        )
        self.assertFalse(
            pack_skip_legal({**base_snapshot, "pack_cards": []}, pack_kind="Standard")
        )

        # Translator refuses forged SkipPack on an empty-hand Arcana pack.
        raw_empty_arcana = _base_gamestate(
            state="SMODS_BOOSTER_OPENED",
            hand=[],
            pack=[
                _bcard("c_strength", sort_id=710, set_name="TAROT", label="Strength")
            ],
        )
        raw_snap, raw_mask = StateTranslator().translate(raw_empty_arcana)
        self.assertFalse(raw_mask["can_skip_pack"])
        forged = dict(raw_mask)
        forged["can_skip_pack"] = True
        with self.assertRaises(IllegalActionError):
            ActionTranslator().translate(
                ["SkipPack"], snapshot=raw_snap, mask=forged
            )

        pv_arcana = _pv_view(
            "pack_opening",
            hand=[],
            pack={
                "kind": "Arcana",
                "choices_remaining": 1,
                "cards": [_pv_card("c_strength", card_id=720)],
            },
        )
        _ps, pv_mask_arcana = PlayerViewAdapter().translate(pv_arcana)
        self.assertFalse(pv_mask_arcana["can_skip_pack"])
        pv_celestial = _pv_view(
            "pack_opening",
            hand=[],
            pack={
                "kind": "Celestial",
                "choices_remaining": 1,
                "cards": [_pv_card("c_pluto", card_id=721)],
            },
        )
        _ps, pv_mask_celestial = PlayerViewAdapter().translate(pv_celestial)
        self.assertTrue(pv_mask_celestial["can_skip_pack"])

    def test_negative_full_slot_buy_and_pick_excluded_for_rpc_both_adapters(self) -> None:
        # Raw: 5/5 jokers; Negative shop joker is vanilla-legal but buy.lua rejects it.
        jokers5 = [_joker_blueprint(sort_id=800 + i) for i in range(5)]
        neg_shop = _joker_blueprint(sort_id=810)
        neg_shop["modifier"] = {"edition": "NEGATIVE"}
        raw_gs = _base_gamestate(
            state="SHOP",
            hand=[],
            jokers=jokers5,
            shop=[neg_shop],
            money=50,
            joker_limit=5,
        )
        _snap, raw_mask = StateTranslator().translate(raw_gs)
        self.assertEqual(raw_mask["buyable_shop_indices"], [])
        # Pack Negative joker at full slots also excluded.
        raw_pack = _base_gamestate(
            state="SMODS_BOOSTER_OPENED",
            hand=[],
            jokers=jokers5,
            pack=[neg_shop],
            joker_limit=5,
        )
        _ps, raw_pack_mask = StateTranslator().translate(raw_pack)
        self.assertEqual(raw_pack_mask["pickable_pack_indices"], [])

        # Exporter: same RPC constraint.
        pv_view_shop = _pv_view(
            "shop",
            hand=[],
            jokers=[_pv_card("j_joker", card_id=820 + i) for i in range(5)],
            shop={
                "jokers": [
                    _pv_card(
                        "j_joker", card_id=830, edition="negative", cost=3
                    )
                ],
                "vouchers": [],
                "boosters": [],
            },
            dollars=50,
            joker_slots=5,
        )
        _ps, pv_mask = PlayerViewAdapter().translate(pv_view_shop)
        self.assertEqual(pv_mask["buyable_shop_indices"], [])
        pv_pack = _pv_view(
            "pack_opening",
            hand=[],
            jokers=[_pv_card("j_joker", card_id=840 + i) for i in range(5)],
            pack={
                "kind": "Buffoon",
                "choices_remaining": 1,
                "cards": [
                    _pv_card("j_joker", card_id=850, edition="negative")
                ],
            },
            joker_slots=5,
        )
        _ps, pv_pack_mask = PlayerViewAdapter().translate(pv_pack)
        self.assertEqual(pv_pack_mask["pickable_pack_indices"], [])


if __name__ == "__main__":
    unittest.main()
