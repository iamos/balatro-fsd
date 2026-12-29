"""CPU-only tests for Public-State-Only Amber Acorn hidden-joker deduction."""

from __future__ import annotations

import copy
import json
import math
import sys
import unittest
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.balatrobot_adapter import StateTranslator
from balatro_fsd.bridge.player_view_adapter import validate_player_view
from balatro_fsd.live.amber_acorn_tracker import (
    AMBER_ACORN_BOSS_KEY,
    AMBER_ACORN_BOSS_NAME,
    AmberAcornTracker,
)
from balatro_fsd.strategy.combat_physics import evaluate_hand_subset
from tests.unit.test_balatrobot_adapter import (
    _base_gamestate,
    _bcard,
    _hand_cards_from_fixture,
)
from tests.unit.test_lua_companion_exporter import (
    _load_exporter,
    _lua_table,
    _make_g,
    _mock_card,
)

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

HAS_LUPA = LuaRuntime is not None
REPO = Path(__file__).resolve().parents[2]
EXPORTER_LUA = REPO / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua"
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

RUN8_SPECS = [
    ("j_banner", "Banner"),
    ("j_ice_cream", "Ice Cream"),
    ("j_jolly", "Jolly Joker"),
    ("j_green_joker", "Green Joker"),
    ("j_acrobat", "Acrobat"),
    ("j_hanging_chad", "Hanging Chad"),
]


def _public_joker_gamestate(
    specs: list[tuple[str, str]], *, hands_left: int = 5
) -> dict[str, Any]:
    jokers = [
        _bcard(
            key,
            sort_id=100 + idx,
            set_name="JOKER",
            label=name,
            cost={"sell": 5, "buy": 10},
        )
        for idx, (key, name) in enumerate(specs)
    ]
    return _base_gamestate(
        state="SELECTING_HAND",
        hand=_hand_cards_from_fixture(),
        jokers=jokers,
        joker_limit=max(5, len(jokers)),
        round_info={
            "hands_left": hands_left,
            "hands_played": 0,
            "discards_left": 4,
            "discards_used": 0,
            "reroll_cost": 5,
            "chips": 0,
        },
    )


def _pre_entry_snapshot(specs: list[tuple[str, str]]) -> dict[str, Any]:
    snapshot, _mask = StateTranslator().translate(_public_joker_gamestate(specs))
    snapshot = copy.deepcopy(snapshot)
    snapshot["phase"] = "blind_select"
    snapshot["blind"] = None
    snapshot["blind_on_deck"] = "Boss"
    snapshot["upcoming_boss_key"] = AMBER_ACORN_BOSS_KEY
    snapshot["hands_left"] = 5
    snapshot["discards_left"] = 4
    return snapshot


def _hidden_amber_snapshot(
    pre_snapshot: dict[str, Any], *, hands_left: int = 5, chips: float = 0.0
) -> dict[str, Any]:
    hidden = copy.deepcopy(pre_snapshot)
    hidden["phase"] = "selecting_hand"
    hidden["blind"] = {
        "key": AMBER_ACORN_BOSS_KEY,
        "name": AMBER_ACORN_BOSS_NAME,
        "slot": "Boss",
        "chips_required": 1200.0,
        "is_boss": True,
        "disabled": False,
        "mouth_hand": None,
        "eye_hands": [],
    }
    hidden["hands_left"] = hands_left
    hidden["discards_left"] = 4
    hidden["chips"] = chips
    hidden["blind_chips"] = 1200.0
    for joker in hidden["jokers"]:
        joker.update(
            {
                "key": "hidden",
                "name": "Hidden Joker",
                "edition": None,
                "sell_cost": 0,
                "eternal": False,
                "perishable": False,
                "rental": False,
                "debuffed": False,
                "chips_val": 0.0,
                "mult_val": 0.0,
                "x_mult_val": 1.0,
                "is_scaling": False,
                "scaling_counter": 0.0,
                "perish_tally": 0.0,
            }
        )
    return hidden


def _active_player_view(
    *,
    slot_count: int = 6,
    hands_left: int = 5,
    hands_played: int = 0,
    triggers: list[dict[str, Any]] | None = None,
    last_play: dict[str, Any] | None = None,
    last_score: dict[str, Any] | None = None,
    include_triggers: bool = True,
) -> dict[str, Any]:
    view: dict[str, Any] = {
        "format": "jackdaw.player_view/1",
        "phase": "selecting_hand",
        "game": {"ante": 1, "round": 1},
        "blinds": {"Boss": {"key": AMBER_ACORN_BOSS_KEY}},
        "blind": {
            "key": AMBER_ACORN_BOSS_KEY,
            "name": AMBER_ACORN_BOSS_NAME,
            "disabled": False,
        },
        "current_round": {
            "hands_left": hands_left,
            "hands_played": hands_played,
            "discards_left": 4,
        },
        "jokers": [
            {"key": None, "face_down": True, "shape": None, "sellable": True}
            for _ in range(slot_count)
        ],
        "last_play": last_play,
        "last_score": last_score,
    }
    if include_triggers:
        view["last_hand_joker_triggers"] = list(triggers or [])
    return view


def _run8_feedback_triggers() -> list[dict[str, Any]]:
    # Slot 4 (Acrobat) is silent: hands_left drops 5 -> 4, so Acrobat cannot
    # trigger yet. Every other Joker emits its public on-card feedback.
    return [
        {"slot": 0, "effect": "+Chips", "text": "+120 Chips"},
        {"slot": 1, "effect": "+Chips", "text": "+100 Chips"},
        {"slot": 1, "effect": "Other", "text": "-5 Chips"},
        {"slot": 2, "effect": "+Mult", "text": "+8 Mult"},
        {"slot": 3, "effect": "Other", "text": "+1 Mult"},
        {"slot": 3, "effect": "+Mult", "text": "+1 Mult"},
        {"slot": 5, "effect": "Again", "text": "Again"},
    ]


class AmberAcornTrackerRun8Test(unittest.TestCase):
    def test_run8_first_hand_deduces_acrobat_and_proposes_reorder(self) -> None:
        tracker = AmberAcornTracker()
        pre = _pre_entry_snapshot(RUN8_SPECS)
        status = tracker.observe(pre)
        self.assertEqual(status["last_status"], "prior_snapshot_ready")
        self.assertFalse(status["active"])
        self.assertEqual(
            status["remembered_joker_keys"], [key for key, _name in RUN8_SPECS]
        )

        hidden = _hidden_amber_snapshot(pre, hands_left=5)
        pv_entry = _active_player_view(slot_count=6, hands_left=5, hands_played=0)
        status = tracker.observe(hidden, pv_entry)
        self.assertTrue(status["active"])
        self.assertEqual(status["slot_count"], 6)
        # Uniform prior over the six remembered Jokers.
        self.assertAlmostEqual(
            status["slot_probabilities"][0]["j_acrobat"], 1.0 / 6.0, places=9
        )

        post = copy.deepcopy(hidden)
        post["hands_left"] = 4
        pv_post = _active_player_view(
            slot_count=6,
            hands_left=4,
            hands_played=1,
            triggers=_run8_feedback_triggers(),
            last_play={
                "hand": "Pair",
                "played": [0, 1],
                "scoring": [0, 1],
            },
            last_score={"hand_type": "Pair", "total": 999.0},
        )
        status = tracker.observe(post, pv_post)
        self.assertEqual(status["last_status"], "updated_from_triggers")
        probs = status["slot_probabilities"]
        self.assertEqual(probs[4], {"j_acrobat": 1.0})
        self.assertEqual(probs[5], {"j_hanging_chad": 1.0})
        self.assertAlmostEqual(
            sum(probs[0].values()), 1.0, places=9
        )

        plan = tracker.propose_reorder(post)
        self.assertTrue(plan["available"], plan)
        self.assertTrue(plan["should_rearrange"], plan)
        self.assertEqual(plan["planner"], "amber_acorn_belief")
        self.assertEqual(plan["target_order"], [0, 1, 2, 3, 5, 4])
        self.assertEqual(plan["swaps"], [4])
        self.assertEqual(
            plan["proposed_action"], ["ReorderJokers", [0, 1, 2, 3, 5, 4]]
        )

        # Applying the rearrange RPC permutation updates the slot mapping.
        self.assertTrue(tracker.apply_reorder(plan["target_order"]))
        mapped = tracker.slot_key_probabilities()
        self.assertEqual(mapped[4], {"j_hanging_chad": 1.0})
        self.assertEqual(mapped[5], {"j_acrobat": 1.0})
        # Already optimal after applying -> no duplicate swap loop.
        noop = tracker.propose_reorder(post)
        self.assertFalse(noop["should_rearrange"], noop)
        self.assertEqual(noop["reason"], "noop_optimal")
        self.assertEqual(noop["target_order"], [0, 1, 2, 3, 4, 5])

    def test_normal_non_amber_round_is_complete_noop(self) -> None:
        tracker = AmberAcornTracker()
        pre = _pre_entry_snapshot(RUN8_SPECS)
        pre["upcoming_boss_key"] = "bl_goad"
        pre["blind_on_deck"] = "Boss"
        normal = _hidden_amber_snapshot(pre, hands_left=5)
        normal["blind"] = {
            "key": "bl_goad",
            "name": "The Goad",
            "slot": "Boss",
            "chips_required": 1200.0,
            "is_boss": True,
            "disabled": False,
            "mouth_hand": None,
            "eye_hands": [],
        }
        for _ in range(3):
            status = tracker.observe(normal)
            self.assertFalse(status["active"])
            self.assertEqual(status["last_status"], "inactive")
            self.assertEqual(status["prior_snapshot_count"], 0)
            self.assertEqual(status["remembered_joker_keys"], [])
            self.assertEqual(status["hypothesis_count"], 0)
            self.assertEqual(status["slot_probabilities"], [])
        plan = tracker.propose_reorder(normal)
        self.assertFalse(plan["should_rearrange"])
        self.assertFalse(plan["available"])
        self.assertEqual(plan["reason"], "inactive")
        guarded, info = tracker.guard_estimated_score(normal, 42.0)
        self.assertEqual(guarded, 42.0)
        self.assertFalse(info["applied"])
        self.assertFalse(tracker.has_hidden_jokers(normal))

        # Entering an Amber Acorn blind without a prior public snapshot degrades
        # gracefully rather than reading hidden Joker fields.
        amber_pre = _pre_entry_snapshot(RUN8_SPECS)
        amber_hidden = _hidden_amber_snapshot(amber_pre)
        fresh = AmberAcornTracker()
        status = fresh.observe(amber_hidden)
        self.assertTrue(status["active"])
        self.assertEqual(status["last_status"], "degraded_no_prior_snapshot")
        self.assertFalse(fresh.propose_reorder(amber_hidden)["should_rearrange"])
        self.assertEqual(
            fresh.guard_estimated_score(amber_hidden, 7.0)[0], 7.0
        )

    def test_balatrobot_only_no_exporter_triggers_graceful_and_score_delta(self) -> None:
        # 1) No trigger field and no action context: no crash, no reorder, low info.
        tracker = AmberAcornTracker()
        pre = _pre_entry_snapshot(RUN8_SPECS)
        tracker.observe(pre)
        hidden = _hidden_amber_snapshot(pre, hands_left=5)
        hidden["phase"] = "selecting_hand"
        status = tracker.observe(hidden)
        self.assertTrue(status["active"])
        self.assertEqual(status["last_status"], "degraded_no_triggers_insufficient_info")
        self.assertFalse(tracker.propose_reorder(hidden)["should_rearrange"])
        # Conservative remembered multiset estimate still available.
        guarded, info = tracker.guard_estimated_score(hidden, 0.0)
        self.assertGreater(float(guarded), 0.0)
        self.assertTrue(info["applied"])

        # 2) Public score delta + hand composition can distinguish hidden order
        # for BalatroBot-only mode (no player_view / no exporter triggers).
        specs = [("j_jolly", "Jolly Joker"), ("j_acrobat", "Acrobat")]
        pre2 = _pre_entry_snapshot(specs)
        state_pre = copy.deepcopy(pre2)
        state_pre["phase"] = "selecting_hand"
        state_pre["hands_left"] = 1
        state_pre["upcoming_boss_key"] = AMBER_ACORN_BOSS_KEY
        tracker2 = AmberAcornTracker()
        tracker2.observe(pre2)
        hidden2 = _hidden_amber_snapshot(pre2, hands_left=1)
        hidden2["phase"] = "selecting_hand"
        tracker2.observe(hidden2)
        ranks: dict[str, int] = {}
        for card in hidden2["hand"]:
            rank = str(card.get("rank"))
            ranks[rank] = ranks.get(rank, 0) + 1
        pair_rank = next(rank for rank, count in ranks.items() if count >= 2)
        pair_indices = [
            int(card["index"])
            for card in hidden2["hand"]
            if str(card.get("rank")) == pair_rank
        ][:2]
        base_snap = copy.deepcopy(hidden2)
        base_snap["jokers"] = []
        _score, hand_type, _scoring, base_chips, base_mult = evaluate_hand_subset(
            base_snap, pair_indices
        )
        self.assertEqual(hand_type, "Pair")
        jolly_then_acrobat = math.floor(base_chips * (base_mult + 8.0) * 3.0)
        acrobat_then_jolly = math.floor(base_chips * (base_mult * 3.0 + 8.0))
        self.assertNotEqual(jolly_then_acrobat, acrobat_then_jolly)
        tracker2.note_action(["PlayHand", pair_indices], hidden2)
        post2 = copy.deepcopy(hidden2)
        post2["phase"] = "round_eval"
        post2["hands_left"] = 0
        post2["chips"] = float(jolly_then_acrobat)
        status = tracker2.observe(post2)  # balatrobot-only: no player_view
        self.assertEqual(status["last_status"], "updated_from_score_delta")
        probs = status["slot_probabilities"]
        self.assertEqual(probs[0], {"j_jolly": 1.0})
        self.assertEqual(probs[1], {"j_acrobat": 1.0})

    def test_public_state_only_hidden_fields_and_est_score_safeguard(self) -> None:
        tracker = AmberAcornTracker()
        pre = _pre_entry_snapshot(RUN8_SPECS)
        tracker.observe(pre)
        hidden = _hidden_amber_snapshot(pre, hands_left=4)
        pv = _active_player_view(slot_count=6, hands_left=4, hands_played=0)
        tracker.observe(hidden, pv)

        # Mutate every hidden sentinel field with secret values. Tracker outputs
        # must be identical because only the hidden slot count is read.
        mutated = copy.deepcopy(hidden)
        for idx, joker in enumerate(mutated["jokers"]):
            joker.update(
                {
                    "key": f"j_SECRET_HIDDEN_{idx}",
                    "name": f"Secret Hidden {idx}",
                    "edition": "polychrome",
                    "chips_val": 999.0,
                    "mult_val": 777.0,
                    "x_mult_val": 55.0,
                    "is_scaling": True,
                    "scaling_counter": 1234.0,
                    "ability": {"secret": "HIDDEN_ABILITY"},
                }
            )
        before_status = tracker.observe(
            hidden,
            _active_player_view(slot_count=6, hands_left=4, hands_played=0),
        )
        plan_before = tracker.propose_reorder(hidden)
        est_before = tracker.conservative_estimated_score(hidden)
        tracker_mut = AmberAcornTracker()
        tracker_mut.observe(pre)
        after_status = tracker_mut.observe(
            mutated,
            _active_player_view(slot_count=6, hands_left=4, hands_played=0),
        )
        plan_after = tracker_mut.propose_reorder(mutated)
        est_after = tracker_mut.conservative_estimated_score(mutated)
        self.assertEqual(before_status["slot_probabilities"], after_status["slot_probabilities"])
        self.assertEqual(plan_before["target_order"], plan_after["target_order"])
        self.assertEqual(plan_before["should_rearrange"], plan_after["should_rearrange"])
        self.assertEqual(est_before, est_after)
        serialized = json.dumps({"plan": plan_after, "est": est_after})
        self.assertNotIn("SECRET_HIDDEN", serialized)
        self.assertNotIn("HIDDEN_ABILITY", serialized)

        # Collapsed hidden-joker est_score is replaced by a conservative value
        # derived from the remembered public multiset (not hidden fields).
        guarded_zero, info_zero = tracker_mut.guard_estimated_score(mutated, 0.0)
        self.assertTrue(info_zero["applied"])
        self.assertGreater(float(guarded_zero), 0.0)
        self.assertEqual(float(guarded_zero), float(est_after["min_score"]))
        guarded_floor, info_floor = tracker_mut.guard_estimated_score(mutated, 1.0)
        self.assertTrue(info_floor["applied"])
        self.assertEqual(float(guarded_floor), float(est_after["min_score"]))
        guarded_high, info_high = tracker_mut.guard_estimated_score(
            mutated, float(est_after["max_score"]) + 1000.0
        )
        self.assertFalse(info_high["applied"])
        self.assertEqual(guarded_high, float(est_after["max_score"]) + 1000.0)

    def test_compute_arithmetic_reorder_prefers_active_tracker_plan(self) -> None:
        import run_balatrobot_agent as cli

        tracker = AmberAcornTracker()
        pre = _pre_entry_snapshot(RUN8_SPECS)
        tracker.observe(pre)
        hidden = _hidden_amber_snapshot(pre, hands_left=5)
        tracker.observe(hidden, _active_player_view(slot_count=6, hands_left=5))
        post = copy.deepcopy(hidden)
        post["hands_left"] = 4
        tracker.observe(
            post,
            _active_player_view(
                slot_count=6,
                hands_left=4,
                hands_played=1,
                triggers=_run8_feedback_triggers(),
                last_play={"hand": "Pair", "played": [0, 1], "scoring": [0, 1]},
                last_score={"hand_type": "Pair", "total": 999.0},
            ),
        )
        plan = cli.compute_arithmetic_joker_reorder(post, tracker=tracker)
        self.assertEqual(plan["planner"], "amber_acorn_belief")
        self.assertTrue(plan["should_rearrange"])
        self.assertEqual(plan["target_order"], [0, 1, 2, 3, 5, 4])
        # Default behavior without tracker on normal/public jokers unchanged.
        normal = copy.deepcopy(pre)
        normal["upcoming_boss_key"] = "bl_goad"
        normal["phase"] = "selecting_hand"
        normal_plan = cli.compute_arithmetic_joker_reorder(normal)
        self.assertEqual(normal_plan["planner"], "public_arithmetic")


class AmberAcornExporterPublicOnlyAuditTest(unittest.TestCase):
    def test_static_trigger_capture_reads_no_hidden_card_fields(self) -> None:
        source = EXPORTER_LUA.read_text(encoding="utf-8")
        begin = source.index("-- Public hand-scoring Joker trigger side-channel")
        end = source.index("-- PlayerView assembly")
        block = source[begin:end]
        code_lines = [
            line for line in block.splitlines() if not line.lstrip().startswith("--")
        ]
        code = "\n".join(code_lines)
        for forbidden in (
            "card.config",
            "card.ability",
            "card.base",
            "card.edition",
            "card.key",
            "center_key",
            "config.center",
            ".ability",
            ".config",
            "pseudorandom",
            "sort_id",
        ):
            self.assertNotIn(forbidden, code)
        self.assertIn("last_hand_joker_triggers", source)
        self.assertIn("card_eval_status_text", source)
        self.assertIn("E._capture_joker_trigger", source)
        # Only identity comparison and public extra fields are used.
        self.assertIn("cards[i] == card", code)
        self.assertIn("extra.message", code)
        self.assertIn("extra.repetitions", code)

    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_lua_exporter_captures_public_trigger_feedback_without_hidden_leaks(self) -> None:
        lua, exporter = _load_exporter()
        lua.execute("function card_eval_status_text(card, eval_type, amt, percent, dir, extra) end")
        secret_key = "j_SECRET_HIDDEN_IDENTITY_ACORN"
        hidden_card = _mock_card(
            secret_key,
            sort_id=2,
            facing="back",
            ability={"secret_ability": "SECRET_ABILITY_VALUE", "mult": 999},
            edition="polychrome",
        )
        visible_card = _mock_card("j_banner", sort_id=1)
        g = _make_g(
            "selecting_hand",
            jokers=[visible_card, hidden_card],
            deck=[],
            game_overrides={"blind_on_deck": "Boss"},
            round_resets={
                "blind_choices": {
                    "Small": "bl_small",
                    "Big": "bl_big",
                    "Boss": AMBER_ACORN_BOSS_KEY,
                }
            },
            blind={
                "config": {
                    "blind": {
                        "key": AMBER_ACORN_BOSS_KEY,
                        "name": AMBER_ACORN_BOSS_NAME,
                        "mult": 2,
                        "dollars": 5,
                    }
                },
                "chips": 1200,
                "mult": 2,
                "dollars": 5,
                "boss": True,
                "disabled": False,
            },
        )
        g["FUNCS"] = {}
        lua.globals().G = _lua_table(lua, g)
        lua.execute(
            """
            G.FUNCS.evaluate_play = function()
              card_eval_status_text(
                G.jokers.cards[1], 'jokers', nil, nil, nil,
                {mult_mod = 8, message = '+8 Mult'}
              )
              card_eval_status_text(
                G.jokers.cards[2], 'jokers', nil, nil, nil,
                {chip_mod = 50, message = '+50 Chips'}
              )
              card_eval_status_text(
                G.jokers.cards[2], 'jokers', nil, nil, nil,
                {repetitions = 2, message = 'Again'}
              )
              -- Public edition bonus feedback on the same Joker is not an
              -- identity trigger event and must not be captured as one.
              card_eval_status_text(
                G.jokers.cards[2], 'jokers', nil, nil, nil,
                {x_mult_mod = 1.5, edition = true, message = 'X1.5 Mult'}
              )
            end
            """
        )
        exporter.serialize_player_view()
        self.assertTrue(bool(exporter._trigger_eval_hook_installed))
        self.assertTrue(bool(exporter._trigger_status_hook_installed))
        lua.execute("G.FUNCS.evaluate_play()")
        raw = exporter.export_json()
        view = json.loads(raw)
        self.assertEqual(validate_player_view(view), [])
        self.assertEqual(
            view["last_hand_joker_triggers"],
            [
                {"slot": 0, "effect": "+Mult", "text": "+8 Mult"},
                {"slot": 1, "effect": "+Chips", "text": "+50 Chips"},
                {"slot": 1, "effect": "Again", "text": "Again"},
            ],
        )
        self.assertNotIn(secret_key, raw)
        self.assertNotIn("SECRET_ABILITY_VALUE", raw)
        self.assertNotIn("secret_ability", raw)
        # Hidden joker identity fields remain masked in the public view.
        hidden_view = view["jokers"][1]
        self.assertTrue(hidden_view["face_down"])
        self.assertIsNone(hidden_view["key"])
        self.assertIsNone(hidden_view["ability"])
        self.assertIsNone(hidden_view["edition"])
        # Trigger entries contain only slot / public displayed effect / text.
        for entry in view["last_hand_joker_triggers"]:
            self.assertEqual(set(entry), {"slot", "effect", "text"})

        # A new scoring pass resets the previous hand's trigger array.
        lua.execute(
            """
            G.FUNCS.evaluate_play = function()
              card_eval_status_text(
                G.jokers.cards[2], 'jokers', nil, nil, nil,
                {chip_mod = 30, message = '+30 Chips'}
              )
            end
            """
        )
        # Re-install wrapper around the replacement mock to reset capture state.
        exporter._trigger_eval_hook_installed = False
        exporter.serialize_player_view()
        lua.execute("G.FUNCS.evaluate_play()")
        view2 = json.loads(exporter.export_json())
        self.assertEqual(
            view2["last_hand_joker_triggers"],
            [{"slot": 1, "effect": "+Chips", "text": "+30 Chips"}],
        )
        self.assertNotIn(secret_key, exporter.export_json())
        self.assertNotIn("SECRET_ABILITY_VALUE", exporter.export_json())


if __name__ == "__main__":
    unittest.main()
