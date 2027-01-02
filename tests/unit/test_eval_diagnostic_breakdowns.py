"""Pure-stdlib unit tests for V40/V41 eval & postmortem diagnostic breakdowns."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from balatro_fsd.diagnostics.eval_breakdowns import (
    POINTER_ACT_DISCARD,
    POINTER_ACT_PLAY,
    POINTER_ACT_REROLL_BOSS,
    POINTER_ACT_SELECT_BLIND,
    POINTER_ACT_SELL_CONSUMABLE,
    POINTER_ACT_SELL_JOKER,
    POINTER_ACT_USE_CONSUMABLE,
    POINTER_JOKER_TOKEN_START,
    MissedOneshotBreakdownTracker,
    build_pwin_reliability_bins,
    build_pwin_reliability_from_games,
    compute_combat_sell_attribution,
    compute_reroll_boss_audit,
    decode_blind_type_from_boss_features,
    format_postmortem_audits_text,
    missed_oneshot_action_label,
)
from balatro_fsd.review.postmortem import (
    build_postmortem_record,
    summarize_postmortem,
    write_postmortem_record,
)

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"


def _load_inspect_postmortem():
    path = SCRIPTS / "inspect_postmortem.py"
    spec = importlib.util.spec_from_file_location("_test_inspect_pm_breakdowns", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_pm_record(
    *,
    seed: str,
    ante: int = 5,
    round_num: int = 12,
    blind_key: str = "bl_wall",
    blind_name: str = "The Wall",
    is_boss: bool = True,
    dollars: int = 15,
    hands_left: int = 0,
    score_achieved: float = 900.0,
    score_required: float = 1200.0,
    action_history: list[dict] | None = None,
    blind_entry_jokers: list[dict] | None = None,
    final_jokers: list[dict] | None = None,
    effort_current: float | None = 0.8,
    effort_retained: float | None = 0.4,
    joker_count_drop: int | None = None,
    extra: dict | None = None,
) -> dict:
    snap = {
        "ante": ante,
        "round": round_num,
        "blind": {
            "key": blind_key,
            "name": blind_name,
            "is_boss": is_boss,
            "chips_required": score_required,
        },
        "chips": score_achieved,
        "blind_chips": score_required,
        "dollars": dollars,
        "hands_left": hands_left,
        "discards_left": 1,
        "jokers": final_jokers if final_jokers is not None else [],
        "consumables": [],
        "poker_hands": [],
        "joker_limit": 5,
        "consumable_limit": 2,
        "deck_remaining": 20,
        "deck_total": 52,
    }
    blind_entry = (
        {"joker_count": len(blind_entry_jokers), "jokers": blind_entry_jokers, "poker_hands": []}
        if blind_entry_jokers is not None
        else None
    )
    rec = build_postmortem_record(
        seed=seed,
        deck="b_red",
        stake=8,
        obs_version="v9_all_deck",
        max_steps=2000,
        stop_on_win=True,
        optimize_order=False,
        action_history=action_history or [],
        trajectory=[],
        raw_snapshot=snap,
        blind_entry=blind_entry,
        final_hand_effort_current=effort_current,
        final_hand_effort_retained=effort_retained,
        joker_count_drop=joker_count_drop,
    )
    if extra:
        rec.update(extra)
    return rec


class TestMissedOneshotBreakdownTracker(unittest.TestCase):
    def test_empty_inputs_emit_canonical_buckets(self) -> None:
        tracker = MissedOneshotBreakdownTracker()
        out = tracker.finalize([])
        self.assertEqual(list(out["by_ante"].keys()), [str(i) for i in range(1, 9)])
        self.assertEqual(list(out["by_hands_left"].keys()), ["1", "2", "3+"])
        self.assertEqual(list(out["by_blind_type"].keys()), ["Small", "Big", "Boss"])
        self.assertEqual(out["macro_other_breakdown"], {})
        for bucket in out["by_ante"].values():
            self.assertEqual(bucket["total"], 0)

    def test_filters_to_lost_seeds_and_decomposes_all_dimensions(self) -> None:
        tracker = MissedOneshotBreakdownTracker()
        # Lost seed events
        tracker.record_miss(
            "SEED_L1",
            miss_kind="macro_discard",
            action_type=POINTER_ACT_DISCARD,
            ante=2,
            hands_left=1,
            blind_type="Small",
        )
        tracker.record_miss(
            "SEED_L1",
            miss_kind="macro_sell_joker",
            action_type=POINTER_ACT_SELL_JOKER,
            ante=6,
            hands_left=2,
            blind_type="Boss",
        )
        tracker.record_miss(
            "SEED_L2",
            miss_kind="macro_other",
            action_type=POINTER_ACT_USE_CONSUMABLE,
            ante=9,
            hands_left=4,
            blind_type="Big",
        )
        tracker.record_miss(
            "SEED_L2",
            miss_kind="macro_other",
            action_type=POINTER_ACT_SELL_CONSUMABLE,
            ante=8,
            hands_left=3,
            blind_type="Boss",
        )
        tracker.record_miss(
            "SEED_L2",
            miss_kind="subset",
            action_type=POINTER_ACT_PLAY,
            ante=6,
            hands_left=1,
            blind_type="Boss",
        )
        # Won seed MUST be ignored
        tracker.record_miss(
            "SEED_W1",
            miss_kind="macro_discard",
            action_type=POINTER_ACT_DISCARD,
            ante=1,
            hands_left=1,
            blind_type="Small",
        )
        outcomes = [
            {"seed": "SEED_L1", "won": False},
            {"seed": "SEED_L2", "won": False},
            {"seed": "SEED_W1", "won": True},
        ]
        out = tracker.finalize(outcomes)
        self.assertEqual(out["by_ante"]["1"]["total"], 0)
        self.assertEqual(out["by_ante"]["2"]["macro_discard"], 1)
        self.assertEqual(out["by_ante"]["2"]["macro"], 1)
        self.assertEqual(out["by_ante"]["6"]["total"], 2)
        self.assertEqual(out["by_ante"]["6"]["macro_sell_joker"], 1)
        self.assertEqual(out["by_ante"]["6"]["subset"], 1)
        self.assertEqual(out["by_ante"]["9"]["macro_other"], 1)
        self.assertEqual(
            out["by_hands_left"]["1"],
            {
                "total": 2,
                "macro": 1,
                "macro_discard": 1,
                "macro_sell_joker": 0,
                "macro_other": 0,
                "subset": 1,
            },
        )
        self.assertEqual(out["by_hands_left"]["2"]["macro_sell_joker"], 1)
        self.assertEqual(out["by_hands_left"]["3+"]["macro_other"], 2)
        self.assertEqual(out["by_blind_type"]["Small"]["macro_discard"], 1)
        self.assertEqual(out["by_blind_type"]["Big"]["macro_other"], 1)
        self.assertEqual(out["by_blind_type"]["Boss"]["total"], 3)
        self.assertEqual(
            out["macro_other_breakdown"],
            {"SellConsumable": 1, "UseConsumable": 1},
        )

    def test_missing_optional_fields_and_action_labels(self) -> None:
        self.assertEqual(missed_oneshot_action_label(99), "Action_99")
        self.assertEqual(
            decode_blind_type_from_boss_features(is_boss=True, is_small_slot=True),
            "Boss",
        )
        self.assertEqual(
            decode_blind_type_from_boss_features(is_boss=False, is_big_slot=True),
            "Big",
        )
        self.assertEqual(
            decode_blind_type_from_boss_features(is_boss=False),
            "Unknown",
        )
        tracker = MissedOneshotBreakdownTracker()
        tracker.record_miss(
            "S0",
            miss_kind="macro_other",
            action_type=99,
            ante=None,
            hands_left=None,
            blind_type=None,
        )
        out = tracker.finalize([{"seed": "S0", "won": False}])
        self.assertEqual(out["by_ante"]["unknown"]["macro_other"], 1)
        self.assertEqual(out["by_hands_left"]["unknown"]["macro_other"], 1)
        self.assertEqual(out["by_blind_type"]["Unknown"]["macro_other"], 1)
        self.assertEqual(out["macro_other_breakdown"], {"Action_99": 1})


class TestPwinReliabilityBins(unittest.TestCase):
    def test_empty_and_nonfinite_inputs(self) -> None:
        out = build_pwin_reliability_bins([], [])
        self.assertIsNone(out["mean_p_win"])
        self.assertEqual(len(out["pwin_reliability_bins"]), 10)
        self.assertEqual(out["pwin_reliability_bins"][0]["bin_lo"], 0.0)
        self.assertEqual(out["pwin_reliability_bins"][0]["bin_hi"], 0.1)
        self.assertEqual(out["pwin_reliability_bins"][9]["bin_lo"], 0.9)
        self.assertEqual(out["pwin_reliability_bins"][9]["bin_hi"], 1.0)
        self.assertEqual(out["pwin_reliability_bins"][0]["count"], 0)
        self.assertIsNone(out["pwin_reliability_bins"][0]["mean_pred"])
        self.assertIsNone(out["pwin_reliability_bins"][0]["mean_outcome"])

        nf = build_pwin_reliability_bins([float("nan"), float("inf")], [1.0, 0.0])
        self.assertIsNone(nf["mean_p_win"])

    def test_bin_assignment_clipping_and_game_helper_parity(self) -> None:
        preds = [-0.2, 0.05, 0.25, 0.95, 1.3]
        ys = [0, 1, 0, 1, 1]
        out = build_pwin_reliability_bins(preds, ys)
        bins = out["pwin_reliability_bins"]
        self.assertEqual(bins[0]["count"], 2)  # -0.2 clipped->0.0, 0.05
        self.assertAlmostEqual(bins[0]["mean_pred"], 0.025, places=6)
        self.assertAlmostEqual(bins[0]["mean_outcome"], 0.5, places=6)
        self.assertEqual(bins[2]["count"], 1)
        self.assertAlmostEqual(bins[2]["mean_pred"], 0.25, places=6)
        self.assertAlmostEqual(bins[2]["mean_outcome"], 0.0, places=6)
        self.assertEqual(bins[9]["count"], 2)  # 0.95, 1.3 clipped->1.0
        self.assertAlmostEqual(bins[9]["mean_pred"], 0.975, places=6)
        self.assertAlmostEqual(bins[9]["mean_outcome"], 1.0, places=6)
        self.assertAlmostEqual(out["mean_p_win"], (0.0 + 0.05 + 0.25 + 0.95 + 1.0) / 5.0, places=6)

        from_games = build_pwin_reliability_from_games(
            [(0.0, [-0.2, 0.25]), (1.0, [0.05, 0.95, 1.3])]
        )
        self.assertEqual(from_games, out)

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_pwin_reliability_bins([0.1, 0.2], [1.0])


class TestRerollBossAudit(unittest.TestCase):
    def test_empty_records(self) -> None:
        out = compute_reroll_boss_audit([])
        self.assertEqual(out["total_losing_runs"], 0)
        self.assertIsNone(out["unused_rate"])
        self.assertEqual(out["by_boss"], {})

    def test_mixed_availability_metadata_and_boss_breakdown(self) -> None:
        records = [
            # Available via vouchers + $15, unused on bl_wall
            _make_pm_record(
                seed="R1",
                blind_key="bl_wall",
                blind_name="The Wall",
                dollars=15,
                extra={"used_vouchers": ["v_directors_cut"], "boss_rerolled": False},
            ),
            # Available via explicit flag, actually used on bl_wall
            _make_pm_record(
                seed="R2",
                blind_key="bl_wall",
                blind_name="The Wall",
                action_history=[
                    {
                        "action_type": POINTER_ACT_REROLL_BOSS,
                        "entity_slot": 0,
                        "card_mask": 0,
                        "target_mask": 0,
                    }
                ],
                extra={"reroll_boss_available": True},
            ),
            # Voucher present but unaffordable ($5 < $10) -> NOT available
            _make_pm_record(
                seed="R3",
                blind_key="bl_flint",
                blind_name="The Flint",
                dollars=5,
                extra={"used_vouchers": ["v_retcon"]},
            ),
            # Standard postmortem_v1 record without vouchers/mask -> unknown availability
            _make_pm_record(
                seed="R4",
                blind_key="bl_flint",
                blind_name="The Flint",
                dollars=20,
            ),
        ]
        out = compute_reroll_boss_audit(records)
        self.assertEqual(out["total_losing_runs"], 4)
        self.assertEqual(out["boss_losing_runs"], 4)
        self.assertEqual(out["availability_known_runs"], 3)
        self.assertEqual(out["availability_unknown_runs"], 1)
        self.assertEqual(out["available_runs"], 2)
        self.assertEqual(out["used_runs"], 1)
        self.assertEqual(out["unused_runs"], 1)
        self.assertAlmostEqual(out["unused_rate"], 0.5, places=6)
        self.assertEqual(out["by_boss"]["bl_wall"]["available_runs"], 2)
        self.assertEqual(out["by_boss"]["bl_wall"]["used_runs"], 1)
        self.assertEqual(out["by_boss"]["bl_wall"]["unused_runs"], 1)
        self.assertAlmostEqual(out["by_boss"]["bl_wall"]["unused_rate"], 0.5, places=6)
        self.assertEqual(out["by_boss"]["bl_flint"]["available_runs"], 0)
        self.assertEqual(out["by_boss"]["bl_flint"]["availability_unknown_runs"], 1)
        self.assertIsNone(out["by_boss"]["bl_flint"]["unused_rate"])


class TestCombatSellAttribution(unittest.TestCase):
    def test_empty_records(self) -> None:
        out = compute_combat_sell_attribution([])
        self.assertEqual(out["total_events"], 0)
        self.assertEqual(out["verdant_leaf_excluded"], 0)
        self.assertEqual(out["by_sticker_class"], {"normal": 0, "stickered": 0, "unknown": 0})

    def test_normal_vs_stickered_verdant_exclusion_and_joint_effort(self) -> None:
        be_jokers = [
            {"key": "j_joker", "eternal": False, "perishable": False, "rental": False},
            {"key": "j_rental", "eternal": False, "perishable": False, "rental": True},
        ]
        # Combat segment: select_blind -> sell slot 17 (normal, plays_after=2 -> hl=2) ->
        # play -> sell remaining slot 17 (was index 1: rental, plays_after=1 -> hl=1) -> play
        r_normal_and_rental = _make_pm_record(
            seed="S1",
            ante=6,
            blind_key="bl_wall",
            blind_name="The Wall",
            hands_left=0,
            blind_entry_jokers=be_jokers,
            final_jokers=[],
            effort_current=0.90,
            effort_retained=0.35,
            action_history=[
                {
                    "action_type": POINTER_ACT_SELECT_BLIND,
                    "entity_slot": 0,
                    "card_mask": 0,
                    "target_mask": 0,
                },
                {
                    "action_type": POINTER_ACT_SELL_JOKER,
                    "entity_slot": POINTER_JOKER_TOKEN_START,
                    "card_mask": 0,
                    "target_mask": 0,
                },
                {
                    "action_type": POINTER_ACT_PLAY,
                    "entity_slot": 0,
                    "card_mask": 1,
                    "target_mask": 0,
                },
                {
                    "action_type": POINTER_ACT_SELL_JOKER,
                    "entity_slot": POINTER_JOKER_TOKEN_START,
                    "card_mask": 0,
                    "target_mask": 0,
                },
                {
                    "action_type": POINTER_ACT_PLAY,
                    "entity_slot": 0,
                    "card_mask": 1,
                    "target_mask": 0,
                },
            ],
        )
        # Verdant Leaf combat sell MUST be excluded
        r_verdant = _make_pm_record(
            seed="S2",
            ante=8,
            blind_key="bl_final_leaf",
            blind_name="Verdant Leaf",
            hands_left=1,
            blind_entry_jokers=[
                {"key": "j_joker", "eternal": False, "perishable": False, "rental": False}
            ],
            final_jokers=[],
            action_history=[
                {
                    "action_type": POINTER_ACT_SELECT_BLIND,
                    "entity_slot": 0,
                    "card_mask": 0,
                    "target_mask": 0,
                },
                {
                    "action_type": POINTER_ACT_SELL_JOKER,
                    "entity_slot": POINTER_JOKER_TOKEN_START,
                    "card_mask": 0,
                    "target_mask": 0,
                },
            ],
        )
        # Older record without blind_entry -> classified as unknown, ante 1-3
        r_missing_be = _make_pm_record(
            seed="S3",
            ante=2,
            blind_key="bl_small",
            blind_name="Small Blind",
            is_boss=False,
            hands_left=0,
            blind_entry_jokers=None,
            action_history=[
                {
                    "action_type": POINTER_ACT_SELECT_BLIND,
                    "entity_slot": 0,
                    "card_mask": 0,
                    "target_mask": 0,
                },
                {
                    "action_type": POINTER_ACT_SELL_JOKER,
                    "entity_slot": POINTER_JOKER_TOKEN_START,
                    "card_mask": 0,
                    "target_mask": 0,
                },
                {
                    "action_type": POINTER_ACT_PLAY,
                    "entity_slot": 0,
                    "card_mask": 1,
                    "target_mask": 0,
                },
            ],
        )

        out = compute_combat_sell_attribution([r_normal_and_rental, r_verdant, r_missing_be])
        self.assertEqual(out["total_events"], 3)
        self.assertEqual(out["total_runs"], 2)
        self.assertEqual(out["verdant_leaf_excluded"], 1)
        self.assertEqual(out["events_with_blind_entry"], 2)
        self.assertEqual(
            out["by_sticker_class"],
            {"normal": 1, "stickered": 1, "unknown": 1},
        )
        self.assertEqual(out["sticker_subcounts"]["rental"], 1)
        self.assertEqual(out["by_hands_left"], {"1": 2, ">1": 1})
        self.assertEqual(out["by_ante_bucket"], {"1-3": 1, "4-5": 0, "6+": 2})
        self.assertEqual(out["by_sticker_x_hands_left"]["normal"][">1"], 1)
        self.assertEqual(out["by_sticker_x_hands_left"]["stickered"]["1"], 1)
        # Joint effort summary reports all 4 Red-Team-safe metrics together.
        je = out["joint_effort_summary"]
        self.assertEqual(je["runs"], 2)
        self.assertIsNotNone(je["final_blind_score_ratio"]["mean"])
        self.assertIsNotNone(je["final_hand_effort_current"]["mean"])
        self.assertIsNotNone(je["final_hand_effort_retained"]["mean"])
        self.assertEqual(je["joker_count_drop"]["gt_0_count"], 1)
        txt = format_postmortem_audits_text(compute_reroll_boss_audit([r_normal_and_rental]), out)
        self.assertIn("RerollBoss audit", txt)
        self.assertIn("Combat SellJoker attribution", txt)


class TestInspectPostmortemBackwardCompat(unittest.TestCase):
    def test_cli_json_preserves_existing_keys_and_adds_new_audits(self) -> None:
        mod = _load_inspect_postmortem()
        rec = _make_pm_record(
            seed="EXIT_TRAIN_99",
            blind_key="bl_wall",
            blind_name="The Wall",
            extra={"used_vouchers": ["v_directors_cut"]},
            blind_entry_jokers=[
                {"key": "j_joker", "eternal": False, "perishable": False, "rental": False}
            ],
            action_history=[
                {
                    "action_type": POINTER_ACT_SELECT_BLIND,
                    "entity_slot": 0,
                    "card_mask": 0,
                    "target_mask": 0,
                },
                {
                    "action_type": POINTER_ACT_SELL_JOKER,
                    "entity_slot": POINTER_JOKER_TOKEN_START,
                    "card_mask": 0,
                    "target_mask": 0,
                },
            ],
        )
        base_keys = set(summarize_postmortem([rec]).keys())
        with tempfile.TemporaryDirectory() as tmp:
            pm_path = Path(tmp) / "pm.jsonl.gz"
            with gzip.open(pm_path, "wt", encoding="utf-8") as fh:
                write_postmortem_record(fh, rec)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = mod.main([str(pm_path), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(base_keys.issubset(payload.keys()))
            self.assertIn("reroll_boss_audit", payload)
            self.assertIn("combat_sell_attribution", payload)
            self.assertEqual(payload["reroll_boss_audit"]["available_runs"], 1)
            self.assertEqual(payload["combat_sell_attribution"]["by_sticker_class"]["normal"], 1)

            txt_buf = io.StringIO()
            with redirect_stdout(txt_buf):
                rc_txt = mod.main([str(pm_path)])
            self.assertEqual(rc_txt, 0)
            self.assertIn("RerollBoss audit", txt_buf.getvalue())
            self.assertIn("Combat SellJoker attribution", txt_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
