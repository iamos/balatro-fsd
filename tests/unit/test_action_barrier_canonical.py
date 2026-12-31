"""Canonical-schema Action-Barrier commit tests (P1 #2/#3/#4)."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.action_barrier import ActionBarrierFSM, BarrierState

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _fixture_snapshot(name: str) -> dict[str, Any]:
    payload = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return copy.deepcopy(payload["snapshot"])


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class CanonicalActionBarrierTest(unittest.TestCase):
    def _assert_commits_immediately(
        self,
        kind: str,
        pre: dict[str, Any],
        post: dict[str, Any],
        *,
        source: str = "balatrobot",
    ) -> ActionBarrierFSM:
        clock = _FakeClock()
        fsm = ActionBarrierFSM(clock=clock)
        fsm.begin_dispatch(kind, pre, None)
        fsm.mark_dispatched()
        # Stale pre-action snapshot must not satisfy commit.
        self.assertEqual(
            fsm.observe(pre, None, source=source), BarrierState.AWAITING_COMMIT
        )
        clock.advance(0.01)
        self.assertEqual(
            fsm.observe(post, None, source=source), BarrierState.IDLE_READY
        )
        self.assertTrue(fsm.is_ready)
        self.assertIsNotNone(fsm.last_timing.get("commit_ms"))
        self.assertLess(float(fsm.last_timing["commit_ms"]), 500.0)
        self.assertNotIn("commit_timeout", fsm.last_diagnostic or "")
        return fsm

    def test_buycard_commits_immediately_on_canonical_shop_change(self) -> None:
        pre = _fixture_snapshot("shop")
        post = copy.deepcopy(pre)
        bought = post["shop_items"].pop(0)
        post["dollars"] = pre["dollars"] - bought["cost"]
        post["consumables"] = [bought]
        self._assert_commits_immediately("BuyCard", pre, post)

        # Free/shop-item-only change (no dollars delta) still commits via shop_fp.
        free_post = copy.deepcopy(pre)
        free_post["shop_items"] = [pre["shop_items"][1]]
        self._assert_commits_immediately("BuyCard", pre, free_post)

    def test_buy_and_use_commits_immediately(self) -> None:
        pre = _fixture_snapshot("shop")
        post = copy.deepcopy(pre)
        bought = post["shop_items"].pop(0)
        post["dollars"] = pre["dollars"] - bought["cost"]
        # Bought consumable is used immediately: consumable count stays unchanged.
        post["consumables"] = list(pre["consumables"])
        self._assert_commits_immediately("BuyAndUse", pre, post)

    def test_redeem_voucher_commits_immediately(self) -> None:
        pre = _fixture_snapshot("shop")
        pre["dollars"] = 15
        voucher = pre["shop_vouchers"][0]
        post = copy.deepcopy(pre)
        post["dollars"] = pre["dollars"] - voucher["cost"]
        post["shop_vouchers"] = []
        post["used_vouchers"] = [voucher["key"]]
        self._assert_commits_immediately("RedeemVoucher", pre, post)

        # Voucher state change without a dollars delta still commits via shop_fp.
        no_dollars = copy.deepcopy(post)
        no_dollars["dollars"] = pre["dollars"]
        self._assert_commits_immediately("RedeemVoucher", pre, no_dollars)

    def test_free_reroll_commits_immediately_via_canonical_shop_fp(self) -> None:
        pre = _fixture_snapshot("shop")
        pre["free_rerolls"] = 1
        post = copy.deepcopy(pre)
        post["free_rerolls"] = 0
        post["shop_items"] = copy.deepcopy(pre["shop_items"])
        post["shop_items"][0]["key"] = "c_magician"
        post["shop_items"][0]["name"] = "The Magician"
        self.assertEqual(post["dollars"], pre["dollars"])
        self._assert_commits_immediately("Reroll", pre, post)

        # shop_items canonical key alone (free_rerolls/dollars unchanged).
        items_only = copy.deepcopy(pre)
        items_only["shop_items"] = copy.deepcopy(pre["shop_items"])
        items_only["shop_items"][0]["key"] = "c_strength"
        self._assert_commits_immediately("Reroll", pre, items_only)

        # shop_boosters canonical key alone (free_rerolls/dollars unchanged).
        boosters_only = copy.deepcopy(pre)
        boosters_only["shop_boosters"] = copy.deepcopy(pre["shop_boosters"])
        boosters_only["shop_boosters"][0]["key"] = "p_arcana_normal_1"
        boosters_only["shop_boosters"][0]["name"] = "Arcana Pack"
        self._assert_commits_immediately("Reroll", pre, boosters_only)

    def test_pack_mega_choices_change_commits_immediately_count_invariant(self) -> None:
        pre = _fixture_snapshot("pack_opening")
        pre["pack_choices_left"] = 2
        post = copy.deepcopy(pre)
        post["pack_choices_left"] = 1
        self.assertEqual(post["pack_cards"], pre["pack_cards"])
        self._assert_commits_immediately("PickPackCard", pre, post)

    def test_pack_pick_count_invariant_composition_change_commits_immediately(self) -> None:
        pre = _fixture_snapshot("pack_opening")
        # Vendor gamestate has no pack_choices: adapter defaults to 0.
        pre["pack_choices_left"] = 0
        post = copy.deepcopy(pre)
        post["pack_cards"] = copy.deepcopy(pre["pack_cards"])
        post["pack_cards"][0]["key"] = "j_blueprint"
        post["pack_cards"][0]["name"] = "Blueprint"
        post["pack_cards"][0]["set"] = "Joker"
        self.assertEqual(len(post["pack_cards"]), len(pre["pack_cards"]))
        self.assertEqual(post["pack_choices_left"], 0)
        self._assert_commits_immediately("PickPackCard", pre, post)

        # Standard mega-pack first pick: same pack count, card added to deck.
        deck_post = copy.deepcopy(pre)
        deck_post["deck_remaining"] = int(pre["deck_remaining"]) + 1
        self._assert_commits_immediately("PickPackCard", pre, deck_post)

        # Pack card count decrease also commits.
        count_post = copy.deepcopy(pre)
        count_post["pack_cards"] = copy.deepcopy(pre["pack_cards"][1:])
        self._assert_commits_immediately("PickPackCard", pre, count_post)


if __name__ == "__main__":
    unittest.main()
