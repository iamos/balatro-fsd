"""Regression tests for v39a shop_skip taxonomy and guard-override rate audit."""

from __future__ import annotations

import unittest

from balatro_fsd.review.postgame_review import (
    NONCOMBAT_EXPLORATION_ACTION_TYPES,
    NONCOMBAT_EXPLORATION_CATEGORIES,
    PointerAction,
    ReviewConfig,
    _build_review_candidates_for_row,
    build_policy_candidates,
    make_public_obs,
)

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - lightweight python env
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False


def _shop_obs_and_logits():
    ent = np.zeros((17,), dtype=np.uint64)
    ent[5] = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)
    ent[7] = 1 << 0
    ent[8] = 1 << 0
    ent[13] = 1 << 0  # SellJoker legal and policy-favored
    at_mask = (
        (1 << 5)
        | (1 << 7)
        | (1 << 8)
        | (1 << 9)
        | (1 << 10)
        | (1 << 13)
    )
    obs = make_public_obs(
        global_obs=np.zeros((211,), dtype=np.float32),
        action_type_mask=at_mask,
        entity_mask=ent,
    )
    lp_type = np.full((17,), -10.0, dtype=np.float64)
    lp_type[13] = 20.0
    lp_type[5] = 5.0
    lp_type[7] = -5.0
    lp_type[8] = -6.0
    lp_type[9] = -7.0
    lp_type[10] = -8.0
    lp_ent = np.full((17, 49), -10.0, dtype=np.float64)
    lp_ent[13, 0] = 10.0
    lp_ent[5, 0] = 2.0
    lp_ent[5, 1] = 1.5
    lp_ent[5, 2] = 1.0
    lp_ent[5, 3] = 0.5
    lp_ent[7, 0] = 0.0
    lp_ent[8, 0] = 0.0
    kwargs = dict(
        lp_type=lp_type,
        lp_ent=lp_ent,
        play_logits=np.full((256,), -10.0, dtype=np.float64),
        play_masks=np.zeros((256,), dtype=np.uint16),
        play_count=0,
        disc_logits=np.full((256,), -10.0, dtype=np.float64),
        disc_masks=np.zeros((256,), dtype=np.uint16),
        disc_count=0,
        action_type_mask=at_mask,
        entity_mask=ent,
    )
    return obs, kwargs, lp_type, lp_ent


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestShopSkipNoncombatTaxonomy(unittest.TestCase):
    def test_shop_skip_taxonomy_constants(self) -> None:
        self.assertIn("shop_skip", NONCOMBAT_EXPLORATION_CATEGORIES)
        self.assertIn("shop_decision", NONCOMBAT_EXPLORATION_CATEGORIES)
        self.assertEqual(
            NONCOMBAT_EXPLORATION_ACTION_TYPES["shop_skip"],
            frozenset({5, 7, 8, 9, 10}),
        )
        self.assertEqual(
            NONCOMBAT_EXPLORATION_ACTION_TYPES["shop_skip"],
            NONCOMBAT_EXPLORATION_ACTION_TYPES["shop_decision"],
        )

    def test_shop_skip_injection_expands_to_m8_and_excludes_new_sell_joker(self) -> None:
        obs, kwargs, lp_type, lp_ent = _shop_obs_and_logits()
        orig = PointerAction(5, 0, 0, 0)

        base = build_policy_candidates(
            orig_action=orig,
            **kwargs,
            candidates_m=2,
        )
        self.assertIn(13, {c.action.action_type for c in base})

        shop_decision = build_policy_candidates(
            orig_action=orig,
            **kwargs,
            candidates_m=2,
            noncombat_category="shop_decision",
            noncombat_candidates_m=8,
            noncombat_exploration_injection=True,
            public_obs=obs,
        )
        shop_skip = build_policy_candidates(
            orig_action=orig,
            **kwargs,
            candidates_m=2,
            noncombat_category="shop_skip",
            noncombat_candidates_m=8,
            noncombat_exploration_injection=True,
            public_obs=obs,
        )
        for injected in (shop_decision, shop_skip):
            self.assertEqual(len(injected), 8)
            self.assertTrue(injected[0].is_original)
            self.assertEqual(injected[0].action, orig)
            types = {int(c.action.action_type) for c in injected}
            self.assertNotIn(13, types)
            self.assertTrue(types.issubset({5, 7, 8, 9, 10}))
            self.assertTrue({10, 9, 7, 5, 8}.issubset(types))
        self.assertEqual(
            {c.action.as_tuple() for c in shop_skip},
            {c.action.as_tuple() for c in shop_decision},
        )

        # Original SellJoker is always retained while all non-original
        # candidates stay inside the 0-heuristic non-sell shop universe.
        orig_sell = PointerAction(13, 0, 0, 0)
        sell_kwargs = dict(kwargs)
        sell_kwargs["orig_action"] = orig_sell
        sell_skip = build_policy_candidates(
            **sell_kwargs,
            candidates_m=2,
            noncombat_category="shop_skip",
            noncombat_candidates_m=8,
            noncombat_exploration_injection=True,
            public_obs=obs,
        )
        self.assertTrue(sell_skip[0].is_original)
        self.assertEqual(sell_skip[0].action, orig_sell)
        self.assertEqual(
            sum(1 for c in sell_skip if int(c.action.action_type) == 13), 1
        )
        self.assertLessEqual(len(sell_skip), 8)
        sell_types = {int(c.action.action_type) for c in sell_skip}
        self.assertTrue({10, 9, 7, 5, 8}.issubset(sell_types))
        self.assertEqual(
            sell_types - {13}, sell_types.intersection({5, 7, 8, 9, 10})
        )

    def test_build_review_candidates_wires_shop_skip_injection(self) -> None:
        obs, kwargs, lp_type, lp_ent = _shop_obs_and_logits()
        orig = PointerAction(5, 0, 0, 0)
        decoded = {
            "logits": lp_type.reshape(1, -1),
            "entity_logits": lp_ent.reshape(1, 17, 49),
            "play_logits": np.full((1, 256), -10.0, dtype=np.float64),
            "disc_logits": np.full((1, 256), -10.0, dtype=np.float64),
        }
        cfg = ReviewConfig(
            candidates_m=2,
            rollouts_k=4,
            noncombat_candidates_m=8,
            noncombat_exploration_injection=True,
        )
        cands = _build_review_candidates_for_row(
            obs,
            orig,
            decoded,
            0,
            phase_idx=3,
            phase="shop",
            cfg=cfg,
            category="shop_skip",
        )
        self.assertLessEqual(len(cands), 8)
        self.assertGreater(len(cands), 2)
        self.assertTrue(cands[0].is_original)
        self.assertEqual(cands[0].action, orig)
        types = {int(c.action.action_type) for c in cands}
        self.assertNotIn(13, types)
        self.assertTrue({10, 9, 7, 5, 8}.issubset(types))


if __name__ == "__main__":
    unittest.main()
