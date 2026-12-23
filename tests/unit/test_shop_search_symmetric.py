"""Unit tests for symmetric KL-regularized 2-ply shop search (Fixes A+B+C)."""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch

    HAS_TORCH_STACK = True
except ModuleNotFoundError:  # pragma: no cover - lightweight env without torch/numpy
    HAS_TORCH_STACK = False

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "eval_shop_search.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("eval_shop_search_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAS_TORCH_STACK, "requires torch and numpy")
class TestShopSearchSymmetric(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_module()

    def test_symmetric_scoring_does_not_penalize_next_round(self) -> None:
        # When V(s') == V(s) == 0.5, the action with higher log_pi MUST win,
        # whether it is NextRound (unsimulated) or BuyCard (simulated 1-ply).
        chosen, follow, kind, overridden, best_s, base_s = (
            self.mod.select_shop_action_symmetric(
                base_key=(10, 0),  # NextRound
                base_value=0.50,
                base_log_pi=math.log(0.60),
                sim_1ply={(5, 31): 0.50},
                sim_1ply_log_pi={(5, 31): math.log(0.30)},
                sim_2ply={((5, 31), 6): 0.50},
                sim_2ply_log_pi={((5, 31), 6): math.log(0.30) + math.log(0.50)},
                unsim_log_pi={(10, 0): math.log(0.60), (9, 0): math.log(0.10)},
                tau=0.10,
                margin=0.0,
            )
        )
        self.assertEqual(chosen, (10, 0))
        self.assertEqual(follow, -1)
        self.assertFalse(overridden)
        self.assertEqual(kind, "stochastic")
        self.assertAlmostEqual(best_s, base_s, places=7)

    def test_symmetric_scoring_allows_override_when_value_gain_exceeds_margin(self) -> None:
        # 1-ply gain = +0.10, prior penalty = 0.10 * (log(0.3) - log(0.6)) = -0.0693
        # net advantage = +0.0307 -> blocked at margin=0.05, allowed at margin=0.02.
        res_blocked = self.mod.select_shop_action_symmetric(
            base_key=(10, 0),
            base_value=0.50,
            base_log_pi=math.log(0.60),
            sim_1ply={(5, 31): 0.60},
            sim_1ply_log_pi={(5, 31): math.log(0.30)},
            sim_2ply={},
            sim_2ply_log_pi={},
            unsim_log_pi={(10, 0): math.log(0.60)},
            tau=0.10,
            margin=0.05,
        )
        self.assertEqual(res_blocked[0], (10, 0))
        self.assertEqual(res_blocked[2], "margin_kept")
        self.assertFalse(res_blocked[3])

        res_allowed = self.mod.select_shop_action_symmetric(
            base_key=(10, 0),
            base_value=0.50,
            base_log_pi=math.log(0.60),
            sim_1ply={(5, 31): 0.60},
            sim_1ply_log_pi={(5, 31): math.log(0.30)},
            sim_2ply={},
            sim_2ply_log_pi={},
            unsim_log_pi={(10, 0): math.log(0.60)},
            tau=0.10,
            margin=0.02,
        )
        self.assertEqual(res_allowed[0], (5, 31))
        self.assertEqual(res_allowed[1], -1)
        self.assertEqual(res_allowed[2], "1ply")
        self.assertTrue(res_allowed[3])

    def test_top_k_pruning_keeps_base_and_restricts_2ply(self) -> None:
        legal_det = [6, 7, 8, 9, 14, 26, 27, 34]
        log_pi = {
            6: -0.2,
            7: -0.5,
            8: -1.0,
            9: -2.0,
            14: -1.2,
            26: -0.8,
            27: -3.5,  # base macro outside top-3
            34: -4.0,
        }
        pruned, plans = self.mod.prune_and_plan_shop_candidates(
            legal_det_macros=legal_det,
            log_pi_by_macro=log_pi,
            base_macro=27,
            top_k=3,
        )
        # Top-3 are [6, 7, 26], plus base_macro=27 retained.
        self.assertEqual(pruned, [6, 7, 26, 27])
        # Every 2-ply first action must come from pruned set.
        for a1, a2 in plans:
            if a2 >= 0:
                self.assertIn(a1, pruned)
                self.assertIn(a2, self.mod.BUYCARD_MACROS)

    def test_pointer_shop_macro_map_and_log_probs(self) -> None:
        at_mask = np.zeros((17,), dtype=bool)
        ent_mask = np.zeros((17, 49), dtype=bool)
        legacy_mask = np.zeros((36,), dtype=bool)
        # BuyCard slot 0 (31), SellJoker slot 1 (18), Voucher slot 2 (33), Reroll (9), NextRound (10)
        at_mask[[5, 7, 9, 10, 13]] = True
        ent_mask[5, 31] = True
        ent_mask[7, 33] = True
        ent_mask[13, 18] = True
        legacy_mask[[6, 14, 18, 19, 27]] = True

        p2m, m2p = self.mod.pointer_to_shop_macro_map(at_mask, ent_mask, legacy_mask)
        self.assertEqual(p2m[(5, 31)], 6)
        self.assertEqual(p2m[(13, 18)], 27)
        self.assertEqual(p2m[(7, 33)], 14)
        self.assertEqual(m2p[6], (5, 31))
        self.assertEqual(m2p[27], (13, 18))
        self.assertEqual(m2p[14], (7, 33))

        # Check exact decomposed log_prob = log_p(type) + log_p(entity | type).
        type_logits = torch.zeros((1, 17), dtype=torch.float32)
        ent_logits = torch.zeros((1, 17, 49), dtype=torch.float32)
        ent_mask[5, 32] = True  # two legal buy slots with equal logits -> log(0.5)
        log_pt, log_pe = self.mod.compute_pointer_action_log_probs(
            type_logits,
            ent_logits,
            torch.from_numpy(at_mask[None, :]),
            torch.from_numpy(ent_mask[None, :, :]),
        )
        lp_buy0 = self.mod.pointer_action_log_prob(log_pt[0], log_pe[0], 5, 31)
        lp_next = self.mod.pointer_action_log_prob(log_pt[0], log_pe[0], 10, 0)
        self.assertAlmostEqual(lp_buy0, math.log(1.0 / 5.0) + math.log(0.5), places=6)
        self.assertAlmostEqual(lp_next, math.log(1.0 / 5.0), places=6)


if __name__ == "__main__":
    unittest.main()
