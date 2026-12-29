"""Unit tests for stratified CounterfactualDyeCollector and support telemetry."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _load_eval_module():
    path = ROOT / "scripts/eval_token_transformer.py"
    spec = importlib.util.spec_from_file_location("_test_eval_token_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_eval_token_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.obs_version = "v11_zero_drop_p2"
        self.token_groups = ("jokers", "shop", "pack", "boss")
        self.group_dims = {"jokers": 43, "shop": 44, "pack": 48, "boss": 78}
        self.global_token_dim = 252
        self.physics_summary_version = 2
        self.dummy = torch.nn.Parameter(torch.zeros(1))


class TestCounterfactualDyeStratified(unittest.TestCase):
    def test_step0_all_zero_states_do_not_starve_later_nonzero_states(self) -> None:
        eval_mod = _load_eval_module()
        model = _FakeModel()
        collector = eval_mod.CounterfactualDyeCollector(
            model, max_states=16, max_per_phase=6, max_zero_per_phase=4
        )

        def _make_batch(bsz: int, *, nonzero_global: bool = False, nonzero_h3: bool = False):
            g_t = torch.zeros(bsz, 252, dtype=torch.float32)
            if nonzero_global:
                g_t[:, 220] = 1.0
            grp_t = [
                torch.zeros(bsz, 2, 43, dtype=torch.float32),
                torch.zeros(bsz, 2, 44, dtype=torch.float32),
                torch.zeros(bsz, 2, 48, dtype=torch.float32),
                torch.zeros(bsz, 1, 78, dtype=torch.float32),
            ]
            cat_t = torch.zeros(bsz, 8, dtype=torch.long)
            pad_t = torch.zeros(bsz, 8, dtype=torch.bool)
            mask_t = torch.ones(bsz, 4, dtype=torch.bool)
            ps_t = torch.zeros(bsz, 64, dtype=torch.float32)
            if nonzero_h3:
                ps_t[:, 55] = 0.5
            return g_t, grp_t, cat_t, pad_t, mask_t, ps_t

        # Simulate step 0: 64 all-zero SelectBlind states (phase=0).
        g0, grp0, cat0, pad0, m0, ps0 = _make_batch(64)
        collector.record_batch(
            g_t=g0,
            grp_t=grp0,
            cat_t=cat0,
            pad_t=pad0,
            action_type_mask_t=m0,
            ps_t=ps0,
            phases_np=np.zeros(64, dtype=np.int64),
        )

        # Later steps: nonzero global[211:252] in phase=1 and nonzero h3_slots in phase=2.
        g1, grp1, cat1, pad1, m1, ps1 = _make_batch(10, nonzero_global=True)
        collector.record_batch(
            g_t=g1,
            grp_t=grp1,
            cat_t=cat1,
            pad_t=pad1,
            action_type_mask_t=m1,
            ps_t=ps1,
            phases_np=np.full(10, 1, dtype=np.int64),
        )
        g2, grp2, cat2, pad2, m2, ps2 = _make_batch(10, nonzero_h3=True)
        collector.record_batch(
            g_t=g2,
            grp_t=grp2,
            cat_t=cat2,
            pad_t=pad2,
            action_type_mask_t=m2,
            ps_t=ps2,
            phases_np=np.full(10, 2, dtype=np.int64),
        )

        batches = collector.build_batches()
        self.assertEqual(len(batches), 12)  # 6 from phase 1 + 6 from phase 2

        def _fake_model_out(_m, g, _grp, _cat, _pad, physics_summary=None):
            bsz = int(g.shape[0])
            logits = torch.zeros(bsz, 4, dtype=torch.float32)
            logits[:, 0] = g[:, 220] * 3.0
            if physics_summary is not None:
                logits[:, 1] = physics_summary[:, 55] * 4.0
            return {"policy_logits": logits}

        with mock.patch.object(eval_mod, "_model_out", side_effect=_fake_model_out):
            cf_tv, _gate = eval_mod.run_counterfactual_dye_probe(
                model, torch.device("cpu"), batches
            )

        assert cf_tv is not None
        self.assertEqual(cf_tv["n_states"], 12)
        self.assertEqual(cf_tv["nonzero_states"]["new_features"], 6)
        self.assertEqual(cf_tv["nonzero_states"]["h3_slots"], 6)
        self.assertAlmostEqual(cf_tv["ablated_nonzero_frac"]["new_features"], 0.5, places=6)
        self.assertAlmostEqual(cf_tv["ablated_nonzero_frac"]["h3_slots"], 0.5, places=6)
        self.assertGreater(cf_tv["new_features"], 0.0)
        self.assertGreater(cf_tv["h3_slots"], 0.0)


if __name__ == "__main__":
    unittest.main()
