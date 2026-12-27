"""Unit tests for v37a: decoupled undiscounted p_win_head, mean_pool readout skip, and sub_ent floor defense."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from balatro_fsd.diagnostics.repr_health import (
        ReprHealthCollector,
        ValueCalibrationTracker,
    )
    from balatro_fsd.schema import OperationMode
    from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy
    from balatro_fsd.training.checkpoint import (
        CRITIC_PARAM_PREFIXES,
        load_token_checkpoint,
        save_token_checkpoint,
    )
    from balatro_fsd.training.policy_math import compute_undiscounted_win_targets_2d
    from balatro_fsd.training.ppo_trainer import (
        apply_subset_ent_floor_boost,
        build_ppo_optimizer,
    )
    from balatro_fsd.training.token_model import (
        PHYSICS_SKIP_PARAM_PREFIXES,
        PHYSICS_SUMMARY_DIM,
        PRIV_DIM,
        BalatroEntityTokenTransformer,
        compute_readout_skip_l2_ratios,
    )
except ImportError:
    torch = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[2]
V36B_CKPT = REPO_ROOT / "artifacts" / "entity_token_v36b_seg1.pt"


def _make_dummy_inputs(
    model: BalatroEntityTokenTransformer, batch_size: int = 8, *, seed: int = 101
) -> tuple[
    torch.Tensor,
    list[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(batch_size, model.global_token_dim, generator=gen)
    g[:, :6] = 0.0
    g[: batch_size // 2, 1] = 1.0  # combat
    g[batch_size // 2 :, 3] = 1.0  # shop
    groups = [
        torch.randn(
            batch_size,
            model.group_max_slots[name],
            model.group_dims[name],
            generator=gen,
        )
        for name in model.token_groups
    ]
    seq_len = 1 + sum(model.group_max_slots[name] for name in model.token_groups)
    cats = torch.zeros(batch_size, seq_len - 1, len(model.cat_fields), dtype=torch.long)
    pad = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    phys = torch.randn(batch_size, PHYSICS_SUMMARY_DIM, generator=gen)
    priv = torch.randn(batch_size, PRIV_DIM, generator=gen)
    return g, groups, cats, pad, phys, priv


@unittest.skipIf(torch is None, "torch is required for v37a tests")
class TestV37aPwinReadoutSubent(unittest.TestCase):
    def test_v36b_ema_warmstart_zero_ulp(self) -> None:
        if not V36B_CKPT.exists():
            self.skipTest(f"missing checkpoint {V36B_CKPT}")
        m_base, _cfg0, _, _, _, _ = load_token_checkpoint(
            V36B_CKPT, device="cpu", use_ema=True
        )
        m_v37, cfg1, _, _, _, _ = load_token_checkpoint(
            V36B_CKPT,
            device="cpu",
            use_ema=True,
            use_p_win_head=True,
            use_mean_pool_readout_skip=True,
        )
        self.assertTrue(cfg1["use_p_win_head"])
        self.assertTrue(cfg1["use_mean_pool_readout_skip"])
        self.assertEqual(float(m_v37.mean_pool_pol_skip.weight.abs().max().item()), 0.0)
        self.assertEqual(float(m_v37.mean_pool_val_skip.weight.abs().max().item()), 0.0)
        self.assertEqual(float(m_v37.p_win_calib_head[-1].weight.abs().max().item()), 0.0)
        self.assertEqual(float(m_v37.p_win_calib_head[-1].bias.abs().max().item()), 0.0)
        self.assertEqual(
            compute_readout_skip_l2_ratios(m_v37), {"pol": 0.0, "val": 0.0}
        )

        g, groups, cats, pad, phys, priv = _make_dummy_inputs(m_base, batch_size=8)
        with torch.no_grad():
            o0 = m_base(g, groups, cats, pad, physics_summary=phys, privileged=None)
            o1 = m_v37(g, groups, cats, pad, physics_summary=phys, privileged=None)
            o0p = m_base(g, groups, cats, pad, physics_summary=phys, privileged=priv)
            o1p = m_v37(g, groups, cats, pad, physics_summary=phys, privileged=priv)

        for key in ("features", "policy_logits", "value", "value_logits"):
            self.assertEqual(float((o0[key] - o1[key]).abs().max().item()), 0.0, key)
            self.assertEqual(float((o0p[key] - o1p[key]).abs().max().item()), 0.0, key)
        self.assertTrue(torch.allclose(o1["p_win_prob"], torch.full((8,), 0.5)))

    def test_pwin_bce_grad_priv_isolation_and_ece_tracker(self) -> None:
        if not V36B_CKPT.exists():
            self.skipTest(f"missing checkpoint {V36B_CKPT}")
        model, _cfg, _, _, _, _ = load_token_checkpoint(
            V36B_CKPT,
            device="cpu",
            use_ema=True,
            use_p_win_head=True,
            use_mean_pool_readout_skip=True,
        )
        # Optimizer split places new readout-skip & p_win_calib_head in 5x/wd=0 group.
        opt = build_ppo_optimizer(
            model,
            lr=1.0e-5,
            device=torch.device("cpu"),
            skip_lr_mult=5.0,
            skip_weight_decay=0.0,
        )
        skip_ids = {id(p) for p in opt.param_groups[1]["params"]}
        for name, p in model.named_parameters():
            if name.startswith(
                (
                    "mean_pool_ln.",
                    "mean_pool_pol_skip.",
                    "mean_pool_val_skip.",
                    "p_win_calib_head.",
                )
            ):
                self.assertIn(id(p), skip_ids, f"{name} missing from skip group")
                self.assertTrue(name.startswith(PHYSICS_SKIP_PARAM_PREFIXES), name)
        self.assertIn("p_win_calib_head.", CRITIC_PARAM_PREFIXES)

        # Undiscounted win target exactness & truncated-tail masking.
        dones = np.array(
            [
                [False, False, True, False, False],
                [False, True, False, False, False],
                [False, False, False, False, False],
            ],
            dtype=bool,
        )
        rewards = np.array(
            [
                [0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        t, v = compute_undiscounted_win_targets_2d(dones, rewards)
        np.testing.assert_array_equal(t[0, :3], [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(v[0, :3], [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(v[0, 3:], [0.0, 0.0])
        np.testing.assert_array_equal(t[1, :2], [0.0, 0.0])
        np.testing.assert_array_equal(v[1, :2], [1.0, 1.0])
        np.testing.assert_array_equal(v[1, 2:], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(v[2], np.zeros(5))

        # Terminal-loss progress bonus (<0.5) must never be labelled as a win;
        # >=0.5 win reward and refused -1 keep exact semantics.
        from balatro_fsd.training.policy_math import (
            compute_aux_survival_targets_2d,
            compute_mc_pwin_advantages_2d,
        )

        dones_bonus = np.array(
            [
                [False, True],
                [False, True],
                [False, True],
                [False, True],
            ],
            dtype=bool,
        )
        rewards_bonus = np.array(
            [
                [0.0, -0.01],  # coef=0.01 negative penalty -> loss
                [0.0, -0.5],   # large negative penalty -> loss
                [0.0, 1.0],    # win reward -> win
                [0.0, -1.0],   # refused loss -> loss
            ],
            dtype=np.float32,
        )
        t_b, v_b = compute_undiscounted_win_targets_2d(dones_bonus, rewards_bonus)
        np.testing.assert_array_equal(t_b[:, 0], [0.0, 0.0, 1.0, 0.0])
        np.testing.assert_array_equal(t_b[:, 1], [0.0, 0.0, 1.0, 0.0])
        np.testing.assert_array_equal(v_b[:, 0], [1.0, 1.0, 1.0, 1.0])
        # Full-MC advantage stays <= 0 on all lost terminals (including penalty/refusal).
        pwin = np.full((4, 2), 0.4, dtype=np.float32)
        adv_b, valid_b = compute_mc_pwin_advantages_2d(
            dones_bonus, rewards_bonus, pwin
        )
        np.testing.assert_array_equal(valid_b[:, 1], [1.0, 1.0, 1.0, 1.0])
        self.assertTrue(np.all(adv_b[[0, 1, 3], 1] <= 0.0))
        np.testing.assert_allclose(adv_b[:, 1], [-0.4, -0.4, 0.6, -0.4], atol=1e-6)
        # Aux survival targets treat loss-terminal bonus as a loss (not win).
        global_2d = np.zeros((4, 2, 211), dtype=np.float32)
        global_2d[:, :, 6] = 0.25  # ante 2
        global_2d[:, :, 7] = 0.5   # round 12
        aux_t, aux_v = compute_aux_survival_targets_2d(
            global_2d, dones_bonus, rewards_bonus
        )
        np.testing.assert_array_equal(aux_t[0, :, :], np.zeros((2, 2)))
        np.testing.assert_array_equal(aux_t[1, :, :], np.zeros((2, 2)))
        np.testing.assert_array_equal(aux_t[3, :, :], np.zeros((2, 2)))
        np.testing.assert_array_equal(aux_t[2, :, :], np.ones((2, 2)))
        np.testing.assert_array_equal(aux_v[:, :, :], np.ones((4, 2, 2)))

        # fp32 BCE gradient flows into p_win_calib_head, and priv grad never leaks.
        g, groups, cats, pad, phys, priv = _make_dummy_inputs(model, batch_size=8)
        model.zero_grad(set_to_none=True)
        out = model(g, groups, cats, pad, physics_summary=phys, privileged=priv)
        y = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.float32)
        pw_loss = F.binary_cross_entropy_with_logits(
            out["p_win_calib_logit"].float(), y
        )
        self.assertEqual(pw_loss.dtype, torch.float32)
        pw_loss.backward()
        self.assertGreater(
            float(model.p_win_calib_head[-1].weight.grad.abs().max().item()), 0.0
        )

        # Activate readout skips and check zero privileged leak.
        with torch.no_grad():
            model.mean_pool_pol_skip.weight.fill_(0.01)
            model.mean_pool_val_skip.weight.fill_(0.01)
        model.zero_grad(set_to_none=True)
        out_p = model(g, groups, cats, pad, physics_summary=phys, privileged=priv)
        out_p["value_logits_priv"].float().pow(2).mean().backward()
        for name, p in model.named_parameters():
            if name.startswith(
                (
                    "encoder.",
                    "mean_pool_ln.",
                    "mean_pool_pol_skip.",
                    "mean_pool_val_skip.",
                    "p_win_calib_head.",
                )
            ):
                if p.grad is not None:
                    self.assertEqual(float(p.grad.abs().max().item()), 0.0, name)

        # ReprHealthCollector populates polE90 & valE90 cleanly.
        rh = ReprHealthCollector(model, max_blind=16, max_shop=16)
        try:
            with torch.no_grad():
                o_rh = model(g, groups, cats, pad, physics_summary=phys, privileged=None)
            rh.record_batch(o_rh, pad, np.asarray([1, 1, 1, 1, 3, 3, 3, 3]))
            summary = rh.finalize()
        finally:
            rh.close()
        self.assertIsNotNone(summary.get("policy_head_in_e90"))
        self.assertIsNotNone(summary.get("value_head_in_e90"))

        # ValueCalibrationTracker produces expected ECE on well-calibrated vs miscalibrated p_win.
        tr_good = ValueCalibrationTracker(num_bins=10)
        tr_good.record_batch(["s0", "s1"], np.asarray([0.99, 0.01], dtype=np.float32))
        ece_good = tr_good.finalize(
            [{"seed": "s0", "won": True}, {"seed": "s1", "won": False}]
        )
        self.assertLess(ece_good, 0.02)

    def test_subset_ent_floor_defense(self) -> None:
        base = 0.0002
        max_c = 0.0030
        # Below floor -> smooth bounded boost.
        b1 = apply_subset_ent_floor_boost(
            base, 0.76, floor=0.85, base_coef=base, max_coef=max_c, boost=2.0
        )
        self.assertAlmostEqual(b1, base * 1.5, places=10)
        # Repeated dips remain bounded by max_coef.
        c = base
        for _ in range(20):
            c = apply_subset_ent_floor_boost(
                c, 0.70, floor=0.85, base_coef=base, max_coef=max_c, boost=2.0
            )
        self.assertLessEqual(c, max_c)
        # At or above floor -> no boost.
        b_ok = apply_subset_ent_floor_boost(
            base, 0.88, floor=0.85, base_coef=base, max_coef=max_c, boost=2.0
        )
        self.assertAlmostEqual(b_ok, base, places=10)

    def test_rl_policy_prefers_pwin_head_and_backward_compat(self) -> None:
        if not V36B_CKPT.exists():
            self.skipTest(f"missing checkpoint {V36B_CKPT}")
        fx = REPO_ROOT / "tests" / "fixtures" / "blind_select.json"
        if not fx.exists():
            self.skipTest("missing blind_select.json fixture")
        data = json.loads(fx.read_text(encoding="utf-8"))
        snap = data.get("snapshot", data)
        mask = data.get("action_mask") or data.get("mask") or {}

        # Backward compat: v36b checkpoint without p_win_head still works cleanly.
        pol_old = TokenTransformerPolicy(V36B_CKPT, device="cpu", use_ema=True)
        self.assertFalse(pol_old.use_p_win_head)
        dec_old = pol_old.decide(snap, mask, mode=OperationMode.FSD)
        self.assertIsNotNone(dec_old.p_win)

        # New v37a checkpoint prefers p_win_calib_head sigmoid output.
        model, cfg, stats, _vm, _vs, online = load_token_checkpoint(
            V36B_CKPT,
            device="cpu",
            use_ema=True,
            use_p_win_head=True,
            use_mean_pool_readout_skip=True,
        )
        with torch.no_grad():
            model.p_win_calib_head[-1].weight.zero_()
            model.p_win_calib_head[-1].bias.fill_(1.38629436)  # sigmoid ~= 0.80
        with tempfile.TemporaryDirectory() as td:
            out_pt = Path(td) / "v37a_rt.pt"
            save_token_checkpoint(
                out_pt, model, cfg, stats=stats, online_state=online
            )
            pol_new = TokenTransformerPolicy(out_pt, device="cpu", use_ema=True)
            self.assertTrue(pol_new.use_p_win_head)
            self.assertTrue(pol_new.use_mean_pool_readout_skip)
            dec_new = pol_new.decide(snap, mask, mode=OperationMode.FSD)
            self.assertAlmostEqual(dec_new.p_win, 0.80, places=3)


if __name__ == "__main__":
    unittest.main()
