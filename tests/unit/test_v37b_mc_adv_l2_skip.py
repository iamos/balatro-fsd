"""Unit tests for v37b: phantom-free MC p_win advantage, 20x p_win calibration + fast EMA warmup, L2 readout skip, and combat panic-sell telemetry."""  # noqa: E501

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    import torch.nn.functional as F

    from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker
    from balatro_fsd.training.checkpoint import (
        load_token_checkpoint,
        save_token_checkpoint,
    )
    from balatro_fsd.training.policy_math import compute_mc_pwin_advantages_2d
    from balatro_fsd.training.ppo_trainer import (
        build_ppo_optimizer,
        update_ema_state_dict,
    )
    from balatro_fsd.training.token_model import (
        PHYSICS_SKIP_PARAM_PREFIXES,
        PHYSICS_SUMMARY_DIM,
        PRIV_DIM,
        BalatroEntityTokenTransformer,
        compute_l2_readout_skip_l2_ratios,
    )
except ImportError:
    torch = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[2]
V36B_CKPT = REPO_ROOT / "artifacts" / "entity_token_v36b_seg1.pt"


def _make_dummy_inputs(
    model: BalatroEntityTokenTransformer, batch_size: int = 8, *, seed: int = 202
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


@unittest.skipIf(torch is None, "torch is required for v37b tests")
class TestV37bMcAdvL2Skip(unittest.TestCase):
    def test_phantom_free_mc_advantage_and_tail_masking(self) -> None:
        # Row 0: losing episode (done at t=3 with reward=0.0), trailing truncated step at t=4
        # Row 1: winning episode (done at t=2 with reward=1.0), trailing truncated steps at t=3..4
        # Row 2: entirely truncated episode (no done)
        dones = np.array(
            [
                [False, False, False, True, False],
                [False, False, True, False, False],
                [False, False, False, False, False],
            ],
            dtype=bool,
        )
        rewards = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        # Simulate SellJoker spiking V(s') mid-run on row 0 — MC advantage ignores V(s') entirely.
        p_win = np.array(
            [
                [0.02, 0.15, 0.85, 0.00, 0.99],
                [0.10, 0.50, 0.90, 0.25, 0.25],
                [0.30, 0.40, 0.50, 0.60, 0.70],
            ],
            dtype=np.float32,
        )
        adv, valid = compute_mc_pwin_advantages_2d(dones, rewards, p_win)
        self.assertEqual(adv.dtype, np.float32)
        self.assertEqual(valid.dtype, np.float32)

        # Losing episode: strictly <= 0.0 on all valid steps, even when p_win jumps 0.02 -> 0.85.
        self.assertTrue(np.all(valid[0, :4] == 1.0))
        self.assertTrue(np.all(adv[0, :4] <= 0.0))
        np.testing.assert_allclose(adv[0, :4], -p_win[0, :4], atol=1e-6)
        self.assertEqual(float(valid[0, 4]), 0.0)
        self.assertEqual(float(adv[0, 4]), 0.0)

        # Winning episode: strictly >= 0.0 on valid steps, 0.0 on trailing tail.
        self.assertTrue(np.all(valid[1, :3] == 1.0))
        self.assertTrue(np.all(adv[1, :3] >= 0.0))
        np.testing.assert_allclose(adv[1, :3], 1.0 - p_win[1, :3], atol=1e-6)
        self.assertTrue(np.all(valid[1, 3:] == 0.0))
        self.assertTrue(np.all(adv[1, 3:] == 0.0))

        # Entirely truncated episode: all zero.
        self.assertTrue(np.all(valid[2] == 0.0))
        self.assertTrue(np.all(adv[2] == 0.0))

        # Verify sign-preserving RMS normalization keeps losing <= 0 and tail == 0.
        adv_t = torch.from_numpy(adv.reshape(-1))
        valid_t = torch.from_numpy(valid.reshape(-1))
        rms = (
            ((adv_t * adv_t * valid_t).sum() / valid_t.sum().clamp(min=1.0)).sqrt().clamp(min=1e-4)
        )
        scaled = (adv_t / rms) * valid_t
        self.assertTrue(bool((scaled[:4] <= 0.0).all().item()))
        self.assertEqual(float(scaled[4].item()), 0.0)
        self.assertTrue(bool((scaled[5:8] >= 0.0).all().item()))
        self.assertTrue(bool((scaled[8:] == 0.0).all().item()))

    def test_pwin_20x_lr_group_trunk_grad_scale_and_fast_ema_warmup(self) -> None:
        if not V36B_CKPT.exists():
            self.skipTest(f"missing checkpoint {V36B_CKPT}")
        model_full, _cfg_f, _, _, _, _ = load_token_checkpoint(
            V36B_CKPT,
            device="cpu",
            use_ema=True,
            use_p_win_head=True,
            p_win_trunk_grad_scale=1.0,
            use_mean_pool_readout_skip=True,
            use_l2_readout_skip=True,
        )
        model_scaled, _cfg_s, _, _, _, _ = load_token_checkpoint(
            V36B_CKPT,
            device="cpu",
            use_ema=True,
            use_p_win_head=True,
            p_win_trunk_grad_scale=0.15,
            use_mean_pool_readout_skip=True,
            use_l2_readout_skip=True,
        )
        # Ensure non-zero output layer so trunk receives gradients from p_win_calib_head.
        torch.manual_seed(77)
        with torch.no_grad():
            torch.nn.init.normal_(model_full.p_win_calib_head[-1].weight, std=0.05)
            model_scaled.load_state_dict(model_full.state_dict())

        opt = build_ppo_optimizer(
            model_scaled,
            lr=1.0e-5,
            device=torch.device("cpu"),
            skip_lr_mult=5.0,
            skip_weight_decay=0.0,
            p_win_lr_mult=20.0,
        )
        self.assertEqual(len(opt.param_groups), 3)
        base_g, skip_g, pwin_g = opt.param_groups
        self.assertAlmostEqual(float(base_g["lr_mult"]), 1.0)
        self.assertAlmostEqual(float(skip_g["lr_mult"]), 5.0)
        self.assertAlmostEqual(float(skip_g["weight_decay"]), 0.0)
        self.assertAlmostEqual(float(pwin_g["lr_mult"]), 20.0)
        self.assertAlmostEqual(float(pwin_g["weight_decay"]), 0.0)
        self.assertAlmostEqual(float(pwin_g["lr"]), 2.0e-4)
        pwin_ids = {id(p) for p in pwin_g["params"]}
        skip_ids = {id(p) for p in skip_g["params"]}
        for name, p in model_scaled.named_parameters():
            if name.startswith("p_win_calib_head."):
                self.assertIn(id(p), pwin_ids, name)
                self.assertNotIn(id(p), skip_ids, name)
            elif name.startswith(("l2_pool_ln.", "l2_pool_pol_skip.", "l2_pool_val_skip.")):
                self.assertIn(id(p), skip_ids, name)
                self.assertTrue(name.startswith(PHYSICS_SKIP_PARAM_PREFIXES), name)

        # Verify forward is identical and trunk grad norm scales by exactly 0.15.
        g, groups, cats, pad, phys, _priv = _make_dummy_inputs(model_full, batch_size=8)
        targets = torch.tensor([0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        out_f = model_full(g, groups, cats, pad, physics_summary=phys, privileged=None)
        out_s = model_scaled(g, groups, cats, pad, physics_summary=phys, privileged=None)
        self.assertEqual(
            float((out_f["p_win_calib_logit"] - out_s["p_win_calib_logit"]).abs().max().item()),
            0.0,
        )
        loss_f = F.binary_cross_entropy_with_logits(out_f["p_win_calib_logit"].float(), targets)
        loss_s = F.binary_cross_entropy_with_logits(out_s["p_win_calib_logit"].float(), targets)
        loss_f.backward()
        loss_s.backward()
        gn_f = model_full.encoder.layers[0].self_attn.out_proj.weight.grad.norm().item()
        gn_s = model_scaled.encoder.layers[0].self_attn.out_proj.weight.grad.norm().item()
        self.assertGreater(gn_f, 0.0)
        self.assertAlmostEqual(gn_s / gn_f, 0.15, places=4)

        # Fast EMA warmup converges dramatically faster than 0.9985 for newly initialized p_win
        # head.
        tiny_online = torch.nn.Linear(4, 1)
        with torch.no_grad():
            tiny_online.weight.zero_()
            tiny_online.bias.zero_()
        ema_slow = {k: v.clone() for k, v in tiny_online.state_dict().items()}
        ema_fast = {k: v.clone() for k, v in tiny_online.state_dict().items()}
        warmup_keys = set(ema_fast.keys())
        x = torch.randn(16, 4)
        y = torch.zeros(16, 1)
        y[:4] = 1.0
        lin_opt = torch.optim.AdamW(tiny_online.parameters(), lr=0.1)
        for step in range(40):
            lin_opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(tiny_online(x), y)
            loss.backward()
            lin_opt.step()
            update_ema_state_dict(ema_slow, tiny_online, 0.9985)
            update_ema_state_dict(
                ema_fast, tiny_online, 0.9985, warmup_keys=warmup_keys, warmup_step=step
            )
        p_online = torch.sigmoid(F.linear(x, tiny_online.weight, tiny_online.bias)).mean().item()
        p_slow = torch.sigmoid(F.linear(x, ema_slow["weight"], ema_slow["bias"])).mean().item()
        p_fast = torch.sigmoid(F.linear(x, ema_fast["weight"], ema_fast["bias"])).mean().item()
        self.assertLess(abs(p_fast - p_online), 0.05)
        self.assertGreater(abs(p_slow - p_online), 0.15)

    def test_l2_readout_skip_zero_ulp_warmstart_and_priv_isolation(self) -> None:
        if not V36B_CKPT.exists():
            self.skipTest(f"missing checkpoint {V36B_CKPT}")
        m_base, _cfg0, _, _, _, _ = load_token_checkpoint(V36B_CKPT, device="cpu", use_ema=True)
        m_v37b, cfg1, _, _, _, _ = load_token_checkpoint(
            V36B_CKPT,
            device="cpu",
            use_ema=True,
            use_p_win_head=True,
            p_win_trunk_grad_scale=0.15,
            use_mean_pool_readout_skip=True,
            use_l2_readout_skip=True,
        )
        self.assertTrue(cfg1["use_l2_readout_skip"])
        self.assertAlmostEqual(float(cfg1["p_win_trunk_grad_scale"]), 0.15)
        self.assertEqual(compute_l2_readout_skip_l2_ratios(m_v37b), {"pol": 0.0, "val": 0.0})

        g, groups, cats, pad, phys, priv = _make_dummy_inputs(m_base, batch_size=8)
        with torch.no_grad():
            o0 = m_base(g, groups, cats, pad, physics_summary=phys, privileged=None)
            o1 = m_v37b(g, groups, cats, pad, physics_summary=phys, privileged=None)
            o0p = m_base(g, groups, cats, pad, physics_summary=phys, privileged=priv)
            o1p = m_v37b(g, groups, cats, pad, physics_summary=phys, privileged=priv)
        for key in ("features", "policy_logits", "value", "value_logits"):
            self.assertEqual(float((o0[key] - o1[key]).abs().max().item()), 0.0, key)
            self.assertEqual(float((o0p[key] - o1p[key]).abs().max().item()), 0.0, key)

        # Verify 0% privileged leakage into pol_head_in, val_head_in, p_win_calib_logit, and
        # l2_pool_*.
        priv_a = priv.clone()
        priv_b = priv.clone() * -5.0 + 3.0
        with torch.no_grad():
            oa = m_v37b(g, groups, cats, pad, physics_summary=phys, privileged=priv_a)
            ob = m_v37b(g, groups, cats, pad, physics_summary=phys, privileged=priv_b)
        for key in ("pol_head_in", "val_head_in", "p_win_calib_logit", "policy_logits"):
            self.assertEqual(float((oa[key] - ob[key]).abs().max().item()), 0.0, key)

        m_v37b.zero_grad(set_to_none=True)
        out_p = m_v37b(g, groups, cats, pad, physics_summary=phys, privileged=priv_a)
        out_p["value_priv"].sum().backward()
        for name, p in m_v37b.named_parameters():
            if name.startswith(("l2_pool_", "mean_pool_", "p_win_calib_head.")):
                self.assertTrue(
                    p.grad is None or float(p.grad.abs().max().item()) == 0.0,
                    f"privileged gradient leaked into {name}",
                )

        # Round-trip save & reload preserves use_l2_readout_skip and p_win_trunk_grad_scale.
        with tempfile.TemporaryDirectory() as td:
            out_pt = Path(td) / "v37b_test.pt"
            save_token_checkpoint(out_pt, m_v37b, cfg1, {}, {}, ema_state_dict=m_v37b.state_dict())
            m_rt, cfg_rt, _, _, _, _ = load_token_checkpoint(out_pt, device="cpu", use_ema=True)
            self.assertTrue(bool(cfg_rt["use_l2_readout_skip"]))
            self.assertAlmostEqual(float(cfg_rt["p_win_trunk_grad_scale"]), 0.15)
            self.assertTrue(bool(m_rt.use_l2_readout_skip))

    def test_combat_panic_sell_telemetry_excludes_verdant_leaf(self) -> None:
        tracker = MissedOneshotTracker()
        # Action 13 = _PTR_SELL_JOKER, Action 3 = _PTR_PLAY, phase 1 = SELECTING_HAND, phase 3 =
        # SHOP
        seeds = ["s1", "s2", "s3", "s4"]
        phases = np.array([1, 1, 1, 3], dtype=np.int64)
        play_feats = np.zeros((4, 2, 4), dtype=np.float32)  # no oneshot required
        play_counts = np.array([1, 1, 1, 0], dtype=np.int64)
        actions = np.array([13, 13, 3, 13], dtype=np.int64)
        hands_left = np.array([2, 2, 2, 0], dtype=np.int64)
        is_verdant = np.array([False, True, False, False], dtype=bool)
        tracker.record_batch(
            seeds,
            phases,
            play_feats,
            play_counts,
            actions,
            {},
            hands_left,
            is_verdant_leaf=is_verdant,
        )
        # Second panic-sell in seed s1 (also non-Verdant-Leaf)
        tracker.record_batch(
            ["s1"],
            np.array([1], dtype=np.int64),
            np.zeros((1, 2, 4), dtype=np.float32),
            np.array([1], dtype=np.int64),
            np.array([13], dtype=np.int64),
            {},
            np.array([1], dtype=np.int64),
            is_verdant_leaf=np.array([False], dtype=bool),
        )
        res = tracker.finalize([{"seed": "s1", "won": True}, {"seed": "s2", "won": False}])
        self.assertEqual(res["combat_sell_joker_count"], 2)
        self.assertEqual(res["combat_sell_joker_runs"], 1)


if __name__ == "__main__":
    unittest.main()
