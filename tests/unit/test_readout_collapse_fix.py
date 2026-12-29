"""Unit tests for the opt-in phase-separated readout adapter and head-reset audit."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from balatro_fsd.training.checkpoint import (
    load_token_checkpoint,
    save_token_checkpoint,
)
from balatro_fsd.training.ppo_trainer import (
    FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES,
    fresh_token_config,
    reset_calibration_heads,
    reset_critic_head,
    set_policy_encoder_frozen,
)
from balatro_fsd.training.token_encoder import PHYSICS_SUMMARY_DIM
from balatro_fsd.training.token_model import (
    BalatroEntityTokenTransformer,
    compute_phase_readout_adapter_l2_ratios,
    model_kwargs_from_config,
)


def _make_model(
    *,
    use_phase_readout_adapter: bool = False,
    seed: int = 123,
) -> tuple[BalatroEntityTokenTransformer, dict]:
    torch.manual_seed(seed)
    cfg = fresh_token_config(
        d_model=64,
        nhead=2,
        num_layers=4,
        dim_feedforward=128,
        policy_head_mode="pointer_v1",
        enable_subset_scorer=True,
        critic_mode="hl_gauss",
        critic_num_bins=11,
        use_post_readout_queries=True,
        num_readout_queries=2,
        readout_fuse_mode="concat",
        use_split_phase_heads=True,
        use_physics_skip=True,
        physics_skip_dim=PHYSICS_SUMMARY_DIM,
        separate_physics_skip_heads=True,
        use_nonlinear_physics_skip=True,
        use_context_conditioned_physics_skip=True,
        use_aux_survival_head=True,
        use_p_win_head=True,
        use_mean_pool_readout_skip=True,
        use_l2_readout_skip=True,
        use_phase_readout_adapter=use_phase_readout_adapter,
        use_dual_privileged_critic=True,
        obs_version="v11_zero_drop_p2",
    )
    kwargs = model_kwargs_from_config(cfg, dropout=0.0)
    model = BalatroEntityTokenTransformer(**kwargs)
    model.eval()
    return model, cfg


def _make_inputs(
    model: BalatroEntityTokenTransformer,
    *,
    batch_size: int = 4,
    combat_flags: tuple[float, ...] | None = None,
    seed: int = 7,
) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    global_feats = torch.randn(batch_size, model.global_token_dim, generator=gen)
    if combat_flags is None:
        flags = [1.0 if (i % 2 == 0) else 0.0 for i in range(batch_size)]
    else:
        flags = list(combat_flags)
    global_feats[:, 1] = torch.tensor(flags, dtype=torch.float32)
    group_feats = [
        torch.randn(
            batch_size,
            model.group_max_slots[g],
            model.group_dims[g],
            generator=gen,
        )
        for g in model.token_groups
    ]
    cat_ids = torch.zeros(
        batch_size,
        model.token_seq_len - 1,
        len(model.cat_fields),
        dtype=torch.long,
    )
    pad_mask = torch.zeros(batch_size, model.token_seq_len, dtype=torch.bool)
    priv = torch.randn(batch_size, model.priv_dim, generator=gen)
    phys = torch.randn(batch_size, model.physics_skip_dim, generator=gen)
    return {
        "global_feats": global_feats,
        "group_feats": group_feats,
        "cat_ids": cat_ids,
        "pad_mask": pad_mask,
        "privileged": priv,
        "physics_summary": phys,
    }


class TestReadoutCollapseFix(unittest.TestCase):
    def test_default_off_state_dict_and_0ulp_parity(self) -> None:
        base_model, base_cfg = _make_model(use_phase_readout_adapter=False, seed=11)
        self.assertFalse(base_cfg["use_phase_readout_adapter"])
        self.assertFalse(base_model.use_phase_readout_adapter)
        for attr in (
            "phase_readout_mp_ln",
            "phase_readout_l2_ln",
            "phase_readout_pol_combat",
            "phase_readout_pol_shop",
            "phase_readout_val_combat",
            "phase_readout_val_shop",
        ):
            self.assertIsNone(getattr(base_model, attr))
        self.assertEqual(compute_phase_readout_adapter_l2_ratios(base_model), {})

        # Verify no phase_readout keys leak into state_dict when OFF.
        sd_keys = list(base_model.state_dict().keys())
        self.assertFalse(any(k.startswith("phase_readout_") for k in sd_keys))

        # Rebuilding from config preserves exact keys and 0-ULP outputs.
        rebuilt = BalatroEntityTokenTransformer(
            **model_kwargs_from_config(base_cfg, dropout=0.0)
        )
        rebuilt.load_state_dict(base_model.state_dict())
        rebuilt.eval()
        inputs = _make_inputs(base_model, batch_size=4)
        with torch.no_grad():
            out_a = base_model(**inputs)
            out_b = rebuilt(**inputs)
        self.assertEqual(
            float((out_a["policy_logits"] - out_b["policy_logits"]).abs().max()), 0.0
        )
        self.assertEqual(float((out_a["value"] - out_b["value"]).abs().max()), 0.0)

    def test_warmstart_0ulp_and_roundtrip(self) -> None:
        base_model, base_cfg = _make_model(use_phase_readout_adapter=False, seed=17)
        inputs = _make_inputs(base_model, batch_size=4)
        with torch.no_grad():
            out_base = base_model(**inputs)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_base = Path(tmp) / "base.pt"
            save_token_checkpoint(
                ckpt_base,
                base_model,
                base_cfg,
                stats={},
                online_state={},
            )
            warm_model, warm_cfg, *_ = load_token_checkpoint(
                ckpt_base,
                device=torch.device("cpu"),
                use_phase_readout_adapter=True,
            )
            self.assertTrue(warm_model.use_phase_readout_adapter)
            self.assertTrue(warm_cfg["use_phase_readout_adapter"])
            l2_ratios = compute_phase_readout_adapter_l2_ratios(warm_model)
            self.assertEqual(
                l2_ratios,
                {
                    "pol_combat": 0.0,
                    "pol_shop": 0.0,
                    "val_combat": 0.0,
                    "val_shop": 0.0,
                },
            )
            with torch.no_grad():
                out_warm = warm_model(**inputs)
            self.assertEqual(
                float(
                    (out_base["policy_logits"] - out_warm["policy_logits"]).abs().max()
                ),
                0.0,
            )
            self.assertEqual(
                float((out_base["value"] - out_warm["value"]).abs().max()), 0.0
            )

            # Non-zero adapter weights persist across save/reload.
            with torch.no_grad():
                assert warm_model.phase_readout_pol_combat is not None
                warm_model.phase_readout_pol_combat.weight.fill_(0.01)
            ckpt_warm = Path(tmp) / "warm.pt"
            save_token_checkpoint(
                ckpt_warm,
                warm_model,
                warm_cfg,
                stats={},
                online_state={},
            )
            rt_model, rt_cfg, *_ = load_token_checkpoint(
                ckpt_warm,
                device=torch.device("cpu"),
            )
            self.assertTrue(rt_model.use_phase_readout_adapter)
            self.assertTrue(rt_cfg["use_phase_readout_adapter"])
            with torch.no_grad():
                out_before = warm_model(**inputs)
                out_after = rt_model(**inputs)
            self.assertEqual(
                float(
                    (out_before["policy_logits"] - out_after["policy_logits"])
                    .abs()
                    .max()
                ),
                0.0,
            )

    def test_phase_separated_gradients_are_disjoint_and_finite(self) -> None:
        model, _cfg = _make_model(use_phase_readout_adapter=True, seed=29)
        model.train()

        # Combat-only batch: combat adapters get finite non-zero grads, shop stay 0.
        model.zero_grad()
        c_inputs = _make_inputs(model, batch_size=2, combat_flags=(1.0, 1.0))
        c_out = model(**c_inputs)
        c_loss = c_out["policy_logits"].sum() + c_out["value_pub"].sum()
        c_loss.backward()
        assert (
            model.phase_readout_pol_combat is not None
            and model.phase_readout_pol_shop is not None
            and model.phase_readout_val_combat is not None
            and model.phase_readout_val_shop is not None
        )
        self.assertIsNotNone(model.phase_readout_pol_combat.weight.grad)
        self.assertTrue(torch.isfinite(model.phase_readout_pol_combat.weight.grad).all())
        self.assertGreater(
            float(model.phase_readout_pol_combat.weight.grad.abs().max()), 0.0
        )
        self.assertIsNotNone(model.phase_readout_val_combat.weight.grad)
        self.assertGreater(
            float(model.phase_readout_val_combat.weight.grad.abs().max()), 0.0
        )
        self.assertEqual(
            float(model.phase_readout_pol_shop.weight.grad.abs().max()), 0.0
        )
        self.assertEqual(
            float(model.phase_readout_val_shop.weight.grad.abs().max()), 0.0
        )

        # Shop-only batch: shop adapters get finite non-zero grads, combat stay 0.
        model.zero_grad()
        s_inputs = _make_inputs(model, batch_size=2, combat_flags=(0.0, 0.0))
        s_out = model(**s_inputs)
        s_loss = s_out["policy_logits"].sum() + s_out["value_pub"].sum()
        s_loss.backward()
        self.assertTrue(torch.isfinite(model.phase_readout_pol_shop.weight.grad).all())
        self.assertGreater(
            float(model.phase_readout_pol_shop.weight.grad.abs().max()), 0.0
        )
        self.assertGreater(
            float(model.phase_readout_val_shop.weight.grad.abs().max()), 0.0
        )
        self.assertEqual(
            float(model.phase_readout_pol_combat.weight.grad.abs().max()), 0.0
        )
        self.assertEqual(
            float(model.phase_readout_val_combat.weight.grad.abs().max()), 0.0
        )

    def test_head_reset_and_freeze_audit_on_split_dual_model(self) -> None:
        model, _cfg = _make_model(use_phase_readout_adapter=True, seed=31)
        # Perturb all weights so resets are observable.
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.123)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}

        # On split-phase/dual-privileged models, reset_critic_head() now resets all
        # present split-phase/dual-priv/skip value heads and returns exact names.
        self.assertIsNone(model.value_head)
        self.assertIsNone(model.critic_mlp)
        reset_critic_names = reset_critic_head(model)
        self.assertIn("value_head_combat", reset_critic_names)
        self.assertIn("value_head_shop", reset_critic_names)
        self.assertIn("value_head_priv_combat", reset_critic_names)
        self.assertIn("value_head_priv_shop", reset_critic_names)
        self.assertNotIn("value_head", reset_critic_names)
        self.assertNotIn("critic_mlp", reset_critic_names)
        after_critic = model.state_dict()
        critic_prefixes = tuple(f"{n}." for n in reset_critic_names)
        for k, v in before.items():
            if k.startswith(critic_prefixes):
                self.assertFalse(torch.equal(v, after_critic[k]), f"not reset: {k}")
            else:
                self.assertTrue(torch.equal(v, after_critic[k]), f"unexpected change: {k}")

        # reset_calibration_heads() resets ONLY p_win_calib_head & aux_survival_head.
        before_calib = {k: v.detach().clone() for k, v in model.state_dict().items()}
        reset_heads = reset_calibration_heads(model)
        self.assertEqual(reset_heads, ["p_win_calib_head", "aux_survival_head"])
        after_calib = model.state_dict()
        for k, v in before_calib.items():
            if k.startswith(("p_win_calib_head.", "aux_survival_head.")):
                self.assertFalse(torch.equal(v, after_calib[k]), f"not reset: {k}")
            else:
                self.assertTrue(torch.equal(v, after_calib[k]), f"unexpected change: {k}")

        # freeze_policy_encoder keeps critic/calib trainable and freezes policy/readout/adapter.
        trainable = set_policy_encoder_frozen(model)
        self.assertGreater(len(trainable), 0)
        for name, param in model.named_parameters():
            expected = name.startswith(FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES)
            self.assertEqual(param.requires_grad, expected, name)
            if name.startswith("phase_readout_"):
                self.assertFalse(param.requires_grad, name)


if __name__ == "__main__":
    unittest.main()
