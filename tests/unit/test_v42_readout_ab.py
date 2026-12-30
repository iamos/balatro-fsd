"""CPU unit tests for v42 readout modes (legacy / replace / balance_gate)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch

from balatro_fsd.diagnostics.repr_health import (
    v42_readout_branch_norms,
    v42_readout_gate_stats,
)
from balatro_fsd.training.checkpoint import (
    CheckpointFormatError,
    load_token_checkpoint,
    save_token_checkpoint,
)
from balatro_fsd.training.ppo_trainer import (
    _classify_param_module,
    build_ppo_optimizer,
)
from balatro_fsd.training.token_model import (
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
)


def _base_cfg(**overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
        "d_model": 64,
        "nhead": 2,
        "num_layers": 2,
        "dim_feedforward": 128,
        "dropout": 0.0,
        "obs_version": "v11_zero_drop_p2",
        "policy_head_mode": "pointer_v1",
        "enable_subset_scorer": True,
        "use_split_phase_heads": True,
        "critic_mode": "hl_gauss",
        "critic_num_bins": 51,
        "value_v_min": -0.1,
        "value_v_max": 1.0,
    }
    cfg.update(overrides)
    return cfg


def _build_model(cfg: dict[str, object], seed: int = 17) -> BalatroEntityTokenTransformer:
    torch.manual_seed(seed)
    return BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg))


def _inputs(
    model: BalatroEntityTokenTransformer,
    *,
    batch_size: int = 4,
    seed: int = 23,
    combat: bool = True,
) -> dict[str, object]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    global_feats = torch.randn(
        batch_size, model.global_token_dim, generator=gen, dtype=torch.float32
    )
    global_feats[:, :6] = 0.0
    global_feats[:, 1 if combat else 3] = 1.0
    group_feats = [
        torch.randn(
            batch_size,
            model.group_max_slots[g],
            model.group_dims[g],
            generator=gen,
            dtype=torch.float32,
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
    # Mask a few entity slots to exercise masked Mean+Max pooling.
    pad_mask[:, 5:8] = True
    return {
        "global_feats": global_feats,
        "group_feats": group_feats,
        "cat_ids": cat_ids,
        "pad_mask": pad_mask,
    }


class TestV42ReadoutValidation(unittest.TestCase):
    def test_invalid_mode_and_nonfinite_gate_init_raise(self) -> None:
        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(
                **model_kwargs_from_config(_base_cfg(v42_readout_mode="bad_mode"))
            )
        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(
                **model_kwargs_from_config(
                    _base_cfg(v42_readout_mode="balance_gate", v42_readout_gate_init=float("nan"))
                )
            )
        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(
                **model_kwargs_from_config(
                    _base_cfg(v42_readout_mode="balance_gate", v42_readout_gate_init=float("inf"))
                )
            )

    def test_direct_pool_replace_alias_normalizes_to_replace(self) -> None:
        cfg = _base_cfg(v42_readout_mode="direct_pool_replace")
        kw = model_kwargs_from_config(cfg)
        self.assertEqual(kw["v42_readout_mode"], "replace")
        model = _build_model(cfg, seed=13)
        self.assertEqual(model.v42_readout_mode, "replace")
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "alias.pt"
            save_token_checkpoint(ckpt, model, cfg, {}, {})
            reloaded, reloaded_cfg, *_ = load_token_checkpoint(
                ckpt, device="cpu", v42_readout_mode="direct_pool_replace"
            )
            self.assertEqual(reloaded.v42_readout_mode, "replace")
            self.assertEqual(reloaded_cfg["v42_readout_mode"], "replace")


class TestV42LegacyMode(unittest.TestCase):
    def test_legacy_is_0ulp_identical_and_adds_no_keys(self) -> None:
        cfg_plain = _base_cfg()
        cfg_legacy = _base_cfg(v42_readout_mode="legacy", v42_readout_gate_init=-2.0)
        m_plain = _build_model(cfg_plain, seed=31).eval()
        m_legacy = _build_model(cfg_legacy, seed=31).eval()

        self.assertEqual(list(m_plain.state_dict().keys()), list(m_legacy.state_dict().keys()))
        self.assertIsNone(m_legacy.v42_readout_gate)
        self.assertFalse(any("v42_readout" in k for k in m_legacy.state_dict()))

        stats = v42_readout_gate_stats(m_legacy)
        self.assertEqual(
            stats,
            {
                "enabled": False,
                "mode": "legacy",
                "mean": None,
                "min": None,
                "max": None,
                "pct_above_50": None,
            },
        )

        inp = _inputs(m_plain, batch_size=4, seed=41)
        with torch.no_grad():
            o1 = m_plain(**inp, compute_aux_heads=False)
            o2 = m_legacy(**inp, compute_aux_heads=False)
        for key in ("features", "policy_logits", "value"):
            self.assertTrue(torch.equal(o1[key], o2[key]), key)


class TestV42ReplaceMode(unittest.TestCase):
    def test_replace_has_zero_cls_l3_dependence_and_nonzero_weights(self) -> None:
        cfg = _base_cfg(
            v42_readout_mode="replace",
            v41_cls_readout_init_std=0.0,
        )
        model = _build_model(cfg, seed=19).eval()
        self.assertTrue(model.use_v41_cls_readout)
        self.assertIsNotNone(model.v41_cls_readout_ln)
        self.assertIsNotNone(model.v41_cls_readout_proj)
        self.assertIsNone(model.v42_readout_gate)
        assert model.v41_cls_readout_proj is not None
        self.assertGreater(float(model.v41_cls_readout_proj.weight.detach().norm().item()), 0.0)

        stats = v42_readout_gate_stats(model)
        self.assertFalse(stats["enabled"])
        self.assertEqual(stats["mode"], "replace")

        inp = _inputs(model, batch_size=4, seed=29)
        with torch.no_grad():
            base_out = model(**inp, compute_aux_heads=False)
        for key in ("features", "policy_logits", "value"):
            self.assertTrue(torch.isfinite(base_out[key]).all(), key)

        # Compare clean clone vs perturbed clone of encoder.layers[-1] output to avoid
        # allocator-alignment noise from hook cloning; replace mode must give exact 0.0 diff.
        def _clone_only(_mod: torch.nn.Module, _args: tuple[object, ...], out: torch.Tensor) -> torch.Tensor:
            return out.clone()

        def _perturb_cls(_mod: torch.nn.Module, _args: tuple[object, ...], out: torch.Tensor) -> torch.Tensor:
            patched = out.clone()
            patched[:, 0, :] = patched[:, 0, :] + 123.456
            return patched

        handle_clean = model.encoder.layers[-1].register_forward_hook(_clone_only)
        try:
            with torch.no_grad():
                clean_out = model(**inp, compute_aux_heads=False)
        finally:
            handle_clean.remove()

        handle = model.encoder.layers[-1].register_forward_hook(_perturb_cls)
        try:
            with torch.no_grad():
                pert_out = model(**inp, compute_aux_heads=False)
        finally:
            handle.remove()

        for key in ("features", "policy_logits", "value"):
            self.assertEqual(float((clean_out[key] - pert_out[key]).abs().max().item()), 0.0, key)

        # Autograd check w.r.t. encoded[:, 0, :] must also be exact 0.0.
        captured: dict[str, torch.Tensor] = {}

        def _capture_enc(_mod: torch.nn.Module, _args: tuple[object, ...], out: torch.Tensor) -> torch.Tensor:
            out.retain_grad()
            captured["enc"] = out
            return out

        handle_grad = model.encoder.layers[-1].register_forward_hook(_capture_enc)
        try:
            out = model(**inp, compute_aux_heads=False)
            loss = out["features"].pow(2).mean() + out["policy_logits"].pow(2).mean() + out["value"].pow(2).mean()
            loss.backward()
        finally:
            handle_grad.remove()

        enc_grad = captured["enc"].grad
        self.assertIsNotNone(enc_grad)
        assert enc_grad is not None
        # Note: encoded[:, 0, :] can still receive zero grad from readout; verify exact 0.0.
        self.assertEqual(float(enc_grad[:, 0, :].abs().max().item()), 0.0)


class TestV42BalanceGateMode(unittest.TestCase):
    def test_gate_init_stats_and_3_adamw_steps(self) -> None:
        gate_init = -1.5
        expected_g = 1.0 / (1.0 + math.exp(-gate_init))
        cfg = _base_cfg(
            v42_readout_mode="balance_gate",
            v42_readout_gate_init=gate_init,
            v41_cls_readout_init_std=0.02,
        )
        model = _build_model(cfg, seed=53)
        self.assertTrue(model.use_v41_cls_readout)
        self.assertIsNotNone(model.v42_readout_gate)
        assert model.v42_readout_gate is not None
        assert model.v41_cls_readout_proj is not None

        stats = v42_readout_gate_stats(model)
        self.assertTrue(stats["enabled"])
        self.assertEqual(stats["mode"], "balance_gate")
        self.assertAlmostEqual(float(stats["mean"]), expected_g, delta=1e-6)
        self.assertAlmostEqual(float(stats["min"]), expected_g, delta=1e-6)
        self.assertAlmostEqual(float(stats["max"]), expected_g, delta=1e-6)
        self.assertEqual(float(stats["pct_above_50"]), 0.0)

        gate_before = model.v42_readout_gate.detach().clone()
        proj_before = model.v41_cls_readout_proj.weight.detach().clone()
        inp = _inputs(model, batch_size=6, seed=59)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        model.train()
        saw_gate_grad = False
        saw_proj_grad = False
        for _ in range(3):
            opt.zero_grad()
            out = model(**inp, compute_aux_heads=False)
            loss = out["policy_logits"].pow(2).mean() + out["value"].pow(2).mean()
            loss.backward()
            assert model.v42_readout_gate.grad is not None
            assert model.v41_cls_readout_proj.weight.grad is not None
            saw_gate_grad = saw_gate_grad or float(
                model.v42_readout_gate.grad.abs().max().item()
            ) > 0.0
            saw_proj_grad = saw_proj_grad or float(
                model.v41_cls_readout_proj.weight.grad.abs().max().item()
            ) > 0.0
            opt.step()

        self.assertTrue(saw_gate_grad)
        self.assertTrue(saw_proj_grad)
        self.assertGreater(
            float((model.v42_readout_gate.detach() - gate_before).abs().max().item()), 0.0
        )
        self.assertGreater(
            float((model.v41_cls_readout_proj.weight.detach() - proj_before).abs().max().item()), 0.0
        )

    def test_balance_gate_zero_init_std_uses_nonzero_normal_init(self) -> None:
        cfg = _base_cfg(
            v42_readout_mode="balance_gate",
            v42_readout_gate_init=-2.0,
            v41_cls_readout_init_std=0.0,
        )
        model = _build_model(cfg, seed=67)
        assert model.v41_cls_readout_proj is not None
        w = model.v41_cls_readout_proj.weight.detach()
        b = model.v41_cls_readout_proj.bias.detach()
        self.assertGreater(float(w.norm().item()), 0.0)
        self.assertAlmostEqual(float(w.std().item()), 0.02, delta=0.01)
        self.assertEqual(float(b.abs().max().item()), 0.0)


class TestV42CheckpointWarmstartAndRoundtrip(unittest.TestCase):
    def test_warmstart_from_v40_and_zero_v41_plus_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1) Synthetic V40 checkpoint (no v41_cls_readout_*, no v42_readout_gate).
            v40_cfg = _base_cfg()
            v40_model = _build_model(v40_cfg, seed=71).eval()
            v40_path = Path(td) / "v40.pt"
            save_token_checkpoint(v40_path, v40_model, v40_cfg, {}, {})

            for mode in ("replace", "balance_gate"):
                reloaded, reloaded_cfg, *_ = load_token_checkpoint(
                    v40_path,
                    device="cpu",
                    v42_readout_mode=mode,
                    v42_readout_gate_init=-2.0,
                )
                self.assertEqual(reloaded.v42_readout_mode, mode)
                self.assertEqual(reloaded_cfg["v42_readout_mode"], mode)
                self.assertTrue(reloaded.use_v41_cls_readout)
                assert reloaded.v41_cls_readout_proj is not None
                if mode == "replace":
                    self.assertGreater(
                        float(reloaded.v41_cls_readout_proj.weight.detach().norm().item()),
                        0.0,
                    )
                else:
                    self.assertIsNotNone(reloaded.v42_readout_gate)

                # Save & reload exact parity check.
                inp = _inputs(reloaded, batch_size=4, seed=73)
                with torch.no_grad():
                    out_before = reloaded(**inp, compute_aux_heads=False)
                ckpt_path = Path(td) / f"v42_{mode}.pt"
                save_token_checkpoint(ckpt_path, reloaded, reloaded_cfg, {}, {})
                payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                self.assertEqual(payload["config"]["v42_readout_mode"], mode)
                reloaded2, cfg2, *_ = load_token_checkpoint(ckpt_path, device="cpu")
                self.assertEqual(reloaded2.v42_readout_mode, mode)
                self.assertEqual(cfg2["v42_readout_mode"], mode)
                with torch.no_grad():
                    out_after = reloaded2(**inp, compute_aux_heads=False)
                for key in ("features", "policy_logits", "value"):
                    self.assertTrue(torch.equal(out_before[key], out_after[key]), f"{mode}:{key}")

            # 2) Synthetic V41 checkpoint with ALL-ZERO v41_cls_readout_proj.weight -> replace.
            v41_cfg = _base_cfg(use_v41_cls_readout=True, v41_cls_readout_init_std=0.0)
            v41_model = _build_model(v41_cfg, seed=79).eval()
            assert v41_model.v41_cls_readout_proj is not None
            self.assertEqual(
                float(v41_model.v41_cls_readout_proj.weight.detach().abs().max().item()),
                0.0,
            )
            v41_path = Path(td) / "v41_zero.pt"
            save_token_checkpoint(v41_path, v41_model, v41_cfg, {}, {})

            upgraded, upgraded_cfg, *_ = load_token_checkpoint(
                v41_path,
                device="cpu",
                v42_readout_mode="replace",
            )
            self.assertEqual(upgraded.v42_readout_mode, "replace")
            self.assertEqual(upgraded_cfg["v42_readout_mode"], "replace")
            assert upgraded.v41_cls_readout_proj is not None
            self.assertGreater(
                float(upgraded.v41_cls_readout_proj.weight.detach().norm().item()),
                0.0,
            )

            # 3) Corrupt v42_readout_mode in checkpoint config raises CheckpointFormatError.
            bad_path = Path(td) / "bad_v42.pt"
            bad_payload = torch.load(v40_path, map_location="cpu", weights_only=True)
            bad_payload["config"]["v42_readout_mode"] = "invalid_mode"
            torch.save(bad_payload, bad_path)
            with self.assertRaises(CheckpointFormatError):
                load_token_checkpoint(bad_path, device="cpu")


class TestV42BranchNormalizationAndDiagnostics(unittest.TestCase):
    def test_branch_ln_invariant_to_10x_layer_tap_scale(self) -> None:
        for mode in ("replace", "balance_gate"):
            cfg = _base_cfg(
                v42_readout_mode=mode,
                v42_readout_gate_init=-2.0,
                v41_cls_readout_init_std=0.02,
            )
            model = _build_model(cfg, seed=83).eval()
            batch_size = 4
            seq_len = model.token_seq_len
            gen = torch.Generator(device="cpu").manual_seed(89)
            tap0 = torch.randn(batch_size, seq_len, model.d_model, generator=gen)
            encoded = torch.randn(batch_size, seq_len, model.d_model, generator=gen)
            full_pad_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
            full_pad_mask[:, 5:8] = True

            with torch.no_grad():
                base_norm = model._compute_v41_cls_readout(
                    [tap0], encoded, full_pad_mask, normalize_branches=True
                )
                scaled_norm = model._compute_v41_cls_readout(
                    [tap0 * 10.0], encoded, full_pad_mask, normalize_branches=True
                )
                base_raw = model._compute_v41_cls_readout(
                    [tap0], encoded, full_pad_mask, normalize_branches=False
                )
                scaled_raw = model._compute_v41_cls_readout(
                    [tap0 * 10.0], encoded, full_pad_mask, normalize_branches=False
                )

            norm_diff = float((base_norm - scaled_norm).abs().max().item())
            raw_diff = float((base_raw - scaled_raw).abs().max().item())
            # LayerNorm eps=1e-5 shifts 10x-scaled small-variance mean_pool by ~1e-4.
            self.assertLess(norm_diff, 5e-4, f"{mode}: norm_diff={norm_diff}")
            self.assertGreater(raw_diff, 1e-2, f"{mode}: raw_diff={raw_diff}")
            self.assertLess(norm_diff, raw_diff * 0.05, f"{mode}: {norm_diff} vs {raw_diff}")

    def test_balance_gate_normalizes_cls_and_pooled_before_blend(self) -> None:
        cfg = _base_cfg(
            v42_readout_mode="balance_gate",
            v42_readout_gate_init=-2.0,
            v41_cls_readout_init_std=0.02,
        )
        model = _build_model(cfg, seed=97).eval()
        inp = _inputs(model, batch_size=4, seed=101)

        def _scale_cls(scale: float):
            def _hook(
                _mod: torch.nn.Module,
                _args: tuple[object, ...],
                out: torch.Tensor,
            ) -> torch.Tensor:
                patched = out.clone()
                patched[:, 0, :] = patched[:, 0, :] * scale
                return patched

            return _hook

        target = model.encoder.norm if model.encoder.norm is not None else model.encoder.layers[-1]
        h1 = target.register_forward_hook(_scale_cls(1.0))
        try:
            with torch.no_grad():
                o1 = model(**inp, compute_aux_heads=False)
        finally:
            h1.remove()

        h10 = target.register_forward_hook(_scale_cls(10.0))
        try:
            with torch.no_grad():
                o10 = model(**inp, compute_aux_heads=False)
        finally:
            h10.remove()

        for key in ("features", "policy_logits", "value"):
            diff = float((o1[key] - o10[key]).abs().max().item())
            self.assertLess(diff, 1e-4, key)

    def test_replace_normalizes_context_fuse_residual_scale_invariant(self) -> None:
        cfg_replace = _base_cfg(
            v42_readout_mode="replace",
            v41_cls_readout_init_std=0.02,
        )
        model_rep = _build_model(cfg_replace, seed=109).eval()
        self.assertIsNotNone(model_rep.context_fuse)
        assert model_rep.context_fuse is not None
        with torch.no_grad():
            torch.nn.init.normal_(model_rep.context_fuse.weight, std=0.05)
            model_rep.context_fuse.bias.zero_()
            base_w = model_rep.context_fuse.weight.detach().clone()

        inp = _inputs(model_rep, batch_size=4, seed=113)
        with torch.no_grad():
            cls_rep_1 = model_rep._encode_sequence_with_readout(**inp)[0]
            model_rep.context_fuse.weight.copy_(base_w * 10.0)
            cls_rep_10 = model_rep._encode_sequence_with_readout(**inp)[0]

        rep_diff = float((cls_rep_1 - cls_rep_10).abs().max().item())
        self.assertLess(rep_diff, 1e-4, f"replace context_fuse diff={rep_diff}")

        # Legacy mode must remain unnormalized / unaffected by replace-mode fix.
        cfg_legacy = _base_cfg(v42_readout_mode="legacy")
        model_leg = _build_model(cfg_legacy, seed=109).eval()
        self.assertIsNotNone(model_leg.context_fuse)
        assert model_leg.context_fuse is not None
        with torch.no_grad():
            model_leg.context_fuse.weight.copy_(base_w)
            model_leg.context_fuse.bias.zero_()
            cls_leg_1 = model_leg._encode_sequence_with_readout(**inp)[0]
            model_leg.context_fuse.weight.copy_(base_w * 10.0)
            cls_leg_10 = model_leg._encode_sequence_with_readout(**inp)[0]

        leg_diff = float((cls_leg_1 - cls_leg_10).abs().max().item())
        self.assertGreater(leg_diff, 1e-2, f"legacy context_fuse diff={leg_diff}")

    def test_v42_readout_branch_norms_all_modes(self) -> None:
        expected_keys = {
            "mode",
            "cls_l3_norm",
            "pooled_norm",
            "final_cls_norm",
            "pooled_to_cls_ratio",
        }
        for mode in ("legacy", "replace", "balance_gate"):
            cfg = _base_cfg(
                v42_readout_mode=mode,
                v42_readout_gate_init=-2.0,
                v41_cls_readout_init_std=0.02,
            )
            model = _build_model(cfg, seed=103).eval()
            inp = _inputs(model, batch_size=4, seed=107)
            stats = v42_readout_branch_norms(
                model,
                inp["global_feats"],
                inp["group_feats"],
                inp["cat_ids"],
                inp["pad_mask"],
            )
            self.assertEqual(set(stats.keys()), expected_keys)
            self.assertEqual(stats["mode"], mode)
            for k in ("cls_l3_norm", "pooled_norm", "final_cls_norm", "pooled_to_cls_ratio"):
                val = float(stats[k])
                self.assertTrue(math.isfinite(val), f"{mode}:{k}={val}")
                self.assertGreater(val, 0.0, f"{mode}:{k}={val}")


class TestV42EncoderSymmetryAndReinit(unittest.TestCase):
    def test_fresh_encoder_layers_have_distinct_weights(self) -> None:
        model = _build_model(_base_cfg(num_layers=2), seed=131)
        layer0 = model.encoder.layers[0]
        layer1 = model.encoder.layers[1]
        self.assertFalse(
            torch.allclose(
                layer0.self_attn.in_proj_weight,
                layer1.self_attn.in_proj_weight,
            )
        )
        self.assertFalse(
            torch.allclose(
                layer0.linear1.weight,
                layer1.linear1.weight,
            )
        )

    def test_reinit_v42_readout_overrides_nonzero_v41_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            v41_cfg = _base_cfg(
                use_v41_cls_readout=True,
                v41_cls_readout_init_std=0.02,
            )
            v41_model = _build_model(v41_cfg, seed=137).eval()
            assert v41_model.v41_cls_readout_proj is not None
            assert v41_model.v41_cls_readout_ln is not None
            with torch.no_grad():
                v41_model.v41_cls_readout_ln.weight.fill_(1.75)
                v41_model.v41_cls_readout_ln.bias.fill_(-0.25)
                v41_model.v41_cls_readout_proj.weight.fill_(0.1234)
                v41_model.v41_cls_readout_proj.bias.fill_(0.5678)
            src_ln_w = v41_model.v41_cls_readout_ln.weight.detach().clone()
            src_ln_b = v41_model.v41_cls_readout_ln.bias.detach().clone()
            src_proj_w = v41_model.v41_cls_readout_proj.weight.detach().clone()
            src_proj_b = v41_model.v41_cls_readout_proj.bias.detach().clone()

            ckpt_path = Path(td) / "v41_nonzero.pt"
            save_token_checkpoint(ckpt_path, v41_model, v41_cfg, {}, {})

            for mode in ("replace", "balance_gate"):
                # reinit_v42_readout=False preserves source weights exactly.
                kept, *_ = load_token_checkpoint(
                    ckpt_path,
                    device="cpu",
                    v42_readout_mode=mode,
                    v42_readout_gate_init=-1.75,
                    reinit_v42_readout=False,
                )
                assert kept.v41_cls_readout_ln is not None
                assert kept.v41_cls_readout_proj is not None
                self.assertTrue(torch.equal(kept.v41_cls_readout_ln.weight, src_ln_w))
                self.assertTrue(torch.equal(kept.v41_cls_readout_ln.bias, src_ln_b))
                self.assertTrue(torch.equal(kept.v41_cls_readout_proj.weight, src_proj_w))
                self.assertTrue(torch.equal(kept.v41_cls_readout_proj.bias, src_proj_b))

                # reinit_v42_readout=True resets LN, proj (weight + bias), and balance_gate gate.
                reset, *_ = load_token_checkpoint(
                    ckpt_path,
                    device="cpu",
                    v42_readout_mode=mode,
                    v42_readout_gate_init=-1.75,
                    reinit_v42_readout=True,
                )
                assert reset.v41_cls_readout_ln is not None
                assert reset.v41_cls_readout_proj is not None
                self.assertTrue(
                    torch.equal(
                        reset.v41_cls_readout_ln.weight,
                        torch.ones_like(src_ln_w),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        reset.v41_cls_readout_ln.bias,
                        torch.zeros_like(src_ln_b),
                    )
                )
                self.assertFalse(torch.allclose(reset.v41_cls_readout_proj.weight, src_proj_w))
                self.assertGreater(
                    float(reset.v41_cls_readout_proj.weight.detach().norm().item()),
                    0.0,
                )
                self.assertEqual(
                    float(reset.v41_cls_readout_proj.bias.detach().abs().max().item()),
                    0.0,
                )
                if mode == "balance_gate":
                    assert reset.v42_readout_gate is not None
                    self.assertTrue(
                        torch.allclose(
                            reset.v42_readout_gate,
                            torch.full_like(reset.v42_readout_gate, -1.75),
                        )
                    )

            # Also verify replace mode with init_std=0.0 uses xavier_normal_(gain=0.5) and balance_gate resets existing non-init gate.
            gate_cfg = _base_cfg(
                v42_readout_mode="balance_gate",
                v42_readout_gate_init=-2.0,
                v41_cls_readout_init_std=0.0,
            )
            gate_model = _build_model(gate_cfg, seed=139).eval()
            assert gate_model.v42_readout_gate is not None
            assert gate_model.v41_cls_readout_proj is not None
            with torch.no_grad():
                gate_model.v42_readout_gate.fill_(3.5)
                gate_model.v41_cls_readout_proj.weight.fill_(0.25)
                gate_model.v41_cls_readout_proj.bias.fill_(0.5)
            gate_ckpt = Path(td) / "v42_gate_trained.pt"
            save_token_checkpoint(gate_ckpt, gate_model, gate_cfg, {}, {})

            gate_kept, *_ = load_token_checkpoint(
                gate_ckpt,
                device="cpu",
                v42_readout_gate_init=-1.25,
                reinit_v42_readout=False,
            )
            assert gate_kept.v42_readout_gate is not None
            self.assertTrue(
                torch.allclose(
                    gate_kept.v42_readout_gate,
                    torch.full_like(gate_kept.v42_readout_gate, 3.5),
                )
            )

            gate_reset, *_ = load_token_checkpoint(
                gate_ckpt,
                device="cpu",
                v42_readout_gate_init=-1.25,
                reinit_v42_readout=True,
            )
            assert gate_reset.v42_readout_gate is not None
            assert gate_reset.v41_cls_readout_proj is not None
            self.assertTrue(
                torch.allclose(
                    gate_reset.v42_readout_gate,
                    torch.full_like(gate_reset.v42_readout_gate, -1.25),
                )
            )
            self.assertFalse(
                torch.allclose(
                    gate_reset.v41_cls_readout_proj.weight,
                    torch.full_like(gate_reset.v41_cls_readout_proj.weight, 0.25),
                )
            )
            self.assertEqual(
                float(gate_reset.v41_cls_readout_proj.bias.detach().abs().max().item()),
                0.0,
            )


class TestV42DecoupledReadout(unittest.TestCase):
    @staticmethod
    def _decoupled_cfg(**overrides: object) -> dict[str, object]:
        cfg = _base_cfg(
            v42_readout_mode="balance_gate",
            v42_readout_gate_init=-2.0,
            v41_cls_readout_init_std=0.02,
            use_v42_decoupled_readout=True,
        )
        cfg.update(overrides)
        return cfg

    def test_decoupled_validation_modes_and_state_keys(self) -> None:
        for mode in ("legacy", "replace", "balance_gate"):
            with self.subTest(mode=mode):
                cfg = self._decoupled_cfg(v42_readout_mode=mode)
                model = _build_model(cfg, seed=211).eval()
                self.assertTrue(model.use_v42_decoupled_readout)
                self.assertTrue(model.use_v41_cls_readout)
                self.assertIsNone(model.v41_cls_readout_proj)
                self.assertIsNotNone(model.pol_readout_proj)
                self.assertIsNotNone(model.val_readout_proj)
                keys = set(model.state_dict().keys())
                self.assertIn("pol_readout_proj.weight", keys)
                self.assertIn("val_readout_proj.weight", keys)
                self.assertNotIn("v41_cls_readout_proj.weight", keys)
                if mode == "balance_gate":
                    self.assertIsNone(model.v42_readout_gate)
                    self.assertIsNotNone(model.v42_pol_readout_gate)
                    self.assertIsNotNone(model.v42_val_readout_gate)
                    self.assertIn("v42_pol_readout_gate", keys)
                    self.assertIn("v42_val_readout_gate", keys)
                    self.assertNotIn("v42_readout_gate", keys)
                else:
                    self.assertIsNone(model.v42_pol_readout_gate)
                    self.assertIsNone(model.v42_val_readout_gate)
                inp = _inputs(model, batch_size=3, seed=223)
                with torch.no_grad():
                    out = model(**inp, compute_aux_heads=False)
                for key in ("features", "policy_logits", "value", "pol_head_in", "val_head_in"):
                    self.assertTrue(torch.isfinite(out[key]).all(), f"{mode}:{key}")

        # Decoupled legacy auto-enables use_v41_cls_readout even if caller passed False.
        cfg = self._decoupled_cfg(v42_readout_mode="legacy", use_v41_cls_readout=False)
        model = _build_model(cfg, seed=227)
        self.assertTrue(model.use_v41_cls_readout)

    def test_reinit_from_v41_checkpoint_and_gradient_decoupling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            v41_cfg = _base_cfg(
                use_v41_cls_readout=True,
                v41_cls_readout_init_std=0.02,
            )
            v41_model = _build_model(v41_cfg, seed=229).eval()
            assert v41_model.v41_cls_readout_proj is not None
            assert v41_model.v41_cls_readout_ln is not None
            with torch.no_grad():
                v41_model.v41_cls_readout_ln.weight.fill_(1.75)
                v41_model.v41_cls_readout_ln.bias.fill_(-0.25)
                v41_model.v41_cls_readout_proj.weight.fill_(0.1234)
                v41_model.v41_cls_readout_proj.bias.fill_(0.5678)
            ckpt = Path(td) / "v41.pt"
            save_token_checkpoint(ckpt, v41_model, v41_cfg, {}, {})

            model, cfg, *_ = load_token_checkpoint(
                ckpt,
                device="cpu",
                v42_readout_mode="balance_gate",
                v42_readout_gate_init=-2.0,
                use_v42_decoupled_readout=True,
                reinit_v42_readout=True,
                v41_cls_readout_init_std=0.02,
            )
            self.assertTrue(model.use_v42_decoupled_readout)
            self.assertTrue(model.use_v41_cls_readout)
            self.assertTrue(cfg["use_v42_decoupled_readout"])
            assert model.pol_readout_proj is not None
            assert model.val_readout_proj is not None
            assert model.v42_pol_readout_gate is not None
            assert model.v42_val_readout_gate is not None
            assert model.v41_cls_readout_ln is not None
            self.assertIsNone(model.v41_cls_readout_proj)
            self.assertIsNone(model.v42_readout_gate)
            for proj in (model.pol_readout_proj, model.val_readout_proj):
                w = proj.weight.detach()
                self.assertGreater(float(w.norm().item()), 0.0)
                self.assertAlmostEqual(float(w.std().item()), 0.02, delta=0.01)
                self.assertEqual(float(proj.bias.detach().abs().max().item()), 0.0)
            self.assertTrue(
                torch.equal(
                    model.v42_pol_readout_gate,
                    torch.full_like(model.v42_pol_readout_gate, -2.0),
                )
            )
            self.assertTrue(
                torch.equal(
                    model.v42_val_readout_gate,
                    torch.full_like(model.v42_val_readout_gate, -2.0),
                )
            )
            self.assertTrue(
                torch.equal(
                    model.v41_cls_readout_ln.weight,
                    torch.ones_like(model.v41_cls_readout_ln.weight),
                )
            )
            self.assertEqual(
                float(model.v41_cls_readout_ln.bias.detach().abs().max().item()),
                0.0,
            )

            inp = _inputs(model, batch_size=4, seed=233)
            model.train()
            model.zero_grad(set_to_none=True)
            out = model(**inp, compute_aux_heads=False)
            policy_loss = out["policy_logits"].pow(2).mean() + out["features"].pow(2).mean()
            policy_loss.backward()
            pol_grad = model.pol_readout_proj.weight.grad
            self.assertIsNotNone(pol_grad)
            assert pol_grad is not None
            self.assertTrue(torch.isfinite(pol_grad).all())
            self.assertGreater(float(pol_grad.abs().max().item()), 0.0)
            pol_gate_grad = model.v42_pol_readout_gate.grad
            self.assertIsNotNone(pol_gate_grad)
            assert pol_gate_grad is not None
            self.assertTrue(torch.isfinite(pol_gate_grad).all())
            self.assertGreater(float(pol_gate_grad.abs().max().item()), 0.0)
            self.assertTrue(
                model.val_readout_proj.weight.grad is None
                or float(model.val_readout_proj.weight.grad.abs().max().item()) == 0.0
            )
            self.assertTrue(
                model.v42_val_readout_gate.grad is None
                or float(model.v42_val_readout_gate.grad.abs().max().item()) == 0.0
            )

            model.zero_grad(set_to_none=True)
            out = model(**inp, compute_aux_heads=False)
            value_loss = out["value"].pow(2).mean() + out["value_logits"].pow(2).mean()
            value_loss.backward()
            val_grad = model.val_readout_proj.weight.grad
            self.assertIsNotNone(val_grad)
            assert val_grad is not None
            self.assertTrue(torch.isfinite(val_grad).all())
            self.assertGreater(float(val_grad.abs().max().item()), 0.0)
            val_gate_grad = model.v42_val_readout_gate.grad
            self.assertIsNotNone(val_gate_grad)
            assert val_gate_grad is not None
            self.assertTrue(torch.isfinite(val_gate_grad).all())
            self.assertGreater(float(val_gate_grad.abs().max().item()), 0.0)
            self.assertTrue(
                model.pol_readout_proj.weight.grad is None
                or float(model.pol_readout_proj.weight.grad.abs().max().item()) == 0.0
            )
            self.assertTrue(
                model.v42_pol_readout_gate.grad is None
                or float(model.v42_pol_readout_gate.grad.abs().max().item()) == 0.0
            )

    def test_decoupled_optimizer_groups_step_and_module_classification(self) -> None:
        model = _build_model(self._decoupled_cfg(), seed=239)
        for name in (
            "pol_readout_proj.weight",
            "val_readout_proj.weight",
            "v42_pol_readout_gate",
            "v42_val_readout_gate",
        ):
            self.assertEqual(_classify_param_module(name), "readout", name)

        opt = build_ppo_optimizer(
            model,
            lr=1.5e-6,
            device=torch.device("cpu"),
            v41_adapter_lr_mult=5.0,
            base_weight_decay=1e-4,
        )
        meta: dict[int, tuple[float, float, float]] = {}
        for group in opt.param_groups:
            for param in group["params"]:
                meta[id(param)] = (
                    float(group["lr"]),
                    float(group["lr_mult"]),
                    float(group["weight_decay"]),
                )
        named = dict(model.named_parameters())
        for name in ("pol_readout_proj.weight", "val_readout_proj.weight"):
            lr, lr_mult, wd = meta[id(named[name])]
            self.assertAlmostEqual(lr, 7.5e-6)
            self.assertAlmostEqual(lr_mult, 5.0)
            self.assertAlmostEqual(wd, 1e-4)
        for name in (
            "pol_readout_proj.bias",
            "val_readout_proj.bias",
            "v42_pol_readout_gate",
            "v42_val_readout_gate",
        ):
            lr, lr_mult, wd = meta[id(named[name])]
            self.assertAlmostEqual(lr, 7.5e-6)
            self.assertAlmostEqual(lr_mult, 5.0)
            self.assertEqual(wd, 0.0)
        for name in ("v41_cls_readout_ln.weight", "v41_cls_readout_ln.bias"):
            lr, lr_mult, wd = meta[id(named[name])]
            self.assertAlmostEqual(lr, 7.5e-6)
            self.assertEqual(wd, 0.0)

        before = {
            name: named[name].detach().clone()
            for name in (
                "pol_readout_proj.weight",
                "val_readout_proj.weight",
                "v42_pol_readout_gate",
                "v42_val_readout_gate",
            )
        }
        inp = _inputs(model, batch_size=4, seed=241)
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(**inp, compute_aux_heads=False)
        loss = (
            out["policy_logits"].pow(2).mean()
            + out["features"].pow(2).mean()
            + out["value"].pow(2).mean()
            + out["value_logits"].pow(2).mean()
        )
        loss.backward()
        for name in before:
            grad = named[name].grad
            self.assertIsNotNone(grad, name)
            assert grad is not None
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(float(grad.abs().max().item()), 0.0, name)
        opt.step()
        for name, old in before.items():
            delta = float((named[name].detach() - old).abs().max().item())
            self.assertGreater(delta, 0.0, name)
            self.assertTrue(torch.isfinite(named[name]).all(), name)

    def test_decoupled_resume_preserves_weights_and_outputs_bit_exact(self) -> None:
        cfg = self._decoupled_cfg()
        model = _build_model(cfg, seed=251).eval()
        assert model.v42_pol_readout_gate is not None
        assert model.v42_val_readout_gate is not None
        with torch.no_grad():
            model.v42_pol_readout_gate.copy_(
                torch.linspace(-1.5, -0.5, model.v42_pol_readout_gate.numel())
            )
            model.v42_val_readout_gate.copy_(
                torch.linspace(0.5, 1.5, model.v42_val_readout_gate.numel())
            )
        inp = _inputs(model, batch_size=4, seed=257)
        with torch.no_grad():
            out_before = model(**inp, compute_aux_heads=False)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "decoupled_seg1.pt"
            save_token_checkpoint(path, model, cfg, {}, {})
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertTrue(payload["config"]["use_v42_decoupled_readout"])
            reloaded, cfg2, *_ = load_token_checkpoint(
                path, device="cpu", reinit_v42_readout=False
            )
            self.assertTrue(reloaded.use_v42_decoupled_readout)
            self.assertTrue(cfg2["use_v42_decoupled_readout"])
            for key, tensor in model.state_dict().items():
                self.assertTrue(
                    torch.equal(tensor, reloaded.state_dict()[key]), key
                )
            with torch.no_grad():
                out_after = reloaded(**inp, compute_aux_heads=False)
            for key in out_before:
                if isinstance(out_before[key], torch.Tensor):
                    self.assertTrue(
                        torch.equal(out_before[key], out_after[key]), key
                    )

    def test_decoupled_legacy_proj_and_gate_warmstart_without_reinit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            legacy_cfg = _base_cfg(
                use_v41_cls_readout=True,
                v41_cls_readout_init_std=0.02,
                v42_readout_mode="balance_gate",
                v42_readout_gate_init=-2.0,
            )
            legacy_model = _build_model(legacy_cfg, seed=263).eval()
            assert legacy_model.v41_cls_readout_proj is not None
            assert legacy_model.v42_readout_gate is not None
            with torch.no_grad():
                legacy_model.v41_cls_readout_proj.weight.fill_(0.03125)
                legacy_model.v41_cls_readout_proj.bias.fill_(0.0625)
                legacy_model.v42_readout_gate.fill_(2.5)
            ckpt = Path(td) / "legacy_balance_gate.pt"
            save_token_checkpoint(ckpt, legacy_model, legacy_cfg, {}, {})

            model, *_ = load_token_checkpoint(
                ckpt,
                device="cpu",
                use_v42_decoupled_readout=True,
                v42_readout_gate_init=-1.25,
                reinit_v42_readout=False,
            )
            assert model.pol_readout_proj is not None
            assert model.val_readout_proj is not None
            assert model.v42_pol_readout_gate is not None
            assert model.v42_val_readout_gate is not None
            for proj in (model.pol_readout_proj, model.val_readout_proj):
                self.assertTrue(
                    torch.equal(
                        proj.weight,
                        torch.full_like(proj.weight, 0.03125),
                    )
                )
                self.assertTrue(
                    torch.equal(proj.bias, torch.full_like(proj.bias, 0.0625))
                )
            for gate in (model.v42_pol_readout_gate, model.v42_val_readout_gate):
                self.assertTrue(torch.equal(gate, torch.full_like(gate, 2.5)))

    def test_decoupled_telemetry_stats_and_branch_norms(self) -> None:
        model = _build_model(self._decoupled_cfg(), seed=269).eval()
        assert model.v42_pol_readout_gate is not None
        assert model.v42_val_readout_gate is not None
        with torch.no_grad():
            model.v42_pol_readout_gate.fill_(-1.0)
            model.v42_val_readout_gate.fill_(1.0)
        stats = v42_readout_gate_stats(model)
        self.assertTrue(stats["enabled"])
        self.assertTrue(stats["decoupled"])
        self.assertEqual(stats["mode"], "balance_gate")
        g_pol = 1.0 / (1.0 + math.exp(1.0))
        g_val = 1.0 / (1.0 + math.exp(-1.0))
        self.assertAlmostEqual(float(stats["pol_mean"]), g_pol, delta=1e-6)
        self.assertAlmostEqual(float(stats["val_mean"]), g_val, delta=1e-6)
        self.assertAlmostEqual(float(stats["mean"]), (g_pol + g_val) / 2.0, delta=1e-6)
        self.assertAlmostEqual(float(stats["pol_pct_above_50"]), 0.0)
        self.assertAlmostEqual(float(stats["val_pct_above_50"]), 100.0)

        inp = _inputs(model, batch_size=4, seed=271)
        norms = v42_readout_branch_norms(
            model,
            inp["global_feats"],
            inp["group_feats"],
            inp["cat_ids"],
            inp["pad_mask"],
        )
        self.assertTrue(norms["decoupled"])
        for key in (
            "mode",
            "cls_l3_norm",
            "pooled_norm",
            "final_cls_norm",
            "pooled_to_cls_ratio",
            "pol_pooled_norm",
            "val_pooled_norm",
            "pol_final_cls_norm",
            "val_final_cls_norm",
        ):
            self.assertIn(key, norms)
        for key in (
            "cls_l3_norm",
            "pooled_norm",
            "final_cls_norm",
            "pooled_to_cls_ratio",
            "pol_pooled_norm",
            "val_pooled_norm",
            "pol_final_cls_norm",
            "val_final_cls_norm",
        ):
            val = float(norms[key])
            self.assertTrue(math.isfinite(val), f"{key}={val}")
            self.assertGreater(val, 0.0, f"{key}={val}")

    def test_decoupled_branch_norms_capture_actual_projection_hooks(self) -> None:
        model = _build_model(self._decoupled_cfg(), seed=281).eval()
        assert model.pol_readout_proj is not None
        assert model.val_readout_proj is not None
        with torch.no_grad():
            model.pol_readout_proj.weight.mul_(0.25)
            model.val_readout_proj.weight.mul_(4.0)
        inp = _inputs(model, batch_size=4, seed=283)
        captured: dict[str, torch.Tensor] = {}
        counts = {"pol": 0, "val": 0}

        def _make_hook(key: str):
            def _hook(_mod: object, _inp: object, out: torch.Tensor) -> None:
                counts[key] += 1
                captured[key] = out.detach().float()

            return _hook

        h_pol = model.pol_readout_proj.register_forward_hook(_make_hook("pol"))
        h_val = model.val_readout_proj.register_forward_hook(_make_hook("val"))
        try:
            norms = v42_readout_branch_norms(
                model,
                inp["global_feats"],
                inp["group_feats"],
                inp["cat_ids"],
                inp["pad_mask"],
            )
        finally:
            h_pol.remove()
            h_val.remove()

        self.assertGreaterEqual(counts["pol"], 1)
        self.assertGreaterEqual(counts["val"], 1)
        expected_pol = float(captured["pol"].norm(dim=-1).mean().item())
        expected_val = float(captured["val"].norm(dim=-1).mean().item())
        self.assertAlmostEqual(
            float(norms["pol_pooled_norm"]), expected_pol, delta=1e-6
        )
        self.assertAlmostEqual(
            float(norms["val_pooled_norm"]), expected_val, delta=1e-6
        )
        self.assertNotEqual(
            float(norms["pol_pooled_norm"]),
            float(norms["val_pooled_norm"]),
        )

    def test_val_features_output_key_legacy_and_decoupled(self) -> None:
        legacy = _build_model(_base_cfg(v42_readout_mode="balance_gate"), seed=287).eval()
        inp_legacy = _inputs(legacy, batch_size=3, seed=289)
        with torch.no_grad():
            out_legacy = legacy(**inp_legacy, compute_aux_heads=False)
        self.assertIn("val_features", out_legacy)
        self.assertTrue(
            torch.equal(out_legacy["val_features"], out_legacy["features"])
        )

        decoupled = _build_model(self._decoupled_cfg(), seed=291).eval()
        assert decoupled.pol_readout_proj is not None
        assert decoupled.val_readout_proj is not None
        with torch.no_grad():
            decoupled.pol_readout_proj.weight.mul_(0.25)
            decoupled.val_readout_proj.weight.mul_(4.0)
        inp = _inputs(decoupled, batch_size=3, seed=293)
        with torch.no_grad():
            out = decoupled(**inp, compute_aux_heads=False)
        self.assertIn("val_features", out)
        self.assertFalse(torch.equal(out["val_features"], out["features"]))
        self.assertTrue(torch.equal(out["val_features"], out["val_head_in"]))

    def test_decoupled_checkpoint_rejects_non_bool_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model = _build_model(self._decoupled_cfg(), seed=277)
            path = Path(td) / "valid.pt"
            save_token_checkpoint(path, model, self._decoupled_cfg(), {}, {})
            payload = torch.load(path, map_location="cpu", weights_only=True)
            for bad in (1, "true", None):
                payload["config"]["use_v42_decoupled_readout"] = bad
                bad_path = Path(td) / f"bad_{type(bad).__name__}.pt"
                torch.save(payload, bad_path)
                with self.assertRaises(CheckpointFormatError):
                    load_token_checkpoint(bad_path, device="cpu")


if __name__ == "__main__":
    unittest.main()
