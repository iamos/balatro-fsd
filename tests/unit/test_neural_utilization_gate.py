"""Targeted v41 neural utilization/dye gate tests (H3 v2, new-feature, CLS, gate)."""

from __future__ import annotations

import math
import tempfile
import unittest
import warnings
from pathlib import Path

import torch

from balatro_fsd.diagnostics.repr_health import (
    compute_new_feature_block_utilization,
    evaluate_neural_utilization_gate,
    masked_decision_tv,
    svd_effective_rank,
)
from balatro_fsd.training.checkpoint import (
    adapt_v9_state_dict_to_v10,
    adapt_v10_state_dict_to_v11,
    load_token_checkpoint,
    save_token_checkpoint,
)
from balatro_fsd.training.obs_versions import (
    GLOBAL_TOKEN_DIM_V10,
    GLOBAL_TOKEN_DIM_V11,
    GROUP_DIMS_V8,
    GROUP_DIMS_V10,
    GROUP_DIMS_V11,
)
from balatro_fsd.training.token_encoder import (
    PHYSICS_SUMMARY_DIM,
    PHYSICS_SUMMARY_H3_START,
    PHYSICS_SUMMARY_VERSION_H3,
    PHYSICS_SUMMARY_VERSION_LEGACY,
)
from balatro_fsd.training.token_model import (
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
    v41_new_feature_block_specs,
)


def _base_cfg(obs_version: str = "v11_zero_drop_p2", **overrides) -> dict:
    cfg = {
        "d_model": 32,
        "nhead": 1,
        "num_layers": 2,
        "dim_feedforward": 64,
        "dropout": 0.0,
        "policy_head_mode": "single",
        "use_bf16_autocast": False,
        "obs_version": obs_version,
    }
    cfg.update(overrides)
    return cfg


def _physics_cfg(version: int, **overrides) -> dict:
    cfg = _base_cfg(
        obs_version="v9_all_deck",
        policy_head_mode="pointer_v1",
        enable_subset_scorer=True,
        use_split_phase_heads=True,
        use_post_readout_queries=True,
        num_readout_queries=2,
        readout_fuse_mode="add",
        use_physics_skip=True,
        physics_skip_dim=PHYSICS_SUMMARY_DIM,
        physics_summary_version=int(version),
        separate_physics_skip_heads=True,
        use_nonlinear_physics_skip=False,
        critic_mode="scalar",
    )
    cfg.update(overrides)
    return cfg


def _build_model(cfg: dict, *, seed: int = 7) -> BalatroEntityTokenTransformer:
    torch.manual_seed(seed)
    kwargs = model_kwargs_from_config(cfg, dropout=0.0, use_bf16_autocast=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return BalatroEntityTokenTransformer(**kwargs)


def _inputs(
    model: BalatroEntityTokenTransformer,
    *,
    batch_size: int = 6,
    seed: int = 5,
    combat: bool = True,
) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    global_feats = torch.randn(batch_size, model.global_token_dim, generator=gen)
    global_feats[:, 1] = 1.0 if combat else 0.0
    groups = [
        torch.randn(
            batch_size,
            model.group_max_slots[name],
            model.group_dims[name],
            generator=gen,
        )
        for name in model.token_groups
    ]
    cat_ids = torch.zeros(
        batch_size,
        model.token_seq_len - 1,
        len(model.cat_fields),
        dtype=torch.long,
    )
    pad_mask = torch.zeros(batch_size, model.token_seq_len, dtype=torch.bool)
    physics = torch.randn(batch_size, PHYSICS_SUMMARY_DIM, generator=gen)
    return {
        "global_feats": global_feats,
        "group_feats": groups,
        "cat_ids": cat_ids,
        "pad_mask": pad_mask,
        "physics_summary": physics,
    }


def _poison_h3_skip_weights(model: BalatroEntityTokenTransformer) -> None:
    with torch.no_grad():
        skip = int(model.physics_skip_dim)
        base = int(model.base_head_in_dim)
        h3 = PHYSICS_SUMMARY_H3_START
        for name, param in model.named_parameters():
            if param.ndim != 2:
                continue
            if name in (
                "pointer_type_skip_combat.weight",
                "pointer_type_skip_shop.weight",
                "value_skip_combat.weight",
                "value_skip_shop.weight",
            ) and param.shape[1] == skip:
                param[:, h3:] = 0.7
            elif name in (
                "pointer_type_head_combat.weight",
                "pointer_type_head_shop.weight",
                "value_head_combat.weight",
                "value_head_shop.weight",
            ) and param.shape[1] == base + skip:
                param[:, base + h3 :] = 0.7


def _assert_h3_skip_columns_zero(
    model: BalatroEntityTokenTransformer, *, test: unittest.TestCase
) -> None:
    skip = int(model.physics_skip_dim)
    base = int(model.base_head_in_dim)
    h3 = PHYSICS_SUMMARY_H3_START
    checked = 0
    for name, param in model.named_parameters():
        if param.ndim != 2 or param.shape[1] < h3:
            continue
        if name in (
            "pointer_type_skip_combat.weight",
            "pointer_type_skip_shop.weight",
            "value_skip_combat.weight",
            "value_skip_shop.weight",
        ) and param.shape[1] == skip:
            test.assertEqual(float(param.detach()[:, h3:].abs().max()), 0.0, name)
            checked += 1
        elif name in (
            "pointer_type_head_combat.weight",
            "pointer_type_head_shop.weight",
            "value_head_combat.weight",
            "value_head_shop.weight",
        ) and param.shape[1] == base + skip:
            test.assertEqual(float(param.detach()[:, base + h3 :].abs().max()), 0.0, name)
            checked += 1
    test.assertGreater(checked, 0)


class TestPhysicsH3V2WarmStart(unittest.TestCase):
    def test_v1_checkpoint_loads_inference_identical_and_masks_h3(self) -> None:
        cfg = _physics_cfg(PHYSICS_SUMMARY_VERSION_LEGACY)
        model = _build_model(cfg, seed=13).eval()
        model.zero_grad()
        # Fill H3 skip columns so any leakage from v1 masking is observable.
        _poison_h3_skip_weights(model)
        inputs = _inputs(model, batch_size=4, seed=9)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v1.pt"
            save_token_checkpoint(path, model, cfg, {}, {})
            loaded, loaded_cfg, *_ = load_token_checkpoint(path, device="cpu")
            self.assertEqual(loaded.physics_summary_version, 1)
            self.assertEqual(loaded_cfg["physics_summary_version"], 1)
            loaded.eval()
            with torch.no_grad():
                out_a = model(**inputs)
                out_b = loaded(**inputs)
            for key in ("policy_logits", "value"):
                self.assertTrue(torch.equal(out_a[key], out_b[key]), key)

            zero_h3 = inputs["physics_summary"].clone()
            zero_h3[:, PHYSICS_SUMMARY_H3_START :] = 0.0
            in_zero = {**inputs, "physics_summary": zero_h3}
            with torch.no_grad():
                out_zero = model(**in_zero)
            for key in ("policy_logits", "value"):
                self.assertTrue(torch.equal(out_a[key], out_zero[key]), key)

    def test_v2_model_h3_unmasked_with_nonzero_gradients(self) -> None:
        cfg = _physics_cfg(PHYSICS_SUMMARY_VERSION_H3)
        model = _build_model(cfg, seed=17)
        model.train()
        inputs = _inputs(model, batch_size=4, seed=11)
        # Ensure H3 features are strongly active.
        inputs["physics_summary"][:, PHYSICS_SUMMARY_H3_START :] = 2.5
        out = model(**inputs)
        loss = out["value"].pow(2).mean() + out["policy_logits"].pow(2).mean()
        loss.backward()
        for name in ("value_skip_combat.weight", "pointer_type_skip_combat.weight"):
            grad = dict(model.named_parameters())[name].grad
            self.assertIsNotNone(grad)
            assert grad is not None
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(
                float(grad[:, PHYSICS_SUMMARY_H3_START :].abs().max()), 0.0, name
            )

        model.zero_grad(set_to_none=True)
        _poison_h3_skip_weights(model)
        model.eval()
        with torch.no_grad():
            h3_zero = inputs["physics_summary"].clone()
            h3_zero[:, PHYSICS_SUMMARY_H3_START :] = 0.0
            out_h3 = model(**inputs)
            out_zero = model(**{**inputs, "physics_summary": h3_zero})
        self.assertGreater(
            float((out_h3["value"] - out_zero["value"]).abs().max()), 0.0
        )

    def test_v1_to_v2_warmstart_requires_explicit_flag_and_zeroes_h3(self) -> None:
        cfg = _physics_cfg(PHYSICS_SUMMARY_VERSION_LEGACY)
        model = _build_model(cfg, seed=19).eval()
        _poison_h3_skip_weights(model)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v1.pt"
            save_token_checkpoint(path, model, cfg, {}, {})
            with self.assertRaises(ValueError):
                load_token_checkpoint(
                    path,
                    device="cpu",
                    physics_summary_version=PHYSICS_SUMMARY_VERSION_H3,
                )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                loaded, loaded_cfg, *_rest = load_token_checkpoint(
                    path,
                    device="cpu",
                    physics_summary_version=PHYSICS_SUMMARY_VERSION_H3,
                    allow_physics_summary_v1_to_v2_warmstart=True,
                )
            online = _rest[-1]
            self.assertEqual(loaded.physics_summary_version, 2)
            self.assertEqual(loaded_cfg["physics_summary_version"], 2)
            meta = online.get("physics_summary_warm_start")
            self.assertIsInstance(meta, dict)
            self.assertEqual(meta["from"], 1)
            self.assertEqual(meta["to"], 2)
            self.assertEqual(meta["zeroed_columns"], [50, 64])
            self.assertTrue(meta["optimizer_reset"])
            _assert_h3_skip_columns_zero(loaded, test=self)


class TestV41NewFeatureWarmStartFix(unittest.TestCase):
    def test_adapter_new_column_init_scale_legacy_zero_and_opt_in_nonzero(self) -> None:
        cfg_v9 = _base_cfg(obs_version="v9_all_deck")
        model_v9 = _build_model(cfg_v9, seed=23)
        sd_v9 = model_v9.state_dict()
        legacy = adapt_v9_state_dict_to_v10(sd_v9)
        for idx, name in enumerate(model_v9.token_groups):
            if name not in ("jokers", "shop", "pack", "boss"):
                continue
            old_dim = int(GROUP_DIMS_V8[name])
            new_dim = int(GROUP_DIMS_V10[name])
            w = legacy[f"group_projs.{idx}.0.weight"]
            self.assertEqual(float(w[:, old_dim:new_dim].abs().max()), 0.0, name)

        opt_a = adapt_v9_state_dict_to_v10(
            sd_v9, new_column_init_scale=0.05, new_column_init_seed=11
        )
        opt_b = adapt_v9_state_dict_to_v10(
            sd_v9, new_column_init_scale=0.05, new_column_init_seed=11
        )
        for idx, name in enumerate(model_v9.token_groups):
            if name not in ("jokers", "shop", "pack", "boss"):
                continue
            old_dim = int(GROUP_DIMS_V8[name])
            new_dim = int(GROUP_DIMS_V10[name])
            wa = opt_a[f"group_projs.{idx}.0.weight"]
            wb = opt_b[f"group_projs.{idx}.0.weight"]
            self.assertTrue(
                torch.equal(wa[:, :old_dim], sd_v9[f"group_projs.{idx}.0.weight"])
            )
            self.assertGreater(float(wa[:, old_dim:new_dim].abs().max()), 0.0, name)
            self.assertTrue(torch.equal(wa, wb), name)
        # v10 -> v11 global new-column adapter behaves the same way.
        legacy_g = adapt_v10_state_dict_to_v11(sd_v9)
        self.assertEqual(
            float(
                legacy_g["global_proj.0.weight"][:, GLOBAL_TOKEN_DIM_V10:].abs().max()
            ),
            0.0,
        )
        opt_g = adapt_v10_state_dict_to_v11(
            sd_v9, new_column_init_scale=0.05, new_column_init_seed=17
        )
        new_global = opt_g["global_proj.0.weight"][:, GLOBAL_TOKEN_DIM_V10:]
        self.assertGreater(float(new_global.abs().max()), 0.0)
        self.assertTrue(
            torch.equal(
                opt_g["global_proj.0.weight"][:, :GLOBAL_TOKEN_DIM_V10],
                sd_v9["global_proj.0.weight"],
            )
        )
        with self.assertRaises(ValueError):
            adapt_v10_state_dict_to_v11(sd_v9, new_column_init_scale=-0.1)

    def test_opt_in_warmstart_and_synthetic_steps_move_new_block_away_from_zero(self) -> None:
        cfg_v9 = _base_cfg(obs_version="v9_all_deck", num_layers=2)
        model_v9 = _build_model(cfg_v9, seed=29).eval()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v9.pt"
            save_token_checkpoint(path, model_v9, cfg_v9, {}, {})

            legacy, legacy_cfg, *_ = load_token_checkpoint(
                path,
                device="cpu",
                target_obs_version="v11_zero_drop_p2",
                allow_v9_to_v11_warmstart=True,
            )
            legacy.eval()
            self.assertFalse(any("new_feat" in k for k in legacy.state_dict()))
            self.assertEqual(
                float(
                    legacy.global_proj[0]
                    .weight.detach()[:, GLOBAL_TOKEN_DIM_V10:]
                    .abs()
                    .max()
                ),
                0.0,
            )
            for idx, name in enumerate(legacy.token_groups):
                if name not in ("jokers", "shop", "pack", "boss"):
                    continue
                old_dim = int(GROUP_DIMS_V8[name])
                self.assertEqual(
                    float(
                        legacy.group_projs[idx][0]
                        .weight.detach()[:, old_dim:]
                        .abs()
                        .max()
                    ),
                    0.0,
                    name,
                )

            v41, v41_cfg, *_ = load_token_checkpoint(
                path,
                device="cpu",
                target_obs_version="v11_zero_drop_p2",
                allow_v9_to_v11_warmstart=True,
                use_v41_new_feature_adapter=True,
                v41_new_feature_init_scale=0.05,
                v41_new_feature_init_seed=3,
            )
            self.assertTrue(v41_cfg["use_v41_new_feature_adapter"])
            self.assertEqual(v41_cfg["v41_new_feature_init_scale"], 0.05)
            self.assertIsNotNone(v41.new_feat_global_proj)
            self.assertIsNotNone(v41.new_feat_group_projs)
            specs = v41_new_feature_block_specs(v41)
            self.assertEqual(
                {str(s["name"]) for s in specs},
                {
                    "jokers_f2",
                    "shop_f2",
                    "pack_f3_f2",
                    "boss_f8_orbital",
                    "global_f6_f10",
                },
            )

            inputs = _inputs(v41, batch_size=8, seed=31)
            inputs["global_feats"][:, GLOBAL_TOKEN_DIM_V10:] = 1.5
            for name, gi in ((n, i) for i, n in enumerate(v41.token_groups)):
                if name == "jokers":
                    inputs["group_feats"][gi][..., 15:] = 2.0
                elif name == "shop":
                    inputs["group_feats"][gi][..., 16:] = 2.0
                elif name == "pack":
                    inputs["group_feats"][gi][..., 15:] = 2.0
                elif name == "boss":
                    inputs["group_feats"][gi][..., 75:] = 2.0

            def _sensitivity(model: BalatroEntityTokenTransformer) -> float:
                g = inputs["global_feats"].clone().detach().requires_grad_(True)
                out = model(
                    g,
                    inputs["group_feats"],
                    inputs["cat_ids"],
                    inputs["pad_mask"],
                    compute_aux_heads=False,
                )
                loss = out["value"].pow(2).mean() + out["policy_logits"].pow(2).mean()
                (grad_g,) = torch.autograd.grad(loss, g, retain_graph=False)
                return float(grad_g[:, GLOBAL_TOKEN_DIM_V10:].abs().max())

            self.assertEqual(float(_sensitivity(legacy)), 0.0)
            self.assertGreater(float(_sensitivity(v41)), 0.0)

            legacy_new_l2 = float(
                legacy.global_proj[0]
                .weight.detach()[:, GLOBAL_TOKEN_DIM_V10:]
                .norm()
            )
            v41_new_l2_before = float(
                v41.global_proj[0]
                .weight.detach()[:, GLOBAL_TOKEN_DIM_V10:]
                .norm()
            )
            adapter_before = float(v41.new_feat_global_proj.weight.detach().norm())
            self.assertGreater(v41_new_l2_before, legacy_new_l2)
            self.assertGreater(adapter_before, 0.0)

            opt = torch.optim.AdamW(v41.parameters(), lr=1.0e-3, weight_decay=0.0)
            v41.train()
            for _ in range(15):
                opt.zero_grad(set_to_none=True)
                out = v41(**inputs, compute_aux_heads=False)
                loss = out["value"].pow(2).mean() + out["policy_logits"].pow(2).mean()
                loss.backward()
                opt.step()
            v41.eval()
            v41_new_l2_after = float(
                v41.global_proj[0]
                .weight.detach()[:, GLOBAL_TOKEN_DIM_V10:]
                .norm()
            )
            adapter_after = float(v41.new_feat_global_proj.weight.detach().norm())
            self.assertGreater(v41_new_l2_after, 0.0)
            self.assertGreater(abs(v41_new_l2_after - v41_new_l2_before), 0.0)
            self.assertGreater(adapter_after, 0.0)
            self.assertGreater(abs(adapter_after - adapter_before), 0.0)
            self.assertGreater(float(_sensitivity(v41)), 0.0)
            # Old v11 checkpoint default layout/behavior is preserved.
            self.assertEqual(legacy.global_token_dim, GLOBAL_TOKEN_DIM_V11)
            self.assertEqual(legacy.group_dims, GROUP_DIMS_V11)


class TestV41ConfigRoundtrip(unittest.TestCase):
    def test_v41_opt_in_flags_persist_and_reload_inference_identical(self) -> None:
        cfg = _base_cfg(
            obs_version="v11_zero_drop_p2",
            use_v41_new_feature_adapter=True,
            v41_new_feature_init_std=0.03,
            v41_new_feature_init_scale=0.04,
            use_v41_cls_readout=True,
            v41_cls_readout_init_std=0.03,
        )
        model = _build_model(cfg, seed=61).eval()
        inputs = _inputs(model, batch_size=4, seed=63)
        with torch.no_grad():
            out_before = model(**inputs, compute_aux_heads=False)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v41.pt"
            save_token_checkpoint(path, model, cfg, {}, {})
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertTrue(payload["config"]["use_v41_new_feature_adapter"])
            self.assertTrue(payload["config"]["use_v41_cls_readout"])
            self.assertAlmostEqual(
                float(payload["config"]["v41_new_feature_init_scale"]), 0.04
            )
            reloaded, reloaded_cfg, *_ = load_token_checkpoint(path, device="cpu")
            self.assertTrue(reloaded.use_v41_new_feature_adapter)
            self.assertTrue(reloaded.use_v41_cls_readout)
            self.assertTrue(reloaded_cfg["use_v41_new_feature_adapter"])
            self.assertTrue(reloaded_cfg["use_v41_cls_readout"])
            with torch.no_grad():
                out_after = reloaded(**inputs, compute_aux_heads=False)
            for key in ("policy_logits", "value", "features"):
                self.assertTrue(
                    torch.equal(out_before[key], out_after[key]), key
                )


class TestV41ClsReadoutOption(unittest.TestCase):
    def test_default_off_has_no_v41_params_and_opt_in_is_active_bounded(self) -> None:
        cfg_off = _base_cfg(obs_version="v11_zero_drop_p2")
        model_off = _build_model(cfg_off, seed=37)
        self.assertFalse(model_off.use_v41_cls_readout)
        self.assertIsNone(model_off.v41_cls_readout_ln)
        self.assertIsNone(model_off.v41_cls_readout_proj)
        self.assertFalse(any("v41_cls_readout" in k for k in model_off.state_dict()))

        cfg_on = _base_cfg(
            obs_version="v11_zero_drop_p2",
            use_v41_cls_readout=True,
            v41_cls_readout_init_std=0.02,
        )
        model_on = _build_model(cfg_on, seed=37)
        self.assertTrue(model_on.use_v41_cls_readout)
        self.assertIsNotNone(model_on.v41_cls_readout_ln)
        self.assertIsNotNone(model_on.v41_cls_readout_proj)
        self.assertTrue(
            any(k.startswith("v41_cls_readout_") for k in model_on.state_dict())
        )
        inputs = _inputs(
            model_on,
            batch_size=6,
            seed=41,
            combat=False,
        )
        # Mask a few entity slots to validate masked pooling.
        inputs["pad_mask"][:, 1:6] = True
        model_on.eval()
        with torch.no_grad():
            out_on = model_on(**inputs, compute_aux_heads=False)
        features = out_on["features"]
        self.assertTrue(torch.isfinite(features).all())
        self.assertTrue(torch.isfinite(out_on["policy_logits"]).all())
        self.assertTrue(torch.isfinite(out_on["value"]).all())
        # LayerNorm bounds the post-residual CLS feature scale.
        self.assertLessEqual(float(features.abs().max()), 10.0)

        # Zeroing the readout projection isolates the default path; residual is active.
        with torch.no_grad():
            saved_w = model_on.v41_cls_readout_proj.weight.clone()
            saved_b = model_on.v41_cls_readout_proj.bias.clone()
            model_on.v41_cls_readout_proj.weight.zero_()
            model_on.v41_cls_readout_proj.bias.zero_()
            out_zero_res = model_on(**inputs, compute_aux_heads=False)
            model_on.v41_cls_readout_proj.weight.copy_(saved_w)
            model_on.v41_cls_readout_proj.bias.copy_(saved_b)
        self.assertGreater(
            float((features - out_zero_res["features"]).abs().max()), 0.0
        )

        model_on.train()
        out_loss = model_on(**inputs, compute_aux_heads=False)
        loss = out_loss["value"].pow(2).mean() + out_loss["policy_logits"].pow(2).mean()
        loss.backward()
        assert model_on.v41_cls_readout_proj is not None
        grad = model_on.v41_cls_readout_proj.weight.grad
        self.assertIsNotNone(grad)
        assert grad is not None
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().max()), 0.0)
        # Structural rank diagnostic remains well-defined on the opt-in features.
        stats = svd_effective_rank(features.detach().float())
        self.assertGreater(int(stats["e90"]), 0)


class TestNeuralUtilizationGateUtility(unittest.TestCase):
    def _tiny_v11(self, *, seed: int = 43, adapter: bool = False):
        cfg = _base_cfg(
            obs_version="v11_zero_drop_p2",
            num_layers=1,
            dim_feedforward=32,
            use_v41_new_feature_adapter=adapter,
        )
        return _build_model(cfg, seed=seed)

    def test_block_utilization_dead_active_and_aggregate_status(self) -> None:
        model = self._tiny_v11()
        self.assertEqual(
            [str(b["name"]) for b in v41_new_feature_block_specs(model)],
            [
                "jokers_f2",
                "shop_f2",
                "pack_f3_f2",
                "boss_f8_orbital",
                "global_f6_f10",
            ],
        )
        params = dict(model.named_parameters())
        for p in params.values():
            p.grad = None
        gw = params["global_proj.0.weight"]
        grad = torch.zeros_like(gw)
        grad[:, GLOBAL_TOKEN_DIM_V10:] = 1.0
        gw.grad = grad
        report = compute_new_feature_block_utilization(model)
        self.assertEqual(report["status"], "warn")
        self.assertEqual(report["active_blocks"], ["global_f6_f10"])
        self.assertGreater(len(report["dead_blocks"]), 0)
        entry = report["blocks"]["global_f6_f10"]
        self.assertEqual(entry["status"], "active")
        self.assertGreater(entry["weight_grad_mean_abs"], 0.0)
        self.assertGreater(entry["weight_l2"], 0.0)
        dead_entry = report["blocks"]["jokers_f2"]
        self.assertEqual(dead_entry["status"], "dead")
        self.assertEqual(dead_entry["weight_grad_mean_abs"], 0.0)

        # All grad zero -> all blocks dead -> fail.
        for p in params.values():
            p.grad = None
        all_dead = compute_new_feature_block_utilization(model)
        self.assertEqual(all_dead["status"], "fail")
        self.assertEqual(len(all_dead["dead_blocks"]), 5)

        # All new-block grad active -> pass.
        for spec in v41_new_feature_block_specs(model):
            p = params[str(spec["param"])]
            g = torch.zeros_like(p)
            g[:, int(spec["start"]) : int(spec["end"])] = 1.0
            p.grad = g
        all_active = compute_new_feature_block_utilization(model)
        self.assertEqual(all_active["status"], "pass")
        self.assertEqual(all_active["dead_blocks"], [])

        # Adapter weights participate when present.
        model_adapter = self._tiny_v11(seed=47, adapter=True)
        for _, p in model_adapter.named_parameters():
            p.grad = None
        assert model_adapter.new_feat_global_proj is not None
        model_adapter.new_feat_global_proj.weight.grad = torch.ones_like(
            model_adapter.new_feat_global_proj.weight
        )
        adapter_report = compute_new_feature_block_utilization(model_adapter)
        self.assertEqual(adapter_report["blocks"]["global_f6_f10"]["status"], "active")
        self.assertIn(
            "new_feat_global_proj.weight",
            adapter_report["blocks"]["global_f6_f10"]["params"],
        )

    def test_cls_collapse_pass_and_fail(self) -> None:
        good = evaluate_neural_utilization_gate(
            repr_health={
                "cls_to_pool_ratio": 0.60,
                "final_cls_e90": 17,
                "n_blind": 8,
                "n_shop_pack": 8,
            }
        )
        self.assertEqual(good["status"], "pass")
        self.assertEqual(good["checks"]["cls_readout"]["status"], "pass")
        collapsed_ratio = evaluate_neural_utilization_gate(
            repr_health={
                "cls_to_pool_ratio": 0.4866,
                "final_cls_e90": 32,
            }
        )
        self.assertEqual(collapsed_ratio["status"], "fail")
        self.assertIn("CLS_COLLAPSE", collapsed_ratio["flags"])
        self.assertEqual(collapsed_ratio["checks"]["cls_readout"]["status"], "fail")
        collapsed_e90 = evaluate_neural_utilization_gate(
            repr_health={
                "cls_to_pool_ratio": 0.90,
                "final_cls_e90": 10,
            }
        )
        self.assertEqual(collapsed_e90["status"], "fail")
        self.assertIn("CLS_COLLAPSE", collapsed_e90["flags"])
        # Missing metrics are not flagged.
        self.assertEqual(evaluate_neural_utilization_gate(repr_health={})["status"], "pass")

    def test_masked_decision_tv_zero_and_nonzero(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 1.0]])
        self.assertEqual(float(masked_decision_tv(logits, logits)), 0.0)
        # Differing only on masked actions must produce exact zero TV.
        base = torch.tensor([[1.0, 2.0, 3.0]])
        other = torch.tensor([[9.0, 2.0, 3.0]])
        mask = torch.tensor([[0, 1, 1]], dtype=torch.bool)
        self.assertEqual(float(masked_decision_tv(base, other, mask)), 0.0)
        # Differing on a valid action -> strictly positive TV.
        valid_mask = torch.tensor([[1, 1, 1]], dtype=torch.bool)
        tv = masked_decision_tv(
            torch.tensor([[3.0, 0.0, 0.0]]),
            torch.tensor([[0.0, 3.0, 0.0]]),
            valid_mask,
        )
        self.assertGreater(tv, 0.0)
        self.assertLessEqual(tv, 1.0)
        # All-invalid rows contribute zero, non-finite valid logits return nan.
        self.assertEqual(
            float(masked_decision_tv(base, other, torch.zeros_like(base, dtype=torch.bool))),
            0.0,
        )
        bad = torch.tensor([[float("nan"), 0.0]])
        bad_tv = masked_decision_tv(
            bad, base[:, :2], torch.tensor([[1, 1]], dtype=torch.bool)
        )
        self.assertTrue(math.isnan(bad_tv))

    def test_gate_counterfactual_tv_and_utilization_thresholds(self) -> None:
        zero_gate = evaluate_neural_utilization_gate(
            counterfactual_tv=0.0,
        )
        self.assertEqual(zero_gate["status"], "fail")
        self.assertIn("COUNTERFACTUAL_TV_ZERO", zero_gate["flags"])
        nz_gate = evaluate_neural_utilization_gate(
            counterfactual_logits_a=torch.tensor([[2.0, 0.0, 0.0]]),
            counterfactual_logits_b=torch.tensor([[0.0, 2.0, 0.0]]),
            counterfactual_mask=torch.tensor([[1, 1, 1]], dtype=torch.bool),
        )
        self.assertEqual(nz_gate["status"], "pass")
        self.assertGreater(nz_gate["checks"]["counterfactual_tv"]["tv"], 0.0)

        model = self._tiny_v11(seed=51)
        for _, p in model.named_parameters():
            p.grad = None
        dead_gate = evaluate_neural_utilization_gate(model=model)
        self.assertEqual(dead_gate["status"], "fail")
        self.assertIn("NEW_FEATURE_BLOCKS_DEAD", dead_gate["flags"])
        # Threshold override can make the same dead-block report merely warn/fail
        # differently via min_utilization (and all-dead remains fail without TV/CLS).
        stricter = evaluate_neural_utilization_gate(
            model=model,
            thresholds={"min_block_utilization": 1.0e9},
        )
        self.assertEqual(stricter["status"], "fail")
        # Mixed active/dead reports warn when gate passes other checks.
        params = dict(model.named_parameters())
        gw = params["global_proj.0.weight"]
        g = torch.zeros_like(gw)
        g[:, GLOBAL_TOKEN_DIM_V10:] = 1.0
        gw.grad = g
        mixed = evaluate_neural_utilization_gate(model=model)
        self.assertEqual(mixed["status"], "warn")
        self.assertTrue(mixed["warnings"])


if __name__ == "__main__":
    unittest.main()
