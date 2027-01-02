"""CPU-only unit tests for Checkpoint Schema v2 and 6L d=384~512 scale-up wiring."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

if "balatro_fsd._native" not in sys.modules:
    try:
        import balatro_fsd._native  # type: ignore[import-not-found]  # noqa: F401
    except ModuleNotFoundError:
        _stub_native = types.ModuleType("balatro_fsd._native")
        _stub_native.NativeHybridVecEnv = object  # type: ignore[attr-defined]
        _stub_native.physics_summary_version = lambda: 2  # type: ignore[attr-defined]
        sys.modules["balatro_fsd._native"] = _stub_native
elif not hasattr(sys.modules["balatro_fsd._native"], "physics_summary_version"):
    sys.modules["balatro_fsd._native"].physics_summary_version = lambda: 2  # type: ignore[attr-defined]

from balatro_fsd.cli_presets import get_preset
from balatro_fsd.training.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION_V1,
    CHECKPOINT_SCHEMA_VERSION_V2,
    load_token_checkpoint,
    normalize_checkpoint_schema_version,
    save_token_checkpoint,
)
from balatro_fsd.training.obs_versions import (
    GROUP_MAX_SLOTS,
    OBS_VERSION_V11,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_dims_for_version,
)
from balatro_fsd.training.ppo_trainer import (
    apply_asymmetric_shrink_perturb,
    init_fresh_token_model,
    v42_sp_layer_prefixes,
)
from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS, PHYSICS_SUMMARY_DIM


def _make_dummy_inputs(batch: int = 2) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    dims = group_dims_for_version(OBS_VERSION_V11)
    g_dim = global_token_dim_for_version(OBS_VERSION_V11)
    global_tok = torch.randn((batch, g_dim), dtype=torch.float32)
    groups = [
        torch.randn((batch, GROUP_MAX_SLOTS[name], dims[name]), dtype=torch.float32)
        for name in TOKEN_GROUPS
    ]
    cat_ids = torch.zeros((batch, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS), dtype=torch.long)
    pad_mask = torch.zeros((batch, TOKEN_SEQ_LEN), dtype=torch.bool)
    physics = torch.randn((batch, PHYSICS_SUMMARY_DIM), dtype=torch.float32)
    return {
        "global_feats": global_tok,
        "group_feats": groups,
        "cat_ids": cat_ids,
        "pad_mask": pad_mask,
        "physics_summary": physics,
    }


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, Path(rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestSchemaV2Scaleup(unittest.TestCase):
    def test_schema_version_validation(self) -> None:
        self.assertEqual(
            normalize_checkpoint_schema_version(None), CHECKPOINT_SCHEMA_VERSION_V1
        )
        self.assertEqual(
            normalize_checkpoint_schema_version(1), CHECKPOINT_SCHEMA_VERSION_V1
        )
        self.assertEqual(
            normalize_checkpoint_schema_version(2), CHECKPOINT_SCHEMA_VERSION_V2
        )
        for bad in (0, 3, True, "2"):
            with self.assertRaises(ValueError):
                normalize_checkpoint_schema_version(bad)

    def test_v1_4l_d256_zero_ulp_invariance_and_legacy_load(self) -> None:
        torch.manual_seed(7)
        model, cfg, stats, vm, vs, online = init_fresh_token_model(
            device=torch.device("cpu"),
            num_layers=4,
            d_model=256,
            nhead=4,
            dim_feedforward=1024,
            checkpoint_schema_version=CHECKPOINT_SCHEMA_VERSION_V1,
            obs_version=OBS_VERSION_V11,
            policy_head_mode="pointer_v1",
            use_physics_skip=True,
            physics_summary_version=2,
            use_split_phase_heads=True,
            use_l2_readout_skip=True,
            use_v42_layer_fused_pma=True,
            use_v43_phase_routed_pma=True,
            use_v43_combat_macro_gate=True,
        )
        model.eval()
        inputs = _make_dummy_inputs(batch=2)
        with torch.no_grad():
            out_before = model(**inputs)
            logits_before = out_before["policy_logits"]

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "legacy_v1.pt"
            save_token_checkpoint(ckpt_path, model, cfg, stats, online)
            # Simulate legacy checkpoint with no checkpoint_schema_version key.
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            payload.pop("checkpoint_schema_version", None)
            payload["config"].pop("checkpoint_schema_version", None)
            torch.save(payload, ckpt_path)

            loaded, loaded_cfg, *_ = load_token_checkpoint(ckpt_path, device="cpu")
            loaded.eval()
            self.assertEqual(
                loaded_cfg["checkpoint_schema_version"], CHECKPOINT_SCHEMA_VERSION_V1
            )
            self.assertEqual(
                loaded.checkpoint_schema_version, CHECKPOINT_SCHEMA_VERSION_V1
            )
            with torch.no_grad():
                out_after = loaded(**inputs)
                diff = (out_after["policy_logits"] - logits_before).abs().max().item()
            self.assertEqual(diff, 0.0)

    def test_v2_6l_d384_and_d512_roundtrip_and_dynamic_tap(self) -> None:
        for d_model, nhead, d_ff in ((384, 6, 1536), (512, 8, 2048)):
            with self.subTest(d_model=d_model):
                torch.manual_seed(13)
                model, cfg, stats, _vm, _vs, online = init_fresh_token_model(
                    device=torch.device("cpu"),
                    num_layers=6,
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=d_ff,
                    checkpoint_schema_version=CHECKPOINT_SCHEMA_VERSION_V2,
                    obs_version=OBS_VERSION_V11,
                    policy_head_mode="pointer_v1",
                    use_physics_skip=True,
                    physics_summary_version=2,
                    use_split_phase_heads=True,
                    use_l2_readout_skip=True,
                    use_v42_layer_fused_pma=True,
                    use_v43_phase_routed_pma=True,
                    use_v43_combat_macro_gate=True,
                )
                model.eval()
                self.assertEqual(model.num_layers, 6)
                self.assertEqual(model.d_model, d_model)
                self.assertEqual(
                    model.checkpoint_schema_version, CHECKPOINT_SCHEMA_VERSION_V2
                )
                inputs = _make_dummy_inputs(batch=2)
                with torch.no_grad():
                    out_before = model(**inputs)
                self.assertEqual(
                    out_before["policy_logits"].shape, (2, 17)
                )

                with tempfile.TemporaryDirectory() as td:
                    ckpt_path = Path(td) / f"v2_6l_d{d_model}.pt"
                    save_token_checkpoint(ckpt_path, model, cfg, stats, online)
                    loaded, loaded_cfg, *_ = load_token_checkpoint(
                        ckpt_path, device="cpu"
                    )
                    loaded.eval()
                    self.assertEqual(
                        loaded_cfg["checkpoint_schema_version"],
                        CHECKPOINT_SCHEMA_VERSION_V2,
                    )
                    with torch.no_grad():
                        out_after = loaded(**inputs)
                        diff = (
                            (
                                out_after["policy_logits"]
                                - out_before["policy_logits"]
                            )
                            .abs()
                            .max()
                            .item()
                        )
                    self.assertEqual(diff, 0.0)

    def test_dynamic_sp_layer_groups_6l(self) -> None:
        lower, final = v42_sp_layer_prefixes(6)
        for i in range(5):
            self.assertIn(f"encoder.layers.{i}.", lower)
            self.assertNotIn(f"encoder.layers.{i}.", final)
        self.assertIn("encoder.layers.5.", final)
        self.assertNotIn("encoder.layers.5.", lower)

        model, *_ = init_fresh_token_model(
            device=torch.device("cpu"),
            num_layers=6,
            d_model=384,
            nhead=6,
            dim_feedforward=1536,
            checkpoint_schema_version=CHECKPOINT_SCHEMA_VERSION_V2,
            obs_version=OBS_VERSION_V11,
            policy_head_mode="pointer_v1",
            use_physics_skip=True,
            physics_summary_version=2,
            use_split_phase_heads=True,
            use_v42_layer_fused_pma=True,
            use_v43_phase_routed_pma=True,
            use_v43_combat_macro_gate=True,
        )
        # Verify all 6 encoder layers are classified and perturbed per tier.
        before = {
            f"encoder.layers.{i}.linear1.weight": (
                model.encoder.layers[i].linear1.weight.detach().clone()
            )
            for i in range(6)
        }
        info = apply_asymmetric_shrink_perturb(
            model, l0_2_lambda=0.9, l3_val_lambda=0.8, pol_lambda=1.0, seed=42
        )
        self.assertGreater(info["tiers"]["l0_2"]["count"], 0)
        self.assertGreater(info["tiers"]["l3_val"]["count"], 0)
        for i in range(6):
            key = f"encoder.layers.{i}.linear1.weight"
            delta = (model.encoder.layers[i].linear1.weight - before[key]).abs().max().item()
            self.assertGreater(delta, 0.0, msg=f"Layer {i} was not perturbed")

    def test_preset_cli_and_dynamic_converge_label(self) -> None:
        preset = get_preset("train_token_ppo", "v44-6l-d384", torch_module=None)
        self.assertEqual(preset["num_layers"], 6)
        self.assertEqual(preset["d_model"], 384)
        self.assertEqual(preset["nhead"], 6)
        self.assertEqual(preset["dim_feedforward"], 1536)
        self.assertEqual(preset["checkpoint_schema_version"], 2)

        train_mod = _load_script_module("scripts/train_token_ppo.py", "_test_train_ppo")
        args = train_mod.build_parser().parse_args(
            [
                "--num-layers",
                "6",
                "--d-model",
                "384",
                "--nhead",
                "6",
                "--dim-feedforward",
                "1536",
                "--checkpoint-schema-version",
                "2",
            ]
        )
        self.assertEqual(args.num_layers, 6)
        self.assertEqual(args.d_model, 384)
        self.assertEqual(args.checkpoint_schema_version, 2)

        conv_mod = _load_script_module("scripts/run_v32a_converge.py", "_test_converge")
        with tempfile.TemporaryDirectory() as td:
            rpt_path = Path(td) / "steering.txt"
            conv_mod.write_steering_report_txt(
                rpt_path,
                {
                    "config": {},
                    "segments": {
                        "seg1": {
                            "segment": 1,
                            "health": {
                                "layer_e90": [22, 24, 23, 21, 18, 12],
                                "query_readout_e90": 14,
                                "module_update_ratios": {},
                            },
                        }
                    },
                },
            )
            report = rpt_path.read_text(encoding="utf-8")
        self.assertIn("L0..L5_e90=[22, 24, 23, 21, 18, 12]", report)


if __name__ == "__main__":
    unittest.main()
