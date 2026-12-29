"""CPU-only tests for v40 calibration-head reset and policy-encoder freeze flags.

Covers:
  * --reset-calibration-heads deterministic isolated reinit of p_win_calib_head /
    aux_survival_head (plus combined --reset-critic-head behavior)
  * --freeze-policy-encoder optimizer exclusion, zero frozen-param deltas, and
    no unfreeze across --critic-warmup-updates N
  * default-off behavior, parser/effective-config plumbing, checkpoint metadata
    validation, and summary/runtime_config audit fields
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

HAS_TORCH = torch is not None
HAS_NUMPY = np is not None
REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(SCRIPTS))


def _make_small_model(
    *,
    use_p_win_head: bool = True,
    use_aux_survival_head: bool = True,
    use_privileged_critic: bool = True,
    enable_subset_scorer: bool = True,
    seed: int = 123,
):
    from balatro_fsd.training.ppo_trainer import fresh_token_config
    from balatro_fsd.training.token_model import (
        BalatroEntityTokenTransformer,
        model_kwargs_from_config,
    )

    cfg = fresh_token_config(
        num_layers=1,
        d_model=32,
        nhead=1,
        dim_feedforward=64,
        obs_version="v7",
        policy_head_mode="phase_multi",
        enable_subset_scorer=enable_subset_scorer,
        use_privileged_critic=use_privileged_critic,
        use_aux_survival_head=use_aux_survival_head,
        use_p_win_head=use_p_win_head,
    )
    torch.manual_seed(seed)
    model = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg, dropout=0.0))
    return model, cfg


def _perturb_params(model, *, seed: int = 7, scale: float = 0.05) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _name, param in model.named_parameters():
            if not param.is_floating_point():
                continue
            noise = torch.randn(
                tuple(param.shape), generator=gen, dtype=torch.float32
            )
            param.add_(noise.to(device=param.device, dtype=param.dtype) * scale)


def _state_dict(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _make_dummy_inputs(model, batch_size: int = 4, *, seed: int = 77):
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(batch_size, model.global_token_dim, generator=gen)
    g[:, :6] = 0.0
    g[: max(1, batch_size // 2), 1] = 1.0  # combat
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
    priv = torch.randn(batch_size, int(getattr(model, "priv_dim", 32)), generator=gen)
    return g, groups, cats, pad, priv


def _changed(before: dict, after: dict, prefix: str) -> bool:
    for name in before:
        if name.startswith(prefix):
            if not torch.equal(before[name], after[name]):
                return True
    return False


def _unchanged_except(before: dict, after: dict, allowed_prefixes: tuple[str, ...]) -> bool:
    for name in before:
        if name.startswith(allowed_prefixes):
            continue
        if not torch.equal(before[name], after[name]):
            return False
    return True


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestV40CalibrationHeadResetFlags(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import train_token_ppo as trainer

        cls.trainer = trainer

    def test_parser_defaults_flags_alias_and_effective_config(self) -> None:
        from balatro_fsd.cli_presets import effective_config_json

        parser = self.trainer.build_parser()
        defaults = parser.parse_args(["--stage", "ppo"])
        self.assertFalse(defaults.reset_critic_head)
        self.assertFalse(defaults.reset_calibration_heads)
        self.assertFalse(defaults.freeze_policy_encoder)

        enabled = parser.parse_args(
            [
                "--stage",
                "ppo",
                "--reset-critic-head",
                "--reset-calibration-heads",
                "--freeze-policy-encoder",
            ]
        )
        self.assertTrue(enabled.reset_critic_head)
        self.assertTrue(enabled.reset_calibration_heads)
        self.assertTrue(enabled.freeze_policy_encoder)

        alias = parser.parse_args(["--stage", "ppo", "--reset-p-win-calib-head"])
        self.assertTrue(alias.reset_calibration_heads)
        self.assertFalse(alias.reset_critic_head)

        cfg = json.loads(effective_config_json(enabled))
        self.assertTrue(cfg["reset_critic_head"])
        self.assertTrue(cfg["reset_calibration_heads"])
        self.assertTrue(cfg["freeze_policy_encoder"])

    def test_default_and_false_guard_path_is_noop(self) -> None:
        from balatro_fsd.training.ppo_trainer import apply_head_reset_flags

        model, _cfg = _make_small_model()
        _perturb_params(model)
        before = _state_dict(model)
        rng_before = torch.get_rng_state().clone()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            meta = apply_head_reset_flags(model, types.SimpleNamespace())
        after = _state_dict(model)
        self.assertEqual(
            meta,
            {
                "reset_critic_head": False,
                "reset_calibration_heads": False,
                "freeze_policy_encoder": False,
                "critic_heads_reset": [],
                "calibration_heads_reset": [],
            },
        )
        for name in before:
            self.assertTrue(torch.equal(before[name], after[name]), name)
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        self.assertNotIn("[critic-reset]", buf.getvalue())
        self.assertNotIn("[calibration-reset]", buf.getvalue())

        # Explicit False attributes take exactly the same no-op path.
        explicit_false = types.SimpleNamespace(
            reset_critic_head=False,
            reset_calibration_heads=False,
            freeze_policy_encoder=False,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            meta2 = apply_head_reset_flags(model, explicit_false)
        after2 = _state_dict(model)
        self.assertEqual(meta, meta2)
        for name in before:
            self.assertTrue(torch.equal(before[name], after2[name]), name)

    def test_reset_calibration_heads_isolated_deterministic_and_finite(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            CALIBRATION_HEAD_PREFIXES,
            apply_head_reset_flags,
            reset_calibration_heads,
        )

        model, _cfg = _make_small_model()
        _perturb_params(model, seed=11)
        before = _state_dict(model)
        rng_before = torch.get_rng_state().clone()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            meta = apply_head_reset_flags(
                model,
                types.SimpleNamespace(reset_calibration_heads=True),
            )
        after = _state_dict(model)
        self.assertTrue(meta["reset_calibration_heads"])
        self.assertFalse(meta["reset_critic_head"])
        self.assertFalse(meta["freeze_policy_encoder"])
        self.assertEqual(
            meta["calibration_heads_reset"],
            ["p_win_calib_head", "aux_survival_head"],
        )
        self.assertEqual(meta["critic_heads_reset"], [])
        self.assertIn("[calibration-reset]", buf.getvalue())
        self.assertIn("p_win_calib_head", buf.getvalue())
        self.assertIn("aux_survival_head", buf.getvalue())

        # Only calibration heads changed; everything else is bit-identical.
        self.assertTrue(_unchanged_except(before, after, CALIBRATION_HEAD_PREFIXES))
        for prefix in ("p_win_calib_head.", "aux_survival_head."):
            self.assertTrue(_changed(before, after, prefix), prefix)
        # Deterministic reset uses a CPU-local generator; global RNG untouched.
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        # Clean small-prior init: neutral p_win prior (0 logit/bias) & aux zero bias.
        self.assertEqual(
            float(after["p_win_calib_head.3.weight"].abs().max().item()), 0.0
        )
        self.assertEqual(
            float(after["p_win_calib_head.3.bias"].abs().max().item()), 0.0
        )
        self.assertEqual(float(after["aux_survival_head.bias"].abs().max().item()), 0.0)
        for name in after:
            if name.startswith(CALIBRATION_HEAD_PREFIXES):
                self.assertTrue(torch.isfinite(after[name]).all().item(), name)

        # Repeated reset is bit-identical.
        reset_calibration_heads(model)
        again = _state_dict(model)
        for name in after:
            self.assertTrue(torch.equal(after[name], again[name]), name)

        g, groups, cats, pad, priv = _make_dummy_inputs(model, batch_size=4)
        model.eval()
        with torch.no_grad():
            out = model(
                g,
                groups,
                cats,
                pad,
                privileged=None,
                compute_aux_heads=True,
            )
            out_priv = model(
                g,
                groups,
                cats,
                pad,
                privileged=priv,
                compute_aux_heads=True,
            )
        for key in ("p_win_calib_logit", "p_win_prob", "aux_survival_logits", "value"):
            self.assertTrue(torch.isfinite(out[key]).all().item(), key)
            self.assertTrue(torch.isfinite(out_priv[key]).all().item(), key)
        self.assertEqual(tuple(out["p_win_prob"].shape), (4,))
        self.assertTrue(torch.allclose(out["p_win_prob"], torch.full((4,), 0.5)))
        self.assertTrue(((out["p_win_prob"] >= 0.0) & (out["p_win_prob"] <= 1.0)).all())
        self.assertEqual(tuple(out["aux_survival_logits"].shape), (4, 2))

    def test_reset_calibration_heads_only_p_win_head_present(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            CALIBRATION_HEAD_PREFIXES,
            apply_head_reset_flags,
        )

        model, _cfg = _make_small_model(use_aux_survival_head=False)
        self.assertIsNone(model.aux_survival_head)
        _perturb_params(model, seed=12)
        before = _state_dict(model)
        with contextlib.redirect_stdout(io.StringIO()):
            meta = apply_head_reset_flags(
                model,
                types.SimpleNamespace(reset_calibration_heads=True),
            )
        after = _state_dict(model)
        self.assertEqual(meta["calibration_heads_reset"], ["p_win_calib_head"])
        self.assertTrue(_unchanged_except(before, after, CALIBRATION_HEAD_PREFIXES))
        self.assertTrue(_changed(before, after, "p_win_calib_head."))

    def test_combined_reset_critic_and_calibration_heads(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            CALIBRATION_HEAD_PREFIXES,
            CRITIC_HEAD_PREFIXES,
            apply_head_reset_flags,
        )

        critic_prefixes = ("value_head.", "critic_mlp.")
        allowed = tuple(dict.fromkeys((*CRITIC_HEAD_PREFIXES, *CALIBRATION_HEAD_PREFIXES)))

        # Existing --reset-critic-head alone must NOT touch p_win/aux heads.
        model_only, _cfg = _make_small_model()
        _perturb_params(model_only, seed=21)
        before_only = _state_dict(model_only)
        with contextlib.redirect_stdout(io.StringIO()):
            meta_only = apply_head_reset_flags(
                model_only,
                types.SimpleNamespace(reset_critic_head=True),
            )
        after_only = _state_dict(model_only)
        self.assertEqual(meta_only["critic_heads_reset"], ["value_head", "critic_mlp"])
        self.assertEqual(meta_only["calibration_heads_reset"], [])
        self.assertTrue(_unchanged_except(before_only, after_only, critic_prefixes))
        for prefix in ("p_win_calib_head.", "aux_survival_head."):
            for name in before_only:
                if name.startswith(prefix):
                    self.assertTrue(
                        torch.equal(before_only[name], after_only[name]), name
                    )

        # Combined flags reset value_head + critic_mlp + p_win_calib + aux only.
        model_both, _cfg2 = _make_small_model()
        _perturb_params(model_both, seed=22)
        before_both = _state_dict(model_both)
        with contextlib.redirect_stdout(io.StringIO()):
            meta_both = apply_head_reset_flags(
                model_both,
                types.SimpleNamespace(
                    reset_critic_head=True,
                    reset_calibration_heads=True,
                ),
            )
        after_both = _state_dict(model_both)
        self.assertEqual(meta_both["critic_heads_reset"], ["value_head", "critic_mlp"])
        self.assertEqual(
            meta_both["calibration_heads_reset"],
            ["p_win_calib_head", "aux_survival_head"],
        )
        self.assertTrue(_unchanged_except(before_both, after_both, allowed))
        for prefix in (
            "value_head.",
            "critic_mlp.",
            "p_win_calib_head.",
            "aux_survival_head.",
        ):
            self.assertTrue(_changed(before_both, after_both, prefix), prefix)

    def test_freeze_policy_encoder_optimizer_and_steps(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES,
            build_ppo_optimizer,
            set_critic_only_trainable,
            set_policy_encoder_frozen,
        )

        model, _cfg = _make_small_model()
        _perturb_params(model, seed=31, scale=0.02)
        trainable_names = set_policy_encoder_frozen(model)
        expected_allowed = {
            name
            for name, _p in model.named_parameters()
            if name.startswith(FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES)
        }
        self.assertEqual(set(trainable_names), expected_allowed)
        for name, param in model.named_parameters():
            expected = name.startswith(FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES)
            self.assertEqual(param.requires_grad, expected, name)
        # Explicitly verify key allowed and forbidden groups.
        allowed_names = {name for name in trainable_names}
        for required in (
            "value_head.weight",
            "critic_mlp.base.weight",
            "p_win_calib_head.1.weight",
            "aux_survival_head.weight",
        ):
            self.assertIn(required, allowed_names)
        for forbidden in (
            "play_scorer.out.weight",
            "disc_scorer.out.weight",
            "p_win_head.weight",
            "ante_head.weight",
        ):
            self.assertIn(forbidden, dict(model.named_parameters()))
            self.assertNotIn(forbidden, allowed_names)

        # Default no-split optimizer excludes frozen params (and split path too).
        opt = build_ppo_optimizer(model, lr=1.0e-2, device=torch.device("cpu"))
        opt_ids = {
            id(p) for group in opt.param_groups for p in group["params"]
        }
        self.assertEqual(
            opt_ids,
            {id(p) for name, p in model.named_parameters() if name in expected_allowed},
        )
        frozen_ids = {
            id(p)
            for name, p in model.named_parameters()
            if name not in expected_allowed
        }
        self.assertTrue(opt_ids.isdisjoint(frozen_ids))
        opt_split = build_ppo_optimizer(
            model,
            lr=1.0e-2,
            device=torch.device("cpu"),
            skip_lr_mult=5.0,
            skip_weight_decay=0.0,
            p_win_lr_mult=2.0,
        )
        split_ids = {
            id(p) for group in opt_split.param_groups for p in group["params"]
        }
        self.assertTrue(split_ids.issubset(opt_ids))
        self.assertTrue(split_ids.isdisjoint(frozen_ids))

        before = _state_dict(model)
        g, groups, cats, pad, priv = _make_dummy_inputs(model, batch_size=6, seed=5)
        model.train()
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            out = model(
                g,
                groups,
                cats,
                pad,
                privileged=None if step == 0 else priv,
                compute_aux_heads=True,
            )
            loss = (
                (out["value"].float() - 0.25).pow(2).mean()
                + 0.5 * (out["p_win_calib_logit"].float() - 0.5).pow(2).mean()
                + 0.5 * (out["aux_survival_logits"].float() - 0.3).pow(2).mean()
                + 0.1 * out["policy_logits"].float().pow(2).mean()
            )
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            opt.step()
        after = _state_dict(model)
        # Frozen params are bit-identical (zero update); allowed heads move.
        for name in before:
            if name in expected_allowed:
                continue
            self.assertTrue(torch.equal(before[name], after[name]), name)
        for prefix in (
            "value_head.",
            "critic_mlp.",
            "p_win_calib_head.",
            "aux_survival_head.",
        ):
            self.assertTrue(_changed(before, after, prefix), prefix)
        # Optimizer state contains only allowed params.
        self.assertTrue(opt.state)
        allowed_ids = {id(p) for name, p in model.named_parameters() if name in expected_allowed}
        for state_param in opt.state:
            self.assertIn(id(state_param), allowed_ids)

        # Legacy set_critic_only_trainable semantics are unchanged: aux_survival_head
        # is NOT a CRITIC_HEAD_PREFIX member, while p_win_calib_head is.
        set_critic_only_trainable(model, critic_only=True)
        self.assertTrue(model.p_win_calib_head[1].weight.requires_grad)
        self.assertFalse(model.aux_survival_head.weight.requires_grad)
        self.assertFalse(model.play_scorer.out.weight.requires_grad)
        set_critic_only_trainable(model, critic_only=False)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_freeze_policy_encoder_never_unfreezes_after_critic_warmup(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES,
            build_ppo_optimizer,
            ppo_update,
            set_policy_encoder_frozen,
            set_update_trainable,
        )
        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer

        def make_buffer():
            buf = TokenRolloutBuffer(4, pointer_mode=False, obs_version="v7")
            buf.size = 4
            buf.global_feats[:] = 0.0
            buf.global_feats[:, 3] = 1.0
            buf.pad_mask[:] = False
            buf.action_mask[:] = False
            buf.action_mask[:, 0] = True
            buf.action_mask[:, 1] = True
            buf.actions[:] = 0
            buf.log_probs[:] = np.asarray(
                [-0.30, -0.55, -0.80, -1.05], dtype=np.float32
            )
            buf.values[:] = 0.2
            buf.rewards[:] = 0.0
            buf.dones[:] = False
            buf.truncated[:] = False
            buf.phase_idx[:] = 3
            buf.dones[2] = True
            return buf

        def make_args(*, freeze: bool):
            return types.SimpleNamespace(
                n_epochs=1,
                minibatch_size=4,
                microbatch_size=4,
                clip_range=0.2,
                vf_coef=0.5,
                ent_coef=0.0,
                subset_ent_coef=0.0,
                shop_ent_mult=1.0,
                combat_ent_mult=1.0,
                kl_temp=1.0,
                max_grad_norm=10.0,
                target_kl=None,
                enable_subset_scorer=False,
                value_clip=0.0,
                shop_kl_mult=1.0,
                n_envs=1,
                use_mc_pwin_advantage=False,
                p_win_coef=0.0,
                aux_survival_coef=0.0,
                eval_batch_size=8,
                p_win_lr_mult=1.0,
                exit_batch_size=8,
                freeze_policy_encoder=freeze,
            )

        model, _cfg = _make_small_model(
            use_privileged_critic=False,
            enable_subset_scorer=False,
        )
        set_policy_encoder_frozen(model)
        opt = build_ppo_optimizer(model, lr=1.0e-2, device=torch.device("cpu"))
        stats = ppo_update(
            model=model,
            optimizer=opt,
            buffer=make_buffer(),
            returns=np.zeros(4, dtype=np.float32),
            advantages=np.asarray([0.5, 0.25, -0.25, -0.5], dtype=np.float32),
            beta=0.0,
            args=make_args(freeze=True),
            device=torch.device("cpu"),
            critic_warmup_updates_remaining=1,
            has_teacher=False,
        )
        self.assertEqual(int(stats["critic_warmup_updates_remaining"]), 0)
        for name, param in model.named_parameters():
            expected = name.startswith(FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES)
            self.assertEqual(param.requires_grad, expected, f"post-warmup {name}")
        # Even a direct legacy-style unfreeze request keeps the policy frozen.
        set_update_trainable(model, critic_only=False, freeze_policy_encoder=True)
        for name, param in model.named_parameters():
            expected = name.startswith(FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES)
            self.assertEqual(param.requires_grad, expected, f"forced {name}")

        # With flag False, warmup transition must keep exact legacy semantics
        # (all parameters unfrozen after warmup completes).
        model_legacy, _cfg2 = _make_small_model(
            use_privileged_critic=False,
            enable_subset_scorer=False,
        )
        for param in model_legacy.parameters():
            param.requires_grad_(True)
        opt_legacy = build_ppo_optimizer(
            model_legacy, lr=1.0e-2, device=torch.device("cpu")
        )
        stats_legacy = ppo_update(
            model=model_legacy,
            optimizer=opt_legacy,
            buffer=make_buffer(),
            returns=np.zeros(4, dtype=np.float32),
            advantages=np.asarray([0.5, 0.25, -0.25, -0.5], dtype=np.float32),
            beta=0.0,
            args=make_args(freeze=False),
            device=torch.device("cpu"),
            critic_warmup_updates_remaining=1,
            has_teacher=False,
        )
        self.assertEqual(int(stats_legacy["critic_warmup_updates_remaining"]), 0)
        self.assertTrue(all(p.requires_grad for p in model_legacy.parameters()))

    def test_checkpoint_and_summary_metadata_audit_trail(self) -> None:
        from balatro_fsd.training.checkpoint import (
            CheckpointFormatError,
            load_token_checkpoint,
            save_token_checkpoint,
        )
        from balatro_fsd.training.ppo_trainer import (
            apply_head_reset_flags,
            record_trainer_reset_metadata,
        )

        model, cfg = _make_small_model()
        _perturb_params(model, seed=41)
        with contextlib.redirect_stdout(io.StringIO()):
            meta = apply_head_reset_flags(
                model,
                types.SimpleNamespace(
                    reset_critic_head=True,
                    reset_calibration_heads=True,
                    freeze_policy_encoder=True,
                ),
            )
        online: dict = {}
        recorded = record_trainer_reset_metadata(cfg, online, meta)
        self.assertEqual(
            recorded,
            {
                "reset_critic_head": True,
                "reset_calibration_heads": True,
                "freeze_policy_encoder": True,
                "critic_heads_reset": ["value_head", "critic_mlp"],
                "calibration_heads_reset": [
                    "p_win_calib_head",
                    "aux_survival_head",
                ],
            },
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            path = tmp / "with_meta.pt"
            save_token_checkpoint(path, model, cfg, {"init": "test"}, online)
            loaded, loaded_cfg, _stats, _vm, _vs, loaded_online = load_token_checkpoint(
                path, device="cpu"
            )
            for key, value in recorded.items():
                self.assertEqual(loaded_cfg[key], value, key)
                self.assertEqual(loaded_online[key], value, key)
            for name, tensor in model.state_dict().items():
                self.assertTrue(
                    torch.equal(tensor.cpu(), loaded.state_dict()[name].cpu()), name
                )

            # Legacy checkpoint without the new metadata keys loads unchanged.
            legacy_cfg = __import__("copy").deepcopy(cfg)
            for key in recorded:
                legacy_cfg.pop(key, None)
            legacy_path = tmp / "legacy.pt"
            save_token_checkpoint(legacy_path, model, legacy_cfg, {"init": "legacy"}, {})
            _lm, lcfg, _ls, _lvm, _lvs, lonline = load_token_checkpoint(
                legacy_path, device="cpu"
            )
            for key in recorded:
                self.assertNotIn(key, lcfg)
                self.assertNotIn(key, lonline)

            # Invalid metadata types are rejected by checkpoint validation.
            bad_cfg = __import__("copy").deepcopy(cfg)
            bad_cfg["reset_calibration_heads"] = "yes"
            bad_path = tmp / "bad.pt"
            save_token_checkpoint(bad_path, model, bad_cfg, {}, {})
            with self.assertRaises(CheckpointFormatError):
                load_token_checkpoint(bad_path, device="cpu")

    def test_run_ppo_summary_runtime_records_flags(self) -> None:
        from balatro_fsd.training import ppo_trainer as ppo
        from balatro_fsd.training.checkpoint import save_token_checkpoint

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model, cfg = _make_small_model()
            ckpt = tmp / "in.pt"
            save_token_checkpoint(ckpt, model, cfg, {"init": "test"}, {})
            runtime_cfg = {
                "device": "cpu",
                "free_vram_gb": 0.0,
                "total_vram_gb": 0.0,
                "microbatch_size": 4,
                "accum_steps": 1,
                "rollout_buffer": "cpu",
                "non_blocking_staging": False,
                "bf16_autocast": False,
                "cuda_mem_fraction": 0.0,
                "pin_memory": False,
                "probe": None,
            }

            class FakeSaver:
                def __init__(self, *a, **k):
                    pass

                def close(self):
                    pass

            class FakeRolloutState:
                def __init__(self, *a, **k):
                    self.env = types.SimpleNamespace(
                        steering_metrics_json=lambda: "{}"
                    )

            with (
                mock.patch.object(
                    ppo, "resolve_runtime_microbatch", return_value=dict(runtime_cfg)
                ),
                mock.patch.object(ppo, "NativeTokenRolloutState", FakeRolloutState),
                mock.patch.object(ppo, "AsyncCheckpointSaver", FakeSaver),
            ):
                args = self.trainer.build_parser().parse_args(
                    [
                        "--stage",
                        "ppo",
                        "--checkpoint",
                        str(ckpt),
                        "--out",
                        str(tmp / "out.pt"),
                        "--summary-out",
                        str(tmp / "summary.json"),
                        "--steering-log",
                        str(tmp / "steering.jsonl"),
                        "--cycles",
                        "0",
                        "--device",
                        "cpu",
                        "--n-envs",
                        "1",
                        "--n-threads",
                        "1",
                        "--torch-threads",
                        "1",
                        "--rollout-steps",
                        "8",
                        "--minibatch-size",
                        "4",
                        "--max-steps",
                        "16",
                        "--obs-version",
                        "v7",
                        "--policy-head-mode",
                        "phase_multi",
                        "--critic-mode",
                        "scalar",
                        "--kl-beta0",
                        "0.0",
                        "--no-amp-bf16",
                        "--reset-critic-head",
                        "--reset-calibration-heads",
                        "--freeze-policy-encoder",
                        "--seed-prefix",
                        "V40_RESET_TEST_",
                    ]
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    ppo.run_ppo(
                        args,
                        device=torch.device("cpu"),
                        reward_cfg={},
                        ppo_cfg={},
                    )
            summary = json.loads((tmp / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("reset_critic_head", summary)
            self.assertTrue(summary["reset_critic_head"])
            self.assertTrue(summary["reset_calibration_heads"])
            self.assertTrue(summary["freeze_policy_encoder"])
            self.assertEqual(
                summary["critic_heads_reset"], ["value_head", "critic_mlp"]
            )
            self.assertEqual(
                summary["calibration_heads_reset"],
                ["p_win_calib_head", "aux_survival_head"],
            )
            rt = summary["runtime_config"]
            self.assertTrue(rt["reset_critic_head"])
            self.assertTrue(rt["reset_calibration_heads"])
            self.assertTrue(rt["freeze_policy_encoder"])
            self.assertEqual(rt["critic_heads_reset"], ["value_head", "critic_mlp"])
            self.assertEqual(
                rt["calibration_heads_reset"],
                ["p_win_calib_head", "aux_survival_head"],
            )


if __name__ == "__main__":
    unittest.main()
