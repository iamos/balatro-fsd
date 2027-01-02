"""CPU unit tests for Track B: V42-R1-LAYER-FUSED-DECOUPLED-PMA."""

from __future__ import annotations

import importlib.util
import math
import tempfile
import time
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _group_token_ranges(model) -> dict[str, tuple[int, int]]:
    ranges: dict[str, tuple[int, int]] = {}
    cursor = 1
    for name in model.token_groups:
        slots = int(model.group_max_slots[name])
        ranges[name] = (cursor, cursor + slots)
        cursor += slots
    return ranges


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
        "use_v41_new_feature_adapter": True,
        "use_p_win_head": True,
        "critic_mode": "hl_gauss",
        "critic_num_bins": 51,
        "value_v_min": -0.1,
        "value_v_max": 1.0,
    }
    cfg.update(overrides)
    return cfg


def _make_batch(model, *, batch: int = 3, seed: int = 19, all_pad_last: bool = False):
    import torch

    from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS, TOKEN_SEQ_LEN

    gen = torch.Generator(device="cpu").manual_seed(seed)
    global_feats = torch.randn(batch, model.global_token_dim, generator=gen)
    global_feats[:, :6] = 0.0
    for i in range(batch):
        global_feats[i, 1 if (i % 2 == 0) else 3] = 1.0

    groups = [
        torch.randn(
            batch,
            model.group_max_slots[name],
            model.group_dims[name],
            generator=gen,
        )
        for name in model.token_groups
    ]
    cat_ids = torch.zeros(batch, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS, dtype=torch.long)
    pad_mask = torch.ones(batch, TOKEN_SEQ_LEN, dtype=torch.bool)
    pad_mask[:, 0] = False

    ranges = _group_token_ranges(model)
    for grp_name, n_valid in (
        ("hand", 4),
        ("jokers", 3),
        ("consumables", 2),
        ("shop", 3),
        ("pack", 3),
        ("boss", 1),
        ("hand_levels", 1),
        ("deck_summary", 1),
    ):
        s, _e = ranges[grp_name]
        pad_mask[:, s : s + n_valid] = False
        for slot_off in range(n_valid):
            cat_ids[:, (s - 1) + slot_off, 0] = (slot_off + 1) % 8
            cat_ids[:, (s - 1) + slot_off, 1] = (slot_off + 2) % 8

    if all_pad_last and batch >= 1:
        pad_mask[-1, 1:] = True

    entity_mask = torch.zeros(batch, 17, TOKEN_SEQ_LEN, dtype=torch.bool)
    for grp_name, action_t, n_valid in (
        ("jokers", 13, 3),
        ("shop", 5, 3),
        ("pack", 11, 3),
        ("consumables", 15, 2),
    ):
        s, _e = ranges[grp_name]
        entity_mask[:, action_t, s : s + n_valid] = True
    if all_pad_last and batch >= 1:
        entity_mask[-1] = False

    subset_max = 16
    subset_feat_dim = 10
    play_masks = torch.zeros(batch, subset_max, dtype=torch.long)
    disc_masks = torch.zeros(batch, subset_max, dtype=torch.long)
    play_feats = torch.randn(batch, subset_max, subset_feat_dim, generator=gen)
    disc_feats = torch.randn(batch, subset_max, subset_feat_dim, generator=gen)
    play_counts = torch.full((batch,), 4, dtype=torch.long)
    disc_counts = torch.full((batch,), 3, dtype=torch.long)
    if all_pad_last and batch >= 1:
        play_counts[-1] = 0
        disc_counts[-1] = 0
    for i in range(4):
        play_masks[:, i] = 1 << i
    for i in range(3):
        disc_masks[:, i] = 1 << i

    physics_summary = None
    if getattr(model, "use_physics_skip", False):
        skip_dim = int(getattr(model, "physics_skip_dim", 64))
        physics_summary = torch.randn(batch, skip_dim, generator=gen)

    return {
        "global": global_feats,
        "groups": groups,
        "cat_ids": cat_ids,
        "pad_mask": pad_mask,
        "entity_mask": entity_mask,
        "play_masks": play_masks,
        "play_feats": play_feats,
        "play_counts": play_counts,
        "disc_masks": disc_masks,
        "disc_feats": disc_feats,
        "disc_counts": disc_counts,
        "physics_summary": physics_summary,
    }


def _forward(model, batch, *, privileged=None):
    return model(
        batch["global"],
        batch["groups"],
        batch["cat_ids"],
        batch["pad_mask"],
        privileged=privileged,
        play_masks=batch["play_masks"],
        play_feats=batch["play_feats"],
        play_counts=batch["play_counts"],
        disc_masks=batch["disc_masks"],
        disc_feats=batch["disc_feats"],
        disc_counts=batch["disc_counts"],
        entity_mask=batch["entity_mask"],
        physics_summary=batch.get("physics_summary"),
    )


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestV42LayerFusedPMA(unittest.TestCase):
    def _build_model(self, cfg: dict[str, object], seed: int = 17):
        import torch

        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        torch.manual_seed(seed)
        return BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg))

    def test_validation_and_disabled_0ulp_non_regression(self) -> None:
        import torch

        from balatro_fsd.diagnostics.repr_health import v42_layer_mix_weights

        with self.assertRaises(ValueError):
            self._build_model(
                _base_cfg(use_v42_layer_fused_pma=True, v42_pma_pol_queries=0)
            )
        with self.assertRaises(ValueError):
            self._build_model(
                _base_cfg(use_v42_layer_fused_pma=True, v42_pma_val_queries=0)
            )

        for mode in ("legacy", "replace", "balance_gate"):
            with self.subTest(mode=mode):
                m_base = self._build_model(
                    _base_cfg(
                        v42_readout_mode=mode,
                        use_v41_cls_readout=(mode != "legacy"),
                    ),
                    seed=31,
                ).eval()
                m_off = self._build_model(
                    _base_cfg(
                        v42_readout_mode=mode,
                        use_v41_cls_readout=(mode != "legacy"),
                        use_v42_layer_fused_pma=False,
                        v42_pma_pol_queries=4,
                        v42_pma_val_queries=4,
                    ),
                    seed=31,
                ).eval()
                self.assertEqual(
                    list(m_base.state_dict().keys()),
                    list(m_off.state_dict().keys()),
                )
                self.assertIsNone(v42_layer_mix_weights(m_off))
                self.assertIsNone(m_off.v42_layer_mix_logits)
                self.assertIsNone(m_off.v42_pol_pma_proj)
                self.assertIsNone(m_off.v42_val_pma_proj)
                batch = _make_batch(m_base, batch=3, seed=41)
                with torch.no_grad():
                    o1 = _forward(m_base, batch)
                    o2 = _forward(m_off, batch)
                for k in ("features", "policy_logits", "value", "value_logits"):
                    self.assertTrue(torch.equal(o1[k], o2[k]), f"{mode}/{k}")

    def test_padding_invariance_and_all_pad_finite(self) -> None:
        import torch

        keys = (
            "policy_logits",
            "pointer_entity_logits",
            "value",
            "value_logits",
            "p_win_calib_logit",
            "play_subset_logits",
            "disc_subset_logits",
        )
        for mode in ("balance_gate", "replace"):
            with self.subTest(mode=mode):
                model = self._build_model(
                    _base_cfg(
                        v42_readout_mode=mode,
                        use_v42_layer_fused_pma=True,
                        v42_pma_pol_queries=4,
                        v42_pma_val_queries=3,
                        v42_readout_gate_init=-1.0,
                    ),
                    seed=13,
                ).eval()
                if mode == "balance_gate":
                    self.assertIsNone(model.v42_readout_gate)
                    self.assertIsNotNone(model.v42_pol_readout_gate)
                    self.assertIsNotNone(model.v42_val_readout_gate)
                batch = _make_batch(model, batch=4, seed=21, all_pad_last=True)
                with torch.no_grad():
                    base_out = _forward(model, batch)
                for key in keys:
                    self.assertTrue(
                        torch.isfinite(base_out[key]).all(), f"{mode}/{key} non-finite"
                    )

                ranges = _group_token_ranges(model)
                pert_groups = [g.clone() for g in batch["groups"]]
                pert_cat = batch["cat_ids"].clone()
                pad = batch["pad_mask"]
                gen = torch.Generator(device="cpu").manual_seed(99)
                for idx, name in enumerate(model.token_groups):
                    s, e = ranges[name]
                    slot_pad = pad[:, s:e]
                    noise = (
                        torch.randint(
                            0, 2, pert_groups[idx].shape, generator=gen
                        ).float()
                        * 2.0
                        - 1.0
                    ) * 1.0e4
                    pert_groups[idx] = torch.where(
                        slot_pad.unsqueeze(-1), noise, pert_groups[idx]
                    )
                    cat_noise = torch.zeros_like(pert_cat[:, s - 1 : e - 1])
                    if model.cat_embeddings is not None:
                        for f_i, emb in enumerate(model.cat_embeddings):
                            hi = int(emb.num_embeddings)
                            if hi > 1:
                                cat_noise[..., f_i] = torch.randint(
                                    1, hi, cat_noise[..., f_i].shape, generator=gen
                                )
                    pert_cat[:, s - 1 : e - 1] = torch.where(
                        slot_pad.unsqueeze(-1),
                        cat_noise,
                        pert_cat[:, s - 1 : e - 1],
                    )
                pert_batch = {**batch, "groups": pert_groups, "cat_ids": pert_cat}
                with torch.no_grad():
                    pert_out = _forward(model, pert_batch)
                for key in keys:
                    diff = float((base_out[key] - pert_out[key]).abs().max().item())
                    self.assertEqual(diff, 0.0, f"{mode}/{key} diff={diff}")

    def test_slot_permutation_invariance_and_equivariance(self) -> None:
        import torch

        model = self._build_model(
            _base_cfg(
                v42_readout_mode="balance_gate",
                use_pos_embedding=False,
                use_v42_layer_fused_pma=True,
                v42_pma_pol_queries=4,
                v42_pma_val_queries=4,
            ),
            seed=29,
        ).eval()
        batch = _make_batch(model, batch=3, seed=31)
        with torch.no_grad():
            base_out = _forward(model, batch)

        ranges = _group_token_ranges(model)
        group_idx = {name: i for i, name in enumerate(model.token_groups)}
        perms = {
            "hand": [2, 0, 3, 1],
            "jokers": [2, 0, 1],
            "shop": [1, 2, 0],
            "pack": [2, 1, 0],
        }
        perm_groups = [g.clone() for g in batch["groups"]]
        perm_cat = batch["cat_ids"].clone()
        perm_pad = batch["pad_mask"].clone()
        perm_ent_mask = batch["entity_mask"].clone()
        seq_perm = torch.arange(batch["pad_mask"].shape[1], dtype=torch.long)
        for name, p_local in perms.items():
            gi = group_idx[name]
            s, _e = ranges[name]
            k = len(p_local)
            idx_t = torch.tensor(p_local, dtype=torch.long)
            perm_groups[gi][:, :k] = batch["groups"][gi][:, idx_t]
            perm_cat[:, s - 1 : s - 1 + k] = batch["cat_ids"][:, s - 1 : s - 1 + k][
                :, idx_t
            ]
            perm_pad[:, s : s + k] = batch["pad_mask"][:, s : s + k][:, idx_t]
            perm_ent_mask[:, :, s : s + k] = batch["entity_mask"][:, :, s : s + k][
                :, :, idx_t
            ]
            seq_perm[s : s + k] = s + idx_t

        with torch.no_grad():
            perm_out = _forward(
                model,
                {
                    **batch,
                    "groups": perm_groups,
                    "cat_ids": perm_cat,
                    "pad_mask": perm_pad,
                    "entity_mask": perm_ent_mask,
                },
            )
        for key in ("policy_logits", "value", "value_logits", "p_win_calib_logit"):
            diff = float((base_out[key] - perm_out[key]).abs().max().item())
            self.assertLessEqual(diff, 1e-5, f"{key} diff={diff}")
        expected_ent = base_out["pointer_entity_logits"][:, :, seq_perm]
        ent_diff = float(
            (expected_ent - perm_out["pointer_entity_logits"])
            .masked_fill(~(~perm_pad).unsqueeze(1), 0.0)
            .abs()
            .max()
            .item()
        )
        self.assertLessEqual(ent_diff, 1e-5, f"entity diff={ent_diff}")

    def test_illegal_action_prob_zero_under_extreme_logits(self) -> None:
        import torch

        from balatro_fsd.training.policy_math import masked_distribution

        model = self._build_model(
            _base_cfg(
                v42_readout_mode="balance_gate",
                use_v42_layer_fused_pma=True,
                v42_pma_pol_queries=4,
                v42_pma_val_queries=4,
            ),
            seed=71,
        ).eval()
        batch = _make_batch(model, batch=3, seed=73)
        with torch.no_grad():
            logits = _forward(model, batch)["policy_logits"].clone()
        logits[:, 0] = 1.0e4
        logits[:, 2] = -1.0e4
        logits[:, 5] = 1.0e4  # illegal extreme logit
        action_mask = torch.zeros_like(logits, dtype=torch.bool)
        action_mask[:, 0] = True
        action_mask[:, 1] = True
        _, probs = masked_distribution(logits, action_mask)
        self.assertTrue(torch.isfinite(probs).all())
        self.assertEqual(
            float(probs.masked_fill(action_mask, 0.0).abs().max().item()), 0.0
        )

    def test_asymmetric_critic_zero_leakage(self) -> None:
        import torch

        model = self._build_model(
            _base_cfg(
                v42_readout_mode="balance_gate",
                use_dual_privileged_critic=True,
                use_v42_layer_fused_pma=True,
                v42_pma_pol_queries=4,
                v42_pma_val_queries=4,
            ),
            seed=43,
        ).eval()
        with torch.no_grad():
            torch.nn.init.normal_(
                model.value_head_priv_combat.weight[:, model.head_in_dim :],
                std=0.1,
            )
            torch.nn.init.normal_(
                model.value_head_priv_shop.weight[:, model.head_in_dim :],
                std=0.1,
            )
        batch = _make_batch(model, batch=3, seed=47)
        bsz = batch["global"].shape[0]
        priv_zeros = torch.zeros(bsz, int(model.priv_dim))
        priv_large = torch.randn(bsz, int(model.priv_dim)) * 100.0
        with torch.no_grad():
            out_none = _forward(model, batch, privileged=None)
            out_zeros = _forward(model, batch, privileged=priv_zeros)
            out_large = _forward(model, batch, privileged=priv_large)
        for key in (
            "policy_logits",
            "pointer_entity_logits",
            "play_subset_logits",
            "disc_subset_logits",
            "value_pub",
            "value_logits_pub",
            "p_win_calib_logit",
        ):
            self.assertEqual(
                float((out_none[key] - out_zeros[key]).abs().max().item()), 0.0, key
            )
            self.assertEqual(
                float((out_none[key] - out_large[key]).abs().max().item()), 0.0, key
            )
        self.assertGreater(
            float((out_zeros["value"] - out_large["value"]).abs().max().item()), 1e-4
        )

    def test_v41_warmstart_backward_reinit_and_repr_health(self) -> None:
        # Prefer real V41 seg6 checkpoint if present in checkout or via env var; else synthetic.
        import os

        import torch

        from balatro_fsd.diagnostics.repr_health import (
            v42_layer_mix_weights,
            v42_readout_branch_norms_for_batch,
            v42_readout_gate_stats,
        )
        from balatro_fsd.training.checkpoint import (
            load_token_checkpoint,
            save_token_checkpoint,
        )

        env_ckpt = os.environ.get("BALATRO_V41_SEG6_CKPT")
        real_ckpt = (
            Path(env_ckpt)
            if env_ckpt
            else Path(__file__).resolve().parents[2]
            / "artifacts"
            / "v41_run"
            / "main"
            / "entity_token_v41_main_seg6.pt"
        )
        with tempfile.TemporaryDirectory() as td:
            if real_ckpt.exists():
                ckpt_path = real_ckpt
            else:
                v41_cfg = _base_cfg(
                    use_v41_cls_readout=True,
                    v42_readout_mode="legacy",
                )
                v41_model = self._build_model(v41_cfg, seed=55)
                ckpt_path = Path(td) / "synthetic_v41.pt"
                save_token_checkpoint(ckpt_path, v41_model, v41_cfg, {}, {})

            model, loaded_cfg, *_ = load_token_checkpoint(
                ckpt_path,
                device="cpu",
                v42_readout_mode="balance_gate",
                v42_readout_gate_init=-1.5,
                use_v42_layer_fused_pma=True,
                v42_pma_pol_queries=4,
                v42_pma_val_queries=3,
            )
            self.assertTrue(model.use_v42_layer_fused_pma)
            self.assertTrue(loaded_cfg["use_v42_layer_fused_pma"])
            self.assertEqual(loaded_cfg["v42_pma_pol_queries"], 4)
            self.assertEqual(loaded_cfg["v42_pma_val_queries"], 3)
            self.assertIsNone(model.v42_readout_gate)

            # 1-step backward verifies non-zero finite grads on all PMA + mix + gate params.
            model.train()
            batch = _make_batch(model, batch=4, seed=61)
            out = _forward(model, batch)
            loss = (
                out["policy_logits"].pow(2).mean()
                + out["value"].pow(2).mean()
                + out["value_logits"].pow(2).mean()
            )
            loss.backward()
            for name in (
                "v42_layer_mix_logits",
                "v42_pol_pma_queries",
                "v42_val_pma_queries",
                "v42_pol_readout_gate",
                "v42_val_readout_gate",
            ):
                p = getattr(model, name)
                self.assertIsNotNone(p.grad, f"missing grad on {name}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"non-finite grad on {name}")
                self.assertGreater(
                    float(p.grad.abs().max().item()), 0.0, f"zero grad on {name}"
                )
            for mod_name in (
                "v42_pol_pma_attn",
                "v42_pol_pma_norm",
                "v42_pol_pma_proj",
                "v42_val_pma_attn",
                "v42_val_pma_norm",
                "v42_val_pma_proj",
            ):
                mod = getattr(model, mod_name)
                nonzero = False
                for pname, param in mod.named_parameters():
                    self.assertIsNotNone(param.grad, f"missing grad {mod_name}.{pname}")
                    self.assertTrue(
                        torch.isfinite(param.grad).all(),
                        f"non-finite grad {mod_name}.{pname}",
                    )
                    if float(param.grad.abs().max().item()) > 0.0:
                        nonzero = True
                self.assertTrue(nonzero, f"all grads zero on {mod_name}")

            # repr_health checks
            model.eval()
            mix = v42_layer_mix_weights(model)
            self.assertIsNotNone(mix)
            assert mix is not None
            self.assertEqual(len(mix), model.num_layers)
            self.assertAlmostEqual(sum(mix), 1.0, delta=1e-4)

            gstats = v42_readout_gate_stats(model)
            self.assertTrue(gstats["enabled"])
            self.assertTrue(gstats["decoupled"])
            self.assertEqual(gstats["layer_mix_weights"], mix)
            expected_g = 1.0 / (1.0 + math.exp(1.5))
            self.assertAlmostEqual(float(gstats["pol_mean"]), expected_g, delta=1e-5)
            self.assertAlmostEqual(float(gstats["val_mean"]), expected_g, delta=1e-5)

            bnorms = v42_readout_branch_norms_for_batch(
                model,
                batch["global"],
                batch["groups"],
                batch["cat_ids"],
                batch["pad_mask"],
                max_batch=4,
            )
            self.assertIn("pol_pma_norm", bnorms)
            self.assertIn("val_pma_norm", bnorms)
            self.assertEqual(bnorms["layer_mix_weights"], mix)
            self.assertGreater(float(bnorms["pol_pma_norm"]), 0.0)
            self.assertGreater(float(bnorms["val_pma_norm"]), 0.0)

            # Mutate then save & reload with reinit_v42_readout=True.
            with torch.no_grad():
                model.v42_layer_mix_logits.fill_(3.0)
                model.v42_pol_readout_gate.fill_(5.0)
                model.v42_val_readout_gate.fill_(-5.0)
            pma_ckpt = Path(td) / "pma_mutated.pt"
            save_token_checkpoint(pma_ckpt, model, loaded_cfg, {}, {})
            reloaded, _, *_ = load_token_checkpoint(
                pma_ckpt,
                device="cpu",
                reinit_v42_readout=True,
            )
            self.assertTrue(
                torch.equal(
                    reloaded.v42_layer_mix_logits.detach(),
                    torch.zeros_like(reloaded.v42_layer_mix_logits),
                )
            )
            self.assertTrue(
                torch.allclose(
                    reloaded.v42_pol_readout_gate.detach(),
                    torch.full_like(reloaded.v42_pol_readout_gate, -1.5),
                )
            )
            self.assertTrue(
                torch.allclose(
                    reloaded.v42_val_readout_gate.detach(),
                    torch.full_like(reloaded.v42_val_readout_gate, -1.5),
                )
            )

    def test_cpu_inference_latency_overhead(self) -> None:
        import torch

        cfg_base = _base_cfg(
            d_model=256,
            nhead=4,
            num_layers=4,
            dim_feedforward=1024,
            v42_readout_mode="balance_gate",
            use_v41_cls_readout=True,
            use_v42_decoupled_readout=True,
        )
        cfg_pma = _base_cfg(
            d_model=256,
            nhead=4,
            num_layers=4,
            dim_feedforward=1024,
            v42_readout_mode="balance_gate",
            use_v42_layer_fused_pma=True,
            v42_pma_pol_queries=4,
            v42_pma_val_queries=4,
        )
        m_base = self._build_model(cfg_base, seed=7).eval()
        m_pma = self._build_model(cfg_pma, seed=7).eval()
        for bsz, n_iters in ((1, 30), (64, 10)):
            batch = _make_batch(m_base, batch=bsz, seed=11)
            with torch.no_grad():
                for _ in range(3):
                    _forward(m_base, batch)
                    _forward(m_pma, batch)
                t0 = time.perf_counter()
                for _ in range(n_iters):
                    _forward(m_base, batch)
                base_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

                t1 = time.perf_counter()
                for _ in range(n_iters):
                    _forward(m_pma, batch)
                pma_ms = (time.perf_counter() - t1) * 1000.0 / n_iters
            delta_ms = pma_ms - base_ms
            print(
                f"[V42-PMA-BENCH] batch={bsz} base={base_ms:.3f}ms "
                f"pma={pma_ms:.3f}ms delta={delta_ms:+.3f}ms"
            )
            self.assertTrue(math.isfinite(delta_ms))

    def test_optimizer_grouping_and_run_v42_cli_wiring(self) -> None:
        import importlib.util

        import torch

        from balatro_fsd.training.ppo_trainer import (
            _classify_param_module,
            build_ppo_optimizer,
        )

        cfg = _base_cfg(
            v42_readout_mode="balance_gate",
            use_v42_layer_fused_pma=True,
            v42_pma_pol_queries=4,
            v42_pma_val_queries=3,
        )
        model = self._build_model(cfg, seed=17)
        base_lr = 1e-5
        adapter_mult = 5.0
        gate_lr = 3e-3
        opt = build_ppo_optimizer(
            model,
            lr=base_lr,
            device=torch.device("cpu"),
            v41_adapter_lr_mult=adapter_mult,
            v42_gate_lr=gate_lr,
            base_weight_decay=1e-4,
        )
        param_group_map: dict[int, dict[str, object]] = {}
        for grp in opt.param_groups:
            for p in grp["params"]:
                param_group_map[id(p)] = grp

        mix_p = model.v42_layer_mix_logits
        self.assertEqual(_classify_param_module("v42_layer_mix_logits"), "readout")
        mix_grp = param_group_map[id(mix_p)]
        self.assertAlmostEqual(float(mix_grp["lr"]), base_lr * adapter_mult, delta=1e-12)
        self.assertEqual(float(mix_grp["weight_decay"]), 0.0)

        for name in (
            "v42_pol_pma_queries",
            "v42_val_pma_queries",
            "v42_pol_pma_proj.weight",
            "v42_val_pma_proj.weight",
            "v42_pol_pma_attn.in_proj_weight",
            "v42_val_pma_attn.in_proj_weight",
        ):
            self.assertEqual(_classify_param_module(name), "readout", name)

        for p_name, p in (
            ("v42_pol_pma_proj.weight", model.v42_pol_pma_proj.weight),
            ("v42_val_pma_proj.weight", model.v42_val_pma_proj.weight),
        ):
            grp = param_group_map[id(p)]
            self.assertAlmostEqual(
                float(grp["lr"]), base_lr * adapter_mult, delta=1e-12, msg=p_name
            )

        for g_name, g_param in (
            ("v42_pol_readout_gate", model.v42_pol_readout_gate),
            ("v42_val_readout_gate", model.v42_val_readout_gate),
        ):
            self.assertEqual(_classify_param_module(g_name), "readout")
            grp = param_group_map[id(g_param)]
            self.assertAlmostEqual(float(grp["lr"]), gate_lr, delta=1e-12, msg=g_name)
            self.assertEqual(float(grp["weight_decay"]), 0.0, msg=g_name)

        run_v42_path = Path(__file__).resolve().parents[2] / "scripts" / "run_v42.py"
        spec = importlib.util.spec_from_file_location("run_v42_pma_test", run_v42_path)
        assert spec is not None and spec.loader is not None
        run_v42 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_v42)
        cmd_ab, meta_ab = run_v42.build_readout_ab_command(
            arm="balance_gate",
            start_checkpoint="ckpt.pt",
            out_dir="out_ab",
            segments=2,
            cycles_per_segment=10,
            use_v42_layer_fused_pma=True,
            v42_pma_pol_queries=4,
            v42_pma_val_queries=3,
        )
        self.assertIn("--use-v42-layer-fused-pma", cmd_ab)
        self.assertIn("--v42-pma-pol-queries", cmd_ab)
        self.assertIn("--v42-pma-val-queries", cmd_ab)
        self.assertTrue(meta_ab["use_v42_layer_fused_pma"])
        self.assertEqual(meta_ab["v42_pma_val_queries"], 3)

        cmd_main, meta_main = run_v42.build_main_command(
            resume="ckpt.pt",
            out_dir="out_main",
            v42_readout_mode="balance_gate",
            deck_mixture=None,
            segments=2,
            cycles_per_segment=10,
            use_v42_layer_fused_pma=True,
            v42_pma_pol_queries=5,
            v42_pma_val_queries=2,
        )
        self.assertIn("--use-v42-layer-fused-pma", cmd_main)
        self.assertIn("5", cmd_main)
        self.assertIn("2", cmd_main)
        self.assertTrue(meta_main["use_v42_layer_fused_pma"])

        # Default OFF emits zero PMA flags.
        cmd_off, meta_off = run_v42.build_main_command(
            resume="ckpt.pt",
            out_dir="out_main",
            v42_readout_mode="balance_gate",
            deck_mixture=None,
            segments=2,
            cycles_per_segment=10,
        )
        self.assertNotIn("--use-v42-layer-fused-pma", cmd_off)
        self.assertFalse(meta_off["use_v42_layer_fused_pma"])


if __name__ == "__main__":
    unittest.main()
