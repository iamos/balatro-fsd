"""CPU-only model invariant tests: padding, permutation, asymmetric critic, bf16 pooler."""

from __future__ import annotations

import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _group_token_ranges(model) -> dict[str, tuple[int, int]]:
    """Return 1-indexed sequence slices ``(start, end)`` for each token group."""
    ranges: dict[str, tuple[int, int]] = {}
    cursor = 1  # index 0 is [GLOBAL]/[CLS]
    for name in model.token_groups:
        slots = int(model.group_max_slots[name])
        ranges[name] = (cursor, cursor + slots)
        cursor += slots
    return ranges


@unittest.skipUnless(HAS_TORCH, "torch required")
class ModelInvariantsUnitTest(unittest.TestCase):
    def _make_model(
        self,
        *,
        v42_readout_mode: str = "legacy",
        use_pos_embedding: bool = True,
        use_dual_privileged_critic: bool = False,
        use_p_win_head: bool = True,
        use_v41_cls_readout: bool = False,
        use_v42_decoupled_readout: bool = False,
        use_v42_layer_fused_pma: bool = False,
        seed: int = 7,
    ):
        import torch

        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        torch.manual_seed(seed)
        cfg = {
            "d_model": 64,
            "nhead": 2,
            "num_layers": 2,
            "dim_feedforward": 128,
            "dropout": 0.0,
            "obs_version": "v11_zero_drop_p2",
            "policy_head_mode": "pointer_v1",
            "enable_subset_scorer": True,
            "use_split_phase_heads": True,
            "use_pos_embedding": use_pos_embedding,
            "use_v41_cls_readout": use_v41_cls_readout,
            "use_v41_new_feature_adapter": True,
            "v42_readout_mode": v42_readout_mode,
            "v42_readout_gate_init": -0.5,
            "use_v42_decoupled_readout": use_v42_decoupled_readout,
            "use_v42_layer_fused_pma": use_v42_layer_fused_pma,
            "v42_pma_pol_queries": 4,
            "v42_pma_val_queries": 4,
            "use_dual_privileged_critic": use_dual_privileged_critic,
            "use_p_win_head": use_p_win_head,
            "critic_mode": "hl_gauss",
            "critic_num_bins": 51,
            "value_v_min": -0.1,
            "value_v_max": 1.0,
        }
        model = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg))
        model.eval()
        return model

    def _make_batch(self, model, *, batch: int = 3, seed: int = 19):
        import torch

        from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS, TOKEN_SEQ_LEN

        gen = torch.Generator(device="cpu").manual_seed(seed)
        global_feats = torch.randn(batch, model.global_token_dim, generator=gen)
        # Ensure mixed combat/shop rows so split phase heads are both exercised.
        global_feats[:, 1] = torch.tensor([1.0, 0.0, 1.0][:batch])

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
        # Mark first 3 slots of hand, jokers, shop, pack as valid; others padded.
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
            # Assign non-zero distinct cat_ids on valid slots so permutation moves them too.
            for slot_off in range(n_valid):
                cat_ids[:, (s - 1) + slot_off, 0] = (slot_off + 1) % 8
                cat_ids[:, (s - 1) + slot_off, 1] = (slot_off + 2) % 8

        entity_mask = torch.zeros(batch, 17, TOKEN_SEQ_LEN, dtype=torch.bool)
        for grp_name, action_t, n_valid in (
            ("jokers", 13, 3),
            ("shop", 5, 3),
            ("pack", 11, 3),
            ("consumables", 15, 2),
        ):
            s, _e = ranges[grp_name]
            entity_mask[:, action_t, s : s + n_valid] = True

        subset_max = 16
        subset_feat_dim = 10
        play_masks = torch.zeros(batch, subset_max, dtype=torch.long)
        disc_masks = torch.zeros(batch, subset_max, dtype=torch.long)
        play_feats = torch.randn(batch, subset_max, subset_feat_dim, generator=gen)
        disc_feats = torch.randn(batch, subset_max, subset_feat_dim, generator=gen)
        play_counts = torch.full((batch,), 4, dtype=torch.long)
        disc_counts = torch.full((batch,), 3, dtype=torch.long)
        for i in range(4):
            play_masks[:, i] = 1 << i
        for i in range(3):
            disc_masks[:, i] = 1 << i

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
        }

    def _forward(self, model, batch, *, privileged=None):
        import torch

        with torch.no_grad():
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
            )

    def test_padding_invariance_exact_zero(self) -> None:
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
        cases = (
            ("legacy", False, False),
            ("replace", False, False),
            ("balance_gate", False, False),
            ("balance_gate", True, False),
            ("replace", True, False),
            ("legacy", True, False),
            ("balance_gate", False, True),
            ("replace", False, True),
        )
        for mode, decoupled, layer_fused_pma in cases:
            with self.subTest(
                v42_readout_mode=mode,
                decoupled=decoupled,
                layer_fused_pma=layer_fused_pma,
            ):
                model = self._make_model(
                    v42_readout_mode=mode,
                    use_v41_cls_readout=(mode != "legacy" and not layer_fused_pma),
                    use_v42_decoupled_readout=decoupled,
                    use_v42_layer_fused_pma=layer_fused_pma,
                    seed=13,
                )
                batch = self._make_batch(model, batch=3, seed=21)
                base_out = self._forward(model, batch)

                ranges = _group_token_ranges(model)
                pert_groups = [g.clone() for g in batch["groups"]]
                pert_cat = batch["cat_ids"].clone()
                pad = batch["pad_mask"]
                gen = torch.Generator(device="cpu").manual_seed(99)
                for idx, name in enumerate(model.token_groups):
                    s, e = ranges[name]
                    slot_pad = pad[:, s:e]  # (B, slots)
                    noise = (
                        torch.randint(0, 2, pert_groups[idx].shape, generator=gen).float()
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
                pert_out = self._forward(model, pert_batch)

                for key in keys:
                    self.assertIn(key, base_out)
                    self.assertIn(key, pert_out)
                    diff = float((base_out[key] - pert_out[key]).abs().max().item())
                    self.assertEqual(
                        diff,
                        0.0,
                        msg=(
                            f"mode={mode} decoupled={decoupled} key={key} "
                            f"padding max_abs_diff={diff}"
                        ),
                    )

    def test_slot_permutation_invariance_and_equivariance(self) -> None:
        for decoupled in (False, True):
            with self.subTest(decoupled=decoupled):
                self._check_slot_permutation_invariance(decoupled=decoupled)

    def _check_slot_permutation_invariance(self, *, decoupled: bool) -> None:
        import torch

        model = self._make_model(
            v42_readout_mode="balance_gate",
            use_pos_embedding=False,
            use_v41_cls_readout=True,
            use_v42_decoupled_readout=decoupled,
            seed=29,
        )
        batch = self._make_batch(model, batch=3, seed=31)
        base_out = self._forward(model, batch)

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

        perm_batch = {
            **batch,
            "groups": perm_groups,
            "cat_ids": perm_cat,
            "pad_mask": perm_pad,
            "entity_mask": perm_ent_mask,
        }
        perm_out = self._forward(model, perm_batch)

        for key in ("policy_logits", "value", "value_logits", "p_win_calib_logit"):
            diff = float((base_out[key] - perm_out[key]).abs().max().item())
            self.assertLessEqual(
                diff, 1e-5, msg=f"key={key} permutation invariance diff={diff}"
            )

        # Equivariance: permuted entity logits must match base logits gathered by seq_perm.
        expected_ent = base_out["pointer_entity_logits"][:, :, seq_perm]
        actual_ent = perm_out["pointer_entity_logits"]
        # Compare only on valid (non-padded) entity slots in the permuted batch.
        valid_slots = ~perm_pad
        ent_diff = float(
            (expected_ent - actual_ent)
            .masked_fill(~valid_slots.unsqueeze(1), 0.0)
            .abs()
            .max()
            .item()
        )
        self.assertLessEqual(
            ent_diff,
            1e-5,
            msg=f"pointer_entity_logits equivariance diff={ent_diff}",
        )

        # Intentional order sensitivity when use_pos_embedding=True.
        pos_model = self._make_model(
            v42_readout_mode="balance_gate",
            use_pos_embedding=True,
            use_v41_cls_readout=True,
            use_v42_decoupled_readout=decoupled,
            seed=29,
        )
        pos_base = self._forward(pos_model, batch)
        gi_j = group_idx["jokers"]
        sj, _ej = ranges["jokers"]
        j_perm = torch.tensor([2, 0, 1], dtype=torch.long)
        j_groups = [g.clone() for g in batch["groups"]]
        j_groups[gi_j][:, :3] = batch["groups"][gi_j][:, j_perm]
        j_cat = batch["cat_ids"].clone()
        j_cat[:, sj - 1 : sj + 2] = batch["cat_ids"][:, sj - 1 : sj + 2][:, j_perm]
        j_ent = batch["entity_mask"].clone()
        j_ent[:, :, sj : sj + 3] = batch["entity_mask"][:, :, sj : sj + 3][:, :, j_perm]
        pos_perm = self._forward(
            pos_model,
            {**batch, "groups": j_groups, "cat_ids": j_cat, "entity_mask": j_ent},
        )
        pos_delta = float((pos_base["policy_logits"] - pos_perm["policy_logits"]).abs().max().item())
        self.assertGreater(
            pos_delta,
            1e-6,
            msg="expected non-zero delta with use_pos_embedding=True when permuting jokers",
        )

    def test_asymmetric_critic_zero_leakage(self) -> None:
        for decoupled in (False, True):
            with self.subTest(decoupled=decoupled):
                self._check_asymmetric_critic_zero_leakage(decoupled=decoupled)

    def _check_asymmetric_critic_zero_leakage(self, *, decoupled: bool) -> None:
        import torch

        model = self._make_model(
            v42_readout_mode="balance_gate",
            use_dual_privileged_critic=True,
            use_p_win_head=True,
            use_v41_cls_readout=True,
            use_v42_decoupled_readout=decoupled,
            seed=43,
        )
        # Privileged weight slices are zero-initialized at creation so dual critic
        # starts aligned with the public critic; seed them non-zero to mimic a
        # trained asymmetric critic.
        with torch.no_grad():
            if model.value_priv_extra_combat is not None:
                torch.nn.init.normal_(model.value_priv_extra_combat.weight, std=0.1)
                torch.nn.init.normal_(model.value_priv_extra_shop.weight, std=0.1)
            else:
                torch.nn.init.normal_(
                    model.value_head_priv_combat.weight[:, model.head_in_dim :],
                    std=0.1,
                )
                torch.nn.init.normal_(
                    model.value_head_priv_shop.weight[:, model.head_in_dim :],
                    std=0.1,
                )
        batch = self._make_batch(model, batch=3, seed=47)
        bsz = batch["global"].shape[0]
        priv_dim = int(model.priv_dim)
        gen = torch.Generator(device="cpu").manual_seed(53)
        priv_zeros = torch.zeros(bsz, priv_dim)
        priv_large = torch.randn(bsz, priv_dim, generator=gen) * 100.0

        out_none = self._forward(model, batch, privileged=None)
        out_zeros = self._forward(model, batch, privileged=priv_zeros)
        out_large = self._forward(model, batch, privileged=priv_large)

        invariant_keys = (
            "policy_logits",
            "pointer_entity_logits",
            "play_subset_logits",
            "disc_subset_logits",
            "value_pub",
            "value_logits_pub",
            "p_win_calib_logit",
        )
        for key in invariant_keys:
            for label, other in (("zeros", out_zeros), ("large", out_large)):
                diff = float((out_none[key] - other[key]).abs().max().item())
                self.assertEqual(
                    diff,
                    0.0,
                    msg=(
                        f"decoupled={decoupled} asymmetric critic leak on "
                        f"key={key} (none vs {label}): {diff}"
                    ),
                )

        priv_delta = float((out_zeros["value"] - out_large["value"]).abs().max().item())
        self.assertGreater(
            priv_delta,
            1e-4,
            msg="privileged critic value did not respond to privileged feature changes",
        )

    def test_illegal_action_probability_zero(self) -> None:
        import torch

        from balatro_fsd.training.policy_math import masked_distribution

        for decoupled in (False, True):
            with self.subTest(decoupled=decoupled):
                model = self._make_model(
                    v42_readout_mode="balance_gate",
                    use_v41_cls_readout=True,
                    use_v42_decoupled_readout=decoupled,
                    seed=71,
                )
                batch = self._make_batch(model, batch=3, seed=73)
                out = self._forward(model, batch)
                logits = out["policy_logits"]
                action_mask = torch.zeros_like(logits, dtype=torch.bool)
                action_mask[:, 0] = True
                action_mask[:, 1] = True
                _, probs = masked_distribution(logits, action_mask)
                self.assertTrue(torch.isfinite(probs).all())
                illegal_probs = probs.masked_fill(action_mask, 0.0)
                self.assertEqual(
                    float(illegal_probs.abs().max().item()),
                    0.0,
                    msg=f"decoupled={decoupled} illegal action prob nonzero",
                )
                self.assertTrue(
                    torch.allclose(
                        probs.sum(dim=-1),
                        torch.ones(probs.shape[0]),
                        atol=1e-6,
                    )
                )

    def test_bf16_pooler_safety(self) -> None:
        import torch

        model = self._make_model(
            v42_readout_mode="balance_gate",
            use_v41_cls_readout=True,
            seed=61,
        )
        bsz = 3
        seq_len = int(model.token_seq_len)
        d_model = int(model.d_model)
        gen = torch.Generator(device="cpu").manual_seed(67)
        tap_hidden = [
            torch.randn(bsz, seq_len, d_model, generator=gen) * 500.0
            for _ in range(max(1, model.num_layers - 1))
        ]
        encoded = torch.randn(bsz, seq_len, d_model, generator=gen) * 500.0
        full_pad_mask = torch.zeros(bsz, seq_len, dtype=torch.bool)
        full_pad_mask[:, 10:] = True
        full_pad_mask[2, 1:] = True  # all-padded edge case

        with torch.no_grad():
            for norm_branches in (False, True):
                with self.subTest(normalize_branches=norm_branches):
                    ref = model._compute_v41_cls_readout(
                        tap_hidden,
                        encoded,
                        full_pad_mask,
                        normalize_branches=norm_branches,
                    )
                    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                        got = model._compute_v41_cls_readout(
                            [t.to(torch.bfloat16) for t in tap_hidden],
                            encoded.to(torch.bfloat16),
                            full_pad_mask,
                            normalize_branches=norm_branches,
                        )
                    self.assertTrue(bool(torch.isfinite(got).all().item()))
                    self.assertEqual(got.dtype, torch.bfloat16)
                    # Inputs are quantized to bf16 (~0.8% relative step), so check close agreement.
                    self.assertTrue(
                        torch.allclose(got.float(), ref, atol=5e-2, rtol=5e-2),
                        msg=f"max_diff={(got.float() - ref).abs().max().item()}",
                    )


if __name__ == "__main__":
    unittest.main()
