"""Unit tests for the `pointer_v1` policy head (P2/P5 gates)."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None
REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_token_ppo_pointer_test", REPO_ROOT / "scripts" / "train_token_ppo.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def evaluate_actions(model, buffer, device):
    """Recompute combined pointer + subset PPO log-prob from a rollout buffer.

    Mirrors the `ppo_update` recomputation path: masked 17-way type log-prob +
    masked entity-pointer log-prob + teacher-forced autoregressive card-target
    log-prob + factored subset-scorer Play/Discard log-prob.
    """
    import numpy as np
    import torch

    from balatro_fsd.training.token_online import (
        masked_distribution,
        pointer_entity_log_prob_and_entropy,
        subset_select_log_prob,
    )

    was_training = model.training
    model.eval()
    logps = np.empty(buffer.size, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, buffer.size, 8):
            end = min(buffer.size, start + 8)
            idx = np.arange(start, end)
            batch = buffer.batch_tensors(idx, device=device)
            actions = torch.from_numpy(buffer.actions[idx]).long().to(device)
            subset_chosen = torch.from_numpy(
                np.ascontiguousarray(buffer.subset_chosen[idx], dtype=np.int64)
            ).to(device)
            out = model(
                batch["global"],
                batch["groups"],
                batch["cat_ids"],
                batch["pad_mask"],
                play_masks=batch["subset_masks"],
                play_feats=batch["subset_feats"],
                play_counts=batch["subset_counts"],
                disc_masks=batch["subset_masks"],
                disc_feats=batch["subset_feats"],
                disc_counts=batch["subset_counts"],
                entity_mask=batch["entity_mask"],
                chosen_action_type=actions,
                chosen_entity_slot=batch["pointer_entity_slots"],
                target_hand_mask=batch["pointer_card_targets"],
                card_active=batch["card_active"],
                card_min=batch["card_min"],
                card_max=batch["card_max"],
                card_allowed=batch["card_allowed"],
                card_forced=batch["card_forced"],
            )
            type_log_probs, _ = masked_distribution(
                out["policy_logits"].float(), batch["action_type_mask"]
            )
            type_lp = type_log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
            ent_lp, _ent_ent, _use = pointer_entity_log_prob_and_entropy(
                out["pointer_entity_logits"],
                batch["entity_mask"],
                actions,
                batch["pointer_entity_slots"],
            )
            card_lp = out["card_target_log_prob"].float()
            subset_lp = subset_select_log_prob(
                out["play_subset_logits"].float(),
                out["disc_subset_logits"].float(),
                actions,
                subset_chosen,
                batch["subset_counts"],
                batch["subset_counts"],
            )
            combined = type_lp + ent_lp + card_lp + subset_lp
            logps[start:end] = combined.detach().cpu().numpy().astype(np.float32)
    if was_training:
        model.train()
    return logps


@unittest.skipUnless(HAS_TORCH, "torch required")
class PointerHeadUnitTest(unittest.TestCase):
    def _make_model(
        self,
        *,
        device: str = "cpu",
        privileged: bool = False,
        seed: int = 0,
    ):
        import torch

        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(seed)
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            obs_version="v8_physics",
            use_privileged_critic=privileged,
        )
        model.to(device)
        return model

    def _synthetic_batch(self, model, *, device: str = "cpu", seed: int = 3, batch: int = 5):
        import torch

        from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS, TOKEN_SEQ_LEN

        gen = torch.Generator(device="cpu").manual_seed(seed)
        global_feats = torch.randn(batch, model.global_token_dim, generator=gen).to(device)
        groups = [
            torch.randn(
                batch,
                model.group_max_slots[name],
                model.group_dims[name],
                generator=gen,
            ).to(device)
            for name in model.token_groups
        ]
        cat_ids = torch.zeros(
            batch, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS, dtype=torch.long, device=device
        )
        pad = torch.ones(batch, TOKEN_SEQ_LEN, dtype=torch.bool, device=device)
        pad[:, 0] = False
        # Hand slots 1..5 valid; per-row entity tokens allowed by the masks below.
        pad[:, 1:6] = False
        for row, token in ((0, 27), (0, 29), (1, 39), (1, 41), (4, 27), (4, 28), (4, 29), (4, 30)):
            pad[row, token] = False

        action_type_mask = torch.zeros(batch, 17, dtype=torch.bool, device=device)
        entity_mask = torch.zeros(batch, 17, 49, dtype=torch.bool, device=device)
        # Row 0: USE_CONSUMABLE on slot 27 or 29.
        action_type_mask[0, 15] = True
        entity_mask[0, 15, 27] = True
        entity_mask[0, 15, 29] = True
        # Row 1: PICK_PACK_ITEM on slot 39 or 41.
        action_type_mask[1, 11] = True
        entity_mask[1, 11, 39] = True
        entity_mask[1, 11, 41] = True
        # Row 2: PLAY_SUBSET; row 3: DISCARD_SUBSET.
        action_type_mask[2, 3] = True
        action_type_mask[3, 4] = True
        # Row 4: SELECT_BLIND / USE_CONSUMABLE / REROLL_BOSS.
        action_type_mask[4, 0] = True
        action_type_mask[4, 15] = True
        action_type_mask[4, 16] = True
        entity_mask[4, 15, 27:31] = True

        c_cards = 9
        card_active = torch.zeros(batch, c_cards, dtype=torch.long, device=device)
        card_min = torch.zeros(batch, c_cards, dtype=torch.long, device=device)
        card_max = torch.zeros(batch, c_cards, dtype=torch.long, device=device)
        card_allowed = torch.zeros(batch, c_cards, dtype=torch.long, device=device)
        card_forced = torch.zeros(batch, c_cards, dtype=torch.long, device=device)
        # Slot 27 -> meta 0; slot 39 -> meta 4; slot 28 -> meta 1.
        card_active[0, 0] = 1
        card_min[0, 0] = 1
        card_max[0, 0] = 2
        card_allowed[0, 0] = 0b11111
        card_active[1, 4] = 1
        card_min[1, 4] = 2
        card_max[1, 4] = 2
        card_allowed[1, 4] = 0b1111
        card_forced[1, 4] = 0b1
        card_active[4, 1] = 1
        card_min[4, 1] = 1
        card_max[4, 1] = 3
        card_allowed[4, 1] = 0b1111

        subset_max = 256
        subset_feat_dim = 10
        play_masks = torch.zeros(batch, subset_max, dtype=torch.long, device=device)
        disc_masks = torch.zeros(batch, subset_max, dtype=torch.long, device=device)
        play_feats = torch.randn(
            batch, subset_max, subset_feat_dim, generator=gen
        ).to(device)
        disc_feats = torch.randn(
            batch, subset_max, subset_feat_dim, generator=gen
        ).to(device)
        play_counts = torch.zeros(batch, dtype=torch.long, device=device)
        disc_counts = torch.zeros(batch, dtype=torch.long, device=device)
        play_counts[2] = 3
        play_masks[2, 0] = 0b11
        play_masks[2, 1] = 0b101
        play_masks[2, 2] = 0b111
        disc_counts[3] = 2
        disc_masks[3, 0] = 0b1
        disc_masks[3, 1] = 0b11

        return {
            "global": global_feats,
            "groups": groups,
            "cat_ids": cat_ids,
            "pad_mask": pad,
            "action_type_mask": action_type_mask,
            "entity_mask": entity_mask,
            "card_active": card_active,
            "card_min": card_min,
            "card_max": card_max,
            "card_allowed": card_allowed,
            "card_forced": card_forced,
            "play_masks": play_masks,
            "play_feats": play_feats,
            "play_counts": play_counts,
            "disc_masks": disc_masks,
            "disc_feats": disc_feats,
            "disc_counts": disc_counts,
        }

    def _forward_kwargs(self, batch):
        return {
            "play_masks": batch["play_masks"],
            "play_feats": batch["play_feats"],
            "play_counts": batch["play_counts"],
            "disc_masks": batch["disc_masks"],
            "disc_feats": batch["disc_feats"],
            "disc_counts": batch["disc_counts"],
            "entity_mask": batch["entity_mask"],
        }

    def test_pointer_v1_config_guards_and_checkpoint_helpers(self) -> None:
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )
        from balatro_fsd.training.token_online import ensure_policy_head_mode_match

        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(
                d_model=64,
                nhead=2,
                num_layers=1,
                dim_feedforward=128,
                policy_head_mode="pointer_v1",
                enable_subset_scorer=False,
            )
        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(
                d_model=64,
                nhead=2,
                num_layers=1,
                dim_feedforward=128,
                policy_head_mode="pointer_v1",
                enable_subset_scorer=True,
                token_groups=("hand", "jokers", "consumables", "shop"),
                group_max_slots={"hand": 16, "jokers": 10, "consumables": 4, "shop": 8},
                group_dims={"hand": 8, "jokers": 15, "consumables": 1, "shop": 16},
            )
        model = self._make_model()
        self.assertEqual(model.policy_head_mode, "pointer_v1")
        self.assertEqual(model.pointer_type_head.out_features, 17)
        self.assertEqual(model.pointer_entity_seq_len, 49)
        self.assertEqual(model.pointer_num_card_entities, 9)
        kwargs = model_kwargs_from_config(
            {
                "policy_head_mode": "pointer_v1",
                "enable_subset_scorer": True,
                "obs_version": "v8_physics",
            }
        )
        self.assertEqual(kwargs["policy_head_mode"], "pointer_v1")
        self.assertTrue(kwargs["enable_subset_scorer"])
        self.assertEqual(kwargs["obs_version"], "v8_physics")
        with self.assertRaises(RuntimeError):
            ensure_policy_head_mode_match(
                {"policy_head_mode": "phase_multi"}, "pointer_v1", source="unit"
            )
        with self.assertRaises(RuntimeError):
            ensure_policy_head_mode_match(
                {"policy_head_mode": "pointer_v1"}, "auto", source="unit"
            )

    def test_masked_illegal_probabilities_are_exactly_zero(self) -> None:
        import torch

        from balatro_fsd.training.token_online import (
            masked_distribution,
            sample_pointer_policy,
        )

        model = self._make_model()
        model.eval()
        batch = self._synthetic_batch(model)
        with torch.no_grad():
            out = model(
                batch["global"],
                batch["groups"],
                batch["cat_ids"],
                batch["pad_mask"],
                **self._forward_kwargs(batch),
            )
            type_logits = out["policy_logits"].float()
            _type_logp, type_probs = masked_distribution(
                type_logits, batch["action_type_mask"]
            )
            illegal = ~batch["action_type_mask"]
            self.assertTrue(bool((type_probs[illegal] == 0.0).all().item()))
            self.assertTrue(
                torch.allclose(type_probs.sum(dim=-1), torch.ones(type_probs.shape[0]))
            )
            sample = sample_pointer_policy(
                model,
                out,
                action_type_mask=batch["action_type_mask"],
                entity_mask=batch["entity_mask"],
                pad_mask=batch["pad_mask"],
                card_active=batch["card_active"],
                card_min=batch["card_min"],
                card_max=batch["card_max"],
                card_allowed=batch["card_allowed"],
                card_forced=batch["card_forced"],
                action_mode="sample",
                generator=torch.Generator().manual_seed(17),
            )
            ent_logits = out["pointer_entity_logits"].float()
            for row in range(type_logits.shape[0]):
                at = int(sample["action_types"][row].item())
                self.assertTrue(bool(batch["action_type_mask"][row, at].item()))
                row_mask = batch["entity_mask"][row, at]
                if bool(row_mask.any().item()):
                    _ent_logp, ent_probs = masked_distribution(
                        ent_logits[row, at], row_mask
                    )
                    self.assertTrue(bool((ent_probs[~row_mask] == 0.0).all().item()))
                if at in (5, 6, 7, 8, 11, 13, 14, 15):
                    self.assertTrue(bool(row_mask[int(sample["entity_slots"][row])].item()))
            # Card-target selection respects allowed/forced/min/max metadata.
            targets = sample["card_targets"].detach().cpu()
            active_rows = batch["card_active"].any(dim=1).cpu()
            for row in torch.nonzero(active_rows).squeeze(1).tolist():
                at = int(sample["action_types"][row].item())
                meta = 0 if at == 15 and int(sample["entity_slots"][row]) == 27 else None
                slot = int(sample["entity_slots"][row].item())
                if 27 <= slot <= 30:
                    meta = slot - 27
                elif 39 <= slot <= 43:
                    meta = (slot - 39) + 4
                if meta is None:
                    continue
                active = int(batch["card_active"][row, meta].item())
                if not active:
                    continue
                target = int(targets[row].item())
                allowed = int(batch["card_allowed"][row, meta].item())
                forced = int(batch["card_forced"][row, meta].item())
                min_k = int(batch["card_min"][row, meta].item())
                max_k = int(batch["card_max"][row, meta].item())
                self.assertEqual(target & ~allowed, 0)
                self.assertGreaterEqual(target.bit_count(), min_k)
                self.assertLessEqual(target.bit_count(), max_k)
                self.assertEqual(target & forced, forced)

            # Explicit autoregressive choice mask: forced card first, no STOP until min_k.
            choice_mask = model._pointer_card_choice_mask(
                selected_bits=torch.zeros(1, dtype=torch.long),
                chosen_count=torch.zeros(1, dtype=torch.long),
                allowed=torch.tensor([0b1111], dtype=torch.long),
                forced=torch.tensor([0b0001], dtype=torch.long),
                min_k=torch.tensor([2], dtype=torch.long),
                max_k=torch.tensor([2], dtype=torch.long),
                hand_valid_bits=torch.tensor([0b1111], dtype=torch.long),
                step_active=torch.tensor([True]),
            )
            self.assertEqual(choice_mask[0].nonzero().flatten().tolist(), [0])
            choice_mask2 = model._pointer_card_choice_mask(
                selected_bits=torch.tensor([0b0001], dtype=torch.long),
                chosen_count=torch.tensor([1], dtype=torch.long),
                allowed=torch.tensor([0b1111], dtype=torch.long),
                forced=torch.tensor([0b0001], dtype=torch.long),
                min_k=torch.tensor([2], dtype=torch.long),
                max_k=torch.tensor([2], dtype=torch.long),
                hand_valid_bits=torch.tensor([0b1111], dtype=torch.long),
                step_active=torch.tensor([True]),
            )
            self.assertFalse(bool(choice_mask2[0, 16].item()))
            self.assertEqual(
                choice_mask2[0].nonzero().flatten().tolist(), [1, 2, 3]
            )
            logits = model._pointer_card_step_logits(
                torch.randn(1, model.d_model),
                torch.zeros(1, model.d_model),
                torch.randn(1, 16, model.d_model),
                0,
            ).float()
            probs = torch.softmax(logits.masked_fill(~choice_mask, -1e9), dim=-1)
            self.assertTrue(bool((probs[~choice_mask] == 0.0).all().item()))

    def test_pointer_rollout_log_prob_matches_recomputed(self) -> None:
        import numpy as np
        import torch

        mod = _load_train_module()
        model = self._make_model(seed=11)
        model.eval()
        buffer, _advantages, _returns, info = mod.collect_rollout_native(
            model=model,
            teacher_policy=None,
            device=torch.device("cpu"),
            teacher_device=torch.device("cpu"),
            n_envs=2,
            n_threads=1,
            rollout_steps=16,
            cycle_prefix="PTR_PARITY_TEST_",
            stake=1,
            max_steps=120,
            reward_mode="v2",
            reward_cfg={},
            action_mode="sample",
            generator=torch.Generator().manual_seed(7),
            value_std=1.0,
            gamma=0.999,
            gae_lambda=0.95,
            enable_subset_scorer=True,
            pointer_mode=True,
            optimize_order=False,
            obs_version="v8_physics",
        )
        self.assertTrue(buffer.pointer_mode)
        self.assertEqual(buffer.size, 16)
        self.assertIn("pointer_rollout", info)
        rollout_lp = buffer.log_probs[: buffer.size].astype(np.float64)
        self.assertTrue(np.isfinite(rollout_lp).all())
        recomputed_lp = evaluate_actions(model, buffer, torch.device("cpu"))
        self.assertTrue(np.isfinite(recomputed_lp).all())
        max_diff = float(np.max(np.abs(rollout_lp - recomputed_lp)))
        self.assertLess(max_diff, 1e-5, f"pointer log-prob parity diff {max_diff}")

    def test_pointer_log_prob_parity_covers_entity_card_and_subset_stages(self) -> None:
        import numpy as np
        import torch

        from balatro_fsd.training.token_online import (
            TokenRolloutBuffer,
            sample_pointer_policy,
            sample_subset_selection,
        )

        model = self._make_model(seed=31)
        model.eval()
        batch = self._synthetic_batch(model, batch=5)
        # Pin the entity slot on the card-target rows so the sampled card target is
        # deterministic and guaranteed non-empty.
        batch["entity_mask"][0, 15, 29] = False
        batch["entity_mask"][1, 11, 41] = False
        buf = TokenRolloutBuffer(
            5,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v8_physics",
        )
        buf.global_feats[:] = batch["global"].cpu().numpy()
        for name, group in zip(model.token_groups, batch["groups"], strict=False):
            buf.groups[name][:] = group.cpu().numpy()
        buf.cat_ids[:] = batch["cat_ids"].cpu().numpy()
        buf.pad_mask[:] = batch["pad_mask"].cpu().numpy()
        # Row 2 is PLAY_SUBSET (play candidates), row 3 is DISCARD_SUBSET.
        buf.subset_masks[2] = batch["play_masks"][2].cpu().numpy()
        buf.subset_feats[2] = batch["play_feats"][2].cpu().numpy().astype(np.float16)
        buf.subset_masks[3] = batch["disc_masks"][3].cpu().numpy()
        buf.subset_feats[3] = batch["disc_feats"][3].cpu().numpy().astype(np.float16)
        buf.subset_counts[2] = int(batch["play_counts"][2].item())
        buf.subset_counts[3] = int(batch["disc_counts"][3].item())
        at_bits = np.arange(17, dtype=np.uint32)
        at_mask = batch["action_type_mask"].cpu().numpy().astype(np.uint32)
        at_u32 = (at_mask * (np.uint32(1) << at_bits)[None, :]).sum(axis=1).astype(np.uint32)
        ent_bits = np.arange(49, dtype=np.uint64)
        ent_mask = batch["entity_mask"].cpu().numpy().astype(np.uint64)
        ent_u64 = (
            ent_mask * (np.uint64(1) << ent_bits)[None, None, :]
        ).sum(axis=2).astype(np.uint64)
        card_active = batch["card_active"].cpu().numpy().astype(np.uint8)
        card_min = batch["card_min"].cpu().numpy().astype(np.uint8)
        card_max = batch["card_max"].cpu().numpy().astype(np.uint8)
        card_allowed = batch["card_allowed"].cpu().numpy().astype(np.uint32)
        card_forced = batch["card_forced"].cpu().numpy().astype(np.uint32)
        buf.write_native_pointer_at(
            np.arange(5),
            action_type_mask_u32=at_u32,
            entity_mask_u64=ent_u64,
            card_active=card_active,
            card_min=card_min,
            card_max=card_max,
            card_allowed=card_allowed,
            card_forced=card_forced,
            entity_slots=np.zeros(5, dtype=np.int64),
            card_targets=np.zeros(5, dtype=np.int64),
        )
        buf.size = 5
        device = torch.device("cpu")
        with torch.no_grad():
            b = buf.batch_tensors(np.arange(5), device=device)
            out = model(
                b["global"],
                b["groups"],
                b["cat_ids"],
                b["pad_mask"],
                play_masks=b["subset_masks"],
                play_feats=b["subset_feats"],
                play_counts=b["subset_counts"],
                disc_masks=b["subset_masks"],
                disc_feats=b["subset_feats"],
                disc_counts=b["subset_counts"],
                entity_mask=b["entity_mask"],
            )
            sample = sample_pointer_policy(
                model,
                out,
                action_type_mask=b["action_type_mask"],
                entity_mask=b["entity_mask"],
                pad_mask=b["pad_mask"],
                card_active=b["card_active"],
                card_min=b["card_min"],
                card_max=b["card_max"],
                card_allowed=b["card_allowed"],
                card_forced=b["card_forced"],
                action_mode="sample",
                generator=torch.Generator().manual_seed(41),
            )
            subset_idx, subset_logp = sample_subset_selection(
                play_logits=out["play_subset_logits"],
                disc_logits=out["disc_subset_logits"],
                macro_actions=sample["action_types"].detach().cpu(),
                play_counts=b["subset_counts"].detach().cpu(),  # type: ignore[arg-type]
                disc_counts=b["subset_counts"].detach().cpu(),  # type: ignore[arg-type]
                generator=torch.Generator().manual_seed(42),
            )
            combined = (
                sample["type_logp"]
                + sample["entity_logp"]
                + sample["card_logp"]
                + subset_logp
            )
        actions_np = sample["action_types"].detach().cpu().numpy().astype(np.int64)
        entity_np = sample["entity_slots"].detach().cpu().numpy().astype(np.int64)
        targets_np = sample["card_targets"].detach().cpu().numpy().astype(np.int64)
        buf.actions[:5] = actions_np
        buf.log_probs[:5] = combined.detach().cpu().numpy().astype(np.float32)
        buf.subset_chosen[:5] = np.asarray(subset_idx, dtype=np.int16)
        buf.write_native_pointer_at(
            np.arange(5),
            action_type_mask_u32=at_u32,
            entity_mask_u64=ent_u64,
            card_active=card_active,
            card_min=card_min,
            card_max=card_max,
            card_allowed=card_allowed,
            card_forced=card_forced,
            entity_slots=entity_np,
            card_targets=targets_np,
        )
        # Synthetic rows force USE_CONSUMABLE (slot 27/29, >=1 target card) on row 0
        # and PICK_PACK_ITEM (slot 39/41, forced+second target) on row 1.
        self.assertEqual(int(actions_np[0]), 15)
        self.assertIn(int(entity_np[0]), (27, 29))
        self.assertNotEqual(int(targets_np[0]) & 0xFFFF, 0)
        self.assertEqual(int(actions_np[1]), 11)
        self.assertIn(int(entity_np[1]), (39, 41))
        self.assertEqual(int(targets_np[1]) & 0b1111 & 0b1, 0b1)
        self.assertGreaterEqual((int(targets_np[1]) & 0xFFFF).bit_count(), 2)
        self.assertEqual(int(actions_np[2]), 3)
        self.assertEqual(int(actions_np[3]), 4)
        recomputed = evaluate_actions(model, buf, device)
        rollout = buf.log_probs[:5].astype(np.float64)
        self.assertTrue(np.isfinite(rollout).all())
        self.assertTrue(np.isfinite(recomputed).all())
        max_diff = float(np.max(np.abs(rollout - recomputed)))
        self.assertLess(max_diff, 1e-5, f"pointer log-prob parity diff {max_diff}")

    def test_pointer_bf16_amp_gradients_are_finite(self) -> None:
        import torch

        from balatro_fsd.training.token_online import (
            masked_distribution,
            pointer_entity_log_prob_and_entropy,
            subset_select_log_prob,
        )

        device_name = "mps" if torch.backends.mps.is_available() else "cpu"
        device = torch.device(device_name)
        for use_priv in (False, True):
            model = self._make_model(device=device_name, privileged=use_priv, seed=23)
            model.train()
            batch = self._synthetic_batch(model, device=device_name)
            actions = torch.tensor([15, 11, 3, 4, 16], dtype=torch.long, device=device)
            entity_slots = torch.tensor([27, 39, 0, 0, 0], dtype=torch.long, device=device)
            target_masks = torch.tensor([0b1, 0b11, 0, 0, 0], dtype=torch.long, device=device)
            subset_chosen = torch.tensor([0, 0, 1, 0, 0], dtype=torch.long, device=device)
            privileged = (
                torch.randn(actions.shape[0], 32, device=device) if use_priv else None
            )
            autocast_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
            with autocast_ctx:
                out = model(
                    batch["global"],
                    batch["groups"],
                    batch["cat_ids"],
                    batch["pad_mask"],
                    privileged=privileged,
                    **self._forward_kwargs(batch),
                    chosen_action_type=actions,
                    chosen_entity_slot=entity_slots,
                    target_hand_mask=target_masks,
                    card_active=batch["card_active"],
                    card_min=batch["card_min"],
                    card_max=batch["card_max"],
                    card_allowed=batch["card_allowed"],
                    card_forced=batch["card_forced"],
                )
            self.assertEqual(out["policy_logits"].dtype, torch.bfloat16)
            logits = out["policy_logits"].float()
            log_probs, _ = masked_distribution(logits, batch["action_type_mask"])
            type_lp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
            ent_lp, _ent_ent, _use = pointer_entity_log_prob_and_entropy(
                out["pointer_entity_logits"],
                batch["entity_mask"],
                actions,
                entity_slots,
            )
            card_lp = out["card_target_log_prob"].float()
            subset_lp = subset_select_log_prob(
                out["play_subset_logits"].float(),
                out["disc_subset_logits"].float(),
                actions,
                subset_chosen,
                batch["play_counts"],
                batch["disc_counts"],
            )
            combined = type_lp + ent_lp + card_lp + subset_lp
            self.assertTrue(bool(torch.isfinite(combined).all().item()))
            values = out["value"].float().reshape(-1)
            loss = (-combined.mean()) + 0.5 * values.pow(2).mean()
            self.assertTrue(bool(torch.isfinite(loss).item()))
            loss.backward()

            nan_count = 0
            inf_count = 0
            for p in model.parameters():
                if p.grad is None:
                    continue
                nan_count += int(torch.isnan(p.grad).sum().item())
                inf_count += int(torch.isinf(p.grad).sum().item())
            self.assertEqual(nan_count, 0)
            self.assertEqual(inf_count, 0)

            critic_params = (
                [model.critic_mlp.base.weight, model.critic_mlp.residual[-1].weight]
                if use_priv
                else [model.value_head.weight]
            )
            groups = {
                "ActionType": [
                    model.pointer_type_head.weight,
                    model.pointer_type_embed.weight,
                ],
                "Pointer": [
                    model.pointer_entity_query.weight,
                    model.pointer_entity_key.weight,
                ],
                "CardTarget": [
                    model.pointer_card_query.weight,
                    model.pointer_card_key.weight,
                    model.pointer_card_val.weight,
                    model.pointer_card_prev.weight,
                    model.pointer_card_step_embed.weight,
                    model.pointer_card_stop_key,
                ],
                "SubsetScorer": [
                    model.play_scorer.out.weight,
                    model.disc_scorer.out.weight,
                ],
                "Critic": critic_params,
            }
            for name, params in groups.items():
                self.assertTrue(
                    any(p.grad is not None for p in params), f"{name} missing grad"
                )
                norm = sum(
                    float(p.grad.detach().float().norm().item())
                    for p in params
                    if p.grad is not None
                )
                self.assertGreater(norm, 0.0, f"{name} zero gradient")
                for p in params:
                    self.assertIsNotNone(p.grad, f"{name} parameter has no grad")
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()))

    def test_all_pointer_stages_illegal_prob_exact_zero_extreme_and_bf16(self) -> None:
        import torch

        from balatro_fsd.training.policy_math import masked_distribution

        stages: tuple[tuple[str, tuple[int, ...], list[list[int]]], ...] = (
            ("action_type", (4, 17), [[0, 3, 15], [4, 11], [9], [16]]),
            ("entity", (4, 49), [[27, 29], [39, 41, 42], [18], [30]]),
            ("card_target", (4, 17), [[0, 2, 16], [1, 3], [0], [16]]),
            ("play_subset", (4, 32), [[0, 5, 31], [1, 2, 3], [0], [10, 20]]),
            ("disc_subset", (4, 32), [[0, 1, 7], [2, 4, 30], [15], [0, 31]]),
        )
        gen = torch.Generator(device="cpu").manual_seed(123)
        for stage_name, shape, valid_rows in stages:
            mask = torch.zeros(shape, dtype=torch.bool)
            for row, valid_idx in enumerate(valid_rows):
                for col in valid_idx:
                    mask[row, col] = True
            # Extreme ±1e4 logits in both fp32 and bfloat16 (promoted to fp32).
            extreme = (torch.randint(0, 2, shape, generator=gen).float() * 2.0 - 1.0) * 1.0e4
            for dtype_label, logits in (
                ("fp32", extreme),
                ("bf16", extreme.to(torch.bfloat16)),
            ):
                with self.subTest(stage=stage_name, dtype=dtype_label):
                    log_probs, probs = masked_distribution(logits, mask)
                    assert probs is not None
                    self.assertEqual(probs.dtype, torch.float32)
                    self.assertTrue(bool(torch.isfinite(log_probs).all().item()))
                    self.assertTrue(bool(torch.isfinite(probs).all().item()))
                    self.assertTrue(bool((probs[~mask] == 0.0).all().item()))
                    row_err = (probs.sum(dim=-1) - 1.0).abs().max().item()
                    self.assertLess(row_err, 1e-6)

            # All-masked row safety: no NaN/Inf.
            all_masked = torch.zeros((1, shape[1]), dtype=torch.bool)
            log_p_empty, probs_empty = masked_distribution(extreme[:1], all_masked)
            assert probs_empty is not None
            self.assertTrue(bool(torch.isfinite(log_p_empty).all().item()))
            self.assertTrue(bool(torch.isfinite(probs_empty).all().item()))


if __name__ == "__main__":
    unittest.main()
