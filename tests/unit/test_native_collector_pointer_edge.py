"""CPU unit tests for unsatisfiable pointer card-target edge-case sanitization."""

import importlib.util
import sys
import types
import unittest

import numpy as np
import torch

if importlib.util.find_spec("balatro_fsd._native") is None:
    _native_stub = types.ModuleType("balatro_fsd._native")
    _native_stub.NativeHybridVecEnv = object
    sys.modules["balatro_fsd._native"] = _native_stub

from balatro_fsd.training.native_collector import _sanitize_unsatisfiable_card_entity_masks
from balatro_fsd.training.obs_versions import (
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_dims_for_version,
)
from balatro_fsd.training.policy_math import sample_pointer_policy
from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS
from balatro_fsd.training.token_model import (
    POINTER_ACT_PICK_PACK_ITEM,
    POINTER_ACT_USE_CONSUMABLE,
    POINTER_CARD_ENTITY_SLOTS,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    BalatroEntityTokenTransformer,
)

POINTER_ACT_PLAY_SUBSET = 3
POINTER_ACT_SKIP_PACK = 12


def _make_buffers(n_envs: int = 1):
    action_type_mask = np.zeros(n_envs, dtype=np.uint32)
    entity_mask = np.zeros((n_envs, POINTER_NUM_ACTION_TYPES), dtype=np.uint64)
    card_active = np.zeros((n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_min = np.zeros((n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_max = np.zeros((n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_allowed = np.zeros((n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)
    card_forced = np.zeros((n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)
    pad_buf = np.ones((n_envs, TOKEN_SEQ_LEN), dtype=np.uint8)
    pad_buf[:, 0] = 0
    pad_buf[:, 1:9] = 0  # 8 valid hand cards (slots 0..7)
    return (
        action_type_mask,
        entity_mask,
        card_active,
        card_min,
        card_max,
        card_allowed,
        card_forced,
        pad_buf,
    )


class TestSanitizeUnsatisfiableCardEntityMasks(unittest.TestCase):
    def test_aura_cerulean_bell_forced_edition_clears_entity_and_type(self) -> None:
        (
            at_mask,
            ent_mask,
            c_act,
            c_min,
            c_max,
            c_all,
            c_for,
            pad_buf,
        ) = _make_buffers(1)
        slot = POINTER_CARD_ENTITY_SLOTS[0]  # 27 (consumable 0)
        at_mask[0] = (1 << POINTER_ACT_PLAY_SUBSET) | (1 << POINTER_ACT_USE_CONSUMABLE)
        ent_mask[0, POINTER_ACT_USE_CONSUMABLE] = np.uint64(1) << np.uint64(slot)
        c_act[0, 0] = 1
        c_min[0, 0] = 1
        c_max[0, 0] = 1
        c_all[0, 0] = 0
        c_for[0, 0] = 1 << 2

        removed = _sanitize_unsatisfiable_card_entity_masks(
            at_mask, ent_mask, c_act, c_min, c_max, c_all, c_for, pad_buf=pad_buf
        )
        self.assertEqual(removed, 1)
        self.assertEqual(int(ent_mask[0, POINTER_ACT_USE_CONSUMABLE]), 0)
        self.assertEqual(int(at_mask[0]), 1 << POINTER_ACT_PLAY_SUBSET)

    def test_aura_all_editioned_preserves_other_valid_consumable(self) -> None:
        (
            at_mask,
            ent_mask,
            c_act,
            c_min,
            c_max,
            c_all,
            c_for,
            pad_buf,
        ) = _make_buffers(1)
        slot0 = POINTER_CARD_ENTITY_SLOTS[0]  # 27 (bad Aura)
        slot1 = POINTER_CARD_ENTITY_SLOTS[1]  # 28 (valid consumable)
        at_mask[0] = (1 << POINTER_ACT_PLAY_SUBSET) | (1 << POINTER_ACT_USE_CONSUMABLE)
        ent_mask[0, POINTER_ACT_USE_CONSUMABLE] = (np.uint64(1) << np.uint64(slot0)) | (
            np.uint64(1) << np.uint64(slot1)
        )
        # slot 0: Aura with no editionless targets
        c_act[0, 0] = 1
        c_min[0, 0] = 1
        c_max[0, 0] = 1
        c_all[0, 0] = 0
        # slot 1: Strength with valid targets
        c_act[0, 1] = 1
        c_min[0, 1] = 1
        c_max[0, 1] = 2
        c_all[0, 1] = 0xFF

        removed = _sanitize_unsatisfiable_card_entity_masks(
            at_mask, ent_mask, c_act, c_min, c_max, c_all, c_for, pad_buf=pad_buf
        )
        self.assertEqual(removed, 1)
        self.assertEqual(
            int(ent_mask[0, POINTER_ACT_USE_CONSUMABLE]),
            1 << slot1,
        )
        self.assertTrue(bool((at_mask[0] >> POINTER_ACT_USE_CONSUMABLE) & 1))

    def test_pack_item_unsatisfiable_preserves_skip_pack(self) -> None:
        (
            at_mask,
            ent_mask,
            c_act,
            c_min,
            c_max,
            c_all,
            c_for,
            pad_buf,
        ) = _make_buffers(1)
        meta_idx = 5  # pack item 1 -> slot 40
        slot = POINTER_CARD_ENTITY_SLOTS[meta_idx]
        at_mask[0] = (1 << POINTER_ACT_PICK_PACK_ITEM) | (1 << POINTER_ACT_SKIP_PACK)
        ent_mask[0, POINTER_ACT_PICK_PACK_ITEM] = np.uint64(1) << np.uint64(slot)
        c_act[0, meta_idx] = 1
        c_min[0, meta_idx] = 1
        c_max[0, meta_idx] = 1
        c_all[0, meta_idx] = 0

        removed = _sanitize_unsatisfiable_card_entity_masks(
            at_mask, ent_mask, c_act, c_min, c_max, c_all, c_for, pad_buf=pad_buf
        )
        self.assertEqual(removed, 1)
        self.assertEqual(int(ent_mask[0, POINTER_ACT_PICK_PACK_ITEM]), 0)
        self.assertEqual(int(at_mask[0]), 1 << POINTER_ACT_SKIP_PACK)

    def test_pad_mask_and_forced_mismatch_detected(self) -> None:
        (
            at_mask,
            ent_mask,
            c_act,
            c_min,
            c_max,
            c_all,
            c_for,
            pad_buf,
        ) = _make_buffers(2)
        slot = POINTER_CARD_ENTITY_SLOTS[0]
        # Row 0: allowed bit 10 is padded in pad_buf (only 0..7 valid).
        at_mask[0] = (1 << POINTER_ACT_PLAY_SUBSET) | (1 << POINTER_ACT_USE_CONSUMABLE)
        ent_mask[0, POINTER_ACT_USE_CONSUMABLE] = np.uint64(1) << np.uint64(slot)
        c_act[0, 0] = 1
        c_min[0, 0] = 1
        c_max[0, 0] = 1
        c_all[0, 0] = 1 << 10
        # Row 1: forced card bit 2 is outside allowed mask bit 0.
        at_mask[1] = (1 << POINTER_ACT_PLAY_SUBSET) | (1 << POINTER_ACT_USE_CONSUMABLE)
        ent_mask[1, POINTER_ACT_USE_CONSUMABLE] = np.uint64(1) << np.uint64(slot)
        c_act[1, 0] = 1
        c_min[1, 0] = 1
        c_max[1, 0] = 2
        c_all[1, 0] = 1 << 0
        c_for[1, 0] = 1 << 2

        removed = _sanitize_unsatisfiable_card_entity_masks(
            at_mask, ent_mask, c_act, c_min, c_max, c_all, c_for, pad_buf=pad_buf
        )
        self.assertEqual(removed, 2)
        self.assertEqual(int(ent_mask[0, POINTER_ACT_USE_CONSUMABLE]), 0)
        self.assertEqual(int(ent_mask[1, POINTER_ACT_USE_CONSUMABLE]), 0)
        self.assertEqual(int(at_mask[0]), 1 << POINTER_ACT_PLAY_SUBSET)
        self.assertEqual(int(at_mask[1]), 1 << POINTER_ACT_PLAY_SUBSET)

    def test_valid_and_inactive_rows_unchanged(self) -> None:
        (
            at_mask,
            ent_mask,
            c_act,
            c_min,
            c_max,
            c_all,
            c_for,
            pad_buf,
        ) = _make_buffers(3)
        slot0 = POINTER_CARD_ENTITY_SLOTS[0]
        # Row 0: Strength (min=1, max=2, allowed=0xFF, forced=bit 1)
        at_mask[0] = (1 << POINTER_ACT_PLAY_SUBSET) | (1 << POINTER_ACT_USE_CONSUMABLE)
        ent_mask[0, POINTER_ACT_USE_CONSUMABLE] = np.uint64(1) << np.uint64(slot0)
        c_act[0, 0] = 1
        c_min[0, 0] = 1
        c_max[0, 0] = 2
        c_all[0, 0] = 0xFF
        c_for[0, 0] = 1 << 1
        # Row 1: Tower (min=1, max=1, allowed=bit 1, forced=bit 1)
        at_mask[1] = (1 << POINTER_ACT_PLAY_SUBSET) | (1 << POINTER_ACT_USE_CONSUMABLE)
        ent_mask[1, POINTER_ACT_USE_CONSUMABLE] = np.uint64(1) << np.uint64(slot0)
        c_act[1, 0] = 1
        c_min[1, 0] = 1
        c_max[1, 0] = 1
        c_all[1, 0] = 1 << 1
        c_for[1, 0] = 1 << 1
        # Row 2: inactive card metadata with zero allowed mask (must be ignored)
        at_mask[2] = (1 << POINTER_ACT_PLAY_SUBSET) | (1 << POINTER_ACT_USE_CONSUMABLE)
        ent_mask[2, POINTER_ACT_USE_CONSUMABLE] = np.uint64(1) << np.uint64(slot0)
        c_act[2, 0] = 0
        c_min[2, 0] = 1
        c_max[2, 0] = 1
        c_all[2, 0] = 0

        at_orig = at_mask.copy()
        ent_orig = ent_mask.copy()
        removed = _sanitize_unsatisfiable_card_entity_masks(
            at_mask, ent_mask, c_act, c_min, c_max, c_all, c_for, pad_buf=pad_buf
        )
        self.assertEqual(removed, 0)
        np.testing.assert_array_equal(at_mask, at_orig)
        np.testing.assert_array_equal(ent_mask, ent_orig)

    def test_never_empties_action_type_mask(self) -> None:
        (
            at_mask,
            ent_mask,
            c_act,
            c_min,
            c_max,
            c_all,
            c_for,
            pad_buf,
        ) = _make_buffers(1)
        slot = POINTER_CARD_ENTITY_SLOTS[0]
        at_mask[0] = 1 << POINTER_ACT_USE_CONSUMABLE
        ent_mask[0, POINTER_ACT_USE_CONSUMABLE] = np.uint64(1) << np.uint64(slot)
        c_act[0, 0] = 1
        c_min[0, 0] = 1
        c_max[0, 0] = 1
        c_all[0, 0] = 0

        removed = _sanitize_unsatisfiable_card_entity_masks(
            at_mask, ent_mask, c_act, c_min, c_max, c_all, c_for, pad_buf=pad_buf
        )
        self.assertEqual(removed, 0)
        self.assertEqual(int(at_mask[0]), 1 << POINTER_ACT_USE_CONSUMABLE)
        self.assertEqual(int(ent_mask[0, POINTER_ACT_USE_CONSUMABLE]), 1 << slot)

    def test_forced_count_exceeds_max_k_detected(self) -> None:
        (
            at_mask,
            ent_mask,
            c_act,
            c_min,
            c_max,
            c_all,
            c_for,
            pad_buf,
        ) = _make_buffers(1)
        slot = POINTER_CARD_ENTITY_SLOTS[0]
        at_mask[0] = (1 << POINTER_ACT_PLAY_SUBSET) | (1 << POINTER_ACT_USE_CONSUMABLE)
        ent_mask[0, POINTER_ACT_USE_CONSUMABLE] = np.uint64(1) << np.uint64(slot)
        c_act[0, 0] = 1
        c_min[0, 0] = 0
        c_max[0, 0] = 0
        c_all[0, 0] = 1 << 0
        c_for[0, 0] = 1 << 0

        removed = _sanitize_unsatisfiable_card_entity_masks(
            at_mask, ent_mask, c_act, c_min, c_max, c_all, c_for, pad_buf=pad_buf
        )
        self.assertEqual(removed, 1)
        self.assertEqual(int(ent_mask[0, POINTER_ACT_USE_CONSUMABLE]), 0)
        self.assertEqual(int(at_mask[0]), 1 << POINTER_ACT_PLAY_SUBSET)

    def test_sample_pointer_policy_skips_sanitized_aura_edge_case(self) -> None:
        torch.manual_seed(0)
        device = torch.device("cpu")
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            use_bf16_autocast=False,
        ).to(device)
        model.eval()
        # Bias UseConsumable high so without sanitization the model would select it.
        with torch.no_grad():
            model.pointer_type_head.weight.zero_()
            model.pointer_type_head.bias.zero_()
            model.pointer_type_head.bias[POINTER_ACT_USE_CONSUMABLE] = 10.0

        bsz = 1
        (
            at_mask,
            ent_mask,
            c_act,
            c_min,
            c_max,
            c_all,
            c_for,
            pad_buf,
        ) = _make_buffers(bsz)
        slot0 = POINTER_CARD_ENTITY_SLOTS[0]
        at_mask[0] = (1 << POINTER_ACT_PLAY_SUBSET) | (1 << POINTER_ACT_USE_CONSUMABLE)
        ent_mask[0, POINTER_ACT_USE_CONSUMABLE] = np.uint64(1) << np.uint64(slot0)
        c_act[0, 0] = 1
        c_min[0, 0] = 1
        c_max[0, 0] = 1
        c_all[0, 0] = 0
        c_for[0, 0] = 1 << 2

        removed = _sanitize_unsatisfiable_card_entity_masks(
            at_mask, ent_mask, c_act, c_min, c_max, c_all, c_for, pad_buf=pad_buf
        )
        self.assertEqual(removed, 1)

        g_dim = global_token_dim_for_version(model.obs_version)
        g_dims = group_dims_for_version(model.obs_version)
        g = torch.zeros((bsz, g_dim), dtype=torch.float32, device=device)
        groups = [
            torch.zeros(
                (bsz, model.group_max_slots[name], g_dims[name]), dtype=torch.float32, device=device
            )
            for name in model.token_groups
        ]
        cats = torch.zeros(
            (bsz, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS), dtype=torch.long, device=device
        )
        pad = torch.from_numpy(pad_buf.astype(bool)).to(device)
        at_bool = (
            (at_mask[:, None] >> np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)[None, :])
            & np.uint32(1)
        ).astype(bool)

        with torch.inference_mode():
            out = model(g, groups, cats, pad, compute_aux_heads=False, compute_pointer_entity=False)
            sample = sample_pointer_policy(
                model,
                out,
                action_type_mask=torch.from_numpy(at_bool).to(device),
                entity_mask=None,
                entity_mask_packed=ent_mask,
                pad_mask=pad,
                card_active=c_act,
                card_min=c_min,
                card_max=c_max,
                card_allowed=c_all,
                card_forced=c_for,
                action_mode="argmax",
                need_entropy=False,
                has_any_card_active=True,
            )
        self.assertEqual(int(sample["action_types"].item()), POINTER_ACT_PLAY_SUBSET)
        self.assertTrue(torch.isfinite(sample["type_logp"]).all())


if __name__ == "__main__":
    unittest.main()
