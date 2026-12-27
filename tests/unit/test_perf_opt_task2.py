"""Parity tests for the Task-2 card-target max-step fast path (CPU-only)."""

from __future__ import annotations

import unittest

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


D_MODEL = 256


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestCardTargetMaxStepsParity(unittest.TestCase):
    def _model(self):
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(7)
        return BalatroEntityTokenTransformer(
            d_model=D_MODEL,
            nhead=4,
            num_layers=4,
            dim_feedforward=1024,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            obs_version="v9_all_deck",
            use_bf16_autocast=False,
        ).eval()

    def _direct_inputs(self, bsz: int = 16, active: int = 4):
        rng = torch.Generator().manual_seed(99)
        encoded = torch.randn(bsz, 49, D_MODEL, generator=rng)
        hand_out = torch.randn(bsz, 16, D_MODEL, generator=rng)
        pad_mask = torch.zeros(bsz, 49, dtype=torch.bool)
        at = torch.full((bsz,), 15, dtype=torch.long)
        slot = torch.full((bsz,), 39, dtype=torch.long)
        active_idx = torch.arange(active, dtype=torch.long)
        allowed = torch.full((active,), 0x1F, dtype=torch.long)
        forced = torch.zeros((active,), dtype=torch.long)
        min_k = torch.ones((active,), dtype=torch.long)
        atype = torch.full((active,), 15, dtype=torch.long)
        slot_c = torch.full((active,), 27, dtype=torch.long)
        return (
            encoded,
            hand_out,
            pad_mask,
            at,
            slot,
            active_idx,
            allowed,
            forced,
            min_k,
            atype,
            slot_c,
        )

    def _direct_call(self, model, maxk, hint, mode, seed=123, need_entropy=False):
        (
            encoded,
            hand_out,
            pad_mask,
            at,
            slot,
            active_idx,
            allowed,
            forced,
            min_k,
            atype,
            slot_c,
        ) = self._direct_inputs()
        gen = torch.Generator().manual_seed(seed) if mode == "sample" else None
        meta = (allowed, forced, min_k, maxk, atype, slot_c)
        out = model.sample_pointer_card_targets(
            encoded,
            hand_out,
            pad_mask,
            at,
            slot,
            None,
            None,
            None,
            None,
            None,
            action_mode=mode,
            generator=gen,
            card_active_idx=active_idx,
            precomputed_card_meta=meta,
            need_entropy=need_entropy,
            max_card_steps=hint,
        )
        next_rand = torch.rand(4, generator=gen).tolist() if mode == "sample" else None
        return out, next_rand

    def test_direct_sample_and_argmax_exact_with_rng_state(self) -> None:
        model = self._model()
        for need_entropy in (False, True):
            for mode in ("sample", "argmax"):
                for max_k in (1, 2):
                    maxk = torch.full((4,), max_k, dtype=torch.long)
                    full, rand_full = self._direct_call(
                        model,
                        maxk,
                        None,
                        mode,
                        need_entropy=need_entropy,
                    )
                    fast, rand_fast = self._direct_call(
                        model,
                        maxk,
                        max_k,
                        mode,
                        need_entropy=need_entropy,
                    )
                    for name, a, b in zip(
                        ("targets", "logp", "entropy"), full, fast, strict=True
                    ):
                        self.assertTrue(
                            torch.equal(a, b),
                            f"{mode} maxk={max_k} ent={need_entropy} mismatch {name}",
                        )
                    self.assertEqual(rand_full, rand_fast)

    def test_sample_pointer_policy_numpy_cards_fastpath_matches_torch_full(
        self,
    ) -> None:
        from balatro_fsd.training.policy_math import sample_pointer_policy

        model = self._model()
        bsz = 16
        torch.manual_seed(11)
        out = {
            "policy_logits": torch.full((bsz, 17), -10.0),
            "features": torch.randn(bsz, D_MODEL),
            "pointer_encoded": torch.randn(bsz, 49, D_MODEL),
            "pointer_hand_out": torch.randn(bsz, 16, D_MODEL),
        }
        out["policy_logits"][:, 15] = 20.0
        at_mask = torch.zeros(bsz, 17, dtype=torch.bool)
        at_mask[:, 15] = True
        pad = torch.zeros(bsz, 49, dtype=torch.bool)
        packed = np.zeros((bsz, 17), dtype=np.uint64)
        packed[:, 15] = np.uint64(1) << np.uint64(39)
        ca = np.zeros((bsz, 9), dtype=np.uint8)
        ca[:4, 4] = 1
        cmin = np.ones((bsz, 9), dtype=np.uint8)
        callow = np.zeros((bsz, 9), dtype=np.uint32)
        callow[:, 4] = 0x1F
        cfor = np.zeros((bsz, 9), dtype=np.uint32)
        maxk_np = np.full((bsz, 9), 2, dtype=np.uint8)

        seen_hints: list[int | None] = []
        original = model.sample_pointer_card_targets

        def spy(*args, **kwargs):
            seen_hints.append(kwargs.get("max_card_steps"))
            return original(*args, **kwargs)

        model.sample_pointer_card_targets = spy  # type: ignore[method-assign]

        for need_entropy in (False, True):
            for mode in ("sample", "argmax"):
                gen_np = (
                    torch.Generator().manual_seed(321) if mode == "sample" else None
                )
                res_np = sample_pointer_policy(
                    model,
                    out,
                    action_type_mask=at_mask,
                    entity_mask=None,
                    pad_mask=pad,
                    card_active=ca,
                    card_min=cmin,
                    card_max=maxk_np,
                    card_allowed=callow,
                    card_forced=cfor,
                    action_mode=mode,
                    generator=gen_np,
                    need_entropy=need_entropy,
                    has_any_card_active=True,
                    entity_mask_packed=packed,
                )
                next_np = (
                    torch.rand(4, generator=gen_np).tolist()
                    if mode == "sample"
                    else None
                )
                gen_t = (
                    torch.Generator().manual_seed(321) if mode == "sample" else None
                )
                res_t = sample_pointer_policy(
                    model,
                    out,
                    action_type_mask=at_mask,
                    entity_mask=None,
                    pad_mask=pad,
                    card_active=torch.from_numpy(ca.astype(np.int64)),
                    card_min=torch.from_numpy(cmin.astype(np.int64)),
                    card_max=torch.from_numpy(maxk_np.astype(np.int64)),
                    card_allowed=torch.from_numpy(callow.astype(np.int64)),
                    card_forced=torch.from_numpy(cfor.astype(np.uint32)),
                    action_mode=mode,
                    generator=gen_t,
                    need_entropy=need_entropy,
                    has_any_card_active=True,
                    entity_mask_packed=packed,
                )
                next_t = (
                    torch.rand(4, generator=gen_t).tolist()
                    if mode == "sample"
                    else None
                )
                for key in (
                    "action_types",
                    "entity_slots",
                    "card_targets",
                    "card_logp",
                    "card_entropy",
                ):
                    self.assertTrue(
                        torch.equal(res_np[key], res_t[key]),
                        f"{mode} ent={need_entropy} policy mismatch {key}",
                    )
                self.assertEqual(next_np, next_t)

        # The numpy-card policy path must pass the CPU-computed max_k hint to the model.
        self.assertEqual(seen_hints.count(2), 4)
        self.assertTrue(all(hint in (None, 2) for hint in seen_hints))


if __name__ == "__main__":
    unittest.main()
