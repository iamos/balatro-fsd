"""CPU-only equivalence tests for P2-LibOpt & hardware pure-system optimizations.

Covers:
1. ``policy_math``: ``Categorical(validate_args=False)`` 0-ULP equivalence on
   valid sanitized logits/probs in ``sample_subset_selection`` and
   ``_score_and_select_active_subsets``.
2. ``token_model``: ``_compute_post_readout_queries`` zero-``.item()`` equivalence
   and ``_compute_v41_cls_readout`` fp32 pooling under outer bf16 autocast.
3. ``shared_ring``: ``write_state_dict_to_shared`` exact bitwise match without
   redundant staging/``ascontiguousarray`` copies.
4. ``ppo_trainer``: ``_mps_memory_stats_mb`` serialization (unconditional in cycle
   and summary dicts), ``_resolve_critic_warmup_updates_done`` preservation across
   ``online_state`` reassignment, and consolidated single-D2H V41 block-util
   telemetry equivalence.
"""

from __future__ import annotations

import ast
import unittest
from multiprocessing import shared_memory
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from balatro_fsd.training import policy_math, ppo_trainer, shared_ring
from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_MATH_PATH = REPO_ROOT / "src" / "balatro_fsd" / "training" / "policy_math.py"
TOKEN_MODEL_PATH = REPO_ROOT / "src" / "balatro_fsd" / "training" / "token_model.py"
SHARED_RING_PATH = REPO_ROOT / "src" / "balatro_fsd" / "training" / "shared_ring.py"
PPO_TRAINER_PATH = REPO_ROOT / "src" / "balatro_fsd" / "training" / "ppo_trainer.py"


def _find_method(tree: ast.AST, cls_name: str, method_name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"Method {cls_name}.{method_name} not found")


def _find_func(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in tree.body:  # type: ignore[attr-defined]
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name} not found")


def _has_attr_call(node: ast.AST, attr_name: str) -> bool:
    for sub in ast.walk(node):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == attr_name
        ):
            return True
    return False


class TestPolicyMathCategoricalValidateArgs(unittest.TestCase):
    def test_all_categorical_calls_disable_validate_args(self) -> None:
        tree = ast.parse(POLICY_MATH_PATH.read_text(encoding="utf-8"))
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "Categorical"
        ]
        self.assertEqual(len(calls), 2)
        for call in calls:
            kw_map = {kw.arg: kw.value for kw in call.keywords}
            self.assertIn("validate_args", kw_map)
            val = kw_map["validate_args"]
            self.assertIsInstance(val, ast.Constant)
            self.assertIs(val.value, False)

    def test_categorical_validate_args_false_bit_exact(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(123)
        raw_logits = torch.randn((8, 12), dtype=torch.float32, generator=gen) * 3.0
        counts = torch.tensor([1, 3, 5, 12, 2, 7, 4, 8], dtype=torch.long)
        valid = torch.arange(12).unsqueeze(0) < counts.unsqueeze(1)
        row_logits = raw_logits.masked_fill(~valid, -1.0e9)

        d_ref = torch.distributions.Categorical(logits=row_logits, validate_args=True)
        d_opt = torch.distributions.Categorical(logits=row_logits, validate_args=False)
        self.assertTrue(torch.equal(d_ref.probs, d_opt.probs))
        self.assertTrue(torch.equal(d_ref.logits, d_opt.logits))
        self.assertTrue(torch.equal(d_ref.entropy(), d_opt.entropy()))

        sample_gen_1 = torch.Generator(device="cpu").manual_seed(456)
        sample_gen_2 = torch.Generator(device="cpu").manual_seed(456)
        s_ref = torch.multinomial(d_ref.probs, num_samples=1, generator=sample_gen_1).squeeze(1)
        s_opt = torch.multinomial(d_opt.probs, num_samples=1, generator=sample_gen_2).squeeze(1)
        self.assertTrue(torch.equal(s_ref, s_opt))
        self.assertTrue(torch.equal(d_ref.log_prob(s_ref), d_opt.log_prob(s_opt)))

    def test_sample_subset_selection_and_sparse_helper_match_reference(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(77)
        play_logits = torch.randn((6, 10), dtype=torch.float32, generator=gen) * 2.0
        disc_logits = torch.randn((6, 10), dtype=torch.float32, generator=gen) * 2.0
        macro_actions = torch.tensor([3, 4, 0, 3, 4, 3], dtype=torch.long)
        play_counts = np.array([4, 0, 5, 1, 3, 0], dtype=np.int64)
        disc_counts = np.array([2, 6, 0, 0, 3, 2], dtype=np.int64)

        g_sub = torch.Generator(device="cpu").manual_seed(999)
        idx, logp = policy_math.sample_subset_selection(
            play_logits=play_logits,
            disc_logits=disc_logits,
            macro_actions=macro_actions,
            play_counts=play_counts,
            disc_counts=disc_counts,
            generator=g_sub,
        )

        # Manual fp32 reference with identical sampling order (play rows, then disc rows).
        g_ref = torch.Generator(device="cpu").manual_seed(999)
        ref_idx = np.zeros(6, dtype=np.int64)
        ref_logp = torch.zeros(6, dtype=torch.float32)
        for rows, logits, counts in (
            (
                np.nonzero((macro_actions.numpy() == 3) & (play_counts > 0))[0],
                play_logits,
                play_counts,
            ),
            (
                np.nonzero((macro_actions.numpy() == 4) & (disc_counts > 0))[0],
                disc_logits,
                disc_counts,
            ),
        ):
            c = torch.as_tensor(counts[rows], dtype=torch.long)
            valid = torch.arange(logits.shape[1]).unsqueeze(0) < c.unsqueeze(1)
            lp_all = F.log_softmax(logits[rows].masked_fill(~valid, -1.0e9), dim=-1)
            s = torch.multinomial(lp_all.exp(), num_samples=1, generator=g_ref).squeeze(1)
            ref_idx[rows] = s.numpy()
            ref_logp[rows] = lp_all.gather(1, s.unsqueeze(1)).squeeze(1)

        np.testing.assert_array_equal(idx, ref_idx)
        self.assertEqual(logp.dtype, torch.float32)
        self.assertTrue(torch.allclose(logp, ref_logp, atol=1e-6, rtol=0.0))

        # Verify _score_and_select_active_subsets matches sample_subset_selection bit-for-bit.
        class _DummyScorer:
            def __init__(self, out: torch.Tensor) -> None:
                self._out = out

            def __call__(self, cls_r, hand_r, hv_r, masks_t, feats_t, counts_t):
                return self._out[: cls_r.shape[0]]

        dummy_model = SimpleNamespace(
            play_scorer=_DummyScorer(
                play_logits[np.nonzero((macro_actions.numpy() == 3) & (play_counts > 0))[0]]
            ),
            disc_scorer=_DummyScorer(
                disc_logits[np.nonzero((macro_actions.numpy() == 4) & (disc_counts > 0))[0]]
            ),
        )
        g_sp = torch.Generator(device="cpu").manual_seed(999)
        idx_sp, logp_sp = policy_math._score_and_select_active_subsets(
            model=dummy_model,
            cls_out=torch.zeros((6, 4)),
            hand_out=torch.zeros((6, 8, 4)),
            hand_pad_mask=torch.zeros((6, 8), dtype=torch.bool),
            actions_cpu=macro_actions,
            play_masks_np=np.zeros((6, 10), dtype=np.int64),
            play_feats_np=np.zeros((6, 10, 4), dtype=np.float32),
            play_counts_np=play_counts,
            disc_masks_np=np.zeros((6, 10), dtype=np.int64),
            disc_feats_np=np.zeros((6, 10, 4), dtype=np.float32),
            disc_counts_np=disc_counts,
            action_mode="sample",
            generator=g_sp,
            device=torch.device("cpu"),
        )
        np.testing.assert_array_equal(idx_sp, idx)
        self.assertTrue(torch.equal(logp_sp, logp))


class TestTokenModelPmaAndV41Readout(unittest.TestCase):
    def test_post_readout_queries_no_item_sync_and_exact_match(self) -> None:
        tree = ast.parse(TOKEN_MODEL_PATH.read_text(encoding="utf-8"))
        fn = _find_method(tree, "BalatroEntityTokenTransformer", "_compute_post_readout_queries")
        self.assertFalse(_has_attr_call(fn, "item"))

        torch.manual_seed(11)
        model = BalatroEntityTokenTransformer(
            num_layers=2,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            dropout=0.0,
            use_post_readout_queries=True,
            num_readout_queries=2,
        )
        model.eval()
        bsz = 4
        seq_len = int(model.token_seq_len)
        encoded = torch.randn(bsz, seq_len, 32)
        full_pad_mask = torch.zeros(bsz, seq_len, dtype=torch.bool)
        full_pad_mask[:, 8:] = True
        full_pad_mask[2, 1:] = True  # all-padded row

        with torch.no_grad():
            got = model._compute_post_readout_queries(encoded, full_pad_mask)
            # Legacy CPU reference (clone + zero index 0 on all-padded rows).
            kv = encoded[:, 1:, :].to(dtype=model.readout_queries.dtype)
            kpm = full_pad_mask[:, 1:]
            all_pad = kpm.all(dim=1)
            kpm_ref = kpm.clone()
            kpm_ref[all_pad, 0] = False
            q = model.readout_queries.expand(bsz, -1, -1)
            q_out, _ = model.readout_attn(q, kv, kv, key_padding_mask=kpm_ref, need_weights=False)
            q_out = torch.where(all_pad.view(-1, 1, 1), torch.zeros_like(q_out), q_out)
            ref = model.readout_proj(model.readout_norm(q_out).reshape(bsz, -1))

        self.assertTrue(bool(torch.isfinite(got).all()))
        self.assertTrue(torch.equal(got, ref))

    def test_v41_cls_readout_fp32_and_autocast_bf16_equivalence(self) -> None:
        torch.manual_seed(23)
        model = BalatroEntityTokenTransformer(
            num_layers=3,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            use_v41_cls_readout=True,
        )
        model.eval()
        bsz = 4
        seq_len = int(model.token_seq_len)
        gen = torch.Generator(device="cpu").manual_seed(99)
        tap_hidden = [
            torch.randn(bsz, seq_len, 32, generator=gen) * 50.0 for _ in range(model.num_layers - 1)
        ]
        encoded = torch.randn(bsz, seq_len, 32, generator=gen) * 50.0
        full_pad_mask = torch.zeros(bsz, seq_len, dtype=torch.bool)
        full_pad_mask[:, 10:] = True
        full_pad_mask[2, 1:] = True  # all-padded edge case

        with torch.no_grad():
            for norm_branches in (False, True):
                with self.subTest(normalize_branches=norm_branches):
                    # Explicit fp32 reference.
                    token_valid = ~full_pad_mask[:, 1:]
                    valid_f = token_valid.to(torch.float32).unsqueeze(-1)
                    denom = valid_f.sum(dim=1).clamp(min=1.0)
                    has_valid = token_valid.any(dim=1, keepdim=True)
                    parts = []
                    for h in [*tap_hidden, encoded]:
                        ent = h[:, 1:, :].float()
                        mp = (ent * valid_f).sum(dim=1) / denom
                        xp = ent.masked_fill(~token_valid.unsqueeze(-1), -1.0e9).amax(dim=1)
                        xp = torch.where(has_valid, xp, torch.zeros_like(xp))
                        if norm_branches:
                            mp = F.layer_norm(mp, (mp.shape[-1],))
                            xp = F.layer_norm(xp, (xp.shape[-1],))
                        parts.extend((mp, xp))
                    pooled_ref = torch.cat(parts, dim=-1)
                    ln_ref = F.layer_norm(
                        pooled_ref,
                        tuple(int(d) for d in model.v41_cls_readout_ln.normalized_shape),
                        model.v41_cls_readout_ln.weight.float(),
                        model.v41_cls_readout_ln.bias.float(),
                        float(model.v41_cls_readout_ln.eps),
                    )
                    ref = F.linear(
                        ln_ref,
                        model.v41_cls_readout_proj.weight.float(),
                        model.v41_cls_readout_proj.bias.float(),
                    )

                    # Pure fp32 path must be 0-ULP identical.
                    got_fp32 = model._compute_v41_cls_readout(
                        tap_hidden,
                        encoded,
                        full_pad_mask,
                        normalize_branches=norm_branches,
                    )
                    self.assertEqual(got_fp32.dtype, torch.float32)
                    self.assertTrue(torch.equal(got_fp32, ref))

                    # Outer CPU bf16 autocast with fp32 inputs must stay 0-ULP identical
                    # because pooling + optional branch LN + projection are inside
                    # autocast(enabled=False).
                    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                        got_ac_fp32 = model._compute_v41_cls_readout(
                            tap_hidden,
                            encoded,
                            full_pad_mask,
                            normalize_branches=norm_branches,
                        )
                    self.assertEqual(got_ac_fp32.dtype, torch.float32)
                    self.assertTrue(torch.equal(got_ac_fp32, ref))

                    # Outer CPU bf16 autocast with bf16 inputs must stay finite & close.
                    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                        got_bf16 = model._compute_v41_cls_readout(
                            [t.to(torch.bfloat16) for t in tap_hidden],
                            encoded.to(torch.bfloat16),
                            full_pad_mask,
                            normalize_branches=norm_branches,
                        )
                    self.assertEqual(got_bf16.dtype, torch.bfloat16)
                    self.assertTrue(bool(torch.isfinite(got_bf16).all()))
                    self.assertTrue(
                        torch.allclose(got_bf16.float(), ref, atol=5e-2, rtol=5e-2),
                        msg=f"max_diff={(got_bf16.float() - ref).abs().max().item()}",
                    )


class TestSharedRingWriteEquivalence(unittest.TestCase):
    def test_write_state_dict_no_redundant_ascontiguousarray(self) -> None:
        tree = ast.parse(SHARED_RING_PATH.read_text(encoding="utf-8"))
        fn = _find_func(tree, "write_state_dict_to_shared")
        self.assertFalse(_has_attr_call(fn, "ascontiguousarray"))

    def test_write_state_dict_to_shared_bitwise_exact(self) -> None:
        torch.manual_seed(42)
        non_contig = torch.randn((5, 7), dtype=torch.float32).t()
        self.assertFalse(non_contig.is_contiguous())
        grad_t = torch.randn((3, 4), dtype=torch.float32, requires_grad=True)
        sd = {
            "contig_f32": torch.randn((4, 6), dtype=torch.float32),
            "non_contig_f32": non_contig,
            "grad_f32": grad_t,
            "int64_arr": np.arange(12, dtype=np.int64).reshape(3, 4),
            "f64_t": torch.randn((2, 3), dtype=torch.float64),
            "scalar_i64": np.int64(19),
            "vec_f32": np.array([1.0, -2.5, 3.25], dtype=np.float32),
        }
        # Build layout using detached numpy arrays matching original contract.
        layout = shared_ring.build_weight_layout(sd)
        shm = shared_memory.SharedMemory(create=True, size=int(layout["total_bytes"]))
        try:
            cpu_out = shared_ring.write_state_dict_to_shared(
                shm, layout, sd, generation=17, return_cpu_dict=True
            )
            self.assertIsNotNone(cpu_out)
            assert cpu_out is not None
            self.assertEqual(shared_ring.read_weight_generation(shm), 17)
            for key, spec in layout["fields"].items():
                got = np.ndarray(
                    tuple(int(x) for x in spec["shape"]),
                    dtype=np.dtype(spec["dtype"]),
                    buffer=shm.buf,
                    offset=int(spec["offset"]),
                )
                src = sd[key]
                expected = src.detach().numpy() if hasattr(src, "detach") else np.asarray(src)
                expected = np.ascontiguousarray(expected, dtype=np.dtype(spec["dtype"]))
                self.assertEqual(got.tobytes(), expected.tobytes(), msg=f"key={key}")
                self.assertEqual(cpu_out[key].tobytes(), expected.tobytes(), msg=f"cpu_out={key}")
        finally:
            shm.close()
            shm.unlink()


class TestPpoTrainerTelemetryAndWarmup(unittest.TestCase):
    def test_mps_memory_stats_mb_non_mps_and_mocked_mps(self) -> None:
        self.assertEqual(
            ppo_trainer._mps_memory_stats_mb(torch.device("cpu")),
            {"mps_allocated_mb": None, "mps_driver_allocated_mb": None},
        )
        self.assertEqual(
            ppo_trainer._mps_memory_stats_mb(torch.device("cuda")),
            {"mps_allocated_mb": None, "mps_driver_allocated_mb": None},
        )

        # Mocked MPS unavailable -> None values.
        with mock.patch.object(torch.backends.mps, "is_available", return_value=False):
            self.assertEqual(
                ppo_trainer._mps_memory_stats_mb(torch.device("mps")),
                {"mps_allocated_mb": None, "mps_driver_allocated_mb": None},
            )

        # Mocked MPS available -> rounded MB values.
        fake_mps = SimpleNamespace(
            current_allocated_memory=lambda: int(123.44 * 1024 * 1024),
            driver_allocated_memory=lambda: int(456.78 * 1024 * 1024),
        )
        with (
            mock.patch.object(torch.backends.mps, "is_available", return_value=True),
            mock.patch.object(torch, "mps", fake_mps, create=True),
        ):
            self.assertEqual(
                ppo_trainer._mps_memory_stats_mb(torch.device("mps")),
                {
                    "mps_allocated_mb": 123.4,
                    "mps_driver_allocated_mb": 456.8,
                },
            )

        # Ensure cycle/summary dicts serialize MPS memory unconditionally (outside
        # BFSD_LOG_MEM_STATS).
        src = PPO_TRAINER_PATH.read_text(encoding="utf-8")
        self.assertIn("mps_mem_stats = _mps_memory_stats_mb(device)", src)
        self.assertIn("**mps_mem_stats,", src)
        self.assertIn("mps_mem_summary = _mps_memory_stats_mb(device)", src)
        self.assertIn("**mps_mem_summary,", src)
        idx_record = src.index("mps_mem_stats = _mps_memory_stats_mb(device)")
        idx_env = src.index('if os.environ.get("BFSD_LOG_MEM_STATS") == "1":')
        self.assertLess(idx_record, idx_env)

    def test_critic_warmup_updates_done_preserved_on_reassignment(self) -> None:
        # Must not regress when resumed done count exceeds critic_warmup_total.
        self.assertEqual(
            ppo_trainer._resolve_critic_warmup_updates_done(
                prev_online_state={"critic_warmup_updates_done": 5},
                critic_warmup_total=2,
                critic_warmup_remaining=0,
                critic_warmup_done=5,
            ),
            5,
        )
        # Must preserve prior value when critic_warmup_total == 0.
        self.assertEqual(
            ppo_trainer._resolve_critic_warmup_updates_done(
                prev_online_state={"critic_warmup_updates_done": 3},
                critic_warmup_total=0,
                critic_warmup_remaining=0,
                critic_warmup_done=0,
            ),
            3,
        )
        # Must advance normally during warmup.
        self.assertEqual(
            ppo_trainer._resolve_critic_warmup_updates_done(
                prev_online_state={"critic_warmup_updates_done": 1},
                critic_warmup_total=4,
                critic_warmup_remaining=1,
                critic_warmup_done=1,
            ),
            3,
        )
        self.assertEqual(
            ppo_trainer._resolve_critic_warmup_updates_done(prev_online_state={}),
            0,
        )
        # Verify run_ppo online_state block captures prev_critic_warmup_done before reassignment.
        src = PPO_TRAINER_PATH.read_text(encoding="utf-8")
        self.assertIn("prev_critic_warmup_done =", src)
        self.assertIn("max(\n                        prev_critic_warmup_done,", src)
        self.assertIn("elif prev_critic_warmup_done > 0:", src)

    def test_v41_block_util_consolidated_single_d2h_sync(self) -> None:
        src = PPO_TRAINER_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src)
        ppo_fn = _find_func(tree, "ppo_update")
        # Locate the V41 block-utilization reporting block.
        report_block = None
        for node in ast.walk(ppo_fn):
            if isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp):
                names = [el.id for el in node.test.values if isinstance(el, ast.Name)]
                if "_v41_util_acc" in names:
                    report_block = node
                    break
        self.assertIsNotNone(report_block)
        assert report_block is not None
        self.assertFalse(_has_attr_call(report_block, "item"))
        self.assertTrue(_has_attr_call(report_block, "tolist"))
        self.assertTrue(_has_attr_call(report_block, "stack"))


if __name__ == "__main__":
    unittest.main()
