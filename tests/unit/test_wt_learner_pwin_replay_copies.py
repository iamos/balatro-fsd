"""CPU-only equivalence tests for pwin pending/replay copy elimination."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

from balatro_fsd.training.policy_math import (
    PwinReplayCache,
    _uniform_subsample_indices,
)


def _assert_np_bitwise_equal(test: unittest.TestCase, got, ref, label: str) -> None:
    test.assertIsInstance(got, np.ndarray, label)
    test.assertEqual(got.dtype, ref.dtype, label)
    test.assertEqual(got.shape, ref.shape, label)
    test.assertEqual(got.tobytes(), ref.tobytes(), label)


def _assert_replay_equal(
    test: unittest.TestCase,
    got: dict[str, np.ndarray] | None,
    ref: dict[str, np.ndarray] | None,
    label: str,
) -> None:
    if ref is None:
        test.assertIsNone(got, label)
        return
    test.assertIsNotNone(got, label)
    assert got is not None
    test.assertEqual(set(got.keys()), set(ref.keys()), label)
    for key in ref:
        _assert_np_bitwise_equal(test, got[key], ref[key], f"{label}:{key}")


def _legacy_extract_pwin_pending_blocks(buffer, unresolved_mask):
    mask = np.asarray(unresolved_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"unresolved_mask must be 2D, got shape {mask.shape}")
    n_envs, steps = int(mask.shape[0]), int(mask.shape[1])
    blocks: dict[int, dict[str, np.ndarray]] = {}
    for env in range(n_envs):
        ts = np.nonzero(mask[env])[0]
        if ts.size == 0:
            continue
        rows = env * steps + ts.astype(np.int64, copy=False)
        block: dict[str, np.ndarray] = {
            "global": np.asarray(buffer.global_feats[rows], dtype=np.float32).copy(),
            "cat_ids": np.asarray(buffer.cat_ids[rows]).astype(
                np.int32, copy=True
            ),
            "pad_mask": np.asarray(buffer.pad_mask[rows], dtype=bool).copy(),
        }
        for name in getattr(buffer, "token_groups", None) or ():
            groups = getattr(buffer, "groups", None)
            if groups is not None and name in groups:
                block[f"group.{name}"] = np.asarray(
                    groups[name][rows], dtype=np.float32
                ).copy()
        phys = getattr(buffer, "physics_summary", None)
        if phys is not None:
            block["physics_summary"] = np.asarray(
                phys[rows], dtype=np.float32
            ).copy()
        blocks[int(env)] = block
    return blocks


class _LegacyPwinReplayCache:
    """Pre-optimization PwinReplayCache reference implementation."""

    def __init__(
        self,
        n_envs: int,
        *,
        max_pending_per_env: int = 512,
        max_replay_rows: int = 4096,
    ) -> None:
        self.n_envs = int(n_envs)
        self.max_pending_per_env = int(max_pending_per_env)
        self.max_replay_rows = int(max_replay_rows)
        self._pending: list[list[dict[str, np.ndarray]]] = [
            [] for _ in range(self.n_envs)
        ]
        self._pending_rows: list[int] = [0] * self.n_envs

    @property
    def pending_rows(self) -> int:
        return int(sum(self._pending_rows))

    @staticmethod
    def _row_count(block: dict[str, np.ndarray]) -> int:
        if not block:
            return 0
        first = next(iter(block.values()))
        return int(first.shape[0])

    @staticmethod
    def _concat_blocks(blocks):
        if not blocks:
            return {}
        keys = tuple(blocks[0].keys())
        for block in blocks[1:]:
            if tuple(block.keys()) != keys:
                raise ValueError(
                    "PwinReplayCache feature keys mismatch across blocks: "
                    f"{keys} vs {tuple(block.keys())}"
                )
        out: dict[str, np.ndarray] = {}
        for k in keys:
            parts = [block[k] for block in blocks]
            out[k] = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        return out

    def clear_env(self, env: int) -> None:
        e = int(env)
        if 0 <= e < self.n_envs:
            self._pending[e] = []
            self._pending_rows[e] = 0

    def append_env(self, env: int, block: dict[str, np.ndarray] | None) -> None:
        e = int(env)
        if e < 0 or e >= self.n_envs:
            raise ValueError(f"env index out of range: {env}")
        if block is None:
            return
        n_rows = self._row_count(block)
        if n_rows <= 0:
            return
        if "privileged" in block:
            raise ValueError("PwinReplayCache refuses privileged features")
        copied = {k: np.asarray(v) for k, v in block.items()}
        for k, arr in copied.items():
            if arr.shape[0] != n_rows:
                raise ValueError(
                    f"feature {k!r} row count {arr.shape[0]} != {n_rows}"
                )
        blocks = self._pending[e]
        if blocks and tuple(blocks[0].keys()) != tuple(copied.keys()):
            raise ValueError(
                "PwinReplayCache feature keys mismatch for env "
                f"{e}: {tuple(blocks[0].keys())} vs {tuple(copied.keys())}"
            )
        blocks.append(copied)
        self._pending_rows[e] += n_rows
        if self._pending_rows[e] > self.max_pending_per_env:
            merged = self._concat_blocks(blocks)
            idx = _uniform_subsample_indices(
                self._row_count(merged), self.max_pending_per_env
            )
            sub = {k: v[idx] for k, v in merged.items()}
            self._pending[e] = [sub]
            self._pending_rows[e] = int(self._row_count(sub))

    def consume_chunk(
        self,
        *,
        settled_envs,
        settled_targets,
        discarded_envs,
        new_env_blocks=None,
    ):
        s_envs = np.asarray(settled_envs, dtype=np.int64).reshape(-1)
        s_targets = np.asarray(settled_targets, dtype=np.float32).reshape(-1)
        if s_envs.shape[0] != s_targets.shape[0]:
            raise ValueError(
                f"settled_envs/settled_targets length mismatch: "
                f"{s_envs.shape[0]} vs {s_targets.shape[0]}"
            )
        replay_blocks = []
        replay_targets = []
        for e_raw, t_raw in zip(s_envs, s_targets, strict=False):
            e = int(e_raw)
            blocks = self._pending[e] if 0 <= e < self.n_envs else []
            if blocks:
                merged = self._concat_blocks(blocks)
                n_rows = self._row_count(merged)
                replay_blocks.append(merged)
                replay_targets.append(
                    np.full(n_rows, float(t_raw), dtype=np.float32)
                )
            self.clear_env(e)
        for e_raw in np.asarray(discarded_envs, dtype=np.int64).reshape(-1):
            self.clear_env(int(e_raw))
        if new_env_blocks:
            for e_raw, block in new_env_blocks.items():
                self.append_env(int(e_raw), block)
        if not replay_blocks:
            return None
        keys = tuple(replay_blocks[0].keys())
        for block in replay_blocks[1:]:
            if tuple(block.keys()) != keys:
                raise ValueError(
                    "PwinReplayCache replay feature keys mismatch: "
                    f"{keys} vs {tuple(block.keys())}"
                )
        merged_features = {
            k: (
                np.concatenate([b[k] for b in replay_blocks], axis=0)
                if len(replay_blocks) > 1
                else replay_blocks[0][k]
            )
            for k in keys
        }
        targets = (
            np.concatenate(replay_targets, axis=0)
            if len(replay_targets) > 1
            else replay_targets[0]
        )
        n_total = int(targets.shape[0])
        if n_total > self.max_replay_rows:
            idx = _uniform_subsample_indices(n_total, self.max_replay_rows)
            merged_features = {k: v[idx] for k, v in merged_features.items()}
            targets = targets[idx]
        out = dict(merged_features)
        out["targets"] = targets.astype(np.float32, copy=False)
        return out


def _legacy_slice_pwin_replay_batch(
    replay_batch,
    *,
    start: int,
    end: int,
    offset: int,
    device: torch.device,
):
    if replay_batch is None or end <= start:
        return None
    targets = replay_batch["targets"]
    total = int(targets.shape[0])
    if total <= 0:
        return None
    idx = (torch.arange(int(start), int(end), dtype=torch.long) + int(offset)) % total
    out = {
        "global": replay_batch["global"].index_select(0, idx).to(
            device=device, dtype=torch.float32
        ),
        "groups": [
            g.index_select(0, idx).to(device=device, dtype=torch.float32)
            for g in replay_batch["groups"]
        ],
        "cat_ids": replay_batch["cat_ids"].index_select(0, idx).to(
            device=device, dtype=torch.long
        ),
        "pad_mask": replay_batch["pad_mask"].index_select(0, idx).to(
            device=device, dtype=torch.bool
        ),
        "targets": targets.index_select(0, idx).to(
            device=device, dtype=torch.float32
        ),
    }
    if replay_batch.get("physics_summary") is not None:
        out["physics_summary"] = replay_batch["physics_summary"].index_select(
            0, idx
        ).to(device=device, dtype=torch.float32)
    return out


def _assert_torch_bitwise_equal(test: unittest.TestCase, got, ref, label: str):
    if ref is None:
        test.assertIsNone(got, label)
        return
    test.assertEqual(set(got.keys()), set(ref.keys()), label)
    for key in ref:
        g = got[key]
        r = ref[key]
        if isinstance(r, list):
            test.assertIsInstance(g, list, f"{label}:{key}")
            test.assertEqual(len(g), len(r), f"{label}:{key}")
            for i, (gi, ri) in enumerate(zip(g, r, strict=True)):
                test.assertEqual(gi.dtype, ri.dtype, f"{label}:{key}:{i}")
                test.assertEqual(tuple(gi.shape), tuple(ri.shape), f"{label}:{key}:{i}")
                test.assertTrue(torch.equal(gi, ri), f"{label}:{key}:{i}")
            continue
        test.assertEqual(g.dtype, r.dtype, f"{label}:{key}")
        test.assertEqual(tuple(g.shape), tuple(r.shape), f"{label}:{key}")
        test.assertTrue(torch.equal(g, r), f"{label}:{key}")


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestPwinPendingAndCacheCopies(unittest.TestCase):
    def _make_buffer(self):
        rng = np.random.default_rng(101)
        n_envs, steps = 3, 4
        n = n_envs * steps
        groups = {
            name: rng.normal(size=(n, 2, 2)).astype(np.float32)
            for name in ("hand", "jokers")
        }
        return SimpleNamespace(
            token_groups=("hand", "jokers"),
            global_feats=rng.normal(size=(n, 5)).astype(np.float64),
            cat_ids=np.arange(n, dtype=np.int64).reshape(n, 1),
            pad_mask=(rng.random((n, 3)) < 0.5),
            groups=groups,
            physics_summary=rng.normal(size=(n, 4)).astype(np.float32),
        )

    def test_extract_pending_blocks_bitwise_and_independent(self) -> None:
        from balatro_fsd.training.ppo_trainer import _extract_pwin_pending_blocks

        buf = self._make_buffer()
        mask = np.array(
            [
                [False, True, False, True],
                [True, True, False, False],
                [False, False, True, True],
            ],
            dtype=bool,
        )
        got = _extract_pwin_pending_blocks(buf, mask)
        ref = _legacy_extract_pwin_pending_blocks(buf, mask)
        self.assertEqual(sorted(got.keys()), sorted(ref.keys()))
        for env in ref:
            self.assertEqual(set(got[env].keys()), set(ref[env].keys()))
            for key in ref[env]:
                g = got[env][key]
                r = ref[env][key]
                _assert_np_bitwise_equal(self, g, r, f"{env}:{key}")
                self.assertTrue(g.flags.writeable, f"{env}:{key}")
                if key.startswith("group."):
                    src_arr = buf.groups[key.split(".", 1)[1]]
                elif key == "global":
                    src_arr = buf.global_feats
                else:
                    src_arr = getattr(buf, key)
                self.assertFalse(
                    np.shares_memory(g, src_arr), f"{env}:{key}"
                )
        # Mutating extracted rows must never mutate the rollout buffer.
        before = buf.global_feats.copy()
        got[0]["global"][:] = -999.0
        np.testing.assert_array_equal(buf.global_feats, before)

    def test_cache_randomized_chunks_subsamples_bitwise_exact(self) -> None:
        for seed in range(6):
            rng = np.random.default_rng(200 + seed)
            n_envs = 4
            cap = 5 + (seed % 3)
            max_replay = 4 + (seed % 4)
            got = PwinReplayCache(
                n_envs, max_pending_per_env=cap, max_replay_rows=max_replay
            )
            ref = _LegacyPwinReplayCache(
                n_envs, max_pending_per_env=cap, max_replay_rows=max_replay
            )
            for step in range(14):
                new_env_blocks: dict[int, dict[str, np.ndarray]] = {}
                for env in range(n_envs):
                    if rng.random() < 0.65:
                        rows = int(rng.integers(1, 5))
                        new_env_blocks[env] = {
                            "global": rng.normal(size=(rows, 3)).astype(np.float32),
                            "cat_ids": rng.integers(
                                0, 1000, size=(rows, 2), dtype=np.int32
                            ),
                            "pad_mask": rng.random((rows, 4)) < 0.5,
                            "group.hand": rng.normal(size=(rows, 2, 2)).astype(
                                np.float32
                            ),
                        }
                settled_envs = np.array(
                    [e for e in range(n_envs) if rng.random() < 0.35],
                    dtype=np.int64,
                )
                settled_targets = rng.integers(
                    0, 2, size=(settled_envs.shape[0],)
                ).astype(np.float32)
                discarded_envs = np.array(
                    [e for e in range(n_envs) if rng.random() < 0.15],
                    dtype=np.int64,
                )
                got_out = got.consume_chunk(
                    settled_envs=settled_envs,
                    settled_targets=settled_targets,
                    discarded_envs=discarded_envs,
                    new_env_blocks=new_env_blocks,
                )
                ref_out = ref.consume_chunk(
                    settled_envs=settled_envs,
                    settled_targets=settled_targets,
                    discarded_envs=discarded_envs,
                    new_env_blocks=new_env_blocks,
                )
                _assert_replay_equal(
                    self, got_out, ref_out, f"seed={seed}:step={step}"
                )
                self.assertEqual(
                    got.pending_rows, ref.pending_rows, f"seed={seed}:step={step}"
                )

    def test_cache_global_subsample_multiblock_global_index_order(self) -> None:
        got = PwinReplayCache(2, max_pending_per_env=64, max_replay_rows=3)
        ref = _LegacyPwinReplayCache(2, max_pending_per_env=64, max_replay_rows=3)
        for cache in (got, ref):
            cache.append_env(
                0,
                {
                    "global": np.arange(5, dtype=np.float32).reshape(-1, 1),
                    "pad_mask": np.zeros((5, 2), dtype=bool),
                },
            )
            cache.append_env(
                0,
                {
                    "global": np.arange(5, 9, dtype=np.float32).reshape(-1, 1),
                    "pad_mask": np.ones((4, 2), dtype=bool),
                },
            )
            cache.append_env(
                1,
                {
                    "global": np.arange(100, 104, dtype=np.float32).reshape(-1, 1),
                    "pad_mask": np.zeros((4, 2), dtype=bool),
                },
            )
        settled = np.array([0, 1], dtype=np.int64)
        targets = np.array([1.0, 0.0], dtype=np.float32)
        got_out = got.consume_chunk(
            settled_envs=settled,
            settled_targets=targets,
            discarded_envs=np.array([], dtype=np.int64),
        )
        ref_out = ref.consume_chunk(
            settled_envs=settled,
            settled_targets=targets,
            discarded_envs=np.array([], dtype=np.int64),
        )
        _assert_replay_equal(self, got_out, ref_out, "multi-block-global-subsample")
        assert got_out is not None
        self.assertEqual(int(got_out["global"].shape[0]), 3)

    def test_cache_consume_extract_tracker_blocks_bitwise(self) -> None:
        from balatro_fsd.training.ppo_trainer import _extract_pwin_pending_blocks

        buf = self._make_buffer()
        mask = np.array(
            [
                [True, False, False, True],
                [False, False, True, False],
                [False, False, False, False],
            ],
            dtype=bool,
        )
        blocks = _extract_pwin_pending_blocks(buf, mask)
        got = PwinReplayCache(3, max_pending_per_env=2, max_replay_rows=2)
        ref = _LegacyPwinReplayCache(3, max_pending_per_env=2, max_replay_rows=2)
        got_out = got.consume_chunk(
            settled_envs=np.array([], dtype=np.int64),
            settled_targets=np.array([], dtype=np.float32),
            discarded_envs=np.array([], dtype=np.int64),
            new_env_blocks=blocks,
        )
        ref_out = ref.consume_chunk(
            settled_envs=np.array([], dtype=np.int64),
            settled_targets=np.array([], dtype=np.float32),
            discarded_envs=np.array([], dtype=np.int64),
            new_env_blocks=blocks,
        )
        _assert_replay_equal(self, got_out, ref_out, "new-blocks")
        self.assertEqual(got.pending_rows, ref.pending_rows)


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestPwinReplayBatchStagingEquivalence(unittest.TestCase):
    def _make_model_and_replay_np(self):
        from balatro_fsd.training.token_encoder import TOKEN_GROUPS

        rng = np.random.default_rng(303)
        rows = 11
        groups = {
            name: rng.normal(size=(rows, 2, 3)).astype(np.float32)
            for name in TOKEN_GROUPS
        }
        model = SimpleNamespace(
            token_groups=list(TOKEN_GROUPS),
            group_dims={name: 3 for name in TOKEN_GROUPS},
            token_seq_len=4,
            global_token_dim=5,
            use_physics_skip=True,
        )
        replay_np = {
            "global": rng.normal(size=(rows, 5)).astype(np.float32),
            "cat_ids": rng.integers(0, 20, size=(rows, 3), dtype=np.int32),
            "pad_mask": rng.random((rows, 4)) < 0.5,
            "targets": rng.integers(0, 2, size=(rows,)).astype(np.float32),
            "physics_summary": rng.normal(size=(rows, 2)).astype(np.float32),
        }
        for name, arr in groups.items():
            replay_np[f"group.{name}"] = arr
        return model, replay_np

    def test_stage_and_slice_bitwise_equals_legacy_cpu(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            _prepare_pwin_replay_batch_cpu,
            _slice_pwin_replay_batch,
            _stage_pwin_replay_batch_to_device,
        )

        model, replay_np = self._make_model_and_replay_np()
        replay_batch = _prepare_pwin_replay_batch_cpu(replay_np, model)
        device = torch.device("cpu")
        staged = _stage_pwin_replay_batch_to_device(replay_batch, device)
        self.assertEqual(
            set(staged.keys()), set(replay_batch.keys())
        )
        for key in ("targets", "cat_ids", "pad_mask"):
            self.assertEqual(staged[key].dtype, replay_batch[key].dtype)
            self.assertTrue(torch.equal(staged[key], replay_batch[key]))
        self.assertEqual(staged["global"].dtype, torch.float32)
        self.assertEqual(len(staged["groups"]), len(replay_batch["groups"]))
        cases = [
            (0, 3, 0),
            (3, 7, 5),
            (0, 11, 1),
            (2, 9, 20),
            (5, 5, 0),
            (1, 12, 7),
        ]
        for start, end, offset in cases:
            got = _slice_pwin_replay_batch(
                staged,
                start=start,
                end=end,
                offset=offset,
                device=device,
            )
            ref = _legacy_slice_pwin_replay_batch(
                replay_batch,
                start=start,
                end=end,
                offset=offset,
                device=device,
            )
            _assert_torch_bitwise_equal(
                self, got, ref, f"start={start},end={end},offset={offset}"
            )


if __name__ == "__main__":
    unittest.main()
