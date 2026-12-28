"""Unit tests for v39d pure-RL VSR + Ante 1-3 counterfactual ExIt."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import balatro_fsd.cli_presets as cli_presets
import balatro_fsd.review.seed_registry as seed_registry
from balatro_fsd.review.pure_rl_vsr import (
    VSR_SELECTION_POLICY,
    VSR_SOURCE_RING,
    VSR_SOURCE_VARIANCE,
    AnchorSelection,
    VSRConfig,
    VSRDecisionRecord,
    _eval_batch_canonical,
    _latest_recent_ante_snapshot,
    _ordered_lost_seed_ids,
    _replay_seed_chunks,
    _ring_snapshot_digest,
    _select_pass2_replay_chunks,
    _verify_recent_ante_ring_snapshot,
    audit_vsr_selection,
    build_vsr_extra_npz_arrays,
    select_vsr_anchors,
)

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

HAS_TORCH = torch is not None
HAS_NUMPY = np is not None
REPO = Path(__file__).resolve().parents[2]


class TestPureRLVSRConfigAndWindow(unittest.TestCase):
    def test_v39d_seed_window_registered_and_cross_generation_disjoint(self) -> None:
        self.assertEqual(cli_presets.V39D_SEED_START, 22000)
        self.assertEqual(cli_presets.V39D_SEED_END, 23999)
        self.assertEqual(cli_presets.V39D_NUM_SEEDS, 2000)
        self.assertEqual(cli_presets.V39D_EXIT_SEED_MAX_INDEX, 23999)
        self.assertEqual(seed_registry.EXIT_TRAIN_V39D_START, 22000)
        self.assertEqual(seed_registry.EXIT_TRAIN_V39D_END, 23999)
        entry = seed_registry.lookup_seed_window(seed_registry.EXIT_TRAIN_V39D_WINDOW_NAME)
        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertEqual(entry["seed_prefix"], "EXIT_TRAIN_")
        self.assertEqual((entry["start"], entry["end"]), (22000, 23999))
        self.assertEqual(entry["status"], "reserved")
        # Must not overlap v39c (18000..19999) or UNSEEN numeric reserve 20000..21499.
        self.assertGreater(cli_presets.V39D_SEED_START, 21499)
        for window in cli_presets.V39D_RESERVED_SEED_WINDOWS:
            self.assertTrue(
                cli_presets.V39D_SEED_START > int(window["end"])
                or cli_presets.V39D_SEED_END < int(window["start"]),
                window,
            )
        self.assertEqual(
            cli_presets.validate_v39d_seed_window(22000, 2000, 23999),
            (22000, 2000),
        )
        cli_presets.validate_v39d_seed_ids(["EXIT_TRAIN_22000", "EXIT_TRAIN_23999"])
        for bad in (
            "EXIT_TRAIN_21999",
            "EXIT_TRAIN_24000",
            "EXIT_TRAIN_018000",
            "GOLD_BENCH_0",
            "SEALED_HOLDOUT2_0",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cli_presets.validate_v39d_seed_ids([bad])
        for start, count, max_idx in (
            (18000, 2000, 23999),
            (20000, 2000, 23999),
            (22000, 2000, 22000),
            (22000, 1999, 23999),
            (22000, 2001, 23999),
        ):
            with self.subTest(start=start, count=count, max_idx=max_idx):
                with self.assertRaises(ValueError):
                    cli_presets.validate_v39d_seed_window(start, count, max_idx)

    def test_vsr_config_requires_approved_window_by_default(self) -> None:
        cfg = VSRConfig()
        cfg.validate()
        sub_ok = VSRConfig(
            seeds_start=22000,
            num_seeds=2,
            exit_seed_max_index=23999,
            allow_subwindow=True,
        )
        sub_ok.validate()
        sub_bad = VSRConfig(
            seeds_start=22000,
            num_seeds=2,
            exit_seed_max_index=23999,
            allow_subwindow=False,
        )
        with self.assertRaises(ValueError):
            sub_bad.validate()
        with self.assertRaises(ValueError):
            VSRConfig(
                seeds_start=21999,
                num_seeds=2,
                exit_seed_max_index=23999,
                allow_subwindow=True,
            ).validate()
        with self.assertRaises(ValueError):
            VSRConfig(variance_ante_max=4).validate()
        with self.assertRaises(ValueError):
            VSRConfig(ring_max_ante=4, ring_ante_max=3).validate()

    def test_converge_pass_through_async_and_public_baseline_flags(self) -> None:
        script = REPO / "scripts" / "run_v32a_converge.py"
        spec = importlib.util.spec_from_file_location("conv_vsr_test", script)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        from balatro_fsd.training.segment_runner import build_train_cmd

        args = mod.build_parser().parse_args(
            [
                "--async-prefetch-mode",
                "lag1",
                "--public-baseline-source",
                "collector",
            ]
        )
        with tempfile.TemporaryDirectory() as td:
            seg_spec = mod.build_v32a_segment_spec(
                args,
                seg_num=2,
                lr=1e-4,
                lr_min_frac=0.30,
                segments_dir=Path(td),
            )
            cmd = build_train_cmd(seg_spec, root=REPO)
        self.assertIn("--async-prefetch-mode", cmd)
        self.assertEqual(cmd[cmd.index("--async-prefetch-mode") + 1], "lag1")
        self.assertIn("--public-baseline-source", cmd)
        self.assertEqual(cmd[cmd.index("--public-baseline-source") + 1], "collector")
        default_args = mod.build_parser().parse_args([])
        with tempfile.TemporaryDirectory() as td:
            default_spec = mod.build_v32a_segment_spec(
                default_args,
                seg_num=2,
                lr=1e-4,
                lr_min_frac=0.30,
                segments_dir=Path(td),
            )
            default_cmd = build_train_cmd(default_spec, root=REPO)
        self.assertNotIn("--async-prefetch-mode", default_cmd)
        self.assertNotIn("--public-baseline-source", default_cmd)


class TestRecentAnteRingSelectionAndIdentity(unittest.TestCase):
    @staticmethod
    def _view(ante: int, round_no: int, dollars: int) -> dict:
        return {
            "format": "jackdaw.player_view/1",
            "phase": "shop",
            "game": {"ante": ante, "round": round_no, "dollars": dollars},
        }

    def test_rollback_same_ante_label_selects_newest_unique_snapshot(self) -> None:
        old_a3 = self._view(3, 6, 30)
        new_a3 = self._view(3, 9, 25)
        ring = [self._view(2, 3, 12), old_a3, new_a3]
        selected = _latest_recent_ante_snapshot(ring, 3)
        self.assertIs(selected, new_a3)
        # Older duplicate Ante 3 must not be selected once the rollback snapshot is newest.
        self.assertIsNot(_latest_recent_ante_snapshot(ring, 3), old_a3)
        # Fails closed if the newest entry does not match the expected Ante.
        self.assertIsNone(_latest_recent_ante_snapshot(ring, 2))
        self.assertIsNone(
            _latest_recent_ante_snapshot(ring + [self._view(4, 10, 50)], 3)
        )
        self.assertIsNone(_latest_recent_ante_snapshot([], 3))

    def test_pass1_digest_matches_pass2_snapshot_identity(self) -> None:
        old_a3 = self._view(3, 6, 30)
        new_a3 = self._view(3, 9, 25)
        ring = [self._view(2, 3, 12), old_a3, new_a3]
        pass1_snapshot = _latest_recent_ante_snapshot(ring, 3)
        self.assertIs(pass1_snapshot, new_a3)
        pass1_digest = _ring_snapshot_digest(pass1_snapshot)
        # Canonical digest is stable across JSON key insertion order.
        reordered = {
            "game": {"dollars": 25, "round": 9, "ante": 3},
            "phase": "shop",
            "format": "jackdaw.player_view/1",
        }
        self.assertEqual(_ring_snapshot_digest(reordered), pass1_digest)

        verified = _verify_recent_ante_ring_snapshot(
            ring,
            expected_ante=3,
            expected_digest=pass1_digest,
            direct_view=new_a3,
        )
        self.assertIs(verified, new_a3)

        # Pass2 fails if the direct capture is the stale same-Ante snapshot.
        with self.assertRaisesRegex(ValueError, "differs from direct capture"):
            _verify_recent_ante_ring_snapshot(
                ring,
                expected_ante=3,
                expected_digest=pass1_digest,
                direct_view=old_a3,
            )
        # Pass2 fails if the ring entry does not match the exact pass1 digest even when
        # both refer to the same Ante label.
        with self.assertRaisesRegex(ValueError, "digest differs from pass1"):
            _verify_recent_ante_ring_snapshot(
                ring,
                expected_ante=3,
                expected_digest=_ring_snapshot_digest(old_a3),
                direct_view=new_a3,
            )
        with self.assertRaisesRegex(LookupError, "missing pass1 snapshot digest"):
            _verify_recent_ante_ring_snapshot(
                ring,
                expected_ante=3,
                expected_digest=None,
                direct_view=new_a3,
            )
        with self.assertRaisesRegex(LookupError, "missing latest Ante 3"):
            _verify_recent_ante_ring_snapshot(
                ring + [self._view(4, 10, 50)],
                expected_ante=3,
                expected_digest=pass1_digest,
                direct_view=new_a3,
            )


class TestPureRLVSRAnchorSelection(unittest.TestCase):
    def _record(
        self,
        seed_index: int,
        decision_index: int,
        *,
        ante: int = 1,
        phase: str = "selecting_hand",
        p_win: float = 0.5,
        failure_run: bool = True,
        ring_transition: bool = False,
        ring_digest: str | None = None,
    ) -> VSRDecisionRecord:
        return VSRDecisionRecord(
            seed_id=f"EXIT_TRAIN_{seed_index}",
            seed_index=int(seed_index),
            decision_index=int(decision_index),
            ante=int(ante),
            phase_idx={
                "blind_select": 0,
                "selecting_hand": 1,
                "shop": 3,
                "pack_opening": 4,
            }.get(phase, 1),
            phase=phase,
            p_win=float(p_win),
            outcome_variance=p_win * (1.0 - p_win),
            failure_run=bool(failure_run),
            ring_transition=bool(ring_transition),
            ring_snapshot_digest=ring_digest,
        )

    def test_top_quantile_filters_failure_and_ante_and_uses_deterministic_tiebreak(self) -> None:
        records = [
            self._record(22000, 0, ante=1, p_win=0.50),
            self._record(22000, 1, ante=1, p_win=0.50),
            self._record(22001, 0, ante=2, p_win=0.10),
            self._record(22002, 0, ante=3, p_win=0.45),
            # Excluded: win run, ante 4, invalid p_win.
            self._record(22003, 0, ante=1, p_win=0.50, failure_run=False),
            self._record(22004, 0, ante=4, p_win=0.50),
            self._record(22005, 0, ante=2, p_win=float("nan")),
        ]
        sel = select_vsr_anchors(
            records,
            quantile=0.5,
            failure_only=True,
            variance_ante_min=1,
            variance_ante_max=3,
            max_anchors=2,
            max_anchors_per_seed=1,
            max_variance_anchors=2,
            max_ring_anchors=2,
        )
        self.assertEqual(sel.telemetry["eligible_decision_count"], 4)
        self.assertAlmostEqual(sel.telemetry["tau_q"], 0.24875, places=9)
        # Equal-variance tie broken by (seed_index, decision_index); per-seed cap 1.
        keys = [(a.record.seed_id, a.record.decision_index) for a in sel.anchors]
        self.assertIn(("EXIT_TRAIN_22000", 0), keys)
        self.assertTrue(
            all(a.record.ante in (1, 2, 3) for a in sel.anchors)
        )
        self.assertTrue(all(a.record.failure_run for a in sel.anchors))
        self.assertEqual(sel.anchors[0].selection_rank, 0)
        # Deterministic replay on repeated calls.
        sel2 = select_vsr_anchors(
            records,
            quantile=0.5,
            failure_only=True,
            variance_ante_min=1,
            variance_ante_max=3,
            max_anchors=2,
            max_anchors_per_seed=1,
            max_variance_anchors=2,
            max_ring_anchors=2,
        )
        self.assertEqual(
            [(a.record, a.sources) for a in sel.anchors],
            [(a.record, a.sources) for a in sel2.anchors],
        )

    def test_ring_anchors_are_balanced_across_ante_and_merged_with_variance_source(self) -> None:
        records = []
        for seed in (22000, 22001, 22002):
            for ante in (1, 2, 3):
                p = 0.5 if ante == 1 else 0.3 + 0.01 * (seed - 22000 + ante)
                records.append(
                    self._record(
                        seed,
                        ante * 10,
                        ante=ante,
                        p_win=p,
                        ring_transition=True,
                        ring_digest=f"ring-{seed}-{ante}",
                    )
                )
        # Non-ring decision with highest variance; overlaps seed 22000 ante 1 ring anchor.
        records.append(
            self._record(
                22000,
                10,
                ante=1,
                p_win=0.5,
                ring_transition=True,
                ring_digest="ring-22000-1",
            )
        )
        sel = select_vsr_anchors(
            records,
            quantile=0.5,
            max_anchors=4,
            max_anchors_per_seed=4,
            max_variance_anchors=2,
            max_ring_anchors=4,
            max_ring_per_seed=2,
        )
        source_counts = sel.telemetry["source_counts"]
        self.assertIn(VSR_SOURCE_VARIANCE, source_counts)
        self.assertIn(VSR_SOURCE_RING, source_counts)
        # Every selected ring anchor has a ring snapshot digest and Ante in 1-3.
        for anchor in sel.anchors:
            if VSR_SOURCE_RING in anchor.sources:
                self.assertIsNotNone(anchor.record.ring_snapshot_digest)
                self.assertIn(anchor.record.ante, (1, 2, 3))
        # Ante 1-3 round-robin bucket coverage among ring selected anchors.
        ring_antes = {
            a.record.ante
            for a in sel.anchors
            if VSR_SOURCE_RING in a.sources
        }
        self.assertEqual(ring_antes, {1, 2, 3})
        # Union cap enforced.
        self.assertLessEqual(len(sel.anchors), 4)

    def test_no_eligible_records_returns_empty(self) -> None:
        records = [
            self._record(22000, 0, ante=4, p_win=0.5),
            self._record(22001, 0, ante=1, p_win=0.5, failure_run=False),
        ]
        sel = select_vsr_anchors(records, variance_ante_min=1, variance_ante_max=3)
        self.assertEqual(sel.anchors, [])
        self.assertIsNone(sel.tau_q)
        self.assertEqual(sel.telemetry["selected_count"], 0)


class TestPureRLVSRReplayChunkParity(unittest.TestCase):
    def test_pass2_replay_chunks_include_non_anchor_seeds_from_pass1_chunks(self) -> None:
        lost_rows = [
            {"seed": "EXIT_TRAIN_22005"},
            {"seed": "EXIT_TRAIN_22000"},
            {"seed": "EXIT_TRAIN_22003"},
            {"seed": "EXIT_TRAIN_22001"},
            {"seed": "EXIT_TRAIN_22004"},
            {"seed": "EXIT_TRAIN_22002"},
        ]
        ordered = _ordered_lost_seed_ids(lost_rows, exit_seed_max_index=23999)
        self.assertEqual(
            ordered,
            [f"EXIT_TRAIN_{idx}" for idx in range(22000, 22006)],
        )
        pass1_chunks = _replay_seed_chunks(ordered, 2)
        self.assertEqual(
            pass1_chunks,
            [
                ["EXIT_TRAIN_22000", "EXIT_TRAIN_22001"],
                ["EXIT_TRAIN_22002", "EXIT_TRAIN_22003"],
                ["EXIT_TRAIN_22004", "EXIT_TRAIN_22005"],
            ],
        )
        # Anchors select only seeds 22003 and 22005; chunk 0 has no anchors.
        all_chunks, replay_chunks = _select_pass2_replay_chunks(
            anchor_seeds=["EXIT_TRAIN_22003", "EXIT_TRAIN_22005"],
            pass1_lost_seeds=ordered,
            replay_slots=2,
            exit_seed_max_index=23999,
        )
        self.assertEqual(all_chunks, pass1_chunks)
        self.assertEqual(
            replay_chunks,
            [
                ["EXIT_TRAIN_22002", "EXIT_TRAIN_22003"],
                ["EXIT_TRAIN_22004", "EXIT_TRAIN_22005"],
            ],
        )
        # Non-anchor lost seeds stay in their pass1 chunk for identical batching.
        for chunk in replay_chunks:
            self.assertEqual(len(chunk), 2)
            self.assertEqual(
                chunk, pass1_chunks[ordered.index(chunk[0]) // 2]
            )
        self.assertEqual(
            [seed for chunk in replay_chunks for seed in chunk],
            ["EXIT_TRAIN_22002", "EXIT_TRAIN_22003", "EXIT_TRAIN_22004", "EXIT_TRAIN_22005"],
        )

    def test_pass2_replay_chunk_fallback_and_fail_closed_checks(self) -> None:
        ordered = [f"EXIT_TRAIN_{idx}" for idx in range(22000, 22005)]
        # Fallback (no pass1 seed list) keeps legacy anchor-only chunking.
        all_chunks, replay_chunks = _select_pass2_replay_chunks(
            anchor_seeds=["EXIT_TRAIN_22004", "EXIT_TRAIN_22001"],
            pass1_lost_seeds=None,
            replay_slots=2,
            exit_seed_max_index=23999,
        )
        self.assertEqual(
            all_chunks,
            [["EXIT_TRAIN_22001", "EXIT_TRAIN_22004"]],
        )
        self.assertEqual(replay_chunks, all_chunks)
        # Partial trailing pass1 chunk is replayed only if it holds an anchor.
        all_chunks, replay_chunks = _select_pass2_replay_chunks(
            anchor_seeds=["EXIT_TRAIN_22003"],
            pass1_lost_seeds=ordered,
            replay_slots=2,
            exit_seed_max_index=23999,
        )
        self.assertEqual(
            all_chunks,
            [
                ["EXIT_TRAIN_22000", "EXIT_TRAIN_22001"],
                ["EXIT_TRAIN_22002", "EXIT_TRAIN_22003"],
                ["EXIT_TRAIN_22004"],
            ],
        )
        self.assertEqual(
            replay_chunks,
            [["EXIT_TRAIN_22002", "EXIT_TRAIN_22003"]],
        )
        # Anchor seed missing from pass1 lost list fails closed.
        with self.assertRaisesRegex(
            RuntimeError, "missing from pass1 lost-seed replay list"
        ):
            _select_pass2_replay_chunks(
                anchor_seeds=["EXIT_TRAIN_22999"],
                pass1_lost_seeds=ordered,
                replay_slots=2,
                exit_seed_max_index=23999,
            )
        # Duplicate pass1 replay seeds fail closed instead of distorting chunks.
        with self.assertRaisesRegex(ValueError, "duplicate seed"):
            _select_pass2_replay_chunks(
                anchor_seeds=["EXIT_TRAIN_22000"],
                pass1_lost_seeds=["EXIT_TRAIN_22000", "EXIT_TRAIN_22000"],
                replay_slots=2,
                exit_seed_max_index=23999,
            )
        with self.assertRaisesRegex(ValueError, "duplicate lost seed"):
            _ordered_lost_seed_ids(
                [{"seed": "EXIT_TRAIN_22000"}, {"seed": "EXIT_TRAIN_22000"}],
                exit_seed_max_index=23999,
            )

    @unittest.skipUnless(HAS_NUMPY, "numpy required")
    def test_eval_batch_canonical_order_is_slot_permutation_invariant(self) -> None:
        import balatro_fsd.review.pure_rl_vsr as pure_rl_vsr

        active = ["EXIT_TRAIN_22002", "EXIT_TRAIN_22000", "EXIT_TRAIN_22001"]
        buffers = {
            "global": np.asarray(
                [[22002.0], [22000.0], [22001.0]], dtype=np.float32
            ),
            "play_counts": np.asarray([2, 0, 1], dtype=np.int32),
        }
        seen: dict[str, list[float]] = {}

        def fake_eval_batch(
            model: object,
            *,
            buffers: dict[str, object],
            k: int,
            device: object,
            obs_version: str,
            physics_skip: bool,
            physics_skip_dim: int,
        ) -> tuple[dict[str, object], dict[str, object]]:
            del model, device, obs_version, physics_skip, physics_skip_dim
            g = buffers["global"]  # type: ignore[index]
            counts = buffers["play_counts"]  # type: ignore[index]
            seen["global"] = [float(v) for v in g[:k, 0].tolist()]
            seen["play_counts"] = [int(v) for v in counts[:k].tolist()]
            return (
                {"row_vals": g[:k, 0].copy()},
                {
                    "p_win_prob": np.asarray(g[:k, 0], dtype=np.float64).copy(),
                    "actions": np.asarray(counts[:k]).copy(),
                },
            )

        with mock.patch.object(pure_rl_vsr, "_eval_batch", fake_eval_batch):
            out_batch, decoded, canonical_buffers, row_to_canonical = (
                _eval_batch_canonical(
                    model=object(),
                    buffers=buffers,
                    active=active,
                    device=None,
                    obs_version="v11_zero_drop_p2",
                    physics_skip=False,
                    physics_skip_dim=0,
                )
            )
        self.assertEqual(seen["global"], [22000.0, 22001.0, 22002.0])
        self.assertEqual(seen["play_counts"], [0, 1, 2])
        self.assertEqual(
            canonical_buffers["global"][:3, 0].tolist(),
            [22000.0, 22001.0, 22002.0],
        )
        self.assertEqual(
            canonical_buffers["play_counts"][:3].tolist(), [0, 1, 2]
        )
        self.assertEqual(row_to_canonical.tolist(), [2, 0, 1])
        self.assertEqual(
            decoded["p_win_prob"].tolist(),
            [22002.0, 22000.0, 22001.0],
        )
        self.assertEqual(decoded["actions"].tolist(), [2, 0, 1])
        self.assertEqual(
            out_batch["row_vals"].tolist(),
            [22000.0, 22001.0, 22002.0],
        )
        # Original arena-order buffers are not mutated by canonical staging.
        self.assertEqual(
            buffers["global"][:, 0].tolist(), [22002.0, 22000.0, 22001.0]
        )
        # Already-sorted active rows take the identity fast path.
        active_sorted = [
            "EXIT_TRAIN_22000",
            "EXIT_TRAIN_22001",
            "EXIT_TRAIN_22002",
        ]
        buffers_sorted = {
            "global": np.asarray(
                [[22000.0], [22001.0], [22002.0]], dtype=np.float32
            ),
            "play_counts": np.asarray([0, 1, 2], dtype=np.int32),
        }
        with mock.patch.object(pure_rl_vsr, "_eval_batch", fake_eval_batch):
            _out_sorted, decoded_sorted, canonical_sorted, inv_sorted = (
                _eval_batch_canonical(
                    model=object(),
                    buffers=buffers_sorted,
                    active=active_sorted,
                    device=None,
                    obs_version="v11_zero_drop_p2",
                    physics_skip=False,
                    physics_skip_dim=0,
                )
            )
        self.assertIs(canonical_sorted, buffers_sorted)
        self.assertEqual(inv_sorted.tolist(), [0, 1, 2])
        self.assertEqual(
            decoded_sorted["p_win_prob"].tolist(), [22000.0, 22001.0, 22002.0]
        )


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestPureRLVSRauditGate(unittest.TestCase):
    def _valid_kwargs(self) -> dict:
        return {
            "selection_policy": VSR_SELECTION_POLICY,
            "categories": ["selecting_hand", "selecting_hand"],
            "anchor_ante": np.asarray([1, 3], dtype=np.int16),
            "anchor_pwin": np.asarray([0.4, 0.5], dtype=np.float32),
            "anchor_outcome_variance": np.asarray([0.24, 0.25], dtype=np.float32),
            "anchor_source_variance": np.asarray([1, 0], dtype=np.uint8),
            "anchor_source_ring": np.asarray([0, 1], dtype=np.uint8),
            "anchor_failure_run": np.asarray([1, 1], dtype=np.uint8),
            "anchor_selection_rank": np.asarray([0, 1], dtype=np.int32),
            "anchor_public_digest": ["pub0", "pub1"],
            "anchor_snapshot_digest": ["snap0", "snap1"],
            "anchor_world_seed_digest": ["world0", "world1"],
            "gate_tie_break_applied": np.asarray([0, 0], dtype=np.uint8),
            "accepted": np.asarray([0, 1], dtype=np.int64),
            "gate_selected_index": np.asarray([-1, 1], dtype=np.int32),
            "candidate_confirmed": np.asarray(
                [[0, 0], [0, 1]], dtype=np.uint8
            ),
            "candidate_count": np.asarray([2, 2], dtype=np.int32),
            "public_state_only": 1,
            "strategy_heuristics": 0,
            "human_categories": 0,
        }

    def test_valid_vsr_metadata_passes_and_violations_fail_closed(self) -> None:
        check, failures = audit_vsr_selection(**self._valid_kwargs())
        self.assertTrue(check["available"])
        self.assertEqual(failures, [])
        self.assertEqual(check["source_counts"], {"variance": 1, "ring": 1})
        mutations = [
            (
                "categories",
                ["combat_panic_sell", "selecting_hand"],
                "vsr_human_category_detected",
            ),
            (
                "anchor_ante",
                np.asarray([4, 3], dtype=np.int16),
                "vsr_anchor_ante_out_of_range",
            ),
            (
                "anchor_outcome_variance",
                np.asarray([0.2, 0.25], dtype=np.float32),
                "vsr_anchor_variance_mismatch",
            ),
            (
                "gate_tie_break_applied",
                np.asarray([0, 1], dtype=np.uint8),
                "vsr_tie_break_applied",
            ),
            ("public_state_only", 0, "vsr_public_state_only_false"),
            ("strategy_heuristics", 1, "vsr_strategy_heuristics_enabled"),
            ("human_categories", 1, "vsr_human_categories_enabled"),
            (
                "candidate_confirmed",
                np.asarray([[0, 0], [0, 0]], dtype=np.uint8),
                "vsr_accepted_candidate_not_confirmed",
            ),
            (
                "anchor_failure_run",
                np.asarray([1, 0], dtype=np.uint8),
                "vsr_anchor_not_failure_run",
            ),
            (
                "anchor_source_variance",
                np.asarray([], dtype=np.uint8),
                "vsr_metadata_row_mismatch",
            ),
        ]
        for key, bad_value, code in mutations:
            with self.subTest(key=key):
                kwargs = self._valid_kwargs()
                kwargs[key] = bad_value
                _check, mut_failures = audit_vsr_selection(**kwargs)
                self.assertIn(code, [f["code"] for f in mut_failures])

    def test_extra_npz_arrays_align_with_reviews(self) -> None:
        class _DummyReview:
            def __init__(self, meta: dict) -> None:
                self.meta = meta
                self.orig_mean_pwin = 0.4

        selection = AnchorSelection(
            anchors=[],
            tau_q=0.25,
            telemetry={},
        )
        reviews = [
            _DummyReview(
                {
                    "anchor_sources": [VSR_SOURCE_VARIANCE],
                    "anchor_ante": 1,
                    "anchor_pwin": 0.4,
                    "anchor_outcome_variance": 0.24,
                    "anchor_selection_rank": 0,
                    "anchor_failure_run": True,
                    "anchor_public_digest": "pub",
                    "anchor_snapshot_digest": "snap",
                    "anchor_ring_snapshot_digest": None,
                    "anchor_world_seed_digest": "world",
                    "anchor_world_seed_count": 4,
                }
            ),
            _DummyReview(
                {
                    "anchor_sources": [VSR_SOURCE_RING],
                    "anchor_ante": 2,
                    "anchor_pwin": 0.5,
                    "anchor_outcome_variance": 0.25,
                    "anchor_selection_rank": 1,
                    "anchor_failure_run": True,
                    "anchor_public_digest": "pub2",
                    "anchor_snapshot_digest": "snap2",
                    "anchor_ring_snapshot_digest": "ring",
                    "anchor_world_seed_digest": "world2",
                    "anchor_world_seed_count": 4,
                }
            ),
        ]
        cfg = VSRConfig()
        arrays = build_vsr_extra_npz_arrays(
            reviews,  # type: ignore[arg-type]
            selection=selection,
            cfg=cfg,
        )
        self.assertEqual(str(arrays["selection_policy"]), VSR_SELECTION_POLICY)
        self.assertEqual(arrays["anchor_ante"].tolist(), [1, 2])
        self.assertEqual(arrays["anchor_source_variance"].tolist(), [1, 0])
        self.assertEqual(arrays["anchor_source_ring"].tolist(), [0, 1])
        self.assertEqual(arrays["anchor_selection_rank"].tolist(), [0, 1])


@unittest.skipUnless(
    HAS_TORCH and HAS_NUMPY and importlib.util.find_spec("balatro_fsd._native") is not None,
    "torch+numpy+native extension required",
)
class TestPureRLVSREndToEndSmoke(unittest.TestCase):
    def _tiny_checkpoint(self, path: Path) -> Path:
        from tests.unit.test_v38_postgame_review import _make_tiny_checkpoint

        return _make_tiny_checkpoint(path)

    def test_run_pure_rl_vsr_smoke_dataset_audit_and_loader_compat(self) -> None:
        from balatro_fsd.review.exit_dataset_audit import audit_exit_dataset
        from balatro_fsd.review.postgame_review import load_exit_dataset
        from balatro_fsd.review.pure_rl_vsr import run_pure_rl_vsr
        from balatro_fsd.training.exit_distill import ExitDistillationDataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = self._tiny_checkpoint(tmp / "tiny.pt")
            out_dataset = tmp / "vsr.jsonl"
            out_report = tmp / "vsr_report.json"
            cfg = VSRConfig(
                seeds_start=22000,
                num_seeds=2,
                exit_seed_max_index=23999,
                allow_subwindow=True,
                device="cpu",
                use_ema=False,
                max_steps=400,
                n_slots=1,
                n_threads=1,
                torch_threads=1,
                replay_slots=1,
                pool_slots=64,
                pool_subpools=1,
                rayon_threads=1,
                candidates_m=2,
                rollouts_k=4,
                max_anchors=2,
                max_anchors_per_seed=2,
                max_variance_anchors=2,
                max_ring_anchors=2,
                max_ring_per_seed=2,
            )
            timing: dict[str, float] = {}
            metrics: dict[str, float] = {}
            report = run_pure_rl_vsr(
                config=cfg,
                checkpoint=ckpt,
                out_dataset=out_dataset,
                out_report=out_report,
                timing_out=timing,
                metrics_out=metrics,
            )
            self.assertEqual(report["schema"], "v39d_pure_rl_vsr_report_v1")
            self.assertTrue(report["public_state_only"])
            self.assertFalse(report["strategy_heuristics"])
            self.assertFalse(report["human_categories"])
            self.assertFalse(report["gate_tie_break_enabled"])
            self.assertEqual(report["selection_policy"], VSR_SELECTION_POLICY)
            self.assertTrue(out_report.exists())
            self.assertTrue(out_dataset.exists())
            self.assertTrue(out_dataset.with_suffix(".npz").exists())
            loaded = load_exit_dataset(out_dataset)
            records = loaded["records"]
            arrays = loaded["arrays"]
            self.assertGreaterEqual(len(records), 1)
            self.assertEqual(str(arrays["selection_policy"]), VSR_SELECTION_POLICY)
            for rec in records:
                self.assertEqual(rec["schema"], "v38_exit_review_v1")
                self.assertEqual(rec["selection_policy"], VSR_SELECTION_POLICY)
                self.assertIn(
                    rec["category"],
                    (
                        "blind_select",
                        "selecting_hand",
                        "shop",
                        "pack_opening",
                        "round_eval",
                    ),
                )
                self.assertIn(rec["review_meta"]["anchor_ante"], (1, 2, 3))
                self.assertIsNone((rec.get("paired_gate") or {}).get("tie_break"))
                # Paired CRN: every candidate in a row shares identical world seed IDs.
                seed_lists = [
                    tuple(c["rollout_seed_ids"]) for c in rec["candidates"]
                ]
                self.assertEqual(len(set(seed_lists)), 1)
                self.assertNotIn(rec["seed_id"], seed_lists[0])
            self.assertEqual(int(np.sum(arrays["human_categories"])), 0)
            self.assertEqual(int(np.sum(arrays["gate_tie_break_enabled"])), 0)
            # Audit gate passes without failures (legacy collapse warnings may exist).
            audit = audit_exit_dataset(out_dataset, exit_seed_max_index=23999)
            self.assertEqual(audit["failures"], [], audit["failures"])
            self.assertTrue(audit["checks"]["vsr_selection"]["available"])
            self.assertEqual(
                int(np.sum(arrays["anchor_ante"] < 1))
                + int(np.sum(arrays["anchor_ante"] > 3)),
                0,
            )
            # JSONL-only audit path also applies VSR gate (copy JSONL without NPZ).
            jsonl_only_dir = tmp / "jsonl_only"
            jsonl_only_dir.mkdir()
            jsonl_only = jsonl_only_dir / "vsr.jsonl"
            jsonl_only.write_text(out_dataset.read_text(encoding="utf-8"), encoding="utf-8")
            audit_jsonl = audit_exit_dataset(jsonl_only, exit_seed_max_index=23999)
            self.assertEqual(audit_jsonl["failures"], [], audit_jsonl["failures"])
            self.assertTrue(audit_jsonl["checks"]["vsr_selection"]["available"])
            # Existing ExIt loader compatibility (GISE arrays / categories / tie-break columns).
            ds = ExitDistillationDataset(out_dataset, exit_seed_max_index=23999)
            self.assertEqual(ds.size, len(records))
            self.assertTrue(ds.has_gise_candidates)
            self.assertIsNotNone(ds.candidate_final_score_ratio)
            self.assertIsNotNone(ds.candidate_clear_rate)
            self.assertIsNotNone(ds.candidate_paired_delta_pwin)
            self.assertTrue(ds.categories)
            for cat in ds.categories:
                self.assertIn(
                    str(cat),
                    (
                        "blind_select",
                        "selecting_hand",
                        "shop",
                        "pack_opening",
                        "round_eval",
                    ),
                )
            from balatro_fsd.review.postgame_review import load_review_model

            model, _cfg, *_rest = load_review_model(
                ckpt, use_ema=False, device="cpu"
            )
            batch = ds.sample_batch(
                1,
                device=torch.device("cpu"),
                rng=np.random.default_rng(0),
                model=model,
            )
            self.assertEqual(len(batch["candidate_mean_pwin"].shape), 2)
            self.assertIn("candidate_final_score_ratio", batch)
            self.assertIn("candidate_paired_delta_pwin", batch)
            self.assertEqual(len(batch["categories"]), 1)

    def test_cli_smoke_emits_effective_config_and_rejects_out_of_window(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = self._tiny_checkpoint(tmp / "tiny.pt")
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
            env["CUDA_VISIBLE_DEVICES"] = ""
            cfg_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "scripts" / "review_pure_rl.py"),
                    "--checkpoint",
                    str(ckpt),
                    "--smoke",
                    "--print-effective-config",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(cfg_proc.returncode, 0, cfg_proc.stderr)
            payload = json.loads(cfg_proc.stdout)
            self.assertEqual(payload["seeds_start"], 22000)
            self.assertEqual(payload["exit_seed_max_index"], 23999)
            self.assertFalse(payload["allow_subwindow"])
            # Non-smoke full-window validation rejects non-approved windows.
            bad_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "scripts" / "review_pure_rl.py"),
                    "--checkpoint",
                    str(ckpt),
                    "--seeds-start",
                    "18000",
                    "--num-seeds",
                    "2000",
                    "--exit-seed-max-index",
                    "23999",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(bad_proc.returncode, 2)
            self.assertIn("v39d", bad_proc.stderr)
