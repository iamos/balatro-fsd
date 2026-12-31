"""Regression tests for fail-fast zero-trust artifact/file loader boundaries."""

from __future__ import annotations

import contextlib
import gzip
import importlib.util
import io
import json
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import torch
    HAS_TORCH_NUMPY = True
except ImportError:  # pragma: no cover - lightweight python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH_NUMPY = False

try:
    import numpy as _np_check  # noqa: F401
    HAS_NUMPY = True
except ImportError:  # pragma: no cover
    HAS_NUMPY = False

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_zt_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _UnsafePicklePayload:
    def __init__(self, marker: str = "unsafe") -> None:
        self.marker = marker


def _tiny_config() -> dict[str, Any]:
    return {
        "d_model": 64,
        "nhead": 2,
        "num_layers": 1,
        "dim_feedforward": 128,
        "dropout": 0.0,
        "policy_head_mode": "phase_multi",
        "obs_version": "v8_physics",
    }


@unittest.skipUnless(HAS_TORCH_NUMPY, "torch+numpy required")
class TestCheckpointLoaderBoundary(unittest.TestCase):
    def _model(self):
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        torch.manual_seed(3)
        return BalatroEntityTokenTransformer(
            **model_kwargs_from_config(_tiny_config())
        )

    def _write_payload(
        self,
        path: Path,
        *,
        cfg: Any = None,
        state_dict: Any = None,
        stats: Any = None,
        online_state: Any = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        model = self._model()
        payload: dict[str, Any] = {
            "config": _tiny_config() if cfg is None else cfg,
            "state_dict": model.state_dict() if state_dict is None else state_dict,
            "stats": {} if stats is None else stats,
            "online_state": {} if online_state is None else online_state,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)
        return path

    def test_valid_checkpoint_roundtrip_and_stats_preserved(self) -> None:
        from balatro_fsd.training.checkpoint import (
            load_token_checkpoint,
            save_token_checkpoint,
            weights_hash,
        )

        model = self._model()
        cfg = _tiny_config()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "valid.pt"
            save_token_checkpoint(
                path,
                model,
                cfg,
                {"distill": {"value_mean": 0.25, "value_std": 0.5}},
                {"ppo_cycle": 4},
            )
            before = weights_hash(model)
            loaded, loaded_cfg, stats, vm, vs, online = load_token_checkpoint(
                path, device="cpu"
            )
            self.assertEqual(weights_hash(loaded), before)
            self.assertEqual(loaded_cfg["d_model"], 64)
            self.assertEqual(stats["distill"]["value_mean"], 0.25)
            self.assertAlmostEqual(vm, 0.25, places=12)
            self.assertAlmostEqual(vs, 0.5, places=12)
            self.assertEqual(online["ppo_cycle"], 4)

    def test_config_schema_types_and_ranges_fail_fast(self) -> None:
        from balatro_fsd.training.checkpoint import (
            CheckpointFormatError,
            load_token_checkpoint,
        )

        bad_cfgs: list[tuple[str, dict[str, Any]]] = [
            ("use_physics_skip", {"use_physics_skip": "false"}),
            ("nhead", {"nhead": 0}),
            ("nhead", {"nhead": "2"}),
            ("d_model", {"d_model": -64}),
            ("d_model", {"d_model": 65}),
            ("value_v_min", {"value_v_min": float("nan")}),
            ("critic_vmax", {"critic_vmax": float("inf")}),
            ("dropout", {"dropout": float("nan")}),
            ("play_score_prior_init", {"play_score_prior_init": -1.0}),
            ("physics_skip_dim", {"physics_skip_dim": 65}),
            ("critic_mode", {"critic_mode": "bogus"}),
            ("policy_head_mode", {"policy_head_mode": "bogus"}),
            ("group_dims", {"group_dims": "bad", "group_max_slots": {}}),
        ]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model = self._model()
            for idx, (needle, patch) in enumerate(bad_cfgs):
                cfg = {**_tiny_config(), **patch}
                path = tmp / f"bad_{idx}.pt"
                torch.save(
                    {
                        "config": cfg,
                        "state_dict": model.state_dict(),
                        "stats": {},
                        "online_state": {},
                    },
                    path,
                )
                with self.subTest(needle=needle, patch=patch):
                    with self.assertRaisesRegex(
                        (CheckpointFormatError, ValueError), needle
                    ):
                        load_token_checkpoint(path, device="cpu")

    def test_top_level_mapping_and_state_dict_validation(self) -> None:
        from balatro_fsd.training.checkpoint import (
            CheckpointFormatError,
            load_token_checkpoint,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model = self._model()
            cases = {
                "top_list": [1, 2, 3],
                "cfg_list": {"config": [1], "state_dict": model.state_dict()},
                "cfg_missing": {"state_dict": model.state_dict()},
                "sd_nonmapping": {
                    "config": _tiny_config(),
                    "state_dict": ["not", "a", "dict"],
                },
                "sd_nontensor": {
                    "config": _tiny_config(),
                    "state_dict": {"w": [1.0, 2.0]},
                },
                "sd_missing": {"config": _tiny_config()},
            }
            for name, payload in cases.items():
                path = tmp / f"{name}.pt"
                torch.save(payload, path)
                with self.subTest(case=name):
                    with self.assertRaises((CheckpointFormatError, ValueError)):
                        load_token_checkpoint(path, device="cpu")
            ema_missing = tmp / "ema_missing.pt"
            torch.save(
                {
                    "config": _tiny_config(),
                    "state_dict": model.state_dict(),
                    "stats": {},
                    "online_state": {},
                },
                ema_missing,
            )
            with self.assertRaisesRegex(ValueError, "ema_state_dict"):
                load_token_checkpoint(ema_missing, device="cpu", use_ema=True)

    def test_nonfinite_weights_rejected(self) -> None:
        from balatro_fsd.training.checkpoint import (
            CheckpointFormatError,
            load_token_checkpoint,
        )

        model = self._model()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for bad_value, label in ((float("nan"), "nan"), (float("inf"), "inf")):
                sd = dict(model.state_dict())
                first_key = next(iter(sd))
                bad = sd[first_key].clone()
                bad.reshape(-1)[0] = bad_value
                sd[first_key] = bad
                path = self._write_payload(tmp / f"bad_{label}.pt", state_dict=sd)
                with self.subTest(label=label):
                    with self.assertRaisesRegex(
                        (CheckpointFormatError, ValueError), first_key
                    ):
                        load_token_checkpoint(path, device="cpu")

    def test_stats_distill_validation_fails_fast(self) -> None:
        from balatro_fsd.training.checkpoint import (
            CheckpointFormatError,
            load_token_checkpoint,
        )

        bad_stats: list[Any] = [
            ["not", "mapping"],
            {"distill": ["not", "mapping"]},
            {"distill": {"value_mean": float("nan"), "value_std": 1.0}},
            {"distill": {"value_mean": float("inf"), "value_std": 1.0}},
            {"distill": {"value_mean": "0.2", "value_std": 1.0}},
            {"distill": {"value_mean": 0.0, "value_std": 0.0}},
            {"distill": {"value_mean": 0.0, "value_std": -1.0}},
            {"distill": {"value_mean": 0.0, "value_std": float("nan")}},
            {"distill": {"value_mean": 0.0, "value_std": float("inf")}},
        ]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for idx, stats in enumerate(bad_stats):
                path = self._write_payload(tmp / f"stats_{idx}.pt", stats=stats)
                with self.subTest(idx=idx):
                    with self.assertRaises((CheckpointFormatError, ValueError)):
                        load_token_checkpoint(path, device="cpu")
            default_path = self._write_payload(tmp / "defaults.pt")
            _, _, _, vm, vs, _ = load_token_checkpoint(default_path, device="cpu")
            self.assertEqual((vm, vs), (0.0, 1.0))

    def test_unsafe_pickle_rejected_by_weights_only_load(self) -> None:
        from balatro_fsd.training.checkpoint import (
            CheckpointFormatError,
            load_token_checkpoint,
        )

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "unsafe.pt"
            torch.save({"config": _tiny_config(), "evil": _UnsafePicklePayload()}, path)
            with self.assertRaises((CheckpointFormatError, ValueError)):
                load_token_checkpoint(path, device="cpu")

    def test_restore_rng_state_strict_and_warning_policies(self) -> None:
        from balatro_fsd.training.checkpoint import (
            CheckpointFormatError,
            capture_rng_state,
            restore_rng_state,
        )

        self.assertFalse(restore_rng_state(None))
        self.assertTrue(restore_rng_state(capture_rng_state()))
        for bad in (
            ["not", "mapping"],
            {"python": ["bad", "state"]},
            {"numpy": {"keys": "bad"}},
            {"torch_cpu": "not-a-tensor"},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(CheckpointFormatError):
                    restore_rng_state(bad)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    restored = restore_rng_state(bad, strict=False)
                self.assertFalse(restored)
                self.assertTrue(
                    any(issubclass(w.category, RuntimeWarning) for w in caught)
                )


@unittest.skipUnless(HAS_TORCH_NUMPY, "torch+numpy required")
class TestExitDistillLoaderBoundary(unittest.TestCase):
    def _base_npz(self, path: Path, *, n: int = 2) -> Path:
        from tests.unit.test_v38a_exit_training import _write_synthetic_exit_npz

        _write_synthetic_exit_npz(path, n=n, seed_prefix="EXIT_TRAIN_")
        return path

    def _mutate(self, path: Path, fn) -> Path:
        with np.load(path, allow_pickle=False) as payload:
            data = {k: payload[k] for k in payload.files}
        fn(data)
        np.savez_compressed(path, **data)
        return path

    def test_valid_dataset_roundtrip(self) -> None:
        from balatro_fsd.training.exit_distill import ExitDistillationDataset

        with tempfile.TemporaryDirectory() as td:
            path = self._base_npz(Path(td) / "ok.npz")
            ds = ExitDistillationDataset(path)
            self.assertEqual(ds.size, 2)
            self.assertEqual(ds.seed_ids, ["EXIT_TRAIN_0", "EXIT_TRAIN_1"])
            self.assertEqual(ds.cat_ids.shape[1:], (48, 7))

    def test_corrupt_npz_fails_with_file_context(self) -> None:
        from balatro_fsd.training.exit_distill import ExitDistillationDataset

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "corrupt.npz"
            path.write_bytes(b"not a zip/npz payload")
            with self.assertRaisesRegex(ValueError, "corrupt.npz"):
                ExitDistillationDataset(path)

    def test_n_records_presence_type_and_shape_validation(self) -> None:
        from balatro_fsd.training.exit_distill import ExitDistillationDataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            missing = self._base_npz(tmp / "missing_n.npz")
            self._mutate(missing, lambda d: d.pop("n_records"))
            with self.assertRaisesRegex(ValueError, "n_records"):
                ExitDistillationDataset(missing)
            empty = self._base_npz(tmp / "empty_n.npz")
            self._mutate(
                empty, lambda d: d.__setitem__("n_records", np.asarray([], dtype=np.int64))
            )
            with self.assertRaisesRegex(ValueError, "n_records"):
                ExitDistillationDataset(empty)
            float_n = self._base_npz(tmp / "float_n.npz")
            self._mutate(
                float_n, lambda d: d.__setitem__("n_records", np.asarray(2.0))
            )
            with self.assertRaisesRegex(ValueError, "n_records"):
                ExitDistillationDataset(float_n)
            mismatch = self._base_npz(tmp / "rows.npz")
            self._mutate(
                mismatch,
                lambda d: d.__setitem__(
                    "global_obs", np.zeros((1, 211), dtype=np.float32)
                ),
            )
            with self.assertRaisesRegex(ValueError, "global_obs"):
                ExitDistillationDataset(mismatch)

    def test_required_keys_shapes_and_dtypes_fail_fast(self) -> None:
        from balatro_fsd.training.exit_distill import ExitDistillationDataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            missing = self._base_npz(tmp / "missing_key.npz")
            self._mutate(missing, lambda d: d.pop("play_feats"))
            with self.assertRaisesRegex(ValueError, "play_feats"):
                ExitDistillationDataset(missing)
            bad_cat = self._base_npz(tmp / "bad_cat.npz")
            self._mutate(
                bad_cat,
                lambda d: d.__setitem__(
                    "cat_ids", np.zeros((2, 48, 6), dtype=np.int64)
                ),
            )
            with self.assertRaisesRegex(ValueError, "cat_ids"):
                ExitDistillationDataset(bad_cat)
            bad_ent = self._base_npz(tmp / "bad_entity.npz")
            self._mutate(
                bad_ent,
                lambda d: d.__setitem__(
                    "entity_mask", np.zeros((2, 16), dtype=np.uint64)
                ),
            )
            with self.assertRaisesRegex(ValueError, "entity_mask"):
                ExitDistillationDataset(bad_ent)
            bad_feat_shape = self._base_npz(tmp / "bad_feat_shape.npz")
            self._mutate(
                bad_feat_shape,
                lambda d: d.__setitem__(
                    "play_feats", np.zeros((2, 256, 9), dtype=np.float32)
                ),
            )
            with self.assertRaisesRegex(ValueError, "play_feats"):
                ExitDistillationDataset(bad_feat_shape)
            bad_dtype = self._base_npz(tmp / "bad_dtype.npz")
            self._mutate(
                bad_dtype,
                lambda d: d.__setitem__(
                    "global_obs", np.zeros((2, 211), dtype=np.int64)
                ),
            )
            with self.assertRaisesRegex(ValueError, "global_obs"):
                ExitDistillationDataset(bad_dtype)
            bad_seed_dtype = self._base_npz(tmp / "bad_seed_dtype.npz")
            self._mutate(
                bad_seed_dtype,
                lambda d: d.__setitem__("seed_ids", np.asarray([1, 2], dtype=np.int64)),
            )
            with self.assertRaisesRegex(ValueError, "seed_ids"):
                ExitDistillationDataset(bad_seed_dtype)

    def test_nonfinite_float_arrays_rejected_with_row_context(self) -> None:
        from balatro_fsd.training.exit_distill import ExitDistillationDataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for key, idx, value in (
                ("global_obs", (1, 0), float("nan")),
                ("group_obs", (0, 5), float("inf")),
                ("physics_summary", (1, 2), float("nan")),
                ("play_feats", (0, 3, 1), float("inf")),
                ("disc_feats", (1, 0, 0), float("nan")),
            ):
                path = self._base_npz(tmp / f"bad_{key}.npz")
                with np.load(path, allow_pickle=False) as payload:
                    data = {k: payload[k].copy() for k in payload.files}
                data[key][idx] = value
                np.savez_compressed(path, **data)
                with self.subTest(key=key):
                    with self.assertRaisesRegex(
                        ValueError, f"{key}.*row\\(s\\) \\[{idx[0]}\\]"
                    ):
                        ExitDistillationDataset(path)

    def test_gise_partial_keys_and_optional_validation(self) -> None:
        from balatro_fsd.training.exit_distill import ExitDistillationDataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            partial = self._base_npz(tmp / "partial_gise.npz")
            self._mutate(
                partial,
                lambda d: d.update(
                    {
                        "candidate_action_types": np.zeros((2, 2), dtype=np.uint8),
                        "candidate_count": np.ones((2,), dtype=np.int32),
                    }
                ),
            )
            with self.assertRaisesRegex(ValueError, "missing keys"):
                ExitDistillationDataset(partial)

            base_gise = self._base_npz(tmp / "base_gise.npz")
            self._mutate(base_gise, self._add_gise_arrays)
            ds = ExitDistillationDataset(base_gise)
            self.assertTrue(ds.has_gise_candidates)
            self.assertEqual(int(ds.candidate_count[0]), 1)
            self.assertTrue(np.isnan(ds.candidate_prior_logp[0, 1]))

            active_nan = self._base_npz(tmp / "active_nan.npz")
            self._mutate(active_nan, self._add_gise_arrays)
            self._mutate(
                active_nan,
                lambda d: d["candidate_prior_logp"].__setitem__((0, 0), np.nan),
            )
            with self.assertRaisesRegex(ValueError, "candidate_prior_logp"):
                ExitDistillationDataset(active_nan)

            bad_opt = self._base_npz(tmp / "bad_opt.npz")
            self._mutate(bad_opt, self._add_gise_arrays)
            self._mutate(
                bad_opt,
                lambda d: d.__setitem__(
                    "candidate_final_score_ratio",
                    np.zeros((2, 3), dtype=np.float32),
                ),
            )
            with self.assertRaisesRegex(ValueError, "candidate_final_score_ratio"):
                ExitDistillationDataset(bad_opt)

            inf_mean = self._base_npz(tmp / "inf_mean.npz")
            self._mutate(inf_mean, self._add_gise_arrays)
            self._mutate(
                inf_mean,
                lambda d: d["candidate_mean_pwin"].__setitem__((1, 0), np.inf),
            )
            with self.assertRaisesRegex(ValueError, "candidate_mean_pwin"):
                ExitDistillationDataset(inf_mean)

            bad_count = self._base_npz(tmp / "bad_count.npz")
            self._mutate(bad_count, self._add_gise_arrays)
            self._mutate(
                bad_count,
                lambda d: d["candidate_count"].__setitem__(0, 3),
            )
            with self.assertRaisesRegex(ValueError, "candidate_count"):
                ExitDistillationDataset(bad_count)

    @staticmethod
    def _add_gise_arrays(data: dict[str, Any]) -> None:
        n, m = 2, 2
        data.update(
            {
                "candidate_action_types": np.asarray(
                    [[3, 0], [4, 0]], dtype=np.uint8
                ),
                "candidate_entity_slots": np.zeros((n, m), dtype=np.uint8),
                "candidate_card_masks": np.asarray(
                    [[1, 0], [1, 0]], dtype=np.uint32
                ),
                "candidate_target_masks": np.zeros((n, m), dtype=np.uint32),
                "candidate_mean_pwin": np.asarray(
                    [[0.2, 0.0], [0.3, 0.0]], dtype=np.float32
                ),
                "candidate_se_pwin": np.asarray(
                    [[0.05, 0.0], [0.06, 0.0]], dtype=np.float32
                ),
                "candidate_prior_logp": np.asarray(
                    [[-0.5, np.nan], [-0.6, np.nan]], dtype=np.float32
                ),
                "candidate_valid_mask": np.asarray(
                    [[1, 0], [1, 0]], dtype=np.uint8
                ),
                "candidate_count": np.asarray([1, 1], dtype=np.int32),
                "is_accepted": np.asarray([1, 0], dtype=np.uint8),
                "best_z_score": np.asarray([2.0, 1.0], dtype=np.float32),
            }
        )


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestExitDatasetAuditBoundary(unittest.TestCase):
    def _write_dataset(self, path: Path, n: int = 8) -> Path:
        payload: dict[str, Any] = {
            "schema": np.asarray("v38_exit_review_dataset_v1"),
            "n_records": np.asarray(n, dtype=np.int64),
            "seed_ids": np.asarray([f"EXIT_TRAIN_{i}" for i in range(n)], dtype=str),
            "phases": np.asarray(["selecting_hand"] * n, dtype=str),
            "categories": np.asarray(["boss_blunder"] * n, dtype=str),
            "orig_action_type": np.full((n,), 3, dtype=np.uint8),
            "best_action_type": np.full((n,), 3, dtype=np.uint8),
            "accepted": np.ones((n,), dtype=np.uint8),
            "is_accepted": np.ones((n,), dtype=np.uint8),
            "delta_pwin": np.full((n,), 0.05, dtype=np.float64),
            "z_score": np.full((n,), 2.0, dtype=np.float64),
            "orig_se_pwin": np.full((n,), 0.01, dtype=np.float64),
            "best_se_pwin": np.full((n,), 0.02, dtype=np.float64),
            "global_obs": np.zeros((n, 4), dtype=np.float32),
            "candidate_count": np.full((n,), 2, dtype=np.int32),
            "candidate_action_types": np.tile(
                np.asarray([3, 4], dtype=np.uint8), (n, 1)
            ),
            "candidate_valid_mask": np.ones((n, 2), dtype=np.uint8),
            "candidate_prior_logp": np.tile(
                np.asarray([-0.4, -0.9], dtype=np.float32), (n, 1)
            ),
            "candidate_se_pwin": np.tile(
                np.asarray([0.01, 0.02], dtype=np.float32), (n, 1)
            ),
            "candidate_aborted_frac": np.zeros((n, 2), dtype=np.float32),
            "pool_guard_overrides": np.asarray(0.0, dtype=np.float64),
        }
        np.savez_compressed(path, **payload)
        return path

    def test_corrupt_npz_and_truncated_npy_rejected_with_context(self) -> None:
        from balatro_fsd.review.exit_dataset_audit import audit_exit_dataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            corrupt = tmp / "corrupt.npz"
            corrupt.write_bytes(b"PK\x03\x04broken")
            with self.assertRaisesRegex(ValueError, "corrupt.npz"):
                audit_exit_dataset(corrupt)
            truncated = tmp / "truncated.npz"
            with zipfile.ZipFile(truncated, "w") as zf:
                zf.writestr("n_records.npy", b"\x93NUMPY truncated")
            with self.assertRaisesRegex(ValueError, "truncated.npz"):
                audit_exit_dataset(truncated)

    def test_jsonl_bad_and_non_object_lines_fail_with_line_context(self) -> None:
        from balatro_fsd.review.exit_dataset_audit import audit_exit_dataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bad_json = tmp / "bad.jsonl"
            bad_json.write_text('{"phase": "shop"}\n{not valid json\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"bad\.jsonl:2"):
                audit_exit_dataset(bad_json)
            non_dict = tmp / "nondict.jsonl"
            non_dict.write_text('[1, 2, 3]\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"nondict\.jsonl:1"):
                audit_exit_dataset(non_dict)
            bad_utf8 = tmp / "bad_utf8.jsonl"
            bad_utf8.write_bytes(b"\xff\xfe\n")
            with self.assertRaisesRegex(ValueError, "bad_utf8.jsonl"):
                audit_exit_dataset(bad_utf8)

    def test_empty_n_records_reports_explicit_failure(self) -> None:
        from balatro_fsd.review.exit_dataset_audit import audit_exit_dataset

        with tempfile.TemporaryDirectory() as td:
            path = self._write_dataset(Path(td) / "empty_n.npz")
            with np.load(path, allow_pickle=False) as payload:
                data = {k: payload[k] for k in payload.files}
            data["n_records"] = np.asarray([], dtype=np.int64)
            np.savez_compressed(path, **data)
            report = audit_exit_dataset(path)
            self.assertEqual(report["status"], "FAIL")
            codes = [f["code"] for f in report["failures"]]
            self.assertIn("invalid_n_records", codes)

    def test_large_scale_non_object_report_fails_closed(self) -> None:
        from balatro_fsd.review.exit_dataset_audit import audit_exit_dataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for name, content in (
                ("nondict", "[]"),
                ("string", '"not an object"'),
            ):
                path = self._write_dataset(tmp / f"large_{name}.npz", n=1000)
                path.with_suffix(".review_report.json").write_text(
                    content, encoding="utf-8"
                )
                report = audit_exit_dataset(path)
                self.assertEqual(report["status"], "FAIL", report)
                self.assertIn(
                    "balanced_extraction_report_unavailable",
                    [f["code"] for f in report["failures"]],
                )


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestPostgameDatasetLoaderBoundary(unittest.TestCase):
    def _write_pair(self, base: Path, *, schema: str = "v38_exit_review_dataset_v1") -> tuple[Path, Path]:
        jsonl_path = base.with_suffix(".jsonl")
        npz_path = base.with_suffix(".npz")
        record = {"schema": "v38_exit_review_v1", "seed_id": "EXIT_TRAIN_0"}
        jsonl_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        np.savez_compressed(
            npz_path,
            schema=np.asarray(schema),
            n_records=np.asarray(1, dtype=np.int64),
        )
        return jsonl_path, npz_path

    def test_valid_pair_loads(self) -> None:
        from balatro_fsd.review.postgame_review import load_exit_dataset

        with tempfile.TemporaryDirectory() as td:
            jsonl_path, _ = self._write_pair(Path(td) / "ok.jsonl")
            loaded = load_exit_dataset(jsonl_path)
            self.assertEqual(len(loaded["records"]), 1)
            self.assertEqual(int(loaded["arrays"]["n_records"]), 1)

    def test_missing_files_raise_explicit_errors(self) -> None:
        from balatro_fsd.review.postgame_review import load_exit_dataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with self.assertRaises(FileNotFoundError):
                load_exit_dataset(tmp / "absent.jsonl")
            jsonl_path, npz_path = self._write_pair(tmp / "pair.jsonl")
            npz_path.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "pair.npz"):
                load_exit_dataset(jsonl_path)

    def test_malformed_lines_and_schema_mismatch_fail_fast(self) -> None:
        from balatro_fsd.review.postgame_review import load_exit_dataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            jsonl_path, _ = self._write_pair(tmp / "badjson.jsonl")
            jsonl_path.write_text("{broken\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"badjson\.jsonl:1"):
                load_exit_dataset(jsonl_path)
            jsonl_path, _ = self._write_pair(tmp / "nondict.jsonl")
            jsonl_path.write_text("[]\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"nondict\.jsonl:1"):
                load_exit_dataset(jsonl_path)
            jsonl_path, _ = self._write_pair(tmp / "schema.jsonl")
            jsonl_path.write_text(
                json.dumps({"schema": "wrong_schema"}) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "unsupported schema"):
                load_exit_dataset(jsonl_path)
            jsonl_path, _ = self._write_pair(tmp / "npz_schema.jsonl", schema="bad")
            with self.assertRaisesRegex(ValueError, "unsupported schema"):
                load_exit_dataset(jsonl_path)
            jsonl_path, _ = self._write_pair(tmp / "corrupt.jsonl")
            npz_path = jsonl_path.with_suffix(".npz")
            npz_path.write_bytes(b"broken zip")
            with self.assertRaisesRegex(ValueError, "corrupt.npz"):
                load_exit_dataset(jsonl_path)


class TestPostmortemLoaderBoundary(unittest.TestCase):
    def test_corrupt_gzip_and_malformed_lines_fail_with_context(self) -> None:
        from balatro_fsd.review.postmortem import (
            SCHEMA_POSTMORTEM,
            load_postmortem_records,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            corrupt = tmp / "corrupt.jsonl.gz"
            corrupt.write_bytes(b"not gzip bytes")
            with self.assertRaisesRegex(ValueError, "corrupt.jsonl.gz"):
                load_postmortem_records(corrupt)
            bad_json = tmp / "badjson.jsonl.gz"
            with gzip.open(bad_json, "wt", encoding="utf-8") as fh:
                fh.write("{broken\n")
            with self.assertRaisesRegex(ValueError, r"badjson\.jsonl\.gz line 1"):
                load_postmortem_records(bad_json)
            nondict = tmp / "nondict.jsonl.gz"
            with gzip.open(nondict, "wt", encoding="utf-8") as fh:
                fh.write("[1, 2]\n")
            with self.assertRaisesRegex(ValueError, r"nondict\.jsonl\.gz line 1"):
                load_postmortem_records(nondict)
            bad_schema = tmp / "schema.jsonl.gz"
            with gzip.open(bad_schema, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({"schema": "wrong"}) + "\n")
            with self.assertRaisesRegex(ValueError, r"schema\.jsonl\.gz line 1"):
                load_postmortem_records(bad_schema)
            bad_utf8 = tmp / "bad_utf8.jsonl.gz"
            with gzip.open(bad_utf8, "wb") as fh:
                fh.write(b"\xff\xfe\n")
            with self.assertRaisesRegex(ValueError, "bad_utf8.jsonl.gz"):
                load_postmortem_records(bad_utf8)
            good = tmp / "good.jsonl.gz"
            with gzip.open(good, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({"schema": SCHEMA_POSTMORTEM}) + "\n")
            self.assertEqual(len(load_postmortem_records(good)), 1)


class TestNativeCollectorConfigBoundary(unittest.TestCase):
    def test_optional_missing_and_valid_config(self) -> None:
        from balatro_fsd.training.native_collector import load_config_file

        self.assertEqual(load_config_file(None), ({}, {}))
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self.assertEqual(load_config_file(tmp / "missing.json"), ({}, {}))
            cfg = tmp / "cfg.json"
            cfg.write_text(
                json.dumps(
                    {
                        "reward_config": {"win_bonus": 2.5},
                        "ppo": {"gamma": 0.99},
                    }
                ),
                encoding="utf-8",
            )
            reward, ppo = load_config_file(cfg)
            self.assertAlmostEqual(reward["win_bonus"], 2.5)
            self.assertEqual(ppo, {"gamma": 0.99})

    def test_corrupt_or_non_object_config_raises_value_error(self) -> None:
        from balatro_fsd.training.native_collector import load_config_file

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            corrupt = tmp / "corrupt.json"
            corrupt.write_text("{broken", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corrupt.json"):
                load_config_file(corrupt)
            non_obj = tmp / "list.json"
            non_obj.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "list.json"):
                load_config_file(non_obj)
            bad_reward = tmp / "bad_reward.json"
            bad_reward.write_text(
                json.dumps({"reward_config": [1], "ppo": {}}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "bad_reward.json"):
                load_config_file(bad_reward)
            bad_ppo = tmp / "bad_ppo.json"
            bad_ppo.write_text(json.dumps({"ppo": [1]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bad_ppo.json"):
                load_config_file(bad_ppo)
            bad_num = tmp / "bad_num.json"
            bad_num.write_text('{"reward_config": {"win_bonus": NaN}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bad_num.json"):
                load_config_file(bad_num)
            bad_utf8 = tmp / "bad_utf8.json"
            bad_utf8.write_bytes(b"\xff\xfe")
            with self.assertRaisesRegex(ValueError, "bad_utf8.json"):
                load_config_file(bad_utf8)


class TestSegmentRunnerBoundary(unittest.TestCase):
    def _valid_eval(self) -> dict[str, Any]:
        return {
            "policy_head_mode": "pointer_v1",
            "config": {"obs_version": "v9_all_deck"},
            "results": {
                "student": {
                    "win_rate_pct": 90.0,
                    "mean_ante": 8.0,
                    "wins": 9,
                    "games": 10,
                    "refused_actions": 0,
                    "softlocks": 0,
                    "sla": {"passed": True},
                    "nan_count": 0,
                    "inf_count": 0,
                }
            },
        }

    def test_summary_from_eval_json_valid_and_fail_fast(self) -> None:
        from balatro_fsd.training.segment_runner import summary_from_eval_json

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            good = tmp / "good.json"
            good.write_text(json.dumps(self._valid_eval()), encoding="utf-8")
            summary = summary_from_eval_json(good)
            self.assertEqual(summary["win_rate_pct"], 90.0)
            self.assertEqual(summary["wins"], 9)
            self.assertEqual(summary["obs_version"], "v9_all_deck")
            self.assertTrue(summary["sla_passed"])

            cases: dict[str, Any] = {
                "non_dict": [1, 2],
                "missing_results": {"config": {}},
                "missing_student": {"results": {}},
                "missing_key": {
                    "results": {
                        "student": {
                            k: v
                            for k, v in self._valid_eval()["results"]["student"].items()
                            if k != "win_rate_pct"
                        }
                    }
                },
                "nan_metric": json.loads(
                    json.dumps(self._valid_eval()).replace("90.0", "NaN")
                ),
                "inf_metric": json.loads(
                    json.dumps(self._valid_eval()).replace("8.0", "Infinity")
                ),
                "wrong_type": json.loads(
                    json.dumps(self._valid_eval()).replace('"wins": 9', '"wins": "9"')
                ),
                "bad_sla": {
                    **self._valid_eval(),
                    "results": {
                        "student": {
                            **self._valid_eval()["results"]["student"],
                            "sla": [],
                        }
                    },
                },
            }
            for name, payload in cases.items():
                path = tmp / f"{name}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, f"{name}\\.json"):
                        summary_from_eval_json(path)
            broken = tmp / "broken.json"
            broken.write_text("{bad", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "broken.json"):
                summary_from_eval_json(broken)

    def test_valid_json_file_requires_typed_object_keys(self) -> None:
        from balatro_fsd.training.segment_runner import _valid_json_file

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            good_summary = tmp / "summary.json"
            good_summary.write_text(
                json.dumps({"stage": "ppo", "elapsed_s": 1.5}), encoding="utf-8"
            )
            self.assertTrue(_valid_json_file(good_summary))
            self.assertTrue(_valid_json_file(good_summary, kind="summary"))
            bad_payloads = {
                "list.json": [],
                "empty.json": {},
                "missing_elapsed.json": {"stage": "ppo"},
                "nan_elapsed.json": {"stage": "ppo", "elapsed_s": float("nan")},
                "wrong_elapsed.json": {"stage": "ppo", "elapsed_s": "1.5"},
            }
            for name, payload in bad_payloads.items():
                path = tmp / name
                path.write_text(json.dumps(payload), encoding="utf-8")
                self.assertFalse(_valid_json_file(path), name)
            good_eval = tmp / "eval.json"
            good_eval.write_text(json.dumps(self._valid_eval()), encoding="utf-8")
            self.assertTrue(_valid_json_file(good_eval, kind="eval"))
            bad_eval = tmp / "bad_eval.json"
            bad_eval.write_text(json.dumps({"results": {"student": {}}}), encoding="utf-8")
            self.assertFalse(_valid_json_file(bad_eval, kind="eval"))
            broken = tmp / "broken.json"
            broken.write_text("{broken", encoding="utf-8")
            self.assertFalse(_valid_json_file(broken))


@unittest.skipUnless(HAS_TORCH_NUMPY, "torch+numpy required")
class TestRunV32AAndGrvcSafeLoadBoundary(unittest.TestCase):
    def test_run_v32a_read_checkpoint_online_state_fail_fast(self) -> None:
        mod = _load_script("run_v32a_converge")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self.assertEqual(mod.read_checkpoint_online_state(None), {})
            self.assertEqual(mod.read_checkpoint_online_state(tmp / "missing.pt"), {})
            valid = tmp / "valid.pt"
            torch.save(
                {
                    "obs_version": "v9_all_deck",
                    "online_state": {"ppo_cycle": 12, "ppo_last_metrics": {"shop_entropy": 0.5}},
                },
                valid,
            )
            info = mod.read_checkpoint_online_state(valid)
            self.assertEqual(info["ppo_cycle"], 12)
            self.assertAlmostEqual(info["shop_entropy"], 0.5)
            corrupt = tmp / "corrupt.pt"
            corrupt.write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(ValueError, "corrupt.pt"):
                mod.read_checkpoint_online_state(corrupt)
            non_dict = tmp / "nondict.pt"
            torch.save([1, 2], non_dict)
            with self.assertRaisesRegex(ValueError, "nondict.pt"):
                mod.read_checkpoint_online_state(non_dict)
            unsafe = tmp / "unsafe.pt"
            torch.save({"config": {}, "evil": _UnsafePicklePayload()}, unsafe)
            with self.assertRaisesRegex(ValueError, "unsafe.pt"):
                mod.read_checkpoint_online_state(unsafe)

    def test_grvc_safe_load_uses_weights_only(self) -> None:
        from unittest import mock

        from balatro_fsd.review.grvc_calibration import _safe_load_checkpoint_payload

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            path = tmp / "meta.pt"
            torch.save({"config": {}, "state_dict": {}}, path)
            raw = _safe_load_checkpoint_payload(path)
            self.assertIn("state_dict", raw)
            unsafe = tmp / "unsafe.pt"
            torch.save({"evil": _UnsafePicklePayload()}, unsafe)
            with self.assertRaisesRegex(ValueError, "unsafe.pt"):
                _safe_load_checkpoint_payload(unsafe)
            orig_load = torch.load
            seen: dict[str, Any] = {}

            def fake_load(*args, **kwargs):
                seen.update(kwargs)
                return orig_load(*args, **kwargs)

            with mock.patch.object(torch, "load", side_effect=fake_load):
                _safe_load_checkpoint_payload(path)
            self.assertIs(seen.get("weights_only"), True)


class TestCompareCheckpointsBoundary(unittest.TestCase):
    def test_non_utf8_and_non_object_aux_files_graceful(self) -> None:
        cmp_mod = _load_script("compare_checkpoints")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bad_steer = tmp / "steering.txt"
            bad_steer.write_bytes(b"\xff\xfe\x00")
            parsed = cmp_mod.parse_steering_report(bad_steer)
            self.assertFalse(parsed["available"])
            self.assertIn("read_error", parsed["reason"])
            bad_audit = tmp / "audit.json"
            bad_audit.write_bytes(b"\xff\xfe\x00")
            gate = cmp_mod.evaluate_promotion_gate(
                {}, {}, exit_audit_json=bad_audit, steering_report=bad_steer
            )
            axis = gate["axes"][-1]
            statuses = {c["name"]: c["status"] for c in axis["checks"]}
            self.assertEqual(statuses["exit_audit_status"], "WARN")
            self.assertEqual(statuses["steering_report"], "WARN")
            non_obj_audit = tmp / "audit_list.json"
            non_obj_audit.write_text("[]", encoding="utf-8")
            gate2 = cmp_mod.evaluate_promotion_gate(
                {}, {}, exit_audit_json=non_obj_audit
            )
            statuses2 = {
                c["name"]: c["status"] for c in gate2["axes"][-1]["checks"]
            }
            self.assertEqual(statuses2["exit_audit_status"], "WARN")

    @unittest.skipUnless(HAS_TORCH_NUMPY, "torch+numpy required")
    def test_corrupt_checkpoint_rejected_gracefully(self) -> None:
        cmp_mod = _load_script("compare_checkpoints")
        with tempfile.TemporaryDirectory() as td:
            corrupt = Path(td) / "corrupt.pt"
            corrupt.write_bytes(b"not a torch checkpoint")
            with self.assertRaisesRegex(ValueError, "corrupt.pt"):
                cmp_mod.evaluate_checkpoint(
                    checkpoint=corrupt,
                    seed_prefix="TEST_CMP_",
                    seeds_start=0,
                    num_seeds=1,
                )
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = cmp_mod.main(
                    [
                        "--baseline-ckpt",
                        str(corrupt),
                        "--candidate-ckpt",
                        str(corrupt),
                        "--seed-prefix",
                        "TEST_CMP_",
                        "--num-seeds",
                        "1",
                    ]
                )
            self.assertEqual(rc, 2)
            stderr_text = err_buf.getvalue()
            self.assertIn("[compare] rejected", stderr_text)
            self.assertNotIn("Traceback", stderr_text)


if __name__ == "__main__":
    unittest.main()
