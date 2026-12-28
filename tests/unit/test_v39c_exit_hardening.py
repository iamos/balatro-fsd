"""Focused tests for v39c exit hardening: RerollBoss candidates + seed window."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import types
import unittest
from pathlib import Path
from typing import Any

from balatro_fsd import cli_presets
from balatro_fsd.review import postgame_review as pr

try:
    import numpy as np
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]

HAS_NUMPY = np is not None
REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _ensure_native_stub() -> None:
    try:
        import balatro_fsd._native  # noqa: F401
        return
    except Exception:
        pass
    mod = types.ModuleType("balatro_fsd._native")

    class _Dummy:
        pass

    for name in ("NativeHybridVecEnv", "NativeEvalArena", "NativeClosedLoopRollout"):
        setattr(mod, name, _Dummy)
    for name in (
        "encode_hybrid_obs_and_mask_json",
        "encode_entity_tokens_json",
        "estimate_boss_impact_json",
        "physics_summary_json",
        "load_warmstart_jsonl",
    ):
        setattr(mod, name, lambda *_a, **_k: "{}")
    mod.hybrid_obs_dim = lambda: 1
    mod.num_macro_actions = lambda: 36
    sys.modules["balatro_fsd._native"] = mod


def _load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_v39c_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _flag_value(cmd: list[str], flag: str) -> str:
    if flag not in cmd:
        raise AssertionError(f"missing flag {flag!r} in {cmd}")
    return cmd[cmd.index(flag) + 1]


def _obs(*, phase_idx: int = 0, action_mask: int, entity_mask: Any = None):
    assert np is not None
    g = np.zeros((211,), dtype=np.float32)
    g[phase_idx] = 1.0
    if entity_mask is None:
        entity_mask = np.zeros((17,), dtype=np.uint64)
    return pr.make_public_obs(
        global_obs=g,
        group_obs=np.zeros((825,), dtype=np.float32),
        cat_ids=np.zeros((336,), dtype=np.int64),
        pad_mask=np.zeros((49,), dtype=np.uint8),
        physics_summary=np.zeros((64,), dtype=np.float32),
        action_type_mask=action_mask,
        entity_mask=entity_mask,
        play_masks=np.asarray([5] + [0] * 255, dtype=np.uint16),
        play_feats=np.zeros((256, 10), dtype=np.float32),
        play_counts=1,
        disc_masks=np.asarray([3] + [0] * 255, dtype=np.uint16),
        disc_feats=np.zeros((256, 10), dtype=np.float32),
        disc_counts=1,
        macro_action_mask=np.ones((36,), dtype=np.uint8),
    )


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestP02RerollBossCandidates(unittest.TestCase):
    def _blind_kwargs(self, action_mask: int, *, include_rb_logit: float = -6.0):
        np_mod = np
        assert np_mod is not None
        obs = _obs(phase_idx=0, action_mask=action_mask)
        lp_type = np_mod.full((17,), -10.0, dtype=np.float64)
        lp_type[0] = 5.0
        lp_type[1] = -4.0
        lp_type[16] = float(include_rb_logit)
        lp_ent = np_mod.full((17, 49), -10.0, dtype=np.float64)
        return dict(
            orig_action=pr.PointerAction(0, 0, 0, 0),
            lp_type=lp_type,
            lp_ent=lp_ent,
            play_logits=np_mod.full((256,), -10.0, dtype=np.float64),
            play_masks=np_mod.zeros((256,), dtype=np_mod.uint16),
            play_count=0,
            disc_logits=np_mod.full((256,), -10.0, dtype=np.float64),
            disc_masks=np_mod.zeros((256,), dtype=np_mod.uint16),
            disc_count=0,
            action_type_mask=action_mask,
            entity_mask=np_mod.zeros((17,), dtype=np_mod.uint64),
        ), obs, lp_type, lp_ent

    def test_blind_select_noncombat_universe_includes_reroll_boss(self) -> None:
        self.assertIn(16, pr.POINTER_STATIC_ACTION_TYPES)
        self.assertIn(16, pr.NONCOMBAT_EXPLORATION_ACTION_TYPES["blind_select"])

        legal_mask = (1 << 0) | (1 << 1) | (1 << 16)
        kwargs, obs, _lp_type, _lp_ent = self._blind_kwargs(legal_mask)
        cands = pr.build_policy_candidates(
            **kwargs,
            candidates_m=2,
            noncombat_category="blind_select",
            noncombat_candidates_m=8,
            noncombat_exploration_injection=True,
            public_obs=obs,
        )
        tuples = [c.action.as_tuple() for c in cands]
        self.assertTrue(cands[0].is_original)
        self.assertEqual(cands[0].action, pr.PointerAction(0, 0, 0, 0))
        self.assertIn((16, 0, 0, 0), tuples)
        self.assertIn((0, 0, 0, 0), tuples)
        self.assertIn((1, 0, 0, 0), tuples)
        self.assertLessEqual(len(cands), 8)
        rb = next(c for c in cands if c.action.as_tuple() == (16, 0, 0, 0))
        self.assertIsNotNone(rb.policy_logp)
        self.assertTrue(np.isfinite(rb.policy_logp))

        # Tight budget still retains legal RerollBoss without dropping original.
        tight = pr.build_policy_candidates(
            **kwargs,
            candidates_m=2,
            noncombat_category="blind_select",
            noncombat_candidates_m=2,
            noncombat_exploration_injection=True,
            public_obs=obs,
        )
        tight_tuples = [c.action.as_tuple() for c in tight]
        self.assertEqual(tight_tuples[0], (0, 0, 0, 0))
        self.assertIn((16, 0, 0, 0), tight_tuples)
        self.assertLessEqual(len(tight), 2)

        # Illegal/masked-off RerollBoss is never offered even with a huge logit.
        illegal_mask = (1 << 0) | (1 << 1)
        kwargs_no, obs_no, _lt, _le = self._blind_kwargs(
            illegal_mask, include_rb_logit=100.0
        )
        no_rb = pr.build_policy_candidates(
            **kwargs_no,
            candidates_m=2,
            noncombat_category="blind_select",
            noncombat_candidates_m=8,
            noncombat_exploration_injection=True,
            public_obs=obs_no,
        )
        self.assertNotIn(16, {c.action.action_type for c in no_rb})

    def test_positive_mining_blind_select_action_agnostic_coverage(self) -> None:
        legal_mask = (1 << 0) | (1 << 1) | (1 << 16)
        kwargs, obs, lp_type, lp_ent = self._blind_kwargs(legal_mask)
        decoded = {
            "logits": lp_type.reshape(1, -1),
            "entity_logits": lp_ent.reshape(1, 17, 49),
            "play_logits": np.zeros((1, 256), dtype=np.float64),
            "disc_logits": np.zeros((1, 256), dtype=np.float64),
        }
        cfg = pr.ReviewConfig(
            candidates_m=2, rollouts_k=4, positive_candidates_m=2
        )
        cands = pr._build_positive_candidates_for_row(
            obs,
            pr.PointerAction(0, 0, 0, 0),
            decoded,
            0,
            cfg=cfg,
        )
        tuples = [c.action.as_tuple() for c in cands]
        self.assertEqual(tuples[0], (0, 0, 0, 0))
        self.assertIn((16, 0, 0, 0), tuples)
        self.assertLessEqual(len(cands), 2)

        # Illegal/absent mask bit -> no RerollBoss in positive mining candidates.
        illegal_mask = (1 << 0) | (1 << 1)
        kwargs_no, obs_no, lp_type_no, lp_ent_no = self._blind_kwargs(
            illegal_mask, include_rb_logit=100.0
        )
        decoded_no = {
            "logits": lp_type_no.reshape(1, -1),
            "entity_logits": lp_ent_no.reshape(1, 17, 49),
            "play_logits": np.zeros((1, 256), dtype=np.float64),
            "disc_logits": np.zeros((1, 256), dtype=np.float64),
        }
        cands_no = pr._build_positive_candidates_for_row(
            obs_no,
            pr.PointerAction(0, 0, 0, 0),
            decoded_no,
            0,
            cfg=cfg,
        )
        self.assertNotIn(16, {c.action.action_type for c in cands_no})

        # Direct action-agnostic coverage helper honors legality only.
        chosen = [
            pr.CandidateSpec(
                action=pr.PointerAction(0, 0, 0, 0), policy_logp=-0.1, is_original=True
            ),
            pr.CandidateSpec(
                action=pr.PointerAction(1, 0, 0, 0), policy_logp=-0.2, is_original=False
            ),
        ]
        covered = pr._inject_action_agnostic_legal_coverage(
            chosen,
            public_obs=obs,
            max_candidates=2,
            lp_type=kwargs["lp_type"],
            lp_ent=kwargs["lp_ent"],
            play_lp=np.zeros((0,), dtype=np.float64),
            play_masks=np.zeros((256,), dtype=np.uint16),
            disc_lp=np.zeros((0,), dtype=np.float64),
            disc_masks=np.zeros((256,), dtype=np.uint16),
        )
        self.assertIn((16, 0, 0, 0), [c.action.as_tuple() for c in covered])
        self.assertEqual(covered[0].action.as_tuple(), (0, 0, 0, 0))


class TestP03V39cPresetAndWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _ensure_native_stub()
        cls.review = _load_script("review_lost_games")
        cls.pipeline = _load_script("run_v38_pipeline")

    def test_v39c_presets_fix_seed_window_and_positive_mining(self) -> None:
        for name, expected_dev in (
            ("v39c-cpu", "cpu"),
            ("v39c-mps", "mps"),
            ("v39c-cuda", "cuda"),
        ):
            preset = cli_presets.get_preset(
                cli_presets.REVIEW_SCRIPT, name, physical_cores=8
            )
            self.assertEqual(preset["device"], expected_dev)
            self.assertEqual(preset["seeds_start"], 18000)
            self.assertEqual(preset["num_seeds"], 2000)
            self.assertEqual(preset["exit_seed_max_index"], 19999)
            self.assertIs(preset["positive_mining"], True)
            cli_presets.validate_preset_keys(
                cli_presets.REVIEW_SCRIPT, name, preset, self.review.build_parser()
            )
        auto = cli_presets.get_preset(
            cli_presets.REVIEW_SCRIPT,
            "v39c-auto",
            torch_module=types.SimpleNamespace(
                backends=types.SimpleNamespace(
                    mps=types.SimpleNamespace(is_available=lambda: False)
                ),
                cuda=types.SimpleNamespace(is_available=lambda: False),
            ),
            physical_cores=8,
        )
        self.assertEqual(auto["device"], "cpu")
        self.assertEqual(auto["seeds_start"], 18000)
        self.assertTrue(auto["positive_mining"])

        train_preset = cli_presets.get_preset(
            cli_presets.TRAIN_SCRIPT, "v39c-cpu", physical_cores=8
        )
        self.assertEqual(train_preset["exit_seed_max_index"], 19999)
        cal_preset = cli_presets.get_preset(
            cli_presets.CALIBRATE_SCRIPT,
            "v39c-cpu",
            subcommand="collect",
            physical_cores=8,
        )
        self.assertEqual(cal_preset["seeds_start"], 18000)
        self.assertEqual(cal_preset["num_seeds"], 2000)
        self.assertEqual(cal_preset["exit_seed_max_index"], 19999)

        args = cli_presets.parse_args_with_preset(
            self.review.build_parser(),
            cli_presets.REVIEW_SCRIPT,
            ["--checkpoint", "artifacts/does-not-matter.pt", "--preset", "v39c-cpu"],
        )
        cfg = self.review.args_to_config(args)
        self.assertEqual(cfg.seeds_start, 18000)
        self.assertEqual(cfg.num_seeds, 2000)
        self.assertEqual(cfg.exit_seed_max_index, 19999)
        self.assertTrue(cfg.positive_mining)

    def test_review_v39c_fail_fast_window_fallback_overlap_and_bounds(self) -> None:
        base = [
            "--checkpoint",
            "artifacts/does-not-matter.pt",
            "--preset",
            "v39c-cpu",
        ]
        bad_cases = (
            (
                ["--seeds-start", "0", "--num-seeds", "2000", "--exit-seed-max-index", "1999"],
                "fell back",
            ),
            (
                ["--seeds-start", "14000", "--num-seeds", "2000", "--exit-seed-max-index", "15999"],
                "overlap",
            ),
            (
                ["--seeds-start", "16000", "--num-seeds", "500", "--exit-seed-max-index", "16499"],
                "overlap",
            ),
            (
                ["--seeds-start", "12000", "--num-seeds", "500", "--exit-seed-max-index", "12499"],
                "overlap",
            ),
            (
                ["--seeds-start", "18000", "--num-seeds", "1000", "--exit-seed-max-index", "18999"],
                "exact",
            ),
            (
                ["--seeds-start", "18000", "--num-seeds", "2000", "--exit-seed-max-index", "20000"],
                "exceeds",
            ),
            (
                ["--seeds-start", "19999", "--num-seeds", "2", "--exit-seed-max-index", "19999"],
                "EXIT_TRAIN",
            ),
        )
        for extra, needle in bad_cases:
            with self.subTest(extra=extra):
                args = cli_presets.parse_args_with_preset(
                    self.review.build_parser(),
                    cli_presets.REVIEW_SCRIPT,
                    [*base, *extra],
                )
                with self.assertRaises(ValueError) as ctx:
                    self.review.args_to_config(args)
                self.assertIn(needle, str(ctx.exception))
        # CLI main fail-fast returns 2 with actionable stderr.
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = self.review.main(
                [
                    *base,
                    "--seeds-start",
                    "0",
                    "--num-seeds",
                    "2000",
                    "--exit-seed-max-index",
                    "1999",
                ]
            )
        self.assertEqual(rc, 2)
        self.assertIn("v39c", err.getvalue())

    def test_v39c_forbidden_seed_prefixes_and_validator(self) -> None:
        self.assertEqual(
            cli_presets.validate_v39c_seed_window(18000, 2000, 19999),
            (18000, 2000),
        )
        self.assertEqual(
            pr.validate_v39c_seed_window(18000, 2000, 19999),
            (18000, 2000),
        )
        for bad in (
            "SEALED_HOLDOUT2_0",
            "SEALED_HOLDOUT9_1",
            "GOLD_HOLDOUT1_0",
            "GOLD_HOLDOUT2_5",
            "GOLD_BENCH_0",
            "EXIT_TRAIN_17999",
            "EXIT_TRAIN_20000",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cli_presets.validate_v39c_seed_ids([bad])
        with self.assertRaisesRegex(ValueError, "holdout"):
            cli_presets.validate_v39c_seed_window(
                18000, 2000, 19999, seed_ids=["GOLD_HOLDOUT1_0"]
            )
        with self.assertRaisesRegex(ValueError, "holdout"):
            pr.validate_v39c_seed_window(
                18000, 2000, 19999, seed_ids=["SEALED_HOLDOUT2_0"]
            )

    def test_pipeline_v39c_direct_and_converge_plan(self) -> None:
        plan = self.pipeline.build_pipeline_plan(
            checkpoint="artifacts/does-not-matter.pt",
            run_name="v39c",
            preset="v39c-cpu",
        )
        self.assertEqual(plan["seeds_start"], 18000)
        self.assertEqual(plan["num_seeds"], 2000)
        self.assertEqual(plan["exit_seed_max_index"], 19999)
        self.assertTrue(plan["positive_mining"])
        self.assertTrue(plan["reset_exit_schedule"])
        self.assertEqual(
            plan["paths"]["grvc_train_npz"],
            "artifacts/v39c/grvc_train_18000_19799.npz",
        )
        self.assertEqual(
            plan["paths"]["grvc_val_npz"],
            "artifacts/v39c/grvc_val_19800_19999.npz",
        )
        grvc_cmds = [c["command"] for c in plan["stages"][0]["commands"]]
        self.assertEqual(
            _flag_value(grvc_cmds[0], "--seeds-start"), "18000"
        )
        self.assertEqual(
            _flag_value(grvc_cmds[0], "--num-seeds"), "1800"
        )
        self.assertEqual(
            _flag_value(grvc_cmds[1], "--seeds-start"), "19800"
        )
        self.assertEqual(
            _flag_value(grvc_cmds[1], "--num-seeds"), "200"
        )
        review_cmd = plan["stages"][1]["commands"][0]["command"]
        self.assertIn("--positive-mining", review_cmd)
        self.assertNotIn("--no-positive-mining", review_cmd)
        self.assertEqual(_flag_value(review_cmd, "--seeds-start"), "18000")
        self.assertEqual(_flag_value(review_cmd, "--num-seeds"), "2000")
        self.assertEqual(_flag_value(review_cmd, "--exit-seed-max-index"), "19999")
        self.assertEqual(_flag_value(review_cmd, "--preset"), "v39c-cpu")
        audit_cmd = plan["stages"][2]["commands"][0]["command"]
        self.assertEqual(_flag_value(audit_cmd, "--exit-seed-max-index"), "19999")
        train_cmd = plan["stages"][3]["commands"][0]["command"]
        self.assertIn("--reset-exit-schedule", train_cmd)
        self.assertEqual(_flag_value(train_cmd, "--exit-seed-max-index"), "19999")
        self.assertEqual(_flag_value(train_cmd, "--preset"), "v39c-cpu")

        converge_plan = self.pipeline.build_pipeline_plan(
            checkpoint="artifacts/does-not-matter.pt",
            run_name="v39c",
            preset="v39c-cpu",
            end_segment=12,
        )
        conv_cmd = converge_plan["stages"][-1]["commands"][0]["command"]
        self.assertEqual(conv_cmd[1], "scripts/run_v32a_converge.py")
        self.assertEqual(_flag_value(conv_cmd, "--preset"), "v39c-cpu")
        self.assertIn("--reset-exit-schedule-on-start", conv_cmd)
        self.assertNotIn("--extra-train-flag=--reset-exit-schedule", conv_cmd)
        self.assertIn("--extra-train-flag=--exit-seed-max-index", conv_cmd)
        self.assertIn("--extra-train-flag=19999", conv_cmd)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.pipeline.main(
                [
                    "--checkpoint",
                    "artifacts/does-not-matter.pt",
                    "--run-name",
                    "v39c",
                    "--preset",
                    "v39c-cpu",
                    "--dry-run",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["positive_mining"])
        self.assertTrue(payload["reset_exit_schedule"])
        self.assertEqual(payload["seeds_start"], 18000)
        self.assertEqual(payload["exit_seed_max_index"], 19999)

    def test_pipeline_v39c_fail_fast_and_legacy_compatibility(self) -> None:
        bad_cases = (
            ({"run_name": "v39c", "preset": "v38c-cpu"}, "fell back"),
            (
                {
                    "run_name": "v39c",
                    "preset": "v39c-cpu",
                    "seeds_start": 0,
                    "num_seeds": 2000,
                    "exit_seed_max_index": 1999,
                },
                "fell back",
            ),
            (
                {
                    "run_name": "v39c",
                    "preset": "v39c-cpu",
                    "seeds_start": 14000,
                    "num_seeds": 2000,
                    "exit_seed_max_index": 15999,
                },
                "overlap",
            ),
            (
                {
                    "run_name": "v39c",
                    "preset": "v39c-cpu",
                    "seeds_start": 16000,
                    "num_seeds": 500,
                    "exit_seed_max_index": 16499,
                },
                "overlap",
            ),
            (
                {
                    "run_name": "v39c",
                    "preset": "v39c-cpu",
                    "seeds_start": 12000,
                    "num_seeds": 500,
                    "exit_seed_max_index": 12499,
                },
                "overlap",
            ),
            (
                {
                    "run_name": "v39c",
                    "preset": "v39c-cpu",
                    "seeds_start": 18000,
                    "num_seeds": 1000,
                    "exit_seed_max_index": 18999,
                },
                "exact",
            ),
            (
                {
                    "run_name": "v39c",
                    "preset": "v39c-cpu",
                    "seeds_start": 18000,
                    "num_seeds": 2000,
                    "exit_seed_max_index": 20000,
                },
                "exceeds",
            ),
        )
        for kwargs, needle in bad_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError) as ctx:
                    self.pipeline.build_pipeline_plan(
                        checkpoint="artifacts/does-not-matter.pt", **kwargs
                    )
                self.assertIn(needle, str(ctx.exception))

        # Legacy non-v39c generation behavior remains backward compatible.
        legacy = self.pipeline.build_pipeline_plan(
            checkpoint="artifacts/does-not-matter.pt",
            run_name="v39a",
            preset="v38c-cpu",
        )
        self.assertEqual(legacy["seeds_start"], 0)
        self.assertEqual(legacy["num_seeds"], 2000)
        self.assertEqual(legacy["exit_seed_max_index"], 1999)
        self.assertFalse(legacy["positive_mining"])
        self.assertFalse(legacy["reset_exit_schedule"])
        legacy_review = legacy["stages"][1]["commands"][0]["command"]
        self.assertIn("--no-positive-mining", legacy_review)
        legacy_train = legacy["stages"][-1]["commands"][0]["command"]
        self.assertNotIn("--reset-exit-schedule", legacy_train)


if __name__ == "__main__":
    unittest.main()
