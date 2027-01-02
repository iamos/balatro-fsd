"""V42 Phase 0 Python-only fixes: live parity, multi-deck plumbing, weight decay."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import io
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from balatro_fsd.bridge.balatrobot_adapter import StateTranslator
from balatro_fsd.review import seed_registry as sr
from balatro_fsd.strategy.combat_physics import (
    _hand_score_proxy,
    _is_plasma_deck,
    evaluate_hand_subset,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

def _ensure_native_stub() -> None:
    """Allow torch-only unit checks in worktrees without compiled ``_native``."""
    try:
        import balatro_fsd._native  # noqa: F401
        return
    except ModuleNotFoundError as exc:
        if exc.name != "balatro_fsd._native":
            raise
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


try:
    import torch
except Exception:  # pragma: no cover - lightweight interpreter
    torch = None  # type: ignore[assignment]

_ensure_native_stub()
try:
    from balatro_fsd.training import ppo_trainer
except Exception:  # pragma: no cover - torch/numpy missing
    ppo_trainer = None  # type: ignore[assignment]

try:
    from balatro_fsd.eval import checkpoint_compare
except Exception:  # pragma: no cover - numpy/native missing
    checkpoint_compare = None  # type: ignore[assignment]


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_v42p0_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestPlasmaDeckParity(unittest.TestCase):
    def test_plasma_helper_matches_rust_aliases_without_false_positives(self) -> None:
        for raw in (
            "b_plasma",
            "B_PLASMA",
            " b_plasma ",
            "Plasma Deck",
            "plasma deck",
            "  Plasma   Deck  ",
        ):
            with self.subTest(raw=raw):
                self.assertTrue(_is_plasma_deck({"back": raw}))
        for raw in (
            None,
            "",
            "b_red",
            "b_plasma_extra",
            "plasma",
            "Plasma Deck 2",
            "PlasmaDeck",
            123,
        ):
            with self.subTest(raw=raw):
                self.assertFalse(_is_plasma_deck({"back": raw}))

    def _minimal_snapshot(self, back: object) -> dict:
        return {
            "back": back,
            "hand": [
                {
                    "rank": "Ace",
                    "suit": "Spades",
                    "enhancement": None,
                    "edition": None,
                    "seal": None,
                    "debuffed": False,
                    "base_chips": 11,
                }
            ],
            "jokers": [],
            "blind": None,
            "poker_hands": [],
        }

    def test_evaluate_hand_subset_plasma_aliases_balance_chips_mult(self) -> None:
        red = evaluate_hand_subset(self._minimal_snapshot("b_red"), [0])
        plasma = evaluate_hand_subset(self._minimal_snapshot("b_plasma"), [0])
        alias = evaluate_hand_subset(self._minimal_snapshot("Plasma Deck"), [0])
        spaced = evaluate_hand_subset(self._minimal_snapshot("  plasma   deck "), [0])
        non_plasma = evaluate_hand_subset(self._minimal_snapshot("Plasma Deck 2"), [0])
        self.assertEqual(plasma, alias)
        self.assertEqual(plasma, spaced)
        self.assertEqual(plasma[3], plasma[4])
        self.assertNotEqual(plasma[0], red[0])
        self.assertEqual(non_plasma, red)

    def test_hand_score_proxy_plasma_aliases_balance_chips_mult(self) -> None:
        red = _hand_score_proxy(
            self._minimal_snapshot("b_red"), 0.0, 0.0, 1.0, 86.0, 7.0, 0.0, 10.0
        )
        alias = _hand_score_proxy(
            self._minimal_snapshot(" Plasma Deck "),
            0.0,
            0.0,
            1.0,
            86.0,
            7.0,
            0.0,
            10.0,
        )
        key = _hand_score_proxy(
            self._minimal_snapshot("b_plasma"), 0.0, 0.0, 1.0, 86.0, 7.0, 0.0, 10.0
        )
        other = _hand_score_proxy(
            self._minimal_snapshot("b_plasma_like"),
            0.0,
            0.0,
            1.0,
            86.0,
            7.0,
            0.0,
            10.0,
        )
        self.assertEqual(alias, key)
        self.assertNotEqual(alias, red)
        self.assertEqual(other, red)


class TestErraticDeckFallback(unittest.TestCase):
    def setUp(self) -> None:
        self.translator = StateTranslator()

    def test_erratic_unknown_full_composition_does_not_assume_standard_52(self) -> None:
        from tests.unit.test_balatrobot_adapter import _base_gamestate, _standard_deck_cards

        gs = _base_gamestate(
            state="SELECTING_HAND",
            deck="ERRATIC",
            deck_cards=_standard_deck_cards(set())[:10],
        )
        snap, _mask = self.translator.translate(gs)
        self.assertEqual(snap["back"], "b_erratic")
        self.assertEqual(snap["deck_total"], 52)
        ds = snap["deck_summary"]
        # No fabricated standard-52 full-deck baseline for randomized Erratic.
        self.assertEqual(ds["suit_counts"], [0, 0, 0, 0])
        self.assertEqual(ds["full_deck_rank_counts"], [0] * 13)
        self.assertEqual(ds["face_cards"], 0)
        self.assertEqual(ds["aces"], 0)
        # Observed draw-pile composition is still reported.
        self.assertEqual(ds["remaining_suit_counts"], [10, 0, 0, 0])
        self.assertEqual(sum(ds["remaining_rank_counts"]), 10)

    def test_erratic_explicit_full_deck_or_summary_preserved(self) -> None:
        from tests.unit.test_balatrobot_adapter import _base_gamestate, _standard_deck_cards

        cards = _standard_deck_cards(set())
        gs = _base_gamestate(
            state="SELECTING_HAND",
            deck="ERRATIC",
            deck_cards=cards[:10],
        )
        gs["full_deck_cards"] = cards
        snap, _mask = self.translator.translate(gs)
        ds = snap["deck_summary"]
        self.assertEqual(ds["suit_counts"], [13, 13, 13, 13])
        self.assertEqual(ds["full_deck_rank_counts"], [4] * 13)
        self.assertEqual(ds["face_cards"], 12)
        self.assertEqual(ds["aces"], 4)
        self.assertEqual(ds["remaining_suit_counts"], [10, 0, 0, 0])

        gs_explicit = _base_gamestate(
            state="SELECTING_HAND",
            deck="ERRATIC",
            deck_cards=cards[:10],
        )
        gs_explicit["deck_summary"] = {
            "suit_counts": [20, 12, 10, 10],
            "face_cards": 12,
            "aces": 4,
            "full_deck_rank_counts": [4] * 13,
        }
        snap2, _mask2 = self.translator.translate(gs_explicit)
        ds2 = snap2["deck_summary"]
        self.assertEqual(ds2["suit_counts"], [20, 12, 10, 10])
        self.assertEqual(ds2["full_deck_rank_counts"], [4] * 13)
        self.assertEqual(ds2["remaining_suit_counts"], [10, 0, 0, 0])

        red_gs = _base_gamestate(
            state="SELECTING_HAND",
            deck="RED",
            deck_cards=cards[:10],
        )
        red_snap, _ = self.translator.translate(red_gs)
        self.assertEqual(red_snap["deck_summary"]["suit_counts"], [13, 13, 13, 13])
        self.assertEqual(
            red_snap["deck_summary"]["full_deck_rank_counts"], [4] * 13
        )


class TestMultiDeckSeedMetadata(unittest.TestCase):
    def test_multideck_constants_and_cell_key(self) -> None:
        self.assertEqual(sr.MULTIDECK_UNSEEN_MIN_START, 24000)
        self.assertEqual(sr.MULTIDECK_UNSEEN_DEFAULT_NUM_SEEDS, 500)
        self.assertEqual(
            sr.multideck_cell_key("b_plasma", 8, "UNSEEN_24000"),
            "b_plasma|8|UNSEEN_24000",
        )
        with self.assertRaises(ValueError):
            sr.multideck_cell_key("", 8, "UNSEEN_24000")
        with self.assertRaises(ValueError):
            sr.multideck_cell_key("b_plasma", 0, "UNSEEN_24000")
        with self.assertRaises(ValueError):
            sr.multideck_cell_key("b_plasma", True, "UNSEEN_24000")
        with self.assertRaises(ValueError):
            sr.multideck_cell_key("b_plasma", 8, "")

    def test_multideck_window_validation_is_read_only_and_bounds_24000(self) -> None:
        reg = sr.new_registry()
        before = reg.snapshot()
        sr.validate_multideck_eval_seed_window(
            "UNSEEN_", 24000, 500, deck="b_plasma", stake=8, registry=reg
        )
        self.assertEqual(reg.snapshot(), before)
        self.assertIsNone(reg.lookup("24000"))
        with self.assertRaisesRegex(ValueError, "24000"):
            sr.validate_multideck_eval_seed_window(
                "UNSEEN_", 23999, 500, deck="b_plasma", stake=8, registry=reg
            )
        with self.assertRaisesRegex(ValueError, "UNSEEN_"):
            sr.validate_multideck_eval_seed_window(
                "GOLD_BENCH_", 24000, 500, deck="b_plasma", stake=8, registry=reg
            )
        with self.assertRaises(ValueError):
            sr.validate_multideck_eval_seed_window(
                "UNSEEN_", 24000, 500, deck="", stake=8, registry=reg
            )
        with self.assertRaises(ValueError):
            sr.validate_multideck_eval_seed_window(
                "UNSEEN_", 24000, 500, deck="b_plasma", stake=9, registry=reg
            )
        self.assertEqual(reg.snapshot(), before)

        custom = sr.new_registry()
        sr.reserve_unseen_window(
            "md_reserved", 24000, 500, reason="md test", registry=custom
        )
        with self.assertRaisesRegex(ValueError, "overlaps reserved"):
            sr.validate_multideck_eval_seed_window(
                "UNSEEN_", 24200, 500, deck="b_plasma", stake=8, registry=custom
            )
        self.assertEqual(custom.lookup("md_reserved")["status"], "reserved")
        sr.mark_seed_window_used("md_reserved", registry=custom)
        with self.assertRaisesRegex(ValueError, "overlaps/reuses used"):
            sr.validate_multideck_eval_seed_window(
                "UNSEEN_", 24000, 500, deck="b_plasma", stake=8, registry=custom
            )
        self.assertEqual(custom.lookup("md_reserved")["status"], "used")

    def test_registry_metadata_roundtrip_does_not_mutate_defaults(self) -> None:
        reg = sr.new_registry()
        meta = {"decks": ["b_plasma"], "stakes": [8], "tier": 3}
        reserved = sr.reserve_unseen_window(
            "md_cell_plasma",
            24000,
            500,
            reason="multi-deck cell",
            metadata=meta,
            registry=reg,
        )
        self.assertEqual(reserved["metadata"], meta)
        self.assertEqual(sr.lookup_seed_window("md_cell_plasma", registry=reg), reserved)
        self.assertIsNone(sr.lookup_seed_window("md_cell_plasma"))
        with tempfile.TemporaryDirectory() as td:
            state = Path(td) / "unseen_registry_state.json"
            sr.save_registry_state(state, registry=reg)
            loaded = sr.load_registry_state(state)
            entry = loaded.lookup("md_cell_plasma")
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertEqual(entry["metadata"], meta)
            self.assertEqual(entry["status"], "reserved")
            self.assertEqual(entry["start"], 24000)
            self.assertEqual(entry["end"], 24499)
        with self.assertRaises(ValueError):
            sr.reserve_unseen_window(
                "md_bad_meta",
                24500,
                500,
                metadata="not-a-mapping",  # type: ignore[arg-type]
                registry=reg,
            )


class TestDeckPropagationAndWeightDecay(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.run_v41 = _load_script("run_v41")
        cls.run_v38 = _load_script("run_v38_pipeline")
        cls.converge = _load_script("run_v32a_converge")

    def test_run_v41_eval_cmd_deck_and_stake_defaults_and_overrides(self) -> None:
        default_cmd = self.run_v41.build_eval_unseen_cmd(
            checkpoint="artifacts/v41_test/main/ckpt.pt",
            prefix="UNSEEN_V41_",
            seed_start=21500,
            games=500,
            out_json="artifacts/v41_test/eval_unseen/s1.json",
            python_exe="python3",
        )
        self.assertEqual(default_cmd[default_cmd.index("--deck") + 1], "b_red")
        self.assertEqual(default_cmd[default_cmd.index("--stake") + 1], "8")

        override = self.run_v41.build_eval_unseen_cmd(
            checkpoint="artifacts/v41_test/main/ckpt.pt",
            prefix="UNSEEN_V41_",
            seed_start=21500,
            games=500,
            out_json="artifacts/v41_test/eval_unseen/s1.json",
            python_exe="python3",
            deck="b_plasma",
            stake=4,
        )
        self.assertEqual(override[override.index("--deck") + 1], "b_plasma")
        self.assertEqual(override[override.index("--stake") + 1], "4")
        with self.assertRaises(ValueError):
            self.run_v41.build_eval_unseen_cmd(
                checkpoint="ckpt.pt",
                prefix="UNSEEN_V41_",
                seed_start=21500,
                games=500,
                out_json="out.json",
                deck=" ",
            )
        with self.assertRaises(ValueError):
            self.run_v41.build_eval_unseen_cmd(
                checkpoint="ckpt.pt",
                prefix="UNSEEN_V41_",
                seed_start=21500,
                games=500,
                out_json="out.json",
                stake=0,
            )

    def test_run_v41_weight_decay_opt_in_flag_and_fail_fast(self) -> None:
        default_cmd = self.run_v41.build_pilot_cmd(python_exe="python3")
        self.assertNotIn("--weight-decay", default_cmd)
        opt_cmd = self.run_v41.build_pilot_cmd(
            python_exe="python3", deck="b_plasma", weight_decay=0.01
        )
        self.assertEqual(opt_cmd[opt_cmd.index("--deck") + 1], "b_plasma")
        self.assertEqual(
            float(opt_cmd[opt_cmd.index("--weight-decay") + 1]), 0.01
        )
        main_opt = self.run_v41.build_main_cmd(
            python_exe="python3", weight_decay=0.02
        )
        self.assertEqual(
            float(main_opt[main_opt.index("--weight-decay") + 1]), 0.02
        )
        for bad in (-0.01, float("nan"), float("inf"), True, False):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.run_v41.build_main_cmd(
                        python_exe="python3", weight_decay=bad
                    )

        parser = self.run_v41.build_parser()
        parsed = parser.parse_args(["--mode", "eval-unseen", "--deck", "b_plasma", "--stake", "4"])
        self.assertEqual(parsed.deck, "b_plasma")
        self.assertEqual(parsed.stake, 4)
        parsed_default = parser.parse_args([])
        self.assertEqual(parsed_default.deck, "b_red")
        self.assertEqual(parsed_default.stake, 8)
        self.assertIsNone(parsed_default.weight_decay)

    def test_run_v41_dry_run_contains_explicit_deck_and_stake(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = self.run_v41.main(
                [
                    "--mode",
                    "dry-run",
                    "--deck",
                    "b_plasma",
                    "--stake",
                    "4",
                    "--skip-sha-check",
                ]
            )
        self.assertEqual(rc, 0)
        import json

        payload = json.loads(buf.getvalue())
        s1_cmd = payload["eval_unseen_stage1_cmd"]
        self.assertEqual(s1_cmd[s1_cmd.index("--deck") + 1], "b_plasma")
        self.assertEqual(s1_cmd[s1_cmd.index("--stake") + 1], "4")

    def test_run_v38_pipeline_deck_default_and_override(self) -> None:
        default_plan = self.run_v38.build_pipeline_plan(
            parent_ckpt="artifacts/parent.pt",
            preset="v38c-cpu",
            end_segment=2,
        )
        default_cmd = default_plan["stages"][-1]["commands"][0]["command"]
        self.assertEqual(default_cmd[default_cmd.index("--deck") + 1], "b_red")

        plan = self.run_v38.build_pipeline_plan(
            parent_ckpt="artifacts/parent.pt",
            preset="v38c-cpu",
            end_segment=2,
            deck="b_plasma",
        )
        cmd = plan["stages"][-1]["commands"][0]["command"]
        self.assertEqual(cmd[cmd.index("--deck") + 1], "b_plasma")
        # Direct-train branch also honours an explicit deck override.
        direct = self.run_v38.build_pipeline_plan(
            parent_ckpt="artifacts/parent.pt",
            preset="v38c-cpu",
            deck="b_plasma",
        )
        direct_cmd = direct["stages"][-1]["commands"][0]["command"]
        self.assertEqual(direct_cmd[direct_cmd.index("--deck") + 1], "b_plasma")
        with self.assertRaises(ValueError):
            self.run_v38.build_pipeline_plan(
                parent_ckpt="artifacts/parent.pt", preset="v38c-cpu", deck=" "
            )
        parser = self.run_v38.build_parser()
        parsed = parser.parse_args(
            ["--parent-ckpt", "artifacts/parent.pt", "--deck", "b_ghost"]
        )
        self.assertEqual(parsed.deck, "b_ghost")

    def test_v32a_converge_weight_decay_propagation_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            args = self.converge.parse_converge_args(
                [
                    "--preset",
                    "legacy",
                    "--start-segment",
                    "1",
                    "--end-segment",
                    "1",
                    "--start-checkpoint",
                    "artifacts/parent.pt",
                    "--segments-dir",
                    str(tmp_path),
                    "--progress-out",
                    str(tmp_path / "progress.json"),
                    "--steering-report-out",
                    str(tmp_path / "steering.txt"),
                    "--weight-decay",
                    "0.01",
                ],
                physical_cores=8,
            )
            self.assertAlmostEqual(args.weight_decay, 0.01)
            lr, mf = self.converge.compute_segment_lr_params(
                args.base_lr, args.lr_min_frac, args.lr_floor, 0
            )
            spec = self.converge.build_v32a_segment_spec(
                args, seg_num=1, lr=lr, lr_min_frac=mf, segments_dir=tmp_path
            )
            cmd = self.converge.build_train_cmd(spec, root=ROOT)
            self.assertEqual(cmd[cmd.index("--weight-decay") + 1], "0.01")

            default_args = self.converge.parse_converge_args(
                [
                    "--preset",
                    "legacy",
                    "--start-checkpoint",
                    "artifacts/parent.pt",
                    "--segments-dir",
                    str(tmp_path),
                    "--progress-out",
                    str(tmp_path / "progress.json"),
                    "--steering-report-out",
                    str(tmp_path / "steering.txt"),
                ],
                physical_cores=8,
            )
            self.assertIsNone(default_args.weight_decay)
            self.assertNotIn("--weight-decay", self.converge._extra_v32a_train_flags(default_args))

        for bad in ("-0.01", "nan", "inf"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.converge.parse_converge_args(
                        ["--preset", "legacy", "--weight-decay", bad],
                        physical_cores=8,
                    )
        for bad_bool in (True, False):
            with self.subTest(bad_bool=bad_bool):
                with self.assertRaises(ValueError):
                    self.converge.validate_weight_decay_arg(
                        SimpleNamespace(weight_decay=bad_bool)
                    )
        self.assertIsNone(
            self.converge.validate_weight_decay_arg(
                SimpleNamespace(weight_decay=None)
            )
        )
        self.assertEqual(
            self.converge.validate_weight_decay_arg(
                SimpleNamespace(weight_decay=0.0)
            ),
            0.0,
        )

    def test_train_parser_exposes_weight_decay_default_zero_ast(self) -> None:
        source = (ROOT / "scripts/train_token_ppo.py").read_text(encoding="utf-8") + (
            "\n" + (ROOT / "src/balatro_fsd/training/cli_parser.py").read_text(encoding="utf-8")
        )
        tree = ast.parse(source)
        found = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "add_argument" or not node.args:
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and first.value == "--weight-decay":
                found = True
                keywords = {kw.arg: kw.value for kw in node.keywords}
                self.assertIsInstance(keywords.get("type"), ast.Name)
                self.assertEqual(keywords["type"].id, "float")
                self.assertIsInstance(keywords.get("default"), ast.Constant)
                self.assertEqual(keywords["default"].value, 0.0)
        self.assertTrue(found, "--weight-decay parser argument missing")
        ppo_source = (ROOT / "src/balatro_fsd/training/ppo_trainer.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("base_weight_decay=base_weight_decay,", ppo_source)
        self.assertNotIn("base_weight_decay=0.0,\n    )", ppo_source)
        self.assertIn("validate_weight_decay_arg(args)", ppo_source)

    @unittest.skipIf(checkpoint_compare is None, "numpy/native required")
    def test_checkpoint_compare_signature_deck_default(self) -> None:
        assert checkpoint_compare is not None
        sig = inspect.signature(checkpoint_compare.evaluate_checkpoint)
        self.assertEqual(sig.parameters["deck"].default, "b_red")

    def test_checkpoint_compare_deck_param_default_and_source(self) -> None:
        src = (ROOT / "src/balatro_fsd/eval/checkpoint_compare.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('deck: str = "b_red"', src)
        self.assertIn("deck=deck_key,", src)
        self.assertNotIn('deck="b_red",\n        back=None', src)
        cmp_src = (ROOT / "scripts/compare_checkpoints.py").read_text(encoding="utf-8")
        self.assertIn('"--deck"', cmp_src)
        self.assertIn('default="b_red"', cmp_src)
        self.assertIn("deck=str(args.deck)", cmp_src)

    @unittest.skipIf(torch is None or ppo_trainer is None, "torch+numpy required")
    def test_weight_decay_optimizer_default_and_validation(self) -> None:
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(3)
        model = BalatroEntityTokenTransformer(
            num_layers=1,
            d_model=64,
            nhead=2,
            dim_feedforward=64,
            dropout=0.0,
            obs_version="v11_zero_drop_p2",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            critic_mode="hl_gauss",
            critic_num_bins=5,
            use_bf16_autocast=False,
        )
        keys_before = list(model.state_dict().keys())
        opt_default = ppo_trainer.build_ppo_optimizer(
            model, lr=1.0e-3, device=torch.device("cpu")
        )
        self.assertEqual(len(opt_default.param_groups), 1)
        self.assertEqual(float(opt_default.param_groups[0]["weight_decay"]), 0.0)
        self.assertEqual(list(model.state_dict().keys()), keys_before)
        opt_wd = ppo_trainer.build_ppo_optimizer(
            model,
            lr=1.0e-3,
            device=torch.device("cpu"),
            base_weight_decay=0.01,
        )
        self.assertEqual(float(opt_wd.param_groups[0]["weight_decay"]), 0.01)
        self.assertEqual(list(model.state_dict().keys()), keys_before)
        for bad in (-0.01, float("nan"), float("inf"), True, False):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ppo_trainer.build_ppo_optimizer(
                        model,
                        lr=1.0e-3,
                        device=torch.device("cpu"),
                        base_weight_decay=bad,
                    )
                with self.assertRaises(ValueError):
                    ppo_trainer.validate_weight_decay_arg(
                        SimpleNamespace(weight_decay=bad)
                    )
        self.assertEqual(
            ppo_trainer.validate_weight_decay_arg(SimpleNamespace()), 0.0
        )
        self.assertEqual(
            ppo_trainer.validate_weight_decay_arg(SimpleNamespace(weight_decay=None)),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
