"""CPU-only unit tests for `--critic-source p_win_prob` in `scripts/eval_shop_search.py`."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
    import torch

    HAS_TORCH_STACK = True
except ModuleNotFoundError:  # pragma: no cover - lightweight env without torch/numpy
    HAS_TORCH_STACK = False

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "eval_shop_search.py"


def _load_module():
    stub_inserted = False
    if "balatro_fsd._native" not in sys.modules:
        try:
            import balatro_fsd._native  # noqa: F401
        except ModuleNotFoundError:
            stub = types.ModuleType("balatro_fsd._native")
            stub.NativeEvalArena = object
            stub.encode_entity_tokens_json = None
            stub.estimate_boss_impact_json = None
            sys.modules["balatro_fsd._native"] = stub
            stub_inserted = True
    try:
        spec = importlib.util.spec_from_file_location("eval_shop_search_pwin_mod", SCRIPT_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if stub_inserted:
            sys.modules.pop("balatro_fsd._native", None)


def _dummy_eval_result() -> dict:
    return {
        "wins": 1,
        "win_rate_pct": 100.0,
        "mean_ante": 8.0,
        "mean_steps": 100.0,
        "refused_actions": 0,
        "softlocks": 0,
    }


@unittest.skipUnless(HAS_TORCH_STACK, "requires torch and numpy")
class TestShopSearchPWinProb(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_module()

    def test_critic_source_choices(self) -> None:
        self.assertEqual(
            self.mod.CRITIC_SOURCE_CHOICES,
            ("value_head", "critic_base", "p_win_prob"),
        )

    def test_cli_accepts_p_win_prob_and_records_in_report(self) -> None:
        fake_model = SimpleNamespace(
            policy_head_mode="pointer_v1",
            use_p_win_head=True,
            p_win_calib_head=torch.nn.Linear(4, 1),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "report.json"
            argv = [
                "eval_shop_search.py",
                "--device",
                "cpu",
                "--mode",
                "search",
                "--critic-source",
                "p_win_prob",
                "--out",
                str(out_path),
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(
                    self.mod, "_load_model", return_value=(fake_model, {"use_p_win_head": True})
                ),
                mock.patch.object(self.mod, "check_fixture_logit_parity", return_value=0.0),
                mock.patch.object(
                    self.mod, "_run_eval", return_value=_dummy_eval_result()
                ) as mock_eval,
            ):
                self.mod.main()

            self.assertEqual(mock_eval.call_args.kwargs["args"].critic_source, "p_win_prob")
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(report["algorithm"]["critic_source"], "p_win_prob")

    def test_cli_rejects_p_win_prob_without_head(self) -> None:
        fake_model = SimpleNamespace(
            policy_head_mode="pointer_v1",
            use_p_win_head=False,
            p_win_calib_head=None,
        )
        argv = [
            "eval_shop_search.py",
            "--device",
            "cpu",
            "--mode",
            "search",
            "--critic-source",
            "p_win_prob",
        ]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(self.mod, "_load_model", return_value=(fake_model, {})),
            self.assertRaisesRegex(ValueError, "use_p_win_head=True"),
        ):
            self.mod.main()

    def test_cli_rejects_invalid_critic_source(self) -> None:
        argv = [
            "eval_shop_search.py",
            "--device",
            "cpu",
            "--critic-source",
            "invalid_mode",
        ]
        with mock.patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
            self.mod.main()

    def test_public_values_all_three_modes(self) -> None:
        base_layer = torch.nn.Linear(3, 1)
        with torch.no_grad():
            base_layer.weight.copy_(torch.tensor([[1.0, 2.0, 3.0]]))
            base_layer.bias.copy_(torch.tensor([0.5]))
        model = SimpleNamespace(critic_mlp=SimpleNamespace(base=base_layer))

        val_features = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]], dtype=torch.float32)
        value_t = torch.tensor([0.1234567, 0.654321], dtype=torch.float32)
        p_win_t = torch.tensor([0.22, 0.88], dtype=torch.float32)
        out = {
            "value": value_t,
            "val_features": val_features,
            "p_win_prob": p_win_t,
        }

        v_head = self.mod._public_values(model, out, "value_head")
        self.assertEqual(v_head.dtype, np.float32)
        self.assertEqual(v_head.shape, (2,))
        self.assertTrue(np.array_equal(v_head, value_t.numpy()))

        v_base = self.mod._public_values(model, out, "critic_base")
        expected_base = np.array([1.5, 5.5], dtype=np.float32)
        self.assertEqual(v_base.dtype, np.float32)
        self.assertEqual(v_base.shape, (2,))
        self.assertTrue(np.array_equal(v_base, expected_base))

        v_pwin = self.mod._public_values(model, out, "p_win_prob")
        self.assertEqual(v_pwin.dtype, np.float32)
        self.assertEqual(v_pwin.shape, (2,))
        self.assertTrue(np.array_equal(v_pwin, p_win_t.numpy()))

    def test_public_values_p_win_prob_shape_and_dtype_normalization(self) -> None:
        model = SimpleNamespace()
        for tensor, expected_shape in (
            (torch.tensor([0.4], dtype=torch.float32), (1,)),
            (torch.tensor([[0.4]], dtype=torch.float32), (1,)),
            (torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64), (3,)),
            (torch.tensor([[0.1], [0.5], [0.9]], dtype=torch.float64), (3,)),
        ):
            vals = self.mod._public_values(model, {"p_win_prob": tensor}, "p_win_prob")
            self.assertEqual(vals.dtype, np.float32)
            self.assertEqual(vals.shape, expected_shape)

    def test_public_values_p_win_prob_missing_or_none_raises(self) -> None:
        model = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, "p_win_prob"):
            self.mod._public_values(model, {"value": torch.tensor([0.2])}, "p_win_prob")
        with self.assertRaisesRegex(ValueError, "p_win_prob"):
            self.mod._public_values(
                model, {"value": torch.tensor([0.2]), "p_win_prob": None}, "p_win_prob"
            )

    def test_public_values_p_win_prob_non_finite_raises(self) -> None:
        model = SimpleNamespace()
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                self.mod._public_values(
                    model,
                    {"p_win_prob": torch.tensor([0.5, bad], dtype=torch.float32)},
                    "p_win_prob",
                )

    def test_end_to_end_mock_model_scoring_pwin_vs_value_head(self) -> None:
        # State 0 (base NextRound): high discounted value (0.45), low calibrated p_win (0.20).
        # State 1 (1-ply BuyCard): lower discounted value (0.40), high calibrated p_win (0.75).
        class _MockModel:
            policy_head_mode = "pointer_v1"
            use_p_win_head = True
            use_physics_skip = False

            def __call__(self, g_s, grp_s, cat_s, pad_s, *, compute_pointer_entity=False):
                del grp_s, cat_s, pad_s, compute_pointer_entity
                idx = g_s[:, 0].long()
                values = torch.tensor([0.45, 0.40], dtype=torch.float32)[idx]
                p_win = torch.tensor([0.20, 0.75], dtype=torch.float32)[idx]
                return {"value": values, "p_win_prob": p_win}

        model = _MockModel()
        g = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
        grp = [torch.zeros((2, 1), dtype=torch.float32)]
        cat = torch.zeros((2, 1), dtype=torch.int64)
        pad = torch.zeros((2, 1), dtype=torch.uint8)

        with mock.patch.object(
            self.mod,
            "slice_token_inputs_for_model",
            side_effect=lambda _m, a, b, c, d: (a, b, c, d),
        ):
            out = self.mod._forward_tokens_opt(
                model, g, grp, cat, pad, compute_pointer_entity=False
            )

        vals_vhead = self.mod._public_values(model, out, "value_head")
        vals_pwin = self.mod._public_values(model, out, "p_win_prob")

        res_vhead = self.mod.select_shop_action_symmetric(
            base_key=(10, 0),
            base_value=float(vals_vhead[0]),
            base_log_pi=math.log(0.55),
            sim_1ply={(5, 31): float(vals_vhead[1])},
            sim_1ply_log_pi={(5, 31): math.log(0.45)},
            sim_2ply={},
            sim_2ply_log_pi={},
            unsim_log_pi={(10, 0): math.log(0.55)},
            tau=0.10,
            margin=0.05,
        )
        res_pwin = self.mod.select_shop_action_symmetric(
            base_key=(10, 0),
            base_value=float(vals_pwin[0]),
            base_log_pi=math.log(0.55),
            sim_1ply={(5, 31): float(vals_pwin[1])},
            sim_1ply_log_pi={(5, 31): math.log(0.45)},
            sim_2ply={},
            sim_2ply_log_pi={},
            unsim_log_pi={(10, 0): math.log(0.55)},
            tau=0.10,
            margin=0.05,
        )

        # value_head keeps baseline (10, 0); p_win_prob overrides to BuyCard (5, 31).
        self.assertEqual(res_vhead[0], (10, 0))
        self.assertFalse(res_vhead[3])
        self.assertEqual(res_pwin[0], (5, 31))
        self.assertEqual(res_pwin[2], "1ply")
        self.assertTrue(res_pwin[3])


if __name__ == "__main__":
    unittest.main()
