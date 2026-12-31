"""Tests for PlayerView ability.extra normalization and Win11 PIMC default."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import unittest
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests" / "fixtures" / "player_view" / "player_view_shop.json"
SETUP_ZERO_SHELL = REPO / "scripts" / "win11" / "setup_zero_shell.py"


def _load_real_native() -> Any | None:
    try:
        from balatro_fsd import _native

        return _native
    except Exception:
        pass
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        common = Path(proc.stdout.strip())
        if not common.is_absolute():
            common = (REPO / common).resolve()
        native_dir = common.parent / "src" / "balatro_fsd"
        if not any(native_dir.glob("_native*.so")):
            return None
        import balatro_fsd

        path_str = str(native_dir)
        if path_str not in balatro_fsd.__path__:
            balatro_fsd.__path__.append(path_str)
        from balatro_fsd import _native

        return _native
    except Exception:
        return None


def _load_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _with_shop_joker(
    view: dict[str, Any], key: str, extra: Any
) -> dict[str, Any]:
    out = copy.deepcopy(view)
    card = copy.deepcopy(out["shop"]["jokers"][1])
    card["key"] = key
    card["ability"] = dict(card["ability"])
    card["ability"]["extra"] = extra
    out["shop"]["jokers"].append(card)
    return out


def _last_shop_extra(view: dict[str, Any]) -> Any:
    return view["shop"]["jokers"][-1]["ability"]["extra"]


def _max_abs_diff(left: Any, right: Any) -> float:
    if isinstance(left, bool) or isinstance(right, bool):
        return 0.0 if left is right else float("inf")
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right))
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return float("inf")
        return max((_max_abs_diff(left[k], right[k]) for k in left), default=0.0)
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return float("inf")
        return max(
            (_max_abs_diff(a, b) for a, b in zip(left, right, strict=True)),
            default=0.0,
        )
    return 0.0 if left == right else float("inf")


class AbilityExtraNormalizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from balatro_fsd.strategy import rl_policy

        cls.rl_policy = rl_policy

    def test_unregistered_keys_removed_and_missing_keys_defaulted(self) -> None:
        view = _with_shop_joker(
            _load_fixture(),
            "j_castle",
            {"chip_mod": 3, "chips": 0, "mod_extra_key": 99},
        )
        original = copy.deepcopy(view)
        normalized = self.rl_policy._normalize_player_view_ability_extra(view)
        self.assertEqual(_last_shop_extra(normalized), {"chip_mod": 3, "chips": 0})
        self.assertEqual(view, original)
        self.assertEqual(_last_shop_extra(view), {"chip_mod": 3, "chips": 0, "mod_extra_key": 99})

        missing = _with_shop_joker(_load_fixture(), "j_castle", {"chips": 7})
        normalized_missing = self.rl_policy._normalize_player_view_ability_extra(missing)
        self.assertEqual(
            _last_shop_extra(normalized_missing), {"chip_mod": 3, "chips": 7}
        )

    def test_type_mismatch_and_int_float_values_normalized(self) -> None:
        view = _with_shop_joker(
            _load_fixture(), "j_castle", {"chip_mod": "3", "chips": None}
        )
        normalized = self.rl_policy._normalize_player_view_ability_extra(view)
        self.assertEqual(_last_shop_extra(normalized), {"chip_mod": 3, "chips": 0})

        float_view = _with_shop_joker(
            _load_fixture(), "j_bloodstone", {"Xmult": 1, "odds": 2.0}
        )
        float_norm = self.rl_policy._normalize_player_view_ability_extra(float_view)
        self.assertIs(float_norm, float_view)
        scalar_float = _with_shop_joker(_load_fixture(), "c_hermit", 20.0)
        self.assertIs(
            self.rl_policy._normalize_player_view_ability_extra(scalar_float),
            scalar_float,
        )

        scalar = _with_shop_joker(_load_fixture(), "c_deja_vu", "Blue")
        scalar_norm = self.rl_policy._normalize_player_view_ability_extra(scalar)
        self.assertEqual(_last_shop_extra(scalar_norm), "Red")

        table_on_scalar = _with_shop_joker(
            _load_fixture(), "c_hermit", {"mult": 1}
        )
        scalar_center_norm = self.rl_policy._normalize_player_view_ability_extra(
            table_on_scalar
        )
        self.assertEqual(_last_shop_extra(scalar_center_norm), 20)

        number_on_table = _with_shop_joker(_load_fixture(), "j_castle", 5)
        table_center_norm = self.rl_policy._normalize_player_view_ability_extra(
            number_on_table
        )
        self.assertEqual(
            _last_shop_extra(table_center_norm), {"chip_mod": 3, "chips": 0}
        )

        nil_center = _with_shop_joker(_load_fixture(), "c_fool", 5)
        nil_center_norm = self.rl_policy._normalize_player_view_ability_extra(
            nil_center
        )
        self.assertIsNone(_last_shop_extra(nil_center_norm))

    def test_table_extra_missing_or_null_gets_center_defaults(self) -> None:
        absent = _with_shop_joker(_load_fixture(), "j_castle", None)
        absent["shop"]["jokers"][-1]["ability"].pop("extra", None)
        null = _with_shop_joker(_load_fixture(), "j_castle", None)
        for label, view in (("absent", absent), ("null", null)):
            with self.subTest(label=label):
                original = copy.deepcopy(view)
                normalized = self.rl_policy._normalize_player_view_ability_extra(
                    view
                )
                self.assertEqual(
                    _last_shop_extra(normalized), {"chip_mod": 3, "chips": 0}
                )
                self.assertEqual(view, original)


class NativeExtraGuardIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        native = _load_real_native()
        if native is None:
            raise unittest.SkipTest("_native unavailable")
        if not callable(
            getattr(native, "encode_live_frame_from_player_view_json", None)
        ):
            raise unittest.SkipTest("encode_live_frame_from_player_view_json missing")
        from balatro_fsd.strategy import rl_policy

        cls.native = native
        cls.rl_policy = rl_policy

    def test_native_accepts_mod_extra_key_and_type_mismatch(self) -> None:
        view = _with_shop_joker(
            _load_fixture(),
            "j_castle",
            {"chip_mod": "3", "chips": None, "mod_extra_key": 99},
        )
        view = _with_shop_joker(view, "j_seance", {"poker_hand": 7})
        canonical = _with_shop_joker(
            _load_fixture(), "j_castle", {"chip_mod": 3, "chips": 0}
        )
        canonical = _with_shop_joker(
            canonical, "j_seance", {"poker_hand": "Straight Flush"}
        )
        original = copy.deepcopy(view)
        # Native sanitizes mismatched values to center defaults and ignores the
        # unregistered mod key instead of raising or leaking it into scoring.
        raw = self.native.encode_live_frame_from_player_view_json(
            json.dumps(original),
            obs_version="v11_zero_drop_p2",
            include_joker_reorder=False,
            include_physics_probe=True,
        )
        raw_canonical = self.native.encode_live_frame_from_player_view_json(
            json.dumps(canonical),
            obs_version="v11_zero_drop_p2",
            include_joker_reorder=False,
            include_physics_probe=True,
        )
        payload_raw = json.loads(raw)
        payload_canonical = json.loads(raw_canonical)
        self.assertEqual(_max_abs_diff(payload_raw, payload_canonical), 0.0)
        self.assertEqual(payload_raw, payload_canonical)
        payload, reason = self.rl_policy.encode_live_frame_from_player_view_native(
            view, obs_version="v11_zero_drop_p2"
        )
        self.assertEqual(reason, "")
        self.assertIsNotNone(payload)
        self.assertEqual(_max_abs_diff(payload, payload_canonical), 0.0)
        self.assertEqual(view, original)

    def test_native_accepts_absent_or_null_table_extra(self) -> None:
        absent = _with_shop_joker(_load_fixture(), "j_castle", None)
        absent["shop"]["jokers"][-1]["ability"].pop("extra", None)
        null = _with_shop_joker(_load_fixture(), "j_castle", None)
        for label, view in (("absent", absent), ("null", null)):
            with self.subTest(label=label):
                original = copy.deepcopy(view)
                payload, reason = (
                    self.rl_policy.encode_live_frame_from_player_view_native(
                        view, obs_version="v11_zero_drop_p2"
                    )
                )
                self.assertEqual(reason, "")
                self.assertIsNotNone(payload)
                self.assertEqual(view, original)

    def test_unrecoverable_input_falls_back_without_leaking_exceptions(self) -> None:
        view = _with_shop_joker(_load_fixture(), "j_mod_not_registered", {"a": 1})
        payload, reason = self.rl_policy.encode_live_frame_from_player_view_native(
            view, obs_version="v11_zero_drop_p2"
        )
        self.assertIsNone(payload)
        self.assertTrue(reason.startswith("native_error:ValueError:"), reason)

    def test_vanilla_player_view_identical_native_output(self) -> None:
        view = _with_shop_joker(
            _load_fixture(), "j_castle", {"chip_mod": 3, "chips": 0}
        )
        view = _with_shop_joker(view, "j_bloodstone", {"Xmult": 1.5, "odds": 2})
        view = _with_shop_joker(view, "c_deja_vu", "Red")
        original = copy.deepcopy(view)
        normalized = self.rl_policy._normalize_player_view_ability_extra(view)
        self.assertIs(normalized, view)
        self.assertEqual(view, original)
        payload_guard, reason = self.rl_policy.encode_live_frame_from_player_view_native(
            view, obs_version="v11_zero_drop_p2"
        )
        self.assertEqual(reason, "")
        self.assertIsNotNone(payload_guard)
        raw = self.native.encode_live_frame_from_player_view_json(
            json.dumps(original),
            obs_version="v11_zero_drop_p2",
            include_joker_reorder=False,
            include_physics_probe=True,
        )
        payload_raw = json.loads(raw)
        self.assertEqual(payload_guard, payload_raw)
        self.assertEqual(_max_abs_diff(payload_guard, payload_raw), 0.0)


class SetupZeroShellOverlapDefaultTest(unittest.TestCase):
    def _load_module(self) -> Any:
        spec = importlib.util.spec_from_file_location(
            "setup_zero_shell_extra_guard", SETUP_ZERO_SHELL
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_live_overlap_pimc_defaults_false_everywhere(self) -> None:
        mod = self._load_module()
        cfg = mod.build_hud_config(REPO)
        self.assertIs(cfg["live_overlap_pimc"], False)
        vbs = mod.build_launch_vbs(
            cfg, r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD"
        )
        self.assertNotIn("--live-overlap-pimc", vbs)

        legacy_cfg = {
            key: value for key, value in cfg.items() if key != "live_overlap_pimc"
        }
        legacy_vbs = mod.build_launch_vbs(
            legacy_cfg, r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD"
        )
        self.assertNotIn("--live-overlap-pimc", legacy_vbs)

        cfg_on = mod.build_hud_config(REPO, live_overlap_pimc=True)
        self.assertIs(cfg_on["live_overlap_pimc"], True)
        vbs_on = mod.build_launch_vbs(
            cfg_on, r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD"
        )
        self.assertIn("--live-overlap-pimc", vbs_on)
        self.assertIs(mod.build_parser().parse_args([]).live_overlap_pimc, False)


if __name__ == "__main__":
    unittest.main()
