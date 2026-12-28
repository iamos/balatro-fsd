"""CPU-only tests for scripts/verify_sim2sim_diff.py and diff helpers."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.player_view_adapter import PlayerViewAdapter

REPO = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO / "scripts" / "verify_sim2sim_diff.py"
FIXTURES = REPO / "tests" / "fixtures"
PLAYER_VIEW_SHOP = FIXTURES / "player_view" / "player_view_shop.json"
SIM_STATE_SHOP = FIXTURES / "player_view" / "sim_state_shop.json"
SHOP_FIXTURE = FIXTURES / "shop.json"


def _load_script_module() -> Any:
    import sys

    spec = importlib.util.spec_from_file_location("verify_sim2sim_diff", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run_cli(module: Any, argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = module.main(argv)
    return rc, out.getvalue(), err.getvalue()


class Sim2SimDiffTest(unittest.TestCase):
    def setUp(self) -> None:
        self.module = _load_script_module()
        self.temp_dir = Path(tempfile.mkdtemp(prefix="fsd_sim2sim_"))
        self.addCleanup(lambda: shutil.rmtree(self.temp_dir, ignore_errors=True))

    def _write_json(self, name: str, payload: Any) -> Path:
        path = self.temp_dir / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_matching_fixture_text_json_and_save_adapted(self) -> None:
        result = self.module.verify_sim2sim(PLAYER_VIEW_SHOP, SIM_STATE_SHOP)
        self.assertTrue(result.ok)
        self.assertEqual(result.differences, [])
        self.assertEqual(result.counts, {"missing": 0, "extra": 0, "mismatch": 0})
        self.assertGreater(result.compared_fields, 200)
        text = self.module.format_diff_text(result)
        self.assertIn("[PASS] sim2sim diff:", text)
        self.assertIn("0 differences", text)

        rc, out, err = _run_cli(
            self.module,
            ["--player-view", str(PLAYER_VIEW_SHOP), "--sim-state", str(SIM_STATE_SHOP)],
        )
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertIn("[PASS]", out)

        adapted_path = self.temp_dir / "adapted.json"
        rc, out, _err = _run_cli(
            self.module,
            [
                "--player-view",
                str(PLAYER_VIEW_SHOP),
                "--sim-state",
                str(SIM_STATE_SHOP),
                "--json",
                "--save-adapted",
                str(adapted_path),
            ],
        )
        self.assertEqual(rc, 0)
        payload = json.loads(out)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["counts"], {"missing": 0, "extra": 0, "mismatch": 0})
        self.assertEqual(payload["differences"], [])
        self.assertTrue(adapted_path.exists())
        adapted = json.loads(adapted_path.read_text(encoding="utf-8"))
        self.assertIn("snapshot", adapted)
        self.assertIn("mask", adapted)
        self.assertFalse(any(p.name.endswith(".tmp") for p in self.temp_dir.iterdir()))

    def test_mismatch_reports_field_and_exits_nonzero(self) -> None:
        sim = json.loads(SIM_STATE_SHOP.read_text(encoding="utf-8"))
        bad = copy.deepcopy(sim)
        bad["snapshot"]["dollars"] = 10
        bad_path = self._write_json("sim_bad_dollars.json", bad)
        result = self.module.verify_sim2sim(PLAYER_VIEW_SHOP, bad_path)
        self.assertFalse(result.ok)
        by_path = {d.path: d for d in result.differences}
        self.assertIn("snapshot.dollars", by_path)
        diff = by_path["snapshot.dollars"]
        self.assertEqual(diff.kind, "mismatch")
        self.assertEqual(diff.simulator, 10)
        self.assertEqual(diff.captured, 9)
        text = self.module.format_diff_text(result)
        self.assertIn("[MISMATCH] snapshot.dollars", text)
        self.assertIn("simulator=10", text)
        self.assertIn("captured=9", text)

        rc, out, _err = _run_cli(
            self.module,
            ["--player-view", str(PLAYER_VIEW_SHOP), "--sim-state", str(bad_path)],
        )
        self.assertEqual(rc, 1)
        self.assertIn("[FAIL]", out)
        self.assertIn("mismatch=1", out)

        rc_json, out_json, _err = _run_cli(
            self.module,
            [
                "--player-view",
                str(PLAYER_VIEW_SHOP),
                "--sim-state",
                str(bad_path),
                "--json",
            ],
        )
        self.assertEqual(rc_json, 1)
        payload = json.loads(out_json)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["counts"]["mismatch"], 1)
        self.assertEqual(payload["differences"][0]["path"], "snapshot.dollars")

    def test_mask_mismatch_and_no_mask_option(self) -> None:
        sim = json.loads(SIM_STATE_SHOP.read_text(encoding="utf-8"))
        bad = copy.deepcopy(sim)
        bad["mask"]["can_reroll"] = False
        bad_path = self._write_json("sim_bad_mask.json", bad)
        result = self.module.verify_sim2sim(PLAYER_VIEW_SHOP, bad_path)
        self.assertFalse(result.ok)
        self.assertIn(
            ("mask.can_reroll", "mismatch"),
            [(d.path, d.kind) for d in result.differences],
        )
        result_nomask = self.module.verify_sim2sim(
            PLAYER_VIEW_SHOP, bad_path, compare_mask=False
        )
        self.assertTrue(result_nomask.ok)
        rc, out, _err = _run_cli(
            self.module,
            [
                "--player-view",
                str(PLAYER_VIEW_SHOP),
                "--sim-state",
                str(bad_path),
                "--no-mask",
            ],
        )
        self.assertEqual(rc, 0)
        self.assertIn("[PASS]", out)

    def test_missing_player_view_field_reports_missing(self) -> None:
        view = json.loads(PLAYER_VIEW_SHOP.read_text(encoding="utf-8"))
        bad = copy.deepcopy(view)
        del bad["game"]["dollars"]
        bad_path = self._write_json("player_view_missing_dollars.json", bad)
        result = self.module.verify_sim2sim(bad_path, SIM_STATE_SHOP)
        self.assertFalse(result.ok)
        self.assertTrue(result.errors)
        paths = [(d.path, d.kind) for d in result.differences]
        self.assertIn(("player_view.game.dollars", "missing"), paths)
        self.assertGreaterEqual(result.counts["missing"], 1)
        rc, out, _err = _run_cli(
            self.module,
            [
                "--player-view",
                str(bad_path),
                "--sim-state",
                str(SIM_STATE_SHOP),
                "--json",
            ],
        )
        self.assertEqual(rc, 1)
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertGreaterEqual(payload["counts"]["missing"], 1)
        self.assertTrue(any("game.dollars" in err for err in payload["errors"]))

    def test_missing_and_extra_fields_in_recursive_diff(self) -> None:
        module = self.module
        differences: list[Any] = []
        compared = module.diff_values(
            {"a": 1, "b": {"c": 2}, "items": [1, 2, 3]},
            {"a": 1, "d": 4, "items": [1, 3]},
            path="snapshot",
            differences=differences,
        )
        self.assertGreater(compared, 0)
        kinds = {(d.path, d.kind): d for d in differences}
        self.assertEqual(kinds[("snapshot.b", "missing")].simulator, {"c": 2})
        self.assertEqual(kinds[("snapshot.d", "extra")].captured, 4)
        # Index 1: expected 2, actual 3 -> mismatch; index 2 expected 3 missing.
        self.assertEqual(kinds[("snapshot.items[1]", "mismatch")].simulator, 2)
        self.assertEqual(kinds[("snapshot.items[1]", "mismatch")].captured, 3)
        self.assertEqual(kinds[("snapshot.items[2]", "missing")].simulator, 3)
        # Simulator state missing a required snapshot field -> extra in captured.
        sim = json.loads(SIM_STATE_SHOP.read_text(encoding="utf-8"))
        bad = copy.deepcopy(sim)
        del bad["snapshot"]["chips"]
        bad_path = self._write_json("sim_missing_chips.json", bad)
        result = module.verify_sim2sim(PLAYER_VIEW_SHOP, bad_path)
        self.assertFalse(result.ok)
        self.assertIn(
            ("snapshot.chips", "extra"),
            [(d.path, d.kind) for d in result.differences],
        )

    def test_plain_snapshot_and_simulator_player_view_inputs(self) -> None:
        sim = json.loads(SIM_STATE_SHOP.read_text(encoding="utf-8"))
        plain_path = self._write_json("plain_snapshot.json", sim["snapshot"])
        result = self.module.verify_sim2sim(PLAYER_VIEW_SHOP, plain_path)
        self.assertTrue(result.ok)
        # Simulator PlayerView input goes through the same adapter path.
        result2 = self.module.verify_sim2sim(PLAYER_VIEW_SHOP, PLAYER_VIEW_SHOP)
        self.assertTrue(result2.ok)
        self.assertEqual(result2.counts, {"missing": 0, "extra": 0, "mismatch": 0})

    def test_stale_f1_fixture_round_cards_reported(self) -> None:
        stale_payload = json.loads(SHOP_FIXTURE.read_text(encoding="utf-8"))
        stale_payload["snapshot"].update(
            {
                "round_idol_suit": "Spades",
                "round_idol_rank": 5,
                "round_mail_rank": 4,
                "round_ancient_suit": "Clubs",
                "round_castle_suit": "Spades",
            }
        )
        stale_path = self._write_json("stale_shop_f1.json", stale_payload)
        result = self.module.verify_sim2sim(PLAYER_VIEW_SHOP, stale_path)
        self.assertFalse(result.ok)
        by_path = {d.path: d for d in result.differences}
        for field in (
            "snapshot.round_idol_suit",
            "snapshot.round_idol_rank",
            "snapshot.round_mail_rank",
            "snapshot.round_ancient_suit",
            "snapshot.round_castle_suit",
        ):
            self.assertIn(field, by_path)
            self.assertIn(by_path[field].kind, ("mismatch", "extra"))
        # Mask still matches canonical shop fixture.
        self.assertFalse(any(d.path.startswith("mask.") for d in result.differences))

    def test_cli_invalid_inputs_return_two_without_traceback(self) -> None:
        rc, _out, err = _run_cli(
            self.module,
            [
                "--player-view",
                str(self.temp_dir / "missing.json"),
                "--sim-state",
                str(SIM_STATE_SHOP),
            ],
        )
        self.assertEqual(rc, 2)
        self.assertIn("[FAIL]", err)
        bad_json = self.temp_dir / "bad.json"
        bad_json.write_text("{not json", encoding="utf-8")
        rc2, _out2, err2 = _run_cli(
            self.module,
            ["--player-view", str(bad_json), "--sim-state", str(SIM_STATE_SHOP)],
        )
        self.assertEqual(rc2, 2)
        self.assertIn("[FAIL]", err2)
        wrong_format = self._write_json("wrong_format.json", {"format": "other"})
        rc3, _out3, err3 = _run_cli(
            self.module,
            ["--player-view", str(wrong_format), "--sim-state", str(SIM_STATE_SHOP)],
        )
        self.assertEqual(rc3, 2)
        self.assertIn("[FAIL]", err3)
        rc4, _out4, err4 = _run_cli(
            self.module,
            [
                "--player-view",
                str(PLAYER_VIEW_SHOP),
                "--sim-state",
                str(SIM_STATE_SHOP),
                "--float-tol",
                "-1",
            ],
        )
        self.assertEqual(rc4, 2)
        self.assertIn("[FAIL]", err4)

    def test_float_tolerance_and_ndjson_capture_input(self) -> None:
        module = self.module
        diffs: list[Any] = []
        module.diff_values(
            {"x": 1.0},
            {"x": 1.0 + 5e-7},
            path="snapshot",
            float_tol=1e-6,
            differences=diffs,
        )
        self.assertEqual(diffs, [])
        module.diff_values(
            {"x": 1.0},
            {"x": 1.0 + 5e-7},
            path="snapshot",
            float_tol=0.0,
            differences=diffs,
        )
        self.assertEqual(len(diffs), 1)
        self.assertEqual(diffs[0].kind, "mismatch")
        # Captured NDJSON file: last valid PlayerView line is read.
        view = json.loads(PLAYER_VIEW_SHOP.read_text(encoding="utf-8"))
        old = copy.deepcopy(view)
        old["game"]["dollars"] = 1
        ndjson = self.temp_dir / "capture.ndjson"
        ndjson.write_text(
            json.dumps(old, separators=(",", ":")) + "\n" + json.dumps(view) + "\n",
            encoding="utf-8",
        )
        result = module.verify_sim2sim(ndjson, SIM_STATE_SHOP)
        self.assertTrue(result.ok)

    def test_hidden_sort_id_ignored_by_default(self) -> None:
        view = json.loads(PLAYER_VIEW_SHOP.read_text(encoding="utf-8"))
        card = copy.deepcopy(view["shop"]["jokers"][1])
        card.update(
            {
                "key": "c_base",
                "front": "H_A",
                "suit": "Hearts",
                "rank": "Ace",
                "edition": None,
                "seal": None,
                "debuff": False,
                "cost": 1,
                "sell_cost": 1,
                "face_down": False,
                "forced": False,
                "shaking": False,
                "sellable": False,
                "shape": None,
            }
        )
        view["hand"] = [card]
        view["phase"] = "selecting_hand"
        view["blind"] = {
            "key": "bl_small",
            "name": "Small Blind",
            "chips": 300,
            "mult": 1,
            "dollars": 3,
            "boss": False,
            "disabled": False,
            "eye_hands": [],
            "mouth_hand": None,
        }
        view["game"]["blind_on_deck"] = "Small"
        player_path = self._write_json("player_view_hand.json", view)
        snapshot, mask = PlayerViewAdapter().translate(view)
        sim_snapshot = copy.deepcopy(snapshot)
        sim_snapshot["hand"][0]["sort_id"] = 987654
        sim_path = self._write_json(
            "sim_sort_id.json", {"snapshot": sim_snapshot, "mask": mask}
        )
        result = self.module.verify_sim2sim(player_path, sim_path)
        self.assertTrue(result.ok)
        strict = self.module.verify_sim2sim(
            player_path, sim_path, compare_sort_id=True
        )
        self.assertFalse(strict.ok)
        self.assertIn(
            ("snapshot.hand[0].sort_id", "mismatch"),
            [(d.path, d.kind) for d in strict.differences],
        )


if __name__ == "__main__":
    unittest.main()
