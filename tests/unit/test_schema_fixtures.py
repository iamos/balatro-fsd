import json
import unittest
from pathlib import Path

from balatro_fsd.schema import (
    SCHEMA_VERSION,
    ActionDecision,
    OperationMode,
    PhaseKind,
    validate_mask_dict,
    validate_snapshot_dict,
)
from balatro_fsd.strategy.base import UXGuard

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
PHASES = ["blind_select", "selecting_hand", "round_eval", "shop", "pack_opening"]


class SchemaFixturesUnitTest(unittest.TestCase):
    def test_all_golden_fixtures_conform_to_schema(self) -> None:
        for phase_name in PHASES:
            path = FIXTURES_DIR / f"{phase_name}.json"
            self.assertTrue(path.exists(), f"Missing golden fixture: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))

            snap = payload["snapshot"]
            mask = payload["mask"]
            decision = ActionDecision.from_dict(payload["expected_decision"])

            validate_snapshot_dict(snap)
            validate_mask_dict(mask)

            self.assertEqual(snap["phase"], phase_name)
            self.assertEqual(mask["phase"], phase_name)
            self.assertGreater(mask["legal_action_count"], 0)
            self.assertEqual(decision.schema_version, SCHEMA_VERSION)
            self.assertIsNotNone(decision.action)

    def test_ux_guard_mode_gating(self) -> None:
        base = ActionDecision(
            schema_version=SCHEMA_VERSION,
            mode=OperationMode.ADVISOR,
            should_execute=True,
            action=["PlayHand", [0, 1]],
        )
        self.assertFalse(UXGuard.apply_mode_gate(base, PhaseKind.SELECTING_HAND).should_execute)

        base.mode = OperationMode.AUTOPILOT
        self.assertTrue(UXGuard.apply_mode_gate(base, PhaseKind.SELECTING_HAND).should_execute)

        shop_decision = ActionDecision(
            schema_version=SCHEMA_VERSION,
            mode=OperationMode.AUTOPILOT,
            should_execute=True,
            action=["BuyCard", 0],
        )
        self.assertFalse(UXGuard.apply_mode_gate(shop_decision, PhaseKind.SHOP).should_execute)

        shop_decision.mode = OperationMode.FSD
        self.assertTrue(UXGuard.apply_mode_gate(shop_decision, PhaseKind.SHOP).should_execute)


if __name__ == "__main__":
    unittest.main()
