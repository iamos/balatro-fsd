"""Manifest validation for v41 strategic_missing reason_class and stale F6 note cleanup."""

from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = (
    REPO
    / "crates"
    / "balatro-core"
    / "tests"
    / "manifests"
    / "public_field_allowlist.json"
)

EXPECTED_STRATEGIC_TAGS = {"F4", "F5", "F7", "F12", "F16", "F17"}
EXPECTED_STRATEGIC_LEAVES = {
    "blind.dollars",
    "blinds.Small.chips",
    "blinds.Big.chips",
    "blinds.Boss.chips",
    "consumables[].edition",
    "deck[].edition",
    "deck[].front",
    "deck[].key",
    "deck[].perma_bonus",
    "deck[].rank",
    "deck[].seal",
    "deck[].suit",
    "discard_size",
}
ALLOWED_REASON_CLASSES = {
    "strategic_missing",
    "presentation_metadata",
    "placeholder_not_applicable",
    "closed_explicit_exclude",
    "non_contract_telemetry",
}


class TestV41AllowlistConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_text = MANIFEST.read_text(encoding="utf-8")
        cls.manifest = json.loads(cls.raw_text)
        cls.leaves = {
            entry["path"]: entry for entry in cls.manifest["player_view_leaves"]
        }
        cls.fields = {
            (entry["struct"], entry["field"]): entry
            for entry in cls.manifest["schema_fields"]
        }

    def test_manifest_schema_and_v11_field_counts_unchanged(self) -> None:
        m = self.manifest
        self.assertEqual(m["format"], "zero_drop.public_field_allowlist/1")
        self.assertEqual(m["schema_version"], "1.0.0")
        self.assertEqual(len(m["player_view_leaves"]), 424)
        self.assertEqual(len(m["schema_fields"]), 245)
        statuses = Counter(e["status"] for e in m["player_view_leaves"])
        self.assertEqual(
            statuses,
            Counter({"intentional_omit": 242, "mapped": 174, "known_gap_p2": 8}),
        )
        self.assertTrue(
            all(e["status"] == "mapped" for e in m["schema_fields"])
        )
        # v11 mapped fields remain mapped; no layout change.
        for field in (
            "round_hands_played",
            "round_discards_used",
            "round_cash_out",
            "usage_tarot",
            "usage_planet",
            "usage_spectral",
            "usage_all",
        ):
            entry = self.fields[("StateSnapshot", field)]
            self.assertEqual(entry["status"], "mapped", field)
            self.assertIsNone(entry["f_tag"], field)

    def test_stale_f6_explicit_exclude_notes_removed(self) -> None:
        self.assertNotIn("F6 explicit exclude", self.raw_text)
        self.assertNotIn("F6 explicit-exclude", self.raw_text)
        for entry in self.manifest["player_view_leaves"]:
            note = str(entry.get("note", ""))
            self.assertNotIn("F6 explicit exclude", note, entry.get("path"))

    def test_reason_class_required_and_separated_from_strategic_missing(self) -> None:
        m = self.manifest
        self.assertIn("strategic_missing", m["classification_rules"])
        self.assertIn("reason_classes", m)
        self.assertEqual(
            set(m["reason_classes"]), ALLOWED_REASON_CLASSES
        )
        strategic_leaves: set[str] = set()
        for entry in m["player_view_leaves"]:
            if entry["status"] in ("intentional_omit", "known_gap_p2"):
                rc = entry.get("reason_class")
                self.assertIn(rc, ALLOWED_REASON_CLASSES, entry.get("path"))
                if rc == "strategic_missing":
                    strategic_leaves.add(entry["path"])
            else:
                self.assertNotIn("reason_class", entry, entry.get("path"))
        self.assertEqual(strategic_leaves, EXPECTED_STRATEGIC_LEAVES)

        # Every known_gap_p2 leaf is F7 and explicitly strategic_missing.
        for entry in m["player_view_leaves"]:
            if entry["status"] == "known_gap_p2":
                self.assertEqual(entry.get("f_tag"), "F7", entry["path"])
                self.assertEqual(entry.get("reason_class"), "strategic_missing")
        for path in (
            "blind.dollars",
            "blinds.Small.chips",
            "blinds.Big.chips",
            "blinds.Boss.chips",
        ):
            entry = self.leaves[path]
            self.assertEqual(entry["status"], "intentional_omit", path)
            self.assertEqual(entry.get("reason_class"), "strategic_missing", path)
            self.assertIn("strategic_missing", entry.get("note", ""), path)

    def test_b_group_registries_and_strategic_missing_registry(self) -> None:
        m = self.manifest
        known = {e["id"]: e for e in m["known_gap_registry"]}
        explicit = {e["id"]: e for e in m["explicit_exclude_registry"]}
        self.assertEqual(set(known), {"F5", "F7", "F12", "F16", "F17"})
        self.assertEqual(
            set(explicit), {"F4", "F9", "F11", "F13", "F14", "F15"}
        )
        for fid, entry in known.items():
            self.assertEqual(entry.get("reason_class"), "strategic_missing", fid)
            self.assertEqual(entry.get("milestone"), "v41/v12", fid)
        self.assertEqual(explicit["F4"].get("reason_class"), "strategic_missing")
        self.assertEqual(explicit["F4"].get("milestone"), "v41/v12")
        for fid in ("F9", "F13", "F14", "F15"):
            self.assertNotEqual(
                explicit[fid].get("reason_class"), "strategic_missing", fid
            )
        self.assertEqual(explicit["F11"].get("reason_class"), "mapped")

        registry = m["strategic_missing_registry"]
        tags = {e["id"] for e in registry if e["kind"] == "tag"}
        leaves = {e["id"] for e in registry if e["kind"] == "leaf"}
        self.assertEqual(tags, EXPECTED_STRATEGIC_TAGS)
        self.assertEqual(
            leaves,
            {
                "blind.dollars",
                "blinds.Small.chips",
                "blinds.Big.chips",
                "blinds.Boss.chips",
            },
        )
        for entry in registry:
            self.assertEqual(entry.get("reason_class"), "strategic_missing")
            self.assertEqual(entry.get("milestone"), "v41/v12")
        # B-group leaves are documented as strategic_missing registry entries.
        self.assertTrue(leaves <= set(self.leaves))

    def test_round_cash_out_dead_slot_root_cause_documented(self) -> None:
        leaf = self.leaves["current_round.cash_out"]
        field = self.fields[("StateSnapshot", "round_cash_out")]
        notes = self.manifest["structural_dead_slot_notes"]
        self.assertIn("v11_global_213_round_cash_out", notes)
        dead_note = notes["v11_global_213_round_cash_out"]
        for token in ("structural dead slot", "auto-CashOut", "no v11 layout change"):
            self.assertIn(token.lower(), dead_note.lower())
        for entry in (leaf, field):
            note = str(entry["note"])
            self.assertIn("GLOBAL[213]", note)
            self.assertIn("structural dead slot", note)
            self.assertIn("auto-CashOut", note)
        # No layout change: GLOBAL[213] field still mapped/validated.
        self.assertEqual(field["status"], "mapped")
        self.assertEqual(leaf["status"], "mapped")


if __name__ == "__main__":
    unittest.main()
