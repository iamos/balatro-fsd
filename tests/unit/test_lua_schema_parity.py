import re
import unittest
from pathlib import Path

from balatro_fsd.schema import REQUIRED_MASK_KEYS, REQUIRED_SNAPSHOT_KEYS, SCHEMA_VERSION

LUA_BRIDGE_PATH = (
    Path(__file__).resolve().parents[2] / "mods" / "balatro_fsd_bridge" / "BalatroFSD.lua"
)


class LuaBridgeSchemaParityTest(unittest.TestCase):
    def test_lua_bridge_emits_all_canonical_schema_keys(self) -> None:
        self.assertTrue(LUA_BRIDGE_PATH.exists(), f"Missing Lua bridge: {LUA_BRIDGE_PATH}")
        source = LUA_BRIDGE_PATH.read_text(encoding="utf-8")

        self.assertIn(f'SCHEMA_VERSION = "{SCHEMA_VERSION}"', source)
        for mode in ("advisor", "autopilot", "fsd"):
            self.assertIn(f'"{mode}"', source)

        for key in sorted(REQUIRED_SNAPSHOT_KEYS):
            self.assertRegex(
                source,
                re.compile(rf"\b{re.escape(key)}\s*="),
                f"BalatroFSD.lua missing snapshot key: {key}",
            )

        for key in sorted(REQUIRED_MASK_KEYS):
            self.assertRegex(
                source,
                re.compile(rf"\b{re.escape(key)}\s*="),
                f"BalatroFSD.lua missing action mask key: {key}",
            )
        # Consumable legality must include Card:check_use (Ankh at full joker slots).
        self.assertIn("c:check_use()", source)


if __name__ == "__main__":
    unittest.main()
