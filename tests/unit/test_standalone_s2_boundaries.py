"""Boundary & packaging regression tests for Standalone Live Bridge S2.

Verifies:
- Lazy PEP 562 exports in ``balatro_fsd.bridge`` do not eagerly import
  ``balatrobot_adapter`` when loading ``player_view_adapter`` or
  ``companion_stream`` (and all ``__all__`` exports remain resolvable).
- ``player_view_adapter`` stays in parity with ``balatrobot_adapter`` for
  mirrored public legality helpers without importing ``balatrobot_adapter``.
- ``rl_policy`` imports ``slice_token_inputs_for_model`` directly from
  ``policy_math`` rather than the ``token_online`` facade.
- Both ``lovely.toml`` manifests parse cleanly with ``tomllib`` and define
  ``[manifest]`` + ``[[patches]]`` targeting ``main.lua``.
- Exporter and HUD Lua files contain zero non-comment ``SMODS.`` hard
  dependencies, include idempotent double-load guards, and keep the 7
  audited Exporter helpers strictly ``local`` (no global leaks).

Pure Python stdlib only (torch check runs conditionally when torch is installed).
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"

EXPORTER_LUA = REPO_ROOT / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua"
EXPORTER_TOML = REPO_ROOT / "mods" / "BalatroFSD_Exporter" / "lovely.toml"
HUD_LUA = REPO_ROOT / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
HUD_TOML = REPO_ROOT / "mods" / "BalatroFSD_HUD" / "lovely.toml"
RL_POLICY_PY = SRC_ROOT / "balatro_fsd" / "strategy" / "rl_policy.py"

_AUDITED_EXPORTER_HELPERS: tuple[str, ...] = (
    "stable_hash_hex",
    "run_lifecycle_snapshot",
    "public_state_fingerprint",
    "refresh_pacing_mode_override",
    "resolve_mod_dir",
    "flush_send_buffer",
    "now_seconds",
)

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _strip_lua_line_comment(line: str) -> str:
    return line.split("--", 1)[0]


def _run_py_check(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else str(SRC_ROOT)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class TestStandaloneS2Boundaries(unittest.TestCase):
    def test_bridge_lazy_import_player_view_adapter_skips_balatrobot_adapter(self) -> None:
        proc = _run_py_check(
            "import sys\n"
            "import balatro_fsd.bridge.player_view_adapter as pva\n"
            "assert hasattr(pva, 'PlayerViewAdapter')\n"
            "assert hasattr(pva, 'REROLL_BOSS_RPC_SUPPORTED')\n"
            "assert hasattr(pva, 'can_reroll_boss_public')\n"
            "assert hasattr(pva, 'pack_skip_legal')\n"
            "assert 'balatro_fsd.bridge.balatrobot_adapter' not in sys.modules, "
            "'balatrobot_adapter was eagerly imported'\n"
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")

    def test_bridge_lazy_import_companion_stream_skips_balatrobot_adapter(self) -> None:
        proc = _run_py_check(
            "import sys\n"
            "import balatro_fsd.bridge.companion_stream as cs\n"
            "assert hasattr(cs, 'PlayerViewStreamReceiver')\n"
            "assert 'balatro_fsd.bridge.balatrobot_adapter' not in sys.modules, "
            "'balatrobot_adapter was eagerly imported'\n"
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")

    def test_bridge_all_exports_backward_compatible(self) -> None:
        proc = _run_py_check(
            "import balatro_fsd.bridge as bridge\n"
            "for name in bridge.__all__:\n"
            "    assert hasattr(bridge, name), f'missing export: {name}'\n"
            "    assert name in dir(bridge), f'missing from dir(): {name}'\n"
            "assert set(bridge._LAZY_EXPORTS) == set(bridge.__all__)\n"
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")

    def test_player_view_adapter_mirrored_helpers_match_balatrobot_adapter(self) -> None:
        from balatro_fsd.bridge import balatrobot_adapter as ba
        from balatro_fsd.bridge import player_view_adapter as pva

        self.assertEqual(pva.REROLL_BOSS_RPC_SUPPORTED, ba.REROLL_BOSS_RPC_SUPPORTED)
        for kwargs in (
            {
                "phase": "blind_select",
                "dollars": 15,
                "bankrupt_at": 0,
                "used_vouchers": ["v_retcon"],
                "boss_rerolled": True,
            },
            {
                "phase": "blind_select",
                "dollars": 10,
                "bankrupt_at": 0,
                "used_vouchers": ["v_directors_cut"],
                "boss_rerolled": False,
            },
            {
                "phase": "blind_select",
                "dollars": 10,
                "bankrupt_at": 0,
                "used_vouchers": ["v_directors_cut"],
                "boss_rerolled": True,
            },
            {
                "phase": "shop",
                "dollars": 50,
                "bankrupt_at": 0,
                "used_vouchers": ["v_retcon"],
                "boss_rerolled": False,
            },
        ):
            self.assertEqual(
                pva.can_reroll_boss_public(**kwargs),
                ba.can_reroll_boss_public(**kwargs),
                msg=f"mismatch for {kwargs}",
            )

        for snap, pack_kind in (
            ({"pack_cards": [], "hand": [], "hand_size": 8}, "Standard"),
            (
                {"pack_cards": [{"set": "Tarot"}], "hand": [], "hand_size": 8},
                "Arcana",
            ),
            (
                {"pack_cards": [{"set": "Tarot"}], "hand": [{"index": 0}], "hand_size": 8},
                "Arcana",
            ),
            (
                {"pack_cards": [{"set": "Spectral"}], "hand": [], "hand_size": 0},
                "Spectral",
            ),
            (
                {"pack_cards": [{"set": "Planet"}], "hand": [], "hand_size": 8},
                "Celestial",
            ),
            (
                {"pack_cards": [{"set": "Tarot"}], "hand": [], "hand_size": 8},
                "",
            ),
        ):
            self.assertEqual(
                pva.pack_skip_legal(snap, pack_kind=pack_kind),
                ba.pack_skip_legal(snap, pack_kind=pack_kind),
                msg=f"mismatch for {snap!r}, pack_kind={pack_kind!r}",
            )

    def test_rl_policy_source_does_not_import_token_online_facade(self) -> None:
        source = RL_POLICY_PY.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(RL_POLICY_PY))
        forbidden = (
            "balatro_fsd.training.token_online",
            "balatro_fsd.training.rollout_buffer",
            "balatro_fsd.training.metrics",
        )
        found_slice_import = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for bad in forbidden:
                    self.assertFalse(
                        module == bad or module.startswith(f"{bad}."),
                        f"rl_policy.py must not import from {module}",
                    )
                if module == "balatro_fsd.training.policy_math" and any(
                    alias.name == "slice_token_inputs_for_model" for alias in node.names
                ):
                    found_slice_import = True
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        self.assertFalse(
                            alias.name == bad or alias.name.startswith(f"{bad}."),
                            f"rl_policy.py must not import {alias.name}",
                        )
        self.assertTrue(
            found_slice_import,
            "rl_policy.py must import slice_token_inputs_for_model directly from policy_math",
        )

    @unittest.skipUnless(_HAS_TORCH, "torch unavailable in current interpreter")
    def test_rl_policy_import_skips_token_online_metrics_and_rollout_buffer(self) -> None:
        proc = _run_py_check(
            "import sys\n"
            "import balatro_fsd.strategy.rl_policy\n"
            "for mod in (\n"
            "    'balatro_fsd.training.token_online',\n"
            "    'balatro_fsd.training.metrics',\n"
            "    'balatro_fsd.training.rollout_buffer',\n"
            "):\n"
            "    assert mod not in sys.modules, f'unexpectedly imported {mod}'\n"
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")

    def test_lovely_toml_manifests_valid(self) -> None:
        expected = (
            (EXPORTER_TOML, "BalatroFSD_Exporter.lua", "balatro_fsd_exporter"),
            (HUD_TOML, "BalatroFSD_HUD.lua", "balatro_fsd_hud"),
        )
        for toml_path, source_file, mod_name in expected:
            self.assertTrue(toml_path.is_file(), f"missing {toml_path}")
            raw_text = toml_path.read_text(encoding="utf-8")
            self.assertIn("1.0.1", raw_text)
            data = tomllib.loads(raw_text)
            manifest = data.get("manifest")
            self.assertIsInstance(manifest, dict, f"missing [manifest] in {toml_path}")
            self.assertEqual(manifest.get("version"), "1.0.0")
            self.assertIsInstance(manifest.get("priority"), int)
            self.assertIsInstance(manifest.get("dump_lua"), bool)

            patches = data.get("patches")
            self.assertIsInstance(patches, list, f"missing [[patches]] in {toml_path}")
            module_patches = [p["module"] for p in patches if isinstance(p, dict) and "module" in p]
            pattern_patches = [p["pattern"] for p in patches if isinstance(p, dict) and "pattern" in p]
            self.assertTrue(
                any(
                    m.get("source") == source_file
                    and m.get("name") == mod_name
                    and m.get("before") == "main.lua"
                    for m in module_patches
                ),
                f"missing expected [patches.module] in {toml_path}",
            )
            self.assertTrue(
                any(
                    p.get("target") == "main.lua"
                    and mod_name in str(p.get("payload", ""))
                    and p.get("times") == 1
                    for p in pattern_patches
                ),
                f"missing expected [patches.pattern] targeting main.lua in {toml_path}",
            )

    def test_lua_no_smods_hard_deps(self) -> None:
        for lua_path in (EXPORTER_LUA, HUD_LUA):
            hits = [
                f"{lua_path.name}:{lineno}: {line.strip()}"
                for lineno, line in enumerate(
                    lua_path.read_text(encoding="utf-8").splitlines(), start=1
                )
                if "SMODS." in _strip_lua_line_comment(line)
            ]
            self.assertEqual(hits, [], f"found SMODS. hard deps: {hits}")

    def test_lua_idempotent_double_load_guards(self) -> None:
        specs = (
            (EXPORTER_LUA, "_BALATRO_FSD_EXPORTER_LOADED", "BalatroFSD_Exporter"),
            (HUD_LUA, "_BALATRO_FSD_HUD_LOADED", "BalatroFSD_HUD"),
        )
        for lua_path, flag, mod_global in specs:
            text = lua_path.read_text(encoding="utf-8")
            self.assertIn(f"if _G.{flag} then", text)
            self.assertIn(f"return _G.{mod_global}", text)
            self.assertIn(f"_G.{flag} = true", text)
            # Guard must appear before module table initialization / hooks.
            self.assertLess(
                text.index(f"if _G.{flag} then"),
                text.index(f"{mod_global} = {mod_global} or {{}}"),
            )

    def test_exporter_audited_helpers_are_local(self) -> None:
        lines = EXPORTER_LUA.read_text(encoding="utf-8").splitlines()
        code_lines = [_strip_lua_line_comment(line) for line in lines]
        for helper in _AUDITED_EXPORTER_HELPERS:
            local_decls = [
                idx
                for idx, line in enumerate(code_lines)
                if re.search(rf"^\s*local\s+(?:function\s+)?{re.escape(helper)}\b", line)
            ]
            self.assertTrue(
                local_decls,
                f"helper {helper!r} must have a local declaration in BalatroFSD_Exporter.lua",
            )
            first_decl = local_decls[0]
            for idx, line in enumerate(code_lines):
                if re.search(rf"\b_G\.{re.escape(helper)}\b", line):
                    self.fail(f"helper {helper!r} must not be exposed on _G (line {idx + 1})")
                if re.search(rf"^\s*function\s+{re.escape(helper)}\b", line):
                    self.fail(f"helper {helper!r} defined as global function (line {idx + 1})")
                if idx < first_decl and re.search(
                    rf"^\s*{re.escape(helper)}\s*=", line
                ):
                    self.fail(
                        f"helper {helper!r} assigned before local declaration (line {idx + 1})"
                    )


if __name__ == "__main__":
    unittest.main()
