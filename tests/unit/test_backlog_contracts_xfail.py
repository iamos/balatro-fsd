"""Executable specification contracts (expected failures) for tracked backlog items.

Each test uses ``@unittest.expectedFailure`` (compatible with both ``unittest``
and ``pytest``) to encode a concrete, machine-checkable pass condition for an
unimplemented backlog item. When an item is implemented on ``main``, its test
will flip to unexpected success (XPASS), signaling that the decorator can be
removed and the contract promoted to a permanent regression test.

Pure Python stdlib only (no torch, numpy, or native extension dependency).
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

_REQUIRED_DISPATCHER_ACTIONS: tuple[str, ...] = (
    "health",
    "gamestate",
    "start",
    "menu",
    "select",
    "skip",
    "play",
    "discard",
    "cash_out",
    "buy",
    "reroll",
    "next_round",
    "sell",
    "use",
    "pack",
    "rearrange",
)


def _strip_lua_line_comment(line: str) -> str:
    """Return the non-comment prefix of a single Lua line."""
    return line.split("--", 1)[0]


def _read_text(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8")


class TestBacklogContractsXfail(unittest.TestCase):
    """Expected-failure contract tests for open backlog items."""

    @unittest.expectedFailure
    def test_rust_timelimit_truncated_value_capture(self) -> None:
        """BACKLOG-XFAIL-1: Capture V(s_final_truncated) before auto-reset.

        Pass condition:
            - ``StepOutcome`` in ``crates/balatro-infer/src/hybrid_env/single.rs``
              defines a dedicated truncated final value field (``terminal_value``
              or ``truncated_value``) populated before ``reset_inner``.
            - ``src/balatro_fsd/training/native_collector.py`` consumes that
              field for ``TimeLimit.truncated`` bootstrapping instead of relying
              solely on ``terminal_obs`` or post-reset ``values_2d[:, 1:]``.

        Current gaps (verified lines):
            - ``crates/balatro-infer/src/hybrid_env/single.rs:206-235``
              (``StepOutcome`` only exposes ``terminal_obs`` at line 217).
            - ``crates/balatro-infer/src/hybrid_env/single.rs:1889-1925``
              (captures only ``terminal_obs`` before ``self.reset_inner`` at
              line 1895).
            - ``src/balatro_fsd/training/native_collector.py:539-546``
              (bootstraps truncated rows from post-reset ``values_2d[:, 1:]`` or
              rollout-tail ``boot``).
        """
        single_rs = _read_text("crates/balatro-infer/src/hybrid_env/single.rs")
        collector_py = _read_text("src/balatro_fsd/training/native_collector.py")

        value_field_pattern = re.compile(
            r"\bpub\s+(?:terminal_value|truncated_value)\s*:"
        )
        collector_pattern = re.compile(r"\b(?:terminal_value|truncated_value)\b")

        self.assertRegex(
            single_rs,
            value_field_pattern,
            "StepOutcome must expose terminal_value or truncated_value before auto-reset",
        )
        self.assertRegex(
            collector_py,
            collector_pattern,
            "native_collector.py must consume terminal_value/truncated_value for TimeLimit.truncated",
        )

    @unittest.expectedFailure
    def test_eval_arena_generated_card_counter_identity(self) -> None:
        """BACKLOG-XFAIL-2: Track generated cards separately from picks in eval_arena.

        Pass condition:
            - ``crates/balatro-infer/src/eval_arena/metrics.rs`` declares and
              merges a dedicated ``card_generated`` counter map separately from
              ``card_picks``.
            - ``crates/balatro-infer/src/eval_arena/arena.rs`` includes
              ``card_generated`` in ``telemetry_keys`` and emits a ``"generated"``
              JSON field so the conservation identity
              ``used <= picks + generated`` is observable and verifiable.

        Current gaps (verified lines):
            - ``crates/balatro-infer/src/eval_arena/metrics.rs:108-115``
              (``ArenaMetrics`` has ``card_offers``, ``card_picks``,
              ``card_used``, but no ``card_generated``).
            - ``crates/balatro-infer/src/eval_arena/metrics.rs:351-355``
              (``merge_from`` has no ``card_generated`` merge).
            - ``crates/balatro-infer/src/eval_arena/arena.rs:1441-1479``
              (JSON entry emits ``offers``, ``picks``, ``used``, but no
              ``"generated"`` field).
        """
        metrics_rs = _read_text("crates/balatro-infer/src/eval_arena/metrics.rs")
        arena_rs = _read_text("crates/balatro-infer/src/eval_arena/arena.rs")

        self.assertRegex(
            metrics_rs,
            re.compile(r"\bcard_generated\s*:\s*BTreeMap<String,\s*usize>"),
            "ArenaMetrics must declare card_generated: BTreeMap<String, usize>",
        )
        self.assertRegex(
            metrics_rs,
            re.compile(r"merge_count_maps\(&mut\s+self\.card_generated,\s*o\.card_generated\)"),
            "ArenaMetrics::merge_from must merge card_generated",
        )
        self.assertRegex(
            arena_rs,
            re.compile(r"agg\.card_generated"),
            "arena.rs must include agg.card_generated in telemetry aggregation",
        )
        self.assertRegex(
            arena_rs,
            re.compile(r'"generated"\s*:'),
            'arena.rs JSON output must emit "generated" alongside "picks" and "used"',
        )

    @unittest.expectedFailure
    def test_standalone_s2_no_smods_hard_dep_and_lovely_toml(self) -> None:
        """BACKLOG-XFAIL-3: Remove SMODS hard deps and add lovely.toml manifests.

        Pass condition:
            - Neither ``mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua`` nor
              ``mods/BalatroFSD_HUD/BalatroFSD_HUD.lua`` contains non-comment
              ``SMODS.`` references.
            - Both mod directories include a ``lovely.toml`` manifest for
              SMODS-free standalone loading.

        Current gaps (verified lines):
            - ``mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:3956-3957``
              (``SMODS.current_mod.path``).
            - ``mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:509-510``
              (``SMODS.current_mod.path``).
            - Missing ``mods/BalatroFSD_Exporter/lovely.toml`` and
              ``mods/BalatroFSD_HUD/lovely.toml``.
            - Reference: ``docs/architecture/LIVE_BRIDGE_DECOUPLING_AUDIT.md:13-16,52-63``.
        """
        mod_specs = (
            ("mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua", "mods/BalatroFSD_Exporter/lovely.toml"),
            ("mods/BalatroFSD_HUD/BalatroFSD_HUD.lua", "mods/BalatroFSD_HUD/lovely.toml"),
        )
        for lua_rel, toml_rel in mod_specs:
            lua_hits = [
                f"{lua_rel}:{lineno}: {line.strip()}"
                for lineno, line in enumerate(_read_text(lua_rel).splitlines(), start=1)
                if "SMODS." in _strip_lua_line_comment(line)
            ]
            self.assertEqual(
                lua_hits,
                [],
                f"Found SMODS. hard-dependency references in {lua_rel}: {lua_hits}",
            )
            self.assertTrue(
                (REPO_ROOT / toml_rel).is_file(),
                f"Missing Lovely manifest: {toml_rel}",
            )

    @unittest.expectedFailure
    def test_standalone_s3_action_dispatcher_16_commands(self) -> None:
        """BACKLOG-XFAIL-4: Add standalone ActionDispatcher covering 16 RPC actions.

        Pass condition:
            - ``mods/BalatroFSD_ActionDispatcher/BalatroFSD_ActionDispatcher.lua``
              exists.
            - Its command envelope defines handlers/entries for all 16 actions:
              ``health``, ``gamestate``, ``start``, ``menu``, ``select``,
              ``skip``, ``play``, ``discard``, ``cash_out``, ``buy``,
              ``reroll``, ``next_round``, ``sell``, ``use``, ``pack``,
              ``rearrange``.

        Current gaps (verified):
            - ``mods/BalatroFSD_ActionDispatcher/BalatroFSD_ActionDispatcher.lua``
              does not exist yet.
            - Reference: ``docs/architecture/LIVE_BRIDGE_DECOUPLING_AUDIT.md:21-24,209-231``.
        """
        dispatcher_path = (
            REPO_ROOT
            / "mods"
            / "BalatroFSD_ActionDispatcher"
            / "BalatroFSD_ActionDispatcher.lua"
        )
        self.assertTrue(
            dispatcher_path.is_file(),
            "Missing mods/BalatroFSD_ActionDispatcher/BalatroFSD_ActionDispatcher.lua",
        )
        code = "\n".join(
            _strip_lua_line_comment(line)
            for line in dispatcher_path.read_text(encoding="utf-8").splitlines()
        )
        missing = [
            action
            for action in _REQUIRED_DISPATCHER_ACTIONS
            if re.search(
                rf'(?:["\']{re.escape(action)}["\']|\b{re.escape(action)}\b)\s*(?:=|\]\s*=|:)',
                code,
            )
            is None
        ]
        self.assertEqual(
            missing,
            [],
            f"ActionDispatcher is missing command envelope entries for: {missing}",
        )


if __name__ == "__main__":
    unittest.main()
