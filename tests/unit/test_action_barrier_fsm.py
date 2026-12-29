"""Regression tests for Action-Barrier FSM and exporter blind_select readiness."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.action_barrier import ActionBarrierFSM, BarrierState
from balatro_fsd.bridge.player_view_adapter import extract_fsd_meta
from tests.unit.test_lua_companion_exporter import (
    _configure,
    _load_exporter,
    _lua_table,
    _make_g,
    _socket_calls,
)

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

HAS_LUPA = LuaRuntime is not None


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _attach_blind_pane(
    lua: Any,
    g_tbl: Any,
    blind_name: str,
    *,
    has_select_button: bool = True,
    has_skip_button: bool = True,
    has_tag_node: bool = True,
) -> None:
    low = blind_name.lower()
    tag_id = f"tag_{blind_name}"
    lua.globals()._tmp_has_sel = has_select_button
    lua.globals()._tmp_has_skip = has_skip_button
    lua.globals()._tmp_has_tag = has_tag_node
    lua.globals()._tmp_tag_id = tag_id
    lua.globals()._tmp_low = low
    lua.globals()._tmp_g = g_tbl
    lua.execute(
        """
        local pane = {}
        function pane:get_UIE_by_ID(id)
            if id == "select_blind_button" then
                return _tmp_has_sel and { id = id } or nil
            end
            if id == _tmp_tag_id then
                if not _tmp_has_tag then
                    return nil
                end
                local children = {}
                children[1] = { id = "tag_icon" }
                if _tmp_has_skip then
                    children[2] = { id = "skip_blind_button" }
                end
                return { id = id, children = children }
            end
            return nil
        end
        _tmp_g.blind_select_opts = _tmp_g.blind_select_opts or {}
        _tmp_g.blind_select_opts[_tmp_low] = pane
        """
    )


def _make_blind_select_g(
    blind_on_deck: str = "Small",
    blind_status: str = "Select",
    *,
    skips: int = 0,
    queues: dict[str, Any] | None = None,
) -> dict[str, Any]:
    g = _make_g("blind_select", deck=[])
    g["STATE_COMPLETE"] = True
    g["CONTROLLER"] = {"locked": False}
    g["E_MANAGER"] = {"queues": queues if queues is not None else {"base": [], "main": []}}
    game = g.setdefault("GAME", {})
    game["blind_on_deck"] = blind_on_deck
    game["skips"] = skips
    rr = game.setdefault("round_resets", {})
    rr["blind_states"] = {blind_on_deck: blind_status}
    return g


class ExporterBlindSelectReadinessTest(unittest.TestCase):
    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_skipped_status_blocks_blind_select_and_phase_ready(self) -> None:
        lua, exporter = _load_exporter()
        g = _make_blind_select_g("Small", "Skipped", skips=1)
        g_tbl = _lua_table(lua, g)
        _attach_blind_pane(lua, g_tbl, "Small", has_select_button=True, has_skip_button=True)
        lua.globals().G = g_tbl

        view = json.loads(exporter.export_json())
        meta = extract_fsd_meta(view)
        assert meta is not None
        self.assertEqual(meta["blind_on_deck"], "Small")
        self.assertEqual(meta["blind_status_on_deck"], "Skipped")
        self.assertTrue(meta["tag_transition_pending"])
        self.assertFalse(meta["blind_select_ready"])
        self.assertFalse(meta["phase_ready"])
        self.assertEqual(meta["skips_count"], 1)

    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_missing_skip_button_blocks_non_boss_blind_select_ready(self) -> None:
        lua, exporter = _load_exporter()
        g = _make_blind_select_g("Small", "Select")
        g_tbl = _lua_table(lua, g)
        _attach_blind_pane(lua, g_tbl, "Small", has_select_button=True, has_skip_button=False)
        lua.globals().G = g_tbl

        view = json.loads(exporter.export_json())
        meta = extract_fsd_meta(view)
        assert meta is not None
        self.assertFalse(meta["blind_select_ready"])
        self.assertFalse(meta["phase_ready"])

    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_complete_blind_select_pane_is_ready(self) -> None:
        lua, exporter = _load_exporter()
        g = _make_blind_select_g("Small", "Select")
        g_tbl = _lua_table(lua, g)
        _attach_blind_pane(lua, g_tbl, "Small", has_select_button=True, has_skip_button=True)
        lua.globals().G = g_tbl

        view = json.loads(exporter.export_json())
        meta = extract_fsd_meta(view)
        assert meta is not None
        self.assertTrue(meta["blind_select_ready"])
        self.assertTrue(meta["phase_ready"])
        self.assertFalse(meta["tag_transition_pending"])
        self.assertFalse(meta["pack_open"])
        self.assertEqual(
            meta["queue_summary"],
            {"base": 0, "main": 0, "other": 0, "pending_blocking": 0},
        )

    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_live2_nonblocking_event_keeps_blind_select_ready_and_idle(self) -> None:
        lua, exporter = _load_exporter()
        g = _make_blind_select_g(
            "Big",
            "Select",
            skips=1,
            queues={
                "base": [{"blocking": False, "complete": False}],
                "main": [{"blocking": False, "complete": False}],
                "other": [{"blocking": False, "complete": False}],
            },
        )
        g_tbl = _lua_table(lua, g)
        _attach_blind_pane(lua, g_tbl, "Big", has_select_button=True, has_skip_button=True)
        lua.globals().G = g_tbl

        view = json.loads(exporter.export_json())
        meta = extract_fsd_meta(view)
        assert meta is not None
        self.assertTrue(meta["blind_select_ready"])
        self.assertTrue(meta["phase_ready"])
        self.assertTrue(meta["anim_idle"])
        self.assertEqual(meta["queues_pending_n"], 0)
        self.assertEqual(meta["queue_summary"]["pending_blocking"], 0)

    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_boss_blind_select_ready_without_skip_button(self) -> None:
        lua, exporter = _load_exporter()
        g = _make_blind_select_g("Boss", "Select")
        g_tbl = _lua_table(lua, g)
        _attach_blind_pane(lua, g_tbl, "Boss", has_select_button=True, has_skip_button=False, has_tag_node=False)
        lua.globals().G = g_tbl

        view = json.loads(exporter.export_json())
        meta = extract_fsd_meta(view)
        assert meta is not None
        self.assertTrue(meta["blind_select_ready"])
        self.assertTrue(meta["phase_ready"])

    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_state_epoch_is_monotonic_across_transitions(self) -> None:
        lua, exporter = _load_exporter()

        g1 = _make_blind_select_g("Small", "Select", skips=0)
        g1_tbl = _lua_table(lua, g1)
        _attach_blind_pane(lua, g1_tbl, "Small")
        lua.globals().G = g1_tbl
        m1 = extract_fsd_meta(json.loads(exporter.export_json()))
        assert m1 is not None
        e1 = m1["state_epoch"]

        # Same state keeps same epoch.
        m1b = extract_fsd_meta(json.loads(exporter.export_json()))
        assert m1b is not None
        self.assertEqual(m1b["state_epoch"], e1)

        # Skip / blind change increments epoch.
        g2 = _make_blind_select_g("Big", "Select", skips=1)
        g2_tbl = _lua_table(lua, g2)
        _attach_blind_pane(lua, g2_tbl, "Big")
        lua.globals().G = g2_tbl
        m2 = extract_fsd_meta(json.loads(exporter.export_json()))
        assert m2 is not None
        e2 = m2["state_epoch"]
        self.assertGreater(e2, e1)

        # Returning to an earlier-looking board still increments monotonically.
        g3 = _make_blind_select_g("Small", "Select", skips=0)
        g3_tbl = _lua_table(lua, g3)
        _attach_blind_pane(lua, g3_tbl, "Small")
        lua.globals().G = g3_tbl
        m3 = extract_fsd_meta(json.loads(exporter.export_json()))
        assert m3 is not None
        self.assertGreater(m3["state_epoch"], e2)


    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_readiness_metadata_change_emits_snapshot_with_same_public_state(self) -> None:
        lua, exporter = _load_exporter(with_mock_socket=True)
        with tempfile.TemporaryDirectory() as tmp:
            fallback = Path(tmp) / "player_view.json"
            _configure(
                lua,
                exporter,
                {
                    "host": "127.0.0.1",
                    "port": 47830,
                    "fallback_path": str(fallback),
                    "min_push_interval_s": 0.0,
                    "reconnect_backoff_s": 0.0,
                },
            )
            lua.execute("MOCK_SOCKET_CALLS = {}")
            # Blocking queue keeps phase_ready false both before and after the
            # pane materializes; only blind_select_ready/readiness metadata flips.
            g = _make_blind_select_g(
                "Small",
                "Select",
                queues={
                    "base": [{"blocking": True, "complete": False}],
                    "main": [],
                },
            )
            g_tbl = _lua_table(lua, g)
            lua.globals().G = g_tbl
            view1 = json.loads(exporter.export_json())
            meta1 = extract_fsd_meta(view1)
            assert meta1 is not None
            self.assertFalse(meta1["blind_select_ready"])
            self.assertFalse(meta1["phase_ready"])

            self.assertTrue(exporter.tick(None, 10.0))
            sends_after_first = [
                c for c in _socket_calls(lua) if c[0] == "send"
            ]
            self.assertEqual(len(sends_after_first), 1)

            _attach_blind_pane(lua, g_tbl, "Small")
            view2 = json.loads(exporter.export_json())
            meta2 = extract_fsd_meta(view2)
            assert meta2 is not None
            self.assertTrue(meta2["blind_select_ready"])
            self.assertFalse(meta2["phase_ready"])

            # Public board fingerprint is unchanged; readiness metadata must
            # still bust the dirty-fingerprint cache and emit a fresh snapshot.
            self.assertEqual(meta2["state_fingerprint"], meta1["state_fingerprint"])
            self.assertTrue(exporter.tick(None, 10.1))
            sends = [c for c in _socket_calls(lua) if c[0] == "send"]
            self.assertEqual(len(sends), 2)
            emitted = json.loads(sends[-1][1][:-1])
            self.assertTrue(emitted["fsd_meta"]["blind_select_ready"])


class ActionBarrierFSMTest(unittest.TestCase):
    def test_pre_dispatch_guard_blocks_blind_actions_until_state_prepared(self) -> None:
        clock = _FakeClock()
        logs: list[str] = []
        fsm = ActionBarrierFSM(clock=clock, log=logs.append)
        obs_missing = {
            "phase": "blind_select",
            "ante": 1,
            "round": 0,
            "blind_on_deck": None,
        }
        meta_unprepared = {
            "state_epoch": 1,
            "blind_on_deck": None,
            "blind_select_ready": False,
            "phase_ready": False,
            "tag_transition_pending": True,
        }
        self.assertEqual(fsm.state, BarrierState.IDLE_READY)
        self.assertEqual(
            fsm.pre_dispatch_block_reason("SelectBlind", obs_missing, meta_unprepared),
            "blind_on_deck_missing",
        )
        self.assertEqual(
            fsm.pre_dispatch_block_reason("SkipBlind", obs_missing, meta_unprepared),
            "blind_on_deck_missing",
        )
        held = fsm.note_pre_dispatch_block(
            "blind_on_deck_missing", obs_missing, meta_unprepared, now=clock()
        )
        self.assertEqual(held, 0.0)
        self.assertEqual(fsm.state, BarrierState.IDLE_READY)
        self.assertEqual(len(logs), 1)
        self.assertIn("reason=pre_dispatch_hold:blind_on_deck_missing", logs[0])
        self.assertIn("blind_select_ready=False", logs[0])

        # Rate-limited diagnostics while holding the same unprepared state.
        clock.advance(0.1)
        fsm.note_pre_dispatch_block(
            "blind_on_deck_missing", obs_missing, meta_unprepared, now=clock()
        )
        self.assertEqual(len(logs), 1)
        clock.advance(0.5)
        held2 = fsm.note_pre_dispatch_block(
            "blind_on_deck_missing", obs_missing, meta_unprepared, now=clock()
        )
        self.assertAlmostEqual(held2, 0.6)
        self.assertEqual(len(logs), 2)

        # blind_select_ready=false blocks even when blind_on_deck is present.
        obs_small = {"phase": "blind_select", "blind_on_deck": "Small"}
        self.assertEqual(
            fsm.pre_dispatch_block_reason(
                "SelectBlind", obs_small, {"blind_select_ready": False}
            ),
            "blind_select_not_ready",
        )
        # Missing blind_on_deck blocks even if legacy ready metadata is absent.
        self.assertEqual(
            fsm.pre_dispatch_block_reason("SelectBlind", obs_missing, {}),
            "blind_on_deck_missing",
        )
        # Legacy/balatrobot snapshots without exporter readiness metadata pass
        # once blind_on_deck exists; non-blind actions are unaffected.
        self.assertIsNone(fsm.pre_dispatch_block_reason("SelectBlind", obs_small, {}))
        self.assertIsNone(
            fsm.pre_dispatch_block_reason(
                "SkipBlind", obs_small, {"blind_select_ready": True}
            )
        )
        self.assertIsNone(
            fsm.pre_dispatch_block_reason(
                "PlayHand", {"phase": "selecting_hand"}, None
            )
        )
        fsm.clear_pre_dispatch_hold()
        self.assertIsNone(fsm.pre_dispatch_hold_reason)
        self.assertEqual(fsm.pre_dispatch_hold_elapsed_s, 0.0)

    def test_consecutive_skip_blind_turbo_blocks_stale_second_skip(self) -> None:
        clock = _FakeClock()
        fsm = ActionBarrierFSM(commit_timeout_s=3.0, settle_timeout_s=5.0, clock=clock)
        pre_obs = {"phase": "blind_select", "ante": 1, "round": 0, "blind_on_deck": "Small", "skips": 0}
        pre_meta = {
            "state_epoch": 10,
            "blind_on_deck": "Small",
            "blind_status_on_deck": "Select",
            "skips_count": 0,
            "blind_select_ready": True,
            "tag_transition_pending": False,
            "phase_ready": True,
            "controller_locked": False,
            "state_complete": True,
            "queues_pending_n": 0,
        }
        fsm.begin_dispatch("SkipBlind", pre_obs, pre_meta)
        self.assertEqual(fsm.state, BarrierState.DISPATCHING)
        fsm.mark_dispatched()
        self.assertEqual(fsm.state, BarrierState.AWAITING_COMMIT)

        # Rapid <18ms tick returns stale Small/Skipped with same state_epoch.
        clock.advance(0.015)
        stale_meta = dict(pre_meta, blind_status_on_deck="Skipped", blind_select_ready=False, tag_transition_pending=True)
        self.assertEqual(fsm.observe(pre_obs, stale_meta), BarrierState.AWAITING_COMMIT)
        self.assertTrue(fsm.is_blocking)

        # Big pane appears but still settling (tag_transition_pending=True).
        clock.advance(0.020)
        big_obs = {"phase": "blind_select", "ante": 1, "round": 0, "blind_on_deck": "Big", "skips": 1}
        big_unsettled = {
            "state_epoch": 11,
            "blind_on_deck": "Big",
            "blind_status_on_deck": "Select",
            "skips_count": 1,
            "blind_select_ready": False,
            "tag_transition_pending": True,
            "phase_ready": False,
            "controller_locked": False,
            "state_complete": True,
            "queues_pending_n": 1,
        }
        self.assertEqual(fsm.observe(big_obs, big_unsettled), BarrierState.AWAITING_SETTLE)
        self.assertTrue(fsm.is_blocking)

        # Big pane is fully ready -> barrier returns to IDLE_READY.
        clock.advance(0.050)
        big_ready = dict(
            big_unsettled,
            blind_select_ready=True,
            tag_transition_pending=False,
            phase_ready=True,
            queues_pending_n=0,
        )
        self.assertEqual(fsm.observe(big_obs, big_ready), BarrierState.IDLE_READY)
        self.assertTrue(fsm.is_ready)

    def test_tag_opened_pack_cycle_skip_blind_to_pack_to_blind_select(self) -> None:
        clock = _FakeClock()
        fsm = ActionBarrierFSM(clock=clock)
        fsm.begin_dispatch(
            "SkipBlind",
            {"phase": "blind_select", "blind_on_deck": "Small", "skips": 0},
            {"state_epoch": 1, "blind_on_deck": "Small", "skips_count": 0},
        )
        fsm.mark_dispatched()
        pack_obs = {"phase": "pack_opening", "pack_cards": [{"key": "c_fool"}]}
        pack_meta = {
            "state_epoch": 2,
            "pack_cards_n": 3,
            "pack_open": True,
            "phase_ready": True,
            "controller_locked": False,
            "state_complete": True,
            "queues_pending_n": 0,
        }
        self.assertEqual(fsm.observe(pack_obs, pack_meta), BarrierState.IDLE_READY)

        # Exiting tag-opened pack returns to blind_select (valid post-condition).
        fsm.begin_dispatch("SkipPack", pack_obs, pack_meta)
        fsm.mark_dispatched()
        bs_obs = {"phase": "blind_select", "blind_on_deck": "Big", "skips": 1}
        bs_meta = {
            "state_epoch": 3,
            "blind_on_deck": "Big",
            "blind_status_on_deck": "Select",
            "blind_select_ready": True,
            "tag_transition_pending": False,
            "phase_ready": True,
            "controller_locked": False,
            "state_complete": True,
            "queues_pending_n": 0,
        }
        self.assertEqual(fsm.observe(bs_obs, bs_meta), BarrierState.IDLE_READY)

    def test_major_action_classes(self) -> None:
        cases: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = [
            (
                "SelectBlind",
                {"phase": "blind_select", "blind_on_deck": "Small"},
                {"state_epoch": 1},
                {"phase": "selecting_hand", "hand": [1, 2, 3]},
                {"state_epoch": 2, "hand_cards_n": 3, "phase_ready": True},
            ),
            (
                "PlayHand",
                {"phase": "selecting_hand", "hands_left": 4},
                {"state_epoch": 2},
                {"phase": "selecting_hand", "hands_left": 3},
                {"state_epoch": 3, "phase_ready": True},
            ),
            (
                "Discard",
                {"phase": "selecting_hand", "discards_left": 3},
                {"state_epoch": 3},
                {"phase": "selecting_hand", "discards_left": 2},
                {"state_epoch": 4, "phase_ready": True},
            ),
            (
                "CashOut",
                {"phase": "round_eval"},
                {"state_epoch": 4},
                {"phase": "shop"},
                {"state_epoch": 5, "phase_ready": True},
            ),
            (
                "NextRound",
                {"phase": "shop"},
                {"state_epoch": 5},
                {"phase": "blind_select", "blind_on_deck": "Big"},
                {"state_epoch": 6, "blind_select_ready": True, "tag_transition_pending": False, "phase_ready": True},
            ),
            (
                "Buy",
                {"phase": "shop", "dollars": 10, "jokers": []},
                {"state_epoch": 6},
                {"phase": "shop", "dollars": 5, "jokers": [{"key": "j_joker"}]},
                {"state_epoch": 7, "phase_ready": True},
            ),
            (
                "Sell",
                {"phase": "shop", "dollars": 5, "jokers": [{"key": "j_joker"}]},
                {"state_epoch": 7},
                {"phase": "shop", "dollars": 7, "jokers": []},
                {"state_epoch": 8, "phase_ready": True},
            ),
            (
                "Use",
                {"phase": "shop", "consumables": [{"key": "c_fool"}]},
                {"state_epoch": 8},
                {"phase": "shop", "consumables": []},
                {"state_epoch": 9, "phase_ready": True},
            ),
            (
                "Reroll",
                {"phase": "shop", "dollars": 10, "shop_jokers": [{"key": "j_a"}]},
                {"state_epoch": 9},
                {"phase": "shop", "dollars": 5, "shop_jokers": [{"key": "j_b"}]},
                {"state_epoch": 10, "phase_ready": True},
            ),
            (
                "SwapJokers",
                {"phase": "selecting_hand", "jokers": [{"key": "j_a"}, {"key": "j_b"}]},
                {"state_epoch": 10, "state_fingerprint": "fp1"},
                {"phase": "selecting_hand", "jokers": [{"key": "j_b"}, {"key": "j_a"}]},
                {"state_epoch": 11, "state_fingerprint": "fp2", "phase_ready": True},
            ),
        ]
        for action, pre_obs, pre_meta, post_obs, post_meta in cases:
            with self.subTest(action=action):
                fsm = ActionBarrierFSM()
                fsm.begin_dispatch(action, pre_obs, pre_meta)
                fsm.mark_dispatched()
                self.assertEqual(fsm.observe(pre_obs, pre_meta), BarrierState.AWAITING_COMMIT)
                self.assertEqual(fsm.observe(post_obs, post_meta), BarrierState.IDLE_READY)

    def test_stall_watchdog_logs_required_fields_and_recovers_bounded(self) -> None:
        clock = _FakeClock()
        logs: list[str] = []
        fsm = ActionBarrierFSM(
            commit_timeout_s=3.0,
            settle_timeout_s=5.0,
            max_recovery_attempts=1,
            clock=clock,
            log=logs.append,
        )
        pre_obs = {"phase": "blind_select", "blind_on_deck": "Small", "skips": 0}
        pre_meta = {
            "state_epoch": 42,
            "blind_on_deck": "Small",
            "controller_locked": True,
            "state_complete": False,
            "phase_ready": False,
            "queue_summary": {"base": 1, "main": 0, "other": 0, "pending_blocking": 1},
        }
        fsm.begin_dispatch("SkipBlind", pre_obs, pre_meta)
        fsm.mark_dispatched()
        clock.advance(3.1)
        self.assertEqual(fsm.observe(pre_obs, pre_meta), BarrierState.RECOVERING)
        self.assertTrue(logs)
        diag = logs[-1]
        for required_field in (
            "action_seq=",
            "last_action=SkipBlind",
            "barrier_state=RECOVERING",
            "pre_state_epoch=42",
            "state_epoch=42",
            "phase=blind_select",
            "blind_on_deck=Small",
            "controller_locked=True",
            "state_complete=False",
            "phase_ready=False",
            "queue_summary=",
            "elapsed_ms=",
        ):
            self.assertIn(required_field, diag)

        # Bounded recovery attempt 1 succeeds; attempt 2 reports exhausted.
        self.assertTrue(fsm.begin_recovery_attempt(pre_obs, pre_meta))
        self.assertFalse(fsm.begin_recovery_attempt(pre_obs, pre_meta))

        # Fresh RPC snapshot without exporter-only fields settles back to IDLE_READY.
        self.assertEqual(
            fsm.observe({"phase": "blind_select", "blind_on_deck": "Big"}, None, source="balatrobot"),
            BarrierState.IDLE_READY,
        )
        self.assertTrue(fsm.is_ready)


if __name__ == "__main__":
    unittest.main()
