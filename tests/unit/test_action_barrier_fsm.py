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
        _attach_blind_pane(
            lua, g_tbl, "Boss", has_select_button=True, has_skip_button=False, has_tag_node=False
        )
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
            sends_after_first = [c for c in _socket_calls(lua) if c[0] == "send"]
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
            fsm.pre_dispatch_block_reason("SelectBlind", obs_small, {"blind_select_ready": False}),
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
            fsm.pre_dispatch_block_reason("SkipBlind", obs_small, {"blind_select_ready": True})
        )
        self.assertIsNone(
            fsm.pre_dispatch_block_reason("PlayHand", {"phase": "selecting_hand"}, None)
        )
        fsm.clear_pre_dispatch_hold()
        self.assertIsNone(fsm.pre_dispatch_hold_reason)
        self.assertEqual(fsm.pre_dispatch_hold_elapsed_s, 0.0)

    def test_consecutive_skip_blind_turbo_blocks_stale_second_skip(self) -> None:
        clock = _FakeClock()
        fsm = ActionBarrierFSM(commit_timeout_s=3.0, settle_timeout_s=5.0, clock=clock)
        pre_obs = {
            "phase": "blind_select",
            "ante": 1,
            "round": 0,
            "blind_on_deck": "Small",
            "skips": 0,
        }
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
        stale_meta = dict(
            pre_meta,
            blind_status_on_deck="Skipped",
            blind_select_ready=False,
            tag_transition_pending=True,
        )
        self.assertEqual(fsm.observe(pre_obs, stale_meta), BarrierState.AWAITING_COMMIT)
        self.assertTrue(fsm.is_blocking)

        # Big pane appears but still settling (tag_transition_pending=True).
        clock.advance(0.020)
        big_obs = {
            "phase": "blind_select",
            "ante": 1,
            "round": 0,
            "blind_on_deck": "Big",
            "skips": 1,
        }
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
                {
                    "state_epoch": 6,
                    "blind_select_ready": True,
                    "tag_transition_pending": False,
                    "phase_ready": True,
                },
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
            fsm.observe(
                {"phase": "blind_select", "blind_on_deck": "Big"}, None, source="balatrobot"
            ),
            BarrierState.IDLE_READY,
        )
        self.assertTrue(fsm.is_ready)

    def test_chattering_readiness_resets_debounce_timer_and_blocks_dispatch(self) -> None:
        clock = _FakeClock(10.0)
        fsm = ActionBarrierFSM(clock=clock)
        obs = {"phase": "blind_select", "blind_on_deck": "Small"}
        ready_meta = {
            "state_epoch": 5,
            "blind_on_deck": "Small",
            "blind_status_on_deck": "Select",
            "blind_select_ready": True,
            "phase_ready": True,
            "state_complete": True,
            "controller_locked": False,
            "queues_pending_n": 0,
            "tag_transition_pending": False,
        }
        unready_meta = dict(ready_meta, phase_ready=False)

        # Frame becomes ready at t=10.000 -> starts blind-boundary timer.
        self.assertFalse(
            fsm.check_pre_dispatch(obs, ready_meta, source="exporter", action_kind="SelectBlind")
        )
        # 48ms later: still blocked (<60ms).
        clock.advance(0.048)
        self.assertFalse(
            fsm.check_pre_dispatch(obs, ready_meta, source="exporter", action_kind="SelectBlind")
        )
        # 16ms chattering dip to phase_ready=False resets timer.
        clock.advance(0.016)
        self.assertFalse(
            fsm.check_pre_dispatch(obs, unready_meta, source="exporter", action_kind="SelectBlind")
        )
        # Recovers to ready=True at t=10.064 -> must wait a FULL fresh 60ms.
        self.assertFalse(
            fsm.check_pre_dispatch(obs, ready_meta, source="exporter", action_kind="SelectBlind")
        )
        clock.advance(0.059)
        self.assertFalse(
            fsm.check_pre_dispatch(obs, ready_meta, source="exporter", action_kind="SelectBlind")
        )
        clock.advance(0.001)
        self.assertTrue(
            fsm.check_pre_dispatch(obs, ready_meta, source="exporter", action_kind="SelectBlind")
        )

    def test_general_actions_zero_debounce_immediate_even_after_new_run(self) -> None:
        clock = _FakeClock(50.0)
        fsm = ActionBarrierFSM(clock=clock)
        shop_obs = {"phase": "shop", "dollars": 10}
        shop_meta = {
            "state_epoch": 20,
            "phase_ready": True,
            "state_complete": True,
            "controller_locked": False,
            "queues_pending_n": 0,
            "tag_transition_pending": False,
        }
        hand_obs = {"phase": "selecting_hand", "hands_left": 4}
        hand_meta = dict(shop_meta, state_epoch=21)

        for kind in ("PlayHand", "Discard", "Buy", "Sell", "Reroll", "PickPackCard", "CashOut"):
            obs = hand_obs if kind in ("PlayHand", "Discard") else shop_obs
            meta = hand_meta if kind in ("PlayHand", "Discard") else shop_meta
            with self.subTest(kind=kind, phase="initial"):
                self.assertEqual(
                    fsm.pre_dispatch_debounce_remaining_s(
                        obs, meta, source="exporter", action_kind=kind
                    ),
                    0.0,
                )
                self.assertTrue(
                    fsm.check_pre_dispatch(obs, meta, source="exporter", action_kind=kind)
                )

        # notify_transition_start("new_run") / state reset / state_epoch change
        # must never throttle normal actions.
        fsm.notify_transition_start("new_run")
        for epoch, kind, obs, meta in (
            (22, "PlayHand", hand_obs, hand_meta),
            (23, "Discard", hand_obs, hand_meta),
            (24, "Buy", shop_obs, shop_meta),
            (25, "Sell", shop_obs, shop_meta),
            (26, "Reroll", shop_obs, shop_meta),
            (27, "PickPackCard", shop_obs, shop_meta),
            (28, "CashOut", shop_obs, shop_meta),
        ):
            cur_meta = dict(meta, state_epoch=epoch)
            with self.subTest(kind=kind, epoch=epoch):
                self.assertEqual(
                    fsm.pre_dispatch_debounce_remaining_s(
                        obs, cur_meta, source="exporter", action_kind=kind
                    ),
                    0.0,
                )
                self.assertTrue(
                    fsm.check_pre_dispatch(obs, cur_meta, source="exporter", action_kind=kind)
                )

        # force_reset (new run / game_over hard reset) likewise leaves 0ms.
        fsm.force_reset()
        self.assertEqual(
            fsm.pre_dispatch_debounce_remaining_s(
                shop_obs, shop_meta, source="exporter", action_kind="Buy"
            ),
            0.0,
        )
        self.assertTrue(
            fsm.check_pre_dispatch(shop_obs, shop_meta, source="exporter", action_kind="Buy")
        )

    def test_blind_boundary_debounce_capped_within_80ms_and_new_run_after_restart(self) -> None:
        clock = _FakeClock(1.0)
        fsm = ActionBarrierFSM(clock=clock)
        self.assertGreaterEqual(fsm.debounce_transition_s, 0.05)
        self.assertLessEqual(fsm.debounce_transition_s, 0.08)
        self.assertEqual(fsm.debounce_normal_s, 0.0)
        obs = {"phase": "blind_select", "blind_on_deck": "Small"}
        meta = {
            "state_epoch": 1,
            "blind_on_deck": "Small",
            "blind_status_on_deck": "Select",
            "blind_select_ready": True,
            "phase_ready": True,
            "state_complete": True,
            "controller_locked": False,
            "queues_pending_n": 0,
            "tag_transition_pending": False,
        }
        for kind in ("SelectBlind", "SkipBlind"):
            rem = fsm.pre_dispatch_debounce_remaining_s(
                obs, meta, source="exporter", action_kind=kind
            )
            self.assertGreater(rem, 0.0)
            self.assertLessEqual(rem, 0.08)
            self.assertFalse(fsm.check_pre_dispatch(obs, meta, source="exporter", action_kind=kind))

        # auto_restart new_run resets blind-boundary readiness but stays <=80ms.
        fsm.notify_transition_start("new_run")
        new_obs = {"phase": "blind_select", "blind_on_deck": "Big"}
        new_meta = dict(meta, state_epoch=2, blind_on_deck="Big")
        rem = fsm.pre_dispatch_debounce_remaining_s(
            new_obs, new_meta, source="exporter", action_kind="SelectBlind"
        )
        self.assertGreater(rem, 0.0)
        self.assertLessEqual(rem, 0.08)
        self.assertFalse(
            fsm.check_pre_dispatch(new_obs, new_meta, source="exporter", action_kind="SelectBlind")
        )
        clock.advance(0.059)
        self.assertFalse(
            fsm.check_pre_dispatch(new_obs, new_meta, source="exporter", action_kind="SelectBlind")
        )
        clock.advance(0.001)
        self.assertTrue(
            fsm.check_pre_dispatch(new_obs, new_meta, source="exporter", action_kind="SelectBlind")
        )

        # Legacy larger constructor arg is capped at the 80ms blind-boundary max.
        capped = ActionBarrierFSM(clock=_FakeClock(5.0), debounce_transition_s=0.18)
        self.assertLessEqual(capped.debounce_transition_s, 0.08)
        self.assertLessEqual(
            capped.pre_dispatch_debounce_remaining_s(
                obs, meta, source="exporter", action_kind="SkipBlind"
            ),
            0.08,
        )

    def test_pre_dispatch_blocks_unready_blind_select_and_post_restart_and_key_change(self) -> None:
        clock = _FakeClock(1.0)
        fsm = ActionBarrierFSM(clock=clock)
        base_obs = {"phase": "blind_select", "blind_on_deck": "Small"}
        ready_meta = {
            "state_epoch": 1,
            "blind_on_deck": "Small",
            "blind_status_on_deck": "Select",
            "blind_select_ready": True,
            "phase_ready": True,
            "state_complete": True,
            "controller_locked": False,
            "queues_pending_n": 0,
            "tag_transition_pending": False,
        }

        # Missing blind_on_deck blocked.
        no_bod_obs = {"phase": "blind_select"}
        no_bod_meta = dict(ready_meta, blind_on_deck=None)
        self.assertFalse(
            fsm.check_pre_dispatch(
                no_bod_obs, no_bod_meta, source="exporter", action_kind="SelectBlind"
            )
        )
        clock.advance(0.5)
        self.assertFalse(
            fsm.check_pre_dispatch(
                no_bod_obs, no_bod_meta, source="exporter", action_kind="SelectBlind"
            )
        )

        # blind_select_ready=False blocked.
        unready_bs = dict(ready_meta, blind_select_ready=False)
        self.assertFalse(
            fsm.check_pre_dispatch(
                base_obs, unready_bs, source="exporter", action_kind="SelectBlind"
            )
        )

        # Skipped blind status blocked.
        skipped_bs = dict(ready_meta, blind_status_on_deck="Skipped")
        self.assertFalse(
            fsm.check_pre_dispatch(
                base_obs, skipped_bs, source="exporter", action_kind="SelectBlind"
            )
        )

        # Key change (Small -> Big) resets the <=80ms blind-boundary timer.
        self.assertFalse(
            fsm.check_pre_dispatch(
                base_obs, ready_meta, source="exporter", action_kind="SelectBlind"
            )
        )
        clock.advance(0.15)
        big_obs = {"phase": "blind_select", "blind_on_deck": "Big"}
        big_meta = dict(ready_meta, blind_on_deck="Big")
        self.assertFalse(
            fsm.check_pre_dispatch(big_obs, big_meta, source="exporter", action_kind="SelectBlind")
        )
        clock.advance(0.059)
        self.assertFalse(
            fsm.check_pre_dispatch(big_obs, big_meta, source="exporter", action_kind="SelectBlind")
        )
        clock.advance(0.001)
        self.assertTrue(
            fsm.check_pre_dispatch(big_obs, big_meta, source="exporter", action_kind="SelectBlind")
        )

    def test_refusal_circuit_breaker_trips_at_three_and_resets(self) -> None:
        clock = _FakeClock(20.0)
        logs: list[str] = []
        fsm = ActionBarrierFSM(
            max_same_epoch_refusals=3,
            clock=clock,
            log=logs.append,
        )
        obs = {"phase": "blind_select", "blind_on_deck": "Small"}
        meta = {
            "state_epoch": 7,
            "blind_on_deck": "Small",
            "blind_status_on_deck": "Select",
            "blind_select_ready": True,
            "phase_ready": True,
            "state_complete": True,
            "controller_locked": False,
            "queues_pending_n": 0,
            "tag_transition_pending": False,
        }
        # Start debounce timer first.
        self.assertFalse(
            fsm.check_pre_dispatch(obs, meta, source="exporter", action_kind="SkipBlind")
        )
        self.assertIsNotNone(fsm._ready_since)

        # 1st and 2nd refusals on same (epoch, phase, blind_on_deck) do not trip.
        self.assertFalse(
            fsm.record_refusal(obs, meta, source="exporter", action_kind="SkipBlind", reason="err1")
        )
        self.assertFalse(
            fsm.record_refusal(obs, meta, source="exporter", action_kind="SkipBlind", reason="err2")
        )
        # 3rd consecutive refusal trips breaker, logs diagnostic, resets debounce & counter.
        self.assertTrue(
            fsm.record_refusal(obs, meta, source="exporter", action_kind="SkipBlind", reason="err3")
        )
        self.assertTrue(logs)
        self.assertIn("refusal_circuit_breaker_tripped", logs[-1])
        self.assertIsNone(fsm._ready_since)
        self.assertEqual(fsm._same_epoch_refusals, 0)

        # Changing epoch resets the refusal counter.
        self.assertFalse(fsm.record_refusal(obs, meta, source="exporter", action_kind="SkipBlind"))
        self.assertFalse(fsm.record_refusal(obs, meta, source="exporter", action_kind="SkipBlind"))
        meta_next = dict(meta, state_epoch=8)
        self.assertFalse(
            fsm.record_refusal(obs, meta_next, source="exporter", action_kind="SkipBlind")
        )
        self.assertEqual(fsm._same_epoch_refusals, 1)

    def test_live2_nonblocking_events_and_balatrobot_bypass_preserved(self) -> None:
        clock = _FakeClock(30.0)
        fsm = ActionBarrierFSM(clock=clock)
        # LIVE-2: non-blocking queue entries leave queues_pending_n == 0 -> ready.
        obs = {"phase": "selecting_hand", "hands_left": 4}
        live2_meta = {
            "state_epoch": 9,
            "phase_ready": True,
            "state_complete": True,
            "controller_locked": False,
            "queues_pending_n": 0,
            "tag_transition_pending": False,
            "queue_summary": {"base": 2, "main": 1, "other": 1, "pending_blocking": 0},
        }
        self.assertEqual(
            fsm.pre_dispatch_debounce_remaining_s(
                obs, live2_meta, source="exporter", action_kind="PlayHand"
            ),
            0.0,
        )
        self.assertTrue(
            fsm.check_pre_dispatch(obs, live2_meta, source="exporter", action_kind="PlayHand")
        )

        # new_run does not throttle normal actions.
        fsm.notify_transition_start("new_run")
        self.assertEqual(
            fsm.pre_dispatch_debounce_remaining_s(
                obs, dict(live2_meta, state_epoch=10), source="exporter", action_kind="PlayHand"
            ),
            0.0,
        )
        self.assertTrue(
            fsm.check_pre_dispatch(
                obs, dict(live2_meta, state_epoch=10), source="exporter", action_kind="PlayHand"
            )
        )

        # RPC-only balatrobot source (no fsd_meta) bypasses debounce (0ms).
        fsm.notify_transition_start("new_run")
        self.assertTrue(
            fsm.check_pre_dispatch(
                {"phase": "blind_select", "blind_on_deck": "Small"},
                None,
                source="balatrobot",
                action_kind="SelectBlind",
            )
        )

    def test_unified_pre_dispatch_reason_matches_check_pre_dispatch(self) -> None:
        clock = _FakeClock(50.0)
        fsm = ActionBarrierFSM(clock=clock)
        # Missing exporter metadata: blind_select without blind_on_deck blocks
        # SelectBlind in both helpers; with blind_on_deck both pass immediately.
        self.assertEqual(
            fsm.pre_dispatch_block_reason(
                "SelectBlind",
                {"phase": "blind_select", "blind_on_deck": None},
                None,
                source="balatrobot",
            ),
            "blind_on_deck_missing",
        )
        self.assertFalse(
            fsm.check_pre_dispatch(
                {"phase": "blind_select", "blind_on_deck": None},
                None,
                source="balatrobot",
                action_kind="SelectBlind",
            )
        )
        self.assertIsNone(
            fsm.pre_dispatch_block_reason(
                "SelectBlind",
                {"phase": "blind_select", "blind_on_deck": "Small"},
                None,
                source="balatrobot",
            )
        )
        self.assertTrue(
            fsm.check_pre_dispatch(
                {"phase": "blind_select", "blind_on_deck": "Small"},
                None,
                source="balatrobot",
                action_kind="SelectBlind",
            )
        )
        # Unified helper catches phase_ready=False for PlayHand too.
        self.assertEqual(
            fsm.pre_dispatch_block_reason(
                "PlayHand",
                {"phase": "selecting_hand"},
                {"phase_ready": False},
                source="exporter",
            ),
            "phase_not_ready",
        )
        # Debounce remaining reports exact remaining window without stalling.
        ready_obs = {"phase": "blind_select", "blind_on_deck": "Small"}
        ready_meta = {"state_epoch": 1, "phase_ready": True, "blind_select_ready": True}
        self.assertAlmostEqual(
            fsm.pre_dispatch_debounce_remaining_s(
                ready_obs, ready_meta, source="exporter", action_kind="SelectBlind"
            ),
            fsm.debounce_transition_s,
        )
        clock.advance(fsm.debounce_transition_s)
        self.assertEqual(
            fsm.pre_dispatch_debounce_remaining_s(
                ready_obs, ready_meta, source="exporter", action_kind="SelectBlind"
            ),
            0.0,
        )
        self.assertTrue(
            fsm.check_pre_dispatch(
                ready_obs, ready_meta, source="exporter", action_kind="SelectBlind"
            )
        )

    def test_mark_dispatched_refreshes_started_at_after_blocking_rpc(self) -> None:
        clock = _FakeClock(0.0)
        fsm = ActionBarrierFSM(commit_timeout_s=3.0, settle_timeout_s=5.0, clock=clock)
        pre_obs = {"phase": "selecting_hand", "hands_left": 4}
        pre_meta = {"state_epoch": 1, "phase_ready": True}
        fsm.begin_dispatch("PlayHand", pre_obs, pre_meta)
        self.assertEqual(fsm.state, BarrierState.DISPATCHING)
        assert fsm.anchor is not None
        self.assertEqual(fsm.anchor.started_at, 0.0)

        # Simulate a >= 3.0s (4.0s) blocking PlayHand RPC animation.
        clock.advance(4.0)
        fsm.mark_dispatched()
        self.assertEqual(fsm.state, BarrierState.AWAITING_COMMIT)
        assert fsm.anchor is not None
        self.assertAlmostEqual(fsm.anchor.started_at, 4.0)

        # 50ms post-dispatch poll must stay AWAITING_COMMIT (no immediate timeout).
        clock.advance(0.05)
        self.assertEqual(fsm.observe(None, None), BarrierState.AWAITING_COMMIT)
        self.assertTrue(fsm.is_blocking)

        # Just under commit_timeout_s post-dispatch stays AWAITING_COMMIT.
        clock.advance(2.94)
        self.assertEqual(fsm.observe(None, None), BarrierState.AWAITING_COMMIT)

        # Crossing 3.0s post-dispatch transitions cleanly to RECOVERING.
        clock.advance(0.02)
        self.assertEqual(fsm.observe(None, None), BarrierState.RECOVERING)

    def test_absent_observation_never_satisfies_commit_or_settle(self) -> None:
        clock = _FakeClock(10.0)
        fsm = ActionBarrierFSM(commit_timeout_s=2.0, settle_timeout_s=3.0, clock=clock)
        # SwapJokers with obs=None, fsd_meta=None must NOT treat absent meta as committed.
        fsm.begin_dispatch(
            "SwapJokers",
            {"phase": "selecting_hand", "jokers": [{"key": "j_a"}, {"key": "j_b"}]},
            {"state_epoch": 5, "state_fingerprint": "fp1"},
        )
        fsm.mark_dispatched()
        clock.advance(0.1)
        self.assertEqual(fsm.observe(None, None), BarrierState.AWAITING_COMMIT)
        clock.advance(2.0)
        self.assertEqual(fsm.observe(None, None), BarrierState.RECOVERING)

        # AWAITING_SETTLE with obs=None, fsd_meta=None must wait for settle_timeout_s.
        fsm.force_reset()
        fsm.begin_dispatch(
            "PlayHand",
            {"phase": "selecting_hand", "hands_left": 4},
            {"state_epoch": 1, "phase_ready": True},
        )
        fsm.mark_dispatched()
        self.assertEqual(
            fsm.observe(
                {"phase": "selecting_hand", "hands_left": 3},
                {"state_epoch": 2, "phase_ready": False},
            ),
            BarrierState.AWAITING_SETTLE,
        )
        clock.advance(0.5)
        self.assertEqual(fsm.observe(None, None), BarrierState.AWAITING_SETTLE)
        clock.advance(2.6)
        self.assertEqual(fsm.observe(None, None), BarrierState.RECOVERING)


if __name__ == "__main__":
    unittest.main()
