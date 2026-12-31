"""Tests for live run lifecycle signals: Exporter, adapter/barrier, agent, HUD."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.action_barrier import ActionBarrierFSM
from balatro_fsd.bridge.live_state_source import (
    LiveStateSample,
    exporter_view_to_gamestate,
)
from balatro_fsd.bridge.player_view_adapter import (
    FSD_META_KEYS,
    PlayerViewAdapter,
    extract_fsd_meta,
)
from tests.unit.test_live_state_source import _make_selecting_hand_view
from tests.unit.test_lua_companion_exporter import (
    _configure,
    _load_exporter,
    _lua_table,
    _make_g,
)

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    LuaRuntime = None  # type: ignore[assignment,misc]

HAS_LUPA = LuaRuntime is not None


def _meta(
    *,
    gen: int = 1,
    kind: str = "new",
    digest: str = "a" * 24,
    public_id: str = "p" * 24,
    overlay: bool = False,
    overlay_kind: str = "none",
    settings: bool = False,
    endless: bool = False,
    win_screen: bool = False,
    inactive: str | None = None,
    fingerprint: str = "fp1",
) -> dict[str, Any]:
    return {
        "phase_ready": True,
        "anim_idle": True,
        "state_complete": True,
        "controller_locked": False,
        "state_fingerprint": fingerprint,
        "board_fingerprint": fingerprint,
        "ui_fingerprint": "ui1",
        "frame_id": gen,
        "run_generation": gen,
        "run_start_kind": kind,
        "run_digest": digest,
        "run_public_id": public_id,
        "overlay_open": overlay,
        "overlay_kind": overlay_kind,
        "settings_paused": settings,
        "endless": endless,
        "win_screen": win_screen,
        "inactive_phase": inactive,
        "blind_on_deck": None,
        "pack_open": False,
        "round_eval_ready": False,
        "terminal_state": False,
        "hand_cards_n": 8,
        "joker_cards_n": 0,
        "queues_pending_n": 0,
    }


def _sample(view: dict[str, Any], meta: dict[str, Any]) -> LiveStateSample:
    view = copy.deepcopy(view)
    view["fsd_meta"] = meta
    snap, mask = PlayerViewAdapter(strict=False).translate(view)
    return LiveStateSample(
        gamestate=exporter_view_to_gamestate(view, snap),
        snapshot=snap,
        mask=mask,
        source="exporter",
        player_view=view,
        fsd_meta=extract_fsd_meta(view),
    )


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class ExporterLifecycleSignalsTest(unittest.TestCase):
    def test_start_run_hook_generation_kind_dedupe_and_fallback(self) -> None:
        lua, exporter = _load_exporter()
        g = _make_g("selecting_hand", deck=[])
        lua.globals().G = _lua_table(lua, g)
        base = json.loads(exporter.export_json())
        self.assertEqual(base["fsd_meta"]["run_generation"], 0)
        self.assertEqual(base["fsd_meta"]["run_start_kind"], "unknown")

        # G.start_run preferred; delegated FUNCS.start_run increments once.
        lua.execute(
            "ORIG_CALLS = 0; "
            "G.start_run = function(self, args) ORIG_CALLS = ORIG_CALLS + 1; return 'ok' end; "
            "G.FUNCS = {start_run = function(self, args) return G:start_run(args) end}"
        )
        exporter.export_json()  # installs wrapper
        lua.execute("G:start_run({})")
        view = json.loads(exporter.export_json())
        self.assertEqual(view["fsd_meta"]["run_generation"], 1)
        self.assertEqual(view["fsd_meta"]["run_start_kind"], "new")
        lua.execute("G.FUNCS.start_run(nil, {savetext='saved'})")
        view = json.loads(exporter.export_json())
        self.assertEqual(view["fsd_meta"]["run_generation"], 2)
        self.assertEqual(view["fsd_meta"]["run_start_kind"], "continue")
        self.assertEqual(lua.globals().ORIG_CALLS, 2)

        # Missing hook: G.GAME table replacement fallback increments generation.
        lua2, exporter2 = _load_exporter()
        g1 = _make_g("selecting_hand", deck=[])
        lua2.globals().G = _lua_table(lua2, g1)
        exporter2.export_json()
        g2 = _make_g("selecting_hand", deck=[])
        lua2.globals().G = _lua_table(lua2, g2)
        view2 = json.loads(exporter2.export_json())
        self.assertEqual(view2["fsd_meta"]["run_generation"], 1)
        self.assertEqual(view2["fsd_meta"]["run_start_kind"], "unknown")

    def test_run_digest_is_irreversible_and_meta_fields_typed(self) -> None:
        lua, exporter = _load_exporter()
        g = _make_g("selecting_hand", deck=[])
        g["GAME"]["pseudorandom"] = {"seed": "SECRET_SEED"}
        g["GAME"]["stake"] = 3
        g["GAME"]["selected_back"] = {"effect": {"center": {"key": "b_blue"}}}
        g["GAME"]["challenge"] = {"id": "c_omelette_1"}
        lua.globals().G = _lua_table(lua, g)
        raw = exporter.export_json()
        view = json.loads(raw)
        meta = view["fsd_meta"]
        # Raw seed is exposed ONLY via diagnostic fsd_meta.seed; never in the
        # public PlayerView body or pseudorandom fields.
        public_only = {k: v for k, v in view.items() if k != "fsd_meta"}
        self.assertNotIn("SECRET_SEED", json.dumps(public_only))
        self.assertEqual(meta["seed"], "SECRET_SEED")
        self.assertNotIn("pseudorandom", raw)
        self.assertRegex(meta["run_digest"], r"^[0-9a-f]{24}$")
        self.assertRegex(meta["run_public_id"], r"^[0-9a-f]{24}$")
        first_digest = meta["run_digest"]
        first_public = meta["run_public_id"]
        self.assertIs(meta["overlay_open"], False)
        self.assertEqual(meta["overlay_kind"], "none")
        self.assertIs(meta["settings_paused"], False)
        self.assertIs(meta["endless"], False)
        self.assertIs(meta["win_screen"], False)

        # Stable digest for same seed; changes on seed change.
        self.assertEqual(json.loads(exporter.export_json())["fsd_meta"]["run_digest"], first_digest)
        lua.execute("G.GAME.pseudorandom = {seed = 'OTHER_SEED'}")
        self.assertNotEqual(
            json.loads(exporter.export_json())["fsd_meta"]["run_digest"], first_digest
        )
        # Missing seed -> JSON null.
        lua.execute("G.GAME.pseudorandom = nil")
        self.assertIsNone(json.loads(exporter.export_json())["fsd_meta"]["run_digest"])

        # Public id changes with deck/stake/challenge.
        lua.execute("G.GAME.pseudorandom = {seed = 'SECRET_SEED'}")
        self.assertEqual(
            json.loads(exporter.export_json())["fsd_meta"]["run_public_id"],
            first_public,
        )
        lua.execute("G.GAME.stake = 4")
        self.assertNotEqual(
            json.loads(exporter.export_json())["fsd_meta"]["run_public_id"], first_public
        )

        # Overlay / settings / endless / win screen / inactive menu.
        lua.execute(
            "G.OVERLAY_MENU = {config = {id = 'options'}}; G.SETTINGS = {paused = true}"
        )
        meta = json.loads(exporter.export_json())["fsd_meta"]
        self.assertIs(meta["overlay_open"], True)
        self.assertEqual(meta["overlay_kind"], "options")
        self.assertIs(meta["settings_paused"], True)

        lua.execute(
            "G.OVERLAY_MENU = true; G.SETTINGS = nil; "
            "G.GAME.won = true; G.GAME.round_resets.ante = 9; G.GAME.win_ante = 8"
        )
        meta = json.loads(exporter.export_json())["fsd_meta"]
        self.assertEqual(meta["overlay_kind"], "overlay")
        self.assertIs(meta["endless"], True)

        lua.execute("G.GAME.round_resets.ante = 8; G.STATE = 3")  # ROUND_EVAL
        meta = json.loads(exporter.export_json())["fsd_meta"]
        self.assertIs(meta["win_screen"], True)
        self.assertIs(meta["endless"], False)

        # Inactive menu phase (add MENU state mapping).
        lua.execute(
            "G.GAME.won = false; G.OVERLAY_MENU = nil; "
            "G.STATES.MENU = 11; G.STATE = 11"
        )
        meta = json.loads(exporter.export_json())["fsd_meta"]
        self.assertEqual(meta["inactive_phase"], "menu")

    def test_fingerprint_overlay_paused_vs_run_identity_and_urgent_edge(self) -> None:
        lua, exporter = _load_exporter(with_mock_socket=True)
        tmp = tempfile.mkdtemp(prefix="fsd_life_")
        _configure(
            lua,
            exporter,
            {
                "enabled": True,
                "min_push_interval_s": 0.25,
                "always_write_file": True,
                "fallback_path": str(Path(tmp) / "view.json"),
                "tcp_heartbeat_interval_s": 0,
            },
        )
        g = _make_g("selecting_hand", deck=[])
        G = _lua_table(lua, g)
        lua.globals().G = G
        self.assertTrue(exporter.tick(G, 1.0))
        base = json.loads(exporter.export_json())
        board_fp = base["fsd_meta"]["board_fingerprint"]
        epoch = base["fsd_meta"]["state_epoch"]

        # Overlay open: urgent edge delivered between 0.1s cap and 0.25s throttle,
        # board fingerprint/state_epoch unchanged.
        lua.execute("G.OVERLAY_MENU = {}")
        self.assertFalse(exporter.tick(G, 1.05))  # below 0.1s urgent cap
        self.assertTrue(exporter.tick(G, 1.11))
        opened = json.loads(exporter.export_json())["fsd_meta"]
        self.assertIs(opened["overlay_open"], True)
        self.assertEqual(opened["board_fingerprint"], board_fp)
        self.assertEqual(opened["state_epoch"], epoch)

        # Overlay close also urgent.
        lua.execute("G.OVERLAY_MENU = nil")
        self.assertFalse(exporter.tick(G, 1.15))
        self.assertTrue(exporter.tick(G, 1.23))
        closed = json.loads(exporter.export_json())["fsd_meta"]
        self.assertIs(closed["overlay_open"], False)
        self.assertEqual(closed["state_epoch"], epoch)

        # Run generation change alters public board fingerprint and epoch.
        lua.execute("E_RUN_CHANGE = true")
        lua.globals().BalatroFSD_Exporter._run_generation = 3
        lua.execute("G.GAME.selected_back = {effect = {center = {key = 'b_blue'}}}")
        self.assertFalse(exporter.tick(G, 1.30))
        self.assertTrue(exporter.tick(G, 1.40))
        changed = json.loads(exporter.export_json())["fsd_meta"]
        self.assertGreater(changed["state_epoch"], epoch)
        self.assertNotEqual(changed["board_fingerprint"], board_fp)
        self.assertEqual(changed["run_generation"], 3)


class AdapterMetaAndBarrierOverlayTest(unittest.TestCase):
    def test_extract_fsd_meta_new_keys_and_normalization(self) -> None:
        for key in (
            "run_generation",
            "run_start_kind",
            "run_digest",
            "run_public_id",
            "overlay_open",
            "overlay_kind",
            "settings_paused",
            "endless",
            "win_screen",
        ):
            self.assertIn(key, FSD_META_KEYS)
        view = {
            "fsd_meta": {
                "run_generation": 4,
                "run_start_kind": "continue",
                "run_digest": "abcdef0123456789abcdef01",
                "run_public_id": "0123456789abcdef01234567",
                "overlay_open": True,
                "overlay_kind": "options",
                "settings_paused": False,
                "endless": True,
                "win_screen": False,
                "unknown_hidden": "drop",
            }
        }
        meta = extract_fsd_meta(view)
        assert meta is not None
        self.assertEqual(meta["run_generation"], 4)
        self.assertEqual(meta["run_start_kind"], "continue")
        self.assertEqual(meta["overlay_kind"], "options")
        self.assertIs(meta["overlay_open"], True)
        self.assertNotIn("unknown_hidden", meta)

        bad = extract_fsd_meta(
            {
                "fsd_meta": {
                    "run_generation": -2,
                    "run_start_kind": "bogus",
                    "run_digest": "not-hex!",
                    "run_public_id": "",
                    "overlay_open": "yes",
                    "overlay_kind": "secret",
                    "settings_paused": 1,
                    "endless": "true",
                    "win_screen": None,
                }
            }
        )
        assert bad is not None
        self.assertNotIn("run_generation", bad)
        self.assertEqual(bad["run_start_kind"], "unknown")
        self.assertEqual(bad["overlay_kind"], "other")
        self.assertNotIn("run_digest", bad)
        self.assertNotIn("run_public_id", bad)
        self.assertNotIn("overlay_open", bad)
        self.assertNotIn("settings_paused", bad)
        self.assertNotIn("endless", bad)
        self.assertNotIn("win_screen", bad)
        self.assertIsNone(extract_fsd_meta({"phase": "shop"}))

    def test_overlay_gamestate_keeps_active_phase_and_key_set(self) -> None:
        view = _make_segment_view(overlay=True)
        snap, _mask = PlayerViewAdapter(strict=False).translate(view)
        gs = exporter_view_to_gamestate(view, snap)
        self.assertEqual(set(gs), {"state", "phase", "won"})
        self.assertEqual(gs["phase"], "selecting_hand")
        self.assertEqual(gs["state"], "SELECTING_HAND")
        self.assertNotIn("run_digest", json.dumps(snap))

    def test_barrier_overlay_and_settings_hold_then_resume_at_0ms(self) -> None:
        clock = {"t": 100.0}
        barrier = ActionBarrierFSM(clock=lambda: clock["t"])
        view = _make_segment_view(overlay=True, overlay_kind="options")
        snap, _ = PlayerViewAdapter(strict=False).translate(view)
        meta = extract_fsd_meta(view)
        self.assertEqual(
            barrier.pre_dispatch_block_reason("PlayHand", snap, meta), "overlay_open"
        )
        self.assertFalse(barrier.check_pre_dispatch(snap, meta, action_kind="PlayHand", now=100.0))
        # Repeated overlay polls never increment refusal breaker or reset readiness.
        for i in range(8):
            clock["t"] = 100.0 + i * 0.01
            barrier.check_pre_dispatch(
                snap, meta, action_kind="SelectBlind", now=clock["t"]
            )
            barrier.observe(snap, meta, now=clock["t"])
        self.assertEqual(barrier.same_epoch_refusals, 0)
        # Overlay release: general action passes immediately (0ms) with no extra wait.
        view_open_false = copy.deepcopy(view)
        view_open_false["fsd_meta"]["overlay_open"] = False
        view_open_false["fsd_meta"]["overlay_kind"] = "none"
        snap2, _ = PlayerViewAdapter(strict=False).translate(view_open_false)
        meta2 = extract_fsd_meta(view_open_false)
        clock["t"] += 0.001
        self.assertTrue(
            barrier.check_pre_dispatch(snap2, meta2, action_kind="PlayHand", now=clock["t"])
        )
        self.assertEqual(
            barrier.pre_dispatch_block_reason("PlayHand", snap2, meta2), None
        )

        # Settings paused hold reason.
        view_pause = _make_segment_view(overlay=False, settings=True)
        snapp, _ = PlayerViewAdapter(strict=False).translate(view_pause)
        metap = extract_fsd_meta(view_pause)
        self.assertEqual(
            barrier.pre_dispatch_block_reason("SelectBlind", snapp, metap),
            "settings_paused",
        )
        self.assertFalse(
            barrier.check_pre_dispatch(
                snapp, metap, action_kind="SelectBlind", now=102.0
            )
        )

        # Blind-boundary debounce remains bounded <= 80ms after overlay release.
        clk = {"t": 300.0}
        b3 = ActionBarrierFSM(clock=lambda: clk["t"])
        self.assertFalse(
            b3.check_pre_dispatch(snap2, meta2, action_kind="SelectBlind", now=300.0)
        )
        clk["t"] = 300.059
        self.assertFalse(
            b3.check_pre_dispatch(snap2, meta2, action_kind="SelectBlind", now=300.059)
        )
        clk["t"] = 300.061
        self.assertTrue(
            b3.check_pre_dispatch(snap2, meta2, action_kind="SelectBlind", now=300.061)
        )
        self.assertLessEqual(b3.debounce_transition_s, 0.08)


def _make_segment_view(
    *, overlay: bool = False, overlay_kind: str = "none", settings: bool = False
) -> dict[str, Any]:
    view = _make_selecting_hand_view(ante=1, round_num=1)
    view["run"]["back"] = "b_blue"
    view["run"]["stake"] = 3
    view["game"]["stake"] = 3
    view["fsd_meta"] = _meta(
        overlay=overlay, overlay_kind=overlay_kind, settings=settings
    )
    return view


class AgentLifecycleSignalTest(unittest.TestCase):
    def setUp(self) -> None:
        from tests.unit.test_win11_false_gameover_hud_fix import _load_cli_module

        self.cli = _load_cli_module()

    def _run(
        self,
        samples: list[LiveStateSample],
        *,
        extra_args: list[str] | None = None,
        max_steps: int | None = None,
        policy_cls: Any = None,
        observe: Any = None,
    ) -> tuple[int, list[tuple[str, Any]], dict[str, Any], dict[str, Any]]:
        from tests.unit.test_win11_false_gameover_hud_fix import _run_agent_with_cli

        state_box: dict[str, Any] = {}

        class Source:
            def __init__(self) -> None:
                self.samples = list(samples)
                self.i = 0
                self.state_source = "exporter"
                self.exporter_host = "127.0.0.1"
                self.exporter_port = 47830
                self.receiver_port = 47830
                self.fallback_to_balatrobot = True
                self.receiver = None
                self._receiver = None
                self.action_barrier = ActionBarrierFSM()

            def fetch(self) -> LiveStateSample:
                if observe is not None and self.i > 0:
                    observe(self.i, self, state_box)
                idx = min(self.i, len(self.samples) - 1)
                self.i += 1
                return self.samples[idx]

            def invalidate_cached_view(self) -> bool:
                return True

            def close(self) -> None:
                pass

        class Client:
            def __init__(self) -> None:
                self.rpc_calls: list[tuple[str, Any]] = []
                self.calls: list[tuple[str, Any]] = []
                self.gamestate_value = {"state": "MENU"}

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                return copy.deepcopy(self.gamestate_value)

            def menu(self) -> dict[str, Any]:
                self.rpc_calls.append(("menu", None))
                return {"ok": True}

            def start(self, **kwargs: Any) -> dict[str, Any]:
                self.rpc_calls.append(("start", dict(kwargs)))
                return {"ok": True}

            def call(self, method: str, params: Any = None, **_kw: Any) -> Any:
                self.calls.append((method, params))
                self.rpc_calls.append((method, params))
                return {"ok": True}

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        hud_dir = Path(tmp.name) / "BalatroFSD_HUD"
        hud_dir.mkdir()
        jsonl_path = Path(tmp.name) / "run.jsonl"
        client = Client()
        source = Source()
        state_box["hud_dir"] = hud_dir
        state_box["jsonl"] = jsonl_path
        state_box["client"] = client

        def patch(stack: Any, mod: Any) -> None:
            stack.enter_context(
                mock.patch.object(mod, "LiveStateSource", lambda *_a, **_k: source)
            )
            stack.enter_context(
                mock.patch.object(mod, "BalatroBotRPCClient", lambda *_a, **_k: client)
            )
            stack.enter_context(
                mock.patch.object(mod, "_probe_game_reachability", return_value=(True, True))
            )

        args = [
            "--hud-dir",
            str(hud_dir),
            "--log-jsonl",
            str(jsonl_path),
            "--no-auto-log-rotate",
            "--restart-delay-s",
            "0",
            "--menu-wait-s",
            "1.0",
            "--menu-poll-s",
            "0",
            "--menu-stable-polls",
            "1",
            "--menu-cooldown-s",
            "0",
            "--post-start-cooldown-s",
            "0",
        ]
        if extra_args:
            args.extend(extra_args)
        code, _out, _ = _run_agent_with_cli(
            self.cli,
            patch_cli=patch,
            extra_args=args,
            max_steps=max_steps if max_steps is not None else len(samples),
            policy_cls=policy_cls,
        )
        hud_state = (
            json.loads((hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8"))
            if (hud_dir / "fsd_hud_state.json").exists()
            else {}
        )
        self.jsonl_path = jsonl_path
        return code, client.rpc_calls, hud_state, state_box

    def _jsonl(self) -> list[dict[str, Any]]:
        if not self.jsonl_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_manual_menu_with_auto_restart_never_calls_menu_or_start(self) -> None:
        base = _make_segment_view()
        menu_view = _make_segment_view()
        menu_view["fsd_meta"]["inactive_phase"] = "menu"
        s0 = _sample(base, _meta(gen=1))
        s1 = _sample(menu_view, _meta(gen=1, inactive="menu"))
        observed: list[str] = []

        def observe(step: int, source: Any, box: dict[str, Any]) -> None:
            path = box["hud_dir"] / "fsd_hud_state.json"
            if path.exists():
                observed.append(json.loads(path.read_text())["lifecycle"])

        code, rpc_calls, hud_state, box = self._run(
            [s0, s1, s1, s1],
            extra_args=[
                "--auto-restart",
                "--deck",
                "RED",
                "--stake",
                "WHITE",
                "--repeat-last-run",
            ],
            observe=observe,
        )
        self.assertEqual(code, 0)
        self.assertEqual(rpc_calls, [])
        self.assertIn("menu", observed)
        self.assertEqual(hud_state.get("menu_reason"), "manual")
        self.assertEqual(hud_state.get("wait_reason"), "manual_menu_wait")
        self.assertEqual(hud_state.get("phase"), "menu")
        self.assertEqual(hud_state.get("last_deck"), "BLUE")
        self.assertEqual(hud_state.get("last_stake"), "GREEN")
        waits = [r.get("wait") for r in self._jsonl() if r.get("wait")]
        self.assertIn("manual_menu_wait", waits)

    def test_manual_menu_then_new_run_boundary_resets_and_syncs_identity(self) -> None:
        base = _make_segment_view()
        menu_view = _make_segment_view()
        menu_view["fsd_meta"]["inactive_phase"] = "menu"
        s0 = _sample(base, _meta(gen=1, digest="a" * 24, public_id="p" * 24))
        s1 = _sample(
            menu_view,
            _meta(
                gen=1,
                digest="a" * 24,
                public_id="p" * 24,
                inactive="menu",
            ),
        )
        new_view = _make_segment_view()
        new_view["run"]["back"] = "b_yellow"
        new_view["run"]["stake"] = 4
        new_view["game"]["stake"] = 4
        s2 = _sample(new_view, _meta(gen=2, digest="b" * 24, public_id="q" * 24))
        seen_new_run: list[str] = []
        barrier_counts: list[int] = []

        def observe(step: int, source: Any, box: dict[str, Any]) -> None:
            path = box["hud_dir"] / "fsd_hud_state.json"
            if path.exists():
                seen_new_run.append(json.loads(path.read_text())["lifecycle"])
            barrier_counts.append(source.action_barrier.same_epoch_refusals)

        code, rpc_calls, hud_state, box = self._run(
            [s0, s1, s2, s2],
            extra_args=["--auto-restart", "--repeat-last-run"],
            observe=observe,
        )
        self.assertEqual(code, 0)
        self.assertEqual(rpc_calls, [])
        self.assertIn("new_run", seen_new_run)
        self.assertEqual(hud_state.get("run_deck"), "YELLOW")
        self.assertEqual(hud_state.get("run_stake"), "BLACK")
        self.assertEqual(hud_state.get("run_generation"), 2)
        self.assertEqual(hud_state.get("last_deck"), "YELLOW")
        self.assertEqual(hud_state.get("last_stake"), "BLACK")

    def test_manual_menu_then_continue_preserves_state_no_start(self) -> None:
        base = _make_segment_view()
        menu_view = _make_segment_view()
        menu_view["fsd_meta"]["inactive_phase"] = "menu"
        s0 = _sample(base, _meta(gen=1))
        s1 = _sample(menu_view, _meta(gen=1, inactive="menu"))
        s2 = _sample(
            _make_segment_view(),
            _meta(gen=2, kind="continue"),
        )
        preserved: list[int] = []

        def observe(step: int, source: Any, box: dict[str, Any]) -> None:
            if step == 1:
                source.action_barrier._same_epoch_refusals = 1
            else:
                preserved.append(source.action_barrier.same_epoch_refusals)

        code, rpc_calls, hud_state, box = self._run(
            [s0, s1, s2, s2],
            extra_args=["--auto-restart", "--repeat-last-run"],
            observe=observe,
        )
        self.assertEqual(code, 0)
        self.assertEqual(rpc_calls, [])
        self.assertEqual(hud_state.get("run_deck"), "BLUE")
        self.assertEqual(hud_state.get("run_stake"), "GREEN")
        self.assertEqual(hud_state.get("last_deck"), "BLUE")
        self.assertEqual(hud_state.get("last_stake"), "GREEN")
        self.assertIn(1, preserved)

    def test_no_digest_generation_bump_same_public_identity_does_not_reset(self) -> None:
        base = _make_segment_view()
        samples = []
        for gen in range(4):
            meta = _meta(gen=gen, kind="unknown", digest="", public_id="p" * 24)
            meta["run_digest"] = None
            samples.append(_sample(base, meta))
        observed_lifecycles: list[str] = []
        observed_refusals: list[int] = []

        def observe(step: int, source: Any, box: dict[str, Any]) -> None:
            path = box["hud_dir"] / "fsd_hud_state.json"
            if path.exists():
                observed_lifecycles.append(
                    str(json.loads(path.read_text()).get("lifecycle"))
                )
            if step == 1:
                source.action_barrier._same_epoch_refusals = 1
            else:
                observed_refusals.append(source.action_barrier.same_epoch_refusals)

        code, rpc_calls, hud_state, _box = self._run(
            samples,
            extra_args=["--auto-restart", "--repeat-last-run"],
            observe=observe,
        )
        self.assertEqual(code, 0)
        self.assertEqual(rpc_calls, [])
        self.assertNotIn("new_run", observed_lifecycles)
        self.assertTrue(observed_refusals)
        self.assertIn(1, observed_refusals)
        self.assertEqual(hud_state.get("run_deck"), "BLUE")
        self.assertEqual(hud_state.get("run_stake"), "GREEN")
        self.assertEqual(hud_state.get("last_deck"), "BLUE")
        self.assertEqual(hud_state.get("last_stake"), "GREEN")

    def test_no_digest_phase_regression_creates_new_run_boundary(self) -> None:
        base = _make_segment_view()
        later = copy.deepcopy(base)
        later["game"]["ante"] = 3
        later["game"]["round"] = 5
        m0 = _meta(gen=0, kind="unknown", public_id="p" * 24)
        m0["run_digest"] = None
        m1 = _meta(gen=1, kind="unknown", public_id="p" * 24)
        m1["run_digest"] = None
        s0 = _sample(later, m0)
        s1 = _sample(base, m1)  # ante/round regression while digest unavailable
        observed: list[str] = []

        def observe(step: int, source: Any, box: dict[str, Any]) -> None:
            path = box["hud_dir"] / "fsd_hud_state.json"
            if path.exists():
                observed.append(str(json.loads(path.read_text()).get("lifecycle")))

        code, rpc_calls, hud_state, _box = self._run(
            [s0, s1, s1],
            extra_args=["--auto-restart", "--repeat-last-run"],
            observe=observe,
        )
        self.assertEqual(code, 0)
        self.assertEqual(rpc_calls, [])
        self.assertIn("new_run", observed)

    def test_overlay_hold_skips_inference_and_resumes_immediately(self) -> None:
        from balatro_fsd.schema import ActionDecision, OperationMode

        calls: list[int] = []

        class Policy:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                self.obs_version = "v9_all_deck"
                self.used_ema = True
                self.last_card_target_info = {}
                self.last_reroll_guard_info = {}

            def decide(self, snapshot: dict[str, Any], mask: dict[str, Any], **_k: Any):
                calls.append(1)
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=False,
                    action=None,
                    proposals=[],
                    p_win=0.5,
                )

        base = _make_segment_view()
        s0 = _sample(base, _meta(gen=1, overlay=True, overlay_kind="options"))
        s1 = _sample(base, _meta(gen=1))
        s2 = _sample(base, _meta(gen=1))
        observed: list[str] = []

        def observe(step: int, source: Any, box: dict[str, Any]) -> None:
            path = box["hud_dir"] / "fsd_hud_state.json"
            if path.exists():
                data = json.loads(path.read_text())
                observed.append(str(data.get("lifecycle")) + ":" + str(data.get("wait_reason")))

        code, rpc_calls, hud_state, box = self._run(
            [s0, s1, s2], policy_cls=Policy, observe=observe
        )
        self.assertEqual(code, 0)
        self.assertEqual(rpc_calls, [])
        # Step 1 (overlay) holds; steps 2 and 3 call inference.
        self.assertEqual(len(calls), 2)
        self.assertTrue(any(item.startswith("overlay:overlay_hold") for item in observed))
        waits = [r.get("wait") for r in self._jsonl() if r.get("wait")]
        self.assertIn("overlay_hold", waits)

    def test_settings_paused_hold_and_terminal_precedence_helper(self) -> None:
        self.assertIsNone(self._overlay_reason({"settings_paused": True}, "round_eval", "win"))
        self.assertEqual(
            self._overlay_reason({"settings_paused": True}, "selecting_hand", None),
            "settings_paused",
        )
        self.assertIsNone(self._overlay_reason({"settings_paused": True}, "menu", None))
        self.assertEqual(
            self._overlay_reason({"overlay_open": True}, "selecting_hand", None),
            "overlay_open",
        )
        self.assertIsNone(self._overlay_reason(None, "selecting_hand", None))

        base = _make_segment_view()
        s0 = _sample(base, _meta(gen=1, settings=True))
        s1 = _sample(base, _meta(gen=1))
        observed: list[str] = []

        from balatro_fsd.schema import ActionDecision, OperationMode

        calls: list[int] = []

        class Policy:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                self.obs_version = "v9_all_deck"
                self.used_ema = True
                self.last_card_target_info = {}
                self.last_reroll_guard_info = {}

            def decide(self, snapshot: dict[str, Any], mask: dict[str, Any], **_k: Any):
                calls.append(1)
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=False,
                    action=None,
                    proposals=[],
                    p_win=0.5,
                )

        def observe(step: int, source: Any, box: dict[str, Any]) -> None:
            path = box["hud_dir"] / "fsd_hud_state.json"
            if path.exists():
                observed.append(str(json.loads(path.read_text()).get("lifecycle")))

        code, _rpc, _hud, _box = self._run([s0, s1], policy_cls=Policy, observe=observe)
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        self.assertIn("overlay", observed)

    def _overlay_reason(self, meta: Any, phase: Any, terminal: Any) -> Any:
        fn = getattr(self.cli, "_overlay_hold_reason", None)
        if fn is None:
            return None
        return fn(meta, phase, terminal)


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class HudLifecycleSignalsTest(unittest.TestCase):
    def _load_hud(self):
        from tests.unit.test_win11_hud_ux_v2 import _load_hud

        return _load_hud()

    def _set_lifecycle_state(self, lua: Any, **fields: Any) -> None:
        from tests.unit.test_win11_hud_ux_v2 import WALL_NOW, _base_state, _poll, _set_state

        payload = _base_state(
            status=fields.pop("status", "RUNNING"),
            updated_at=fields.pop("updated_at", WALL_NOW),
        )
        payload.update(fields)
        _set_state(lua, payload)
        _poll(lua, now_s=100.0, wall=payload.get("updated_at", WALL_NOW))

    def test_badge_lifecycle_labels_colors_and_priority(self) -> None:
        lua = self._load_hud()
        from tests.unit.test_win11_hud_ux_v2 import _badge

        cases = [
            ({"status": "RUNNING", "lifecycle": "menu"}, "MENU"),
            ({"status": "IDLE", "lifecycle": "new_run"}, "NEW RUN"),
            ({"status": "RUNNING", "lifecycle": "overlay", "overlay_open": True}, "OVERLAY"),
            ({"status": "RUNNING", "lifecycle": "victory"}, "VICTORY"),
            ({"status": "RUNNING", "lifecycle": "endless"}, "ENDLESS"),
            ({"status": "THINKING", "lifecycle": "endless", "busy": True}, "THINKING"),
            ({"status": "RUNNING", "lifecycle": "menu", "paused": True}, "PAUSED"),
            ({"status": "DISCONNECTED", "lifecycle": "overlay"}, "DISCONNECTED"),
        ]
        for state, expected in cases:
            key, label, *_ = _badge(lua, state, {"pacing": "normal"}, {})
            self.assertEqual(key, expected, state)
            self.assertEqual(label, expected, state)
        from tests.unit.test_win11_hud_ux_v2 import _eval_rows

        clear, reason, reset_run, guidance, *_ = _eval_rows(
            lua,
            {
                "status": "RUNNING",
                "lifecycle": "overlay",
                "overlay_open": True,
                "overlay_kind": "options",
            },
            {"now_s": 100.0, "now_wall": 1700000000, "last_receive_s": 100.0},
        )
        self.assertTrue(clear)
        self.assertEqual(reason, "overlay")
        self.assertIn("held", str(guidance))
        self.assertFalse(reset_run)

        clear, reason, reset_run, guidance, *_ = _eval_rows(
            lua,
            {"status": "IDLE", "lifecycle": "menu"},
            {"now_s": 100.0, "now_wall": 1700000000, "last_receive_s": 100.0},
        )
        self.assertTrue(clear)
        self.assertEqual(reset_run, True)
        self.assertIn("Main menu", str(guidance))

        clear, reason, reset_run, guidance, *_ = _eval_rows(
            lua,
            {
                "status": "RUNNING",
                "lifecycle": "victory",
                "ante": 8,
                "run_deck": "BLUE",
                "run_stake": "GOLD",
            },
            {"now_s": 100.0, "now_wall": 1700000000, "last_receive_s": 100.0},
        )
        self.assertTrue(clear)
        self.assertFalse(reset_run)
        self.assertIn("Victory - A8 BLUE/GOLD", str(guidance))

    def test_state_file_parses_lifecycle_fields_and_run_generation_reset(self) -> None:
        lua = self._load_hud()
        from tests.unit.test_win11_hud_ux_v2 import WALL_NOW, _draw, _joined_text

        self._set_lifecycle_state(
            lua,
            lifecycle="run",
            run_generation=1,
            run_start_kind="new",
            run_deck="BLUE",
            run_stake="GREEN",
            run_challenge="c_omelette_1",
            win_ante=8,
            menu_reason="",
            wait_reason="",
        )
        state = lua.globals().BalatroFSD_HUD.state
        self.assertEqual(str(state.lifecycle), "run")
        self.assertEqual(int(state.run_generation), 1)
        self.assertEqual(str(state.run_deck), "BLUE")
        self.assertEqual(str(state.run_stake), "GREEN")
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertIn("BLUE/GREEN", text)
        self.assertIn("Ch:c_omelette_1", text)

        # Menu lifecycle overlays guidance and resets sticky.
        lua.execute("BalatroFSD_HUD._sticky.action_label = 'Play Flush'")
        from tests.unit.test_win11_hud_ux_v2 import _base_state, _poll, _set_state

        payload = _base_state(
            status="RUNNING",
            lifecycle="menu",
            run_generation=1,
            run_deck="BLUE",
            run_stake="GREEN",
            phase="menu",
            updated_at=WALL_NOW + 1,
        )
        _set_state(lua, payload)
        _poll(lua, now_s=101.0, wall=WALL_NOW + 1)
        _draw(lua, now_s=101.1, wall=WALL_NOW + 1)
        text = _joined_text(lua)
        self.assertIn("MENU", text)
        self.assertIn("Main menu - select run", text)
        self.assertIsNone(lua.eval("BalatroFSD_HUD._sticky.action_label"))

        # New run generation resets sticky again.
        lua.execute("BalatroFSD_HUD._sticky.action_label = 'Play Flush'")
        payload = _base_state(
            status="RUNNING",
            lifecycle="run",
            run_generation=2,
            run_deck="YELLOW",
            run_stake="BLACK",
            updated_at=WALL_NOW + 2,
        )
        _set_state(lua, payload)
        _poll(lua, now_s=102.0, wall=WALL_NOW + 2)
        self.assertIsNone(lua.eval("BalatroFSD_HUD._sticky.action_label"))

    def test_full_panel_overlay_cue_victory_and_meta_append(self) -> None:
        lua = self._load_hud()
        from tests.unit.test_win11_hud_ux_v2 import (
            WALL_NOW,
            _base_state,
            _draw,
            _joined_text,
            _poll,
            _set_state,
        )

        # Overlay preserves sticky with [HOLD] cue (dimmed).
        lua.execute(
            "BalatroFSD_HUD._sticky.action_label = 'Play Flush'; "
            "BalatroFSD_HUD._sticky.action_kind = 'play'; "
            "BalatroFSD_HUD._sticky.top_candidates = {}"
        )
        payload = _base_state(
            status="RUNNING",
            lifecycle="overlay",
            overlay_open=True,
            overlay_kind="options",
            phase="selecting_hand",
            action_label="Play Flush",
            updated_at=WALL_NOW,
        )
        _set_state(lua, payload)
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertIn("OVERLAY", text)
        self.assertIn("Play Flush", text)
        self.assertIn("[HOLD]", text)

        # Victory guidance and 100% win token.
        payload = _base_state(
            status="RUNNING",
            lifecycle="victory",
            run_won=True,
            run_deck="BLUE",
            run_stake="GOLD",
            phase="round_eval",
            wins=3,
            losses=1,
            updated_at=WALL_NOW + 1,
        )
        _set_state(lua, payload)
        _poll(lua, now_s=101.0, wall=WALL_NOW + 1)
        _draw(lua, now_s=101.1, wall=WALL_NOW + 1)
        text = _joined_text(lua)
        self.assertIn("VICTORY", text)
        self.assertIn("Victory", text)
        self.assertIn("BLUE/GOLD", text)
        self.assertIn("100%", text)
        self.assertIn("W3/L1", text)

        # New run full guidance.
        payload = _base_state(
            status="RUNNING",
            lifecycle="new_run",
            run_generation=4,
            run_deck="YELLOW",
            run_stake="BLACK",
            action_label="-",
            p_win=None,
            updated_at=WALL_NOW + 2,
        )
        _set_state(lua, payload)
        _poll(lua, now_s=102.0, wall=WALL_NOW + 2)
        _draw(lua, now_s=102.1, wall=WALL_NOW + 2)
        text = _joined_text(lua)
        self.assertIn("NEW RUN", text)
        self.assertIn("New run", text)
        self.assertIn("YELLOW/BLACK", text)

    def test_legacy_payload_meta_line_unchanged_without_lifecycle_fields(self) -> None:
        lua = self._load_hud()
        from tests.unit.test_win11_hud_ux_v2 import (
            WALL_NOW,
            _base_state,
            _draw,
            _joined_text,
            _poll,
            _set_state,
        )

        payload = _base_state()
        for key in (
            "lifecycle",
            "run_generation",
            "run_start_kind",
            "run_deck",
            "run_stake",
            "run_challenge",
            "run_won",
            "run_endless",
            "win_ante",
            "overlay_open",
            "overlay_kind",
            "settings_paused",
            "menu_reason",
            "wait_reason",
        ):
            payload.pop(key, None)
        _set_state(lua, payload)
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertNotIn("--/--", text)
        self.assertIn("W0/L45", text)
        self.assertIn("A3 R7", text)
        meta_line = str(lua.eval("BalatroFSD_HUD._build_display_lines().meta_line"))
        self.assertNotIn("--/--", meta_line)
        self.assertEqual(
            meta_line,
            "W0/L45  ·  A3 R7  ·  Pacing Normal  ·  Auto:ON  ·  41ms",
        )

    def test_mini_center_anchors_fixed_across_lifecycle_variants(self) -> None:
        lua = self._load_hud()
        from tests.unit.test_win11_hud_ux_v2 import (
            CONTROL_PATH,
            WALL_NOW,
            _base_state,
            _button_map,
            _center_parts,
            _draw,
            _poll,
            _rects,
            _set_state,
            _write_file,
        )

        lua.globals().MOCK_SCREEN_W = 1280
        _write_file(
            lua,
            CONTROL_PATH,
            json.dumps({"compact": True, "pacing": "normal", "seq": 1}),
        )
        variants = [
            {"lifecycle": "run", "run_deck": "BLUE", "run_stake": "GREEN"},
            {"lifecycle": "menu", "run_deck": "BLUE", "run_stake": "GREEN"},
            {"lifecycle": "new_run", "run_deck": "YELLOW", "run_stake": "BLACK"},
            {"lifecycle": "overlay", "overlay_open": True, "overlay_kind": "options"},
            {"lifecycle": "victory", "run_won": True, "run_deck": "BLUE", "run_stake": "GOLD"},
            {"lifecycle": "endless", "run_deck": "BLUE", "run_stake": "GREEN"},
            {"lifecycle": "game_over", "run_deck": "BLUE", "run_stake": "GREEN"},
        ]
        gauge_xs: set[float] = set()
        win_xs: set[float] = set()
        sep_xs: set[float] = set()
        action_xs: set[float] = set()
        f5_xs: set[float] = set()
        pill_widths: set[float] = set()
        for index, variant in enumerate(variants):
            payload = _base_state(
                status="RUNNING",
                p_win=0.42,
                action_label="Play Flush",
                action_kind="play",
                top_candidates=[{"label": "Play Flush", "prob": 0.7}],
                updated_at=WALL_NOW + index,
                **variant,
            )
            _set_state(lua, payload)
            _poll(lua, now_s=100.0 + index, wall=WALL_NOW + index)
            lua.execute(
                "BalatroFSD_HUD._anim.pwin_disp = nil; "
                "BalatroFSD_HUD._anim.pwin_prev = nil; "
                "BalatroFSD_HUD._display_p_win = nil"
            )
            _draw(lua, now_s=100.1 + index, wall=WALL_NOW + index)
            rects = _rects(lua)
            gauge = next(
                r
                for r in rects
                if r["mode"] == "fill" and r["w"] == 40.0 and 10.0 <= r["h"] <= 16.0
            )
            gauge_xs.add(gauge["x"])
            pill = next(
                r
                for r in rects
                if r["mode"] == "fill"
                and r["w"] != 40.0
                and abs(r["x"] - (float(lua.globals().BalatroFSD_HUD.ui.x) + 8.0)) <= 1e-6
                and r["y"] > float(lua.globals().BalatroFSD_HUD.ui.y)
            )
            pill_widths.add(pill["w"])
            f5 = _button_map(lua)["f5"]
            f5_xs.add(f5["x"])
            win, sep, action = _center_parts(lua)
            win_xs.add(win["x"])
            sep_xs.add(sep["x"])
            action_xs.add(action["x"])
        self.assertEqual(len(gauge_xs), 1, gauge_xs)
        self.assertEqual(len(win_xs), 1, win_xs)
        self.assertEqual(len(sep_xs), 1, sep_xs)
        self.assertEqual(len(action_xs), 1, action_xs)
        self.assertEqual(len(f5_xs), 1, f5_xs)
        self.assertEqual(len(pill_widths), 1, pill_widths)


if __name__ == "__main__":
    unittest.main()
