"""CPU-only tests for offline JSONL seed + blind/boss diagnostic telemetry."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.action_barrier import ActionBarrierFSM
from balatro_fsd.bridge.live_log_rotator import LiveLogRotator
from balatro_fsd.bridge.live_state_source import LiveStateSample
from balatro_fsd.bridge.player_view_adapter import (
    FSD_META_KEYS,
    PlayerViewAdapter,
    extract_fsd_meta,
    sanitize_public_player_view,
)
from balatro_fsd.live.anomaly_logger import AsyncRunLogger
from tests.unit.test_live_state_source import _make_selecting_hand_view
from tests.unit.test_lua_companion_exporter import (
    _load_exporter,
    _lua_table,
    _make_g,
)
from tests.unit.test_win11_false_gameover_hud_fix import _run_agent_with_cli


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _make_sample(
    *,
    phase: str = "selecting_hand",
    ante: int = 1,
    round_num: int = 1,
    deck: str = "b_blue",
    stake: int = 1,
    seed: Any = "ABCD1234",
    include_seed: bool = True,
    blind_name: str | None = "The Wall",
    blind_key: str | None = "bl_wall",
    won: bool = False,
    fp: str = "fp1",
    gen: int = 1,
    digest: str = "a" * 24,
    public_id: str = "p" * 24,
) -> LiveStateSample:
    view = _make_selecting_hand_view()
    view["phase"] = phase
    view["run"]["back"] = deck
    view["run"]["stake"] = stake
    view["run"]["won"] = won
    view["game"]["ante"] = ante
    view["game"]["round"] = round_num
    view["game"]["stake"] = stake
    if phase == "game_over":
        view["current_round"]["hands_left"] = 0
        view["current_round"]["discards_left"] = 0
        view["game"]["chips"] = 0
        view["hand"] = []
    if blind_name is not None or blind_key is not None:
        view["blind"] = {
            "key": blind_key,
            "name": blind_name or "",
            "chips": 1200,
            "mult": 4,
            "dollars": 5,
            "boss": True,
            "disabled": False,
            "eye_hands": [],
            "mouth_hand": None,
        }
    else:
        view["blind"] = None
    meta: dict[str, Any] = {
        "phase_ready": True,
        "anim_idle": True,
        "state_complete": True,
        "controller_locked": False,
        "state_fingerprint": fp,
        "board_fingerprint": fp,
        "ui_fingerprint": "ui1",
        "frame_id": 1,
        "blind_select_ready": True,
        "tag_transition_pending": False,
        "round_eval_ready": True,
        "run_generation": gen,
        "run_start_kind": "new",
        "run_digest": digest,
        "run_public_id": public_id,
        "overlay_open": False,
        "overlay_kind": "none",
        "settings_paused": False,
        "endless": False,
        "win_screen": False,
        "inactive_phase": None,
        "terminal_state": phase == "game_over",
    }
    if include_seed:
        meta["seed"] = seed
    view["fsd_meta"] = meta
    snap, mask = PlayerViewAdapter(strict=False).translate(view)
    raw_state = "GAME_OVER" if phase == "game_over" else phase.upper()
    return LiveStateSample(
        gamestate={"state": raw_state, "phase": phase, "won": won},
        snapshot=snap,
        mask=mask,
        source="exporter",
        player_view=view,
        fsd_meta=extract_fsd_meta(view),
    )


class ExporterSeedAndBlindTelemetryTest(unittest.TestCase):
    def test_extract_run_seed_nil_safe_and_menu_gated(self) -> None:
        lua, exporter = _load_exporter()

        # Valid string seed in active phase.
        g = _make_g("selecting_hand", deck=[])
        g["GAME"]["pseudorandom"] = {"seed": "Z9Y8X7W6"}
        g["GAME"]["blind"] = {
            "config": {"blind": {"key": "bl_wall", "name": "The Wall", "mult": 4, "dollars": 5}},
            "chips": 1200,
            "mult": 4,
            "dollars": 5,
            "boss": True,
        }
        lua.globals().G = _lua_table(lua, g)
        view = json.loads(exporter.export_json())
        self.assertEqual(view["fsd_meta"]["seed"], "Z9Y8X7W6")
        self.assertEqual(view["blind"]["key"], "bl_wall")
        self.assertEqual(view["blind"]["name"], "The Wall")

        # G.GAME.seed alone is ignored (only G.GAME.pseudorandom.seed is read).
        lua.execute("G.GAME.pseudorandom = nil; G.GAME.seed = 'IGNORED_TOP_SEED'")
        view = json.loads(exporter.export_json())
        self.assertIsNone(view["fsd_meta"]["seed"])
        self.assertNotIn("IGNORED_TOP_SEED", json.dumps(view))

        # Empty string and non-strings yield nil/JSON null.
        for expr in ("''", "12345", "true", "{}"):
            lua.execute(f"G.GAME.pseudorandom = {{seed = {expr}}}")
            self.assertIsNone(json.loads(exporter.export_json())["fsd_meta"]["seed"], expr)

        # Missing G.GAME yields nil/JSON null.
        lua.execute("G.GAME = nil")
        self.assertIsNone(json.loads(exporter.export_json())["fsd_meta"]["seed"])

        # Menu and splash states yield JSON null even if G.GAME.pseudorandom.seed lingers.
        for state_name, state_code in (("MENU", 99), ("SPLASH", 98)):
            g_menu = _make_g("selecting_hand", deck=[])
            g_menu["STATES"][state_name] = state_code
            g_menu["STATE"] = state_code
            g_menu["GAME"]["pseudorandom"] = {"seed": "STALE_MENU_SEED"}
            lua.globals().G = _lua_table(lua, g_menu)
            view_menu = json.loads(exporter.export_json())
            self.assertIsNone(view_menu["fsd_meta"]["seed"], state_name)
            self.assertNotIn("STALE_MENU_SEED", json.dumps(view_menu), state_name)

        # Public-state-only: seed NEVER enters sanitize_public_player_view or StateSnapshot.
        g_pub = _make_g("selecting_hand", deck=[])
        g_pub["GAME"]["pseudorandom"] = {"seed": "PUBLIC_CHECK_SEED"}
        lua.globals().G = _lua_table(lua, g_pub)
        full_view = json.loads(exporter.export_json())
        self.assertEqual(full_view["fsd_meta"]["seed"], "PUBLIC_CHECK_SEED")
        sanitized = sanitize_public_player_view(full_view)
        self.assertNotIn("fsd_meta", sanitized)
        self.assertNotIn("seed", sanitized)
        self.assertNotIn("PUBLIC_CHECK_SEED", json.dumps(sanitized))
        snap, mask = PlayerViewAdapter(strict=False).translate(full_view)
        self.assertNotIn("PUBLIC_CHECK_SEED", json.dumps(snap))
        self.assertNotIn("PUBLIC_CHECK_SEED", json.dumps(mask))
        self.assertNotIn("seed", snap)

    def test_blind_info_exported_for_selecting_round_eval_and_game_over(self) -> None:
        lua, exporter = _load_exporter()
        for phase_key in ("selecting_hand", "round_eval", "game_over"):
            g = _make_g(phase_key, deck=[])
            g["GAME"]["blind"] = {
                "config": {
                    "blind": {
                        "key": "bl_psychic",
                        "name": "The Psychic",
                        "mult": 2,
                        "dollars": 5,
                    }
                },
                "chips": 600,
                "mult": 2,
                "dollars": 5,
                "boss": True,
            }
            lua.globals().G = _lua_table(lua, g)
            view = json.loads(exporter.export_json())
            self.assertEqual(view["phase"], phase_key)
            self.assertEqual(view["blind"]["key"], "bl_psychic")
            self.assertEqual(view["blind"]["name"], "The Psychic")

    def test_extract_fsd_meta_seed_sanitization(self) -> None:
        self.assertIn("seed", FSD_META_KEYS)
        ok = extract_fsd_meta({"fsd_meta": {"seed": "RUN1SEED"}})
        assert ok is not None
        self.assertEqual(ok["seed"], "RUN1SEED")

        none_meta = extract_fsd_meta({"fsd_meta": {"seed": None}})
        assert none_meta is not None
        self.assertIsNone(none_meta["seed"])

        for bad_val in ("", 123, True, ["x"], {"k": "v"}):
            bad = extract_fsd_meta({"fsd_meta": {"seed": bad_val}})
            assert bad is not None
            self.assertNotIn("seed", bad, repr(bad_val))


class LiveLogRotatorAndAsyncLoggerSeedTest(unittest.TestCase):
    def test_rotator_session_start_game_over_and_reset_between_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rot = LiveLogRotator(log_dir=tmp, lazy=True)
            rot.set_session_metadata(git_sha="abc123", checkpoint="ckpt.pt")
            p1 = rot.start_run("BLUE", "WHITE", session_fields={"seed": "SEED_RUN_1"})
            assert p1 is not None
            rot.write_outcome("loss", step=3, seed="SEED_RUN_1", blind_name="The Water", blind_key="bl_water")
            rot.end_run()

            # Second run opened without seed must NOT inherit SEED_RUN_1.
            p2 = rot.start_run("RED", "GOLD")
            assert p2 is not None
            rot.write_outcome("win", step=1)
            rot.close()

            r1 = _read_jsonl(p1)
            self.assertEqual(r1[0]["event"], "session_start")
            self.assertEqual(r1[0]["seed"], "SEED_RUN_1")
            go1 = [r for r in r1 if r["event"] == "game_over"][0]
            self.assertEqual(go1["seed"], "SEED_RUN_1")
            self.assertEqual(go1["blind_name"], "The Water")
            self.assertEqual(go1["blind_key"], "bl_water")

            r2 = _read_jsonl(p2)
            self.assertEqual(r2[0]["event"], "session_start")
            self.assertIsNone(r2[0]["seed"])
            go2 = [r for r in r2 if r["event"] == "game_over"][0]
            self.assertIsNone(go2["seed"])
            self.assertIsNone(go2["blind_name"])
            self.assertIsNone(go2["blind_key"])

    def test_async_logger_session_end_carries_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger = AsyncRunLogger(log_dir=tmp, lazy=True)
            path = logger.start_run("BLUE", "GOLD", session_fields={"seed": "SYNC_SEED"})
            assert path is not None
            logger.write_session_end(clean_exit=True, seed="SYNC_SEED")
            logger.close()

            records = _read_jsonl(path)
            self.assertEqual(records[0]["seed"], "SYNC_SEED")
            end = [r for r in records if r["event"] == "session_end"][0]
            self.assertEqual(end["seed"], "SYNC_SEED")
            self.assertEqual(end["context"]["seed"], "SYNC_SEED")


class AgentJsonlSeedAndBlindTelemetryTest(unittest.TestCase):
    def _run_samples(self, samples: list[LiveStateSample], *, max_steps: int) -> list[Path]:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        class Source:
            def __init__(self) -> None:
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
                idx = min(self.i, len(samples) - 1)
                self.i += 1
                return samples[idx]

            def invalidate_cached_view(self) -> bool:
                return True

            def close(self) -> None:
                pass

        class Client:
            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                return {"state": "MENU"}

            def menu(self) -> dict[str, Any]:
                return {"ok": True}

            def start(self, **_kwargs: Any) -> dict[str, Any]:
                return {"ok": True}

            def call(self, _method: str, _params: Any = None, **_kw: Any) -> Any:
                return {"ok": True}

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log_dir = Path(tmp.name) / "auto_live_logs"
        hud_dir = Path(tmp.name) / "BalatroFSD_HUD"
        hud_dir.mkdir()
        source = Source()
        client = Client()

        def patch(stack: Any, mod: Any) -> None:
            stack.enter_context(
                mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", log_dir)
            )
            stack.enter_context(
                mock.patch.object(mod, "LiveStateSource", lambda *_a, **_k: source)
            )
            stack.enter_context(
                mock.patch.object(mod, "BalatroBotRPCClient", lambda *_a, **_k: client)
            )
            stack.enter_context(
                mock.patch.object(mod, "_probe_game_reachability", return_value=(True, True))
            )

        import scripts.run_balatrobot_agent as agent_cli

        args = [
            "--hud-dir",
            str(hud_dir),
            "--auto-restart",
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
        code, _combined, _ = _run_agent_with_cli(
            agent_cli,
            patch_cli=patch,
            extra_args=args,
            max_steps=max_steps,
            auto_log=True,
        )
        self.assertEqual(code, 0)
        return sorted(log_dir.glob("*.jsonl"))

    def test_first_seed_preserved_blind_fallback_and_restart_resets(self) -> None:
        # Run 1: frame 1 has no seed (session_start.seed=null), frame 2 captures
        # FIRST_RUN_SEED, frame 3 changes/drops seed, terminal game_over drops blind.
        r1_f1 = _make_sample(
            phase="selecting_hand",
            ante=1,
            round_num=1,
            seed=None,
            blind_name="The Wall",
            blind_key="bl_wall",
            fp="r1f1",
            gen=1,
            digest="1" * 24,
            public_id="a" * 24,
        )
        r1_f2 = _make_sample(
            phase="selecting_hand",
            ante=1,
            round_num=1,
            seed="FIRST_RUN_SEED",
            blind_name="The Wall",
            blind_key="bl_wall",
            fp="r1f2",
            gen=1,
            digest="1" * 24,
            public_id="a" * 24,
        )
        r1_f3 = _make_sample(
            phase="selecting_hand",
            ante=1,
            round_num=2,
            seed="DIFFERENT_LATER_SEED",
            blind_name="The Water",
            blind_key="bl_water",
            fp="r1f3",
            gen=1,
            digest="1" * 24,
            public_id="a" * 24,
        )
        r1_over = _make_sample(
            phase="game_over",
            ante=1,
            round_num=2,
            seed=None,
            blind_name=None,
            blind_key=None,
            fp="r1over",
            gen=1,
            digest="1" * 24,
            public_id="a" * 24,
        )
        # Run 2: new run boundary after auto-restart; must NOT inherit Run 1 seed/blind.
        r2_f1 = _make_sample(
            phase="selecting_hand",
            ante=1,
            round_num=1,
            deck="b_red",
            stake=8,
            seed="SECOND_RUN_SEED",
            blind_name="The Psychic",
            blind_key="bl_psychic",
            fp="r2f1",
            gen=2,
            digest="2" * 24,
            public_id="b" * 24,
        )
        r2_over = _make_sample(
            phase="game_over",
            ante=1,
            round_num=1,
            deck="b_red",
            stake=8,
            seed=None,
            blind_name=None,
            blind_key=None,
            fp="r2over",
            gen=2,
            digest="2" * 24,
            public_id="b" * 24,
        )
        files = self._run_samples(
            [r1_f1, r1_f2, r1_f3, r1_over, r2_f1, r2_over],
            max_steps=6,
        )
        self.assertEqual(len(files), 2, files)

        run1 = _read_jsonl(files[0])
        self.assertEqual(run1[0]["event"], "session_start")
        self.assertIsNone(run1[0]["seed"])
        go1 = [r for r in run1 if r["event"] == "game_over"][0]
        self.assertEqual(go1["seed"], "FIRST_RUN_SEED")
        self.assertEqual(go1["blind_name"], "The Water")
        self.assertEqual(go1["blind_key"], "bl_water")
        end1 = [r for r in run1 if r["event"] == "session_end"][0]
        self.assertEqual(end1["seed"], "FIRST_RUN_SEED")

        run2 = _read_jsonl(files[1])
        self.assertEqual(run2[0]["event"], "session_start")
        self.assertEqual(run2[0]["seed"], "SECOND_RUN_SEED")
        go2 = [r for r in run2 if r["event"] == "game_over"][0]
        self.assertEqual(go2["seed"], "SECOND_RUN_SEED")
        self.assertEqual(go2["blind_name"], "The Psychic")
        self.assertEqual(go2["blind_key"], "bl_psychic")
        end2 = [r for r in run2 if r["event"] == "session_end"][0]
        self.assertEqual(end2["seed"], "SECOND_RUN_SEED")


if __name__ == "__main__":
    unittest.main()
