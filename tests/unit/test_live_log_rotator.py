"""CPU-only tests for rotating Windows 11 live JSONL logs."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.live_log_rotator import (
    DEFAULT_LIVE_LOG_DIR,
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_FILES,
    RECORD_FIELDS,
    LiveLogRotator,
    normalize_result,
    summarize_jokers,
    summarize_state,
)
from balatro_fsd.schema import ActionDecision, OperationMode

REPO = Path(__file__).resolve().parents[2]
SETUP_ZERO_SHELL_PATH = REPO / "scripts" / "win11" / "setup_zero_shell.py"
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def _load_cli_module():
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


def _load_setup_zero_shell():
    spec = importlib.util.spec_from_file_location(
        "setup_zero_shell_log_rotate_test", SETUP_ZERO_SHELL_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_file(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


def _managed_files(log_dir: Path) -> list[Path]:
    return sorted(log_dir.glob("live_run_*.jsonl"), key=lambda p: p.name)


def _run_files(log_dir: Path) -> list[Path]:
    if not log_dir.is_dir():
        return []
    return sorted(log_dir.glob("*.jsonl"), key=lambda p: p.name)


class LiveLogRotatorCoreTest(unittest.TestCase):
    def test_defaults_and_gitignore_cover_artifacts_live_logs(self) -> None:
        self.assertEqual(DEFAULT_LIVE_LOG_DIR, Path("artifacts") / "live_logs")
        self.assertEqual(DEFAULT_MAX_FILES, 20)
        self.assertEqual(DEFAULT_MAX_BYTES, 50 * 1024 * 1024)
        gitignore = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("artifacts/", gitignore)

    def test_directory_auto_created_and_timestamped_file_named(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "nested" / "live_logs"
            self.assertFalse(log_dir.exists())
            with LiveLogRotator(
                log_dir,
                max_files=20,
                max_bytes=1024 * 1024,
                pid=4321,
                timestamp=datetime(2026, 12, 29, 5, 6, 7, tzinfo=UTC),
            ) as rotator:
                self.assertTrue(log_dir.is_dir())
                assert rotator.path is not None
                self.assertEqual(rotator.path.name, "live_run_20261229_050607_4321.jsonl")
                self.assertTrue(rotator.path.is_file())
                self.assertTrue(rotator.write_step(step=1, phase="selecting_hand"))
                records = _read_jsonl(rotator.path)
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["event"], "step")
                self.assertEqual(records[0]["step"], 1)

    def test_more_than_20_files_deletes_oldest_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            preexisting = []
            for idx in range(25):
                path = log_dir / f"live_run_20260101_0000{idx:02d}_1.jsonl"
                _write_file(path, 16)
                preexisting.append(path)
            with LiveLogRotator(
                log_dir,
                pid=999,
                timestamp=datetime(2026, 2, 1, 0, 0, 0, tzinfo=UTC),
            ) as rotator:
                files = _managed_files(log_dir)
                self.assertEqual(len(files), DEFAULT_MAX_FILES)
                for removed in preexisting[:6]:
                    self.assertFalse(removed.exists(), removed.name)
                for kept in preexisting[6:]:
                    self.assertTrue(kept.exists(), kept.name)
                assert rotator.path is not None
                self.assertIn(rotator.path, files)
                rotator.write_step(step=1)
                self.assertLessEqual(len(_managed_files(log_dir)), DEFAULT_MAX_FILES)

    def test_custom_max_files_rotation_on_init_and_append(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            old_a = log_dir / "live_run_20260101_000001_1.jsonl"
            old_b = log_dir / "live_run_20260101_000002_1.jsonl"
            _write_file(old_a, 10)
            _write_file(old_b, 10)
            with LiveLogRotator(
                log_dir,
                max_files=3,
                max_bytes=1024 * 1024,
                pid=2,
                timestamp=datetime(2026, 1, 2, tzinfo=UTC),
            ) as rotator:
                self.assertEqual(len(_managed_files(log_dir)), 3)
                self.assertTrue(old_a.exists())
                self.assertTrue(old_b.exists())
                # External overflow is trimmed on the next append.
                extra = log_dir / "live_run_20260103_000000_3.jsonl"
                _write_file(extra, 10)
                self.assertEqual(len(_managed_files(log_dir)), 4)
                rotator.write_step(step=1)
                files = _managed_files(log_dir)
                self.assertEqual(len(files), 3)
                self.assertFalse(old_a.exists())
                self.assertTrue(old_b.exists())
                assert rotator.path is not None
                self.assertIn(rotator.path, files)

    def test_size_cap_deletes_oldest_before_append(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            old_1 = log_dir / "live_run_20260101_000001_1.jsonl"
            old_2 = log_dir / "live_run_20260101_000002_1.jsonl"
            _write_file(old_1, 400)
            _write_file(old_2, 300)
            with LiveLogRotator(
                log_dir,
                max_files=20,
                max_bytes=1050,
                pid=3,
                timestamp=datetime(2026, 1, 5, tzinfo=UTC),
            ) as rotator:
                self.assertTrue(old_1.exists())
                self.assertTrue(old_2.exists())
                self.assertTrue(rotator.write_step(step=1, pad="x" * 100))
                self.assertFalse(old_1.exists())
                self.assertTrue(old_2.exists())
                total = sum(p.stat().st_size for p in _managed_files(log_dir))
                self.assertLessEqual(total, 1050)
                self.assertTrue(rotator.write_step(step=2, pad="y" * 100))
                self.assertFalse(old_2.exists())
                total = sum(p.stat().st_size for p in _managed_files(log_dir))
                self.assertLessEqual(total, 1050)
                assert rotator.path is not None
                records = _read_jsonl(rotator.path)
                self.assertEqual(records[-1]["step"], 2)

    def test_size_cap_applies_to_single_active_file_after_append(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            max_bytes = 900
            with LiveLogRotator(
                log_dir,
                max_files=20,
                max_bytes=max_bytes,
                pid=4,
                warn=lambda _msg: None,
                timestamp=datetime(2026, 1, 6, tzinfo=UTC),
            ) as rotator:
                assert rotator.path is not None
                for step in range(1, 6):
                    self.assertTrue(rotator.write_step(step=step, pad="z" * 250))
                    self.assertLessEqual(rotator.path.stat().st_size, max_bytes)
                records = _read_jsonl(rotator.path)
                self.assertEqual(records[-1]["step"], 5)
                self.assertEqual(len(records), 1)
                # An oversized single record is skipped without violating the cap.
                self.assertFalse(rotator.write_step(step=6, pad="q" * 1600))
                self.assertLessEqual(rotator.path.stat().st_size, max_bytes)

    def test_deletion_failure_warns_only_and_logging_continues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            old = log_dir / "live_run_20260101_000001_1.jsonl"
            _write_file(old, 100)
            warnings: list[str] = []
            with mock.patch.object(Path, "unlink", side_effect=PermissionError("locked")):
                with LiveLogRotator(
                    log_dir,
                    max_files=1,
                    max_bytes=1024,
                    pid=5,
                    warn=warnings.append,
                    timestamp=datetime(2026, 1, 7, tzinfo=UTC),
                ) as rotator:
                    self.assertTrue(old.exists())
                    self.assertTrue(any("failed to delete" in w for w in warnings))
                    self.assertTrue(rotator.write_step(step=1, phase="selecting_hand"))
                    assert rotator.path is not None
                    self.assertEqual(_read_jsonl(rotator.path)[0]["step"], 1)

    def test_step_record_fields_and_missing_fields_are_graceful(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            with LiveLogRotator(
                log_dir,
                pid=6,
                timestamp=datetime(2026, 1, 8, tzinfo=UTC),
            ) as rotator:
                assert rotator.path is not None
                self.assertTrue(rotator.write_step())
                self.assertTrue(
                    rotator.write_step(
                        step=7,
                        state_source="balatrobot",
                        phase="selecting_hand",
                        ante=3,
                        round=12,
                        stake=4,
                        dollars=17,
                        p_win=0.42,
                        action=["PlayHand", [0, 1]],
                        est_score=1234.5,
                        pimc_ms=12.5,
                        pimc_status="ok",
                        refused_error=None,
                        held_jokers=[
                            {"index": 0, "key": "j_blueprint", "name": "Blueprint"},
                            {"slot": 2, "name": "Joker B"},
                        ],
                        nan_value=float("nan"),
                        path_value=Path("artifacts/example"),
                    )
                )
                records = _read_jsonl(rotator.path)
                empty, full = records[0], records[1]
                for record in (empty, full):
                    for field in RECORD_FIELDS:
                        self.assertIn(field, record)
                    self.assertIsInstance(record["timestamp"], str)
                    self.assertTrue(record["timestamp"].endswith("Z"))
                self.assertIsNone(empty["step"])
                self.assertEqual(empty["held_jokers"], [])
                self.assertEqual(full["event"], "step")
                self.assertEqual(full["step"], 7)
                self.assertEqual(full["state_source"], "balatrobot")
                self.assertEqual(full["phase"], "selecting_hand")
                self.assertEqual(full["ante"], 3)
                self.assertEqual(full["round"], 12)
                self.assertEqual(full["stake"], 4)
                self.assertEqual(full["dollars"], 17)
                self.assertEqual(full["p_win"], 0.42)
                self.assertEqual(full["action"], ["PlayHand", [0, 1]])
                self.assertEqual(full["est_score"], 1234.5)
                self.assertEqual(full["pimc_ms"], 12.5)
                self.assertEqual(full["pimc_status"], "ok")
                self.assertIsNone(full["refused_error"])
                self.assertIsNone(full["result"])
                self.assertEqual(
                    full["held_jokers"],
                    [
                        {"slot": 0, "name": "Blueprint", "key": "j_blueprint"},
                        {"slot": 2, "name": "Joker B"},
                    ],
                )
                self.assertIsNone(full["nan_value"])
                self.assertEqual(full["path_value"], "artifacts/example")

    def test_refusal_error_and_outcome_include_preceding_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            with LiveLogRotator(
                log_dir,
                pid=7,
                timestamp=datetime(2026, 1, 9, tzinfo=UTC),
            ) as rotator:
                assert rotator.path is not None
                self.assertTrue(
                    rotator.write_refusal(
                        "BalatroBotRPCError: Action not allowed",
                        step=5,
                        state_source="balatrobot",
                        phase="selecting_hand",
                        ante=3,
                        round=12,
                        stake=3,
                        dollars=7,
                        p_win=0.4,
                        action=["PlayHand", [0, 1]],
                        est_score=900.0,
                        pimc_ms=3.2,
                        pimc_status="ok",
                        held_jokers=[{"index": 1, "name": "Jolly Joker"}],
                    )
                )
                self.assertTrue(
                    rotator.write_outcome(
                        "win",
                        step=6,
                        state_source="exporter",
                        phase="game_over",
                        ante=8,
                        round=20,
                        stake=3,
                        dollars=30,
                        p_win=0.9,
                        action="RUN_WIN",
                        est_score=5000.0,
                        pimc_ms=0.0,
                        pimc_status="-",
                        held_jokers=[],
                        wins=1,
                        losses=0,
                        preceding_state={
                            "phase": "selecting_hand",
                            "ante": 8,
                            "round": 19,
                            "stake": 3,
                            "dollars": 28,
                            "p_win": 0.7,
                            "action": ["PlayHand", [0, 1]],
                            "est_score": 4800.0,
                            "held_jokers": [{"index": 0, "name": "Blueprint"}],
                        },
                    )
                )
                self.assertTrue(
                    rotator.write_outcome(
                        "LOSS",
                        step=7,
                        phase="game_over",
                        ante=4,
                        round=9,
                        stake=2,
                        dollars=3,
                        held_jokers=[],
                    )
                )
                self.assertTrue(rotator.write_error("inference: RuntimeError: boom", step=8))
                records = _read_jsonl(rotator.path)
                refusal, win, loss, error = records
                self.assertEqual(refusal["event"], "refused")
                self.assertEqual(
                    refusal["refused_error"], "BalatroBotRPCError: Action not allowed"
                )
                self.assertEqual(
                    refusal["held_jokers"], [{"slot": 1, "name": "Jolly Joker"}]
                )
                preceding = refusal["preceding_state"]
                self.assertEqual(preceding["phase"], "selecting_hand")
                self.assertEqual(preceding["ante"], 3)
                self.assertEqual(preceding["round"], 12)
                self.assertEqual(preceding["stake"], 3)
                self.assertEqual(preceding["dollars"], 7)
                self.assertEqual(preceding["p_win"], 0.4)
                self.assertEqual(preceding["action"], ["PlayHand", [0, 1]])
                self.assertEqual(preceding["held_jokers"], [{"slot": 1, "name": "Jolly Joker"}])
                self.assertEqual(win["event"], "game_over")
                self.assertEqual(win["result"], "WIN")
                self.assertTrue(win["terminal"])
                self.assertEqual(win["wins"], 1)
                self.assertEqual(win["preceding_state"]["phase"], "selecting_hand")
                self.assertEqual(win["preceding_state"]["round"], 19)
                self.assertEqual(
                    win["preceding_state"]["held_jokers"],
                    [{"slot": 0, "name": "Blueprint"}],
                )
                self.assertEqual(loss["result"], "LOSS")
                self.assertEqual(loss["preceding_state"]["phase"], "game_over")
                self.assertEqual(error["event"], "error")
                self.assertIn("RuntimeError: boom", error["error"])
                self.assertIsNone(error["refused_error"])

    def test_helper_normalization_and_close_idempotent(self) -> None:
        self.assertEqual(normalize_result("win"), "WIN")
        self.assertEqual(normalize_result("loss"), "LOSS")
        self.assertEqual(normalize_result("GAME_OVER"), "LOSS")
        self.assertEqual(
            summarize_jokers([{"index": 0, "name": "A"}, "B"]),
            [{"slot": 0, "name": "A"}, {"slot": 1, "name": "B"}],
        )
        self.assertEqual(
            summarize_state({"phase": "shop", "held_jokers": [{"slot": 0, "name": "A"}]})[
                "held_jokers"
            ],
            [{"slot": 0, "name": "A"}],
        )
        with tempfile.TemporaryDirectory() as tmp:
            rotator = LiveLogRotator(Path(tmp) / "logs", pid=8)
            self.assertTrue(rotator.write_step(step=1))
            rotator.close()
            rotator.close()
            self.assertFalse(rotator.write_step(step=2))

    def test_concurrent_writes_stay_valid_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rotator = LiveLogRotator(Path(tmp) / "logs", pid=9)
            errors: list[BaseException] = []

            def worker(worker_id: int) -> None:
                try:
                    for idx in range(25):
                        rotator.write_step(step=idx, worker=worker_id)
                except BaseException as exc:  # pragma: no cover - failure path
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5.0)
            rotator.close()
            self.assertEqual(errors, [])
            assert rotator.path is not None
            records = _read_jsonl(rotator.path)
            self.assertEqual(len(records), 100)
            self.assertTrue(all(r["event"] == "step" for r in records))


class _FakePolicy:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.obs_version = "v9_all_deck"
        self.used_ema = True
        self.last_card_target_info: dict[str, Any] = {}
        self.last_reroll_guard_info: dict[str, Any] = {}

    def decide(self, *_args: Any, **_kwargs: Any) -> ActionDecision:
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=["PlayHand", [0, 1]],
            proposals=[],
            p_win=0.42,
            expected_score=1234.5,
        )


class AgentLiveLogCliTest(unittest.TestCase):
    def test_parser_defaults_and_no_auto_log_rotate_opt_out(self) -> None:
        cli = _load_cli_module()
        parser = cli.build_parser()
        default_args = parser.parse_args(["--checkpoint", "unused.pt"])
        self.assertTrue(default_args.auto_log_rotate)
        self.assertIsNone(default_args.log_jsonl)
        opted_out = parser.parse_args(
            ["--checkpoint", "unused.pt", "--no-auto-log-rotate"]
        )
        self.assertFalse(opted_out.auto_log_rotate)
        explicit = parser.parse_args(
            ["--checkpoint", "unused.pt", "--log-jsonl", "explicit.jsonl"]
        )
        self.assertTrue(explicit.auto_log_rotate)
        self.assertEqual(explicit.log_jsonl, "explicit.jsonl")
        help_text = parser.format_help()
        self.assertIn("--auto-log-rotate", help_text)
        self.assertIn("--no-auto-log-rotate", help_text)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch/numpy required for run_agent tests")
class AgentLiveLogWiringTest(unittest.TestCase):
    def _handler(self) -> Any:
        from tests.unit.test_balatrobot_adapter import (
            _base_gamestate,
            _hand_cards_from_fixture,
            _joker_blueprint,
            _MockRPCError,
        )

        state = {"gamestate_calls": 0}

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                state["gamestate_calls"] += 1
                if state["gamestate_calls"] == 1:
                    return _base_gamestate(
                        state="SELECTING_HAND",
                        hand=_hand_cards_from_fixture(),
                        jokers=[_joker_blueprint()],
                    )
                gs = _base_gamestate(
                    state="GAME_OVER",
                    hand=[],
                    jokers=[_joker_blueprint()],
                )
                gs["won"] = False
                return gs
            if method == "play":
                if params.get("cards") == [0, 1]:
                    raise _MockRPCError(-32003, "Action not allowed", "NOT_ALLOWED")
                return {"ok": True}
            raise _MockRPCError(-32601, f"unknown method {method}", "BAD_REQUEST")

        return handler

    def _run_agent(
        self,
        *,
        extra_args: list[str] | None = None,
    ) -> tuple[int, str, list[float]]:
        cli = _load_cli_module()
        from tests.unit.test_balatrobot_adapter import MockBalatrobotServer

        server = MockBalatrobotServer(self._handler())
        self.addCleanup(server.close)
        stdout = io.StringIO()
        stderr = io.StringIO()
        sleeps: list[float] = []
        argv = [
            "--checkpoint",
            "unused.pt",
            "--url",
            server.url,
            "--device",
            "cpu",
            "--mode",
            "auto",
            "--delay-ms",
            "0",
            "--timeout-s",
            "2.0",
            "--max-steps",
            "2",
            "--post-start-cooldown-s",
            "0",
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
        ]
        if extra_args:
            argv.extend(extra_args)
        with (
            mock.patch("balatro_fsd.strategy.rl_policy.TokenTransformerPolicy", _FakePolicy),
            mock.patch.object(cli.time, "sleep", side_effect=sleeps.append),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = cli.run_agent(argv)
        return code, stdout.getvalue() + stderr.getvalue(), sleeps

    def test_auto_log_default_records_refusal_step_and_loss_outcome(self) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "auto_live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code, combined, _sleeps = self._run_agent()
            self.assertEqual(code, 0, combined)
            files = _run_files(auto_dir)
            self.assertEqual(len(files), 1)
            records = _read_jsonl(files[0])
            refused = [r for r in records if r["event"] == "refused"]
            steps = [r for r in records if r["event"] == "step"]
            outcomes = [r for r in records if r["event"] == "game_over"]
            self.assertEqual(len(refused), 1, records)
            self.assertEqual(len(steps), 1, records)
            self.assertEqual(len(outcomes), 1, records)
            refusal = refused[0]
            self.assertIn("Action not allowed", refusal["refused_error"])
            self.assertIn("preceding_state", refusal)
            self.assertEqual(refusal["preceding_state"]["phase"], "selecting_hand")
            self.assertEqual(refusal["held_jokers"][0]["slot"], 0)
            self.assertEqual(refusal["held_jokers"][0]["name"], "Blueprint")
            step_record = steps[0]
            for field in RECORD_FIELDS:
                self.assertIn(field, step_record)
            self.assertEqual(step_record["state_source"], "balatrobot")
            self.assertEqual(step_record["phase"], "selecting_hand")
            self.assertEqual(step_record["p_win"], 0.42)
            # Step est_score uses the chosen PlayHand action's physics score,
            # not the policy's unrelated best-play expected_score (1234.5).
            self.assertEqual(step_record["est_score"], 16.0)
            self.assertEqual(step_record["action"], ["PlayHand", [0]])
            self.assertEqual(step_record["held_jokers"][0]["name"], "Blueprint")
            outcome = outcomes[0]
            self.assertEqual(outcome["result"], "LOSS")
            self.assertTrue(outcome["terminal"])
            self.assertEqual(outcome["preceding_state"]["phase"], "selecting_hand")
            self.assertEqual(outcome["preceding_state"]["held_jokers"][0]["name"], "Blueprint")
            self.assertEqual(outcome["preceding_state"]["action"], ["PlayHand", [0]])

    def test_no_auto_log_rotate_creates_no_auto_log_file(self) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "auto_live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code, combined, _sleeps = self._run_agent(
                    extra_args=["--no-auto-log-rotate"]
                )
            self.assertEqual(code, 0, combined)
            self.assertFalse(auto_dir.exists())
            self.assertEqual(_run_files(auto_dir), [])

    def test_explicit_log_jsonl_keeps_original_path_and_no_rotation_takeover(self) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "auto_live_logs"
            explicit_path = Path(tmp) / "explicit" / "manual.jsonl"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code, combined, _sleeps = self._run_agent(
                    extra_args=["--log-jsonl", str(explicit_path)]
                )
            self.assertEqual(code, 0, combined)
            self.assertFalse(auto_dir.exists())
            self.assertEqual(_run_files(auto_dir), [])
            self.assertTrue(explicit_path.is_file())
            records = _read_jsonl(explicit_path)
            self.assertGreaterEqual(len(records), 2)
            self.assertTrue(any("state" in record for record in records))
            self.assertTrue(all("event" not in record for record in records))
            self.assertTrue(any(record.get("terminal") is True for record in records))


class SetupZeroShellLogRotateTest(unittest.TestCase):
    def test_config_parser_and_generated_vbs_pass_auto_log_rotate(self) -> None:
        mod = _load_setup_zero_shell()
        cfg = mod.build_hud_config(REPO)
        self.assertTrue(cfg["auto_log_rotate"])
        cfg_off = mod.build_hud_config(REPO, auto_log_rotate=False)
        self.assertFalse(cfg_off["auto_log_rotate"])
        vbs_on = mod.build_launch_vbs(cfg, r"C:\BalatroData\Roaming\Balatro\Mods\HUD")
        self.assertIn("--auto-log-rotate", vbs_on)
        self.assertNotIn("--no-auto-log-rotate", vbs_on)
        vbs_off = mod.build_launch_vbs(cfg_off, r"C:\BalatroData\Roaming\Balatro\Mods\HUD")
        self.assertIn("--no-auto-log-rotate", vbs_off)
        self.assertNotIn("--auto-log-rotate", vbs_off)
        args = mod.build_parser().parse_args(["--no-auto-log-rotate"])
        self.assertFalse(args.auto_log_rotate)
        args_default = mod.build_parser().parse_args([])
        self.assertTrue(args_default.auto_log_rotate)

        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "BalatroFSD_HUD"
            rc = mod.main(
                [
                    "--repo-dir",
                    str(REPO),
                    "--target-dir",
                    str(dst),
                    "--no-auto-sync-launch",
                    "--no-auto-log-rotate",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(rc, 0)
            written = json.loads((dst / "fsd_hud_config.json").read_text(encoding="utf-8"))
            self.assertFalse(written["auto_log_rotate"])
            vbs_text = (dst / "launch_agent.vbs").read_text(encoding="utf-8")
            self.assertIn("--no-auto-log-rotate", vbs_text)

            dst2 = Path(tmp) / "BalatroFSD_HUD_default"
            rc2 = mod.main(
                [
                    "--repo-dir",
                    str(REPO),
                    "--target-dir",
                    str(dst2),
                    "--no-auto-sync-launch",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(rc2, 0)
            written2 = json.loads((dst2 / "fsd_hud_config.json").read_text(encoding="utf-8"))
            self.assertTrue(written2["auto_log_rotate"])
            vbs_text2 = (dst2 / "launch_agent.vbs").read_text(encoding="utf-8")
            self.assertIn("--auto-log-rotate", vbs_text2)


if __name__ == "__main__":
    unittest.main()
