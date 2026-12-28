"""CPU-only tests for Phase-4 live PIMC core (W1 / W4-B Tier 2)."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

from balatro_fsd.bridge.player_view_adapter import PlayerViewAdapter
from balatro_fsd.schema import ActionDecision, ActionProposal, OperationMode
from balatro_fsd.strategy.live_pimc import (
    LivePimcConfig,
    LivePimcController,
    build_paired_world_seeds,
    public_view_digest,
    world_seed_digest,
)

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "player_view"
HAS_TORCH = torch is not None
HAS_NUMPY = np is not None
HAS_NATIVE = importlib.util.find_spec("balatro_fsd._native") is not None


def _load_cli_module():
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


def _shop_view(*, strip_boosters: bool = True) -> dict:
    view = json.loads((FIXTURES / "player_view_shop.json").read_text())
    if strip_boosters:
        view = copy.deepcopy(view)
        view["shop"]["boosters"] = []
    return view


class _FakePolicy:
    """Minimal policy stub for preflight / fallback tests with no model forward."""

    def __init__(self, *, has_head: bool = True) -> None:
        self.obs_version = "v9_all_deck"
        self.device = torch.device("cpu") if torch is not None else "cpu"
        self.policy_head_mode = "pointer_v1"
        self.use_p_win_head = bool(has_head)
        self.enable_subset_scorer = True
        self.use_physics_skip = False
        self.physics_skip_dim = 0
        self.model = SimpleNamespace(
            p_win_calib_head=object() if has_head else None,
            policy_head_mode="pointer_v1",
            use_p_win_head=bool(has_head),
            enable_subset_scorer=True,
            use_physics_skip=False,
            physics_skip_dim=0,
        )
        self.decide_calls = 0
        self.candidate_calls = 0
        self.last_reroll_guard_info: dict = {"guard_overridden": False}

    def _decision(self) -> ActionDecision:
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=["NextRound"],
            proposals=[
                ActionProposal(
                    action=["NextRound"], score=0.0, prob=0.6, label="Next Round"
                )
            ],
            p_win=0.5,
        )

    def decide(self, *_args, **_kwargs) -> ActionDecision:
        self.decide_calls += 1
        return self._decision()

    def decide_with_pimc_candidates(self, *_args, **_kwargs):
        self.candidate_calls += 1
        from balatro_fsd.strategy.rl_policy import PimcCandidate

        baseline = self._decision()
        cands = [
            PimcCandidate(10, 0, 0, 0, -0.5, ("NextRound",), "Next Round", True),
            PimcCandidate(9, 0, 0, 0, -1.0, ("Reroll",), "Reroll Shop", False),
        ]
        return baseline, cands


class TestLivePimcCli(unittest.TestCase):
    def test_cli_default_off_and_opt_in_parsing(self) -> None:
        cli = _load_cli_module()
        parser = cli.build_parser()
        defaults = parser.parse_args(["--checkpoint", "unused.pt"])
        self.assertFalse(bool(defaults.live_pimc))
        self.assertEqual(defaults.live_pimc_candidates_m, 24)
        self.assertEqual(defaults.live_pimc_worlds_k, 48)
        self.assertAlmostEqual(defaults.live_pimc_budget_ms, 300.0)
        self.assertAlmostEqual(defaults.live_pimc_hard_deadline_ms, 500.0)
        self.assertEqual(defaults.live_pimc_max_play_actions, 4)
        self.assertEqual(defaults.live_pimc_max_steps, 48)
        self.assertEqual(defaults.live_pimc_mode, "auto")
        self.assertIsNone(defaults.live_pimc_player_view_path)

        opted = parser.parse_args(
            [
                "--checkpoint",
                "unused.pt",
                "--live-pimc",
                "--live-pimc-candidates-m",
                "8",
                "--live-pimc-worlds-k",
                "16",
                "--live-pimc-budget-ms",
                "250",
                "--live-pimc-hard-deadline-ms",
                "450",
                "--live-pimc-max-play-actions",
                "2",
                "--live-pimc-max-steps",
                "12",
                "--live-pimc-mode",
                "shop",
                "--live-pimc-player-view-path",
                "view.json",
            ]
        )
        self.assertTrue(bool(opted.live_pimc))
        self.assertEqual(opted.live_pimc_candidates_m, 8)
        self.assertEqual(opted.live_pimc_worlds_k, 16)
        self.assertAlmostEqual(opted.live_pimc_budget_ms, 250.0)
        self.assertAlmostEqual(opted.live_pimc_hard_deadline_ms, 450.0)
        self.assertEqual(opted.live_pimc_max_play_actions, 2)
        self.assertEqual(opted.live_pimc_max_steps, 12)
        self.assertEqual(opted.live_pimc_mode, "shop")
        self.assertEqual(opted.live_pimc_player_view_path, "view.json")

    def test_player_view_reader(self) -> None:
        cli = _load_cli_module()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "view.json"
            self.assertIsNone(cli._read_live_pimc_player_view(None))
            self.assertIsNone(cli._read_live_pimc_player_view(str(path)))
            path.write_text('{"a": 1}', encoding="utf-8")
            self.assertEqual(
                cli._read_live_pimc_player_view(str(path)), '{"a": 1}'
            )
            path.write_bytes(b"\xff\xfe")
            self.assertIsNone(cli._read_live_pimc_player_view(str(path)))


class TestLivePimcConfig(unittest.TestCase):
    def test_defaults_and_validation(self) -> None:
        cfg = LivePimcConfig()
        self.assertEqual(cfg.candidates_m, 24)
        self.assertEqual(cfg.worlds_k, 48)
        self.assertAlmostEqual(cfg.budget_ms, 300.0)
        self.assertAlmostEqual(cfg.hard_deadline_ms, 500.0)
        self.assertEqual(cfg.total_worlds, 1152)
        with self.assertRaises(ValueError):
            LivePimcConfig(budget_ms=0.0)
        with self.assertRaises(ValueError):
            LivePimcConfig(budget_ms=400.0, hard_deadline_ms=300.0)
        with self.assertRaises(ValueError):
            LivePimcConfig(candidates_m=0)


class TestLivePimcSeedAndDigest(unittest.TestCase):
    def test_paired_crn_world_seeds_deterministic_and_public_only(self) -> None:
        view = _shop_view(strip_boosters=False)
        digest_a, sanitized_a = public_view_digest(view)
        digest_b, _ = public_view_digest(copy.deepcopy(view))
        self.assertEqual(digest_a, digest_b)
        self.assertTrue(digest_a)
        self.assertEqual(sanitized_a["format"], "jackdaw.player_view/1")

        # Extra hidden top-level keys are stripped before digesting.
        hidden = copy.deepcopy(view)
        hidden["hidden_rng_state"] = "SECRET_SEED_XYZ"
        digest_hidden, sanitized_hidden = public_view_digest(hidden)
        self.assertEqual(digest_hidden, digest_a)
        self.assertNotIn("hidden_rng_state", sanitized_hidden)

        # Public state changes must change the digest and derived world seeds.
        changed = copy.deepcopy(view)
        changed["game"]["dollars"] = int(changed["game"]["dollars"]) + 1
        digest_changed, _ = public_view_digest(changed)
        self.assertNotEqual(digest_changed, digest_a)

        k = 8
        seeds_a = build_paired_world_seeds(digest_a, k, num_candidates=4)
        seeds_b = build_paired_world_seeds(digest_b, k, num_candidates=4)
        self.assertEqual(seeds_a, seeds_b)
        self.assertEqual(len(seeds_a), k)
        self.assertEqual(len(set(seeds_a)), k)
        self.assertEqual(
            world_seed_digest(seeds_a), world_seed_digest(seeds_b)
        )
        self.assertNotEqual(
            seeds_a, build_paired_world_seeds(digest_changed, k, num_candidates=4)
        )
        for seed in seeds_a:
            self.assertNotIn("GOLD_HOLDOUT", seed)
            self.assertNotIn("SEALED_HOLDOUT", seed)
            self.assertNotIn("GOLD_BENCH", seed)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestPolicyCandidateApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from tests.unit.test_v38_postgame_review import _make_tiny_checkpoint

        cls._tmp = tempfile.TemporaryDirectory()
        cls.ckpt = _make_tiny_checkpoint(Path(cls._tmp.name) / "tiny.pt")
        cls.view = _shop_view(strip_boosters=True)
        cls.snapshot, cls.mask = PlayerViewAdapter().translate(cls.view)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_no_duplicate_forward_and_baseline_behavior_unchanged(self) -> None:
        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

        policy = TokenTransformerPolicy(self.ckpt, device="cpu")
        calls = {"n": 0}
        original_forward = policy.model.forward

        def spy_forward(*args, **kwargs):
            calls["n"] += 1
            return original_forward(*args, **kwargs)

        with mock.patch.object(policy.model, "forward", side_effect=spy_forward):
            decision, candidates = policy.decide_with_pimc_candidates(
                self.snapshot, self.mask, max_candidates=8
            )
        self.assertEqual(calls["n"], 1)
        self.assertTrue(candidates)
        self.assertTrue(candidates[0].is_baseline)
        self.assertEqual(tuple(candidates[0].action), tuple(decision.action))
        self.assertIsNotNone(candidates[0].logp)
        for cand in candidates[1:]:
            self.assertEqual(cand.action_type, int(cand.action_type))
            self.assertIn(cand.action_type, range(17))
            self.assertIsNotNone(cand.logp)
            self.assertTrue(np.isfinite(float(cand.logp)))
        actions = [tuple(c.action) for c in candidates]
        self.assertEqual(len(actions), len(set(actions)))

        # Plain decide() still works and yields the same baseline action.
        fresh = TokenTransformerPolicy(self.ckpt, device="cpu")
        plain = fresh.decide(self.snapshot, self.mask)
        self.assertEqual(plain.action, decision.action)
        self.assertEqual(plain.p_win, decision.p_win)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestLivePimcFallbacks(unittest.TestCase):
    def test_missing_p_win_calib_head_preflight_fallback(self) -> None:
        policy = _FakePolicy(has_head=False)
        controller = LivePimcController(policy=policy)
        self.assertFalse(controller.enabled)
        self.assertEqual(controller.disable_reason, "missing_p_win_calib_head")
        view = _shop_view()
        snapshot, mask = PlayerViewAdapter().translate(view)
        decision = controller.decide(
            snapshot, mask, player_view=view
        )
        self.assertEqual(decision.action, ["NextRound"])
        self.assertEqual(controller.last_info["pimc_status"], "missing_p_win_calib_head")
        self.assertFalse(controller.last_info["pimc_enabled"])
        self.assertEqual(policy.decide_calls, 1)
        self.assertEqual(policy.candidate_calls, 0)

    @unittest.skipUnless(HAS_NATIVE, "native extension required")
    def test_runtime_error_fallback_returns_baseline(self) -> None:
        policy = _FakePolicy(has_head=True)
        controller = LivePimcController(
            policy=policy,
            config=LivePimcConfig(
                candidates_m=2,
                worlds_k=2,
                budget_ms=300.0,
                hard_deadline_ms=500.0,
            ),
        )
        # FakePolicy has no runnable model; pool init succeeds via native, but
        # runtime search raises. Outer fallback must return baseline safely.
        view = _shop_view()
        snapshot, mask = PlayerViewAdapter().translate(view)
        with mock.patch.object(
            controller, "_search", side_effect=RuntimeError("boom")
        ):
            decision = controller.decide(snapshot, mask, player_view=view)
        self.assertEqual(decision.action, ["NextRound"])
        self.assertEqual(controller.last_info["pimc_status"], "error:RuntimeError")
        self.assertFalse(controller.last_info["pimc_selected"])

    @unittest.skipUnless(HAS_NATIVE, "native extension required")
    def test_timeout_fallback_returns_baseline(self) -> None:
        policy = _FakePolicy(has_head=True)
        ticks = iter([0.0, 10.0, 10.0, 10.0, 10.0])
        controller = LivePimcController(
            policy=policy,
            config=LivePimcConfig(
                candidates_m=2,
                worlds_k=2,
                budget_ms=50.0,
                hard_deadline_ms=100.0,
            ),
            clock=lambda: next(ticks, 10.0),
        )
        view = _shop_view()
        snapshot, mask = PlayerViewAdapter().translate(view)
        decision = controller.decide(snapshot, mask, player_view=view)
        self.assertEqual(decision.action, ["NextRound"])
        self.assertTrue(
            str(controller.last_info["pimc_status"]).startswith("timeout")
        )
        self.assertFalse(controller.last_info["pimc_selected"])
        self.assertGreaterEqual(controller.last_info["pimc_ms"], 100.0)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY and HAS_NATIVE, "torch+numpy+native required")
class TestLivePimcIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from tests.unit.test_v38_postgame_review import _make_tiny_checkpoint

        cls._tmp = tempfile.TemporaryDirectory()
        cls.ckpt = _make_tiny_checkpoint(Path(cls._tmp.name) / "tiny.pt")
        cls.view = _shop_view(strip_boosters=True)
        cls.snapshot, cls.mask = PlayerViewAdapter().translate(cls.view)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_persistent_pool_paired_crn_determinism(self) -> None:
        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

        policy = TokenTransformerPolicy(self.ckpt, device="cpu")
        cfg = LivePimcConfig(
            candidates_m=4,
            worlds_k=2,
            budget_ms=5000.0,
            hard_deadline_ms=8000.0,
            max_play_actions=1,
            max_steps=4,
            rayon_threads=1,
        )
        controller = LivePimcController(policy=policy, config=cfg)
        self.assertTrue(controller.enabled, controller.disable_reason)
        out1 = controller.decide(self.snapshot, self.mask, player_view=self.view)
        info1 = dict(controller.last_info)
        self.assertTrue(info1["pimc_enabled"])
        self.assertIn(
            info1["pimc_status"],
            ("selected", "baseline_kept"),
            info1,
        )
        out2 = controller.decide(self.snapshot, self.mask, player_view=self.view)
        info2 = dict(controller.last_info)
        self.assertEqual(out1.action, out2.action)
        self.assertEqual(
            info1["pimc_world_seed_digest"], info2["pimc_world_seed_digest"]
        )
        self.assertEqual(
            info1["pimc_baseline_mean_pwin"], info2["pimc_baseline_mean_pwin"]
        )
        self.assertEqual(
            info1["pimc_best_mean_pwin"], info2["pimc_best_mean_pwin"]
        )
        self.assertEqual(info1["pimc_selected_index"], info2["pimc_selected_index"])
        self.assertGreaterEqual(float(info1["pimc_ms"]), 0.0)
        self.assertGreaterEqual(float(info2["pimc_ms"]), 0.0)
        self.assertEqual(info1["pimc_world_seed_count"], 2)


class TestLivePimcAgentWiring(unittest.TestCase):
    def _run_dry_agent(self, extra_args: list[str]) -> tuple[int, list[dict], str]:
        import io
        from contextlib import redirect_stderr, redirect_stdout

        from tests.unit.test_balatrobot_adapter import (
            MockBalatrobotServer,
            _base_gamestate,
            _hand_cards_from_fixture,
        )

        cli = _load_cli_module()

        class _LocalFakePolicy:
            def __init__(self, *_args, **_kwargs) -> None:
                self.obs_version = "v9_all_deck"
                self.used_ema = True

            def decide(self, *_args, **_kwargs) -> ActionDecision:
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["PlayHand", [0, 1]],
                    proposals=[],
                    p_win=0.5,
                )

        gamestate = _base_gamestate(
            state="SELECTING_HAND", hand=_hand_cards_from_fixture(), jokers=[]
        )

        def handler(method: str, params: dict) -> object:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(gamestate)
            raise AssertionError(f"unexpected RPC {method} {params}")

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log_path = Path(tmp.name) / "live_pimc.jsonl"
        hud_path = Path(tmp.name) / "hud_state.json"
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
            "1",
            "--dry-run",
            "--log-jsonl",
            str(log_path),
            "--hud-state-path",
            str(hud_path),
            *extra_args,
        ]
        out = io.StringIO()
        err = io.StringIO()
        with (
            mock.patch(
                "balatro_fsd.strategy.rl_policy.TokenTransformerPolicy",
                _LocalFakePolicy,
            ),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = cli.run_agent(argv)
        records = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        hud = json.loads(hud_path.read_text(encoding="utf-8"))
        return code, records, json.dumps({"hud": hud, "log": out.getvalue()})

    def test_default_off_has_no_pimc_telemetry(self) -> None:
        code, records, blob = self._run_dry_agent([])
        self.assertEqual(code, 0, blob)
        self.assertTrue(records)
        self.assertNotIn("pimc_ms", records[0])
        self.assertNotIn('"pimc_ms"', blob)

    def test_opt_in_adds_pimc_telemetry_and_safe_fallback(self) -> None:
        code, records, blob = self._run_dry_agent(
            [
                "--live-pimc",
                "--live-pimc-candidates-m",
                "4",
                "--live-pimc-worlds-k",
                "4",
                "--live-pimc-budget-ms",
                "100",
                "--live-pimc-hard-deadline-ms",
                "200",
            ]
        )
        self.assertEqual(code, 0, blob)
        self.assertTrue(records)
        record = records[0]
        self.assertEqual(record["action"], ["PlayHand", [0, 1]])
        self.assertIn("pimc_ms", record)
        self.assertGreaterEqual(float(record["pimc_ms"]), 0.0)
        self.assertIn("pimc_status", record)
        hud = json.loads(blob)["hud"]
        self.assertIn("pimc_ms", hud)


if __name__ == "__main__":
    unittest.main()
