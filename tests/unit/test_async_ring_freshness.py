"""CPU tests for async-ring freshness ordering, true lag telemetry, and guard."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_token_ppo_async_fresh_test",
        REPO_ROOT / "scripts" / "train_token_ppo.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPolicyLagMathAndGuard(unittest.TestCase):
    def test_true_policy_lag_from_weight_generations(self) -> None:
        from balatro_fsd.training.ppo_trainer import compute_policy_lag_cycles

        self.assertEqual(compute_policy_lag_cycles(1, 1), 0)
        self.assertEqual(compute_policy_lag_cycles(1, 2), 1)
        self.assertEqual(compute_policy_lag_cycles(1, 4), 3)
        # Behavior generation newer than latest is clamped to 0.
        self.assertEqual(compute_policy_lag_cycles(5, 3), 0)
        with self.assertRaises(ValueError):
            compute_policy_lag_cycles(0, 1)
        with self.assertRaises(ValueError):
            compute_policy_lag_cycles(1, 0)

    def test_staleness_guard_threshold_pass_and_trigger(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            enforce_async_policy_lag_bound,
        )

        # At/below threshold passes and returns the true lag.
        self.assertEqual(
            enforce_async_policy_lag_bound(
                behavior_weight_generation=2,
                latest_published_generation=2,
                max_policy_lag_cycles=0,
                cycle=1,
            ),
            0,
        )
        self.assertEqual(
            enforce_async_policy_lag_bound(
                behavior_weight_generation=1,
                latest_published_generation=3,
                max_policy_lag_cycles=2,
                cycle=3,
            ),
            2,
        )
        # Above threshold raises an actionable RuntimeError (no silent stale use).
        with self.assertRaises(RuntimeError) as ctx:
            enforce_async_policy_lag_bound(
                behavior_weight_generation=1,
                latest_published_generation=4,
                max_policy_lag_cycles=2,
                cycle=4,
            )
        msg = str(ctx.exception)
        self.assertIn("staleness guard", msg)
        self.assertIn("policy_lag_cycles=3", msg)
        self.assertIn("max_policy_lag_cycles=2", msg)
        self.assertIn("--async-max-policy-lag-cycles", msg)
        with self.assertRaises(ValueError):
            enforce_async_policy_lag_bound(
                behavior_weight_generation=1,
                latest_published_generation=1,
                max_policy_lag_cycles=-1,
                cycle=1,
            )

    def test_async_prefetch_mode_validation_fail_fast(self) -> None:
        from balatro_fsd.training.ppo_trainer import validate_async_prefetch_args

        # Default/lag0 accepts zero max lag (exact freshness) and doesn't require
        # async ring active to parse/validate the option.
        self.assertEqual(
            validate_async_prefetch_args(
                SimpleNamespace(
                    async_prefetch_mode="lag0",
                    async_ring_buffer=False,
                    async_max_policy_lag_cycles=0,
                )
            ),
            "lag0",
        )
        # Legacy namespaces without async_prefetch_mode default to lag0.
        self.assertEqual(
            validate_async_prefetch_args(
                SimpleNamespace(async_max_policy_lag_cycles=2)
            ),
            "lag0",
        )
        # lag1 requires async ring + max lag >= 1.
        self.assertEqual(
            validate_async_prefetch_args(
                SimpleNamespace(
                    async_prefetch_mode="lag1",
                    async_ring_buffer=True,
                    async_max_policy_lag_cycles=1,
                )
            ),
            "lag1",
        )
        self.assertEqual(
            validate_async_prefetch_args(
                SimpleNamespace(
                    async_prefetch_mode="lag1",
                    async_ring_buffer=True,
                    async_max_policy_lag_cycles=2,
                )
            ),
            "lag1",
        )
        with self.assertRaises(ValueError) as ctx:
            validate_async_prefetch_args(
                SimpleNamespace(
                    async_prefetch_mode="lag1",
                    async_ring_buffer=True,
                    async_max_policy_lag_cycles=0,
                )
            )
        msg = str(ctx.exception)
        self.assertIn("--async-prefetch-mode lag1", msg)
        self.assertIn("--async-max-policy-lag-cycles >= 1", msg)
        with self.assertRaises(ValueError) as ctx_ring:
            validate_async_prefetch_args(
                SimpleNamespace(
                    async_prefetch_mode="lag1",
                    async_ring_buffer=False,
                    async_max_policy_lag_cycles=2,
                )
            )
        self.assertIn("--async-ring-buffer", str(ctx_ring.exception))
        with self.assertRaises(ValueError) as ctx_neg:
            validate_async_prefetch_args(
                SimpleNamespace(
                    async_prefetch_mode="lag0",
                    async_ring_buffer=True,
                    async_max_policy_lag_cycles=-1,
                )
            )
        self.assertIn("--async-max-policy-lag-cycles must be >= 0", str(ctx_neg.exception))
        with self.assertRaises(ValueError) as ctx_mode:
            validate_async_prefetch_args(
                SimpleNamespace(
                    async_prefetch_mode="lag2",
                    async_ring_buffer=True,
                    async_max_policy_lag_cycles=2,
                )
            )
        self.assertIn("--async-prefetch-mode", str(ctx_mode.exception))

    def test_weights_applied_ack_generation_check_and_mismatch(self) -> None:
        import balatro_fsd.training.ppo_trainer as ppo

        with mock.patch.object(
            ppo,
            "recv_async_message",
            return_value=("weights_applied", 2),
        ) as recv_mock:
            gen = ppo.consume_async_weights_applied_ack(
                object(), expected_generation=2
            )
        self.assertEqual(gen, 2)
        self.assertEqual(recv_mock.call_args.kwargs["expected_type"], "weights_applied")
        with mock.patch.object(
            ppo,
            "recv_async_message",
            return_value=("weights_applied", 1),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                ppo.consume_async_weights_applied_ack(
                    object(), expected_generation=2
                )
        self.assertIn("expected 2, got 1", str(ctx.exception))

    def test_lag1_overlap_formula_is_bounded_and_truthful(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            compute_async_lag1_overlap_saved_s,
        )

        # Collection starts at send (10.0) with 0.15s duration, update/publish
        # runs [10.10, 10.30]: intersection is [10.10, 10.15] = 0.05s.
        overlap = compute_async_lag1_overlap_saved_s(
            prefetch_send_t=10.0,
            update_start_t=10.10,
            update_end_t=10.30,
            collect_elapsed_s=0.15,
            receive_t=12.0,
        )
        self.assertAlmostEqual(overlap, 0.05, places=9)
        # Overlap can never exceed the update/publish duration.
        capped_update = compute_async_lag1_overlap_saved_s(
            prefetch_send_t=0.0,
            update_start_t=0.10,
            update_end_t=0.20,
            collect_elapsed_s=0.50,
            receive_t=1.0,
        )
        self.assertAlmostEqual(capped_update, 0.10, places=9)
        # Collection finishing before the learner update starts = zero overlap.
        early = compute_async_lag1_overlap_saved_s(
            prefetch_send_t=0.0,
            update_start_t=0.30,
            update_end_t=0.40,
            collect_elapsed_s=0.10,
            receive_t=1.0,
        )
        self.assertEqual(early, 0.0)
        # Receive timestamp caps impossible producer-reported durations.
        recv_capped = compute_async_lag1_overlap_saved_s(
            prefetch_send_t=0.0,
            update_start_t=0.05,
            update_end_t=0.15,
            collect_elapsed_s=5.0,
            receive_t=1.0,
        )
        self.assertAlmostEqual(recv_capped, 0.10, places=9)
        self.assertEqual(
            compute_async_lag1_overlap_saved_s(
                prefetch_send_t=0.0,
                update_start_t=0.1,
                update_end_t=0.2,
                collect_elapsed_s=0.0,
            ),
            0.0,
        )


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestAsyncPrefetchCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = _load_train_module()
        cls.parser = cls.train.build_parser()

    def test_default_lag0_cli_and_effective_config_unchanged(self) -> None:
        args = self.parser.parse_args(["--stage", "ppo"])
        self.assertEqual(args.async_prefetch_mode, "lag0")
        self.assertEqual(args.async_max_policy_lag_cycles, 2)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.train.main(["--stage", "ppo", "--print-effective-config"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["async_prefetch_mode"], "lag0")

        parsed = self.parser.parse_args(
            [
                "--stage",
                "ppo",
                "--async-prefetch-mode",
                "lag1",
                "--async-ring-buffer",
            ]
        )
        self.assertEqual(parsed.async_prefetch_mode, "lag1")
        buf_lag1 = io.StringIO()
        with contextlib.redirect_stdout(buf_lag1):
            rc_lag1 = self.train.main(
                [
                    "--stage",
                    "ppo",
                    "--async-prefetch-mode",
                    "lag1",
                    "--async-ring-buffer",
                    "--print-effective-config",
                ]
            )
        self.assertEqual(rc_lag1, 0)
        self.assertEqual(
            json.loads(buf_lag1.getvalue())["async_prefetch_mode"], "lag1"
        )

    def test_invalid_mode_and_lag1_without_ring_or_max_lag_fail_fast(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                self.parser.parse_args(
                    ["--stage", "ppo", "--async-prefetch-mode", "lag2"]
                )
        self.assertEqual(ctx.exception.code, 2)
        for extra in (
            ["--async-prefetch-mode", "lag1"],
            [
                "--async-prefetch-mode",
                "lag1",
                "--async-ring-buffer",
                "--async-max-policy-lag-cycles",
                "0",
            ],
        ):
            with self.subTest(extra=extra):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    with self.assertRaises(SystemExit) as exc:
                        self.train.main(["--stage", "ppo", *extra])
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("[train] rejected:", err.getvalue())


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestAsyncRingFreshnessIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = _load_train_module()
        import balatro_fsd.training.ppo_trainer as ppo

        cls.ppo = ppo

    def _make_checkpoint(
        self, path: Path, *, use_p_win_head: bool = False
    ) -> None:
        from balatro_fsd.training.checkpoint import save_token_checkpoint
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        cfg = self.ppo.fresh_token_config(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            enable_subset_scorer=False,
            use_privileged_critic=False,
            obs_version="v7",
            policy_head_mode="phase_multi",
            play_score_prior_init=0.0,
            use_p_win_head=use_p_win_head,
        )
        kwargs = model_kwargs_from_config(cfg, dropout=0.0, use_bf16_autocast=False)
        torch.manual_seed(0)
        model = BalatroEntityTokenTransformer(**kwargs)
        save_token_checkpoint(path, model, cfg, {}, {})

    def _run_ppo_async(
        self,
        *,
        cycles: int,
        behavior_generations: list[int] | None = None,
        follow_sent_generations: bool = False,
        max_lag: int = 2,
        capture_error: bool = False,
        prefetch_mode: str = "lag0",
        update_sleep_s: float = 0.0,
        collect_elapsed_s: float = 0.01,
        update_error: bool = False,
        use_p_win_head: bool = False,
        ack_fail_at: int | None = None,
    ) -> dict:
        ppo = self.ppo
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = tmp / "init.pt"
            self._make_checkpoint(ckpt, use_p_win_head=use_p_win_head)
            argv = [
                "--stage",
                "ppo",
                "--checkpoint",
                str(ckpt),
                "--out",
                str(tmp / "out.pt"),
                "--summary-out",
                str(tmp / "summary.json"),
                "--steering-log",
                str(tmp / "steering.jsonl"),
                "--cycles",
                str(cycles),
                "--n-envs",
                "1",
                "--rollout-steps",
                "2",
                "--minibatch-size",
                "2",
                "--device",
                "cpu",
                "--n-threads",
                "1",
                "--torch-threads",
                "1",
                "--obs-version",
                "v7",
                "--policy-head-mode",
                "phase_multi",
                "--no-enable-subset-scorer",
                "--kl-beta0",
                "0.0",
                "--no-amp-bf16",
                "--no-pwin-tie-score-ratio",
                "--max-steps",
                "4",
                "--seed-prefix",
                "ASYNC_FRESH_TEST_",
                "--async-ring-buffer",
                "--async-max-policy-lag-cycles",
                str(max_lag),
                "--async-prefetch-mode",
                str(prefetch_mode),
            ]
            if use_p_win_head:
                argv.extend(
                    [
                        "--use-p-win-head",
                        "--p-win-coef",
                        "0.1",
                        "--stop-on-win",
                    ]
                )
            args = self.train.build_parser().parse_args(argv)
            runtime_cfg = {
                "device": "cpu",
                "free_vram_gb": 0.0,
                "total_vram_gb": 0.0,
                "microbatch_size": 2,
                "accum_steps": 1,
                "rollout_buffer": "cpu",
                "non_blocking_staging": False,
                "bf16_autocast": False,
                "cuda_mem_fraction": 0.0,
                "pin_memory": False,
                "probe": None,
            }
            events: list[tuple] = []
            sent_by_cycle: dict[int, tuple] = {}
            last_sent_generation = [1]
            ack_enabled = prefetch_mode == "lag1"
            outstanding_acks: list[int] = []
            ack_calls = [0]
            sessions: list[object] = []
            collected_cycle = [0]
            steering = {
                "episodes_finished": 0,
                "losses": 0,
                "near_loss_rate_pct": 0.0,
                "boss_death_share_pct": 0.0,
                "reroll_boss_used_when_available_rate_pct": 0.0,
                "missed_oneshot_clear_on_loss_rate_pct": 0.0,
                "by_stake_bucket": {},
            }
            metrics_stub = {
                "overall": {
                    "value_ev": 0.0,
                    "value_mse_norm": 0.0,
                    "pred_mean_norm": 0.0,
                },
                "value_buckets": {"cell_weighted_ev": 0.0},
                "per_phase": {},
            }
            staleness_stub = {
                "staleness_kl": 0.001,
                "staleness_max_abs_logp_diff": 0.002,
                "staleness_clip_fraction": 0.0,
                "staleness_rows": 2,
            }

            class FakeConn:
                def send(self, msg):
                    events.append(("send", tuple(msg)))
                    if msg[0] == "collect":
                        sent_by_cycle[int(msg[1])] = tuple(msg)
                        last_sent_generation[0] = int(msg[3])
                        if ack_enabled:
                            # Real producer sends exactly one weights_applied ack
                            # per collect command (prime + every prefetch).
                            outstanding_acks.append(int(msg[3]))

            class FakeSession:
                def __init__(self, **kwargs):
                    self.storage = kwargs["storage"]
                    self.conn = FakeConn()
                    self.closed = False
                    self.stopped = False
                    self._cleaned = False
                    sessions.append(self)

                def _cleanup(self):
                    if not self._cleaned:
                        self.storage.cleanup()
                        self._cleaned = True
                    return {
                        "child_started": False,
                        "child_joined": True,
                        "child_terminated": False,
                        "child_killed": False,
                        "child_exitcode": 0,
                        "shm_cleaned": True,
                        "signals_restored": True,
                    }

                def start(self):
                    return self

                def close(self, graceful_timeout=0.2):
                    self.closed = True
                    return self._cleanup()

                def graceful_stop(self, graceful_timeout=5.0):
                    self.stopped = True
                    return self._cleanup()

                def cleanup_report(self):
                    return self._cleanup()

            def fake_recv(session, expected_type="collected", timeout_s=600.0):
                if expected_type == "ready":
                    return ("ready", 12345)
                if expected_type == "weights_applied":
                    if not ack_enabled:
                        raise AssertionError(
                            "unexpected weights_applied wait in lag0 mode"
                        )
                    ack_calls[0] += 1
                    if ack_fail_at is not None and ack_calls[0] == int(ack_fail_at):
                        raise TimeoutError(
                            "timed out waiting for async producer weights_applied ack"
                        )
                    if not outstanding_acks:
                        raise AssertionError(
                            "weights_applied wait without an outstanding collect"
                        )
                    gen = int(outstanding_acks.pop(0))
                    events.append(("ack", gen))
                    return ("weights_applied", gen)
                if ack_enabled and outstanding_acks:
                    raise AssertionError(
                        "collected received before weights_applied ack consumed: "
                        f"outstanding={outstanding_acks}"
                    )
                idx = collected_cycle[0]
                collected_cycle[0] += 1
                if follow_sent_generations:
                    assert behavior_generations is None
                    sent = sent_by_cycle[int(idx)]
                    cycle_idx = int(sent[1])
                    slot_idx = int(sent[2])
                    gen = int(sent[3])
                else:
                    assert behavior_generations is not None
                    cycle_idx = idx
                    slot_idx = idx % 2
                    gen = int(behavior_generations[idx])
                info = {
                    "_bootstrap_values": np.zeros(1, dtype=np.float32),
                    "collect_elapsed_s": float(collect_elapsed_s),
                    "outcomes": [],
                    "episodes_completed": 0,
                    "fdr_episodes_completed": 0,
                    "fdr_wins": 0,
                    "fdr_win_rate": 0.0,
                }
                return (
                    "collected",
                    cycle_idx,
                    slot_idx,
                    gen,
                    info,
                    dict(steering),
                )

            def fake_update(**kwargs):
                events.append(("update",))
                if update_error:
                    raise RuntimeError("injected lag1 update failure")
                if update_sleep_s > 0.0:
                    time.sleep(float(update_sleep_s))
                with torch.no_grad():
                    first_param = next(kwargs["model"].parameters())
                    first_param.add_(0.001)
                return {
                    "policy_loss": 0.1,
                    "value_loss": 0.1,
                    "entropy_loss": 0.0,
                    "macro_entropy": 0.5,
                    "approx_kl": 0.001,
                    "teacher_kl_temp": 0.0,
                    "teacher_kl_t1": 0.0,
                    "clip_fraction": 0.0,
                    "epochs_run": 1,
                    "subset_entropy": 0.0,
                    "shop_entropy": None,
                    "pack_entropy": None,
                }

            real_write = ppo.write_state_dict_to_shared

            def wrapped_write(*a, **kwargs):
                generation = int(kwargs["generation"])
                if ack_enabled and generation > 1 and outstanding_acks:
                    raise AssertionError(
                        "publish before weights_applied ack consumed: "
                        f"generation={generation} outstanding={outstanding_acks}"
                    )
                events.append(("publish", generation))
                return real_write(*a, **kwargs)

            class FakeSaver:
                def close(self) -> None:
                    pass

            with (
                mock.patch.object(
                    ppo, "resolve_runtime_microbatch", return_value=runtime_cfg
                ),
                mock.patch.object(ppo, "AsyncRingSession", FakeSession),
                mock.patch.object(ppo, "recv_async_message", side_effect=fake_recv),
                mock.patch.object(
                    ppo,
                    "eval_pre_and_staleness",
                    side_effect=lambda *a, **k: (
                        dict(metrics_stub),
                        dict(staleness_stub),
                    ),
                ),
                mock.patch.object(
                    ppo,
                    "evaluate_buffer",
                    side_effect=lambda *a, **k: dict(metrics_stub),
                ),
                mock.patch.object(ppo, "ppo_update", side_effect=fake_update),
                mock.patch.object(
                    ppo, "write_state_dict_to_shared", side_effect=wrapped_write
                ),
                mock.patch.object(ppo, "_save_cycle_checkpoint", return_value=None),
                mock.patch.object(ppo, "AsyncCheckpointSaver", FakeSaver),
            ):
                stdout = io.StringIO()
                caught_error: BaseException | None = None
                try:
                    with contextlib.redirect_stdout(stdout):
                        ppo.run_ppo(
                            args,
                            device=torch.device("cpu"),
                            reward_cfg={},
                            ppo_cfg={},
                        )
                except BaseException as exc:  # noqa: BLE001 - returned to test
                    if not capture_error:
                        raise
                    caught_error = exc
            summary_path = tmp / "summary.json"
            summary = (
                json.loads(summary_path.read_text(encoding="utf-8"))
                if summary_path.exists()
                else None
            )
            steering_path = tmp / "steering.jsonl"
            steering_lines = (
                [
                    json.loads(line)
                    for line in steering_path.read_text(
                        encoding="utf-8"
                    ).splitlines()
                    if line.strip()
                ]
                if steering_path.exists()
                else []
            )
            return {
                "events": events,
                "summary": summary,
                "steering_lines": steering_lines,
                "sent_by_cycle": sent_by_cycle,
                "sessions": sessions,
                "args": args,
                "caught_error": caught_error,
            }

    def test_prefetch_launched_only_after_update_and_publish(self) -> None:
        result = self._run_ppo_async(
            cycles=2, follow_sent_generations=True, max_lag=2
        )
        events = result["events"]
        seed0 = result["args"].seed + 10_000
        seed1 = seed0 + 1
        self.assertEqual(
            events,
            [
                ("publish", 1),
                ("send", ("collect", 0, 0, 1, seed0)),
                ("update",),
                ("publish", 2),
                ("send", ("collect", 1, 1, 2, seed1)),
                ("update",),
                ("publish", 3),
            ],
        )
        # Explicit relative-order assertions (update -> publish -> prefetch).
        update0 = events.index(("update",))
        publish2 = events.index(("publish", 2))
        prefetch1 = next(
            i
            for i, ev in enumerate(events)
            if ev[0] == "send" and ev[1][0] == "collect" and ev[1][1] == 1
        )
        self.assertLess(update0, publish2)
        self.assertLess(publish2, prefetch1)
        # Prefetch uses the freshly published generation and opposite slot.
        prefetch_msg = events[prefetch1][1]
        self.assertEqual(prefetch_msg[2], 1)
        self.assertEqual(prefetch_msg[3], 2)
        # Fresh producer always reports generation matching published weights -> lag 0.
        summary = result["summary"]
        self.assertIsNotNone(summary)
        ring = summary["async_ring_buffer"]
        self.assertEqual(ring["policy_lag_cycles_by_cycle"], [0, 0])
        self.assertEqual(ring["policy_lag_cycles"], 0)
        self.assertEqual(ring["prefetch_mode"], "lag0")
        self.assertEqual(ring["prefetch_mode_requested"], "lag0")
        self.assertEqual(ring["overlap_saved_s_by_cycle"], [0.0, 0.0])
        self.assertEqual(ring["overlap_saved_s_sum"], 0.0)
        self.assertEqual(ring["overlap_saved_s_mean"], 0.0)
        self.assertEqual(
            summary["runtime_config"]["async_prefetch_mode"], "lag0"
        )
        self.assertEqual(
            summary["runtime_config"]["async_prefetch_mode_requested"], "lag0"
        )
        for rec in summary["cycles"]:
            ar = rec["async_ring"]
            self.assertEqual(ar["policy_lag_cycles"], 0)
            self.assertEqual(ar["prefetch_mode"], "lag0")
            self.assertEqual(ar["overlap_saved_s"], 0.0)
            self.assertEqual(
                ar["behavior_weight_generation"], ar["post_update_weight_generation"] - 1
            )
        for line in result["steering_lines"]:
            self.assertEqual(line["async_ring"]["policy_lag_cycles"], 0)
            self.assertEqual(line["async_ring"]["prefetch_mode"], "lag0")
            self.assertEqual(line["async_ring"]["overlap_saved_s"], 0.0)
        self.assertTrue(result["sessions"][0].stopped)
        self.assertTrue(result["sessions"][0]._cleaned)

    def test_lag0_overlap_zero_even_with_slow_update_and_collection(self) -> None:
        result = self._run_ppo_async(
            cycles=2,
            follow_sent_generations=True,
            max_lag=2,
            prefetch_mode="lag0",
            update_sleep_s=0.05,
            collect_elapsed_s=0.05,
        )
        summary = result["summary"]
        self.assertIsNotNone(summary)
        ring = summary["async_ring_buffer"]
        self.assertEqual(ring["prefetch_mode"], "lag0")
        self.assertEqual(ring["policy_lag_cycles_by_cycle"], [0, 0])
        self.assertEqual(ring["overlap_saved_s_by_cycle"], [0.0, 0.0])
        self.assertEqual(ring["overlap_saved_s_sum"], 0.0)
        self.assertEqual(ring["overlap_saved_s_mean"], 0.0)
        self.assertEqual(ring["overlap_saved_s_max"], 0.0)
        # lag0 keeps serial order: update before publish before prefetch send.
        events = result["events"]
        update0 = events.index(("update",))
        publish2 = events.index(("publish", 2))
        prefetch1 = next(
            i
            for i, ev in enumerate(events)
            if ev[0] == "send" and ev[1][0] == "collect" and ev[1][1] == 1
        )
        self.assertLess(update0, publish2)
        self.assertLess(publish2, prefetch1)

    def test_lag1_prefetch_before_update_true_lag_one_and_never_two(self) -> None:
        result = self._run_ppo_async(
            cycles=3,
            follow_sent_generations=True,
            max_lag=2,
            prefetch_mode="lag1",
        )
        events = result["events"]
        seed0 = result["args"].seed + 10_000
        seed1 = seed0 + 1
        seed2 = seed0 + 2
        self.assertEqual(
            events,
            [
                ("publish", 1),
                ("send", ("collect", 0, 0, 1, seed0)),
                ("ack", 1),
                ("send", ("collect", 1, 1, 1, seed1)),
                ("update",),
                ("ack", 1),
                ("publish", 2),
                ("send", ("collect", 2, 0, 2, seed2)),
                ("update",),
                ("ack", 2),
                ("publish", 3),
                ("update",),
                ("publish", 4),
            ],
        )
        # Prime collect ack is consumed before the first collected wait; each
        # prefetch ack is consumed after update and BEFORE publishing N+1.
        prime_send = next(
            i
            for i, ev in enumerate(events)
            if ev[0] == "send" and ev[1][0] == "collect" and ev[1][1] == 0
        )
        prime_ack = events.index(("ack", 1))
        self.assertLess(prime_send, prime_ack)
        update0 = events.index(("update",))
        publish2 = events.index(("publish", 2))
        prefetch1 = next(
            i
            for i, ev in enumerate(events)
            if ev[0] == "send" and ev[1][0] == "collect" and ev[1][1] == 1
        )
        ack_after_update0 = next(
            i
            for i, ev in enumerate(events)
            if i > update0 and ev == ("ack", 1)
        )
        self.assertLess(prime_ack, update0)
        self.assertLess(prefetch1, update0)
        self.assertLess(update0, ack_after_update0)
        self.assertLess(ack_after_update0, publish2)
        prefetch_msg = events[prefetch1][1]
        self.assertEqual(prefetch_msg[2], 1)
        self.assertEqual(prefetch_msg[3], 1)
        prefetch2 = next(
            i
            for i, ev in enumerate(events)
            if ev[0] == "send" and ev[1][0] == "collect" and ev[1][1] == 2
        )
        self.assertGreater(prefetch2, publish2)
        self.assertEqual(events[prefetch2][1][2], 0)
        self.assertEqual(events[prefetch2][1][3], 2)
        ack_before_publish3 = events.index(("ack", 2))
        self.assertGreater(ack_before_publish3, prefetch2)
        self.assertLess(ack_before_publish3, events.index(("publish", 3)))
        # Prime + 2 prefetch collects = exactly 3 acks (final cycle has no
        # prefetch and therefore no extra ack).
        self.assertEqual(
            sum(1 for ev in events if ev[0] == "ack"), 3
        )
        summary = result["summary"]
        self.assertIsNotNone(summary)
        ring = summary["async_ring_buffer"]
        self.assertEqual(ring["prefetch_mode"], "lag1")
        self.assertEqual(ring["prefetch_mode_requested"], "lag1")
        self.assertEqual(ring["policy_lag_cycles_by_cycle"], [0, 1, 1])
        self.assertEqual(ring["policy_lag_cycles"], 1)
        self.assertEqual(ring["policy_lag_cycles_max"], 1)
        self.assertAlmostEqual(ring["policy_lag_cycles_mean"], 2.0 / 3.0, places=5)
        self.assertEqual(ring["max_allowed_policy_lag_cycles"], 2)
        self.assertEqual(summary["runtime_config"]["async_prefetch_mode"], "lag1")
        self.assertEqual(summary["runtime_config"]["async_policy_lag_cycles"], 1)
        cycles = summary["cycles"]
        self.assertEqual(
            [r["async_ring"]["behavior_weight_generation"] for r in cycles],
            [1, 1, 2],
        )
        self.assertEqual(
            [r["async_ring"]["latest_published_generation"] for r in cycles],
            [1, 2, 3],
        )
        self.assertEqual(
            [r["async_ring"]["post_update_weight_generation"] for r in cycles],
            [2, 3, 4],
        )
        self.assertEqual(
            [r["async_ring"]["prefetch_weight_generation"] for r in cycles],
            [1, 2, None],
        )
        self.assertEqual(
            [r["async_ring"]["prefetch_slot"] for r in cycles],
            ["B", "A", None],
        )
        self.assertEqual(
            [r["async_ring"]["overlap_saved_s"] for r in cycles][0], 0.0
        )
        for rec in cycles:
            self.assertEqual(rec["async_ring"]["prefetch_mode"], "lag1")
            self.assertLessEqual(rec["async_ring"]["policy_lag_cycles"], 1)
        for line in result["steering_lines"]:
            self.assertEqual(line["async_ring"]["prefetch_mode"], "lag1")
            self.assertIn(
                line["async_ring"]["policy_lag_cycles"],
                (0, 1),
            )
        self.assertTrue(result["sessions"][0].stopped)
        self.assertTrue(result["sessions"][0]._cleaned)

    def test_lag1_overlap_saved_s_positive_with_update_and_collection_time(
        self,
    ) -> None:
        result = self._run_ppo_async(
            cycles=3,
            follow_sent_generations=True,
            max_lag=2,
            prefetch_mode="lag1",
            update_sleep_s=0.08,
            collect_elapsed_s=0.05,
        )
        summary = result["summary"]
        self.assertIsNotNone(summary)
        ring = summary["async_ring_buffer"]
        self.assertEqual(ring["prefetch_mode"], "lag1")
        self.assertEqual(ring["policy_lag_cycles_by_cycle"], [0, 1, 1])
        overlaps = ring["overlap_saved_s_by_cycle"]
        self.assertEqual(len(overlaps), 3)
        self.assertEqual(overlaps[0], 0.0)
        self.assertGreater(overlaps[1], 0.0)
        self.assertGreater(overlaps[2], 0.0)
        self.assertGreater(ring["overlap_saved_s_sum"], 0.0)
        self.assertGreater(ring["overlap_saved_s_mean"], 0.0)
        self.assertGreater(ring["overlap_saved_s_max"], 0.0)
        for rec in summary["cycles"][1:]:
            self.assertGreater(
                float(rec["async_ring"]["overlap_saved_s"]), 0.0
            )
        for line in result["steering_lines"][1:]:
            self.assertGreater(
                float(line["async_ring"]["overlap_saved_s"]), 0.0
            )
        self.assertTrue(result["sessions"][0].stopped)
        self.assertTrue(result["sessions"][0]._cleaned)

    def test_lag1_rejects_max_policy_lag_zero_fail_fast(self) -> None:
        result = self._run_ppo_async(
            cycles=2,
            prefetch_mode="lag1",
            max_lag=0,
            capture_error=True,
        )
        err = result["caught_error"]
        self.assertIsInstance(err, ValueError)
        msg = str(err)
        self.assertIn("--async-prefetch-mode lag1", msg)
        self.assertIn("--async-max-policy-lag-cycles >= 1", msg)
        self.assertIsNone(result["summary"])
        # Rejected during startup validation before any producer session.
        self.assertEqual(result["sessions"], [])

    def test_lag1_staleness_guard_triggers_above_bound_and_cleans_up(self) -> None:
        result = self._run_ppo_async(
            cycles=3,
            behavior_generations=[1, 1, 1],
            max_lag=1,
            prefetch_mode="lag1",
            capture_error=True,
        )
        err = result["caught_error"]
        self.assertIsInstance(err, RuntimeError)
        msg = str(err)
        self.assertIn("async ring policy staleness guard triggered", msg)
        self.assertIn("policy_lag_cycles=2", msg)
        self.assertIn("max_policy_lag_cycles=1", msg)
        self.assertIsNone(result["summary"])
        self.assertEqual(
            sum(1 for ev in result["events"] if ev[0] == "update"), 2
        )
        session = result["sessions"][0]
        self.assertTrue(session.closed)
        self.assertTrue(session._cleaned)

    def test_lag1_ack_timeout_on_prime_or_prefetch_cleans_up(self) -> None:
        for fail_at in (1, 2):
            with self.subTest(ack_fail_at=fail_at):
                result = self._run_ppo_async(
                    cycles=2,
                    follow_sent_generations=True,
                    max_lag=2,
                    prefetch_mode="lag1",
                    capture_error=True,
                    ack_fail_at=int(fail_at),
                )
                err = result["caught_error"]
                self.assertIsInstance(err, TimeoutError)
                self.assertIn("weights_applied", str(err))
                self.assertIsNone(result["summary"])
                session = result["sessions"][0]
                self.assertTrue(session.closed)
                self.assertTrue(session._cleaned)

    def test_lag1_update_error_cleans_up_producer(self) -> None:
        result = self._run_ppo_async(
            cycles=2,
            follow_sent_generations=True,
            max_lag=2,
            prefetch_mode="lag1",
            update_error=True,
            capture_error=True,
        )
        err = result["caught_error"]
        self.assertIsInstance(err, RuntimeError)
        self.assertIn("injected lag1 update failure", str(err))
        self.assertIsNone(result["summary"])
        session = result["sessions"][0]
        self.assertTrue(session.closed)
        self.assertTrue(session._cleaned)

    def test_lag1_pwin_replay_path_runs_and_cleans_up(self) -> None:
        result = self._run_ppo_async(
            cycles=2,
            follow_sent_generations=True,
            max_lag=2,
            prefetch_mode="lag1",
            update_sleep_s=0.02,
            collect_elapsed_s=0.02,
            use_p_win_head=True,
        )
        self.assertIsNone(result["caught_error"])
        summary = result["summary"]
        self.assertIsNotNone(summary)
        self.assertEqual(
            summary["async_ring_buffer"]["policy_lag_cycles_by_cycle"], [0, 1]
        )
        for rec in summary["cycles"]:
            rollout = rec["rollout"]
            self.assertIn("pwin_full_episode", rollout)
            self.assertIn(
                "cache_pending_rows", rollout["pwin_full_episode"]
            )
        self.assertTrue(result["sessions"][0].stopped)
        self.assertTrue(result["sessions"][0]._cleaned)

    def test_true_lag_multi_cycle_above_one_recorded_and_passes_below_bound(
        self,
    ) -> None:
        # Simulate a lagging producer reporting generation 1 across 3 cycles:
        # cycle lags are [0, 1, 2] against latest published generations [1, 2, 3].
        result = self._run_ppo_async(
            cycles=3,
            behavior_generations=[1, 1, 1],
            max_lag=2,
        )
        summary = result["summary"]
        self.assertIsNotNone(summary)
        ring = summary["async_ring_buffer"]
        self.assertEqual(ring["policy_lag_cycles_by_cycle"], [0, 1, 2])
        self.assertEqual(ring["policy_lag_cycles_max"], 2)
        self.assertAlmostEqual(ring["policy_lag_cycles_mean"], 1.0)
        self.assertEqual(ring["policy_lag_cycles"], 2)
        self.assertEqual(ring["max_allowed_policy_lag_cycles"], 2)
        self.assertEqual(
            summary["runtime_config"]["async_policy_lag_cycles"], 2
        )
        self.assertEqual(
            summary["runtime_config"]["async_max_policy_lag_cycles"], 2
        )
        self.assertEqual(
            [r["async_ring"]["policy_lag_cycles"] for r in summary["cycles"]],
            [0, 1, 2],
        )
        self.assertEqual(
            [
                line["async_ring"]["policy_lag_cycles"]
                for line in result["steering_lines"]
            ],
            [0, 1, 2],
        )

    def test_staleness_guard_triggers_above_threshold_and_cleans_up(self) -> None:
        result = self._run_ppo_async(
            cycles=3,
            behavior_generations=[1, 1, 1],
            max_lag=1,
            capture_error=True,
        )
        err = result["caught_error"]
        self.assertIsInstance(err, RuntimeError)
        msg = str(err)
        self.assertIn("async ring policy staleness guard triggered", msg)
        self.assertIn("policy_lag_cycles=2", msg)
        self.assertIn("max_policy_lag_cycles=1", msg)
        self.assertIn("--async-max-policy-lag-cycles", msg)
        # Guard trips before cycle-3 update and writes no summary.
        self.assertIsNone(result["summary"])
        self.assertEqual(sum(1 for ev in result["events"] if ev[0] == "update"), 2)
        # Cleanup path ran without hanging (session close + shm cleanup).
        session = result["sessions"][0]
        self.assertTrue(session.closed)
        self.assertTrue(session._cleaned)


if __name__ == "__main__":
    unittest.main()
