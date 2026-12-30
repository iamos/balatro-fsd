"""Phase-4 Zero-Trust boundary hardening tests (Python adapter/agent/PS1/Lua/bootstrap)."""

from __future__ import annotations

import copy
import http.client
import importlib.util
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.balatrobot_adapter import (
    ActionTranslationError,
    ActionTranslator,
    BalatroBotProtocolError,
    BalatroBotRPCClient,
    BalatroBotTransportError,
    IllegalActionError,
    StateTranslationError,
    StateTranslator,
    snapshot_pack_cards,
)

REPO = Path(__file__).resolve().parents[2]
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def _load_cli_module():
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


class _FakeHTTPResponse:
    def __init__(
        self,
        *,
        chunks: list[bytes] | None = None,
        headers: dict[str, str] | None = None,
        error: BaseException | None = None,
        status: int = 200,
    ) -> None:
        self._chunks = list(chunks if chunks is not None else [])
        self.headers = headers or {}
        self.error = error
        self.status = status
        self._idx = 0

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None

    def getcode(self) -> int:
        return self.status

    def read1(self, _n: int = -1) -> bytes:
        if self.error is not None:
            raise self.error
        if self._idx >= len(self._chunks):
            return b""
        chunk = self._chunks[self._idx]
        self._idx += 1
        return chunk

    def read(self, n: int = -1) -> bytes:
        return self.read1(n)


class RPCTransportBoundaryTest(unittest.TestCase):
    def test_http_exception_incomplete_read_and_truncated_body_normalized(self) -> None:
        client = BalatroBotRPCClient(timeout=2.0)
        cases = [
            (
                _FakeHTTPResponse(
                    error=http.client.IncompleteRead(partial=b"{\"jsonrpc\"", expected=100)
                ),
                BalatroBotProtocolError,
            ),
            (
                _FakeHTTPResponse(error=http.client.BadStatusLine("garbage")),
                BalatroBotTransportError,
            ),
            (
                _FakeHTTPResponse(
                    chunks=[b"{\"jsonrpc\":\"2.0\"}"],
                    headers={"Content-Length": "100"},
                ),
                BalatroBotProtocolError,
            ),
            (
                _FakeHTTPResponse(
                    chunks=[b'{"jsonrpc":"2.0","id":1,"result":{"ok":NaN}}'],
                    headers={"Content-Length": "48"},
                ),
                BalatroBotProtocolError,
            ),
        ]
        for resp, exc_type in cases:
            with mock.patch(
                "balatro_fsd.bridge.balatrobot_adapter.urllib.request.urlopen",
                return_value=resp,
            ):
                with self.assertRaises(exc_type):
                    client.call("health", {})

    def test_nonstandard_json_constants_rejected_and_valid_json_preserved(self) -> None:
        client = BalatroBotRPCClient(timeout=2.0)
        for token in ("NaN", "Infinity", "-Infinity"):
            body = (
                '{"jsonrpc":"2.0","id":1,"result":{"status":"ok","v":'
                + token
                + "}}"
            ).encode()
            resp = _FakeHTTPResponse(
                chunks=[body], headers={"Content-Length": str(len(body))}
            )
            with mock.patch(
                "balatro_fsd.bridge.balatrobot_adapter.urllib.request.urlopen",
                return_value=resp,
            ):
                with self.assertRaises(BalatroBotProtocolError):
                    client.call("health", {})
        good = b'{"jsonrpc":"2.0","id":1,"result":{"status":"ok"}}'
        resp = _FakeHTTPResponse(
            chunks=[good], headers={"Content-Length": str(len(good))}
        )
        good_client = BalatroBotRPCClient(timeout=2.0)
        with mock.patch(
            "balatro_fsd.bridge.balatrobot_adapter.urllib.request.urlopen",
            return_value=resp,
        ):
            self.assertEqual(good_client.call("health", {}), {"status": "ok"})

    def test_endpoint_wrappers_require_mapping_result(self) -> None:
        client = BalatroBotRPCClient(timeout=2.0)
        for bad in (None, [], "text", 123, True):
            with mock.patch.object(client, "call", return_value=bad):
                for call in (
                    lambda: client.health(),
                    lambda: client.gamestate(),
                    lambda: client.start("RED", "WHITE"),
                    lambda: client.select(),
                    lambda: client.skip(),
                    lambda: client.play([0]),
                    lambda: client.discard([0]),
                    lambda: client.cash_out(),
                    lambda: client.buy(card=0),
                    lambda: client.reroll(),
                    lambda: client.next_round(),
                    lambda: client.sell(joker=0),
                    lambda: client.use(0, [0]),
                    lambda: client.pack(card=0),
                    lambda: client.rearrange("jokers", [1, 0]),
                    lambda: client.menu(),
                ):
                    with self.assertRaises(BalatroBotProtocolError):
                        call()

    def test_client_rpc_indexes_reject_negative_nonint(self) -> None:
        client = BalatroBotRPCClient(timeout=2.0)
        with mock.patch.object(client, "call", return_value={"ok": True}):
            for kwargs in ({"card": -1}, {"voucher": -1}, {"pack": -1}):
                with self.assertRaises(ValueError):
                    client.buy(**kwargs)
            with self.assertRaises(ValueError):
                client.play([-1])
            with self.assertRaises(ValueError):
                client.sell(consumable=-1)
            with self.assertRaises(ValueError):
                client.use(0, [-1])
            with self.assertRaises(ValueError):
                client.pack(targets=[-1])
            with self.assertRaises(ValueError):
                client.rearrange("jokers", [-1])
            with self.assertRaises(ValueError):
                client.buy(card=1.5)  # type: ignore[arg-type]


class StateBoundaryHardeningTest(unittest.TestCase):
    def test_extreme_numeric_fields_do_not_raise_and_preserve_valid_values(self) -> None:
        from tests.unit.test_balatrobot_adapter import _base_gamestate, _hand_cards_from_fixture

        gs = _base_gamestate(state="SELECTING_HAND", hand=_hand_cards_from_fixture()[:2])
        gs["money"] = 10**400
        gs["ante_num"] = 10**400
        gs["round_num"] = 10**400
        gs["stake"] = 10**400
        gs["round"]["chips"] = float("inf")
        gs["round"]["hands_left"] = 10**400
        gs["round"]["discards_left"] = "1e400"
        gs["deck_remaining"] = 10**400
        gs["deck_total"] = float("nan")
        gs["deck_summary"] = {
            "full_deck_rank_counts": [10**400] * 13,
            "suit_counts": ["NaN"] * 4,
            "face_cards": float("inf"),
        }
        gs["hands"] = {
            "High Card": {"level": 10**400, "chips": float("nan"), "mult": "1e400"}
        }
        snap, _mask = StateTranslator().translate(gs)
        self.assertTrue(math_isfinite(snap["dollars"]))
        self.assertTrue(math_isfinite(snap["ante"]))
        self.assertTrue(math_isfinite(snap["chips"]))
        self.assertTrue(math_isfinite(snap["hands_left"]))
        self.assertTrue(math_isfinite(snap["stake"]))
        for value in snap["deck_summary"]["full_deck_rank_counts"]:
            self.assertTrue(math_isfinite(value))

        gs_valid = _base_gamestate(state="SELECTING_HAND", hand=_hand_cards_from_fixture()[:2], money=42)
        gs_valid["stake"] = "GOLD"
        gs_valid["round"]["chips"] = 123.5
        snap2, _ = StateTranslator().translate(gs_valid)
        self.assertEqual(snap2["dollars"], 42)
        self.assertEqual(snap2["stake"], 8)
        self.assertAlmostEqual(snap2["chips"], 123.5)

    def test_non_mapping_card_entries_skipped_no_ghost_defaults(self) -> None:
        from tests.unit.test_balatrobot_adapter import (
            _base_gamestate,
            _bcard,
            _hand_cards_from_fixture,
            _joker_blueprint,
        )

        hand = _hand_cards_from_fixture()[:1]
        joker = _joker_blueprint()
        pack = _bcard("c_strength", sort_id=77, set_name="TAROT", label="Strength")
        gs = _base_gamestate(
            state="SMODS_BOOSTER_OPENED",
            hand=[None, "garbage", [1], *hand],
            jokers=[None, "garbage", [1], joker],
            consumables=[None, [1]],
            pack=[None, "garbage", [1], pack],
        )
        # Hand area in _base_gamestate uses cards key; ensure malformed entries present.
        gs["hand"] = {"cards": [None, "garbage", [1], *hand], "count": 4}
        gs["jokers"] = {"cards": [None, "garbage", [1], joker], "count": 4}
        gs["pack"] = {"cards": [None, "garbage", [1], pack], "count": 4}
        snap, _mask = StateTranslator().translate(gs)
        self.assertEqual(len(snap["hand"]), 1)
        self.assertEqual(snap["hand"][0]["rank"], "Ace")
        self.assertEqual(snap["hand"][0]["suit"], "Diamonds")
        self.assertEqual(len(snap["jokers"]), 1)
        self.assertEqual(snap["jokers"][0]["key"], "j_blueprint")
        self.assertEqual(len(snap["pack_cards"]), 1)
        self.assertEqual(snap["pack_cards"][0]["key"], "c_strength")
        self.assertEqual(len(snapshot_pack_cards(snap)), 1)
        # Non-mapping values in snapshot_pack_cards are ignored.
        self.assertEqual(snapshot_pack_cards({"pack_cards": [None, "x", [1], {"key": "c_pluto"}]}), [{"key": "c_pluto"}])

    def test_alias_lookup_falls_through_empty_containers(self) -> None:
        from tests.unit.test_balatrobot_adapter import (
            _base_gamestate,
            _bcard,
            _hand_cards_from_fixture,
        )

        hand = _hand_cards_from_fixture()[:2]
        strength = _bcard("c_strength", sort_id=91, set_name="TAROT", label="Strength")
        pack = _bcard("c_tower", sort_id=92, set_name="TAROT", label="Tower")
        gs = _base_gamestate(state="SELECTING_HAND", hand=hand, consumables=[])
        gs["consumables"] = {"cards": [], "count": 0}
        gs["consumeables"] = {"cards": [strength], "count": 1}
        snap, mask = StateTranslator().translate(gs)
        self.assertEqual(len(snap["consumables"]), 1)
        self.assertEqual(snap["consumables"][0]["key"], "c_strength")
        self.assertEqual(mask["usable_consumable_indices"], [0])

        pack_gs = _base_gamestate(state="SMODS_BOOSTER_OPENED", hand=hand, pack=[])
        pack_gs["pack"] = []
        pack_gs["pack_cards"] = {"cards": [pack], "count": 1}
        pack_snap, pack_mask = StateTranslator().translate(pack_gs)
        self.assertEqual(len(pack_snap["pack_cards"]), 1)
        self.assertEqual(pack_snap["pack_cards"][0]["key"], "c_tower")
        self.assertEqual(pack_mask["pickable_pack_indices"], [0])

        # Normal single-key still behaves the same.
        single = _base_gamestate(state="SELECTING_HAND", hand=hand, consumables=[strength])
        single["consumables"] = {"cards": [strength], "count": 1}
        s2, _ = StateTranslator().translate(single)
        self.assertEqual(len(s2["consumables"]), 1)

    def test_huge_finite_numeric_values_are_bounded(self) -> None:
        from tests.unit.test_balatrobot_adapter import _base_gamestate, _hand_cards_from_fixture

        gs = _base_gamestate(state="SELECTING_HAND", hand=_hand_cards_from_fixture()[:2])
        gs["money"] = 1e300
        gs["ante_num"] = 1e300
        gs["round_num"] = 1e300
        gs["round"]["hands_left"] = 1e300
        snap, _ = StateTranslator().translate(gs)
        self.assertEqual(snap["dollars"], 0)
        self.assertEqual(snap["ante"], 1)
        self.assertEqual(snap["hands_left"], 0)

    def test_action_index_and_conversion_validation(self) -> None:
        from tests.unit.test_balatrobot_adapter import (
            _pack_case,
            _shop_case,
            _selecting_hand_case,
        )

        tr = ActionTranslator()
        shop_snap, shop_mask = StateTranslator().translate(_shop_case()[0])
        for bad in (
            ["BuyCard", -1],
            ["BuyCard", 1.5],
            ["BuyCard", "0"],
            ["BuyCard", True],
            ["BuyCard", 99],
            ["RedeemVoucher", -1],
            ["OpenBooster", -1],
            ["BuyAndUse", -1, None],
        ):
            with self.assertRaises(IllegalActionError, msg=repr(bad)):
                tr.translate(bad, snapshot=shop_snap, mask=shop_mask)
        forged = dict(shop_mask)
        forged["buyable_shop_indices"] = [-1, "0", True]
        with self.assertRaises(IllegalActionError):
            tr.translate(["BuyCard", -1], snapshot=shop_snap, mask=forged)
        with self.assertRaises(IllegalActionError):
            tr.translate(["BuyCard", 0], snapshot=shop_snap, mask=forged)

        pack_snap, pack_mask = StateTranslator().translate(_pack_case()[0])
        for bad in (["PickPackCard", -1, None], ["PickPackCard", "x", None], ["PickPackCard", 99, None]):
            with self.assertRaises(IllegalActionError, msg=repr(bad)):
                tr.translate(bad, snapshot=pack_snap, mask=pack_mask)

        sel_snap, sel_mask = StateTranslator().translate(_selecting_hand_case()[0])
        for bad in (
            ["UseConsumable", -1, None],
            ["SellCard", "jokers", -1],
            ["SellCard", "consumables", -1],
            ["PlayHand", [-1]],
            ["Discard", [1.5]],
        ):
            with self.assertRaises(IllegalActionError, msg=repr(bad)):
                tr.translate(bad, snapshot=sel_snap, mask=sel_mask)

        for payload in (
            {"macro_id": float("nan")},
            {"macro_id": "abc"},
            {"cards": [float("nan")]},
            {"cards": [[1]]},
            {"cards": [True]},
            {"targets": [float("inf")]},
            {"subset_mask": "[NaN]"},
            {"macro": float("nan")},
            {"macro": [[1]]},
        ):
            with self.assertRaises(ActionTranslationError, msg=repr(payload)):
                tr.translate(
                    payload, snapshot=sel_snap, mask=sel_mask
                )
        # Negative subset mask must raise explicit translation error type.
        with self.assertRaises(IllegalActionError):
            tr.translate(
                {"macro": "PlayHand", "subset_mask": -1},
                snapshot=sel_snap,
                mask=sel_mask,
            )

    def test_unterminated_or_corrupt_phase_translation_rejected(self) -> None:
        tr = StateTranslator()
        for gs in (
            {"state": "MENU"},
            {"state": "UNKNOWN"},
            {"state": "WHAT_IS_THIS"},
            {"state": 123},
        ):
            with self.assertRaises(StateTranslationError):
                tr.translate(gs)


def math_isfinite(value: Any) -> bool:
    try:
        return abs(float(value)) < float("inf")
    except (TypeError, ValueError, OverflowError):
        return False


class AgentBoundaryHardeningTest(unittest.TestCase):
    def test_hud_control_cap_recursion_and_invalid_json_keep_none(self) -> None:
        cli = _load_cli_module()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ctrl.json"
            path.write_text(json.dumps({"paused": True, "seq": 3}), encoding="utf-8")
            self.assertEqual(cli.read_hud_control(path), {"paused": True, "seq": 3})
            path.write_text("{" + '"a":' * 2000 + "1" + "}" * 2000, encoding="utf-8")
            self.assertIsNone(cli.read_hud_control(path))
            path.write_text('{"paused":true,"x":NaN}', encoding="utf-8")
            self.assertIsNone(cli.read_hud_control(path))
            path.write_text("x" * (cli.MAX_HUD_CONTROL_BYTES + 100), encoding="utf-8")
            self.assertIsNone(cli.read_hud_control(path))
            path.write_text('{"paused":', encoding="utf-8")
            self.assertIsNone(cli.read_hud_control(path))

    def test_cli_rejects_nan_inf_and_nonpositive_float_args(self) -> None:
        cli = _load_cli_module()
        bad_args = [
            ["--delay-ms", "nan"],
            ["--delay-ms", "-1"],
            ["--timeout-s", "inf"],
            ["--timeout-s", "0"],
            ["--restart-delay-s", "NaN"],
            ["--menu-wait-s", "inf"],
            ["--menu-poll-s", "nan"],
            ["--menu-cooldown-s", "nan"],
            ["--post-start-cooldown-s", "inf"],
            ["--pack-wait-s", "nan"],
            ["--pack-poll-s", "0"],
            ["--pack-poll-s", "nan"],
            ["--wait-for-server-timeout-s", "nan"],
            ["--wait-for-server-poll-s", "0"],
            ["--wait-for-server-poll-s", "inf"],
        ]
        for extra in bad_args:
            with self.subTest(args=extra):
                stderr = StringIO()
                with redirect_stdout(StringIO()), redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as ctx:
                        cli.run_agent(["--checkpoint", "dummy.pt", *extra])
                self.assertNotEqual(ctx.exception.code, 0)
                self.assertIn("must be", stderr.getvalue())


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch/numpy required for run_agent mock tests")
class AgentFailSafeBoundaryTest(unittest.TestCase):
    def _fake_policy_cls(self):
        from balatro_fsd.schema import ActionDecision, OperationMode

        class FakePolicy:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                self.obs_version = "v9_all_deck"
                self.used_ema = True
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, snapshot: dict[str, Any], mask: dict[str, Any], **_kw: Any):
                action = None
                if snapshot.get("phase") == "blind_select" and mask.get("can_select_blind"):
                    action = ["SelectBlind"]
                elif snapshot.get("phase") == "shop" and mask.get("can_next_round"):
                    action = ["NextRound"]
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[],
                    p_win=0.5,
                )

        return FakePolicy

    def test_unsupported_phase_does_not_exit_agent(self) -> None:
        import importlib.util as _ilu

        spec = _ilu.spec_from_file_location(
            "test_balatrobot_adapter_helpers",
            REPO / "tests" / "unit" / "test_balatrobot_adapter.py",
        )
        assert spec is not None and spec.loader is not None
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cli = _load_cli_module()
        states = [
            {"state": "TOTALLY_UNKNOWN_PHASE_XYZ"},
            mod._base_gamestate(state="BLIND_SELECT", blinds=mod._blinds(small_status="SELECT")),
        ]
        idx = {"i": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                i = min(idx["i"], len(states) - 1)
                idx["i"] += 1
                return copy.deepcopy(states[i])
            return {"ok": True}

        server = mod.MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "boundary.jsonl"
            import balatro_fsd.strategy.rl_policy  # noqa: F401 - ensure submodule attribute for mock.patch

            with mock.patch(
                "balatro_fsd.strategy.rl_policy.TokenTransformerPolicy",
                self._fake_policy_cls(),
            ):
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    code = cli.run_agent(
                        [
                            "--checkpoint",
                            "dummy.pt",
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
                            "--log-jsonl",
                            str(log_path),
                        ]
                    )
            self.assertEqual(code, 0)
            lines = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertTrue(
                any(line.get("wait") == "unsupported_gamestate_phase" for line in lines),
                lines,
            )

    def test_repeated_refusal_and_exhaustion_apply_backoff(self) -> None:
        import importlib.util as _ilu

        spec = _ilu.spec_from_file_location(
            "test_balatrobot_adapter_helpers2",
            REPO / "tests" / "unit" / "test_balatrobot_adapter.py",
        )
        assert spec is not None and spec.loader is not None
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cli = _load_cli_module()
        gs = mod._base_gamestate(state="BLIND_SELECT", blinds=mod._blinds(small_status="SELECT"))

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(gs)
            raise mod._MockRPCError(-32002, "refused", "INVALID_STATE")

        server = mod.MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        sleeps: list[float] = []
        real_sleep = time.sleep

        def fake_sleep(seconds: float) -> None:
            sleeps.append(float(seconds))

        import balatro_fsd.strategy.rl_policy  # noqa: F401 - ensure submodule attribute for mock.patch

        with (
            mock.patch(
                "balatro_fsd.strategy.rl_policy.TokenTransformerPolicy",
                self._fake_policy_cls(),
            ),
            mock.patch.object(cli.time, "sleep", side_effect=fake_sleep),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            code = cli.run_agent(
                [
                    "--checkpoint",
                    "dummy.pt",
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
                ]
            )
        self.assertEqual(code, 0)
        self.assertTrue(any(s >= cli.REFUSAL_BACKOFF_BASE_S for s in sleeps), sleeps)
        self.assertTrue(any(s >= cli.IDLE_BACKOFF_MIN_S for s in sleeps), sleeps)


class WindowsBoundaryStaticTest(unittest.TestCase):
    def test_ps1_release_and_native_boundary_static_contracts(self) -> None:
        from tests.unit.test_win11_live_autolaunch import (
            _assert_ps_delimiters_balanced,
            _extract_ps_function,
        )

        path = REPO / "scripts" / "win11" / "sync_and_launch_live.ps1"
        text = path.read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(text)
        tag_fn = _extract_ps_function(text, "Test-SafeReleaseTag")
        asset_fn = _extract_ps_function(text, "Test-SafeAssetName")
        root_fn = _extract_ps_function(text, "Test-PathUnderRoot")
        self.assertIn("StartsWith(\"-\")", tag_fn)
        self.assertIn("Contains(\"..\")", tag_fn)
        self.assertIn("StartsWith(\"-\")", asset_fn)
        self.assertIn("Contains(\"..\")", asset_fn)
        self.assertIn("GetFullPath", root_fn)
        self.assertIn("StartsWith", root_fn)
        release_fn = _extract_ps_function(text, "Get-LatestReleasePlan")
        self.assertIn("Invoke-RestMethod", release_fn)
        self.assertIn("Get-GitHubRepoSlug", release_fn)
        self.assertIn("releases/latest", release_fn)
        self.assertIn("Test-SafeGitHubApiUrl", release_fn)
        self.assertIn("Test-SafeReleaseTag", release_fn)
        self.assertIn("Test-SafeAssetName", release_fn)
        self.assertIn("digest", release_fn.lower())
        self.assertIn("size", release_fn.lower())
        sync_fn = _extract_ps_function(text, "Sync-ReleaseCheckpoint")
        self.assertIn("Invoke-GitHubReleaseAssetDownload", sync_fn)
        self.assertIn("Test-PathUnderRoot", sync_fn)
        self.assertIn("Test-CheckpointFile", sync_fn)
        self.assertIn("Get-FileHash", _extract_ps_function(text, "Test-CheckpointFile"))
        decision_fn = _extract_ps_function(text, "Get-NativeRebuildDecision")
        self.assertIn("git-unavailable-native-missing", decision_fn)
        rebuild_fn = _extract_ps_function(text, "Invoke-ConditionalNativeRebuild")
        self.assertIn("$tmpNative = $Decision.NativePath + \".tmp.\" + $PID", rebuild_fn)
        self.assertIn("Move-Item -LiteralPath $tmpNative -Destination $Decision.NativePath -Force", rebuild_fn)
        self.assertNotIn("Copy-Item -LiteralPath $builtDll -Destination $Decision.NativePath -Force", rebuild_fn)
        self.assertIn("_native.pyd is missing", rebuild_fn)
        quote_fn = _extract_ps_function(text, "Quote-ProcessArgument")
        self.assertIn("\\r\\n", quote_fn)
        self.assertIn("Unsafe control character", quote_fn)
        install_text = (REPO / "scripts" / "win11" / "install_hud_mod.ps1").read_text(
            encoding="utf-8"
        )
        _assert_ps_delimiters_balanced(install_text)
        self.assertIn("Copy-Item -LiteralPath $ConfigPath -Destination $BackupPath -Force", install_text)
        self.assertIn("corrupt", install_text.lower())
        self.assertIn("throw", install_text.lower())
        self.assertNotIn("Remove-Item -LiteralPath $ConfigPath", install_text)

    def test_bootstrap_invalid_release_schema_raises_value_error(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "bootstrap_win11_boundary",
            REPO / "scripts" / "win11" / "bootstrap_win11.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        for bad_release in (
            None,
            [],
            "release",
            {"assets": None},
            {"assets": "not-list"},
            {"assets": [None]},
            {"assets": [{"name": 123}]},
            {"assets": [{"name": "x.pt", "size": "big"}]},
        ):
            with self.assertRaises(ValueError, msg=repr(bad_release)):
                mod.select_checkpoint_asset(bad_release)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mod.select_checkpoint_asset({"assets": [{"name": "safe.pt"}]}, "../evil.pt")
        with self.assertRaises(ValueError):
            mod.extract_expected_sha256(
                {"assets": "bad", "body": "x"},
                "safe.pt",
            )
        with self.assertRaises(ValueError):
            mod.fetch_release_json(
                ".",
                tag="-oops",
                runner=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("runner")),
                which=lambda _n: "/fake/gh",
            )

        class _Result:
            def __init__(self, out: str) -> None:
                self.returncode = 0
                self.stdout = out

        with self.assertRaises(ValueError):
            mod.fetch_release_json(
                ".",
                runner=lambda *_a, **_kw: _Result("[]"),
                which=lambda _n: "/fake/gh",
            )
        with self.assertRaises(ValueError):
            mod.fetch_release_json(
                ".",
                runner=lambda *_a, **_kw: _Result(json.dumps({"assets": "bad"})),
                which=lambda _n: "/fake/gh",
            )


class LuaBoundaryHardeningTest(unittest.TestCase):
    def _load_lua_helpers(self):
        from tests.unit.test_win11_live_autolaunch import (
            CONFIG_PATH,
            HUD_LOG_PATH,
            MOD_DIR,
            REPO_A,
            LuaRuntime,
            _lua_static_syntax_check,
            _run_hud_lua,
        )

        return {
            "CONFIG_PATH": CONFIG_PATH,
            "HUD_LOG_PATH": HUD_LOG_PATH,
            "MOD_DIR": MOD_DIR,
            "REPO_A": REPO_A,
            "LuaRuntime": LuaRuntime,
            "static": _lua_static_syntax_check,
            "run": _run_hud_lua,
        }

    def _logs_from_globals(self, lua: Any, path: str) -> str:
        logs_table = lua.globals().MOCK_LOGS
        if logs_table[path] is None:
            return ""
        entries = logs_table[path]
        return "".join(str(entries[i]) for i in range(1, len(entries) + 1))

    def test_lua_syntax_and_parser_size_cap_static(self) -> None:
        helpers = self._load_lua_helpers()
        source = (REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua").read_text(
            encoding="utf-8"
        )
        helpers["static"](source)
        self.assertIn("HUD.MAX_JSON_BYTES", source)
        self.assertIn("is_complete_json_object", source)
        self.assertIn("finite_number", source)
        self.assertIn("is_safe_win_arg", source)
        self.assertIn("updated_at <= 0", source)
        self.assertIn("read(HUD.MAX_JSON_BYTES + 1)", source)

    def test_lua_malformed_config_rejected_and_unsafe_paths_blocked(self) -> None:
        helpers = self._load_lua_helpers()
        if helpers["LuaRuntime"] is None:
            return
        cfg = json.dumps(
            {
                "repo_dir": helpers["REPO_A"],
                "auto_launch": True,
                "pythonw_exe": "pythonw.exe",
                "checkpoint": "ckpt.pt",
            }
        )
        for bad_config in (
            '{"auto_launch":true',
            '[]',
            '{"auto_launch":true}garbage',
            '{"auto_launch":}',
        ):
            res = helpers["run"](
                env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
                files={helpers["CONFIG_PATH"]: bad_config},
                windows=True,
            )
            call = res["lua"].eval(
                "function() return BalatroFSD_HUD.launch_agent(false) end"
            )
            call()
            launches = res["lua"].globals().MOCK_LAUNCHES
            self.assertEqual(len(launches), 0, bad_config)
            log = self._logs_from_globals(res["lua"], helpers["HUD_LOG_PATH"])
            self.assertIn("missing or invalid", log, bad_config)

        unsafe_cfg = json.dumps(
            {
                "repo_dir": helpers["REPO_A"] + "\ncalc.exe",
                "auto_launch": True,
                "pythonw_exe": "pythonw.exe",
                "checkpoint": "ckpt.pt",
            }
        )
        res2 = helpers["run"](
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={helpers["CONFIG_PATH"]: unsafe_cfg},
            windows=True,
        )
        call2 = res2["lua"].eval(
            "function() return BalatroFSD_HUD.launch_agent(false) end"
        )
        call2()
        self.assertEqual(len(res2["lua"].globals().MOCK_LAUNCHES), 0)
        log2 = self._logs_from_globals(res2["lua"], helpers["HUD_LOG_PATH"])
        self.assertIn("unsafe", log2.lower())

    def test_lua_state_missing_updated_at_stale_and_numeric_finite_clamp(self) -> None:
        helpers = self._load_lua_helpers()
        if helpers["LuaRuntime"] is None:
            return
        cfg = json.dumps({"repo_dir": helpers["REPO_A"], "auto_launch": False})
        now = int(time.time())
        state_path = helpers["MOD_DIR"] + r"\fsd_hud_state.json"
        valid_state = json.dumps(
            {
                "status": "RUNNING",
                "updated_at": now,
                "p_win": 0.5,
                "ante": 3,
                "round": 2,
                "step": 4,
            }
        )
        res = helpers["run"](
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={helpers["CONFIG_PATH"]: cfg, state_path: valid_state},
            windows=True,
        )
        res["lua"].execute(
            "BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._poll_state_file()"
        )
        state = res["lua"].globals().BalatroFSD_HUD.state
        self.assertEqual(state.status, "RUNNING")
        self.assertAlmostEqual(float(state.p_win), 0.5)

        # Missing updated_at -> stale/DISCONNECTED.
        missing_state = json.dumps({"status": "RUNNING", "p_win": 0.5})
        res2 = helpers["run"](
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={helpers["CONFIG_PATH"]: cfg, state_path: missing_state},
            windows=True,
        )
        res2["lua"].execute(
            "BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._poll_state_file()"
        )
        self.assertEqual(res2["lua"].globals().BalatroFSD_HUD.state.status, "DISCONNECTED")

        # Non-finite/extreme numbers ignored/clamped.
        wild_state = json.dumps(
            {
                "status": "RUNNING",
                "updated_at": now,
                "p_win": 99,
                "ante": 999999,
                "round": -5,
                "step": 1e30,
            }
        )
        res3 = helpers["run"](
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={helpers["CONFIG_PATH"]: cfg, state_path: wild_state},
            windows=True,
        )
        res3["lua"].execute(
            "BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._poll_state_file()"
        )
        st3 = res3["lua"].globals().BalatroFSD_HUD.state
        self.assertAlmostEqual(float(st3.p_win), 1.0)
        self.assertLessEqual(float(st3.ante), 1000)
        self.assertGreaterEqual(float(st3.round), 0)

        # Malformed state JSON must not retain a stale badge (DISCONNECTED);
        # huge file still returns nil.
        res4 = helpers["run"](
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={
                helpers["CONFIG_PATH"]: cfg,
                state_path: valid_state,
            },
            windows=True,
        )
        res4["lua"].execute(
            "BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._poll_state_file()"
        )
        res4["lua"].globals().MOCK_FILES[state_path] = '{"status":"RUNNING"'
        res4["lua"].execute(
            "BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._poll_state_file()"
        )
        self.assertEqual(
            res4["lua"].globals().BalatroFSD_HUD.state.status, "DISCONNECTED"
        )
        res4["lua"].globals().MOCK_FILES[state_path] = "{" + '"x":"' + ("a" * 200000) + '"}'
        parsed_fn = res4["lua"].eval(
            "function() return BalatroFSD_HUD._read_json_file('fsd_hud_state.json') end"
        )
        self.assertIsNone(parsed_fn())


if __name__ == "__main__":
    unittest.main()
