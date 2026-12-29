"""Real-pipe E2E integration tests for Python <-> TCP <-> Lua companion contracts.

Runs completely offline without Balatro/Steam by combining:
  * Real ``scripts/run_balatrobot_agent.py`` agent loop, ``_push_hud_state_or_disk``,
    ``BridgeHealthMachine``, ``SingleInstanceLock`` (``fsd_agent.lock``), and
    ``OverlapPimcScheduler``.
  * Real ``LiveStateSource`` + ``PlayerViewStreamReceiver`` bound on ``127.0.0.1:0``.
  * An in-memory fake BalatroBot HTTP JSON-RPC 2.0 server on ``127.0.0.1:0`` with
    state transitions ``BLIND_SELECT -> SELECTING_HAND -> ROUND_EVAL -> SHOP ->
    BLIND_SELECT`` and a ``shutdown_rpc()`` hook for RPC-only failure simulation.
  * A real localhost TCP NDJSON client socket exchanging actual frames matching
    ``mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua`` and verifying the exact
    message-type, JSON-key, ``_G.BALATRO_FSD_BUS``, and ``fsd_hud_state.json``
    disk-fallback contracts of ``BalatroFSD_Exporter.lua`` / ``BalatroFSD_HUD.lua``.

If ``luajit`` or ``lua`` is installed on PATH, this test suite notes it; on hosts
without either binary (zero skipped tests), the real TCP NDJSON pipe and static
Lua contract checks still execute in full.
"""

from __future__ import annotations

import contextlib
import copy
import http.server
import io
import json
import shutil
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from balatro_fsd.bridge.companion_stream import (
    MSG_CONFIRM_ACK,
    MSG_HUD_STATE,
    MSG_UPDATE_STATUS,
    OUTBOUND_MESSAGE_TYPES,
)
from balatro_fsd.bridge.live_state_source import LiveStateSource
from balatro_fsd.bridge.protocol import PLAYER_VIEW_FORMAT, SCHEMA_VERSION
from balatro_fsd.schema import ActionDecision, OperationMode

REPO = Path(__file__).resolve().parents[2]
EXPORTER_LUA = REPO / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua"
HUD_LUA = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
PLAYER_VIEW_FIXTURE = REPO / "tests" / "fixtures" / "player_view" / "player_view_shop.json"
_BASE_PLAYER_VIEW = json.loads(PLAYER_VIEW_FIXTURE.read_text(encoding="utf-8"))
LUA_BIN = shutil.which("luajit") or shutil.which("lua")


def _load_cli_module() -> Any:
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore[import-not-found]

    return cli


def _make_player_view(
    *,
    phase: str,
    raw_state: str,
    ante: int = 1,
    round_num: int = 1,
    hands_left: int = 4,
    discards_left: int = 3,
    dollars: int = 4,
    chips: int = 0,
    blind_chips: int = 300,
    frame_id: int = 1,
    board_fp: str = "bf_1",
    ui_fp: str = "uf_1",
    phase_ready: bool = True,
    anim_idle: bool = True,
    round_eval_ready: bool = True,
) -> dict[str, Any]:
    """Build a valid ``jackdaw.player_view/1`` payload from the canonical fixture."""
    view = copy.deepcopy(_BASE_PLAYER_VIEW)
    hand_cards: list[dict[str, Any]] = []
    if phase == "selecting_hand":
        hand_cards = [
            {
                "id": 1,
                "key": "c_base",
                "rank": "Ace",
                "suit": "Spades",
                "front": "S_A",
                "edition": None,
                "seal": None,
                "debuff": False,
                "face_down": False,
                "forced": False,
                "shaking": False,
                "sell_cost": 0,
                "sellable": False,
                "cost": 0,
                "shape": None,
                "stickers": {
                    "eternal": False,
                    "perish_tally": None,
                    "perishable": False,
                    "pinned": False,
                    "rental": False,
                },
                "ability": {
                    "bonus": 0,
                    "d_size": 0,
                    "extra": None,
                    "extra_value": 0,
                    "forced_selection": None,
                    "h_dollars": 0,
                    "h_mult": 0,
                    "h_size": 0,
                    "h_x_mult": 0,
                    "hands_played_at_create": 0,
                    "mult": 0,
                    "p_dollars": 0,
                    "perma_bonus": 0,
                    "t_chips": 0,
                    "t_mult": 0,
                    "x_mult": 0,
                },
            },
            {
                "id": 2,
                "key": "c_base",
                "rank": "King",
                "suit": "Hearts",
                "front": "H_K",
                "edition": None,
                "seal": None,
                "debuff": False,
                "face_down": False,
                "forced": False,
                "shaking": False,
                "sell_cost": 0,
                "sellable": False,
                "cost": 0,
                "shape": None,
                "stickers": {
                    "eternal": False,
                    "perish_tally": None,
                    "perishable": False,
                    "pinned": False,
                    "rental": False,
                },
                "ability": {
                    "bonus": 0,
                    "d_size": 0,
                    "extra": None,
                    "extra_value": 0,
                    "forced_selection": None,
                    "h_dollars": 0,
                    "h_mult": 0,
                    "h_size": 0,
                    "h_x_mult": 0,
                    "hands_played_at_create": 0,
                    "mult": 0,
                    "p_dollars": 0,
                    "perma_bonus": 0,
                    "t_chips": 0,
                    "t_mult": 0,
                    "x_mult": 0,
                },
            },
        ]
    view["format"] = PLAYER_VIEW_FORMAT
    view["phase"] = phase
    view["state"] = raw_state
    view["round_eval_ready"] = round_eval_ready
    view["hand"] = hand_cards
    view["game"]["ante"] = ante
    view["game"]["round"] = round_num
    view["game"]["dollars"] = dollars
    view["game"]["chips"] = chips
    view["current_round"]["hands_left"] = hands_left
    view["current_round"]["discards_left"] = discards_left
    view["current_round"]["cash_out"] = 5 if phase == "round_eval" else 0
    if phase == "selecting_hand":
        view["blind"] = {
            "key": "bl_small",
            "name": "Small Blind",
            "chips": blind_chips,
            "mult": 1,
            "dollars": 3,
            "disabled": False,
            "boss": False,
            "eye_hands": [],
            "mouth_hand": None,
        }
    else:
        view["blind"] = None
    view["blinds"]["Small"]["chips"] = blind_chips
    view["blinds"]["Small"]["state"] = "Select" if phase == "blind_select" else "Upcoming"
    if phase != "shop":
        view["shop"] = None
    view["fsd_meta"] = {
        "frame_id": frame_id,
        "board_fingerprint": board_fp,
        "state_fingerprint": board_fp,
        "ui_fingerprint": ui_fp,
        "phase_ready": phase_ready,
        "anim_idle": anim_idle,
        "round_eval_ready": round_eval_ready,
        "hand_cards_n": len(hand_cards),
        "terminal_state": False,
    }
    return view


def _gamestate_from_phase(
    *,
    raw_state: str,
    ante: int = 1,
    round_num: int = 1,
    hands_left: int = 4,
    discards_left: int = 3,
    dollars: int = 4,
    chips: int = 0,
    blind_chips: int = 300,
) -> dict[str, Any]:
    hand_cards: list[dict[str, Any]] = []
    if raw_state == "SELECTING_HAND":
        hand_cards = [
            {"id": 1, "value": {"rank": "A", "suit": "S"}, "label": "Ace of Spades"},
            {"id": 2, "value": {"rank": "K", "suit": "H"}, "label": "King of Hearts"},
        ]
    return {
        "state": raw_state,
        "ante_num": ante,
        "round_num": round_num,
        "dollars": dollars,
        "chips": chips,
        "round": {
            "hands_left": hands_left,
            "discards_left": discards_left,
            "chips": chips,
        },
        "blinds": {
            "small": {"name": "Small Blind", "status": "SELECT", "score": blind_chips},
            "big": {"name": "Big Blind", "status": "UPCOMING", "score": 450},
            "boss": {"name": "The Hook", "status": "UPCOMING", "score": 600},
        },
        "hand": {"cards": hand_cards, "count": len(hand_cards)},
        "jokers": {"cards": [], "count": 0},
        "consumeables": {"cards": [], "count": 0},
        "shop": {"cards": [], "count": 0},
        "waitingForAction": True,
    }


class _FakeBalatroBotServer:
    """In-memory fake BalatroBot HTTP JSON-RPC 2.0 server with state machine."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.raw_state = "BLIND_SELECT"
        self.ante = 1
        self.round_num = 1
        self.hands_left = 4
        self.discards_left = 3
        self.dollars = 4
        self.chips = 0
        self.blind_chips = 300
        self.frame_id = 1
        self.rpc_calls: list[dict[str, Any]] = []
        self.on_transition: Any = None
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port = 0
        self._rpc_shutdown = False

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def phase_name(self) -> str:
        return {
            "BLIND_SELECT": "blind_select",
            "SELECTING_HAND": "selecting_hand",
            "ROUND_EVAL": "round_eval",
            "SHOP": "shop",
            "MENU": "menu",
        }.get(self.raw_state, "selecting_hand")

    def snapshot_player_view(
        self,
        *,
        phase_ready: bool = True,
        anim_idle: bool = True,
        round_eval_ready: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            fid = self.frame_id
            bfp = f"bf_{fid}_{self.raw_state}_{self.round_num}"
            ufp = f"uf_{fid}_{self.raw_state}"
            return _make_player_view(
                phase=self.phase_name(),
                raw_state=self.raw_state,
                ante=self.ante,
                round_num=self.round_num,
                hands_left=self.hands_left,
                discards_left=self.discards_left,
                dollars=self.dollars,
                chips=self.chips,
                blind_chips=self.blind_chips,
                frame_id=fid,
                board_fp=bfp,
                ui_fp=ufp,
                phase_ready=phase_ready,
                anim_idle=anim_idle,
                round_eval_ready=round_eval_ready,
            )

    def snapshot_gamestate(self) -> dict[str, Any]:
        with self._lock:
            return _gamestate_from_phase(
                raw_state=self.raw_state,
                ante=self.ante,
                round_num=self.round_num,
                hands_left=self.hands_left,
                discards_left=self.discards_left,
                dollars=self.dollars,
                chips=self.chips,
                blind_chips=self.blind_chips,
            )

    def _handle_rpc(self, method: str, params: dict[str, Any]) -> tuple[Any, dict[str, Any] | None]:
        transitioned = False
        error: dict[str, Any] | None = None
        result: Any = {"ok": True}
        with self._lock:
            if method == "health":
                result = {"status": "ok"}
            elif method == "gamestate":
                result = _gamestate_from_phase(
                    raw_state=self.raw_state,
                    ante=self.ante,
                    round_num=self.round_num,
                    hands_left=self.hands_left,
                    discards_left=self.discards_left,
                    dollars=self.dollars,
                    chips=self.chips,
                    blind_chips=self.blind_chips,
                )
            elif method == "select":
                if self.raw_state == "BLIND_SELECT":
                    self.raw_state = "SELECTING_HAND"
                    self.chips = 0
                    self.hands_left = 4
                    self.discards_left = 3
                    self.frame_id += 1
                    transitioned = True
                else:
                    error = {
                        "code": -32002,
                        "message": f"invalid state {self.raw_state} for select",
                    }
            elif method == "play":
                if self.raw_state == "SELECTING_HAND":
                    self.chips = self.blind_chips
                    self.hands_left = max(0, self.hands_left - 1)
                    self.raw_state = "ROUND_EVAL"
                    self.frame_id += 1
                    transitioned = True
                else:
                    error = {
                        "code": -32002,
                        "message": f"invalid state {self.raw_state} for play",
                    }
            elif method == "discard":
                if self.raw_state == "SELECTING_HAND":
                    self.discards_left = max(0, self.discards_left - 1)
                    self.frame_id += 1
                    transitioned = True
                else:
                    error = {
                        "code": -32002,
                        "message": f"invalid state {self.raw_state} for discard",
                    }
            elif method == "cash_out":
                if self.raw_state == "ROUND_EVAL":
                    self.dollars += 5
                    self.raw_state = "SHOP"
                    self.frame_id += 1
                    transitioned = True
                else:
                    error = {
                        "code": -32002,
                        "message": f"invalid state {self.raw_state} for cash_out",
                    }
            elif method == "buy":
                if self.raw_state == "SHOP":
                    self.dollars = max(0, self.dollars - 2)
                    self.frame_id += 1
                    transitioned = True
                else:
                    error = {
                        "code": -32002,
                        "message": f"invalid state {self.raw_state} for buy",
                    }
            elif method == "next_round":
                if self.raw_state == "SHOP":
                    self.round_num += 1
                    self.raw_state = "BLIND_SELECT"
                    self.chips = 0
                    self.frame_id += 1
                    transitioned = True
                else:
                    error = {
                        "code": -32002,
                        "message": f"invalid state {self.raw_state} for next_round",
                    }
            elif method == "menu":
                self.raw_state = "MENU"
                self.frame_id += 1
                transitioned = True
            elif method == "start":
                self.raw_state = "BLIND_SELECT"
                self.ante = 1
                self.round_num = 1
                self.frame_id += 1
                transitioned = True
            else:
                error = {"code": -32601, "message": f"unknown method {method}"}
            self.rpc_calls.append(
                {
                    "method": method,
                    "params": copy.deepcopy(params),
                    "error": copy.deepcopy(error),
                    "state_after": self.raw_state,
                }
            )
        if transitioned and callable(self.on_transition):
            self.on_transition(self.snapshot_player_view())
        return result, error

    def start(self) -> None:
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8"))
                except Exception:
                    req = {}
                method = str(req.get("method") or "")
                params = req.get("params") if isinstance(req.get("params"), dict) else {}
                req_id = req.get("id", 1)
                result, error = outer._handle_rpc(method, params)
                if error is not None:
                    resp: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "error": error}
                else:
                    resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
                body = json.dumps(resp, separators=(",", ":")).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        server.daemon_threads = True
        self._server = server
        self.port = int(server.server_address[1])
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def shutdown_rpc(self) -> None:
        """Close the HTTP RPC listener to simulate RPC-only failure."""
        if self._rpc_shutdown:
            return
        self._rpc_shutdown = True
        server = self._server
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def stop(self) -> None:
        self.shutdown_rpc()


class _RealTcpExporterClient:
    """Real localhost TCP NDJSON client mimicking ``BalatroFSD_Exporter.lua``."""

    def __init__(self, port: int) -> None:
        self.port = int(port)
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._seq = 0
        self._stop = threading.Event()
        self._reader: threading.Thread | None = None
        self.received_envelopes: list[dict[str, Any]] = []
        self.hud_state_event = threading.Event()

    def connect(self, timeout_s: float = 2.0) -> None:
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                sock = socket.create_connection(("127.0.0.1", self.port), timeout=0.5)
                sock.settimeout(0.1)
                self._sock = sock
                self._reader = threading.Thread(target=self._read_loop, daemon=True)
                self._reader.start()
                return
            except OSError as exc:
                last_err = exc
                time.sleep(0.02)
        raise RuntimeError(f"failed to connect exporter TCP to 127.0.0.1:{self.port}: {last_err}")

    def _read_loop(self) -> None:
        buf = bytearray()
        while not self._stop.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                chunk = sock.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                line = bytes(buf[:nl]).strip()
                del buf[: nl + 1]
                if not line:
                    continue
                try:
                    env = json.loads(line.decode("utf-8"))
                except Exception:
                    continue
                if isinstance(env, dict):
                    with self._lock:
                        self.received_envelopes.append(env)
                    if env.get("type") == MSG_HUD_STATE:
                        self.hud_state_event.set()

    def send_player_view(self, view: dict[str, Any]) -> None:
        sock = self._sock
        if sock is None:
            raise RuntimeError("exporter TCP client not connected")
        meta = view.get("fsd_meta") if isinstance(view.get("fsd_meta"), dict) else {}
        with self._lock:
            self._seq += 1
            seq = self._seq
        envelope = {
            "type": "player_view",
            "seq": seq,
            "frame_id": int(meta.get("frame_id") or seq),
            "board_fingerprint": str(meta.get("board_fingerprint") or ""),
            "ui_fingerprint": str(meta.get("ui_fingerprint") or ""),
            "payload": view,
        }
        raw = (json.dumps(envelope, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            sock.sendall(raw)

    def hud_states(self) -> list[dict[str, Any]]:
        with self._lock:
            return [e for e in self.received_envelopes if e.get("type") == MSG_HUD_STATE]

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            sock = self._sock
            self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if self._reader is not None:
            self._reader.join(timeout=1.0)


class _CycleStubPolicy:
    """Minimal Public-State-Only stub policy driving one full game cycle."""

    obs_version = "v9_all_deck"
    used_ema = True

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.last_card_target_info: dict[str, Any] = {}
        self.last_reroll_guard_info: dict[str, Any] = {}
        self.last_timing_info: dict[str, float] = {"infer_ms": 0.1}
        self.calls: list[str] = []

    def _pick_action(self, snapshot: dict[str, Any], mask: dict[str, Any]) -> list[Any] | None:
        phase = str(snapshot.get("phase") or "")
        self.calls.append(phase)
        if phase == "blind_select" and mask.get("can_select_blind"):
            return ["SelectBlind"]
        if phase == "selecting_hand" and mask.get("can_play_hand"):
            return ["PlayHand", [0]]
        if phase == "round_eval":
            return ["CashOut"]
        if phase == "shop" and mask.get("can_next_round"):
            return ["NextRound"]
        return None

    def decide(
        self, snapshot: dict[str, Any], mask: dict[str, Any], **_kwargs: Any
    ) -> ActionDecision:
        action = self._pick_action(snapshot, mask)
        return ActionDecision(
            schema_version=SCHEMA_VERSION,
            mode=OperationMode.FSD,
            should_execute=action is not None,
            action=action,
            proposals=[],
            p_win=0.55,
            expected_score=150.0,
        )

    def decide_with_pimc_candidates(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        **_kwargs: Any,
    ) -> tuple[ActionDecision, list[Any]]:
        decision = self.decide(snapshot, mask)
        candidates = [
            SimpleNamespace(action_type=0, entity_slot=0, card_mask=1, target_mask=0),
            SimpleNamespace(action_type=0, entity_slot=0, card_mask=2, target_mask=0),
        ]
        return decision, candidates


class _FakeCancelHandle:
    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return self._cancelled

    def reset(self) -> None:
        self._cancelled = False


class _FakeAnytimePimcSession:
    """Fast deterministic fake Worker-1 AnytimePimcSession for overlap testing."""

    init_calls = 0
    step_calls = 0

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        type(self).init_calls += 1

    def start_or_run_chunks(
        self,
        obs_payload: Any,
        legal_mask: Any,
        chunk_size: int = 1,
        cancel_handle: Any = None,
        *_args: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        del obs_payload, legal_mask, chunk_size, cancel_handle
        type(self).step_calls += 1
        return {
            "best_index": 0,
            "best_action": ["PlayHand", [0]],
            "scores": [0.72, 0.55],
            "chunks_done": 1,
            "rollouts": 4,
            "done": True,
            "early_stopped": True,
        }

    def close(self) -> None:
        return


def _make_port_capturing_source_cls(
    port_ready: threading.Event, holder: dict[str, Any]
) -> type[LiveStateSource]:
    class _PortCapturingLiveStateSource(LiveStateSource):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            holder["source"] = self
            holder["port"] = int(self.receiver_port or 0)
            if holder["port"] > 0:
                port_ready.set()

    return _PortCapturingLiveStateSource


def _inject_stub_policy(stack: contextlib.ExitStack, policy: Any) -> None:
    fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
    fake_policy_module.TokenTransformerPolicy = lambda *_a, **_k: policy  # type: ignore[attr-defined]
    stack.enter_context(
        mock.patch.dict(
            sys.modules,
            {"balatro_fsd.strategy.rl_policy": fake_policy_module},
        )
    )


def _wait_for_port_ready(
    port_ready: threading.Event,
    thread: threading.Thread,
    out: dict[str, Any],
    timeout_s: float = 3.0,
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if port_ready.wait(timeout=0.05):
            return True
        if not thread.is_alive():
            return False
    return port_ready.is_set()


def _run_agent_thread(
    cli: Any,
    argv: list[str],
    *,
    patch_fn: Any = None,
) -> tuple[threading.Thread, dict[str, Any]]:
    out: dict[str, Any] = {"code": None, "stdout": "", "stderr": "", "exc": None}

    def _target() -> None:
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        try:
            with contextlib.ExitStack() as stack:
                stack.enter_context(contextlib.redirect_stdout(stdout_buf))
                stack.enter_context(contextlib.redirect_stderr(stderr_buf))
                if patch_fn is not None:
                    patch_fn(stack, cli)
                out["code"] = cli.run_agent(argv)
        except Exception as exc:  # noqa: BLE001
            out["exc"] = exc
        finally:
            out["stdout"] = stdout_buf.getvalue()
            out["stderr"] = stderr_buf.getvalue()

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    return t, out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


class TestLivePipeE2E(unittest.TestCase):
    """Real-pipe E2E integration tests (Python <-> TCP <-> fake RPC + Lua contracts)."""

    def test_00_lua_mod_duplex_and_disk_fallback_contracts(self) -> None:
        """Verify Exporter & HUD Lua files expose the exact TCP bus & disk contracts."""
        exporter_src = EXPORTER_LUA.read_text(encoding="utf-8")
        hud_src = HUD_LUA.read_text(encoding="utf-8")

        self.assertIn(f'"{PLAYER_VIEW_FORMAT}"', exporter_src)
        self.assertIn('"_G.BALATRO_FSD_BUS"'.strip('"'), exporter_src)
        self.assertIn('"_G.BALATRO_FSD_BUS"'.strip('"'), hud_src)
        self.assertIn('MAX_RECV_BUFFER_BYTES', exporter_src)
        for msg_type in (MSG_HUD_STATE, MSG_CONFIRM_ACK, MSG_UPDATE_STATUS):
            self.assertIn(msg_type, OUTBOUND_MESSAGE_TYPES)
            self.assertIn(f'"{msg_type}"', exporter_src)
        self.assertIn('HUD.STATE_FILE = "fsd_hud_state.json"', hud_src)
        self.assertIn('status = "DISCONNECTED"', hud_src)
        self.assertIn("updated_at", hud_src)
        self.assertIn("board_fingerprint", hud_src)
        self.assertIn("ui_fingerprint", hud_src)
        self.assertIn("frame_id", hud_src)
        # Note runtime mode transparently without skipping.
        self.assertTrue(EXPORTER_LUA.exists() and HUD_LUA.exists())

    def test_01_full_one_cycle_e2e(self) -> None:
        """Full 1-cycle E2E: blind_select -> hand -> round_eval -> shop -> blind_select."""
        cli = _load_cli_module()
        rpc = _FakeBalatroBotServer()
        rpc.start()
        port_ready = threading.Event()
        holder: dict[str, Any] = {}
        exporter: _RealTcpExporterClient | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                hud_dir = tmp_path / "hud"
                jsonl_path = tmp_path / "live.jsonl"
                lock_path = tmp_path / "fsd_agent.lock"
                policy = _CycleStubPolicy()

                def _patch(stack: contextlib.ExitStack, mod: Any) -> None:
                    _inject_stub_policy(stack, policy)
                    stack.enter_context(
                        mock.patch.object(
                            mod,
                            "LiveStateSource",
                            _make_port_capturing_source_cls(port_ready, holder),
                        )
                    )

                argv = [
                    "--checkpoint",
                    "dummy.pt",
                    "--url",
                    rpc.url,
                    "--device",
                    "cpu",
                    "--state-source",
                    "exporter",
                    "--exporter-host",
                    "127.0.0.1",
                    "--exporter-port",
                    "0",
                    "--no-exporter-fallback-balatrobot",
                    "--exporter-receive-timeout-s",
                    "0.1",
                    "--mode",
                    "auto",
                    "--max-steps",
                    "4",
                    "--delay-ms",
                    "0",
                    "--hud-dir",
                    str(hud_dir),
                    "--log-jsonl",
                    str(jsonl_path),
                    "--single-instance-lock",
                    str(lock_path),
                ]
                t, out = _run_agent_thread(cli, argv, patch_fn=_patch)
                self.assertTrue(
                    _wait_for_port_ready(port_ready, t, out),
                    f"receiver did not bind: {out['stdout']}{out['stderr']} exc={out['exc']!r}",
                )
                exporter = _RealTcpExporterClient(holder["port"])
                exporter.connect()
                rpc.on_transition = exporter.send_player_view
                exporter.send_player_view(rpc.snapshot_player_view())

                t.join(timeout=6.0)
                self.assertFalse(t.is_alive(), "agent did not complete 1 cycle within 6s")
                self.assertIsNone(out["exc"], repr(out["exc"]))
                combined = out["stdout"] + out["stderr"]
                self.assertEqual(out["code"], 0, combined)
                self.assertNotIn("ACTION_DEADLOCK", combined)
                self.assertNotIn("-32002", combined)

                methods = [c["method"] for c in rpc.rpc_calls if c["method"] != "health"]
                self.assertEqual(
                    methods,
                    ["select", "play", "cash_out", "next_round"],
                    f"calls={rpc.rpc_calls}",
                )
                self.assertEqual(rpc.raw_state, "BLIND_SELECT")
                for call in rpc.rpc_calls:
                    self.assertIsNone(call["error"], f"RPC rejected: {call}")

                rows = _read_jsonl(jsonl_path)
                steps = [
                    int(r["step"])
                    for r in rows
                    if "step" in r and r.get("action") is not None
                ]
                self.assertGreaterEqual(len(steps), 4, f"expected >=4 action rows, got {rows}")
                self.assertEqual(steps, sorted(steps))
                self.assertGreater(steps[-1], steps[0])
                self.assertFalse(lock_path.exists(), "lock must be removed after clean exit")
        finally:
            if exporter is not None:
                exporter.close()
            rpc.stop()

    def test_02_hud_real_delivery_and_disk_fallback(self) -> None:
        """LIVE-1 regression guard: real TCP hud_state + fsd_hud_state.json disk fallback."""
        cli = _load_cli_module()
        rpc = _FakeBalatroBotServer()
        rpc.start()
        port_ready = threading.Event()
        holder: dict[str, Any] = {}
        exporter: _RealTcpExporterClient | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                hud_dir = tmp_path / "hud"
                lock_path = tmp_path / "fsd_agent.lock"
                policy = _CycleStubPolicy()

                def _patch(stack: contextlib.ExitStack, mod: Any) -> None:
                    _inject_stub_policy(stack, policy)
                    stack.enter_context(
                        mock.patch.object(
                            mod,
                            "LiveStateSource",
                            _make_port_capturing_source_cls(port_ready, holder),
                        )
                    )

                argv = [
                    "--checkpoint",
                    "dummy.pt",
                    "--url",
                    rpc.url,
                    "--device",
                    "cpu",
                    "--state-source",
                    "exporter",
                    "--exporter-host",
                    "127.0.0.1",
                    "--exporter-port",
                    "0",
                    "--exporter-fallback-balatrobot",
                    "--exporter-receive-timeout-s",
                    "0.1",
                    "--mode",
                    "auto",
                    "--max-steps",
                    "3",
                    "--delay-ms",
                    "250",
                    "--hud-dir",
                    str(hud_dir),
                    "--single-instance-lock",
                    str(lock_path),
                ]
                t, out = _run_agent_thread(cli, argv, patch_fn=_patch)
                self.assertTrue(
                    _wait_for_port_ready(port_ready, t, out),
                    f"receiver did not bind: {out['stdout']}{out['stderr']} exc={out['exc']!r}",
                )
                exporter = _RealTcpExporterClient(holder["port"])
                exporter.connect()
                rpc.on_transition = exporter.send_player_view
                exporter.send_player_view(rpc.snapshot_player_view())

                # Wait for at least one real TCP hud_state envelope.
                self.assertTrue(
                    exporter.hud_state_event.wait(timeout=3.0),
                    f"no real TCP hud_state received; out={out['stdout'] + out['stderr']}",
                )
                # Poll briefly until a live step>0 payload arrives over TCP.
                live_payloads: list[dict[str, Any]] = []
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    for env in exporter.hud_states():
                        payload = env.get("payload")
                        if (
                            isinstance(payload, dict)
                            and payload.get("status") != "DISCONNECTED"
                            and int(payload.get("step") or 0) > 0
                            and payload.get("p_win") is not None
                        ):
                            live_payloads.append(payload)
                    if live_payloads:
                        break
                    time.sleep(0.02)

                self.assertTrue(
                    live_payloads,
                    f"expected live TCP hud_state (status!=DISCONNECTED, step>0, p_win!=None), "
                    f"got={[e.get('payload') for e in exporter.hud_states()]}",
                )

                # Simulate TCP drop/stall while agent runs remaining steps;
                # verify disk fallback recovers live HUD state BEFORE clean exit
                # overwrites fsd_hud_state.json with DISCONNECTED.
                hud_file = hud_dir / "fsd_hud_state.json"
                exporter.close()
                exporter = None

                disk_live: dict[str, Any] | None = None
                disk_deadline = time.monotonic() + 3.0
                while time.monotonic() < disk_deadline:
                    if hud_file.exists():
                        try:
                            cand = json.loads(hud_file.read_text(encoding="utf-8"))
                        except Exception:
                            cand = None
                        if (
                            isinstance(cand, dict)
                            and cand.get("status") != "DISCONNECTED"
                            and int(cand.get("step") or 0) > 0
                            and cand.get("p_win") is not None
                        ):
                            disk_live = cand
                            break
                    if not t.is_alive():
                        break
                    time.sleep(0.02)

                t.join(timeout=6.0)
                self.assertFalse(t.is_alive(), "agent did not exit cleanly after TCP drop")
                self.assertIsNone(out["exc"], repr(out["exc"]))
                combined = out["stdout"] + out["stderr"]
                self.assertEqual(out["code"], 0, combined)

                self.assertTrue(
                    hud_file.exists(),
                    "fsd_hud_state.json disk fallback was not written",
                )
                self.assertIsNotNone(
                    disk_live,
                    f"expected live fsd_hud_state.json disk fallback after TCP drop; "
                    f"final={hud_file.read_text(encoding='utf-8')}",
                )
        finally:
            if exporter is not None:
                exporter.close()
            rpc.stop()

    def test_03_overlap_pimc_launch_and_bypass(self) -> None:
        """LIVE-2 regression guard: 0 idle timeouts; eligible launches; ineligible bypasses fast."""
        cli = _load_cli_module()
        rpc = _FakeBalatroBotServer()
        rpc.start()
        port_ready = threading.Event()
        holder: dict[str, Any] = {}
        exporter: _RealTcpExporterClient | None = None
        _FakeAnytimePimcSession.init_calls = 0
        _FakeAnytimePimcSession.step_calls = 0
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                hud_dir = tmp_path / "hud"
                jsonl_path = tmp_path / "overlap.jsonl"
                policy = _CycleStubPolicy()

                def _patch(stack: contextlib.ExitStack, mod: Any) -> None:
                    _inject_stub_policy(stack, policy)
                    stack.enter_context(
                        mock.patch.object(
                            mod,
                            "_load_native_anytime_symbols",
                            return_value=(_FakeAnytimePimcSession, _FakeCancelHandle, None),
                        )
                    )
                    stack.enter_context(
                        mock.patch.object(
                            mod,
                            "LiveStateSource",
                            _make_port_capturing_source_cls(port_ready, holder),
                        )
                    )

                argv = [
                    "--checkpoint",
                    "dummy.pt",
                    "--url",
                    rpc.url,
                    "--device",
                    "cpu",
                    "--state-source",
                    "exporter",
                    "--exporter-host",
                    "127.0.0.1",
                    "--exporter-port",
                    "0",
                    "--no-exporter-fallback-balatrobot",
                    "--exporter-receive-timeout-s",
                    "0.1",
                    "--mode",
                    "auto",
                    "--max-steps",
                    "4",
                    "--delay-ms",
                    "0",
                    "--live-overlap-pimc",
                    "--pacing",
                    "turbo",
                    "--hud-dir",
                    str(hud_dir),
                    "--log-jsonl",
                    str(jsonl_path),
                ]
                started = time.monotonic()
                t, out = _run_agent_thread(cli, argv, patch_fn=_patch)
                self.assertTrue(
                    _wait_for_port_ready(port_ready, t, out),
                    f"receiver did not bind: {out['stdout']}{out['stderr']} exc={out['exc']!r}",
                )
                exporter = _RealTcpExporterClient(holder["port"])
                exporter.connect()
                rpc.on_transition = exporter.send_player_view
                exporter.send_player_view(rpc.snapshot_player_view())

                t.join(timeout=6.0)
                elapsed = time.monotonic() - started
                self.assertFalse(t.is_alive(), "overlap PIMC agent did not finish within 6s")
                self.assertIsNone(out["exc"], repr(out["exc"]))
                combined = out["stdout"] + out["stderr"]
                self.assertEqual(out["code"], 0, combined)
                self.assertIn("live_overlap_pimc=on", combined)
                self.assertNotIn("overlap PIMC idle timed out", combined)
                # Ineligible phases must bypass immediately without 0.6s waits.
                self.assertLess(
                    elapsed,
                    2.5,
                    f"full cycle with overlap PIMC took too long: {elapsed:.2f}s",
                )
                # Eligible phase (selecting_hand) must actually launch the session.
                self.assertGreaterEqual(
                    _FakeAnytimePimcSession.step_calls,
                    1,
                    f"expected overlap PIMC to launch on eligible phase; combined={combined}",
                )
        finally:
            if exporter is not None:
                exporter.close()
            rpc.stop()

    def test_04_rpc_only_failure_exit_and_lock_cleanup(self) -> None:
        """SM-3 guard: RPC dies while Exporter TCP lives -> exit in T_rpc_dead, lock deleted."""
        cli = _load_cli_module()
        rpc = _FakeBalatroBotServer()
        rpc.start()
        port_ready = threading.Event()
        holder: dict[str, Any] = {}
        exporter: _RealTcpExporterClient | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                hud_dir = tmp_path / "hud"
                lock_path = tmp_path / "fsd_agent.lock"
                policy = _CycleStubPolicy()

                def _patch(stack: contextlib.ExitStack, mod: Any) -> None:
                    _inject_stub_policy(stack, policy)
                    stack.enter_context(
                        mock.patch.object(
                            mod,
                            "LiveStateSource",
                            _make_port_capturing_source_cls(port_ready, holder),
                        )
                    )

                argv = [
                    "--checkpoint",
                    "dummy.pt",
                    "--url",
                    rpc.url,
                    "--device",
                    "cpu",
                    "--state-source",
                    "exporter",
                    "--exporter-host",
                    "127.0.0.1",
                    "--exporter-port",
                    "0",
                    "--no-exporter-fallback-balatrobot",
                    "--exporter-receive-timeout-s",
                    "0.1",
                    "--mode",
                    "auto",
                    "--max-steps",
                    "0",
                    "--delay-ms",
                    "20",
                    "--exit-on-disconnect",
                    "--disconnect-threshold",
                    "1",
                    "--rpc-dead-timeout-s",
                    "0.5",
                    "--game-closed-watchdog-s",
                    "10.0",
                    "--hud-dir",
                    str(hud_dir),
                    "--single-instance-lock",
                    str(lock_path),
                ]
                t, out = _run_agent_thread(cli, argv, patch_fn=_patch)
                self.assertTrue(
                    _wait_for_port_ready(port_ready, t, out),
                    f"receiver did not bind: {out['stdout']}{out['stderr']} exc={out['exc']!r}",
                )
                exporter = _RealTcpExporterClient(holder["port"])
                exporter.connect()
                # Push initial state; agent calls RPC `select`, which fails after shutdown.
                exporter.send_player_view(rpc.snapshot_player_view())
                # Wait briefly for lock file to be created and first RPC to fail cleanly.
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not lock_path.exists():
                    time.sleep(0.01)
                self.assertTrue(lock_path.exists(), "fsd_agent.lock should exist while agent runs")

                kill_at = time.monotonic()
                rpc.shutdown_rpc()

                t.join(timeout=4.0)
                exit_elapsed = time.monotonic() - kill_at
                self.assertFalse(t.is_alive(), "agent did not exit after RPC-only failure")
                self.assertIsNone(out["exc"], repr(out["exc"]))
                combined = out["stdout"] + out["stderr"]
                self.assertEqual(out["code"], 0, combined)
                self.assertLess(
                    exit_elapsed,
                    2.5,
                    f"expected exit within short T_rpc_dead window, took {exit_elapsed:.2f}s",
                )
                self.assertIn("RPC recovery timeout", combined)
                self.assertIn("rpc_ok=False", combined)
                self.assertIn("exporter_ok=True", combined)
                self.assertIn("both_unreachable=False", combined)
                self.assertNotIn("both endpoints unreachable", combined)
                self.assertFalse(lock_path.exists(), "fsd_agent.lock must be deleted on exit")
        finally:
            if exporter is not None:
                exporter.close()
            rpc.stop()


if __name__ == "__main__":
    unittest.main()
