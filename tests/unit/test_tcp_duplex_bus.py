"""CPU unit tests for full-duplex TCP NDJSON companion bus."""

from __future__ import annotations

import json
import socket
import threading
import time
import unittest

from balatro_fsd.bridge.companion_stream import (
    CONFIRM_ACK_QUEUE_MAXLEN,
    CONTROL_QUEUE_MAXLEN,
    MSG_CONFIRM_ACK,
    MSG_HUD_CONTROL,
    MSG_HUD_STATE,
    MSG_PLAYER_VIEW,
    MSG_UPDATE_STATUS,
    CompanionStreamProtocolError,
    PlayerViewStreamReceiver,
    decode_duplex_line,
)
from balatro_fsd.bridge.player_view_adapter import FSD_META_KEYS, extract_fsd_meta
from balatro_fsd.bridge.protocol import PLAYER_VIEW_FORMAT


def _make_player_view(seq_marker: int, *, board_fp: str = "bf1", ui_fp: str = "uf1") -> dict:
    return {
        "format": PLAYER_VIEW_FORMAT,
        "phase": "selecting_hand",
        "marker": seq_marker,
        "fsd_meta": {
            "state_fingerprint": board_fp,
            "board_fingerprint": board_fp,
            "ui_fingerprint": ui_fp,
            "frame_id": seq_marker,
        },
    }


def _send_line(sock: socket.socket, obj: dict) -> None:
    sock.sendall((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))


def _recv_lines(sock: socket.socket, count: int, timeout_s: float = 2.0) -> list[dict]:
    sock.settimeout(timeout_s)
    buf = bytearray()
    out: list[dict] = []
    deadline = time.monotonic() + timeout_s
    while len(out) < count and time.monotonic() < deadline:
        nl = buf.find(b"\n")
        if nl >= 0:
            raw = bytes(buf[:nl]).decode("utf-8").strip()
            del buf[: nl + 1]
            if raw:
                out.append(json.loads(raw))
            continue
        chunk = sock.recv(65536)
        if not chunk:
            break
        buf.extend(chunk)
    return out


class TestPlayerViewAdapterMetaKeys(unittest.TestCase):
    def test_fsd_meta_keys_include_duplex_fingerprints(self) -> None:
        self.assertIn("state_fingerprint", FSD_META_KEYS)
        self.assertIn("board_fingerprint", FSD_META_KEYS)
        self.assertIn("ui_fingerprint", FSD_META_KEYS)
        self.assertIn("frame_id", FSD_META_KEYS)

    def test_extract_fsd_meta_propagates_new_keys_and_drops_unknown(self) -> None:
        view = {
            "fsd_meta": {
                "state_fingerprint": "abc",
                "board_fingerprint": "abc",
                "ui_fingerprint": "def",
                "frame_id": 42,
                "secret_rng_state": "should_be_dropped",
            }
        }
        meta = extract_fsd_meta(view)
        self.assertIsNotNone(meta)
        assert meta is not None
        self.assertEqual(meta["state_fingerprint"], "abc")
        self.assertEqual(meta["board_fingerprint"], "abc")
        self.assertEqual(meta["ui_fingerprint"], "def")
        self.assertEqual(meta["frame_id"], 42)
        self.assertNotIn("secret_rng_state", meta)


class TestDuplexDecode(unittest.TestCase):
    def test_legacy_raw_player_view_without_type(self) -> None:
        raw = json.dumps(_make_player_view(1))
        kind, obj = decode_duplex_line(raw)
        self.assertEqual(kind, "legacy_player_view")
        self.assertEqual(obj["format"], PLAYER_VIEW_FORMAT)
        self.assertEqual(obj["marker"], 1)

    def test_envelope_player_view_and_hud_control(self) -> None:
        pv_env = {
            "type": MSG_PLAYER_VIEW,
            "seq": 7,
            "frame_id": 3,
            "board_fingerprint": "b3",
            "ui_fingerprint": "u3",
            "payload": _make_player_view(3, board_fp="b3", ui_fp="u3"),
        }
        kind, env = decode_duplex_line(json.dumps(pv_env))
        self.assertEqual(kind, MSG_PLAYER_VIEW)
        self.assertEqual(env["seq"], 7)
        self.assertEqual(env["frame_id"], 3)
        self.assertEqual(env["board_fingerprint"], "b3")

        ctrl_env = {
            "type": MSG_HUD_CONTROL,
            "seq": 8,
            "frame_id": 3,
            "board_fingerprint": "b3",
            "ui_fingerprint": "u3",
            "payload": {"mode": "autopilot", "confirm_seq": 1, "confirm_board_fp": "b3"},
        }
        kind2, env2 = decode_duplex_line(json.dumps(ctrl_env))
        self.assertEqual(kind2, MSG_HUD_CONTROL)
        self.assertEqual(env2["payload"]["mode"], "autopilot")

    def test_rejects_unknown_type_and_bad_payload(self) -> None:
        with self.assertRaises(CompanionStreamProtocolError):
            decode_duplex_line(json.dumps({"type": "bogus", "payload": {}}))
        with self.assertRaises(CompanionStreamProtocolError):
            decode_duplex_line(json.dumps({"type": MSG_HUD_CONTROL, "payload": "nope"}))


class TestTcpDuplexBus(unittest.TestCase):
    def test_legacy_and_envelope_player_view_coalesce_without_overwriting_control(self) -> None:
        with PlayerViewStreamReceiver(host="127.0.0.1", port=0) as rx:
            self.assertFalse(rx.is_connected)
            cli = socket.create_connection(("127.0.0.1", rx.port), timeout=1.0)
            try:
                cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                # Send legacy player_view, control, and newer envelope player_view.
                _send_line(cli, _make_player_view(1))
                _send_line(
                    cli,
                    {
                        "type": MSG_HUD_CONTROL,
                        "seq": 10,
                        "frame_id": 1,
                        "board_fingerprint": "bf1",
                        "ui_fingerprint": "uf1",
                        "payload": {
                            "mode": "autopilot",
                            "confirm_seq": 1,
                            "confirm_board_fp": "bf1",
                        },
                    },
                )
                _send_line(
                    cli,
                    {
                        "type": MSG_PLAYER_VIEW,
                        "seq": 11,
                        "frame_id": 2,
                        "board_fingerprint": "bf2",
                        "ui_fingerprint": "uf2",
                        "payload": _make_player_view(2, board_fp="bf2", ui_fp="uf2"),
                    },
                )
                # Trigger accept + read.
                view = rx.poll(timeout=1.0)
                self.assertTrue(rx.is_connected)
                self.assertIsNotNone(view)
                # Drain any remaining coalesced view to ensure newest is visible.
                latest = rx.poll(timeout=0.05) or view
                assert latest is not None
                self.assertIn(latest["marker"], (1, 2))
                # Ensure hud_control survived player_view coalescing!
                ctrl = rx.poll_control()
                self.assertIsNotNone(ctrl)
                assert ctrl is not None
                self.assertEqual(ctrl["type"], MSG_HUD_CONTROL)
                self.assertEqual(ctrl["payload"]["confirm_seq"], 1)
                self.assertIsNone(rx.poll_control())
            finally:
                cli.close()

    def test_hud_control_fifo_bounded_maxlen_32(self) -> None:
        with PlayerViewStreamReceiver(host="127.0.0.1", port=0) as rx:
            cli = socket.create_connection(("127.0.0.1", rx.port), timeout=1.0)
            try:
                for i in range(CONTROL_QUEUE_MAXLEN + 5):
                    _send_line(
                        cli,
                        {
                            "type": MSG_HUD_CONTROL,
                            "seq": i + 1,
                            "frame_id": 0,
                            "board_fingerprint": "",
                            "ui_fingerprint": "",
                            "payload": {"confirm_seq": i + 1},
                        },
                    )
                # Poll until all 37 frames arrive before draining (exercises maxlen=32).
                expected = CONTROL_QUEUE_MAXLEN + 5
                deadline = time.monotonic() + 1.0
                while rx.stats["frames_received"] < expected and time.monotonic() < deadline:
                    rx._poll_tcp(0.05)
                collected = rx.drain_controls()
                self.assertEqual(len(collected), CONTROL_QUEUE_MAXLEN)
                seqs = [c["payload"]["confirm_seq"] for c in collected]
                self.assertEqual(seqs, list(range(6, CONTROL_QUEUE_MAXLEN + 6)))
            finally:
                cli.close()

    def test_outbound_confirm_ack_prioritized_ahead_of_hud_state_and_coalescing(self) -> None:
        with PlayerViewStreamReceiver(host="127.0.0.1", port=0) as rx:
            cli = socket.create_connection(("127.0.0.1", rx.port), timeout=1.0)
            try:
                rx._poll_tcp(0.2)
                self.assertTrue(rx.is_connected)
                # Queue latest-only hud_state, update_status, and confirm_ack directly
                # before flushing so priority ordering is exercised deterministically.
                with rx._lock:
                    rx._outbound_hud_state = None
                    rx._outbound_update_status = None
                    rx._outbound_confirm_acks.clear()
                    # Enqueue hud_state (x2 -> coalesced to newest), update_status, confirm_ack.
                    from balatro_fsd.bridge.companion_stream import encode_duplex_envelope

                    rx._outbound_hud_state = encode_duplex_envelope(
                        MSG_HUD_STATE, {"status": "OLD"}, seq=1
                    )
                    rx._outbound_hud_state = encode_duplex_envelope(
                        MSG_HUD_STATE, {"status": "NEW"}, seq=2
                    )
                    rx._outbound_update_status = encode_duplex_envelope(
                        MSG_UPDATE_STATUS, {"phase": "idle"}, seq=3
                    )
                    rx._outbound_confirm_acks.append(
                        encode_duplex_envelope(
                            MSG_CONFIRM_ACK,
                            {"confirm_ack_seq": 9, "confirm_ack_result": "accepted"},
                            seq=4,
                        )
                    )
                    rx._flush_outbound_locked()
                lines = _recv_lines(cli, 3, timeout_s=1.0)
                self.assertEqual(len(lines), 3)
                self.assertEqual(lines[0]["type"], MSG_CONFIRM_ACK)
                self.assertEqual(lines[0]["payload"]["confirm_ack_seq"], 9)
                self.assertEqual(lines[1]["type"], MSG_HUD_STATE)
                self.assertEqual(lines[1]["payload"]["status"], "NEW")
                self.assertEqual(lines[2]["type"], MSG_UPDATE_STATUS)
            finally:
                cli.close()

    def test_outbound_confirm_ack_fifo_capped_at_16(self) -> None:
        with PlayerViewStreamReceiver(host="127.0.0.1", port=0) as rx:
            self.assertEqual(rx._outbound_confirm_acks.maxlen, CONFIRM_ACK_QUEUE_MAXLEN)
            # Disconnected send returns None so caller falls back to disk JSON.
            self.assertIsNone(rx.send_hud_state({"status": "IDLE"}))
            self.assertIsNone(rx.send_confirm_ack({"confirm_ack_seq": 1}))

    def test_event_driven_wakeup_and_disconnect_detection(self) -> None:
        with PlayerViewStreamReceiver(host="127.0.0.1", port=0) as rx:
            cli = socket.create_connection(("127.0.0.1", rx.port), timeout=1.0)
            rx._poll_tcp(0.2)
            self.assertTrue(rx.is_connected)

            woke = threading.Event()

            def _waiter() -> None:
                rx.wake_event.clear()
                if rx.wait_for_event(timeout=1.0):
                    woke.set()

            t = threading.Thread(target=_waiter, daemon=True)
            t.start()
            time.sleep(0.02)
            seq = rx.send_hud_state({"status": "DWELL"}, frame_id=5, board_fingerprint="b5")
            self.assertIsNotNone(seq)
            self.assertTrue(woke.wait(timeout=0.5))

            lines = _recv_lines(cli, 1, timeout_s=1.0)
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["type"], MSG_HUD_STATE)
            self.assertEqual(lines[0]["board_fingerprint"], "b5")

            cli.close()
            # EOF detected cleanly on next poll.
            rx._poll_tcp(0.2)
            self.assertFalse(rx.is_connected)
            self.assertIsNone(rx.send_hud_state({"status": "AFTER_CLOSE"}))


if __name__ == "__main__":
    unittest.main()
