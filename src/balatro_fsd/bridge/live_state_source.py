"""Live public-state source selection for the BalatroBot agent.

The live agent can read game state from either:

* ``balatrobot`` (default): the pinned BalatroBot JSON-RPC ``gamestate`` call;
* ``exporter``: the ``BalatroFSD_Exporter`` Lua companion pushing public
  ``jackdaw.player_view/1`` NDJSON over loopback TCP (or the atomic JSON file
  fallback), translated through :class:`PlayerViewAdapter`.

BalatroBot remains the action/control RPC layer in both modes. When the
exporter is selected, any bind/receive/parse/translation failure can safely
fall back to the BalatroBot ``gamestate`` state source unless explicitly
disabled. Only public PlayerView fields are used; no hidden RNG or deck order
is read.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.companion_stream import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    CompanionStreamConfig,
    PlayerViewStreamReceiver,
)
from balatro_fsd.bridge.player_view_adapter import PlayerViewAdapter

STATE_SOURCE_BALATROBOT = "balatrobot"
STATE_SOURCE_EXPORTER = "exporter"
STATE_SOURCES = (STATE_SOURCE_BALATROBOT, STATE_SOURCE_EXPORTER)
EXPORTER_FALLBACK_FILENAME = "fsd_player_view.json"

# Public PlayerView phase -> raw gamestate-like uppercase state used by the
# agent loop (MENU/UNKNOWN handling, packaging, and terminal detection).
_EXPORTER_RAW_STATES = {
    "blind_select": "BLIND_SELECT",
    "selecting_hand": "SELECTING_HAND",
    "round_eval": "ROUND_EVAL",
    "shop": "SHOP",
    "pack_opening": "SMODS_BOOSTER_OPENED",
    "game_over": "GAME_OVER",
}


class LiveStateError(RuntimeError):
    """Base error for live state-source acquisition."""


class LiveStateUnavailableError(LiveStateError):
    """Exporter state source is unavailable and RPC fallback is disabled."""


@dataclass(frozen=True)
class LiveStateSample:
    """One state sample plus optionally pre-translated canonical state."""

    gamestate: dict[str, Any]
    snapshot: dict[str, Any] | None
    mask: dict[str, Any] | None
    source: str
    fallback_used: bool = False
    fallback_reason: str | None = None


def default_exporter_fallback_path() -> Path | None:
    """Return the companion exporter's default atomic fallback path if known."""
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return None
    return (
        Path(appdata)
        / "Balatro"
        / "Mods"
        / "BalatroFSD_Exporter"
        / EXPORTER_FALLBACK_FILENAME
    )


def exporter_view_to_gamestate(
    view: Mapping[str, Any], snapshot: Mapping[str, Any]
) -> dict[str, Any]:
    """Build the minimal public gamestate-like mapping used by the agent loop.

    This is not a BalatroBot RPC payload and contains no hidden fields; it only
    carries the public phase/terminal status needed by existing loop guards.
    """
    phase = str(view.get("phase") or snapshot.get("phase") or "game_over")
    run = view.get("run")
    won = bool(snapshot.get("won"))
    if phase == "game_over" and isinstance(run, Mapping) and "won" in run:
        won = bool(run.get("won"))
    if phase == "game_over":
        state = "GAME_WON" if won else "GAME_OVER"
    else:
        state = _EXPORTER_RAW_STATES.get(phase, phase.upper())
    return {"state": state, "phase": phase, "won": won}


class LiveStateSource:
    """State reader selecting BalatroBot RPC gamestate or Lua exporter PlayerView."""

    def __init__(
        self,
        *,
        state_source: str = STATE_SOURCE_BALATROBOT,
        client: Any | None = None,
        exporter_host: str = DEFAULT_HOST,
        exporter_port: int = DEFAULT_PORT,
        exporter_fallback_path: Path | str | None = None,
        exporter_receive_timeout_s: float = 1.0,
        fallback_to_balatrobot: bool = True,
        log: Callable[[str], None] | None = None,
        adapter: PlayerViewAdapter | None = None,
        receiver_factory: Callable[[CompanionStreamConfig], Any] | None = None,
    ) -> None:
        if state_source not in STATE_SOURCES:
            raise ValueError(f"unknown state_source {state_source!r}; expected {STATE_SOURCES}")
        if exporter_receive_timeout_s < 0:
            raise ValueError("exporter_receive_timeout_s must be >= 0")
        self.state_source = state_source
        self.client = client
        self.exporter_host = exporter_host
        self.exporter_port = exporter_port
        self.exporter_fallback_path = (
            Path(exporter_fallback_path)
            if exporter_fallback_path is not None
            else default_exporter_fallback_path()
        )
        self.exporter_receive_timeout_s = float(exporter_receive_timeout_s)
        self.fallback_to_balatrobot = bool(fallback_to_balatrobot)
        self.log = log
        self._adapter = adapter or PlayerViewAdapter()
        self._receiver_factory = receiver_factory or (
            lambda config: PlayerViewStreamReceiver(config)
        )
        self._receiver: Any | None = None
        self._receiver_error: str | None = None
        self._fallback_logged = False
        self.fallback_count = 0
        self.exporter_count = 0
        if self.state_source == STATE_SOURCE_EXPORTER:
            self._start_exporter_receiver()

    def _start_exporter_receiver(self) -> None:
        try:
            config = CompanionStreamConfig(
                host=self.exporter_host,
                port=self.exporter_port,
                fallback_path=self.exporter_fallback_path,
            )
            receiver = self._receiver_factory(config)
            if hasattr(receiver, "start"):
                receiver.start()
            self._receiver = receiver
        except Exception as exc:  # noqa: BLE001 - availability is reported safely
            self._receiver = None
            self._receiver_error = f"{type(exc).__name__}: {exc}"

    @property
    def receiver_port(self) -> int | None:
        if self._receiver is None:
            return None
        try:
            return int(self._receiver.port)
        except Exception:  # noqa: BLE001
            return None

    @property
    def receiver_error(self) -> str | None:
        return self._receiver_error

    def _exporter_sample(self) -> tuple[LiveStateSample | None, str | None]:
        if self._receiver is None:
            return None, self._receiver_error or "exporter receiver is not started"
        try:
            view = self._receiver.receive(timeout=self.exporter_receive_timeout_s)
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"
        if view is None:
            return None, "no new PlayerView received before timeout"
        try:
            snapshot, mask = self._adapter.translate(view)
        except Exception as exc:  # noqa: BLE001
            return None, f"PlayerView translation failed: {type(exc).__name__}: {exc}"
        gamestate = exporter_view_to_gamestate(view, snapshot)
        return (
            LiveStateSample(
                gamestate=gamestate,
                snapshot=snapshot,
                mask=mask,
                source=STATE_SOURCE_EXPORTER,
            ),
            None,
        )

    def _rpc_sample(
        self, *, fallback_used: bool = False, fallback_reason: str | None = None
    ) -> LiveStateSample:
        if self.client is None:
            raise LiveStateUnavailableError(
                "balatrobot client is required for RPC state source/fallback"
            )
        gamestate = self.client.gamestate()
        if not isinstance(gamestate, Mapping):
            raise LiveStateError("BalatroBot gamestate did not return a JSON object")
        return LiveStateSample(
            gamestate=dict(gamestate),
            snapshot=None,
            mask=None,
            source=STATE_SOURCE_BALATROBOT,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
        )

    def fetch(self) -> LiveStateSample:
        """Fetch the next public state sample.

        BalatroBot RPC transport/protocol errors propagate unchanged so the
        agent's existing disconnect/retry handling is preserved.
        """
        if self.state_source == STATE_SOURCE_EXPORTER:
            sample, reason = self._exporter_sample()
            if sample is not None:
                if self._fallback_logged and self.log is not None:
                    self.log("[live-state] exporter state source recovered")
                self._fallback_logged = False
                self.exporter_count += 1
                return sample
            reason = reason or "exporter unavailable"
            if self.fallback_to_balatrobot:
                if not self._fallback_logged and self.log is not None:
                    self.log(
                        f"[live-state] exporter state unavailable ({reason}); "
                        "falling back to balatrobot RPC state source"
                    )
                self._fallback_logged = True
                self.fallback_count += 1
                return self._rpc_sample(fallback_used=True, fallback_reason=reason)
            raise LiveStateUnavailableError(f"exporter state source unavailable: {reason}")
        return self._rpc_sample()

    def close(self) -> None:
        if self._receiver is not None:
            try:
                self._receiver.close()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
            self._receiver = None

    def __enter__(self) -> LiveStateSource:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
