"""Canonical live bridge connection-health state machine.

The machine has exactly four states derived from the two endpoint health
booleans ``(rpc_ok, exporter_ok)``:

======================  =========  ==========
State                   rpc_ok     exporter_ok
======================  =========  ==========
``CONNECTED``           ``True``   ``True``
``EXPORTER_DEGRADED``   ``True``   ``False``
``RPC_DEAD_GAME_ALIVE`` ``False``  ``True``
``GAME_CLOSED``         ``False``  ``False``
======================  =========  ==========

Each state maps to one exact diagnostic log line and HUD status.  Timers:

* Entering ``RPC_DEAD_GAME_ALIVE`` records ``rpc_down_since``.  Once
  ``T_rpc_dead`` (``rpc_dead_timeout_s``, default 15.0 s) has elapsed *and*
  ``exit_on_disconnect`` is enabled the machine returns
  :attr:`HealthAction.EXIT_RPC_DEAD` (bounded wait, never infinite).
* Entering ``GAME_CLOSED`` records ``both_down_since``.  Once ``T_game_closed``
  (``game_closed_timeout_s``, default 10.0 s) has elapsed the machine returns
  :attr:`HealthAction.EXIT_GAME_CLOSED` regardless of ``exit_on_disconnect``
  (the game itself is gone).
* RPC recovery (``rpc_ok=True``) resets both ``rpc_down_since`` and
  ``both_down_since``.
* ``EXPORTER_DEGRADED`` never exits; the caller should keep running on the
  RPC fallback path.

The clock and probe function are injectable for deterministic tests.  Repeated
observations in the same state are idempotent and never reset an active timer.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

DEFAULT_RPC_DEAD_TIMEOUT_S = 15.0
DEFAULT_GAME_CLOSED_TIMEOUT_S = 10.0


class BridgeHealthState(StrEnum):
    """Endpoint health state derived from ``(rpc_ok, exporter_ok)``."""

    CONNECTED = "connected"
    EXPORTER_DEGRADED = "exporter_degraded"
    RPC_DEAD_GAME_ALIVE = "rpc_dead_game_alive"
    GAME_CLOSED = "game_closed"


class HealthAction(StrEnum):
    """Action the live loop must take after evaluating bridge health."""

    CONTINUE = "continue"
    EXIT_RPC_DEAD = "exit_rpc_dead"
    EXIT_GAME_CLOSED = "exit_game_closed"


_STATE_BY_ENDPOINTS: dict[tuple[bool, bool], BridgeHealthState] = {
    (True, True): BridgeHealthState.CONNECTED,
    (True, False): BridgeHealthState.EXPORTER_DEGRADED,
    (False, True): BridgeHealthState.RPC_DEAD_GAME_ALIVE,
    (False, False): BridgeHealthState.GAME_CLOSED,
}

HUD_STATUS_BY_STATE: dict[BridgeHealthState, str] = {
    BridgeHealthState.CONNECTED: "CONNECTED",
    # RPC fallback is still connected from the HUD's perspective.
    BridgeHealthState.EXPORTER_DEGRADED: "CONNECTED",
    BridgeHealthState.RPC_DEAD_GAME_ALIVE: "DISCONNECTED",
    BridgeHealthState.GAME_CLOSED: "DISCONNECTED",
}

STATE_LABEL_BY_STATE: dict[BridgeHealthState, str] = {
    BridgeHealthState.CONNECTED: "bridge connected",
    BridgeHealthState.EXPORTER_DEGRADED: "exporter degraded; continuing via RPC fallback",
    BridgeHealthState.RPC_DEAD_GAME_ALIVE: "RPC unreachable while game exporter alive",
    BridgeHealthState.GAME_CLOSED: "game closed: both endpoints unreachable",
}


def state_for_endpoints(rpc_ok: bool, exporter_ok: bool) -> BridgeHealthState:
    """Return the canonical health state for a probe observation."""
    return _STATE_BY_ENDPOINTS[(bool(rpc_ok), bool(exporter_ok))]


@dataclass(frozen=True, slots=True)
class BridgeHealthSnapshot:
    """Immutable result of one health observation / evaluation."""

    checked: bool
    rpc_ok: bool
    exporter_ok: bool
    state: BridgeHealthState
    action: HealthAction
    rpc_down_elapsed_s: float
    both_down_elapsed_s: float

    @property
    def both_unreachable(self) -> bool:
        return not self.rpc_ok and not self.exporter_ok

    @property
    def hud_status(self) -> str:
        return HUD_STATUS_BY_STATE[self.state]


class BridgeHealthMachine:
    """Track RPC/exporter health, recovery, and bounded exit timers."""

    def __init__(
        self,
        *,
        probe_fn: Callable[[], tuple[bool, bool]] | None = None,
        clock_fn: Callable[[], float] | None = None,
        clock: Callable[[], float] | None = None,
        rpc_dead_timeout_s: float = DEFAULT_RPC_DEAD_TIMEOUT_S,
        game_closed_timeout_s: float = DEFAULT_GAME_CLOSED_TIMEOUT_S,
        exit_on_disconnect: bool = False,
        probe_interval_s: float = 0.0,
        legacy_reachable_anchor: bool = False,
    ) -> None:
        if clock_fn is not None:
            self._clock = clock_fn
        elif clock is not None:
            self._clock = clock
        else:
            self._clock = time.monotonic
        self._probe_fn = probe_fn
        self.rpc_dead_timeout_s = _nonnegative_finite(
            rpc_dead_timeout_s, "rpc_dead_timeout_s"
        )
        self.game_closed_timeout_s = _nonnegative_finite(
            game_closed_timeout_s, "game_closed_timeout_s"
        )
        self.exit_on_disconnect = bool(exit_on_disconnect)
        self.probe_interval_s = _nonnegative_finite(
            probe_interval_s, "probe_interval_s"
        )
        self._legacy_reachable_anchor = bool(legacy_reachable_anchor)
        self._last_finite_now: float | None = None
        self._last_reachable_at = self._now(None)
        self.state = BridgeHealthState.CONNECTED
        self.rpc_ok = True
        self.exporter_ok = True
        self.rpc_down_since: float | None = None
        self.both_down_since: float | None = None
        self.last_probe_at: float | None = None
        self.last_probe_checked: bool | None = None

    # ------------------------------------------------------------------
    # Timer / state properties
    # ------------------------------------------------------------------
    @property
    def t_rpc_dead_s(self) -> float:
        return self.rpc_dead_timeout_s

    @property
    def t_game_closed_s(self) -> float:
        return self.game_closed_timeout_s

    @property
    def hud_status(self) -> str:
        return HUD_STATUS_BY_STATE[self.state]

    @property
    def state_label(self) -> str:
        return STATE_LABEL_BY_STATE[self.state]

    @property
    def closed(self) -> bool:
        """True once ``GAME_CLOSED`` elapsed reaches ``T_game_closed``."""
        return self.action() is HealthAction.EXIT_GAME_CLOSED

    def _now(self, now: float | None) -> float:
        """Return a finite monotonic timestamp; never poison timers with NaN/Inf."""
        if now is None:
            try:
                raw = float(self._clock())
            except (TypeError, ValueError):
                raw = math.nan
            if math.isfinite(raw):
                self._last_finite_now = raw
                return raw
            if self._last_finite_now is not None:
                return self._last_finite_now
            return 0.0
        try:
            value = float(now)
        except (TypeError, ValueError):
            raise ValueError("now must be a finite number") from None
        if not math.isfinite(value):
            raise ValueError("now must be a finite number")
        self._last_finite_now = value
        return value

    def _elapsed_since(self, since: float | None, now: float) -> float:
        if since is None:
            return 0.0
        return max(0.0, now - since)

    def rpc_down_elapsed_s(self, *, now: float | None = None) -> float:
        return self._elapsed_since(self.rpc_down_since, self._now(now))

    def both_down_elapsed_s(self, *, now: float | None = None) -> float:
        return self._elapsed_since(self.both_down_since, self._now(now))

    def action(self, *, now: float | None = None) -> HealthAction:
        """Evaluate the current state/timers without mutating them."""
        current = self._now(now)
        if self.state is BridgeHealthState.RPC_DEAD_GAME_ALIVE:
            if (
                self.exit_on_disconnect
                and self.rpc_down_since is not None
                and self._elapsed_since(self.rpc_down_since, current)
                >= self.rpc_dead_timeout_s
            ):
                return HealthAction.EXIT_RPC_DEAD
            return HealthAction.CONTINUE
        if self.state is BridgeHealthState.GAME_CLOSED:
            if (
                self.both_down_since is not None
                and self._elapsed_since(self.both_down_since, current)
                >= self.game_closed_timeout_s
            ):
                return HealthAction.EXIT_GAME_CLOSED
            return HealthAction.CONTINUE
        return HealthAction.CONTINUE

    def diagnostic_message(self, *, now: float | None = None) -> str:
        """Return the exact log message for the current state."""
        del now  # signature compatibility with clock-injected callers
        both = not self.rpc_ok and not self.exporter_ok
        prefix = (
            "[balatrobot] "
            f"{STATE_LABEL_BY_STATE[self.state]} "
            f"(rpc_ok={self.rpc_ok} exporter_ok={self.exporter_ok} "
            f"both_unreachable={both})"
        )
        if self.state is BridgeHealthState.RPC_DEAD_GAME_ALIVE:
            if self.exit_on_disconnect:
                return (
                    f"{prefix}; waiting up to {self.rpc_dead_timeout_s:.1f}s "
                    "for RPC recovery before clean exit."
                )
            return (
                f"{prefix}; exit_on_disconnect disabled; waiting for RPC "
                "recovery without an exit timer."
            )
        if self.state is BridgeHealthState.GAME_CLOSED:
            return (
                f"{prefix}; waiting up to {self.game_closed_timeout_s:.1f}s "
                "before clean exit."
            )
        if self.state is BridgeHealthState.EXPORTER_DEGRADED:
            return f"{prefix} (RPC fallback active)."
        return f"{prefix}."

    def snapshot(
        self, *, now: float | None = None, checked: bool = False
    ) -> BridgeHealthSnapshot:
        current = self._now(now)
        return BridgeHealthSnapshot(
            checked=checked,
            rpc_ok=self.rpc_ok,
            exporter_ok=self.exporter_ok,
            state=self.state,
            action=self.action(now=current),
            rpc_down_elapsed_s=self._elapsed_since(self.rpc_down_since, current),
            both_down_elapsed_s=self._elapsed_since(self.both_down_since, current),
        )

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------
    def _apply(self, rpc_ok: bool, exporter_ok: bool, current: float) -> None:
        rpc = bool(rpc_ok)
        exporter = bool(exporter_ok)
        new_state = _STATE_BY_ENDPOINTS[(rpc, exporter)]
        self.rpc_ok = rpc
        self.exporter_ok = exporter
        if rpc:
            self.rpc_down_since = None
            self.both_down_since = None
            self._last_reachable_at = current
        elif exporter:
            self.both_down_since = None
            self._last_reachable_at = current

        if new_state is not self.state:
            self.state = new_state
            if new_state is BridgeHealthState.RPC_DEAD_GAME_ALIVE:
                self.rpc_down_since = current
            elif new_state is BridgeHealthState.GAME_CLOSED:
                self.rpc_down_since = None
                anchor = (
                    self._last_reachable_at
                    if self._legacy_reachable_anchor
                    else current
                )
                self.both_down_since = min(anchor, current)
        else:
            # Defensive re-arm if an external mark_reachable cleared a timer.
            if (
                self.state is BridgeHealthState.RPC_DEAD_GAME_ALIVE
                and self.rpc_down_since is None
            ):
                self.rpc_down_since = current
            elif (
                self.state is BridgeHealthState.GAME_CLOSED
                and self.both_down_since is None
            ):
                self.both_down_since = current

    def update(
        self,
        rpc_ok: bool,
        exporter_ok: bool,
        *,
        now: float | None = None,
    ) -> HealthAction:
        """Apply one endpoint observation and return the required action."""
        current = self._now(now)
        self._apply(rpc_ok, exporter_ok, current)
        return self.action(now=current)

    def observe(
        self,
        rpc_ok: bool,
        exporter_ok: bool,
        *,
        now: float | None = None,
    ) -> BridgeHealthSnapshot:
        """Apply one observation and return its full immutable snapshot."""
        current = self._now(now)
        self._apply(rpc_ok, exporter_ok, current)
        return self.snapshot(now=current, checked=True)

    def mark_reachable(self, now: float | None = None) -> None:
        """Reset the game-closed grace anchor after external liveness evidence."""
        current = self._now(now)
        self._last_reachable_at = current
        if self.state is BridgeHealthState.GAME_CLOSED:
            self.both_down_since = current

    # ------------------------------------------------------------------
    # Probe helper (cached like the legacy GameClosedWatchdog)
    # ------------------------------------------------------------------
    def probe(
        self, *, now: float | None = None, force: bool = False
    ) -> BridgeHealthSnapshot:
        """Probe endpoints (cached for ``probe_interval_s``) and update state."""
        current = self._now(now)
        if (
            not force
            and self.last_probe_at is not None
            and current >= self.last_probe_at
            and (current - self.last_probe_at) < self.probe_interval_s
        ):
            return self.snapshot(now=current, checked=False)
        if self._probe_fn is None:
            snap = self.snapshot(now=current, checked=False)
            self.last_probe_checked = False
            return snap
        try:
            result = self._probe_fn()
            rpc_ok = bool(result[0])
            exporter_ok = bool(result[1])
        except Exception:  # noqa: BLE001 - probe errors mean unreachable
            rpc_ok = False
            exporter_ok = False
        if now is None:
            current = self._now(None)
        self.last_probe_at = current
        self.last_probe_checked = True
        self._apply(rpc_ok, exporter_ok, current)
        return self.snapshot(now=current, checked=True)


def _nonnegative_finite(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative finite number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a non-negative finite number"
        ) from None
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return number
