"""Pure-stdlib live action backend boundary extracted from ``run_balatrobot_agent.py``.

Provides a narrow :class:`ActionBackend` protocol, a :class:`BalatroBotBackend`
adapter wrapping any JSON-RPC client, a factory :func:`create_action_backend`
switching cleanly between ``"balatrobot"`` and ``"lua"`` (S3 TCP dispatcher),
and small reusable dispatch/turn helpers.
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from balatro_fsd.bridge.action_dispatcher import (
    DEFAULT_ACTION_DISPATCHER_HOST,
    DEFAULT_ACTION_DISPATCHER_PORT,
    DEFAULT_ACTION_MAX_RETRIES,
    DEFAULT_ACTION_TIMEOUT_S,
    DEFAULT_RECONNECT_BACKOFF_S,
    ActionProtocolError,
    ActionRefusalError,
    ActionTransportError,
    TcpActionDispatcher,
)

BACKEND_BALATROBOT = "balatrobot"
BACKEND_LUA = "lua"
SUPPORTED_ACTION_BACKENDS: tuple[str, ...] = (BACKEND_BALATROBOT, BACKEND_LUA)
DEFAULT_BALATROBOT_URL = "http://127.0.0.1:12346"


@runtime_checkable
class ActionBackend(Protocol):
    """Minimal action transport contract shared by BalatroBot RPC and S3 Lua TCP."""

    timeout: float

    def health(self) -> dict[str, Any]: ...

    def check_health(self) -> None: ...

    def gamestate(self) -> dict[str, Any]: ...

    def menu(self) -> dict[str, Any]: ...

    def start(self, deck: str, stake: str, seed: str | None = None) -> dict[str, Any]: ...

    def call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any: ...

    def close(self) -> None: ...


@dataclass(slots=True)
class BackendConfig:
    """Configuration for constructing an :class:`ActionBackend`."""

    backend_kind: str = BACKEND_BALATROBOT
    url: str = DEFAULT_BALATROBOT_URL
    timeout_s: float = DEFAULT_ACTION_TIMEOUT_S
    dispatcher_host: str = DEFAULT_ACTION_DISPATCHER_HOST
    dispatcher_port: int = DEFAULT_ACTION_DISPATCHER_PORT
    max_retries: int = DEFAULT_ACTION_MAX_RETRIES
    reconnect_backoff_s: float = DEFAULT_RECONNECT_BACKOFF_S
    allow_non_loopback: bool = False


@dataclass(slots=True)
class LiveDispatchMetrics:
    """Lightweight counters collected across live action dispatch turns."""

    dispatched: int = 0
    succeeded: int = 0
    refused: int = 0
    transport_errors: int = 0
    protocol_errors: int = 0
    total_latency_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "dispatched": int(self.dispatched),
            "succeeded": int(self.succeeded),
            "refused": int(self.refused),
            "transport_errors": int(self.transport_errors),
            "protocol_errors": int(self.protocol_errors),
            "total_latency_ms": round(float(self.total_latency_ms), 3),
        }


class BalatroBotBackend:
    """Thin :class:`ActionBackend` adapter over ``BalatroBotRPCClient``-like clients."""

    def __init__(self, client: Any) -> None:
        self._client = client

    @property
    def client(self) -> Any:
        return self._client

    @property
    def timeout(self) -> float:
        return float(getattr(self._client, "timeout", DEFAULT_ACTION_TIMEOUT_S))

    @timeout.setter
    def timeout(self, value: float) -> None:
        if hasattr(self._client, "timeout"):
            self._client.timeout = value

    def health(self) -> dict[str, Any]:
        return self._client.health()

    def check_health(self) -> None:
        self._client.check_health()

    def gamestate(self) -> dict[str, Any]:
        return self._client.gamestate()

    def menu(self) -> dict[str, Any]:
        return self._client.menu()

    def start(self, deck: str, stake: str, seed: str | None = None) -> dict[str, Any]:
        return self._client.start(deck=deck, stake=stake, seed=seed)

    def call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        if timeout is not None:
            return self._client.call(method, params, timeout=timeout)
        return self._client.call(method, params)

    def close(self) -> None:
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            close_fn()

    def __enter__(self) -> BalatroBotBackend:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def create_action_backend(
    backend_kind: str = BACKEND_BALATROBOT,
    *,
    url: str = DEFAULT_BALATROBOT_URL,
    timeout_s: float = DEFAULT_ACTION_TIMEOUT_S,
    dispatcher_host: str = DEFAULT_ACTION_DISPATCHER_HOST,
    dispatcher_port: int = DEFAULT_ACTION_DISPATCHER_PORT,
    max_retries: int = DEFAULT_ACTION_MAX_RETRIES,
    reconnect_backoff_s: float = DEFAULT_RECONNECT_BACKOFF_S,
    allow_non_loopback: bool = False,
    client_factory: Callable[..., Any] | None = None,
) -> ActionBackend:
    """Create an :class:`ActionBackend` for ``"balatrobot"`` or ``"lua"``."""
    kind = str(backend_kind or BACKEND_BALATROBOT).strip().lower()
    if kind == BACKEND_BALATROBOT:
        if client_factory is None:
            adapter_mod = importlib.import_module(
                "balatro_fsd.bridge.balatrobot_adapter"
            )
            client_factory = adapter_mod.BalatroBotRPCClient
        client = client_factory(base_url=url, timeout=timeout_s)
        return BalatroBotBackend(client)
    if kind == BACKEND_LUA:
        return TcpActionDispatcher(
            host=dispatcher_host,
            port=dispatcher_port,
            timeout_s=timeout_s,
            max_retries=max_retries,
            reconnect_backoff_s=reconnect_backoff_s,
            allow_non_loopback=allow_non_loopback,
        )
    raise ValueError(
        f"unsupported action backend {backend_kind!r}; expected one of {SUPPORTED_ACTION_BACKENDS}"
    )


def dispatch_action_command(
    backend: Any,
    method: str,
    params: Mapping[str, Any] | None = None,
    *,
    timeout: float | None = None,
    idempotency_key: str | None = None,
    state_epoch: int | str | None = None,
    expected_state_fingerprint: str | None = None,
    metrics: LiveDispatchMetrics | None = None,
) -> Any:
    """Dispatch a single command through either a ``BalatroBot`` or ``Lua`` backend."""
    t0 = time.monotonic()
    if metrics is not None:
        metrics.dispatched += 1
    try:
        if isinstance(backend, TcpActionDispatcher):
            result = backend.call(
                method,
                params,
                timeout=timeout,
                idempotency_key=idempotency_key,
                state_epoch=state_epoch,
                expected_state_fingerprint=expected_state_fingerprint,
            )
        elif timeout is not None:
            result = backend.call(method, params, timeout=timeout)
        else:
            result = backend.call(method, params)
    except ActionRefusalError:
        if metrics is not None:
            metrics.refused += 1
            metrics.total_latency_ms += max(0.0, (time.monotonic() - t0) * 1000.0)
        raise
    except ActionTransportError:
        if metrics is not None:
            metrics.transport_errors += 1
            metrics.total_latency_ms += max(0.0, (time.monotonic() - t0) * 1000.0)
        raise
    except ActionProtocolError:
        if metrics is not None:
            metrics.protocol_errors += 1
            metrics.total_latency_ms += max(0.0, (time.monotonic() - t0) * 1000.0)
        raise
    if metrics is not None:
        metrics.succeeded += 1
        metrics.total_latency_ms += max(0.0, (time.monotonic() - t0) * 1000.0)
    return result


def run_dispatch_turn(
    backend: Any,
    commands: Iterable[Any],
    *,
    timeout: float | None = None,
    state_epoch: int | str | None = None,
    expected_state_fingerprint: str | None = None,
    metrics: LiveDispatchMetrics | None = None,
) -> list[Any]:
    """Execute an ordered sequence of ``(method, params)`` or ``RPCCommand`` items."""
    results: list[Any] = []
    for cmd in commands:
        if hasattr(cmd, "method") and hasattr(cmd, "params"):
            method = cmd.method
            params = cmd.params
        elif isinstance(cmd, tuple) and len(cmd) == 2:
            method, params = cmd
        else:
            raise TypeError(
                f"expected RPCCommand or (method, params) tuple, got {type(cmd).__name__}"
            )
        results.append(
            dispatch_action_command(
                backend,
                method,
                params,
                timeout=timeout,
                state_epoch=state_epoch,
                expected_state_fingerprint=expected_state_fingerprint,
                metrics=metrics,
            )
        )
    return results


__all__ = [
    "BACKEND_BALATROBOT",
    "BACKEND_LUA",
    "DEFAULT_BALATROBOT_URL",
    "SUPPORTED_ACTION_BACKENDS",
    "ActionBackend",
    "BackendConfig",
    "BalatroBotBackend",
    "LiveDispatchMetrics",
    "create_action_backend",
    "dispatch_action_command",
    "run_dispatch_turn",
]
