"""Windows 11 / BalatroBot JSON-RPC and Phase 4 companion stream adapters (pure Python).

Public symbols are resolved lazily via PEP 562 ``__getattr__`` so importing
lightweight submodules (e.g. ``balatro_fsd.bridge.player_view_adapter`` or
``balatro_fsd.bridge.companion_stream``) does not eagerly import
``balatrobot_adapter``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from balatro_fsd.bridge.balatrobot_adapter import (
        ActionTranslator,
        BalatroBotProtocolError,
        BalatroBotRPCClient,
        BalatroBotRPCError,
        BalatroBotTransportError,
        IllegalActionError,
        RPCCommand,
        StateTranslationError,
        StateTranslator,
        UnsupportedActionError,
    )
    from balatro_fsd.bridge.companion_stream import (
        AtomicJsonFallbackReader,
        CompanionStreamConfig,
        CompanionStreamError,
        CompanionStreamProtocolError,
        PlayerViewStreamReceiver,
        PlayerViewTcpClient,
        decode_player_view_line,
        write_atomic_json,
    )
    from balatro_fsd.bridge.live_state_source import (
        LiveStateError,
        LiveStateSample,
        LiveStateSource,
        LiveStateUnavailableError,
        default_exporter_fallback_path,
        exporter_inactive_phase,
        exporter_view_to_gamestate,
    )
    from balatro_fsd.bridge.player_view_adapter import (
        PlayerViewAdapter,
        PlayerViewTranslationError,
        normalize_mask_dict,
        normalize_snapshot_dict,
        validate_player_view,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ActionTranslator": ("balatro_fsd.bridge.balatrobot_adapter", "ActionTranslator"),
    "BalatroBotProtocolError": (
        "balatro_fsd.bridge.balatrobot_adapter",
        "BalatroBotProtocolError",
    ),
    "BalatroBotRPCClient": (
        "balatro_fsd.bridge.balatrobot_adapter",
        "BalatroBotRPCClient",
    ),
    "BalatroBotRPCError": (
        "balatro_fsd.bridge.balatrobot_adapter",
        "BalatroBotRPCError",
    ),
    "BalatroBotTransportError": (
        "balatro_fsd.bridge.balatrobot_adapter",
        "BalatroBotTransportError",
    ),
    "IllegalActionError": (
        "balatro_fsd.bridge.balatrobot_adapter",
        "IllegalActionError",
    ),
    "RPCCommand": ("balatro_fsd.bridge.balatrobot_adapter", "RPCCommand"),
    "StateTranslationError": (
        "balatro_fsd.bridge.balatrobot_adapter",
        "StateTranslationError",
    ),
    "StateTranslator": ("balatro_fsd.bridge.balatrobot_adapter", "StateTranslator"),
    "UnsupportedActionError": (
        "balatro_fsd.bridge.balatrobot_adapter",
        "UnsupportedActionError",
    ),
    "AtomicJsonFallbackReader": (
        "balatro_fsd.bridge.companion_stream",
        "AtomicJsonFallbackReader",
    ),
    "CompanionStreamConfig": (
        "balatro_fsd.bridge.companion_stream",
        "CompanionStreamConfig",
    ),
    "CompanionStreamError": (
        "balatro_fsd.bridge.companion_stream",
        "CompanionStreamError",
    ),
    "CompanionStreamProtocolError": (
        "balatro_fsd.bridge.companion_stream",
        "CompanionStreamProtocolError",
    ),
    "PlayerViewStreamReceiver": (
        "balatro_fsd.bridge.companion_stream",
        "PlayerViewStreamReceiver",
    ),
    "PlayerViewTcpClient": (
        "balatro_fsd.bridge.companion_stream",
        "PlayerViewTcpClient",
    ),
    "decode_player_view_line": (
        "balatro_fsd.bridge.companion_stream",
        "decode_player_view_line",
    ),
    "write_atomic_json": ("balatro_fsd.bridge.companion_stream", "write_atomic_json"),
    "LiveStateError": ("balatro_fsd.bridge.live_state_source", "LiveStateError"),
    "LiveStateSample": ("balatro_fsd.bridge.live_state_source", "LiveStateSample"),
    "LiveStateSource": ("balatro_fsd.bridge.live_state_source", "LiveStateSource"),
    "LiveStateUnavailableError": (
        "balatro_fsd.bridge.live_state_source",
        "LiveStateUnavailableError",
    ),
    "default_exporter_fallback_path": (
        "balatro_fsd.bridge.live_state_source",
        "default_exporter_fallback_path",
    ),
    "exporter_inactive_phase": (
        "balatro_fsd.bridge.live_state_source",
        "exporter_inactive_phase",
    ),
    "exporter_view_to_gamestate": (
        "balatro_fsd.bridge.live_state_source",
        "exporter_view_to_gamestate",
    ),
    "PlayerViewAdapter": (
        "balatro_fsd.bridge.player_view_adapter",
        "PlayerViewAdapter",
    ),
    "PlayerViewTranslationError": (
        "balatro_fsd.bridge.player_view_adapter",
        "PlayerViewTranslationError",
    ),
    "normalize_mask_dict": (
        "balatro_fsd.bridge.player_view_adapter",
        "normalize_mask_dict",
    ),
    "normalize_snapshot_dict": (
        "balatro_fsd.bridge.player_view_adapter",
        "normalize_snapshot_dict",
    ),
    "validate_player_view": (
        "balatro_fsd.bridge.player_view_adapter",
        "validate_player_view",
    ),
}

__all__ = [
    "ActionTranslator",
    "AtomicJsonFallbackReader",
    "BalatroBotProtocolError",
    "BalatroBotRPCClient",
    "BalatroBotRPCError",
    "BalatroBotTransportError",
    "CompanionStreamConfig",
    "CompanionStreamError",
    "CompanionStreamProtocolError",
    "IllegalActionError",
    "LiveStateError",
    "LiveStateSample",
    "LiveStateSource",
    "LiveStateUnavailableError",
    "PlayerViewAdapter",
    "PlayerViewStreamReceiver",
    "PlayerViewTcpClient",
    "PlayerViewTranslationError",
    "RPCCommand",
    "StateTranslationError",
    "StateTranslator",
    "UnsupportedActionError",
    "decode_player_view_line",
    "default_exporter_fallback_path",
    "exporter_inactive_phase",
    "exporter_view_to_gamestate",
    "normalize_mask_dict",
    "normalize_snapshot_dict",
    "validate_player_view",
    "write_atomic_json",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
