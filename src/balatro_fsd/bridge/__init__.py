"""Windows 11 / BalatroBot JSON-RPC and Phase 4 companion stream adapters (pure Python)."""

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
from balatro_fsd.bridge.player_view_adapter import (
    PlayerViewAdapter,
    PlayerViewTranslationError,
    normalize_mask_dict,
    normalize_snapshot_dict,
    validate_player_view,
)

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
    "PlayerViewAdapter",
    "PlayerViewStreamReceiver",
    "PlayerViewTcpClient",
    "PlayerViewTranslationError",
    "RPCCommand",
    "StateTranslationError",
    "StateTranslator",
    "UnsupportedActionError",
    "decode_player_view_line",
    "normalize_mask_dict",
    "normalize_snapshot_dict",
    "validate_player_view",
    "write_atomic_json",
]
