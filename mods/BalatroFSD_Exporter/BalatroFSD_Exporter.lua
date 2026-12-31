-- BalatroFSD_Exporter: lightweight Steamodded companion exporter (jackdaw.player_view/1)
--
-- Reads only public fields of the live Balatro `G` table and builds the same
-- public PlayerView document as jackdaw's `player_view.rs` (no seed, no RNG
-- state, no draw order, no sort ids, no unrevealed shop/pack contents). It
-- pushes one compact NDJSON line per public-state change over persistent
-- loopback TCP, with an atomic JSON file fallback (write temp + rename).
-- BalatroBot v1.5.2 is untouched (RPC/UI control only).
--
-- Public API (also exposed as global `BalatroFSD_Exporter`):
--   E.configure({...})              update transport/config fields
--   E.serialize_player_view(g)      PlayerView Lua table (g defaults to G)
--   E.export_json(g)                serialized PlayerView JSON text
--   E.push_once(g, now)             build + encode + push/fallback once
--   E.tick(g, now)                  event-driven change detector (throttled)
--   E.install_hooks()               chain love.update safely
--   E.encode_json(value)            deterministic JSON encoder (explicit null)

if _G._BALATRO_FSD_EXPORTER_LOADED then
    return _G.BalatroFSD_Exporter
end
_G._BALATRO_FSD_EXPORTER_LOADED = true

BalatroFSD_Exporter = BalatroFSD_Exporter or {}
local E = BalatroFSD_Exporter

E.PLAYER_VIEW_FORMAT = "jackdaw.player_view/1"
E.SCHEMA_VERSION = "1.0.0"
E.DEFAULT_HOST = "127.0.0.1"
E.DEFAULT_PORT = 47830
E.DEFAULT_FALLBACK_FILE = "fsd_player_view.json"
E.DEFAULT_MIN_PUSH_INTERVAL_S = 0.25
E.MIN_PHASE_URGENT_INTERVAL_S = 0.1
-- Bounded cap for phase-change and the two readiness edges (phase_ready /
-- anim_idle false->true). Never bypass per-frame; at most one urgent push per
-- this interval.
E.MIN_URGENT_INTERVAL_S = E.MIN_PHASE_URGENT_INTERVAL_S
E.DEFAULT_HUD_CONTROL_POLL_INTERVAL_S = 0.5
E.MIN_HUD_CONTROL_POLL_INTERVAL_S = 0.5
E.MAX_HUD_CONTROL_BYTES = 32768
E.HUD_CONTROL_FILE = "fsd_hud_control.json"
E.DEFAULT_FALLBACK_WRITE_INTERVAL_S = 0.5
E.MIN_FALLBACK_WRITE_INTERVAL_S = 0.5
E.DEFAULT_FALLBACK_RETRY_BACKOFF_S = 0.25
E.MAX_FALLBACK_RETRY_BACKOFF_S = 2.0
E.DEFAULT_CONNECT_TIMEOUT_S = 2.0
E.DEFAULT_TCP_HEARTBEAT_INTERVAL_S = 1.5
E.RENAME_MAX_ATTEMPTS = 3
E.DEFAULT_TCP_TIMEOUT_S = 0.0
E.DEFAULT_RECONNECT_BACKOFF_S = 1.0
E.MAX_PAYLOAD_BYTES = 262144
E.MAX_SEND_BUFFER_BYTES = 262144
E.BUS_VERSION = 1
E.BUS_SLOT_COUNT = 32
E.MAX_DRAIN_PER_FRAME = 16
E.MAX_RECV_BUFFER_BYTES = 65536
E.MAX_CTRL_OUTBOUND = 16
E.ALLOWED_LOOPBACK_HOSTS = {
    ["127.0.0.1"] = true,
    ["localhost"] = true,
}

local function is_loopback_host(host)
    if type(host) ~= "string" then
        return false
    end
    local normalized = host:gsub("^%s+", ""):gsub("%s+$", ""):lower()
    return E.ALLOWED_LOOPBACK_HOSTS[normalized] == true
end

E.is_loopback_host = is_loopback_host

E.config = E.config or {
    enabled = true,
    host = E.DEFAULT_HOST,
    port = E.DEFAULT_PORT,
    fallback_file = E.DEFAULT_FALLBACK_FILE,
    fallback_path = nil,
    min_push_interval_s = E.DEFAULT_MIN_PUSH_INTERVAL_S,
    tcp_timeout_s = E.DEFAULT_TCP_TIMEOUT_S,
    tcp_heartbeat_interval_s = E.DEFAULT_TCP_HEARTBEAT_INTERVAL_S,
    reconnect_backoff_s = E.DEFAULT_RECONNECT_BACKOFF_S,
    fallback_write_interval_s = E.DEFAULT_FALLBACK_WRITE_INTERVAL_S,
    fallback_retry_backoff_s = E.DEFAULT_FALLBACK_RETRY_BACKOFF_S,
    connect_timeout_s = E.DEFAULT_CONNECT_TIMEOUT_S,
    always_write_file = false,
    hud_control_path = nil,
    hud_control_poll_interval_s = E.DEFAULT_HUD_CONTROL_POLL_INTERVAL_S,
}

E.stats = E.stats or {
    ticks = 0,
    tcp_sends = 0,
    tcp_errors = 0,
    tcp_recvs = 0,
    tcp_heartbeats = 0,
    ctrl_sends = 0,
    ctrl_dropped = 0,
    fallback_writes = 0,
    fallback_errors = 0,
    payload_errors = 0,
    diag_writes = 0,
    diag_errors = 0,
    pacing_reads = 0,
    pacing_errors = 0,
}
E._verified_win = false

E._socket = nil
E._socket_module = nil
E._socket_checked = false
E._socket_connecting = false
E._send_buffer = ""
E._send_pending_line = nil
E._send_buffer_started = false
E._last_buffered_payload = nil
E._recv_buffer = ""
E._ctrl_outbound = E._ctrl_outbound or {}
E._ctrl_send_seq = E._ctrl_send_seq or 0
E._frame_id = E._frame_id or 0
E._last_delivered_board_fp = nil
E._last_delivered_ui_fp = nil
E._last_delivered_phase = nil
E._last_export_ms = nil
E._last_send_ms = nil
E._last_seq_t = nil
E._next_connect_at = 0
E._connect_deadline = nil
E._last_payload = nil
E._last_pushed_phase = nil
E._last_fallback_state_key = nil
E._last_fallback_payload = nil
E._last_fallback_write_at = nil
E._pending_fallback_payload = nil
E._pending_fallback_state_key = nil
E._fallback_failure_count = 0
E._fallback_next_retry_at = 0
E._last_tick_t = nil
E._last_tcp_heartbeat_t = nil
E._cached_fp = nil
E._cached_payload = nil
E._cached_state_key = nil
E._cached_phase = nil
E._phase_cache_states = nil
E._phase_cache_state = nil
E._phase_cache_phase = nil
E._phase_cache_valid = false
E._last_non_terminal_phase = nil
E._deck_cache_key = nil
E._deck_cache_value = nil
E._hands_cache_key = nil
E._hands_cache_value = nil
E._run_cache_key = nil
E._run_cache_value = nil
E._blinds_cache_key = nil
E._blinds_cache_value = nil
E._cache_run_ref = nil
E._card_ids = setmetatable({}, { __mode = "k" })
E._card_id_next = nil
E._run_ref = nil
E._mod_dir = nil
E._hooks_installed = false
E._trigger_eval_hook_installed = false
E._trigger_status_hook_installed = false
E._scoring_capture_active = false
E._last_hand_joker_triggers = {}
E.last_error = nil
E._pacing_override = nil
E._pacing_last_read_at = nil
E._pacing_io_opens = 0
E._pacing_last_error = nil
E._prev_phase_ready = nil
E._prev_anim_idle = nil
E._pending_urgent_edge = false
-- Run lifecycle state (public-only control/reset/log/HUD side-channel).
E._run_generation = 0
E._run_start_kind = "unknown"
E._run_generation_pending = false
E._run_table_epoch = 0
E._start_run_hook_installed = false
E._run_hook_owner = nil
E._run_hook_table = nil
E._run_hook_wrappers = setmetatable({}, { __mode = "k" })
E._screenwipe_hook_wrappers = setmetatable({}, { __mode = "k" })
E._last_watch_fp = nil
E._watch_initialized = false

-- Forward declarations for helpers defined later but used by the fsd_meta
-- side-channel / pacing reader above the transport section.
local resolve_mod_dir
local now_seconds
local public_state_fingerprint
local refresh_pacing_mode_override
local flush_send_buffer
local stable_hash_hex
local run_lifecycle_snapshot

-- ---------------------------------------------------------------------------
-- Fixed-slot single-writer SPSC bus (_G.BALATRO_FSD_BUS)
-- ---------------------------------------------------------------------------
-- exporter_to_hud: Exporter writes, HUD reads/drains.
-- hud_to_exporter: HUD writes, Exporter reads/drains.
-- Pre-allocated 1-indexed ring buffer (SLOT_COUNT = 32); slots are overwritten
-- in-place with zero per-frame table allocation.

local function make_ring_buffer(slot_count)
    local slots = {}
    for i = 1, slot_count do
        slots[i] = {
            seq = 0,
            msg_type = "",
            frame_id = 0,
            board_fp = "",
            ui_fp = "",
            json = "",
        }
    end
    return {
        slot_count = slot_count,
        head = 1,
        tail = 1,
        count = 0,
        dropped = 0,
        slots = slots,
    }
end

local function init_bus()
    local g = _G
    local bus = g.BALATRO_FSD_BUS
    if type(bus) ~= "table" or bus.version ~= E.BUS_VERSION then
        bus = {
            version = E.BUS_VERSION,
            tcp_connected = false,
            last_inbound_t = 0,
            exporter_to_hud = make_ring_buffer(E.BUS_SLOT_COUNT),
            hud_to_exporter = make_ring_buffer(E.BUS_SLOT_COUNT),
        }
        g.BALATRO_FSD_BUS = bus
    else
        if type(bus.exporter_to_hud) ~= "table"
            or type(bus.exporter_to_hud.slots) ~= "table"
            or bus.exporter_to_hud.slot_count ~= E.BUS_SLOT_COUNT
        then
            bus.exporter_to_hud = make_ring_buffer(E.BUS_SLOT_COUNT)
        end
        if type(bus.hud_to_exporter) ~= "table"
            or type(bus.hud_to_exporter.slots) ~= "table"
            or bus.hud_to_exporter.slot_count ~= E.BUS_SLOT_COUNT
        then
            bus.hud_to_exporter = make_ring_buffer(E.BUS_SLOT_COUNT)
        end
        if type(bus.tcp_connected) ~= "boolean" then
            bus.tcp_connected = false
        end
        if type(bus.last_inbound_t) ~= "number" then
            bus.last_inbound_t = 0
        end
    end
    return bus
end

local function copy_slot_fields(dst, src)
    dst.seq = src.seq
    dst.msg_type = src.msg_type
    dst.frame_id = src.frame_id
    dst.board_fp = src.board_fp
    dst.ui_fp = src.ui_fp
    dst.json = src.json
end

local function ring_slot_index(ring, offset)
    local sc = ring.slot_count
    return ((ring.head - 1 + offset) % sc) + 1
end

local function is_priority_inbound(msg_type)
    return msg_type == "confirm_ack"
end

-- In-place SPSC write into exporter_to_hud. When full, drop the oldest
-- non-confirm_ack slot to preserve confirm_ack whenever possible.
local function bus_push_to_hud(seq, msg_type, frame_id, board_fp, ui_fp, json_line)
    local bus = init_bus()
    local ring = bus.exporter_to_hud
    local sc = ring.slot_count
    local slots = ring.slots
    local target = nil
    if ring.count >= sc then
        ring.dropped = (ring.dropped or 0) + 1
        local drop_offset = 0
        for off = 0, ring.count - 1 do
            local idx = ring_slot_index(ring, off)
            if not is_priority_inbound(slots[idx].msg_type) then
                drop_offset = off
                break
            end
        end
        if drop_offset == 0 then
            target = slots[ring.head]
            ring.head = (ring.head % sc) + 1
            ring.count = ring.count - 1
        else
            -- Compact forward in-place from drop_offset to count-1 (no allocs).
            for off = drop_offset, ring.count - 2 do
                local dst = slots[ring_slot_index(ring, off)]
                local src = slots[ring_slot_index(ring, off + 1)]
                copy_slot_fields(dst, src)
            end
            ring.tail = ring_slot_index(ring, ring.count - 1)
            target = slots[ring.tail]
            ring.count = ring.count - 1
        end
    else
        target = slots[ring.tail]
    end
    target.seq = tonumber(seq) or 0
    target.msg_type = type(msg_type) == "string" and msg_type or ""
    target.frame_id = tonumber(frame_id) or 0
    target.board_fp = type(board_fp) == "string" and board_fp or ""
    target.ui_fp = type(ui_fp) == "string" and ui_fp or ""
    target.json = type(json_line) == "string" and json_line or ""
    ring.tail = (ring.tail % sc) + 1
    ring.count = ring.count + 1
    return true
end

E.ensure_bus = init_bus
E.bus_push_to_hud = bus_push_to_hud
init_bus()

-- ---------------------------------------------------------------------------
-- JSON encoding (explicit null, array/object markers, deterministic keys)
-- ---------------------------------------------------------------------------

local NULL_MT = { __tostring = function() return "null" end }
local ARRAY_MT = { __json_array = true }
local OBJECT_MT = { __json_object = true }
local JSON_NULL = setmetatable({}, NULL_MT)
E.JSON_NULL = JSON_NULL

local function new_array(t)
    return setmetatable(t or {}, ARRAY_MT)
end

local function new_object(t)
    return setmetatable(t or {}, OBJECT_MT)
end

local function escape_string(s)
    s = tostring(s)
    local out = { '"' }
    for i = 1, #s do
        local b = string.byte(s, i)
        if b == 34 then
            out[#out + 1] = '\\"'
        elseif b == 92 then
            out[#out + 1] = "\\\\"
        elseif b == 8 then
            out[#out + 1] = "\\b"
        elseif b == 9 then
            out[#out + 1] = "\\t"
        elseif b == 10 then
            out[#out + 1] = "\\n"
        elseif b == 12 then
            out[#out + 1] = "\\f"
        elseif b == 13 then
            out[#out + 1] = "\\r"
        elseif b < 32 then
            out[#out + 1] = string.format("\\u%04x", b)
        else
            out[#out + 1] = string.char(b)
        end
    end
    out[#out + 1] = '"'
    return table.concat(out)
end

local function encode_number(x)
    if x ~= x then
        return '{"$f":"nan"}'
    elseif x == math.huge then
        return '{"$f":"inf"}'
    elseif x == -math.huge then
        return '{"$f":"-inf"}'
    end
    if x == 0 then
        return "0"
    end
    if x == math.floor(x) and math.abs(x) < 9007199254740992 then
        return string.format("%.0f", x)
    end
    return string.format("%.17g", x)
end

local function encode_value(value, depth, seen)
    local t = type(value)
    if value == nil or value == JSON_NULL then
        return "null"
    elseif t == "boolean" then
        return value and "true" or "false"
    elseif t == "number" then
        return encode_number(value)
    elseif t == "string" then
        return escape_string(value)
    elseif t ~= "table" then
        return "null"
    end
    if depth > 40 then
        return "null"
    end
    if seen[value] then
        return "null"
    end
    seen[value] = true

    local mt = getmetatable(value)
    local result
    if mt == NULL_MT then
        result = "null"
    elseif mt == ARRAY_MT then
        local parts = {}
        local n = #value
        for i = 1, n do
            local item = value[i]
            if item == nil then
                item = JSON_NULL
            end
            parts[i] = encode_value(item, depth + 1, seen)
        end
        result = "[" .. table.concat(parts, ",") .. "]"
    else
        local keys = {}
        for k, v in pairs(value) do
            if v ~= nil and (type(k) == "string" or type(k) == "number") then
                keys[#keys + 1] = k
            end
        end
        table.sort(keys, function(a, b)
            return tostring(a) < tostring(b)
        end)
        local parts = {}
        for i = 1, #keys do
            local k = keys[i]
            parts[#parts + 1] = escape_string(tostring(k))
                .. ":"
                .. encode_value(value[k], depth + 1, seen)
        end
        result = "{" .. table.concat(parts, ",") .. "}"
    end
    seen[value] = nil
    return result
end

function E.encode_json(value)
    return encode_value(value, 0, {})
end

-- ---------------------------------------------------------------------------
-- Value helpers
-- ---------------------------------------------------------------------------

local function is_table(v)
    return type(v) == "table"
end

local function finite_or(v, default)
    if type(v) == "number" and v == v and v ~= math.huge and v ~= -math.huge then
        return v
    end
    return default
end

local function number_or(v, default)
    if type(v) == "number" then
        return v
    end
    if type(v) == "string" then
        local n = tonumber(v)
        if n ~= nil then
            return n
        end
    end
    return default
end

local function int_or(v, default)
    local n = number_or(v, nil)
    if n == nil or n ~= n or n == math.huge or n == -math.huge then
        return default
    end
    return math.floor(n)
end

local function area_cards(area)
    if is_table(area) and is_table(area.cards) then
        return area.cards
    end
    return {}
end

local function center_key(card)
    if not is_table(card) then
        return ""
    end
    local cfg = card.config
    if is_table(cfg) then
        if is_table(cfg.center) and type(cfg.center.key) == "string" then
            return cfg.center.key
        end
        if type(cfg.center_key) == "string" and cfg.center_key ~= "" then
            return cfg.center_key
        end
    end
    if type(card.key) == "string" then
        return card.key
    end
    return ""
end

local function ability_of(card)
    if is_table(card) and is_table(card.ability) then
        return card.ability
    end
    return {}
end

local SUIT_NAMES = {
    H = "Hearts",
    D = "Diamonds",
    C = "Clubs",
    S = "Spades",
    Hearts = "Hearts",
    Diamonds = "Diamonds",
    Clubs = "Clubs",
    Spades = "Spades",
    hearts = "Hearts",
    diamonds = "Diamonds",
    clubs = "Clubs",
    spades = "Spades",
}
local SUIT_LETTERS = {
    Hearts = "H",
    Diamonds = "D",
    Clubs = "C",
    Spades = "S",
}

local function normalize_suit(value)
    if type(value) ~= "string" or value == "" then
        return nil
    end
    return SUIT_NAMES[value] or SUIT_NAMES[value:sub(1, 1):upper()]
end

local RANK_NAMES = {
    ["2"] = "2",
    ["3"] = "3",
    ["4"] = "4",
    ["5"] = "5",
    ["6"] = "6",
    ["7"] = "7",
    ["8"] = "8",
    ["9"] = "9",
    ["10"] = "10",
    T = "10",
    J = "Jack",
    Q = "Queen",
    K = "King",
    A = "Ace",
    Jack = "Jack",
    Queen = "Queen",
    King = "King",
    Ace = "Ace",
    jack = "Jack",
    queen = "Queen",
    king = "King",
    ace = "Ace",
}
local RANK_LETTERS = {
    ["2"] = "2",
    ["3"] = "3",
    ["4"] = "4",
    ["5"] = "5",
    ["6"] = "6",
    ["7"] = "7",
    ["8"] = "8",
    ["9"] = "9",
    ["10"] = "T",
    Jack = "J",
    Queen = "Q",
    King = "K",
    Ace = "A",
}
local RANK_DECK_ORDER = {
    ["2"] = 2,
    ["3"] = 3,
    ["4"] = 4,
    ["5"] = 5,
    ["6"] = 6,
    ["7"] = 7,
    ["8"] = 8,
    ["9"] = 9,
    ["10"] = 10,
    Jack = 11,
    Queen = 12,
    King = 13,
    Ace = 14,
}

local function normalize_rank(value)
    if value == nil then
        return nil
    end
    if type(value) == "number" then
        if value == math.floor(value) then
            value = string.format("%.0f", value)
        else
            value = tostring(value)
        end
    end
    if type(value) ~= "string" or value == "" then
        return nil
    end
    return RANK_NAMES[value] or RANK_NAMES[value:upper()] or RANK_NAMES[value:sub(1, 1):upper()]
end

local function card_base(card)
    if is_table(card) and is_table(card.base) then
        return card.base
    end
    return nil
end

local function card_is_playing(card, key)
    if card_base(card) ~= nil then
        return true
    end
    if type(card) == "table" and is_table(card.config) then
        if type(card.config.card_key) == "string" and card.config.card_key ~= "" then
            return true
        end
        if is_table(card.config.card) then
            return true
        end
    end
    return key == "c_base" or key == "m_bonus" or key == "m_mult" or key == "m_wild"
        or key == "m_glass" or key == "m_steel" or key == "m_stone"
        or key == "m_gold" or key == "m_lucky"
end

local function card_suit_rank(card)
    local base = card_base(card)
    local suit_raw = base and base.suit or nil
    local rank_raw = base and base.value or nil
    if is_table(card) and is_table(card.config) and is_table(card.config.card) then
        if suit_raw == nil then
            suit_raw = card.config.card.suit
        end
        if rank_raw == nil then
            rank_raw = card.config.card.value
        end
    end
    return normalize_suit(suit_raw), normalize_rank(rank_raw)
end

local function card_front_key(card, key, suit, rank, is_stone)
    if is_stone then
        return nil
    end
    if not card_is_playing(card, key) then
        return nil
    end
    if is_table(card) and is_table(card.config) then
        local raw = card.config.card_key
        if type(raw) == "string" and raw:match("^[HDCS]_[2-9TJQKA]$") then
            return raw
        end
    end
    local base = card_base(card)
    if base and is_table(base.front) and type(base.front.key) == "string" then
        return base.front.key
    end
    if base and type(base.front) == "string" and base.front:match("^[HDCS]_[2-9TJQKA]$") then
        return base.front
    end
    if suit ~= nil and rank ~= nil then
        local sl = SUIT_LETTERS[suit]
        local rl = RANK_LETTERS[rank]
        if sl ~= nil and rl ~= nil then
            return sl .. "_" .. rl
        end
    end
    return nil
end

local function card_edition(card)
    local ed = card and card.edition
    if is_table(ed) then
        ed = ed.type or ed.key or ed.name
    end
    if type(ed) ~= "string" or ed == "" then
        return nil
    end
    local low = ed:lower()
    if low == "holographic" then
        low = "holo"
    end
    if low == "foil" or low == "holo" or low == "polychrome" or low == "negative" then
        return low
    end
    return nil
end

local function card_seal(card)
    local seal = card and card.seal
    if type(seal) ~= "string" or seal == "" then
        return nil
    end
    local low = seal:lower()
    if low == "red" then
        return "Red"
    elseif low == "blue" then
        return "Blue"
    elseif low == "purple" then
        return "Purple"
    elseif low == "gold" then
        return "Gold"
    end
    return nil
end

local CARD_SHAPES = {
    j_half = "half",
    j_photograph = "photograph",
    j_square = "square",
    j_wee = "wee",
}

local function card_shape(key)
    return CARD_SHAPES[key] or JSON_NULL
end

local function wheel_flipped(card)
    local ab = ability_of(card)
    return ab.wheel_flipped == true or (is_table(card) and card.wheel_flipped == true)
end

local function card_facing_back(card)
    return is_table(card) and card.facing == "back"
end

local function card_shows_face(card, area_name)
    if not card_facing_back(card) then
        return true
    end
    return area_name == "hand" and not wheel_flipped(card)
end

local function card_shaking(card)
    if not is_table(card) then
        return false
    end
    if card.juice == true then
        return true
    end
    return type(card.juice) == "table"
end

local function card_pinned(card)
    local ab = ability_of(card)
    return (is_table(card) and card.pinned == true) or ab.pinned == true
end

local function card_eternal(card)
    return ability_of(card).eternal == true
end

local function card_sellable(card, area_name)
    if area_name ~= "jokers" and area_name ~= "consumables" then
        return false
    end
    return not card_eternal(card)
end

local function card_view_id(card)
    if not is_table(card) then
        return 1
    end
    local existing = E._card_ids[card]
    if existing ~= nil then
        return existing
    end
    if E._card_id_next == nil then
        local base = (os.time and (os.time() % 900000) or 0) * 1000 + 1000000
        E._card_id_next = base
    end
    E._card_id_next = E._card_id_next + 1
    if E._card_id_next >= 9007199254740000 then
        E._card_id_next = 1000001
    end
    E._card_ids[card] = E._card_id_next
    return E._card_id_next
end

local function clear_section_caches()
    E._deck_cache_key = nil
    E._deck_cache_value = nil
    E._hands_cache_key = nil
    E._hands_cache_value = nil
    E._run_cache_key = nil
    E._run_cache_value = nil
    E._blinds_cache_key = nil
    E._blinds_cache_value = nil
    E._cache_run_ref = nil
end

local function reset_card_ids(g)
    local game = is_table(g) and g.GAME or nil
    if game ~= E._run_ref then
        local had_run = E._run_ref ~= nil
        E._run_ref = game
        E._run_table_epoch = (E._run_table_epoch or 0) + 1
        if E._run_generation_pending then
            -- start_run hook already counted this transition; consume pending.
            E._run_generation_pending = false
        elseif had_run then
            -- Fallback boundary when the start_run hook is unavailable/missed:
            -- a replaced G.GAME table marks a run transition (kind unknown).
            E._run_generation = math.max(0, math.floor(number_or(E._run_generation, 0))) + 1
            E._run_start_kind = "unknown"
            E._last_watch_fp = nil
        end
        E._card_ids = setmetatable({}, { __mode = "k" })
        E._card_id_next = nil
        E._verified_win = false
        E._last_hand_joker_triggers = {}
        clear_section_caches()
    end
end

-- ---------------------------------------------------------------------------
-- Ability / stickers / card serialization
-- ---------------------------------------------------------------------------

local ABILITY_NUM_FIELDS = {
    "mult",
    "h_mult",
    "h_x_mult",
    "h_dollars",
    "p_dollars",
    "t_mult",
    "t_chips",
    "x_mult",
    "h_size",
    "d_size",
    "extra_value",
    "perma_bonus",
    "bonus",
    "hands_played_at_create",
}
local ABILITY_OPTIONAL_NUM_FIELDS = {
    "invis_rounds",
    "caino_xmult",
    "yorick_discards",
    "burnt_hand",
    "loyalty_remaining",
}
local ABILITY_OPTIONAL_BOOL_FIELDS = {
    "couponed",
    "played_this_ante",
    "perma_debuff",
    "queue_negative_removal",
}

local function extra_scalar(v)
    local t = type(v)
    if t == "number" or t == "string" or t == "boolean" then
        return v
    end
    if is_table(v) then
        local out = new_object()
        for k, item in pairs(v) do
            if type(k) == "string" or type(k) == "number" then
                local st = type(item)
                if st == "number" or st == "string" or st == "boolean" then
                    out[tostring(k)] = item
                end
            end
        end
        return out
    end
    return JSON_NULL
end

local function build_ability(card)
    local ab = ability_of(card)
    local out = new_object()
    for i = 1, #ABILITY_NUM_FIELDS do
        local k = ABILITY_NUM_FIELDS[i]
        local v = ab[k]
        out[k] = type(v) == "number" and v or 0
    end
    if ab.extra == nil then
        out.extra = JSON_NULL
    elseif type(ab.extra) == "table" then
        out.extra = extra_scalar(ab.extra)
    elseif type(ab.extra) == "number" or type(ab.extra) == "string" or type(ab.extra) == "boolean" then
        out.extra = ab.extra
    else
        out.extra = JSON_NULL
    end
    out.forced_selection = (ab.forced_selection == true) and true or JSON_NULL
    for i = 1, #ABILITY_OPTIONAL_NUM_FIELDS do
        local k = ABILITY_OPTIONAL_NUM_FIELDS[i]
        if type(ab[k]) == "number" then
            out[k] = ab[k]
        end
    end
    if ab.to_do_poker_hand ~= nil then
        local hand = ab.to_do_poker_hand
        if is_table(hand) then
            hand = hand.name or hand.key
        end
        if type(hand) == "string" then
            out.to_do_poker_hand = hand
        end
    end
    for i = 1, #ABILITY_OPTIONAL_BOOL_FIELDS do
        local k = ABILITY_OPTIONAL_BOOL_FIELDS[i]
        if ab[k] == true then
            out[k] = true
        end
    end
    return out
end

local function build_stickers(card)
    local ab = ability_of(card)
    local perishable = ab.perishable == true
        or (type(ab.perish_tally) == "number" and ab.perish_tally > 0)
    local out = new_object()
    out.eternal = ab.eternal == true
    out.perishable = perishable
    if perishable and type(ab.perish_tally) == "number" then
        out.perish_tally = ab.perish_tally
    else
        out.perish_tally = JSON_NULL
    end
    out.rental = ab.rental == true
    out.pinned = card_pinned(card)
    return out
end

local function build_card(card, area_name)
    local key = center_key(card)
    local base = card_base(card)
    local is_stone = key == "m_stone"
    local suit, rank = card_suit_rank(card)
    local front = card_front_key(card, key, suit, rank, is_stone)
    local ab = ability_of(card)
    local face_down = card_facing_back(card)
    local hidden = not card_shows_face(card, area_name)
    local out = new_object()
    out.id = card_view_id(card)
    out.face_down = face_down
    if hidden then
        out.key = JSON_NULL
        out.front = JSON_NULL
        out.suit = JSON_NULL
        out.rank = JSON_NULL
        out.edition = JSON_NULL
        out.seal = JSON_NULL
        out.debuff = JSON_NULL
        out.cost = JSON_NULL
        out.sell_cost = JSON_NULL
        out.stickers = JSON_NULL
        out.ability = JSON_NULL
    else
        out.key = key
        if is_stone then
            out.front = JSON_NULL
            out.suit = JSON_NULL
            out.rank = JSON_NULL
        else
            out.front = front ~= nil and front or JSON_NULL
            out.suit = suit ~= nil and suit or JSON_NULL
            out.rank = rank ~= nil and rank or JSON_NULL
        end
        local edition = card_edition(card)
        local seal = card_seal(card)
        out.edition = edition ~= nil and edition or JSON_NULL
        out.seal = seal ~= nil and seal or JSON_NULL
        out.debuff = card.debuff == true
        out.cost = finite_or(card.cost, 0)
        out.sell_cost = finite_or(card.sell_cost, 0)
        out.stickers = build_stickers(card)
        out.ability = build_ability(card)
    end
    out.shape = card_shape(key)
    out.sellable = card_sellable(card, area_name)
    out.shaking = card_shaking(card)
    out.forced = ab.forced_selection == true
    return out
end

local function build_cards(area, area_name)
    local out = new_array()
    local cards = area_cards(area)
    for i = 1, #cards do
        out[i] = build_card(cards[i], area_name)
    end
    return out
end

-- ---------------------------------------------------------------------------
-- Deck view
-- ---------------------------------------------------------------------------

local DECK_SUIT_ORDER = { Spades = 0, Hearts = 1, Clubs = 2, Diamonds = 3 }

local function build_deck_entry(card, remaining)
    local key = center_key(card)
    local is_stone = key == "m_stone"
    local suit, rank = card_suit_rank(card)
    local front = card_front_key(card, key, suit, rank, is_stone)
    local edition = card_edition(card)
    local seal = card_seal(card)
    local ab = ability_of(card)
    local out = new_object()
    out.key = key
    if is_stone then
        out.front = JSON_NULL
        out.rank = JSON_NULL
    else
        out.front = front ~= nil and front or JSON_NULL
        out.rank = rank ~= nil and rank or JSON_NULL
    end
    out.suit = suit ~= nil and suit or JSON_NULL
    out.edition = edition ~= nil and edition or JSON_NULL
    out.seal = seal ~= nil and seal or JSON_NULL
    out.perma_bonus = finite_or(ab.perma_bonus, 0)
    out.remaining = remaining == true
    return out
end

local function build_deck(g)
    local entries = {}
    local sources = {
        { area = g and g.deck, name = "deck" },
        { area = g and g.hand, name = "hand" },
        { area = g and g.play, name = "play" },
        { area = g and g.discard, name = "discard" },
    }
    for s = 1, #sources do
        local cards = area_cards(sources[s].area)
        local area_name = sources[s].name
        for i = 1, #cards do
            local card = cards[i]
            local key = center_key(card)
            local is_stone = key == "m_stone"
            local suit, rank = card_suit_rank(card)
            local front = card_front_key(card, key, suit, rank, is_stone)
            local edition = card_edition(card)
            local seal = card_seal(card)
            local ab = ability_of(card)
            local remaining = area_name == "deck" or wheel_flipped(card)
            local entry = build_deck_entry(card, remaining)
            local suit_row = suit ~= nil and DECK_SUIT_ORDER[suit] or 4
            local rank_order = 0
            if not is_stone and rank ~= nil then
                rank_order = RANK_DECK_ORDER[rank] or 0
            end
            local tie = table.concat({
                tostring(key),
                tostring(front or ""),
                tostring(suit or ""),
                tostring(rank or ""),
                tostring(edition or ""),
                tostring(seal or ""),
                tostring(finite_or(ab.perma_bonus, 0)),
            }, "|")
            entries[#entries + 1] = {
                entry = entry,
                suit = suit_row,
                rank = rank_order,
                tie = tie,
            }
        end
    end
    table.sort(entries, function(a, b)
        if a.suit ~= b.suit then
            return a.suit < b.suit
        end
        if a.rank ~= b.rank then
            return a.rank > b.rank
        end
        return a.tie < b.tie
    end)
    local out = new_array()
    for i = 1, #entries do
        out[i] = entries[i].entry
    end
    return out
end

-- ---------------------------------------------------------------------------
-- Round cards, blind, blinds, hands, shop, pack
-- ---------------------------------------------------------------------------

local HAND_NAMES = {
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
}

local ROUND_JOKER_GATES = {
    { name = "The Idol", key = "j_idol" },
    { name = "Mail-In Rebate", key = "j_mail" },
    { name = "Ancient Joker", key = "j_ancient" },
    { name = "Castle", key = "j_castle" },
}

local function card_matches_joker(card, name, key)
    if center_key(card) == key then
        return true
    end
    local ab = ability_of(card)
    if ab.name == name then
        return true
    end
    if is_table(card) and card.label == name then
        return true
    end
    if is_table(card) and is_table(card.config) and is_table(card.config.center)
        and card.config.center.name == name then
        return true
    end
    return false
end

local function round_joker_shown(g, name, key)
    local areas = {
        g and g.jokers,
        g and g.shop_jokers,
        g and g.pack_cards,
    }
    for a = 1, #areas do
        local cards = area_cards(areas[a])
        for i = 1, #cards do
            local card = cards[i]
            if not card_facing_back(card) and card_matches_joker(card, name, key) then
                return true
            end
        end
    end
    return false
end

local function read_round_card(g, field)
    local cr = is_table(g and g.GAME) and g.GAME.current_round or nil
    if not is_table(cr) then
        return nil
    end
    local raw = cr[field]
    if raw == nil and field == "idol_card" then
        raw = cr.idol
    elseif raw == nil and field == "mail_card" then
        raw = cr.mail
    elseif raw == nil and field == "ancient_card" then
        raw = cr.ancient
    elseif raw == nil and field == "castle_card" then
        raw = cr.castle
    end
    return raw
end

local function add_round_cards(g, current_round)
    local cr = is_table(g and g.GAME) and g.GAME.current_round or {}
    for i = 1, #ROUND_JOKER_GATES do
        local gate = ROUND_JOKER_GATES[i]
        if round_joker_shown(g, gate.name, gate.key) then
            if gate.name == "The Idol" then
                local raw = read_round_card(g, "idol_card")
                local suit, rank = nil, nil
                if is_table(raw) then
                    suit = normalize_suit(raw.suit)
                    rank = normalize_rank(raw.rank or raw.value)
                elseif type(raw) == "string" then
                    suit = normalize_suit(raw)
                end
                if suit == nil then
                    suit = normalize_suit(cr.idol_suit)
                end
                if rank == nil then
                    rank = normalize_rank(cr.idol_rank)
                end
                if suit ~= nil or rank ~= nil then
                    local obj = new_object()
                    obj.suit = suit ~= nil and suit or JSON_NULL
                    obj.rank = rank ~= nil and rank or JSON_NULL
                    current_round.idol_card = obj
                end
            elseif gate.name == "Mail-In Rebate" then
                local raw = read_round_card(g, "mail_card")
                local rank = nil
                if is_table(raw) then
                    rank = normalize_rank(raw.rank or raw.value)
                elseif type(raw) == "string" or type(raw) == "number" then
                    rank = normalize_rank(raw)
                end
                if rank == nil then
                    rank = normalize_rank(cr.mail_rank)
                end
                if rank ~= nil then
                    local obj = new_object()
                    obj.rank = rank
                    current_round.mail_card = obj
                end
            elseif gate.name == "Ancient Joker" then
                local raw = read_round_card(g, "ancient_card")
                local suit = nil
                if is_table(raw) then
                    suit = normalize_suit(raw.suit)
                elseif type(raw) == "string" then
                    suit = normalize_suit(raw)
                end
                if suit == nil then
                    suit = normalize_suit(cr.ancient_suit)
                end
                local obj = new_object()
                obj.suit = suit ~= nil and suit or JSON_NULL
                current_round.ancient_card = obj
            elseif gate.name == "Castle" then
                local raw = read_round_card(g, "castle_card")
                local suit = nil
                if is_table(raw) then
                    suit = normalize_suit(raw.suit)
                elseif type(raw) == "string" then
                    suit = normalize_suit(raw)
                end
                if suit == nil then
                    suit = normalize_suit(cr.castle_suit)
                end
                if suit ~= nil then
                    local obj = new_object()
                    obj.suit = suit
                    current_round.castle_card = obj
                end
            end
        end
    end
end

local function normalize_hand_name(value)
    if is_table(value) then
        value = value.name or value.key
    end
    if type(value) ~= "string" then
        return nil
    end
    for i = 1, #HAND_NAMES do
        if HAND_NAMES[i] == value then
            return value
        end
    end
    return value
end

local function sorted_eye_hands(raw)
    local out = {}
    local seen = {}
    local function add(v)
        v = normalize_hand_name(v)
        if v ~= nil and not seen[v] then
            seen[v] = true
            out[#out + 1] = v
        end
    end
    if is_table(raw) then
        local is_seq = #raw > 0
        if is_seq then
            for i = 1, #raw do
                add(raw[i])
            end
        else
            for k, v in pairs(raw) do
                if v == true or type(v) == "string" then
                    add(k)
                elseif v ~= false and v ~= nil then
                    add(v)
                end
            end
        end
    end
    table.sort(out)
    local arr = new_array()
    for i = 1, #out do
        arr[i] = out[i]
    end
    return arr
end

local function build_blind(g)
    local game = g and g.GAME
    if not is_table(game) or not is_table(game.blind) then
        return JSON_NULL
    end
    local b = game.blind
    local bcfg = nil
    if is_table(b.config) and is_table(b.config.blind) then
        bcfg = b.config.blind
    end
    local key = bcfg and bcfg.key or b.key
    if type(key) ~= "string" or key == "" then
        return JSON_NULL
    end
    local name = bcfg and bcfg.name or b.name
    if (type(name) ~= "string" or name == "") and is_table(g.P_BLINDS) and is_table(g.P_BLINDS[key]) then
        name = g.P_BLINDS[key].name
    end
    local out = new_object()
    out.key = key
    out.name = type(name) == "string" and name or ""
    out.chips = finite_or(b.chips, 0)
    out.mult = number_or(b.mult, bcfg and number_or(bcfg.mult, 0) or 0)
    out.dollars = number_or(b.dollars, bcfg and number_or(bcfg.dollars, 0) or 0)
    local is_boss = b.boss == true
    if not is_boss and bcfg ~= nil and bcfg.boss ~= nil and key ~= "bl_small" and key ~= "bl_big" then
        is_boss = true
    end
    out.boss = is_boss
    out.disabled = b.disabled == true
    -- Vanilla The Eye stores played hand types on `G.GAME.blind.hands` as a
    -- hand-name -> bool map (blind.lua `self.hands`); sim PlayerView exposes
    -- the true entries as `eye_hands`. Accept all public spellings.
    local eye_raw = b.eye_hands or b.triggered_hands or b.hands
        or (is_table(game.current_round) and game.current_round.eye_hands)
    out.eye_hands = sorted_eye_hands(eye_raw)
    local mouth = b.mouth_hand or b.only_hand or (is_table(game.current_round) and game.current_round.mouth_hand)
    mouth = normalize_hand_name(mouth)
    out.mouth_hand = mouth ~= nil and mouth or JSON_NULL
    return out
end

local function blind_amount(g, ante)
    local fn = rawget(_G, "get_blind_amount")
    if type(fn) == "function" then
        local ok, value = pcall(fn, ante)
        local n = ok and number_or(value, nil) or nil
        if n ~= nil and n == n and n ~= math.huge then
            return n
        end
    end
    local scaling = 1
    if is_table(g and g.GAME) and is_table(g.GAME.modifiers) then
        scaling = int_or(g.GAME.modifiers.scaling, 1)
    end
    scaling = math.max(1, math.min(3, scaling))
    local tables = {
        [1] = { 100, 100, 300, 800, 2000, 5000, 11000, 20000, 35000, 50000, 110000 },
        [2] = { 100, 100, 300, 900, 2600, 8000, 20000, 36000, 60000, 100000, 230000 },
        [3] = { 100, 100, 300, 1000, 3200, 9000, 25000, 60000, 110000, 200000, 460000 },
    }
    -- Row starts at ante -1 (index 1), so ante 1 is row[3] (300).
    local idx = int_or(ante, 1) + 2
    local row = tables[scaling]
    if idx < 1 then
        idx = 1
    end
    if idx > #row then
        idx = #row
    end
    return row[idx]
end

local function read_choice(choices, slot)
    if not is_table(choices) then
        return nil
    end
    local v = choices[slot]
    if v == nil then
        v = choices[slot:lower()]
    end
    if v == nil then
        v = choices[slot:upper()]
    end
    if is_table(v) then
        v = v.key or (is_table(v.config) and is_table(v.config.center) and v.config.center.key) or v.name
    end
    if type(v) == "string" and v ~= "" then
        return v
    end
    return nil
end

local function read_blind_tag(tags, slot)
    if not is_table(tags) then
        return nil
    end
    local v = tags[slot]
    if v == nil then
        v = tags[slot:lower()]
    end
    if v == nil and slot == "Small" then
        v = tags[1]
    elseif v == nil and slot == "Big" then
        v = tags[2]
    end
    if is_table(v) then
        v = v.key or (is_table(v.config) and is_table(v.config.center) and v.config.center.key) or v.id
    end
    if type(v) == "string" and v ~= "" then
        return v
    end
    return nil
end

local function read_orbital_hand(g, ante, slot)
    local game = g and g.GAME
    if not is_table(game) or not is_table(game.orbital_choices) then
        return nil
    end
    local choices = game.orbital_choices
    local entry = choices[tostring(ante)] or choices[ante]
    if not is_table(entry) then
        return nil
    end
    local v = entry[slot] or entry[slot:lower()] or entry[slot:upper()]
    if is_table(v) then
        v = v.name or v.key
    end
    return normalize_hand_name(v)
end

local function build_blinds(g)
    local game = g and g.GAME
    local rr = is_table(game) and is_table(game.round_resets) and game.round_resets or {}
    local ante = number_or(rr.ante, 1)
    local base = blind_amount(g, ante)
    local scaling = 1
    if is_table(game) and is_table(game.modifiers) then
        scaling = number_or(game.modifiers.scaling, 1)
    end
    local ante_scaling = 1
    if is_table(game) and is_table(game.starting_params) then
        ante_scaling = number_or(game.starting_params.ante_scaling, 1)
    end
    local out = new_object()
    local slots = { "Small", "Big", "Boss" }
    for i = 1, #slots do
        local slot = slots[i]
        local key = read_choice(rr.blind_choices, slot)
        if key == nil and slot == "Small" then
            key = "bl_small"
        elseif key == nil and slot == "Big" then
            key = "bl_big"
        end
        local state = rr.blind_states and (rr.blind_states[slot] or rr.blind_states[slot:lower()])
        if type(state) ~= "string" or state == "" then
            state = "Upcoming"
        end
        local blind_cfg = nil
        if key ~= nil and is_table(g) and is_table(g.P_BLINDS) and is_table(g.P_BLINDS[key]) then
            blind_cfg = g.P_BLINDS[key]
        end
        local mult = 1
        if blind_cfg ~= nil then
            mult = number_or(blind_cfg.mult, slot == "Boss" and 2 or (slot == "Big" and 1.5 or 1))
        elseif slot == "Big" then
            mult = 1.5
        elseif slot == "Boss" then
            mult = 2
        end
        local chips = JSON_NULL
        if key ~= nil then
            chips = math.floor(base * mult * ante_scaling)
        end
        local tag = nil
        if slot ~= "Boss" then
            tag = read_blind_tag(rr.blind_tags, slot)
        end
        local orbital = nil
        if tag == "tag_orbital" then
            orbital = read_orbital_hand(g, ante, slot)
        end
        local obj = new_object()
        obj.key = key ~= nil and key or JSON_NULL
        obj.state = state
        obj.chips = chips
        obj.tag = tag ~= nil and tag or JSON_NULL
        obj.orbital_hand = orbital ~= nil and orbital or JSON_NULL
        out[slot] = obj
    end
    return out
end

local function build_hands(g)
    local hands = is_table(g and g.GAME) and is_table(g.GAME.hands) and g.GAME.hands or {}
    local out = new_object()
    for i = 1, #HAND_NAMES do
        local name = HAND_NAMES[i]
        local row = is_table(hands[name]) and hands[name] or {}
        local obj = new_object()
        obj.level = number_or(row.level, 1)
        obj.chips = number_or(row.chips, 0)
        obj.mult = number_or(row.mult, 0)
        obj.played = number_or(row.played, 0)
        obj.played_this_round = number_or(row.played_this_round, 0)
        obj.visible = row.visible == true
        out[name] = obj
    end
    return out
end

local function shop_has_cards(area)
    return is_table(area) and is_table(area.cards) and #area.cards > 0
end

local function shop_open(g, phase)
    if not is_table(g) then
        return false
    end
    if phase == "shop" then
        return true
    end
    if phase == "pack_opening" then
        if g.shop ~= nil then
            return true
        end
        if shop_has_cards(g.shop_jokers) or shop_has_cards(g.shop_vouchers) or shop_has_cards(g.shop_booster) then
            return true
        end
    end
    return false
end

local function build_shop(g, phase)
    if not is_table(g) or not shop_open(g, phase) then
        return JSON_NULL
    end
    local out = new_object()
    out.jokers = build_cards(g.shop_jokers, "shop_jokers")
    out.vouchers = build_cards(g.shop_vouchers, "shop_vouchers")
    out.boosters = build_cards(g.shop_booster, "shop_booster")
    return out
end

local function infer_pack_kind(g)
    local game = g and g.GAME
    if is_table(game) then
        local direct = game.pack_kind or game.current_pack_kind or game.booster_kind
        if type(direct) == "string" and direct ~= "" then
            return direct
        end
        if is_table(game.pack) and type(game.pack.kind) == "string" then
            return game.pack.kind
        end
        if is_table(game.booster) and type(game.booster.kind) == "string" then
            return game.booster.kind
        end
    end
    local cards = area_cards(g and g.pack_cards)
    if #cards > 0 then
        local card = cards[1]
        local key = center_key(card)
        local ab = ability_of(card)
        local set = ab.set
        if set == "Tarot" then
            return "Arcana"
        elseif set == "Planet" then
            return "Celestial"
        elseif set == "Spectral" then
            return "Spectral"
        end
        if key == "c_base" or key:match("^m_") or card_is_playing(card, key) then
            return "Standard"
        end
        if set == "Joker" or key:sub(1, 2) == "j_" then
            return "Buffoon"
        end
    end
    return "Standard"
end

local function build_pack(g, phase)
    if phase ~= "pack_opening" then
        return JSON_NULL
    end
    local game = g and g.GAME
    local choices = 0
    if is_table(game) then
        if type(game.pack_choices) == "number" then
            choices = game.pack_choices
        elseif is_table(game.pack) and type(game.pack.choices_remaining) == "number" then
            choices = game.pack.choices_remaining
        end
    end
    local out = new_object()
    out.kind = infer_pack_kind(g)
    out.choices_remaining = finite_or(choices, 0)
    out.cards = build_cards(g and g.pack_cards, "pack_cards")
    return out
end

-- ---------------------------------------------------------------------------
-- Top-level sections
-- ---------------------------------------------------------------------------

local PHASE_BY_STATE = {
    BLIND_SELECT = "blind_select",
    SELECTING_HAND = "selecting_hand",
    ROUND_EVAL = "round_eval",
    SHOP = "shop",
    SMODS_BOOSTER_OPENED = "pack_opening",
    BOOSTER_OPENED = "pack_opening",
    PACK_OPENING = "pack_opening",
    TAROT_PACK = "pack_opening",
    PLANET_PACK = "pack_opening",
    SPECTRAL_PACK = "pack_opening",
    STANDARD_PACK = "pack_opening",
    BUFFOON_PACK = "pack_opening",
    GAME_OVER = "game_over",
    GAME_WON = "game_over",
    blind_select = "blind_select",
    selecting_hand = "selecting_hand",
    round_eval = "round_eval",
    shop = "shop",
    pack_opening = "pack_opening",
}

local DEFAULT_ACTIVE_PHASE = "selecting_hand"
E.DEFAULT_ACTIVE_PHASE = DEFAULT_ACTIVE_PHASE

local TERMINAL_STATE_NAMES = {
    GAME_OVER = true,
    GAME_WON = true,
}

-- Public non-run states (main menu / splash) are not part of the canonical
-- PhaseKind vocabulary, so the PlayerView `phase` field stays schema-safe
-- (last active phase / default) while `fsd_meta.inactive_phase` carries the
-- explicit menu/splash signal for LiveStateSource and the agent.
local INACTIVE_PHASE_BY_STATE = {
    MENU = "menu",
    SPLASH = "splash",
}

-- Raw G.STATE names that represent in-between animation/flow frames.  The
-- schema-safe phase field falls back to the last active phase, but these
-- frames must never advertise actionable/ready state.
local TRANSITIONAL_RAW_STATES = {
    HAND_PLAYED = true,
    DRAW_TO_HAND = true,
    NEW_ROUND = true,
    PLAY_TAROT = true,
    MENU = true,
    SPLASH = true,
    TUTORIAL = true,
    SANDBOX = true,
    DEMO_CTA = true,
}

local PACK_RAW_STATES = {
    SMODS_BOOSTER_OPENED = true,
    BOOSTER_OPENED = true,
    PACK_OPENING = true,
    TAROT_PACK = true,
    PLANET_PACK = true,
    SPECTRAL_PACK = true,
    STANDARD_PACK = true,
    BUFFOON_PACK = true,
}

local function resolve_state_name(g)
    local state_name = nil
    if is_table(g) and is_table(g.STATES) then
        for name, value in pairs(g.STATES) do
            if value == g.STATE then
                state_name = name
                break
            end
        end
    end
    if state_name == nil and is_table(g) and type(g.STATE) == "string" then
        state_name = g.STATE
    end
    return state_name
end

local function is_terminal_state(g, state_name)
    if not is_table(g) or type(state_name) ~= "string" then
        return false
    end
    local upper = state_name:upper()
    if not TERMINAL_STATE_NAMES[upper] then
        return false
    end
    if is_table(g.STATES) and g.STATES[upper] ~= nil then
        return g.STATE == g.STATES[upper]
    end
    return type(g.STATE) == "string" and g.STATE:upper() == upper
end

local function resolve_inactive_phase(g)
    if not is_table(g) then
        return nil
    end
    local state_name = resolve_state_name(g)
    if type(state_name) ~= "string" then
        return nil
    end
    local upper = state_name:upper()
    if TERMINAL_STATE_NAMES[upper] then
        return nil
    end
    return INACTIVE_PHASE_BY_STATE[upper]
end
E._resolve_inactive_phase = resolve_inactive_phase

-- Only the real terminal GoLatro states (GAME_OVER / GAME_WON) may ever emit
-- phase="game_over". Transient hand/round/tarot states (HAND_PLAYED,
-- DRAW_TO_HAND, NEW_ROUND, PLAY_TAROT, ...), MENU, UNKNOWN and any unrecognized
-- state resolve to the last known active phase, falling back to selecting_hand.
local function current_phase(g)
    if not is_table(g) then
        return E._last_non_terminal_phase or DEFAULT_ACTIVE_PHASE
    end
    if E._phase_cache_valid
        and E._phase_cache_states == g.STATES
        and E._phase_cache_state == g.STATE
        and type(E._phase_cache_phase) == "string"
    then
        return E._phase_cache_phase
    end
    local state_name = resolve_state_name(g)
    local phase = nil
    local inactive = resolve_inactive_phase(g)
    if is_terminal_state(g, state_name) then
        phase = "game_over"
    else
        local mapped = nil
        if type(state_name) == "string" then
            mapped = PHASE_BY_STATE[state_name]
                or PHASE_BY_STATE[state_name:upper()]
                or PHASE_BY_STATE[state_name:lower()]
        end
        if mapped ~= nil and mapped ~= "game_over" then
            phase = mapped
        else
            phase = E._last_non_terminal_phase or DEFAULT_ACTIVE_PHASE
        end
    end
    -- Menu/splash are non-run states: keep the schema-safe phase field but do
    -- not let them overwrite the last known active run phase.
    if phase ~= "game_over" and inactive == nil then
        E._last_non_terminal_phase = phase
    end
    E._phase_cache_states = g.STATES
    E._phase_cache_state = g.STATE
    E._phase_cache_phase = phase
    E._phase_cache_valid = true
    return phase
end

function E._ui_has_cash_out_button_inner(g)
    local round_eval = is_table(g) and g.round_eval or nil
    if is_table(round_eval) then
        if round_eval.cash_out_button ~= nil then
            return true
        end
        if type(round_eval.get_UIE_by_ID) == "function" then
            if round_eval:get_UIE_by_ID("cash_out_button") ~= nil then
                return true
            end
        end
    end
    local ui = is_table(g) and g.I or nil
    local boxes = is_table(ui) and ui.UIBOX or nil
    if is_table(boxes) then
        for i = 1, #boxes do
            local box = boxes[i]
            if is_table(box) and type(box.get_UIE_by_ID) == "function" then
                if box:get_UIE_by_ID("cash_out_button") ~= nil then
                    return true
                end
            end
        end
    end
    return false
end

local function event_queue_settled(queue)
    if not is_table(queue) then
        return false
    end
    for i = 1, #queue do
        local event = queue[i]
        if event ~= nil then
            -- Non-blocking background/animation events (blocking == false)
            -- must not keep round_eval_ready pinned false indefinitely.
            if not (is_table(event) and (event.complete == true or event.blocking == false)) then
                return false
            end
        end
    end
    return true
end

local function ui_has_cash_out_button(g)
    local ok, found = pcall(E._ui_has_cash_out_button_inner, g)
    return ok and found == true
end

function E._round_eval_ready_inner(g)
    if g.round_eval == nil then
        return false
    end
    if g.STATE_COMPLETE == false then
        return false
    end
    local controller = g.CONTROLLER
    if is_table(controller) and controller.locked == true then
        return false
    end
    local em = g.E_MANAGER
    local queues = is_table(em) and em.queues or nil
    local base = is_table(queues) and queues.base or nil
    if not event_queue_settled(base) then
        return false
    end
    return ui_has_cash_out_button(g)
end

-- Read-only public readiness probe for the round-evaluation cash-out screen.
-- True only when the phase is round_eval, G.round_eval exists, the base event
-- queue is empty/settled (all delayed add_round_eval_row events finished), and
-- the cash_out_button has materialized. Never mutates G.
local function round_eval_ready(g, phase)
    if phase ~= "round_eval" or not is_table(g) then
        return false
    end
    local ok, ready = pcall(E._round_eval_ready_inner, g)
    return ok and ready == true
end

-- Live true-win normalization. Vanilla/jackdaw sets G.GAME.won for the boss
-- of exactly win_ante before checking game-over, so an Ante-8 boss loss also
-- carries G.GAME.won=true. A genuine win is latched only when raw won was seen
-- while the run was still active (before game_over) or when the run reached
-- Endless (ante >= win_ante + 1). On game_over without such a latch the run is
-- reported as not won.
local function update_verified_win(g, phase)
    local game = is_table(g) and g.GAME or {}
    if game.won ~= true then
        E._verified_win = false
        return false
    end
    if phase ~= "game_over" then
        E._verified_win = true
        return true
    end
    if E._verified_win == true then
        return true
    end
    local rr = is_table(game.round_resets) and game.round_resets or {}
    local ante = number_or(rr.ante, number_or(game.ante, 1))
    local win_ante = number_or(game.win_ante, 8)
    if ante >= win_ante + 1 then
        E._verified_win = true
        return true
    end
    return false
end

-- ---------------------------------------------------------------------------
-- Readiness inspection (fsd_meta): phase_ready / anim_idle / queue telemetry
-- ---------------------------------------------------------------------------

local function normalize_blind_on_deck(g)
    local game = is_table(g) and g.GAME or nil
    if not is_table(game) then
        return nil
    end
    local bod = game.blind_on_deck
    if is_table(bod) then
        bod = bod.name or bod.slot
    end
    if type(bod) ~= "string" or bod == "" then
        return nil
    end
    local low = bod:lower()
    if low == "small" then
        return "Small"
    elseif low == "big" then
        return "Big"
    elseif low == "boss" then
        return "Boss"
    end
    return bod
end

local function normalize_blind_status(raw)
    if type(raw) ~= "string" or raw == "" then
        return nil
    end
    local low = raw:lower()
    if low == "select" then
        return "Select"
    elseif low == "skipped" then
        return "Skipped"
    elseif low == "defeated" then
        return "Defeated"
    elseif low == "current" then
        return "Current"
    end
    return nil
end

local function inspect_blind_select_ready(g, cur_phase, bod, blind_status)
    if cur_phase ~= "blind_select" then
        return false
    end
    if type(bod) ~= "string" or bod == "" then
        return false
    end
    if blind_status == "Skipped" or blind_status == "Defeated" then
        return false
    end
    local opts = is_table(g) and g.blind_select_opts or nil
    if not is_table(opts) then
        return false
    end
    local low = bod:lower()
    local blind_pane = opts[low]
    if not is_table(blind_pane) then
        return false
    end
    local get_uie = blind_pane.get_UIE_by_ID
    if type(get_uie) ~= "function" then
        return false
    end
    local ok_sel, sel_btn = pcall(get_uie, blind_pane, "select_blind_button")
    if not ok_sel or sel_btn == nil then
        return false
    end
    if low ~= "boss" then
        local tag_id = "tag_" .. bod
        local ok_tag, tag_el = pcall(get_uie, blind_pane, tag_id)
        if not ok_tag or not is_table(tag_el) or not is_table(tag_el.children) or tag_el.children[2] == nil then
            return false
        end
    end
    return true
end

local function next_state_epoch(g, cur_phase, bod, skips_count, board_fp)
    local game = is_table(g) and g.GAME or {}
    local rr = is_table(game.round_resets) and game.round_resets or {}
    local ante = math.floor(number_or(rr.ante, number_or(game.ante, 1)))
    local round_num = math.floor(number_or(game.round, 0))
    local key = table.concat({
        tostring(cur_phase or ""),
        tostring(bod or ""),
        tostring(ante),
        tostring(round_num),
        tostring(math.floor(number_or(skips_count, 0))),
        tostring(board_fp or ""),
    }, "|")
    if type(E._state_epoch) ~= "number" or E._state_epoch < 0 then
        E._state_epoch = 0
    end
    if E._state_epoch_key ~= key then
        E._state_epoch = E._state_epoch + 1
        E._state_epoch_key = key
    end
    return math.floor(E._state_epoch)
end

function E._scan_event_queue(q, out)
    if not is_table(q) then
        return nil, true
    end
    local settled = true
    local pending = out.queues_pending_n
    for i = 1, #q do
        local ev = q[i]
        -- Non-blocking background/animation events (blocking == false)
        -- must not keep phase_ready/anim_idle pinned false indefinitely.
        if ev ~= nil and not (is_table(ev) and (ev.complete == true or ev.blocking == false)) then
            pending = pending + 1
            settled = false
        end
    end
    out.queues_pending_n = pending
    return #q, settled
end

function E._reset_readiness_table(t)
    t.phase_ready = false
    t.anim_idle = false
    t.state_complete = false
    t.controller_locked = false
    t.blind_on_deck = nil
    t.blind_status_on_deck = nil
    t.skips_count = 0
    t.pack_open = false
    t.tag_transition_pending = false
    t.blind_select_ready = false
    t.queues_base_len = 0
    t.queues_main_len = 0
    t.queues_other_len = 0
    t.queues_pending_n = 0
    local qs = t.queue_summary
    if is_table(qs) then
        qs.base = 0
        qs.main = 0
        qs.other = 0
        qs.pending_blocking = 0
    else
        t.queue_summary = {
            base = 0,
            main = 0,
            other = 0,
            pending_blocking = 0,
        }
    end
    t.pack_cards_n = 0
    t.shop_jokers_n = 0
    t.shop_vouchers_n = 0
    t.shop_booster_n = 0
    t.hand_cards_n = 0
    t.joker_cards_n = 0
    t.round_eval_ready = false
    t.raw_state = "UNKNOWN"
    t.actionable = false
    return t
end

function E._inspect_readiness_inner(g, phase, out)
    local cur_phase = phase or current_phase(g)
    local raw_state_name = resolve_state_name(g)
    if type(raw_state_name) ~= "string" or raw_state_name == "" then
        raw_state_name = g.STATE ~= nil and tostring(g.STATE) or "UNKNOWN"
    end
    local raw_state = raw_state_name:upper()
    local em = g.E_MANAGER
    local queues = is_table(em) and em.queues or nil
    local game = is_table(g.GAME) and g.GAME or {}
    local rr = is_table(game.round_resets) and game.round_resets or {}
    local blind_states = is_table(rr.blind_states) and rr.blind_states or {}
    local bod = normalize_blind_on_deck(g)
    local raw_status = bod ~= nil and blind_states[bod] or nil
    if raw_status == nil and bod ~= nil then
        raw_status = blind_states[bod:lower()]
    end
    local blind_status = normalize_blind_status(raw_status)
    local skips_count = int_or(game.skips, 0)
    local pack_cards_n = #area_cards(g.pack_cards)
    local pack_open = cur_phase == "pack_opening"
        or (is_table(g.pack_cards) and g.pack_cards.REMOVED ~= true and pack_cards_n > 0)
    out.state_complete = g.STATE_COMPLETE ~= false
    out.controller_locked = is_table(g.CONTROLLER) and g.CONTROLLER.locked == true
    out.blind_on_deck = bod
    out.blind_status_on_deck = blind_status
    out.skips_count = skips_count
    out.pack_open = pack_open
    out.tag_transition_pending = false
    out.blind_select_ready = false
    out.queues_base_len = 0
    out.queues_main_len = 0
    out.queues_other_len = 0
    out.queues_pending_n = 0
    out.pack_cards_n = pack_cards_n
    out.shop_jokers_n = #area_cards(g.shop_jokers)
    out.shop_vouchers_n = #area_cards(g.shop_vouchers)
    out.shop_booster_n = #area_cards(g.shop_booster)
    out.hand_cards_n = #area_cards(g.hand)
    out.joker_cards_n = #area_cards(g.jokers)
    out.round_eval_ready = round_eval_ready(g, cur_phase)
    out.raw_state = raw_state
    out.actionable = false
    local base_settled = true
    local all_settled = true
    if is_table(queues) then
        local base_len, base_ok = E._scan_event_queue(queues.base, out)
        out.queues_base_len = base_len or 0
        if base_len ~= nil then
            base_settled = base_ok == true
            if not base_settled then
                all_settled = false
            end
        end
        local main_len, main_ok = E._scan_event_queue(queues.main, out)
        out.queues_main_len = main_len or 0
        if main_len ~= nil and main_ok ~= true then
            all_settled = false
        end
        for k, q in pairs(queues) do
            if k ~= "base" and k ~= "main" and is_table(q) then
                local other_len, other_ok = E._scan_event_queue(q, out)
                out.queues_other_len = out.queues_other_len + (other_len or 0)
                if other_ok ~= true then
                    all_settled = false
                end
            end
        end
    end
    local qs = out.queue_summary
    qs.base = out.queues_base_len
    qs.main = out.queues_main_len
    qs.other = out.queues_other_len
    qs.pending_blocking = out.queues_pending_n
    out.tag_transition_pending = (
        cur_phase == "blind_select"
        and (out.queues_pending_n > 0 or out.blind_status_on_deck == "Skipped")
    )
    out.blind_select_ready = inspect_blind_select_ready(
        g,
        cur_phase,
        out.blind_on_deck,
        out.blind_status_on_deck
    )
    -- Logical readiness: public state settled enough to start speculative
    -- background PIMC after deterministic actions or at draw/shop entry.
    local phase_ready = false
    if cur_phase ~= "game_over"
        and g.STATE_COMPLETE ~= false
        and out.controller_locked ~= true
        and base_settled
    then
        if cur_phase == "round_eval" then
            phase_ready = out.round_eval_ready == true
        elseif cur_phase == "selecting_hand" then
            phase_ready = out.hand_cards_n > 0
        elseif cur_phase == "shop" then
            phase_ready = is_table(g.shop)
                or (
                    is_table(g.shop_jokers)
                    and is_table(g.shop_vouchers)
                    and is_table(g.shop_booster)
                )
        elseif cur_phase == "pack_opening" then
            phase_ready = is_table(g.pack_cards) and out.pack_cards_n > 0
        elseif cur_phase == "blind_select" then
            if g.E_MANAGER == nil and g.blind_select_opts == nil then
                -- Simplified mock compatibility only when neither queue nor
                -- blind_select UI metadata is present.
                phase_ready = (
                    out.tag_transition_pending ~= true
                    and out.pack_open ~= true
                )
            else
                phase_ready = (
                    out.blind_select_ready == true
                    and out.tag_transition_pending ~= true
                    and out.pack_open ~= true
                )
            end
        end
    end
    -- Raw-state gating: transitional/unrecognized frames (HAND_PLAYED,
    -- DRAW_TO_HAND, NEW_ROUND, PLAY_TAROT, MENU, ...) must never report
    -- ready/actionable even when the schema-safe phase falls back to the
    -- last active phase and leftover hand cards/hands_left remain.
    local raw_matches_phase = false
    if cur_phase == "selecting_hand" then
        raw_matches_phase = raw_state == "SELECTING_HAND"
    elseif cur_phase == "blind_select" then
        raw_matches_phase = raw_state == "BLIND_SELECT"
    elseif cur_phase == "round_eval" then
        raw_matches_phase = raw_state == "ROUND_EVAL"
    elseif cur_phase == "shop" then
        raw_matches_phase = raw_state == "SHOP"
    elseif cur_phase == "pack_opening" then
        raw_matches_phase = PACK_RAW_STATES[raw_state] == true
    elseif cur_phase == "game_over" then
        raw_matches_phase = raw_state == "GAME_OVER" or raw_state == "GAME_WON"
    end
    if TRANSITIONAL_RAW_STATES[raw_state] == true then
        raw_matches_phase = false
    end
    if not raw_matches_phase then
        phase_ready = false
    end
    if cur_phase == "round_eval" and out.round_eval_ready ~= true then
        phase_ready = false
    end
    out.phase_ready = phase_ready == true
    -- Animation idle: logical ready plus every E_MANAGER queue settled
    -- (no pending card move/flip/scoring events) and input unlocked.
    out.anim_idle = out.phase_ready
        and all_settled
        and out.controller_locked ~= true
        and g.STATE_COMPLETE ~= false
    out.actionable = raw_matches_phase
        and out.phase_ready == true
        and out.anim_idle == true
        and (cur_phase ~= "round_eval" or out.round_eval_ready == true)
    return out
end

-- Inspect public-only readiness state for speculative PIMC and safe action
-- execution. Missing E_MANAGER/STATE_COMPLETE fields in simplified mocks are
-- treated as settled; real game false/incomplete values always block.
local function inspect_readiness(g, phase, reuse_tbl)
    local result = is_table(reuse_tbl) and E._reset_readiness_table(reuse_tbl) or E._reset_readiness_table({})
    if not is_table(g) then
        return result
    end
    local ok = pcall(E._inspect_readiness_inner, g, phase, result)
    if not ok then
        E._reset_readiness_table(result)
    end
    if resolve_inactive_phase(g) ~= nil then
        result.phase_ready = false
        result.anim_idle = false
        result.blind_select_ready = false
        result.round_eval_ready = false
        result.actionable = false
    end
    return result
end

-- ---------------------------------------------------------------------------
-- Diagnostic log (phase transitions / 10s heartbeat; bounded, pcall-safe)
-- ---------------------------------------------------------------------------

E.DIAG_LOG_FILENAME = "fsd_exporter_diag.log"
E.DIAG_LOG_BACKUP_SUFFIX = ".1"
E.DIAG_LOG_MAX_BYTES = 512 * 1024
E.DIAG_LOG_MAX_FILES = 2
E.DIAG_HEARTBEAT_S = 10.0
E._diag_last_phase = nil
E._diag_last_write_t = nil
E.diag_last_error = nil

local DECK_NAME_TO_KEY = {
    RED = "b_red",
    BLUE = "b_blue",
    YELLOW = "b_yellow",
    GREEN = "b_green",
    BLACK = "b_black",
    MAGIC = "b_magic",
    NEBULA = "b_nebula",
    GHOST = "b_ghost",
    ABANDONED = "b_abandoned",
    CHECKERED = "b_checkered",
    ZODIAC = "b_zodiac",
    PAINTED = "b_painted",
    ANAGLYPH = "b_anaglyph",
    PLASMA = "b_plasma",
    ERRATIC = "b_erratic",
}
local STAKE_NAME_TO_LEVEL = {
    WHITE = 1,
    RED = 2,
    GREEN = 3,
    BLACK = 4,
    BLUE = 5,
    PURPLE = 6,
    ORANGE = 7,
    GOLD = 8,
}

local function selected_back_key(g)
    local game = is_table(g) and g.GAME or nil
    if not is_table(game) then
        return "b_red"
    end
    local sb = game.selected_back
    if is_table(sb) then
        if is_table(sb.effect) then
            if is_table(sb.effect.center) and type(sb.effect.center.key) == "string" then
                return sb.effect.center.key
            end
            if type(sb.effect.center_key) == "string" and sb.effect.center_key ~= "" then
                return sb.effect.center_key
            end
            if type(sb.effect.key) == "string" and sb.effect.key ~= "" then
                return sb.effect.key
            end
        end
        if is_table(sb.config) and is_table(sb.config.center) and type(sb.config.center.key) == "string" then
            return sb.config.center.key
        end
        if type(sb.key) == "string" and sb.key ~= "" then
            return sb.key
        end
    elseif type(sb) == "string" and sb ~= "" then
        return DECK_NAME_TO_KEY[sb:upper()] or sb:lower()
    end
    local raw = game.back or game.back_key or game.deck_key
    if is_table(raw) then
        raw = raw.key or raw.name
    end
    if type(raw) == "string" and raw ~= "" then
        return DECK_NAME_TO_KEY[raw:upper()] or raw:lower()
    end
    return "b_red"
end

local function stake_level(g)
    local game = is_table(g) and g.GAME or nil
    local raw = is_table(game) and game.stake or 1
    if type(raw) == "number" then
        return math.max(1, math.min(8, math.floor(raw)))
    end
    if type(raw) == "string" then
        local up = raw:upper()
        if STAKE_NAME_TO_LEVEL[up] ~= nil then
            return STAKE_NAME_TO_LEVEL[up]
        end
        return math.max(1, math.min(8, int_or(raw, 1)))
    end
    return 1
end

local function optional_string_field(value)
    if is_table(value) then
        value = value.key or value.name or value.id
    end
    if type(value) == "string" and value ~= "" then
        return value
    end
    return nil
end

local function build_run(g, phase, verified_win)
    local game = is_table(g) and g.GAME or {}
    local out = new_object()
    out.back = selected_back_key(g)
    out.stake = stake_level(g)
    local challenge = game.challenge
    if is_table(challenge) then
        challenge = challenge.id or challenge.key
    end
    out.challenge = type(challenge) == "string" and challenge ~= "" and challenge or JSON_NULL
    out.win_ante = finite_or(number_or(game.win_ante, 8), 8)
    out.won = verified_win == true
    return out
end

local function build_game(g, phase)
    local game = is_table(g) and g.GAME or {}
    local cr = is_table(game.current_round) and game.current_round or {}
    local rr = is_table(game.round_resets) and game.round_resets or {}
    local out = new_object()
    out.ante = math.max(1, finite_or(number_or(rr.ante, 1), 1))
    out.round = math.max(0, finite_or(number_or(game.round, 0), 0))
    out.dollars = finite_or(number_or(game.dollars, 0), 0)
    out.chips = finite_or(number_or(game.chips, 0), 0)
    out.skips = finite_or(number_or(game.skips, 0), 0)
    out.hands_played = finite_or(number_or(game.hands_played, 0), 0)
    out.unused_discards = finite_or(number_or(game.unused_discards, 0), 0)
    local hand_limit = g and g.hand and g.hand.config and g.hand.config.card_limit
    local joker_limit = g and g.jokers and g.jokers.config and g.jokers.config.card_limit
    local cons_limit = g and g.consumeables and g.consumeables.config and g.consumeables.config.card_limit
    out.hand_size = finite_or(number_or(game.hand_size, hand_limit or 8), 8)
    out.joker_slots = finite_or(number_or(joker_limit, number_or(game.joker_slots, 5)), 5)
    out.consumable_slots = finite_or(number_or(cons_limit, number_or(game.consumable_slots, 2)), 2)
    out.interest_cap = finite_or(number_or(game.interest_cap, 25), 25)
    out.interest_amount = finite_or(number_or(game.interest_amount, 1), 1)
    out.discount_percent = finite_or(number_or(game.discount_percent, 0), 0)
    out.inflation = finite_or(number_or(game.inflation, 0), 0)
    out.rental_rate = finite_or(number_or(game.rental_rate, 3), 3)
    out.bankrupt_at = finite_or(number_or(game.bankrupt_at, 0), 0)
    local probs = is_table(game.probabilities) and game.probabilities.normal or game.probabilities_normal
    out.probabilities_normal = finite_or(number_or(probs, 1), 1)
    local last_tp = optional_string_field(game.last_tarot_planet)
    out.last_tarot_planet = last_tp ~= nil and last_tp or JSON_NULL
    local last_hand = optional_string_field(game.last_hand_played)
    out.last_hand_played = last_hand ~= nil and last_hand or JSON_NULL
    local most = optional_string_field(cr.most_played_poker_hand)
    out.most_played_hand = most or "High Card"
    local bod = game.blind_on_deck
    if is_table(bod) then
        bod = bod.name or bod.slot
    end
    if type(bod) == "string" and bod ~= "" then
        local low = bod:lower()
        if low == "small" then
            bod = "Small"
        elseif low == "big" then
            bod = "Big"
        elseif low == "boss" then
            bod = "Boss"
        end
        out.blind_on_deck = bod
    else
        out.blind_on_deck = JSON_NULL
    end
    out.boss_rerolled = rr.boss_rerolled == true
    out.shop_free = game.shop_free == true
    return out
end

local function build_current_round(g, phase)
    local game = is_table(g) and g.GAME or {}
    local cr = is_table(game.current_round) and game.current_round or {}
    local out = new_object()
    out.hands_left = finite_or(number_or(cr.hands_left, 0), 0)
    out.discards_left = finite_or(number_or(cr.discards_left, 0), 0)
    out.hands_played = finite_or(number_or(cr.hands_played, 0), 0)
    out.discards_used = finite_or(number_or(cr.discards_used, 0), 0)
    out.reroll_cost = finite_or(number_or(cr.reroll_cost, 5), 5)
    out.free_rerolls = finite_or(number_or(cr.free_rerolls, 0), 0)
    if phase == "round_eval" then
        out.cash_out = finite_or(number_or(cr.dollars, 0), 0)
    else
        out.cash_out = 0
    end
    add_round_cards(g, out)
    return out
end

local function build_consumable_usage(g)
    local game = is_table(g) and g.GAME or {}
    local src = game.consumeable_usage_total
    if not is_table(src) and is_table(game.consumeable_usage) then
        if is_table(game.consumeable_usage.totals) then
            src = game.consumeable_usage.totals
        elseif is_table(game.consumeable_usage_total) then
            src = game.consumeable_usage_total
        end
    end
    if not is_table(src) and is_table(game.consumeable_usage_total) then
        src = game.consumeable_usage_total
    end
    local out = new_object()
    if is_table(src) then
        for k, v in pairs(src) do
            if type(k) == "string" and type(v) == "number" then
                out[k] = v
            end
        end
    end
    return out
end

local function sorted_string_list(raw)
    local keys = {}
    local seen = {}
    if is_table(raw) then
        for k, v in pairs(raw) do
            local key = nil
            if type(k) == "string" then
                key = k
            elseif type(v) == "string" then
                key = v
            elseif is_table(v) then
                key = v.key or v.id
            end
            if type(key) == "string" and key ~= "" and not seen[key] then
                seen[key] = true
                keys[#keys + 1] = key
            end
        end
    elseif type(raw) == "string" and raw ~= "" then
        keys[1] = raw
    end
    table.sort(keys)
    local out = new_array()
    for i = 1, #keys do
        out[i] = keys[i]
    end
    return out
end

local function build_held_tags(g)
    local game = is_table(g) and g.GAME or {}
    local raw = game.tags
    local out = new_array()
    if is_table(raw) then
        for i = 1, #raw do
            local tag = raw[i]
            local key = nil
            if type(tag) == "string" then
                key = tag
            elseif is_table(tag) then
                key = tag.key or tag.id or (is_table(tag.config) and tag.config.key)
            end
            if type(key) == "string" and key ~= "" then
                out[#out + 1] = key
            end
        end
    end
    return out
end

local function build_last_score(g)
    local game = is_table(g) and g.GAME or {}
    local raw = game.last_score
    if not is_table(raw) then
        return JSON_NULL
    end
    local hand_type = normalize_hand_name(raw.hand_type or raw.hand or raw.name)
    if hand_type == nil then
        return JSON_NULL
    end
    local out = new_object()
    out.hand_type = hand_type
    out.chips = finite_or(number_or(raw.chips, 0), 0)
    out.mult = finite_or(number_or(raw.mult, 0), 0)
    out.total = finite_or(number_or(raw.total, 0), 0)
    out.dollars = finite_or(number_or(raw.dollars, 0), 0)
    out.debuffed = raw.debuffed == true
    return out
end

local function build_last_play(g)
    local game = is_table(g) and g.GAME or {}
    local raw = game.last_play
    if not is_table(raw) then
        return JSON_NULL
    end
    local hand = normalize_hand_name(raw.hand or raw.hand_type)
    if hand == nil then
        return JSON_NULL
    end
    local out = new_object()
    out.hand = hand
    out.level = finite_or(number_or(raw.level, 1), 1)
    out.played = new_array()
    out.scoring = new_array()
    local function id_list(src)
        local arr = new_array()
        if is_table(src) then
            for i = 1, #src do
                local v = src[i]
                if type(v) == "number" then
                    arr[#arr + 1] = v
                end
            end
        end
        return arr
    end
    out.played = id_list(raw.played)
    out.scoring = id_list(raw.scoring)
    out.events = new_array()
    if type(raw.chips) == "number" then out.chips = raw.chips end
    if type(raw.mult) == "number" then out.mult = raw.mult end
    if type(raw.total) == "number" then out.total = raw.total end
    if type(raw.dollars) == "number" then out.dollars = raw.dollars end
    if raw.debuffed ~= nil then out.debuffed = raw.debuffed == true end
    return out
end

-- ---------------------------------------------------------------------------
-- Dirty fingerprint + section caches
-- ---------------------------------------------------------------------------

local function fp_scalar(v)
    if v == nil then
        return "~"
    end
    local t = type(v)
    if t == "number" then
        if v ~= v then
            return "nan"
        end
        if v == math.huge then
            return "inf"
        end
        if v == -math.huge then
            return "-inf"
        end
        return tostring(v)
    end
    if t == "string" or t == "boolean" then
        return tostring(v)
    end
    return "?"
end

local function flat_fp(v, depth)
    local t = type(v)
    if t ~= "table" then
        return fp_scalar(v)
    end
    depth = depth or 0
    if depth >= 3 then
        return "{...}"
    end
    local parts = {}
    for k, item in pairs(v) do
        local kt = type(k)
        if kt == "string" or kt == "number" then
            local it = type(item)
            if it ~= "function" and it ~= "userdata" and it ~= "thread" then
                if it == "table" then
                    parts[#parts + 1] = tostring(k) .. ":" .. flat_fp(item, depth + 1)
                else
                    parts[#parts + 1] = tostring(k) .. "=" .. fp_scalar(item)
                end
            end
        end
    end
    table.sort(parts)
    return "{" .. table.concat(parts, ",") .. "}"
end

local function ability_fp(card)
    local ab = ability_of(card)
    local parts = {}
    for i = 1, #ABILITY_NUM_FIELDS do
        local k = ABILITY_NUM_FIELDS[i]
        parts[#parts + 1] = k .. "=" .. fp_scalar(ab[k])
    end
    local extra = ab.extra
    if type(extra) == "table" then
        parts[#parts + 1] = "extra=" .. flat_fp(extra, 0)
    else
        parts[#parts + 1] = "extra=" .. fp_scalar(extra)
    end
    parts[#parts + 1] = "fs=" .. fp_scalar(ab.forced_selection)
    for i = 1, #ABILITY_OPTIONAL_NUM_FIELDS do
        local k = ABILITY_OPTIONAL_NUM_FIELDS[i]
        if ab[k] ~= nil then
            parts[#parts + 1] = k .. "=" .. fp_scalar(ab[k])
        end
    end
    for i = 1, #ABILITY_OPTIONAL_BOOL_FIELDS do
        local k = ABILITY_OPTIONAL_BOOL_FIELDS[i]
        if ab[k] ~= nil then
            parts[#parts + 1] = k .. "=" .. fp_scalar(ab[k])
        end
    end
    if ab.to_do_poker_hand ~= nil then
        parts[#parts + 1] = "todo=" .. flat_fp(ab.to_do_poker_hand, 1)
    end
    parts[#parts + 1] = "eternal=" .. fp_scalar(ab.eternal)
    parts[#parts + 1] = "perishable=" .. fp_scalar(ab.perishable)
    parts[#parts + 1] = "perish_tally=" .. fp_scalar(ab.perish_tally)
    parts[#parts + 1] = "rental=" .. fp_scalar(ab.rental)
    parts[#parts + 1] = "pinned_ab=" .. fp_scalar(ab.pinned)
    parts[#parts + 1] = "name=" .. fp_scalar(ab.name)
    parts[#parts + 1] = "set=" .. fp_scalar(ab.set)
    return table.concat(parts, ",")
end

local function card_fp(card)
    if not is_table(card) then
        return "nil"
    end
    local parts = { tostring(card), center_key(card) }
    local base = card_base(card)
    if is_table(card.config) then
        parts[#parts + 1] = "ck=" .. fp_scalar(card.config.card_key)
        parts[#parts + 1] = "ckey=" .. fp_scalar(card.config.center_key)
        parts[#parts + 1] = "label=" .. fp_scalar(card.label)
        if is_table(card.config.center) then
            parts[#parts + 1] = "cck=" .. fp_scalar(card.config.center.key)
            parts[#parts + 1] = "ccn=" .. fp_scalar(card.config.center.name)
        end
        if is_table(card.config.card) then
            parts[#parts + 1] = "cc="
                .. fp_scalar(card.config.card.suit)
                .. ":"
                .. fp_scalar(card.config.card.value)
        end
    end
    if is_table(base) then
        parts[#parts + 1] = "b=" .. fp_scalar(base.suit) .. ":" .. fp_scalar(base.value)
        if is_table(base.front) then
            parts[#parts + 1] = "bf=" .. fp_scalar(base.front.key)
        else
            parts[#parts + 1] = "bf=" .. fp_scalar(base.front)
        end
    end
    parts[#parts + 1] = "f=" .. fp_scalar(card.facing)
    parts[#parts + 1] = "ed=" .. fp_scalar(card_edition(card))
    parts[#parts + 1] = "seal=" .. fp_scalar(card_seal(card))
    local ab = ability_of(card)
    parts[#parts + 1] = "ed2=" .. flat_fp(card.edition, 1)
    parts[#parts + 1] = "deb=" .. (card.debuff == true and "1" or "0")
    parts[#parts + 1] = "cost=" .. fp_scalar(card.cost) .. ":" .. fp_scalar(card.sell_cost)
    parts[#parts + 1] = "pin=" .. (card_pinned(card) and "1" or "0")
    parts[#parts + 1] = "spin=" .. ((card.pinned == true or ab.pinned == true) and "1" or "0")
    parts[#parts + 1] = "wf=" .. (wheel_flipped(card) and "1" or "0")
    parts[#parts + 1] = "juice=" .. (card_shaking(card) and "1" or "0")
    parts[#parts + 1] = "hl=" .. ((card.highlighted == true or card.is_selected == true) and "1" or "0")
    parts[#parts + 1] = "ab=" .. ability_fp(card)
    return table.concat(parts, "|")
end

local function cards_list_fp(area)
    local cards = area_cards(area)
    local parts = { tostring(#cards) }
    for i = 1, #cards do
        parts[#parts + 1] = card_fp(cards[i])
    end
    return table.concat(parts, "\1")
end

local function highlighted_fp(raw)
    if not is_table(raw) then
        return "~"
    end
    local parts = {}
    local n = #raw
    if n > 0 then
        for i = 1, n do
            local card = raw[i]
            if is_table(card) then
                parts[#parts + 1] = center_key(card) .. ":" .. tostring(card.id or "")
            else
                parts[#parts + 1] = fp_scalar(card)
            end
        end
        return "L" .. table.concat(parts, ",")
    end
    for k, v in pairs(raw) do
        if type(k) == "string" or type(k) == "number" then
            if type(v) == "table" then
                parts[#parts + 1] = tostring(k) .. ":" .. center_key(v)
            else
                parts[#parts + 1] = tostring(k) .. "=" .. fp_scalar(v)
            end
        end
    end
    table.sort(parts)
    return "M" .. table.concat(parts, ",")
end

local AREA_FP_NAMES = {
    "hand",
    "play",
    "jokers",
    "consumeables",
    "shop_jokers",
    "shop_vouchers",
    "shop_booster",
    "pack_cards",
    "deck",
    "discard",
}

local function triggers_fp()
    local parts = {}
    local list = E._last_hand_joker_triggers
    if is_table(list) then
        for i = 1, #list do
            local entry = list[i]
            if is_table(entry) then
                parts[#parts + 1] = tostring(entry.slot)
                    .. ":"
                    .. tostring(entry.effect)
                    .. ":"
                    .. tostring(entry.text)
            end
        end
    end
    return table.concat(parts, "\1")
end

local function fingerprint_state(g, now, board_fp_override, readiness_override)
    if not is_table(g) then
        return "nil"
    end
    local parts = {}
    local function add(key, value)
        if type(value) == "table" then
            parts[#parts + 1] = key .. "=" .. flat_fp(value, 0)
        else
            parts[#parts + 1] = key .. "=" .. fp_scalar(value)
        end
    end
    local phase = current_phase(g)
    local readiness = (
        is_table(readiness_override)
        and (readiness_override ~= E._readiness_probe or E._readiness_probe_phase == phase)
    ) and readiness_override or inspect_readiness(g, phase)
    add("state", g.STATE)
    add("phase", phase)
    add("states", tostring(g.STATES))
    add("states_map", g.STATES)
    add("state_complete", g.STATE_COMPLETE)
    add("controller_locked", is_table(g.CONTROLLER) and g.CONTROLLER.locked or nil)
    add("round_eval_ready", readiness.round_eval_ready and "1" or "0")
    add("verified_win", E._verified_win == true and "1" or "0")
    add("fsd.phase_ready", readiness.phase_ready and "1" or "0")
    add("fsd.anim_idle", readiness.anim_idle and "1" or "0")
    add("fsd.blind_select_ready", readiness.blind_select_ready and "1" or "0")
    add("fsd.tag_transition_pending", readiness.tag_transition_pending and "1" or "0")
    add("fsd.blind_on_deck", readiness.blind_on_deck)
    add("fsd.blind_status_on_deck", readiness.blind_status_on_deck)
    add("fsd.queues_pending_n", readiness.queues_pending_n)
    add("fsd.pack_open", readiness.pack_open and "1" or "0")
    local board_fp = (type(board_fp_override) == "string") and board_fp_override or public_state_fingerprint(g)
    add("fsd.state_fingerprint", board_fp)
    local life = run_lifecycle_snapshot(g, phase)
    add("fsd.run_generation", life.run_generation)
    add("fsd.run_start_kind", life.run_start_kind)
    add("fsd.run_digest", life.run_digest or "")
    add("fsd.overlay_open", life.overlay_open and "1" or "0")
    add("fsd.overlay_kind", life.overlay_kind)
    add("fsd.settings_paused", life.settings_paused and "1" or "0")
    add("fsd.endless", life.endless and "1" or "0")
    add("fsd.win_screen", life.win_screen and "1" or "0")
    add("fsd.inactive_phase", life.inactive_phase or "")
    local pacing_override = refresh_pacing_mode_override(now)
    add("fsd.pacing_mode_override", pacing_override or "~")
    local game = is_table(g.GAME) and g.GAME or {}
    local cr = is_table(game.current_round) and game.current_round or {}
    local rr = is_table(game.round_resets) and game.round_resets or {}
    local game_scalars = {
        "ante",
        "round",
        "dollars",
        "stake",
        "won",
        "chips",
        "skips",
        "hands_played",
        "unused_discards",
        "hand_size",
        "joker_slots",
        "consumable_slots",
        "interest_cap",
        "interest_amount",
        "discount_percent",
        "inflation",
        "rental_rate",
        "bankrupt_at",
        "last_tarot_planet",
        "last_hand_played",
        "blind_on_deck",
        "pack_choices",
        "pack_kind",
        "current_pack_kind",
        "booster_kind",
        "win_ante",
        "back",
        "back_key",
        "deck_key",
    }
    for i = 1, #game_scalars do
        local k = game_scalars[i]
        add("g." .. k, game[k])
    end
    if is_table(game.modifiers) then
        add("g.modifiers", game.modifiers)
    end
    if is_table(game.starting_params) then
        add("g.ante_scaling", game.starting_params.ante_scaling)
    end
    if is_table(g.hand) and is_table(g.hand.config) then
        add("g.hand_limit", g.hand.config.card_limit)
    end
    if is_table(g.jokers) and is_table(g.jokers.config) then
        add("g.joker_limit", g.jokers.config.card_limit)
    end
    if is_table(g.consumeables) and is_table(g.consumeables.config) then
        add("g.consumable_limit", g.consumeables.config.card_limit)
    end
    add("shop_exists", is_table(g.shop) and "1" or "0")
    add("g.probabilities", game.probabilities or game.probabilities_normal)
    add("g.selected_back", game.selected_back)
    add("g.challenge", game.challenge)
    add("g.used_vouchers", game.used_vouchers)
    add("g.tags", game.tags)
    add("g.consumeable_usage_total", game.consumeable_usage_total)
    add("g.consumeable_usage", game.consumeable_usage)
    add("g.pack", game.pack)
    add("g.booster", game.booster)
    add("g.last_score", game.last_score)
    add("g.last_play", game.last_play)
    parts[#parts + 1] = "joker_triggers=" .. triggers_fp()
    add("g.pack_cards_n", #area_cards(g.pack_cards))
    add("g.shop_jokers_n", #area_cards(g.shop_jokers))
    add("g.shop_vouchers_n", #area_cards(g.shop_vouchers))
    add("g.shop_booster_n", #area_cards(g.shop_booster))
    add("p_blinds", tostring(g.P_BLINDS))
    add("cr.hands_left", cr.hands_left)
    add("cr.discards_left", cr.discards_left)
    add("cr.hands_played", cr.hands_played)
    add("cr.discards_used", cr.discards_used)
    add("cr.reroll_cost", cr.reroll_cost)
    add("cr.free_rerolls", cr.free_rerolls)
    add("cr.dollars", cr.dollars)
    add("cr.most_played_poker_hand", cr.most_played_poker_hand)
    add("cr.idol_card", cr.idol_card)
    add("cr.idol", cr.idol)
    add("cr.idol_suit", cr.idol_suit)
    add("cr.idol_rank", cr.idol_rank)
    add("cr.mail_card", cr.mail_card)
    add("cr.mail", cr.mail)
    add("cr.mail_rank", cr.mail_rank)
    add("cr.ancient_card", cr.ancient_card)
    add("cr.ancient", cr.ancient)
    add("cr.ancient_suit", cr.ancient_suit)
    add("cr.castle_card", cr.castle_card)
    add("cr.castle", cr.castle)
    add("cr.castle_suit", cr.castle_suit)
    add("cr.eye_hands", cr.eye_hands)
    add("cr.mouth_hand", cr.mouth_hand)
    add("rr.ante", rr.ante)
    add("rr.blind_choices", rr.blind_choices)
    add("rr.blind_states", rr.blind_states)
    add("rr.blind_tags", rr.blind_tags)
    add("rr.boss_rerolled", rr.boss_rerolled)
    add("orbital", game.orbital_choices)
    local function add_blind_cfg(prefix, key)
        if type(key) ~= "string" or not is_table(g.P_BLINDS) then
            return
        end
        local cfg = g.P_BLINDS[key]
        if is_table(cfg) then
            parts[#parts + 1] = prefix
                .. "="
                .. fp_scalar(cfg.key)
                .. ":"
                .. fp_scalar(cfg.name)
                .. ":"
                .. fp_scalar(cfg.mult)
                .. ":"
                .. fp_scalar(cfg.dollars)
                .. ":"
                .. (cfg.boss ~= nil and "1" or "0")
        end
    end
    for _, slot in ipairs({ "Small", "Big", "Boss" }) do
        local key = read_choice(rr.blind_choices, slot)
        if key == nil and slot == "Small" then
            key = "bl_small"
        elseif key == nil and slot == "Big" then
            key = "bl_big"
        end
        add_blind_cfg("pblind." .. slot, key)
    end
    local blind = game.blind
    if is_table(blind) then
        local blind_cfg_key = nil
        if is_table(blind.config) and is_table(blind.config.blind) then
            blind_cfg_key = blind.config.blind.key
        end
        if type(blind_cfg_key) ~= "string" or blind_cfg_key == "" then
            blind_cfg_key = blind.key
        end
        add_blind_cfg("pblind.current", blind_cfg_key)
        add("blind.key", blind.key)
        add("blind.name", blind.name)
        add("blind.chips", blind.chips)
        add("blind.mult", blind.mult)
        add("blind.dollars", blind.dollars)
        add("blind.boss", blind.boss)
        add("blind.disabled", blind.disabled)
        add("blind.eye", blind.eye_hands)
        add("blind.triggered", blind.triggered_hands)
        add("blind.mouth", blind.mouth_hand)
        add("blind.only", blind.only_hand)
        if is_table(blind.config) and is_table(blind.config.blind) then
            add("blind.cfg", blind.config.blind)
        end
    else
        add("blind", blind)
    end
    local hands = is_table(game.hands) and game.hands or {}
    for i = 1, #HAND_NAMES do
        local name = HAND_NAMES[i]
        local row = hands[name]
        if is_table(row) then
            add(
                "hand." .. name,
                tostring(row.level)
                    .. ","
                    .. tostring(row.chips)
                    .. ","
                    .. tostring(row.mult)
                    .. ","
                    .. tostring(row.played)
                    .. ","
                    .. tostring(row.played_this_round)
                    .. ","
                    .. tostring(row.visible)
            )
        else
            add("hand." .. name, "~")
        end
    end
    for i = 1, #AREA_FP_NAMES do
        local name = AREA_FP_NAMES[i]
        local area = g[name]
        if name == "consumeables" and area == nil then
            area = g.consumables
        end
        parts[#parts + 1] = "area." .. name .. "=" .. cards_list_fp(area)
    end
    if is_table(g.hand) then
        add("hand.highlighted", highlighted_fp(g.hand.highlighted))
        add("hand.highlighted_count", g.hand.highlighted_count)
    end
    return table.concat(parts, "\2")
end

local function deck_cache_key(g)
    local parts = {}
    local areas = { "deck", "hand", "play", "discard" }
    for i = 1, #areas do
        local name = areas[i]
        local area = is_table(g) and g[name] or nil
        parts[#parts + 1] = name .. "=" .. cards_list_fp(area)
    end
    return table.concat(parts, "\1")
end

local function build_deck_cached(g)
    local key = deck_cache_key(g)
    if E._deck_cache_key == key and E._deck_cache_value ~= nil then
        return E._deck_cache_value
    end
    local value = build_deck(g)
    E._deck_cache_key = key
    E._deck_cache_value = value
    return value
end

local function hands_cache_key(g)
    local game = is_table(g) and g.GAME or {}
    local hands = is_table(game.hands) and game.hands or {}
    local parts = {}
    for i = 1, #HAND_NAMES do
        local name = HAND_NAMES[i]
        local row = hands[name]
        if is_table(row) then
            parts[#parts + 1] = name
                .. ":"
                .. fp_scalar(row.level)
                .. ":"
                .. fp_scalar(row.chips)
                .. ":"
                .. fp_scalar(row.mult)
                .. ":"
                .. fp_scalar(row.played)
                .. ":"
                .. fp_scalar(row.played_this_round)
                .. ":"
                .. fp_scalar(row.visible)
        else
            parts[#parts + 1] = name .. ":~"
        end
    end
    return table.concat(parts, "\1")
end

local function build_hands_cached(g)
    local key = hands_cache_key(g)
    if E._hands_cache_key == key and E._hands_cache_value ~= nil then
        return E._hands_cache_value
    end
    local value = build_hands(g)
    E._hands_cache_key = key
    E._hands_cache_value = value
    return value
end

local function run_cache_key(g, phase, verified_win)
    local game = is_table(g) and g.GAME or {}
    local challenge = game.challenge
    if is_table(challenge) then
        challenge = challenge.id or challenge.key
    end
    local rr = is_table(game.round_resets) and game.round_resets or {}
    return table.concat({
        selected_back_key(g),
        fp_scalar(stake_level(g)),
        fp_scalar(challenge),
        fp_scalar(game.win_ante),
        fp_scalar(game.won),
        fp_scalar(phase),
        fp_scalar(rr.ante),
        fp_scalar(game.ante),
        verified_win == true and "1" or "0",
    }, "\1")
end

local function build_run_cached(g, phase, verified_win)
    local key = run_cache_key(g, phase, verified_win)
    if E._run_cache_key == key and E._run_cache_value ~= nil then
        return E._run_cache_value
    end
    local value = build_run(g, phase, verified_win)
    E._run_cache_key = key
    E._run_cache_value = value
    return value
end

local function blinds_cache_key(g)
    local game = is_table(g) and g.GAME or {}
    local rr = is_table(game.round_resets) and game.round_resets or {}
    local scales = is_table(game.modifiers) and game.modifiers.scaling or 1
    local ante_scale = is_table(game.starting_params) and game.starting_params.ante_scaling or 1
    local orb = {}
    if is_table(game.orbital_choices) then
        for _, slot in ipairs({ "Small", "Big", "Boss" }) do
            local entry = game.orbital_choices[tostring(rr.ante)] or game.orbital_choices[rr.ante]
            if is_table(entry) then
                local v = entry[slot] or entry[slot:lower()] or entry[slot:upper()]
                if is_table(v) then
                    v = v.name or v.key
                end
                orb[#orb + 1] = slot .. ":" .. fp_scalar(v)
            else
                orb[#orb + 1] = slot .. ":~"
            end
        end
    end
    return table.concat({
        fp_scalar(rr.ante),
        fp_scalar(scales),
        fp_scalar(ante_scale),
        flat_fp(rr.blind_choices, 0),
        flat_fp(rr.blind_states, 0),
        flat_fp(rr.blind_tags, 0),
        fp_scalar(rr.boss_rerolled),
        tostring(g.P_BLINDS),
        table.concat(orb, ","),
    }, "\1")
end

local function build_blinds_cached(g)
    local key = blinds_cache_key(g)
    if E._blinds_cache_key == key and E._blinds_cache_value ~= nil then
        return E._blinds_cache_value
    end
    local value = build_blinds(g)
    E._blinds_cache_key = key
    E._blinds_cache_value = value
    return value
end

-- ---------------------------------------------------------------------------
-- Public state fingerprint (fsd_meta.state_fingerprint)
-- ---------------------------------------------------------------------------

local function hex32(value)
    local n = math.floor(value) % 4294967296
    local digits = {}
    for i = 8, 1, -1 do
        local d = n % 16
        digits[i] = string.sub("0123456789abcdef", d + 1, d + 1)
        n = math.floor(n / 16)
    end
    return table.concat(digits)
end

-- Deterministic, public-state-only string hash (three 32-bit arithmetic lanes;
-- no bit library / string.pack dependency, exact under Lua double arithmetic).
stable_hash_hex = function(text)
    local h1 = 5381
    local h2 = 0
    local h3 = 17
    local len = #text
    for i = 1, len do
        local b = string.byte(text, i)
        h1 = (h1 * 33 + b) % 4294967296
        h2 = (h2 * 65599 + b + 1) % 4294967296
        h3 = (h3 * 131 + b * 17 + (i % 65536)) % 4294967296
    end
    return hex32(h1) .. hex32(h2) .. hex32(h3)
end

-- Offline diagnostic replay seed (strictly nil-safe non-empty string).
-- Exposed ONLY via the fsd_meta side-channel for JSONL session logging;
-- NEVER placed on the public PlayerView body, StateSnapshot, model inputs,
-- or Rust solver RNG.
function E.extract_run_seed_from_game(game)
    if not is_table(game) then
        return nil
    end
    local pr = game.pseudorandom
    local seed = is_table(pr) and pr.seed or nil
    if type(seed) ~= "string" or #seed == 0 then
        return nil
    end
    return seed
end

-- Lifecycle digest: irreversible hash of the run seed (cached by seed).
local function run_digest_for_game(game)
    local seed = E.extract_run_seed_from_game(game)
    if seed == nil then
        return nil
    end
    if E._run_digest_cache_seed == seed and E._run_digest_cache_value ~= nil then
        return E._run_digest_cache_value
    end
    local digest = stable_hash_hex("fsd_run|" .. seed)
    E._run_digest_cache_seed = seed
    E._run_digest_cache_value = digest
    return digest
end

local function game_challenge_value(game)
    if not is_table(game) then
        return ""
    end
    local challenge = game.challenge
    if is_table(challenge) then
        challenge = challenge.id or challenge.key
    end
    if type(challenge) == "string" and challenge ~= "" then
        return challenge
    end
    return ""
end

function E._classify_overlay_kind_str(c)
    if type(c) ~= "string" or c == "" then
        return nil, false
    end
    local low = c:lower()
    if low:find("option", 1, true) then
        return "options", true
    elseif low:find("run_info", 1, true)
        or low:find("runinfo", 1, true)
        or low:find("run info", 1, true)
    then
        return "run_info", true
    elseif low:find("deck", 1, true) then
        return "deck_view", true
    elseif low:find("pause", 1, true) then
        return "pause", true
    end
    return nil, true
end

function E._read_overlay_state_inner(g)
    local om = g.OVERLAY_MENU
    if om == nil or om == false then
        return false, "none"
    end
    local has_id = false
    if is_table(om) then
        local matched, saw
        local cfg = om.config
        if is_table(cfg) then
            matched, saw = E._classify_overlay_kind_str(cfg.id)
            if saw then has_id = true end
            if matched ~= nil then return true, matched end
            matched, saw = E._classify_overlay_kind_str(cfg.ID)
            if saw then has_id = true end
            if matched ~= nil then return true, matched end
            matched, saw = E._classify_overlay_kind_str(cfg.key)
            if saw then has_id = true end
            if matched ~= nil then return true, matched end
        end
        matched, saw = E._classify_overlay_kind_str(om.id)
        if saw then has_id = true end
        if matched ~= nil then return true, matched end
        matched, saw = E._classify_overlay_kind_str(om.ID)
        if saw then has_id = true end
        if matched ~= nil then return true, matched end
        matched, saw = E._classify_overlay_kind_str(om.key)
        if saw then has_id = true end
        if matched ~= nil then return true, matched end
    end
    return true, has_id and "other" or "overlay"
end

local function read_overlay_state(g)
    if not is_table(g) then
        return false, "none"
    end
    local ok, open, kind = pcall(E._read_overlay_state_inner, g)
    if not ok then
        return false, "none"
    end
    return open == true, kind or "none"
end

run_lifecycle_snapshot = function(g, phase)
    local out = {}
    local root = is_table(g) and g or {}
    local game = is_table(root.GAME) and root.GAME or {}
    local rr = is_table(game.round_resets) and game.round_resets or {}
    phase = phase or current_phase(root)
    local generation = math.floor(number_or(E._run_generation, 0))
    if generation < 0 then
        generation = 0
    end
    local start_kind = E._run_start_kind
    if start_kind ~= "new" and start_kind ~= "continue" then
        start_kind = "unknown"
    end
    local ante = math.floor(finite_or(number_or(rr.ante, number_or(game.ante, 1)), 1))
    local win_ante = number_or(game.win_ante, 8)
    local digest = run_digest_for_game(game)
    local overlay_open, overlay_kind = read_overlay_state(root)
    local settings_paused = is_table(root.SETTINGS) and root.SETTINGS.paused == true or false
    local inactive = nil
    if phase ~= "game_over" then
        inactive = resolve_inactive_phase(root)
    end
    out.phase = phase
    out.run_generation = generation
    out.run_start_kind = start_kind
    out.run_digest = digest
    out.run_seed = (inactive == nil) and E.extract_run_seed_from_game(game) or nil
    out.run_public_id = stable_hash_hex(
        "fsd_rid|"
            .. selected_back_key(root)
            .. "|"
            .. tostring(stake_level(root))
            .. "|"
            .. game_challenge_value(game)
            .. "|"
            .. tostring(win_ante)
    )
    out.overlay_open = overlay_open == true
    out.overlay_kind = overlay_kind
    out.settings_paused = settings_paused
    out.endless = (game.won == true) and (ante > win_ante)
    out.win_screen = (game.won == true) and (phase == "round_eval")
    out.inactive_phase = inactive
    out.ante = ante
    out.win_ante = win_ante
    return out
end

local function watch_state_token(g, phase_hint)
    local root = is_table(g) and g or {}
    local game = is_table(root.GAME) and root.GAME or {}
    local rr = is_table(game.round_resets) and game.round_resets or {}
    local phase = (type(phase_hint) == "string") and phase_hint or current_phase(root)
    local generation = math.floor(number_or(E._run_generation, 0))
    if generation < 0 then
        generation = 0
    end
    local start_kind = E._run_start_kind
    if start_kind ~= "new" and start_kind ~= "continue" then
        start_kind = "unknown"
    end
    local ante = math.floor(finite_or(number_or(rr.ante, number_or(game.ante, 1)), 1))
    local win_ante = number_or(game.win_ante, 8)
    local overlay_open, overlay_kind = read_overlay_state(root)
    local settings_paused = is_table(root.SETTINGS) and root.SETTINGS.paused == true or false
    local endless = (game.won == true) and (ante > win_ante)
    local win_screen = (game.won == true) and (phase == "round_eval")
    local inactive = nil
    if phase ~= "game_over" then
        inactive = resolve_inactive_phase(root)
    end
    return tostring(overlay_open == true)
        .. "|" .. tostring(overlay_kind)
        .. "|" .. tostring(settings_paused)
        .. "|" .. tostring(generation)
        .. "|" .. tostring(start_kind)
        .. "|" .. tostring(endless)
        .. "|" .. tostring(win_screen)
        .. "|" .. tostring(inactive or "")
end

-- Public card token for the exported state fingerprint. Hidden/face-down cards
-- return only a public back marker: this path NEVER inspects their center key,
-- config, or ability table. Visible cards use public fields only.
local function public_card_state_token(card)
    if not is_table(card) then
        return "~"
    end
    if card.facing == "back" or card.face_down == true then
        return "back"
    end
    local base = card_base(card)
    local parts = {
        center_key(card),
        type(base) == "table"
            and (fp_scalar(base.suit) .. ":" .. fp_scalar(base.value))
            or "~",
        fp_scalar(card_edition(card)),
        fp_scalar(card_seal(card)),
        card.debuff == true and "1" or "0",
        fp_scalar(card.cost) .. ":" .. fp_scalar(card.sell_cost),
        ability_fp(card),
    }
    return table.concat(parts, "|")
end

local function public_area_state_token(area)
    local cards = area_cards(area)
    local parts = { tostring(#cards) }
    for i = 1, #cards do
        parts[#parts + 1] = public_card_state_token(cards[i])
    end
    return table.concat(parts, "\1")
end

function E._public_state_fingerprint_inner(g)
    local phase = current_phase(g)
    local game = is_table(g.GAME) and g.GAME or {}
    local rr = is_table(game.round_resets) and game.round_resets or {}
    local cr = is_table(game.current_round) and game.current_round or {}
    local parts = {}
    local n = 0
    n = n + 1; parts[n] = "phase=" .. fp_scalar(phase)
    n = n + 1; parts[n] = "ante=" .. fp_scalar(finite_or(number_or(rr.ante, number_or(game.ante, 1)), 1))
    n = n + 1; parts[n] = "round=" .. fp_scalar(finite_or(number_or(game.round, 0), 0))
    n = n + 1; parts[n] = "dollars=" .. fp_scalar(finite_or(number_or(game.dollars, 0), 0))
    n = n + 1; parts[n] = "chips=" .. fp_scalar(finite_or(number_or(game.chips, 0), 0))
    n = n + 1; parts[n] = "skips=" .. fp_scalar(finite_or(number_or(game.skips, 0), 0))
    n = n + 1; parts[n] = "hands_played=" .. fp_scalar(finite_or(number_or(game.hands_played, 0), 0))
    n = n + 1; parts[n] = "unused_discards=" .. fp_scalar(finite_or(number_or(game.unused_discards, 0), 0))
    n = n + 1; parts[n] = "hands_left=" .. fp_scalar(finite_or(number_or(cr.hands_left, 0), 0))
    n = n + 1; parts[n] = "discards_left=" .. fp_scalar(finite_or(number_or(cr.discards_left, 0), 0))
    n = n + 1; parts[n] = "round_hands_played=" .. fp_scalar(finite_or(number_or(cr.hands_played, 0), 0))
    n = n + 1; parts[n] = "discards_used=" .. fp_scalar(finite_or(number_or(cr.discards_used, 0), 0))
    n = n + 1; parts[n] = "reroll_cost=" .. fp_scalar(finite_or(number_or(cr.reroll_cost, 5), 5))
    n = n + 1; parts[n] = "free_rerolls=" .. fp_scalar(finite_or(number_or(cr.free_rerolls, 0), 0))
    if phase == "round_eval" then
        n = n + 1; parts[n] = "cash_out=" .. fp_scalar(finite_or(number_or(cr.dollars, 0), 0))
    end
    n = n + 1; parts[n] = "back=" .. fp_scalar(selected_back_key(g))
    n = n + 1; parts[n] = "stake=" .. fp_scalar(stake_level(g))
    n = n + 1; parts[n] = "run_generation=" .. fp_scalar(math.max(0, math.floor(number_or(E._run_generation, 0))))
    n = n + 1; parts[n] = "challenge=" .. fp_scalar(game_challenge_value(game))
    n = n + 1; parts[n] = "win_ante=" .. fp_scalar(finite_or(number_or(game.win_ante, 8), 8))
    local digest = run_digest_for_game(game)
    if digest ~= nil then
        n = n + 1; parts[n] = "run_digest=" .. fp_scalar(digest)
    end
    n = n + 1; parts[n] = "blind_on_deck=" .. fp_scalar(optional_string_field(game.blind_on_deck) or "")
    n = n + 1; parts[n] = "boss_rerolled=" .. fp_scalar(rr.boss_rerolled == true)
    n = n + 1; parts[n] = "won=" .. fp_scalar(game.won == true)
    local blind = is_table(game.blind) and game.blind or nil
    if blind ~= nil then
        n = n + 1; parts[n] = "blind_key=" .. fp_scalar(blind.key)
        n = n + 1; parts[n] = "blind_name=" .. fp_scalar(blind.name)
        n = n + 1; parts[n] = "blind_chips=" .. fp_scalar(blind.chips)
        n = n + 1; parts[n] = "blind_mult=" .. fp_scalar(blind.mult)
        n = n + 1; parts[n] = "blind_dollars=" .. fp_scalar(blind.dollars)
        n = n + 1; parts[n] = "blind_boss=" .. fp_scalar(blind.boss == true)
        n = n + 1; parts[n] = "blind_disabled=" .. fp_scalar(blind.disabled == true)
    else
        n = n + 1; parts[n] = "blind=~"
    end
    local consumeables = g.consumeables or g.consumables
    local shop_visible = shop_open(g, phase)
    local pack_visible = phase == "pack_opening"
    n = n + 1; parts[n] = "hand_n=" .. fp_scalar(#area_cards(g.hand))
    n = n + 1; parts[n] = "jokers_n=" .. fp_scalar(#area_cards(g.jokers))
    n = n + 1; parts[n] = "consumables_n=" .. fp_scalar(#area_cards(consumeables))
    n = n + 1; parts[n] = "shop_jokers_n=" .. fp_scalar(#area_cards(g.shop_jokers))
    n = n + 1; parts[n] = "shop_vouchers_n=" .. fp_scalar(#area_cards(g.shop_vouchers))
    n = n + 1; parts[n] = "shop_booster_n=" .. fp_scalar(#area_cards(g.shop_booster))
    n = n + 1; parts[n] = "pack_cards_n=" .. fp_scalar(#area_cards(g.pack_cards))
    n = n + 1; parts[n] = "hand=" .. public_area_state_token(g.hand)
    n = n + 1; parts[n] = "jokers=" .. public_area_state_token(g.jokers)
    n = n + 1; parts[n] = "consumables=" .. public_area_state_token(consumeables)
    n = n + 1; parts[n] = "shop_jokers=" .. (shop_visible and public_area_state_token(g.shop_jokers) or "")
    n = n + 1; parts[n] = "shop_vouchers=" .. (shop_visible and public_area_state_token(g.shop_vouchers) or "")
    n = n + 1; parts[n] = "shop_booster=" .. (shop_visible and public_area_state_token(g.shop_booster) or "")
    n = n + 1; parts[n] = "pack_cards=" .. (pack_visible and public_area_state_token(g.pack_cards) or "")
    return stable_hash_hex(table.concat(parts, "\30"))
end

-- Deterministic fingerprint over public state only: phase, ante, round,
-- hands_left, discards_left, dollars, and public hand/joker/shop slots/cards.
-- Face-down cards never contribute hidden key/ability; unrevealed shop/pack
-- card identities are gated by the same visibility rules as the PlayerView.
public_state_fingerprint = function(g)
    if not is_table(g) then
        return stable_hash_hex("nil")
    end
    local ok, result = pcall(E._public_state_fingerprint_inner, g)
    if ok and type(result) == "string" then
        return result
    end
    return stable_hash_hex("error")
end

-- ---------------------------------------------------------------------------
-- HUD pacing control reader (throttled; never per-frame disk I/O)
-- ---------------------------------------------------------------------------
-- HUD F6 writes {"pacing":"normal"|"turbo"} to fsd_hud_control.json in the
-- BalatroFSD_HUD mod directory. We read it at most once per
-- hud_control_poll_interval_s (floor 0.5s) and cache the parsed override so
-- serialization never touches disk per frame. Missing/malformed files keep
-- pacing_mode_override = null (CLI/default pacing wins).

local function normalize_pacing_value(raw)
    if type(raw) ~= "string" then
        return nil
    end
    local value = raw:gsub("^%s+", ""):gsub("%s+$", ""):lower()
    if value == "normal" or value == "turbo" then
        return value
    end
    return nil
end

local function hud_control_candidate_paths()
    local explicit = E.config.hud_control_path
    if type(explicit) == "string" and explicit ~= "" then
        return { explicit }
    end
    local candidates = {}
    local seen = {}
    local function add(path)
        if type(path) == "string" and path ~= "" and not seen[path] then
            seen[path] = true
            candidates[#candidates + 1] = path
        end
    end
    local function add_with_sep(dir, file)
        if type(dir) ~= "string" or dir == "" then
            return
        end
        if dir:sub(-1) == "/" or dir:sub(-1) == "\\" then
            add(dir .. file)
        else
            local sep = dir:find("\\", 1, true) and "\\" or "/"
            add(dir .. sep .. file)
        end
    end
    local dir = E._mod_dir
    if dir == nil and type(resolve_mod_dir) == "function" then
        local ok_dir, resolved = pcall(resolve_mod_dir)
        if ok_dir and type(resolved) == "string" then
            dir = resolved
        end
    end
    if type(dir) == "string" and dir ~= "" then
        local trimmed = dir:gsub("[/\\]+$", "")
        local parent, leaf = trimmed:match("^(.*)[/\\]([^/\\]+)$")
        if parent ~= nil and leaf == "BalatroFSD_Exporter" then
            local sep = trimmed:sub(#parent + 1, #parent + 1)
            add(parent .. sep .. "BalatroFSD_HUD" .. sep .. E.HUD_CONTROL_FILE)
        end
        add_with_sep(trimmed, E.HUD_CONTROL_FILE)
    end
    local fallback = type(E.config.fallback_path) == "string" and E.config.fallback_path or nil
    if fallback == nil and type(E.fallback_path) == "function" then
        local ok_fb, resolved_fb = pcall(E.fallback_path)
        if ok_fb and type(resolved_fb) == "string" then
            fallback = resolved_fb
        end
    end
    if type(fallback) == "string" and fallback ~= "" then
        local parent = fallback:match("^(.*[/\\])")
        if parent ~= nil and parent ~= "" then
            add(parent .. E.HUD_CONTROL_FILE)
        end
    end
    pcall(function()
        local appdata = os.getenv and os.getenv("APPDATA")
        if type(appdata) == "string" and appdata ~= "" then
            add(appdata .. "\\Balatro\\Mods\\BalatroFSD_HUD\\" .. E.HUD_CONTROL_FILE)
            add(appdata .. "\\Balatro\\Mods\\BalatroFSD_Exporter\\" .. E.HUD_CONTROL_FILE)
        end
    end)
    return candidates
end

local function read_hud_pacing_control()
    local override = nil
    pcall(function()
        local candidates = hud_control_candidate_paths()
        for i = 1, #candidates do
            local path = candidates[i]
            E._pacing_io_opens = (E._pacing_io_opens or 0) + 1
            local fh = io.open(path, "rb")
            if fh then
                local ok_read, content = pcall(function()
                    return fh:read(E.MAX_HUD_CONTROL_BYTES + 1)
                end)
                pcall(function() fh:close() end)
                if ok_read and type(content) == "string" and #content <= E.MAX_HUD_CONTROL_BYTES then
                    local raw = content:match('"pacing"%s*:%s*"([^"]*)"')
                    local parsed = normalize_pacing_value(raw)
                    if parsed ~= nil then
                        override = parsed
                        E._pacing_last_error = nil
                    end
                end
                break
            end
        end
    end)
    return override
end

refresh_pacing_mode_override = function(now)
    now = tonumber(now) or now_seconds()
    local configured = number_or(
        E.config.hud_control_poll_interval_s,
        E.DEFAULT_HUD_CONTROL_POLL_INTERVAL_S
    )
    if configured < E.MIN_HUD_CONTROL_POLL_INTERVAL_S then
        configured = E.MIN_HUD_CONTROL_POLL_INTERVAL_S
    end
    local last = E._pacing_last_read_at
    if last ~= nil and now >= last and (now - last) < configured then
        return E._pacing_override
    end
    E._pacing_last_read_at = now
    local ok, value = pcall(read_hud_pacing_control)
    if not ok then
        E.stats.pacing_errors = (E.stats.pacing_errors or 0) + 1
        E._pacing_last_error = tostring(value)
        E._pacing_override = nil
        return nil
    end
    E.stats.pacing_reads = (E.stats.pacing_reads or 0) + 1
    E._pacing_override = value
    return value
end

local function compute_ui_fingerprint(g)
    if not is_table(g) or not is_table(g.hand) then
        return stable_hash_hex("ui|~|0")
    end
    local hl_fp = highlighted_fp(g.hand.highlighted)
    local hl_cnt = int_or(g.hand.highlighted_count, 0)
    return stable_hash_hex("ui|" .. hl_fp .. "|" .. tostring(hl_cnt))
end

local function build_fsd_meta(g, phase, now, frame_id_override, board_fp_override, readiness_override)
    local readiness = (
        is_table(readiness_override)
        and (readiness_override ~= E._readiness_probe or E._readiness_probe_phase == phase)
    ) and readiness_override or inspect_readiness(g, phase)
    local meta = new_object()
    local board_fp = (type(board_fp_override) == "string") and board_fp_override or public_state_fingerprint(g)
    meta.state_epoch = next_state_epoch(
        g,
        phase,
        readiness.blind_on_deck,
        readiness.skips_count,
        board_fp
    )
    meta.phase_ready = readiness.phase_ready == true
    meta.anim_idle = readiness.anim_idle == true
    meta.state_fingerprint = board_fp
    meta.board_fingerprint = board_fp
    meta.ui_fingerprint = compute_ui_fingerprint(g)
    if type(frame_id_override) == "number" then
        meta.frame_id = math.floor(frame_id_override)
    else
        meta.frame_id = math.floor(E._frame_id or 0)
    end
    local pacing = refresh_pacing_mode_override(now)
    meta.pacing_mode_override = pacing ~= nil and pacing or JSON_NULL
    meta.state_complete = readiness.state_complete == true
    meta.controller_locked = readiness.controller_locked == true
    meta.blind_on_deck = readiness.blind_on_deck ~= nil and readiness.blind_on_deck or JSON_NULL
    meta.blind_status_on_deck = (
        readiness.blind_status_on_deck ~= nil and readiness.blind_status_on_deck or JSON_NULL
    )
    meta.skips_count = finite_or(readiness.skips_count, 0)
    meta.pack_open = readiness.pack_open == true
    meta.tag_transition_pending = readiness.tag_transition_pending == true
    meta.blind_select_ready = readiness.blind_select_ready == true
    meta.queues_base_len = finite_or(readiness.queues_base_len, 0)
    meta.queues_main_len = finite_or(readiness.queues_main_len, 0)
    meta.queues_other_len = finite_or(readiness.queues_other_len, 0)
    meta.queues_pending_n = finite_or(readiness.queues_pending_n, 0)
    local qsum = new_object()
    qsum.base = finite_or(readiness.queues_base_len, 0)
    qsum.main = finite_or(readiness.queues_main_len, 0)
    qsum.other = finite_or(readiness.queues_other_len, 0)
    qsum.pending_blocking = finite_or(readiness.queues_pending_n, 0)
    meta.queue_summary = qsum
    meta.pack_cards_n = finite_or(readiness.pack_cards_n, 0)
    meta.shop_jokers_n = finite_or(readiness.shop_jokers_n, 0)
    meta.shop_vouchers_n = finite_or(readiness.shop_vouchers_n, 0)
    meta.shop_booster_n = finite_or(readiness.shop_booster_n, 0)
    meta.hand_cards_n = finite_or(readiness.hand_cards_n, 0)
    meta.joker_cards_n = finite_or(readiness.joker_cards_n, 0)
    meta.round_eval_ready = readiness.round_eval_ready == true
    meta.raw_state = type(readiness.raw_state) == "string" and readiness.raw_state or "UNKNOWN"
    meta.terminal_state = phase == "game_over"
    local life = run_lifecycle_snapshot(g, phase)
    local inactive = life.inactive_phase
    meta.inactive_phase = inactive ~= nil and inactive or JSON_NULL
    meta.run_generation = life.run_generation
    meta.run_start_kind = life.run_start_kind
    meta.run_digest = life.run_digest ~= nil and life.run_digest or JSON_NULL
    meta.seed = life.run_seed ~= nil and life.run_seed or JSON_NULL
    meta.run_public_id = life.run_public_id
    meta.overlay_open = life.overlay_open == true
    meta.overlay_kind = life.overlay_kind
    meta.settings_paused = life.settings_paused == true
    meta.actionable = (
        readiness.actionable == true
        and meta.phase_ready == true
        and meta.anim_idle == true
        and meta.overlay_open ~= true
        and meta.settings_paused ~= true
        and meta.terminal_state ~= true
        and inactive == nil
        and (phase ~= "round_eval" or meta.round_eval_ready == true)
    )
    meta.endless = life.endless == true
    meta.win_screen = life.win_screen == true
    if E.config.emit_timing_meta == true then
        if type(E._last_export_ms) == "number" and E._last_export_ms == E._last_export_ms then
            meta.export_ms = math.max(0, E._last_export_ms)
        end
        if type(E._last_send_ms) == "number" and E._last_send_ms == E._last_send_ms then
            meta.send_ms = math.max(0, E._last_send_ms)
        end
        if type(now) == "number" and now == now then
            meta.export_ts_s = now
        end
    end
    return meta
end

-- ---------------------------------------------------------------------------
-- Public hand-scoring Joker trigger side-channel
-- ---------------------------------------------------------------------------
-- Captures only the public feedback the game itself shows during hand scoring:
-- the Joker slot index (by table identity in G.jokers.cards), the displayed
-- effect category, and the displayed text/extra.message. It never reads any
-- field of the Card/Joker table (no config.center.key, ability, base, edition,
-- key, name, stats, or hidden identity of a face-down Joker).

local function build_last_hand_joker_triggers()
    local out = new_array()
    local raw = E._last_hand_joker_triggers
    if not is_table(raw) then
        return out
    end
    for i = 1, #raw do
        local entry = raw[i]
        if is_table(entry) then
            local obj = new_object()
            obj.slot = int_or(entry.slot, 0)
            obj.effect = type(entry.effect) == "string" and entry.effect or "Other"
            obj.text = type(entry.text) == "string" and entry.text or ""
            out[#out + 1] = obj
        end
    end
    return out
end

local function joker_trigger_effect(extra)
    if type(extra) ~= "table" then
        return "Other"
    end
    if extra.repetitions ~= nil then
        return "Again"
    elseif extra.Xmult_mod ~= nil or extra.x_mult_mod ~= nil then
        return "XMult"
    elseif extra.chip_mod ~= nil then
        return "+Chips"
    elseif extra.mult_mod ~= nil then
        return "+Mult"
    end
    return "Other"
end

function E._capture_joker_trigger(card, eval_type, amt, percent, dir, extra)
    if not is_table(card) then
        return
    end
    local root = rawget(_G, "G")
    if not is_table(root) then
        root = G
    end
    if not is_table(root) or not is_table(root.jokers) then
        return
    end
    local cards = root.jokers.cards
    if type(cards) ~= "table" then
        return
    end
    local slot = nil
    for i = 1, #cards do
        if cards[i] == card then
            slot = i - 1
            break
        end
    end
    if slot == nil then
        return
    end
    -- Edition bonuses (Foil/Holo/Polychrome) are public per-Joker metadata the
    -- tracker remembers before entry; do not let them masquerade as identity
    -- trigger feedback on an otherwise silent/conditional Joker.
    if type(extra) == "table" and extra.edition == true then
        return
    end
    local text = ""
    if type(extra) == "table" and type(extra.message) == "string" then
        text = extra.message
        if #text > 64 then
            text = text:sub(1, 64)
        end
    end
    local effect = joker_trigger_effect(extra)
    local list = E._last_hand_joker_triggers
    if not is_table(list) then
        list = {}
        E._last_hand_joker_triggers = list
    end
    if #list < 64 then
        list[#list + 1] = { slot = slot, effect = effect, text = text }
    end
end

local function is_screenwipe_nil_error(err)
    if type(err) ~= "string" then
        return false
    end
    local lower = err:lower()
    return lower:find("screenwipe", 1, true) ~= nil
        and lower:find("nil", 1, true) ~= nil
end

local function run_with_screenwipe_add_event_guard(root, fn, skip_when_nil, ...)
    local em = is_table(root) and root.E_MANAGER or nil
    local orig_add_event = is_table(em) and type(em.add_event) == "function" and em.add_event or nil
    local had_own_add_event = is_table(em) and rawget(em, "add_event") ~= nil or false
    local guarded_add_event = nil
    local wrapped_events = nil
    if orig_add_event ~= nil then
        wrapped_events = setmetatable({}, { __mode = "k" })
        guarded_add_event = function(self, event, queue, front, ...)
            if is_table(event) and type(event.func) == "function" and not wrapped_events[event.func] then
                local orig_ev_func = event.func
                local wrapped_ev_func
                wrapped_ev_func = function(...)
                    if skip_when_nil and root.screenwipe == nil then
                        return true
                    end
                    local ok, r1, r2, r3, r4 = pcall(
                        run_with_screenwipe_add_event_guard,
                        root,
                        orig_ev_func,
                        skip_when_nil,
                        ...
                    )
                    if not ok then
                        if is_screenwipe_nil_error(r1) then
                            return true
                        end
                        error(r1, 0)
                    end
                    return r1, r2, r3, r4
                end
                wrapped_events[wrapped_ev_func] = true
                event.func = wrapped_ev_func
            end
            return orig_add_event(self, event, queue, front, ...)
        end
        em.add_event = guarded_add_event
    end
    local ok, r1, r2, r3, r4 = pcall(fn, ...)
    if orig_add_event ~= nil and em.add_event == guarded_add_event then
        if had_own_add_event then
            em.add_event = orig_add_event
        else
            em.add_event = nil
        end
    end
    if not ok then
        error(r1, 0)
    end
    return r1, r2, r3, r4
end

local function install_screenwipe_func_guard(root, func_name, skip_when_nil)
    if not is_table(root) or not is_table(root.FUNCS) then
        return false
    end
    local orig = root.FUNCS[func_name]
    if type(orig) ~= "function" then
        return false
    end
    if E._screenwipe_hook_wrappers[orig] == true then
        return true
    end
    local wrapper = function(...)
        if skip_when_nil and root.screenwipe == nil then
            return
        end
        local ok, r1, r2, r3, r4 = pcall(
            run_with_screenwipe_add_event_guard,
            root,
            orig,
            skip_when_nil,
            ...
        )
        if not ok then
            if is_screenwipe_nil_error(r1) then
                return
            end
            error(r1, 0)
        end
        return r1, r2, r3, r4
    end
    E._screenwipe_hook_wrappers[wrapper] = true
    root.FUNCS[func_name] = wrapper
    return true
end

function E.install_game_hooks(g)
    local root = is_table(g) and g or rawget(_G, "G")
    if not is_table(root) then
        root = G
    end
    if not is_table(root) then
        return false
    end
    -- Guard Balatro 1.0.1o G.FUNCS.wipe_off / wipe_on against queued REAL-timer
    -- events indexing G.screenwipe after it has been cleared to nil.
    install_screenwipe_func_guard(root, "wipe_off", true)
    install_screenwipe_func_guard(root, "wipe_on", false)
    if not E._trigger_eval_hook_installed
        and is_table(root.FUNCS)
        and type(root.FUNCS.evaluate_play) == "function"
    then
        local orig_eval = root.FUNCS.evaluate_play
        root.FUNCS.evaluate_play = function(...)
            E._last_hand_joker_triggers = {}
            E._scoring_capture_active = true
            local ok, result = pcall(orig_eval, ...)
            E._scoring_capture_active = false
            if not ok then
                error(result)
            end
            return result
        end
        E._trigger_eval_hook_installed = true
    end
    if not E._trigger_status_hook_installed
        and type(rawget(_G, "card_eval_status_text")) == "function"
    then
        local orig_status = rawget(_G, "card_eval_status_text")
        rawset(_G, "card_eval_status_text", function(...)
            local card, eval_type, amt, percent, dir, extra = ...
            if E._scoring_capture_active then
                pcall(E._capture_joker_trigger, card, eval_type, amt, percent, dir, extra)
            end
            return orig_status(...)
        end)
        E._trigger_status_hook_installed = true
    end
    -- start_run hook: monotonic run generation + new/continue classification.
    -- Wrap only one entry point (root.start_run preferred, else FUNCS.start_run)
    -- so delegated calls never double-increment.
    local hook_owner = nil
    local hook_orig = nil
    if type(root.start_run) == "function" then
        hook_owner = root
        hook_orig = root.start_run
    elseif is_table(root.FUNCS) and type(root.FUNCS.start_run) == "function" then
        hook_owner = root.FUNCS
        hook_orig = root.FUNCS.start_run
    end
    if hook_owner ~= nil
        and E._run_hook_wrappers[hook_owner] ~= hook_orig
    then
        local ok_install, wrapper = pcall(function()
            local wrapped = function(self, args, ...)
                E._run_generation = math.max(
                    0,
                    math.floor(number_or(E._run_generation, 0))
                ) + 1
                local kind = "new"
                if is_table(args) and args.savetext ~= nil then
                    kind = "continue"
                else
                    local extra1 = select(1, ...)
                    if is_table(extra1) and extra1.savetext ~= nil then
                        kind = "continue"
                    end
                end
                E._run_start_kind = kind
                E._run_generation_pending = true
                E._last_watch_fp = nil -- force urgent watch edge emission
                return hook_orig(self, args, ...)
            end
            hook_owner.start_run = wrapped
            return wrapped
        end)
        if ok_install and wrapper ~= nil then
            E._run_hook_wrappers[hook_owner] = wrapper
            E._start_run_hook_installed = true
            E._run_hook_owner = hook_owner
            E._run_hook_table = hook_owner
        else
            E._start_run_hook_installed = false
            E._run_hook_owner = nil
            E._run_hook_table = nil
        end
    elseif hook_owner ~= nil then
        E._start_run_hook_installed = true
        E._run_hook_owner = hook_owner
        E._run_hook_table = hook_owner
    end
    return E._trigger_eval_hook_installed and E._trigger_status_hook_installed
end

-- ---------------------------------------------------------------------------
-- PlayerView assembly
-- ---------------------------------------------------------------------------

function E.serialize_player_view(g, now, frame_id_override, board_fp_override, readiness_override)
    g = g or G
    pcall(E.install_game_hooks, g)
    reset_card_ids(g)
    local phase = current_phase(g)
    local verified_win = update_verified_win(g, phase)
    local game = is_table(g) and g.GAME or {}
    local out = new_object()
    out.format = E.PLAYER_VIEW_FORMAT
    out.phase = phase
    out.run = build_run_cached(g, phase, verified_win)
    out.game = build_game(g, phase)
    out.current_round = build_current_round(g, phase)
    out.blind = build_blind(g)
    out.blinds = build_blinds_cached(g)
    out.hands = build_hands_cached(g)
    out.vouchers = sorted_string_list(game.used_vouchers)
    out.tags = build_held_tags(g)
    out.consumable_usage = build_consumable_usage(g)
    out.hand = build_cards(g and g.hand, "hand")
    out.play = build_cards(g and g.play, "play")
    out.jokers = build_cards(g and g.jokers, "jokers")
    out.consumables = build_cards(g and (g.consumeables or g.consumables), "consumables")
    out.shop = build_shop(g, phase)
    out.pack = build_pack(g, phase)
    out.deck = build_deck_cached(g)
    out.deck_size = #area_cards(g and g.deck)
    out.discard_size = #area_cards(g and g.discard)
    out.last_score = build_last_score(g)
    out.last_play = build_last_play(g)
    local fsd_meta = build_fsd_meta(g, phase, now, frame_id_override, board_fp_override, readiness_override)
    out.fsd_meta = fsd_meta
    out.round_eval_ready = fsd_meta.round_eval_ready == true
    out.win_verified = verified_win == true
    out.last_hand_joker_triggers = build_last_hand_joker_triggers()
    return out
end

function E.build_player_view(g, now)
    return E.serialize_player_view(g, now)
end

function E.export_json(g, now)
    return E.encode_json(E.serialize_player_view(g, now))
end

-- ---------------------------------------------------------------------------
-- Transport: persistent loopback TCP NDJSON + atomic JSON fallback
-- ---------------------------------------------------------------------------

function E.configure(opts)
    if type(opts) ~= "table" then
        return E.config
    end
    if opts.enabled ~= nil then
        E.config.enabled = opts.enabled == true
    end
    if opts.host ~= nil then
        if type(opts.host) == "string" and opts.host ~= "" then
            if is_loopback_host(opts.host) then
                E.config.host = opts.host:gsub("^%s+", ""):gsub("%s+$", "")
            else
                E.last_error = "non-loopback host rejected: " .. tostring(opts.host)
            end
        else
            E.last_error = "invalid host rejected"
        end
    end
    if opts.port ~= nil then
        local port = int_or(opts.port, E.config.port)
        if port >= 1 and port <= 65535 then
            E.config.port = port
        end
    end
    if type(opts.fallback_file) == "string" and opts.fallback_file ~= "" then
        E.config.fallback_file = opts.fallback_file
    end
    if opts.fallback_path ~= nil then
        if type(opts.fallback_path) == "string" and opts.fallback_path ~= "" then
            E.config.fallback_path = opts.fallback_path
        else
            E.config.fallback_path = nil
        end
        E._pacing_override = nil
        E._pacing_last_read_at = nil
    end
    if opts.hud_control_path ~= nil then
        if type(opts.hud_control_path) == "string" and opts.hud_control_path ~= "" then
            E.config.hud_control_path = opts.hud_control_path
        else
            E.config.hud_control_path = nil
        end
        E._pacing_override = nil
        E._pacing_last_read_at = nil
        E._pacing_last_error = nil
    end
    if opts.hud_control_poll_interval_s ~= nil then
        local v = number_or(opts.hud_control_poll_interval_s, nil)
        if v ~= nil and v == v and v >= E.MIN_HUD_CONTROL_POLL_INTERVAL_S then
            E.config.hud_control_poll_interval_s = v
        end
    end
    if opts.diag_log_path ~= nil then
        if type(opts.diag_log_path) == "string" and opts.diag_log_path ~= "" then
            E.config.diag_log_path = opts.diag_log_path
        else
            E.config.diag_log_path = nil
        end
    end
    for _, key in ipairs({
        "min_push_interval_s",
        "tcp_timeout_s",
        "tcp_heartbeat_interval_s",
        "reconnect_backoff_s",
        "fallback_write_interval_s",
        "fallback_retry_backoff_s",
        "connect_timeout_s",
    }) do
        if opts[key] ~= nil then
            local v = number_or(opts[key], nil)
            if v ~= nil and v == v and v >= 0 then
                if key == "fallback_write_interval_s" and v < E.MIN_FALLBACK_WRITE_INTERVAL_S then
                    v = E.MIN_FALLBACK_WRITE_INTERVAL_S
                elseif key == "fallback_retry_backoff_s" and v < 0.05 then
                    v = 0.05
                elseif key == "connect_timeout_s" and v < 0.1 then
                    v = 0.1
                end
                E.config[key] = v
            end
        end
    end
    if opts.always_write_file ~= nil then
        E.config.always_write_file = opts.always_write_file == true
    end
    if opts.mod_dir ~= nil then
        if type(opts.mod_dir) == "string" and opts.mod_dir ~= "" then
            E._mod_dir = opts.mod_dir
        else
            E._mod_dir = nil
        end
        E._pacing_override = nil
        E._pacing_last_read_at = nil
    end
    if opts.diag_log_path ~= nil then
        if type(opts.diag_log_path) == "string" and opts.diag_log_path ~= "" then
            E.config.diag_log_path = opts.diag_log_path
        else
            E.config.diag_log_path = nil
        end
    end
    return E.config
end

function E.reset_transport()
    if E._socket ~= nil then
        pcall(function() E._socket:close() end)
    end
    E._socket = nil
    E._socket_module = nil
    E._socket_checked = false
    E._socket_connecting = false
    E._send_buffer = ""
    E._send_pending_line = nil
    E._send_buffer_started = false
    E._last_buffered_payload = nil
    E._recv_buffer = ""
    E._ctrl_outbound = {}
    E._ctrl_send_seq = 0
    E._frame_id = 0
    E._last_delivered_board_fp = nil
    E._last_delivered_ui_fp = nil
    E._last_delivered_phase = nil
    E._last_export_ms = nil
    E._last_send_ms = nil
    E._last_seq_t = nil
    local bus = init_bus()
    bus.tcp_connected = false
    bus.last_inbound_t = 0
    E._next_connect_at = 0
    E._connect_deadline = nil
    E._last_payload = nil
    E._last_pushed_phase = nil
    E._last_fallback_state_key = nil
    E._last_fallback_payload = nil
    E._last_fallback_write_at = nil
    E._pending_fallback_payload = nil
    E._pending_fallback_state_key = nil
    E._fallback_failure_count = 0
    E._fallback_next_retry_at = 0
    E._last_tick_t = nil
    E._last_tcp_heartbeat_t = nil
    E._cached_fp = nil
    E._cached_payload = nil
    E._cached_state_key = nil
    E._cached_phase = nil
    E._phase_cache_valid = false
    E._last_non_terminal_phase = nil
    E._prev_phase_ready = nil
    E._prev_anim_idle = nil
    E._pending_urgent_edge = false
    clear_section_caches()
    E.last_error = nil
end

resolve_mod_dir = function()
    if E._mod_dir ~= nil then
        return E._mod_dir
    end
    local dir = nil
    pcall(function()
        local appdata = os.getenv and os.getenv("APPDATA")
        if appdata and #appdata > 0 then
            dir = appdata .. "\\Balatro\\Mods\\BalatroFSD_Exporter\\"
        end
    end)
    if not dir then
        pcall(function()
            if type(love) == "table"
                and type(love.filesystem) == "table"
                and type(love.filesystem.getSaveDirectory) == "function"
            then
                local save_dir = love.filesystem.getSaveDirectory()
                if type(save_dir) == "string" and #save_dir > 0 then
                    dir = save_dir .. "/Mods/BalatroFSD_Exporter/"
                end
            end
        end)
    end
    if type(dir) == "string" and dir ~= "" then
        if not (dir:sub(-1) == "/" or dir:sub(-1) == "\\") then
            dir = dir .. "/"
        end
        E._mod_dir = dir
        return dir
    end
    return nil
end

function E.fallback_path()
    if type(E.config.fallback_path) == "string" and E.config.fallback_path ~= "" then
        return E.config.fallback_path
    end
    local dir = resolve_mod_dir()
    if dir ~= nil then
        return dir .. E.config.fallback_file
    end
    return E.config.fallback_file or E.DEFAULT_FALLBACK_FILE
end

local function path_exists(path)
    local fh = io.open(path, "rb")
    if fh then
        pcall(function() fh:close() end)
        return true
    end
    return false
end

local function safe_rename(src, dst)
    local ok, result, err = pcall(os.rename, src, dst)
    if ok and result then
        return true, nil
    end
    if ok then
        return false, err or "rename failed"
    end
    return false, result or "rename failed"
end

-- Windows-safe atomic replace without ever unlinking the destination first.
-- Some Windows Lua builds cannot os.rename over an existing file, so after a
-- direct rename fails we swap via a backup name: destination -> backup,
-- temp -> destination, then remove backup best-effort. On install failure the
-- old destination is restored from backup; temp/backup are preserved for a
-- safe retry and the destination is never lost.
function E.replace_file_atomic(tmp, path)
    local backup = path .. ".bak"
    local max_attempts = math.max(1, int_or(E.RENAME_MAX_ATTEMPTS, 3))
    local last_err = nil
    for _ = 1, max_attempts do
        if not path_exists(path) and path_exists(backup) then
            local recovered, rerr = safe_rename(backup, path)
            if not recovered then
                last_err = rerr
            end
        end
        local direct_ok, derr = safe_rename(tmp, path)
        if direct_ok then
            if path_exists(backup) then
                pcall(os.remove, backup)
            end
            return true, nil
        end
        last_err = derr
        if path_exists(path) then
            if path_exists(backup) then
                pcall(os.remove, backup)
            end
            if not path_exists(backup) then
                local moved, merr = safe_rename(path, backup)
                if moved then
                    local placed, perr = safe_rename(tmp, path)
                    if placed then
                        pcall(os.remove, backup)
                        return true, nil
                    end
                    last_err = perr or last_err
                    local restored, rerr = safe_rename(backup, path)
                    if not restored then
                        last_err = rerr or last_err
                    end
                else
                    last_err = merr or last_err
                end
            end
        end
    end
    if path_exists(path) then
        pcall(os.remove, tmp)
    end
    return false, "rename: " .. tostring(last_err)
end

function E.write_atomic(payload)
    local path = E.fallback_path()
    if type(path) ~= "string" or path == "" then
        return false, "no fallback path"
    end
    local tmp = path .. ".tmp"
    local fh, err = io.open(tmp, "wb")
    if not fh then
        return false, "open: " .. tostring(err)
    end
    local call_ok, write_res, werr = pcall(function()
        return fh:write(payload)
    end)
    if not call_ok or not write_res then
        pcall(function() fh:close() end)
        pcall(os.remove, tmp)
        return false, "write: " .. tostring(write_res or werr)
    end
    pcall(function() fh:flush() end)
    pcall(function() fh:close() end)
    return E.replace_file_atomic(tmp, path)
end

local function fallback_min_interval_s()
    local configured = number_or(
        E.config.fallback_write_interval_s,
        E.DEFAULT_FALLBACK_WRITE_INTERVAL_S
    )
    if configured < E.MIN_FALLBACK_WRITE_INTERVAL_S then
        configured = E.MIN_FALLBACK_WRITE_INTERVAL_S
    end
    return configured
end

local function fallback_backoff_base_s()
    local configured = number_or(
        E.config.fallback_retry_backoff_s,
        E.DEFAULT_FALLBACK_RETRY_BACKOFF_S
    )
    if configured < 0.05 then
        configured = 0.05
    end
    return configured
end

local function note_fallback_failure(now)
    E._fallback_failure_count = (E._fallback_failure_count or 0) + 1
    local base = fallback_backoff_base_s()
    local exponent = math.min(math.max(E._fallback_failure_count - 1, 0), 8)
    local delay = math.min(E.MAX_FALLBACK_RETRY_BACKOFF_S, base * (2 ^ exponent))
    E._fallback_next_retry_at = now + delay
end

local function schedule_fallback_write(payload, state_key, now)
    if E._last_fallback_payload ~= nil and payload == E._last_fallback_payload then
        if E._pending_fallback_payload == payload then
            E._pending_fallback_payload = nil
            E._pending_fallback_state_key = nil
        end
        if state_key ~= nil then
            E._last_fallback_state_key = state_key
        end
        return true, nil, "unchanged"
    end
    if now < (E._fallback_next_retry_at or 0) then
        E._pending_fallback_payload = payload
        E._pending_fallback_state_key = state_key
        return false, E.last_error or "fallback backoff", "backoff"
    end
    local min_interval = fallback_min_interval_s()
    if E._last_fallback_write_at ~= nil
        and (now - E._last_fallback_write_at) < min_interval
    then
        E._pending_fallback_payload = payload
        E._pending_fallback_state_key = state_key
        return false, "fallback write throttled", "throttled"
    end
    local file_ok, file_err = E.write_atomic(payload)
    if file_ok then
        E.stats.fallback_writes = E.stats.fallback_writes + 1
        E._last_fallback_payload = payload
        E._last_fallback_write_at = now
        if state_key ~= nil then
            E._last_fallback_state_key = state_key
        end
        E._fallback_failure_count = 0
        E._fallback_next_retry_at = 0
        if E._pending_fallback_payload == payload then
            E._pending_fallback_payload = nil
            E._pending_fallback_state_key = nil
        end
        return true, nil, "written"
    end
    E.stats.fallback_errors = E.stats.fallback_errors + 1
    note_fallback_failure(now)
    E._pending_fallback_payload = payload
    E._pending_fallback_state_key = state_key
    E.last_error = file_err
    return false, file_err, "error"
end

local function flush_pending_fallback(now)
    local payload = E._pending_fallback_payload
    if payload == nil then
        return
    end
    if E._last_fallback_payload == payload then
        E._pending_fallback_payload = nil
        E._pending_fallback_state_key = nil
        return
    end
    if now < (E._fallback_next_retry_at or 0) then
        return
    end
    local min_interval = fallback_min_interval_s()
    if E._last_fallback_write_at ~= nil
        and (now - E._last_fallback_write_at) < min_interval
    then
        return
    end
    schedule_fallback_write(payload, E._pending_fallback_state_key, now)
end

local function fallback_file_exists()
    local path = E.fallback_path()
    if type(path) ~= "string" or path == "" then
        return false
    end
    local fh = io.open(path, "rb")
    if fh then
        fh:close()
        return true
    end
    return false
end

local function get_socket_module()
    if E._socket_checked then
        return E._socket_module
    end
    E._socket_checked = true
    local ok, mod = pcall(require, "socket")
    if ok and is_table(mod) and type(mod.tcp) == "function" then
        E._socket_module = mod
    else
        E._socket_module = nil
    end
    return E._socket_module
end

local function is_pending_socket_error(err)
    local text = tostring(err or ""):lower()
    if text == "" then
        return false
    end
    local pending_markers = {
        "timeout",
        "would block",
        "already in progress",
        "einprogress",
        "ewouldblock",
        "try again",
    }
    for i = 1, #pending_markers do
        if text:find(pending_markers[i], 1, true) ~= nil then
            return true
        end
    end
    return false
end

local function socket_writable(sock)
    local mod = E._socket_module
    if type(mod) ~= "table" or type(mod.select) ~= "function" then
        return nil
    end
    local ok, _readable, writable = pcall(mod.select, {}, { sock }, 0)
    if not ok or type(writable) ~= "table" then
        return nil
    end
    if writable[sock] then
        return true
    end
    for i = 1, #writable do
        if writable[i] == sock then
            return true
        end
    end
    return false
end

local function set_bus_connected(connected)
    local bus = init_bus()
    bus.tcp_connected = connected == true
end

function E.is_tcp_connected()
    return E._socket ~= nil and E._socket_connecting ~= true
end

local function close_socket(now)
    if E._socket ~= nil then
        pcall(function()
            if E._socket.close then E._socket:close() end
        end)
    end
    E._socket = nil
    E._socket_connecting = false
    E._connect_deadline = nil
    E._send_buffer = ""
    E._send_pending_line = nil
    E._send_buffer_started = false
    E._last_buffered_payload = nil
    E._recv_buffer = ""
    E._next_connect_at = (now or 0) + E.config.reconnect_backoff_s
    set_bus_connected(false)
end

local function ensure_socket(now)
    if E._socket ~= nil then
        return E._socket
    end
    if now < (E._next_connect_at or 0) then
        return nil
    end
    if not is_loopback_host(E.config.host) then
        E._next_connect_at = now + E.config.reconnect_backoff_s
        E.last_error = "non-loopback host blocked: " .. tostring(E.config.host)
        return nil
    end
    local socket_mod = get_socket_module()
    if socket_mod == nil then
        E._next_connect_at = now + E.config.reconnect_backoff_s
        E.last_error = "LuaSocket unavailable"
        return nil
    end
    local sock = socket_mod.tcp()
    if sock == nil then
        E._next_connect_at = now + E.config.reconnect_backoff_s
        E.last_error = "socket.tcp unavailable"
        return nil
    end
    -- Keep the balance/network update path non-blocking: all socket operations
    -- use zero timeout and pending connects are resolved lazily on later ticks.
    pcall(function()
        if sock.settimeout then
            sock:settimeout(0)
        end
    end)
    local ok, err = sock:connect(E.config.host, E.config.port)
    if not ok then
        if is_pending_socket_error(err) and type(socket_mod.select) == "function" then
            E._socket = sock
            E._socket_connecting = true
            local connect_timeout = number_or(
                E.config.connect_timeout_s,
                E.DEFAULT_CONNECT_TIMEOUT_S
            )
            if connect_timeout < 0.1 then
                connect_timeout = 0.1
            end
            E._connect_deadline = now + connect_timeout
            E._next_connect_at = 0
            E.last_error = nil
            return sock
        end
        pcall(function()
            if sock.close then sock:close() end
        end)
        E._next_connect_at = now + E.config.reconnect_backoff_s
        E.last_error = "connect: " .. tostring(err)
        return nil
    end
    E._socket = sock
    E._socket_connecting = false
    E._connect_deadline = nil
    E._next_connect_at = 0
    set_bus_connected(true)
    return sock
end

local function count_newlines(text)
    local count = 0
    for _ in string.gmatch(text or "", "\n") do
        count = count + 1
    end
    return count
end

local function line_has_confirm_seq(line)
    if type(line) ~= "string" then
        return false
    end
    return line:find('"confirm_seq"', 1, true) ~= nil
end

function E.enqueue_control_line(line)
    if type(line) ~= "string" or #line == 0 then
        return false, "empty control line"
    end
    if line:sub(-1) ~= "\n" then
        line = line .. "\n"
    end
    if #line > E.MAX_PAYLOAD_BYTES then
        E.stats.payload_errors = (E.stats.payload_errors or 0) + 1
        return false, "control payload exceeds max bytes"
    end
    local q = E._ctrl_outbound
    if type(q) ~= "table" then
        q = {}
        E._ctrl_outbound = q
    end
    if #q >= E.MAX_CTRL_OUTBOUND then
        E.stats.ctrl_dropped = (E.stats.ctrl_dropped or 0) + 1
        local drop_idx = 1
        for i = 1, #q do
            if not line_has_confirm_seq(q[i]) then
                drop_idx = i
                break
            end
        end
        table.remove(q, drop_idx)
    end
    q[#q + 1] = line
    return true, nil
end

-- Extract envelope metadata without building a full JSON AST (zero churn).
local function parse_envelope_header(line)
    local msg_type = line:match('"type"%s*:%s*"([^"]*)"')
    local seq = tonumber(line:match('"seq"%s*:%s*([%-0-9%.eE]+)')) or 0
    local frame_id = tonumber(line:match('"frame_id"%s*:%s*([%-0-9%.eE]+)')) or 0
    local board_fp = line:match('"board_fingerprint"%s*:%s*"([^"]*)"') or ""
    local ui_fp = line:match('"ui_fingerprint"%s*:%s*"([^"]*)"') or ""
    return msg_type, seq, frame_id, board_fp, ui_fp
end

local function is_accepted_inbound_type(msg_type)
    return msg_type == "hud_state"
        or msg_type == "confirm_ack"
        or msg_type == "update_status"
end

-- Non-blocking full-duplex receive inside love.update:
-- 1. Pass E._recv_buffer into sock:receive("*l", E._recv_buffer).
-- 2. Preserve partial bytes on err == "timeout"; cap at MAX_RECV_BUFFER_BYTES.
-- 3. Strip trailing CR; bound loop to MAX_DRAIN_PER_FRAME.
function E.poll_inbound(now)
    local sock = E._socket
    if sock == nil or E._socket_connecting == true or type(sock.receive) ~= "function" then
        return 0
    end
    now = tonumber(now) or now_seconds()
    local received = 0
    local bus = init_bus()
    for _ = 1, E.MAX_DRAIN_PER_FRAME do
        local line, err, partial = sock:receive("*l", E._recv_buffer)
        if line ~= nil then
            E._recv_buffer = ""
            line = line:gsub("\r$", "")
            if #line > 0 then
                local msg_type, seq, frame_id, board_fp, ui_fp = parse_envelope_header(line)
                if is_accepted_inbound_type(msg_type) then
                    bus_push_to_hud(seq, msg_type, frame_id, board_fp, ui_fp, line)
                    bus.last_inbound_t = now
                    E.stats.tcp_recvs = (E.stats.tcp_recvs or 0) + 1
                    received = received + 1
                end
            end
        elseif err == "timeout" then
            E._recv_buffer = partial or ""
            if #E._recv_buffer > E.MAX_RECV_BUFFER_BYTES then
                E.stats.tcp_errors = (E.stats.tcp_errors or 0) + 1
                E.last_error = "recv buffer overflow"
                E._recv_buffer = ""
                close_socket(now)
            end
            break
        else
            E.stats.tcp_errors = (E.stats.tcp_errors or 0) + 1
            E.last_error = "recv: " .. tostring(err)
            close_socket(now)
            break
        end
    end
    return received
end

local function wrap_control_envelope(seq, frame_id, board_fp, ui_fp, raw_json)
    if type(raw_json) ~= "string" or #raw_json == 0 then
        return nil
    end
    if raw_json:match('"type"%s*:') ~= nil then
        return raw_json
    end
    local s = math.floor(tonumber(seq) or 0)
    local fid = math.floor(tonumber(frame_id) or 0)
    local bfp = type(board_fp) == "string" and board_fp or ""
    local ufp = type(ui_fp) == "string" and ui_fp or ""
    return string.format(
        '{"type":"hud_control","seq":%d,"frame_id":%d,"board_fingerprint":%s,"ui_fingerprint":%s,"payload":%s}',
        s,
        fid,
        escape_string(bfp),
        escape_string(ufp),
        raw_json
    )
end

-- Drain up to MAX_DRAIN_PER_FRAME entries from hud_to_exporter into the
-- dedicated control FIFO (separate from player_view coalescing slot).
function E.drain_bus_outbound(now)
    local bus = init_bus()
    local ring = bus.hud_to_exporter
    local drained = 0
    local sc = ring.slot_count
    local slots = ring.slots
    while ring.count > 0 and drained < E.MAX_DRAIN_PER_FRAME do
        local slot = slots[ring.head]
        local seq = slot.seq
        local msg_type = slot.msg_type
        local frame_id = slot.frame_id
        local board_fp = slot.board_fp
        local ui_fp = slot.ui_fp
        local raw_json = slot.json
        ring.head = (ring.head % sc) + 1
        ring.count = ring.count - 1
        drained = drained + 1
        if (msg_type == "hud_control" or msg_type == "") and #raw_json > 0 then
            if seq == 0 then
                E._ctrl_send_seq = (E._ctrl_send_seq or 0) + 1
                seq = E._ctrl_send_seq
            end
            local line = wrap_control_envelope(seq, frame_id, board_fp, ui_fp, raw_json)
            if line ~= nil then
                E.enqueue_control_line(line)
            end
        end
    end
    if drained > 0 and E._socket ~= nil then
        flush_send_buffer(now)
    end
    return drained
end

-- Attempt to drain the non-blocking send buffer. Returns "sent", "pending",
-- "no_socket", or "error" and updates stats/backoff on hard socket errors.
flush_send_buffer = function(now)
    local sock = E._socket
    if sock == nil then
        return "no_socket", "socket unavailable"
    end
    if E._socket_connecting then
        local deadline = E._connect_deadline
        if deadline ~= nil and now >= deadline then
            E.stats.tcp_errors = E.stats.tcp_errors + 1
            E.last_error = "connect timeout"
            close_socket(now)
            return "error", E.last_error
        end
    end
    local was_connecting = E._socket_connecting == true
    if was_connecting then
        local writable = socket_writable(sock)
        if writable == false then
            return "pending", nil
        end
        if writable == true then
            E._socket_connecting = false
            E._connect_deadline = nil
            was_connecting = false
            set_bus_connected(true)
        end
    end
    local guard = 0
    while guard < 8 do
        if #E._send_buffer == 0 then
            local q = E._ctrl_outbound
            if type(q) == "table" and #q > 0 then
                -- Control FIFO always has priority and is never coalesced away.
                E._send_buffer = table.remove(q, 1)
                E._send_buffer_started = false
                E._send_buffer_is_ctrl = true
            elseif E._send_pending_line ~= nil then
                E._send_buffer = E._send_pending_line
                E._send_pending_line = nil
                E._send_buffer_started = false
                E._send_buffer_is_ctrl = false
            else
                break
            end
        end
        guard = guard + 1
        local sent, err = sock:send(E._send_buffer)
        if type(sent) == "number" then
            if sent > 0 then
                local sent_text = E._send_buffer:sub(1, sent)
                E._send_buffer = E._send_buffer:sub(sent + 1)
                local lines = count_newlines(sent_text)
                if lines > 0 then
                    if E._send_buffer_is_ctrl then
                        E.stats.ctrl_sends = (E.stats.ctrl_sends or 0) + lines
                    else
                        E.stats.tcp_sends = E.stats.tcp_sends + lines
                        -- Any completed player_view transmission (including a
                        -- buffered frame flushed on a pending connect) resets
                        -- the idle-heartbeat clock.
                        E._last_tcp_heartbeat_t = now
                    end
                end
                if #E._send_buffer > 0 then
                    E._send_buffer_started = true
                else
                    E._send_buffer_started = false
                    E._send_buffer_is_ctrl = false
                end
                if #E._send_buffer == 0 and E._send_pending_line == nil then
                    E._last_buffered_payload = nil
                end
                if E._socket_connecting then
                    E._socket_connecting = false
                    E._connect_deadline = nil
                    set_bus_connected(true)
                end
            else
                return "pending", nil
            end
        elseif is_pending_socket_error(err) or (was_connecting and E._socket_connecting) then
            return "pending", err
        else
            E.stats.tcp_errors = E.stats.tcp_errors + 1
            E.last_error = "send: " .. tostring(err)
            close_socket(now)
            return "error", E.last_error
        end
    end
    if #E._send_buffer > 0 or E._send_pending_line ~= nil then
        return "pending", nil
    end
    E._socket_connecting = false
    E._connect_deadline = nil
    set_bus_connected(true)
    E.last_error = nil
    return "sent", nil
end

function E.send_line(payload, now)
    now = now or 0
    local line = payload .. "\n"
    if #line > E.MAX_PAYLOAD_BYTES or #line > E.MAX_SEND_BUFFER_BYTES then
        E.stats.payload_errors = E.stats.payload_errors + 1
        E.last_error = "payload exceeds max bytes"
        return false, E.last_error, "error"
    end
    local sock = ensure_socket(now)
    if sock == nil then
        return false, E.last_error or "socket unavailable", "error"
    end
    local already_buffered = E._last_buffered_payload == payload
        and (#E._send_buffer > 0 or E._send_pending_line ~= nil)
    if not already_buffered then
        if #E._send_buffer == 0 then
            E._send_buffer = line
            E._send_pending_line = nil
            E._send_buffer_started = false
            E._send_buffer_is_ctrl = false
        elseif E._send_buffer_started ~= true and E._send_buffer_is_ctrl ~= true then
            -- Coalesce unsent complete player_view frames: keep only the latest.
            -- Never overwrite an active hud_control frame.
            E._send_buffer = line
            E._send_pending_line = nil
            E._send_buffer_started = false
        else
            -- A partial frame or control frame is active; keep it and
            -- coalesce newer player_view frames into a single pending slot.
            E._send_pending_line = line
        end
        E._last_buffered_payload = payload
    end
    local status, err = flush_send_buffer(now)
    if status == "sent" then
        return true, nil, "sent"
    end
    if status == "pending" then
        return false, err or "socket write pending", "pending"
    end
    if status == "no_socket" then
        return false, err or "socket unavailable", "error"
    end
    return false, err or E.last_error or "send failed", "error"
end

function E.deliver(payload, now, state_key)
    now = now or 0
    local t_send0 = now_seconds()
    local tcp_ok, tcp_err, tcp_status = E.send_line(payload, now)
    local t_send1 = now_seconds()
    if type(t_send0) == "number" and type(t_send1) == "number" then
        E._last_send_ms = math.max(0, (t_send1 - t_send0) * 1000.0)
    end
    if tcp_ok then
        E._last_tcp_heartbeat_t = now
        local need_file = E.config.always_write_file == true
        local previous_key = E._last_fallback_state_key
        if state_key ~= nil then
            if previous_key == nil then
                need_file = need_file or fallback_file_exists()
            else
                need_file = true
            end
        end
        if need_file and E._last_fallback_payload == payload then
            need_file = false
        end
        if need_file then
            local file_ok, file_err, file_status = schedule_fallback_write(payload, state_key, now)
            if not file_ok and file_status == "error" then
                E.last_error = file_err
            end
        end
        if state_key ~= nil then
            E._last_fallback_state_key = state_key
        end
        return true
    end
    if tcp_status ~= "pending" then
        E.last_error = tcp_err or "tcp unavailable"
    end
    local file_ok, file_err, file_status = schedule_fallback_write(payload, state_key, now)
    if file_ok then
        E.last_error = (tcp_status == "pending") and nil or tcp_err
        return true
    end
    if file_status ~= "throttled" and file_status ~= "backoff" then
        E.last_error = file_err or tcp_err
    elseif tcp_err ~= nil then
        E.last_error = tcp_err
    end
    return false
end

local function export_document(root, now, frame_id_override, board_fp_override, readiness_override)
    local t_exp0 = now_seconds()
    local view = E.serialize_player_view(root, now, frame_id_override, board_fp_override, readiness_override)
    local phase = type(view.phase) == "string" and view.phase or current_phase(root)
    local game = is_table(view.game) and view.game or {}
    local state_key = tostring(phase)
        .. "|" .. tostring(game.ante or 0)
        .. "|" .. tostring(game.round or 0)
    local meta = is_table(view.fsd_meta) and view.fsd_meta or {}
    local encoded = E.encode_json(view)
    local t_exp1 = now_seconds()
    if type(t_exp0) == "number" and type(t_exp1) == "number" then
        E._last_export_ms = math.max(0, (t_exp1 - t_exp0) * 1000.0)
        E._last_seq_t = t_exp1
    end
    return encoded, state_key, phase, meta.board_fingerprint, meta.ui_fingerprint
end

function E.push_once(g, now)
    local root = g or G
    now = now or 0
    local board_fp_probe = public_state_fingerprint(root)
    local ui_fp_probe = compute_ui_fingerprint(root)
    local phase_probe = current_phase(root)
    local same_board = E._last_delivered_board_fp ~= nil
        and board_fp_probe == E._last_delivered_board_fp
        and phase_probe == E._last_delivered_phase
    local highlight_only = same_board and ui_fp_probe ~= E._last_delivered_ui_fp
    local candidate_frame_id = (E._frame_id or 0) + (same_board and 0 or 1)
    local ok_build, payload, state_key, phase, board_fp, ui_fp =
        pcall(export_document, root, now, candidate_frame_id, board_fp_probe)
    if not ok_build then
        E.stats.payload_errors = E.stats.payload_errors + 1
        E.last_error = "payload: " .. tostring(payload)
        return false, nil
    end
    local ok_fp, fp = pcall(fingerprint_state, root, now, board_fp_probe)
    if ok_fp and type(fp) == "string" then
        E._cached_fp = fp
        E._cached_payload = payload
        E._cached_state_key = state_key
        E._cached_phase = phase
    end
    local ok = E.deliver(payload, now, state_key)
    if ok then
        E._last_payload = payload
        E._last_pushed_phase = phase
        if not highlight_only then
            E._frame_id = candidate_frame_id
        end
        E._last_delivered_board_fp = board_fp
        E._last_delivered_ui_fp = ui_fp
        E._last_delivered_phase = phase
    end
    return ok, payload
end

function E._now_seconds_inner()
    if love and love.timer and love.timer.getTime then
        return love.timer.getTime()
    end
    return os.clock()
end

now_seconds = function()
    local ok, t = pcall(E._now_seconds_inner)
    if ok and type(t) == "number" then
        return t
    end
    return 0
end

local function diag_log_path()
    if type(E.config.diag_log_path) == "string" and E.config.diag_log_path ~= "" then
        return E.config.diag_log_path
    end
    local dir = resolve_mod_dir()
    if dir ~= nil then
        return dir .. E.DIAG_LOG_FILENAME
    end
    local fallback = E.fallback_path()
    if type(fallback) == "string" and fallback ~= "" then
        local parent = fallback:match("^(.*[/\\])")
        if parent ~= nil and parent ~= "" then
            return parent .. E.DIAG_LOG_FILENAME
        end
    end
    return nil
end

local function diag_warn(message)
    local text = tostring(message or "diag error")
    if E.diag_last_error == text then
        return
    end
    E.diag_last_error = text
    pcall(print, "[BalatroFSD_Exporter] diag warning: " .. text)
end

local function diag_rotate(path)
    local backup = path .. E.DIAG_LOG_BACKUP_SUFFIX
    if path_exists(backup) then
        pcall(os.remove, backup)
    end
    if path_exists(path) then
        local moved = safe_rename(path, backup)
        if not moved then
            pcall(function()
                local fh = io.open(path, "wb")
                if fh then
                    pcall(function() fh:close() end)
                end
            end)
        end
    end
end

local function diag_write_line(path, line)
    if type(path) ~= "string" or path == "" then
        return false, "no diag path"
    end
    local ok, err = pcall(function()
        local line_bytes = #line
        if line_bytes > E.DIAG_LOG_MAX_BYTES then
            error("diag line exceeds max bytes")
        end
        local size = 0
        local probe = io.open(path, "rb")
        if probe then
            local p_ok, p_size = pcall(function()
                probe:seek("end")
                return probe:seek() or 0
            end)
            pcall(function() probe:close() end)
            if p_ok and type(p_size) == "number" then
                size = p_size
            end
        end
        if size + line_bytes > E.DIAG_LOG_MAX_BYTES then
            diag_rotate(path)
            local check = io.open(path, "rb")
            if check then
                local c_ok, c_size = pcall(function()
                    check:seek("end")
                    return check:seek() or 0
                end)
                pcall(function() check:close() end)
                if c_ok and type(c_size) == "number" and c_size + line_bytes > E.DIAG_LOG_MAX_BYTES then
                    error("diag rotation could not enforce max bytes")
                end
            end
            size = 0
        end
        local fh, open_err = io.open(path, "ab")
        if not fh then
            error("open: " .. tostring(open_err))
        end
        local write_ok, write_res = pcall(function()
            return fh:write(line)
        end)
        pcall(function() fh:flush() end)
        pcall(function() fh:close() end)
        if not write_ok or not write_res then
            error("write: " .. tostring(write_res))
        end
        E.stats.diag_writes = (E.stats.diag_writes or 0) + 1
        return true
    end)
    if not ok then
        E.stats.diag_errors = (E.stats.diag_errors or 0) + 1
        diag_warn(err)
        return false, err
    end
    E.diag_last_error = nil
    return true, nil
end

function E._diag_timestamp_inner()
    return os.date("!%Y-%m-%dT%H:%M:%SZ")
end

local function diag_timestamp()
    local ok, stamp = pcall(E._diag_timestamp_inner)
    if ok and type(stamp) == "string" and stamp ~= "" then
        return stamp
    end
    return tostring(os.time and os.time() or 0)
end

function E._diag_fps_inner()
    if love and love.timer then
        if type(love.timer.getFPS) == "function" then
            local fps = love.timer.getFPS()
            if type(fps) == "number" then
                return fps
            end
        end
        if type(love.timer.getDelta) == "function" then
            local delta = love.timer.getDelta()
            if type(delta) == "number" and delta > 0 then
                return 1.0 / delta
            end
        end
    end
    return 0
end

local function diag_fps()
    local ok, value = pcall(E._diag_fps_inner)
    if ok and type(value) == "number" and value == value then
        return math.max(0, value)
    end
    return 0
end

function E._diag_lua_kb_inner()
    return collectgarbage("count")
end

local function diag_lua_kb()
    local ok, kb = pcall(E._diag_lua_kb_inner)
    if ok and type(kb) == "number" and kb == kb then
        return kb
    end
    return 0
end

function E._diag_encode_line(record)
    return E.encode_json(record) .. "\n"
end

function E.write_diag_record(g, phase, now)
    local root = g or G
    if not is_table(root) then
        return false
    end
    local path = diag_log_path()
    if path == nil then
        return false
    end
    phase = phase or current_phase(root)
    local game = is_table(root.GAME) and root.GAME or {}
    local rr = is_table(game.round_resets) and game.round_resets or {}
    local ante = finite_or(number_or(rr.ante, number_or(game.ante, 1)), 1)
    local round_num = finite_or(number_or(game.round, 0), 0)
    local record = {
        timestamp = diag_timestamp(),
        phase = phase,
        ante = ante,
        round = round_num,
        fps = diag_fps(),
        lua_kb = diag_lua_kb(),
        round_eval_ready = round_eval_ready(root, phase),
    }
    local ok_encode, line = pcall(E._diag_encode_line, record)
    if not ok_encode or type(line) ~= "string" then
        E.stats.diag_errors = (E.stats.diag_errors or 0) + 1
        diag_warn(line or "encode failed")
        return false
    end
    return diag_write_line(path, line)
end

function E.diag_tick(g, now)
    local root = g or G
    if not is_table(root) then
        return false
    end
    now = now or now_seconds()
    local ok_phase, phase = pcall(current_phase, root)
    if not ok_phase or type(phase) ~= "string" then
        return false
    end
    local first = E._diag_last_phase == nil
    local phase_changed = (not first) and phase ~= E._diag_last_phase
    local heartbeat = E._diag_last_write_t ~= nil
        and (now - E._diag_last_write_t) >= E.DIAG_HEARTBEAT_S
    if not (first or phase_changed or heartbeat) then
        return false
    end
    local ok_write, wrote = pcall(E.write_diag_record, root, phase, now)
    E._diag_last_phase = phase
    E._diag_last_write_t = now
    if not ok_write then
        E.stats.diag_errors = (E.stats.diag_errors or 0) + 1
        diag_warn(wrote)
        return false
    end
    return wrote == true
end

function E.tick(g, now)
    if E.config.enabled ~= true then
        return false
    end
    local root = g or G
    if not is_table(root) then
        return false
    end
    now = now or now_seconds()
    -- Full-duplex non-blocking bus/socket pump runs every tick regardless of
    -- player_view push throttling so confirm/ack frames stay low-latency.
    if E._socket ~= nil then
        pcall(E.poll_inbound, now)
    end
    pcall(E.drain_bus_outbound, now)
    if E._socket ~= nil
        and (E._socket_connecting == true
            or #E._send_buffer > 0
            or E._send_pending_line ~= nil
            or (type(E._ctrl_outbound) == "table" and #E._ctrl_outbound > 0))
    then
        flush_send_buffer(now)
    end
    E.stats.ticks = E.stats.ticks + 1
    -- Sample the two readiness edges every tick (cheap public-only probe) so
    -- false->true transitions are not delayed by the normal 0.25s throttle.
    local phase_now_probe = nil
    local ok_phase_probe, phase_probe = pcall(current_phase, root)
    if ok_phase_probe and type(phase_probe) == "string" then
        phase_now_probe = phase_probe
    end
    local readiness_now = nil
    if phase_now_probe ~= nil then
        local probe_tbl = E._readiness_probe
        if not is_table(probe_tbl) then
            probe_tbl = {}
            E._readiness_probe = probe_tbl
        end
        local ok_ready, ready = pcall(inspect_readiness, root, phase_now_probe, probe_tbl)
        if ok_ready and is_table(ready) then
            readiness_now = ready
            E._readiness_probe_phase = phase_now_probe
        else
            E._readiness_probe_phase = nil
        end
    end
    local phase_ready_now = readiness_now ~= nil and readiness_now.phase_ready == true
    local anim_idle_now = readiness_now ~= nil and readiness_now.anim_idle == true
    if E._prev_phase_ready ~= nil
        and E._prev_phase_ready ~= true
        and phase_ready_now == true
    then
        E._pending_urgent_edge = true
    end
    if E._prev_anim_idle ~= nil
        and E._prev_anim_idle ~= true
        and anim_idle_now == true
    then
        E._pending_urgent_edge = true
    end
    E._prev_phase_ready = phase_ready_now
    E._prev_anim_idle = anim_idle_now
    -- Lightweight watch-state edge check: overlay open/close, settings pause,
    -- MENU entry/exit, run generation/kind changes bypass the normal 0.25s
    -- throttle via the existing urgent-edge path (still capped by 0.1s).
    local watch_now = watch_state_token(root, phase_now_probe)
    if E._last_watch_fp == nil and E._watch_initialized ~= true then
        E._last_watch_fp = watch_now
        E._watch_initialized = true
    elseif watch_now ~= E._last_watch_fp then
        E._pending_urgent_edge = true
        E._last_watch_fp = watch_now
    end

    local elapsed = nil
    if E._last_tick_t ~= nil then
        elapsed = now - E._last_tick_t
    end
    if elapsed ~= nil then
        local min_interval = E.config.min_push_interval_s
        local phase_changed = E._last_pushed_phase ~= nil
            and phase_now_probe ~= nil
            and phase_now_probe ~= E._last_pushed_phase
        local edge_urgent = E._pending_urgent_edge == true
        local urgent_candidate = phase_changed or edge_urgent
        if elapsed < min_interval then
            if not (urgent_candidate and elapsed >= E.MIN_URGENT_INTERVAL_S) then
                return false
            end
        elseif urgent_candidate and elapsed < E.MIN_URGENT_INTERVAL_S then
            -- Even with a tiny configured min_push_interval_s, phase changes
            -- and readiness edges never bypass the 0.1s urgent cap.
            return false
        end
    end
    E._last_tick_t = now
    local board_fp_probe = public_state_fingerprint(root)
    local ok_fp, fp = pcall(fingerprint_state, root, now, board_fp_probe, readiness_now)
    if not ok_fp then
        fp = nil
    end
    local payload = nil
    local state_key = nil
    local phase = nil
    local board_fp = nil
    local ui_fp = nil
    local ui_fp_probe = compute_ui_fingerprint(root)
    local highlight_only = E._last_delivered_board_fp ~= nil
        and board_fp_probe == E._last_delivered_board_fp
        and phase_now_probe == E._last_delivered_phase
        and ui_fp_probe ~= E._last_delivered_ui_fp
    local candidate_frame_id = (E._frame_id or 0) + (highlight_only and 0 or 1)
    if fp ~= nil
        and E._cached_fp == fp
        and E._cached_payload ~= nil
    then
        payload = E._cached_payload
        state_key = E._cached_state_key
        phase = E._cached_phase
        board_fp = board_fp_probe
        ui_fp = ui_fp_probe
    else
        local ok_build
        local build_payload
        ok_build, build_payload, state_key, phase, board_fp, ui_fp =
            pcall(export_document, root, now, candidate_frame_id, board_fp_probe, readiness_now)
        if not ok_build then
            E.stats.payload_errors = E.stats.payload_errors + 1
            E.last_error = "payload: " .. tostring(build_payload)
            return false
        end
        payload = build_payload
        if fp ~= nil then
            E._cached_fp = fp
            E._cached_payload = payload
            E._cached_state_key = state_key
            E._cached_phase = phase
        end
    end
    if highlight_only then
        -- Highlight-only changes never increment frame_id or re-transmit a
        -- redundant player_view frame.
        E._last_delivered_ui_fp = ui_fp_probe
        return false
    end
    if payload == E._last_payload then
        if E._pending_urgent_edge == true then
            E._pending_urgent_edge = false
        end
        if E._pending_fallback_payload ~= nil then
            flush_pending_fallback(now)
        end
        -- Lightweight idle heartbeat: while the loopback TCP peer is connected
        -- and the public state is unchanged, resend the already-encoded public
        -- payload periodically. Receivers use it as liveness/freshness proof
        -- without changing the public-state document or forcing fallback writes.
        local heartbeat_interval = number_or(
            E.config.tcp_heartbeat_interval_s,
            E.DEFAULT_TCP_HEARTBEAT_INTERVAL_S
        )
        if heartbeat_interval > 0
            and E._socket ~= nil
            and E._socket_connecting ~= true
        then
            local last_heartbeat = E._last_tcp_heartbeat_t
            if last_heartbeat == nil or (now - last_heartbeat) >= heartbeat_interval then
                local sent, _err, status = E.send_line(payload, now)
                if sent then
                    E._last_tcp_heartbeat_t = now
                    E.stats.tcp_heartbeats = (E.stats.tcp_heartbeats or 0) + 1
                elseif status == "pending" then
                    E._last_tcp_heartbeat_t = now
                end
            end
        end
        return false
    end
    local ok = E.deliver(payload, now, state_key)
    if ok then
        E._last_payload = payload
        E._last_pushed_phase = phase
        E._frame_id = candidate_frame_id
        E._last_delivered_board_fp = board_fp
        E._last_delivered_ui_fp = ui_fp
        E._last_delivered_phase = phase
        if E._pending_urgent_edge == true then
            E._pending_urgent_edge = false
        end
    end
    return ok
end

function E.install_hooks()
    if E._hooks_installed then
        return true
    end
    if not (type(love) == "table" and type(love.update) == "function") then
        return false
    end
    E._hooks_installed = true
    local prev_update = love.update
    love.update = function(dt, ...)
        pcall(E.install_game_hooks, G)
        prev_update(dt, ...)
        pcall(E.tick)
        pcall(E.diag_tick)
    end
    return true
end

function E.reset()
    E.stats = {
        ticks = 0,
        tcp_sends = 0,
        tcp_errors = 0,
        tcp_recvs = 0,
        tcp_heartbeats = 0,
        ctrl_sends = 0,
        ctrl_dropped = 0,
        fallback_writes = 0,
        fallback_errors = 0,
        payload_errors = 0,
        diag_writes = 0,
        diag_errors = 0,
        pacing_reads = 0,
        pacing_errors = 0,
    }
    E.reset_transport()
    E._card_ids = setmetatable({}, { __mode = "k" })
    E._card_id_next = nil
    E._run_ref = nil
    E._verified_win = false
    E._run_generation = 0
    E._run_start_kind = "unknown"
    E._run_generation_pending = false
    E._run_table_epoch = 0
    E._start_run_hook_installed = false
    E._run_hook_owner = nil
    E._run_hook_table = nil
    E._last_watch_fp = nil
    E._watch_initialized = false
    E._diag_last_phase = nil
    E._diag_last_write_t = nil
    E.diag_last_error = nil
    E._pacing_override = nil
    E._pacing_last_read_at = nil
    E._pacing_io_opens = 0
    E._pacing_last_error = nil
    E._phase_cache_valid = false
    E._last_non_terminal_phase = nil
    E._prev_phase_ready = nil
    E._prev_anim_idle = nil
    E._pending_urgent_edge = false
    E._last_hand_joker_triggers = {}
    E._scoring_capture_active = false
    E._run_digest_cache_seed = nil
    E._run_digest_cache_value = nil
    E._readiness_probe = nil
    E._readiness_probe_phase = nil
    E.last_error = nil
end

pcall(E.install_hooks)

return E
