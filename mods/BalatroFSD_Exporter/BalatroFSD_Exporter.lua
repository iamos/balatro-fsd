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

BalatroFSD_Exporter = BalatroFSD_Exporter or {}
local E = BalatroFSD_Exporter

E.PLAYER_VIEW_FORMAT = "jackdaw.player_view/1"
E.SCHEMA_VERSION = "1.0.0"
E.DEFAULT_HOST = "127.0.0.1"
E.DEFAULT_PORT = 47830
E.DEFAULT_FALLBACK_FILE = "fsd_player_view.json"
E.DEFAULT_MIN_PUSH_INTERVAL_S = 0.10
E.DEFAULT_TCP_TIMEOUT_S = 0.0
E.DEFAULT_RECONNECT_BACKOFF_S = 1.0
E.MAX_PAYLOAD_BYTES = 1048576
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
    reconnect_backoff_s = E.DEFAULT_RECONNECT_BACKOFF_S,
    always_write_file = false,
}

E.stats = E.stats or {
    ticks = 0,
    tcp_sends = 0,
    tcp_errors = 0,
    fallback_writes = 0,
    fallback_errors = 0,
    payload_errors = 0,
}

E._socket = nil
E._socket_module = nil
E._socket_checked = false
E._socket_connecting = false
E._send_buffer = ""
E._last_buffered_payload = nil
E._next_connect_at = 0
E._last_payload = nil
E._last_pushed_phase = nil
E._last_fallback_state_key = nil
E._last_fallback_payload = nil
E._last_tick_t = nil
E._card_ids = setmetatable({}, { __mode = "k" })
E._card_id_next = nil
E._run_ref = nil
E._mod_dir = nil
E._hooks_installed = false
E.last_error = nil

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

local function reset_card_ids(g)
    local game = is_table(g) and g.GAME or nil
    if game ~= E._run_ref then
        E._run_ref = game
        E._card_ids = setmetatable({}, { __mode = "k" })
        E._card_id_next = nil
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
    local eye_raw = b.eye_hands or b.triggered_hands or game.current_round and game.current_round.eye_hands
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
    MENU = "game_over",
    UNKNOWN = "game_over",
    blind_select = "blind_select",
    selecting_hand = "selecting_hand",
    round_eval = "round_eval",
    shop = "shop",
    pack_opening = "pack_opening",
    game_over = "game_over",
}

local function current_phase(g)
    if not is_table(g) then
        return "game_over"
    end
    local state_name = nil
    if is_table(g.STATES) then
        for name, value in pairs(g.STATES) do
            if value == g.STATE then
                state_name = name
                break
            end
        end
    end
    if state_name == nil and type(g.STATE) == "string" then
        state_name = g.STATE
    end
    if type(state_name) ~= "string" then
        return "game_over"
    end
    return PHASE_BY_STATE[state_name]
        or PHASE_BY_STATE[state_name:upper()]
        or PHASE_BY_STATE[state_name:lower()]
        or "game_over"
end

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

local function build_run(g)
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
    out.won = game.won == true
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
    out.joker_slots = finite_or(number_or(game.joker_slots, joker_limit or 5), 5)
    out.consumable_slots = finite_or(number_or(game.consumable_slots, cons_limit or 2), 2)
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
-- PlayerView assembly
-- ---------------------------------------------------------------------------

function E.serialize_player_view(g)
    g = g or G
    reset_card_ids(g)
    local phase = current_phase(g)
    local game = is_table(g) and g.GAME or {}
    local cr = is_table(game.current_round) and game.current_round or {}
    local out = new_object()
    out.format = E.PLAYER_VIEW_FORMAT
    out.phase = phase
    out.run = build_run(g)
    out.game = build_game(g, phase)
    out.current_round = build_current_round(g, phase)
    out.blind = build_blind(g)
    out.blinds = build_blinds(g)
    out.hands = build_hands(g)
    out.vouchers = sorted_string_list(game.used_vouchers)
    out.tags = build_held_tags(g)
    out.consumable_usage = build_consumable_usage(g)
    out.hand = build_cards(g and g.hand, "hand")
    out.play = build_cards(g and g.play, "play")
    out.jokers = build_cards(g and g.jokers, "jokers")
    out.consumables = build_cards(g and (g.consumeables or g.consumables), "consumables")
    out.shop = build_shop(g, phase)
    out.pack = build_pack(g, phase)
    out.deck = build_deck(g)
    out.deck_size = #area_cards(g and g.deck)
    out.discard_size = #area_cards(g and g.discard)
    out.last_score = build_last_score(g)
    out.last_play = build_last_play(g)
    return out
end

function E.build_player_view(g)
    return E.serialize_player_view(g)
end

function E.export_json(g)
    return E.encode_json(E.serialize_player_view(g))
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
    end
    for _, key in ipairs({ "min_push_interval_s", "tcp_timeout_s", "reconnect_backoff_s" }) do
        if opts[key] ~= nil then
            local v = number_or(opts[key], nil)
            if v ~= nil and v == v and v >= 0 then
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
    E._last_buffered_payload = nil
    E._next_connect_at = 0
    E._last_payload = nil
    E._last_pushed_phase = nil
    E._last_fallback_state_key = nil
    E._last_fallback_payload = nil
    E._last_tick_t = nil
    E.last_error = nil
end

local function resolve_mod_dir()
    if E._mod_dir ~= nil then
        return E._mod_dir
    end
    local dir = nil
    pcall(function()
        if SMODS and SMODS.current_mod and SMODS.current_mod.path then
            dir = SMODS.current_mod.path
        end
    end)
    if not dir then
        pcall(function()
            local appdata = os.getenv and os.getenv("APPDATA")
            if appdata and #appdata > 0 then
                dir = appdata .. "\\Balatro\\Mods\\BalatroFSD_Exporter\\"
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
    local ok, werr = fh:write(payload)
    if not ok then
        fh:close()
        pcall(os.remove, tmp)
        return false, "write: " .. tostring(werr)
    end
    pcall(function() fh:flush() end)
    fh:close()
    local renamed, rerr = os.rename(tmp, path)
    if not renamed then
        pcall(os.remove, path)
        renamed, rerr = os.rename(tmp, path)
    end
    if not renamed then
        pcall(os.remove, tmp)
        return false, "rename: " .. tostring(rerr)
    end
    return true, nil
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

local function close_socket(now)
    if E._socket ~= nil then
        pcall(function()
            if E._socket.close then E._socket:close() end
        end)
    end
    E._socket = nil
    E._socket_connecting = false
    E._send_buffer = ""
    E._last_buffered_payload = nil
    E._next_connect_at = (now or 0) + E.config.reconnect_backoff_s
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
    E._next_connect_at = 0
    return sock
end

local function count_newlines(text)
    local count = 0
    for _ in string.gmatch(text or "", "\n") do
        count = count + 1
    end
    return count
end

-- Attempt to drain the non-blocking send buffer. Returns "sent", "pending",
-- "no_socket", or "error" and updates stats/backoff on hard socket errors.
local function flush_send_buffer(now)
    local sock = E._socket
    if sock == nil then
        return "no_socket", "socket unavailable"
    end
    local was_connecting = E._socket_connecting == true
    if was_connecting then
        local writable = socket_writable(sock)
        if writable == false then
            return "pending", nil
        end
        if writable == true then
            E._socket_connecting = false
            was_connecting = false
        end
    end
    local guard = 0
    while #E._send_buffer > 0 and guard < 8 do
        guard = guard + 1
        local sent, err = sock:send(E._send_buffer)
        if type(sent) == "number" then
            if sent > 0 then
                local sent_text = E._send_buffer:sub(1, sent)
                E._send_buffer = E._send_buffer:sub(sent + 1)
                local lines = count_newlines(sent_text)
                if lines > 0 then
                    E.stats.tcp_sends = E.stats.tcp_sends + lines
                end
                if #E._send_buffer == 0 then
                    E._last_buffered_payload = nil
                end
                if E._socket_connecting then
                    E._socket_connecting = false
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
    if #E._send_buffer > 0 then
        return "pending", nil
    end
    E._socket_connecting = false
    E.last_error = nil
    return "sent", nil
end

function E.send_line(payload, now)
    now = now or 0
    local line = payload .. "\n"
    if #line > E.MAX_PAYLOAD_BYTES then
        E.stats.payload_errors = E.stats.payload_errors + 1
        E.last_error = "payload exceeds max bytes"
        return false, E.last_error, "error"
    end
    local sock = ensure_socket(now)
    if sock == nil then
        return false, E.last_error or "socket unavailable", "error"
    end
    if not (E._last_buffered_payload == payload and #E._send_buffer > 0) then
        E._send_buffer = E._send_buffer .. line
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
    local tcp_ok, tcp_err, tcp_status = E.send_line(payload, now)
    if tcp_ok then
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
            local file_ok, file_err = E.write_atomic(payload)
            if file_ok then
                E.stats.fallback_writes = E.stats.fallback_writes + 1
                E._last_fallback_payload = payload
            else
                E.stats.fallback_errors = E.stats.fallback_errors + 1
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
    local file_ok, file_err = E.write_atomic(payload)
    if file_ok then
        E.stats.fallback_writes = E.stats.fallback_writes + 1
        E._last_fallback_payload = payload
        if state_key ~= nil then
            E._last_fallback_state_key = state_key
        end
        E.last_error = (tcp_status == "pending") and nil or tcp_err
        return true
    end
    E.stats.fallback_errors = E.stats.fallback_errors + 1
    E.last_error = file_err or tcp_err
    return false
end

local function export_document(root)
    local view = E.serialize_player_view(root)
    local phase = type(view.phase) == "string" and view.phase or "game_over"
    local game = is_table(view.game) and view.game or {}
    local state_key = tostring(phase)
        .. "|" .. tostring(game.ante or 0)
        .. "|" .. tostring(game.round or 0)
    return E.encode_json(view), state_key, phase
end

function E.push_once(g, now)
    local ok_build, payload, state_key, phase = pcall(export_document, g or G)
    if not ok_build then
        E.stats.payload_errors = E.stats.payload_errors + 1
        E.last_error = "payload: " .. tostring(payload)
        return false, nil
    end
    local ok = E.deliver(payload, now or 0, state_key)
    if ok then
        E._last_payload = payload
        E._last_pushed_phase = phase
    end
    return ok, payload
end

local function now_seconds()
    local ok, t = pcall(function()
        if love and love.timer and love.timer.getTime then
            return love.timer.getTime()
        end
        return os.clock()
    end)
    if ok and type(t) == "number" then
        return t
    end
    return 0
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
    if E._socket ~= nil and #E._send_buffer > 0 then
        flush_send_buffer(now)
    end
    E.stats.ticks = E.stats.ticks + 1
    local phase_now = current_phase(root)
    local phase_urgent = E._last_pushed_phase ~= nil and phase_now ~= E._last_pushed_phase
    if not phase_urgent
        and E._last_tick_t ~= nil
        and (now - E._last_tick_t) < E.config.min_push_interval_s
    then
        return false
    end
    E._last_tick_t = now
    local ok_build, payload, state_key, phase = pcall(export_document, root)
    if not ok_build then
        E.stats.payload_errors = E.stats.payload_errors + 1
        E.last_error = "payload: " .. tostring(payload)
        return false
    end
    if payload == E._last_payload then
        return false
    end
    local ok = E.deliver(payload, now, state_key)
    if ok then
        E._last_payload = payload
        E._last_pushed_phase = phase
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
        prev_update(dt, ...)
        pcall(E.tick)
    end
    return true
end

function E.reset()
    E.stats = {
        ticks = 0,
        tcp_sends = 0,
        tcp_errors = 0,
        fallback_writes = 0,
        fallback_errors = 0,
        payload_errors = 0,
    }
    E.reset_transport()
    E._card_ids = setmetatable({}, { __mode = "k" })
    E._card_id_next = nil
    E._run_ref = nil
    E.last_error = nil
end

pcall(E.install_hooks)

return E
