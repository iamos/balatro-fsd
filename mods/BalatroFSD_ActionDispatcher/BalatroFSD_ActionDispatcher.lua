-- BalatroFSD_ActionDispatcher: standalone S3 loopback TCP NDJSON action dispatcher
--
-- Pure-Lua companion module (zero external mod-loader dependency). Accepts
-- NDJSON `action_command` envelopes on a loopback-only TCP socket (default
-- 127.0.0.1:47831), validates the command, enforces idempotency + state_epoch
-- + expected_state_fingerprint guards + RerollBoss safety refusal, and replies
-- with `action_ack` followed by `action_result` or `action_refusal`.
--
-- Read-only exporter (`BalatroFSD_Exporter`) and its `_G.BALATRO_FSD_BUS`
-- SPSC rings (`exporter_to_hud` / `hud_to_exporter`) are never mutated.
-- This module attaches only its own `bus.action_dispatcher` status table.
--
-- NOTE: Live game-action executor bindings for Steam Balatro 1.0.1 are wired
-- via `D.configure({ executor = ... })`; by default handlers return a safe
-- structured stub response (with `health` and `gamestate` reading minimal
-- public fields when `G` exists).

if _G._BALATRO_FSD_ACTION_DISPATCHER_LOADED then
    return _G.BalatroFSD_ActionDispatcher
end
_G._BALATRO_FSD_ACTION_DISPATCHER_LOADED = true

BalatroFSD_ActionDispatcher = BalatroFSD_ActionDispatcher or {}
local D = BalatroFSD_ActionDispatcher

D.SCHEMA_VERSION = "1.0.0"
D.DEFAULT_HOST = "127.0.0.1"
D.DEFAULT_PORT = 47831
D.DEFAULT_MAX_LINE_BYTES = 65536
D.DEFAULT_MAX_RECV_BUFFER_BYTES = 131072
D.DEFAULT_IDEMPOTENCY_CACHE_SIZE = 128
D.BUS_VERSION = 1

D.MSG_ACTION_COMMAND = "action_command"
D.MSG_ACTION_ACK = "action_ack"
D.MSG_ACTION_REFUSAL = "action_refusal"
D.MSG_ACTION_RESULT = "action_result"

D.ALLOWED_LOOPBACK_HOSTS = {
    ["127.0.0.1"] = true,
    ["localhost"] = true,
}

D.ALLOWED_REARRANGE_KINDS = {
    hand = true,
    jokers = true,
    consumables = true,
}

D.FORBIDDEN_ACTIONS = {
    RerollBoss = true,
    reroll_boss = true,
}

D.REQUIRED_ACTIONS = {
    "health",
    "gamestate",
    "start",
    "menu",
    "select",
    "skip",
    "play",
    "discard",
    "cash_out",
    "buy",
    "reroll",
    "next_round",
    "sell",
    "use",
    "pack",
    "rearrange",
}

D.config = D.config or {
    enabled = true,
    host = D.DEFAULT_HOST,
    port = D.DEFAULT_PORT,
    max_line_bytes = D.DEFAULT_MAX_LINE_BYTES,
    idempotency_cache_size = D.DEFAULT_IDEMPOTENCY_CACHE_SIZE,
    executor = nil,
}

D.state = D.state or {
    epoch = nil,
    fingerprint = "",
    last_seq = 0,
}

D.stats = D.stats or {
    commands_received = 0,
    acks_sent = 0,
    results_sent = 0,
    refusals_sent = 0,
    replayed = 0,
    malformed_lines = 0,
    tcp_errors = 0,
    connections_accepted = 0,
}

D._idempotency_cache = D._idempotency_cache or {}
D._idempotency_order = D._idempotency_order or {}
D._server = nil
D._client = nil
D._recv_buffer = ""
D._send_buffer = ""
D._socket_module = nil
D._socket_checked = false
D._hooks_installed = false

local function is_loopback_host(host)
    if type(host) ~= "string" then
        return false
    end
    local normalized = host:gsub("^%s+", ""):gsub("%s+$", ""):lower()
    return D.ALLOWED_LOOPBACK_HOSTS[normalized] == true
end

local function is_nonneg_int(v)
    return type(v) == "number" and v == v and v >= 0 and math.floor(v) == v and v < 1e15
end

local function is_finite_number(v)
    return type(v) == "number" and v == v and v ~= math.huge and v ~= -math.huge
end

local function is_array_table(t)
    if type(t) ~= "table" then
        return false
    end
    local count = 0
    local max_idx = 0
    for k, _ in pairs(t) do
        if type(k) ~= "number" or k < 1 or math.floor(k) ~= k then
            return false
        end
        count = count + 1
        if k > max_idx then
            max_idx = k
        end
    end
    return count == max_idx
end

local function is_int_array(v)
    if not is_array_table(v) then
        return false
    end
    for i = 1, #v do
        if not is_nonneg_int(v[i]) then
            return false
        end
    end
    return true
end

local function has_only_keys(t, allowed)
    if type(t) ~= "table" then
        return false
    end
    for k, _ in pairs(t) do
        if not allowed[k] then
            return false, k
        end
    end
    return true
end

local function table_is_empty(t)
    if type(t) ~= "table" then
        return false
    end
    return next(t) == nil
end

-- ---------------------------------------------------------------------------
-- Minimal deterministic JSON encoder / decoder (pure Lua, no dependencies)
-- ---------------------------------------------------------------------------

local JSON_ESCAPE_MAP = {
    ['"'] = '\\"',
    ["\\"] = "\\\\",
    ["\b"] = "\\b",
    ["\f"] = "\\f",
    ["\n"] = "\\n",
    ["\r"] = "\\r",
    ["\t"] = "\\t",
}

local function encode_json_string(s)
    local out = s:gsub('[%z\1-\31"\\]', function(ch)
        local mapped = JSON_ESCAPE_MAP[ch]
        if mapped then
            return mapped
        end
        return string.format("\\u%04x", string.byte(ch))
    end)
    return '"' .. out .. '"'
end

local encode_json_value

encode_json_value = function(value, seen)
    local vtype = type(value)
    if vtype == "nil" then
        return "null"
    elseif vtype == "boolean" then
        return value and "true" or "false"
    elseif vtype == "number" then
        if not is_finite_number(value) then
            return "null"
        end
        if math.floor(value) == value and math.abs(value) < 1e15 then
            return string.format("%.0f", value)
        end
        return string.format("%.14g", value)
    elseif vtype == "string" then
        return encode_json_string(value)
    elseif vtype == "table" then
        if seen[value] then
            return "null"
        end
        seen[value] = true
        local result
        if is_array_table(value) and #value > 0 then
            local parts = {}
            for i = 1, #value do
                parts[i] = encode_json_value(value[i], seen)
            end
            result = "[" .. table.concat(parts, ",") .. "]"
        else
            local keys = {}
            for k, _ in pairs(value) do
                if type(k) == "string" then
                    keys[#keys + 1] = k
                end
            end
            table.sort(keys)
            local parts = {}
            for i = 1, #keys do
                local k = keys[i]
                parts[i] = encode_json_string(k) .. ":" .. encode_json_value(value[k], seen)
            end
            result = "{" .. table.concat(parts, ",") .. "}"
        end
        seen[value] = nil
        return result
    end
    return "null"
end

function D.encode_json(value)
    return encode_json_value(value, {})
end

local function json_skip_ws(s, i)
    local len = #s
    while i <= len do
        local b = string.byte(s, i)
        if b == 32 or b == 9 or b == 10 or b == 13 then
            i = i + 1
        else
            break
        end
    end
    return i
end

local parse_json_value

local function parse_json_string(s, i)
    local len = #s
    if string.byte(s, i) ~= 34 then
        return nil, i, "expected string"
    end
    i = i + 1
    local parts = {}
    local start_idx = i
    while i <= len do
        local b = string.byte(s, i)
        if b == 34 then
            if i > start_idx then
                parts[#parts + 1] = string.sub(s, start_idx, i - 1)
            end
            return table.concat(parts), i + 1, nil
        elseif b == 92 then
            if i > start_idx then
                parts[#parts + 1] = string.sub(s, start_idx, i - 1)
            end
            i = i + 1
            if i > len then
                return nil, i, "unterminated escape"
            end
            local esc = string.sub(s, i, i)
            if esc == '"' or esc == "\\" or esc == "/" then
                parts[#parts + 1] = esc
                i = i + 1
            elseif esc == "b" then
                parts[#parts + 1] = "\b"
                i = i + 1
            elseif esc == "f" then
                parts[#parts + 1] = "\f"
                i = i + 1
            elseif esc == "n" then
                parts[#parts + 1] = "\n"
                i = i + 1
            elseif esc == "r" then
                parts[#parts + 1] = "\r"
                i = i + 1
            elseif esc == "t" then
                parts[#parts + 1] = "\t"
                i = i + 1
            elseif esc == "u" then
                local hex = string.sub(s, i + 1, i + 4)
                if #hex ~= 4 or not hex:match("^[0-9a-fA-F]+$") then
                    return nil, i, "invalid unicode escape"
                end
                local cp = tonumber(hex, 16)
                if cp < 128 then
                    parts[#parts + 1] = string.char(cp)
                else
                    parts[#parts + 1] = "?"
                end
                i = i + 5
            else
                return nil, i, "unknown escape"
            end
            start_idx = i
        else
            i = i + 1
        end
    end
    return nil, i, "unterminated string"
end

local function parse_json_number(s, i)
    local _, end_idx = string.find(s, "^%-?%d+%.?%d*[eE]?[%+%-]?%d*", i)
    if not end_idx then
        return nil, i, "invalid number"
    end
    local token = string.sub(s, i, end_idx)
    local num = tonumber(token)
    if num == nil or not is_finite_number(num) then
        return nil, i, "invalid number"
    end
    return num, end_idx + 1, nil
end

local function parse_json_array(s, i)
    local arr = {}
    i = json_skip_ws(s, i + 1)
    if string.sub(s, i, i) == "]" then
        return arr, i + 1, nil
    end
    local idx = 1
    while true do
        local val, next_i, err = parse_json_value(s, i)
        if err then
            return nil, next_i, err
        end
        arr[idx] = val
        idx = idx + 1
        i = json_skip_ws(s, next_i)
        local ch = string.sub(s, i, i)
        if ch == "]" then
            return arr, i + 1, nil
        elseif ch ~= "," then
            return nil, i, "expected comma or closing bracket"
        end
        i = json_skip_ws(s, i + 1)
    end
end

local function parse_json_object(s, i)
    local obj = {}
    i = json_skip_ws(s, i + 1)
    if string.sub(s, i, i) == "}" then
        return obj, i + 1, nil
    end
    while true do
        if string.byte(s, i) ~= 34 then
            return nil, i, "expected string key"
        end
        local key, after_key, err = parse_json_string(s, i)
        if err then
            return nil, after_key, err
        end
        i = json_skip_ws(s, after_key)
        if string.sub(s, i, i) ~= ":" then
            return nil, i, "expected colon"
        end
        i = json_skip_ws(s, i + 1)
        local val, next_i, val_err = parse_json_value(s, i)
        if val_err then
            return nil, next_i, val_err
        end
        obj[key] = val
        i = json_skip_ws(s, next_i)
        local ch = string.sub(s, i, i)
        if ch == "}" then
            return obj, i + 1, nil
        elseif ch ~= "," then
            return nil, i, "expected comma or closing brace"
        end
        i = json_skip_ws(s, i + 1)
    end
end

parse_json_value = function(s, i)
    i = json_skip_ws(s, i)
    local ch = string.sub(s, i, i)
    if ch == "{" then
        return parse_json_object(s, i)
    elseif ch == "[" then
        return parse_json_array(s, i)
    elseif ch == '"' then
        return parse_json_string(s, i)
    elseif ch == "t" and string.sub(s, i, i + 3) == "true" then
        return true, i + 4, nil
    elseif ch == "f" and string.sub(s, i, i + 4) == "false" then
        return false, i + 5, nil
    elseif ch == "n" and string.sub(s, i, i + 3) == "null" then
        return nil, i + 4, nil
    elseif ch == "-" or (ch >= "0" and ch <= "9") then
        return parse_json_number(s, i)
    end
    return nil, i, "unexpected token"
end

function D.decode_json(text)
    if type(text) ~= "string" then
        return nil, "json input must be a string"
    end
    local val, next_i, err = parse_json_value(text, 1)
    if err then
        return nil, err
    end
    local trailing = json_skip_ws(text, next_i)
    if trailing <= #text then
        return nil, "trailing characters after json"
    end
    return val, nil
end

-- ---------------------------------------------------------------------------
-- Bus integration (read-only toward exporter_to_hud / hud_to_exporter)
-- ---------------------------------------------------------------------------

local function init_bus_status()
    local bus = _G.BALATRO_FSD_BUS
    if type(bus) ~= "table" then
        bus = {
            version = D.BUS_VERSION,
        }
        _G.BALATRO_FSD_BUS = bus
    end
    if type(bus.action_dispatcher) ~= "table" then
        bus.action_dispatcher = {
            version = D.BUS_VERSION,
            enabled = D.config.enabled == true,
            tcp_connected = false,
            last_seq = 0,
            state_epoch = D.state.epoch,
            state_fingerprint = D.state.fingerprint,
        }
    end
    return bus.action_dispatcher
end

-- ---------------------------------------------------------------------------
-- Envelope builders & bounded idempotency cache
-- ---------------------------------------------------------------------------

local function build_ack(seq, idempotency_key, action, state_epoch)
    return {
        type = D.MSG_ACTION_ACK,
        seq = seq,
        idempotency_key = idempotency_key,
        action = action,
        status = "accepted",
        state_epoch = state_epoch,
    }
end

local function build_refusal(seq, idempotency_key, action, code, reason, state_epoch, details)
    return {
        type = D.MSG_ACTION_REFUSAL,
        seq = seq,
        idempotency_key = idempotency_key,
        action = action,
        code = code,
        reason = reason,
        state_epoch = state_epoch,
        details = details or {},
    }
end

local function build_result(seq, idempotency_key, action, result, state_epoch, replayed)
    return {
        type = D.MSG_ACTION_RESULT,
        seq = seq,
        idempotency_key = idempotency_key,
        action = action,
        result = result or {},
        state_epoch = state_epoch,
        replayed = replayed == true,
    }
end

local function cache_put(key, response)
    if type(key) ~= "string" or key == "" then
        return
    end
    if D._idempotency_cache[key] == nil then
        D._idempotency_order[#D._idempotency_order + 1] = key
    end
    D._idempotency_cache[key] = response
    local cap = math.max(1, math.floor(tonumber(D.config.idempotency_cache_size) or D.DEFAULT_IDEMPOTENCY_CACHE_SIZE))
    while #D._idempotency_order > cap do
        local oldest = table.remove(D._idempotency_order, 1)
        D._idempotency_cache[oldest] = nil
    end
end

local function cache_get(key)
    if type(key) ~= "string" or key == "" then
        return nil
    end
    return D._idempotency_cache[key]
end

local function delegate_executor(action, params)
    local exec = D.config.executor
    if type(exec) == "table" and type(exec[action]) == "function" then
        local ok, res_or_err = pcall(exec[action], params)
        if not ok then
            return false, "executor_error", tostring(res_or_err)
        end
        if type(res_or_err) == "table" then
            return true, res_or_err, nil
        end
        return true, { ok = true, value = res_or_err }, nil
    end
    return true, { status = "stub", action = action }, nil
end

local function make_empty_param_handler(action)
    return function(params)
        if not table_is_empty(params) then
            return false, "invalid_params", action .. " accepts no parameters"
        end
        return delegate_executor(action, params)
    end
end

-- ---------------------------------------------------------------------------
-- 16 required command handlers
-- ---------------------------------------------------------------------------

D.handlers = {
    ["health"] = function(params)
        if not table_is_empty(params) then
            return false, "invalid_params", "health accepts no parameters"
        end
        local exec = D.config.executor
        if type(exec) == "table" and type(exec.health) == "function" then
            return delegate_executor("health", params)
        end
        return true, { status = "ok", schema_version = D.SCHEMA_VERSION, mode = "skeleton" }, nil
    end,

    ["gamestate"] = function(params)
        if not table_is_empty(params) then
            return false, "invalid_params", "gamestate accepts no parameters"
        end
        local exec = D.config.executor
        if type(exec) == "table" and type(exec.gamestate) == "function" then
            return delegate_executor("gamestate", params)
        end
        local raw_state = nil
        if type(G) == "table" then
            raw_state = G.STATE
        end
        return true, { status = "stub", state = raw_state }, nil
    end,

    ["start"] = function(params)
        local ok_keys, bad = has_only_keys(params, { deck = true, stake = true, seed = true })
        if not ok_keys then
            return false, "invalid_params", "unexpected start param: " .. tostring(bad)
        end
        if type(params.deck) ~= "string" or params.deck == "" then
            return false, "invalid_params", "start.deck must be a non-empty string"
        end
        if type(params.stake) ~= "string" or params.stake == "" then
            return false, "invalid_params", "start.stake must be a non-empty string"
        end
        if params.seed ~= nil and (type(params.seed) ~= "string" or params.seed == "") then
            return false, "invalid_params", "start.seed must be a non-empty string when provided"
        end
        return delegate_executor("start", params)
    end,

    ["menu"] = make_empty_param_handler("menu"),
    ["select"] = make_empty_param_handler("select"),
    ["skip"] = make_empty_param_handler("skip"),

    ["play"] = function(params)
        local ok_keys, bad = has_only_keys(params, { cards = true })
        if not ok_keys then
            return false, "invalid_params", "unexpected play param: " .. tostring(bad)
        end
        if not is_int_array(params.cards) then
            return false, "invalid_params", "play.cards must be an array of non-negative integers"
        end
        return delegate_executor("play", params)
    end,

    ["discard"] = function(params)
        local ok_keys, bad = has_only_keys(params, { cards = true })
        if not ok_keys then
            return false, "invalid_params", "unexpected discard param: " .. tostring(bad)
        end
        if not is_int_array(params.cards) then
            return false, "invalid_params", "discard.cards must be an array of non-negative integers"
        end
        return delegate_executor("discard", params)
    end,

    ["cash_out"] = make_empty_param_handler("cash_out"),

    ["buy"] = function(params)
        local ok_keys, bad = has_only_keys(params, { card = true, voucher = true, pack = true })
        if not ok_keys then
            return false, "invalid_params", "unexpected buy param: " .. tostring(bad)
        end
        local present = 0
        for _, field in ipairs({ "card", "voucher", "pack" }) do
            if params[field] ~= nil then
                if not is_nonneg_int(params[field]) then
                    return false, "invalid_params", "buy." .. field .. " must be a non-negative integer"
                end
                present = present + 1
            end
        end
        if present ~= 1 then
            return false, "invalid_params", "buy requires exactly one of card, voucher, or pack"
        end
        return delegate_executor("buy", params)
    end,

    ["reroll"] = make_empty_param_handler("reroll"),
    ["next_round"] = make_empty_param_handler("next_round"),

    ["sell"] = function(params)
        local ok_keys, bad = has_only_keys(params, { joker = true, consumable = true })
        if not ok_keys then
            return false, "invalid_params", "unexpected sell param: " .. tostring(bad)
        end
        local present = 0
        for _, field in ipairs({ "joker", "consumable" }) do
            if params[field] ~= nil then
                if not is_nonneg_int(params[field]) then
                    return false, "invalid_params", "sell." .. field .. " must be a non-negative integer"
                end
                present = present + 1
            end
        end
        if present ~= 1 then
            return false, "invalid_params", "sell requires exactly one of joker or consumable"
        end
        return delegate_executor("sell", params)
    end,

    ["use"] = function(params)
        local ok_keys, bad = has_only_keys(params, { consumable = true, cards = true })
        if not ok_keys then
            return false, "invalid_params", "unexpected use param: " .. tostring(bad)
        end
        if not is_nonneg_int(params.consumable) then
            return false, "invalid_params", "use.consumable must be a non-negative integer"
        end
        if params.cards ~= nil and not is_int_array(params.cards) then
            return false, "invalid_params", "use.cards must be an array of non-negative integers"
        end
        return delegate_executor("use", params)
    end,

    ["pack"] = function(params)
        local ok_keys, bad = has_only_keys(params, { card = true, targets = true, skip = true })
        if not ok_keys then
            return false, "invalid_params", "unexpected pack param: " .. tostring(bad)
        end
        if params.skip == true then
            if params.card ~= nil or params.targets ~= nil then
                return false, "invalid_params", "pack.skip=true cannot be combined with card or targets"
            end
            return delegate_executor("pack", params)
        end
        if params.skip ~= nil and type(params.skip) ~= "boolean" then
            return false, "invalid_params", "pack.skip must be a boolean"
        end
        if not is_nonneg_int(params.card) then
            return false, "invalid_params", "pack requires skip=true or a non-negative integer card"
        end
        if params.targets ~= nil and not is_int_array(params.targets) then
            return false, "invalid_params", "pack.targets must be an array of non-negative integers"
        end
        return delegate_executor("pack", params)
    end,

    ["rearrange"] = function(params)
        local count = 0
        for k, v in pairs(params) do
            if not D.ALLOWED_REARRANGE_KINDS[k] then
                return false, "invalid_params", "unsupported rearrange kind: " .. tostring(k)
            end
            if not is_int_array(v) then
                return false, "invalid_params", "rearrange." .. k .. " must be an array of non-negative integers"
            end
            count = count + 1
        end
        if count ~= 1 then
            return false, "invalid_params", "rearrange requires exactly one of hand, jokers, or consumables"
        end
        return delegate_executor("rearrange", params)
    end,
}

-- ---------------------------------------------------------------------------
-- Core envelope dispatch & guards
-- ---------------------------------------------------------------------------

function D.configure(opts)
    if type(opts) ~= "table" then
        return D.config
    end
    if opts.host ~= nil then
        if not is_loopback_host(opts.host) then
            error("BalatroFSD_ActionDispatcher only binds to loopback hosts")
        end
        D.config.host = opts.host
    end
    if opts.port ~= nil then
        D.config.port = math.floor(tonumber(opts.port) or D.DEFAULT_PORT)
    end
    if opts.enabled ~= nil then
        D.config.enabled = opts.enabled == true
    end
    if opts.executor ~= nil then
        D.config.executor = opts.executor
    end
    if opts.max_line_bytes ~= nil then
        D.config.max_line_bytes = math.max(256, math.floor(tonumber(opts.max_line_bytes) or D.DEFAULT_MAX_LINE_BYTES))
    end
    if opts.idempotency_cache_size ~= nil then
        D.config.idempotency_cache_size = math.max(1, math.floor(tonumber(opts.idempotency_cache_size) or D.DEFAULT_IDEMPOTENCY_CACHE_SIZE))
    end
    return D.config
end

function D.set_state_guard(epoch, fingerprint)
    if epoch ~= nil then
        D.state.epoch = epoch
    end
    if type(fingerprint) == "string" then
        D.state.fingerprint = fingerprint
    end
    local status = init_bus_status()
    status.state_epoch = D.state.epoch
    status.state_fingerprint = D.state.fingerprint
end

function D.handle_envelope(env)
    D.stats.commands_received = D.stats.commands_received + 1
    if type(env) ~= "table" then
        D.stats.refusals_sent = D.stats.refusals_sent + 1
        return {
            ack = nil,
            response = build_refusal(0, "", "", "invalid_envelope", "command envelope must be an object", D.state.epoch),
        }
    end

    local msg_type = env["type"]
    local seq = is_nonneg_int(env.seq) and env.seq or 0
    local idem_key = type(env.idempotency_key) == "string" and env.idempotency_key or ""
    local action = type(env.action) == "string" and env.action or ""
    local params = env.params
    if params == nil then
        params = {}
    end

    if msg_type ~= D.MSG_ACTION_COMMAND then
        D.stats.refusals_sent = D.stats.refusals_sent + 1
        return {
            ack = nil,
            response = build_refusal(seq, idem_key, action, "unsupported_message_type", "expected action_command", D.state.epoch),
        }
    end

    if D.FORBIDDEN_ACTIONS[action] then
        D.stats.refusals_sent = D.stats.refusals_sent + 1
        return {
            ack = nil,
            response = build_refusal(seq, idem_key, action, "unsupported_action", "RerollBoss is blocked by safety guard", D.state.epoch),
        }
    end

    local handler = D.handlers[action]
    if type(handler) ~= "function" then
        D.stats.refusals_sent = D.stats.refusals_sent + 1
        return {
            ack = nil,
            response = build_refusal(seq, idem_key, action, "unknown_action", "unsupported action: " .. action, D.state.epoch),
        }
    end

    if type(params) ~= "table" then
        D.stats.refusals_sent = D.stats.refusals_sent + 1
        return {
            ack = nil,
            response = build_refusal(seq, idem_key, action, "invalid_params", "params must be a JSON object", D.state.epoch),
        }
    end

    -- Idempotency deduplication (before state guard so retries after success replay cleanly).
    local cached = cache_get(idem_key)
    if cached ~= nil then
        D.stats.replayed = D.stats.replayed + 1
        if cached["type"] == D.MSG_ACTION_RESULT then
            D.stats.results_sent = D.stats.results_sent + 1
            return {
                ack = nil,
                response = build_result(seq, idem_key, action, cached.result, cached.state_epoch, true),
            }
        end
        D.stats.refusals_sent = D.stats.refusals_sent + 1
        return {
            ack = nil,
            response = cached,
        }
    end

    -- State epoch & expected fingerprint guards.
    if env.state_epoch ~= nil and D.state.epoch ~= nil and env.state_epoch ~= D.state.epoch then
        local refusal = build_refusal(
            seq,
            idem_key,
            action,
            "state_epoch_mismatch",
            "command state_epoch does not match live state_epoch",
            D.state.epoch,
            { expected = env.state_epoch, actual = D.state.epoch }
        )
        D.stats.refusals_sent = D.stats.refusals_sent + 1
        cache_put(idem_key, refusal)
        return { ack = nil, response = refusal }
    end

    local expected_fp = env.expected_state_fingerprint
    if type(expected_fp) == "string" and expected_fp ~= "" and D.state.fingerprint ~= "" and expected_fp ~= D.state.fingerprint then
        local refusal = build_refusal(
            seq,
            idem_key,
            action,
            "fingerprint_mismatch",
            "expected_state_fingerprint does not match live state fingerprint",
            D.state.epoch,
            { expected = expected_fp, actual = D.state.fingerprint }
        )
        D.stats.refusals_sent = D.stats.refusals_sent + 1
        cache_put(idem_key, refusal)
        return { ack = nil, response = refusal }
    end

    if seq > D.state.last_seq then
        D.state.last_seq = seq
        local bus_status = init_bus_status()
        bus_status.last_seq = seq
    end

    local ack = build_ack(seq, idem_key, action, D.state.epoch)
    D.stats.acks_sent = D.stats.acks_sent + 1

    local ok_call, handler_ok, payload_or_code, err_msg = pcall(handler, params)
    if not ok_call then
        local refusal = build_refusal(seq, idem_key, action, "handler_error", tostring(handler_ok), D.state.epoch)
        D.stats.refusals_sent = D.stats.refusals_sent + 1
        cache_put(idem_key, refusal)
        return { ack = ack, response = refusal }
    end
    if not handler_ok then
        local refusal = build_refusal(seq, idem_key, action, tostring(payload_or_code or "refused"), tostring(err_msg or "action refused"), D.state.epoch)
        D.stats.refusals_sent = D.stats.refusals_sent + 1
        cache_put(idem_key, refusal)
        return { ack = ack, response = refusal }
    end

    local result = build_result(seq, idem_key, action, payload_or_code, D.state.epoch, false)
    D.stats.results_sent = D.stats.results_sent + 1
    cache_put(idem_key, result)
    return { ack = ack, response = result }
end

function D.handle_line(line)
    if type(line) ~= "string" then
        D.stats.malformed_lines = D.stats.malformed_lines + 1
        return { D.encode_json(build_refusal(0, "", "", "malformed_json", "line must be a string", D.state.epoch)) .. "\n" }
    end
    if #line > D.config.max_line_bytes then
        D.stats.malformed_lines = D.stats.malformed_lines + 1
        return { D.encode_json(build_refusal(0, "", "", "line_too_large", "command line exceeds max_line_bytes", D.state.epoch)) .. "\n" }
    end
    local env, err = D.decode_json(line)
    if err ~= nil then
        D.stats.malformed_lines = D.stats.malformed_lines + 1
        return { D.encode_json(build_refusal(0, "", "", "malformed_json", tostring(err), D.state.epoch)) .. "\n" }
    end
    local outcome = D.handle_envelope(env)
    local out = {}
    if outcome.ack ~= nil then
        out[#out + 1] = D.encode_json(outcome.ack) .. "\n"
    end
    if outcome.response ~= nil then
        out[#out + 1] = D.encode_json(outcome.response) .. "\n"
    end
    return out
end

-- ---------------------------------------------------------------------------
-- Loopback TCP NDJSON accept/poll stub (luasocket optional)
-- ---------------------------------------------------------------------------

local function load_socket()
    if D._socket_checked then
        return D._socket_module
    end
    D._socket_checked = true
    local ok, mod = pcall(require, "socket")
    if ok and type(mod) == "table" and type(mod.tcp) == "function" then
        D._socket_module = mod
    else
        D._socket_module = nil
    end
    return D._socket_module
end

local function close_client()
    if D._client ~= nil then
        pcall(function() D._client:close() end)
        D._client = nil
    end
    D._recv_buffer = ""
    D._send_buffer = ""
    local bus_status = init_bus_status()
    bus_status.tcp_connected = false
end

function D.start_server()
    if D._server ~= nil then
        return true
    end
    if not is_loopback_host(D.config.host) then
        return false, "non_loopback_host"
    end
    local sock_mod = load_socket()
    if sock_mod == nil then
        return false, "luasocket_unavailable"
    end
    local srv, err = sock_mod.tcp()
    if not srv then
        D.stats.tcp_errors = D.stats.tcp_errors + 1
        return false, tostring(err)
    end
    pcall(function() srv:setoption("reuseaddr", true) end)
    local ok_bind, bind_err = srv:bind(D.config.host, D.config.port)
    if not ok_bind then
        pcall(function() srv:close() end)
        D.stats.tcp_errors = D.stats.tcp_errors + 1
        return false, tostring(bind_err)
    end
    local ok_listen, listen_err = srv:listen(1)
    if not ok_listen then
        pcall(function() srv:close() end)
        D.stats.tcp_errors = D.stats.tcp_errors + 1
        return false, tostring(listen_err)
    end
    srv:settimeout(0)
    D._server = srv
    return true
end

function D.stop_server()
    close_client()
    if D._server ~= nil then
        pcall(function() D._server:close() end)
        D._server = nil
    end
end

local function flush_send_buffer()
    if D._client == nil or D._send_buffer == "" then
        return
    end
    local sent, err, last = D._client:send(D._send_buffer)
    local n = sent or last or 0
    if n > 0 then
        D._send_buffer = string.sub(D._send_buffer, n + 1)
    end
    if err ~= nil and err ~= "timeout" and err ~= "wantwrite" then
        D.stats.tcp_errors = D.stats.tcp_errors + 1
        close_client()
    end
end

function D.poll_tcp()
    if not D.config.enabled then
        return
    end
    if D._server == nil then
        return
    end
    if D._client == nil then
        local client, accept_err = D._server:accept()
        if client ~= nil then
            client:settimeout(0)
            D._client = client
            D._recv_buffer = ""
            D._send_buffer = ""
            D.stats.connections_accepted = D.stats.connections_accepted + 1
            local bus_status = init_bus_status()
            bus_status.tcp_connected = true
        elseif accept_err ~= nil and accept_err ~= "timeout" then
            D.stats.tcp_errors = D.stats.tcp_errors + 1
        end
    end
    if D._client == nil then
        return
    end
    flush_send_buffer()
    if D._client == nil then
        return
    end
    local data, recv_err, partial = D._client:receive(4096)
    local chunk = data or partial
    if chunk ~= nil and #chunk > 0 then
        D._recv_buffer = D._recv_buffer .. chunk
        if #D._recv_buffer > D.DEFAULT_MAX_RECV_BUFFER_BYTES then
            D.stats.tcp_errors = D.stats.tcp_errors + 1
            close_client()
            return
        end
        while true do
            local nl = string.find(D._recv_buffer, "\n", 1, true)
            if not nl then
                break
            end
            local line = string.sub(D._recv_buffer, 1, nl - 1)
            D._recv_buffer = string.sub(D._recv_buffer, nl + 1)
            if line ~= "" then
                local responses = D.handle_line(line)
                for i = 1, #responses do
                    D._send_buffer = D._send_buffer .. responses[i]
                end
            end
        end
        flush_send_buffer()
    end
    if recv_err == "closed" then
        close_client()
    elseif recv_err ~= nil and recv_err ~= "timeout" and recv_err ~= "wantread" then
        D.stats.tcp_errors = D.stats.tcp_errors + 1
        close_client()
    end
end

function D.tick()
    if not D.config.enabled then
        return
    end
    if D._server == nil then
        D.start_server()
    end
    D.poll_tcp()
end

function D.install_hooks()
    if D._hooks_installed then
        return
    end
    D._hooks_installed = true
    init_bus_status()
    if type(love) == "table" then
        local orig_update = love.update
        love.update = function(dt)
            pcall(D.tick)
            if type(orig_update) == "function" then
                return orig_update(dt)
            end
        end
    end
end

pcall(D.install_hooks)

return D
