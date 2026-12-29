-- BalatroFSD_HUD: Balatro-native diegetic companion overlay & Zero-Shell launcher
-- Works alongside coder/balatrobot with zero RPC/hook conflict.
-- Controls:
--   F6  : Toggle Normal / Turbo pacing (writes "pacing" to fsd_hud_control.json)
--   F7  : Toggle Compact / Full panel (persisted in fsd_hud_control.json)
--   F8  : Toggle AI pause/resume (writes fsd_hud_control.json)
--   F9  : Toggle Auto-Restart ON/OFF (writes fsd_hud_control.json)
--   F10 : Manual relaunch Zero-Shell background agent (Windows only)
--   Drag panel header with mouse to reposition (persisted in fsd_hud_control.json)

BalatroFSD_HUD = BalatroFSD_HUD or {}
local HUD = BalatroFSD_HUD

HUD.STATE_FILE = "fsd_hud_state.json"
HUD.CONTROL_FILE = "fsd_hud_control.json"
HUD.CONFIG_FILE = "fsd_hud_config.json"
HUD.REPO_META_FILE = "fsd_repo_root.txt"
HUD.AUTO_SYNC_SCRIPT_REL = "scripts\\win11\\sync_and_launch_live.ps1"
HUD.LOCK_FILE = "fsd_agent.lock"
HUD.VBS_FILE = "launch_agent.vbs"
HUD.LAUNCH_LOG_FILE = "fsd_hud_launch.log"
HUD.MAX_JSON_BYTES = 131072
HUD.POLL_INTERVAL_S = 0.20
HUD.STALE_TIMEOUT_S = 10.0
HUD.HEARTBEAT_FRESH_S = 16.0
HUD.LOCK_FRESH_S = 30.0
HUD.LOCK_HEARTBEAT_MARGIN_S = 12.0
HUD.AUTO_LAUNCH_DELAY_S = 1.5
HUD.LAUNCHING_DISPLAY_S = 8.0
HUD.CARD_HIGHLIGHT_S = 1.5
HUD.UPDATE_STATUS_FILE = "fsd_update_status.json"
HUD.UPDATE_STATUS_TTL_S = 180.0
HUD.UPDATE_RESTART_TTL_S = 900.0
HUD.UPDATE_STATUS_MAX_LEN = 56

HUD.state = HUD.state or {
    status = "DISCONNECTED",
    step = 0,
    p_win = nil,
    last_action = "-",
    action_kind = "other",
    action_label = "-",
    target_area = "none",
    target_indices = {},
    top_candidates = {},
    recent_actions = {},
    phase = "-",
    ante = 1,
    round = 0,
    wins = 0,
    losses = 0,
    auto_restart = false,
    paused = false,
    review_status = "idle",
    inference_ms = 0,
    updated_at = 0,
}

HUD.control = HUD.control or {
    paused = false,
    auto_restart = false,
    compact = false,
    pacing = "normal",
    hud_x = nil,
    hud_y = nil,
    seq = 0,
}

HUD.ui = HUD.ui or {
    compact = false,
    x = nil,
    y = nil,
    w = 340,
    h = 160,
    header_h = 28,
    dragging = false,
    drag_dx = 0,
    drag_dy = 0,
    prefs_loaded = false,
}

HUD.highlight = HUD.highlight or {
    until_t = 0,
    area = "none",
    indices = {},
    kind = "other",
}

HUD.update = HUD.update or {
    phase = "idle",
    message = "",
    notice = "",
    restart_required = false,
    seq = 0,
    updated_at = 0,
    line = nil,
    color = "info",
}

HUD.config = HUD.config or nil
HUD._last_poll_t = -1
HUD._update_elapsed_s = 0
HUD._auto_launched = false
HUD._auto_sync_launched = false
HUD._auto_sync_handled = false
HUD._launching_until_t = 0
HUD._last_seen_step = -1
HUD._mod_dir = nil
HUD._state_file_sig = nil
HUD._state_parsed_cache = nil
HUD._update_status_sig = nil
HUD._update_status_cache = nil
HUD._update_logged_seq = -1
HUD._update_last_poll_t = -1

local function resolve_mod_dir()
    if HUD._mod_dir then
        return HUD._mod_dir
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
                dir = appdata .. "\\Balatro\\Mods\\BalatroFSD_HUD\\"
            end
        end)
    end
    if dir then
        if not (dir:sub(-1) == "/" or dir:sub(-1) == "\\") then
            dir = dir .. "/"
        end
        HUD._mod_dir = dir
    end
    return HUD._mod_dir
end

local function file_path(name)
    local dir = resolve_mod_dir()
    if not dir then
        return name
    end
    return dir .. name
end

local function is_windows()
    local sep = "\\"
    pcall(function()
        if package and package.config then
            sep = package.config:sub(1, 1)
        end
    end)
    if sep == "\\" then
        return true
    end
    local appdata = nil
    pcall(function()
        appdata = os.getenv and os.getenv("APPDATA")
    end)
    return appdata ~= nil and #appdata > 0
end

local function get_time_s()
    local now = 0
    local ok_t, t_val = pcall(function()
        return love and love.timer and love.timer.getTime and love.timer.getTime() or os.time()
    end)
    if ok_t and type(t_val) == "number" then
        now = t_val
    end
    return now
end

local function normalize_pacing(value)
    if type(value) ~= "string" then
        return nil
    end
    local v = value:gsub("^%s+", ""):gsub("%s+$", ""):lower()
    if v == "normal" or v == "turbo" then
        return v
    end
    return nil
end

-- Minimal review_status state (from fsd_hud_state.json, default "idle"):
--   idle | reviewing ("검토 중") | confirmed ("확정")
-- No recent-action ghost/residue feed is rendered by the HUD.
local function normalize_review_status(value)
    if type(value) ~= "string" then
        return "idle"
    end
    local v = value:gsub("^%s+", ""):gsub("%s+$", ""):lower()
    if v == "" or v == "idle" or v == "none" then
        return "idle"
    end
    if v == "confirmed" or v == "confirm" or v == "done" or v == "complete"
        or v == "completed" or v == "final" or v == "확정" then
        return "confirmed"
    end
    if v == "reviewing" or v == "review" or v == "in_review" or v == "pending"
        or v == "checking" or v == "검토 중" or v == "검토중" then
        return "reviewing"
    end
    return "idle"
end

local function review_status_label(status)
    if status == "reviewing" then
        return "검토 중"
    end
    if status == "confirmed" then
        return "확정"
    end
    return nil
end

HUD._normalize_pacing = normalize_pacing
HUD._normalize_review_status = normalize_review_status
HUD._review_status_label = review_status_label

local function append_launch_log(msg)
    pcall(function()
        local fh = io.open(file_path(HUD.LAUNCH_LOG_FILE), "ab")
        if not fh then
            return
        end
        local ts = 0
        pcall(function()
            ts = os.time and os.time() or 0
        end)
        fh:write(string.format("[%d] %s\n", ts, tostring(msg or "")))
        fh:close()
    end)
end

local function scan_json_string(text, start_pos)
    local j = start_pos
    local buf = {}
    while j <= #text do
        local ch = text:sub(j, j)
        if ch == "\\" and j < #text then
            local nxt = text:sub(j + 1, j + 1)
            if nxt == "\\" or nxt == '"' or nxt == "/" then
                buf[#buf + 1] = nxt
                j = j + 2
            elseif nxt == "n" then
                buf[#buf + 1] = "\n"
                j = j + 2
            elseif nxt == "r" then
                buf[#buf + 1] = "\r"
                j = j + 2
            elseif nxt == "t" then
                buf[#buf + 1] = "\t"
                j = j + 2
            elseif nxt == "b" then
                buf[#buf + 1] = "\b"
                j = j + 2
            elseif nxt == "f" then
                buf[#buf + 1] = "\f"
                j = j + 2
            elseif nxt == "u" and j + 5 <= #text then
                local hex = text:sub(j + 2, j + 5)
                if hex:match("^[0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]$") then
                    local code = tonumber(hex, 16)
                    j = j + 6
                    if code >= 0xD800 and code <= 0xDBFF
                        and text:sub(j, j + 1) == "\\u"
                    then
                        local hex2 = text:sub(j + 2, j + 5)
                        local low = tonumber(hex2, 16)
                        if low ~= nil and low >= 0xDC00 and low <= 0xDFFF then
                            code = 0x10000 + (code - 0xD800) * 0x400 + (low - 0xDC00)
                            j = j + 6
                        end
                    end
                    if code < 0x80 then
                        buf[#buf + 1] = string.char(code)
                    elseif code < 0x800 then
                        buf[#buf + 1] = string.char(
                            0xC0 + math.floor(code / 0x40),
                            0x80 + (code % 0x40)
                        )
                    elseif code < 0x10000 then
                        buf[#buf + 1] = string.char(
                            0xE0 + math.floor(code / 0x1000),
                            0x80 + (math.floor(code / 0x40) % 0x40),
                            0x80 + (code % 0x40)
                        )
                    else
                        buf[#buf + 1] = string.char(
                            0xF0 + math.floor(code / 0x40000),
                            0x80 + (math.floor(code / 0x1000) % 0x40),
                            0x80 + (math.floor(code / 0x40) % 0x40),
                            0x80 + (code % 0x40)
                        )
                    end
                else
                    buf[#buf + 1] = "u"
                    j = j + 2
                end
            else
                buf[#buf + 1] = nxt
                j = j + 2
            end
        elseif ch == '"' then
            return table.concat(buf), j + 1
        else
            buf[#buf + 1] = ch
            j = j + 1
        end
    end
    return table.concat(buf), j
end

local function parse_int_array(text, key)
    local body = text:match('"' .. key .. '"%s*:%s*%[([^%]]*)%]')
    if not body then
        return {}
    end
    local out = {}
    for num_s in body:gmatch("%-?[0-9]+") do
        local n = tonumber(num_s)
        if n ~= nil then
            out[#out + 1] = n
        end
    end
    return out
end

local function parse_string_array(text, key)
    local body = text:match('"' .. key .. '"%s*:%s*%[(.-)%]')
    if not body then
        return {}
    end
    local out = {}
    local i = 1
    while i <= #body do
        local q = body:find('"', i, true)
        if not q then
            break
        end
        local val, next_i = scan_json_string(body, q + 1)
        out[#out + 1] = val
        i = next_i
    end
    return out
end

local function parse_candidates_array(text)
    local body = text:match('"top_candidates"%s*:%s*%[(.-)%]')
    if not body then
        return {}
    end
    local out = {}
    for obj in body:gmatch("%b{}") do
        local label = nil
        local _, le = obj:find('"label"%s*:%s*"')
        if le then
            label = scan_json_string(obj, le + 1)
        end
        local prob = tonumber(obj:match('"prob"%s*:%s*([%-0-9%.eE]+)')) or 0
        if label then
            out[#out + 1] = { label = label, prob = prob }
        end
    end
    return out
end

local function is_ws_byte(b)
    return b == 32 or b == 9 or b == 13 or b == 10
end

local function is_complete_json_object(text)
    if type(text) ~= "string" or #text == 0 then
        return false
    end
    local n = #text
    local i = 1
    while i <= n and is_ws_byte(string.byte(text, i)) do
        i = i + 1
    end
    if i > n or string.byte(text, i) ~= 123 then
        return false
    end
    local stack = {}
    local in_str = false
    local escaped = false
    local ended = false
    while i <= n do
        local b = string.byte(text, i)
        if in_str then
            if escaped then
                escaped = false
            elseif b == 92 then
                escaped = true
            elseif b == 34 then
                in_str = false
            elseif b == 10 or b == 13 then
                return false
            end
        else
            if ended then
                if not is_ws_byte(b) then
                    return false
                end
            elseif b == 34 then
                in_str = true
            elseif b == 44 then
                local j = i + 1
                while j <= n and is_ws_byte(string.byte(text, j)) do
                    j = j + 1
                end
                if j <= n then
                    local nxt = string.byte(text, j)
                    if nxt == 125 or nxt == 93 then
                        return false
                    end
                end
            elseif b == 58 then
                local j = i + 1
                while j <= n and is_ws_byte(string.byte(text, j)) do
                    j = j + 1
                end
                if j > n then
                    return false
                end
                local nxt = string.byte(text, j)
                if nxt == 125 or nxt == 93 or nxt == 44 then
                    return false
                end
            elseif b == 123 then
                stack[#stack + 1] = 125
            elseif b == 91 then
                stack[#stack + 1] = 93
            elseif b == 125 or b == 93 then
                local want = stack[#stack]
                if want == nil or want ~= b then
                    return false
                end
                stack[#stack] = nil
                if #stack == 0 then
                    ended = true
                end
            end
        end
        i = i + 1
    end
    if in_str or escaped or not ended or #stack ~= 0 then
        return false
    end
    return text:find(":", 1, true) ~= nil
end

-- Safe JSON parser supporting flat keys plus rich HUD arrays (no external deps).
local function parse_json_flat(text)
    if type(text) ~= "string" or #text == 0 then
        return nil
    end
    local ok_mod, mod = pcall(function() return json end)
    if ok_mod and mod and type(mod.decode) == "function" then
        local trimmed = text:match("^%s*(.)")
        if trimmed ~= "{" then
            return nil
        end
        local ok_dec, decoded = pcall(mod.decode, text)
        if ok_dec and type(decoded) == "table" and next(decoded) ~= nil then
            return decoded
        end
        return nil
    end
    if not is_complete_json_object(text) then
        return nil
    end
    local out = {}
    local i = 1
    while i <= #text do
        local ks, ke, key = text:find('"([%w_]+)"%s*:%s*"', i)
        if not ks then
            break
        end
        local val, next_i = scan_json_string(text, ke + 1)
        out[key] = val
        i = next_i
    end
    for k, raw in text:gmatch('"([%w_]+)"%s*:%s*([%-0-9%.eE]+)') do
        if out[k] == nil then
            local num = tonumber(raw)
            if num ~= nil then
                out[k] = num
            end
        end
    end
    for k in text:gmatch('"([%w_]+)"%s*:%s*true') do
        if out[k] == nil then
            out[k] = true
        end
    end
    for k in text:gmatch('"([%w_]+)"%s*:%s*false') do
        if out[k] == nil then
            out[k] = false
        end
    end
    for k in text:gmatch('"([%w_]+)"%s*:%s*null') do
        if out[k] == nil then
            out[k] = nil
        end
    end
    if next(out) == nil and not text:find('"target_indices"%s*:%s*%[')
        and not text:find('"top_candidates"%s*:%s*%[')
        and not text:find('"recent_actions"%s*:%s*%[') then
        return nil
    end
    out.target_indices = parse_int_array(text, "target_indices")
    out.recent_actions = parse_string_array(text, "recent_actions")
    out.top_candidates = parse_candidates_array(text)
    return out
end
HUD._parse_json_flat = parse_json_flat

local function file_signature(path, name)
    local mtime = nil
    local size = nil
    pcall(function()
        local lf = love and love.filesystem
        if lf and type(lf.getInfo) == "function" then
            local candidates = { path }
            if type(name) == "string" and name ~= "" then
                candidates[#candidates + 1] = "Mods/BalatroFSD_HUD/" .. name
                candidates[#candidates + 1] = "BalatroFSD_HUD/" .. name
            end
            for i = 1, #candidates do
                local info = lf.getInfo(candidates[i])
                if type(info) == "table" then
                    local mt = info.modtime or info.mtime
                    local sz = info.size
                    if mt ~= nil or sz ~= nil then
                        mtime = mt
                        size = sz
                        break
                    end
                end
            end
        end
    end)
    if mtime == nil and size == nil then
        pcall(function()
            local ok_lfs, lfs = pcall(require, "lfs")
            if ok_lfs and type(lfs) == "table" and type(lfs.attributes) == "function" then
                local attr = lfs.attributes(path)
                if type(attr) == "table" then
                    mtime = attr.modification or attr.mtime
                    size = attr.size
                end
            end
        end)
    end
    if mtime == nil and size == nil then
        return nil
    end
    return tostring(mtime or "") .. ":" .. tostring(size or "")
end

local function read_json_file(name)
    local result = nil
    pcall(function()
        local fh = io.open(file_path(name), "rb")
        if not fh then
            return
        end
        local content = fh:read(HUD.MAX_JSON_BYTES + 1)
        fh:close()
        if type(content) ~= "string" or #content == 0 or #content > HUD.MAX_JSON_BYTES then
            return
        end
        local parsed = parse_json_flat(content)
        if type(parsed) == "table" then
            result = parsed
        end
    end)
    return result
end

local function finite_number(value, default, min_v, max_v)
    local n = tonumber(value)
    if n == nil then
        return default
    end
    if n ~= n or n == math.huge or n == -math.huge then
        return default
    end
    if min_v ~= nil and n < min_v then
        n = min_v
    end
    if max_v ~= nil and n > max_v then
        n = max_v
    end
    return n
end

local function load_config()
    if HUD.config ~= nil then
        return HUD.config
    end
    local cfg = read_json_file(HUD.CONFIG_FILE)
    if type(cfg) == "table" then
        HUD.config = cfg
    end
    return HUD.config
end

local function load_ui_prefs()
    if HUD.ui.prefs_loaded then
        return
    end
    HUD.ui.prefs_loaded = true
    local ctrl = read_json_file(HUD.CONTROL_FILE)
    if type(ctrl) == "table" then
        if type(ctrl.compact) == "boolean" then
            HUD.ui.compact = ctrl.compact
            HUD.control.compact = ctrl.compact
        end
        if type(ctrl.hud_x) == "number" then
            local v = finite_number(ctrl.hud_x, nil, -10000, 10000)
            if v ~= nil then
                HUD.ui.x = v
                HUD.control.hud_x = v
            end
        end
        if type(ctrl.hud_y) == "number" then
            local v = finite_number(ctrl.hud_y, nil, -10000, 10000)
            if v ~= nil then
                HUD.ui.y = v
                HUD.control.hud_y = v
            end
        end
        if type(ctrl.paused) == "boolean" then
            HUD.control.paused = ctrl.paused
        end
        if type(ctrl.auto_restart) == "boolean" then
            HUD.control.auto_restart = ctrl.auto_restart
        end
        local pacing = normalize_pacing(ctrl.pacing)
        if pacing ~= nil then
            HUD.control.pacing = pacing
        elseif normalize_pacing(HUD.control.pacing) == nil then
            HUD.control.pacing = "normal"
        end
        if type(ctrl.seq) == "number" then
            local v = finite_number(ctrl.seq, nil, 0, 1000000000)
            if v ~= nil then
                HUD.control.seq = math.floor(v)
            end
        end
    end
end

local function is_agent_active()
    local wall_now = 0
    pcall(function()
        wall_now = os.time and os.time() or 0
    end)
    if HUD.state and HUD.state.status and HUD.state.status ~= "DISCONNECTED" and HUD.state.status ~= "LAUNCHING..." then
        local upd = finite_number(HUD.state.updated_at, 0, 0, 1000000000000)
        if upd > 0 and wall_now > 0 and (wall_now - upd) < HUD.HEARTBEAT_FRESH_S then
            return true
        end
    end
    local lock = read_json_file(HUD.LOCK_FILE)
    if type(lock) == "table" then
        local started = finite_number(lock.started_at, 0, 0, 1000000000000)
        local updated = finite_number(
            tonumber(lock.updated_at) or tonumber(lock.heartbeat_at) or 0,
            0,
            0,
            1000000000000
        )
        local ref = started
        if updated > ref then
            ref = updated
        end
        if ref > 0 and wall_now > 0 then
            local age = wall_now - ref
            if age < 0 then
                age = 0
            end
            local margin = HUD.LOCK_FRESH_S
            if HUD.LOCK_HEARTBEAT_MARGIN_S and HUD.LOCK_HEARTBEAT_MARGIN_S > margin then
                margin = HUD.LOCK_HEARTBEAT_MARGIN_S
            end
            if age < margin then
                return true
            end
        end
    end
    return false
end

local function win_quote(s)
    local str = tostring(s or "")
    str = str:gsub('[%c"]', "")
    return '"' .. str .. '"'
end

local function is_safe_win_arg(value)
    local s = tostring(value or "")
    if s:find('[%c"%%&|<>%^!]') then
        return false
    end
    return true
end

local function normalize_win_dir(p)
    local s = tostring(p or "")
    s = s:gsub("/", "\\")
    while #s > 3 and s:sub(-1) == "\\" do
        s = s:sub(1, -2)
    end
    return s
end

local function file_exists(path)
    local exists = false
    pcall(function()
        local fh = io.open(path, "rb")
        if fh then
            fh:close()
            exists = true
        end
    end)
    return exists
end

local function trim_text(value)
    local out = tostring(value or "")
    out = out:gsub("^%s+", "")
    out = out:gsub("%s+$", "")
    return out
end

local function strip_wrapping_quotes(value)
    local out = tostring(value or "")
    if #out >= 2 then
        local first = out:sub(1, 1)
        local last = out:sub(-1)
        if (first == '"' and last == '"') or (first == "'" and last == "'") then
            out = out:sub(2, -2)
        end
    end
    return out
end

local function read_repo_root_file(path)
    local result = nil
    pcall(function()
        local fh = io.open(path, "rb")
        if not fh then
            return
        end
        local line = fh:read("*l")
        fh:close()
        if line then
            line = strip_wrapping_quotes(trim_text(line))
            line = trim_text(line)
            if #line > 0 then
                result = line
            end
        end
    end)
    return result
end

local function resolve_repo_root(cfg)
    local env_names = { "BALATRO_FSD_REPO", "BALATRO_FSD_REPO_DIR" }
    for i = 1, #env_names do
        local value = nil
        pcall(function()
            value = os.getenv and os.getenv(env_names[i]) or nil
        end)
        if type(value) == "string" then
            value = strip_wrapping_quotes(trim_text(value))
            if #value > 0 then
                return value
            end
        end
    end
    if type(cfg) == "table" then
        local cfg_keys = { "repo_dir", "repo_root" }
        for i = 1, #cfg_keys do
            local value = cfg[cfg_keys[i]]
            if type(value) == "string" then
                value = strip_wrapping_quotes(trim_text(value))
                if #value > 0 then
                    return value
                end
            end
        end
    end
    local meta = read_repo_root_file(file_path(HUD.REPO_META_FILE))
    if meta then
        return meta
    end
    local localappdata = nil
    pcall(function()
        localappdata = os.getenv and os.getenv("LOCALAPPDATA") or nil
    end)
    if type(localappdata) == "string" then
        localappdata = strip_wrapping_quotes(trim_text(localappdata))
        if #localappdata > 0 then
            local candidate = normalize_win_dir(localappdata) .. "\\balatro-fsd\\repo_root.txt"
            local from_local = read_repo_root_file(candidate)
            if from_local then
                return from_local
            end
        end
    end
    return nil
end

local function normalize_bool_value(value)
    if type(value) == "boolean" then
        return value
    end
    if type(value) == "number" then
        if value == value then
            return value ~= 0
        end
        return nil
    end
    if type(value) == "string" then
        local v = value:gsub("^%s+", ""):gsub("%s+$", ""):lower()
        if v == "true" or v == "1" or v == "yes" or v == "on" then
            return true
        end
        if v == "false" or v == "0" or v == "no" or v == "off" then
            return false
        end
    end
    return nil
end

local function configured_state_source(cfg)
    local raw = "exporter"
    if type(cfg) == "table" and type(cfg.state_source) == "string" then
        raw = cfg.state_source:gsub("^%s+", ""):gsub("%s+$", "")
    end
    raw = raw:lower()
    if raw ~= "balatrobot" and raw ~= "exporter" then
        raw = "exporter"
    end
    return raw
end

local function configured_exporter_port(cfg)
    local port = 47830
    if type(cfg) == "table" then
        port = math.floor(finite_number(cfg.exporter_port, 47830, 1, 65535))
    end
    return port
end

local function configured_auto_restart(cfg)
    if type(cfg) == "table" then
        local parsed = normalize_bool_value(cfg.auto_restart)
        if parsed ~= nil then
            return parsed == true
        end
    end
    return false
end

HUD._normalize_bool_value = normalize_bool_value
HUD._configured_state_source = configured_state_source
HUD._configured_exporter_port = configured_exporter_port
HUD._configured_auto_restart = configured_auto_restart

local function maybe_launch_auto_sync()
    if HUD._auto_sync_launched then
        return
    end
    HUD._auto_sync_launched = true
    local ok, err = pcall(function()
        if not is_windows() then
            append_launch_log("auto_sync skip: non-Windows environment")
            return
        end
        HUD.config = nil
        local cfg = load_config()
        if type(cfg) == "table" then
            if cfg.auto_sync_launch == false then
                append_launch_log("auto_sync skip: auto_sync_launch=false")
                return
            end
            if cfg.auto_launch == false then
                append_launch_log("auto_sync skip: auto_launch=false")
                return
            end
        end
        local repo_root = resolve_repo_root(cfg)
        if type(repo_root) ~= "string" or #repo_root == 0 then
            append_launch_log(
                "auto_sync skip: repo root not configured (set BALATRO_FSD_REPO or fsd_hud_config.json repo_dir)"
            )
            return
        end
        local repo_win = normalize_win_dir(repo_root)
        local script_path = repo_win .. "\\" .. HUD.AUTO_SYNC_SCRIPT_REL
        if not is_safe_win_arg(repo_win) or not is_safe_win_arg(script_path) then
            append_launch_log("auto_sync skip: unsafe command characters in repo path")
            return
        end
        if not file_exists(script_path) then
            append_launch_log(
                "auto_sync skip: launcher script not found at repo-relative " .. HUD.AUTO_SYNC_SCRIPT_REL
            )
            return
        end
        HUD._auto_sync_handled = true
        local mod_win = normalize_win_dir(resolve_mod_dir() or "")
        if #mod_win > 0 and not is_safe_win_arg(mod_win) then
            append_launch_log("auto_sync skip: unsafe command characters in HudDir path")
            return
        end
        local state_source = configured_state_source(cfg)
        local exporter_port = configured_exporter_port(cfg)
        local auto_restart = configured_auto_restart(cfg)
        local cmd = string.format(
            'start /b "" powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File %s -RepoRoot %s',
            win_quote(script_path),
            win_quote(repo_win)
        )
        if #mod_win > 0 then
            cmd = cmd .. " -HudDir " .. win_quote(mod_win)
        end
        cmd = cmd .. " -StateSource " .. win_quote(state_source)
        cmd = cmd .. string.format(" -ExporterPort %d", exporter_port)
        if auto_restart then
            cmd = cmd .. " -AutoRestart"
        else
            cmd = cmd .. " -NoAutoRestart"
        end
        append_launch_log("auto_sync launch: " .. cmd)
        if os.execute then
            local rc = os.execute(cmd)
            append_launch_log("auto_sync return=" .. tostring(rc))
        end
    end)
    if not ok then
        append_launch_log("error: auto_sync exception: " .. tostring(err))
    end
end

HUD.maybe_launch_auto_sync = maybe_launch_auto_sync

local function write_launch_vbs_from_config(
    vbs_path,
    cfg,
    mod_win,
    repo_win,
    pythonw,
    ckpt,
    state_source,
    exporter_port,
    auto_restart
)
    local script_path = repo_win .. "\\scripts\\run_balatrobot_agent.py"
    local lock_path = mod_win .. "\\" .. HUD.LOCK_FILE
    local log_path = mod_win .. "\\fsd_agent.log"
    local url = tostring(cfg.url or "http://127.0.0.1:12346")
    local device = tostring(cfg.device or "auto")
    local delay_ms = math.floor(finite_number(cfg.delay_ms, 400, 0, 600000))
    local deck = tostring(cfg.deck or "RED")
    local stake = tostring(cfg.stake or "WHITE")
    local args = {
        '"' .. pythonw .. '"',
        "-u",
        '"' .. script_path .. '"',
        "--checkpoint",
        '"' .. ckpt .. '"',
        "--url",
        '"' .. url .. '"',
        "--device",
        '"' .. device .. '"',
        "--mode",
        "auto",
        "--delay-ms",
        string.format("%d", delay_ms),
        "--deck",
        '"' .. deck .. '"',
        "--stake",
        '"' .. stake .. '"',
        "--hud-dir",
        '"' .. mod_win .. '"',
        "--log-file",
        '"' .. log_path .. '"',
        "--wait-for-server",
        "--exit-on-disconnect",
        "--single-instance-lock",
        '"' .. lock_path .. '"',
        "--state-source",
        state_source,
        "--exporter-port",
        string.format("%d", exporter_port),
    }
    if auto_restart then
        args[#args + 1] = "--auto-restart"
        args[#args + 1] = "--repeat-last-run"
    else
        args[#args + 1] = "--no-auto-restart"
    end
    if cfg.start_paused == true then
        args[#args + 1] = "--start-paused"
    end
    local auto_log_rotate = normalize_bool_value(cfg.auto_log_rotate)
    if auto_log_rotate ~= nil then
        args[#args + 1] = auto_log_rotate and "--auto-log-rotate" or "--no-auto-log-rotate"
    end
    local cmd_line = table.concat(args, " ")
    local function vbs_escape(value)
        return tostring(value or ""):gsub('"', '""')
    end
    local lines = {
        "Option Explicit",
        "Dim shell, env, cmd",
        'Set shell = CreateObject("WScript.Shell")',
        'shell.CurrentDirectory = "' .. vbs_escape(repo_win) .. '"',
        'Set env = shell.Environment("PROCESS")',
        'env("PYTHONPATH") = "' .. vbs_escape(repo_win .. "\\src") .. '"',
        'env("PYTHONUTF8") = "1"',
        'cmd = "' .. vbs_escape(cmd_line) .. '"',
        "shell.Run cmd, 0, False",
    }
    local payload = table.concat(lines, "\r\n") .. "\r\n"
    local fh = io.open(vbs_path, "wb")
    if not fh then
        return false
    end
    local ok_write = pcall(function()
        fh:write(payload)
    end)
    pcall(function()
        fh:close()
    end)
    return ok_write == true
end

local function launch_agent(manual)
    local ok, err = pcall(function()
        if not is_windows() then
            append_launch_log("skip: non-Windows environment")
            return
        end
        if is_agent_active() then
            append_launch_log("skip: agent already active (fresh heartbeat or lock)")
            return
        end
        local cfg = load_config()
        if type(cfg) ~= "table" then
            append_launch_log("skip: fsd_hud_config.json missing or invalid")
            return
        end
        if not manual and cfg.auto_launch == false then
            append_launch_log("skip: auto_launch=false")
            return
        end

        HUD._launching_until_t = get_time_s() + HUD.LAUNCHING_DISPLAY_S
        HUD.state.status = "LAUNCHING..."

        local mod_win = normalize_win_dir(resolve_mod_dir() or "")
        local vbs_path = mod_win .. "\\" .. HUD.VBS_FILE
        if not is_safe_win_arg(mod_win) or not is_safe_win_arg(vbs_path) then
            append_launch_log("error: unsafe command characters in Mods directory path")
            return
        end
        local repo_dir = cfg.repo_dir
        local has_repo_dir = type(repo_dir) == "string" and #repo_dir > 0
        if file_exists(vbs_path) and not has_repo_dir then
            -- Backward-compatible path when launch_agent.vbs exists but config
            -- has no repo_dir to rebuild it from.
            local cmd = "wscript.exe //B //Nologo " .. win_quote(vbs_path)
            append_launch_log(
                string.format("launch(%s) via wscript: %s", manual and "manual" or "auto", cmd)
            )
            if os.execute then
                local rc = os.execute(cmd)
                append_launch_log("wscript return=" .. tostring(rc))
            end
            return
        end
        if not has_repo_dir then
            append_launch_log("error: repo_dir missing and launch_agent.vbs not found")
            return
        end
        local repo_win = normalize_win_dir(repo_dir)
        local pythonw = cfg.pythonw_exe
        if type(pythonw) ~= "string" or #pythonw == 0 then
            pythonw = repo_win .. "\\.venv\\Scripts\\pythonw.exe"
        else
            pythonw = pythonw:gsub("/", "\\")
        end
        local ckpt = cfg.checkpoint
        if type(ckpt) ~= "string" or #ckpt == 0 then
            ckpt = repo_win .. "\\artifacts\\entity_token_v36a_seg6.pt"
        else
            ckpt = ckpt:gsub("/", "\\")
        end
        local script_path = repo_win .. "\\scripts\\run_balatrobot_agent.py"
        local lock_path = mod_win .. "\\" .. HUD.LOCK_FILE
        local log_path = mod_win .. "\\fsd_agent.log"
        local url = tostring(cfg.url or "http://127.0.0.1:12346")
        local device = tostring(cfg.device or "auto")
        local delay_ms = math.floor(finite_number(cfg.delay_ms, 400, 0, 600000))
        local deck = tostring(cfg.deck or "RED")
        local stake = tostring(cfg.stake or "WHITE")
        for _, arg_value in ipairs({
            repo_win,
            pythonw,
            ckpt,
            script_path,
            lock_path,
            log_path,
            url,
            device,
            deck,
            stake,
        }) do
            if not is_safe_win_arg(arg_value) then
                append_launch_log("error: unsafe command characters rejected for launch arguments")
                return
            end
        end

        local state_source = configured_state_source(cfg)
        local exporter_port = configured_exporter_port(cfg)
        local auto_restart = configured_auto_restart(cfg)
        if file_exists(vbs_path) then
            local ok_write, wrote = pcall(
                write_launch_vbs_from_config,
                vbs_path,
                cfg,
                mod_win,
                repo_win,
                pythonw,
                ckpt,
                state_source,
                exporter_port,
                auto_restart
            )
            if ok_write and wrote == true then
                local cmd = "wscript.exe //B //Nologo " .. win_quote(vbs_path)
                append_launch_log(
                    string.format(
                        "launch(%s) via wscript: %s",
                        manual and "manual" or "auto",
                        cmd
                    )
                )
                if os.execute then
                    local rc = os.execute(cmd)
                    append_launch_log("wscript return=" .. tostring(rc))
                end
                return
            end
            append_launch_log("warn: launch_agent.vbs refresh failed; using direct fallback")
        end

        local extra = " --state-source " .. state_source
            .. string.format(" --exporter-port %d", exporter_port)
        if auto_restart then
            extra = extra .. " --auto-restart --repeat-last-run"
        else
            extra = extra .. " --no-auto-restart"
        end
        if cfg.start_paused == true then
            extra = extra .. " --start-paused"
        end

        local cmd = string.format(
            'start "" /b /min %s -u %s'
                .. " --checkpoint %s --url %s --device %s --mode auto --delay-ms %d"
                .. " --deck %s --stake %s --hud-dir %s --log-file %s"
                .. " --wait-for-server --exit-on-disconnect --single-instance-lock %s%s",
            win_quote(pythonw),
            win_quote(script_path),
            win_quote(ckpt),
            win_quote(url),
            win_quote(device),
            math.floor(delay_ms),
            win_quote(deck),
            win_quote(stake),
            win_quote(mod_win),
            win_quote(log_path),
            win_quote(lock_path),
            extra
        )
        append_launch_log(
            string.format("launch(%s) fallback start: %s", manual and "manual" or "auto", cmd)
        )
        if os.execute then
            local rc = os.execute(cmd)
            append_launch_log("fallback return=" .. tostring(rc))
        end
    end)
    if not ok then
        append_launch_log("error: launch_agent exception: " .. tostring(err))
    end
    return ok
end

HUD.launch_agent = launch_agent
HUD._read_json_file = read_json_file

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

-- Windows-safe atomic replace without unlinking destination first.
local function replace_file_atomic(tmp, target)
    local backup = target .. ".bak"
    local max_attempts = 3
    local last_err = nil
    for _ = 1, max_attempts do
        if not file_exists(target) and file_exists(backup) then
            local recovered, rerr = safe_rename(backup, target)
            if not recovered then
                last_err = rerr
            end
        end
        local direct_ok, derr = safe_rename(tmp, target)
        if direct_ok then
            if file_exists(backup) then
                pcall(os.remove, backup)
            end
            return true, nil
        end
        last_err = derr
        if file_exists(target) then
            if file_exists(backup) then
                pcall(os.remove, backup)
            end
            if not file_exists(backup) then
                local moved, merr = safe_rename(target, backup)
                if moved then
                    local placed, perr = safe_rename(tmp, target)
                    if placed then
                        pcall(os.remove, backup)
                        return true, nil
                    end
                    last_err = perr or last_err
                    local restored, rerr = safe_rename(backup, target)
                    if not restored then
                        last_err = rerr or last_err
                    end
                else
                    last_err = merr or last_err
                end
            end
        end
    end
    if file_exists(target) then
        pcall(os.remove, tmp)
    end
    return false, "rename: " .. tostring(last_err)
end
HUD._replace_file_atomic = replace_file_atomic

local function write_control_file()
    local ok = pcall(function()
        local next_seq = finite_number((HUD.control.seq or 0) + 1, 1, 0, 1000000000)
        HUD.control.seq = math.floor(next_seq)
        local ts = math.floor(finite_number(os.time and os.time() or 0, 0, 0, 1000000000000))
        local x_val = finite_number(HUD.ui.x, nil, -10000, 10000)
        local y_val = finite_number(HUD.ui.y, nil, -10000, 10000)
        local x_str = (x_val ~= nil) and tostring(math.floor(x_val)) or "null"
        local y_str = (y_val ~= nil) and tostring(math.floor(y_val)) or "null"
        local pacing = normalize_pacing(HUD.control.pacing) or "normal"
        HUD.control.pacing = pacing
        local payload = string.format(
            '{"paused":%s,"auto_restart":%s,"compact":%s,"hud_x":%s,"hud_y":%s,"pacing":"%s","seq":%d,"updated_at":%d}',
            HUD.control.paused and "true" or "false",
            HUD.control.auto_restart and "true" or "false",
            HUD.ui.compact and "true" or "false",
            x_str,
            y_str,
            pacing,
            HUD.control.seq,
            ts
        )
        local target = file_path(HUD.CONTROL_FILE)
        local tmp = target .. ".tmp"
        local fh = io.open(tmp, "wb")
        if fh then
            fh:write(payload)
            fh:close()
            if os.rename then
                replace_file_atomic(tmp, target)
            end
        else
            local direct = io.open(target, "wb")
            if direct then
                direct:write(payload)
                direct:close()
            end
        end
    end)
    return ok
end
HUD._write_control_file = write_control_file

-- Diegetic in-world card feedback (fully pcall-protected)
local function action_style(kind)
    if kind == "play" then
        return "AI PLAY", { 0.28, 0.68, 1.0, 1.0 } -- BLUE
    elseif kind == "discard" then
        return "AI DISCARD", { 0.96, 0.34, 0.34, 1.0 } -- RED
    elseif kind == "sell" then
        return "AI SELL", { 0.96, 0.34, 0.34, 1.0 } -- RED
    elseif kind == "buy" then
        return "AI BUY", { 0.98, 0.80, 0.24, 1.0 } -- GOLD
    elseif kind == "use" then
        return "AI USE", { 0.98, 0.80, 0.24, 1.0 } -- GOLD
    elseif kind == "pack" then
        return "AI PICK", { 0.98, 0.80, 0.24, 1.0 } -- GOLD
    end
    return nil, { 0.72, 0.82, 0.95, 1.0 }
end

local function resolve_card_area(area_name)
    if not G then
        return nil
    end
    if area_name == "hand" then
        return G.hand
    elseif area_name == "jokers" then
        return G.jokers
    elseif area_name == "consumables" then
        return G.consumeables
    elseif area_name == "shop" then
        return G.shop_jokers or G.shop_vouchers or G.shop_booster
    elseif area_name == "pack" then
        return G.pack_cards
    end
    return nil
end

local function trigger_diegetic_feedback(kind, area_name, indices)
    pcall(function()
        if not indices or #indices == 0 then
            return
        end
        local tag, col = action_style(kind)
        if not tag then
            return
        end
        HUD.highlight.until_t = get_time_s() + HUD.CARD_HIGHLIGHT_S
        HUD.highlight.area = area_name
        HUD.highlight.indices = indices
        HUD.highlight.kind = kind

        local area = resolve_card_area(area_name)
        if not (area and area.cards) then
            return
        end
        local first_card = nil
        for _, idx0 in ipairs(indices) do
            local card = area.cards[idx0 + 1]
            if card then
                if not first_card then
                    first_card = card
                end
                pcall(function()
                    if type(card.juice_up) == "function" then
                        card:juice_up(0.25, 0.25)
                    end
                end)
            end
        end
        if first_card and type(card_eval_status_text) == "function" then
            pcall(function()
                card_eval_status_text(first_card, "extra", nil, nil, nil, {
                    message = tag,
                    colour = col,
                })
            end)
        end
    end)
end

local function poll_state_file()
    local now = get_time_s()
    if HUD._last_poll_t >= 0 and (now - HUD._last_poll_t) < HUD.POLL_INTERVAL_S then
        return
    end
    HUD._last_poll_t = now

    local ok = pcall(function()
        local state_path = file_path(HUD.STATE_FILE)
        local sig = file_signature(state_path, HUD.STATE_FILE)
        local parsed = nil
        if sig ~= nil
            and HUD._state_file_sig == sig
            and type(HUD._state_parsed_cache) == "table"
        then
            parsed = HUD._state_parsed_cache
        else
            parsed = read_json_file(HUD.STATE_FILE)
            if type(parsed) == "table" then
                HUD._state_file_sig = sig
                HUD._state_parsed_cache = parsed
            else
                HUD._state_file_sig = nil
                HUD._state_parsed_cache = nil
            end
        end
        if type(parsed) ~= "table" then
            if now < (HUD._launching_until_t or 0) then
                HUD.state.status = "LAUNCHING..."
            end
            -- Keep last valid HUD state on missing/malformed/corrupt JSON.
            return
        end
        local status = tostring(parsed.status or "DISCONNECTED")
        local updated_at = finite_number(parsed.updated_at, 0, 0, 1000000000000)
        local wall_now = os.time and os.time() or 0
        if updated_at <= 0 or (wall_now > 0 and (wall_now - updated_at) > HUD.STALE_TIMEOUT_S) then
            status = "DISCONNECTED"
        end
        if status == "DISCONNECTED" and now < (HUD._launching_until_t or 0) then
            status = "LAUNCHING..."
        end
        local new_step = math.floor(finite_number(parsed.step, 0, 0, 1000000000))
        HUD.state.status = status
        HUD.state.step = new_step
        HUD.state.p_win = finite_number(parsed.p_win, nil, 0, 1)
        HUD.state.last_action = tostring(parsed.last_action or "-")
        HUD.state.action_kind = tostring(parsed.action_kind or "other")
        HUD.state.action_label = tostring(parsed.action_label or parsed.last_action or "-")
        HUD.state.target_area = tostring(parsed.target_area or "none")
        HUD.state.target_indices = type(parsed.target_indices) == "table" and parsed.target_indices or {}
        HUD.state.top_candidates = type(parsed.top_candidates) == "table" and parsed.top_candidates or {}
        HUD.state.recent_actions = type(parsed.recent_actions) == "table" and parsed.recent_actions or {}
        HUD.state.phase = tostring(parsed.phase or "-")
        HUD.state.ante = finite_number(parsed.ante, HUD.state.ante, 1, 1000)
        HUD.state.round = finite_number(parsed.round, HUD.state.round, 0, 10000)
        HUD.state.wins = math.floor(finite_number(parsed.wins, 0, 0, 1000000000))
        HUD.state.losses = math.floor(finite_number(parsed.losses, 0, 0, 1000000000))
        HUD.state.inference_ms = finite_number(parsed.inference_ms, 0, 0, 10000000)
        HUD.state.updated_at = updated_at
        if type(parsed.auto_restart) == "boolean" then
            HUD.state.auto_restart = parsed.auto_restart
        end
        if type(parsed.paused) == "boolean" then
            HUD.state.paused = parsed.paused
        end
        HUD.state.review_status = normalize_review_status(parsed.review_status)

        if HUD._last_seen_step < 0 then
            HUD._last_seen_step = new_step
        elseif new_step > HUD._last_seen_step then
            HUD._last_seen_step = new_step
            trigger_diegetic_feedback(
                HUD.state.action_kind,
                HUD.state.target_area,
                HUD.state.target_indices
            )
        end
    end)
    if not ok then
        HUD.state.status = "DISCONNECTED"
    end
end
HUD._poll_state_file = poll_state_file

local function normalize_update_text(value, max_len)
    local s = tostring(value or "")
    s = s:gsub("%s+", " ")
    s = s:gsub("^%s+", ""):gsub("%s+$", "")
    if #s > max_len then
        s = s:sub(1, math.max(1, max_len - 3)) .. "..."
    end
    return s
end

local function clear_update_line()
    HUD.update.phase = "idle"
    HUD.update.message = ""
    HUD.update.notice = ""
    HUD.update.restart_required = false
    HUD.update.line = nil
    HUD.update.color = "info"
end

local function apply_update_status(parsed)
    if type(parsed) ~= "table" then
        clear_update_line()
        return
    end
    local wall_now = 0
    pcall(function()
        wall_now = os.time and os.time() or 0
    end)
    local updated_at = finite_number(parsed.updated_at, 0, 0, 1000000000000)
    local phase = normalize_update_text(parsed.phase or "idle", 24):lower()
    local message = normalize_update_text(parsed.message or "", HUD.UPDATE_STATUS_MAX_LEN)
    local notice = normalize_update_text(parsed.notice or "", HUD.UPDATE_STATUS_MAX_LEN)
    local restart_required = normalize_bool_value(parsed.restart_required) == true
    local seq = math.floor(finite_number(parsed.seq, 0, 0, 1000000000))
    local line = nil
    local color = "info"
    local ttl = HUD.UPDATE_STATUS_TTL_S
    if restart_required and (notice ~= "" or message ~= "") then
        line = notice ~= "" and notice or message
        color = "restart"
        ttl = HUD.UPDATE_RESTART_TTL_S
    elseif phase == "updated" then
        line = message ~= "" and message or "Update complete"
        color = "ok"
    elseif phase == "error" then
        line = message ~= "" and message or "Update failed"
        color = "error"
    elseif phase == "checking" or phase == "downloading" or phase == "verifying"
        or phase == "building" or phase == "copying" then
        line = message ~= "" and message or ("Updating (" .. phase .. ")")
        color = "busy"
    end
    if line ~= nil then
        if updated_at <= 0 then
            line = nil
            color = "info"
        elseif wall_now > 0 then
            local age = wall_now - updated_at
            if age < 0 then
                age = 0
            end
            if age > ttl then
                line = nil
                color = "info"
            end
        end
    end
    HUD.update.phase = phase
    HUD.update.message = message
    HUD.update.notice = notice
    HUD.update.restart_required = restart_required
    HUD.update.seq = seq
    HUD.update.updated_at = updated_at
    HUD.update.line = line
    HUD.update.color = color
    if line ~= nil and seq ~= HUD._update_logged_seq then
        HUD._update_logged_seq = seq
        append_launch_log(string.format("update[%d] %s: %s", seq, phase, line))
    end
end

local function poll_update_status()
    local now = get_time_s()
    if HUD._update_last_poll_t >= 0 and (now - HUD._update_last_poll_t) < HUD.POLL_INTERVAL_S then
        return
    end
    HUD._update_last_poll_t = now
    local ok = pcall(function()
        local path = file_path(HUD.UPDATE_STATUS_FILE)
        local sig = file_signature(path, HUD.UPDATE_STATUS_FILE)
        if sig == nil then
            HUD._update_status_sig = nil
            HUD._update_status_cache = nil
            clear_update_line()
            return
        end
        local parsed = nil
        if HUD._update_status_sig == sig and type(HUD._update_status_cache) == "table" then
            parsed = HUD._update_status_cache
        else
            parsed = read_json_file(HUD.UPDATE_STATUS_FILE)
            if type(parsed) == "table" then
                HUD._update_status_sig = sig
                HUD._update_status_cache = parsed
            else
                HUD._update_status_sig = nil
                HUD._update_status_cache = nil
            end
        end
        if type(parsed) == "table" then
            apply_update_status(parsed)
        end
    end)
    if not ok then
        clear_update_line()
    end
end

HUD._poll_update_status = poll_update_status
HUD._update_status_line = function()
    return HUD.update and HUD.update.line or nil
end
HUD._clear_update_line = clear_update_line

local function maybe_auto_launch(dt)
    pcall(function()
        if HUD._auto_launched then
            return
        end
        HUD._update_elapsed_s = (HUD._update_elapsed_s or 0) + (tonumber(dt) or 0)
        if HUD._update_elapsed_s < HUD.AUTO_LAUNCH_DELAY_S then
            return
        end
        poll_state_file()
        HUD.config = nil
        local cfg = load_config()
        if type(cfg) ~= "table" then
            return
        end
        if cfg.auto_launch == false then
            HUD._auto_launched = true
            append_launch_log("auto_launch skipped: auto_launch=false")
            return
        end
        if HUD._auto_sync_handled and cfg.auto_sync_launch ~= false then
            HUD._auto_launched = true
            append_launch_log("auto_launch delegated to sync_and_launch_live.ps1")
            return
        end
        if HUD.state.status == "DISCONNECTED" and not is_agent_active() then
            HUD._auto_launched = true
            append_launch_log(
                string.format("auto_launch triggered at t=%.2fs", HUD._update_elapsed_s)
            )
            HUD.state.status = "LAUNCHING..."
            launch_agent(false)
        else
            HUD._auto_launched = true
            append_launch_log("auto_launch skipped: already active")
        end
    end)
end

local function text_width(font, s)
    local str = tostring(s or "")
    local w = nil
    pcall(function()
        if font and type(font.getWidth) == "function" then
            w = font:getWidth(str)
        end
    end)
    if type(w) == "number" and w > 0 then
        return w
    end
    return #str * 8
end

local function text_height(font)
    local h = nil
    pcall(function()
        if font and type(font.getHeight) == "function" then
            h = font:getHeight()
        end
    end)
    if type(h) == "number" and h > 0 then
        return h
    end
    return 15
end

local function truncate(s, max_len)
    s = tostring(s or "-")
    if #s <= max_len then
        return s
    end
    return s:sub(1, max_len - 3) .. "..."
end

local function win_bar_color(p_win)
    if type(p_win) ~= "number" then
        return 0.45, 0.52, 0.62
    end
    if p_win >= 0.65 then
        return 0.25, 0.86, 0.50 -- emerald
    elseif p_win >= 0.35 then
        return 0.96, 0.76, 0.24 -- amber
    end
    return 0.94, 0.34, 0.34 -- crimson
end

local function status_color(status)
    if status == "RUNNING" then
        return 0.24, 0.84, 0.48
    elseif status == "PAUSED" then
        return 0.96, 0.76, 0.22
    elseif status == "AUTO_OFF" or status == "AUTO:OFF" then
        return 0.96, 0.56, 0.20
    elseif status == "IDLE" or status == "WAITING" then
        return 0.34, 0.78, 0.98
    elseif status == "LAUNCHING..." then
        return 0.34, 0.78, 0.98
    end
    return 0.92, 0.32, 0.32
end

local function draw_hud()
    pcall(function()
        if not (love and love.graphics) then
            return
        end
        load_ui_prefs()

        local lg = love.graphics
        local sw, sh = lg.getDimensions()
        local r, g, b, a = lg.getColor()
        local prev_font = lg.getFont()
        local lh = text_height(prev_font) + 4
        local pad_x = 12
        local pad_y = 9

        local status = tostring(HUD.state.status or "DISCONNECTED")
        if HUD.control.paused and status == "RUNNING" then
            status = "PAUSED"
        end
        local sr, sg, sb = status_color(status)
        local p_win = HUD.state.p_win
        local pwin_str = (type(p_win) == "number") and string.format("%.0f%%", p_win * 100.0) or "--"
        local auto_flag = (HUD.control.auto_restart or HUD.state.auto_restart) and "ON" or "OFF"
        local wl_str = string.format("W%d/L%d", tonumber(HUD.state.wins) or 0, tonumber(HUD.state.losses) or 0)
        local act_label = truncate(HUD.state.action_label or HUD.state.last_action, 32)
        local infer_str = string.format("%.0fms", tonumber(HUD.state.inference_ms) or 0)
        local pacing = normalize_pacing(HUD.control.pacing) or "normal"
        local pacing_str = "Pacing " .. (pacing == "turbo" and "Turbo" or "Normal")
        local review_label = review_status_label(HUD.state.review_status)
        local update_line = (HUD.update and HUD.update.line) or nil
        if type(update_line) ~= "string" or #update_line == 0 then
            update_line = nil
        end
        local compact_txt = string.format(
            "%s  |  %s  |  %s  |  %s",
            status,
            pwin_str,
            pacing_str,
            truncate(act_label, 24)
        )
        if review_label then
            compact_txt = compact_txt .. "  |  " .. review_label
        end
        if update_line then
            compact_txt = compact_txt .. "  |  " .. truncate(update_line, HUD.UPDATE_STATUS_MAX_LEN)
        end
        local meta_line = string.format(
            "%s  ·  A%d R%d  ·  %s  ·  Auto:%s  ·  %s",
            wl_str,
            tonumber(HUD.state.ante) or 1,
            tonumber(HUD.state.round) or 0,
            infer_str,
            auto_flag,
            pacing_str
        )
        if review_label then
            meta_line = meta_line .. "  ·  " .. review_label
        end

        local w, h
        if HUD.ui.compact then
            local pill_w = text_width(prev_font, compact_txt) + pad_x * 2 + 12
            w = math.min(math.max(220, pill_w), math.max(220, sw - 20))
            h = lh + pad_y * 2
        else
            local cand_parts = {}
            for i = 1, math.min(2, #(HUD.state.top_candidates or {})) do
                local c = HUD.state.top_candidates[i]
                if type(c) == "table" and c.label then
                    cand_parts[#cand_parts + 1] = string.format(
                        "%s %.0f%%",
                        truncate(c.label, 18),
                        (tonumber(c.prob) or 0) * 100.0
                    )
                end
            end
            local cand_line = (#cand_parts > 0) and ("Top: " .. table.concat(cand_parts, "  ·  ")) or "Top: -"
            local footer_line = "[F7] Mini  [F8] Pause  [F9] Auto  [F10] Run"
            local act_line = "Now: " .. act_label
            local header_w = text_width(prev_font, status) + 28 + text_width(prev_font, "Win " .. pwin_str) + 18

            local max_w = math.max(
                header_w,
                text_width(prev_font, act_line),
                text_width(prev_font, cand_line),
                text_width(prev_font, meta_line),
                text_width(prev_font, update_line or ""),
                text_width(prev_font, footer_line)
            )

            w = math.min(math.max(300, max_w + pad_x * 2 + 8), math.max(300, sw - 20))
            -- Minimal panel: header + bar + act + cand + meta + update + footer
            -- (no recent-action ghost/residue feed).
            h = pad_y * 2 + lh + 10 + lh + lh + lh + lh + 10
                + (update_line and (lh + 2) or 0)
        end

        if type(HUD.ui.x) ~= "number" then
            HUD.ui.x = math.max(10, sw - w - 14)
        end
        if type(HUD.ui.y) ~= "number" then
            HUD.ui.y = 12
        end
        local x = math.min(math.max(6, HUD.ui.x), math.max(6, sw - w - 6))
        local y = math.min(math.max(6, HUD.ui.y), math.max(6, sh - h - 6))
        HUD.ui.x = x
        HUD.ui.y = y
        HUD.ui.w = w
        HUD.ui.h = h
        HUD.ui.header_h = lh + pad_y

        -- Drop shadow
        lg.setColor(0.0, 0.0, 0.0, 0.42)
        lg.rectangle("fill", x + 3, y + 4, w, h, 10, 10)

        -- Balatro-native slate-navy card body + 2px rounded border
        lg.setColor(0.10, 0.13, 0.19, 0.90)
        lg.rectangle("fill", x, y, w, h, 10, 10)
        lg.setColor(0.34, 0.48, 0.66, 0.85)
        lg.setLineWidth(2.0)
        lg.rectangle("line", x, y, w, h, 10, 10)

        if HUD.ui.compact then
            -- Slim single-line pill: status dot + status + Win% + Pacing + current action
            lg.setColor(sr, sg, sb, 1.0)
            lg.circle("fill", x + pad_x + 4, y + h * 0.5, 4.5)
            lg.setColor(0.95, 0.97, 1.0, 1.0)
            lg.print(compact_txt, x + pad_x + 14, y + pad_y)
        else
            local cy = y + pad_y
            -- Header status pill
            local pill_w = text_width(prev_font, status) + 18
            local pill_h = lh
            lg.setColor(sr, sg, sb, 0.24)
            lg.rectangle("fill", x + pad_x, cy - 1, pill_w, pill_h, 6, 6)
            lg.setColor(sr, sg, sb, 0.95)
            lg.setLineWidth(1.2)
            lg.rectangle("line", x + pad_x, cy - 1, pill_w, pill_h, 6, 6)
            lg.print(status, x + pad_x + 9, cy)

            local win_txt = "Win " .. pwin_str
            local wr, wg, wb = win_bar_color(p_win)
            lg.setColor(wr, wg, wb, 1.0)
            lg.print(win_txt, x + w - text_width(prev_font, win_txt) - pad_x, cy)
            cy = cy + lh + 2

            -- Win% progress bar
            local bar_w = w - pad_x * 2
            local bar_h = 6
            lg.setColor(0.18, 0.23, 0.31, 0.95)
            lg.rectangle("fill", x + pad_x, cy, bar_w, bar_h, 3, 3)
            if type(p_win) == "number" then
                local frac = math.max(0, math.min(1, p_win))
                lg.setColor(wr, wg, wb, 0.95)
                lg.rectangle("fill", x + pad_x, cy, bar_w * frac, bar_h, 3, 3)
            end
            cy = cy + bar_h + 6

            -- Current action
            lg.setColor(0.96, 0.98, 1.0, 1.0)
            lg.print("Now: " .. act_label, x + pad_x, cy)
            cy = cy + lh

            -- Top-2 candidates
            local cand_parts = {}
            for i = 1, math.min(2, #(HUD.state.top_candidates or {})) do
                local c = HUD.state.top_candidates[i]
                if type(c) == "table" and c.label then
                    cand_parts[#cand_parts + 1] = string.format(
                        "%s %.0f%%",
                        truncate(c.label, 18),
                        (tonumber(c.prob) or 0) * 100.0
                    )
                end
            end
            local cand_line = (#cand_parts > 0) and ("Top: " .. table.concat(cand_parts, "  ·  ")) or "Top: -"
            lg.setColor(0.74, 0.85, 0.98, 0.95)
            lg.print(cand_line, x + pad_x, cy)
            cy = cy + lh

            -- Meta line (includes Pacing Normal/Turbo and minimal review_status)
            lg.setColor(0.78, 0.84, 0.92, 0.88)
            lg.print(meta_line, x + pad_x, cy + 2)
            cy = cy + lh + 2

            -- Single-line update / restart notice (no scrolling feed)
            if update_line then
                local ur, ug, ub = 0.34, 0.78, 0.98
                local ucolor = HUD.update and HUD.update.color or "info"
                if ucolor == "ok" then
                    ur, ug, ub = 0.24, 0.84, 0.48
                elseif ucolor == "restart" then
                    ur, ug, ub = 0.96, 0.76, 0.22
                elseif ucolor == "error" then
                    ur, ug, ub = 0.94, 0.34, 0.34
                end
                lg.setColor(ur, ug, ub, 0.95)
                lg.print(update_line, x + pad_x, cy + 2)
                cy = cy + lh + 2
            end

            -- Footer hint
            lg.setColor(0.60, 0.68, 0.78, 0.86)
            lg.print("[F7] Mini  [F8] Pause  [F9] Auto  [F10] Run", x + pad_x, cy)
        end

        if prev_font then
            lg.setFont(prev_font)
        end
        lg.setColor(r, g, b, a)
    end)
end

local function handle_keypressed(key)
    pcall(function()
        if key == "f6" then
            if not HUD.ui.prefs_loaded then
                load_ui_prefs()
            end
            local cur = normalize_pacing(HUD.control.pacing) or "normal"
            HUD.control.pacing = (cur == "turbo") and "normal" or "turbo"
            write_control_file()
        elseif key == "f7" then
            HUD.ui.compact = not HUD.ui.compact
            HUD.control.compact = HUD.ui.compact
            write_control_file()
        elseif key == "f8" then
            HUD.control.paused = not HUD.control.paused
            HUD.state.paused = HUD.control.paused
            write_control_file()
        elseif key == "f9" then
            local cur = HUD.control.auto_restart
            if type(HUD.state.auto_restart) == "boolean" then
                cur = HUD.state.auto_restart
            end
            HUD.control.auto_restart = not cur
            HUD.state.auto_restart = HUD.control.auto_restart
            write_control_file()
        elseif key == "f10" then
            HUD.config = nil
            launch_agent(true)
        end
    end)
end

local function handle_mousepressed(mx, my, button)
    local consumed = false
    pcall(function()
        if button ~= 1 then
            return
        end
        if type(HUD.ui.x) ~= "number" or type(HUD.ui.y) ~= "number" then
            return
        end
        local drag_h = HUD.ui.compact and HUD.ui.h or HUD.ui.header_h
        if mx >= HUD.ui.x and mx <= (HUD.ui.x + HUD.ui.w) and my >= HUD.ui.y and my <= (HUD.ui.y + drag_h) then
            HUD.ui.dragging = true
            HUD.ui.drag_dx = mx - HUD.ui.x
            HUD.ui.drag_dy = my - HUD.ui.y
            consumed = true
        end
    end)
    return consumed
end

local function handle_mousemoved(mx, my)
    pcall(function()
        if not HUD.ui.dragging then
            return
        end
        HUD.ui.x = mx - HUD.ui.drag_dx
        HUD.ui.y = my - HUD.ui.drag_dy
    end)
end

local function handle_mousereleased(_mx, _my, button)
    pcall(function()
        if button == 1 and HUD.ui.dragging then
            HUD.ui.dragging = false
            HUD.control.hud_x = HUD.ui.x
            HUD.control.hud_y = HUD.ui.y
            write_control_file()
        end
    end)
end

-- Chain love callbacks safely without clobbering balatrobot or SMODS.
local function install_hooks()
    if HUD._hooks_installed then
        return
    end
    HUD._hooks_installed = true
    pcall(function()
        if not love then
            return
        end
        local prev_update = love.update
        love.update = function(dt, ...)
            poll_state_file()
            poll_update_status()
            maybe_auto_launch(dt)
            if prev_update then
                return prev_update(dt, ...)
            end
        end

        local prev_draw = love.draw
        love.draw = function(...)
            if prev_draw then
                pcall(prev_draw, ...)
            end
            draw_hud()
        end

        local prev_keypressed = love.keypressed
        love.keypressed = function(key, ...)
            handle_keypressed(key)
            if prev_keypressed then
                return prev_keypressed(key, ...)
            end
        end

        local prev_mousepressed = love.mousepressed
        love.mousepressed = function(mx, my, button, ...)
            if handle_mousepressed(mx, my, button) then
                return
            end
            if prev_mousepressed then
                return prev_mousepressed(mx, my, button, ...)
            end
        end

        local prev_mousemoved = love.mousemoved
        love.mousemoved = function(mx, my, ...)
            handle_mousemoved(mx, my)
            if prev_mousemoved then
                return prev_mousemoved(mx, my, ...)
            end
        end

        local prev_mousereleased = love.mousereleased
        love.mousereleased = function(mx, my, button, ...)
            handle_mousereleased(mx, my, button)
            if prev_mousereleased then
                return prev_mousereleased(mx, my, button, ...)
            end
        end
    end)
end

pcall(resolve_mod_dir)
install_hooks()
pcall(maybe_launch_auto_sync)
