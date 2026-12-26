-- BalatroFSD_HUD: Lightweight, crash-safe Steamodded companion overlay
-- Works alongside coder/balatrobot with zero RPC/hook conflict.
-- Controls:
--   F8 : Toggle AI pause/resume (writes fsd_hud_control.json)
--   F9 : Toggle Auto-Restart ON/OFF (writes fsd_hud_control.json)

BalatroFSD_HUD = BalatroFSD_HUD or {}
local HUD = BalatroFSD_HUD

HUD.STATE_FILE = "fsd_hud_state.json"
HUD.CONTROL_FILE = "fsd_hud_control.json"
HUD.POLL_INTERVAL_S = 0.25
HUD.STALE_TIMEOUT_S = 10.0

HUD.state = HUD.state or {
    status = "DISCONNECTED",
    p_win = nil,
    last_action = "-",
    phase = "-",
    ante = 1,
    round = 0,
    wins = 0,
    losses = 0,
    auto_restart = false,
    paused = false,
    inference_ms = 0,
    updated_at = 0,
}

HUD.control = HUD.control or {
    paused = false,
    auto_restart = false,
    seq = 0,
}

HUD._last_poll_t = -1
HUD._mod_dir = nil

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

-- Minimal, safe JSON parser for flat HUD state objects (no external deps).
local function parse_json_flat(text)
    if type(text) ~= "string" or #text == 0 then
        return nil
    end
    -- Prefer built-in json module if available in runtime
    local ok_mod, mod = pcall(function() return json end)
    if ok_mod and mod and type(mod.decode) == "function" then
        local ok_dec, decoded = pcall(mod.decode, text)
        if ok_dec and type(decoded) == "table" then
            return decoded
        end
    end
    local out = {}
    -- Match "key": "string"
    for k, v in text:gmatch('"([%w_]+)"%s*:%s*"([^"]*)"') do
        out[k] = v
    end
    -- Match "key": number / bool / null
    for k, raw in text:gmatch('"([%w_]+)"%s*:%s*([%-0-9%.eE]+)') do
        local num = tonumber(raw)
        if num ~= nil then
            out[k] = num
        end
    end
    for k, b in text:gmatch('"([%w_]+)"%s*:%s*(true)') do
        out[k] = true
    end
    for k, b in text:gmatch('"([%w_]+)"%s*:%s*(false)') do
        out[k] = false
    end
    for k in text:gmatch('"([%w_]+)"%s*:%s*null') do
        out[k] = nil
    end
    return out
end

local function write_control_file()
    local ok = pcall(function()
        HUD.control.seq = (HUD.control.seq or 0) + 1
        local ts = os.time and os.time() or 0
        local payload = string.format(
            '{"paused":%s,"auto_restart":%s,"seq":%d,"updated_at":%d}',
            HUD.control.paused and "true" or "false",
            HUD.control.auto_restart and "true" or "false",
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
                local renamed = os.rename(tmp, target)
                if not renamed then
                    pcall(os.remove, target)
                    os.rename(tmp, target)
                end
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

local function poll_state_file()
    local now = 0
    local ok_t, t_val = pcall(function()
        return love and love.timer and love.timer.getTime and love.timer.getTime() or os.time()
    end)
    if ok_t and type(t_val) == "number" then
        now = t_val
    end
    if HUD._last_poll_t >= 0 and (now - HUD._last_poll_t) < HUD.POLL_INTERVAL_S then
        return
    end
    HUD._last_poll_t = now

    local ok = pcall(function()
        local fh = io.open(file_path(HUD.STATE_FILE), "rb")
        if not fh then
            HUD.state.status = "DISCONNECTED"
            return
        end
        local content = fh:read("*a")
        fh:close()
        local parsed = parse_json_flat(content)
        if type(parsed) ~= "table" then
            HUD.state.status = "DISCONNECTED"
            return
        end
        local status = tostring(parsed.status or "DISCONNECTED")
        local updated_at = tonumber(parsed.updated_at) or 0
        local wall_now = os.time and os.time() or 0
        if updated_at > 0 and wall_now > 0 and (wall_now - updated_at) > HUD.STALE_TIMEOUT_S then
            status = "DISCONNECTED"
        end
        HUD.state.status = status
        HUD.state.p_win = tonumber(parsed.p_win)
        HUD.state.last_action = tostring(parsed.last_action or "-")
        HUD.state.phase = tostring(parsed.phase or "-")
        HUD.state.ante = tonumber(parsed.ante) or HUD.state.ante
        HUD.state.round = tonumber(parsed.round) or HUD.state.round
        HUD.state.wins = tonumber(parsed.wins) or 0
        HUD.state.losses = tonumber(parsed.losses) or 0
        HUD.state.inference_ms = tonumber(parsed.inference_ms) or 0
        HUD.state.updated_at = updated_at
        if type(parsed.auto_restart) == "boolean" then
            HUD.state.auto_restart = parsed.auto_restart
        end
        if type(parsed.paused) == "boolean" then
            HUD.state.paused = parsed.paused
        end
    end)
    if not ok then
        HUD.state.status = "DISCONNECTED"
    end
end

local function truncate(s, max_len)
    s = tostring(s or "-")
    if #s <= max_len then
        return s
    end
    return s:sub(1, max_len - 3) .. "..."
end

local function draw_hud()
    pcall(function()
        if not (love and love.graphics) then
            return
        end
        poll_state_file()

        local lg = love.graphics
        local sw, sh = lg.getDimensions()
        local w, h = 270, 108
        local x = math.max(10, sw - w - 12)
        local y = 12

        local r, g, b, a = lg.getColor()
        local prev_font = lg.getFont()

        -- Semi-transparent background panel
        lg.setColor(0.06, 0.08, 0.11, 0.78)
        lg.rectangle("fill", x, y, w, h, 8, 8)
        lg.setColor(0.28, 0.42, 0.56, 0.65)
        lg.setLineWidth(1.5)
        lg.rectangle("line", x, y, w, h, 8, 8)

        local status = tostring(HUD.state.status or "DISCONNECTED")
        if HUD.control.paused and status == "RUNNING" then
            status = "PAUSED"
        end
        local sr, sg, sb = 0.92, 0.34, 0.34 -- DISCONNECTED red
        if status == "RUNNING" then
            sr, sg, sb = 0.30, 0.90, 0.52 -- green
        elseif status == "PAUSED" then
            sr, sg, sb = 0.98, 0.80, 0.25 -- yellow
        end

        local pwin_str = "--"
        if type(HUD.state.p_win) == "number" then
            pwin_str = string.format("%.1f%%", HUD.state.p_win * 100.0)
        end
        local infer_str = string.format("%.0fms", tonumber(HUD.state.inference_ms) or 0)
        local auto_flag = (HUD.control.auto_restart or HUD.state.auto_restart) and "ON" or "OFF"
        local wl_str = string.format("W:%d  L:%d", tonumber(HUD.state.wins) or 0, tonumber(HUD.state.losses) or 0)
        local act_str = truncate(HUD.state.last_action, 26)

        -- Header line
        lg.setColor(sr, sg, sb, 1.0)
        lg.print("FSD AI: " .. status, x + 10, y + 8)
        lg.setColor(0.82, 0.88, 0.95, 0.95)
        lg.print("Auto:" .. auto_flag, x + w - 74, y + 8)

        -- p_win + latency
        lg.setColor(0.95, 0.97, 1.0, 1.0)
        lg.print(string.format("p_win: %s   lat: %s", pwin_str, infer_str), x + 10, y + 28)

        -- Last action
        lg.setColor(0.76, 0.88, 1.0, 0.95)
        lg.print("Act: " .. act_str, x + 10, y + 48)

        -- Session W/L + Ante/Round
        lg.setColor(0.90, 0.92, 0.95, 0.92)
        lg.print(
            string.format("%s   A%d R%d", wl_str, tonumber(HUD.state.ante) or 1, tonumber(HUD.state.round) or 0),
            x + 10,
            y + 68
        )

        -- Hotkey hint
        lg.setColor(0.62, 0.70, 0.78, 0.85)
        lg.print("[F8] Pause/Resume   [F9] Auto-Restart", x + 10, y + 86)

        if prev_font then
            lg.setFont(prev_font)
        end
        lg.setColor(r, g, b, a)
    end)
end

local function handle_keypressed(key)
    pcall(function()
        if key == "f8" then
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
        end
    end)
end

-- Chain love.draw and love.keypressed safely without clobbering balatrobot or SMODS.
local function install_hooks()
    if HUD._hooks_installed then
        return
    end
    HUD._hooks_installed = true
    pcall(function()
        if not love then
            return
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
    end)
end

pcall(resolve_mod_dir)
install_hooks()
