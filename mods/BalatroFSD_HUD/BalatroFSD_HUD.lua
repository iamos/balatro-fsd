-- BalatroFSD_HUD: Lightweight, crash-safe Steamodded companion overlay
-- Works alongside coder/balatrobot with zero RPC/hook conflict.
-- Controls:
--   F8  : Toggle AI pause/resume (writes fsd_hud_control.json)
--   F9  : Toggle Auto-Restart ON/OFF (writes fsd_hud_control.json)
--   F10 : Launch Zero-Shell background agent (Windows only, duplicate-guarded)

BalatroFSD_HUD = BalatroFSD_HUD or {}
local HUD = BalatroFSD_HUD

HUD.STATE_FILE = "fsd_hud_state.json"
HUD.CONTROL_FILE = "fsd_hud_control.json"
HUD.CONFIG_FILE = "fsd_hud_config.json"
HUD.LOCK_FILE = "fsd_agent.lock"
HUD.VBS_FILE = "launch_agent.vbs"
HUD.LAUNCH_LOG_FILE = "fsd_hud_launch.log"
HUD.POLL_INTERVAL_S = 0.25
HUD.STALE_TIMEOUT_S = 10.0
HUD.HEARTBEAT_FRESH_S = 12.0
HUD.LOCK_FRESH_S = 8.0
HUD.AUTO_LAUNCH_DELAY_S = 1.5
HUD.LAUNCHING_DISPLAY_S = 8.0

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

HUD.config = HUD.config or nil
HUD._last_poll_t = -1
HUD._init_t = nil
HUD._auto_launched = false
HUD._launching_until_t = 0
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

-- Minimal, safe JSON parser for flat HUD state/config objects (no external deps).
local function parse_json_flat(text)
    if type(text) ~= "string" or #text == 0 then
        return nil
    end
    local ok_mod, mod = pcall(function() return json end)
    if ok_mod and mod and type(mod.decode) == "function" then
        local ok_dec, decoded = pcall(mod.decode, text)
        if ok_dec and type(decoded) == "table" then
            return decoded
        end
    end
    local out = {}
    -- Match "key": "string" (handles escaped backslashes, quotes, slashes, \r, \n, \t, \b, \f)
    local i = 1
    while i <= #text do
        local ks, ke, key = text:find('"([%w_]+)"%s*:%s*"', i)
        if not ks then
            break
        end
        local j = ke + 1
        local buf = {}
        while j <= #text do
            local ch = text:sub(j, j)
            if ch == "\\" and j < #text then
                local nxt = text:sub(j + 1, j + 1)
                if nxt == "\\" or nxt == '"' or nxt == "/" then
                    buf[#buf + 1] = nxt
                elseif nxt == "n" then
                    buf[#buf + 1] = "\n"
                elseif nxt == "r" then
                    buf[#buf + 1] = "\r"
                elseif nxt == "t" then
                    buf[#buf + 1] = "\t"
                elseif nxt == "b" then
                    buf[#buf + 1] = "\b"
                elseif nxt == "f" then
                    buf[#buf + 1] = "\f"
                else
                    buf[#buf + 1] = nxt
                end
                j = j + 2
            elseif ch == '"' then
                break
            else
                buf[#buf + 1] = ch
                j = j + 1
            end
        end
        out[key] = table.concat(buf)
        i = j + 1
    end
    -- Match "key": number / bool / null (only if not already matched as a string)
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
    return out
end

local function read_json_file(name)
    local result = nil
    pcall(function()
        local fh = io.open(file_path(name), "rb")
        if not fh then
            return
        end
        local content = fh:read("*a")
        fh:close()
        local parsed = parse_json_flat(content)
        if type(parsed) == "table" then
            result = parsed
        end
    end)
    return result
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

local function is_agent_active()
    local wall_now = 0
    pcall(function()
        wall_now = os.time and os.time() or 0
    end)
    -- 1. Check fresh HUD heartbeat
    if HUD.state and HUD.state.status and HUD.state.status ~= "DISCONNECTED" then
        local upd = tonumber(HUD.state.updated_at) or 0
        if upd > 0 and wall_now > 0 and (wall_now - upd) < HUD.HEARTBEAT_FRESH_S then
            return true
        end
    end
    -- 2. Check recent lock file creation (SingleInstanceLock also checks PID liveness)
    local lock = read_json_file(HUD.LOCK_FILE)
    if type(lock) == "table" then
        local started = tonumber(lock.started_at) or 0
        if started > 0 and wall_now > 0 and (wall_now - started) < HUD.LOCK_FRESH_S then
            return true
        end
    end
    return false
end

local function win_quote(s)
    local str = tostring(s or "")
    str = str:gsub('"', "")
    return '"' .. str .. '"'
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
        if file_exists(vbs_path) then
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

        -- Safe fallback if launch_agent.vbs was not generated yet.
        local repo_dir = cfg.repo_dir
        if type(repo_dir) ~= "string" or #repo_dir == 0 then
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
        local delay_ms = tonumber(cfg.delay_ms) or 400
        local deck = tostring(cfg.deck or "RED")
        local stake = tostring(cfg.stake or "WHITE")

        local extra = ""
        if cfg.auto_restart ~= false then
            extra = extra .. " --auto-restart"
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
    local now = get_time_s()
    if HUD._init_t == nil then
        HUD._init_t = now
    end
    if not HUD._auto_launched and (now - HUD._init_t) >= HUD.AUTO_LAUNCH_DELAY_S then
        HUD._auto_launched = true
        pcall(launch_agent, false)
    end
    if HUD._last_poll_t >= 0 and (now - HUD._last_poll_t) < HUD.POLL_INTERVAL_S then
        return
    end
    HUD._last_poll_t = now

    local ok = pcall(function()
        local parsed = read_json_file(HUD.STATE_FILE)
        if type(parsed) ~= "table" then
            if now < (HUD._launching_until_t or 0) then
                HUD.state.status = "LAUNCHING..."
            else
                HUD.state.status = "DISCONNECTED"
            end
            return
        end
        local status = tostring(parsed.status or "DISCONNECTED")
        local updated_at = tonumber(parsed.updated_at) or 0
        local wall_now = os.time and os.time() or 0
        if updated_at > 0 and wall_now > 0 and (wall_now - updated_at) > HUD.STALE_TIMEOUT_S then
            status = "DISCONNECTED"
        end
        if status == "DISCONNECTED" and now < (HUD._launching_until_t or 0) then
            status = "LAUNCHING..."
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
        local sw, _sh = lg.getDimensions()
        local r, g, b, a = lg.getColor()
        local prev_font = lg.getFont()

        local status = tostring(HUD.state.status or "DISCONNECTED")
        if HUD.control.paused and status == "RUNNING" then
            status = "PAUSED"
        end
        local sr, sg, sb = 0.92, 0.34, 0.34 -- DISCONNECTED red
        if status == "RUNNING" then
            sr, sg, sb = 0.30, 0.90, 0.52 -- green
        elseif status == "PAUSED" then
            sr, sg, sb = 0.98, 0.80, 0.25 -- yellow
        elseif status == "LAUNCHING..." then
            sr, sg, sb = 0.40, 0.82, 0.98 -- cyan
        end

        local pwin_str = "--"
        if type(HUD.state.p_win) == "number" then
            pwin_str = string.format("%.1f%%", HUD.state.p_win * 100.0)
        end
        local infer_str = string.format("%.0fms", tonumber(HUD.state.inference_ms) or 0)
        local auto_flag = (HUD.control.auto_restart or HUD.state.auto_restart) and "ON" or "OFF"
        local wl_str = string.format("W:%d  L:%d", tonumber(HUD.state.wins) or 0, tonumber(HUD.state.losses) or 0)
        local act_str = truncate(HUD.state.last_action, 34)

        local header_left = "FSD AI: " .. status
        local auto_text = "Auto:" .. auto_flag
        local pwin_line = string.format("p_win: %s   lat: %s", pwin_str, infer_str)
        local act_line = "Act: " .. act_str
        local wl_line = string.format(
            "%s   A%d R%d",
            wl_str,
            tonumber(HUD.state.ante) or 1,
            tonumber(HUD.state.round) or 0
        )
        local footer_line = "[F8] Pause/Run  [F9] AutoRun  [F10] Launch"

        local header_w = text_width(prev_font, header_left) + 20 + text_width(prev_font, auto_text)
        local content_w = math.max(
            header_w,
            text_width(prev_font, pwin_line),
            text_width(prev_font, act_line),
            text_width(prev_font, wl_line),
            text_width(prev_font, footer_line)
        )
        local pad_x = 14
        local w = math.min(math.max(360, content_w + pad_x * 2), math.max(360, sw - 20))
        local h = 112
        local x = math.max(10, sw - w - 12)
        local y = 12

        -- Semi-transparent background panel
        lg.setColor(0.06, 0.08, 0.11, 0.78)
        lg.rectangle("fill", x, y, w, h, 8, 8)
        lg.setColor(0.28, 0.42, 0.56, 0.65)
        lg.setLineWidth(1.5)
        lg.rectangle("line", x, y, w, h, 8, 8)

        -- Header line
        lg.setColor(sr, sg, sb, 1.0)
        lg.print(header_left, x + pad_x, y + 8)
        lg.setColor(0.82, 0.88, 0.95, 0.95)
        lg.print(auto_text, x + w - text_width(prev_font, auto_text) - pad_x, y + 8)

        -- p_win + latency
        lg.setColor(0.95, 0.97, 1.0, 1.0)
        lg.print(pwin_line, x + pad_x, y + 29)

        -- Last action
        lg.setColor(0.76, 0.88, 1.0, 0.95)
        lg.print(act_line, x + pad_x, y + 49)

        -- Session W/L + Ante/Round
        lg.setColor(0.90, 0.92, 0.95, 0.92)
        lg.print(wl_line, x + pad_x, y + 69)

        -- Hotkey hint (dynamically sized panel ensures no clipping)
        lg.setColor(0.62, 0.70, 0.78, 0.88)
        lg.print(footer_line, x + pad_x, y + 89)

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
        elseif key == "f10" then
            HUD.config = nil
            launch_agent(true)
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
