-- BalatroFSD_HUD: Balatro-native diegetic companion overlay & Zero-Shell launcher
-- Works alongside coder/balatrobot with zero RPC/hook conflict.
-- Controls:
--   F5  : Cycle mode FSD -> HINT -> AUTO-PILOT -> FSD (fsd -> advisor -> autopilot -> fsd)
--   F6  : Toggle Normal / Turbo pacing (writes "pacing" to fsd_hud_control.json)
--   F7  : Toggle Compact / Full panel (persisted in fsd_hud_control.json)
--   F8  : Toggle AI pause/resume (writes fsd_hud_control.json)
--   F9  : Toggle Auto-Restart ON/OFF (writes fsd_hud_control.json)
--   F10 : Manual relaunch Zero-Shell background agent (Windows only)
--   Space : Confirm Top-1 action in Auto Pilot mode (HIGHLIGHT_OWNED only)
--   Drag panel header with mouse to reposition (persisted in fsd_hud_control.json)

if _G._BALATRO_FSD_HUD_LOADED then
    return _G.BalatroFSD_HUD
end
_G._BALATRO_FSD_HUD_LOADED = true

BalatroFSD_HUD = BalatroFSD_HUD or {}
local HUD = BalatroFSD_HUD

HUD.STATE_FILE = "fsd_hud_state.json"
HUD.CONTROL_FILE = "fsd_hud_control.json"
HUD.CONFIG_FILE = "fsd_hud_config.json"
HUD.REPO_META_FILE = "fsd_repo_root.txt"
HUD.AUTO_SYNC_SCRIPT_REL = "scripts\\win11\\sync_and_launch_live.ps1"
HUD.LOCK_FILE = "fsd_agent.lock"
HUD.VBS_FILE = "launch_agent.vbs"
HUD.AUTO_SYNC_VBS_FILE = "launch_auto_sync.vbs"
HUD.MANUAL_SYNC_VBS_FILE = "launch_manual_sync.vbs"
HUD.DIRECT_LAUNCH_VBS_FILE = "launch_agent_direct.vbs"
HUD.LAUNCH_LOG_FILE = "fsd_hud_launch.log"
HUD.MAX_JSON_BYTES = 131072
HUD.POLL_INTERVAL_S = 0.20
HUD.STATE_RELOAD_INTERVAL_S = 1.0
HUD.BUS_FALLBACK_POLL_AFTER_S = 2.0
HUD.STALE_TIMEOUT_S = 10.0
HUD.HEARTBEAT_FRESH_S = 16.0
HUD.LOCK_FRESH_S = 30.0
HUD.LOCK_HEARTBEAT_MARGIN_S = 12.0
HUD.AUTO_LAUNCH_DELAY_S = 1.5
HUD.LAUNCHING_DISPLAY_S = 8.0
HUD.CARD_HIGHLIGHT_S = 1.5
HUD.ACTION_STALE_S = 2.5
HUD.CONFIRM_ACK_TIMEOUT_S = 1.5
HUD.BUS_VERSION = 1
HUD.BUS_SLOT_COUNT = 32
HUD.MAX_DRAIN_PER_FRAME = 16
HUD.UPDATE_STATUS_FILE = "fsd_update_status.json"
HUD.UPDATE_STATUS_TTL_S = 180.0
HUD.UPDATE_RESTART_TTL_S = 900.0
HUD.UPDATE_STATUS_MAX_LEN = 56
HUD.FOOTER_TAIL = "[F7] Mini  [F8] Pause  [F9] Auto  [F10] Run"

HUD.state = HUD.state or {
    status = "DISCONNECTED",
    mode = "fsd",
    step = 0,
    p_win = nil,
    est_score = nil,
    chips = nil,
    blind_chips = nil,
    is_lethal = false,
    last_action = "-",
    action_kind = "other",
    action_label = "-",
    target_area = "none",
    target_indices = {},
    hand_targets = {},
    top_candidates = {},
    top_actions = {},
    selected_action = nil,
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
    hands_left = nil,
    discards_left = nil,
    hand_count = nil,
    hand_size = nil,
    board_fingerprint = nil,
    ui_fingerprint = nil,
    frame_id = 0,
    confirm_ack_seq = 0,
    confirm_ack_fp = nil,
    confirm_ack_result = nil,
    dwell_active = nil,
    dwell_pad_ms = nil,
    lifecycle = "waiting",
    overlay_open = false,
    overlay_kind = "",
    settings_paused = false,
    run_generation = 0,
    run_start_kind = "unknown",
    run_deck = "--",
    run_stake = "--",
    run_challenge = "",
    run_won = false,
    run_endless = false,
    win_ante = 8,
    menu_reason = "",
    wait_reason = "",
    lifecycle_fields_present = false,
}

HUD.control = HUD.control or {
    paused = false,
    auto_restart = false,
    compact = false,
    pacing = "normal",
    mode = "fsd",
    mode_seq = 0,
    confirm_seq = 0,
    confirm_board_fp = "",
    hud_x = nil,
    hud_y = nil,
    seq = 0,
}

HUD.fsm = HUD.fsm or {
    state = "DISCONNECTED",
    bound_frame_id = nil,
    bound_board_fp = nil,
    expected_ui_fp = nil,
    confirm_seq = 0,
    confirm_board_fp = nil,
    confirm_sent_at = nil,
    last_transition_reason = "init",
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
    buttons = {},
    pointer_captured = false,
    pressed_button = nil,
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
HUD._state_last_reload_t = nil
HUD._update_status_sig = nil
HUD._update_status_cache = nil
HUD._update_logged_seq = -1
HUD._update_last_poll_t = -1
HUD._last_receive_t = 0
HUD._last_action_t = 0
HUD._idle_since_t = nil
HUD._action_target = nil
HUD._last_action_sig = nil
HUD._last_hand_count = nil
HUD._bus_ctrl_seq = HUD._bus_ctrl_seq or 0
HUD._last_bus_inbound_t = HUD._last_bus_inbound_t or 0
HUD._last_bus_state_t = HUD._last_bus_state_t or 0

-- Real-time Win-Rate animation state (exponential smoothing + delta flash)
HUD._anim = HUD._anim or {
    pwin_disp = nil,
    pwin_prev = nil,
    pwin_delta = 0,
    delta_flash_t = 0,
    _last_incoming_delta = nil,
}
HUD._display_p_win = HUD._display_p_win or nil

-- Sticky Decision cache (retained dimmed during THINKING / state transitions)
HUD._sticky = HUD._sticky or {
    action_label = nil,
    action_kind = "other",
    phase = nil,
    top_candidates = {},
    top_actions = {},
    selected_action = nil,
    p_win = nil,
    est_score = nil,
    is_lethal = false,
    run_key = nil,
}
HUD._active_overlay_highlights = HUD._active_overlay_highlights or {}
HUD._last_highlight_phase = HUD._last_highlight_phase or nil
HUD._last_run_marker = HUD._last_run_marker or nil

local K_PWIN = 8.0
local SNAP_EPS = 0.001
local DELTA_FLASH_MIN = 0.05
local DELTA_FLASH_DURATION = 1.1
local DELTA_FLASH_FADE = 0.85
local STICKY_DIM_ALPHA = 0.72

-- Balatro-native color palette (RGB in [0, 1])
HUD.PALETTE = {
    play = { 0.302, 0.651, 1.000 },       -- #4DA6FF Chips Blue
    discard = { 1.000, 0.353, 0.373 },    -- #FF5A5F Mult Red
    shop = { 0.961, 0.773, 0.259 },       -- #F5C542 Balatro Gold
    pack = { 0.753, 0.518, 0.988 },       -- #C084FC Purple
    general = { 0.953, 0.957, 0.965 },    -- #F3F4F6 Cream White
    separator = { 0.420, 0.447, 0.502 },  -- #6B7280 Separator
    muted = { 0.612, 0.639, 0.686 },      -- #9CA3AF Muted / Win --
    emerald = { 0.290, 0.871, 0.502 },    -- #4ADE80 Win 1.0 / +delta
    coral = { 1.000, 0.353, 0.373 },      -- #FF5A5F Win 0.0 / -delta
    gold = { 0.961, 0.773, 0.259 },       -- #F5C542 Win 0.5
}

local ACTION_KIND_PALETTE_KEY = {
    play = "play",
    play_hand = "play",
    discard = "discard",
    buy = "shop",
    shop = "shop",
    sell = "shop",
    reroll = "shop",
    cash_out = "shop",
    next_round = "shop",
    use_voucher = "shop",
    pack = "pack",
    open_pack = "pack",
    pick_pack = "pack",
    use_consumable = "pack",
    tarot = "pack",
    planet = "pack",
    spectral = "pack",
    select_blind = "general",
    skip_blind = "general",
    other = "general",
}

local function action_kind_color(kind)
    local k = tostring(kind or "other"):gsub("^%s+", ""):gsub("%s+$", ""):lower()
    local pkey = ACTION_KIND_PALETTE_KEY[k] or "general"
    local col = HUD.PALETTE[pkey] or HUD.PALETTE.general
    return col[1], col[2], col[3]
end
HUD._action_kind_color = action_kind_color

local BANNED_DISPLAY_PATTERNS = {
    "state_changed",
    "waiting_for_run",
    "state changed - waiting for next action",
    "waiting for fresh agent state",
    "waiting - no active run",
    "manual_wait",
}

local function is_banned_display_text(text)
    if type(text) ~= "string" then
        return true
    end
    local low = text:gsub("^%s+", ""):gsub("%s+$", ""):lower()
    if low == "" or low == "-" or low == "--" then
        return false
    end
    for i = 1, #BANNED_DISPLAY_PATTERNS do
        if low:find(BANNED_DISPLAY_PATTERNS[i], 1, true) ~= nil then
            return true
        end
    end
    return false
end

local function sanitize_display_text(text, fallback)
    local fb = fallback or "Analyzing..."
    if type(text) ~= "string" then
        return fb
    end
    local trimmed = text:gsub("^%s+", ""):gsub("%s+$", "")
    if trimmed == "" or is_banned_display_text(trimmed) then
        return fb
    end
    return trimmed
end
HUD._is_banned_display_text = is_banned_display_text
HUD._sanitize_display_text = sanitize_display_text

local function reset_sticky_and_anim()
    local s = HUD._sticky
    if type(s) == "table" then
        s.action_label = nil
        s.action_kind = "other"
        s.phase = nil
        s.top_candidates = {}
        s.top_actions = {}
        s.selected_action = nil
        s.p_win = nil
        s.est_score = nil
        s.is_lethal = false
        s.run_key = nil
    else
        HUD._sticky = {
            action_label = nil,
            action_kind = "other",
            phase = nil,
            top_candidates = {},
            top_actions = {},
            selected_action = nil,
            p_win = nil,
            est_score = nil,
            is_lethal = false,
            run_key = nil,
        }
    end
    HUD._active_overlay_highlights = {}
    HUD._last_highlight_phase = nil
    HUD._last_hand_count = nil
    local a = HUD._anim
    if type(a) == "table" then
        a.pwin_disp = nil
        a.pwin_prev = nil
        a.pwin_delta = 0
        a.delta_flash_t = 0
        a._last_incoming_delta = nil
    else
        HUD._anim = {
            pwin_disp = nil,
            pwin_prev = nil,
            pwin_delta = 0,
            delta_flash_t = 0,
            _last_incoming_delta = nil,
        }
    end
    HUD._display_p_win = nil
end
HUD._reset_sticky_and_anim = reset_sticky_and_anim

local function thinking_dots_label(now_s)
    local t = tonumber(now_s) or 0
    local n = (math.floor(t * 3.0) % 3) + 1
    return "THINKING" .. string.rep(".", n)
end
HUD._thinking_dots_label = thinking_dots_label

local THINKING_DOT_PULSE_MIN_ALPHA = 0.35
local THINKING_DOT_PULSE_SPEED = 6.0

-- Smooth sinusoidal alpha pulse for the left status dot during THINKING.
-- Geometry is unaffected (alpha-only), so center text / Eval Bar never shift.
local function thinking_dot_pulse_alpha(now_s, active)
    if active == false then
        return 1.0
    end
    local t = tonumber(now_s) or 0
    local wave = 0.5 + 0.5 * math.sin(t * THINKING_DOT_PULSE_SPEED)
    return THINKING_DOT_PULSE_MIN_ALPHA
        + (1.0 - THINKING_DOT_PULSE_MIN_ALPHA) * wave
end
HUD._thinking_dot_pulse_alpha = thinking_dot_pulse_alpha

local function delta_flash_alpha(flash_t)
    local ft = tonumber(flash_t) or 0
    if ft <= 0 then
        return 0
    end
    if ft >= DELTA_FLASH_FADE then
        return 1.0
    end
    local ratio = ft / DELTA_FLASH_FADE
    return math.max(0.0, math.min(1.0, ratio ^ 1.5))
end
HUD._delta_flash_alpha = delta_flash_alpha

local function update_pwin_anim(dt)
    local a = HUD._anim
    if type(a) ~= "table" then
        a = {
            pwin_disp = nil,
            pwin_prev = nil,
            pwin_delta = 0,
            delta_flash_t = 0,
            _last_incoming_delta = nil,
        }
        HUD._anim = a
    end
    local raw_dt = tonumber(dt) or 0
    if raw_dt ~= raw_dt then
        raw_dt = 0
    end
    local dt_clamped = math.max(0.0, math.min(0.1, raw_dt))

    local target = HUD.state and HUD.state.p_win or nil
    if type(target) ~= "number" or target ~= target then
        a.pwin_disp = nil
        a.pwin_prev = nil
        a.pwin_delta = 0
        a.delta_flash_t = 0
        a._last_incoming_delta = nil
        HUD._display_p_win = nil
        return nil
    end
    if target < 0 then target = 0 end
    if target > 1 then target = 1 end

    local inc_delta = HUD.state and tonumber(HUD.state.p_win_delta) or nil
    local triggered_flash = false
    local delta = nil
    if inc_delta ~= nil and inc_delta == inc_delta and inc_delta ~= a._last_incoming_delta then
        delta = inc_delta
        a._last_incoming_delta = inc_delta
    elseif a.pwin_prev ~= nil and math.abs(target - a.pwin_prev) > 1e-9 then
        delta = target - a.pwin_prev
        if inc_delta ~= nil and inc_delta == inc_delta then
            a._last_incoming_delta = inc_delta
        end
    end
    if delta ~= nil and math.abs(delta) >= DELTA_FLASH_MIN then
        a.pwin_delta = delta
        a.delta_flash_t = DELTA_FLASH_DURATION
        triggered_flash = true
    end

    if a.pwin_disp == nil then
        a.pwin_disp = target
    else
        local alpha = 1.0 - math.exp(-K_PWIN * dt_clamped)
        local next_disp = a.pwin_disp + (target - a.pwin_disp) * alpha
        if math.abs(target - next_disp) < SNAP_EPS then
            next_disp = target
        end
        a.pwin_disp = next_disp
    end
    a.pwin_prev = target

    if not triggered_flash then
        a.delta_flash_t = math.max(0.0, (tonumber(a.delta_flash_t) or 0) - dt_clamped)
    end
    HUD._display_p_win = a.pwin_disp
    return a.pwin_disp
end
HUD._update_pwin_anim = update_pwin_anim

local function copy_sanitized_candidates(cands)
    local out = {}
    if type(cands) ~= "table" then
        return out
    end
    for i = 1, math.min(4, #cands) do
        local c = cands[i]
        if type(c) == "table" and type(c.label) == "string" then
            local lbl = sanitize_display_text(c.label, "")
            if lbl ~= "" and lbl ~= "-" then
                out[#out + 1] = {
                    label = lbl,
                    prob = tonumber(c.prob) or 0,
                }
            end
        end
    end
    return out
end

local function update_run_marker_and_maybe_reset(state, live, eval_res)
    local st = type(state) == "table" and state or {}
    local lv = type(live) == "table" and live or nil
    local phase_raw = (lv and lv.phase ~= nil) and lv.phase or st.phase
    local phase = tostring(phase_raw or ""):gsub("^%s+", ""):gsub("%s+$", ""):lower()

    if eval_res and eval_res.reset_run then
        reset_sticky_and_anim()
        HUD._last_run_marker = nil
        return true
    end
    if phase == "game_over" or phase == "menu" then
        reset_sticky_and_anim()
        HUD._last_run_marker = nil
        return true
    end

    local ante = tonumber((lv and lv.ante ~= nil) and lv.ante or st.ante)
    local round = tonumber((lv and lv.round ~= nil) and lv.round or st.round)
    local wins = tonumber(st.wins)
    local losses = tonumber(st.losses)
    local wl_total = (wins ~= nil or losses ~= nil)
        and ((wins or 0) + (losses or 0))
        or nil

    local prev = HUD._last_run_marker
    local should_reset = false
    if type(prev) == "table" then
        if ante ~= nil and prev.ante ~= nil and prev.ante > 1 and ante == 1 then
            should_reset = true
        elseif round ~= nil and prev.round ~= nil and prev.round > 0 and round == 0 then
            should_reset = true
        elseif wl_total ~= nil and prev.wl_total ~= nil and wl_total ~= prev.wl_total then
            should_reset = true
        end
    end

    if ante ~= nil or round ~= nil or wl_total ~= nil then
        local marker = HUD._run_marker_scratch
        if type(marker) ~= "table" then
            marker = {}
            HUD._run_marker_scratch = marker
        end
        marker.ante = ante
        marker.round = round
        marker.wl_total = wl_total
        HUD._last_run_marker = marker
    end
    if should_reset then
        reset_sticky_and_anim()
    end
    return should_reset
end

local function resolve_mod_dir()
    if HUD._mod_dir then
        return HUD._mod_dir
    end
    local dir = nil
    pcall(function()
        local appdata = os.getenv and os.getenv("APPDATA")
        if appdata and #appdata > 0 then
            dir = appdata .. "\\Balatro\\Mods\\BalatroFSD_HUD\\"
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
                    dir = save_dir .. "/Mods/BalatroFSD_HUD/"
                end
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

function HUD._get_time_s_inner()
    return love and love.timer and love.timer.getTime and love.timer.getTime() or os.time()
end

local function get_time_s()
    local now = 0
    local ok_t, t_val = pcall(HUD._get_time_s_inner)
    if ok_t and type(t_val) == "number" then
        now = t_val
    end
    return now
end

function HUD._get_wall_time_s_inner()
    return os.time and os.time() or 0
end

function HUD._get_wall_time_s()
    local ok_w, w_val = pcall(HUD._get_wall_time_s_inner)
    if ok_w and type(w_val) == "number" then
        return w_val
    end
    return 0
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

local function normalize_mode(value)
    if type(value) ~= "string" then
        return nil
    end
    local v = value:gsub("^%s+", ""):gsub("%s+$", ""):lower()
    if v == "hint" then
        return "advisor"
    end
    if v == "fsd" or v == "advisor" or v == "autopilot" then
        return v
    end
    return nil
end

local function cycle_mode(current)
    local cur = normalize_mode(current) or "fsd"
    if cur == "fsd" then
        return "advisor"
    elseif cur == "advisor" then
        return "autopilot"
    end
    return "fsd"
end

local function mode_display_label(mode)
    local m = normalize_mode(mode) or "fsd"
    if m == "autopilot" then
        return "Auto"
    elseif m == "advisor" then
        return "Hint"
    end
    return "FSD"
end

local function mode_mini_label(mode)
    local m = normalize_mode(mode) or "fsd"
    if m == "autopilot" then
        return "AUTO-PILOT"
    elseif m == "advisor" then
        return "HINT"
    end
    return "FSD"
end

HUD._normalize_mode = normalize_mode
HUD._cycle_mode = cycle_mode
HUD._mode_display_label = mode_display_label
HUD._mode_mini_label = mode_mini_label

-- ---------------------------------------------------------------------------
-- Fixed-slot single-writer SPSC bus (_G.BALATRO_FSD_BUS) - HUD side
-- ---------------------------------------------------------------------------
-- hud_to_exporter: HUD writes, Exporter reads/drains.
-- exporter_to_hud: Exporter writes, HUD reads/drains.

local function make_bus_ring(slot_count)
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

local function ensure_bus()
    local g = _G
    local bus = g.BALATRO_FSD_BUS
    if type(bus) ~= "table" or bus.version ~= HUD.BUS_VERSION then
        bus = {
            version = HUD.BUS_VERSION,
            tcp_connected = false,
            last_inbound_t = 0,
            exporter_to_hud = make_bus_ring(HUD.BUS_SLOT_COUNT),
            hud_to_exporter = make_bus_ring(HUD.BUS_SLOT_COUNT),
        }
        g.BALATRO_FSD_BUS = bus
    else
        if type(bus.exporter_to_hud) ~= "table"
            or type(bus.exporter_to_hud.slots) ~= "table"
            or bus.exporter_to_hud.slot_count ~= HUD.BUS_SLOT_COUNT
        then
            bus.exporter_to_hud = make_bus_ring(HUD.BUS_SLOT_COUNT)
        end
        if type(bus.hud_to_exporter) ~= "table"
            or type(bus.hud_to_exporter.slots) ~= "table"
            or bus.hud_to_exporter.slot_count ~= HUD.BUS_SLOT_COUNT
        then
            bus.hud_to_exporter = make_bus_ring(HUD.BUS_SLOT_COUNT)
        end
    end
    return bus
end

local function bus_is_connected()
    local bus = _G.BALATRO_FSD_BUS
    return type(bus) == "table" and bus.tcp_connected == true
end

local function bus_has_pending_inbound()
    local bus = _G.BALATRO_FSD_BUS
    if type(bus) ~= "table" or type(bus.exporter_to_hud) ~= "table" then
        return false
    end
    return (tonumber(bus.exporter_to_hud.count) or 0) > 0
end

local function bus_copy_slot(dst, src)
    dst.seq = src.seq
    dst.msg_type = src.msg_type
    dst.frame_id = src.frame_id
    dst.board_fp = src.board_fp
    dst.ui_fp = src.ui_fp
    dst.json = src.json
end

local function bus_slot_index(ring, offset)
    local sc = ring.slot_count
    return ((ring.head - 1 + offset) % sc) + 1
end

local function is_priority_outbound_json(json_str)
    if type(json_str) ~= "string" then
        return false
    end
    return json_str:find('"confirm_seq"', 1, true) ~= nil
end

-- In-place SPSC write into hud_to_exporter (HUD-only writer).
-- When full, drop oldest non-confirm_seq slot to prioritize confirm_seq.
local function bus_push_control(raw_json, frame_id, board_fp, ui_fp, seq_override)
    local bus = ensure_bus()
    local ring = bus.hud_to_exporter
    local sc = ring.slot_count
    local slots = ring.slots
    local target = nil
    if ring.count >= sc then
        ring.dropped = (ring.dropped or 0) + 1
        local drop_offset = 0
        for off = 0, ring.count - 1 do
            local idx = bus_slot_index(ring, off)
            if not is_priority_outbound_json(slots[idx].json) then
                drop_offset = off
                break
            end
        end
        if drop_offset == 0 then
            target = slots[ring.head]
            ring.head = (ring.head % sc) + 1
            ring.count = ring.count - 1
        else
            for off = drop_offset, ring.count - 2 do
                local dst = slots[bus_slot_index(ring, off)]
                local src = slots[bus_slot_index(ring, off + 1)]
                bus_copy_slot(dst, src)
            end
            ring.tail = bus_slot_index(ring, ring.count - 1)
            target = slots[ring.tail]
            ring.count = ring.count - 1
        end
    else
        target = slots[ring.tail]
    end
    local seq = tonumber(seq_override)
    if seq == nil or seq <= 0 then
        HUD._bus_ctrl_seq = (HUD._bus_ctrl_seq or 0) + 1
        seq = HUD._bus_ctrl_seq
    end
    target.seq = math.floor(seq)
    target.msg_type = "hud_control"
    target.frame_id = math.floor(tonumber(frame_id) or 0)
    target.board_fp = type(board_fp) == "string" and board_fp or ""
    target.ui_fp = type(ui_fp) == "string" and ui_fp or ""
    target.json = type(raw_json) == "string" and raw_json or ""
    ring.tail = (ring.tail % sc) + 1
    ring.count = ring.count + 1
    return true
end

HUD._ensure_bus = ensure_bus
HUD._bus_is_connected = bus_is_connected
HUD._bus_push_control = bus_push_control
ensure_bus()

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

-- ===== HUD UX v2: staleness / state mismatch / status badge helpers =====
local SUIT_SHORT = { Spades = "S", Hearts = "H", Clubs = "C", Diamonds = "D" }
local RANK_SHORT = {
    Ace = "A",
    King = "K",
    Queen = "Q",
    Jack = "J",
    ["10"] = "T",
    Ten = "T",
    ["9"] = "9",
    ["8"] = "8",
    ["7"] = "7",
    ["6"] = "6",
    ["5"] = "5",
    ["4"] = "4",
    ["3"] = "3",
    ["2"] = "2",
}

local function trim_str(value)
    return (tostring(value or ""):gsub("^%s+", ""):gsub("%s+$", ""))
end

-- Canonical short card token (e.g. KS, QH, TS) from common card encodings.
local function canonical_card_token(token)
    local raw = tostring(token or "")
    if #raw == 0 then return nil end
    local low = raw:lower()
    local suit_short = nil
    for full, code in pairs({ spades = "S", hearts = "H", clubs = "C", diamonds = "D" }) do
        if low:find(full, 1, true) then
            suit_short = code
            break
        end
    end
    local rank_short = nil
    for full, code in pairs({
        ace = "A",
        king = "K",
        queen = "Q",
        jack = "J",
        ten = "T",
        nine = "9",
        eight = "8",
        seven = "7",
        six = "6",
        five = "5",
        four = "4",
        three = "3",
        two = "2",
    }) do
        if low:find(full, 1, true) then
            rank_short = code
            break
        end
    end
    if not rank_short then
        if raw:find("10", 1, true) then
            rank_short = "T"
        elseif raw:match("[2-9]") then
            rank_short = raw:match("[2-9]")
        end
    end
    if suit_short and rank_short then
        return rank_short .. suit_short
    end
    local s = raw:upper():gsub("[^A-Z0-9]", "")
    if #s == 0 then return nil end
    s = s:gsub("10", "T")
    local ranks = "[AKQJT2-9]"
    local suits = "[SHCD]"
    local r1, s1 = s:match("^(" .. ranks .. ")(" .. suits .. ")$")
    if r1 then return r1 .. s1 end
    local s2, r2 = s:match("^(" .. suits .. ")(" .. ranks .. ")$")
    if r2 then return r2 .. s2 end
    local r3, s3 = s:match("^(" .. ranks .. ")(" .. suits .. ")(.*)$")
    if r3 and s3 then return r3 .. s3 end
    return s
end

local function normalize_hand_signature(value)
    if type(value) == "table" then
        local out = {}
        for i = 1, #value do
            local tok = canonical_card_token(value[i])
            if tok and #tok > 0 then
                out[#out + 1] = tok
            end
        end
        if #out == 0 then return nil end
        table.sort(out)
        return table.concat(out, ",")
    end
    if type(value) == "string" then
        local trimmed = trim_str(value)
        if #trimmed == 0 then return nil end
        local tokens = {}
        for part in trimmed:gmatch("[^,;|%s]+") do
            local tok = canonical_card_token(part)
            if tok and #tok > 0 then
                tokens[#tokens + 1] = tok
            end
        end
        if #tokens == 0 then return nil end
        if #tokens == 1 then return tokens[1] end
        table.sort(tokens)
        return table.concat(tokens, ",")
    end
    return nil
end

local function build_state_key(snapshot)
    if type(snapshot) ~= "table" then return nil end
    local parts = {}
    local function add(name, v)
        if v ~= nil then
            local s = trim_str(v)
            if s ~= "" and s ~= "-" then
                parts[#parts + 1] = name .. "=" .. s
            end
        end
    end
    add("ante", snapshot.ante)
    add("round", snapshot.round)
    add("phase", snapshot.phase)
    add("h", snapshot.hands_left)
    add("d", snapshot.discards_left)
    local hand = normalize_hand_signature(snapshot.hand_signature)
        or normalize_hand_signature(snapshot.hand_cards)
    add("hand", hand)
    if #parts == 0 then return nil end
    return table.concat(parts, "|")
end

-- Returns (mismatch:boolean, field:string|nil). Nil-safe on both arguments.
local function detect_action_mismatch(target, live)
    if type(target) ~= "table" then return false, nil end
    local lv = type(live) == "table" and live or nil
    local action_key = target.action_state_key or target.action_key
    local current_key = target.state_key
    if action_key ~= nil and current_key ~= nil and tostring(action_key) ~= tostring(current_key) then
        return true, "state_key"
    end
    if lv then
        if action_key ~= nil and lv.state_key ~= nil
            and tostring(action_key) ~= tostring(lv.state_key)
        then
            return true, "state_key"
        end
        local scalar_fields = { "ante", "round", "phase", "hands_left", "discards_left" }
        for i = 1, #scalar_fields do
            local f = scalar_fields[i]
            local tv = target[f]
            local lvv = lv[f]
            if tv ~= nil and lvv ~= nil then
                local tstr = trim_str(tv)
                local lstr = trim_str(lvv)
                if tstr ~= "" and tstr ~= "-" and lstr ~= "" and lstr ~= "-" then
                    if f == "phase" then
                        if tstr:lower() ~= lstr:lower() then
                            return true, f
                        end
                    elseif tonumber(tstr) ~= nil and tonumber(lstr) ~= nil then
                        if tonumber(tstr) ~= tonumber(lstr) then
                            return true, f
                        end
                    elseif tstr ~= lstr then
                        return true, f
                    end
                end
            end
        end
        local target_hand = normalize_hand_signature(target.hand_signature)
            or normalize_hand_signature(target.hand_cards)
        local live_hand = normalize_hand_signature(lv.hand_signature)
            or normalize_hand_signature(lv.hand_cards)
        if target_hand and live_hand and target_hand ~= live_hand then
            return true, "hand_cards"
        end
    end
    return false, nil
end

local function live_card_short(card)
    if type(card) ~= "table" then return nil end
    local base = card.base
    if type(base) == "table" then
        if base.suit ~= nil and base.value ~= nil then
            local sc = SUIT_SHORT[tostring(base.suit)]
            if sc then
                local rv = tostring(base.value)
                local rc = RANK_SHORT[rv]
                if not rc then
                    rc = RANK_SHORT[rv:sub(1, 1):upper() .. rv:sub(2):lower()]
                end
                if not rc then
                    local up = rv:upper()
                    if up == "10" or up == "T" then rc = "T" end
                end
                if not rc and rv:match("^[2-9]$") then rc = rv end
                if rc then return rc .. sc end
            end
        end
        if base.id ~= nil then return canonical_card_token(base.id) end
    end
    if type(card.config) == "table" and type(card.config.card_key) == "string" then
        return canonical_card_token(card.config.card_key)
    end
    if card.sort_id ~= nil then return tostring(card.sort_id) end
    return nil
end

HUD._LIVE_STATE_MAP = {
    { "BLIND_SELECT", "blind_select" },
    { "SELECTING_HAND", "selecting_hand" },
    { "ROUND_EVAL", "round_eval" },
    { "SHOP", "shop" },
    { "TAROT_PACK", "pack_opening" },
    { "PLANET_PACK", "pack_opening" },
    { "SPECTRAL_PACK", "pack_opening" },
    { "STANDARD_PACK", "pack_opening" },
    { "BUFFOON_PACK", "pack_opening" },
    { "SMODS_BOOSTER_OPENED", "pack_opening" },
    { "BOOSTER_OPENED", "pack_opening" },
    { "GAME_OVER", "game_over" },
}

function HUD._read_live_game_snapshot_inner()
    if type(G) ~= "table" then return nil end
    local s = {}
    local game = G.GAME
    if type(game) == "table" then
        local ante = nil
        if type(game.round_resets) == "table" then
            ante = tonumber(game.round_resets.ante)
        end
        if ante == nil then ante = tonumber(game.ante) end
        if ante ~= nil then s.ante = ante end
        local round = tonumber(game.round)
        if round ~= nil then s.round = round end
        local hands = nil
        local discards = nil
        if type(game.current_round) == "table" then
            hands = tonumber(game.current_round.hands_left)
            discards = tonumber(game.current_round.discards_left)
        end
        if hands == nil then hands = tonumber(game.hands_left) end
        if discards == nil then discards = tonumber(game.discards_left) end
        if hands ~= nil then s.hands_left = hands end
        if discards ~= nil then s.discards_left = discards end
    end
    local st = tonumber(G.STATE)
    if st ~= nil and type(G.STATES) == "table" then
        local names = HUD._LIVE_STATE_MAP
        for i = 1, #names do
            local entry = names[i]
            local code = tonumber(G.STATES[entry[1]])
            if code ~= nil and code == st then
                s.phase = entry[2]
                break
            end
        end
    end
    local hand = G.hand
    if type(hand) == "table" and type(hand.cards) == "table" and #hand.cards > 0 then
        local tokens = HUD._live_hand_tokens
        if type(tokens) ~= "table" then
            tokens = {}
            HUD._live_hand_tokens = tokens
        else
            for i = #tokens, 1, -1 do
                tokens[i] = nil
            end
        end
        local tn = 0
        for i = 1, #hand.cards do
            local tok = live_card_short(hand.cards[i])
            if tok and #tok > 0 then
                tn = tn + 1
                tokens[tn] = tok
            end
        end
        if tn > 0 then
            table.sort(tokens)
            s.hand_signature = table.concat(tokens, ",")
        end
    end
    if s.ante ~= nil or s.round ~= nil or s.phase ~= nil or s.hands_left ~= nil
        or s.discards_left ~= nil or s.hand_signature ~= nil
    then
        return s
    end
    return nil
end

-- Best-effort read-only snapshot of live Balatro G (Public-State-Only fields only).
local function read_live_game_snapshot()
    local ok, snap = pcall(HUD._read_live_game_snapshot_inner)
    if ok then
        return snap
    end
    return nil
end

local STATUS_COLORS = {
    PLAYING = { 0.24, 0.84, 0.48 },
    THINKING = { 0.34, 0.74, 0.98 },
    DWELL = { 0.72, 0.55, 0.98 },
    PAUSED = { 0.96, 0.76, 0.22 },
    WAITING = { 0.62, 0.72, 0.84 },
    DISCONNECTED = { 0.92, 0.32, 0.32 },
    MENU = { 0.62, 0.72, 0.84 },
    ["NEW RUN"] = { 0.34, 0.74, 0.98 },
    OVERLAY = { 0.98, 0.68, 0.24 },
    VICTORY = { 0.29, 0.87, 0.50 },
    ENDLESS = { 0.961, 0.773, 0.259 },
}

local function normalize_status_raw(status)
    local s = trim_str(status or "DISCONNECTED"):upper()
    if s == "" then return "DISCONNECTED" end
    return s
end

local function is_active_phase_value(phase)
    if phase == nil then return false end
    local p = trim_str(phase):lower()
    if p == "" or p == "-" or p == "game_over" or p == "menu" or p == "unknown" then
        return false
    end
    return true
end

local function resolve_active_run(state, live)
    if type(live) == "table" and is_active_phase_value(live.phase) then
        return true
    end
    if type(state) == "table" and is_active_phase_value(state.phase) then
        return true
    end
    return false
end

local function state_auto_on(state, control, ctx)
    if type(ctx) == "table" and type(ctx.auto_on) == "boolean" then
        return ctx.auto_on
    end
    if type(state) == "table" and type(state.auto_restart) == "boolean" then
        return state.auto_restart
    end
    if type(control) == "table" and type(control.auto_restart) == "boolean" then
        return control.auto_restart
    end
    return false
end

local function has_explicit_dwell_flag(state)
    if type(state) ~= "table" then return false end
    if state.dwell_active == true or state.phase_dwell == true or state.dwell == true then
        return true
    end
    if state.dwell_active == false or state.phase_dwell == false or state.dwell == false then
        return false
    end
    return (tonumber(state.dwell_pad_ms) or 0) > 0
end

local function active_badge_key(state, pacing, busy)
    if busy then return "THINKING" end
    -- DWELL reflects an explicit public dwell-wait signal only; pacing=normal
    -- by itself is not a dwell wait and must not show the DWELL badge.
    if has_explicit_dwell_flag(state) then return "DWELL" end
    return "PLAYING"
end

local function resolve_status_badge(state, control, ctx)
    local st = type(state) == "table" and state or {}
    local ctl = type(control) == "table" and control or {}
    local c = type(ctx) == "table" and ctx or {}
    local raw = normalize_status_raw(st.status)
    local paused = (ctl.paused == true) or (st.paused == true) or raw == "PAUSED"
    local pacing = normalize_pacing(st.pacing_mode) or normalize_pacing(ctl.pacing) or "normal"
    local busy = st.busy == true or st.thinking == true or st.inferring == true
        or st.inference_active == true or raw == "THINKING" or raw == "ANIMATING"
    local auto_on = state_auto_on(st, ctl, c)
    local live = type(c.live) == "table" and c.live or nil
    local active_run = resolve_active_run(st, live)
    local lifecycle = tostring(st.lifecycle or ""):lower()
    local key
    if raw == "DISCONNECTED" then
        key = "DISCONNECTED"
    elseif paused then
        key = "PAUSED"
    elseif lifecycle == "overlay" or st.overlay_open == true then
        key = "OVERLAY"
    elseif lifecycle == "menu" then
        key = "MENU"
    elseif lifecycle == "victory" then
        key = "VICTORY"
    elseif lifecycle == "new_run" then
        key = "NEW RUN"
    elseif lifecycle == "endless" and not busy then
        key = "ENDLESS"
    elseif raw == "LAUNCHING..." or raw == "LAUNCHING" then
        key = "WAITING"
    elseif raw == "WAITING" or raw == "WAIT" or raw:find("WAITING", 1, true) ~= nil then
        key = "WAITING"
    elseif raw == "MENU" or raw == "MANUAL_WAIT" then
        key = "WAITING"
    elseif raw == "AUTO:OFF" or raw == "AUTO_OFF" then
        key = "WAITING"
    elseif raw == "IDLE" then
        if auto_on and active_run then
            key = active_badge_key(st, pacing, busy)
        else
            key = "WAITING"
        end
    elseif raw == "THINKING" or raw == "ANIMATING" then
        key = "THINKING"
    elseif raw == "DWELL" then
        key = "DWELL"
    elseif raw == "PLAYING" then
        key = active_badge_key(st, pacing, busy)
    elseif raw == "RUNNING" or raw == "ACTIVE" or raw == "INFER"
        or raw == "AWAIT_MANUAL" or raw == "AWAIT_CONFIRM" then
        key = active_badge_key(st, pacing, busy)
    else
        key = "WAITING"
    end
    local col = STATUS_COLORS[key] or STATUS_COLORS.WAITING
    return {
        key = key,
        label = key,
        color = col,
        r = col[1],
        g = col[2],
        b = col[3],
        pacing = pacing,
        auto_on = auto_on,
        active_run = active_run,
        raw = raw,
        paused = paused,
    }
end

local function pair_age(now, ref)
    if type(now) == "number" and now > 0 and type(ref) == "number" and ref > 0 then
        local d = now - ref
        if d < 0 then d = 0 end
        return d
    end
    return nil
end

local function compute_min_age(ages)
    local min_age = nil
    for i = 1, #ages do
        local a = ages[i]
        if type(a) == "number" then
            if a < 0 then a = 0 end
            if min_age == nil or a < min_age then min_age = a end
        end
    end
    return min_age
end

local function action_timestamp_age(st, now_s, now_wall)
    local a_ts = tonumber(st.action_updated_at)
    if a_ts == nil then a_ts = tonumber(st.received_at) end
    if a_ts ~= nil and a_ts > 0 then
        if a_ts >= 100000000 then
            if now_wall > 0 then
                return pair_age(now_wall, a_ts)
            end
            return nil
        elseif now_s > 0 then
            return pair_age(now_s, a_ts)
        end
    end
    return nil
end

local function state_action_age(st, c, now_s, now_wall)
    local ages = {}
    ages[#ages + 1] = action_timestamp_age(st, now_s, now_wall)
    ages[#ages + 1] = pair_age(now_s, tonumber(c.last_action_s))
    ages[#ages + 1] = pair_age(now_s, tonumber(c.idle_since_s))
    return compute_min_age(ages)
end

local function state_refresh_age(st, c, now_s, now_wall)
    local ages = {}
    ages[#ages + 1] = pair_age(now_s, tonumber(c.last_receive_s))
    ages[#ages + 1] = pair_age(now_wall, tonumber(st.updated_at))
    ages[#ages + 1] = action_timestamp_age(st, now_s, now_wall)
    return compute_min_age(ages)
end

local function evaluate_action_rows(state, ctx)
    local st = type(state) == "table" and state or {}
    local c = type(ctx) == "table" and ctx or {}
    local raw = normalize_status_raw(st.status)
    local auto_on = state_auto_on(st, nil, { auto_on = c.auto_on })
    local live = type(c.live) == "table" and c.live or nil
    local active_run = resolve_active_run(st, live)
    local paused = c.paused == true or st.paused == true or raw == "PAUSED"
    local now_s = tonumber(c.now_s) or 0
    local now_wall = tonumber(c.now_wall) or 0
    local lifecycle = tostring(st.lifecycle or ""):lower()
    local lifecycle_deck = tostring(st.run_deck or st.last_deck or st.deck or "--")
    local lifecycle_stake = tostring(st.run_stake or st.last_stake or st.stake or "--")
    if raw == "DISCONNECTED" then
        return {
            clear = true,
            reason = "disconnected",
            reset_run = true,
            guidance = "Agent offline",
            badge_key = "DISCONNECTED",
            sticky_allowed = false,
        }
    end
    if paused then
        return {
            clear = true,
            reason = "paused",
            reset_run = false,
            guidance = "Paused (F8)",
            badge_key = "PAUSED",
            sticky_allowed = false,
        }
    end
    if lifecycle == "overlay" or st.overlay_open == true then
        local kind = tostring(st.overlay_kind or "")
        local guidance = "Overlay open - held"
        if kind ~= "" and kind ~= "none" and kind ~= "overlay" and kind ~= "other" then
            guidance = kind .. " - held"
        end
        return {
            clear = true,
            reason = "overlay",
            reset_run = false,
            guidance = guidance,
            badge_key = "OVERLAY",
            sticky_allowed = true,
        }
    end
    if lifecycle == "menu" then
        return {
            clear = true,
            reason = "waiting",
            reset_run = true,
            guidance = "Main menu - select run",
            badge_key = "MENU",
            sticky_allowed = false,
        }
    end
    if lifecycle == "victory" then
        return {
            clear = true,
            reason = "victory",
            reset_run = false,
            guidance = string.format(
                "Victory - A%s %s/%s",
                tostring(st.ante or 1),
                lifecycle_deck,
                lifecycle_stake
            ),
            badge_key = "VICTORY",
            sticky_allowed = false,
        }
    end
    if lifecycle == "new_run" then
        local ch = tostring(st.run_challenge or "")
        local suffix = ch ~= "" and " · Ch" or ""
        return {
            clear = true,
            reason = "waiting",
            reset_run = false,
            guidance = string.format(
                "New run · %s/%s%s",
                lifecycle_deck,
                lifecycle_stake,
                suffix
            ),
            badge_key = "NEW RUN",
            sticky_allowed = false,
        }
    end
    if lifecycle == "game_over" then
        return {
            clear = true,
            reason = "waiting",
            reset_run = true,
            guidance = auto_on and "Game over - restarting" or "Game over - waiting",
            badge_key = "WAITING",
            sticky_allowed = false,
        }
    end
    if raw == "LAUNCHING..." or raw == "LAUNCHING" then
        return {
            clear = true,
            reason = "launching",
            reset_run = false,
            guidance = "Starting AI...",
            badge_key = "WAITING",
            sticky_allowed = false,
        }
    end
    if lifecycle ~= "endless" and (
        raw == "WAITING" or raw == "WAIT" or raw == "MENU" or raw == "MANUAL_WAIT"
        or raw:find("WAITING", 1, true) ~= nil
    ) then
        return {
            clear = true,
            reason = "waiting",
            reset_run = false,
            guidance = "Start a run",
            badge_key = "WAITING",
            sticky_allowed = false,
        }
    end
    if lifecycle ~= "endless" and (raw == "AUTO:OFF" or raw == "AUTO_OFF") then
        return {
            clear = true,
            reason = "waiting",
            reset_run = false,
            guidance = "Auto-restart off (F9)",
            badge_key = "WAITING",
            sticky_allowed = false,
        }
    end
    if lifecycle ~= "endless" and raw == "IDLE" and not (auto_on and active_run) then
        return {
            clear = true,
            reason = "waiting",
            reset_run = false,
            guidance = "Start a run",
            badge_key = "WAITING",
            sticky_allowed = false,
        }
    end
    if lifecycle == "endless" and raw == "IDLE" then
        raw = "RUNNING"
    end
    local target = c.target
    if type(target) ~= "table" then
        target = {
            phase = st.phase,
            ante = st.ante,
            round = st.round,
            hands_left = st.hands_left,
            discards_left = st.discards_left,
            hand_cards = st.hand_cards,
            hand_signature = st.hand_signature,
            action_state_key = st.action_state_key or st.action_key,
            state_key = st.state_key,
        }
    end
    if live then
        local mismatch, field = detect_action_mismatch(target, live)
        if mismatch then
            return {
                clear = true,
                reason = "mismatch",
                mismatch_field = field,
                reset_run = false,
                guidance = "Analyzing...",
                sticky_allowed = true,
            }
        end
    end
    local key_mismatch, key_field = detect_action_mismatch(target, {})
    if key_mismatch then
        return {
            clear = true,
            reason = "mismatch",
            mismatch_field = key_field,
            reset_run = false,
            guidance = "Analyzing...",
            sticky_allowed = true,
        }
    end
    local age = nil
    if raw == "IDLE" then
        age = state_action_age(st, c, now_s, now_wall)
        if age == nil then
            age = state_refresh_age(st, c, now_s, now_wall)
        end
    else
        age = state_refresh_age(st, c, now_s, now_wall)
    end
    if age ~= nil and age >= HUD.ACTION_STALE_S then
        return {
            clear = true,
            reason = "stale",
            reset_run = false,
            age = age,
            guidance = "Analyzing...",
            sticky_allowed = true,
        }
    end
    return {
        clear = false,
        reason = "fresh",
        reset_run = false,
        age = age,
        sticky_allowed = false,
    }
end

HUD._canonical_card_token = canonical_card_token
HUD._normalize_hand_signature = normalize_hand_signature
HUD._build_state_key = build_state_key
HUD._detect_action_mismatch = detect_action_mismatch
HUD._read_live_game_snapshot = read_live_game_snapshot
HUD._resolve_status_badge = resolve_status_badge
HUD._evaluate_action_rows = evaluate_action_rows
HUD._status_colors = STATUS_COLORS
HUD._normalize_status_raw = normalize_status_raw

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

-- Nested JSON helpers grouped in a single table to stay well under Lua's 200-local limit.
local _json_ext = {}

function _json_ext.find_matching_delim(text, start_pos, open_byte, close_byte)
    local n = #text
    if start_pos < 1 or start_pos > n or string.byte(text, start_pos) ~= open_byte then
        return nil
    end
    local depth = 0
    local in_str = false
    local escaped = false
    for i = start_pos, n do
        local b = string.byte(text, i)
        if in_str then
            if escaped then
                escaped = false
            elseif b == 92 then
                escaped = true
            elseif b == 34 then
                in_str = false
            end
        else
            if b == 34 then
                in_str = true
            elseif b == open_byte then
                depth = depth + 1
            elseif b == close_byte then
                depth = depth - 1
                if depth == 0 then
                    return i
                end
            end
        end
    end
    return nil
end

function _json_ext.extract_object(text, key)
    local _, ke = text:find('"' .. key .. '"%s*:%s*{')
    if not ke then
        return nil
    end
    local close_i = _json_ext.find_matching_delim(text, ke, 123, 125)
    if not close_i then
        return nil
    end
    return text:sub(ke, close_i)
end

function _json_ext.extract_array(text, key)
    local _, ke = text:find('"' .. key .. '"%s*:%s*%[')
    if not ke then
        return nil
    end
    local close_i = _json_ext.find_matching_delim(text, ke, 91, 93)
    if not close_i then
        return nil
    end
    return text:sub(ke + 1, close_i - 1)
end

function _json_ext.parse_targets(obj_text)
    local targets = {
        hand = {},
        shop_jokers = {},
        shop_booster = {},
        shop_vouchers = {},
        pack_cards = {},
        jokers = {},
        consumables = {},
        button = nil,
    }
    if type(obj_text) ~= "string" or #obj_text == 0 then
        return targets
    end
    local list_keys = {
        "hand",
        "shop_jokers",
        "shop_booster",
        "shop_vouchers",
        "pack_cards",
        "jokers",
        "consumables",
    }
    for i = 1, #list_keys do
        local k = list_keys[i]
        targets[k] = parse_int_array(obj_text, k)
    end
    local _, be = obj_text:find('"button"%s*:%s*"')
    if be then
        local bval = scan_json_string(obj_text, be + 1)
        if type(bval) == "string" and #bval > 0 then
            targets.button = bval
        end
    end
    return targets
end

function _json_ext.parse_action_entry(obj_text)
    if type(obj_text) ~= "string" or #obj_text == 0 then
        return nil
    end
    local entry = {
        rank = tonumber(obj_text:match('"rank"%s*:%s*([%-0-9%.eE]+)')) or 1,
        label = "-",
        action_type = "Unknown",
        prob = tonumber(obj_text:match('"prob"%s*:%s*([%-0-9%.eE]+)')) or 0,
        source = "policy",
        targets = _json_ext.parse_targets(nil),
    }
    local _, le = obj_text:find('"label"%s*:%s*"')
    if le then
        entry.label = scan_json_string(obj_text, le + 1)
    end
    local _, ae = obj_text:find('"action_type"%s*:%s*"')
    if ae then
        entry.action_type = scan_json_string(obj_text, ae + 1)
    end
    local _, se = obj_text:find('"source"%s*:%s*"')
    if se then
        local sval = scan_json_string(obj_text, se + 1)
        if type(sval) == "string" and sval:lower() == "pimc" then
            entry.source = "pimc"
        end
    end
    local targets_slice = _json_ext.extract_object(obj_text, "targets")
    if targets_slice then
        entry.targets = _json_ext.parse_targets(targets_slice)
    end
    return entry
end

function _json_ext.parse_top_actions(text)
    local body = _json_ext.extract_array(text, "top_actions")
    if not body or #body == 0 then
        return {}
    end
    local out = {}
    local i = 1
    local n = #body
    while i <= n and #out < 6 do
        local open_i = body:find("{", i, true)
        if not open_i then
            break
        end
        local close_i = _json_ext.find_matching_delim(body, open_i, 123, 125)
        if not close_i then
            break
        end
        local entry = _json_ext.parse_action_entry(body:sub(open_i, close_i))
        if entry then
            out[#out + 1] = entry
        end
        i = close_i + 1
    end
    return out
end

function _json_ext.parse_selected_action(text)
    local slice = _json_ext.extract_object(text, "selected_action")
    if not slice then
        return nil
    end
    return _json_ext.parse_action_entry(slice)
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
        and not text:find('"top_actions"%s*:%s*%[')
        and not text:find('"selected_action"%s*:%s*{')
        and not text:find('"recent_actions"%s*:%s*%[')
        and not text:find('"hand_cards"%s*:%s*%[')
        and not text:find('"hand_signature"%s*:%s*%[') then
        return nil
    end
    out.target_indices = parse_int_array(text, "target_indices")
    out.hand_targets = parse_int_array(text, "hand_targets")
    out.recent_actions = parse_string_array(text, "recent_actions")
    out.top_candidates = parse_candidates_array(text)
    out.top_actions = _json_ext.parse_top_actions(text)
    out.selected_action = _json_ext.parse_selected_action(text)
    if text:find('"hand_cards"%s*:%s*%[') then
        out.hand_cards = parse_string_array(text, "hand_cards")
    end
    if text:find('"hand_signature"%s*:%s*%[') then
        out.hand_signature = parse_string_array(text, "hand_signature")
    end
    return out
end
HUD._parse_json_flat = parse_json_flat

-- Extract the flat payload JSON object from an envelope NDJSON line without
-- breaking parse_json_flat's flat-object contract.
local function extract_envelope(text)
    if type(text) ~= "string" or #text == 0 then
        return nil, nil, 0, nil, nil
    end
    local msg_type = text:match('"type"%s*:%s*"([^"]*)"')
    local frame_id = tonumber(text:match('"frame_id"%s*:%s*([%-0-9%.eE]+)')) or 0
    local board_fp = text:match('"board_fingerprint"%s*:%s*"([^"]*)"')
    local ui_fp = text:match('"ui_fingerprint"%s*:%s*"([^"]*)"')
    local ps, pe = text:find('"payload"%s*:%s*{')
    if not pe then
        return msg_type, text, frame_id, board_fp, ui_fp
    end
    local start_i = pe
    local depth = 0
    local in_str = false
    local escaped = false
    local n = #text
    for i = start_i, n do
        local b = string.byte(text, i)
        if in_str then
            if escaped then
                escaped = false
            elseif b == 92 then
                escaped = true
            elseif b == 34 then
                in_str = false
            end
        else
            if b == 34 then
                in_str = true
            elseif b == 123 then
                depth = depth + 1
            elseif b == 125 then
                depth = depth - 1
                if depth == 0 then
                    return msg_type, text:sub(start_i, i), frame_id, board_fp, ui_fp
                end
            end
        end
    end
    return msg_type, nil, frame_id, board_fp, ui_fp
end
HUD._extract_envelope = extract_envelope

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
        local mode = normalize_mode(ctrl.mode)
        if mode ~= nil then
            HUD.control.mode = mode
        elseif normalize_mode(HUD.control.mode) == nil then
            HUD.control.mode = "fsd"
        end
        if type(ctrl.mode_seq) == "number" then
            local mv = finite_number(ctrl.mode_seq, nil, 0, 1000000000)
            if mv ~= nil then
                HUD.control.mode_seq = math.floor(mv)
            end
        end
        if type(ctrl.confirm_seq) == "number" then
            local cv = finite_number(ctrl.confirm_seq, nil, 0, 1000000000)
            if cv ~= nil then
                HUD.control.confirm_seq = math.floor(cv)
            end
        end
        if type(ctrl.confirm_board_fp) == "string" then
            HUD.control.confirm_board_fp = ctrl.confirm_board_fp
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
    str = str:gsub('[%z\1-\31\127"]', "")
    return '"' .. str .. '"'
end

local function is_safe_win_arg(value)
    local s = tostring(value or "")
    if s:find('[%z\1-\31\127"%%&|<>%^!]') then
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

local function configured_repeat_last_run(cfg)
    if type(cfg) == "table" then
        local no_repeat = normalize_bool_value(cfg.no_repeat_last_run)
        if no_repeat ~= nil then
            return no_repeat ~= true
        end
        local repeat_last_run = normalize_bool_value(cfg.repeat_last_run)
        if repeat_last_run ~= nil then
            return repeat_last_run == true
        end
    end
    return true
end

HUD._normalize_bool_value = normalize_bool_value
HUD._configured_state_source = configured_state_source
HUD._configured_exporter_port = configured_exporter_port
HUD._configured_auto_restart = configured_auto_restart
HUD._configured_repeat_last_run = configured_repeat_last_run

local function vbs_decode_codepoints(s)
    local out = {}
    local i = 1
    local n = #s
    while i <= n do
        local b1 = s:byte(i)
        local cp = 63
        local len = 1
        if b1 < 0x80 then
            cp = b1
            len = 1
        elseif b1 >= 0xC2 and b1 <= 0xDF and (i + 1) <= n then
            local b2 = s:byte(i + 1)
            if b2 >= 0x80 and b2 <= 0xBF then
                cp = (b1 - 0xC0) * 64 + (b2 - 0x80)
                len = 2
            end
        elseif b1 >= 0xE0 and b1 <= 0xEF and (i + 2) <= n then
            local b2 = s:byte(i + 1)
            local b3 = s:byte(i + 2)
            if b2 >= 0x80 and b2 <= 0xBF and b3 >= 0x80 and b3 <= 0xBF then
                cp = (b1 - 0xE0) * 4096 + (b2 - 0x80) * 64 + (b3 - 0x80)
                len = 3
            end
        elseif b1 >= 0xF0 and b1 <= 0xF4 and (i + 3) <= n then
            local b2 = s:byte(i + 1)
            local b3 = s:byte(i + 2)
            local b4 = s:byte(i + 3)
            if b2 >= 0x80 and b2 <= 0xBF and b3 >= 0x80 and b3 <= 0xBF and b4 >= 0x80 and b4 <= 0xBF then
                cp = (b1 - 0xF0) * 262144 + (b2 - 0x80) * 4096 + (b3 - 0x80) * 64 + (b4 - 0x80)
                len = 4
            end
        end
        out[#out + 1] = cp
        i = i + len
    end
    return out
end

local function vbs_string(value)
    local s = tostring(value or "")
    local parts = {}
    local buf = {}
    local function flush()
        if #buf > 0 then
            parts[#parts + 1] = '"' .. table.concat(buf) .. '"'
            buf = {}
        end
    end
    local cps = vbs_decode_codepoints(s)
    for idx = 1, #cps do
        local cp = cps[idx]
        if cp == 34 then
            buf[#buf + 1] = '""'
        elseif cp >= 32 and cp <= 126 then
            buf[#buf + 1] = string.char(cp)
        elseif cp <= 0xFFFF then
            flush()
            parts[#parts + 1] = string.format("ChrW(&H%04X)", cp)
        else
            local v = cp - 0x10000
            local hi = 0xD800 + math.floor(v / 1024)
            local lo = 0xDC00 + (v % 1024)
            flush()
            parts[#parts + 1] = string.format("ChrW(&H%04X)", hi)
            parts[#parts + 1] = string.format("ChrW(&H%04X)", lo)
        end
    end
    flush()
    if #parts == 0 then
        return '""'
    end
    return table.concat(parts, " & ")
end

-- Build a detached WMI Win32_Process.Create launcher VBS (ShowWindow=0).
-- Keeps the same env/args/escaping contract as setup_zero_shell.py.
local DETACHED_WMI_VBS_TEMPLATE = [==[Option Explicit
Function BuildEnvVars(shell, srcPath)
    Dim dict, item, pos, name, value, keys, outArr, i, essential, expanded, essentialNames, procEnv
    Set dict = CreateObject("Scripting.Dictionary")
    dict.CompareMode = 1
    dict("PYTHONPATH") = srcPath
    dict("PYTHONUTF8") = "1"
    Set procEnv = shell.Environment("PROCESS")
    On Error Resume Next
    For Each item In procEnv
        If InStr(item, "=") > 0 Then
            pos = InStr(item, "=")
            name = Left(item, pos - 1)
            value = Mid(item, pos + 1)
            If Len(name) > 0 Then dict(name) = value
        Else
            name = CStr(item)
            expanded = shell.ExpandEnvironmentStrings("%" & name & "%")
            If Len(name) > 0 And expanded <> "%" & name & "%" Then dict(name) = expanded
        End If
    Next
    essentialNames = Array( _
        "SystemRoot", "windir", "PATH", "PATHEXT", "TEMP", "TMP", _
        "USERPROFILE", "APPDATA", "LOCALAPPDATA", "ProgramData", "ProgramFiles", _
        "ProgramFiles(x86)", "ProgramW6432", "CommonProgramFiles", "COMPUTERNAME", _
        "USERNAME", "HOMEDRIVE", "HOMEPATH", "OS", "COMSPEC", "SYSTEMDRIVE", _
        "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "CUDA_PATH", "CUDA_HOME", _
        "VIRTUAL_ENV", "HF_HOME", "TORCH_HOME", "BALATRO_FSD_REPO", "BALATRO_FSD_HUD_DIR")
    For Each essential In essentialNames
        expanded = shell.ExpandEnvironmentStrings("%" & essential & "%")
        If expanded <> "%" & essential & "%" Then
            If Not dict.Exists(essential) Then dict(essential) = expanded
        End If
    Next
    On Error GoTo 0
    dict("PYTHONPATH") = srcPath
    dict("PYTHONUTF8") = "1"
    keys = dict.Keys
    ReDim outArr(dict.Count - 1)
    For i = 0 To dict.Count - 1
        outArr(i) = keys(i) & "=" & dict(keys(i))
    Next
    BuildEnvVars = outArr
End Function
Dim envVars
Dim shell, env, wmi, startup, processClass, inParams, outParams, cmd
Set shell = CreateObject("WScript.Shell")
shell.CurrentDirectory = __CWD__
Set env = shell.Environment("PROCESS")
env("PYTHONPATH") = __SRC__
env("PYTHONUTF8") = "1"
cmd = __CMD__
envVars = BuildEnvVars(shell, __SRC__)
Set wmi = GetObject("winmgmts:\\.\root\cimv2")
Set startup = wmi.Get("Win32_ProcessStartup").SpawnInstance_()
startup.ShowWindow = 0
startup.CreateFlags = 1024
startup.EnvironmentVariables = envVars
Set processClass = wmi.Get("Win32_Process")
Set inParams = processClass.Methods_("Create").InParameters.SpawnInstance_()
inParams.CommandLine = cmd
inParams.CurrentDirectory = __CWD__
Set inParams.ProcessStartupInformation = startup
Set outParams = processClass.ExecMethod_("Create", inParams)
If outParams.ReturnValue <> 0 Then WScript.Quit 1
]==]

local function build_detached_wmi_vbs(cmd_line, cwd, src_path)
    local rendered = DETACHED_WMI_VBS_TEMPLATE
    rendered = rendered:gsub("__CWD__", function()
        return vbs_string(cwd)
    end)
    rendered = rendered:gsub("__SRC__", function()
        return vbs_string(src_path)
    end)
    rendered = rendered:gsub("__CMD__", function()
        return vbs_string(cmd_line)
    end)
    rendered = rendered:gsub("\n", "\r\n")
    return rendered
end

local function write_detached_wmi_vbs(vbs_path, cmd_line, cwd, src_path)
    local payload = build_detached_wmi_vbs(cmd_line, cwd, src_path)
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

local function build_launcher_script_command(cfg, repo_win, script_path, mod_win)
    local ps_args = {
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-WindowStyle",
        "Hidden",
        "-File",
        win_quote(script_path),
        "-RepoRoot",
        win_quote(repo_win),
        "-SkipServerStart",
    }
    if #mod_win > 0 then
        ps_args[#ps_args + 1] = "-HudDir"
        ps_args[#ps_args + 1] = win_quote(mod_win)
    end
    local state_source = configured_state_source(cfg)
    local exporter_port = configured_exporter_port(cfg)
    local auto_restart = configured_auto_restart(cfg)
    local repeat_last_run = configured_repeat_last_run(cfg)
    local url = "http://127.0.0.1:12346"
    local deck = "RED"
    local stake = "WHITE"
    local device = nil
    local delay_ms = 400
    if type(cfg) == "table" then
        url = tostring(cfg.url or url)
        deck = tostring(cfg.deck or deck)
        stake = tostring(cfg.stake or stake)
        delay_ms = math.floor(finite_number(cfg.delay_ms, 400, 0, 600000))
        if type(cfg.device) == "string" then
            local device_norm = cfg.device:gsub("^%s+", ""):gsub("%s+$", ""):lower()
            if device_norm == "auto" or device_norm == "cpu" or device_norm == "cuda" then
                device = device_norm
            end
        end
    end
    for _, text_value in ipairs({ url, deck, stake }) do
        if not is_safe_win_arg(text_value) then
            return nil
        end
    end
    if device ~= nil and not is_safe_win_arg(device) then
        return nil
    end
    ps_args[#ps_args + 1] = "-StateSource"
    ps_args[#ps_args + 1] = win_quote(state_source)
    ps_args[#ps_args + 1] = "-ExporterPort"
    ps_args[#ps_args + 1] = string.format("%d", exporter_port)
    ps_args[#ps_args + 1] = "-Url"
    ps_args[#ps_args + 1] = win_quote(url)
    if device ~= nil then
        ps_args[#ps_args + 1] = "-Device"
        ps_args[#ps_args + 1] = win_quote(device)
    end
    ps_args[#ps_args + 1] = "-DelayMs"
    ps_args[#ps_args + 1] = string.format("%d", delay_ms)
    ps_args[#ps_args + 1] = "-Deck"
    ps_args[#ps_args + 1] = win_quote(deck)
    ps_args[#ps_args + 1] = "-Stake"
    ps_args[#ps_args + 1] = win_quote(stake)
    if type(cfg) == "table" and cfg.start_paused == true then
        ps_args[#ps_args + 1] = "-StartPaused"
    end
    local auto_log_rotate = nil
    if type(cfg) == "table" then
        auto_log_rotate = normalize_bool_value(cfg.auto_log_rotate)
    end
    if auto_log_rotate == true then
        ps_args[#ps_args + 1] = "-AutoLogRotate"
    elseif auto_log_rotate == false then
        ps_args[#ps_args + 1] = "-NoAutoLogRotate"
    end
    if not repeat_last_run then
        ps_args[#ps_args + 1] = "-NoRepeatLastRun"
    end
    local live_overlap = nil
    if type(cfg) == "table" then
        live_overlap = normalize_bool_value(cfg.live_overlap_pimc)
    end
    if live_overlap == nil then
        live_overlap = true
    end
    if not live_overlap then
        ps_args[#ps_args + 1] = "-NoLiveOverlapPimc"
    end
    if auto_restart then
        ps_args[#ps_args + 1] = "-AutoRestart"
    else
        ps_args[#ps_args + 1] = "-NoAutoRestart"
    end
    return table.concat(ps_args, " ")
end

local function launch_via_launcher_script(
    log_prefix,
    cfg,
    mod_win,
    repo_win,
    script_path,
    helper_file
)
    local target_cmd = build_launcher_script_command(cfg, repo_win, script_path, mod_win)
    if type(target_cmd) ~= "string" or #target_cmd == 0 then
        append_launch_log(log_prefix .. " error: unsafe launcher arguments rejected")
        return false
    end
    local helper_dir = mod_win
    if #helper_dir == 0 then
        local temp_dir = nil
        pcall(function()
            temp_dir = os.getenv and os.getenv("TEMP") or nil
        end)
        if type(temp_dir) == "string" and #temp_dir > 0 then
            helper_dir = normalize_win_dir(temp_dir)
        end
    end
    if #helper_dir == 0 or not is_safe_win_arg(helper_dir) then
        append_launch_log(log_prefix .. " skip: no safe helper directory for detached VBS")
        return false
    end
    local helper_path = helper_dir .. "\\" .. helper_file
    if not write_detached_wmi_vbs(helper_path, target_cmd, repo_win, repo_win .. "\\src") then
        append_launch_log(log_prefix .. " error: failed to write detached helper " .. helper_path)
        return false
    end
    local cmd = "wscript.exe //B //Nologo " .. win_quote(helper_path)
    append_launch_log(log_prefix .. " launch: " .. cmd)
    append_launch_log(log_prefix .. " target: " .. target_cmd)
    if os.execute then
        local rc = os.execute(cmd)
        append_launch_log(log_prefix .. " return=" .. tostring(rc))
    end
    return true
end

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
        launch_via_launcher_script(
            "auto_sync",
            cfg,
            mod_win,
            repo_win,
            script_path,
            HUD.AUTO_SYNC_VBS_FILE
        )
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
    local live_overlap = normalize_bool_value(cfg.live_overlap_pimc)
    if live_overlap == nil then
        live_overlap = true
    end
    if state_source == "exporter" and live_overlap then
        args[#args + 1] = "--live-overlap-pimc"
    end
    if auto_restart then
        args[#args + 1] = "--auto-restart"
        if configured_repeat_last_run(cfg) then
            args[#args + 1] = "--repeat-last-run"
        end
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
    return write_detached_wmi_vbs(vbs_path, cmd_line, repo_win, repo_win .. "\\src")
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
            -- has no repo_dir to rebuild it from. Refuse legacy WScript.Shell
            -- .Run scripts without Win32_Process so we never trap Steam's Job Object.
            local vbs_text = ""
            pcall(function()
                local fh = io.open(vbs_path, "rb")
                if fh then
                    vbs_text = fh:read(65536) or ""
                    fh:close()
                end
            end)
            local vbs_low = tostring(vbs_text):lower()
            local uses_wscript_run = vbs_low:find("wscript.shell", 1, true) ~= nil
                and vbs_low:find(".run", 1, true) ~= nil
            local uses_win32_process = vbs_low:find("win32_process", 1, true) ~= nil
            if uses_wscript_run and not uses_win32_process then
                append_launch_log(
                    "warn: skipping legacy launch_agent.vbs without repo_dir "
                        .. "(uses WScript.Shell.Run without Win32_Process; "
                        .. "would trap Steam Job Object)"
                )
                return
            end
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
        if not is_safe_win_arg(repo_win) then
            append_launch_log("error: unsafe command characters in repo_dir")
            return
        end
        local launcher_script = repo_win .. "\\" .. HUD.AUTO_SYNC_SCRIPT_REL
        if file_exists(launcher_script) then
            if not is_safe_win_arg(launcher_script) then
                append_launch_log("error: unsafe command characters in launcher script path")
                return
            end
            local mode_label = manual and "manual" or "auto"
            if launch_via_launcher_script(
                "launch_" .. mode_label .. "_sync",
                cfg,
                mod_win,
                repo_win,
                launcher_script,
                HUD.MANUAL_SYNC_VBS_FILE
            ) then
                append_launch_log(
                    string.format(
                        "launch(%s) delegated to sync_and_launch_live.ps1 (verified release checkpoint + native/mod sync)",
                        mode_label
                    )
                )
                return
            end
            append_launch_log(
                "error: launcher script dispatch failed; skipping direct fallback to avoid bypassing verified release sync"
            )
            return
        else
            append_launch_log(
                "info: launcher script not found at repo-relative "
                    .. HUD.AUTO_SYNC_SCRIPT_REL
                    .. "; using direct fallback"
            )
        end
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
        local live_overlap = normalize_bool_value(cfg.live_overlap_pimc)
        if live_overlap == nil then
            live_overlap = true
        end
        if state_source == "exporter" and live_overlap then
            extra = extra .. " --live-overlap-pimc"
        end
        if auto_restart then
            if configured_repeat_last_run(cfg) then
                extra = extra .. " --auto-restart --repeat-last-run"
            else
                extra = extra .. " --auto-restart"
            end
        else
            extra = extra .. " --no-auto-restart"
        end
        if cfg.start_paused == true then
            extra = extra .. " --start-paused"
        end
        local auto_log_rotate = normalize_bool_value(cfg.auto_log_rotate)
        if auto_log_rotate ~= nil then
            extra = extra
                .. (auto_log_rotate and " --auto-log-rotate" or " --no-auto-log-rotate")
        end

        local target_cmd = string.format(
            '%s -u %s'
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
        local helper_path = mod_win .. "\\" .. HUD.DIRECT_LAUNCH_VBS_FILE
        if not write_detached_wmi_vbs(helper_path, target_cmd, repo_win, repo_win .. "\\src") then
            append_launch_log(
                string.format(
                    "launch(%s) fallback error: could not write detached helper %s",
                    manual and "manual" or "auto",
                    helper_path
                )
            )
            return
        end
        local cmd = "wscript.exe //B //Nologo " .. win_quote(helper_path)
        append_launch_log(
            string.format("launch(%s) fallback detached: %s", manual and "manual" or "auto", cmd)
        )
        append_launch_log("fallback target: " .. target_cmd)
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
    local install_attempts = 3
    local last_err = nil
    for _ = 1, max_attempts do
        if not file_exists(target) and file_exists(backup) then
            local recovered, rerr = safe_rename(backup, target)
            if not recovered then
                last_err = rerr
            end
        end
        -- Direct rename succeeds on POSIX and on Windows Lua builds that allow
        -- replacement; retry briefly without touching the destination first.
        local direct_ok, derr = safe_rename(tmp, target)
        if direct_ok then
            if file_exists(backup) then
                pcall(os.remove, backup)
            end
            return true, nil
        end
        last_err = derr or last_err
        if file_exists(target) then
            if file_exists(backup) then
                pcall(os.remove, backup)
            end
            local moved, merr = safe_rename(target, backup)
            if moved then
                -- Minimize the missing-target window: retry installing tmp
                -- immediately before considering a restore of the old target.
                local placed, perr = false, nil
                for _ = 1, install_attempts do
                    placed, perr = safe_rename(tmp, target)
                    if placed then break end
                end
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
    if file_exists(target) then
        pcall(os.remove, tmp)
    end
    return false, "rename: " .. tostring(last_err)
end
HUD._replace_file_atomic = replace_file_atomic

local function json_escape_str(s)
    local str = tostring(s or "")
    str = str:gsub("\\", "\\\\"):gsub('"', '\\"'):gsub("\n", "\\n"):gsub("\r", "\\r")
    return '"' .. str .. '"'
end

local function build_control_payload_json()
    local ts = math.floor(finite_number(os.time and os.time() or 0, 0, 0, 1000000000000))
    local x_val = finite_number(HUD.ui.x, nil, -10000, 10000)
    local y_val = finite_number(HUD.ui.y, nil, -10000, 10000)
    local x_str = (x_val ~= nil) and tostring(math.floor(x_val)) or "null"
    local y_str = (y_val ~= nil) and tostring(math.floor(y_val)) or "null"
    local pacing = normalize_pacing(HUD.control.pacing) or "normal"
    local mode = normalize_mode(HUD.control.mode) or "fsd"
    local mode_seq = math.floor(finite_number(HUD.control.mode_seq, 0, 0, 1000000000))
    local confirm_seq = math.floor(finite_number(HUD.control.confirm_seq, 0, 0, 1000000000))
    local confirm_board_fp = type(HUD.control.confirm_board_fp) == "string"
        and HUD.control.confirm_board_fp or ""
    HUD.control.pacing = pacing
    HUD.control.mode = mode
    HUD.control.mode_seq = mode_seq
    HUD.control.confirm_seq = confirm_seq
    HUD.control.confirm_board_fp = confirm_board_fp
    return string.format(
        '{"paused":%s,"auto_restart":%s,"compact":%s,"hud_x":%s,"hud_y":%s,"pacing":"%s","mode":"%s","mode_seq":%d,"confirm_seq":%d,"confirm_board_fp":%s,"seq":%d,"updated_at":%d}',
        HUD.control.paused and "true" or "false",
        HUD.control.auto_restart and "true" or "false",
        HUD.ui.compact and "true" or "false",
        x_str,
        y_str,
        pacing,
        mode,
        mode_seq,
        confirm_seq,
        json_escape_str(confirm_board_fp),
        HUD.control.seq,
        ts
    )
end

local function emit_control_bus(payload)
    if bus_is_connected() then
        local fid = math.floor(tonumber(HUD.state.frame_id) or 0)
        local bfp = type(HUD.state.board_fingerprint) == "string"
            and HUD.state.board_fingerprint or ""
        local ufp = type(HUD.state.ui_fingerprint) == "string"
            and HUD.state.ui_fingerprint or ""
        bus_push_control(payload, fid, bfp, ufp, HUD.control.seq)
        return true
    end
    return false
end

local function write_control_file()
    local ok = pcall(function()
        local next_seq = finite_number((HUD.control.seq or 0) + 1, 1, 0, 1000000000)
        HUD.control.seq = math.floor(next_seq)
        local payload = build_control_payload_json()
        -- Push immediately over in-memory SPSC bus when TCP is connected.
        emit_control_bus(payload)
        -- Persist cold-start prefs to disk (also serves as TCP-disconnected fallback).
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

-- Overlay normalization helpers grouped on HUD._ov to stay below Lua's 200-local cap.
local _ov = {}
HUD._ov = _ov

function _ov.normalize_targets(raw)
    local out = {
        hand = {},
        shop_jokers = {},
        shop_booster = {},
        shop_vouchers = {},
        pack_cards = {},
        jokers = {},
        consumables = {},
        button = nil,
    }
    if type(raw) ~= "table" then
        return out
    end
    local keys = {
        "hand",
        "shop_jokers",
        "shop_booster",
        "shop_vouchers",
        "pack_cards",
        "jokers",
        "consumables",
    }
    for i = 1, #keys do
        local k = keys[i]
        local arr = raw[k]
        if type(arr) == "table" then
            local clean = {}
            for j = 1, #arr do
                local n = tonumber(arr[j])
                if n ~= nil and n == n and n ~= math.huge and n ~= -math.huge and n >= 0 then
                    clean[#clean + 1] = math.floor(n)
                end
            end
            out[k] = clean
        end
    end
    if type(raw.button) == "string" and #raw.button > 0 then
        out.button = raw.button
    end
    return out
end

function _ov.copy_top_actions(actions)
    local out = {}
    if type(actions) ~= "table" then
        return out
    end
    for i = 1, math.min(3, #actions) do
        local a = actions[i]
        if type(a) == "table" then
            local lbl = sanitize_display_text(tostring(a.label or ""), "")
            if lbl ~= "" and lbl ~= "-" then
                local prob = finite_number(a.prob, 0, 0, 1)
                local src = tostring(a.source or "policy"):lower()
                out[#out + 1] = {
                    rank = math.floor(finite_number(a.rank, i, 1, 9)),
                    label = lbl,
                    action_type = tostring(a.action_type or "Unknown"),
                    prob = prob,
                    source = (src == "pimc") and "pimc" or "policy",
                    targets = _ov.normalize_targets(a.targets),
                }
            end
        end
    end
    return out
end

function _ov.copy_selected_action(raw)
    if type(raw) ~= "table" then
        return nil
    end
    local lbl = sanitize_display_text(tostring(raw.label or ""), "")
    if lbl == "" then
        lbl = "-"
    end
    local src = tostring(raw.source or "policy"):lower()
    return {
        rank = 1,
        label = lbl,
        action_type = tostring(raw.action_type or "Unknown"),
        prob = finite_number(raw.prob, 0, 0, 1),
        source = (src == "pimc") and "pimc" or "policy",
        targets = _ov.normalize_targets(raw.targets),
    }
end

function _ov.format_est_score(val)
    local n = tonumber(val)
    if n == nil or n ~= n or n == math.huge or n == -math.huge then
        return nil
    end
    if n < 0 then n = 0 end
    if n >= 1e9 then
        return string.format("%.2fB", n / 1e9)
    elseif n >= 1e6 then
        return string.format("%.2fM", n / 1e6)
    elseif n >= 1e4 then
        return string.format("%.1fK", n / 1e3)
    elseif n >= 100 then
        return string.format("%.0f", n)
    end
    if math.abs(n - math.floor(n + 0.5)) < 1e-3 then
        return string.format("%.0f", n)
    end
    return string.format("%.1f", n)
end

HUD._normalize_targets_table = _ov.normalize_targets
HUD._format_est_score = _ov.format_est_score

local function maybe_record_sticky_from_state()
    local st = HUD.state
    if type(st) ~= "table" then
        return
    end
    if HUD._skip_sticky_record_once then
        HUD._skip_sticky_record_once = false
        return
    end
    local raw_status = normalize_status_raw(st.status)
    if raw_status == "DISCONNECTED"
        or raw_status == "PAUSED"
        or raw_status == "WAITING"
        or raw_status == "WAIT"
        or raw_status == "MENU"
        or raw_status == "MANUAL_WAIT"
        or raw_status == "LAUNCHING..."
        or raw_status == "LAUNCHING"
        or raw_status == "AUTO:OFF"
        or raw_status == "AUTO_OFF"
        or st.paused == true
    then
        return
    end
    local phase = tostring(st.phase or ""):gsub("^%s+", ""):gsub("%s+$", ""):lower()
    if phase == "game_over" or phase == "menu" then
        return
    end
    local lifecycle = tostring(st.lifecycle or ""):lower()
    if lifecycle == "menu" or lifecycle == "victory" or lifecycle == "game_over"
        or lifecycle == "overlay" or st.overlay_open == true
    then
        return
    end
    local raw_lbl = tostring(st.action_label or st.last_action or "")
    local clean_lbl = sanitize_display_text(raw_lbl, "")
    if clean_lbl == "" or clean_lbl == "-" or clean_lbl == "--" then
        return
    end
    HUD._sticky.action_label = clean_lbl
    HUD._sticky.action_kind = tostring(st.action_kind or "other")
    if phase ~= "" and phase ~= "-" then
        HUD._sticky.phase = phase
    end
    HUD._sticky.top_candidates = copy_sanitized_candidates(st.top_candidates)
    HUD._sticky.top_actions = _ov.copy_top_actions(st.top_actions)
    HUD._sticky.selected_action = _ov.copy_selected_action(st.selected_action)
    if type(st.p_win) == "number" then
        HUD._sticky.p_win = st.p_win
    end
    if type(st.est_score) == "number" then
        HUD._sticky.est_score = st.est_score
    end
    HUD._sticky.is_lethal = st.is_lethal == true
    HUD._sticky.run_key = tostring(st.ante or 1) .. ":" .. tostring(st.round or 0)
end

local function apply_lifecycle_fields(parsed, previous_generation)
    local has_lifecycle_fields = parsed.lifecycle ~= nil
        or parsed.run_generation ~= nil
        or parsed.run_start_kind ~= nil
        or parsed.run_deck ~= nil
        or parsed.run_stake ~= nil
        or parsed.run_challenge ~= nil
        or parsed.run_won ~= nil
        or parsed.run_endless ~= nil
        or parsed.win_ante ~= nil
        or parsed.overlay_open ~= nil
        or parsed.overlay_kind ~= nil
        or parsed.settings_paused ~= nil
        or parsed.menu_reason ~= nil
        or parsed.wait_reason ~= nil
    HUD.state.lifecycle_fields_present = has_lifecycle_fields == true
    local lifecycle_raw = tostring(parsed.lifecycle or "waiting"):lower()
    local allowed_lifecycles = {
        run = true,
        menu = true,
        new_run = true,
        overlay = true,
        victory = true,
        endless = true,
        game_over = true,
        waiting = true,
        paused = true,
        disconnected = true,
    }
    if not allowed_lifecycles[lifecycle_raw] then
        lifecycle_raw = "waiting"
    end
    HUD.state.lifecycle = lifecycle_raw
    HUD.state.overlay_open = normalize_bool_value(parsed.overlay_open) == true
    HUD.state.overlay_kind = type(parsed.overlay_kind) == "string" and parsed.overlay_kind or ""
    HUD.state.settings_paused = normalize_bool_value(parsed.settings_paused) == true
    local run_generation = math.floor(
        finite_number(parsed.run_generation, 0, 0, 1000000000)
    )
    HUD.state.run_generation = run_generation
    HUD.state.run_start_kind = type(parsed.run_start_kind) == "string"
        and parsed.run_start_kind or "unknown"
    HUD.state.run_deck = type(parsed.run_deck) == "string" and parsed.run_deck or "--"
    HUD.state.run_stake = type(parsed.run_stake) == "string" and parsed.run_stake or "--"
    HUD.state.run_challenge = type(parsed.run_challenge) == "string"
        and parsed.run_challenge or ""
    HUD.state.run_won = normalize_bool_value(parsed.run_won) == true
    HUD.state.run_endless = normalize_bool_value(parsed.run_endless) == true
    HUD.state.win_ante = math.floor(
        finite_number(parsed.win_ante, 8, 1, 1000)
    )
    HUD.state.menu_reason = type(parsed.menu_reason) == "string"
        and parsed.menu_reason or ""
    HUD.state.wait_reason = type(parsed.wait_reason) == "string"
        and parsed.wait_reason or ""
    local prev_gen = tonumber(previous_generation) or 0
    if parsed.run_generation ~= nil and run_generation ~= prev_gen then
        reset_sticky_and_anim()
        HUD._last_run_marker = nil
        HUD._skip_sticky_record_once = true
    end
    if lifecycle_raw == "menu" or lifecycle_raw == "game_over" then
        reset_sticky_and_anim()
        HUD._last_run_marker = nil
        HUD._skip_sticky_record_once = true
    end
    return lifecycle_raw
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
        local last_reload = HUD._state_last_reload_t
        local force_reload = last_reload == nil
            or (now - last_reload) > HUD.STATE_RELOAD_INTERVAL_S
        local parsed = nil
        local fresh_read = false
        if not force_reload
            and sig ~= nil
            and HUD._state_file_sig == sig
            and type(HUD._state_parsed_cache) == "table"
        then
            parsed = HUD._state_parsed_cache
        else
            HUD._state_last_reload_t = now
            local previous = type(HUD._state_parsed_cache) == "table"
                and HUD._state_parsed_cache or nil
            parsed = read_json_file(HUD.STATE_FILE)
            if type(parsed) == "table" then
                if previous == nil
                    or sig ~= HUD._state_file_sig
                    or previous.updated_at ~= parsed.updated_at
                    or previous.step ~= parsed.step
                    or previous.status ~= parsed.status
                    or previous.p_win ~= parsed.p_win
                    or previous.est_score ~= parsed.est_score
                    or previous.chips ~= parsed.chips
                    or previous.blind_chips ~= parsed.blind_chips
                    or previous.is_lethal ~= parsed.is_lethal
                    or previous.action_label ~= parsed.action_label
                    or previous.action_kind ~= parsed.action_kind
                    or previous.target_area ~= parsed.target_area
                    or previous.phase ~= parsed.phase
                    or previous.ante ~= parsed.ante
                    or previous.round ~= parsed.round
                    or previous.wins ~= parsed.wins
                    or previous.losses ~= parsed.losses
                    or previous.paused ~= parsed.paused
                    or previous.auto_restart ~= parsed.auto_restart
                    or previous.review_status ~= parsed.review_status
                    or previous.state_source ~= parsed.state_source
                    or previous.pacing_mode ~= parsed.pacing_mode
                    or previous.pacing ~= parsed.pacing
                    or previous.overlap_pimc_status ~= parsed.overlap_pimc_status
                    or previous.overlap_pimc_active ~= parsed.overlap_pimc_active
                    or previous.dwell_active ~= parsed.dwell_active
                    or previous.dwell_pad_ms ~= parsed.dwell_pad_ms
                    or previous.hands_left ~= parsed.hands_left
                    or previous.discards_left ~= parsed.discards_left
                    or previous.hand_signature ~= parsed.hand_signature
                then
                    fresh_read = true
                end
                HUD._state_file_sig = sig
                HUD._state_parsed_cache = parsed
            else
                HUD._state_file_sig = nil
                HUD._state_parsed_cache = nil
            end
        end
        if type(parsed) ~= "table" then
            HUD._state_file_sig = nil
            HUD._state_parsed_cache = nil
            if now < (HUD._launching_until_t or 0) then
                HUD.state.status = "LAUNCHING..."
            else
                -- Missing/malformed state file must not retain the previous
                -- badge/status; surface DISCONNECTED (or LAUNCHING) instead.
                HUD.state.status = "DISCONNECTED"
            end
            HUD.state.updated_at = 0
            return
        end
        if fresh_read then
            HUD._last_receive_t = now
        end
        local previous_run_generation = tonumber(HUD.state.run_generation) or 0
        local status = tostring(parsed.status or "DISCONNECTED")
        local updated_at = finite_number(parsed.updated_at, 0, 0, 1000000000000)
        local wall_now = os.time and os.time() or 0
        if bus_is_connected()
            and (HUD._last_bus_state_t or 0) > 0
            and (tonumber(HUD.state.updated_at) or 0) > 0
            and (wall_now <= 0 or (wall_now - (tonumber(HUD.state.updated_at) or 0)) <= HUD.STALE_TIMEOUT_S)
            and updated_at < (tonumber(HUD.state.updated_at) or 0)
        then
            -- Never let a stale startup/fallback JSON file overwrite a fresher
            -- live TCP bus state.
            return
        end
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
        HUD.state.p_win_delta = finite_number(parsed.p_win_delta, nil, -1, 1)
        HUD.state.est_score = finite_number(parsed.est_score, nil, 0, 1e30)
        HUD.state.chips = finite_number(parsed.chips, nil, 0, 1e30)
        HUD.state.blind_chips = finite_number(parsed.blind_chips, nil, 0, 1e30)
        HUD.state.is_lethal = normalize_bool_value(parsed.is_lethal) == true
        HUD.state.last_action = tostring(parsed.last_action or "-")
        HUD.state.action_kind = tostring(parsed.action_kind or "other")
        HUD.state.action_label = tostring(parsed.action_label or parsed.last_action or "-")
        HUD.state.target_area = tostring(parsed.target_area or "none")
        HUD.state.target_indices = type(parsed.target_indices) == "table" and parsed.target_indices or {}
        HUD.state.hand_targets = type(parsed.hand_targets) == "table" and parsed.hand_targets or {}
        HUD.state.top_candidates = type(parsed.top_candidates) == "table" and parsed.top_candidates or {}
        HUD.state.top_actions = type(parsed.top_actions) == "table" and _ov.copy_top_actions(parsed.top_actions) or {}
        HUD.state.selected_action = type(parsed.selected_action) == "table" and _ov.copy_selected_action(parsed.selected_action) or nil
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
        -- Optional nil-safe UX v2 fields (absent fields reset to nil).
        HUD.state.hands_left = finite_number(parsed.hands_left, nil, 0, 1000000)
        HUD.state.discards_left = finite_number(parsed.discards_left, nil, 0, 1000000)
        HUD.state.hand_count = _ov.explicit_payload_hand_count({ hand_count = parsed.hand_count })
        HUD.state.hand_size = _ov.explicit_payload_hand_count({ hand_size = parsed.hand_size })
        HUD.state.hand_cards = nil
        if type(parsed.hand_cards) == "table" then
            HUD.state.hand_cards = parsed.hand_cards
        end
        HUD.state.hand_signature = nil
        if type(parsed.hand_signature) == "string" or type(parsed.hand_signature) == "table" then
            HUD.state.hand_signature = parsed.hand_signature
        end
        HUD.state.action_state_key = nil
        if type(parsed.action_state_key) == "string" then
            HUD.state.action_state_key = parsed.action_state_key
        end
        HUD.state.state_key = nil
        if type(parsed.state_key) == "string" then
            HUD.state.state_key = parsed.state_key
        end
        HUD.state.received_at = finite_number(
            parsed.received_at,
            nil,
            0,
            1000000000000000
        )
        HUD.state.action_updated_at = finite_number(
            parsed.action_updated_at,
            nil,
            0,
            1000000000000000
        )
        HUD.state.busy = normalize_bool_value(parsed.busy)
        HUD.state.thinking = normalize_bool_value(parsed.thinking)
        HUD.state.pacing_mode = normalize_pacing(parsed.pacing_mode or parsed.pacing)
        HUD.state.overlap_pimc_active = normalize_bool_value(parsed.overlap_pimc_active)
        HUD.state.overlap_pimc_status = nil
        if type(parsed.overlap_pimc_status) == "string" then
            HUD.state.overlap_pimc_status = parsed.overlap_pimc_status
        end
        local parsed_mode = normalize_mode(parsed.mode)
        if parsed_mode ~= nil then
            HUD.state.mode = parsed_mode
        end
        if type(parsed.board_fingerprint) == "string" and #parsed.board_fingerprint > 0 then
            HUD.state.board_fingerprint = parsed.board_fingerprint
        else
            HUD.state.board_fingerprint = nil
        end
        if type(parsed.ui_fingerprint) == "string" and #parsed.ui_fingerprint > 0 then
            HUD.state.ui_fingerprint = parsed.ui_fingerprint
        else
            HUD.state.ui_fingerprint = nil
        end
        if parsed.frame_id ~= nil then
            HUD.state.frame_id = math.floor(finite_number(parsed.frame_id, 0, 0, 1000000000))
        end
        if parsed.confirm_ack_seq ~= nil then
            HUD.state.confirm_ack_seq = math.floor(finite_number(parsed.confirm_ack_seq, 0, 0, 1000000000))
        end
        if type(parsed.confirm_ack_fp) == "string" then
            HUD.state.confirm_ack_fp = parsed.confirm_ack_fp
        end
        if type(parsed.confirm_ack_result) == "string" then
            HUD.state.confirm_ack_result = parsed.confirm_ack_result
        end
        HUD.state.dwell_active = normalize_bool_value(parsed.dwell_active)
        HUD.state.dwell_pad_ms = finite_number(parsed.dwell_pad_ms, nil, 0, 1000000)
        local dwell_active_raw = parsed.dwell_active
        if dwell_active_raw == nil then
            if parsed.phase_dwell ~= nil then
                dwell_active_raw = parsed.phase_dwell
            elseif parsed.dwell ~= nil then
                dwell_active_raw = parsed.dwell
            end
        end
        HUD.state.dwell_active = normalize_bool_value(dwell_active_raw)
        HUD.state.dwell_pad_ms = finite_number(parsed.dwell_pad_ms, nil, 0, 1000000)
        HUD.state.state_source = nil
        if type(parsed.state_source) == "string" then
            HUD.state.state_source = parsed.state_source
        end
        apply_lifecycle_fields(parsed, previous_run_generation)

        local action_sig = _ov.action_sig_from_state(HUD.state)
        local action_sig_changed = (HUD._last_action_sig == nil or action_sig ~= HUD._last_action_sig)
        if action_sig_changed then
            HUD._last_action_sig = action_sig
            HUD._action_target = {
                phase = HUD.state.phase,
                ante = HUD.state.ante,
                round = HUD.state.round,
                hands_left = HUD.state.hands_left,
                discards_left = HUD.state.discards_left,
                hand_cards = HUD.state.hand_cards,
                hand_signature = HUD.state.hand_signature,
                action_state_key = HUD.state.action_state_key,
                state_key = HUD.state.state_key,
            }
            HUD._last_action_t = now
        elseif HUD._action_target ~= nil
            and HUD._action_target.action_state_key == nil
            and HUD.state.action_state_key ~= nil
        then
            HUD._action_target.action_state_key = HUD.state.action_state_key
        end
        _ov.latch_hand_count(HUD.state, (type(G) == "table") and G or nil, action_sig_changed)
        if HUD.state.status == "IDLE" then
            if HUD._idle_since_t == nil then
                HUD._idle_since_t = now
            end
        else
            HUD._idle_since_t = nil
        end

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
        maybe_record_sticky_from_state()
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
    if phase == "error" then
        local error_line = message ~= "" and message or "Update failed"
        if restart_required and notice ~= "" and notice ~= error_line then
            local combined = error_line .. " | " .. notice
            if #combined <= HUD.UPDATE_STATUS_MAX_LEN then
                error_line = combined
            end
        end
        line = error_line
        color = "error"
        if restart_required then
            ttl = HUD.UPDATE_RESTART_TTL_S
        end
    elseif restart_required and (notice ~= "" or message ~= "") then
        line = notice ~= "" and notice or message
        color = "restart"
        ttl = HUD.UPDATE_RESTART_TTL_S
    elseif phase == "updated" then
        line = message ~= "" and message or "Update complete"
        color = "ok"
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

-- ---------------------------------------------------------------------------
-- Bus inbound drain (0ms path when TCP connected; disk fallback otherwise)
-- ---------------------------------------------------------------------------

local function apply_state_table(parsed, now, env_frame_id, env_board_fp, env_ui_fp)
    if type(parsed) ~= "table" then
        return
    end
    HUD._last_receive_t = now
    HUD._last_bus_state_t = now
    local status = tostring(parsed.status or "DISCONNECTED")
    local updated_at = finite_number(parsed.updated_at, 0, 0, 1000000000000)
    local wall_now = os.time and os.time() or 0
    if updated_at <= 0 then
        -- Live TCP bus pushes may omit updated_at; default to wall_now so a
        -- missing/non-positive timestamp does not force DISCONNECTED while
        -- explicit stale timestamps still trip STALE_TIMEOUT_S.
        updated_at = wall_now
    end
    if updated_at <= 0 or (wall_now > 0 and (wall_now - updated_at) > HUD.STALE_TIMEOUT_S) then
        status = "DISCONNECTED"
    end
    if status == "DISCONNECTED" and now < (HUD._launching_until_t or 0) then
        status = "LAUNCHING..."
    end
    local previous_run_generation = tonumber(HUD.state.run_generation) or 0
    local new_step = math.floor(finite_number(parsed.step, 0, 0, 1000000000))
    HUD.state.status = status
    HUD.state.step = new_step
    HUD.state.p_win = finite_number(parsed.p_win, nil, 0, 1)
    HUD.state.p_win_delta = finite_number(parsed.p_win_delta, nil, -1, 1)
    HUD.state.est_score = finite_number(parsed.est_score, nil, 0, 1e30)
    HUD.state.chips = finite_number(parsed.chips, nil, 0, 1e30)
    HUD.state.blind_chips = finite_number(parsed.blind_chips, nil, 0, 1e30)
    HUD.state.is_lethal = normalize_bool_value(parsed.is_lethal) == true
    HUD.state.last_action = tostring(parsed.last_action or HUD.state.last_action or "-")
    HUD.state.action_kind = tostring(parsed.action_kind or HUD.state.action_kind or "other")
    HUD.state.action_label = tostring(parsed.action_label or parsed.last_action or HUD.state.action_label or "-")
    HUD.state.target_area = tostring(parsed.target_area or "none")
    if type(parsed.target_indices) == "table" then
        HUD.state.target_indices = parsed.target_indices
    end
    if type(parsed.hand_targets) == "table" then
        HUD.state.hand_targets = parsed.hand_targets
    end
    if type(parsed.top_candidates) == "table" then
        HUD.state.top_candidates = parsed.top_candidates
    end
    if type(parsed.top_actions) == "table" then
        HUD.state.top_actions = _ov.copy_top_actions(parsed.top_actions)
    end
    if type(parsed.selected_action) == "table" then
        HUD.state.selected_action = _ov.copy_selected_action(parsed.selected_action)
    else
        HUD.state.selected_action = nil
    end
    if type(parsed.recent_actions) == "table" then
        HUD.state.recent_actions = parsed.recent_actions
    end
    HUD.state.phase = tostring(parsed.phase or "-")
    HUD.state.ante = finite_number(parsed.ante, HUD.state.ante, 1, 1000)
    HUD.state.round = finite_number(parsed.round, HUD.state.round, 0, 10000)
    HUD.state.wins = math.floor(finite_number(parsed.wins, HUD.state.wins or 0, 0, 1000000000))
    HUD.state.losses = math.floor(finite_number(parsed.losses, HUD.state.losses or 0, 0, 1000000000))
    HUD.state.inference_ms = finite_number(parsed.inference_ms, 0, 0, 10000000)
    HUD.state.updated_at = updated_at
    if type(parsed.auto_restart) == "boolean" then
        HUD.state.auto_restart = parsed.auto_restart
    end
    if type(parsed.paused) == "boolean" then
        HUD.state.paused = parsed.paused
    end
    HUD.state.review_status = normalize_review_status(parsed.review_status)
    HUD.state.hands_left = finite_number(parsed.hands_left, nil, 0, 1000000)
    HUD.state.discards_left = finite_number(parsed.discards_left, nil, 0, 1000000)
    HUD.state.hand_count = _ov.explicit_payload_hand_count({ hand_count = parsed.hand_count })
    HUD.state.hand_size = _ov.explicit_payload_hand_count({ hand_size = parsed.hand_size })
    if type(parsed.hand_cards) == "table" then
        HUD.state.hand_cards = parsed.hand_cards
    else
        HUD.state.hand_cards = nil
    end
    if type(parsed.hand_signature) == "string" or type(parsed.hand_signature) == "table" then
        HUD.state.hand_signature = parsed.hand_signature
    else
        HUD.state.hand_signature = nil
    end
    HUD.state.action_state_key = type(parsed.action_state_key) == "string" and parsed.action_state_key or nil
    HUD.state.state_key = type(parsed.state_key) == "string" and parsed.state_key or nil
    HUD.state.received_at = finite_number(parsed.received_at, nil, 0, 1000000000000000)
    HUD.state.action_updated_at = finite_number(parsed.action_updated_at, nil, 0, 1000000000000000)
    HUD.state.busy = normalize_bool_value(parsed.busy)
    HUD.state.thinking = normalize_bool_value(parsed.thinking)
    HUD.state.pacing_mode = normalize_pacing(parsed.pacing_mode or parsed.pacing)
    HUD.state.overlap_pimc_active = normalize_bool_value(parsed.overlap_pimc_active)
    HUD.state.overlap_pimc_status = type(parsed.overlap_pimc_status) == "string" and parsed.overlap_pimc_status or nil
    local parsed_mode = normalize_mode(parsed.mode)
    if parsed_mode ~= nil then
        HUD.state.mode = parsed_mode
    end
    local bfp = (type(parsed.board_fingerprint) == "string" and #parsed.board_fingerprint > 0)
        and parsed.board_fingerprint
        or (type(env_board_fp) == "string" and #env_board_fp > 0 and env_board_fp or nil)
    HUD.state.board_fingerprint = bfp
    local ufp = (type(parsed.ui_fingerprint) == "string" and #parsed.ui_fingerprint > 0)
        and parsed.ui_fingerprint
        or (type(env_ui_fp) == "string" and #env_ui_fp > 0 and env_ui_fp or nil)
    HUD.state.ui_fingerprint = ufp
    local fid = parsed.frame_id ~= nil and tonumber(parsed.frame_id) or tonumber(env_frame_id)
    if fid ~= nil then
        HUD.state.frame_id = math.floor(finite_number(fid, 0, 0, 1000000000))
    end
    if parsed.confirm_ack_seq ~= nil then
        HUD.state.confirm_ack_seq = math.floor(finite_number(parsed.confirm_ack_seq, 0, 0, 1000000000))
    end
    if type(parsed.confirm_ack_fp) == "string" then
        HUD.state.confirm_ack_fp = parsed.confirm_ack_fp
    end
    if type(parsed.confirm_ack_result) == "string" then
        HUD.state.confirm_ack_result = parsed.confirm_ack_result
    end
    HUD.state.dwell_active = normalize_bool_value(parsed.dwell_active)
    HUD.state.dwell_pad_ms = finite_number(parsed.dwell_pad_ms, nil, 0, 1000000)
    apply_lifecycle_fields(parsed, previous_run_generation)

    local bus_action_sig = _ov.action_sig_from_state(HUD.state)
    local bus_sig_changed = (HUD._last_action_sig == nil or bus_action_sig ~= HUD._last_action_sig)
    if bus_sig_changed then
        HUD._last_action_sig = bus_action_sig
    end
    _ov.latch_hand_count(HUD.state, (type(G) == "table") and G or nil, bus_sig_changed)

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
    maybe_record_sticky_from_state()
end

local function apply_confirm_ack_table(parsed, now, env_frame_id, env_board_fp)
    if type(parsed) ~= "table" then
        return
    end
    HUD._last_bus_inbound_t = now
    local ack_seq = math.floor(finite_number(parsed.confirm_ack_seq, 0, 0, 1000000000))
    if ack_seq > 0 then
        HUD.state.confirm_ack_seq = ack_seq
    end
    if type(parsed.confirm_ack_fp) == "string" then
        HUD.state.confirm_ack_fp = parsed.confirm_ack_fp
    elseif type(env_board_fp) == "string" and #env_board_fp > 0 then
        HUD.state.confirm_ack_fp = env_board_fp
    end
    if type(parsed.confirm_ack_result) == "string" then
        HUD.state.confirm_ack_result = parsed.confirm_ack_result
    end
    if type(parsed.board_fingerprint) == "string" and #parsed.board_fingerprint > 0 then
        HUD.state.board_fingerprint = parsed.board_fingerprint
    end
    local fid = parsed.frame_id ~= nil and tonumber(parsed.frame_id) or tonumber(env_frame_id)
    if fid ~= nil and fid > 0 then
        HUD.state.frame_id = math.floor(finite_number(fid, 0, 0, 1000000000))
    end
end

-- Drain up to MAX_DRAIN_PER_FRAME messages from exporter_to_hud at 0ms.
local function poll_bus_inbound()
    local bus = _G.BALATRO_FSD_BUS
    if type(bus) ~= "table" or type(bus.exporter_to_hud) ~= "table" then
        return 0
    end
    local ring = bus.exporter_to_hud
    local slots = ring.slots
    local sc = ring.slot_count
    if type(slots) ~= "table" or type(sc) ~= "number" or sc <= 0 then
        return 0
    end
    local now = get_time_s()
    local drained = 0
    while ring.count > 0 and drained < HUD.MAX_DRAIN_PER_FRAME do
        local slot = slots[ring.head]
        local msg_type = slot.msg_type
        local env_fid = slot.frame_id
        local env_bfp = slot.board_fp
        local env_ufp = slot.ui_fp
        local raw_json = slot.json
        ring.head = (ring.head % sc) + 1
        ring.count = ring.count - 1
        drained = drained + 1
        if #raw_json > 0 then
            local ex_type, payload_json, ex_fid, ex_bfp, ex_ufp = extract_envelope(raw_json)
            local eff_type = (type(msg_type) == "string" and #msg_type > 0) and msg_type or ex_type
            local eff_fid = (env_fid and env_fid > 0) and env_fid or ex_fid
            local eff_bfp = (type(env_bfp) == "string" and #env_bfp > 0) and env_bfp or ex_bfp
            local eff_ufp = (type(env_ufp) == "string" and #env_ufp > 0) and env_ufp or ex_ufp
            if type(payload_json) == "string" and #payload_json > 0 then
                local parsed = parse_json_flat(payload_json)
                if type(parsed) == "table" then
                    HUD._last_bus_inbound_t = now
                    if eff_type == "hud_state" then
                        apply_state_table(parsed, now, eff_fid, eff_bfp, eff_ufp)
                    elseif eff_type == "confirm_ack" then
                        apply_confirm_ack_table(parsed, now, eff_fid, eff_bfp)
                    elseif eff_type == "update_status" then
                        apply_update_status(parsed)
                    end
                end
            end
        end
    end
    return drained
end
HUD._poll_bus_inbound = poll_bus_inbound

-- ---------------------------------------------------------------------------
-- HUD Overlay FSM (deadlock-free)
-- States: DISCONNECTED | HIDDEN | RENDER_OVERLAY | HIGHLIGHT_OWNED |
--         HIGHLIGHT_YIELDED | CONFIRM_PENDING
-- ---------------------------------------------------------------------------

local TRANSITION_STATUSES = {
    TRANSITIONING = true,
    WAITING_FOR_RUN = true,
    PAUSED = true,
    DISCONNECTED = true,
    ["LAUNCHING..."] = true,
    LAUNCHING = true,
    WAITING = true,
    WAIT = true,
    MENU = true,
    MANUAL_WAIT = true,
    ["AUTO:OFF"] = true,
    AUTO_OFF = true,
}

function HUD._is_overlay_menu_open_inner()
    return (type(G) == "table" and G.OVERLAY_MENU) and true or false
end

local function is_overlay_menu_open()
    local ok, open = pcall(HUD._is_overlay_menu_open_inner)
    return ok and open == true
end

-- Returns true if live G.hand.highlighted matches recommended target_indices
-- (0-based) or is empty/neutral. Returns false if user explicitly selected a
-- different combination.
local function highlight_matches_target(target_indices)
    local matches = true
    pcall(function()
        local phase = trim_str((HUD.state and HUD.state.phase) or ""):lower()
        if phase ~= "" and phase ~= "selecting_hand" then
            matches = true
            return
        end
        if type(G) ~= "table" or type(G.hand) ~= "table" then
            return
        end
        local hl = G.hand.highlighted
        if type(hl) ~= "table" or #hl == 0 then
            matches = true
            return
        end
        local cards = G.hand.cards
        if type(cards) ~= "table" then
            matches = false
            return
        end
        local wanted = {}
        local wanted_n = 0
        if type(target_indices) == "table" then
            for i = 1, #target_indices do
                local idx1 = (tonumber(target_indices[i]) or -1) + 1
                if idx1 >= 1 and cards[idx1] ~= nil then
                    wanted[cards[idx1]] = true
                    wanted_n = wanted_n + 1
                end
            end
        end
        if #hl ~= wanted_n then
            matches = false
            return
        end
        for i = 1, #hl do
            if not wanted[hl[i]] then
                matches = false
                return
            end
        end
    end)
    return matches
end

local function clear_pending_confirm(fsm)
    fsm.confirm_seq = 0
    fsm.confirm_board_fp = nil
    fsm.confirm_sent_at = nil
end

local function set_fsm_state(fsm, next_state, reason)
    if fsm.state ~= next_state then
        fsm.state = next_state
        fsm.last_transition_reason = reason or ""
    end
end

local function step_hud_fsm(ctx)
    local fsm = HUD.fsm
    local c = type(ctx) == "table" and ctx or {}
    local st = HUD.state
    local now_s = tonumber(c.now_s) or get_time_s()
    local now_wall = tonumber(c.now_wall)
    if now_wall == nil then
        now_wall = 0
        pcall(function()
            now_wall = os.time and os.time() or 0
        end)
    end
    local raw_status = normalize_status_raw(st.status)
    local updated_at = finite_number(st.updated_at, 0, 0, 1000000000000)
    local disconnected = (raw_status == "DISCONNECTED")
        or (updated_at <= 0)
        or (now_wall > 0 and (now_wall - updated_at) > HUD.STALE_TIMEOUT_S)
    if disconnected then
        clear_pending_confirm(fsm)
        fsm.bound_frame_id = nil
        fsm.bound_board_fp = nil
        fsm.expected_ui_fp = nil
        set_fsm_state(fsm, "DISCONNECTED", "disconnected_or_stale_10s")
        return fsm.state
    end

    -- Refresh age for ACTION_STALE_S (2.5s) hide guard.
    local refresh_age = state_refresh_age(st, {
        last_receive_s = tonumber(c.last_receive_s) or HUD._last_receive_t,
    }, now_s, now_wall)
    local is_action_stale = (refresh_age ~= nil and refresh_age >= HUD.ACTION_STALE_S)
    local overlay_menu = (c.overlay_menu ~= nil) and (c.overlay_menu == true) or is_overlay_menu_open()
    local phase = trim_str(st.phase or ""):lower()
    local paused = (HUD.control.paused == true) or (st.paused == true)
    local is_input_phase = (phase == "selecting_hand"
        or phase == "shop"
        or phase == "pack_opening"
        or phase == "blind_select"
        or phase == "round_eval")
    local transition_state = paused
        or (not is_input_phase)
        or (TRANSITION_STATUSES[raw_status] == true)
    local live_frame_id = tonumber(c.live_frame_id)
    local state_frame_id = tonumber(st.frame_id) or 0
    local frame_mismatch = false
    if live_frame_id ~= nil and live_frame_id > 0 and state_frame_id > 0 and live_frame_id ~= state_frame_id then
        frame_mismatch = true
    elseif fsm.bound_frame_id ~= nil and fsm.bound_frame_id > 0 and state_frame_id > 0 and fsm.bound_frame_id ~= state_frame_id then
        frame_mismatch = true
    end
    local live_board_fp = type(c.live_board_fp) == "string" and #c.live_board_fp > 0 and c.live_board_fp or nil
    local state_board_fp = type(st.board_fingerprint) == "string" and #st.board_fingerprint > 0 and st.board_fingerprint or nil
    local board_mismatch = false
    if live_board_fp ~= nil and state_board_fp ~= nil and live_board_fp ~= state_board_fp then
        board_mismatch = true
    elseif fsm.bound_board_fp ~= nil and state_board_fp ~= nil and fsm.bound_board_fp ~= state_board_fp then
        board_mismatch = true
    end

    local ui_fp = type(c.ui_fingerprint) == "string" and #c.ui_fingerprint > 0
        and c.ui_fingerprint
        or (type(st.ui_fingerprint) == "string" and #st.ui_fingerprint > 0 and st.ui_fingerprint or nil)
    local ui_changed = (fsm.expected_ui_fp ~= nil and ui_fp ~= nil and ui_fp ~= fsm.expected_ui_fp)
    local hl_match = highlight_matches_target(st.target_indices)
    if c.highlight_match ~= nil then
        hl_match = (c.highlight_match == true)
    end
    local has_top1 = (type(st.target_indices) == "table" and #st.target_indices > 0)
        or (type(st.selected_action) == "table" and type(st.selected_action.targets) == "table")
        or (type(st.top_actions) == "table" and type(st.top_actions[1]) == "table")
    local mode = normalize_mode(HUD.control.mode) or normalize_mode(st.mode) or "fsd"
    local mode_ok = (mode == "fsd" or mode == "autopilot" or mode == "advisor")

    -- CONFIRM_PENDING explicit ack & 1.5s timeout escape (prevents UI lock).
    if fsm.state == "CONFIRM_PENDING" then
        local ack_seq = tonumber(st.confirm_ack_seq) or 0
        if fsm.confirm_seq > 0 and ack_seq == fsm.confirm_seq then
            clear_pending_confirm(fsm)
            fsm.bound_frame_id = nil
            fsm.bound_board_fp = nil
            set_fsm_state(fsm, "HIDDEN", "confirm_ack_" .. tostring(st.confirm_ack_result or "done"))
            return fsm.state
        end
        if fsm.confirm_sent_at ~= nil and (now_s - fsm.confirm_sent_at) >= HUD.CONFIRM_ACK_TIMEOUT_S then
            clear_pending_confirm(fsm)
            fsm.bound_frame_id = nil
            fsm.bound_board_fp = nil
            set_fsm_state(fsm, "HIDDEN", "confirm_ack_timeout")
            return fsm.state
        end
        if overlay_menu or is_action_stale or transition_state or frame_mismatch or board_mismatch then
            clear_pending_confirm(fsm)
            fsm.bound_frame_id = nil
            fsm.bound_board_fp = nil
            set_fsm_state(fsm, "HIDDEN", "confirm_pending_hide_guard")
            return fsm.state
        end
        if ui_changed or not hl_match then
            set_fsm_state(fsm, "HIGHLIGHT_YIELDED", "user_highlight_during_confirm")
            return fsm.state
        end
        return fsm.state
    end

    if fsm.state == "DISCONNECTED" then
        set_fsm_state(fsm, "HIDDEN", "reconnected")
        return fsm.state
    end

    if overlay_menu or is_action_stale or transition_state or frame_mismatch or board_mismatch then
        clear_pending_confirm(fsm)
        fsm.bound_frame_id = nil
        fsm.bound_board_fp = nil
        fsm.expected_ui_fp = nil
        local reason = overlay_menu and "overlay_menu"
            or (is_action_stale and "action_stale")
            or (transition_state and "transition_state")
            or (frame_mismatch and "frame_id_mismatch")
            or "board_fingerprint_mismatch"
        set_fsm_state(fsm, "HIDDEN", reason)
        return fsm.state
    end

    if fsm.state == "HIDDEN" then
        if has_top1 and mode_ok then
            fsm.bound_frame_id = (state_frame_id > 0) and state_frame_id or nil
            fsm.bound_board_fp = state_board_fp
            fsm.expected_ui_fp = ui_fp
            set_fsm_state(fsm, "RENDER_OVERLAY", "top1_ready")
        end
        return fsm.state
    end

    if fsm.state == "RENDER_OVERLAY" then
        if hl_match and not ui_changed then
            set_fsm_state(fsm, "HIGHLIGHT_OWNED", "highlight_owned")
        else
            set_fsm_state(fsm, "HIGHLIGHT_YIELDED", "highlight_yielded")
        end
        return fsm.state
    end

    if fsm.state == "HIGHLIGHT_OWNED" then
        if ui_changed or not hl_match then
            set_fsm_state(fsm, "HIGHLIGHT_YIELDED", "user_selected_cards")
        end
        return fsm.state
    end

    if fsm.state == "HIGHLIGHT_YIELDED" then
        if hl_match and not ui_changed then
            set_fsm_state(fsm, "HIGHLIGHT_OWNED", "highlight_restored")
        end
        return fsm.state
    end

    return fsm.state
end

local function handle_space_confirm(now_s)
    local mode = normalize_mode(HUD.control.mode) or normalize_mode(HUD.state.mode) or "fsd"
    if mode ~= "autopilot" then
        return false
    end
    local fsm = HUD.fsm
    -- In Auto Pilot, HIGHLIGHT_YIELDED MUST block Space confirm (protect manual
    -- selection) while still consuming Space so it does not leak to Balatro.
    if fsm.state == "HIGHLIGHT_YIELDED" then
        return true
    end
    if fsm.state == "HIGHLIGHT_OWNED" then
        local board_fp = type(HUD.state.board_fingerprint) == "string" and HUD.state.board_fingerprint or ""
        if #board_fp > 0 and (fsm.bound_board_fp == nil or fsm.bound_board_fp == board_fp) then
            local next_confirm = math.floor(finite_number((HUD.control.confirm_seq or 0) + 1, 1, 0, 1000000000))
            HUD.control.confirm_seq = next_confirm
            HUD.control.confirm_board_fp = board_fp
            fsm.confirm_seq = next_confirm
            fsm.confirm_board_fp = board_fp
            fsm.confirm_sent_at = tonumber(now_s) or get_time_s()
            set_fsm_state(fsm, "CONFIRM_PENDING", "space_confirm")
            local next_seq = finite_number((HUD.control.seq or 0) + 1, 1, 0, 1000000000)
            HUD.control.seq = math.floor(next_seq)
            local payload = build_control_payload_json()
            if not emit_control_bus(payload) then
                write_control_file()
            end
        end
        return true
    end
    -- Consume Space in Auto Pilot mode so it never leaks to Balatro UI.
    return true
end

HUD._step_hud_fsm = step_hud_fsm
HUD._handle_space_confirm = handle_space_confirm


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
    if type(p_win) ~= "number" or p_win ~= p_win then
        return 0.612, 0.639, 0.686 -- #9CA3AF Warm Gray (Win --)
    end
    local t = p_win
    if t < 0 then t = 0 end
    if t > 1 then t = 1 end
    -- Continuous 3-stop RGB ramp:
    --   0.0: #FF5A5F (1.000, 0.353, 0.373) Coral Red
    --   0.5: #F5C542 (0.961, 0.773, 0.259) Balatro Gold
    --   1.0: #4ADE80 (0.290, 0.871, 0.502) Emerald
    if t <= 0.5 then
        local u = t * 2.0
        return 1.000 + (0.961 - 1.000) * u,
            0.353 + (0.773 - 0.353) * u,
            0.373 + (0.259 - 0.373) * u
    end
    local u = (t - 0.5) * 2.0
    return 0.961 + (0.290 - 0.961) * u,
        0.773 + (0.871 - 0.773) * u,
        0.259 + (0.502 - 0.259) * u
end
HUD._win_bar_color = win_bar_color

local BUTTON_GAP = 6
local BUTTON_PAD_X = 8
local MINI_BAR_H = 26
local MINI_BAR_Y = 2
local MINI_PAD_X = 8
local MINI_BTN_PAD_X = 7
local MINI_BTN_GAP = 6
local MINI_BADGE_GAP = 6
local MINI_SEP_GAP = 6
local MINI_TIGHT_PAD_X = 4
local MINI_TIGHT_BTN_PAD_X = 5
local MINI_TIGHT_BTN_GAP = 3
local MINI_TIGHT_SEP_GAP = 4
local MINI_EVAL_W = 40
local MINI_EVAL_GAP = 4
local MINI_WIN_SEP_GAP = 4
local STATUS_BADGE_MAX_LABEL = "DISCONNECTED"
local WIN_LABEL_MAX_STRING = "Win 100%"

-- Deterministic fixed-width reservation for the left status pill text so
-- status label changes (PLAYING/THINKING/DWELL/...) never shift [F5].
local function status_badge_reserved_text_width(font)
    return text_width(font, STATUS_BADGE_MAX_LABEL)
end
HUD._status_badge_reserved_text_width = status_badge_reserved_text_width
HUD._STATUS_BADGE_MAX_LABEL = STATUS_BADGE_MAX_LABEL

-- Deterministic fixed-width reservation for the center `Win XX%` area based
-- on the widest possible label (`Win 100%`). Separator/action draw at anchors
-- derived only from this reservation and fixed pixel gaps, never from the
-- actual rendered width of the current Win label (safe for proportional fonts).
local function win_label_reserved_width(font)
    return text_width(font, WIN_LABEL_MAX_STRING)
end
HUD._win_label_reserved_width = win_label_reserved_width
HUD._WIN_LABEL_MAX_STRING = WIN_LABEL_MAX_STRING
HUD._MINI_WIN_SEP_GAP = MINI_WIN_SEP_GAP

local function clip_text_to_width(font, s, max_w)
    local str = tostring(s or "")
    if max_w <= 0 then
        return ""
    end
    if text_width(font, str) <= max_w then
        return str
    end
    local lo, hi = 0, #str
    while lo < hi do
        local mid = math.floor((lo + hi + 1) * 0.5)
        if text_width(font, str:sub(1, mid)) <= max_w then
            lo = mid
        else
            hi = mid - 1
        end
    end
    return str:sub(1, lo)
end

local function ellipsize_text_to_width(font, s, max_w)
    local str = tostring(s or "")
    if max_w <= 0 then
        return ""
    end
    if text_width(font, str) <= max_w then
        return str
    end
    local ell = "..."
    local ell_w = text_width(font, ell)
    if max_w < ell_w then
        return clip_text_to_width(font, ell, max_w)
    end
    return clip_text_to_width(font, str, max_w - ell_w) .. ell
end

-- Convert Balatro tile-space UI anchors (G.HUD, G.jokers, G.consumeables) into
-- screen-space pixel bounds for the Mini top bar.
-- Fallback when G.HUD/G.jokers are nil (MENU/SPLASH):
--   bar_x = screen_w * 0.26, bar_y = 2, bar_w = screen_w - bar_x - pad, bar_h = 26
local function compute_mini_bar_bounds(sw, sh)
    local pad = 4
    local screen_w = tonumber(sw) or 1280
    local screen_h = tonumber(sh) or 720
    local sidebar_right_px = nil
    local jokers_top_px = nil

    pcall(function()
        if type(G) ~= "table" then
            return
        end
        local ts = tonumber(G.TILESIZE)
        local tsc = tonumber(G.TILESCALE)
        if not (ts and tsc and ts > 0 and tsc > 0) then
            return
        end
        local scale = ts * tsc
        local room_tx = 0
        local room_ty = 0
        if type(G.ROOM) == "table" and type(G.ROOM.T) == "table" then
            room_tx = tonumber(G.ROOM.T.x) or 0
            room_ty = tonumber(G.ROOM.T.y) or 0
        end
        if type(G.HUD) == "table" and type(G.HUD.T) == "table" then
            local hx = tonumber(G.HUD.T.x)
            local hw = tonumber(G.HUD.T.w)
            if hx and hw and hw > 0 then
                local right_px = (hx + hw + room_tx) * scale
                if right_px >= 0 and right_px < screen_w - 60 then
                    sidebar_right_px = right_px
                end
            end
        end
        local min_top = nil
        local areas = { G.jokers, G.consumeables }
        for i = 1, #areas do
            local area = areas[i]
            if type(area) == "table" and type(area.T) == "table" then
                local ay = tonumber(area.T.y)
                if ay then
                    local top_px = (ay + room_ty) * scale
                    if top_px > 0 and top_px < screen_h then
                        if not min_top or top_px < min_top then
                            min_top = top_px
                        end
                    end
                end
            end
        end
        jokers_top_px = min_top
    end)

    local bar_x = sidebar_right_px and (sidebar_right_px + pad) or (screen_w * 0.26)
    bar_x = math.max(2, math.min(bar_x, math.max(2, screen_w - 104)))
    local bar_w = math.max(100, screen_w - bar_x - pad)
    local bar_y = MINI_BAR_Y
    local bar_h = jokers_top_px
        and math.min(28, math.max(20, jokers_top_px - 4))
        or MINI_BAR_H
    return bar_x, bar_y, bar_w, bar_h, sidebar_right_px, jokers_top_px
end
HUD._compute_mini_bar_bounds = compute_mini_bar_bounds

local function status_color(status)
    local key = normalize_status_raw(status)
    if key == "RUNNING" then
        key = "PLAYING"
    elseif key == "IDLE" or key == "AUTO_OFF" or key == "AUTO:OFF" then
        key = "WAITING"
    end
    local col = STATUS_COLORS[key]
    if col then
        return col[1], col[2], col[3]
    end
    return 0.92, 0.32, 0.32
end
HUD._status_color = status_color

local function effective_auto_on()
    return HUD.control.auto_restart == true or HUD.state.auto_restart == true
end

local function button_specs(compact)
    local mode = normalize_mode(HUD.control.mode) or "fsd"
    local pacing = normalize_pacing(HUD.control.pacing) or "normal"
    local paused = HUD.control.paused == true or HUD.state.paused == true
    local auto_on = effective_auto_on()
    local f5_label = compact
        and ("[F5] " .. mode_mini_label(mode))
        or ("[F5] Mode:" .. mode_display_label(mode))
    local f6_label = compact
        and ("[F6] " .. (pacing == "turbo" and "Turbo" or "Normal"))
        or ("[F6] Pace:" .. (pacing == "turbo" and "Turbo" or "Normal"))
    return {
        {
            key = "f5",
            label = f5_label,
            active = true,
            mode = mode,
            color = mode == "fsd" and { 0.24, 0.84, 0.48 }
                or (mode == "autopilot" and { 0.98, 0.72, 0.22 } or { 0.34, 0.74, 0.98 }),
        },
        {
            key = "f6",
            label = f6_label,
            active = true,
            mode = pacing,
            color = pacing == "turbo" and { 0.98, 0.62, 0.20 } or { 0.26, 0.60, 0.95 },
        },
        {
            key = "f7",
            label = compact and "[F7] Full" or "[F7] Mini",
            active = compact,
            color = { 0.34, 0.78, 0.98 },
        },
        {
            key = "f8",
            label = paused and "[F8] Resume" or "[F8] Pause",
            active = paused,
            color = { 0.96, 0.56, 0.20 },
        },
        {
            key = "f9",
            label = auto_on and "[F9] Auto:ON" or "[F9] Auto:OFF",
            active = auto_on,
            color = auto_on and { 0.24, 0.84, 0.48 } or { 0.62, 0.68, 0.78 },
        },
        {
            key = "f10",
            label = "[F10] Run",
            active = false,
            color = { 0.34, 0.78, 0.98 },
        },
    }
end
HUD._button_specs = button_specs

local function measure_button_specs(specs, font, pad_x, gap)
    local px = pad_x or BUTTON_PAD_X
    local gp = gap or BUTTON_GAP
    local total = 0
    for i = 1, #specs do
        total = total + text_width(font, specs[i].label) + px * 2
    end
    if #specs > 1 then
        total = total + gp * (#specs - 1)
    end
    return total
end

local function layout_button_specs(specs, font, start_x, start_y, row_h, pad_x, gap, max_total_w)
    local px = pad_x or BUTTON_PAD_X
    local gp = gap or BUTTON_GAP
    local n = #specs
    local raw_widths = {}
    local raw_sum = 0
    for i = 1, n do
        local bw = text_width(font, specs[i].label) + px * 2
        raw_widths[i] = bw
        raw_sum = raw_sum + bw
    end
    local gap_total = (n > 1) and (gp * (n - 1)) or 0
    local scale = 1.0
    local avail_for_btns = max_total_w and math.max(0, max_total_w - gap_total) or nil
    if avail_for_btns and raw_sum > 0 and raw_sum > avail_for_btns then
        scale = avail_for_btns / raw_sum
    end

    local rects = {}
    local cx = start_x
    for i = 1, n do
        local spec = specs[i]
        local bw = raw_widths[i] * scale
        if max_total_w and i == n and (cx + bw) > (start_x + max_total_w) then
            bw = math.max(0, (start_x + max_total_w) - cx)
        end
        rects[#rects + 1] = {
            key = spec.key,
            label = spec.label,
            active = spec.active == true,
            mode = spec.mode,
            color = spec.color,
            x = cx,
            y = start_y,
            w = bw,
            h = row_h,
            pad_x = px * scale,
        }
        cx = cx + bw + gp
    end
    local total_w = 0
    if #rects > 0 then
        total_w = (rects[#rects].x + rects[#rects].w) - start_x
    end
    return rects, total_w
end
HUD._layout_button_specs = layout_button_specs

local function draw_button_row(lg, font, x, y, row_h, specs, pad_x, gap, max_total_w)
    local rects = layout_button_specs(specs, font, x, y, row_h, pad_x, gap, max_total_w)
    local th = text_height(font)
    for i = 1, #rects do
        local rect = rects[i]
        local col = rect.color or { 0.62, 0.68, 0.78 }
        local fill_a = rect.active and 0.46 or 0.16
        local border_a = rect.active and 0.98 or 0.55
        lg.setColor(col[1], col[2], col[3], fill_a)
        lg.rectangle("fill", rect.x, rect.y, rect.w, rect.h, 5, 5)
        lg.setColor(col[1], col[2], col[3], border_a)
        lg.setLineWidth(rect.active and 1.6 or 1.1)
        lg.rectangle("line", rect.x, rect.y, rect.w, rect.h, 5, 5)
        if rect.active then
            lg.setColor(0.98, 0.99, 1.0, 1.0)
        else
            lg.setColor(0.78, 0.84, 0.92, 0.92)
        end
        local pad_l = rect.pad_x or (pad_x or BUTTON_PAD_X)
        local draw_label = rect.label
        local label_x = rect.x + pad_l
        if text_width(font, draw_label) + pad_l * 2 > rect.w + 0.5 then
            label_x = rect.x + math.max(1, math.min(pad_l, rect.w * 0.1))
            draw_label = clip_text_to_width(font, draw_label, math.max(0, rect.w - (label_x - rect.x) - 1))
        end
        lg.print(draw_label, label_x, rect.y + math.max(0, (rect.h - th) * 0.5))
    end
    return rects
end

local function current_action_display_label()
    return tostring(HUD.state.action_label or HUD.state.last_action or "-")
end

local function build_display_lines()
    local status = tostring(HUD.state.status or "DISCONNECTED")
    if HUD.control.paused and status == "RUNNING" then
        status = "PAUSED"
    end
    local review_label = review_status_label(HUD.state.review_status)
    local status_line = status
    if review_label then
        status_line = status_line .. "  ·  " .. review_label
    end
    local p_win = HUD.state.p_win
    local pwin_value = (type(p_win) == "number")
        and string.format("%.0f%%", p_win * 100.0)
        or "--"
    local pwin_str = "Win " .. pwin_value
    local pacing = normalize_pacing(HUD.state.pacing_mode)
        or normalize_pacing(HUD.control.pacing)
        or "normal"
    local pacing_str = "Pacing " .. (pacing == "turbo" and "Turbo" or "Normal")
    local source_name = (HUD.state.state_source == "balatrobot")
        and "BalatroBot" or "Exporter"
    local overlap_raw = tostring(HUD.state.overlap_pimc_status or "off"):lower()
    local overlap_str = "Overlap PIMC OFF"
    if HUD.state.overlap_pimc_active == true then
        overlap_str = "Overlap PIMC ON"
    elseif overlap_raw ~= "" and overlap_raw ~= "off" then
        overlap_str = "Overlap PIMC " .. overlap_raw:upper()
    end
    local wl_str = string.format(
        "W%d/L%d",
        tonumber(HUD.state.wins) or 0,
        tonumber(HUD.state.losses) or 0
    )
    local ante_round_str = string.format(
        "A%d R%d",
        tonumber(HUD.state.ante) or 1,
        tonumber(HUD.state.round) or 0
    )
    local auto_flag = (HUD.control.auto_restart or HUD.state.auto_restart) and "ON" or "OFF"
    local infer_str = string.format("%.0fms", tonumber(HUD.state.inference_ms) or 0)
    local meta_line = string.format(
        "%s  ·  %s  ·  %s  ·  Auto:%s  ·  %s",
        wl_str,
        ante_round_str,
        pacing_str,
        auto_flag,
        infer_str
    )
    local lifecycle = tostring(HUD.state.lifecycle or ""):lower()
    if HUD.state.lifecycle_fields_present == true then
        local deck_val = tostring(HUD.state.run_deck or HUD.state.last_deck or HUD.state.deck or "--")
        local stake_val = tostring(HUD.state.run_stake or HUD.state.last_stake or HUD.state.stake or "--")
        meta_line = meta_line .. "  ·  " .. deck_val .. "/" .. stake_val
        local challenge_val = tostring(HUD.state.run_challenge or "")
        if challenge_val ~= "" then
            local ch_short = challenge_val
            if #ch_short > 12 then
                ch_short = ch_short:sub(1, 12)
            end
            meta_line = meta_line .. "  ·  Ch:" .. ch_short
        end
        local lifecycle_labels = {
            victory = "Victory",
            endless = "Endless",
            new_run = "New run",
            overlay = "Overlay",
            menu = "Menu",
        }
        local lifecycle_label = lifecycle_labels[lifecycle]
        if lifecycle_label then
            meta_line = meta_line .. "  ·  " .. lifecycle_label
        end
    end
    local source_line = string.format("Source %s  ·  %s", source_name, overlap_str)
    local shortcuts = "[F5] Mode  [F6] Pace  [F7] Mini  [F8] Pause  [F9] Auto  [F10] Run"
    local overlap_short = tostring(overlap_str):gsub("Overlap PIMC ", "")
    local compact_txt = string.format(
        "%s  |  %s  |  %s  |  %s %s  |  %s %s",
        status,
        pwin_str,
        pacing_str,
        wl_str,
        ante_round_str,
        source_name,
        overlap_short
    )
    if review_label then
        compact_txt = compact_txt .. "  |  " .. review_label
    end
    return {
        status = status,
        status_line = status_line,
        pwin_str = pwin_str,
        pwin_value = pwin_value,
        pacing_str = pacing_str,
        source_line = source_line,
        meta_line = meta_line,
        shortcuts = shortcuts,
        compact_txt = compact_txt,
        wl_str = wl_str,
        ante_round_str = ante_round_str,
    }
end
HUD._build_display_lines = build_display_lines

-- ---------------------------------------------------------------------------
-- Pure read-only in-game card / shop / pack / button highlight overlay
-- ---------------------------------------------------------------------------

_ov.COLORS = {
    play = { 0.22, 0.90, 0.45 },       -- Green (PlayHand)
    discard = { 1.00, 0.58, 0.16 },    -- Orange (Discard)
    buy = { 0.24, 0.88, 0.96 },        -- Cyan (BuyCard / BuyAndUse / RedeemVoucher)
    booster = { 0.98, 0.80, 0.22 },    -- Gold (OpenBooster / PickPackCard)
    sell = { 1.00, 0.28, 0.30 },       -- Red (SellCard)
    use = { 0.62, 0.50, 1.00 },        -- Purple/Blue (UseConsumable / Pack target hand)
    button = { 0.98, 0.80, 0.22 },     -- Gold/Cyan (Reroll / NextRound / SelectBlind / etc.)
}

_ov.BUTTON_LABELS = {
    reroll = "REROLL",
    next_round = "NEXT ROUND",
    select_blind = "SELECT BLIND",
    skip_blind = "SKIP BLIND",
    cash_out = "CASH OUT",
}

function _ov.is_finite_num(v)
    return type(v) == "number" and v == v and v ~= math.huge and v ~= -math.huge
end

function _ov.highlight_color(action_type, kind, role)
    if role == "pack_target" or role == "consumable_target" then
        return _ov.COLORS.use
    end
    if role == "button" then
        return _ov.COLORS.button
    end
    local at = tostring(action_type or ""):gsub("^%s+", ""):gsub("%s+$", ""):lower()
    if at == "playhand" or at == "play" then
        return _ov.COLORS.play
    elseif at == "discard" then
        return _ov.COLORS.discard
    elseif at == "openbooster" or at == "pickpackcard" then
        return _ov.COLORS.booster
    elseif at == "buycard" or at == "buyanduse" or at == "redeemvoucher" then
        return _ov.COLORS.buy
    elseif at == "sellcard" or at == "sell" then
        return _ov.COLORS.sell
    elseif at == "useconsumable" or at == "use" then
        return _ov.COLORS.use
    elseif at == "reroll" or at == "nextround" or at == "selectblind"
        or at == "skipblind" or at == "cashout" then
        return _ov.COLORS.button
    end
    local k = tostring(kind or "other"):lower()
    if k == "play" or k == "play_hand" then
        return _ov.COLORS.play
    elseif k == "discard" then
        return _ov.COLORS.discard
    elseif k == "sell" then
        return _ov.COLORS.sell
    elseif k == "pack" then
        return _ov.COLORS.booster
    elseif k == "buy" or k == "shop" then
        return _ov.COLORS.buy
    elseif k == "use" then
        return _ov.COLORS.use
    end
    return _ov.COLORS.button
end

function _ov.clear_highlights()
    HUD._active_overlay_highlights = {}
end

function _ov.extract_node_rect(node)
    if type(node) ~= "table" then
        return nil
    end
    local tr = node.VT
    if type(tr) == "table" then
        local tx = tonumber(tr.x)
        local ty = tonumber(tr.y)
        local tw = tonumber(tr.w)
        local th = tonumber(tr.h)
        if _ov.is_finite_num(tx) and _ov.is_finite_num(ty)
            and _ov.is_finite_num(tw) and _ov.is_finite_num(th)
            and tw > 0 and th > 0
        then
            return tx, ty, tw, th
        end
    end
    tr = node.T
    if type(tr) == "table" then
        local tx = tonumber(tr.x)
        local ty = tonumber(tr.y)
        local tw = tonumber(tr.w)
        local th = tonumber(tr.h)
        if _ov.is_finite_num(tx) and _ov.is_finite_num(ty)
            and _ov.is_finite_num(tw) and _ov.is_finite_num(th)
            and tw > 0 and th > 0
        then
            return tx, ty, tw, th
        end
    end
    return nil
end

function _ov._card_screen_rect_inner(card, sw, sh)
    if type(card) ~= "table" or type(G) ~= "table" then
        return nil
    end
    local ts = tonumber(G.TILESIZE)
    local tsc = tonumber(G.TILESCALE)
    if not (_ov.is_finite_num(ts) and _ov.is_finite_num(tsc) and ts > 0 and tsc > 0) then
        return nil
    end
    local tx, ty, tw, th = _ov.extract_node_rect(card)
    if tx == nil then
        return nil
    end
    local scale = ts * tsc
    local room_tx = 0
    local room_ty = 0
    if type(G.ROOM) == "table" and type(G.ROOM.T) == "table" then
        local rx = tonumber(G.ROOM.T.x)
        local ry = tonumber(G.ROOM.T.y)
        if _ov.is_finite_num(rx) then room_tx = rx end
        if _ov.is_finite_num(ry) then room_ty = ry end
    end
    local px = (tx + room_tx) * scale
    local py = (ty + room_ty) * scale
    local pw = tw * scale
    local ph = th * scale
    if not (_ov.is_finite_num(px) and _ov.is_finite_num(py)
        and _ov.is_finite_num(pw) and _ov.is_finite_num(ph))
    then
        return nil
    end
    if pw < 4 or ph < 4 then
        return nil
    end
    local screen_w = tonumber(sw) or 1280
    local screen_h = tonumber(sh) or 720
    if (px + pw) < -20 or px > (screen_w + 20)
        or (py + ph) < -20 or py > (screen_h + 20)
    then
        return nil
    end
    return { x = px, y = py, w = pw, h = ph }
end

-- Pure read-only Balatro tile-to-pixel bounding box transform.
-- Prefers interpolated card.VT, falling back to logical card.T.
function _ov.card_screen_rect(card, sw, sh)
    local ok, rect = pcall(_ov._card_screen_rect_inner, card, sw, sh)
    if ok then
        return rect
    end
    return nil
end

function _ov.safe_area_card_at(area, idx0)
    if type(area) ~= "table" or type(area.cards) ~= "table" then
        return nil
    end
    local n = tonumber(idx0)
    if not _ov.is_finite_num(n) or n < 0 then
        return nil
    end
    local idx1 = math.floor(n) + 1
    if idx1 < 1 or idx1 > #area.cards then
        return nil
    end
    local card = area.cards[idx1]
    if type(card) ~= "table" then
        return nil
    end
    return card
end

function _ov.resolve_action(state, use_sticky)
    local st = type(state) == "table" and state or {}
    local sel = st.selected_action
    if type(sel) ~= "table" and use_sticky and type(HUD._sticky) == "table" then
        sel = HUD._sticky.selected_action
    end
    if type(sel) == "table" and type(sel.targets) == "table" then
        return {
            action_type = tostring(sel.action_type or "Unknown"),
            label = tostring(sel.label or "-"),
            prob = finite_number(sel.prob, nil, 0, 1),
            source = tostring(sel.source or "policy"):lower(),
            targets = _ov.normalize_targets(sel.targets),
            kind = tostring(st.action_kind or "other"),
        }
    end
    if type(st.top_actions) == "table" and type(st.top_actions[1]) == "table" then
        local t1 = st.top_actions[1]
        if type(t1.targets) == "table" then
            return {
                action_type = tostring(t1.action_type or "Unknown"),
                label = tostring(t1.label or "-"),
                prob = finite_number(t1.prob, nil, 0, 1),
                source = tostring(t1.source or "policy"):lower(),
                targets = _ov.normalize_targets(t1.targets),
                kind = tostring(st.action_kind or "other"),
            }
        end
    end
    -- Legacy fallback from target_area + target_indices + hand_targets
    local area = tostring(st.target_area or "none"):lower()
    local indices = type(st.target_indices) == "table" and st.target_indices or {}
    local htargets = type(st.hand_targets) == "table" and st.hand_targets or {}
    local targets = _ov.normalize_targets(nil)
    local kind = tostring(st.action_kind or "other"):lower()
    if area == "hand" then
        targets.hand = indices
    elseif area == "shop" then
        targets.shop_jokers = indices
    elseif area == "pack" then
        targets.pack_cards = indices
        targets.hand = htargets
    elseif area == "jokers" then
        targets.jokers = indices
    elseif area == "consumables" then
        targets.consumables = indices
        targets.hand = htargets
    end
    if kind == "reroll" then targets.button = "reroll"
    elseif kind == "next_round" then targets.button = "next_round"
    elseif kind == "cash_out" then targets.button = "cash_out"
    elseif kind == "select" then targets.button = "select_blind"
    elseif kind == "skip" and tostring(st.phase or ""):lower() == "blind_select" then
        targets.button = "skip_blind"
    end
    local has_any = targets.button ~= nil
        or #targets.hand > 0
        or #targets.shop_jokers > 0
        or #targets.shop_booster > 0
        or #targets.shop_vouchers > 0
        or #targets.pack_cards > 0
        or #targets.jokers > 0
        or #targets.consumables > 0
    if not has_any then
        return nil
    end
    return {
        action_type = kind,
        label = tostring(st.action_label or "-"),
        prob = nil,
        source = "policy",
        targets = targets,
        kind = kind,
    }
end

_ov.NON_INPUT_STATE_KEYS = {
    "HAND_PLAYED",
    "DRAW_TO_HAND",
    "NEW_ROUND",
    "PLAY_TAROT",
    "GAME_OVER",
    "SPLASH",
    "MENU",
    "TUTORIAL",
    "SANDBOX",
    "DEMO_CTA",
    "GAME_WON",
}

_ov.INPUT_PHASE_STATE_MAP = {
    { key = "SELECTING_HAND", bucket = "selecting_hand" },
    { key = "SHOP", bucket = "shop" },
    { key = "TAROT_PACK", bucket = "pack_opening" },
    { key = "PLANET_PACK", bucket = "pack_opening" },
    { key = "SPECTRAL_PACK", bucket = "pack_opening" },
    { key = "STANDARD_PACK", bucket = "pack_opening" },
    { key = "BUFFOON_PACK", bucket = "pack_opening" },
    { key = "SMODS_BOOSTER_OPENED", bucket = "pack_opening" },
    { key = "BOOSTER_OPENED", bucket = "pack_opening" },
    { key = "BLIND_SELECT", bucket = "blind_select" },
    { key = "ROUND_EVAL", bucket = "round_eval" },
}

_ov.PHASE_ALLOWED_ACTIONS = {
    selecting_hand = {
        playhand = true,
        play = true,
        discard = true,
        sellcard = true,
        sell = true,
        useconsumable = true,
        use = true,
        swapjokersright = true,
        swapjokersleft = true,
    },
    shop = {
        buycard = true,
        buyanduse = true,
        buy = true,
        openbooster = true,
        redeemvoucher = true,
        reroll = true,
        nextround = true,
        sellcard = true,
        sell = true,
        useconsumable = true,
        use = true,
        shop = true,
    },
    pack_opening = {
        pickpackcard = true,
        skippack = true,
        pack = true,
    },
    blind_select = {
        selectblind = true,
        skipblind = true,
        select = true,
        skip = true,
    },
    round_eval = {
        cashout = true,
        cash_out = true,
    },
}

function _ov.state_code_matches(g_state, expected)
    if g_state == nil or expected == nil then
        return false
    end
    local gn = tonumber(g_state)
    local en = tonumber(expected)
    if gn ~= nil and en ~= nil then
        return gn == en
    end
    return g_state == expected
end

-- Pure nil-safe mapping from G.STATE to an active input phase bucket.
-- Returns nil for non-input, animation, transition, menu, or unknown states.
function _ov.phase_bucket_for_g_state(g_state, g_states)
    if g_state == nil or type(g_states) ~= "table" then
        return nil
    end
    for i = 1, #_ov.NON_INPUT_STATE_KEYS do
        local key = _ov.NON_INPUT_STATE_KEYS[i]
        if _ov.state_code_matches(g_state, g_states[key]) then
            return nil
        end
    end
    for i = 1, #_ov.INPUT_PHASE_STATE_MAP do
        local entry = _ov.INPUT_PHASE_STATE_MAP[i]
        if _ov.state_code_matches(g_state, g_states[entry.key]) then
            return entry.bucket
        end
    end
    return nil
end

function _ov.action_token_from_hud_state(hud_state)
    if type(hud_state) ~= "table" then
        return ""
    end
    local sel = hud_state.selected_action
    if type(sel) == "table" and type(sel.action_type) == "string" then
        local t = trim_str(sel.action_type):lower()
        if t ~= "" and t ~= "unknown" then
            return t
        end
    end
    if type(hud_state.top_actions) == "table" and type(hud_state.top_actions[1]) == "table" then
        local t1 = hud_state.top_actions[1]
        if type(t1.action_type) == "string" then
            local t = trim_str(t1.action_type):lower()
            if t ~= "" and t ~= "unknown" then
                return t
            end
        end
    end
    if type(hud_state.action_kind) == "string" then
        return trim_str(hud_state.action_kind):lower()
    end
    return ""
end

function _ov.to_numeric(val)
    if val == nil then
        return nil
    end
    if type(val) == "number" then
        if _ov.is_finite_num(val) then
            return val
        end
        return nil
    end
    local tn = rawget(_G, "to_number")
    local tn_callable = (type(tn) == "function")
    if (not tn_callable) and type(tn) == "table" then
        local mt = getmetatable(tn)
        if type(mt) == "table" and type(mt.__call) == "function" then
            tn_callable = true
        end
    end
    if tn_callable then
        local ok, converted = pcall(tn, val)
        if ok and _ov.is_finite_num(converted) then
            return converted
        end
    end
    local n = tonumber(val)
    if _ov.is_finite_num(n) then
        return n
    end
    return nil
end

function _ov.has_play_cards(g_tbl)
    return type(g_tbl) == "table"
        and type(g_tbl.play) == "table"
        and type(g_tbl.play.cards) == "table"
        and #g_tbl.play.cards > 0
end

function _ov.is_blind_beaten(g_tbl)
    if type(g_tbl) ~= "table"
        or type(g_tbl.GAME) ~= "table"
        or type(g_tbl.GAME.blind) ~= "table"
    then
        return false
    end
    local blind_chips = _ov.to_numeric(g_tbl.GAME.blind.chips)
    if blind_chips == nil or blind_chips <= 0 then
        return false
    end
    local cur_chips = _ov.to_numeric(g_tbl.GAME.chips)
    if cur_chips == nil then
        return false
    end
    return cur_chips >= blind_chips
end

function _ov.is_transition_locked(g_tbl)
    if type(g_tbl) ~= "table" then
        return false
    end
    if g_tbl.STATE_COMPLETE == false then
        return true
    end
    if type(g_tbl.CONTROLLER) == "table" and g_tbl.CONTROLLER.locked == true then
        local is_game_paused = (type(g_tbl.SETTINGS) == "table" and g_tbl.SETTINGS.paused == true)
        if not is_game_paused then
            return true
        end
    end
    return false
end

function _ov.current_hand_count(g_tbl)
    if type(g_tbl) == "table"
        and type(g_tbl.hand) == "table"
        and type(g_tbl.hand.cards) == "table"
    then
        return #g_tbl.hand.cards
    end
    return nil
end

function _ov.explicit_payload_hand_count(hud_state)
    if type(hud_state) ~= "table" then
        return nil
    end
    if type(hud_state.hand_count) == "number"
        and _ov.is_finite_num(hud_state.hand_count)
        and hud_state.hand_count >= 0
    then
        return math.floor(hud_state.hand_count)
    end
    if type(hud_state.hand_size) == "number"
        and _ov.is_finite_num(hud_state.hand_size)
        and hud_state.hand_size >= 0
    then
        return math.floor(hud_state.hand_size)
    end
    return nil
end

function _ov.expected_hand_count(hud_state)
    local explicit_hc = _ov.explicit_payload_hand_count(hud_state)
    if explicit_hc ~= nil then
        return explicit_hc
    end
    if type(HUD._last_hand_count) == "number"
        and _ov.is_finite_num(HUD._last_hand_count)
        and HUD._last_hand_count >= 0
    then
        return math.floor(HUD._last_hand_count)
    end
    return nil
end

function _ov.is_stale_hand_mismatch(hud_state, g_tbl)
    local expected_hc = _ov.expected_hand_count(hud_state)
    if expected_hc == nil then
        return false
    end
    local cur_hc = _ov.current_hand_count(g_tbl)
    if cur_hc == nil then
        return false
    end
    return expected_hc ~= cur_hc
end

function _ov.action_sig_from_state(st)
    if type(st) ~= "table" then
        return ""
    end
    return table.concat({
        tostring(st.step),
        tostring(st.phase),
        tostring(st.last_action),
        tostring(st.action_label),
        tostring(st.target_area),
        tostring(#(st.target_indices or {})),
    }, "|")
end

function _ov.latch_hand_count(hud_state, g_tbl, action_sig_changed)
    if type(hud_state) ~= "table" then
        HUD._last_hand_count = nil
        return
    end
    local ph = trim_str(hud_state.phase or ""):lower()
    if ph ~= "selecting_hand" then
        HUD._last_hand_count = nil
        return
    end
    local g = g_tbl
    if g == nil then
        g = (type(G) == "table") and G or nil
    end
    if type(g) ~= "table" then
        g = nil
    end
    local explicit_hc = _ov.explicit_payload_hand_count(hud_state)
    local raw_status = normalize_status_raw(hud_state.status)
    local play_busy = _ov.has_play_cards(g)
    if action_sig_changed then
        if explicit_hc ~= nil then
            HUD._last_hand_count = explicit_hc
        elseif (not play_busy)
            and (not _ov.is_blind_beaten(g))
            and raw_status ~= "THINKING"
            and raw_status ~= "PAUSED"
            and raw_status ~= "DISCONNECTED"
            and raw_status ~= "WAITING"
            and raw_status ~= "WAIT"
            and raw_status ~= "LAUNCHING..."
            and raw_status ~= "LAUNCHING"
        then
            local cur_hc = _ov.current_hand_count(g)
            if cur_hc ~= nil and cur_hc > 0 then
                HUD._last_hand_count = cur_hc
            end
        end
    elseif explicit_hc ~= nil and not play_busy then
        HUD._last_hand_count = explicit_hc
    end
end

-- Pure nil-safe G.STATE phase gate for in-game overlay highlights.
-- Enforces:
--   1. Non-input / animation / transition states -> false (even when PAUSED=true)
--   2. nil g_state or nil/non-table g_states -> false
--   3. Play-animation, blind-beaten, STATE_COMPLETE/CONTROLLER.locked, and
--      stale hand-count guards (even when PAUSED=true)
--   4. THINKING + (active G.play.cards or stale hand count) -> false
--   5. 1:1 input phase <-> hud_state.phase / action_type match
--   6. Non-empty G.hand.cards for PlayHand/Discard when G.hand table exists
function _ov.should_render_overlay_highlight(hud_state, g_state, g_states, g_tbl)
    local bucket = _ov.phase_bucket_for_g_state(g_state, g_states)
    if bucket == nil then
        return false
    end
    if type(hud_state) ~= "table" then
        return false
    end
    local g = g_tbl
    if g == nil then
        g = (type(G) == "table") and G or nil
    end
    if type(g) ~= "table" then
        g = nil
    end
    if _ov.is_transition_locked(g) then
        return false
    end
    local status_up = trim_str(hud_state.status or ""):upper()
    if status_up == "THINKING" then
        if _ov.has_play_cards(g) or _ov.is_stale_hand_mismatch(hud_state, g) then
            return false
        end
    end
    if bucket == "selecting_hand" then
        if _ov.has_play_cards(g) then
            return false
        end
        if _ov.is_blind_beaten(g) then
            return false
        end
        if _ov.is_stale_hand_mismatch(hud_state, g) then
            return false
        end
    end
    local hud_phase = trim_str(hud_state.phase or ""):lower()
    if hud_phase == "" or hud_phase == "-" or hud_phase ~= bucket then
        return false
    end
    local at = _ov.action_token_from_hud_state(hud_state)
    local allowed = _ov.PHASE_ALLOWED_ACTIONS[bucket]
    if at ~= "" and at ~= "other" and at ~= "unknown" and at ~= "-" then
        if type(allowed) ~= "table" or allowed[at] ~= true then
            return false
        end
    end
    if bucket == "selecting_hand" and (at == "playhand" or at == "play" or at == "discard") then
        if g ~= nil and type(g.hand) == "table" then
            if type(g.hand.cards) ~= "table" or #g.hand.cards == 0 then
                return false
            end
        end
    end
    return true
end

function _ov.suppressed_reason(state, control, live, eval_res)
    local st = type(state) == "table" and state or {}
    local raw = normalize_status_raw(st.status)
    if raw == "DISCONNECTED" or raw == "LAUNCHING..." or raw == "LAUNCHING"
        or raw == "WAITING" or raw == "WAIT" or raw == "MENU"
        or raw == "MANUAL_WAIT" or raw == "AUTO:OFF" or raw == "AUTO_OFF"
    then
        return "inactive_status"
    end
    local lifecycle = tostring(st.lifecycle or ""):lower()
    if lifecycle == "menu" or lifecycle == "game_over" or lifecycle == "victory"
        or lifecycle == "overlay" or st.overlay_open == true
    then
        return "lifecycle_" .. lifecycle
    end
    if type(eval_res) == "table" then
        if eval_res.reset_run == true
            or eval_res.reason == "waiting" or eval_res.reason == "launching"
            or eval_res.reason == "disconnected" or eval_res.reason == "victory"
        then
            return tostring(eval_res.reason or "eval_clear")
        end
        if eval_res.reason == "mismatch" and eval_res.mismatch_field == "phase" then
            return "phase_transition"
        end
    end
    local state_phase = trim_str(st.phase or ""):lower()
    if type(live) == "table" and live.phase ~= nil and state_phase ~= "" and state_phase ~= "-" then
        local live_phase = trim_str(live.phase):lower()
        if live_phase ~= "" and live_phase ~= state_phase then
            return "phase_mismatch"
        end
    end
    local now_wall = HUD._get_wall_time_s()
    local upd = tonumber(st.updated_at) or 0
    if upd > 0 and now_wall > 0 and (now_wall - upd) > HUD.STALE_TIMEOUT_S then
        return "stale"
    end
    -- Hard G.STATE phase gate (applies even when PAUSED=true!).
    -- PAUSED preserves the last highlight ONLY while G.STATE is a valid input
    -- phase matching hud_state.phase.
    local g_tbl = (type(G) == "table") and G or nil
    if g_tbl == nil or g_tbl.STATE == nil or type(g_tbl.STATES) ~= "table" then
        return "g_state_nil"
    end
    local gate_state = st
    local is_paused = (type(control) == "table" and control.paused == true)
        or (st.paused == true)
        or (raw == "PAUSED")
    if is_paused and type(st.selected_action) ~= "table"
        and not (type(st.top_actions) == "table" and type(st.top_actions[1]) == "table")
        and type(HUD._sticky) == "table"
        and type(HUD._sticky.selected_action) == "table"
    then
        gate_state = {
            status = st.status,
            phase = HUD._sticky.phase or st.phase,
            hand_count = st.hand_count,
            hand_size = st.hand_size,
            selected_action = HUD._sticky.selected_action,
            top_actions = HUD._sticky.top_actions,
            action_kind = HUD._sticky.action_kind or st.action_kind,
        }
    end
    if not _ov.should_render_overlay_highlight(gate_state, g_tbl.STATE, g_tbl.STATES, g_tbl) then
        return "g_state_blocked"
    end
    return nil
end

function _ov.badge_text(act, role)
    if role == "pack_target" or role == "consumable_target" then
        return "TARGET"
    end
    local parts = {}
    if type(act.prob) == "number" then
        parts[#parts + 1] = string.format("%.0f%%", act.prob * 100.0)
    else
        local at = tostring(act.action_type or ""):upper()
        if at == "PLAYHAND" or at == "PLAY" then parts[#parts + 1] = "PLAY"
        elseif at == "DISCARD" then parts[#parts + 1] = "DISC"
        elseif at == "SELLCARD" or at == "SELL" then parts[#parts + 1] = "SELL"
        elseif at == "PICKPACKCARD" or at == "PACK" then parts[#parts + 1] = "PICK"
        elseif at == "USECONSUMABLE" or at == "USE" then parts[#parts + 1] = "USE"
        else parts[#parts + 1] = "AI" end
    end
    if act.source == "pimc" then
        parts[#parts + 1] = "PIMC"
    end
    return table.concat(parts, " ")
end

function _ov.build_items(state, live, eval_res, sw, sh, use_sticky)
    local reason = _ov.suppressed_reason(state, HUD.control, live, eval_res)
    if reason ~= nil then
        _ov.clear_highlights()
        return {}, reason
    end
    local st = type(state) == "table" and state or {}
    local cur_phase = trim_str((type(live) == "table" and live.phase) or st.phase or ""):lower()
    if HUD._last_highlight_phase ~= nil and cur_phase ~= "" and cur_phase ~= "-"
        and HUD._last_highlight_phase ~= cur_phase
        and type(eval_res) == "table" and eval_res.clear == true
    then
        _ov.clear_highlights()
        HUD._last_highlight_phase = cur_phase
        return {}, "phase_changed"
    end
    if cur_phase ~= "" and cur_phase ~= "-" then
        HUD._last_highlight_phase = cur_phase
        if cur_phase ~= "selecting_hand" then
            HUD._last_hand_count = nil
        end
    end

    local is_paused = (type(HUD.control) == "table" and HUD.control.paused == true)
        or (st.paused == true)
        or (normalize_status_raw(st.status) == "PAUSED")
    local act = _ov.resolve_action(st, use_sticky == true or is_paused)
    if not act then
        _ov.clear_highlights()
        return {}, "no_action"
    end

    local g_tbl = (type(G) == "table") and G or nil
    local items = {}
    local targets = act.targets
    local at_low = tostring(act.action_type or ""):lower()
    local is_pack_pick = (at_low == "pickpackcard" or at_low == "pack")
    local is_use_cons = (at_low == "useconsumable" or at_low == "use" or at_low == "buyanduse")

    local function push_area_items(area_name, area_obj, indices, role)
        if type(indices) ~= "table" or #indices == 0 then
            return
        end
        if type(area_obj) ~= "table" or type(area_obj.cards) ~= "table" then
            return
        end
        local area_len = #area_obj.cards
        if area_len == 0 then
            return
        end
        if area_name == "hand" and cur_phase == "selecting_hand" then
            if _ov.is_stale_hand_mismatch(st, g_tbl) then
                return
            end
        end
        local col = _ov.highlight_color(act.action_type, act.kind, role)
        local badge_txt = _ov.badge_text(act, role)
        local seen = {}
        for i = 1, #indices do
            local idx0 = tonumber(indices[i])
            if _ov.is_finite_num(idx0) and idx0 >= 0 then
                local k = math.floor(idx0)
                local idx1 = k + 1
                if idx1 >= 1 and idx1 <= area_len and not seen[k] then
                    seen[k] = true
                    local card = _ov.safe_area_card_at(area_obj, k)
                    if card then
                        local rect = _ov.card_screen_rect(card, sw, sh)
                        if rect then
                            items[#items + 1] = {
                                area = area_name,
                                index0 = k,
                                role = role or "primary",
                                x = rect.x,
                                y = rect.y,
                                w = rect.w,
                                h = rect.h,
                                color = col,
                                badge = badge_txt,
                                source = act.source,
                                action_type = act.action_type,
                            }
                        end
                    end
                end
            end
        end
    end

    if g_tbl then
        -- Dual-highlight support: pack_cards + target hand simultaneously,
        -- or consumeables + target hand simultaneously.
        push_area_items("pack_cards", g_tbl.pack_cards, targets.pack_cards, "primary")
        push_area_items("shop_jokers", g_tbl.shop_jokers, targets.shop_jokers, "primary")
        push_area_items("shop_booster", g_tbl.shop_booster, targets.shop_booster, "primary")
        push_area_items("shop_vouchers", g_tbl.shop_vouchers, targets.shop_vouchers, "primary")
        push_area_items("jokers", g_tbl.jokers, targets.jokers, "primary")
        push_area_items("consumeables", g_tbl.consumeables, targets.consumables, "primary")
        local hand_role = is_pack_pick and "pack_target"
            or (is_use_cons and "consumable_target" or "primary")
        push_area_items("hand", g_tbl.hand, targets.hand, hand_role)
    end

    if type(targets.button) == "string" and #targets.button > 0 then
        local bkey = targets.button:lower()
        local blabel = _ov.BUTTON_LABELS[bkey] or bkey:upper()
        local pct = (type(act.prob) == "number")
            and string.format("  %.0f%%", act.prob * 100.0)
            or ""
        local tag = (act.source == "pimc") and " [PIMC]" or ""
        local col = _ov.highlight_color(act.action_type, act.kind, "button")
        items[#items + 1] = {
            area = "button",
            button = bkey,
            role = "button",
            label = blabel .. pct .. tag,
            color = col,
            source = act.source,
            action_type = act.action_type,
        }
    end

    HUD._active_overlay_highlights = items
    return items, nil
end

function _ov._draw_inner(lg, font, ctx)
    if not (lg and type(lg.rectangle) == "function") then
        _ov.clear_highlights()
        return
    end
    local c = type(ctx) == "table" and ctx or {}
    local sw, sh = 1280, 720
    if type(lg.getDimensions) == "function" then
        sw, sh = lg.getDimensions()
    end
    local items = _ov.build_items(
        HUD.state,
        c.live,
        c.eval,
        sw,
        sh,
        c.use_sticky == true
    )
    if #items == 0 then
        return
    end
    local prev_r, prev_g, prev_b, prev_a = 1, 1, 1, 1
    if type(lg.getColor) == "function" then
        prev_r, prev_g, prev_b, prev_a = lg.getColor()
    end
    local prev_lw = nil
    if type(lg.getLineWidth) == "function" then
        prev_lw = lg.getLineWidth()
    end
    local alpha_scale = (c.use_sticky == true) and STICKY_DIM_ALPHA or 1.0
    local th = text_height(font)

        for i = 1, #items do
            local item = items[i]
            local col = item.color or _ov.COLORS.button
            if item.area == "button" then
                if type(lg.print) == "function" then
                    local lbl = tostring(item.label or "ACTION")
                    local pw = text_width(font, lbl) + 22
                    local ph = th + 10
                    local bx = math.max(8, (sw - pw) * 0.5)
                    local by = math.max(36, sh - ph - 18)
                    lg.setColor(0.08, 0.11, 0.16, 0.90 * alpha_scale)
                    lg.rectangle("fill", bx, by, pw, ph, 7, 7)
                    lg.setColor(col[1], col[2], col[3], 0.95 * alpha_scale)
                    if type(lg.setLineWidth) == "function" then
                        lg.setLineWidth(2.4)
                    end
                    lg.rectangle("line", bx, by, pw, ph, 7, 7)
                    lg.setColor(col[1], col[2], col[3], 1.0 * alpha_scale)
                    lg.print(lbl, bx + 11, by + 5)
                end
            else
                local rx, ry, rw, rh = item.x, item.y, item.w, item.h
                lg.setColor(col[1], col[2], col[3], 0.14 * alpha_scale)
                lg.rectangle("fill", rx, ry, rw, rh, 8, 8)
                lg.setColor(col[1], col[2], col[3], 0.36 * alpha_scale)
                if type(lg.setLineWidth) == "function" then
                    lg.setLineWidth(6.0)
                end
                lg.rectangle("line", rx - 2, ry - 2, rw + 4, rh + 4, 9, 9)
                lg.setColor(col[1], col[2], col[3], 0.96 * alpha_scale)
                if type(lg.setLineWidth) == "function" then
                    lg.setLineWidth(3.0)
                end
                lg.rectangle("line", rx, ry, rw, rh, 8, 8)
                local badge_txt = tostring(item.badge or "")
                if #badge_txt > 0 and type(lg.print) == "function" then
                    local bw = text_width(font, badge_txt) + 10
                    local bh = th + 4
                    local bx = math.max(2, math.min(sw - bw - 2, rx + (rw - bw) * 0.5))
                    local by = math.max(2, ry - bh - 2)
                    lg.setColor(0.06, 0.09, 0.14, 0.92 * alpha_scale)
                    lg.rectangle("fill", bx, by, bw, bh, 5, 5)
                    lg.setColor(col[1], col[2], col[3], 0.95 * alpha_scale)
                    if type(lg.setLineWidth) == "function" then
                        lg.setLineWidth(1.4)
                    end
                    lg.rectangle("line", bx, by, bw, bh, 5, 5)
                    lg.setColor(0.98, 0.99, 1.0, 1.0 * alpha_scale)
                    lg.print(badge_txt, bx + 5, by + 2)
                end
            end
        end

        if prev_lw ~= nil and type(lg.setLineWidth) == "function" then
            lg.setLineWidth(prev_lw)
        end
    if type(lg.setColor) == "function" then
        lg.setColor(prev_r, prev_g, prev_b, prev_a)
    end
end

function _ov.draw(lg, font, ctx)
    pcall(_ov._draw_inner, lg, font, ctx)
end

HUD._highlight_color_for_action = _ov.highlight_color
HUD._card_screen_rect = _ov.card_screen_rect
HUD._clear_overlay_highlights = _ov.clear_highlights
HUD._build_overlay_highlight_items = _ov.build_items
HUD._draw_action_highlights = _ov.draw

function HUD._cands_sig_matches(cache, cands)
    if cache.raw_cands ~= cands then
        return false
    end
    local n = type(cands) == "table" and #cands or 0
    if cache.raw_cands_n ~= n then
        return false
    end
    local lim = math.min(4, n)
    for i = 1, lim do
        local c = cands[i]
        local is_t = type(c) == "table"
        local lbl = is_t and c.label or nil
        local prob = is_t and c.prob or nil
        if cache["cl" .. i] ~= lbl or cache["cp" .. i] ~= prob then
            return false
        end
    end
    return true
end

function HUD._snapshot_cands_sig(cache, cands)
    cache.raw_cands = cands
    local n = type(cands) == "table" and #cands or 0
    cache.raw_cands_n = n
    local lim = math.min(4, n)
    for i = 1, lim do
        local c = cands[i]
        local is_t = type(c) == "table"
        cache["cl" .. i] = is_t and c.label or nil
        cache["cp" .. i] = is_t and c.prob or nil
    end
    for i = lim + 1, 4 do
        cache["cl" .. i] = nil
        cache["cp" .. i] = nil
    end
end

function HUD._actions_sig_matches(cache, actions)
    if cache.raw_actions ~= actions then
        return false
    end
    local n = type(actions) == "table" and #actions or 0
    if cache.raw_actions_n ~= n then
        return false
    end
    local lim = math.min(3, n)
    for i = 1, lim do
        local a = actions[i]
        local is_t = type(a) == "table"
        if cache["al" .. i] ~= (is_t and a.label or nil)
            or cache["ap" .. i] ~= (is_t and a.prob or nil)
            or cache["at" .. i] ~= (is_t and a.action_type or nil)
            or cache["as" .. i] ~= (is_t and a.source or nil)
            or cache["ar" .. i] ~= (is_t and a.rank or nil)
            or cache["aa" .. i] ~= (is_t and a.target_area or nil)
            or cache["ab" .. i] ~= (is_t and a.button_key or nil)
            or cache["ati" .. i] ~= (is_t and a.target_indices or nil)
            or cache["aht" .. i] ~= (is_t and a.hand_targets or nil)
        then
            return false
        end
    end
    return true
end

function HUD._snapshot_actions_sig(cache, actions)
    cache.raw_actions = actions
    local n = type(actions) == "table" and #actions or 0
    cache.raw_actions_n = n
    local lim = math.min(3, n)
    for i = 1, lim do
        local a = actions[i]
        local is_t = type(a) == "table"
        cache["al" .. i] = is_t and a.label or nil
        cache["ap" .. i] = is_t and a.prob or nil
        cache["at" .. i] = is_t and a.action_type or nil
        cache["as" .. i] = is_t and a.source or nil
        cache["ar" .. i] = is_t and a.rank or nil
        cache["aa" .. i] = is_t and a.target_area or nil
        cache["ab" .. i] = is_t and a.button_key or nil
        cache["ati" .. i] = is_t and a.target_indices or nil
        cache["aht" .. i] = is_t and a.hand_targets or nil
    end
    for i = lim + 1, 3 do
        cache["al" .. i] = nil
        cache["ap" .. i] = nil
        cache["at" .. i] = nil
        cache["as" .. i] = nil
        cache["ar" .. i] = nil
        cache["aa" .. i] = nil
        cache["ab" .. i] = nil
        cache["ati" .. i] = nil
        cache["aht" .. i] = nil
    end
end

function HUD._draw_cache_matches(cache, st, ctrl, ui, live, auto_on, sw, sh, now_s, now_wall)
    if not cache or not cache.valid then
        return false
    end
    local has_live = type(live) == "table"
    local tgt = HUD._action_target
    local has_tgt = type(tgt) == "table"
    if cache.sw ~= sw
        or cache.sh ~= sh
        or cache.compact ~= ui.compact
        or cache.mode ~= ctrl.mode
        or cache.ctrl_paused ~= ctrl.paused
        or cache.ctrl_pacing ~= ctrl.pacing
        or cache.ctrl_auto_restart ~= ctrl.auto_restart
        or cache.auto_on ~= auto_on
        or cache.last_receive_t ~= HUD._last_receive_t
        or cache.last_action_t ~= HUD._last_action_t
        or cache.idle_since_t ~= HUD._idle_since_t
        or cache.has_live ~= has_live
        or cache.has_tgt ~= has_tgt
    then
        return false
    end
    if has_live then
        if cache.live_phase ~= live.phase
            or cache.live_ante ~= live.ante
            or cache.live_round ~= live.round
            or cache.live_hands ~= live.hands_left
            or cache.live_discards ~= live.discards_left
            or cache.live_sig ~= live.hand_signature
        then
            return false
        end
    end
    if has_tgt then
        if cache.tgt_ref ~= tgt
            or cache.tgt_phase ~= tgt.phase
            or cache.tgt_ante ~= tgt.ante
            or cache.tgt_round ~= tgt.round
            or cache.tgt_hands ~= tgt.hands_left
            or cache.tgt_discards ~= tgt.discards_left
            or cache.tgt_sig ~= tgt.hand_signature
            or cache.tgt_akey ~= tgt.action_state_key
            or cache.tgt_skey ~= tgt.state_key
        then
            return false
        end
    end
    if cache.status ~= st.status
        or cache.lifecycle ~= st.lifecycle
        or cache.overlay_open ~= st.overlay_open
        or cache.overlay_kind ~= st.overlay_kind
        or cache.st_paused ~= st.paused
        or cache.st_auto_restart ~= st.auto_restart
        or cache.phase ~= st.phase
        or cache.ante ~= st.ante
        or cache.round ~= st.round
        or cache.hands_left ~= st.hands_left
        or cache.discards_left ~= st.discards_left
        or cache.hand_cards ~= st.hand_cards
        or cache.hand_signature ~= st.hand_signature
        or cache.action_state_key ~= st.action_state_key
        or cache.action_key ~= st.action_key
        or cache.state_key ~= st.state_key
        or cache.updated_at ~= st.updated_at
        or cache.action_updated_at ~= st.action_updated_at
        or cache.action_label ~= st.action_label
        or cache.last_action ~= st.last_action
        or cache.action_kind ~= st.action_kind
        or cache.p_win ~= st.p_win
        or cache.est_score ~= st.est_score
        or cache.is_lethal ~= st.is_lethal
        or cache.wins ~= st.wins
        or cache.losses ~= st.losses
        or cache.inference_ms ~= st.inference_ms
        or cache.review_status ~= st.review_status
        or cache.pacing_mode ~= st.pacing_mode
        or cache.state_source ~= st.state_source
        or cache.overlap_pimc_status ~= st.overlap_pimc_status
        or cache.overlap_pimc_active ~= st.overlap_pimc_active
        or cache.run_deck ~= st.run_deck
        or cache.run_stake ~= st.run_stake
        or cache.last_deck ~= st.last_deck
        or cache.last_stake ~= st.last_stake
        or cache.deck ~= st.deck
        or cache.stake ~= st.stake
        or cache.run_challenge ~= st.run_challenge
        or cache.lifecycle_fields_present ~= st.lifecycle_fields_present
        or cache.run_won ~= st.run_won
    then
        return false
    end
    if not HUD._cands_sig_matches(cache, st.top_candidates) then
        return false
    end
    if not HUD._actions_sig_matches(cache, st.top_actions) then
        return false
    end
    if cache.eval_has_age then
        local elapsed_s = now_s - cache.eval_now_s
        local elapsed_w = now_wall - cache.eval_now_wall
        if elapsed_s < 0 or elapsed_w < 0 then
            return false
        end
        local eff_age = cache.eval_age + math.max(elapsed_s, elapsed_w)
        if (cache.eval_age >= HUD.ACTION_STALE_S) ~= (eff_age >= HUD.ACTION_STALE_S) then
            return false
        end
    elseif cache.eval_now_wall ~= now_wall then
        return false
    end
    return true
end

function HUD._draw_cache_store(cache, st, ctrl, ui, live, auto_on, sw, sh, now_s, now_wall, eval, fresh_cands, fresh_top_actions, display_lines)
    cache.valid = true
    cache.sw = sw
    cache.sh = sh
    cache.compact = ui.compact
    cache.mode = ctrl.mode
    cache.ctrl_paused = ctrl.paused
    cache.ctrl_pacing = ctrl.pacing
    cache.ctrl_auto_restart = ctrl.auto_restart
    cache.auto_on = auto_on
    cache.last_receive_t = HUD._last_receive_t
    cache.last_action_t = HUD._last_action_t
    cache.idle_since_t = HUD._idle_since_t
    local has_live = type(live) == "table"
    cache.has_live = has_live
    if has_live then
        cache.live_phase = live.phase
        cache.live_ante = live.ante
        cache.live_round = live.round
        cache.live_hands = live.hands_left
        cache.live_discards = live.discards_left
        cache.live_sig = live.hand_signature
    end
    local tgt = HUD._action_target
    local has_tgt = type(tgt) == "table"
    cache.has_tgt = has_tgt
    if has_tgt then
        cache.tgt_ref = tgt
        cache.tgt_phase = tgt.phase
        cache.tgt_ante = tgt.ante
        cache.tgt_round = tgt.round
        cache.tgt_hands = tgt.hands_left
        cache.tgt_discards = tgt.discards_left
        cache.tgt_sig = tgt.hand_signature
        cache.tgt_akey = tgt.action_state_key
        cache.tgt_skey = tgt.state_key
    end
    cache.status = st.status
    cache.lifecycle = st.lifecycle
    cache.overlay_open = st.overlay_open
    cache.overlay_kind = st.overlay_kind
    cache.st_paused = st.paused
    cache.st_auto_restart = st.auto_restart
    cache.phase = st.phase
    cache.ante = st.ante
    cache.round = st.round
    cache.hands_left = st.hands_left
    cache.discards_left = st.discards_left
    cache.hand_cards = st.hand_cards
    cache.hand_signature = st.hand_signature
    cache.action_state_key = st.action_state_key
    cache.action_key = st.action_key
    cache.state_key = st.state_key
    cache.updated_at = st.updated_at
    cache.action_updated_at = st.action_updated_at
    cache.action_label = st.action_label
    cache.last_action = st.last_action
    cache.action_kind = st.action_kind
    cache.p_win = st.p_win
    cache.est_score = st.est_score
    cache.is_lethal = st.is_lethal
    cache.wins = st.wins
    cache.losses = st.losses
    cache.inference_ms = st.inference_ms
    cache.review_status = st.review_status
    cache.pacing_mode = st.pacing_mode
    cache.state_source = st.state_source
    cache.overlap_pimc_status = st.overlap_pimc_status
    cache.overlap_pimc_active = st.overlap_pimc_active
    cache.run_deck = st.run_deck
    cache.run_stake = st.run_stake
    cache.last_deck = st.last_deck
    cache.last_stake = st.last_stake
    cache.deck = st.deck
    cache.stake = st.stake
    cache.run_challenge = st.run_challenge
    cache.lifecycle_fields_present = st.lifecycle_fields_present
    cache.run_won = st.run_won
    HUD._snapshot_cands_sig(cache, st.top_candidates)
    HUD._snapshot_actions_sig(cache, st.top_actions)
    cache.eval_now_s = now_s
    cache.eval_now_wall = now_wall
    if type(eval) == "table" and type(eval.age) == "number" then
        cache.eval_has_age = true
        cache.eval_age = eval.age
    else
        cache.eval_has_age = false
        cache.eval_age = nil
    end
    cache.eval = eval
    cache.sanitized_cands = fresh_cands
    cache.copied_top_actions = fresh_top_actions
    cache.display_lines = display_lines
end

local function draw_hud()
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

    local now_s = get_time_s()
    local now_wall = HUD._get_wall_time_s()
    local auto_on = effective_auto_on()
    local live = read_live_game_snapshot()
    local badge = resolve_status_badge(HUD.state, HUD.control, {
        now_s = now_s,
        now_wall = now_wall,
        live = live,
        auto_on = auto_on,
    })

    local cache = HUD._draw_cache
    if type(cache) ~= "table" then
        cache = { valid = false, hits = 0, misses = 0 }
        HUD._draw_cache = cache
    end
    local cache_hit = HUD._draw_cache_matches(
        cache, HUD.state, HUD.control, HUD.ui, live, auto_on, sw, sh, now_s, now_wall
    )
    local eval
    local fresh_cands
    local fresh_top_actions
    local display_lines
    if cache_hit then
        cache.hits = (cache.hits or 0) + 1
        eval = cache.eval
        fresh_cands = cache.sanitized_cands
        fresh_top_actions = cache.copied_top_actions
        display_lines = cache.display_lines
    else
        cache.misses = (cache.misses or 0) + 1
        eval = evaluate_action_rows(HUD.state, {
            now_s = now_s,
            now_wall = now_wall,
            live = live,
            target = HUD._action_target,
            last_receive_s = HUD._last_receive_t,
            last_action_s = HUD._last_action_t,
            idle_since_s = HUD._idle_since_t,
            paused = HUD.control.paused,
            auto_on = auto_on,
        })
        fresh_cands = copy_sanitized_candidates(HUD.state.top_candidates)
        fresh_top_actions = _ov.copy_top_actions(HUD.state.top_actions)
        display_lines = build_display_lines()
        HUD._draw_cache_store(
            cache, HUD.state, HUD.control, HUD.ui, live, auto_on, sw, sh, now_s, now_wall,
            eval, fresh_cands, fresh_top_actions, display_lines
        )
    end

        local status = badge.label
        local sr, sg, sb = badge.r, badge.g, badge.b
        local lifecycle = tostring(HUD.state.lifecycle or ""):lower()
        local is_overlay = lifecycle == "overlay" or HUD.state.overlay_open == true
        local is_menu = lifecycle == "menu"
        local is_new_run = lifecycle == "new_run"
        local is_victory = lifecycle == "victory"
        local is_endless = lifecycle == "endless"
        local is_game_over = lifecycle == "game_over"
        local run_deck_disp = tostring(HUD.state.run_deck or HUD.state.last_deck or HUD.state.deck or "--")
        local run_stake_disp = tostring(HUD.state.run_stake or HUD.state.last_stake or HUD.state.stake or "--")
        local run_ctx_str = run_deck_disp .. "/" .. run_stake_disp
        local run_challenge_str = tostring(HUD.state.run_challenge or "")
        local run_challenge_suffix = run_challenge_str ~= "" and " · Ch" or ""

        -- Run-reset / disconnect / game_over / menu check resets sticky & anim cleanly.
        local did_reset = update_run_marker_and_maybe_reset(HUD.state, live, eval)
        local p_win = HUD.state.p_win
        if eval.reset_run then
            p_win = nil
        end

        -- Sync display p_win (use animated value when available, else immediate p_win).
        local disp_p_win = nil
        if (not eval.reset_run) and (not did_reset) then
            if type(HUD._anim.pwin_disp) == "number" then
                disp_p_win = HUD._anim.pwin_disp
            elseif type(p_win) == "number" then
                disp_p_win = math.max(0.0, math.min(1.0, p_win))
                HUD._anim.pwin_disp = disp_p_win
                HUD._anim.pwin_prev = disp_p_win
                HUD._display_p_win = disp_p_win
            end
        end

        local raw_act_label = current_action_display_label()
        local raw_act_kind = tostring(HUD.state.action_kind or "other")
        local clean_act_label = sanitize_display_text(raw_act_label, "")
        local has_valid_fresh_decision = (not eval.clear)
            and (not did_reset)
            and clean_act_label ~= ""
            and clean_act_label ~= "-"

        if has_valid_fresh_decision then
            HUD._sticky.action_label = clean_act_label
            HUD._sticky.action_kind = raw_act_kind
            local cur_sticky_phase = trim_str(HUD.state.phase or ""):lower()
            if cur_sticky_phase ~= "" and cur_sticky_phase ~= "-" then
                HUD._sticky.phase = cur_sticky_phase
            end
            if not cache_hit or HUD._sticky.top_candidates ~= fresh_cands then
                HUD._sticky.top_candidates = fresh_cands
            end
            if not cache_hit or HUD._sticky.top_actions ~= fresh_top_actions then
                HUD._sticky.top_actions = fresh_top_actions
            end
            if not cache_hit or cache.sticky_sel_ref ~= HUD.state.selected_action then
                HUD._sticky.selected_action = _ov.copy_selected_action(HUD.state.selected_action)
                cache.sticky_sel_ref = HUD.state.selected_action
            end
            if type(p_win) == "number" then
                HUD._sticky.p_win = p_win
            end
            if type(HUD.state.est_score) == "number" then
                HUD._sticky.est_score = HUD.state.est_score
            end
            HUD._sticky.is_lethal = HUD.state.is_lethal == true
            HUD._sticky.run_key = tostring(HUD.state.ante or 1) .. ":" .. tostring(HUD.state.round or 0)
        end

        -- Sticky Decision Pattern: during THINKING / mismatch / stale (not reset/paused/waiting),
        -- retain the last valid decision dimmed at 0.72 alpha with a compact THINKING... cue.
        local is_thinking_state = (badge.key == "THINKING")
        local sticky_eligible = (eval.sticky_allowed == true) or is_thinking_state
        local use_sticky = (not eval.reset_run)
            and (eval.reason ~= "paused")
            and (eval.reason ~= "waiting")
            and (eval.reason ~= "launching")
            and sticky_eligible
            and (type(HUD._sticky.action_label) == "string" and #HUD._sticky.action_label > 0)
            and (eval.clear or is_thinking_state)

        local eff_p_win = disp_p_win
        if eff_p_win == nil and use_sticky and type(HUD._sticky.p_win) == "number" then
            eff_p_win = HUD._sticky.p_win
        end
        if is_victory and HUD.state.run_won == true then
            eff_p_win = 1.0
        end
        local pwin_str = (type(eff_p_win) == "number")
            and string.format("%.0f%%", eff_p_win * 100.0)
            or "--"
        if eval.reset_run then
            pwin_str = "--"
        end
        local delta_flash_t = (not eval.reset_run) and (tonumber(HUD._anim.delta_flash_t) or 0) or 0
        local delta_val = tonumber(HUD._anim.pwin_delta) or 0
        local delta_str = nil
        local delta_alpha = 0
        local delta_pos = (delta_val >= 0)
        if delta_flash_t > 0 and math.abs(delta_val) >= DELTA_FLASH_MIN then
            delta_str = string.format("%+.0f%%", delta_val * 100.0)
            delta_alpha = delta_flash_alpha(delta_flash_t)
        end

        local auto_flag = auto_on and "ON" or "OFF"
        local wl_str = string.format("W%d/L%d", tonumber(HUD.state.wins) or 0, tonumber(HUD.state.losses) or 0)
        local ante_str = tostring(tonumber(HUD.state.ante) or 1)
        local round_str = tostring(math.floor(tonumber(HUD.state.round) or 0))
        local infer_str = string.format("%.0fms", tonumber(HUD.state.inference_ms) or 0)
        if eval.reset_run then
            wl_str = "W--/L--"
            ante_str = "--"
            round_str = "--"
            infer_str = "--"
        end
        -- Draw pure read-only in-game card/shop/pack/button highlights BEFORE
        -- the panel body so the panel always remains legible on top.
        _ov.draw(lg, prev_font, {
            live = live,
            eval = eval,
            badge = badge,
            use_sticky = use_sticky,
        })

        local eff_action_label = use_sticky and HUD._sticky.action_label or clean_act_label
        local eff_action_kind = use_sticky and (HUD._sticky.action_kind or "other") or raw_act_kind
        local eff_candidates = use_sticky
            and (HUD._sticky.top_candidates or {})
            or fresh_cands
        local eff_top_actions = use_sticky
            and (HUD._sticky.top_actions or {})
            or fresh_top_actions
        local eff_est_score = HUD.state.est_score
        if eff_est_score == nil and use_sticky then
            eff_est_score = HUD._sticky.est_score
        end
        local eff_is_lethal = (HUD.state.is_lethal == true)
            or (use_sticky and HUD._sticky.is_lethal == true)
        local show_score_line = (not eval.reset_run)
            and (not is_menu) and (not is_new_run) and (not is_victory) and (not is_game_over)
            and (type(eff_est_score) == "number")
            and ((not eval.clear) or use_sticky)
        local est_score_fmt = show_score_line and _ov.format_est_score(eff_est_score) or nil
        local score_line = nil
        if est_score_fmt then
            score_line = "Est " .. est_score_fmt
        end
        local show_top3_list = (not eval.reset_run)
            and (not is_menu) and (not is_new_run) and (not is_victory) and (not is_game_over)
            and ((not eval.clear) or use_sticky)
            and (#eff_top_actions > 0)
        local top3_lines
        if cache_hit
            and cache.top3_lines ~= nil
            and cache.top3_show == show_top3_list
            and cache.top3_use_sticky == use_sticky
            and cache.top3_action_kind == eff_action_kind
            and cache.top3_actions_ref == eff_top_actions
        then
            top3_lines = cache.top3_lines
        else
            top3_lines = {}
            if show_top3_list then
                for i = 1, math.min(3, #eff_top_actions) do
                    local a = eff_top_actions[i]
                    local pimc_tag = (a.source == "pimc") and " [PIMC]" or ""
                    local lbl = truncate(a.label or "-", 24)
                    local txt = string.format(
                        "%d. %s  %.0f%%%s",
                        a.rank or i,
                        lbl,
                        (tonumber(a.prob) or 0) * 100.0,
                        pimc_tag
                    )
                    top3_lines[#top3_lines + 1] = {
                        text = txt,
                        color = _ov.highlight_color(a.action_type, eff_action_kind, nil),
                        rank = a.rank or i,
                    }
                end
            end
            cache.top3_lines = top3_lines
            cache.top3_show = show_top3_list
            cache.top3_use_sticky = use_sticky
            cache.top3_action_kind = eff_action_kind
            cache.top3_actions_ref = eff_top_actions
        end
        local thinking_cue = is_overlay and "[HOLD]" or thinking_dots_label(now_s)
        local act_alpha = use_sticky and STICKY_DIM_ALPHA or 1.0
        local act_r, act_g, act_b = action_kind_color(eff_action_kind)

        local act_label = truncate(eff_action_label ~= "" and eff_action_label or "-", 32)
        local pacing = normalize_pacing(HUD.control.pacing) or "normal"
        local pacing_str = "Pacing " .. (pacing == "turbo" and "Turbo" or "Normal")
        local review_label = review_status_label(HUD.state.review_status)
        local source_line = display_lines.source_line
        local update_line = (HUD.update and HUD.update.line) or nil
        if type(update_line) ~= "string" or #update_line == 0 then
            update_line = nil
        end
        local specs = button_specs(HUD.ui.compact)
        local row_w = measure_button_specs(specs, prev_font)
        local btn_h = lh + 2
        local act_line = "Now: " .. act_label
        local cand_line = "Top: -"
        if use_sticky then
            act_line = "Now: " .. act_label .. "  " .. thinking_cue
            local cand_parts = {}
            for i = 1, math.min(2, #eff_candidates) do
                local c = eff_candidates[i]
                if type(c) == "table" and c.label then
                    cand_parts[#cand_parts + 1] = string.format(
                        "%s %.0f%%",
                        truncate(c.label, 18),
                        (tonumber(c.prob) or 0) * 100.0
                    )
                end
            end
            cand_line = (#cand_parts > 0) and ("Top: " .. table.concat(cand_parts, "  ·  ")) or "Top: -"
        elseif eval.clear then
            local safe_guidance = sanitize_display_text(eval.guidance, "Analyzing...")
            act_line = "Now: " .. safe_guidance
            cand_line = "Top: --"
        else
            local cand_parts = {}
            for i = 1, math.min(2, #eff_candidates) do
                local c = eff_candidates[i]
                if type(c) == "table" and c.label then
                    cand_parts[#cand_parts + 1] = string.format(
                        "%s %.0f%%",
                        truncate(c.label, 18),
                        (tonumber(c.prob) or 0) * 100.0
                    )
                end
            end
            cand_line = (#cand_parts > 0) and ("Top: " .. table.concat(cand_parts, "  ·  ")) or "Top: -"
        end
        if is_menu then
            act_line = "Now: Main menu - select run"
            cand_line = "Top: --"
        elseif is_new_run then
            act_line = "Now: New run · " .. run_ctx_str .. run_challenge_suffix
            cand_line = "Top: --"
        elseif is_victory then
            act_line = "Now: Victory · " .. run_ctx_str
            cand_line = auto_on and "Top: Restarting..." or "Top: Auto restart off"
        elseif is_game_over then
            local game_over_guid = sanitize_display_text(eval.guidance, "Game over - waiting")
            act_line = "Now: " .. game_over_guid
            cand_line = "Top: --"
        elseif is_overlay and not use_sticky then
            local overlay_guid = sanitize_display_text(eval.guidance, "Overlay open - held")
            act_line = "Now: " .. overlay_guid
            cand_line = "Top: --"
        elseif is_endless and eval.clear then
            act_line = "Now: Endless · A" .. tostring(HUD.state.ante or 1) .. " · " .. run_ctx_str
            cand_line = "Top: --"
        end
        local meta_line = string.format(
            "%s  ·  A%s R%s  ·  %s  ·  Auto:%s  ·  %s",
            wl_str,
            ante_str,
            round_str,
            infer_str,
            auto_flag,
            pacing_str
        )
        if review_label then
            meta_line = meta_line .. "  ·  " .. review_label
        end
        if HUD.state.lifecycle_fields_present == true then
            meta_line = meta_line .. "  ·  " .. run_deck_disp .. "/" .. run_stake_disp
            if run_challenge_str ~= "" then
                local ch_short = run_challenge_str
                if #ch_short > 12 then
                    ch_short = ch_short:sub(1, 12)
                end
                meta_line = meta_line .. "  ·  Ch:" .. ch_short
            end
            local life_labels = {
                victory = "Victory",
                endless = "Endless",
                new_run = "New run",
                overlay = "Overlay",
                menu = "Menu",
            }
            local life_label = life_labels[lifecycle]
            if life_label then
                meta_line = meta_line .. "  ·  " .. life_label
            end
        end

        local w, h, x, y
        local mini_cfg = nil
        if HUD.ui.compact then
            local bar_x, bar_y, bar_w, bar_h = compute_mini_bar_bounds(sw, sh)
            x, y, w, h = bar_x, bar_y, bar_w, bar_h

            local left_specs = { specs[1] }
            local right_specs = {}
            for i = 2, #specs do
                right_specs[#right_specs + 1] = specs[i]
            end

            local m_pad_x = MINI_PAD_X
            local b_pad_x = MINI_BTN_PAD_X
            local b_gap = MINI_BTN_GAP
            local z_gap = 8
            local dot_d = 8
            local dot_gap = 5
            local badge_text = status
            local badge_pad = 10
            local reserved_status_text_w = status_badge_reserved_text_width(prev_font)
            local status_w = dot_d + dot_gap + reserved_status_text_w + badge_pad
            local left_btn_w = measure_button_specs(left_specs, prev_font, b_pad_x, b_gap)
            local right_btns_w = measure_button_specs(right_specs, prev_font, b_pad_x, b_gap)
            local badge_gap = MINI_BADGE_GAP
            local min_lr = m_pad_x * 2 + status_w + badge_gap + left_btn_w + z_gap + right_btns_w
            local min_center_w = MINI_EVAL_W + MINI_EVAL_GAP + 80

            if min_lr > w or (min_lr + min_center_w + z_gap) > w then
                m_pad_x = MINI_TIGHT_PAD_X
                b_pad_x = MINI_TIGHT_BTN_PAD_X
                b_gap = MINI_TIGHT_BTN_GAP
                z_gap = 4
                badge_pad = 6
                status_w = dot_d + dot_gap + reserved_status_text_w + badge_pad
                left_btn_w = measure_button_specs(left_specs, prev_font, b_pad_x, b_gap)
                right_btns_w = measure_button_specs(right_specs, prev_font, b_pad_x, b_gap)
                min_lr = m_pad_x * 2 + status_w + badge_gap + left_btn_w + z_gap + right_btns_w
            end

            local show_badge_text = true
            local left_budget = left_btn_w
            local right_budget = right_btns_w
            if min_lr > w or (min_lr + min_center_w + z_gap) > w then
                -- Extreme narrow fallback: collapse badge text to dot-only first,
                -- then scale buttons proportionally so Left & Right never overlap.
                show_badge_text = false
                status_w = dot_d + 2
                local avail_btns = math.max(0, w - m_pad_x * 2 - status_w - badge_gap - z_gap)
                local total_btns = left_btn_w + right_btns_w
                if total_btns > 0 and avail_btns < total_btns then
                    local ratio = avail_btns / total_btns
                    left_budget = math.floor(left_btn_w * ratio)
                    right_budget = math.max(0, avail_btns - left_budget)
                end
            end

            -- Build Center Live Info segments: Win XX% | <top-1> [(2nd: <cand2>)]
            -- Win label, separator `|`, and action text are drawn as separate
            -- segments at fixed x anchors (Win label origin + reserved max width
            -- `Win 100%` + constant pixel gaps). Their positions never depend on
            -- the rendered width of the current Win token (proportional-safe).
            -- THINKING progress is conveyed by the pulsing left status dot only;
            -- no duplicate trailing THINKING dots are appended to center text.
            local win_token = pwin_str
            if eval.reset_run then
                win_token = "--"
            end
            if is_new_run and type(HUD.state.p_win) ~= "number" then
                win_token = "--"
            elseif is_victory then
                win_token = (HUD.state.run_won == true) and "100%" or pwin_str
            end
            local center_action
            local center_action_with_c2 = nil
            if eval.reset_run then
                center_action = sanitize_display_text(eval.guidance, "Agent offline")
            elseif use_sticky then
                local top1_label = eff_action_label
                center_action = top1_label
                local c2_label = nil
                for i = 1, math.min(3, #eff_candidates) do
                    local c = eff_candidates[i]
                    if type(c) == "table" and c.label then
                        local lbl = tostring(c.label)
                        if lbl ~= top1_label then
                            c2_label = truncate(lbl, 16)
                            break
                        end
                    end
                end
                if c2_label and #c2_label > 0 then
                    center_action_with_c2 = top1_label .. " (2nd: " .. c2_label .. ")"
                end
            elseif eval.clear then
                center_action = sanitize_display_text(eval.guidance, "Analyzing...")
            else
                local top1_label = eff_action_label ~= "" and eff_action_label or "-"
                center_action = top1_label
                local c2_label = nil
                for i = 1, math.min(3, #eff_candidates) do
                    local c = eff_candidates[i]
                    if type(c) == "table" and c.label then
                        local lbl = tostring(c.label)
                        if lbl ~= top1_label then
                            c2_label = truncate(lbl, 16)
                            break
                        end
                    end
                end
                if c2_label and #c2_label > 0 then
                    center_action_with_c2 = top1_label .. " (2nd: " .. c2_label .. ")"
                end
            end
            if is_menu then
                center_action = "Menu · Select run"
                center_action_with_c2 = nil
            elseif is_new_run then
                center_action = "New run · " .. run_ctx_str .. run_challenge_suffix
                center_action_with_c2 = nil
            elseif is_victory then
                center_action = "Victory · " .. run_ctx_str
                center_action_with_c2 = nil
            elseif is_overlay and not use_sticky then
                center_action = sanitize_display_text(eval.guidance, "Overlay open - held")
                center_action_with_c2 = nil
            elseif is_game_over then
                center_action = sanitize_display_text(eval.guidance, "Game over - waiting")
                center_action_with_c2 = nil
            elseif is_endless and eval.clear then
                center_action = "Endless · A" .. tostring(HUD.state.ante or 1) .. " · " .. run_ctx_str
                center_action_with_c2 = nil
            end

            mini_cfg = {
                m_pad_x = m_pad_x,
                b_pad_x = b_pad_x,
                b_gap = b_gap,
                badge_gap = badge_gap,
                z_gap = z_gap,
                dot_d = dot_d,
                dot_gap = dot_gap,
                dot_alpha = thinking_dot_pulse_alpha(now_s, badge.key == "THINKING"),
                badge_text = badge_text,
                badge_pad = badge_pad,
                show_badge_text = show_badge_text,
                status_w = status_w,
                left_specs = left_specs,
                right_specs = right_specs,
                left_budget = left_budget,
                right_budget = right_budget,
                eval_w = MINI_EVAL_W,
                eval_gap = MINI_EVAL_GAP,
                win_sep_gap = MINI_WIN_SEP_GAP,
                win_max_w = win_label_reserved_width(prev_font),
                win_prefix = "Win ",
                win_token = win_token,
                center_base = center_action,
                center_with_c2 = center_action_with_c2,
            }
        else
            local header_w = text_width(prev_font, status) + 28
                + text_width(prev_font, "Win " .. pwin_str) + 18
            local top3_max_w = 0
            for i = 1, #top3_lines do
                local tw = text_width(prev_font, top3_lines[i].text)
                if tw > top3_max_w then top3_max_w = tw end
            end
            local score_w = score_line
                and (text_width(prev_font, score_line) + (eff_is_lethal and 62 or 0))
                or 0
            local max_w = math.max(
                header_w,
                text_width(prev_font, act_line),
                #top3_lines > 0 and top3_max_w or text_width(prev_font, cand_line),
                score_w,
                text_width(prev_font, meta_line),
                text_width(prev_font, source_line),
                text_width(prev_font, update_line or ""),
                row_w
            )
            w = math.min(math.max(300, max_w + pad_x * 2 + 8), math.max(300, sw - 20))
            local top_rows_h = (#top3_lines > 0) and (#top3_lines * lh) or lh
            local score_row_h = score_line and lh or 0
            -- Full panel: header + 8px bar + optional Est/LETHAL + Now + Top-3/Top + meta + update + source + button footer
            h = pad_y * 2 + (lh + 2) + 14 + score_row_h + lh + top_rows_h + (lh + 2)
                + (update_line and (lh + 2) or 0) + lh + btn_h
            if type(HUD.ui.x) ~= "number" then
                HUD.ui.x = math.max(10, sw - w - 14)
            end
            if type(HUD.ui.y) ~= "number" then
                HUD.ui.y = 12
            end
            x = math.min(math.max(6, HUD.ui.x), math.max(6, sw - w - 6))
            y = math.min(math.max(6, HUD.ui.y), math.max(6, sh - h - 6))
        end

        HUD.ui.x = x
        HUD.ui.y = y
        HUD.ui.w = w
        HUD.ui.h = h
        HUD.ui.header_h = HUD.ui.compact and h or (lh + pad_y)

        -- Drop shadow
        local radius = HUD.ui.compact and 6 or 10
        lg.setColor(0.0, 0.0, 0.0, 0.42)
        lg.rectangle("fill", x + (HUD.ui.compact and 1 or 3), y + (HUD.ui.compact and 2 or 4), w, h, radius, radius)

        -- Balatro-native slate-navy card body + rounded border
        lg.setColor(0.10, 0.13, 0.19, 0.90)
        lg.rectangle("fill", x, y, w, h, radius, radius)
        lg.setColor(0.34, 0.48, 0.66, 0.85)
        lg.setLineWidth(HUD.ui.compact and 1.2 or 2.0)
        lg.rectangle("line", x, y, w, h, radius, radius)

        local bar_pwin = eff_p_win
        if eval.reset_run then
            bar_pwin = nil
        end
        if is_victory and HUD.state.run_won == true then
            bar_pwin = 1.0
        end
        local wr, wg, wb = win_bar_color(bar_pwin)

        if HUD.ui.compact then
            local th = text_height(prev_font)
            local text_y = y + math.max(0, (h - th) * 0.5)
            local mini_btn_h = math.max(16, h - 4)
            local by = y + (h - mini_btn_h) * 0.5
            local lx = x + mini_cfg.m_pad_x

            -- LEFT ZONE: status dot/badge + [F5] mode cycle button
            if mini_cfg.show_badge_text then
                local pill_h = math.max(16, math.min(h - 4, th + 6))
                local pill_y = y + (h - pill_h) * 0.5
                lg.setColor(sr, sg, sb, 0.22)
                lg.rectangle("fill", lx, pill_y, mini_cfg.status_w, pill_h, 5, 5)
                lg.setColor(sr, sg, sb, 0.95)
                lg.setLineWidth(1.1)
                lg.rectangle("line", lx, pill_y, mini_cfg.status_w, pill_h, 5, 5)
                local dot_cx = lx + mini_cfg.badge_pad * 0.5 + mini_cfg.dot_d * 0.5
                local dot_cy = y + h * 0.5
                lg.setColor(sr, sg, sb, mini_cfg.dot_alpha or 1.0)
                if type(lg.circle) == "function" then
                    lg.circle("fill", dot_cx, dot_cy, mini_cfg.dot_d * 0.5)
                end
                lg.setColor(0.95, 0.97, 1.0, 1.0)
                lg.print(
                    mini_cfg.badge_text,
                    lx + mini_cfg.badge_pad * 0.5 + mini_cfg.dot_d + mini_cfg.dot_gap,
                    text_y
                )
            else
                local dot_cx = lx + mini_cfg.dot_d * 0.5
                local dot_cy = y + h * 0.5
                lg.setColor(sr, sg, sb, mini_cfg.dot_alpha or 1.0)
                if type(lg.circle) == "function" then
                    lg.circle("fill", dot_cx, dot_cy, mini_cfg.dot_d * 0.5)
                end
            end
            lx = lx + mini_cfg.status_w + mini_cfg.badge_gap

            local left_rects = draw_button_row(
                lg,
                prev_font,
                lx,
                by,
                mini_btn_h,
                mini_cfg.left_specs,
                mini_cfg.b_pad_x,
                mini_cfg.b_gap,
                mini_cfg.left_budget
            )
            local left_end = lx + mini_cfg.left_budget
            if #left_rects > 0 then
                left_end = left_rects[#left_rects].x + left_rects[#left_rects].w
            end

            -- RIGHT ZONE: right-aligned [F6]..[F10] option buttons
            local right_start = math.max(
                left_end + mini_cfg.z_gap,
                x + w - mini_cfg.m_pad_x - mini_cfg.right_budget
            )
            local right_rects = draw_button_row(
                lg,
                prev_font,
                right_start,
                by,
                mini_btn_h,
                mini_cfg.right_specs,
                mini_cfg.b_pad_x,
                mini_cfg.b_gap,
                mini_cfg.right_budget
            )

            -- CENTER ZONE: fixed-x inline win-rate gauge + Win XX% | <action> + optional Δ flash.
            -- All x anchors are structural constants (independent of the rendered
            -- width of the current Win token): gauge at center_x, Win label at
            -- win_x, separator at sep_x = win_x + max("Win 100%") + gap, and
            -- action text at action_x = sep_x + w("|") + gap. This prevents any
            -- 1px shift even with proportional fonts.
            local center_x = left_end + mini_cfg.z_gap
            local center_right = right_start - mini_cfg.z_gap
            local center_avail_w = center_right - center_x
            local eval_w = mini_cfg.eval_w
            local eval_gap = mini_cfg.eval_gap
            if center_avail_w > eval_w + eval_gap then
                local delta_gap = 5
                local win_x = center_x + eval_w + eval_gap
                local sep_x = win_x + mini_cfg.win_max_w + mini_cfg.win_sep_gap
                local sep_w = text_width(prev_font, "|")
                local action_x = sep_x + sep_w + mini_cfg.win_sep_gap
                local base_text_w = text_width(prev_font, mini_cfg.center_base)
                local c2_text_w = mini_cfg.center_with_c2
                    and text_width(prev_font, mini_cfg.center_with_c2)
                    or nil
                local raw_delta_w = (delta_str and delta_alpha > 0)
                    and text_width(prev_font, delta_str)
                    or 0

                local text_avail_w = math.max(0, center_right - action_x)
                local delta_w = 0
                if raw_delta_w > 0 and (text_avail_w - raw_delta_w - delta_gap) >= base_text_w then
                    delta_w = raw_delta_w
                    text_avail_w = text_avail_w - delta_w - delta_gap
                end

                local candidate = mini_cfg.center_base
                if c2_text_w and c2_text_w <= text_avail_w then
                    candidate = mini_cfg.center_with_c2
                end
                local center_text = ellipsize_text_to_width(prev_font, candidate, text_avail_w)
                local draw_w = (#center_text > 0) and text_width(prev_font, center_text) or 0

                local gauge_h = math.min(16, math.max(10, h - 10))
                local gauge_y = y + (h - gauge_h) * 0.5
                lg.setColor(0.18, 0.23, 0.31, 0.95)
                lg.rectangle("fill", center_x, gauge_y, eval_w, gauge_h, 3, 3)
                if type(bar_pwin) == "number" then
                    local frac = math.max(0, math.min(1, bar_pwin))
                    local fill_w = eval_w * frac
                    if fill_w > 0 then
                        lg.setColor(wr, wg, wb, 0.95)
                        lg.rectangle("fill", center_x, gauge_y, fill_w, gauge_h, 3, 3)
                    end
                end

                local use_muted = eval.reset_run or (eval.clear and not is_victory and not is_overlay)
                if is_victory then
                    local vc = HUD.PALETTE.emerald
                    lg.setColor(vc[1], vc[2], vc[3], 0.98)
                elseif use_muted then
                    local mc = HUD.PALETTE.muted
                    lg.setColor(mc[1], mc[2], mc[3], 0.96)
                elseif use_sticky then
                    lg.setColor(act_r, act_g, act_b, STICKY_DIM_ALPHA)
                else
                    lg.setColor(act_r, act_g, act_b, 0.98)
                end
                -- Keep `Win` prefix at its fixed origin and right-align the
                -- numeric token inside the reserved `Win 100%` box so the
                -- visible gap before `|` is identical for 7%/42%/100%/-- even
                -- with proportional glyph widths. Position anchors never depend
                -- on the rendered width of the token.
                local token_w = text_width(prev_font, mini_cfg.win_token)
                local token_x = win_x + math.max(0, mini_cfg.win_max_w - token_w)
                local prefix_draw = clip_text_to_width(
                    prev_font,
                    mini_cfg.win_prefix,
                    math.max(0, center_right - win_x)
                )
                if #prefix_draw > 0 then
                    lg.print(prefix_draw, win_x, text_y)
                end
                local token_draw = clip_text_to_width(
                    prev_font,
                    mini_cfg.win_token,
                    math.max(0, center_right - token_x)
                )
                if #token_draw > 0 and token_x <= center_right + 0.01 then
                    lg.print(token_draw, token_x, text_y)
                end
                if sep_x + sep_w <= center_right + 0.01 then
                    lg.print("|", sep_x, text_y)
                end
                if #center_text > 0 and action_x <= center_right + 0.01 then
                    lg.print(center_text, action_x, text_y)
                end

                if delta_w > 0 and delta_str then
                    local dc = delta_pos and HUD.PALETTE.emerald or HUD.PALETTE.coral
                    lg.setColor(dc[1], dc[2], dc[3], delta_alpha)
                    lg.print(delta_str, action_x + draw_w + delta_gap, text_y)
                end
            end

            -- Combine button hitboxes in canonical order [f5, f6, f7, f8, f9, f10]
            local combined = {}
            for i = 1, #left_rects do
                combined[#combined + 1] = left_rects[i]
            end
            for i = 1, #right_rects do
                combined[#combined + 1] = right_rects[i]
            end
            HUD.ui.buttons = combined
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
            lg.setColor(0.95, 0.97, 1.0, 1.0)
            lg.print(status, x + pad_x + 9, cy)

            local win_txt = "Win " .. pwin_str
            local win_x = x + w - text_width(prev_font, win_txt) - pad_x
            if delta_str and delta_alpha > 0 then
                local dw = text_width(prev_font, delta_str)
                local dc = delta_pos and HUD.PALETTE.emerald or HUD.PALETTE.coral
                lg.setColor(dc[1], dc[2], dc[3], delta_alpha)
                lg.print(delta_str, x + w - dw - pad_x, cy)
                win_x = win_x - dw - 6
            end
            lg.setColor(wr, wg, wb, 1.0)
            lg.print(win_txt, win_x, cy)
            cy = cy + lh + 2

            -- Win% progress bar (continuous 3-stop RGB ramp + smooth lerp)
            local bar_w = w - pad_x * 2
            local bar_h = 8
            lg.setColor(0.18, 0.23, 0.31, 0.95)
            lg.rectangle("fill", x + pad_x, cy, bar_w, bar_h, 4, 4)
            if type(bar_pwin) == "number" then
                local frac = math.max(0, math.min(1, bar_pwin))
                lg.setColor(wr, wg, wb, 0.95)
                lg.rectangle("fill", x + pad_x, cy, bar_w * frac, bar_h, 4, 4)
            end
            cy = cy + bar_h + 6

            -- Optional Est score + LETHAL badge row
            if score_line then
                lg.setColor(0.84, 0.90, 0.98, use_sticky and STICKY_DIM_ALPHA or 0.96)
                lg.print(score_line, x + pad_x, cy)
                if eff_is_lethal then
                    local lw = text_width(prev_font, "LETHAL") + 12
                    local lbx = x + pad_x + text_width(prev_font, score_line) + 8
                    local lbh = math.max(14, lh - 3)
                    lg.setColor(0.22, 0.90, 0.45, 0.28)
                    lg.rectangle("fill", lbx, cy - 1, lw, lbh, 4, 4)
                    lg.setColor(0.22, 0.90, 0.45, 0.96)
                    lg.setLineWidth(1.2)
                    lg.rectangle("line", lbx, cy - 1, lw, lbh, 4, 4)
                    lg.setColor(0.29, 0.96, 0.56, 1.0)
                    lg.print("LETHAL", lbx + 6, cy)
                end
                cy = cy + lh
            end

            -- Current action / sticky decision (dimmed 0.72) / guidance
            if is_victory then
                local vc = HUD.PALETTE.emerald
                lg.setColor(vc[1], vc[2], vc[3], 1.0)
            elseif use_sticky then
                lg.setColor(act_r, act_g, act_b, act_alpha)
            elseif eval.clear then
                local mc = HUD.PALETTE.muted
                lg.setColor(mc[1], mc[2], mc[3], 1.0)
            else
                lg.setColor(act_r, act_g, act_b, 1.0)
            end
            lg.print(act_line, x + pad_x, cy)
            cy = cy + lh

            -- Top-3 ranked actions with probabilities & [PIMC] tag, or legacy Top-2 line
            if #top3_lines > 0 then
                for i = 1, #top3_lines do
                    local row = top3_lines[i]
                    local rc = row.color or { 0.74, 0.85, 0.98 }
                    local ra = (i == 1) and 0.98 or 0.82
                    if use_sticky then
                        ra = ra * STICKY_DIM_ALPHA
                    end
                    lg.setColor(rc[1], rc[2], rc[3], ra)
                    lg.print(row.text, x + pad_x, cy)
                    cy = cy + lh
                end
            else
                if use_sticky then
                    lg.setColor(0.74, 0.85, 0.98, STICKY_DIM_ALPHA)
                else
                    lg.setColor(0.74, 0.85, 0.98, 0.95)
                end
                lg.print(cand_line, x + pad_x, cy)
                cy = cy + lh
            end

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

            -- Source/engine line (Exporter/BalatroBot + Overlap PIMC state)
            lg.setColor(0.66, 0.78, 0.94, 0.88)
            lg.print(source_line, x + pad_x, cy)
            cy = cy + lh

            -- Interactive button footer (F6..F10)
            HUD.ui.buttons = draw_button_row(lg, prev_font, x + pad_x, cy, btn_h, specs)
        end

        if prev_font then
            lg.setFont(prev_font)
        end
        lg.setColor(r, g, b, a)
end

HUD._draw_hud_inner = draw_hud
HUD._draw_hud = function()
    pcall(draw_hud)
end

local function trigger_shortcut(key)
    local consumed = false
    pcall(function()
        key = tostring(key or ""):lower()
        if key == "f5" then
            if not HUD.ui.prefs_loaded then
                load_ui_prefs()
            end
            HUD.control.mode = cycle_mode(HUD.control.mode)
            HUD.control.mode_seq = math.floor(finite_number((HUD.control.mode_seq or 0) + 1, 1, 0, 1000000000))
            HUD.state.mode = HUD.control.mode
            write_control_file()
        elseif key == "f6" then
            if not HUD.ui.prefs_loaded then
                load_ui_prefs()
            end
            local cur = normalize_pacing(HUD.control.pacing) or "normal"
            HUD.control.pacing = (cur == "turbo") and "normal" or "turbo"
            write_control_file()
        elseif key == "f7" then
            if not HUD.ui.compact then
                if type(HUD.ui.x) == "number" then
                    HUD._full_x = HUD.ui.x
                end
                if type(HUD.ui.y) == "number" then
                    HUD._full_y = HUD.ui.y
                end
            end
            HUD.ui.compact = not HUD.ui.compact
            HUD.control.compact = HUD.ui.compact
            if not HUD.ui.compact then
                HUD.ui.x = (type(HUD.control.hud_x) == "number") and HUD.control.hud_x or HUD._full_x
                HUD.ui.y = (type(HUD.control.hud_y) == "number") and HUD.control.hud_y or HUD._full_y
            end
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
            if type(HUD.launch_agent) == "function" then
                HUD.launch_agent(true)
            else
                launch_agent(true)
            end
        elseif key == "space" or key == " " then
            consumed = handle_space_confirm(get_time_s()) == true
        end
    end)
    return consumed
end
HUD._trigger_shortcut = trigger_shortcut

local function handle_keypressed(key)
    return trigger_shortcut(key)
end
HUD._handle_keypressed = handle_keypressed

local function point_in_rect(px, py, rect)
    return type(rect) == "table"
        and px >= rect.x and px <= (rect.x + rect.w)
        and py >= rect.y and py <= (rect.y + rect.h)
end

local function find_button_at(mx, my)
    local buttons = HUD.ui.buttons or {}
    for i = 1, #buttons do
        if point_in_rect(mx, my, buttons[i]) then
            return buttons[i]
        end
    end
    return nil
end

local function point_in_hud(mx, my)
    if type(HUD.ui.x) ~= "number" or type(HUD.ui.y) ~= "number" then
        return false
    end
    local w = tonumber(HUD.ui.w) or 0
    local h = tonumber(HUD.ui.h) or 0
    if w <= 0 or h <= 0 then
        return false
    end
    return mx >= HUD.ui.x and mx <= (HUD.ui.x + w)
        and my >= HUD.ui.y and my <= (HUD.ui.y + h)
end

local function handle_mousepressed(mx, my, button)
    local consumed = false
    pcall(function()
        if type(HUD.ui.x) ~= "number" or type(HUD.ui.y) ~= "number" then
            return
        end
        local inside = point_in_hud(mx, my)
        if button == 1 then
            local btn = find_button_at(mx, my)
            if btn and inside then
                HUD.ui.pressed_button = btn.key
                HUD.ui.pointer_captured = true
                consumed = true
                trigger_shortcut(btn.key)
                return
            end
            if (not HUD.ui.compact) and inside and my <= (HUD.ui.y + (HUD.ui.header_h or 0)) then
                HUD.ui.dragging = true
                HUD.ui.drag_dx = mx - HUD.ui.x
                HUD.ui.drag_dy = my - HUD.ui.y
                consumed = true
                HUD.ui.pointer_captured = true
            elseif inside then
                consumed = true
                HUD.ui.pointer_captured = true
            end
        elseif inside then
            -- Consume non-left clicks over the HUD as well (no click-through).
            consumed = true
        end
    end)
    return consumed
end
HUD._handle_mousepressed = handle_mousepressed

local function handle_mousemoved(mx, my)
    pcall(function()
        if not HUD.ui.dragging then
            return
        end
        HUD.ui.x = mx - HUD.ui.drag_dx
        HUD.ui.y = my - HUD.ui.drag_dy
    end)
end
HUD._handle_mousemoved = handle_mousemoved

local function handle_mousereleased(mx, my, button)
    local consumed = false
    pcall(function()
        if HUD.ui.pointer_captured or HUD.ui.dragging then
            consumed = true
        elseif point_in_hud(mx, my) then
            consumed = true
        end
        if button == 1 and HUD.ui.dragging then
            HUD.ui.dragging = false
            HUD.control.hud_x = HUD.ui.x
            HUD.control.hud_y = HUD.ui.y
            write_control_file()
        end
        if button == 1 then
            HUD.ui.pressed_button = nil
        end
        HUD.ui.pointer_captured = false
    end)
    return consumed
end
HUD._handle_mousereleased = handle_mousereleased

-- BalatroBot v1.5.2 start.lua compatibility shim.
--
-- On current Steamodded, G.FUNCS.setup_run() can reset G.GAME without creating
-- G.GAME.viewed_back (upstream coder/balatrobot#244). BalatroBot's start.lua
-- (v1.5.2 line 116) then unconditionally calls G.GAME.viewed_back:change_to(),
-- failing even on a freshly launched game and on every auto-restart. Wrap
-- setup_run so G.GAME.viewed_back is restored right after setup_run whenever it
-- is missing; vanilla behavior is preserved when viewed_back already exists.
local function ensure_balatrobot_viewed_back()
    local g = rawget(_G, "G")
    if type(g) ~= "table" or type(g.GAME) ~= "table" then
        return false
    end
    local game = g.GAME
    local viewed = game.viewed_back
    if type(viewed) == "table" and type(viewed.change_to) == "function" then
        return true
    end
    local selected = game.selected_back
    if selected == nil then
        return false
    end
    local created = nil
    local center = nil
    pcall(function()
        if type(selected) == "table" and selected.effect and selected.effect.center then
            center = selected.effect.center
        end
    end)
    if center ~= nil then
        local back_ctor = rawget(_G, "Back")
        if back_ctor ~= nil then
            local ok, obj = pcall(back_ctor, center)
            if ok and type(obj) == "table" and type(obj.change_to) == "function" then
                created = obj
            end
        end
    end
    if created == nil and type(selected) == "table"
        and type(selected.change_to) == "function" then
        -- Fallback when Back() is unavailable/overridden: share the selected
        -- Back handle; start.lua calls change_to on both with the same deck.
        created = selected
    end
    if created == nil then
        return false
    end
    game.viewed_back = created
    return true
end
HUD._ensure_balatrobot_viewed_back = ensure_balatrobot_viewed_back

local _balatrobot_wrapped_setup_functions = setmetatable({}, { __mode = "k" })

local function pack_results(...)
    return { n = select("#", ...), ... }
end

local function unpack_results(results)
    local n = results.n or #results
    if n <= 0 then
        return
    end
    local unpack_fn = table.unpack or unpack
    if unpack_fn == nil then
        return
    end
    return unpack_fn(results, 1, n)
end

local function install_balatrobot_viewed_back_compat()
    local g = rawget(_G, "G")
    if type(g) ~= "table" or type(g.FUNCS) ~= "table" then
        return false
    end
    local orig = g.FUNCS.setup_run
    if type(orig) ~= "function" then
        return false
    end
    if _balatrobot_wrapped_setup_functions[orig] == true then
        return true
    end
    local wrapper = function(...)
        local results = pack_results(orig(...))
        pcall(ensure_balatrobot_viewed_back)
        return unpack_results(results)
    end
    _balatrobot_wrapped_setup_functions[wrapper] = true
    g.FUNCS.setup_run = wrapper
    return true
end
HUD.install_balatrobot_viewed_back_compat = install_balatrobot_viewed_back_compat

-- Unattended auto-restart seed entropy compatibility shim.
--
-- Vanilla Balatro's generate_starting_seed() relies on math.random() and
-- G.CONTROLLER.cursor_hover, which can degenerate into a short period-2 cycle
-- under unattended auto-restart because pseudorandom() resets math.randomseed
-- deterministically while the cursor stays static. Wrap generate_starting_seed
-- with a self-contained pure-Lua entropy mixer over wall time, high-res timer,
-- process clock, monotonic counter, heap address, and prior state. Stored on
-- HUD (no new top-level locals) to stay comfortably under Lua's 200-local cap.
HUD._seed_alphabet = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
HUD._seed_gen_seq = HUD._seed_gen_seq or 0
HUD._seed_entropy_state = HUD._seed_entropy_state or ""
HUD._balatrobot_wrapped_seed_functions = (
    HUD._balatrobot_wrapped_seed_functions or setmetatable({}, { __mode = "k" })
)

HUD.generate_entropy_seed = function(extra_entropy)
    local seq = (tonumber(HUD._seed_gen_seq) or 0) + 1
    HUD._seed_gen_seq = seq

    local t_os = 0
    if type(os) == "table" and type(os.time) == "function" then
        local ok_t, val_t = pcall(os.time)
        if ok_t and val_t ~= nil then
            t_os = val_t
        end
    end

    local t_love = 0
    local love_tbl = rawget(_G, "love")
    if type(love_tbl) == "table"
        and type(love_tbl.timer) == "table"
        and type(love_tbl.timer.getTime) == "function"
    then
        local ok_l, val_l = pcall(love_tbl.timer.getTime)
        if ok_l and type(val_l) == "number" then
            t_love = val_l
        end
    end

    local t_clk = 0
    if type(os) == "table" and type(os.clock) == "function" then
        local ok_c, val_c = pcall(os.clock)
        if ok_c and type(val_c) == "number" then
            t_clk = val_c
        end
    end

    local heap_tok = tostring({})
    local prev_state = tostring(HUD._seed_entropy_state or "")
    local entropy = string.format(
        "%d|%s|%.9f|%.9f|%s|%s|%s",
        seq,
        tostring(t_os),
        t_love,
        t_clk,
        heap_tok,
        prev_state,
        extra_entropy ~= nil and tostring(extra_entropy) or ""
    )

    -- Dual prime-modulus Lehmer mixer (max intermediate < 1.1e14 << 2^53),
    -- 100% exact in IEEE-754 doubles across Lua 5.1-5.4 and LuaJIT.
    local s1 = 135791357
    local s2 = 975313579
    for i = 1, #entropy do
        local b = string.byte(entropy, i) or 0
        s1 = (s1 * 48271 + b + i * 31) % 2147483647
        s2 = (s2 * 40692 + b * 17 + i * 13) % 2147483399
    end
    for i = 1, 12 do
        s1 = (s1 * 48271 + (s2 % 104729) + i * 7919) % 2147483647
        s2 = (s2 * 40692 + (s1 % 104723) + i * 6271) % 2147483399
    end

    local alpha = HUD._seed_alphabet
    local alpha_len = #alpha
    local chars = {}
    for i = 1, 8 do
        s1 = (s1 * 48271 + i * 17 + (s2 % 97)) % 2147483647
        s2 = (s2 * 40692 + i * 31 + (s1 % 89)) % 2147483399
        local idx = ((s1 + s2) % alpha_len) + 1
        chars[i] = string.sub(alpha, idx, idx)
    end
    local seed = table.concat(chars)
    HUD._seed_entropy_state = string.format("%d:%d:%s", s1, s2, seed)
    return seed
end

HUD.install_balatrobot_seed_entropy_compat = function()
    local orig = rawget(_G, "generate_starting_seed")
    if type(orig) ~= "function" then
        return false
    end
    if HUD._balatrobot_wrapped_seed_functions[orig] == true then
        return true
    end
    local wrapper = function(...)
        return HUD.generate_entropy_seed()
    end
    HUD._balatrobot_wrapped_seed_functions[wrapper] = true
    rawset(_G, "generate_starting_seed", wrapper)
    return true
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
            if not HUD._viewed_back_compat_installed then
                local ok_vb, done_vb = pcall(install_balatrobot_viewed_back_compat)
                if ok_vb and done_vb == true then
                    HUD._viewed_back_compat_installed = true
                end
            end
            if not HUD._seed_entropy_compat_installed then
                local ok_se, done_se = pcall(HUD.install_balatrobot_seed_entropy_compat)
                if ok_se and done_se == true then
                    HUD._seed_entropy_compat_installed = true
                end
            end
            local now_upd = get_time_s()
            local bus_conn = bus_is_connected()
            if bus_conn or bus_has_pending_inbound() then
                poll_bus_inbound()
            end
            local bus_stale = (HUD._last_bus_state_t or 0) <= 0
                or (now_upd - (HUD._last_bus_state_t or 0)) > HUD.BUS_FALLBACK_POLL_AFTER_S
            if (not bus_conn) or bus_stale then
                poll_state_file()
            end
            poll_update_status()
            update_pwin_anim(dt)
            step_hud_fsm({ now_s = get_time_s() })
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
            pcall(draw_hud)
        end

        local prev_keypressed = love.keypressed
        love.keypressed = function(key, ...)
            if handle_keypressed(key) then
                return
            end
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
            if handle_mousereleased(mx, my, button) then
                return
            end
            if prev_mousereleased then
                return prev_mousereleased(mx, my, button, ...)
            end
        end
    end)
end

function HUD._try_install_compat_shims()
    if not HUD._viewed_back_compat_installed then
        local ok_vb, done_vb = pcall(install_balatrobot_viewed_back_compat)
        if ok_vb and done_vb == true then
            HUD._viewed_back_compat_installed = true
        end
    end
    if not HUD._seed_entropy_compat_installed then
        local ok_se, done_se = pcall(HUD.install_balatrobot_seed_entropy_compat)
        if ok_se and done_se == true then
            HUD._seed_entropy_compat_installed = true
        end
    end
end

pcall(resolve_mod_dir)
install_hooks()
HUD._try_install_compat_shims()
pcall(maybe_launch_auto_sync)

return HUD
