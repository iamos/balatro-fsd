-- Balatro FSD Steamodded Thin Bridge (Windows 11 <-> Local HTTP Sidecar)
-- Supports 3 modes: "advisor", "autopilot", "fsd"
-- Hotkeys: F8 cycle mode | F9 single-step execute | F10 toggle auto | F7 dump StateSnapshot JSON

local socket_ok, http = pcall(require, "socket.http")
local ltn12_ok, ltn12 = pcall(require, "ltn12")

local BalatroFSD = {
    SCHEMA_VERSION = "1.0.0",
    SIDECAR_URL = "http://127.0.0.1:47810",
    MODES = { "advisor", "autopilot", "fsd" },
    mode_index = 1,
    enabled = false,
    quiescence_cooldown = 0.25,
    last_action_time = 0,
    last_decision = nil,
    last_error = nil,
}

local function encode_json(val)
    if JSON and JSON.encode then
        return JSON.encode(val)
    end
    local t = type(val)
    if val == nil then
        return "null"
    elseif t == "boolean" or t == "number" then
        return tostring(val)
    elseif t == "string" then
        return string.format("%q", val)
    elseif t == "table" then
        local is_array = (#val > 0)
        local parts = {}
        if is_array then
            for i = 1, #val do
                parts[#parts + 1] = encode_json(val[i])
            end
            return "[" .. table.concat(parts, ",") .. "]"
        else
            for k, v in pairs(val) do
                parts[#parts + 1] = string.format("%q:%s", tostring(k), encode_json(v))
            end
            return "{" .. table.concat(parts, ",") .. "}"
        end
    end
    return "null"
end

local function current_phase()
    if not G or not G.STATE then return "game_over" end
    if G.STATE == G.STATES.BLIND_SELECT then return "blind_select" end
    if G.STATE == G.STATES.SELECTING_HAND then return "selecting_hand" end
    if G.STATE == G.STATES.ROUND_EVAL then return "round_eval" end
    if G.STATE == G.STATES.SHOP then return "shop" end
    if G.STATE == G.STATES.TAROT_PACK
        or G.STATE == G.STATES.PLANET_PACK
        or G.STATE == G.STATES.SPECTRAL_PACK
        or G.STATE == G.STATES.STANDARD_PACK
        or G.STATE == G.STATES.BUFFOON_PACK then
        return "pack_opening"
    end
    if G.STATE == G.STATES.GAME_OVER then return "game_over" end
    return "selecting_hand"
end

--- Quiescence guard: wait until animations, locks, and event queues settle before reading/acting.
function BalatroFSD.is_quiescent()
    if not G or not G.STATE_COMPLETE then return false end
    if G.CONTROLLER and G.CONTROLLER.locked then return false end
    if G.E_MANAGER and G.E_MANAGER.queues and G.E_MANAGER.queues.base and #G.E_MANAGER.queues.base > 0 then
        return false
    end
    local now = (love and love.timer and love.timer.getTime()) or os.clock()
    return (now - BalatroFSD.last_action_time) >= BalatroFSD.quiescence_cooldown
end

local function serialize_card_area(area)
    local out = {}
    if not area or not area.cards then return out end
    for i, c in ipairs(area.cards) do
        local center = c.config and c.config.center or {}
        local base = c.base or {}
        out[#out + 1] = {
            index = i - 1,
            sort_id = c.sort_id or i,
            rank = base.value,
            suit = base.suit,
            enhancement = (center.set == "Enhanced") and center.key or nil,
            edition = c.edition and c.edition.type or nil,
            seal = c.seal or nil,
            debuffed = c.debuff == true,
            forced_selection = c.ability and c.ability.forced_selection == true or false,
            base_chips = (base.nominal or 0) + (c.ability and ((c.ability.bonus or 0) + (c.ability.perma_bonus or 0)) or 0),
        }
    end
    return out
end

local function serialize_shop_area(area)
    local out = {}
    if not area or not area.cards then return out end
    for i, c in ipairs(area.cards) do
        local center = c.config and c.config.center or {}
        local ab = c.ability or {}
        out[#out + 1] = {
            index = i - 1,
            key = center.key or "",
            name = center.name or "",
            set = center.set or "",
            cost = math.floor((c.cost or 0) + 0.5),
            edition = c.edition and c.edition.type or nil,
            eternal = ab.eternal == true,
            perishable = ab.perishable == true,
            rental = ab.rental == true,
            perish_tally = tonumber(ab.perish_tally) or 0,
        }
    end
    return out
end

--- Canonical StateSnapshot matching crates/balatro-core/src/schema.rs (SCHEMA_VERSION 1.0.0).
function BalatroFSD.serialize_snapshot()
    local g = G.GAME or {}
    local rr = g.round_resets or {}
    local cr = g.current_round or {}
    local blind_obj = nil
    local blind_chips = 0
    if g.blind and g.blind.config and g.blind.config.blind then
        local bcfg = g.blind.config.blind
        blind_chips = g.blind.chips or 0
        blind_obj = {
            name = bcfg.name or "",
            slot = g.blind_on_deck,
            chips_required = blind_chips,
            is_boss = g.blind.boss == true,
            disabled = g.blind.disabled == true,
        }
    end

    local jokers = {}
    if G.jokers and G.jokers.cards then
        for i, j in ipairs(G.jokers.cards) do
            local center = j.config and j.config.center or {}
            local ab = j.ability or {}
            jokers[#jokers + 1] = {
                index = i - 1,
                sort_id = j.sort_id or i,
                key = center.key or "",
                name = center.name or "",
                edition = j.edition and j.edition.type or nil,
                sell_cost = math.floor((j.sell_cost or 0) + 0.5),
                eternal = ab.eternal == true,
                perishable = ab.perishable == true,
                rental = ab.rental == true,
                perish_tally = tonumber(ab.perish_tally) or 0,
                debuffed = j.debuff == true,
            }
        end
    end

    local consumables = {}
    if G.consumeables and G.consumeables.cards then
        for i, c in ipairs(G.consumeables.cards) do
            local center = c.config and c.config.center or {}
            consumables[#consumables + 1] = {
                index = i - 1,
                sort_id = c.sort_id or i,
                key = center.key or "",
                name = center.name or "",
                set = center.set or "",
                sell_cost = math.floor((c.sell_cost or 0) + 0.5),
            }
        end
    end

    local deck_remaining = (G.deck and G.deck.cards and #G.deck.cards) or 0
    local deck_total = (G.playing_cards and #G.playing_cards) or deck_remaining

    local mods = g.modifiers or {}
    local no_blind_reward = mods.no_blind_reward
    local no_blind_reward_small = (
        type(no_blind_reward) == "table"
        and no_blind_reward.Small ~= nil
        and no_blind_reward.Small ~= false
    ) or false
    local stake_scaling = type(mods.scaling) == "number" and mods.scaling or 0
    local function mod_on(v)
        return v ~= nil and v ~= false
    end

    return {
        schema_version = BalatroFSD.SCHEMA_VERSION,
        phase = current_phase(),
        ante = math.max(1, math.floor(rr.ante or 1)),
        round = math.max(0, math.floor(g.round or 0)),
        stake = math.max(1, math.floor(g.stake or 1)),
        won = g.won == true,
        dollars = math.floor((g.dollars or 0) + 0.5),
        interest_cap = math.floor((g.interest_cap or 25) + 0.5),
        reroll_cost = math.floor((cr.reroll_cost or 5) + 0.5),
        hands_left = math.max(0, math.floor(cr.hands_left or 0)),
        discards_left = math.max(0, math.floor(cr.discards_left or 0)),
        chips = g.chips or 0,
        blind_chips = blind_chips,
        blind = blind_obj,
        hand = serialize_card_area(G.hand),
        jokers = jokers,
        joker_limit = (G.jokers and G.jokers.config and G.jokers.config.card_limit) or 5,
        consumables = consumables,
        consumable_limit = (G.consumeables and G.consumeables.config and G.consumeables.config.card_limit) or 2,
        shop_items = serialize_shop_area(G.shop_jokers),
        shop_vouchers = serialize_shop_area(G.shop_vouchers),
        shop_boosters = serialize_shop_area(G.shop_booster),
        pack_cards = serialize_shop_area(G.pack_cards),
        deck_remaining = deck_remaining,
        deck_total = deck_total,
        no_blind_reward_small = no_blind_reward_small,
        stake_scaling = stake_scaling,
        enable_eternals_in_shop = mod_on(mods.enable_eternals_in_shop),
        enable_perishables_in_shop = mod_on(mods.enable_perishables_in_shop),
        enable_rentals_in_shop = mod_on(mods.enable_rentals_in_shop),
        free_rerolls = math.max(0, math.floor((cr.free_rerolls or 0) + 0.5)),
        shop_free = g.shop_free == true,
        pack_choices_left = math.max(
            0,
            math.floor(((g.pack and g.pack.choices_remaining) or 0) + 0.5)
        ),
        hand_size = math.max(0, math.floor((g.hand_size or 8) + 0.5)),
        no_interest = mod_on(mods.no_interest),
        interest_amount = math.floor((g.interest_amount or 1) + 0.5),
        rental_rate = math.floor((g.rental_rate or 3) + 0.5),
    }
end

--- Canonical ActionMask matching crates/balatro-core/src/schema.rs.
function BalatroFSD.serialize_action_mask(snapshot)
    local phase = snapshot.phase
    local g = G.GAME or {}
    local rr = g.round_resets or {}
    local spendable = (g.dollars or 0) - (g.bankrupt_at or 0)
    local forced_hand_indices = {}
    for _, card in ipairs(snapshot.hand) do
        if card.forced_selection then
            forced_hand_indices[#forced_hand_indices + 1] = card.index
        end
    end

    local buyable_shop_indices = {}
    local buy_and_use_choices = {}
    if phase == "shop" and G.shop_jokers and G.shop_jokers.cards then
        for i, c in ipairs(G.shop_jokers.cards) do
            if (c.cost or 0) <= spendable then
                buyable_shop_indices[#buyable_shop_indices + 1] = i - 1
                if c.ability and c.ability.consumeable then
                    buy_and_use_choices[#buy_and_use_choices + 1] = { index = i - 1, targets = nil }
                end
            end
        end
    end

    local redeemable_voucher_indices = {}
    if phase == "shop" and G.shop_vouchers and G.shop_vouchers.cards then
        for i, v in ipairs(G.shop_vouchers.cards) do
            if (v.cost or 0) <= spendable then
                redeemable_voucher_indices[#redeemable_voucher_indices + 1] = i - 1
            end
        end
    end

    local openable_booster_indices = {}
    if phase == "shop" and G.shop_booster and G.shop_booster.cards then
        for i, b in ipairs(G.shop_booster.cards) do
            if (b.cost or 0) <= spendable then
                openable_booster_indices[#openable_booster_indices + 1] = i - 1
            end
        end
    end

    local sellable_joker_indices = {}
    for _, j in ipairs(snapshot.jokers) do
        if not j.eternal then
            sellable_joker_indices[#sellable_joker_indices + 1] = j.index
        end
    end

    local sellable_consumable_indices = {}
    if G.consumeables and G.consumeables.cards then
        for i, c in ipairs(G.consumeables.cards) do
            local ab = c.ability or {}
            if ab.eternal ~= true then
                sellable_consumable_indices[#sellable_consumable_indices + 1] = i - 1
            end
        end
    else
        for _, c in ipairs(snapshot.consumables or {}) do
            sellable_consumable_indices[#sellable_consumable_indices + 1] = c.index
        end
    end

    local usable_consumable_indices = {}
    local usable_consumable_choices = {}
    if G.consumeables and G.consumeables.cards then
        for i, c in ipairs(G.consumeables.cards) do
            local can_use = c.can_use_consumeable and c:can_use_consumeable()
            local check_use = c.check_use and c:check_use and c:check_use()
            if can_use and not check_use then
                usable_consumable_indices[#usable_consumable_indices + 1] = i - 1
                usable_consumable_choices[#usable_consumable_choices + 1] = { index = i - 1, targets = nil }
            end
        end
    end

    local pickable_pack_indices = {}
    local pickable_pack_choices = {}
    if phase == "pack_opening" and G.pack_cards and G.pack_cards.cards then
        for i, _ in ipairs(G.pack_cards.cards) do
            pickable_pack_indices[#pickable_pack_indices + 1] = i - 1
            pickable_pack_choices[#pickable_pack_choices + 1] = { index = i - 1, targets = nil }
        end
    end

    local can_play_hand = (phase == "selecting_hand" and #snapshot.hand > 0 and snapshot.hands_left > 0)
    local can_discard = (phase == "selecting_hand" and #snapshot.hand > 0 and snapshot.discards_left > 0)
    local can_select_blind = (phase == "blind_select")
    local can_skip_blind = (phase == "blind_select" and g.blind_on_deck ~= "Boss")
    local can_cash_out = (phase == "round_eval")
    local can_reroll = (phase == "shop" and snapshot.reroll_cost <= spendable)
    local can_next_round = (phase == "shop")
    local can_skip_pack = (phase == "pack_opening")
    local function has_voucher(key)
        local used = g.used_vouchers
        if type(used) ~= "table" then return false end
        if used[key] ~= nil and used[key] ~= false then return true end
        for k, v in pairs(used) do
            if k == key then return true end
            if type(v) == "string" and v == key then return true end
            if type(v) == "table" and (v.key == key or v.name == key) then return true end
        end
        return false
    end
    local boss_rerolled = (rr.boss_rerolled == true) or (g.boss_rerolled == true)
    local can_reroll_boss = (phase == "blind_select" and spendable >= 10 and (
        has_voucher("v_retcon")
        or (has_voucher("v_directors_cut") and not boss_rerolled)
    ))

    local legal_count = 0
    if can_select_blind then legal_count = legal_count + 1 end
    if can_skip_blind then legal_count = legal_count + 1 end
    if can_reroll_boss then legal_count = legal_count + 1 end
    if can_play_hand then legal_count = legal_count + 1 end
    if can_discard then legal_count = legal_count + 1 end
    if can_cash_out then legal_count = legal_count + 1 end
    if can_reroll then legal_count = legal_count + 1 end
    if can_next_round then legal_count = legal_count + 1 end
    if can_skip_pack then legal_count = legal_count + 1 end
    legal_count = legal_count + #buyable_shop_indices + #redeemable_voucher_indices
        + #openable_booster_indices + #pickable_pack_indices
        + #sellable_joker_indices + #sellable_consumable_indices
        + #usable_consumable_choices

    return {
        phase = phase,
        can_select_blind = can_select_blind,
        can_skip_blind = can_skip_blind,
        can_reroll_boss = can_reroll_boss,
        can_play_hand = can_play_hand,
        can_discard = can_discard,
        hand_size = #snapshot.hand,
        forced_hand_indices = forced_hand_indices,
        can_cash_out = can_cash_out,
        can_reroll = can_reroll,
        can_next_round = can_next_round,
        buyable_shop_indices = buyable_shop_indices,
        redeemable_voucher_indices = redeemable_voucher_indices,
        openable_booster_indices = openable_booster_indices,
        sellable_joker_indices = sellable_joker_indices,
        sellable_consumable_indices = sellable_consumable_indices,
        usable_consumable_indices = usable_consumable_indices,
        usable_consumable_choices = usable_consumable_choices,
        buy_and_use_choices = buy_and_use_choices,
        pickable_pack_indices = pickable_pack_indices,
        pickable_pack_choices = pickable_pack_choices,
        can_skip_pack = can_skip_pack,
        legal_action_count = legal_count,
    }
end

function BalatroFSD.dump_parity_fixture(filename)
    local snap = BalatroFSD.serialize_snapshot()
    local mask = BalatroFSD.serialize_action_mask(snap)
    local payload = encode_json({ snapshot = snap, mask = mask })
    local path = filename or "balatro_fsd_dump.json"
    local f = io.open(path, "w")
    if f then
        f:write(payload)
        f:close()
    end
end

function BalatroFSD.request_decision()
    if not socket_ok or not ltn12_ok then
        BalatroFSD.last_error = "LuaSocket unavailable"
        return nil
    end
    local snap = BalatroFSD.serialize_snapshot()
    local mask = BalatroFSD.serialize_action_mask(snap)
    local body = encode_json({
        mode = BalatroFSD.MODES[BalatroFSD.mode_index],
        snapshot = snap,
        mask = mask,
        combat = nil,
    })
    local resp_chunks = {}
    local _, code = http.request({
        url = BalatroFSD.SIDECAR_URL .. "/decide",
        method = "POST",
        headers = {
            ["Content-Type"] = "application/json",
            ["Content-Length"] = tostring(#body),
        },
        source = ltn12.source.string(body),
        sink = ltn12.sink.table(resp_chunks),
    })
    if code ~= 200 then
        BalatroFSD.last_error = "HTTP " .. tostring(code)
        return nil
    end
    if JSON and JSON.decode then
        BalatroFSD.last_decision = JSON.decode(table.concat(resp_chunks))
        BalatroFSD.last_error = nil
    end
    return BalatroFSD.last_decision
end

function BalatroFSD.execute_action(action)
    if not action or not action[1] then return false end
    local op = action[1]
    if op == "SelectBlind" and G.FUNCS and G.FUNCS.select_blind then
        G.FUNCS.select_blind({ config = { ref_table = G.P_BLINDS[G.GAME.blind_on_deck] } })
    elseif op == "PlayHand" and G.hand and G.FUNCS and G.FUNCS.play_cards_from_highlighted then
        G.hand:unhighlight_all()
        for _, idx in ipairs(action[2] or {}) do
            local card = G.hand.cards[idx + 1]
            if card then G.hand:add_to_highlighted(card, true) end
        end
        G.FUNCS.play_cards_from_highlighted()
    elseif op == "Discard" and G.hand and G.FUNCS and G.FUNCS.discard_cards_from_highlighted then
        G.hand:unhighlight_all()
        for _, idx in ipairs(action[2] or {}) do
            local card = G.hand.cards[idx + 1]
            if card then G.hand:add_to_highlighted(card, true) end
        end
        G.FUNCS.discard_cards_from_highlighted()
    elseif op == "CashOut" and G.FUNCS and G.FUNCS.cash_out then
        G.FUNCS.cash_out({ config = {} })
    elseif op == "NextRound" and G.FUNCS and G.FUNCS.toggle_shop then
        G.FUNCS.toggle_shop()
    elseif op == "Reroll" and G.FUNCS and G.FUNCS.reroll_shop then
        G.FUNCS.reroll_shop()
    else
        return false
    end
    BalatroFSD.last_action_time = (love and love.timer and love.timer.getTime()) or os.clock()
    return true
end

function BalatroFSD.cycle_mode()
    BalatroFSD.mode_index = (BalatroFSD.mode_index % #BalatroFSD.MODES) + 1
end

return BalatroFSD
