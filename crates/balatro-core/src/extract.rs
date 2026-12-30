//! Extract `StateSnapshot` and `ActionMask` directly from `jackdaw-core::Game`.

use std::borrow::Cow;

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Card, Facing, Rank, Suit};
use jackdaw_core::event::Event;
use jackdaw_core::game::Game;
use jackdaw_core::hand_eval::HandType;
use jackdaw_core::state::{LuaValue, Phase};
use jackdaw_data::CenterSet;

use crate::schema::{
    ActionMask, BlindView, CardView, ConsumableView, DeckSummaryView, JokerView, PhaseKind,
    PokerHandView, SCHEMA_VERSION, ShopItemView, StateSnapshot, TargetedActionChoice,
};

/// Safe `f64::round() as i64` helper: non-finite inputs map to 0, out-of-range finite
/// values saturate at the integer bounds instead of relying on cast clamping.
#[inline]
fn finite_round_i64(value: f64) -> i64 {
    if !value.is_finite() {
        return 0;
    }
    let rounded = value.round();
    if rounded <= i64::MIN as f64 {
        i64::MIN
    } else if rounded >= i64::MAX as f64 {
        i64::MAX
    } else {
        rounded as i64
    }
}

/// Safe `f64::round() as i32` helper: non-finite inputs map to 0, out-of-range values saturate.
#[inline]
fn finite_round_i32(value: f64) -> i32 {
    if !value.is_finite() {
        return 0;
    }
    let rounded = value.round();
    if rounded <= i32::MIN as f64 {
        i32::MIN
    } else if rounded >= i32::MAX as f64 {
        i32::MAX
    } else {
        rounded as i32
    }
}

/// Safe non-negative truncating `as u32` helper: NaN/<=0 map to 0, +inf saturates,
/// finite valid values preserve the original truncation bit-exactly.
#[inline]
fn finite_trunc_u32(value: f64) -> u32 {
    if value.is_nan() || value <= 0.0 {
        0
    } else if value.is_infinite() || value >= u32::MAX as f64 {
        u32::MAX
    } else {
        value as u32
    }
}

/// Safe non-negative truncating `as u8` helper.
#[inline]
fn finite_trunc_u8(value: f64) -> u8 {
    if value.is_nan() || value <= 0.0 {
        0
    } else if value.is_infinite() || value >= u8::MAX as f64 {
        u8::MAX
    } else {
        value as u8
    }
}

/// Safe non-negative truncating `as usize` helper.
#[inline]
fn finite_trunc_usize(value: f64) -> usize {
    if value.is_nan() || value <= 0.0 {
        0
    } else if value.is_infinite() || value >= usize::MAX as f64 {
        usize::MAX
    } else {
        value as usize
    }
}

fn suit_to_index(suit: Suit) -> usize {
    match suit {
        Suit::Hearts => 0,
        Suit::Diamonds => 1,
        Suit::Clubs => 2,
        Suit::Spades => 3,
    }
}

fn rank_to_index(rank: Rank) -> usize {
    match rank {
        Rank::Two => 0,
        Rank::Three => 1,
        Rank::Four => 2,
        Rank::Five => 3,
        Rank::Six => 4,
        Rank::Seven => 5,
        Rank::Eight => 6,
        Rank::Nine => 7,
        Rank::Ten => 8,
        Rank::Jack => 9,
        Rank::Queen => 10,
        Rank::King => 11,
        Rank::Ace => 12,
    }
}

/// Canonical v8 enhancement order `[m_bonus, m_mult, m_wild, m_glass, m_steel, m_stone, m_gold, m_lucky]`.
fn enhancement_to_index(key: &str) -> Option<usize> {
    Some(match key {
        "m_bonus" => 0,
        "m_mult" => 1,
        "m_wild" => 2,
        "m_glass" => 3,
        "m_steel" => 4,
        "m_stone" => 5,
        "m_gold" => 6,
        "m_lucky" => 7,
        _ => return None,
    })
}

/// Canonical v8 seal order `[red, blue, purple, gold]` (Rust `Seal` enum order differs).
fn seal_to_index(seal: jackdaw_core::card::Seal) -> usize {
    match seal {
        jackdaw_core::card::Seal::Red => 0,
        jackdaw_core::card::Seal::Blue => 1,
        jackdaw_core::card::Seal::Purple => 2,
        jackdaw_core::card::Seal::Gold => 3,
    }
}

/// Canonical v8 edition order `[foil, holo, polychrome, negative]`.
fn edition_to_index(kind: jackdaw_core::card::EditionKind) -> usize {
    match kind {
        jackdaw_core::card::EditionKind::Foil => 0,
        jackdaw_core::card::EditionKind::Holo => 1,
        jackdaw_core::card::EditionKind::Polychrome => 2,
        jackdaw_core::card::EditionKind::Negative => 3,
    }
}

pub fn to_phase_kind(phase: Phase) -> PhaseKind {
    match phase {
        Phase::BlindSelect => PhaseKind::BlindSelect,
        Phase::SelectingHand => PhaseKind::SelectingHand,
        Phase::RoundEval => PhaseKind::RoundEval,
        Phase::Shop => PhaseKind::Shop,
        Phase::PackOpening => PhaseKind::PackOpening,
        Phase::GameOver => PhaseKind::GameOver,
    }
}

fn is_scaling_joker_key(key: &str) -> bool {
    matches!(
        key,
        "j_green_joker"
            | "j_ride_the_bus"
            | "j_red_card"
            | "j_square"
            | "j_runner"
            | "j_ice_cream"
            | "j_constellation"
            | "j_hologram"
            | "j_vampire"
            | "j_obelisk"
            | "j_lucky_cat"
            | "j_campfire"
            | "j_madness"
            | "j_ceremonial"
            | "j_trousers"
            | "j_flash"
            | "j_fortune_teller"
            | "j_castle"
            | "j_wee"
            | "j_hiker"
            | "j_rocket"
            | "j_caino"
            | "j_yorick"
            | "j_glass"
            | "j_steel_joker"
            | "j_stone"
            | "j_bull"
            | "j_bootstraps"
            | "j_swashbuckler"
            | "j_erosion"
            | "j_throwback"
            | "j_hit_the_road"
            | "j_stencil"
            | "j_blue_joker"
            | "j_supernova"
            | "j_egg"
    )
}

/// Extract public functional stats strictly from `card.ability` and `card.edition`.
fn extract_joker_functional_stats(card: &Card) -> (f64, f64, f64, bool, f64) {
    if card.set() != CenterSet::Joker {
        return (0.0, 0.0, 0.0, false, 0.0);
    }
    let key = card.center.key();
    let mut chips_val = card.ability.t_chips;
    let mut mult_val = card.ability.mult + card.ability.t_mult;
    let mut x_mult_val = card.ability.x_mult.max(1.0);

    if let Some(cx) = card.ability.caino_xmult.get() {
        x_mult_val = x_mult_val.max(cx);
    }
    if let Some(t) = card.ability.extra.table() {
        if let Some(c) = t.num("chips") {
            chips_val += c;
        }
        if let Some(m) = t.num("mult") {
            mult_val += m;
        }
        if let Some(xm) = t.num("x_mult").or_else(|| t.num("Xmult"))
            && xm > 1.0
        {
            x_mult_val = x_mult_val.max(xm);
        }
    }
    if let Some(e) = card.edition {
        chips_val += e.chips.unwrap_or(0.0);
        mult_val += e.mult.unwrap_or(0.0);
        if let Some(ex) = e.x_mult.get()
            && ex > 1.0
        {
            x_mult_val *= ex;
        }
    }

    let is_scaling = is_scaling_joker_key(key);
    let scaling_counter = if is_scaling {
        if let Some(cx) = card.ability.caino_xmult.get() {
            cx
        } else if card.ability.x_mult > 1.0 {
            card.ability.x_mult
        } else if card.ability.mult > 0.0 {
            card.ability.mult
        } else if card.ability.t_chips > 0.0 {
            card.ability.t_chips
        } else if let Some(t) = card.ability.extra.table() {
            t.num("chips")
                .or_else(|| t.num("mult"))
                .or_else(|| t.num("x_mult"))
                .or_else(|| t.num("Xmult"))
                .or_else(|| t.num("dollars"))
                .unwrap_or(0.0)
        } else {
            card.ability.extra.num().unwrap_or(0.0)
        }
    } else {
        0.0
    };

    (chips_val, mult_val, x_mult_val, is_scaling, scaling_counter)
}

#[derive(Default)]
struct JokerAbilityFields {
    mult: f64,
    h_mult: f64,
    h_x_mult: f64,
    h_dollars: f64,
    p_dollars: f64,
    t_mult: f64,
    t_chips: f64,
    x_mult: f64,
    h_size: f64,
    d_size: f64,
    extra_value: f64,
    perma_bonus: f64,
    bonus: f64,
    hands_played_at_create: f64,
    extra: Option<serde_json::Value>,
    forced_selection: bool,
    invis_rounds: Option<f64>,
    caino_xmult: Option<f64>,
    yorick_discards: Option<f64>,
    burnt_hand: Option<f64>,
    loyalty_remaining: Option<f64>,
    to_do_poker_hand: Option<Cow<'static, str>>,
    couponed: bool,
    played_this_ante: bool,
    perma_debuff: bool,
    queue_negative_removal: bool,
}

fn f64_json(value: f64) -> serde_json::Value {
    if value.is_nan() {
        serde_json::json!({"$f": "nan"})
    } else if value.is_infinite() {
        serde_json::json!({"$f": if value > 0.0 { "inf" } else { "-inf" }})
    } else if value == value.trunc() && value.abs() < 9_007_199_254_740_992.0 {
        serde_json::json!(value as i64)
    } else {
        serde_json::json!(value)
    }
}

fn extra_to_json(extra: &jackdaw_core::card::Extra) -> Option<serde_json::Value> {
    use jackdaw_core::card::{Extra, ExtraVal};
    match extra {
        Extra::Nil => None,
        Extra::Num(x) => Some(f64_json(*x)),
        Extra::Str(s) => Some(serde_json::Value::String((*s).to_string())),
        Extra::Table(table) => {
            let mut map = serde_json::Map::new();
            for (key, value) in table.entries() {
                let value = match value {
                    ExtraVal::Num(x) => f64_json(*x),
                    ExtraVal::Str(s) => serde_json::Value::String((*s).to_string()),
                    ExtraVal::Bool(b) => serde_json::Value::Bool(*b),
                };
                map.insert(key.to_string(), value);
            }
            Some(serde_json::Value::Object(map))
        }
    }
}

fn f64_to_number_value(value: f64) -> serde_json::Value {
    if value == value.trunc() && value.abs() < 9_007_199_254_740_992.0 {
        serde_json::Value::Number(serde_json::Number::from(value as i64))
    } else if let Some(n) = serde_json::Number::from_f64(value) {
        serde_json::Value::Number(n)
    } else {
        serde_json::Value::Bool(false)
    }
}

fn sum_extra_entries<'a>(
    entries: impl Iterator<Item = (&'static str, &'a jackdaw_core::card::ExtraVal)>,
) -> f64 {
    use jackdaw_core::card::ExtraVal;
    // Match serde_json::Map (BTreeMap) ascending key order and f64_json finite/i64 behavior
    // so summation bits are 0-ULP identical to extra_summary(extra_to_json(...)).
    // ExtraTable currently holds at most 3 entries (EXTRA_SLOTS = 3); fall back to BTreeMap
    // if upstream ever enlarges it.
    let mut stack: [(&'static str, Option<f64>); 8] = [("", None); 8];
    let mut len = 0usize;
    let mut overflow: Option<std::collections::BTreeMap<&'static str, Option<f64>>> = None;
    for (key, value) in entries {
        let num = match value {
            ExtraVal::Num(x) if x.is_finite() => Some(if *x == 0.0 { 0.0 } else { *x }),
            _ => None,
        };
        if let Some(map) = overflow.as_mut() {
            map.insert(key, num);
        } else if let Some(slot) = stack[..len].iter_mut().find(|(k, _)| *k == key) {
            slot.1 = num;
        } else if len < stack.len() {
            stack[len] = (key, num);
            len += 1;
        } else {
            let mut map = std::collections::BTreeMap::new();
            for &(k, v) in &stack[..len] {
                map.insert(k, v);
            }
            map.insert(key, num);
            overflow = Some(map);
        }
    }
    if let Some(map) = overflow {
        return map.into_values().flatten().sum::<f64>();
    }
    stack[..len].sort_unstable_by_key(|(k, _)| *k);
    stack[..len].iter().filter_map(|&(_, v)| v).sum::<f64>()
}

/// Zero-alloc summary `Value` matching `token_encoder::extra_summary(extra_to_json(extra))`
/// bit-for-bit (0-ULP). Intended only for the RL/rollout `extract_snapshot_into` fast path.
fn extra_to_summary_value(extra: &jackdaw_core::card::Extra) -> Option<serde_json::Value> {
    use jackdaw_core::card::Extra;
    match extra {
        Extra::Nil => None,
        Extra::Num(x) if x.is_finite() => Some(f64_to_number_value(*x)),
        Extra::Num(_) | Extra::Str(_) => Some(serde_json::Value::Bool(false)),
        Extra::Table(table) => {
            let sum = sum_extra_entries(table.entries());
            if sum.is_finite() {
                Some(f64_to_number_value(sum))
            } else if sum == f64::INFINITY {
                // `log_scale(+inf, 4.0)` clamps to `3.0`; `1e12` maps to `~6.908` -> clamped to `3.0`.
                Some(serde_json::Value::Number(serde_json::Number::from(
                    1_000_000_000_000_i64,
                )))
            } else {
                // `NaN.max(0.0) == 0.0` and `(-inf).max(0.0) == 0.0`.
                Some(serde_json::Value::Bool(false))
            }
        }
    }
}

fn ante_static_key(ante: f64) -> Option<&'static str> {
    if ante == 1.0 {
        Some("1")
    } else if ante == 2.0 {
        Some("2")
    } else if ante == 3.0 {
        Some("3")
    } else if ante == 4.0 {
        Some("4")
    } else if ante == 5.0 {
        Some("5")
    } else if ante == 6.0 {
        Some("6")
    } else if ante == 7.0 {
        Some("7")
    } else if ante == 8.0 {
        Some("8")
    } else {
        None
    }
}

fn extract_joker_ability_fields(card: &Card, include_extra_json: bool) -> JokerAbilityFields {
    // Public-State-Only: face-down cards expose no ability payload (PlayerView card() nulls it).
    if card.facing != Facing::Front {
        return JokerAbilityFields::default();
    }
    let a = &card.ability;
    JokerAbilityFields {
        mult: a.mult,
        h_mult: a.h_mult,
        h_x_mult: a.h_x_mult,
        h_dollars: a.h_dollars,
        p_dollars: a.p_dollars,
        t_mult: a.t_mult,
        t_chips: a.t_chips,
        x_mult: a.x_mult,
        h_size: a.h_size,
        d_size: a.d_size,
        extra_value: a.extra_value,
        perma_bonus: a.perma_bonus,
        bonus: a.bonus,
        hands_played_at_create: a.hands_played_at_create,
        extra: if include_extra_json {
            extra_to_json(&a.extra)
        } else {
            extra_to_summary_value(&a.extra)
        },
        forced_selection: a.forced_selection,
        invis_rounds: a.invis_rounds.get(),
        caino_xmult: a.caino_xmult.get(),
        yorick_discards: a.yorick_discards.get(),
        burnt_hand: a.burnt_hand.get(),
        loyalty_remaining: a.loyalty_remaining.get(),
        to_do_poker_hand: a.to_do_poker_hand.map(|h| Cow::Borrowed(h.name())),
        couponed: a.couponed,
        played_this_ante: a.played_this_ante,
        perma_debuff: a.perma_debuff,
        queue_negative_removal: a.queue_negative_removal,
    }
}

fn card_shop_view(index: usize, card: &Card, include_extra_json: bool) -> ShopItemView {
    let (chips_val, mult_val, x_mult_val, is_scaling, scaling_counter) =
        extract_joker_functional_stats(card);
    let is_playing_card = matches!(card.set(), CenterSet::Default | CenterSet::Enhanced);
    let is_stone = card.is_stone();
    let base_chips = if is_stone {
        card.ability.bonus + card.ability.perma_bonus
    } else {
        card.base.as_ref().map_or(0.0, |b| b.nominal())
            + card.ability.bonus
            + card.ability.perma_bonus
    };
    let enhancement = if card.set() == CenterSet::Enhanced {
        Some(std::borrow::Cow::Borrowed(card.center.key()))
    } else {
        None
    };
    let ability = extract_joker_ability_fields(card, include_extra_json);
    ShopItemView {
        index,
        key: std::borrow::Cow::Borrowed(card.center.key()),
        name: std::borrow::Cow::Borrowed(card.name()),
        set: std::borrow::Cow::Borrowed(card.set().name()),
        cost: finite_round_i64(card.cost),
        edition: card
            .edition
            .map(|e| std::borrow::Cow::Borrowed(e.kind.name())),
        chips_val,
        mult_val,
        x_mult_val,
        is_scaling,
        scaling_counter,
        eternal: card.ability.eternal,
        perishable: card.ability.perishable,
        rental: card.ability.rental,
        perish_tally: card.ability.perish_tally.get().unwrap_or(0.0),
        rank: if is_stone {
            None
        } else {
            card.base
                .as_ref()
                .map(|b| std::borrow::Cow::Borrowed(b.value.name()))
        },
        suit: if is_stone {
            None
        } else {
            card.base
                .as_ref()
                .map(|b| std::borrow::Cow::Borrowed(b.suit.name()))
        },
        base_chips,
        is_playing_card,
        enhancement,
        seal: card.seal.map(|s| std::borrow::Cow::Borrowed(s.name())),
        mult: ability.mult,
        h_mult: ability.h_mult,
        h_x_mult: ability.h_x_mult,
        h_dollars: ability.h_dollars,
        p_dollars: ability.p_dollars,
        t_mult: ability.t_mult,
        t_chips: ability.t_chips,
        x_mult: ability.x_mult,
        h_size: ability.h_size,
        d_size: ability.d_size,
        extra_value: ability.extra_value,
        perma_bonus: ability.perma_bonus,
        bonus: ability.bonus,
        hands_played_at_create: ability.hands_played_at_create,
        extra: ability.extra,
        forced_selection: ability.forced_selection,
        invis_rounds: ability.invis_rounds,
        caino_xmult: ability.caino_xmult,
        yorick_discards: ability.yorick_discards,
        burnt_hand: ability.burnt_hand,
        loyalty_remaining: ability.loyalty_remaining,
        to_do_poker_hand: ability.to_do_poker_hand,
        couponed: ability.couponed,
        played_this_ante: ability.played_this_ante,
        perma_debuff: ability.perma_debuff,
        queue_negative_removal: ability.queue_negative_removal,
    }
}

/// True Ante-win classification for the vendored engine's raw `gs.won` flag.
///
/// `jackdaw-core` sets `gs.won = true` at the end of the Ante-8 Boss round before
/// checking whether the round was actually lost (`game_over`). A defeat there
/// leaves `gs.won = true` with `phase = GameOver` and `ante == win_ante`; a
/// genuine win advances the ante past `win_ante` via `EaseAnte` (and keeps the
/// flag in Endless after later losses). Only a non-`GameOver` won state or an
/// ended run past `win_ante` counts as a true win.
pub fn is_true_win(gs: &jackdaw_core::state::GameState) -> bool {
    gs.won && (gs.phase != Phase::GameOver || gs.round_resets.ante > gs.win_ante)
}

/// Build a canonical observable `StateSnapshot` from `jackdaw_core::Game`.
pub fn extract_snapshot(game: &Game) -> StateSnapshot {
    let mut snap = StateSnapshot {
        schema_version: std::borrow::Cow::Borrowed(SCHEMA_VERSION),
        phase: PhaseKind::BlindSelect,
        ante: 1,
        round: 0,
        stake: 1,
        won: false,
        dollars: 0,
        interest_cap: 0,
        reroll_cost: 0,
        hands_left: 0,
        discards_left: 0,
        chips: 0.0,
        blind_chips: 0.0,
        blind: None,
        hand: Vec::new(),
        jokers: Vec::new(),
        joker_limit: 0,
        consumables: Vec::new(),
        consumable_limit: 0,
        shop_items: Vec::new(),
        shop_vouchers: Vec::new(),
        shop_boosters: Vec::new(),
        pack_cards: Vec::new(),
        deck_remaining: 0,
        deck_total: 0,
        poker_hands: Vec::new(),
        deck_summary: DeckSummaryView::default(),
        upcoming_boss_key: None,
        blind_tags: Vec::new(),
        orbital_hand_small: None,
        orbital_hand_big: None,
        orbital_hand_boss: None,
        used_vouchers: Vec::new(),
        free_rerolls: 0,
        held_tags: Vec::new(),
        blind_on_deck: None,
        pack_choices_left: 0,
        last_tarot_planet: None,
        round_played_hands: Vec::new(),
        most_played_hand: None,
        round_idol_suit: None,
        round_idol_rank: None,
        round_mail_rank: None,
        round_ancient_suit: None,
        round_castle_suit: None,
        skips: 0,
        hands_played: 0,
        unused_discards: 0,
        hand_size: 8,
        bankrupt_at: 0,
        shop_free: false,
        back: std::borrow::Cow::Borrowed(""),
        no_blind_reward_small: false,
        stake_scaling: 0.0,
        enable_eternals_in_shop: false,
        enable_perishables_in_shop: false,
        enable_rentals_in_shop: false,
        no_interest: false,
        interest_amount: 1,
        rental_rate: 3,
        ante_scaling: 1.0,
        money_per_hand: 1,
        money_per_discard: 0,
        spectral_rate: 0.0,
        round_hands_played: 0,
        round_discards_used: 0,
        round_cash_out: 0.0,
        usage_tarot: 0,
        usage_planet: 0,
        usage_spectral: 0,
        usage_all: 0,
    };
    extract_snapshot_into_inner(game, &mut snap, true);
    snap
}

/// Fill `dst` with the observable `StateSnapshot` for RL/rollout stepping, reusing all `Vec`
/// capacities and borrowing `&'static str` metadata via `Cow::Borrowed` (0 steady-state heap
/// allocs).
///
/// Unlike [`extract_snapshot`], this fast path avoids building `serde_json::Map`/`String` trees
/// for `ability.extra` and instead stores a zero-alloc summary `Value` (`Number`/`Bool`) whose
/// `token_encoder::extra_summary` output is 0-ULP bit-exact. Callers that serialize snapshots
/// to JSON/fixtures must use [`extract_snapshot`].
pub fn extract_snapshot_into(game: &Game, dst: &mut StateSnapshot) {
    extract_snapshot_into_inner(game, dst, false);
}

fn extract_snapshot_into_inner(game: &Game, dst: &mut StateSnapshot, include_extra_json: bool) {
    use std::borrow::Cow;
    let gs = &game.gs;
    let phase = to_phase_kind(gs.phase);

    dst.blind = match gs.blind.as_ref().and_then(|b| b.key.map(|k| (b, k))) {
        Some((b, key)) => {
            let mut eye_hands = dst
                .blind
                .take()
                .map(|old| old.eye_hands)
                .unwrap_or_default();
            eye_hands.clear();
            eye_hands.extend(b.eye_hands.iter().map(|h| Cow::Borrowed(h.name())));
            Some(BlindView {
                key: Some(Cow::Borrowed(key.key())),
                name: Cow::Borrowed(key.get().name),
                slot: gs.blind_on_deck.map(|s| Cow::Borrowed(s.name())),
                chips_required: b.chips,
                is_boss: b.boss,
                disabled: b.disabled,
                mouth_hand: b.mouth_hand.map(|h| Cow::Borrowed(h.name())),
                eye_hands,
            })
        }
        None => None,
    };

    let blind_chips = gs.blind.as_ref().map_or(0.0, |b| b.chips);

    dst.hand.clear();
    for (index, card) in gs.areas.hand().iter().enumerate() {
        // Public-State-Only: face-down hand cards (The House/Fish/Wheel/Mark) must not
        // reveal rank/suit/enhancement/seal/edition or hidden identity metadata.
        let hidden = !jackdaw_core::player_view::shows_face(card, AreaId::Hand);
        if hidden {
            dst.hand.push(CardView {
                index,
                sort_id: 0,
                rank: None,
                suit: None,
                enhancement: None,
                edition: None,
                seal: None,
                debuffed: false,
                forced_selection: card.ability.forced_selection,
                base_chips: 0.0,
            });
            continue;
        }
        let enhancement = if card.set() == CenterSet::Enhanced {
            Some(Cow::Borrowed(card.center.key()))
        } else {
            None
        };
        // Stone cards have no rank/suit and their chip value is bonus + perma_bonus only.
        let is_stone = card.is_stone();
        let base_chips = if is_stone {
            card.ability.bonus + card.ability.perma_bonus
        } else {
            card.base.as_ref().map_or(0.0, |b| b.nominal())
                + card.ability.bonus
                + card.ability.perma_bonus
        };

        dst.hand.push(CardView {
            index,
            sort_id: card.sort_id,
            rank: if is_stone {
                None
            } else {
                card.base.as_ref().map(|b| Cow::Borrowed(b.value.name()))
            },
            suit: if is_stone {
                None
            } else {
                card.base.as_ref().map(|b| Cow::Borrowed(b.suit.name()))
            },
            enhancement,
            edition: card.edition.map(|e| Cow::Borrowed(e.kind.name())),
            seal: card.seal.map(|s| Cow::Borrowed(s.name())),
            debuffed: card.debuff,
            forced_selection: card.ability.forced_selection,
            base_chips,
        });
    }

    dst.jokers.clear();
    for (index, card) in gs.areas.jokers().iter().enumerate() {
        // Public-State-Only: face-down jokers (Amber Acorn) reveal no key/stats/stickers.
        if card.facing != jackdaw_core::card::Facing::Front {
            dst.jokers.push(JokerView {
                index,
                sort_id: 0,
                key: Cow::Borrowed("hidden"),
                name: Cow::Borrowed("Hidden Joker"),
                edition: None,
                sell_cost: 0,
                eternal: false,
                perishable: false,
                rental: false,
                debuffed: false,
                chips_val: 0.0,
                mult_val: 0.0,
                x_mult_val: 1.0,
                is_scaling: false,
                scaling_counter: 0.0,
                perish_tally: 0.0,
                mult: 0.0,
                h_mult: 0.0,
                h_x_mult: 0.0,
                h_dollars: 0.0,
                p_dollars: 0.0,
                t_mult: 0.0,
                t_chips: 0.0,
                x_mult: 0.0,
                h_size: 0.0,
                d_size: 0.0,
                extra_value: 0.0,
                perma_bonus: 0.0,
                bonus: 0.0,
                hands_played_at_create: 0.0,
                extra: None,
                forced_selection: false,
                invis_rounds: None,
                caino_xmult: None,
                yorick_discards: None,
                burnt_hand: None,
                loyalty_remaining: None,
                to_do_poker_hand: None,
                couponed: false,
                played_this_ante: false,
                perma_debuff: false,
                queue_negative_removal: false,
            });
            continue;
        }
        let (chips_val, mult_val, x_mult_val, is_scaling, scaling_counter) =
            extract_joker_functional_stats(card);
        let ability = extract_joker_ability_fields(card, include_extra_json);
        dst.jokers.push(JokerView {
            index,
            sort_id: card.sort_id,
            key: Cow::Borrowed(card.center.key()),
            name: Cow::Borrowed(card.name()),
            edition: card.edition.map(|e| Cow::Borrowed(e.kind.name())),
            sell_cost: finite_round_i64(card.sell_cost),
            eternal: card.ability.eternal,
            perishable: card.ability.perishable,
            rental: card.ability.rental,
            debuffed: card.debuff,
            chips_val,
            mult_val,
            x_mult_val,
            is_scaling,
            scaling_counter,
            perish_tally: card.ability.perish_tally.get().unwrap_or(0.0),
            mult: ability.mult,
            h_mult: ability.h_mult,
            h_x_mult: ability.h_x_mult,
            h_dollars: ability.h_dollars,
            p_dollars: ability.p_dollars,
            t_mult: ability.t_mult,
            t_chips: ability.t_chips,
            x_mult: ability.x_mult,
            h_size: ability.h_size,
            d_size: ability.d_size,
            extra_value: ability.extra_value,
            perma_bonus: ability.perma_bonus,
            bonus: ability.bonus,
            hands_played_at_create: ability.hands_played_at_create,
            extra: ability.extra,
            forced_selection: ability.forced_selection,
            invis_rounds: ability.invis_rounds,
            caino_xmult: ability.caino_xmult,
            yorick_discards: ability.yorick_discards,
            burnt_hand: ability.burnt_hand,
            loyalty_remaining: ability.loyalty_remaining,
            to_do_poker_hand: ability.to_do_poker_hand,
            couponed: ability.couponed,
            played_this_ante: ability.played_this_ante,
            perma_debuff: ability.perma_debuff,
            queue_negative_removal: ability.queue_negative_removal,
        });
    }

    dst.consumables.clear();
    for (index, card) in gs.areas.consumables().iter().enumerate() {
        dst.consumables.push(ConsumableView {
            index,
            sort_id: card.sort_id,
            key: Cow::Borrowed(card.center.key()),
            name: Cow::Borrowed(card.name()),
            set: Cow::Borrowed(card.set().name()),
            sell_cost: finite_round_i64(card.sell_cost),
        });
    }

    dst.shop_items.clear();
    for (i, c) in gs.areas.shop_jokers().iter().enumerate() {
        dst.shop_items
            .push(card_shop_view(i, c, include_extra_json));
    }
    dst.shop_vouchers.clear();
    for (i, c) in gs.areas.shop_vouchers().iter().enumerate() {
        dst.shop_vouchers
            .push(card_shop_view(i, c, include_extra_json));
    }
    dst.shop_boosters.clear();
    for (i, c) in gs.areas.shop_booster().iter().enumerate() {
        dst.shop_boosters
            .push(card_shop_view(i, c, include_extra_json));
    }
    dst.pack_cards.clear();
    for (i, c) in gs.areas.pack_cards().iter().enumerate() {
        dst.pack_cards
            .push(card_shop_view(i, c, include_extra_json));
    }

    let deck_remaining = gs.areas.deck().len();
    let mut deck_total: usize = 0;
    let mut deck_summary = DeckSummaryView::default();
    for area in AreaId::PLAYING {
        let is_deck = area == AreaId::Deck;
        for card in gs.areas.get(area).iter() {
            deck_total += 1;
            let key = card.center.key();
            if card.set() == CenterSet::Enhanced {
                deck_summary.enhanced_cards += 1;
                if let Some(idx) = enhancement_to_index(key) {
                    deck_summary.full_enhancement_counts[idx] += 1;
                    if is_deck {
                        deck_summary.remaining_enhancement_counts[idx] += 1;
                    }
                }
                match key {
                    "m_steel" => deck_summary.steel_cards += 1,
                    "m_glass" => deck_summary.glass_cards += 1,
                    "m_gold" => deck_summary.gold_cards += 1,
                    _ => {}
                }
            }
            if let Some(ed) = card.edition {
                deck_summary.edition_cards += 1;
                let ed_idx = edition_to_index(ed.kind);
                deck_summary.full_edition_counts[ed_idx] += 1;
                if is_deck {
                    deck_summary.remaining_edition_counts[ed_idx] += 1;
                }
            }
            if let Some(seal) = card.seal {
                deck_summary.seal_cards += 1;
                let seal_idx = seal_to_index(seal);
                deck_summary.full_seal_counts[seal_idx] += 1;
                if is_deck {
                    deck_summary.remaining_seal_counts[seal_idx] += 1;
                }
            }
            if key != "m_stone"
                && let Some(ref base) = card.base
            {
                let suit_idx = suit_to_index(base.suit);
                let rank_idx = rank_to_index(base.value);
                deck_summary.suit_counts[suit_idx] += 1;
                deck_summary.full_deck_rank_counts[rank_idx] += 1;
                if is_deck {
                    deck_summary.remaining_suit_counts[suit_idx] += 1;
                    deck_summary.remaining_rank_counts[rank_idx] += 1;
                }
                match base.value {
                    Rank::Jack | Rank::Queen | Rank::King => deck_summary.face_cards += 1,
                    Rank::Ace => deck_summary.aces += 1,
                    _ => {}
                }
            }
        }
    }

    dst.poker_hands.clear();
    for h in HandType::ALL {
        let st = &gs.hands[h.index()];
        dst.poker_hands.push(PokerHandView {
            name: Cow::Borrowed(h.name()),
            level: finite_trunc_u32(st.level.max(1.0)),
            chips: st.chips,
            mult: st.mult,
            played: finite_trunc_u32(st.played.max(0.0)),
        });
    }

    dst.upcoming_boss_key = gs.round_resets.blind_choices[2].map(|b| Cow::Borrowed(b.key()));
    dst.blind_tags.clear();
    match gs.round_resets.blind_tags {
        Some([t0, t1]) => {
            dst.blind_tags.push(t0.map(|t| Cow::Borrowed(t.key())));
            dst.blind_tags.push(t1.map(|t| Cow::Borrowed(t.key())));
        }
        None => {
            dst.blind_tags.push(None);
            dst.blind_tags.push(None);
        }
    }
    // Public-State-Only (F8): mirror PlayerView `blinds()`: orbital_hand is public for a
    // Small/Big slot only while its skip tag is `tag_orbital`; Boss has no skip tag.
    let small_is_orbital = gs
        .round_resets
        .blind_tags
        .and_then(|tags| tags[0])
        .is_some_and(|tag| tag.key() == "tag_orbital");
    let big_is_orbital = gs
        .round_resets
        .blind_tags
        .and_then(|tags| tags[1])
        .is_some_and(|tag| tag.key() == "tag_orbital");
    let orbital = if (small_is_orbital || big_is_orbital) && !gs.orbital_choices.is_empty() {
        let ante = gs.round_resets.ante;
        match ante_static_key(ante) {
            Some(key) => gs.orbital_choices.get(key),
            None => gs.orbital_choices.get(&ante.to_string()),
        }
    } else {
        None
    };
    dst.orbital_hand_small = if small_is_orbital {
        orbital.map(|hands| Cow::Borrowed(hands[0].name()))
    } else {
        None
    };
    dst.orbital_hand_big = if big_is_orbital {
        orbital.map(|hands| Cow::Borrowed(hands[1].name()))
    } else {
        None
    };
    dst.orbital_hand_boss = None;
    dst.used_vouchers.clear();
    if !gs.sets.used_vouchers.is_empty() {
        dst.used_vouchers
            .extend(gs.sets.used_vouchers.iter().map(|c| Cow::Borrowed(c.key())));
        if dst.used_vouchers.len() > 1 {
            dst.used_vouchers.sort_unstable();
        }
    }
    dst.held_tags.clear();
    dst.held_tags
        .extend(gs.tags.iter().map(|t| Cow::Borrowed(t.id.key())));
    let active_eye = gs
        .blind
        .as_ref()
        .is_some_and(|b| !b.disabled && b.key.is_some_and(|k| k.get().name == "The Eye"));
    let active_mouth = gs
        .blind
        .as_ref()
        .is_some_and(|b| !b.disabled && b.key.is_some_and(|k| k.get().name == "The Mouth"));
    dst.round_played_hands.clear();
    for h in HandType::ALL {
        dst.round_played_hands.push(if active_eye {
            gs.blind.as_ref().is_some_and(|b| b.eye_hands.contains(&h))
        } else if active_mouth {
            gs.blind.as_ref().is_some_and(|b| b.mouth_hand == Some(h))
        } else {
            gs.hands[h.index()].played_this_round > 0.0
        });
    }

    dst.schema_version = Cow::Borrowed(SCHEMA_VERSION);
    dst.phase = phase;
    dst.ante = finite_trunc_u32(gs.round_resets.ante.max(1.0));
    dst.round = finite_trunc_u32(gs.round.max(0.0));
    dst.stake = finite_trunc_u8(gs.stake.max(1.0));
    dst.won = is_true_win(gs);
    dst.dollars = finite_round_i64(gs.dollars);
    dst.interest_cap = finite_round_i64(gs.interest_cap);
    dst.reroll_cost = finite_round_i64(gs.current_round.reroll_cost);
    dst.hands_left = finite_trunc_u32(gs.current_round.hands_left.max(0.0));
    dst.discards_left = finite_trunc_u32(gs.current_round.discards_left.max(0.0));
    dst.chips = gs.chips;
    dst.blind_chips = blind_chips;
    dst.joker_limit = finite_trunc_usize(gs.joker_slots.max(0.0));
    dst.consumable_limit = finite_trunc_usize(gs.consumable_slots.max(0.0));
    dst.deck_remaining = deck_remaining;
    dst.deck_total = deck_total;
    dst.deck_summary = deck_summary;
    dst.free_rerolls = finite_trunc_u32(gs.current_round.free_rerolls.max(0.0));
    dst.blind_on_deck = gs.blind_on_deck.map(|s| Cow::Borrowed(s.name()));
    dst.pack_choices_left = gs
        .pack
        .as_ref()
        .map_or(0, |p| finite_trunc_u32(p.choices_remaining.max(0.0)));
    dst.last_tarot_planet = gs.last_tarot_planet.map(|c| Cow::Borrowed(c.key()));
    dst.most_played_hand = Some(Cow::Borrowed(
        gs.current_round.most_played_poker_hand.name(),
    ));
    // Public-State-Only (F1): mirror vendor `player_view::round_cards` visibility. Each
    // round-card value is exposed only while the matching joker is face-up in Jokers,
    // ShopJokers or PackCards; otherwise it stays hidden RNG state (None).
    let round_card_shown = |name: &str| {
        [AreaId::Jokers, AreaId::ShopJokers, AreaId::PackCards]
            .iter()
            .any(|&area| {
                gs.areas
                    .get(area)
                    .iter()
                    .any(|c| c.facing == Facing::Front && c.name() == name)
            })
    };
    dst.round_idol_suit = if round_card_shown("The Idol") {
        Some(Cow::Borrowed(gs.current_round.idol_card.0.name()))
    } else {
        None
    };
    dst.round_idol_rank = if round_card_shown("The Idol") {
        Some(Cow::Borrowed(gs.current_round.idol_card.1.name()))
    } else {
        None
    };
    dst.round_mail_rank = if round_card_shown("Mail-In Rebate") {
        Some(Cow::Borrowed(gs.current_round.mail_card.name()))
    } else {
        None
    };
    dst.round_ancient_suit = if round_card_shown("Ancient Joker") {
        gs.current_round
            .ancient_card
            .map(|s| Cow::Borrowed(s.name()))
    } else {
        None
    };
    dst.round_castle_suit = if round_card_shown("Castle") {
        Some(Cow::Borrowed(gs.current_round.castle_card.name()))
    } else {
        None
    };
    dst.skips = finite_trunc_u32(gs.skips.max(0.0));
    dst.hands_played = finite_trunc_u32(gs.hands_played.max(0.0));
    dst.unused_discards = finite_trunc_u32(gs.unused_discards.max(0.0));
    dst.hand_size = finite_trunc_u32(gs.hand_size.max(0.0));
    dst.bankrupt_at = finite_round_i64(gs.bankrupt_at);
    dst.shop_free = gs.sim.shop_free;
    dst.back = Cow::Borrowed(gs.back.key());
    dst.no_blind_reward_small = match gs.modifier("no_blind_reward") {
        Some(LuaValue::Table(t)) => t.get("Small").is_some_and(|v| v.truthy()),
        _ => false,
    };
    dst.stake_scaling = gs
        .modifiers
        .get("scaling")
        .and_then(LuaValue::as_num)
        .unwrap_or(0.0);
    dst.enable_eternals_in_shop = gs.modifier("enable_eternals_in_shop").is_some();
    dst.enable_perishables_in_shop = gs.modifier("enable_perishables_in_shop").is_some();
    dst.enable_rentals_in_shop = gs.modifier("enable_rentals_in_shop").is_some();
    dst.no_interest = gs.modifier("no_interest").is_some();
    dst.interest_amount = finite_round_i32(gs.interest_amount);
    dst.rental_rate = finite_round_i32(gs.rental_rate);
    dst.ante_scaling = gs.starting_params.ante_scaling;
    dst.money_per_hand = gs
        .modifiers
        .get("money_per_hand")
        .and_then(LuaValue::as_num)
        .map_or(1, finite_round_i32);
    dst.money_per_discard = gs
        .modifiers
        .get("money_per_discard")
        .and_then(LuaValue::as_num)
        .map_or(0, finite_round_i32);
    dst.spectral_rate = gs.spectral_rate;
    // F6 public round/usage counters (v11_zero_drop_p2): PlayerView exposes
    // current_round.hands_played/discards_used, current_round.cash_out and the
    // consumeable_usage totals map directly from public game state.
    dst.round_hands_played = finite_trunc_u32(gs.current_round.hands_played.max(0.0));
    dst.round_discards_used = finite_trunc_u32(gs.current_round.discards_used.max(0.0));
    dst.round_cash_out = gs.sim.pending_cashout;
    let usage = &gs.consumeable_usage.totals;
    dst.usage_tarot = finite_trunc_u32(usage.get("tarot").copied().unwrap_or(0.0).max(0.0));
    dst.usage_planet = finite_trunc_u32(usage.get("planet").copied().unwrap_or(0.0).max(0.0));
    dst.usage_spectral = finite_trunc_u32(usage.get("spectral").copied().unwrap_or(0.0).max(0.0));
    dst.usage_all = finite_trunc_u32(usage.get("all").copied().unwrap_or(0.0).max(0.0));
}

/// Reset `mask` in place to an empty mask for `game` (reusing vector capacities).
fn reset_action_mask_into(game: &Game, legal_count: usize, mask: &mut ActionMask) {
    mask.phase = to_phase_kind(game.gs.phase);
    mask.can_select_blind = false;
    mask.can_skip_blind = false;
    mask.can_reroll_boss = false;
    mask.can_play_hand = false;
    mask.can_discard = false;
    mask.hand_size = game.gs.areas.hand().len();
    mask.forced_hand_indices.clear();
    for (i, card) in game.gs.areas.hand().iter().enumerate() {
        if card.ability.forced_selection {
            mask.forced_hand_indices.push(i);
        }
    }
    mask.can_cash_out = false;
    mask.can_reroll = false;
    mask.can_next_round = false;
    mask.buyable_shop_indices.clear();
    mask.redeemable_voucher_indices.clear();
    mask.openable_booster_indices.clear();
    mask.sellable_joker_indices.clear();
    mask.sellable_consumable_indices.clear();
    mask.usable_consumable_indices.clear();
    mask.usable_consumable_choices.clear();
    mask.buy_and_use_choices.clear();
    mask.pickable_pack_indices.clear();
    mask.pickable_pack_choices.clear();
    mask.can_skip_pack = false;
    mask.legal_action_count = legal_count;
}

fn fill_action_mask_from_legal_ref_into(game: &Game, legal: &[Action], mask: &mut ActionMask) {
    reset_action_mask_into(game, legal.len(), mask);
    for act in legal {
        match act {
            Action::SelectBlind => mask.can_select_blind = true,
            Action::SkipBlind => mask.can_skip_blind = true,
            Action::RerollBoss => mask.can_reroll_boss = true,
            Action::PlayHand(_) => mask.can_play_hand = true,
            Action::Discard(_) => mask.can_discard = true,
            Action::CashOut => mask.can_cash_out = true,
            Action::Reroll => mask.can_reroll = true,
            Action::NextRound => mask.can_next_round = true,
            Action::BuyCard(idx) => {
                if !mask.buyable_shop_indices.contains(idx) {
                    mask.buyable_shop_indices.push(*idx);
                }
            }
            Action::RedeemVoucher(idx) => {
                if !mask.redeemable_voucher_indices.contains(idx) {
                    mask.redeemable_voucher_indices.push(*idx);
                }
            }
            Action::OpenBooster(idx) => {
                if !mask.openable_booster_indices.contains(idx) {
                    mask.openable_booster_indices.push(*idx);
                }
            }
            Action::SellCard { area, index } => {
                if *area == AreaId::Jokers && !mask.sellable_joker_indices.contains(index) {
                    mask.sellable_joker_indices.push(*index);
                } else if *area == AreaId::Consumables
                    && !mask.sellable_consumable_indices.contains(index)
                {
                    mask.sellable_consumable_indices.push(*index);
                }
            }
            Action::UseConsumable { index, targets } => {
                if !mask.usable_consumable_indices.contains(index) {
                    mask.usable_consumable_indices.push(*index);
                }
                mask.usable_consumable_choices.push(TargetedActionChoice {
                    index: *index,
                    targets: targets.clone(),
                });
            }
            Action::BuyAndUse { index, targets } => {
                mask.buy_and_use_choices.push(TargetedActionChoice {
                    index: *index,
                    targets: targets.clone(),
                });
            }
            Action::PickPackCard { index, targets } => {
                if !mask.pickable_pack_indices.contains(index) {
                    mask.pickable_pack_indices.push(*index);
                }
                mask.pickable_pack_choices.push(TargetedActionChoice {
                    index: *index,
                    targets: targets.clone(),
                });
            }
            Action::SkipPack => mask.can_skip_pack = true,
            _ => {}
        }
    }
}

/// Extract legal action flags and valid indices directly from `game.legal_actions()`.
pub fn extract_action_mask(game: &Game) -> ActionMask {
    let mut mask = ActionMask::default();
    extract_action_mask_into(game, &mut mask);
    mask
}

/// In-place variant of [`extract_action_mask`] reusing `mask`'s vector capacities.
pub fn extract_action_mask_into(game: &Game, mask: &mut ActionMask) {
    let legal = game.legal_actions();
    fill_action_mask_from_legal_ref_into(game, &legal, mask);
}

/// Build both `ActionMask` and `PointerMask` from a single `game.legal_actions()` scan.
pub fn extract_action_mask_and_pointer_mask(
    game: &Game,
) -> (ActionMask, crate::pointer::PointerMask) {
    let mut mask = ActionMask::default();
    let mut pointer_mask = crate::pointer::PointerMask::default();
    extract_action_mask_and_pointer_mask_into(game, &mut mask, &mut pointer_mask);
    (mask, pointer_mask)
}

/// In-place variant reusing both `ActionMask` and `PointerMask` storage.
pub fn extract_action_mask_and_pointer_mask_into(
    game: &Game,
    mask: &mut ActionMask,
    pointer_mask: &mut crate::pointer::PointerMask,
) {
    let legal = game.legal_actions();
    crate::pointer::extract_pointer_mask_from_legal_into(game, &legal, pointer_mask);
    fill_action_mask_from_legal_ref_into(game, &legal, mask);
}

/// Build [`ActionMask`] from a borrowed `game.legal_actions()` slice (clones only targeted
/// action payloads, keeping the slice usable for legality revalidation).
pub fn extract_action_mask_from_legal_ref(game: &Game, legal: &[Action]) -> ActionMask {
    let mut mask = ActionMask::default();
    fill_action_mask_from_legal_ref_into(game, legal, &mut mask);
    mask
}

/// In-place variant of [`extract_action_mask_from_legal_ref`].
pub fn extract_action_mask_from_legal_ref_into(
    game: &Game,
    legal: &[Action],
    mask: &mut ActionMask,
) {
    fill_action_mask_from_legal_ref_into(game, legal, mask);
}

/// Build [`ActionMask`] from an already-computed owned `game.legal_actions()` vector.
pub fn extract_action_mask_from_legal(game: &Game, legal: Vec<Action>) -> ActionMask {
    let mut mask = ActionMask::default();
    fill_action_mask_from_legal_ref_into(game, &legal, &mut mask);
    mask
}

/// In-place variant of [`extract_action_mask_from_legal`].
pub fn extract_action_mask_from_legal_into(game: &Game, legal: Vec<Action>, mask: &mut ActionMask) {
    fill_action_mask_from_legal_ref_into(game, &legal, mask);
}

/// Ensure `game.gs.sim.next_sort_id` stays strictly above every card `sort_id` across all
/// areas and `pending_deck_bottom`.
///
/// The upstream engine derives some bitmap sizes from `next_sort_id` while indexing cards by
/// their `sort_id`; a restored/cloned game with `next_sort_id <= max(sort_id)` can therefore
/// panic in upstream `non_stone_pick`. For a normal live game this is a no-op.
pub fn sanitize_game_sort_ids(game: &mut Game) {
    let mut max_sort_id = 0u32;
    for area in AreaId::ALL {
        for c in game.gs.areas.get(area).iter() {
            if c.sort_id > max_sort_id {
                max_sort_id = c.sort_id;
            }
        }
    }
    for c in &game.gs.sim.pending_deck_bottom {
        if c.sort_id > max_sort_id {
            max_sort_id = c.sort_id;
        }
    }
    if game.gs.sim.next_sort_id <= max_sort_id {
        game.gs.sim.next_sort_id = max_sort_id.saturating_add(1);
    }
}

/// Close a deadlocked Arcana/Spectral pack that exposes no macro-representable action.
///
/// A Tarot/Spectral pack deals a hand and only permits skipping while that hand is non-empty
/// (unless the hand limit is zero). If a pack card destroys the last hand card while choices
/// remain, every remaining hand-targeted card becomes unusable and `SkipPack` is refused by the
/// engine, leaving the env with an empty action mask. Repair this rare state deterministically by
/// closing the pack through the same engine events as `end_consumeable`, returning to the shop
/// or blind-select screen without consuming hidden RNG or inventing a free pick.
pub fn repair_deadlocked_pack(game: &mut Game) -> bool {
    if game.gs.phase != Phase::PackOpening {
        return false;
    }
    let Some(pack) = game.gs.pack.as_ref() else {
        return false;
    };
    if !matches!(pack.kind.as_str(), "Arcana" | "Spectral") {
        return false;
    }
    let mask = extract_action_mask(game);
    if !mask.pickable_pack_indices.is_empty() || mask.can_skip_pack {
        return false;
    }
    game.queue(Event::PackClose);
    game.queue(Event::PackHandToDeck);
    game.settle();
    true
}

#[cfg(test)]
mod tests {
    use jackdaw_core::action::Action;
    use jackdaw_core::run::RunSpec;
    use jackdaw_data::centers;

    use super::*;
    use crate::schema::{ActionDecision, ActionProposal, OperationMode};

    fn test_run(seed: &str) -> Game {
        Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: seed.to_string(),
            challenge: None,
        })
        .expect("valid run")
    }

    #[test]
    fn extracts_blind_select_and_selecting_hand_roundtrip() {
        let mut game = test_run("CORE_TEST_1");
        let snap1 = extract_snapshot(&game);
        let mask1 = extract_action_mask(&game);
        assert_eq!(snap1.phase, PhaseKind::BlindSelect);
        assert!(mask1.can_select_blind);
        assert!(mask1.can_skip_blind);

        let json = serde_json::to_string(&snap1).expect("serialize snapshot");
        let back: StateSnapshot = serde_json::from_str(&json).expect("deserialize snapshot");
        assert_eq!(snap1, back);

        game.step(&Action::SelectBlind).expect("select blind");
        let snap2 = extract_snapshot(&game);
        let mask2 = extract_action_mask(&game);
        assert_eq!(snap2.phase, PhaseKind::SelectingHand);
        assert_eq!(snap2.hand.len(), 8);
        assert!(mask2.can_play_hand);
        assert!(mask2.can_discard);
        assert_eq!(mask2.hand_size, 8);

        let dec = ActionDecision {
            schema_version: SCHEMA_VERSION.to_string(),
            mode: OperationMode::Advisor,
            should_execute: false,
            action: Some(serde_json::json!(["PlayHand", [0]])),
            proposals: vec![ActionProposal {
                action: serde_json::json!(["PlayHand", [0]]),
                score: 10.0,
                prob: 1.0,
                label: "High Card".to_string(),
            }],
            expected_score: Some(10.0),
            p_win: None,
            latency_ms: 0.1,
            source: "unit-test".to_string(),
        };
        let dec_json = serde_json::to_string(&dec).expect("serialize decision");
        let dec_back: ActionDecision =
            serde_json::from_str(&dec_json).expect("deserialize decision");
        assert_eq!(dec, dec_back);
    }

    #[test]
    fn extracts_joker_public_functional_stats() {
        let mut game = test_run("CORE_JOKER_STATS_TEST");
        let ctx = jackdaw_core::card::CostContext::default();
        let j_stencil = jackdaw_core::card::Card::new(1001, centers::J_JOKER, None, 0.0, &ctx);
        let (c, m, xm, scaling, counter) = extract_joker_functional_stats(&j_stencil);
        assert_eq!(c, 0.0);
        assert_eq!(m, 4.0);
        assert_eq!(xm, 1.0);
        assert!(!scaling);
        assert_eq!(counter, 0.0);

        let mut j_green =
            jackdaw_core::card::Card::new(1002, centers::J_GREEN_JOKER, None, 0.0, &ctx);
        j_green.ability.mult = 12.0;
        j_green.edition = Some(jackdaw_core::card::Edition::new(
            jackdaw_core::card::EditionKind::Polychrome,
        ));
        let (gc, gm, gxm, g_scaling, g_counter) = extract_joker_functional_stats(&j_green);
        assert_eq!(gc, 0.0);
        assert_eq!(gm, 12.0);
        assert!((gxm - 1.5).abs() < 1e-6);
        assert!(g_scaling);
        assert_eq!(g_counter, 12.0);

        game.gs.areas.push(AreaId::Jokers, j_green);
        let snap = extract_snapshot(&game);
        assert_eq!(snap.jokers.len(), 1);
        assert!(snap.jokers[0].is_scaling);
        assert_eq!(snap.jokers[0].scaling_counter, 12.0);
        assert!((snap.jokers[0].x_mult_val - 1.5).abs() < 1e-6);
    }

    #[test]
    fn extracts_public_poker_hands_and_deck_summary() {
        let mut game = test_run("CORE_DECK_HANDS_TEST");
        let snap1 = extract_snapshot(&game);
        assert_eq!(snap1.poker_hands.len(), 12);
        assert_eq!(snap1.deck_total, 52);
        assert_eq!(snap1.deck_summary.suit_counts.iter().sum::<usize>(), 52);
        assert_eq!(snap1.deck_summary.aces, 4);
        assert_eq!(snap1.deck_summary.face_cards, 12);
        assert_eq!(snap1.deck_summary.enhanced_cards, 0);

        let flush_idx = HandType::Flush.index();
        assert_eq!(snap1.poker_hands[flush_idx].name, "Flush");
        let base_chips = snap1.poker_hands[flush_idx].chips;
        let base_mult = snap1.poker_hands[flush_idx].mult;

        // Simulate Planet upgrade (Jupiter) via real consumable execution
        let ctx = jackdaw_core::card::CostContext::default();
        let jupiter = jackdaw_core::card::Card::new(8801, centers::C_JUPITER, None, 0.0, &ctx);
        game.gs.areas.push(AreaId::Consumables, jupiter);
        game.step(&Action::UseConsumable {
            index: 0,
            targets: None,
        })
        .expect("use jupiter");
        let snap2 = extract_snapshot(&game);
        assert_eq!(snap2.poker_hands[flush_idx].level, 2);
        assert!(snap2.poker_hands[flush_idx].chips > base_chips);
        assert!(snap2.poker_hands[flush_idx].mult > base_mult);
        assert!(snap2.upcoming_boss_key.is_some());
        assert_eq!(snap2.blind_tags.len(), 2);

        game.gs.sets.used_vouchers.insert(centers::V_GRABBER);
        let snap3 = extract_snapshot(&game);
        assert!(snap3.used_vouchers.iter().any(|v| v == "v_grabber"));
    }

    #[test]
    fn extracts_v4_full_public_state_and_remaining_deck() {
        let mut game = test_run("CORE_V4_PUBLIC_STATE");
        let snap1 = extract_snapshot(&game);
        assert_eq!(
            snap1
                .deck_summary
                .full_deck_rank_counts
                .iter()
                .sum::<usize>(),
            52
        );
        assert_eq!(
            snap1
                .deck_summary
                .remaining_rank_counts
                .iter()
                .sum::<usize>(),
            52
        );
        assert_eq!(snap1.blind_on_deck.as_deref(), Some("Small"));
        assert_eq!(snap1.back, "b_red");
        assert_eq!(snap1.round_played_hands.len(), 12);
        assert!(snap1.most_played_hand.is_some());

        game.step(&Action::SelectBlind).expect("select blind");
        let snap2 = extract_snapshot(&game);
        assert_eq!(
            snap2
                .deck_summary
                .remaining_rank_counts
                .iter()
                .sum::<usize>()
                + snap2.hand.len(),
            52
        );
        assert_eq!(
            snap2
                .deck_summary
                .remaining_suit_counts
                .iter()
                .sum::<usize>()
                + snap2.hand.len(),
            52
        );
    }

    #[test]
    fn repairs_deadlocked_empty_hand_spectral_pack() {
        use jackdaw_core::game::LuaState;
        use jackdaw_core::state::PackState;

        let mut game = test_run("CORE_PACK_DEADLOCK_REPAIR");
        let ctx = jackdaw_core::card::CostContext::default();
        let familiar = Card::new(9901, centers::C_FAMILIAR, None, 0.0, &ctx);
        game.gs.areas.push(AreaId::PackCards, familiar);
        game.gs.phase = Phase::PackOpening;
        game.rt.state = LuaState::SpectralPack;
        game.rt.state_complete = true;
        game.gs.pack = Some(PackState {
            kind: "Spectral".to_string(),
            choices_remaining: 1.0,
            dealt: Vec::new(),
            return_phase: Phase::Shop,
        });

        let before = extract_action_mask(&game);
        assert!(before.pickable_pack_indices.is_empty());
        assert!(!before.can_skip_pack);

        assert!(repair_deadlocked_pack(&mut game));
        assert_ne!(game.gs.phase, Phase::PackOpening);
        assert!(game.gs.pack.is_none());
        assert!(game.gs.areas.pack_cards().is_empty());
        // A second call is a no-op once the pack has returned.
        assert!(!repair_deadlocked_pack(&mut game));
    }

    #[test]
    fn consumable_legality_matches_slots_and_editions() {
        use jackdaw_core::card::{CostContext, Edition, EditionKind};
        use jackdaw_core::debug::{AddKey, AddSpec};
        use jackdaw_core::game::LuaState;
        use jackdaw_core::state::PackState;
        use jackdaw_data::center_by_key;

        use crate::pointer::{
            POINTER_ACT_USE_CONSUMABLE, POINTER_CONSUMABLE_TOKEN_START, extract_pointer_mask,
        };

        fn selecting_hand(seed: &str) -> Game {
            let mut game = test_run(seed);
            game.step(&Action::SelectBlind).expect("select blind");
            game
        }

        fn add_joker(game: &mut Game, key: &str, edition: Option<EditionKind>) -> u32 {
            let mut spec = AddSpec::new(AddKey::Joker(center_by_key(key).expect(key)));
            spec.edition = edition;
            game.debug_add(&spec).expect("add joker")
        }

        fn add_consumable(game: &mut Game, key: &str) {
            let spec = AddSpec::new(AddKey::Consumable(center_by_key(key).expect(key)));
            game.debug_add(&spec).expect("add consumable");
        }

        // Full 5/5 joker slots: Judgement/The Soul/Wraith and Ankh (check_use) are illegal,
        // while edition/editionless-only consumables and Aura remain legal.
        let mut game = selecting_hand("CORE_CONSUMABLE_SLOTS_FULL");
        for _ in 0..4 {
            add_joker(&mut game, "j_joker", None);
        }
        add_joker(&mut game, "j_invisible", None);
        let keys = [
            "c_judgement",
            "c_soul",
            "c_wraith",
            "c_ankh",
            "c_ectoplasm",
            "c_hex",
            "c_wheel_of_fortune",
            "c_pluto",
            "c_familiar",
            "c_aura",
            "c_emperor",
            "c_fool",
        ];
        for key in keys {
            add_consumable(&mut game, key);
        }
        let snap = extract_snapshot(&game);
        assert_eq!(snap.joker_limit, 5);
        assert_eq!(snap.jokers.len(), 5);
        let mask = extract_action_mask(&game);
        for (idx, key) in keys.iter().enumerate().take(4) {
            assert!(
                !mask.usable_consumable_indices.contains(&idx),
                "full joker slots must block consumable {idx} ({key})"
            );
        }
        for (idx, key) in keys.iter().enumerate().skip(4).take(7) {
            assert!(
                mask.usable_consumable_indices.contains(&idx),
                "consumable {idx} ({key}) should stay legal"
            );
        }
        assert!(!mask.usable_consumable_indices.contains(&11)); // Fool needs last_tarot_planet
        assert!(mask.sellable_joker_indices.contains(&4)); // Invisible Joker sell is unconditional

        // Pointer mask mirrors action legality for the four consumable token slots.
        let mut ptr_full = selecting_hand("CORE_POINTER_FULL_SLOTS");
        for _ in 0..5 {
            add_joker(&mut ptr_full, "j_joker", None);
        }
        for key in ["c_judgement", "c_soul", "c_wraith", "c_ankh"] {
            add_consumable(&mut ptr_full, key);
        }
        let pmask_full = extract_pointer_mask(&ptr_full);
        assert!(!pmask_full.allows_action_type(POINTER_ACT_USE_CONSUMABLE));
        assert!(pmask_full.card_active.iter().all(|&active| active == 0));

        let mut ptr_mixed = selecting_hand("CORE_POINTER_MIXED_SLOTS");
        for _ in 0..5 {
            add_joker(&mut ptr_mixed, "j_joker", None);
        }
        for key in ["c_judgement", "c_pluto", "c_aura", "c_strength"] {
            add_consumable(&mut ptr_mixed, key);
        }
        let pmask = extract_pointer_mask(&ptr_mixed);
        assert!(pmask.allows_action_type(POINTER_ACT_USE_CONSUMABLE));
        assert!(!pmask.allows_entity(POINTER_ACT_USE_CONSUMABLE, POINTER_CONSUMABLE_TOKEN_START));
        for idx in [1usize, 2, 3] {
            assert!(pmask.allows_entity(
                POINTER_ACT_USE_CONSUMABLE,
                POINTER_CONSUMABLE_TOKEN_START + idx
            ));
        }
        assert_eq!(pmask.card_active[0], 0); // Judgement forbidden -> no card target metadata
        assert_eq!(pmask.card_active[1], 0); // Planet takes no hand target
        assert_eq!(pmask.card_active[2], 1); // Aura
        assert_eq!(pmask.card_active[3], 1); // Strength

        // Negative edition expands joker slots from 5 to 6: at 6/6 full Judgement stays
        // illegal; selling one joker leaves 5/6 free and makes all slot-bound consumables legal.
        add_joker(&mut game, "j_joker", Some(EditionKind::Negative));
        let snap = extract_snapshot(&game);
        assert_eq!(snap.joker_limit, 6);
        assert_eq!(snap.jokers.len(), 6);
        let mask_full = extract_action_mask(&game);
        for idx in 0..=3 {
            assert!(
                !mask_full.usable_consumable_indices.contains(&idx),
                "6/6 full slots must block consumable {idx}"
            );
        }
        game.step(&Action::SellCard {
            area: AreaId::Jokers,
            index: 0,
        })
        .expect("sell one joker");
        let snap = extract_snapshot(&game);
        assert_eq!(snap.joker_limit, 6);
        assert_eq!(snap.jokers.len(), 5);
        let mask_free = extract_action_mask(&game);
        for idx in 0..=3 {
            assert!(
                mask_free.usable_consumable_indices.contains(&idx),
                "5/6 slots should allow consumable {idx}"
            );
        }

        // Four of five slots occupied: all slot-bound consumables are legal; 5/5 blocks them.
        let mut boundary = selecting_hand("CORE_CONSUMABLE_SLOTS_BOUNDARY");
        for _ in 0..4 {
            add_joker(&mut boundary, "j_joker", None);
        }
        for key in ["c_judgement", "c_soul", "c_wraith", "c_ankh"] {
            add_consumable(&mut boundary, key);
        }
        let mask = extract_action_mask(&boundary);
        assert_eq!(mask.usable_consumable_indices, vec![0, 1, 2, 3]);
        add_joker(&mut boundary, "j_joker", None);
        let mask = extract_action_mask(&boundary);
        assert!(mask.usable_consumable_indices.is_empty());

        // Ankh exact vanilla rules: at least one Joker and joker_slots > 1; full slots are
        // blocked by Card:check_use for UseConsumable/pack picks, while BuyAndUse only asks
        // can_use_consumeable.
        let mut ankh = selecting_hand("CORE_ANKH_RULES");
        add_consumable(&mut ankh, "c_ankh");
        assert!(
            !extract_action_mask(&ankh)
                .usable_consumable_indices
                .contains(&0)
        );
        add_joker(&mut ankh, "j_joker", None);
        assert!(
            extract_action_mask(&ankh)
                .usable_consumable_indices
                .contains(&0)
        );
        ankh.gs.joker_slots = 1.0;
        assert!(
            !extract_action_mask(&ankh)
                .usable_consumable_indices
                .contains(&0)
        );

        // Ectoplasm/Hex/Wheel require an editionless Joker, but never a free slot.
        let mut editioned = selecting_hand("CORE_EDITION_CONSUMABLES");
        for _ in 0..5 {
            add_joker(&mut editioned, "j_joker", Some(EditionKind::Foil));
        }
        for key in ["c_ectoplasm", "c_hex", "c_wheel_of_fortune"] {
            add_consumable(&mut editioned, key);
        }
        assert!(
            extract_action_mask(&editioned)
                .usable_consumable_indices
                .is_empty()
        );
        add_joker(&mut editioned, "j_joker", None);
        assert_eq!(
            extract_action_mask(&editioned).usable_consumable_indices,
            vec![0, 1, 2]
        );

        // Aura requires exactly one editionless hand card; an all-editioned hand has no target.
        let mut aura = selecting_hand("CORE_AURA_EDITION");
        add_consumable(&mut aura, "c_aura");
        assert_eq!(
            extract_action_mask(&aura).usable_consumable_indices,
            vec![0]
        );
        aura.gs
            .areas
            .get_mut(AreaId::Hand)
            .for_each(|card| card.edition = Some(Edition::new(EditionKind::Foil)));
        assert!(
            extract_action_mask(&aura)
                .usable_consumable_indices
                .is_empty()
        );
        if let Some(card) = aura.gs.areas.get_mut(AreaId::Hand).get_mut(0) {
            card.edition = None;
        }
        assert_eq!(
            extract_action_mask(&aura).usable_consumable_indices,
            vec![0]
        );

        // Shop BuyAndUse: full joker slots block Judgement (can_use) but not Ankh
        // (check_use is not part of G.FUNCS.can_buy_and_use).
        let mut shop = selecting_hand("CORE_SHOP_CONSUMABLE_SLOTS");
        shop.gs.phase = Phase::Shop;
        shop.rt.state = LuaState::Shop;
        shop.rt.state_complete = true;
        shop.gs.dollars = 100.0;
        for _ in 0..5 {
            add_joker(&mut shop, "j_joker", None);
        }
        let ctx = CostContext::default();
        for key in ["c_ankh", "c_judgement", "c_pluto", "c_emperor"] {
            let center = center_by_key(key).expect(key);
            shop.gs.areas.push(
                AreaId::ShopJokers,
                Card::new(
                    9000 + shop.gs.areas.shop_jokers().len() as u32,
                    center,
                    None,
                    0.0,
                    &ctx,
                ),
            );
        }
        let shop_mask = extract_action_mask(&shop);
        let buy_use: Vec<usize> = shop_mask
            .buy_and_use_choices
            .iter()
            .map(|c| c.index)
            .collect();
        assert!(!buy_use.contains(&1)); // Judgement at full joker slots
        assert!(buy_use.contains(&0)); // Ankh allowed by can_use_consumeable alone
        assert!(buy_use.contains(&2)); // Planet always usable
        assert!(buy_use.contains(&3)); // The Emperor has consumable room

        // Pack picks use check_use as well: Ankh and Judgement are masked out at full slots.
        let mut pack = selecting_hand("CORE_PACK_CONSUMABLE_SLOTS");
        for _ in 0..5 {
            add_joker(&mut pack, "j_joker", None);
        }
        pack.gs.phase = Phase::PackOpening;
        pack.rt.state = LuaState::SpectralPack;
        pack.rt.state_complete = true;
        pack.gs.pack = Some(PackState {
            kind: "Spectral".to_string(),
            choices_remaining: 1.0,
            dealt: Vec::new(),
            return_phase: Phase::Shop,
        });
        for key in ["c_ankh", "c_judgement", "c_pluto"] {
            let center = center_by_key(key).expect(key);
            pack.gs.areas.push(
                AreaId::PackCards,
                Card::new(
                    9100 + pack.gs.areas.pack_cards().len() as u32,
                    center,
                    None,
                    0.0,
                    &ctx,
                ),
            );
        }
        let pack_mask = extract_action_mask(&pack);
        assert_eq!(pack_mask.pickable_pack_indices, vec![2]);
    }

    #[test]
    fn is_true_win_rejects_ante8_boss_defeat_and_accepts_genuine_win() {
        let mut game = test_run("CORE_TRUE_WIN_TEST");
        game.gs.win_ante = 8.0;
        game.gs.round_resets.ante = 8.0;
        game.gs.phase = Phase::SelectingHand;
        game.gs.won = false;
        assert!(!is_true_win(&game.gs));
        assert!(!extract_snapshot(&game).won);

        // Ante-8 Boss defeat: vendor sets `won=true` before `game_over` and does not
        // advance the ante, so the raw flag leaks into a false win without the guard.
        game.gs.won = true;
        game.gs.phase = Phase::GameOver;
        assert!(!is_true_win(&game.gs));
        assert!(!extract_snapshot(&game).won);

        // Genuine Ante-8 win advances the ante to 9 via EaseAnte and leaves GameOver.
        for phase in [Phase::RoundEval, Phase::Shop, Phase::BlindSelect] {
            game.gs.phase = phase;
            game.gs.round_resets.ante = 9.0;
            assert!(is_true_win(&game.gs));
            assert!(extract_snapshot(&game).won);
        }

        // Endless loss after a genuine win remains a true win (ante 9 > win_ante 8).
        game.gs.phase = Phase::GameOver;
        game.gs.round_resets.ante = 9.0;
        assert!(is_true_win(&game.gs));
        assert!(extract_snapshot(&game).won);

        // A non-GameOver won flag is a true win regardless of the ante field.
        game.gs.phase = Phase::Shop;
        game.gs.round_resets.ante = 8.0;
        assert!(is_true_win(&game.gs));
    }

    #[test]
    fn finite_cast_helpers_preserve_valid_values_and_guard_nonfinite() {
        assert_eq!(finite_round_i64(2.5), 3);
        assert_eq!(finite_round_i64(-2.5), -3);
        assert_eq!(finite_round_i64(0.0), 0);
        assert_eq!(finite_round_i64(f64::NAN), 0);
        assert_eq!(finite_round_i64(f64::INFINITY), 0);
        assert_eq!(finite_round_i64(f64::NEG_INFINITY), 0);
        assert_eq!(finite_round_i64(1e30), i64::MAX);
        assert_eq!(finite_round_i64(-1e30), i64::MIN);

        assert_eq!(finite_round_i32(2.5), 3);
        assert_eq!(finite_round_i32(-2.5), -3);
        assert_eq!(finite_round_i32(f64::NAN), 0);
        assert_eq!(finite_round_i32(f64::INFINITY), 0);
        assert_eq!(finite_round_i32(1e30), i32::MAX);
        assert_eq!(finite_round_i32(-1e30), i32::MIN);

        assert_eq!(finite_trunc_u32(3.9), 3);
        assert_eq!(finite_trunc_u32(0.0), 0);
        assert_eq!(finite_trunc_u32(-4.0), 0);
        assert_eq!(finite_trunc_u32(f64::NAN), 0);
        assert_eq!(finite_trunc_u32(f64::NEG_INFINITY), 0);
        assert_eq!(finite_trunc_u32(f64::INFINITY), u32::MAX);
        assert_eq!(finite_trunc_u32(1e30), u32::MAX);

        assert_eq!(finite_trunc_u8(7.9), 7);
        assert_eq!(finite_trunc_u8(-1.0), 0);
        assert_eq!(finite_trunc_u8(f64::NAN), 0);
        assert_eq!(finite_trunc_u8(f64::INFINITY), u8::MAX);
        assert_eq!(finite_trunc_u8(1e30), u8::MAX);

        assert_eq!(finite_trunc_usize(5.9), 5);
        assert_eq!(finite_trunc_usize(-1.0), 0);
        assert_eq!(finite_trunc_usize(f64::NAN), 0);
        assert_eq!(finite_trunc_usize(f64::INFINITY), usize::MAX);
    }

    #[test]
    fn extract_snapshot_sanitizes_nonfinite_numeric_state() {
        let mut game = test_run("CORE_NONFINITE_STATE");
        game.gs.dollars = f64::NAN;
        game.gs.interest_cap = f64::INFINITY;
        game.gs.stake = f64::NAN;
        game.gs.round = f64::NEG_INFINITY;
        let snap = extract_snapshot(&game);
        assert_eq!(snap.dollars, 0);
        assert_eq!(snap.interest_cap, 0);
        assert_eq!(snap.stake, 1);
        assert_eq!(snap.round, 0);
    }

    #[test]
    fn sum_extra_entries_matches_btreemap_order_and_edge_cases() {
        use jackdaw_core::card::ExtraVal;

        static LABEL: &str = "s";
        // Non-associative cancellation: ascending key order ("a", "b", "c") gives 0.0,
        // whereas insertion order ("a", "c", "b") would give 1.0.
        let entries = [
            ("a", ExtraVal::Num(1.0e16)),
            ("c", ExtraVal::Num(-1.0e16)),
            ("b", ExtraVal::Num(1.0)),
        ];
        assert_eq!(
            sum_extra_entries(entries.iter().map(|(k, v)| (*k, v))).to_bits(),
            0.0_f64.to_bits()
        );

        // Duplicate key overwrite (last-write-wins) including non-numeric overwrite.
        let dup_entries = [
            ("x", ExtraVal::Num(10.0)),
            ("y", ExtraVal::Num(5.0)),
            ("x", ExtraVal::Bool(true)),
            ("z", ExtraVal::Str(&LABEL)),
            ("n", ExtraVal::Num(f64::NAN)),
            ("p", ExtraVal::Num(f64::INFINITY)),
            ("m", ExtraVal::Num(-0.0)),
        ];
        assert_eq!(
            sum_extra_entries(dup_entries.iter().map(|(k, v)| (*k, v))).to_bits(),
            5.0_f64.to_bits()
        );

        // > 8 entries forces BTreeMap overflow fallback cleanly.
        let many = [
            ("k9", ExtraVal::Num(-1.0e16)),
            ("k1", ExtraVal::Num(1.0e16)),
            ("k2", ExtraVal::Num(1.0)),
            ("k3", ExtraVal::Bool(false)),
            ("k4", ExtraVal::Num(2.0)),
            ("k5", ExtraVal::Str(&LABEL)),
            ("k6", ExtraVal::Num(3.0)),
            ("k7", ExtraVal::Num(4.0)),
            ("k8", ExtraVal::Num(5.0)),
            ("k0", ExtraVal::Num(6.0)),
        ];
        let mut expected_map = std::collections::BTreeMap::new();
        for (k, v) in &many {
            let num = match v {
                ExtraVal::Num(x) if x.is_finite() => Some(if *x == 0.0 { 0.0 } else { *x }),
                _ => None,
            };
            expected_map.insert(*k, num);
        }
        let expected_sum: f64 = expected_map.into_values().flatten().sum();
        assert_eq!(
            sum_extra_entries(many.iter().map(|(k, v)| (*k, v))).to_bits(),
            expected_sum.to_bits()
        );
    }

    #[test]
    fn extract_snapshot_into_is_token_bit_exact_and_avoids_extra_json_maps() {
        use crate::token_encoder::{TokenVersion, encode_entity_tokens_for};
        use jackdaw_core::card::Extra;

        let mut game = test_run("CORE_FAST_EXTRACT_0ULP");
        game.step(&Action::SelectBlind).expect("select blind");
        // Insert representative jokers covering Nil, Num, Str, and Table extras.
        let ctx = jackdaw_core::card::CostContext::default();
        let mut j_num = jackdaw_core::card::Card::new(9001, centers::J_JOKER, None, 0.0, &ctx);
        j_num.ability.extra = Extra::Num(4.0);
        let mut j_neg_zero = jackdaw_core::card::Card::new(9002, centers::J_JOKER, None, 0.0, &ctx);
        j_neg_zero.ability.extra = Extra::Num(-0.0);
        let mut j_nan = jackdaw_core::card::Card::new(9003, centers::J_JOKER, None, 0.0, &ctx);
        j_nan.ability.extra = Extra::Num(f64::NAN);
        let mut j_inf = jackdaw_core::card::Card::new(9004, centers::J_JOKER, None, 0.0, &ctx);
        j_inf.ability.extra = Extra::Num(f64::INFINITY);
        let mut j_str = jackdaw_core::card::Card::new(9005, centers::J_JOKER, None, 0.0, &ctx);
        j_str.ability.extra = Extra::Str("hearts");
        let j_table = jackdaw_core::card::Card::new(9006, centers::J_SQUARE, None, 0.0, &ctx);
        let j_nil = jackdaw_core::card::Card::new(9007, centers::J_BLUEPRINT, None, 0.0, &ctx);
        for card in [j_num, j_neg_zero, j_nan, j_inf, j_str, j_table, j_nil] {
            game.gs.areas.push(AreaId::Jokers, card);
        }

        // Also seed vouchers & orbital state to verify sorted_keys and ante_static_key parity.
        game.gs.sets.used_vouchers.insert(centers::V_TELESCOPE);
        game.gs.sets.used_vouchers.insert(centers::V_OVERSTOCK_NORM);
        game.gs.sets.used_vouchers.insert(centers::V_GRABBER);

        let full = extract_snapshot(&game);
        let mut fast = StateSnapshot::default();
        extract_snapshot_into(&game, &mut fast);

        // Full path preserves JSON maps/strings; fast path avoids Object/String allocations.
        assert!(matches!(
            full.jokers[5].extra,
            Some(serde_json::Value::Object(_))
        ));
        assert!(matches!(
            full.jokers[4].extra,
            Some(serde_json::Value::String(_))
        ));
        assert!(fast.jokers.iter().all(|j| !matches!(
            j.extra,
            Some(serde_json::Value::Object(_) | serde_json::Value::String(_))
        )));
        assert!(fast.shop_items.iter().all(|j| !matches!(
            j.extra,
            Some(serde_json::Value::Object(_) | serde_json::Value::String(_))
        )));

        // Sorted vouchers match CenterBits::sorted_keys() exactly.
        let expected_vouchers: Vec<String> = game
            .gs
            .sets
            .used_vouchers
            .sorted_keys()
            .into_iter()
            .map(str::to_string)
            .collect();
        let actual_vouchers: Vec<String> =
            fast.used_vouchers.iter().map(|v| v.to_string()).collect();
        assert_eq!(actual_vouchers, expected_vouchers);
        assert_eq!(full.used_vouchers, fast.used_vouchers);

        // Remaining deck counts match full-snapshot single-pass results.
        assert_eq!(full.deck_summary, fast.deck_summary);

        // Token encoder outputs are 0-ULP bit-exact across V11 layout.
        let t_full = encode_entity_tokens_for(TokenVersion::V11ZeroDropP2, &full, None, None, None);
        let t_fast = encode_entity_tokens_for(TokenVersion::V11ZeroDropP2, &fast, None, None, None);
        for (a, b) in t_full.global.iter().zip(&t_fast.global) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in t_full.group_feats.iter().zip(&t_fast.group_feats) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(t_full.cat_ids, t_fast.cat_ids);
        assert_eq!(t_full.pad_mask, t_fast.pad_mask);

        // Verify ante_static_key covers 1..=8 identically to f64::to_string().
        for ante in 1..=8 {
            assert_eq!(
                ante_static_key(ante as f64),
                Some(ante.to_string().as_str())
            );
        }
        assert_eq!(ante_static_key(0.0), None);
        assert_eq!(ante_static_key(9.0), None);
        assert_eq!(ante_static_key(1.5), None);

        // Exercise +inf / -inf / NaN sum handling in extra_to_summary_value via real Extra::Num.
        assert_eq!(
            extra_to_summary_value(&Extra::Num(f64::NAN)),
            Some(serde_json::Value::Bool(false))
        );
        assert_eq!(
            extra_to_summary_value(&Extra::Num(f64::NEG_INFINITY)),
            Some(serde_json::Value::Bool(false))
        );
        assert_eq!(
            extra_to_summary_value(&Extra::Num(-0.0)),
            Some(serde_json::Value::Number(serde_json::Number::from(0)))
        );
    }
}
