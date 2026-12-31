//! Read-only public-snapshot bridge to the pure-physics joker-order solver.
//!
//! Reconstructs a public-state-only `jackdaw_core::Game` from the canonical
//! `StateSnapshot` (no hidden deck order, RNG state, or privileged fields) and runs
//! the same legacy greedy `solve_combat` + `SwapJokersRight` loop used by the
//! learning/evaluation Rust engines (4-swap per-hand cap). Python live agents call
//! this through the PyO3 `joker_reorder_json` helper and never implement joker-order
//! heuristics in Python.

use std::cell::RefCell;
use std::collections::HashMap;

use balatro_core::schema::{CardView, JokerView, PhaseKind, StateSnapshot};
use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Base, Card, CostContext, EditionKind, Facing, Rank, Seal, Suit};
use jackdaw_core::game::Game;
use jackdaw_core::hand_eval::HandType;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::{BlindState, HandState, Phase};
use jackdaw_data::{CenterSet, blind_by_key, center_by_key, centers};

use balatro_solver::{PlaySubsets, SolverScratch, solve_combat_with_subsets_opt};

/// Result of the read-only joker reorder calculation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JokerReorderPlan {
    /// Old joker indices in the new display order (`rearrange {"jokers": target_order}`).
    pub target_order: Vec<usize>,
    /// Adjacent `SwapJokersRight(idx)` indices applied to obtain `target_order`.
    pub swaps: Vec<usize>,
    /// Solver expected score before ordering.
    pub before_score: f64,
    /// Solver expected score after ordering (current order when capped/no-op).
    pub after_score: f64,
    /// Hand type from the final solver pass.
    pub hand_type: String,
    /// True when the applied swaps changed the order.
    pub improved: bool,
    /// Machine-readable reason (`reordered`, `noop_optimal`, `noop_few_jokers`, ...).
    pub reason: String,
}

fn edition_kind(name: Option<&str>) -> Option<EditionKind> {
    name.and_then(EditionKind::from_name)
}

fn seal_value(name: Option<&str>) -> Option<Seal> {
    name.and_then(Seal::from_name)
}

fn rank_value(name: Option<&str>) -> Option<Rank> {
    name.and_then(Rank::from_name)
}

fn suit_value(name: Option<&str>) -> Option<Suit> {
    name.and_then(Suit::from_name)
}

/// Apply the current dynamic ability values exposed by `JokerView` on top of
/// `Card::new`'s center-derived ability. Only non-default snapshot values override,
/// so older/missing-gamestate bridges keep center defaults instead of zeroing them.
fn apply_snapshot_joker_stats(card: &mut Card, joker: &JokerView) {
    let edition_chips = card.edition.and_then(|e| e.chips.get()).unwrap_or(0.0);
    let edition_mult = card.edition.and_then(|e| e.mult.get()).unwrap_or(0.0);
    let edition_x = card
        .edition
        .and_then(|e| e.x_mult.get())
        .filter(|x| *x > 0.0)
        .unwrap_or(1.0);
    if joker.chips_val.is_finite() && joker.chips_val > 0.0 {
        let target = (joker.chips_val - edition_chips).max(0.0);
        if target > 0.0 {
            card.ability.t_chips = target;
        }
    }
    if joker.mult_val.is_finite() && joker.mult_val > 0.0 {
        let target = (joker.mult_val - edition_mult).max(0.0);
        if target > 0.0 {
            card.ability.mult = target;
            card.ability.t_mult = 0.0;
        }
    }
    if joker.x_mult_val.is_finite() && joker.x_mult_val > 1.0 {
        let target = (joker.x_mult_val / edition_x).max(1.0);
        let extra_has_xmult = card
            .ability
            .extra
            .table()
            .and_then(|t| t.num("Xmult").or_else(|| t.num("x_mult")))
            .is_some();
        if target > 1.0 {
            if card.ability.caino_xmult.is_some() {
                card.ability.caino_xmult = Some(target).into();
            } else if !extra_has_xmult {
                card.ability.x_mult = target;
            }
        }
    }
    if joker.is_scaling && joker.scaling_counter.is_finite() && joker.scaling_counter > 0.0 {
        if card.ability.caino_xmult.is_some() {
            card.ability.caino_xmult = Some(joker.scaling_counter).into();
        } else if card.ability.yorick_discards.is_some() {
            card.ability.yorick_discards = Some(joker.scaling_counter).into();
        }
    }
}

fn push_joker(
    gs: &mut jackdaw_core::state::GameState,
    joker: &JokerView,
    sort_id: u32,
    hands_played: f64,
) {
    let key = joker.key.as_ref();
    let hidden = key == "hidden";
    let center = center_by_key(key)
        .filter(|c| c.get().set == CenterSet::Joker)
        .unwrap_or(centers::J_JOKER);
    let mut card = Card::new(sort_id, center, None, hands_played, &CostContext::default());
    card.facing = if hidden { Facing::Back } else { Facing::Front };
    card.debuff = joker.debuffed;
    let ed = edition_kind(joker.edition.as_deref());
    card.set_edition(ed, &CostContext::default());
    card.ability.eternal = joker.eternal;
    card.ability.perishable = joker.perishable;
    card.ability.perish_tally = Some(joker.perish_tally).into();
    card.ability.rental = joker.rental;
    card.added_to_deck = true;
    apply_snapshot_joker_stats(&mut card, joker);
    gs.areas.push(AreaId::Jokers, card);
}

fn push_hand_card(
    gs: &mut jackdaw_core::state::GameState,
    view: &CardView,
    sort_id: u32,
    hands_played: f64,
) {
    let is_stone = view.enhancement.as_deref() == Some("m_stone");
    // Stone cards publicly have no rank/suit but still carry m_stone; only true
    // face-down cards (no rank/suit/enhancement) use the hidden placeholder.
    let hidden = !is_stone && (view.rank.is_none() || view.suit.is_none());
    let enhancement = view
        .enhancement
        .as_deref()
        .and_then(center_by_key)
        .filter(|c| c.get().set == CenterSet::Enhanced)
        .unwrap_or(centers::C_BASE);
    let (center, front) = if hidden {
        (
            centers::C_BASE,
            Some(Base::front_for(Suit::Hearts, Rank::Two)),
        )
    } else if is_stone {
        // Engine stone cards keep a placeholder base for sort/nominal calls; the
        // stone center makes is_stone/is_suit/get_id ignore it and score via bonus.
        (enhancement, Some(Base::front_for(Suit::Hearts, Rank::Two)))
    } else {
        let suit = suit_value(view.suit.as_deref()).unwrap_or(Suit::Hearts);
        let rank = rank_value(view.rank.as_deref()).unwrap_or(Rank::Two);
        (enhancement, Some(Base::front_for(suit, rank)))
    };
    let mut card = Card::new(
        sort_id,
        center,
        front,
        hands_played,
        &CostContext::default(),
    );
    card.set_edition(
        edition_kind(view.edition.as_deref()),
        &CostContext::default(),
    );
    card.set_seal(seal_value(view.seal.as_deref()), &CostContext::default());
    card.debuff = view.debuffed;
    card.ability.forced_selection = view.forced_selection;
    card.added_to_deck = true;
    if is_stone && view.base_chips.is_finite() && view.base_chips > 0.0 {
        // extract_snapshot stores stone base_chips as ability.bonus + perma_bonus.
        card.ability.bonus = view.base_chips.max(0.0);
    } else if !hidden && view.base_chips.is_finite() && view.base_chips > 0.0 {
        let nominal = card.base.as_ref().map_or(0.0, Base::nominal);
        if view.base_chips >= nominal {
            card.ability.bonus = view.base_chips - nominal;
        }
    }
    gs.areas.push(AreaId::Hand, card);
}

#[allow(clippy::too_many_arguments)]
fn push_placeholder_playing_card(
    gs: &mut jackdaw_core::state::GameState,
    area: AreaId,
    sort_id: u32,
    hands_played: f64,
    center: jackdaw_data::CenterId,
    suit: Suit,
    rank: Rank,
    edition: Option<EditionKind>,
    seal: Option<Seal>,
) {
    let front = Base::front_for(suit, rank);
    let mut card = Card::new(
        sort_id,
        center,
        Some(front),
        hands_played,
        &CostContext::default(),
    );
    card.set_edition(edition, &CostContext::default());
    card.set_seal(seal, &CostContext::default());
    card.added_to_deck = true;
    gs.areas.push(area, card);
}

fn enhancement_centers() -> [jackdaw_data::CenterId; 8] {
    [
        centers::M_BONUS,
        centers::M_MULT,
        centers::M_WILD,
        centers::M_GLASS,
        centers::M_STEEL,
        centers::M_STONE,
        centers::M_GOLD,
        centers::M_LUCKY,
    ]
}

fn edition_kinds() -> [EditionKind; 4] {
    [
        EditionKind::Foil,
        EditionKind::Holo,
        EditionKind::Polychrome,
        EditionKind::Negative,
    ]
}

fn seal_values() -> [Seal; 4] {
    [Seal::Red, Seal::Blue, Seal::Purple, Seal::Gold]
}

#[derive(Default)]
struct LiveOrderCache {
    templates: HashMap<(jackdaw_data::CenterId, u8), Game>,
    scratch: SolverScratch,
    subsets: PlaySubsets,
}

thread_local! {
    static LIVE_ORDER_CACHE: RefCell<LiveOrderCache> = RefCell::new(LiveOrderCache::default());
}

fn clone_template_game(back: jackdaw_data::CenterId, stake: u8) -> Result<Game, String> {
    LIVE_ORDER_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(template) = cache.templates.get(&(back, stake)) {
            return Ok(template.clone());
        }
        let template = Game::new_run(&RunSpec {
            back,
            stake,
            seed: "PUBLIC_SNAPSHOT_JOKER_REORDER".to_string(),
            challenge: None,
        })?;
        cache.templates.insert((back, stake), template.clone());
        Ok(template)
    })
}

/// Reconstruct the minimal public-state game needed by the scoring/order solver.
///
/// Only canonical public `StateSnapshot` fields are read. A deterministic template
/// run supplies the engine's immutable center tables and run defaults; all mutable
/// public areas/fields are overwritten from the snapshot.
pub fn public_game_from_snapshot(snapshot: &StateSnapshot) -> Result<Game, String> {
    let back = center_by_key(snapshot.back.as_ref())
        .filter(|c| c.get().set == CenterSet::Back)
        .unwrap_or(centers::B_RED);
    let stake = snapshot.stake.clamp(1, 8);
    let template = clone_template_game(back, stake)?;
    let mut gs = template.gs;
    let hands_played = snapshot.hands_played as f64;
    let ante = snapshot.ante.max(1) as f64;

    gs.phase = Phase::SelectingHand;
    gs.back = back;
    gs.stake = f64::from(stake);
    gs.won = snapshot.won;
    gs.dollars = snapshot.dollars as f64;
    gs.chips = snapshot.chips;
    gs.round = snapshot.round as f64;
    gs.skips = snapshot.skips as f64;
    gs.hands_played = hands_played;
    gs.unused_discards = snapshot.unused_discards as f64;
    gs.interest_cap = snapshot.interest_cap as f64;
    gs.interest_amount = snapshot.interest_amount as f64;
    gs.rental_rate = snapshot.rental_rate as f64;
    gs.bankrupt_at = snapshot.bankrupt_at as f64;
    gs.hand_size = snapshot.hand_size as f64;
    gs.joker_slots = snapshot.joker_limit as f64;
    gs.consumable_slots = snapshot.consumable_limit as f64;
    gs.starting_deck_size = snapshot.deck_total as f64;
    gs.round_resets.ante = ante;
    gs.round_resets.blind_ante = ante;
    gs.round_resets.hands = snapshot.hands_left as f64;
    gs.round_resets.discards = snapshot.discards_left as f64;
    gs.round_resets.blind_choices[2] = snapshot.upcoming_boss_key.as_deref().and_then(blind_by_key);
    gs.round_resets.blind_states = ["Defeated", "Defeated", "Current"];
    gs.current_round.hands_left = snapshot.hands_left as f64;
    gs.current_round.discards_left = snapshot.discards_left as f64;
    gs.current_round.reroll_cost = snapshot.reroll_cost as f64;
    gs.current_round.free_rerolls = snapshot.free_rerolls as f64;
    gs.current_round.most_played_poker_hand = snapshot
        .most_played_hand
        .as_deref()
        .and_then(HandType::from_name)
        .unwrap_or(HandType::HighCard);
    if let (Some(suit), Some(rank)) = (
        suit_value(snapshot.round_idol_suit.as_deref()),
        rank_value(snapshot.round_idol_rank.as_deref()),
    ) {
        gs.current_round.idol_card = (suit, rank);
    }
    if let Some(rank) = rank_value(snapshot.round_mail_rank.as_deref()) {
        gs.current_round.mail_card = rank;
    }
    if let Some(suit) = suit_value(snapshot.round_ancient_suit.as_deref()) {
        gs.current_round.ancient_card = Some(suit);
    }
    if let Some(suit) = suit_value(snapshot.round_castle_suit.as_deref()) {
        gs.current_round.castle_card = suit;
    }
    if snapshot.no_interest {
        gs.modifiers.insert(
            "no_interest".to_string(),
            jackdaw_core::state::LuaValue::Bool(true),
        );
    }
    if snapshot.stake_scaling > 0.0 {
        gs.modifiers.insert(
            "scaling".to_string(),
            jackdaw_core::state::LuaValue::Num(snapshot.stake_scaling),
        );
    }
    gs.sim.shop_free = snapshot.shop_free;
    gs.sim.last_score = None;

    for (idx, ph) in snapshot.poker_hands.iter().enumerate() {
        let Some(ht) = HandType::from_name(ph.name.as_ref()) else {
            continue;
        };
        let played_this_round = if snapshot
            .round_played_hands
            .get(idx)
            .copied()
            .unwrap_or(false)
            || snapshot
                .round_played_hands
                .get(ht.index())
                .copied()
                .unwrap_or(false)
        {
            1.0
        } else {
            0.0
        };
        gs.hands[ht.index()] = HandState {
            level: (ph.level.max(1)) as f64,
            chips: ph.chips,
            mult: ph.mult,
            played: ph.played as f64,
            played_this_round,
            visible: true,
        };
    }

    gs.blind = snapshot.blind.as_ref().map(|b| {
        let key = b.key.as_deref().and_then(blind_by_key);
        BlindState {
            key,
            chips: if b.chips_required > 0.0 {
                b.chips_required
            } else {
                snapshot.blind_chips
            },
            mult: 1.0,
            dollars: 0.0,
            boss: b.is_boss,
            disabled: b.disabled,
            triggered: true,
            prepped: false,
            eye_hands: b
                .eye_hands
                .iter()
                .filter_map(|h| HandType::from_name(h.as_ref()))
                .collect(),
            mouth_hand: b.mouth_hand.as_deref().and_then(HandType::from_name),
            discards_sub: None,
            hands_sub: None,
        }
    });
    if let Some(key) = gs.blind.as_ref().and_then(|b| b.key) {
        gs.round_resets.blind_choices[2] = Some(key);
    }

    gs.areas.clear_all();
    let mut next_sort = 1u32;
    for joker in &snapshot.jokers {
        let sort_id = next_sort.max(1);
        next_sort += 1;
        push_joker(&mut gs, joker, sort_id, hands_played);
    }
    for card_view in &snapshot.hand {
        let sort_id = next_sort.max(1);
        next_sort += 1;
        push_hand_card(&mut gs, card_view, sort_id, hands_played);
    }

    // Public deck-count reconstruction (no hidden card identities): synthesize the
    // remaining draw pile and discard pile from the public deck_summary counts.
    let ds = &snapshot.deck_summary;
    let enh_centers = enhancement_centers();
    let editions = edition_kinds();
    let seals = seal_values();
    let mut enh_quota = [0usize; 8];
    for (i, q) in enh_quota.iter_mut().enumerate() {
        *q = ds.remaining_enhancement_counts.get(i).copied().unwrap_or(0);
    }
    let mut edition_quota = [0usize; 4];
    for (i, q) in edition_quota.iter_mut().enumerate() {
        *q = ds.remaining_edition_counts.get(i).copied().unwrap_or(0);
    }
    let mut seal_quota = [0usize; 4];
    for (i, q) in seal_quota.iter_mut().enumerate() {
        *q = ds.remaining_seal_counts.get(i).copied().unwrap_or(0);
    }
    let mut rank_quota = [0usize; 13];
    for (i, q) in rank_quota.iter_mut().enumerate() {
        *q = ds.remaining_rank_counts.get(i).copied().unwrap_or(0);
    }
    let mut suit_quota = [0usize; 4];
    for (i, q) in suit_quota.iter_mut().enumerate() {
        *q = ds.remaining_suit_counts.get(i).copied().unwrap_or(0);
    }
    let suits = [Suit::Hearts, Suit::Diamonds, Suit::Clubs, Suit::Spades];
    let ranks = [
        Rank::Two,
        Rank::Three,
        Rank::Four,
        Rank::Five,
        Rank::Six,
        Rank::Seven,
        Rank::Eight,
        Rank::Nine,
        Rank::Ten,
        Rank::Jack,
        Rank::Queen,
        Rank::King,
        Rank::Ace,
    ];
    let mut take_rank = |offset: usize| -> Rank {
        for step in 0..13 {
            let i = (offset + step) % 13;
            if rank_quota[i] > 0 {
                rank_quota[i] -= 1;
                return ranks[i];
            }
        }
        ranks[offset % 13]
    };
    let mut take_suit = |offset: usize| -> Suit {
        for step in 0..4 {
            let i = (offset + step) % 4;
            if suit_quota[i] > 0 {
                suit_quota[i] -= 1;
                return suits[i];
            }
        }
        suits[offset % 4]
    };
    let take_enh = |quota: &mut [usize; 8]| -> jackdaw_data::CenterId {
        for (i, q) in quota.iter_mut().enumerate() {
            if *q > 0 {
                *q -= 1;
                return enh_centers[i];
            }
        }
        centers::C_BASE
    };
    let take_edition = |quota: &mut [usize; 4]| -> Option<EditionKind> {
        for (i, q) in quota.iter_mut().enumerate() {
            if *q > 0 {
                *q -= 1;
                return Some(editions[i]);
            }
        }
        None
    };
    let take_seal = |quota: &mut [usize; 4]| -> Option<Seal> {
        for (i, q) in quota.iter_mut().enumerate() {
            if *q > 0 {
                *q -= 1;
                return Some(seals[i]);
            }
        }
        None
    };

    let deck_cards = snapshot
        .deck_remaining
        .min(snapshot.deck_total.max(snapshot.deck_remaining));
    for i in 0..deck_cards {
        let center = take_enh(&mut enh_quota);
        let edition = take_edition(&mut edition_quota);
        let seal = take_seal(&mut seal_quota);
        let rank = take_rank(i);
        let suit = take_suit(i);
        let sort_id = next_sort.max(1);
        next_sort += 1;
        push_placeholder_playing_card(
            &mut gs,
            AreaId::Deck,
            sort_id,
            hands_played,
            center,
            suit,
            rank,
            edition,
            seal,
        );
    }
    let discard_count = snapshot
        .deck_total
        .saturating_sub(snapshot.hand.len() + snapshot.deck_remaining);
    for i in 0..discard_count {
        let rank = take_rank(i);
        let suit = take_suit(i);
        let sort_id = next_sort.max(1);
        next_sort += 1;
        push_placeholder_playing_card(
            &mut gs,
            AreaId::Discard,
            sort_id,
            hands_played,
            centers::C_BASE,
            suit,
            rank,
            None,
            None,
        );
    }
    gs.sim.next_sort_id = next_sort;
    Ok(Game::from_state(gs))
}

fn identity_order(n: usize) -> Vec<usize> {
    (0..n).collect()
}

fn noop_plan(n: usize, score: f64, hand_type: String, reason: &str) -> JokerReorderPlan {
    JokerReorderPlan {
        target_order: identity_order(n),
        swaps: Vec::new(),
        before_score: score,
        after_score: score,
        hand_type,
        improved: false,
        reason: reason.to_string(),
    }
}

/// Compute the same greedy auto joker reorder directly from a full-fidelity public `Game`
/// (never mutating the caller's `game`).
pub fn joker_reorder_from_game(game: &Game) -> Result<JokerReorderPlan, String> {
    let n = game.gs.areas.jokers().len();
    if game.gs.phase != Phase::SelectingHand {
        return Ok(noop_plan(n, 0.0, String::new(), "noop_phase"));
    }
    if n < 2 {
        return Ok(noop_plan(n, 0.0, String::new(), "noop_few_jokers"));
    }
    if game.gs.areas.hand().is_empty() {
        return Ok(noop_plan(n, 0.0, String::new(), "noop_no_hand"));
    }
    let mut work = game.clone();
    balatro_solver::sanitize_hidden_public_cards_in_place(&mut work);
    joker_reorder_from_owned_game(&mut work, n)
}

fn joker_reorder_from_owned_game(game: &mut Game, n: usize) -> Result<JokerReorderPlan, String> {
    LIVE_ORDER_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        let LiveOrderCache {
            scratch, subsets, ..
        } = &mut *cache;
        let base_sol = solve_combat_with_subsets_opt(game, false, false, scratch, subsets)
            .ok_or_else(|| "solver returned no combat solution".to_string())?;
        let before_score = base_sol.expected_score;
        let initial_hand_type = base_sol.hand_type.clone();
        let initial = solve_combat_with_subsets_opt(game, true, false, scratch, subsets)
            .ok_or_else(|| "solver returned no combat solution".to_string())?;
        if initial.joker_swaps.is_empty() {
            return Ok(noop_plan(
                n,
                before_score,
                initial_hand_type,
                "noop_optimal",
            ));
        }
        let mut cur = initial;
        let mut swaps: Vec<usize> = Vec::new();
        let mut target_order = identity_order(n);
        while swaps.len() < 4 {
            let Some(&swap_idx) = cur.joker_swaps.first() else {
                break;
            };
            if swap_idx + 1 >= target_order.len() {
                break;
            }
            if game
                .step_in_place(&Action::SwapJokersRight(swap_idx))
                .is_err()
            {
                break;
            }
            target_order.swap(swap_idx, swap_idx + 1);
            swaps.push(swap_idx);
            let Some(next) = solve_combat_with_subsets_opt(game, true, false, scratch, subsets)
            else {
                break;
            };
            cur = next;
        }
        let final_sol =
            solve_combat_with_subsets_opt(game, false, false, scratch, subsets).unwrap_or(cur);
        let after_score = final_sol.expected_score;
        let order_changed = target_order != identity_order(n);
        let improved = order_changed && after_score > before_score + 1e-9;
        Ok(JokerReorderPlan {
            target_order,
            swaps,
            before_score,
            after_score,
            hand_type: final_sol.hand_type,
            improved,
            reason: if improved {
                "reordered".to_string()
            } else if order_changed {
                "reordered_equal".to_string()
            } else {
                "noop_optimal".to_string()
            },
        })
    })
}

/// Compute the same greedy auto joker reorder that `hybrid_env/single.rs` and
/// `eval_arena/slot.rs` apply for `optimize_order=false`: up to 4 strictly
/// improving adjacent swaps, each chosen by the pure-physics combat solver on the
/// public snapshot. Returns the old-index permutation for balatrobot `rearrange`.
pub fn joker_reorder_from_snapshot(snapshot: &StateSnapshot) -> Result<JokerReorderPlan, String> {
    let n = snapshot.jokers.len();
    if snapshot.phase != PhaseKind::SelectingHand {
        return Ok(noop_plan(n, 0.0, String::new(), "noop_phase"));
    }
    if n < 2 {
        return Ok(noop_plan(n, 0.0, String::new(), "noop_few_jokers"));
    }
    if snapshot.hand.is_empty() {
        return Ok(noop_plan(n, 0.0, String::new(), "noop_no_hand"));
    }
    let mut game = public_game_from_snapshot(snapshot)?;
    joker_reorder_from_owned_game(&mut game, n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_core::extract_snapshot;

    fn test_game(joker_keys: &[&str]) -> Game {
        let template = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "LIVE_ORDER_TEST".to_string(),
            challenge: None,
        })
        .expect("template game");
        let mut gs = template.gs;
        gs.phase = Phase::SelectingHand;
        gs.round_resets.ante = 1.0;
        gs.round_resets.blind_ante = 1.0;
        gs.current_round.hands_left = 4.0;
        gs.current_round.discards_left = 3.0;
        gs.hands_played = 0.0;
        gs.blind = Some(BlindState {
            key: blind_by_key("bl_small"),
            chips: 300.0,
            mult: 1.0,
            dollars: 0.0,
            boss: false,
            disabled: false,
            triggered: true,
            prepped: false,
            eye_hands: Vec::new(),
            mouth_hand: None,
            discards_sub: None,
            hands_sub: None,
        });
        gs.areas.clear_all();
        let mut sort_id = 1u32;
        for key in joker_keys {
            let center = center_by_key(key).expect("known joker center");
            let card = Card::new(sort_id, center, None, 0.0, &CostContext::default());
            sort_id += 1;
            gs.areas.push(AreaId::Jokers, card);
        }
        for (suit, rank) in [
            (Suit::Spades, Rank::Ace),
            (Suit::Hearts, Rank::Ace),
            (Suit::Clubs, Rank::King),
            (Suit::Diamonds, Rank::Queen),
            (Suit::Spades, Rank::Jack),
        ] {
            let front = Base::front_for(suit, rank);
            let card = Card::new(
                sort_id,
                centers::C_BASE,
                Some(front),
                0.0,
                &CostContext::default(),
            );
            sort_id += 1;
            gs.areas.push(AreaId::Hand, card);
        }
        gs.sim.next_sort_id = sort_id;
        Game::from_state(gs)
    }

    fn legacy_auto_swap_target(game: &Game) -> (Vec<usize>, Vec<usize>, f64, f64) {
        let mut g = game.clone();
        let n = g.gs.areas.jokers().len();
        let mut order = identity_order(n);
        let mut swaps = Vec::new();
        let mut scratch = SolverScratch::default();
        let mut subsets = PlaySubsets::default();
        let base = solve_combat_with_subsets_opt(&g, false, false, &mut scratch, &mut subsets)
            .expect("base solve");
        let before = base.expected_score;
        let initial = solve_combat_with_subsets_opt(&g, true, false, &mut scratch, &mut subsets)
            .expect("initial solve");
        let mut cur = initial;
        while swaps.len() < 4 {
            let Some(&idx) = cur.joker_swaps.first() else {
                break;
            };
            if g.step_in_place(&Action::SwapJokersRight(idx)).is_err() {
                break;
            }
            order.swap(idx, idx + 1);
            swaps.push(idx);
            cur = solve_combat_with_subsets_opt(&g, true, false, &mut scratch, &mut subsets)
                .expect("re-solve");
        }
        let final_sol = solve_combat_with_subsets_opt(&g, false, false, &mut scratch, &mut subsets)
            .expect("final solve");
        (order, swaps, before, final_sol.expected_score)
    }

    #[test]
    fn snapshot_order_matches_legacy_solver_mult_before_xmult() {
        let game = test_game(&["j_cavendish", "j_joker"]);
        let snap = extract_snapshot(&game);
        let plan = joker_reorder_from_snapshot(&snap).expect("plan");
        let (order, swaps, before, after) = legacy_auto_swap_target(&game);
        assert_eq!(plan.target_order, order);
        assert_eq!(plan.swaps, swaps);
        assert_eq!(plan.target_order, vec![1, 0]);
        assert!(!plan.swaps.is_empty());
        println!(
            "PLAN={plan:?} LEGACY before={before} after={after} order={order:?} swaps={swaps:?}"
        );
        assert!(plan.after_score > before);
        assert!((plan.before_score - before).abs() < 1e-9);
        assert!((plan.after_score - after).abs() < 1e-9);
    }

    #[test]
    fn snapshot_order_matches_legacy_solver_blueprint_and_brainstorm() {
        for keys in [
            vec!["j_blueprint", "j_joker", "j_cavendish"],
            vec!["j_joker", "j_cavendish", "j_brainstorm"],
            vec!["j_brainstorm", "j_joker", "j_cavendish"],
        ] {
            let game = test_game(&keys);
            let snap = extract_snapshot(&game);
            let plan = joker_reorder_from_snapshot(&snap).expect("plan");
            let (order, swaps, before, after) = legacy_auto_swap_target(&game);
            assert_eq!(plan.target_order, order, "keys={keys:?}");
            assert_eq!(plan.swaps, swaps, "keys={keys:?}");
            assert!(!plan.swaps.is_empty(), "keys={keys:?}");
            assert!(plan.after_score > before, "keys={keys:?}");
            assert!((plan.before_score - before).abs() < 1e-9, "keys={keys:?}");
            assert!((plan.after_score - after).abs() < 1e-9, "keys={keys:?}");
        }
    }

    #[test]
    fn snapshot_order_live_default_functional_fields_match() {
        let game = test_game(&["j_cavendish", "j_joker"]);
        let base_snap = extract_snapshot(&game);
        let base_plan = joker_reorder_from_snapshot(&base_snap).expect("base plan");
        let mut live_snap = base_snap.clone();
        for joker in &mut live_snap.jokers {
            joker.chips_val = 0.0;
            joker.mult_val = 0.0;
            joker.x_mult_val = 1.0;
            joker.is_scaling = false;
            joker.scaling_counter = 0.0;
        }
        let live_plan = joker_reorder_from_snapshot(&live_snap).expect("live plan");
        assert_eq!(live_plan.target_order, base_plan.target_order);
        assert_eq!(live_plan.swaps, base_plan.swaps);
        assert_eq!(live_plan.target_order, vec![1, 0]);
    }

    #[test]
    fn duplicate_equivalent_jokers_do_not_report_fake_reorder() {
        let game = test_game(&["j_cavendish", "j_joker", "j_joker", "j_cavendish"]);
        let snap = extract_snapshot(&game);
        let plan = joker_reorder_from_snapshot(&snap).expect("plan");
        assert_eq!(plan.target_order, identity_order(4));
        assert!(!plan.improved);
        assert_eq!(plan.before_score, plan.after_score);
        assert!(plan.reason.starts_with("noop_"));
    }

    #[test]
    fn snapshot_order_noops_when_already_optimal_or_too_few_jokers() {
        for keys in [vec!["j_joker", "j_cavendish"], vec!["j_cavendish"], vec![]] {
            let game = test_game(&keys);
            let snap = extract_snapshot(&game);
            let plan = joker_reorder_from_snapshot(&snap).expect("plan");
            assert!(plan.swaps.is_empty(), "keys={keys:?}");
            assert!(!plan.improved, "keys={keys:?}");
            assert_eq!(plan.target_order, identity_order(keys.len()));
            assert!(plan.reason.starts_with("noop_"), "keys={keys:?}");
        }
    }
}
