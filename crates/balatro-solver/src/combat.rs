use jackdaw_core::action::Action;
use jackdaw_core::area::{AreaId, Cards};
use jackdaw_core::card::{Base, Card, CostContext, Facing, Rank, Seal, Suit};
use jackdaw_core::game::Game;
use jackdaw_core::hand_eval::{HandType, get_poker_hand_info};
use jackdaw_core::state::Phase;

use crate::types::*;

/// Replace hidden face-down hand/joker identity with a neutral placeholder in a solver clone.
///
/// This keeps solver outputs invariant to information the player cannot observe (face-down
/// cards from The House/Fish/Wheel/Mark and Amber Acorn's flipped jokers). Returns `true` when
/// at least one card was masked.
pub fn sanitize_hidden_public_cards_in_place(game: &mut Game) -> bool {
    let mut changed = false;
    let hand_front = Base::front_for(Suit::Spades, Rank::Two);
    let cost = CostContext::default();
    let neutral = jackdaw_data::centers::C_BASE;
    game.gs.areas.hand_mut().for_each(|card| {
        if jackdaw_core::player_view::shows_face(card, AreaId::Hand) {
            return;
        }
        let forced = card.ability.forced_selection;
        let sort_id = card.sort_id;
        let facing = card.facing;
        let wheel_flipped = card.wheel_flipped;
        *card = Card::new(sort_id, neutral, Some(hand_front), 0.0, &cost);
        card.ability.forced_selection = forced;
        card.facing = facing;
        card.wheel_flipped = wheel_flipped;
        changed = true;
    });
    game.gs.areas.jokers_mut().for_each(|card| {
        if card.facing == Facing::Front {
            return;
        }
        let sort_id = card.sort_id;
        let facing = card.facing;
        *card = Card::new(sort_id, neutral, None, 0.0, &cost);
        card.facing = facing;
        changed = true;
    });
    changed
}

/// Clone `game` with face-down public-hidden card identities neutralized. Returns `None` when
/// there is nothing hidden (so callers can avoid cloning on the hot path).
pub fn sanitized_public_game(game: &Game) -> Option<Game> {
    let any_hidden_hand = game
        .gs
        .areas
        .hand()
        .iter()
        .any(|c| !jackdaw_core::player_view::shows_face(c, AreaId::Hand));
    let any_hidden_joker = game
        .gs
        .areas
        .jokers()
        .iter()
        .any(|c| c.facing != Facing::Front);
    if !any_hidden_hand && !any_hidden_joker {
        return None;
    }
    let mut clone = game.clone();
    if sanitize_hidden_public_cards_in_place(&mut clone) {
        Some(clone)
    } else {
        None
    }
}

/// Returns `true` when held jokers include xMult, Polychrome, or positional/copy effects where order matters.
pub fn has_order_sensitive_joker<'a, I>(jokers: I) -> bool
where
    I: IntoIterator<Item = &'a Card>,
{
    jokers.into_iter().any(|c| {
        if c.ability.x_mult > 1.0 {
            return true;
        }
        if c.edition
            .is_some_and(|e| e.x_mult.get().is_some_and(|xm| xm > 1.0))
        {
            return true;
        }
        matches!(
            c.center.key(),
            "j_blueprint"
                | "j_brainstorm"
                | "j_baseball"
                | "j_ceremonial"
                | "j_swashbuckler"
                | "j_stencil"
                | "j_acrobat"
                | "j_ancient"
                | "j_baron"
                | "j_blackboard"
                | "j_bloodstone"
                | "j_campfire"
                | "j_card_sharp"
                | "j_cavendish"
                | "j_constellation"
                | "j_drivers_license"
                | "j_duo"
                | "j_family"
                | "j_flower_pot"
                | "j_glass"
                | "j_hit_the_road"
                | "j_hologram"
                | "j_idol"
                | "j_loyalty_card"
                | "j_lucky_cat"
                | "j_madness"
                | "j_obelisk"
                | "j_order"
                | "j_photograph"
                | "j_ramen"
                | "j_seeing_double"
                | "j_steel_joker"
                | "j_throwback"
                | "j_tribe"
                | "j_triboulet"
                | "j_trio"
                | "j_vampire"
                | "j_yorick"
                | "j_caino"
        )
    })
}

#[inline]
pub(crate) fn candidate_mask(indices: &[usize]) -> u32 {
    let mut mask = 0u32;
    for &idx in indices {
        if idx < 32 {
            mask |= 1u32 << idx;
        }
    }
    mask
}

#[inline]
pub(crate) fn candidate_mask_sub(sub: &SmallSub) -> u32 {
    candidate_mask(sub.as_slice())
}

#[inline]
pub(crate) fn card_is_steel(card: &Card) -> bool {
    card.center.key() == "m_steel"
}

#[inline]
pub(crate) fn card_is_glass(card: &Card) -> bool {
    card.center.key() == "m_glass"
}

#[inline]
pub(crate) fn card_is_gold(card: &Card) -> bool {
    card.center.key() == "m_gold" || card.seal == Some(Seal::Gold)
}

#[inline]
pub(crate) fn card_is_blue_seal(card: &Card) -> bool {
    card.seal == Some(Seal::Blue)
}

#[inline]
pub(crate) fn card_is_protected_hold(card: &Card) -> bool {
    card_is_steel(card) || card_is_blue_seal(card) || card_is_gold(card)
}

#[inline]
pub(crate) fn card_is_face(card: &Card) -> bool {
    matches!(card.get_id(), Some(11..=13))
}

#[inline]
pub(crate) fn card_is_black_suit(card: &Card) -> bool {
    card.base
        .is_some_and(|b| matches!(b.suit, Suit::Spades | Suit::Clubs))
}

#[inline]
pub(crate) fn hand_type_idx(name: &str) -> Option<usize> {
    HandType::from_name(name).map(HandType::index)
}

pub(crate) fn play_candidate_features(
    hand: Cards<'_>,
    indices: &[usize],
    score: f64,
    hand_type: &str,
    chips: f64,
    blind_chips: f64,
) -> [f32; PLAY_CAND_FEAT_DIM] {
    let mut feats = [0.0f32; PLAY_CAND_FEAT_DIM];
    let score = if score.is_finite() {
        score.max(0.0)
    } else {
        0.0
    };
    let remaining = (blind_chips - chips).max(1.0);
    let clears = blind_chips > 0.0 && chips + score >= blind_chips;
    let ht_id = hand_type_idx(hand_type).unwrap_or(11);
    feats[0] = (score.ln_1p() / 16.0) as f32;
    feats[1] = (score / remaining).clamp(0.0, 2.0) as f32;
    feats[2] = f32::from(u8::from(clears));
    feats[3] = ht_id as f32 / 12.0;
    feats[4] = indices.len() as f32 / 5.0;

    let mut plays_face = false;
    let mut plays_steel = false;
    let mut plays_blue = false;
    let mut plays_gold = false;
    let mut plays_glass = false;
    let mut plays_black = false;
    for &idx in indices {
        let Some(card) = hand.get(idx) else {
            continue;
        };
        plays_face |= card_is_face(card);
        plays_steel |= card_is_steel(card);
        plays_blue |= card_is_blue_seal(card);
        plays_gold |= card_is_gold(card);
        plays_glass |= card_is_glass(card);
        plays_black |= card_is_black_suit(card);
    }
    feats[5] = f32::from(u8::from(plays_face));
    feats[6] = f32::from(u8::from(plays_steel));
    feats[7] = f32::from(u8::from(plays_blue));
    feats[8] = f32::from(u8::from(plays_gold));
    feats[9] = f32::from(u8::from(plays_glass));
    feats[10] = f32::from(u8::from(!plays_black));
    feats[11] = 1.0;
    feats
}

pub(crate) fn build_play_candidates(
    game: &Game,
    scored: &[ScoredSub],
    best_indices: &[usize],
    best_score: f64,
    best_hand_type: &'static str,
) -> CombatCandidates {
    let hand = game.gs.areas.hand();
    let n = hand.len();
    let chips = game.gs.chips;
    let blind_chips = game.gs.blind.as_ref().map_or(0.0, |b| b.chips);

    let mut protected_arr = [false; 16];
    let mut face_arr = [false; 16];
    let mut glass_arr = [false; 16];
    let mut black_arr = [false; 16];
    let mut protected_vec = Vec::new();
    let mut face_vec = Vec::new();
    let mut glass_vec = Vec::new();
    let mut black_vec = Vec::new();
    let mut total_black = 0usize;
    if n <= 16 {
        for i in 0..n {
            let card = &hand[i];
            protected_arr[i] = card_is_protected_hold(card);
            face_arr[i] = card_is_face(card);
            glass_arr[i] = card_is_glass(card);
            black_arr[i] = card_is_black_suit(card);
            if black_arr[i] {
                total_black += 1;
            }
        }
    } else {
        protected_vec.resize(n, false);
        face_vec.resize(n, false);
        glass_vec.resize(n, false);
        black_vec.resize(n, false);
        for i in 0..n {
            let card = &hand[i];
            protected_vec[i] = card_is_protected_hold(card);
            face_vec[i] = card_is_face(card);
            glass_vec[i] = card_is_glass(card);
            black_vec[i] = card_is_black_suit(card);
            if black_vec[i] {
                total_black += 1;
            }
        }
    }
    let (protected, face, glass, black): (&[bool], &[bool], &[bool], &[bool]) = if n <= 16 {
        (
            &protected_arr[..n],
            &face_arr[..n],
            &glass_arr[..n],
            &black_arr[..n],
        )
    } else {
        (
            &protected_vec[..n],
            &face_vec[..n],
            &glass_vec[..n],
            &black_vec[..n],
        )
    };

    let mut out = CombatCandidates::default();
    let mut slot_masks = [0u32; K_PLAY];
    let mut slot_valid = [false; K_PLAY];
    let mut slot_types: [Option<usize>; K_PLAY] = [None; K_PLAY];

    // Slot 0 is bit-identical to the legacy solver's chosen play.
    let mask0 = candidate_mask(best_indices);
    if mask0 != 0 {
        slot_masks[0] = mask0;
        slot_valid[0] = true;
        slot_types[0] = hand_type_idx(best_hand_type);
        out.play[0] = PlayCandidate {
            mask: mask0,
            feats: play_candidate_features(
                hand,
                best_indices,
                best_score,
                best_hand_type,
                chips,
                blind_chips,
            ),
            valid: true,
        };
    }

    let better = |score: f64, len: u8, best: Option<&(SmallSub, f64, &'static str, u8)>| {
        let Some((bsub, bscore, _, _)) = best else {
            return true;
        };
        score > *bscore || (score == *bscore && len < bsub.len)
    };

    for k in 1..K_PLAY {
        let mut best: Option<(SmallSub, f64, &'static str, u8)> = None;
        let mut best6: Option<(SmallSub, f64, &'static str, usize)> = None;
        for (sub, score, ht, scoring_count, _chips, _mult) in scored {
            if sub.len == 0 || sub.len > 5 {
                continue;
            }
            let score = if score.is_finite() { *score } else { 0.0 };
            let sub_slice = sub.as_slice();
            let mut eligible = true;
            match k {
                1 | 2 => {
                    if let Some(ht_id) = hand_type_idx(ht) {
                        eligible = !slot_types[..k].iter().flatten().any(|&t| t == ht_id);
                    } else {
                        eligible = false;
                    }
                }
                3 => {
                    eligible = sub_slice.iter().all(|&i| i >= n || !protected[i]);
                }
                4 => {
                    eligible = sub_slice.iter().all(|&i| i >= n || !face[i]);
                }
                5 => {
                    eligible = sub_slice.iter().all(|&i| i >= n || !glass[i]);
                }
                6 => {
                    let played_black = sub_slice.iter().filter(|&&i| i < n && black[i]).count();
                    let kept_black = total_black.saturating_sub(played_black);
                    let replace = match best6 {
                        None => true,
                        Some((bsub, bscore, _, bkept)) => {
                            kept_black > bkept
                                || (kept_black == bkept
                                    && (score > bscore || (score == bscore && sub.len < bsub.len)))
                        }
                    };
                    if replace {
                        best6 = Some((*sub, score, ht, kept_black));
                    }
                    continue;
                }
                7 => {
                    let replace = match best {
                        None => true,
                        Some((bsub, bscore, _, _)) => {
                            score < bscore || (score == bscore && sub.len < bsub.len)
                        }
                    };
                    if replace {
                        best = Some((*sub, score, ht, *scoring_count));
                    }
                    continue;
                }
                _ => {}
            }
            if eligible && better(score, sub.len, best.as_ref()) {
                best = Some((*sub, score, ht, *scoring_count));
            }
        }
        if k == 6 {
            best = best6.map(|(sub, score, ht, _)| (sub, score, ht, 0));
        }

        let Some((sub, score, ht, _)) = best else {
            continue;
        };
        let mask = candidate_mask_sub(&sub);
        if mask == 0 {
            continue;
        }
        if slot_valid[..k]
            .iter()
            .enumerate()
            .any(|(j, &ok)| ok && slot_masks[j] == mask)
        {
            continue;
        }
        slot_masks[k] = mask;
        slot_valid[k] = true;
        slot_types[k] = hand_type_idx(ht);
        out.play[k] = PlayCandidate {
            mask,
            feats: play_candidate_features(hand, sub.as_slice(), score, ht, chips, blind_chips),
            valid: true,
        };
    }
    out
}

pub(crate) type OrderEvalTuple = ([usize; 5], Vec<usize>, f64, &'static str, f64, f64);
type RepOrderTuple = (
    SmallSub,
    Vec<usize>,
    Vec<usize>,
    f64,
    &'static str,
    f64,
    f64,
);

/// Generate all subsets of `pool` of size `1..=max_k`, ensuring every index in `forced`
/// is always included, writing directly into `out`.
pub(crate) fn candidate_subsets_into(
    pool: &[usize],
    forced: &[usize],
    max_k: usize,
    optional: &mut Vec<usize>,
    out: &mut Vec<SmallSub>,
) {
    optional.clear();
    optional.extend(pool.iter().copied().filter(|idx| !forced.contains(idx)));
    optional.sort_unstable();

    // Keep combinatorial count bounded when hand size is unusually large (>10).
    let max_optional_pool = 10usize.saturating_sub(forced.len());
    if optional.len() > max_optional_pool {
        optional.truncate(max_optional_pool);
    }

    out.clear();
    let max_extra = max_k.saturating_sub(forced.len());
    let min_extra = usize::from(forced.is_empty());

    for k in min_extra..=max_extra.min(optional.len()) {
        if k == 0 {
            let mut indices = [0usize; 5];
            let len = forced.len().min(5);
            indices[..len].copy_from_slice(&forced[..len]);
            indices[..len].sort_unstable();
            out.push(SmallSub {
                indices,
                len: len as u8,
            });
            continue;
        }
        let mut comb: [usize; 5] = [0, 1, 2, 3, 4];
        loop {
            let mut indices = [0usize; 5];
            let mut len = 0usize;
            for &f in forced {
                if len < 5 {
                    indices[len] = f;
                    len += 1;
                }
            }
            for &c in &comb[..k] {
                if len < 5 {
                    indices[len] = optional[c];
                    len += 1;
                }
            }
            indices[..len].sort_unstable();
            out.push(SmallSub {
                indices,
                len: len as u8,
            });

            let mut i = k;
            while i > 0 && comb[i - 1] == i - 1 + optional.len() - k {
                i -= 1;
            }
            if i == 0 {
                break;
            }
            comb[i - 1] += 1;
            for j in i..k {
                comb[j] = comb[j - 1] + 1;
            }
        }
    }
}

pub(crate) fn candidate_subsets(pool: &[usize], forced: &[usize], max_k: usize) -> Vec<SmallSub> {
    let mut optional = Vec::with_capacity(pool.len());
    let mut out = Vec::with_capacity(256);
    candidate_subsets_into(pool, forced, max_k, &mut optional, &mut out);
    out
}

/// Restore every run field a `PlayHand` simulation can mutate, leaving the immutable run
/// configuration (`back`/`stake`/`challenge`/`win_ante`, `starting_params`, `modifiers`,
/// `orbital_choices`) in place. Those fields are only written at run creation, blind select,
/// stake/challenge setup, or snapshot import (never by a `PlayHand` step), so callers must
/// full-clone the scratch game once per base game (`Game::clone_from`) before reusing it
/// across different base games.
#[inline]
pub(crate) fn restore_mutable_run_state(dst: &mut Game, src: &Game) {
    // GameState mutable fields.
    dst.gs.phase = src.gs.phase;
    dst.gs.won = src.gs.won;
    dst.gs.dollars = src.gs.dollars;
    dst.gs.chips = src.gs.chips;
    dst.gs.round = src.gs.round;
    dst.gs.skips = src.gs.skips;
    dst.gs.hands_played = src.gs.hands_played;
    dst.gs.unused_discards = src.gs.unused_discards;
    dst.gs.interest_cap = src.gs.interest_cap;
    dst.gs.interest_amount = src.gs.interest_amount;
    dst.gs.discount_percent = src.gs.discount_percent;
    dst.gs.inflation = src.gs.inflation;
    dst.gs.rental_rate = src.gs.rental_rate;
    dst.gs.bankrupt_at = src.gs.bankrupt_at;
    dst.gs.base_reroll_cost = src.gs.base_reroll_cost;
    dst.gs.edition_rate = src.gs.edition_rate;
    dst.gs.joker_rate = src.gs.joker_rate;
    dst.gs.tarot_rate = src.gs.tarot_rate;
    dst.gs.planet_rate = src.gs.planet_rate;
    dst.gs.spectral_rate = src.gs.spectral_rate;
    dst.gs.playing_card_rate = src.gs.playing_card_rate;
    dst.gs.probabilities_normal = src.gs.probabilities_normal;
    dst.gs.hand_size = src.gs.hand_size;
    dst.gs.hand_sort = src.gs.hand_sort;
    dst.gs.joker_slots = src.gs.joker_slots;
    dst.gs.consumable_slots = src.gs.consumable_slots;
    dst.gs.starting_deck_size = src.gs.starting_deck_size;
    dst.gs.last_tarot_planet = src.gs.last_tarot_planet;
    dst.gs.last_hand_played = src.gs.last_hand_played;
    dst.gs.pack_size = src.gs.pack_size;
    dst.gs.ecto_minus = src.gs.ecto_minus;
    dst.gs.perishable_rounds = src.gs.perishable_rounds;
    dst.gs.blind_on_deck = src.gs.blind_on_deck;
    dst.gs.shop_joker_max = src.gs.shop_joker_max;
    dst.gs.first_shop_buffoon = src.gs.first_shop_buffoon;
    dst.gs.round_resets.clone_from(&src.gs.round_resets);
    dst.gs.current_round.clone_from(&src.gs.current_round);
    dst.gs.round_bonus.clone_from(&src.gs.round_bonus);
    dst.gs.blind.clone_from(&src.gs.blind);
    dst.gs.hands = src.gs.hands;
    dst.gs.tags.clone_from(&src.gs.tags);
    dst.gs.sets.clone_from(&src.gs.sets);
    dst.gs
        .consumeable_usage
        .clone_from(&src.gs.consumeable_usage);
    dst.gs.areas.clone_from(&src.gs.areas);
    dst.gs.pack.clone_from(&src.gs.pack);
    dst.gs.rng.clone_from(&src.gs.rng);
    dst.gs.sim.clone_from(&src.gs.sim);
    // Runtime fields.
    dst.rt.state = src.rt.state;
    dst.rt.state_complete = src.rt.state_complete;
    dst.rt.queue.clone_from(&src.rt.queue);
    dst.rt.highlighted.clone_from(&src.rt.highlighted);
    dst.rt.dollar_buffer = src.rt.dollar_buffer;
    dst.rt.joker_buffer = src.rt.joker_buffer;
    dst.rt.consumeable_buffer = src.rt.consumeable_buffer;
    dst.rt.facing_blind = src.rt.facing_blind;
    dst.rt.end_round_called = src.rt.end_round_called;
    dst.rt.shop_open = src.rt.shop_open;
    dst.rt.round_blind = src.rt.round_blind;
    dst.rt.unported.clone_from(&src.rt.unported);
    dst.rt.areas.clone_from(&src.rt.areas);
    dst.rt.event_base = src.rt.event_base;
    // Score trace (empty when recording is off).
    dst.trace.enabled = src.trace.enabled;
    dst.trace.play.clone_from(&src.trace.play);
    dst.trace.discard.clone_from(&src.trace.discard);
    dst.trace.cash_out.clone_from(&src.trace.cash_out);
}

/// Evaluate one `PlayHand` subset on `scratch`, which must already equal `game` (restored
/// mutable fields) before the call. Leaves `scratch` mutated by the simulated step.
pub(crate) fn evaluate_subset_on_base(
    scratch: &mut Game,
    play_buf: &mut Vec<usize>,
    subset: &[usize],
) -> Option<(f64, &'static str, f64, f64)> {
    play_buf.clear();
    play_buf.extend_from_slice(subset);
    let action = Action::PlayHand(std::mem::take(play_buf));
    let step_res = scratch.step_in_place(&action);
    if let Action::PlayHand(v) = action {
        *play_buf = v;
    }
    if step_res.is_err() {
        return None;
    }
    let last = scratch.gs.sim.last_score?;
    if last.debuffed {
        return Some((0.0, last.hand_type.name(), 0.0, 0.0));
    }
    Some((
        last.total,
        last.hand_type.name(),
        last.chips.max(0.0),
        last.mult.max(0.0),
    ))
}

pub(crate) use crate::order_opt::*;
pub use crate::order_opt::{optimize_hand_order, optimize_hand_order_with_scratch};

fn play_scoring_card_count_cards_with_flags(
    game: &Game,
    cards: &[&Card],
    has_splash: bool,
    eval_flags: jackdaw_core::hand_eval::EvalFlags,
) -> usize {
    if cards.is_empty() {
        return 0;
    }
    if has_splash {
        return cards.len();
    }
    let eval_cards = game.eval_cards(cards.iter().copied());
    let info = get_poker_hand_info(&eval_cards, eval_flags);
    let mut count = info.scoring.len();
    for (i, card) in cards.iter().enumerate() {
        let already = info.scoring.as_slice().contains(&(i as u8));
        if card.is_stone() && !already {
            count += 1;
        }
    }
    count
}

pub(crate) fn play_scoring_card_count_with_flags(
    game: &Game,
    indices: &[usize],
    has_splash: bool,
    eval_flags: jackdaw_core::hand_eval::EvalFlags,
) -> usize {
    let hand = game.gs.areas.hand();
    if has_splash {
        return indices.iter().filter(|&&i| i < hand.len()).count();
    }
    if indices.len() > 5 {
        let cards: Vec<&Card> = indices.iter().filter_map(|&i| hand.get(i)).collect();
        return play_scoring_card_count_cards_with_flags(game, &cards, has_splash, eval_flags);
    }
    let Some(first_idx) = indices.iter().copied().find(|&i| i < hand.len()) else {
        return 0;
    };
    let first = &hand[first_idx];
    let mut cards_arr = [first; 5];
    let mut len = 0usize;
    for &i in indices {
        if let Some(card) = hand.get(i) {
            cards_arr[len] = card;
            len += 1;
        }
    }
    play_scoring_card_count_cards_with_flags(game, &cards_arr[..len], has_splash, eval_flags)
}

#[inline]
pub(crate) fn subset_mask_u16(indices: &[usize]) -> u16 {
    let mut mask = 0u16;
    for &idx in indices {
        if idx < 16 {
            mask |= 1u16 << idx;
        }
    }
    mask
}

pub(crate) fn play_subset_features(
    game: &Game,
    indices: &[usize],
    exact_score: f64,
    hand_type: &str,
    scoring_count: usize,
) -> [f32; SUBSET_FEAT_DIM] {
    let score = if exact_score.is_finite() {
        exact_score.max(0.0)
    } else {
        0.0
    };
    let chips = game.gs.chips;
    let blind_chips = game.gs.blind.as_ref().map_or(0.0, |b| b.chips);
    let remaining_chips = blind_chips - chips;
    let remaining_denom = remaining_chips.max(1.0);
    let clears = score >= remaining_chips;
    let ht_id = hand_type_idx(hand_type).unwrap_or(11);
    let hand = game.gs.areas.hand();
    let mut held_steel_count = 0usize;
    let mut held_blue_seal_count = 0usize;
    let mut held_gold_count = 0usize;
    let mut played_glass_count = 0usize;
    for (i, card) in hand.iter().enumerate() {
        if card.debuff {
            continue;
        }
        if indices.contains(&i) {
            if card.center.key() == "m_glass" {
                played_glass_count += 1;
            }
        } else {
            match card.center.key() {
                "m_steel" => held_steel_count += 1,
                "m_gold" => held_gold_count += 1,
                _ => {}
            }
            if card.seal == Some(Seal::Blue) {
                held_blue_seal_count += 1;
            }
        }
    }
    [
        (score.ln_1p() / 20.0).clamp(0.0, 2.0) as f32,
        (score / remaining_denom).clamp(0.0, 2.0) as f32,
        f32::from(u8::from(clears)),
        ht_id as f32 / 11.0,
        indices.len() as f32 / 5.0,
        scoring_count as f32 / 5.0,
        (held_steel_count as f32 / 5.0).clamp(0.0, 2.0),
        (held_blue_seal_count as f32 / 5.0).clamp(0.0, 2.0),
        (held_gold_count as f32 / 5.0).clamp(0.0, 2.0),
        (played_glass_count as f32 / 5.0).clamp(0.0, 2.0),
    ]
}

#[derive(Clone, Copy)]
pub(crate) struct PlaySubsetEntry {
    mask: u16,
    score: f64,
    chips: f64,
    mult: f64,
    len: u8,
    ht_id: u8,
    scoring_count: u8,
    feats: [f32; SUBSET_FEAT_DIM],
}

pub(crate) fn play_subset_cmp(a: &PlaySubsetEntry, b: &PlaySubsetEntry) -> std::cmp::Ordering {
    b.score
        .partial_cmp(&a.score)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then_with(|| a.len.cmp(&b.len))
        .then_with(|| a.mask.cmp(&b.mask))
}

pub(crate) fn build_play_subsets_into(
    game: &Game,
    scored: &[ScoredSub],
    out: &mut PlaySubsets,
    entries: &mut Vec<PlaySubsetEntry>,
    required: &mut Vec<bool>,
    already_sorted: bool,
) {
    out.items.clear();
    out.summary = PlaySubsetSummary::default();
    entries.clear();
    if game.gs.phase != Phase::SelectingHand
        || game.gs.areas.hand().is_empty()
        || game.gs.current_round.hands_left <= 0.0
        || scored.is_empty()
    {
        return;
    }
    let hand = game.gs.areas.hand();
    let hand_len = hand.len();
    // Precompute hand attribute bitmasks once (u16 POPCNT per subset, zero string comps inside loop).
    let mut steel_mask = 0u16;
    let mut gold_mask = 0u16;
    let mut blue_mask = 0u16;
    let mut glass_mask = 0u16;
    let mut use_fast_masks = hand_len <= 16;
    if use_fast_masks {
        for (i, card) in hand.iter().enumerate() {
            if card.debuff {
                continue;
            }
            let bit = 1u16 << i;
            match card.center.key() {
                "m_steel" => steel_mask |= bit,
                "m_gold" => gold_mask |= bit,
                "m_glass" => glass_mask |= bit,
                _ => {}
            }
            if card.seal == Some(Seal::Blue) {
                blue_mask |= bit;
            }
        }
    } else {
        use_fast_masks = false;
    }
    let chips = game.gs.chips;
    let blind_chips = game.gs.blind.as_ref().map_or(0.0, |b| b.chips);
    let remaining_chips = blind_chips - chips;
    let remaining_denom = remaining_chips.max(1.0);
    entries.reserve(scored.len());
    for (sub, raw_score, hand_type, scoring_count, chips, mult) in scored {
        let mask = subset_mask_u16(sub.as_slice());
        if mask == 0 {
            continue;
        }
        let score = if raw_score.is_finite() {
            *raw_score
        } else {
            0.0
        };
        let chips = if chips.is_finite() {
            chips.max(0.0)
        } else {
            0.0
        };
        let mult = if mult.is_finite() { mult.max(0.0) } else { 0.0 };
        let ht_id = hand_type_idx(hand_type).unwrap_or(11);
        let feats = if use_fast_masks {
            let held = !mask;
            let score_pos = score.max(0.0);
            let clears = score_pos >= remaining_chips;
            [
                (score_pos.ln_1p() / 20.0).clamp(0.0, 2.0) as f32,
                (score_pos / remaining_denom).clamp(0.0, 2.0) as f32,
                f32::from(u8::from(clears)),
                ht_id as f32 / 11.0,
                sub.len as f32 / 5.0,
                usize::from(*scoring_count) as f32 / 5.0,
                ((steel_mask & held).count_ones() as f32 / 5.0).clamp(0.0, 2.0),
                ((blue_mask & held).count_ones() as f32 / 5.0).clamp(0.0, 2.0),
                ((gold_mask & held).count_ones() as f32 / 5.0).clamp(0.0, 2.0),
                ((glass_mask & mask).count_ones() as f32 / 5.0).clamp(0.0, 2.0),
            ]
        } else {
            play_subset_features(
                game,
                sub.as_slice(),
                score,
                hand_type,
                usize::from(*scoring_count),
            )
        };
        entries.push(PlaySubsetEntry {
            mask,
            score,
            chips,
            mult,
            len: sub.len,
            ht_id: ht_id as u8,
            scoring_count: *scoring_count,
            feats,
        });
    }
    if entries.is_empty() {
        return;
    }
    if !already_sorted {
        entries.sort_by(play_subset_cmp);
    }
    // Accumulate pure-physics subset summary over the already-sorted entries (no extra scoring).
    let clearing_subsets = entries.iter().filter(|e| e.feats[2] >= 0.5).count() as u32;
    let best = entries[0];
    out.summary = PlaySubsetSummary {
        total_subsets: entries.len() as u32,
        clearing_subsets,
        best_score: best.score,
        best_chips: best.chips,
        best_mult: best.mult,
        best_ht_id: best.ht_id,
        best_len: best.len,
        best_scoring_count: best.scoring_count,
    };
    if hand_len <= 8 || entries.len() <= SUBSET_MAX {
        out.items.extend(entries.iter().map(|e| PlaySubset {
            mask: e.mask,
            feats: e.feats,
        }));
        return;
    }

    // N > 8: keep the top 256 by sort order, while guaranteeing the best subset for
    // each possible hand type and the lowest-scoring 1-card subset are included.
    required.clear();
    required.resize(entries.len(), false);
    let mut seen_type = [false; 12];
    for (i, e) in entries.iter().enumerate() {
        let t = usize::from(e.ht_id).min(11);
        if !seen_type[t] {
            seen_type[t] = true;
            required[i] = true;
        }
    }
    if let Some((idx, _)) = entries
        .iter()
        .enumerate()
        .filter(|(_, e)| e.len == 1)
        .min_by(|(_, a), (_, b)| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.mask.cmp(&b.mask))
        })
    {
        required[idx] = true;
    }
    let mut selected = required.iter().filter(|&&r| r).count();
    if selected > SUBSET_MAX {
        // Extremely unlikely (12 hand types + 1 low card); fall back to pure top-256.
        out.items
            .extend(entries.iter().take(SUBSET_MAX).map(|e| PlaySubset {
                mask: e.mask,
                feats: e.feats,
            }));
        return;
    }
    for req in required.iter_mut().take(entries.len()) {
        if selected >= SUBSET_MAX {
            break;
        }
        if !*req {
            *req = true;
            selected += 1;
        }
    }
    for (i, e) in entries.iter().enumerate() {
        if required[i] {
            out.items.push(PlaySubset {
                mask: e.mask,
                feats: e.feats,
            });
        }
    }
}

type JokerOrderSubsetEval = (f64, SmallSub, &'static str, f64, f64);
type JokerOrderCandidate = (f64, SmallSub, &'static str, f64, f64, Vec<usize>);

/// Evaluate every top candidate subset under one target joker permutation
/// (`target[pos]` = original index at position `pos`), applying the minimum
/// adjacent-swap sequence on a reused clone. Returns the best subset score.
#[allow(clippy::too_many_arguments)]
fn evaluate_joker_order_subsets(
    game: &Game,
    target: &[usize],
    subsets: &[ScoredSub],
    pinned: &[bool],
    reordered: &mut Option<Game>,
    scratch: &mut Option<Game>,
    play_buf: &mut Vec<usize>,
) -> Option<JokerOrderSubsetEval> {
    let swaps = swap_right_sequence_to_target(target);
    if swaps
        .iter()
        .any(|&idx| idx + 1 >= target.len() || pinned[idx] || pinned[idx + 1])
    {
        return None;
    }
    let reordered = reordered.get_or_insert_with(|| game.clone());
    reordered.clone_from(game);
    for &idx in &swaps {
        reordered
            .step_in_place(&Action::SwapJokersRight(idx))
            .ok()?;
    }
    let had_scratch = scratch.is_some();
    let scratch = scratch.get_or_insert_with(|| reordered.clone());
    if had_scratch {
        scratch.clone_from(reordered);
    }
    let mut best: Option<JokerOrderSubsetEval> = None;
    let mut need_restore = false;
    for &(sub, _, _, _, _, _) in subsets {
        if need_restore {
            restore_mutable_run_state(scratch, reordered);
        }
        need_restore = true;
        if let Some((score, ht, chips, mult)) =
            evaluate_subset_on_base(scratch, play_buf, sub.as_slice())
        {
            let better = match best.as_ref() {
                None => true,
                Some(b) => score > b.0,
            };
            if better {
                best = Some((score, sub, ht, chips, mult));
            }
        }
    }
    best
}

fn update_joker_order_candidate(
    target: &[usize],
    eval: JokerOrderSubsetEval,
    base_score: f64,
    best: &mut Option<JokerOrderCandidate>,
) {
    let (score, sub, ht, chips, mult) = eval;
    if score <= base_score + 1e-6 {
        return;
    }
    let replace = match best.as_ref() {
        None => true,
        Some(b) => score > b.0 + 1e-6,
    };
    if replace {
        *best = Some((
            score,
            sub,
            ht,
            chips,
            mult,
            swap_right_sequence_to_target(target),
        ));
    }
}

/// Pure-physics gate-active joker order search used by the legacy
/// (`optimize_order=false`) solver path. `N <= 3` enumerates all permutations;
/// `N >= 4` runs iterative 1-swap/shift hill-climbing (max 3 passes) until no
/// neighbor improves the score. Pinned jokers stay fixed in place.
#[allow(clippy::too_many_arguments)]
fn search_gate_joker_order(
    game: &Game,
    pinned: &[bool],
    subsets: &[ScoredSub],
    base_score: f64,
    reordered: &mut Option<Game>,
    scratch: &mut Option<Game>,
    play_buf: &mut Vec<usize>,
) -> Option<JokerOrderCandidate> {
    let n = pinned.len();
    if n < 2 || subsets.is_empty() {
        return None;
    }
    // Public-State-Only: face-down jokers (Amber Acorn) hide their identities; never
    // reorder them based on hidden information.
    if game
        .gs
        .areas
        .jokers()
        .iter()
        .any(|c| c.facing != Facing::Front)
    {
        return None;
    }
    let mut best: Option<JokerOrderCandidate> = None;

    if n <= 3 {
        let mut target: Vec<usize> = (0..n).collect();
        loop {
            let identity = target.iter().enumerate().all(|(i, &orig)| i == orig);
            let pinned_ok = target
                .iter()
                .enumerate()
                .all(|(i, &orig)| !pinned[i] || orig == i);
            if !identity
                && pinned_ok
                && let Some(eval) = evaluate_joker_order_subsets(
                    game, &target, subsets, pinned, reordered, scratch, play_buf,
                )
            {
                update_joker_order_candidate(&target, eval, base_score, &mut best);
            }
            if !next_permutation(&mut target) {
                break;
            }
        }
        return best;
    }

    let mut current = [0usize; 8];
    for (i, slot) in current[..n].iter_mut().enumerate() {
        *slot = i;
    }
    let mut current_score = base_score;
    let blocks = unpinned_blocks(pinned);
    let mut seen: Vec<u64> = Vec::with_capacity(128);
    for _pass in 0..3 {
        seen.clear();
        let mut pass_best: Option<([usize; 8], JokerOrderSubsetEval)> = None;
        for &(s, e) in &blocks {
            if e - s < 2 {
                continue;
            }
            for i in s..e {
                for j in (i + 1)..e {
                    for move_kind in 0..3u8 {
                        let mut cand = current;
                        match move_kind {
                            0 => cand[..n].swap(i, j),
                            1 => apply_swap_sequence_for_move(&mut cand[..n], i, j),
                            _ => apply_swap_sequence_for_move(&mut cand[..n], j, i),
                        }
                        let key = pack_joker_order_key(&cand[..n]);
                        if seen.contains(&key) {
                            continue;
                        }
                        seen.push(key);
                        if let Some(eval) = evaluate_joker_order_subsets(
                            game,
                            &cand[..n],
                            subsets,
                            pinned,
                            reordered,
                            scratch,
                            play_buf,
                        ) {
                            update_joker_order_candidate(&cand[..n], eval, base_score, &mut best);
                            if eval.0 > current_score + 1e-6 {
                                let replace = match pass_best.as_ref() {
                                    None => true,
                                    Some((_, b)) => eval.0 > b.0 + 1e-6,
                                };
                                if replace {
                                    pass_best = Some((cand, eval));
                                }
                            }
                        }
                    }
                }
            }
        }
        match pass_best {
            Some((next, eval)) => {
                current = next;
                current_score = eval.0;
            }
            None => break,
        }
    }
    best
}

#[inline]
fn pack_joker_order_key(order: &[usize]) -> u64 {
    let mut key = 0u64;
    for (pos, &orig) in order.iter().enumerate() {
        key |= ((orig as u64) & 0xf) << (pos * 4);
    }
    key
}

#[inline]
fn apply_swap_sequence_for_move(order: &mut [usize], from: usize, to: usize) {
    if from < to {
        for idx in from..to {
            order.swap(idx, idx + 1);
        }
    } else if from > to {
        for idx in (to..from).rev() {
            order.swap(idx, idx + 1);
        }
    }
}

/// using `jackdaw-core`'s bit-exact scoring simulation.
pub fn solve_combat(game: &Game) -> Option<CombatSolution> {
    let mut buf = SolverScratch::default();
    solve_combat_with_scratch(game, true, &mut buf)
}

/// Find the highest-scoring hand subset, optionally skipping joker-reorder search when swaps are capped.
pub fn solve_combat_with_options(game: &Game, check_joker_swaps: bool) -> Option<CombatSolution> {
    let mut buf = SolverScratch::default();
    solve_combat_with_scratch(game, check_joker_swaps, &mut buf)
}

/// Zero-steady-state-allocation combat solver using caller-owned `SolverScratch`.
pub fn solve_combat_with_scratch(
    game: &Game,
    check_joker_swaps: bool,
    buf: &mut SolverScratch,
) -> Option<CombatSolution> {
    solve_combat_internal(
        game,
        check_joker_swaps,
        false,
        false,
        false,
        buf,
        None,
        None,
    )
}

/// Combat solver that also fills K_PLAY pure-physics play candidates.
pub fn solve_combat_with_candidates(
    game: &Game,
    check_joker_swaps: bool,
    buf: &mut SolverScratch,
) -> (Option<CombatSolution>, CombatCandidates) {
    let mut candidates = CombatCandidates::default();
    let solution = solve_combat_internal(
        game,
        check_joker_swaps,
        false,
        false,
        false,
        buf,
        Some(&mut candidates),
        None,
    );
    (solution, candidates)
}

/// Combat solver that also fills the sorted pure-physics PlayHand subset list and candidates.
pub fn solve_combat_with_subsets_and_candidates(
    game: &Game,
    check_joker_swaps: bool,
    buf: &mut SolverScratch,
    subsets_out: &mut PlaySubsets,
) -> (Option<CombatSolution>, CombatCandidates) {
    solve_combat_with_subsets_and_candidates_opt(game, check_joker_swaps, false, buf, subsets_out)
}

/// Combat solver with explicit pure-physics order optimization toggle (default `false`
/// preserves bit-for-bit legacy behavior).
pub fn solve_combat_with_subsets_and_candidates_opt(
    game: &Game,
    check_joker_swaps: bool,
    optimize_order: bool,
    buf: &mut SolverScratch,
    subsets_out: &mut PlaySubsets,
) -> (Option<CombatSolution>, CombatCandidates) {
    let mut candidates = CombatCandidates::default();
    let solution = solve_combat_internal(
        game,
        check_joker_swaps,
        optimize_order,
        false,
        false,
        buf,
        Some(&mut candidates),
        Some(subsets_out),
    );
    (solution, candidates)
}

/// Combat solver filling `PlaySubsets` while skipping legacy K_PLAY `CombatCandidates`
/// (used by the `pointer_v1` step path).
pub fn solve_combat_with_subsets_opt(
    game: &Game,
    check_joker_swaps: bool,
    optimize_order: bool,
    buf: &mut SolverScratch,
    subsets_out: &mut PlaySubsets,
) -> Option<CombatSolution> {
    solve_combat_internal(
        game,
        check_joker_swaps,
        optimize_order,
        false,
        true,
        buf,
        None,
        Some(subsets_out),
    )
}

/// Probe-only combat solve: computes the same best play/order result as
/// [`solve_combat_with_subsets_and_candidates_opt`] but skips the policy candidate/subset
/// feature artifacts that the physics probe discards.
pub fn solve_combat_probe_play(
    game: &Game,
    optimize_order: bool,
    buf: &mut SolverScratch,
) -> Option<CombatSolution> {
    solve_combat_internal(game, false, optimize_order, true, true, buf, None, None)
}

#[allow(clippy::too_many_arguments)]
fn solve_combat_internal(
    game: &Game,
    check_joker_swaps: bool,
    optimize_order: bool,
    fast_probe: bool,
    skip_top_hands: bool,
    buf: &mut SolverScratch,
    mut candidates_out: Option<&mut CombatCandidates>,
    mut subsets_out: Option<&mut PlaySubsets>,
) -> Option<CombatSolution> {
    if let Some(cands) = candidates_out.as_mut() {
        **cands = CombatCandidates::default();
    }
    if let Some(subsets) = subsets_out.as_deref_mut() {
        subsets.clear();
    }
    if game.gs.phase != Phase::SelectingHand {
        return None;
    }
    let sanitized = sanitized_public_game(game);
    let game = sanitized.as_ref().unwrap_or(game);
    let hand = game.gs.areas.hand();
    let n = hand.len();
    if n == 0 || game.gs.current_round.hands_left <= 0.0 {
        return None;
    }

    buf.forced.clear();
    buf.forced.extend(
        hand.iter()
            .enumerate()
            .filter_map(|(i, c)| c.ability.forced_selection.then_some(i)),
    );

    // If hand is > 10 cards, prioritize highest base chips + enhanced cards so subset search stays < 1ms.
    buf.ranked_indices.clear();
    buf.ranked_indices.extend(0..n);
    if n > 10 {
        buf.ranked_indices.sort_by(|&a, &b| {
            let ca = &hand[a];
            let cb = &hand[b];
            let sa = ca.base.as_ref().map_or(0.0, |x| x.nominal()) + ca.ability.bonus;
            let sb = cb.base.as_ref().map_or(0.0, |x| x.nominal()) + cb.ability.bonus;
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    candidate_subsets_into(
        &buf.ranked_indices,
        &buf.forced,
        5,
        &mut buf.optional,
        &mut buf.subsets,
    );
    if buf.subsets.is_empty() {
        return None;
    }

    buf.scored.clear();
    {
        let has_splash = game.has_joker_center(jackdaw_data::centers::J_SPLASH);
        let eval_flags = game.eval_flags();
        // Restore only mutable run state between subsets (the pristine base game is already
        // in `scratch` on a fresh allocation); static run config is synced once per solve.
        let had_scratch = buf.scratch.is_some();
        let scratch = buf.scratch.get_or_insert_with(|| game.clone());
        if had_scratch {
            scratch.clone_from(game);
        }
        let mut need_restore = false;
        for &sub in &buf.subsets {
            if need_restore {
                restore_mutable_run_state(scratch, game);
            }
            need_restore = true;
            if let Some((score, hand_type, chips, mult)) =
                evaluate_subset_on_base(scratch, &mut buf.play_buf, sub.as_slice())
            {
                let scoring_count = if fast_probe {
                    0
                } else {
                    play_scoring_card_count_with_flags(game, sub.as_slice(), has_splash, eval_flags)
                };
                buf.scored
                    .push((sub, score, hand_type, scoring_count as u8, chips, mult));
            }
        }
    }

    if buf.scored.is_empty() {
        return None;
    }

    // Capture the sorted pure-physics PlayHand subset list before any preference reorder.
    if !optimize_order && let Some(subsets) = subsets_out.as_deref_mut() {
        build_play_subsets_into(
            game,
            &buf.scored,
            subsets,
            &mut buf.subset_entries,
            &mut buf.subset_required,
            false,
        );
    }

    // Prefer higher score, and for ties prefer fewer cards (or higher hand order) for cleanliness.
    buf.scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.len.cmp(&b.0.len))
    });

    // Representative-hand order optimization result, reusable when the final best subset is
    // unchanged after re-ranking (avoids running the exact same order search twice).
    let mut rep_order: Option<RepOrderTuple> = None;
    if optimize_order {
        // Two-pass pure-physics order optimization: optimize joker order on the best
        // representative hand, then exact played-card order for the top K base candidates.
        buf.last_hand_swaps.clear();
        let rep_sub = buf.scored[0].0;
        let rep_score = buf.scored[0].1;
        let rep_ht = buf.scored[0].2;
        let rep_chips = buf.scored[0].4;
        let rep_mult = buf.scored[0].5;
        let (rep_joker_swaps, _jscore, _jht, _jchips, _jmult) = search_joker_order(
            game,
            rep_sub.as_slice(),
            rep_score,
            rep_ht,
            rep_chips,
            rep_mult,
            &mut buf.order_work,
            &mut buf.play_buf,
            fast_probe,
        );
        let mut joker_ok = true;
        let base_after_joker: &Game = if rep_joker_swaps.is_empty() {
            game
        } else {
            let slot = buf.reordered.get_or_insert_with(|| game.clone());
            slot.clone_from(game);
            for &idx in &rep_joker_swaps {
                if slot.step_in_place(&Action::SwapJokersRight(idx)).is_err() {
                    joker_ok = false;
                    break;
                }
            }
            slot
        };
        if joker_ok {
            let top_k = buf
                .scored
                .len()
                .min(buf.order_top_k.unwrap_or(ORDER_OPT_TOP_K));
            let joker_unchanged = rep_joker_swaps.is_empty();
            let mut rep_card: Option<(Vec<usize>, f64, &'static str, f64, f64)> = None;
            for p in 0..top_k {
                let sub = buf.scored[p].0;
                let idx_slice = sub.as_slice();
                let (cand_base_score, cand_base_ht, cand_base_chips, cand_base_mult) =
                    if joker_unchanged {
                        // Reuse the exact score/chips/mult already computed on `game`.
                        (
                            buf.scored[p].1,
                            buf.scored[p].2,
                            buf.scored[p].4,
                            buf.scored[p].5,
                        )
                    } else {
                        let Some(res) = evaluate_ordered_play(
                            base_after_joker,
                            &mut buf.order_work,
                            &mut buf.play_buf,
                            &[],
                            &[],
                            idx_slice,
                        ) else {
                            continue;
                        };
                        res
                    };
                let (card_swaps, cand_score, cand_ht, cand_chips, cand_mult) = search_card_order(
                    base_after_joker,
                    idx_slice,
                    cand_base_score,
                    cand_base_ht,
                    cand_base_chips,
                    cand_base_mult,
                    &mut buf.order_work,
                    &mut buf.play_buf,
                    fast_probe,
                );
                if p == 0 {
                    rep_card = Some((card_swaps, cand_score, cand_ht, cand_chips, cand_mult));
                }
                buf.scored[p].1 = cand_score;
                buf.scored[p].2 = cand_ht;
                buf.scored[p].4 = cand_chips;
                buf.scored[p].5 = cand_mult;
            }
            if let Some((card_swaps, cand_score, cand_ht, cand_chips, cand_mult)) = rep_card {
                rep_order = Some((
                    rep_sub,
                    rep_joker_swaps,
                    card_swaps,
                    cand_score,
                    cand_ht,
                    cand_chips,
                    cand_mult,
                ));
            }
            buf.scored.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.len.cmp(&b.0.len))
            });
        }
    }

    let mut best_indices = buf.scored[0].0;
    let mut best_score = buf.scored[0].1;
    let mut best_hand_type = buf.scored[0].2;
    let mut best_chips = buf.scored[0].4;
    let mut best_mult = buf.scored[0].5;
    let mut best_swaps = Vec::new();

    if optimize_order {
        if let Some((
            rep_sub,
            rep_joker_swaps,
            rep_card_swaps,
            rep_score2,
            _rep_ht2,
            rep_chips2,
            rep_mult2,
        )) = rep_order
            && rep_sub == best_indices
        {
            best_score = rep_score2;
            best_chips = rep_chips2;
            best_mult = rep_mult2;
            best_swaps = rep_joker_swaps;
            buf.last_hand_swaps.clear();
            buf.last_hand_swaps.extend_from_slice(&rep_card_swaps);
            if let Some(first) = buf.scored.first_mut() {
                first.1 = best_score;
                first.4 = best_chips;
                first.5 = best_mult;
            }
        } else if let Some(opt) =
            optimize_hand_order_internal(game, best_indices.as_slice(), buf, fast_probe)
        {
            best_score = opt.optimized_score;
            best_chips = opt.optimized_chips;
            best_mult = opt.optimized_mult;
            best_swaps = opt.joker_swaps;
            buf.last_hand_swaps = opt.hand_swaps;
            if let Some(first) = buf.scored.first_mut() {
                first.1 = best_score;
                first.4 = best_chips;
                first.5 = best_mult;
            }
        }
    }
    if optimize_order
        && !fast_probe
        && let Some(subsets) = subsets_out
    {
        build_play_subsets_into(
            game,
            &buf.scored,
            subsets,
            &mut buf.subset_entries,
            &mut buf.subset_required,
            false,
        );
    }

    // Joker-order optimization: skip when no held joker/edition can depend on slot ordering.
    let jokers = game.gs.areas.jokers();
    let n_jokers = jokers.len();
    if !optimize_order
        && check_joker_swaps
        && (2..=8).contains(&n_jokers)
        && jokers.iter().all(|c| c.facing == Facing::Front)
        && has_order_sensitive_joker(jokers)
    {
        let mut pinned = [false; 8];
        for (idx, j) in jokers.iter().take(8).enumerate() {
            pinned[idx] = j.pinned;
        }
        // For N <= 3 the permutation search is exhaustive, so evaluate all subsets
        // to keep the joint (order, subset) optimum exact. For N >= 4, re-evaluate
        // the top-4 subsets from the original order on every candidate ordering.
        let top_k = if n_jokers <= 3 {
            buf.scored.len()
        } else {
            buf.scored.len().min(4)
        };
        if let Some((cand_score, cand_sub, cand_hand, cand_chips, cand_mult, swaps)) =
            search_gate_joker_order(
                game,
                &pinned[..n_jokers],
                &buf.scored[..top_k],
                best_score,
                &mut buf.reordered,
                &mut buf.scratch,
                &mut buf.play_buf,
            )
        {
            best_score = cand_score;
            best_indices = cand_sub;
            best_hand_type = cand_hand;
            best_chips = cand_chips;
            best_mult = cand_mult;
            best_swaps = swaps;
        }
    }

    let blind_chips = game.gs.blind.as_ref().map_or(0.0, |b| b.chips);
    let clears_blind = (game.gs.chips + best_score) >= blind_chips && blind_chips > 0.0;

    if !fast_probe && let Some(cands) = candidates_out.as_mut() {
        **cands = build_play_candidates(
            game,
            &buf.scored,
            best_indices.as_slice(),
            best_score,
            best_hand_type,
        );
    }

    let top_hands = if fast_probe || skip_top_hands {
        Vec::new()
    } else {
        buf.scored
            .iter()
            .take(3)
            .map(|(sub, score, ht, _, _, _)| (sub.to_vec(), *score, ht.to_string()))
            .collect()
    };

    Some(CombatSolution {
        play_indices: best_indices.to_vec(),
        joker_swaps: best_swaps,
        expected_score: best_score,
        hand_type: best_hand_type.to_string(),
        clears_blind,
        top_hands,
        best_discard_ev: 0.0,
        discard_upgrade_prob: 0.0,
        best_chips,
        best_mult,
    })
}

pub(crate) fn eval_saved_play(
    base: &Game,
    indices: &[usize],
    work: &mut Option<Game>,
    play_buf: &mut Vec<usize>,
) -> Option<(f64, f64, f64)> {
    let w = work.get_or_insert_with(|| base.clone());
    w.clone_from(base);
    play_buf.clear();
    play_buf.extend_from_slice(indices);
    let action = Action::PlayHand(std::mem::take(play_buf));
    let step_res = w.step_in_place(&action);
    if let Action::PlayHand(returned) = action {
        *play_buf = returned;
    }
    step_res.ok()?;
    let last = w.gs.sim.last_score?;
    if last.debuffed {
        Some((0.0, 0.0, 0.0))
    } else {
        Some((last.total.max(0.0), last.chips.max(0.0), last.mult.max(0.0)))
    }
}

/// Score a single `PlayHand` index list against `game` using a caller-owned scratch clone.
///
/// Enforces the public-state-only contract by neutralizing face-down cards/jokers before
/// invoking `jackdaw_core::Game::step_in_place`. Returns an error on invalid phase, empty
/// subset, out-of-range/duplicate indices, or engine rejection.
pub fn score_hand_subset_with_scratch(
    game: &Game,
    indices: &[usize],
    buf: &mut SolverScratch,
) -> Result<HandSubsetScore, String> {
    if game.gs.phase != Phase::SelectingHand {
        return Err(format!("invalid phase for scoring: {:?}", game.gs.phase));
    }
    let hand_len = game.gs.areas.hand().len();
    if indices.is_empty() || indices.len() > 5 {
        return Err(format!(
            "hand subset length must be in 1..=5, got {}",
            indices.len()
        ));
    }
    let mut seen_mask = 0u64;
    for &idx in indices {
        if idx >= hand_len {
            return Err(format!("hand index {idx} out of bounds for len {hand_len}"));
        }
        if idx < 64 {
            let bit = 1u64 << idx;
            if seen_mask & bit != 0 {
                return Err(format!("duplicate hand index {idx}"));
            }
            seen_mask |= bit;
        }
    }
    let sanitized = sanitized_public_game(game);
    let base = sanitized.as_ref().unwrap_or(game);
    let has_splash = base.has_joker_center(jackdaw_data::centers::J_SPLASH);
    let eval_flags = base.eval_flags();
    let scratch = buf.scratch.get_or_insert_with(|| base.clone());
    scratch.clone_from(base);
    buf.play_buf.clear();
    buf.play_buf.extend_from_slice(indices);
    let action = Action::PlayHand(std::mem::take(&mut buf.play_buf));
    let step_res = scratch.step_in_place(&action);
    if let Action::PlayHand(v) = action {
        buf.play_buf = v;
    }
    step_res.map_err(|err| format!("PlayHand simulation failed: {err:?}"))?;
    let last = scratch
        .gs
        .sim
        .last_score
        .ok_or_else(|| "PlayHand produced no last_score".to_string())?;
    if last.debuffed {
        return Ok(HandSubsetScore {
            score: 0.0,
            hand_type: last.hand_type.name(),
            chips: 0.0,
            mult: 0.0,
            scoring_count: 0,
            debuffed: true,
        });
    }
    let scoring_count = play_scoring_card_count_with_flags(base, indices, has_splash, eval_flags);
    Ok(HandSubsetScore {
        score: if last.total.is_finite() {
            last.total.max(0.0)
        } else {
            0.0
        },
        hand_type: last.hand_type.name(),
        chips: if last.chips.is_finite() {
            last.chips.max(0.0)
        } else {
            0.0
        },
        mult: if last.mult.is_finite() {
            last.mult.max(0.0)
        } else {
            0.0
        },
        scoring_count,
        debuffed: false,
    })
}

/// Convenience wrapper around [`score_hand_subset_with_scratch`].
pub fn score_hand_subset(game: &Game, indices: &[usize]) -> Result<HandSubsetScore, String> {
    let mut buf = SolverScratch::default();
    score_hand_subset_with_scratch(game, indices, &mut buf)
}
