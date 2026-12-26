//! Legacy heuristic strategy and fallback target-selection helpers.

use std::collections::BTreeMap;

use balatro_core::token_encoder::POKER_HAND_NAMES;
use balatro_core::{
    ActionDecision, ActionMask, ActionProposal, OperationMode, PhaseKind, SCHEMA_VERSION,
    ShopItemView, StateSnapshot, TargetedActionChoice,
};
use balatro_solver::{CombatSolution, solve_from_snapshot};
use serde_json::{Value, json};

use crate::discard_subsets::{DISC_CAND_FEAT_DIM, DiscardCandidate, DiscardCandidates, K_DISC};
use crate::{GuardContext, StrategyPolicy};

#[derive(Default)]
pub struct HeuristicStrategy;

fn is_xmult_joker(name: &str) -> bool {
    matches!(
        name,
        "Blueprint"
            | "Brainstorm"
            | "Cavendish"
            | "Hologram"
            | "Constellation"
            | "Card Sharp"
            | "Driver's License"
            | "Steel Joker"
            | "Blackboard"
            | "Ramen"
            | "Throwback"
            | "Lucky Cat"
            | "Vampire"
            | "Campfire"
            | "Canio"
            | "Triboulet"
            | "Yorick"
            | "The Duo"
            | "The Trio"
            | "The Family"
            | "The Order"
            | "The Tribe"
            | "Acrobat"
            | "Baseball Card"
            | "Baron"
            | "Glass Joker"
            | "Seeing Double"
            | "Photograph"
            | "Hanging Chad"
            | "Stuntman"
            | "Wee Joker"
    )
}

#[allow(clippy::too_many_arguments)]
fn joker_priority(
    name: &str,
    edition: Option<&str>,
    rental: bool,
    perishable: bool,
    debuffed: bool,
    ante: u32,
    has_xmult: bool,
    existing_jokers: usize,
) -> i32 {
    let mut score = if matches!(
        name,
        "Blueprint" | "Brainstorm" | "Cavendish" | "Triboulet" | "Yorick" | "Canio"
    ) {
        120
    } else if is_xmult_joker(name) {
        100
    } else if matches!(
        name,
        "Gros Michel"
            | "Ride the Bus"
            | "Green Joker"
            | "Supernova"
            | "Spare Trousers"
            | "Red Card"
            | "Swashbuckler"
            | "Abstract Joker"
            | "Fortune Teller"
            | "Flash Card"
            | "Erosion"
            | "Bootstraps"
            | "Fibonacci"
            | "Half Joker"
            | "Mystic Summit"
            | "Raised Fist"
            | "Popcorn"
            | "Smiley Face"
            | "Even Steven"
            | "Odd Todd"
            | "Scholar"
            | "Shoot the Moon"
            | "Walkie Talkie"
            | "Misprint"
            | "Joker"
            | "Droll Joker"
            | "Sly Joker"
            | "Jolly Joker"
            | "Zany Joker"
            | "Mad Joker"
            | "Crazy Joker"
            | "Crafty Joker"
            | "Wily Joker"
            | "Clever Joker"
            | "Devious Joker"
    ) {
        75
    } else if matches!(
        name,
        "Blue Joker"
            | "Runner"
            | "Square Joker"
            | "Bull"
            | "Castle"
            | "Ice Cream"
            | "Banner"
            | "Scary Face"
            | "Arrowhead"
            | "Onyx Agate"
            | "Bloodstone"
            | "Rough Gem"
            | "Hiker"
            | "Golden Joker"
            | "Rocket"
            | "To the Moon"
            | "Cloud 9"
            | "Mail-In Rebate"
            | "Egg"
            | "Gift Card"
            | "Satellite"
            | "Delayed Gratification"
            | "Business Card"
            | "Chaos the Clown"
    ) {
        60
    } else {
        30
    };

    if is_xmult_joker(name) && !has_xmult && existing_jokers >= 2 {
        score += 35;
    }
    if ante >= 4 && matches!(name, "Popcorn" | "Ice Cream" | "Ramen" | "Egg") {
        score -= 15;
    }
    if matches!(name, "Ceremonial Dagger" | "Madness") {
        score -= 50;
    }

    match edition {
        Some("negative") => score += 60,
        Some("polychrome") => score += 45,
        Some("holo") => score += 25,
        Some("foil") => score += 15,
        _ => {}
    }

    if debuffed {
        score -= 80;
    }
    if rental {
        score -= 35;
    }
    if perishable {
        score -= 20;
    }
    score
}

fn shop_joker_priority(item: &ShopItemView, snapshot: &StateSnapshot) -> i32 {
    let has_xmult = snapshot.jokers.iter().any(|j| is_xmult_joker(&j.name));
    joker_priority(
        &item.name,
        item.edition.as_deref(),
        false,
        false,
        false,
        snapshot.ante,
        has_xmult,
        snapshot.jokers.len(),
    )
}

fn is_high_value_voucher(name: &str) -> bool {
    matches!(
        name,
        "Grabber"
            | "Nacho Tong"
            | "Wasteful"
            | "Recyclomancy"
            | "Paint Brush"
            | "Palette"
            | "Seed Money"
            | "Money Tree"
            | "Overstock"
            | "Overstock Plus"
            | "Clearance Sale"
            | "Liquidation"
            | "Hone"
            | "Glow Up"
            | "Crystal Ball"
            | "Telescope"
            | "Observatory"
            | "Director's Cut"
            | "Retcon"
            | "Blank"
            | "Antimatter"
    )
}

fn is_priority_voucher(name: &str) -> bool {
    matches!(name, "Grabber" | "Paint Brush" | "Overstock" | "Antimatter")
}

fn is_beneficial_consumable(name: &str, set: &str, snapshot: &StateSnapshot) -> bool {
    if set == "Planet" {
        return true;
    }
    match name {
        "The Hermit"
        | "Temperance"
        | "The Wheel of Fortune"
        | "The Emperor"
        | "The High Priestess"
        | "The Fool" => true,
        "Judgement" => snapshot.jokers.len() < snapshot.joker_limit,
        _ => false,
    }
}

fn beneficial_consumable_choice<'a>(
    snapshot: &'a StateSnapshot,
    mask: &'a ActionMask,
) -> Option<(&'a TargetedActionChoice, &'a str)> {
    for choice in &mask.usable_consumable_choices {
        if let Some(c) = snapshot.consumables.get(choice.index)
            && is_beneficial_consumable(&c.name, &c.set, snapshot)
        {
            return Some((choice, c.name.as_ref()));
        }
    }
    None
}

pub(crate) fn rank_num(rank: Option<&str>) -> Option<u8> {
    match rank {
        Some("2") => Some(2),
        Some("3") => Some(3),
        Some("4") => Some(4),
        Some("5") => Some(5),
        Some("6") => Some(6),
        Some("7") => Some(7),
        Some("8") => Some(8),
        Some("9") => Some(9),
        Some("10") => Some(10),
        Some("Jack") => Some(11),
        Some("Queen") => Some(12),
        Some("King") => Some(13),
        Some("Ace") => Some(14),
        _ => None,
    }
}

fn find_straight_draw_mask(hand: &[balatro_core::CardView]) -> Vec<bool> {
    let mut keep = vec![false; hand.len()];
    let mut rank_present = [false; 15];
    for c in hand {
        if !c.debuffed
            && let Some(r) = rank_num(c.rank.as_deref())
        {
            rank_present[usize::from(r)] = true;
            if r == 14 {
                rank_present[1] = true;
            }
        }
    }

    // Pick the 5-rank window with the most distinct ranks present (>=4) instead of the first
    // low-to-high window, so higher / double-ended straight draws are not ignored.
    let mut best_window: Option<(usize, usize, usize)> = None;
    for low in 1..=10 {
        let high = low + 4;
        let cnt = (low..=high).filter(|&r| rank_present[r]).count();
        if cnt >= 4 && best_window.is_none_or(|(_, _, best_cnt)| cnt > best_cnt) {
            best_window = Some((low, high, cnt));
        }
    }
    let best_window = best_window.map(|(low, high, _)| (low, high));

    if let Some((low, high)) = best_window {
        let mut used_rank = [false; 15];
        for (i, c) in hand.iter().enumerate() {
            if c.debuffed {
                continue;
            }
            if let Some(r) = rank_num(c.rank.as_deref()) {
                let ru = usize::from(r);
                let in_win = (ru >= low && ru <= high) || (r == 14 && low == 1);
                let key = if r == 14 && low == 1 { 1 } else { ru };
                if in_win && !used_rank[key] {
                    used_rank[key] = true;
                    keep[i] = true;
                }
            }
        }
    }
    keep
}

fn discard_keep_priority(
    idx: usize,
    card: &balatro_core::CardView,
    rank_counts: &BTreeMap<&str, usize>,
    flush_suit: Option<&str>,
    straight_keep: &[bool],
    keep_play: &[usize],
) -> f64 {
    let mut keep = card.base_chips;
    // Purple Seal generates a free Tarot card when discarded: strongly prefer discarding it!
    if card.seal.as_deref() == Some("Purple") && !card.debuffed {
        keep -= 120.0;
    }
    // Steel cards and Blue Seals yield permanent value when held in hand.
    if card.enhancement.as_deref() == Some("m_steel") && !card.debuffed {
        keep += 250.0;
    }
    if card.seal.as_deref() == Some("Blue") && !card.debuffed {
        keep += 220.0;
    }
    if card.enhancement.as_deref() == Some("m_gold") && !card.debuffed {
        keep += 70.0;
    }
    if card.seal.as_deref() == Some("Gold") {
        keep += 45.0;
    }
    if keep_play.contains(&idx) {
        keep += 85.0;
    }
    if let Some(fs) = flush_suit
        && card.suit.as_deref() == Some(fs)
    {
        keep += 65.0;
    }
    if straight_keep.get(idx).copied().unwrap_or(false) {
        keep += 50.0;
    }
    if let Some(r) = card.rank.as_deref() {
        let cnt = rank_counts.get(r).copied().unwrap_or(0);
        if cnt >= 2 {
            keep += 35.0 * ((cnt - 1) as f64);
        }
    }
    if let Some(ed) = card.edition.as_deref() {
        keep += match ed {
            "polychrome" => 40.0,
            "holo" => 25.0,
            "foil" => 15.0,
            _ => 5.0,
        };
    }
    if card.enhancement.as_deref() == Some("m_glass") {
        keep += 35.0;
    }
    keep
}

fn poker_hand_base(snapshot: &StateSnapshot, hand_type: &str) -> Option<f64> {
    snapshot
        .poker_hands
        .iter()
        .find(|h| h.name == hand_type)
        .map(|h| h.chips * h.mult)
}

fn is_side_pair_protected(
    card: &balatro_core::CardView,
    rank_counts: &BTreeMap<&str, usize>,
) -> bool {
    // Purple Seal is intentionally excluded: discarding it grants a free Tarot.
    card.seal.as_deref() != Some("Purple")
        && card
            .rank
            .as_deref()
            .is_some_and(|r| rank_counts.get(r).copied().unwrap_or(0) >= 2)
}

fn mouth_locked_hand_name(snapshot: &StateSnapshot) -> Option<&'static str> {
    let blind = snapshot.blind.as_ref()?;
    if blind.disabled || (blind.key.as_deref() != Some("bl_mouth") && blind.name != "The Mouth") {
        return None;
    }
    if let Some(name) = blind.mouth_hand.as_deref()
        && let Some(idx) = POKER_HAND_NAMES.iter().position(|n| *n == name)
    {
        return POKER_HAND_NAMES.get(idx).copied();
    }
    snapshot
        .round_played_hands
        .iter()
        .enumerate()
        .find_map(|(idx, &played)| played.then(|| POKER_HAND_NAMES.get(idx).copied()).flatten())
}

fn choose_locked_discard_indices(
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    locked_hand: &str,
) -> Vec<usize> {
    if snapshot.hand.is_empty() {
        return Vec::new();
    }
    let mut rank_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut suit_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for c in &snapshot.hand {
        if let Some(s) = c.suit.as_deref() {
            *suit_counts.entry(s).or_insert(0) += 1;
        }
        if let Some(r) = c.rank.as_deref() {
            *rank_counts.entry(r).or_insert(0) += 1;
        }
    }
    let straight_keep = find_straight_draw_mask(&snapshot.hand);
    let flush_locked = matches!(
        locked_hand,
        "Flush" | "Straight Flush" | "Flush House" | "Flush Five"
    );
    let straight_locked = locked_hand == "Straight" || locked_hand == "Straight Flush";
    let rank_locked = matches!(
        locked_hand,
        "Pair"
            | "Two Pair"
            | "Three of a Kind"
            | "Full House"
            | "Four of a Kind"
            | "Five of a Kind"
    );
    if !(flush_locked || straight_locked || rank_locked) {
        return Vec::new();
    }
    let flush_suit = if flush_locked {
        suit_counts
            .iter()
            .max_by_key(|(_, cnt)| **cnt)
            .map(|(s, _)| *s)
    } else {
        None
    };
    let keep_card = |idx: usize, c: &balatro_core::CardView| -> bool {
        if c.forced_selection
            || c.enhancement.as_deref() == Some("m_steel")
            || c.seal.as_deref() == Some("Blue")
        {
            return true;
        }
        if let Some(suit) = flush_suit
            && c.suit.as_deref() == Some(suit)
        {
            return true;
        }
        if straight_locked && straight_keep.get(idx).copied().unwrap_or(false) {
            return true;
        }
        if rank_locked && is_side_pair_protected(c, &rank_counts) {
            return true;
        }
        false
    };
    let mut discard: Vec<(usize, f64)> = snapshot
        .hand
        .iter()
        .enumerate()
        .filter(|(i, c)| !keep_card(*i, c))
        .map(|(i, c)| {
            (
                i,
                discard_keep_priority(i, c, &rank_counts, flush_suit, &straight_keep, &[]),
            )
        })
        .collect();
    discard.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    if discard.is_empty() {
        return Vec::new();
    }
    let mut picks: Vec<usize> = mask.forced_hand_indices.clone();
    for (idx, _) in discard {
        if picks.len() >= 5 {
            break;
        }
        if !picks.contains(&idx) {
            picks.push(idx);
        }
    }
    picks.truncate(5);
    picks
}

pub(crate) fn choose_discard_indices(
    snapshot: &StateSnapshot,
    keep_play: &[usize],
    remaining: f64,
    expected_score: f64,
    combat: Option<&CombatSolution>,
) -> Vec<usize> {
    if snapshot.hand.is_empty() {
        return Vec::new();
    }
    let mut suit_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut rank_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for c in &snapshot.hand {
        if let Some(s) = c.suit.as_deref() {
            *suit_counts.entry(s).or_insert(0) += 1;
        }
        if let Some(r) = c.rank.as_deref() {
            *rank_counts.entry(r).or_insert(0) += 1;
        }
    }

    let flush_suit = suit_counts
        .into_iter()
        .max_by_key(|(_, cnt)| *cnt)
        .filter(|(_, cnt)| *cnt == 4)
        .map(|(s, _)| s);
    let straight_keep = find_straight_draw_mask(&snapshot.hand);
    // Only chase a 4-card flush draw when its estimated score (scaled by the level-based
    // Flush/current-hand base ratio) is strictly better than the solver's current best hand.
    // This prevents breaking a strong Pair/Trips/Two Pair to chase a weak Flush.
    let flush_beats_current = flush_suit.is_some_and(|_| {
        let Some(flush_base) = poker_hand_base(snapshot, "Flush") else {
            return false;
        };
        let best_base = combat
            .and_then(|c| poker_hand_base(snapshot, &c.hand_type))
            .unwrap_or(flush_base);
        if flush_base <= 0.0 || best_base <= 0.0 {
            return false;
        }
        expected_score * (flush_base / best_base) > expected_score + 0.5
    });

    // Flush-draw mode: keep the 4 suited cards (plus Steel/Blue seals) and discard off-suit cards.
    if let Some(suit) = flush_suit
        && flush_beats_current
        && expected_score < remaining / f64::from(snapshot.hands_left.max(1))
    {
        let mut forced: Vec<usize> = snapshot
            .hand
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.forced_selection.then_some(i))
            .collect();
        let mut off_suit: Vec<(usize, f64)> = snapshot
            .hand
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                !c.forced_selection
                    && c.suit.as_deref() != Some(suit)
                    && c.enhancement.as_deref() != Some("m_steel")
                    && c.seal.as_deref() != Some("Blue")
            })
            .map(|(i, c)| {
                (
                    i,
                    discard_keep_priority(
                        i,
                        c,
                        &rank_counts,
                        flush_suit,
                        &straight_keep,
                        keep_play,
                    ),
                )
            })
            .collect();
        off_suit.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        if !off_suit.is_empty() {
            let take_n = 5usize.saturating_sub(forced.len());
            forced.extend(off_suit.into_iter().take(take_n).map(|(i, _)| i));
            forced.truncate(5);
            return forced;
        }
    }

    let on_pace = expected_score >= remaining / f64::from(snapshot.hands_left.max(1));
    if on_pace || expected_score >= remaining * 0.45 {
        return Vec::new();
    }

    let mut candidates: Vec<(usize, f64)> = snapshot
        .hand
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            !c.forced_selection
                && c.enhancement.as_deref() != Some("m_steel")
                && c.seal.as_deref() != Some("Blue")
        })
        .map(|(i, c)| {
            (
                i,
                discard_keep_priority(i, c, &rank_counts, flush_suit, &straight_keep, keep_play),
            )
        })
        .collect();

    // Protect side pairs/trips (except Purple Seal) whenever non-pair junk exists, so a
    // full house / four-of-a-kind redraw asset is not thrown away just to hit max discard count.
    if candidates
        .iter()
        .any(|(i, _)| !is_side_pair_protected(&snapshot.hand[*i], &rank_counts))
    {
        candidates.retain(|(i, _)| !is_side_pair_protected(&snapshot.hand[*i], &rank_counts));
    }

    if candidates.is_empty() {
        candidates = snapshot
            .hand
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.forced_selection)
            .map(|(i, c)| {
                (
                    i,
                    discard_keep_priority(
                        i,
                        c,
                        &rank_counts,
                        flush_suit,
                        &straight_keep,
                        keep_play,
                    ),
                )
            })
            .collect();
    }

    candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut forced: Vec<usize> = snapshot
        .hand
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.forced_selection.then_some(i))
        .collect();
    if candidates.is_empty() {
        return Vec::new();
    }
    // Keep at least top 3 highest-priority cards unless hand is tiny.
    let max_discard = (snapshot.hand.len().saturating_sub(3)).clamp(1, 5);
    let take_n = max_discard.saturating_sub(forced.len());
    forced.extend(candidates.into_iter().take(take_n).map(|(i, _)| i));
    forced.truncate(5);
    forced
}

/// Compute the v5 discard counterfactual scalars for `combat` using public snapshot state
/// and the same `smart_discard_indices` picks the policy would execute.
pub fn enrich_combat_features(
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    combat: &mut CombatSolution,
) {
    if snapshot.phase != PhaseKind::SelectingHand
        || snapshot.discards_left == 0
        || !mask.can_discard
    {
        combat.best_discard_ev = 0.0;
        combat.discard_upgrade_prob = 0.0;
        return;
    }
    let picks = smart_discard_indices(snapshot, mask, Some(combat));
    if picks.is_empty() {
        combat.best_discard_ev = 0.0;
        combat.discard_upgrade_prob = 0.0;
        return;
    }
    let input = balatro_solver::DiscardFeatureInput {
        snapshot,
        expected_score: combat.expected_score,
        current_hand_type: &combat.hand_type,
        discard_picks: &picks,
    };
    let (ev, prob) = balatro_solver::estimate_discard_features(&input);
    combat.best_discard_ev = ev;
    combat.discard_upgrade_prob = prob;
}

/// Choose up to 5 legal smart discard indices when an external/RL policy explicitly requests `Discard`.
/// Preserves Steel/Blue Seals, Flush/Straight draws, pairs/trips, prefers Purple Seals, and respects `forced_hand_indices`.
pub fn smart_discard_indices(
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    combat: Option<&CombatSolution>,
) -> Vec<usize> {
    if snapshot.hand.is_empty() {
        return Vec::new();
    }
    let remaining = (snapshot.blind_chips - snapshot.chips).max(1.0);
    let keep_play: Vec<usize> = combat.map(|c| c.play_indices.clone()).unwrap_or_default();
    let expected_score = combat.map_or(0.0, |c| c.expected_score);

    // The Mouth locks the round to the first played hand type: discard toward that hand type
    // instead of letting the generic heuristic cycle side cards.
    if let Some(locked_hand) = mouth_locked_hand_name(snapshot) {
        let picks = choose_locked_discard_indices(snapshot, mask, locked_hand);
        if !picks.is_empty() {
            return picks;
        }
    }

    let mut ranked =
        choose_discard_indices(snapshot, &keep_play, remaining, expected_score, combat);
    if ranked.is_empty() {
        let mut suit_counts: BTreeMap<&str, usize> = BTreeMap::new();
        let mut rank_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for c in &snapshot.hand {
            if let Some(s) = c.suit.as_deref() {
                *suit_counts.entry(s).or_insert(0) += 1;
            }
            if let Some(r) = c.rank.as_deref() {
                *rank_counts.entry(r).or_insert(0) += 1;
            }
        }
        let flush_suit = suit_counts
            .into_iter()
            .max_by_key(|(_, cnt)| *cnt)
            .filter(|(_, cnt)| *cnt >= 4)
            .map(|(s, _)| s);
        let straight_keep = find_straight_draw_mask(&snapshot.hand);

        let mut by_keep: Vec<(usize, f64)> = snapshot
            .hand
            .iter()
            .enumerate()
            .filter(|(i, _)| !mask.forced_hand_indices.contains(i))
            .map(|(i, c)| {
                (
                    i,
                    discard_keep_priority(
                        i,
                        c,
                        &rank_counts,
                        flush_suit,
                        &straight_keep,
                        &keep_play,
                    ),
                )
            })
            .collect();
        by_keep.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        // On-pace fallback (`choose_discard_indices` returned empty): preserve the solver's
        // current best hand, keeping Steel/Blue-Seal hold cards, while still allowing a Purple
        // Seal to be discarded for a free Tarot. Side pairs/trips are protected whenever
        // non-pair junk exists and are only discarded when every non-best-hand card is paired.
        let protected: Vec<usize> = snapshot
            .hand
            .iter()
            .enumerate()
            .filter_map(|(idx, c)| {
                let in_keep_play = keep_play.contains(&idx) && c.seal.as_deref() != Some("Purple");
                in_keep_play.then_some(idx)
            })
            .collect();
        let keep_safe = |idx: usize| {
            snapshot.hand.get(idx).is_some_and(|c| {
                c.enhancement.as_deref() == Some("m_steel") || c.seal.as_deref() == Some("Blue")
            })
        };
        let mut non_play: Vec<(usize, f64)> = by_keep
            .iter()
            .copied()
            .filter(|(idx, _)| !protected.contains(idx) && !keep_safe(*idx))
            .collect();
        if non_play
            .iter()
            .any(|(idx, _)| !is_side_pair_protected(&snapshot.hand[*idx], &rank_counts))
        {
            non_play.retain(|(idx, _)| !is_side_pair_protected(&snapshot.hand[*idx], &rank_counts));
        }
        let preserve_play = !non_play.is_empty();
        let candidates = if preserve_play { non_play } else { by_keep };
        let max_discard = if preserve_play {
            5
        } else {
            (snapshot.hand.len().saturating_sub(3)).clamp(1, 5)
        };
        ranked = mask.forced_hand_indices.clone();
        for (idx, _) in candidates {
            if ranked.len() >= max_discard {
                break;
            }
            if !ranked.contains(&idx) {
                ranked.push(idx);
            }
        }
    }
    for &f_idx in &mask.forced_hand_indices {
        if !ranked.contains(&f_idx) {
            ranked.insert(0, f_idx);
        }
    }
    ranked.truncate(5);
    ranked
}

#[inline]
fn discard_mask_from_indices(indices: &[usize]) -> u32 {
    let mut mask = 0u32;
    for &idx in indices {
        if idx < 32 {
            mask |= 1u32 << idx;
        }
    }
    mask
}

#[inline]
fn view_is_steel(c: &balatro_core::CardView) -> bool {
    c.enhancement.as_deref() == Some("m_steel") && !c.debuffed
}

#[inline]
fn view_is_gold(c: &balatro_core::CardView) -> bool {
    (c.enhancement.as_deref() == Some("m_gold") && !c.debuffed) || c.seal.as_deref() == Some("Gold")
}

#[inline]
fn view_is_blue_seal(c: &balatro_core::CardView) -> bool {
    c.seal.as_deref() == Some("Blue") && !c.debuffed
}

#[inline]
fn view_is_purple_seal(c: &balatro_core::CardView) -> bool {
    c.seal.as_deref() == Some("Purple") && !c.debuffed
}

#[inline]
fn view_is_face(c: &balatro_core::CardView) -> bool {
    matches!(rank_num(c.rank.as_deref()), Some(11..=13))
}

#[inline]
fn view_is_protected_hold(c: &balatro_core::CardView) -> bool {
    view_is_steel(c) || view_is_blue_seal(c) || view_is_gold(c)
}

#[inline]
fn suit_slot(suit: Option<&str>) -> Option<usize> {
    match suit {
        Some("Hearts") => Some(0),
        Some("Diamonds") => Some(1),
        Some("Clubs") => Some(2),
        Some("Spades") => Some(3),
        _ => None,
    }
}

fn dominant_suit(hand: &[balatro_core::CardView]) -> Option<&'static str> {
    const SUITS: [&str; 4] = ["Hearts", "Diamonds", "Clubs", "Spades"];
    let mut counts = [0usize; 4];
    for c in hand {
        if let Some(s) = suit_slot(c.suit.as_deref()) {
            counts[s] += 1;
        }
    }
    let mut best: Option<(usize, usize)> = None;
    for (i, &cnt) in counts.iter().enumerate() {
        if cnt > 0 && best.is_none_or(|(_, bc)| cnt > bc) {
            best = Some((i, cnt));
        }
    }
    best.map(|(i, _)| SUITS[i])
}

fn discard_candidate_features(
    snapshot: &StateSnapshot,
    indices: &[usize],
) -> [f32; DISC_CAND_FEAT_DIM] {
    let mut feats = [0.0f32; DISC_CAND_FEAT_DIM];
    let hand = &snapshot.hand;
    let n = indices.len();
    if n == 0 {
        return feats;
    }
    let mut discarded = vec![false; hand.len()];
    let mut steel = false;
    let mut blue = false;
    let mut gold = false;
    let mut purple = false;
    let mut faces = 0usize;
    for &idx in indices {
        if idx < hand.len() && !discarded[idx] {
            discarded[idx] = true;
            let c = &hand[idx];
            steel |= view_is_steel(c);
            blue |= view_is_blue_seal(c);
            gold |= view_is_gold(c);
            purple |= view_is_purple_seal(c);
            faces += usize::from(view_is_face(c));
        }
    }
    let dom = dominant_suit(hand);
    let dom_total = dom.map_or(0usize, |s| {
        hand.iter().filter(|c| c.suit.as_deref() == Some(s)).count()
    });
    let dom_kept = dom.map_or(0usize, |s| {
        hand.iter()
            .enumerate()
            .filter(|(i, c)| c.suit.as_deref() == Some(s) && !discarded[*i])
            .count()
    });
    let kept_ratio = if dom_total > 0 {
        dom_kept as f32 / dom_total as f32
    } else {
        0.0
    };

    feats[0] = n as f32 / 5.0;
    feats[1] = f32::from(u8::from(steel));
    feats[2] = f32::from(u8::from(blue));
    feats[3] = f32::from(u8::from(gold));
    feats[4] = f32::from(u8::from(purple));
    feats[5] = kept_ratio;
    feats[6] = faces as f32 / n as f32;
    feats[7] = 1.0;
    feats
}

fn sanitize_discard_picks(picks: &[usize], hand_len: usize) -> Option<(u32, Vec<usize>)> {
    let mut clean = Vec::with_capacity(5);
    for &idx in picks {
        if idx >= hand_len || idx >= 32 {
            continue;
        }
        if !clean.contains(&idx) {
            clean.push(idx);
        }
        if clean.len() >= 5 {
            break;
        }
    }
    if clean.is_empty() {
        return None;
    }
    let mask = discard_mask_from_indices(&clean);
    (mask != 0).then_some((mask, clean))
}

fn forced_discard_base(mask: &ActionMask, snapshot: &StateSnapshot) -> Vec<usize> {
    let mut base: Vec<usize> = mask
        .forced_hand_indices
        .iter()
        .take(5)
        .copied()
        .filter(|&i| i < snapshot.hand.len())
        .collect();
    for (i, c) in snapshot.hand.iter().enumerate() {
        if c.forced_selection && !base.contains(&i) && base.len() < 5 {
            base.push(i);
        }
    }
    base
}

/// Pure-physics K_DISC discard candidates for the current `SelectingHand` state.
/// Slot 0 is bit-identical to `smart_discard_indices`; slots 1..3 are fixed heuristic alternatives.
pub fn extract_discard_candidates(
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    combat: Option<&CombatSolution>,
) -> DiscardCandidates {
    let mut out = DiscardCandidates::default();
    if snapshot.phase != PhaseKind::SelectingHand || snapshot.hand.is_empty() {
        return out;
    }
    let hand = &snapshot.hand;
    let n = hand.len();

    let mut rank_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for c in hand {
        if let Some(r) = c.rank.as_deref() {
            *rank_counts.entry(r).or_insert(0) += 1;
        }
    }
    let forced_base = forced_discard_base(mask, snapshot);
    let is_forced = |idx: usize| forced_base.contains(&idx);

    // Slot 0: legacy smart discard, bit-identical.
    let slot0 = smart_discard_indices(snapshot, mask, combat);

    // Slot 1: protect Steel/Blue Seal/Gold, discard non-pair lowest ranks (up to 5).
    let mut s1 = forced_base.clone();
    let mut s1_cands: Vec<(u8, usize)> = hand
        .iter()
        .enumerate()
        .filter(|(i, c)| {
            !is_forced(*i)
                && !view_is_protected_hold(c)
                && rank_counts
                    .get(c.rank.as_deref().unwrap_or(""))
                    .copied()
                    .unwrap_or(0)
                    <= 1
        })
        .map(|(i, c)| (rank_num(c.rank.as_deref()).unwrap_or(0), i))
        .collect();
    s1_cands.sort_by_key(|&(r, i)| (r, i));
    for (_, i) in s1_cands {
        if s1.len() >= 5 {
            break;
        }
        if !s1.contains(&i) {
            s1.push(i);
        }
    }

    // Slot 2: keep the dominant suit (flush draw), discard the rest.
    let mut s2 = forced_base.clone();
    let dom = dominant_suit(hand);
    if let Some(dom_suit) = dom {
        for (i, c) in hand.iter().enumerate() {
            if s2.len() >= 5 {
                break;
            }
            if !is_forced(i) && c.suit.as_deref() != Some(dom_suit) && !s2.contains(&i) {
                s2.push(i);
            }
        }
    }

    // Slot 3: Purple Seal priority, keep highest ranks + straight-draw cards, discard the rest.
    let mut s3 = forced_base.clone();
    for (i, c) in hand.iter().enumerate() {
        if s3.len() >= 5 {
            break;
        }
        if !is_forced(i) && view_is_purple_seal(c) && !s3.contains(&i) {
            s3.push(i);
        }
    }
    let straight_keep = find_straight_draw_mask(hand);
    let max_rank = hand
        .iter()
        .filter_map(|c| rank_num(c.rank.as_deref()))
        .max()
        .unwrap_or(0);
    let keep_high_or_draw = |idx: usize, c: &balatro_core::CardView| -> bool {
        straight_keep.get(idx).copied().unwrap_or(false)
            || (max_rank > 0 && rank_num(c.rank.as_deref()) == Some(max_rank))
    };
    let mut s3_cands: Vec<(u8, usize)> = hand
        .iter()
        .enumerate()
        .filter(|(i, c)| !is_forced(*i) && !view_is_purple_seal(c) && !keep_high_or_draw(*i, c))
        .map(|(i, c)| (rank_num(c.rank.as_deref()).unwrap_or(0), i))
        .collect();
    s3_cands.sort_by_key(|&(r, i)| (r, i));
    for (_, i) in s3_cands {
        if s3.len() >= 5 {
            break;
        }
        if !s3.contains(&i) {
            s3.push(i);
        }
    }

    let specs = [slot0, s1, s2, s3];
    let mut slot_masks = [0u32; K_DISC];
    let mut slot_valid = [false; K_DISC];
    for (k, picks) in specs.iter().enumerate() {
        let Some((mask_bits, clean)) = sanitize_discard_picks(picks, n) else {
            continue;
        };
        if slot_valid[..k]
            .iter()
            .enumerate()
            .any(|(j, &ok)| ok && slot_masks[j] == mask_bits)
        {
            continue;
        }
        slot_masks[k] = mask_bits;
        slot_valid[k] = true;
        out.disc[k] = DiscardCandidate {
            mask: mask_bits,
            feats: discard_candidate_features(snapshot, &clean),
            valid: true,
        };
    }
    out
}

fn hand_card_value(card: &balatro_core::CardView) -> f64 {
    let mut score = card.base_chips;
    if let Some(enh) = card.enhancement.as_deref() {
        score += match enh {
            "m_glass" => 40.0,
            "m_steel" => 35.0,
            "m_gold" => 25.0,
            "m_lucky" => 22.0,
            "m_mult" => 18.0,
            "m_bonus" => 15.0,
            "m_wild" => 12.0,
            _ => 10.0,
        };
    }
    if let Some(ed) = card.edition.as_deref() {
        score += match ed {
            "polychrome" => 45.0,
            "holo" => 25.0,
            "foil" => 15.0,
            _ => 10.0,
        };
    }
    if let Some(seal) = card.seal.as_deref() {
        score += match seal {
            "Red" => 30.0,
            "Blue" => 25.0,
            "Purple" => 22.0,
            "Gold" => 20.0,
            _ => 15.0,
        };
    }
    if card.debuffed {
        score -= 50.0;
    }
    score
}

fn consumable_highlight_bounds(key: &str, name: &str) -> (usize, usize) {
    match key {
        "c_death" => (2, 2),
        "c_hanged_man" | "c_strength" | "c_empress" | "c_heirophant" | "c_magician" => (1, 2),
        "c_star" | "c_moon" | "c_sun" | "c_world" => (1, 3),
        "c_chariot" | "c_justice" | "c_lovers" | "c_devil" | "c_tower" | "c_aura"
        | "c_talisman" | "c_deja_vu" | "c_trance" | "c_medium" | "c_cryptid" => (1, 1),
        _ => match name {
            "Death" => (2, 2),
            "The Hanged Man" | "Strength" | "The Empress" | "The Hierophant" | "The Magician" => {
                (1, 2)
            }
            "The Star" | "The Moon" | "The Sun" | "The World" => (1, 3),
            _ => (1, 1),
        },
    }
}

/// Choose optimal legal hand targets for a held consumable at `consumable_idx`.
/// Returns `None` if `consumable_idx` is not currently legal to use, `Some(vec![])` if no hand
/// targets are needed, or `Some(targets)` matching `usable_with(..., check_use=true)`.
pub fn choose_consumable_targets(
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    consumable_idx: usize,
) -> Option<Vec<usize>> {
    let choice = mask
        .usable_consumable_choices
        .iter()
        .find(|c| c.index == consumable_idx)?;
    let Some(ref legal_default) = choice.targets else {
        return Some(Vec::new());
    };
    let consumable = snapshot.consumables.get(consumable_idx)?;
    Some(choose_hand_targets(
        snapshot,
        mask,
        &consumable.key,
        &consumable.name,
        legal_default,
    ))
}

/// Choose optimal legal hand targets for a card in the currently open booster pack at
/// `pack_idx` (Arcana/Spectral Tarot or Spectral cards such as Death and The Hanged Man).
/// Returns `None` if `pack_idx` is not currently pickable, `Some(vec![])` if the card needs no
/// hand targets, or `Some(targets)` matching `usable_with(..., check_use=true)`.
pub fn choose_pack_card_targets(
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    pack_idx: usize,
) -> Option<Vec<usize>> {
    let choice = mask
        .pickable_pack_choices
        .iter()
        .find(|c| c.index == pack_idx)?;
    let Some(ref legal_default) = choice.targets else {
        return Some(Vec::new());
    };
    let item = snapshot
        .pack_cards
        .iter()
        .find(|c| c.index == pack_idx)
        .or_else(|| snapshot.pack_cards.get(pack_idx))?;
    Some(choose_hand_targets(
        snapshot,
        mask,
        &item.key,
        &item.name,
        legal_default,
    ))
}

fn choose_hand_targets(
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    key: &str,
    name: &str,
    legal_default: &[usize],
) -> Vec<usize> {
    let hand_len = snapshot.hand.len();
    if hand_len == 0 {
        return legal_default.to_vec();
    }

    let (min_h, max_h) = consumable_highlight_bounds(key, name);
    let cap = max_h.min(hand_len);
    let min_req = min_h.max(legal_default.len()).min(cap);

    // `jackdaw-core::consumable_highlight` always highlights the first `forced_selection` card.
    let first_forced = snapshot
        .hand
        .iter()
        .position(|c| c.forced_selection)
        .or_else(|| {
            mask.forced_hand_indices
                .iter()
                .copied()
                .find(|&f| f < hand_len)
        });

    if first_forced.is_some() && cap <= 1 {
        return legal_default.to_vec();
    }

    let mut chosen: Vec<usize> = match name {
        "Death" => {
            if hand_len < 2 {
                return legal_default.to_vec();
            }
            let mut best_pair: Option<(usize, usize)> = None;
            let mut best_gain = f64::NEG_INFINITY;
            if let Some(f) = first_forced
                && let Some(forced_card) = snapshot.hand.get(f)
            {
                let vf = hand_card_value(forced_card);
                for (j, card) in snapshot.hand.iter().enumerate() {
                    if j == f {
                        continue;
                    }
                    // Death copies RIGHTMOST (larger hand index) ONTO LEFTMOST (smaller hand index).
                    let vj = hand_card_value(card);
                    let gain = if f < j { vj - vf } else { vf - vj };
                    if gain > best_gain {
                        best_gain = gain;
                        best_pair = Some(if f < j { (f, j) } else { (j, f) });
                    }
                }
            } else {
                for a in 0..hand_len {
                    for b in (a + 1)..hand_len {
                        let gain =
                            hand_card_value(&snapshot.hand[b]) - hand_card_value(&snapshot.hand[a]);
                        if gain > best_gain {
                            best_gain = gain;
                            best_pair = Some((a, b));
                        }
                    }
                }
            }
            if let Some((a, b)) = best_pair {
                vec![a, b]
            } else {
                legal_default.to_vec()
            }
        }
        "The Hanged Man" => {
            let mut ranked: Vec<(usize, f64)> = snapshot
                .hand
                .iter()
                .enumerate()
                .filter(|(i, _)| Some(*i) != first_forced)
                .map(|(i, c)| (i, hand_card_value(c)))
                .collect();
            ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut picks: Vec<usize> = first_forced.into_iter().collect();
            for (idx, _) in ranked {
                if picks.len() >= cap {
                    break;
                }
                picks.push(idx);
            }
            picks
        }
        "The Star" | "The Moon" | "The Sun" | "The World" => {
            let target_suit = match name {
                "The Star" => "Diamonds",
                "The Moon" => "Clubs",
                "The Sun" => "Hearts",
                _ => "Spades",
            };
            let mut off_suit: Vec<(usize, f64)> = snapshot
                .hand
                .iter()
                .enumerate()
                .filter(|(i, c)| Some(*i) != first_forced && c.suit.as_deref() != Some(target_suit))
                .map(|(i, c)| (i, hand_card_value(c)))
                .collect();
            off_suit.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut picks: Vec<usize> = first_forced.into_iter().collect();
            for (idx, _) in off_suit {
                if picks.len() >= cap {
                    break;
                }
                picks.push(idx);
            }
            if picks.len() < min_req {
                let mut rest: Vec<(usize, f64)> = snapshot
                    .hand
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !picks.contains(i))
                    .map(|(i, c)| (i, hand_card_value(c)))
                    .collect();
                rest.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                for (idx, _) in rest {
                    if picks.len() >= min_req {
                        break;
                    }
                    picks.push(idx);
                }
            }
            picks
        }
        name => {
            let prefer_no_enh = matches!(
                name,
                "The Magician"
                    | "The Empress"
                    | "The Hierophant"
                    | "The Lovers"
                    | "The Chariot"
                    | "Justice"
                    | "The Devil"
                    | "The Tower"
            );
            let prefer_no_seal = matches!(name, "Talisman" | "Deja Vu" | "Trance" | "Medium");
            let prefer_no_edition = name == "Aura";

            let mut ranked: Vec<(usize, f64)> = snapshot
                .hand
                .iter()
                .enumerate()
                .filter(|(i, _)| Some(*i) != first_forced)
                .map(|(i, c)| {
                    let mut score = c.base_chips;
                    if prefer_no_enh && c.enhancement.is_none() {
                        score += 20.0;
                    }
                    if prefer_no_seal && c.seal.is_none() {
                        score += 25.0;
                    }
                    if prefer_no_edition && c.edition.is_none() {
                        score += 30.0;
                    }
                    if c.debuffed {
                        score -= 40.0;
                    }
                    (i, score)
                })
                .collect();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut picks: Vec<usize> = first_forced.into_iter().collect();
            for (idx, _) in ranked {
                if picks.len() >= cap {
                    break;
                }
                picks.push(idx);
            }
            picks
        }
    };

    chosen.retain(|&i| i < hand_len);
    chosen.sort_unstable();
    chosen.dedup();
    chosen.truncate(cap);
    if chosen.len() < min_req || (first_forced.is_some_and(|f| !chosen.contains(&f))) {
        return legal_default.to_vec();
    }
    chosen
}

impl StrategyPolicy for HeuristicStrategy {
    fn name(&self) -> &'static str {
        "heuristic-v3"
    }

    fn decide(
        &self,
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        combat: Option<&CombatSolution>,
        guard: &GuardContext,
    ) -> ActionDecision {
        let mut proposals = Vec::new();
        let mut expected_score = None;

        let (chosen, source) = match snapshot.phase {
            PhaseKind::BlindSelect => {
                if let Some((choice, name)) = beneficial_consumable_choice(snapshot, mask) {
                    let act = match &choice.targets {
                        Some(t) => json!(["UseConsumable", choice.index, t]),
                        None => json!(["UseConsumable", choice.index, Value::Null]),
                    };
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 1.5,
                        prob: 0.95,
                        label: format!("Use consumable: {name}"),
                    });
                    (Some(act), "heuristic-consumable")
                } else {
                    proposals.push(ActionProposal {
                        action: json!(["SelectBlind"]),
                        score: 1.0,
                        prob: 0.95,
                        label: "Enter blind".to_string(),
                    });
                    if mask.can_skip_blind {
                        proposals.push(ActionProposal {
                            action: json!(["SkipBlind"]),
                            score: 0.1,
                            prob: 0.05,
                            label: "Skip blind".to_string(),
                        });
                    }
                    (Some(json!(["SelectBlind"])), "heuristic-blind")
                }
            }
            PhaseKind::RoundEval => {
                if let Some((choice, name)) = beneficial_consumable_choice(snapshot, mask) {
                    let act = match &choice.targets {
                        Some(t) => json!(["UseConsumable", choice.index, t]),
                        None => json!(["UseConsumable", choice.index, Value::Null]),
                    };
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 1.5,
                        prob: 0.95,
                        label: format!("Use consumable: {name}"),
                    });
                    (Some(act), "heuristic-consumable")
                } else {
                    proposals.push(ActionProposal {
                        action: json!(["CashOut"]),
                        score: 1.0,
                        prob: 1.0,
                        label: "Cash out round rewards".to_string(),
                    });
                    (Some(json!(["CashOut"])), "heuristic-round-eval")
                }
            }
            PhaseKind::SelectingHand => {
                let owned_sol;
                let sol_opt = match combat {
                    Some(s) => Some(s),
                    None => {
                        owned_sol = solve_from_snapshot(snapshot);
                        owned_sol.as_ref()
                    }
                };

                if let Some(sol) = sol_opt {
                    expected_score = Some(sol.expected_score);
                    if let Some(&swap_idx) = sol.joker_swaps.first()
                        && guard.swaps_this_hand < 4
                    {
                        let act = json!(["SwapJokersRight", swap_idx]);
                        proposals.push(ActionProposal {
                            action: act.clone(),
                            score: sol.expected_score,
                            prob: 0.99,
                            label: format!(
                                "Optimize joker order (target {:.0} chips)",
                                sol.expected_score
                            ),
                        });
                        (Some(act), "balatro-solver")
                    } else {
                        let remaining = (snapshot.blind_chips - snapshot.chips).max(0.0);
                        let discard_ids = if mask.can_discard
                            && snapshot.discards_left > 0
                            && snapshot.hands_left > 1
                            && !sol.clears_blind
                            && remaining > 0.0
                        {
                            choose_discard_indices(
                                snapshot,
                                &sol.play_indices,
                                remaining,
                                sol.expected_score,
                                Some(sol),
                            )
                        } else {
                            Vec::new()
                        };

                        if !discard_ids.is_empty() {
                            let act = json!(["Discard", discard_ids]);
                            proposals.push(ActionProposal {
                                action: act.clone(),
                                score: sol.expected_score,
                                prob: 0.70,
                                label: format!(
                                    "Discard {} cards (best hand {:.0}/{:.0})",
                                    act[1].as_array().map_or(0, Vec::len),
                                    sol.expected_score,
                                    remaining
                                ),
                            });
                            proposals.push(ActionProposal {
                                action: json!(["PlayHand", sol.play_indices]),
                                score: sol.expected_score,
                                prob: 0.30,
                                label: format!(
                                    "{} ({:.0} chips)",
                                    sol.hand_type, sol.expected_score
                                ),
                            });
                            (Some(act), "heuristic-discard")
                        } else {
                            let max_s = sol
                                .top_hands
                                .iter()
                                .map(|(_, s, _)| *s)
                                .fold(1.0_f64, f64::max);
                            let sum_s: f64 = sol
                                .top_hands
                                .iter()
                                .map(|(_, s, _)| (s / max_s).max(0.05))
                                .sum::<f64>()
                                .max(1e-6);
                            for (idx, score, hand_name) in &sol.top_hands {
                                proposals.push(ActionProposal {
                                    action: json!(["PlayHand", idx]),
                                    score: *score,
                                    prob: ((score / max_s).max(0.05)) / sum_s,
                                    label: format!("{} ({:.0} chips)", hand_name, score),
                                });
                            }
                            let act = json!(["PlayHand", sol.play_indices]);
                            (Some(act), "balatro-solver")
                        }
                    }
                } else if mask.can_play_hand && !snapshot.hand.is_empty() {
                    let act = json!(["PlayHand", [0]]);
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 0.0,
                        prob: 1.0,
                        label: "Fallback play first card".to_string(),
                    });
                    (Some(act), "heuristic-fallback")
                } else {
                    (None, "heuristic-none")
                }
            }
            PhaseKind::Shop => {
                let interest_cap = snapshot.interest_cap.clamp(0, 25);
                let interest_floor = if snapshot.ante <= 1 {
                    0
                } else if snapshot.jokers.len() < 3 {
                    10.min(interest_cap)
                } else {
                    interest_cap
                };
                let has_xmult = snapshot.jokers.iter().any(|j| is_xmult_joker(&j.name));
                let mut chosen_action: Option<Value> = None;

                // 1. Use any beneficial held consumable immediately.
                if let Some((choice, name)) = beneficial_consumable_choice(snapshot, mask) {
                    let act = match &choice.targets {
                        Some(t) => json!(["UseConsumable", choice.index, t]),
                        None => json!(["UseConsumable", choice.index, Value::Null]),
                    };
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 90.0,
                        prob: 0.92,
                        label: format!("Use consumable: {name}"),
                    });
                    chosen_action = Some(act);
                }

                // 2. Buy best Joker if slot available (or Negative edition); Tier-S xMult may dip to $10.
                if chosen_action.is_none() {
                    let mut best_joker: Option<(usize, i32, &ShopItemView)> = None;
                    for &idx in &mask.buyable_shop_indices {
                        if let Some(item) = snapshot.shop_items.get(idx)
                            && item.set == "Joker"
                        {
                            let prio = shop_joker_priority(item, snapshot);
                            let min_keep = if prio >= 100 || is_xmult_joker(&item.name) {
                                10.min(interest_floor)
                            } else {
                                interest_floor
                            };
                            if (snapshot.dollars - item.cost) >= min_keep
                                && (prio > 0 || snapshot.jokers.is_empty())
                                && best_joker.is_none_or(|(_, bp, _)| prio > bp)
                            {
                                best_joker = Some((idx, prio, item));
                            }
                        }
                    }
                    if let Some((idx, prio, item)) = best_joker {
                        let act = json!(["BuyCard", idx]);
                        proposals.push(ActionProposal {
                            action: act.clone(),
                            score: f64::from(prio),
                            prob: 0.88,
                            label: format!("Buy Joker: {} (${})", item.name, item.cost),
                        });
                        chosen_action = Some(act);
                    }
                }

                // 3. Upgrade-Sell (up to 2/shop): sell weaker joker if shop offers stronger upgrade or xMult.
                if chosen_action.is_none()
                    && snapshot.jokers.len() >= snapshot.joker_limit
                    && guard.sells_this_shop < 2
                    && !mask.sellable_joker_indices.is_empty()
                {
                    let weakest = mask
                        .sellable_joker_indices
                        .iter()
                        .filter_map(|&idx| {
                            snapshot.jokers.get(idx).map(|j| {
                                let prio = joker_priority(
                                    &j.name,
                                    j.edition.as_deref(),
                                    j.rental,
                                    j.perishable,
                                    j.debuffed,
                                    snapshot.ante,
                                    has_xmult,
                                    snapshot.jokers.len(),
                                );
                                (idx, prio, j)
                            })
                        })
                        .min_by_key(|(_, prio, _)| *prio);

                    if let Some((weak_idx, weak_prio, weak_joker)) = weakest {
                        let upgrade_exists = snapshot.shop_items.iter().any(|item| {
                            if item.set != "Joker" {
                                return false;
                            }
                            let shop_prio = shop_joker_priority(item, snapshot);
                            let is_needed_xmult = !has_xmult
                                && is_xmult_joker(&item.name)
                                && !is_xmult_joker(&weak_joker.name);
                            let min_keep = if is_needed_xmult || shop_prio >= 100 {
                                10.min(interest_floor)
                            } else {
                                interest_floor
                            };
                            (snapshot.dollars + weak_joker.sell_cost - item.cost) >= min_keep
                                && (shop_prio >= weak_prio + 20 || is_needed_xmult)
                        });
                        if upgrade_exists {
                            let act = json!(["SellCard", "jokers", weak_idx]);
                            proposals.push(ActionProposal {
                                action: act.clone(),
                                score: 70.0,
                                prob: 0.80,
                                label: format!(
                                    "Sell {} (+${}) for stronger shop Joker",
                                    weak_joker.name, weak_joker.sell_cost
                                ),
                            });
                            chosen_action = Some(act);
                        }
                    }
                }

                // 4. BuyAndUse Planet (prioritizing core hands) or economic/helpful Tarot.
                if chosen_action.is_none() {
                    for choice in &mask.buy_and_use_choices {
                        if let Some(item) = snapshot.shop_items.get(choice.index)
                            && is_beneficial_consumable(&item.name, &item.set, snapshot)
                        {
                            let min_keep = if snapshot.ante <= 3 && item.set == "Planet" {
                                10.min(interest_floor)
                            } else if snapshot.ante <= 2
                                && item.cost <= 4
                                && (item.set == "Planet" || item.name == "The Hermit")
                            {
                                0
                            } else {
                                interest_floor
                            };
                            if (snapshot.dollars - item.cost) >= min_keep {
                                let act = match &choice.targets {
                                    Some(t) => json!(["BuyAndUse", choice.index, t]),
                                    None => json!(["BuyAndUse", choice.index, Value::Null]),
                                };
                                proposals.push(ActionProposal {
                                    action: act.clone(),
                                    score: 55.0,
                                    prob: 0.82,
                                    label: format!("Buy & Use {}: (${})", item.name, item.cost),
                                });
                                chosen_action = Some(act);
                                break;
                            }
                        }
                    }
                }

                // 5. Redeem high-value Voucher when affordable.
                if chosen_action.is_none() {
                    for &idx in &mask.redeemable_voucher_indices {
                        if let Some(v) = snapshot.shop_vouchers.get(idx)
                            && is_high_value_voucher(&v.name)
                        {
                            let min_keep = if is_priority_voucher(&v.name) {
                                0.max(interest_floor - 10)
                            } else {
                                interest_floor
                            };
                            if (snapshot.dollars - v.cost) >= min_keep {
                                let act = json!(["RedeemVoucher", idx]);
                                proposals.push(ActionProposal {
                                    action: act.clone(),
                                    score: 65.0,
                                    prob: 0.85,
                                    label: format!("Redeem Voucher: {} (${})", v.name, v.cost),
                                });
                                chosen_action = Some(act);
                                break;
                            }
                        }
                    }
                }

                // 6. Open Buffoon / Celestial / Arcana booster pack if affordable.
                if chosen_action.is_none() {
                    for &idx in &mask.openable_booster_indices {
                        if let Some(pack) = snapshot.shop_boosters.get(idx) {
                            let is_buffoon = pack.name.contains("Buffoon")
                                && snapshot.jokers.len() < snapshot.joker_limit;
                            let is_celestial_or_arcana =
                                pack.name.contains("Celestial") || pack.name.contains("Arcana");
                            if !is_buffoon && !is_celestial_or_arcana {
                                continue;
                            }
                            let min_keep =
                                if is_buffoon && snapshot.ante <= 2 && snapshot.jokers.len() < 3 {
                                    5.min(interest_floor)
                                } else if is_buffoon {
                                    interest_floor
                                } else {
                                    interest_cap
                                };
                            if (snapshot.dollars - pack.cost) >= min_keep {
                                let act = json!(["OpenBooster", idx]);
                                proposals.push(ActionProposal {
                                    action: act.clone(),
                                    score: 40.0,
                                    prob: 0.72,
                                    label: format!("Open Pack: {} (${})", pack.name, pack.cost),
                                });
                                chosen_action = Some(act);
                                break;
                            }
                        }
                    }
                }

                // 7. Controlled reroll (max 3 per shop) when rich and seeking jokers/xMult.
                if chosen_action.is_none()
                    && mask.can_reroll
                    && guard.rerolls_this_shop < 3
                    && (snapshot.jokers.len() < snapshot.joker_limit
                        || (snapshot.ante >= 3 && !has_xmult))
                    && (snapshot.dollars - snapshot.reroll_cost) >= 30
                {
                    let act = json!(["Reroll"]);
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 20.0,
                        prob: 0.60,
                        label: format!("Reroll shop (${})", snapshot.reroll_cost),
                    });
                    chosen_action = Some(act);
                }

                // 8. Leave shop.
                if chosen_action.is_none() {
                    let act = json!(["NextRound"]);
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 10.0,
                        prob: 0.90,
                        label: "Leave shop for next blind".to_string(),
                    });
                    chosen_action = Some(act);
                } else {
                    proposals.push(ActionProposal {
                        action: json!(["NextRound"]),
                        score: 5.0,
                        prob: 0.15,
                        label: "Leave shop".to_string(),
                    });
                }

                (chosen_action, "heuristic-shop")
            }
            PhaseKind::PackOpening => {
                let best_choice = mask.pickable_pack_choices.iter().max_by_key(|c| {
                    snapshot.pack_cards.get(c.index).map_or(0, |item| {
                        if item.set == "Joker" {
                            50 + shop_joker_priority(item, snapshot)
                        } else if item.set == "Planet" {
                            45
                        } else if item.set == "Spectral" {
                            30
                        } else if item.set == "Tarot" {
                            25
                        } else {
                            10
                        }
                    })
                });

                if let Some(choice) = best_choice {
                    let act = match &choice.targets {
                        Some(_) => match choose_pack_card_targets(snapshot, mask, choice.index) {
                            Some(t) => json!(["PickPackCard", choice.index, t]),
                            None => json!(["PickPackCard", choice.index, Value::Null]),
                        },
                        None => json!(["PickPackCard", choice.index, Value::Null]),
                    };
                    let item_name = snapshot
                        .pack_cards
                        .get(choice.index)
                        .map_or("card", |c| c.name.as_ref());
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 1.0,
                        prob: 0.90,
                        label: format!("Pick {item_name}"),
                    });
                    (Some(act), "heuristic-pack")
                } else if mask.can_skip_pack {
                    let act = json!(["SkipPack"]);
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 0.5,
                        prob: 1.0,
                        label: "Skip booster pack".to_string(),
                    });
                    (Some(act), "heuristic-pack")
                } else {
                    (None, "heuristic-pack-empty")
                }
            }
            PhaseKind::GameOver => (None, "game-over"),
        };

        ActionDecision {
            schema_version: SCHEMA_VERSION.to_string(),
            mode: OperationMode::Fsd,
            should_execute: false,
            action: chosen,
            proposals,
            expected_score,
            p_win: None,
            latency_ms: 0.0,
            source: source.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;

    fn card(index: usize, base_chips: f64) -> balatro_core::CardView {
        balatro_core::CardView {
            index,
            sort_id: index as u32,
            rank: Some(Cow::Borrowed("Ace")),
            suit: Some(Cow::Borrowed("Spades")),
            enhancement: None,
            edition: None,
            seal: None,
            debuffed: false,
            forced_selection: false,
            base_chips,
        }
    }

    #[test]
    fn choose_hand_targets_ignores_out_of_range_forced_hand_index() {
        let snapshot = StateSnapshot {
            hand: vec![card(0, 10.0), card(1, 30.0), card(2, 20.0)],
            ..StateSnapshot::default()
        };
        let mask = ActionMask {
            forced_hand_indices: vec![99, usize::MAX],
            ..ActionMask::default()
        };
        let targets = choose_hand_targets(&snapshot, &mask, "c_death", "Death", &[0, 1]);
        assert_eq!(targets, vec![0, 1]);
        assert!(targets.iter().all(|&i| i < snapshot.hand.len()));
    }
}
