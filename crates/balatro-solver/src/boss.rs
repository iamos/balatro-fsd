use balatro_core::StateSnapshot;
use balatro_core::encoder::BossImpactHint;
use balatro_core::physics_summary::BossImpactDetail;

use crate::discard::{FALLBACK_CHIPS, FALLBACK_MULT, HAND_NAMES, comb};

pub(crate) struct JokerAggregate {
    chips: f64,
    mult: f64,
    x_mult: f64,
    count: usize,
}

pub(crate) fn joker_aggregate(snapshot: &StateSnapshot) -> JokerAggregate {
    joker_aggregate_with_rounds(snapshot, None)
}

pub(crate) fn joker_aggregate_with_rounds(
    snapshot: &StateSnapshot,
    rounds_until_boss: Option<u32>,
) -> JokerAggregate {
    joker_aggregate_internal(snapshot, rounds_until_boss, false)
}

fn joker_aggregate_including_debuffed(snapshot: &StateSnapshot) -> JokerAggregate {
    joker_aggregate_internal(snapshot, None, true)
}

fn joker_aggregate_internal(
    snapshot: &StateSnapshot,
    rounds_until_boss: Option<u32>,
    include_debuffed: bool,
) -> JokerAggregate {
    let mut chips = 0.0f64;
    let mut mult = 0.0f64;
    let mut x_mult = 1.0f64;
    let mut count = 0usize;
    for joker in &snapshot.jokers {
        if !include_debuffed && joker.debuffed {
            continue;
        }
        // An already-spent Perishable contributes nothing even when ignoring a live boss debuff.
        if joker.perishable && joker.perish_tally <= 0.0 {
            continue;
        }
        // A Perishable sticker with tally <= rounds until the boss will already be spent
        // (debuffed) when the boss is fought, so it contributes 0 to the boss estimate.
        if rounds_until_boss
            .is_some_and(|rounds| joker.perishable && joker.perish_tally <= rounds as f64)
        {
            continue;
        }
        chips += joker.chips_val.max(0.0);
        mult += joker.mult_val.max(0.0);
        let x = if joker.x_mult_val > 0.0 {
            joker.x_mult_val
        } else {
            1.0
        };
        x_mult = (x_mult * x).min(1.0e6);
        count += 1;
    }
    JokerAggregate {
        chips,
        mult,
        x_mult,
        count,
    }
}

pub(crate) fn rounds_until_boss(snapshot: &StateSnapshot) -> u32 {
    let slot = snapshot
        .blind_on_deck
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            snapshot
                .blind
                .as_ref()
                .and_then(|b| b.slot.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        });
    match slot {
        Some("Small") => 2,
        Some("Big") => 1,
        Some("Boss") => 0,
        _ => 0,
    }
}

pub(crate) fn average_card_chips(snapshot: &StateSnapshot) -> f64 {
    let counts = snapshot.deck_summary.full_deck_rank_counts;
    let mut total = 0.0f64;
    let mut cards = 0.0f64;
    for (i, &count) in counts.iter().enumerate() {
        let chips = if i == 12 {
            11.0
        } else if i >= 9 {
            10.0
        } else {
            (i + 2) as f64
        };
        total += chips * count as f64;
        cards += count as f64;
    }
    if cards > 0.0 { total / cards } else { 6.0 }
}

pub(crate) fn hand_stats(snapshot: &StateSnapshot, h_idx: usize) -> (f64, f64, u32) {
    if let Some(ph) = snapshot.poker_hands.get(h_idx)
        && ph.chips > 0.0
        && ph.mult > 0.0
    {
        return (ph.chips, ph.mult, ph.level.max(1));
    }
    (FALLBACK_CHIPS[h_idx], FALLBACK_MULT[h_idx], 1)
}

pub(crate) fn hand_prev_level_stats(h_idx: usize, level: u32, chips: f64, mult: f64) -> (f64, f64) {
    if level <= 1 {
        return (chips, mult);
    }
    let name = HAND_NAMES[h_idx];
    if let Some(base) = jackdaw_data::HANDS.iter().find(|h| h.name == name) {
        let increments = (level - 2) as f64;
        return (
            (base.s_chips + base.l_chips * increments).max(0.0),
            (base.s_mult + base.l_mult * increments).max(0.0),
        );
    }
    (chips, mult)
}

pub(crate) fn is_plasma_deck(snapshot: &StateSnapshot) -> bool {
    snapshot.back == "b_plasma" || snapshot.back.eq_ignore_ascii_case("Plasma Deck")
}

/// Extra hands Burglar (including Blueprint/Brainstorm copies) will add at `setting_blind`.
fn expected_burglar_bonus(snapshot: &StateSnapshot) -> f64 {
    let burglar = jackdaw_data::centers::J_BURGLAR;
    let extra = burglar.get().config_num("extra").unwrap_or(0.0);
    if extra <= 0.0 {
        return 0.0;
    }
    let jokers = &snapshot.jokers;
    if jokers.is_empty() {
        return 0.0;
    }
    let burglar_key = burglar.key();
    let blueprint_key = jackdaw_data::centers::J_BLUEPRINT.key();
    let brainstorm_key = jackdaw_data::centers::J_BRAINSTORM.key();
    fn copies_key(
        jokers: &[balatro_core::JokerView],
        idx: usize,
        target: &str,
        blueprint_key: &str,
        brainstorm_key: &str,
        depth: usize,
    ) -> bool {
        if depth > jokers.len() {
            return false;
        }
        let Some(j) = jokers.get(idx) else {
            return false;
        };
        if j.debuffed {
            return false;
        }
        if j.key == target {
            return true;
        }
        if j.key == blueprint_key {
            copies_key(
                jokers,
                idx + 1,
                target,
                blueprint_key,
                brainstorm_key,
                depth + 1,
            )
        } else if j.key == brainstorm_key && !jokers.is_empty() {
            copies_key(jokers, 0, target, blueprint_key, brainstorm_key, depth + 1)
        } else {
            false
        }
    }
    let mut bonus = 0.0;
    for idx in 0..jokers.len() {
        if copies_key(jokers, idx, burglar_key, blueprint_key, brainstorm_key, 0) {
            bonus += extra;
        }
    }
    bonus
}

pub(crate) fn plasma_balanced_score(chips: f64, mult: f64) -> f64 {
    let avg = ((chips + mult) / 2.0).floor();
    let score = avg * avg;
    if score.is_finite() {
        score.max(0.0)
    } else {
        0.0
    }
}

pub(crate) fn hand_score_proxy_with_avg(
    snapshot: &StateSnapshot,
    jokers: &JokerAggregate,
    chips: f64,
    mult: f64,
    card_loss: f64,
    avg: f64,
) -> f64 {
    let card_chips = 5.0 * avg * (1.0 - card_loss.clamp(0.0, 1.0));
    let total_chips = (chips + card_chips + jokers.chips).max(0.0);
    let total_mult = (mult + jokers.mult).max(0.0);
    let score = if is_plasma_deck(snapshot) {
        // Plasma Deck final scoring step: balance chips/mult via floor average before scoring.
        plasma_balanced_score(total_chips, total_mult * jokers.x_mult)
    } else {
        total_chips * total_mult * jokers.x_mult
    };
    if score.is_finite() {
        score.max(0.0)
    } else {
        0.0
    }
}

#[allow(dead_code)]
pub(crate) fn hand_score_proxy(
    snapshot: &StateSnapshot,
    jokers: &JokerAggregate,
    chips: f64,
    mult: f64,
    card_loss: f64,
) -> f64 {
    hand_score_proxy_with_avg(
        snapshot,
        jokers,
        chips,
        mult,
        card_loss,
        average_card_chips(snapshot),
    )
}

#[allow(dead_code)]
pub(crate) fn best_unrestricted_score(snapshot: &StateSnapshot, jokers: &JokerAggregate) -> f64 {
    best_unrestricted_score_with_hand_avg(snapshot, jokers, None, average_card_chips(snapshot))
}

fn best_unrestricted_score_with_hand_avg(
    snapshot: &StateSnapshot,
    jokers: &JokerAggregate,
    hand_idx: Option<usize>,
    avg: f64,
) -> f64 {
    if let Some(h) = hand_idx {
        let (chips, mult, _level) = hand_stats(snapshot, h);
        return hand_score_proxy_with_avg(snapshot, jokers, chips, mult, 0.0, avg);
    }
    let mut best = 0.0f64;
    for h in 0..12 {
        let (chips, mult, _level) = hand_stats(snapshot, h);
        best = best.max(hand_score_proxy_with_avg(
            snapshot, jokers, chips, mult, 0.0, avg,
        ));
    }
    best
}

/// Best playable poker-hand category from the public hand cards (when present), so
/// boss-rule proxies use the hand actually held instead of assuming the strongest category.
fn actual_hand_index(snapshot: &StateSnapshot) -> Option<usize> {
    if snapshot.hand.is_empty() {
        return None;
    }
    let mut forced = Vec::new();
    for (i, c) in snapshot.hand.iter().enumerate() {
        if c.forced_selection {
            forced.push(i);
        }
    }
    let mut pool = [0usize; 16];
    let pool_vec: Vec<usize>;
    let pool_slice: &[usize] = if snapshot.hand.len() <= 16 {
        for (i, slot) in pool[..snapshot.hand.len()].iter_mut().enumerate() {
            *slot = i;
        }
        &pool[..snapshot.hand.len()]
    } else {
        pool_vec = (0..snapshot.hand.len()).collect();
        &pool_vec
    };
    let mut optional = Vec::new();
    let mut subsets = Vec::new();
    crate::combat::candidate_subsets_into(pool_slice, &forced, 5, &mut optional, &mut subsets);
    let mut best: Option<(f64, usize)> = None;
    let first_card = &snapshot.hand[0];
    let mut cards_arr = [first_card; 5];
    for sub in subsets {
        let sl = sub.as_slice();
        if sl.len() > 5 {
            continue;
        }
        for (k, &i) in sl.iter().enumerate() {
            cards_arr[k] = &snapshot.hand[i];
        }
        let cards = &cards_arr[..sl.len()];
        let (_vanilla_score, name) = crate::fallback::eval_snapshot_subset(cards);
        let Some(idx) = HAND_NAMES.iter().position(|n| *n == name) else {
            continue;
        };
        let (base_chips, base_mult, _level) = hand_stats(snapshot, idx);
        let card_chips: f64 = cards
            .iter()
            .filter(|c| !c.debuffed)
            .map(|c| c.base_chips)
            .sum();
        // Rank achievable categories by their base hand value (do not let kickers inflate
        // a lesser category); use scoring-card chips only as a same-category tie-break.
        let score = base_chips * base_mult + card_chips * 1e-6;
        if best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, idx));
        }
    }
    best.map(|(_, idx)| idx)
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum CardDebuff {
    Suit(usize),
    Face,
    AllCards,
}

pub(crate) fn played_card_loss_fraction(
    snapshot: &StateSnapshot,
    h_idx: usize,
    debuff: CardDebuff,
) -> f64 {
    let counts = snapshot.deck_summary.suit_counts;
    let count_total: usize = counts.iter().sum();
    let denom = if snapshot.deck_total > 0 {
        snapshot.deck_total as f64
    } else {
        count_total.max(1) as f64
    };
    match debuff {
        CardDebuff::Suit(suit) => {
            let p_suit = (counts.get(suit).copied().unwrap_or(0) as f64 / denom).clamp(0.0, 1.0);
            // Flush-family hands (Flush Five / Flush House / Straight Flush / Flush) use one
            // suit for all five cards; weight by the share of 5-card suit combos instead.
            if matches!(h_idx, 0 | 1 | 3 | 6) {
                let combos = counts.map(|c| comb(c, 5));
                let total: f64 = combos.iter().sum();
                if total > 0.0 {
                    (combos[suit] / total).clamp(0.0, 1.0)
                } else {
                    p_suit
                }
            } else {
                p_suit
            }
        }
        CardDebuff::Face => (snapshot.deck_summary.face_cards as f64 / denom).clamp(0.0, 1.0),
        CardDebuff::AllCards => 1.0,
    }
}

#[allow(dead_code)]
pub(crate) fn best_score_with_card_debuff(
    snapshot: &StateSnapshot,
    jokers: &JokerAggregate,
    debuff: CardDebuff,
) -> f64 {
    best_score_with_card_debuff_avg(snapshot, jokers, debuff, average_card_chips(snapshot))
}

fn best_score_with_card_debuff_avg(
    snapshot: &StateSnapshot,
    jokers: &JokerAggregate,
    debuff: CardDebuff,
    avg: f64,
) -> f64 {
    let mut best = 0.0f64;
    for h in 0..12 {
        let (chips, mult, _level) = hand_stats(snapshot, h);
        let loss = played_card_loss_fraction(snapshot, h, debuff);
        best = best.max(hand_score_proxy_with_avg(
            snapshot, jokers, chips, mult, loss, avg,
        ));
    }
    best
}

#[allow(dead_code)]
pub(crate) fn best_flint_score(snapshot: &StateSnapshot, jokers: &JokerAggregate) -> f64 {
    best_flint_score_with_hand_avg(snapshot, jokers, None, average_card_chips(snapshot))
}

fn best_flint_score_with_hand_avg(
    snapshot: &StateSnapshot,
    jokers: &JokerAggregate,
    hand_idx: Option<usize>,
    avg: f64,
) -> f64 {
    let (start, end) = match hand_idx {
        Some(h) => (h, h + 1),
        None => (0, 12),
    };
    let mut best = 0.0f64;
    for h in start..end {
        let (chips, mult, _level) = hand_stats(snapshot, h);
        // Engine order (`scoring.rs` evaluate_play -> `blind_modify_hand`): The Flint halves
        // the base hand chips/mult first; played-card chips, held/joker effects and editions
        // are applied afterwards, with Plasma balancing at the final scoring step.
        let flint_chips = (chips * 0.5 + 0.5).floor().max(0.0);
        let flint_mult = (mult * 0.5 + 0.5).floor().max(1.0);
        best = best.max(hand_score_proxy_with_avg(
            snapshot,
            jokers,
            flint_chips,
            flint_mult,
            0.0,
            avg,
        ));
    }
    best
}

#[allow(dead_code)]
pub(crate) fn best_arm_score(snapshot: &StateSnapshot, jokers: &JokerAggregate) -> f64 {
    best_arm_score_avg(snapshot, jokers, average_card_chips(snapshot))
}

fn best_arm_score_avg(snapshot: &StateSnapshot, jokers: &JokerAggregate, avg: f64) -> f64 {
    let mut best = 0.0f64;
    for h in 0..12 {
        let (chips, mult, level) = hand_stats(snapshot, h);
        let (prev_chips, prev_mult) = hand_prev_level_stats(h, level, chips, mult);
        best = best.max(hand_score_proxy_with_avg(
            snapshot, jokers, prev_chips, prev_mult, 0.0, avg,
        ));
    }
    best
}

#[allow(dead_code)]
pub(crate) fn best_eye_score(snapshot: &StateSnapshot, jokers: &JokerAggregate) -> f64 {
    best_eye_score_avg(snapshot, jokers, average_card_chips(snapshot))
}

fn best_eye_score_avg(snapshot: &StateSnapshot, jokers: &JokerAggregate, avg: f64) -> f64 {
    let mut best = 0.0f64;
    for h in 0..12 {
        if snapshot.round_played_hands.get(h).copied().unwrap_or(false) {
            continue;
        }
        let (chips, mult, _level) = hand_stats(snapshot, h);
        best = best.max(hand_score_proxy_with_avg(
            snapshot, jokers, chips, mult, 0.0, avg,
        ));
    }
    best
}

#[allow(dead_code)]
pub(crate) fn best_mouth_score(snapshot: &StateSnapshot, jokers: &JokerAggregate) -> f64 {
    best_mouth_score_avg(snapshot, jokers, average_card_chips(snapshot))
}

fn best_mouth_score_avg(snapshot: &StateSnapshot, jokers: &JokerAggregate, avg: f64) -> f64 {
    let locked_from_blind = snapshot
        .blind
        .as_ref()
        .filter(|b| !b.disabled && (b.key.as_deref() == Some("bl_mouth") || b.name == "The Mouth"))
        .and_then(|b| b.mouth_hand.as_deref())
        .and_then(|name| HAND_NAMES.iter().position(|n| *n == name));
    let locked = locked_from_blind.or_else(|| {
        (0..12).find(|&h| snapshot.round_played_hands.get(h).copied().unwrap_or(false))
    });
    let mut best = 0.0f64;
    for h in 0..12 {
        if let Some(locked_hand) = locked
            && h != locked_hand
        {
            continue;
        }
        let (chips, mult, _level) = hand_stats(snapshot, h);
        best = best.max(hand_score_proxy_with_avg(
            snapshot, jokers, chips, mult, 0.0, avg,
        ));
    }
    best
}

#[allow(dead_code)]
pub(crate) fn best_crimson_heart_score(snapshot: &StateSnapshot, jokers: &JokerAggregate) -> f64 {
    best_crimson_heart_score_with_hand_avg(snapshot, jokers, None, average_card_chips(snapshot))
}

fn best_crimson_heart_score_with_hand_avg(
    snapshot: &StateSnapshot,
    jokers: &JokerAggregate,
    hand_idx: Option<usize>,
    avg: f64,
) -> f64 {
    if jokers.count == 0 {
        return best_unrestricted_score_with_hand_avg(snapshot, jokers, hand_idx, avg);
    }
    let keep = (jokers.count - 1) as f64 / jokers.count as f64;
    let reduced = JokerAggregate {
        chips: jokers.chips * keep,
        mult: jokers.mult * keep,
        x_mult: if jokers.x_mult > 1.0 {
            1.0 + (jokers.x_mult - 1.0) * keep
        } else {
            jokers.x_mult
        },
        count: jokers.count,
    };
    best_unrestricted_score_with_hand_avg(snapshot, &reduced, hand_idx, avg)
}

#[allow(dead_code)]
pub(crate) fn boss_restricted_score(
    snapshot: &StateSnapshot,
    jokers: &JokerAggregate,
    key: &str,
) -> f64 {
    boss_restricted_score_avg(snapshot, jokers, key, average_card_chips(snapshot))
}

fn boss_restricted_score_avg(
    snapshot: &StateSnapshot,
    jokers: &JokerAggregate,
    key: &str,
    avg: f64,
) -> f64 {
    match key {
        "bl_flint" => best_flint_score_with_hand_avg(snapshot, jokers, None, avg),
        "bl_arm" => best_arm_score_avg(snapshot, jokers, avg),
        "bl_eye" => best_eye_score_avg(snapshot, jokers, avg),
        "bl_mouth" => best_mouth_score_avg(snapshot, jokers, avg),
        "bl_club" => best_score_with_card_debuff_avg(snapshot, jokers, CardDebuff::Suit(2), avg),
        "bl_goad" => best_score_with_card_debuff_avg(snapshot, jokers, CardDebuff::Suit(3), avg),
        "bl_window" => best_score_with_card_debuff_avg(snapshot, jokers, CardDebuff::Suit(1), avg),
        "bl_head" => best_score_with_card_debuff_avg(snapshot, jokers, CardDebuff::Suit(0), avg),
        "bl_plant" => best_score_with_card_debuff_avg(snapshot, jokers, CardDebuff::Face, avg),
        "bl_final_leaf" => {
            best_score_with_card_debuff_avg(snapshot, jokers, CardDebuff::AllCards, avg)
        }
        "bl_final_heart" => best_crimson_heart_score_with_hand_avg(snapshot, jokers, None, avg),
        _ => best_unrestricted_score_with_hand_avg(snapshot, jokers, None, avg),
    }
}

pub(crate) fn estimate_upcoming_boss_chips(snapshot: &StateSnapshot, key: &str) -> f64 {
    balatro_core::rules::boss_target_chips(snapshot, snapshot.ante.max(1), Some(key), None)
}

/// Estimate v6 public-state-only boss impact (`boss_score_ratio`, `boss_expected_hands_ratio`).
///
/// The active boss (`blind.is_boss`) takes precedence over `upcoming_boss_key`; a boss key may
/// be inspected from Shop/BlindSelect (where `blind` is `None`) or during combat (including
/// non-boss blinds, where `upcoming_boss_key` names the ante's boss). A disabled active boss
/// neutralizes the score rule (`1.0`) while its reduced public `chips_required` still feeds the
/// expected-hands ratio. Without any public boss key the default `(1.0, 0.0)` sentinel is returned.
pub fn estimate_boss_impact(snapshot: &StateSnapshot) -> BossImpactHint {
    estimate_boss_impact_detail(snapshot).0
}

/// Same computation as [`estimate_boss_impact`], additionally returning the already-computed
/// pure-physics intermediates (no extra simulation/scoring) for the v34 physics summary.
pub fn estimate_boss_impact_detail(snapshot: &StateSnapshot) -> (BossImpactHint, BossImpactDetail) {
    let active_blind = snapshot.blind.as_ref().filter(|b| b.is_boss);
    let upcoming_key = snapshot
        .upcoming_boss_key
        .as_deref()
        .filter(|k| !k.is_empty());
    let (key, active, disabled) = if let Some(blind) = active_blind {
        let key = blind
            .key
            .as_deref()
            .filter(|k| !k.is_empty())
            .or(upcoming_key);
        (key, true, blind.disabled)
    } else {
        (upcoming_key, false, false)
    };
    let Some(key) = key else {
        return (BossImpactHint::default(), BossImpactDetail::default());
    };

    let crimson_active = active && key == "bl_final_heart";
    let jokers = if crimson_active {
        // Denominator must be the normal score without the boss's own live debuff.
        joker_aggregate_including_debuffed(snapshot)
    } else {
        joker_aggregate(snapshot)
    };
    let rounds_until = rounds_until_boss(snapshot);
    let boss_jokers = joker_aggregate_with_rounds(snapshot, Some(rounds_until));
    let hand_idx = if key == "bl_flint" {
        actual_hand_index(snapshot)
    } else {
        None
    };
    let avg = average_card_chips(snapshot);
    let unrestricted = best_unrestricted_score_with_hand_avg(snapshot, &jokers, hand_idx, avg);
    let under_boss = if disabled {
        best_unrestricted_score_with_hand_avg(snapshot, &boss_jokers, hand_idx, avg)
    } else if key == "bl_flint" {
        best_flint_score_with_hand_avg(snapshot, &boss_jokers, hand_idx, avg)
    } else if key == "bl_final_heart" {
        if active && snapshot.jokers.iter().any(|j| j.debuffed) {
            // Active Crimson Heart at decision time: one joker is already visibly debuffed.
            // Score the current known state once; do not apply the random 1/n expectation twice.
            best_unrestricted_score_with_hand_avg(snapshot, &boss_jokers, hand_idx, avg)
        } else {
            // Upcoming/first-hand expectation: exactly one random joker will be debuffed.
            best_crimson_heart_score_with_hand_avg(snapshot, &boss_jokers, hand_idx, avg)
        }
    } else {
        boss_restricted_score_avg(snapshot, &boss_jokers, key, avg)
    };
    let score_ratio = if disabled || unrestricted <= 0.0 {
        1.0
    } else {
        (under_boss / unrestricted).clamp(0.0, 2.0)
    };

    let chips_target = if active {
        let from_blind = active_blind.map_or(0.0, |b| {
            if b.chips_required > 0.0 {
                b.chips_required
            } else {
                snapshot.blind_chips
            }
        });
        if from_blind > 0.0 {
            from_blind
        } else {
            estimate_upcoming_boss_chips(snapshot, key)
        }
    } else {
        estimate_upcoming_boss_chips(snapshot, key)
    };
    let available_hands = if active {
        // Snapshot already reflects The Needle, Burglar, Blueprint/Brainstorm, Black Deck, etc.
        snapshot.hands_left.max(1) as f64
    } else if key == "bl_needle" {
        // Upcoming The Needle will set hands to 1 after resolution; add Burglar copies held now.
        1.0 + expected_burglar_bonus(snapshot)
    } else {
        snapshot.hands_left.max(1) as f64
    };
    let expected_hands_ratio = if under_boss <= 0.0 {
        4.0
    } else if chips_target <= 0.0 {
        0.0
    } else {
        (chips_target / under_boss / available_hands).clamp(0.0, 4.0)
    };
    let detail = BossImpactDetail {
        unrestricted_score: unrestricted,
        under_boss_score: under_boss,
        chips_target,
        available_hands,
        rounds_until_boss: f64::from(rounds_until),
        joker_chips: jokers.chips,
        joker_mult: jokers.mult,
        joker_x_mult: jokers.x_mult,
        joker_count: jokers.count as f64,
    };
    (
        BossImpactHint {
            boss_score_ratio: score_ratio,
            boss_expected_hands_ratio: expected_hands_ratio,
        },
        detail,
    )
}
