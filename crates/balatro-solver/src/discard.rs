use std::cell::RefCell;

use balatro_core::PhaseKind;

use crate::types::DiscardFeatureInput;

pub(crate) fn rank_value(rank: Option<&str>) -> u8 {
    match rank {
        Some("2") => 2,
        Some("3") => 3,
        Some("4") => 4,
        Some("5") => 5,
        Some("6") => 6,
        Some("7") => 7,
        Some("8") => 8,
        Some("9") => 9,
        Some("10") => 10,
        Some("Jack") => 11,
        Some("Queen") => 12,
        Some("King") => 13,
        Some("Ace") => 14,
        _ => 0,
    }
}

pub(crate) const HAND_NAMES: [&str; 12] = [
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
];

pub(crate) const FALLBACK_CHIPS: [f64; 12] = [
    160.0, 140.0, 120.0, 100.0, 60.0, 40.0, 35.0, 30.0, 30.0, 20.0, 10.0, 5.0,
];
pub(crate) const FALLBACK_MULT: [f64; 12] = [
    16.0, 14.0, 12.0, 8.0, 7.0, 4.0, 4.0, 4.0, 3.0, 2.0, 2.0, 1.0,
];

pub(crate) fn hand_index_by_name(name: &str) -> Option<usize> {
    HAND_NAMES.iter().position(|&n| n == name)
}

pub(crate) fn rank_idx(rank: Option<&str>) -> Option<usize> {
    let rv = rank_value(rank);
    if rv >= 2 {
        Some((rv - 2) as usize)
    } else {
        None
    }
}

pub(crate) fn suit_idx(suit: Option<&str>) -> Option<usize> {
    match suit {
        Some("Hearts") => Some(0),
        Some("Diamonds") => Some(1),
        Some("Clubs") => Some(2),
        Some("Spades") => Some(3),
        _ => None,
    }
}

pub(crate) fn comb(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut out = 1.0f64;
    for i in 0..k {
        out *= (n - i) as f64 / (i + 1) as f64;
    }
    out
}

const STRAIGHT_WINDOWS: [[usize; 5]; 10] = [
    [0, 1, 2, 3, 4],
    [1, 2, 3, 4, 5],
    [2, 3, 4, 5, 6],
    [3, 4, 5, 6, 7],
    [4, 5, 6, 7, 8],
    [5, 6, 7, 8, 9],
    [6, 7, 8, 9, 10],
    [7, 8, 9, 10, 11],
    [8, 9, 10, 11, 12],
    [12, 0, 1, 2, 3],
];

pub(crate) fn straight_probability(
    kept_present: &[bool; 13],
    rem_ranks: &[u32; 13],
    pool: usize,
    draws: usize,
) -> f64 {
    let denom = comb(pool, draws);
    if denom <= 0.0 {
        return 0.0;
    }
    let mut fail = 1.0f64;
    for window in STRAIGHT_WINDOWS {
        let mut missing = [0usize; 5];
        let mut m = 0usize;
        for &rk in &window {
            if !kept_present[rk] {
                missing[m] = rk;
                m += 1;
            }
        }
        let p = if m == 0 {
            1.0
        } else if m > draws || missing[..m].iter().any(|&rk| rem_ranks[rk] == 0) {
            0.0
        } else {
            let mut sum = 0.0f64;
            for mask in 0usize..(1usize << m) {
                let mut removed = 0usize;
                let mut bits = 0u32;
                for (i, &rk) in missing[..m].iter().enumerate() {
                    if (mask >> i) & 1 == 1 {
                        removed += rem_ranks[rk] as usize;
                        bits += 1;
                    }
                }
                if removed > pool {
                    continue;
                }
                let term = comb(pool - removed, draws) / denom;
                if bits.is_multiple_of(2) {
                    sum += term;
                } else {
                    sum -= term;
                }
            }
            sum.clamp(0.0, 1.0)
        };
        fail *= 1.0 - p;
        if fail <= 0.0 {
            return 1.0;
        }
    }
    (1.0 - fail).clamp(0.0, 1.0)
}

pub(crate) fn flush_probability(
    kept_suits: &[usize; 4],
    rem_suits: &[u32; 4],
    pool: usize,
    draws: usize,
) -> f64 {
    if kept_suits.iter().any(|&c| c >= 5) {
        return 1.0;
    }
    let denom = comb(pool, draws);
    if denom <= 0.0 {
        return 0.0;
    }
    // Exact multivariate hypergeometric: enumerate per-suit draw allocations (draws <= 5).
    let mut rem = [0usize; 5];
    let mut sum_known = 0usize;
    for s in 0..4 {
        rem[s] = rem_suits[s] as usize;
        sum_known += rem[s];
    }
    rem[4] = pool.saturating_sub(sum_known);
    fn rec(
        suit: usize,
        remaining_draws: usize,
        weight: f64,
        reached: bool,
        kept_suits: &[usize; 4],
        rem: &[usize; 5],
        success: &mut f64,
    ) {
        if suit == 5 {
            if remaining_draws == 0 && reached {
                *success += weight;
            }
            return;
        }
        let r = rem[suit];
        let max_x = r.min(remaining_draws);
        for x in 0..=max_x {
            let next_reached = reached || (suit < 4 && kept_suits[suit] + x >= 5);
            rec(
                suit + 1,
                remaining_draws - x,
                weight * comb(r, x),
                next_reached,
                kept_suits,
                rem,
                success,
            );
        }
    }
    let mut success = 0.0f64;
    rec(0, draws, 1.0, false, kept_suits, &rem, &mut success);
    (success / denom).clamp(0.0, 1.0)
}

pub(crate) fn pack_histogram(c1: u32, c2: u32, c3: u32, c4: u32, c5: u32) -> u32 {
    c1 | (c2 << 4) | (c3 << 8) | (c4 << 12) | (c5 << 16)
}

pub(crate) fn unpack_histogram(key: u32) -> (u32, u32, u32, u32, u32) {
    (
        key & 0xf,
        (key >> 4) & 0xf,
        (key >> 8) & 0xf,
        (key >> 12) & 0xf,
        (key >> 16) & 0xf,
    )
}

/// Probability mass over rank-multiplicity categories:
/// `[High Card, Pair, Two Pair, Three of a Kind, Full House, Four of a Kind, Five of a Kind]`.
/// Handles decks with more than four copies of a rank (Erratic Deck, generated cards).
#[derive(Default)]
struct RankCategoryScratch {
    layers: Vec<Vec<(u32, f64)>>,
    next_layers: Vec<Vec<(u32, f64)>>,
}

thread_local! {
    static RANK_CATEGORY_SCRATCH: RefCell<RankCategoryScratch> =
        RefCell::new(RankCategoryScratch::default());
}

pub(crate) fn rank_category_distribution(
    kept_rank_counts: &[u8; 13],
    _kept_ranked_cards: usize,
    rem_ranks: &[u32; 13],
    draws: usize,
) -> [f64; 7] {
    RANK_CATEGORY_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let RankCategoryScratch {
            layers,
            next_layers,
        } = &mut *scratch;
        layers.resize_with(draws + 1, Vec::new);
        next_layers.resize_with(draws + 1, Vec::new);
        for layer in layers.iter_mut() {
            layer.clear();
        }
        for layer in next_layers.iter_mut() {
            layer.clear();
        }
        layers[0].push((0u32, 1.0f64));
        for rk in 0..13 {
            let k = kept_rank_counts[rk] as usize;
            let rem = rem_ranks[rk] as usize;
            for layer in next_layers.iter_mut() {
                layer.clear();
            }
            for used in 0..=draws {
                if layers[used].is_empty() {
                    continue;
                }
                let max_x = rem.min(draws - used);
                let mut draw_weights = [0.0f64; 6];
                for (x, dw) in draw_weights.iter_mut().enumerate().take(max_x + 1) {
                    *dw = comb(rem, x);
                }
                for &(key, weight) in &layers[used] {
                    let (c1, c2, c3, c4, c5) = unpack_histogram(key);
                    for (x, &draw_weight) in draw_weights.iter().enumerate().take(max_x + 1) {
                        if draw_weight <= 0.0 {
                            continue;
                        }
                        let total = k + x;
                        let (mut n1, mut n2, mut n3, mut n4, mut n5) = (c1, c2, c3, c4, c5);
                        match total {
                            0 => {}
                            1 => n1 += 1,
                            2 => n2 += 1,
                            3 => n3 += 1,
                            4 => n4 += 1,
                            _ => n5 += 1,
                        }
                        next_layers[used + x]
                            .push((pack_histogram(n1, n2, n3, n4, n5), weight * draw_weight));
                    }
                }
            }
            for layer in next_layers.iter_mut() {
                layer.sort_unstable_by_key(|&(key, _)| key);
            }
            std::mem::swap(layers, next_layers);
            for layer in layers.iter_mut().take(draws + 1) {
                if layer.is_empty() {
                    continue;
                }
                let mut i = 0usize;
                let mut write = 0usize;
                while i < layer.len() {
                    let key = layer[i].0;
                    let mut sum = 0.0f64;
                    while i < layer.len() && layer[i].0 == key {
                        sum += layer[i].1;
                        i += 1;
                    }
                    layer[write] = (key, sum);
                    write += 1;
                }
                layer.truncate(write);
            }
        }
        let mut out = [0.0f64; 7];
        let mut total = 0.0f64;
        for &(key, weight) in &layers[draws] {
            let (c1, c2, c3, c4, c5) = unpack_histogram(key);
            let _ = (c1, c2, c3, c4);
            let slot = if c5 > 0 {
                6 // Five of a Kind
            } else if c4 > 0 {
                5 // Four of a Kind
            } else if c3 > 0 && (c2 > 0 || c3 >= 2) {
                4 // Full House
            } else if c3 > 0 {
                3 // Three of a Kind
            } else if c2 >= 2 {
                2 // Two Pair
            } else if c2 == 1 {
                1 // Pair
            } else {
                0 // High Card
            };
            out[slot] += weight;
            total += weight;
        }
        if total > 0.0 {
            for p in &mut out {
                *p /= total;
            }
        } else {
            out[0] = 1.0;
        }
        out
    })
}

pub(crate) fn kept_has_straight_flush(kept_by_suit: &[[bool; 13]; 4]) -> bool {
    kept_by_suit.iter().any(|suit_row| {
        STRAIGHT_WINDOWS
            .iter()
            .any(|window| window.iter().all(|&rk| suit_row[rk]))
    })
}

/// Estimate `(best_discard_ev, discard_upgrade_prob)` for a legal discard picks set.
///
/// Returns `(0.0, 0.0)` when the snapshot is not `SelectingHand`, a discard is not
/// available, or `discard_picks` is empty. `best_discard_ev` is the raw expected
/// next-turn best play score (normalized by `blind_chips` at encoding time), and
/// `discard_upgrade_prob` is the probability a post-discard playable hand strictly
/// exceeds `expected_score`.
pub fn estimate_discard_features(input: &DiscardFeatureInput<'_>) -> (f64, f64) {
    let snapshot = input.snapshot;
    if snapshot.phase != PhaseKind::SelectingHand
        || snapshot.discards_left == 0
        || snapshot.hand.is_empty()
        || input.discard_picks.is_empty()
    {
        return (0.0, 0.0);
    }

    let hand_len = snapshot.hand.len();
    let mut is_discarded_arr = [false; 16];
    let mut is_discarded_vec = Vec::new();
    let is_discarded: &mut [bool] = if hand_len <= 16 {
        &mut is_discarded_arr[..hand_len]
    } else {
        is_discarded_vec.resize(hand_len, false);
        &mut is_discarded_vec
    };
    let mut discarded_count = 0usize;
    for &idx in input.discard_picks {
        if idx < hand_len && !is_discarded[idx] {
            is_discarded[idx] = true;
            discarded_count += 1;
        }
    }
    if discarded_count == 0 {
        return (0.0, 0.0);
    }

    let mut kept_rank_counts = [0u8; 13];
    let mut kept_suits = [0usize; 4];
    let mut kept_present = [false; 13];
    let mut kept_by_suit = [[false; 13]; 4];
    let mut kept_ranked_cards = 0usize;
    for (idx, card) in snapshot.hand.iter().enumerate() {
        if is_discarded[idx] {
            continue;
        }
        if let Some(rk) = rank_idx(card.rank.as_deref()) {
            kept_rank_counts[rk] = kept_rank_counts[rk].saturating_add(1);
            kept_present[rk] = true;
            kept_ranked_cards += 1;
            if let Some(s) = suit_idx(card.suit.as_deref()) {
                kept_by_suit[s][rk] = true;
            }
        }
        if let Some(s) = suit_idx(card.suit.as_deref()) {
            kept_suits[s] += 1;
        }
    }

    // Rank/suit base values (prefer snapshot's public poker_hands levels).
    let mut chips = FALLBACK_CHIPS;
    let mut mult = FALLBACK_MULT;
    if !snapshot.poker_hands.is_empty() {
        for (h_idx, slot) in chips.iter_mut().enumerate() {
            if let Some(ph) = snapshot.poker_hands.get(h_idx)
                && ph.chips > 0.0
                && ph.mult > 0.0
            {
                *slot = ph.chips;
                mult[h_idx] = ph.mult;
            }
        }
    }
    let base_scores: [f64; 12] = std::array::from_fn(|h| chips[h] * mult[h]);
    let scale = if input.expected_score > 0.0 {
        let cur_base = hand_index_by_name(input.current_hand_type)
            .map(|h| base_scores[h])
            .filter(|&v| v > 0.0)
            .unwrap_or(0.0);
        if cur_base > 0.0 {
            (input.expected_score / cur_base).clamp(0.01, 100.0)
        } else {
            1.0
        }
    } else {
        1.0
    };

    let mut scores = [0.0f64; 12];
    for h in 0..12 {
        scores[h] = (base_scores[h] * scale).max(0.0);
    }

    // Boss restrictions (public snapshot fields only).
    let active_blind = snapshot.blind.as_ref().filter(|b| !b.disabled);
    let blind_key = active_blind.and_then(|b| b.key.as_deref());
    if blind_key == Some("bl_eye") {
        for (h, score) in scores.iter_mut().enumerate() {
            if snapshot.round_played_hands.get(h).copied().unwrap_or(false) {
                *score = 0.0;
            }
        }
    } else if blind_key == Some("bl_mouth") {
        let locked_from_blind = active_blind
            .and_then(|b| b.mouth_hand.as_deref())
            .and_then(|name| HAND_NAMES.iter().position(|n| *n == name));
        let locked = locked_from_blind.or_else(|| {
            (0..12).find(|&h| snapshot.round_played_hands.get(h).copied().unwrap_or(false))
        });
        if let Some(locked_hand) = locked {
            for (h, score) in scores.iter_mut().enumerate() {
                if h != locked_hand {
                    *score = 0.0;
                }
            }
        }
    }

    // Draw distribution from the public remaining rank/suit counts.
    let pool = snapshot.deck_remaining;
    let draws = discarded_count.min(pool);
    let rem_ranks: [u32; 13] =
        std::array::from_fn(|i| snapshot.deck_summary.remaining_rank_counts[i] as u32);
    let rem_suits: [u32; 4] =
        std::array::from_fn(|i| snapshot.deck_summary.remaining_suit_counts[i] as u32);
    let rem_ranks = &rem_ranks;
    let rem_suits = &rem_suits;

    let p_rank = rank_category_distribution(&kept_rank_counts, kept_ranked_cards, rem_ranks, draws);
    let p_straight = if draws > 0 || kept_ranked_cards >= 5 {
        straight_probability(&kept_present, rem_ranks, pool, draws)
    } else {
        0.0
    };
    let p_flush = if kept_suits.iter().any(|&c| c >= 5) || draws > 0 {
        flush_probability(&kept_suits, rem_suits, pool, draws)
    } else {
        0.0
    };
    let p_sf = if kept_has_straight_flush(&kept_by_suit) {
        1.0
    } else if draws > 0 {
        (p_straight * p_flush * 0.2).min(p_straight).min(p_flush)
    } else {
        0.0
    };

    // Combine rank-multiplicity distribution with straight/flush promotions.
    let p_promote = (1.0 - (1.0 - p_straight) * (1.0 - p_flush)).clamp(0.0, 1.0);
    let q_sf = p_sf.min(p_promote);
    let mut q_straight = (p_straight - p_sf).max(0.0);
    let mut q_flush = (p_flush - p_sf).max(0.0);
    let q_sum = q_sf + q_straight + q_flush;
    if q_sum > p_promote && q_sum > 0.0 {
        let factor = p_promote / q_sum;
        q_straight *= factor;
        q_flush *= factor;
    }
    let q_other = (p_promote - q_sf - q_straight - q_flush).max(0.0);

    const RANK_SLOTS: [usize; 7] = [11, 10, 9, 8, 5, 4, 2];
    let low_slots = [11usize, 10, 9, 8];
    let mut probs = [0.0f64; 12];
    for (i, &slot) in RANK_SLOTS.iter().enumerate() {
        let p = p_rank[i];
        if p <= 0.0 {
            continue;
        }
        let mut consumed = 0.0f64;
        if scores[3] > scores[slot] && scores[3] > 0.0 && q_sf > 0.0 {
            probs[3] += p * q_sf;
            consumed += q_sf;
        }
        // Suit-constrained full-rank hands: Flush House (slot 1) from Full House (slot 5),
        // and Flush Five (slot 0) from Five of a Kind (slot 2).
        if slot == 5 && scores[1] > scores[5] && scores[1] > 0.0 && q_flush > 0.0 {
            probs[1] += p * q_flush;
            consumed += q_flush;
        }
        if slot == 2 && scores[0] > scores[2] && scores[0] > 0.0 && q_flush > 0.0 {
            probs[0] += p * q_flush;
            consumed += q_flush;
        }
        if low_slots.contains(&slot) {
            if scores[7] > scores[slot] && scores[7] > 0.0 && q_straight > 0.0 {
                probs[7] += p * q_straight;
                consumed += q_straight;
            }
            if scores[6] > scores[slot] && scores[6] > 0.0 && q_flush > 0.0 {
                probs[6] += p * q_flush;
                consumed += q_flush;
            }
            if q_other > 0.0 {
                let alt = if scores[6] > scores[7] { 6 } else { 7 };
                if scores[alt] > scores[slot] && scores[alt] > 0.0 {
                    probs[alt] += p * q_other;
                    consumed += q_other;
                }
            }
        }
        probs[slot] += p * (1.0 - consumed).max(0.0);
    }

    let best_discard_ev: f64 = (0..12).map(|h| probs[h] * scores[h]).sum();
    // Strictly-exceeds comparison with float noise guard so a same-type hand whose
    // score is equal to `expected_score` by construction is not counted as an upgrade.
    let upgrade_threshold = input.expected_score + 1e-6 * input.expected_score.abs().max(1.0);
    let mut upgrade_prob: f64 = (0..12)
        .filter(|&h| scores[h] > upgrade_threshold)
        .map(|h| probs[h])
        .sum();
    upgrade_prob = upgrade_prob.clamp(0.0, 1.0);
    if draws == 0 {
        upgrade_prob = 0.0;
    }
    (best_discard_ev.max(0.0), upgrade_prob)
}
