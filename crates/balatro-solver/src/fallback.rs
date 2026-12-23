use std::collections::BTreeMap;

use balatro_core::{CardView, PhaseKind, StateSnapshot};

use crate::combat::candidate_subsets;
use crate::discard::rank_value;
use crate::types::CombatSolution;

pub(crate) fn eval_snapshot_subset(cards: &[&CardView]) -> (f64, &'static str) {
    let mut rank_counts: BTreeMap<u8, usize> = BTreeMap::new();
    let mut suit_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut ranks: Vec<u8> = Vec::new();
    let mut card_chips = 0.0;

    for c in cards {
        if !c.debuffed {
            card_chips += c.base_chips;
        }
        if c.enhancement.as_deref() == Some("m_stone") {
            continue;
        }
        let rv = rank_value(c.rank.as_deref());
        if rv > 0 {
            *rank_counts.entry(rv).or_insert(0) += 1;
            ranks.push(rv);
        }
        if let Some(s) = c.suit.as_deref() {
            *suit_counts.entry(s).or_insert(0) += 1;
        }
    }

    let mut counts: Vec<usize> = rank_counts.values().copied().collect();
    counts.sort_unstable_by(|a, b| b.cmp(a));
    let is_flush = cards.len() == 5 && suit_counts.values().any(|&v| v == 5);

    ranks.sort_unstable();
    ranks.dedup();
    let is_straight = cards.len() == 5
        && ranks.len() == 5
        && (ranks[4] - ranks[0] == 4 || ranks == [2, 3, 4, 5, 14]);

    let (hand_name, base_chips, base_mult) = if is_flush && is_straight {
        ("Straight Flush", 100.0, 8.0)
    } else if counts.first() == Some(&4) {
        ("Four of a Kind", 60.0, 7.0)
    } else if counts.first() == Some(&3) && counts.get(1) == Some(&2) {
        ("Full House", 40.0, 4.0)
    } else if is_flush {
        ("Flush", 35.0, 4.0)
    } else if is_straight {
        ("Straight", 30.0, 4.0)
    } else if counts.first() == Some(&3) {
        ("Three of a Kind", 30.0, 3.0)
    } else if counts.first() == Some(&2) && counts.get(1) == Some(&2) {
        ("Two Pair", 20.0, 2.0)
    } else if counts.first() == Some(&2) {
        ("Pair", 10.0, 2.0)
    } else {
        ("High Card", 5.0, 1.0)
    };

    ((base_chips + card_chips) * base_mult, hand_name)
}

pub fn solve_from_snapshot(snapshot: &StateSnapshot) -> Option<CombatSolution> {
    if snapshot.phase != PhaseKind::SelectingHand || snapshot.hand.is_empty() {
        return None;
    }
    let blind = snapshot.blind.as_ref().filter(|b| !b.disabled);
    let is_eye = blind.is_some_and(|b| {
        b.key.as_deref() == Some(jackdaw_data::blinds::BL_EYE.key()) || b.name == "The Eye"
    });
    let eye_forbidden = |name: &str| -> bool {
        let idx = crate::discard::HAND_NAMES.iter().position(|n| *n == name);
        let Some(idx) = idx else { return false };
        snapshot
            .round_played_hands
            .get(idx)
            .copied()
            .unwrap_or(false)
            || blind.is_some_and(|b| b.eye_hands.iter().any(|h| h == name))
    };
    let mouth_locked: Option<String> = blind.and_then(|b| {
        b.mouth_hand.clone().or_else(|| {
            snapshot
                .round_played_hands
                .iter()
                .enumerate()
                .find_map(|(idx, &played)| {
                    if played {
                        crate::discard::HAND_NAMES
                            .get(idx)
                            .map(|n| (*n).to_string())
                    } else {
                        None
                    }
                })
        })
    });
    let forced: Vec<usize> = snapshot
        .hand
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.forced_selection.then_some(i))
        .collect();
    let pool: Vec<usize> = (0..snapshot.hand.len()).collect();
    let subsets = candidate_subsets(&pool, &forced, 5);
    let mut scored: Vec<(Vec<usize>, f64, String)> = subsets
        .into_iter()
        .filter_map(|sub| {
            let cards: Vec<&CardView> = sub.as_slice().iter().map(|&i| &snapshot.hand[i]).collect();
            let (score, name) = eval_snapshot_subset(&cards);
            if is_eye && eye_forbidden(name) {
                return None;
            }
            if let Some(locked) = mouth_locked.as_deref()
                && name != locked
            {
                return None;
            }
            Some((sub.to_vec(), score, name.to_string()))
        })
        .collect();
    if scored.is_empty() {
        return None;
    }

    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.len().cmp(&b.0.len()))
    });

    let best = scored.first()?.clone();
    let clears_blind =
        (snapshot.chips + best.1) >= snapshot.blind_chips && snapshot.blind_chips > 0.0;
    Some(CombatSolution {
        play_indices: best.0,
        joker_swaps: Vec::new(),
        expected_score: best.1,
        hand_type: best.2,
        clears_blind,
        top_hands: scored.into_iter().take(3).collect(),
        best_discard_ev: 0.0,
        discard_upgrade_prob: 0.0,
        best_chips: 0.0,
        best_mult: 0.0,
    })
}
