//! Fixed-width public-state pure-physics summary (`physics_summary`) for v34 head skip.
//!
//! All values are derived from public state / already-computed pure-physics solver outputs.
//! No hidden RNG/deck order, privileged critic data, or heuristic action values are included.
//! Every slot is a finite `f32` clamped to `[-10, 10]`.

use crate::rules::interest_held;
use crate::schema::StateSnapshot;
use crate::token_encoder::POKER_HAND_NAMES;

pub const PHYSICS_SUMMARY_DIM: usize = 64;

pub mod ps_idx {
    pub const ANY_SUBSET_CLEARS: usize = 0;
    pub const NUM_CLEARING_SUBSETS: usize = 1;
    pub const CLEAR_FRACTION: usize = 2;
    pub const MAX_SUBSET_SCORE_RATIO: usize = 3;
    pub const BEST_SCORE_LOG1P_20: usize = 4;
    pub const BEST_CHIPS_LOG1P_16: usize = 5;
    pub const BEST_MULT_LOG1P_16: usize = 6;
    pub const BEST_HAND_TYPE_11: usize = 7;
    pub const BEST_LEN_5: usize = 8;
    pub const BEST_SCORING_COUNT_5: usize = 9;
    pub const HANDS_LEFT_1: usize = 10;
    pub const DISCARDS_LEFT_0: usize = 11;
    pub const HANDS_LEFT_6: usize = 12;
    pub const DISCARDS_LEFT_6: usize = 13;
    pub const CLEARS_AND_HL1: usize = 14;
    pub const CHIPS_REMAINING_LOG1P_20: usize = 15;
    pub const CLEARS_WITH_CHIPS: usize = 16;

    pub const BOSS_UNRESTRICTED_LOG1P_20: usize = 17;
    pub const BOSS_UNDER_BOSS_LOG1P_20: usize = 18;
    pub const BOSS_CHIPS_TARGET_LOG1P_20: usize = 19;
    pub const BOSS_AVAILABLE_HANDS_6: usize = 20;
    pub const BOSS_ROUNDS_UNTIL_3: usize = 21;
    pub const JOKER_AGG_CHIPS_LOG1P_16: usize = 22;
    pub const JOKER_AGG_MULT_LOG1P_16: usize = 23;
    pub const JOKER_AGG_XMULT_LOG1P_8: usize = 24;
    pub const JOKER_AGG_COUNT_10: usize = 25;
    pub const PROBE_BASE_SCORE_LOG1P_20: usize = 26;
    pub const PROBE_BASE_CHIPS_LOG1P_16: usize = 27;
    pub const PROBE_BASE_MULT_LOG1P_16: usize = 28;
    pub const SHOP_DELTA_SCORE_MIN: usize = 29;
    pub const SHOP_DELTA_SCORE_MAX: usize = 30;
    pub const SHOP_DELTA_SCORE_MEAN: usize = 31;
    pub const SHOP_SELL_REQUIRED: usize = 32;

    pub const ROUND_IDOL_SUIT_VALID: usize = 33;
    pub const ROUND_IDOL_SUIT_ID: usize = 34;
    pub const ROUND_IDOL_RANK_VALID: usize = 35;
    pub const ROUND_IDOL_RANK_ID: usize = 36;
    pub const ROUND_MAIL_RANK_VALID: usize = 37;
    pub const ROUND_MAIL_RANK_ID: usize = 38;
    pub const ROUND_ANCIENT_SUIT_VALID: usize = 39;
    pub const ROUND_ANCIENT_SUIT_ID: usize = 40;
    pub const ROUND_CASTLE_SUIT_VALID: usize = 41;
    pub const ROUND_CASTLE_SUIT_ID: usize = 42;
    pub const BLIND_MOUTH_HAND_VALID: usize = 43;
    pub const BLIND_MOUTH_HAND_ID: usize = 44;
    pub const BLIND_EYE_HANDS_COUNT_12: usize = 45;
    pub const INTEREST_AMOUNT_25: usize = 46;
    pub const RENTAL_RATE_10: usize = 47;
    pub const DOLLARS_100: usize = 48;
    pub const JOKER_SLOTS_FREE_8: usize = 49;
    pub const RENTAL_UPKEEP_10: usize = 50;
    pub const PERISHABLE_EXPIRING_1: usize = 51;
    pub const RENTAL_JOKER_COUNT_5: usize = 52;
    pub const PERISHABLE_JOKER_COUNT_5: usize = 53;
    pub const PERISHABLE_MIN_TALLY_5: usize = 54;
    pub const INTEREST_HELD_10: usize = 55;
    pub const NO_INTEREST_1: usize = 56;
    pub const INTEREST_CAP_100: usize = 57;
    pub const FREE_REROLLS_3: usize = 58;
    pub const REROLL_COST_15: usize = 59;
    pub const SHOP_FREE_1: usize = 60;
    pub const PACK_CHOICES_LEFT_2: usize = 61;
    pub const HAND_SIZE_12: usize = 62;
    pub const CONSUMABLE_SLOTS_FREE_4: usize = 63;
}

/// Canonical field-name table mirrored 1:1 by `PHYSICS_SUMMARY_FIELDS` in Python.
pub const PHYSICS_SUMMARY_FIELD_NAMES: [&str; PHYSICS_SUMMARY_DIM] = [
    "any_subset_clears",
    "num_clearing_subsets",
    "clear_fraction",
    "max_subset_score_ratio",
    "best_score_log1p_20",
    "best_chips_log1p_16",
    "best_mult_log1p_16",
    "best_hand_type_11",
    "best_len_5",
    "best_scoring_count_5",
    "hands_left_1",
    "discards_left_0",
    "hands_left_6",
    "discards_left_6",
    "clears_and_hl1",
    "chips_remaining_log1p_20",
    "clears_with_chips",
    "boss_unrestricted_log1p_20",
    "boss_under_boss_log1p_20",
    "boss_chips_target_log1p_20",
    "boss_available_hands_6",
    "boss_rounds_until_3",
    "joker_agg_chips_log1p_16",
    "joker_agg_mult_log1p_16",
    "joker_agg_xmult_log1p_8",
    "joker_agg_count_10",
    "probe_base_score_log1p_20",
    "probe_base_chips_log1p_16",
    "probe_base_mult_log1p_16",
    "shop_delta_score_min",
    "shop_delta_score_max",
    "shop_delta_score_mean",
    "shop_sell_required",
    "round_idol_suit_valid",
    "round_idol_suit_id",
    "round_idol_rank_valid",
    "round_idol_rank_id",
    "round_mail_rank_valid",
    "round_mail_rank_id",
    "round_ancient_suit_valid",
    "round_ancient_suit_id",
    "round_castle_suit_valid",
    "round_castle_suit_id",
    "blind_mouth_hand_valid",
    "blind_mouth_hand_id",
    "blind_eye_hands_count_12",
    "interest_amount_25",
    "rental_rate_10",
    "dollars_100",
    "joker_slots_free_8",
    "rental_upkeep_10",
    "perishable_expiring_1",
    "rental_joker_count_5",
    "perishable_joker_count_5",
    "perishable_min_tally_5",
    "interest_held_10",
    "no_interest_1",
    "interest_cap_100",
    "free_rerolls_3",
    "reroll_cost_15",
    "shop_free_1",
    "pack_choices_left_2",
    "hand_size_12",
    "consumable_slots_free_4",
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsSummary {
    pub values: [f32; PHYSICS_SUMMARY_DIM],
}

impl Default for PhysicsSummary {
    fn default() -> Self {
        Self {
            values: [0.0; PHYSICS_SUMMARY_DIM],
        }
    }
}

impl PhysicsSummary {
    #[inline]
    pub fn set(&mut self, idx: usize, value: f64) {
        if idx >= PHYSICS_SUMMARY_DIM {
            return;
        }
        let v = if value.is_finite() {
            value.clamp(-10.0, 10.0)
        } else {
            0.0
        };
        self.values[idx] = v as f32;
    }

    #[inline]
    pub fn set_bool(&mut self, idx: usize, flag: bool) {
        self.set(idx, if flag { 1.0 } else { 0.0 });
    }

    #[inline]
    pub fn get(&self, idx: usize) -> f32 {
        self.values.get(idx).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        &self.values
    }
}

/// Pure physics summary details returned alongside `BossImpactHint` (public state only).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BossImpactDetail {
    pub unrestricted_score: f64,
    pub under_boss_score: f64,
    pub chips_target: f64,
    pub available_hands: f64,
    pub rounds_until_boss: f64,
    pub joker_chips: f64,
    pub joker_mult: f64,
    pub joker_x_mult: f64,
    pub joker_count: f64,
}

/// Pure physics summary details returned alongside `PhysicsHint` (public-state deck probe).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProbePhysicsDetail {
    pub base_score_mean: f64,
    pub base_chips_mean: f64,
    pub base_mult_mean: f64,
    pub shop_delta_score_min: f64,
    pub shop_delta_score_max: f64,
    pub shop_delta_score_mean: f64,
    pub shop_sell_required: bool,
}

#[inline]
pub fn log1p_scaled(value: f64, scale: f64) -> f64 {
    value.max(0.0).ln_1p() / scale
}

#[inline]
pub fn suit_code(suit: Option<&str>) -> Option<usize> {
    match suit {
        Some("Hearts") => Some(0),
        Some("Diamonds") => Some(1),
        Some("Clubs") => Some(2),
        Some("Spades") => Some(3),
        _ => None,
    }
}

#[inline]
pub fn rank_value(rank: Option<&str>) -> Option<f64> {
    match rank {
        Some("2") => Some(2.0),
        Some("3") => Some(3.0),
        Some("4") => Some(4.0),
        Some("5") => Some(5.0),
        Some("6") => Some(6.0),
        Some("7") => Some(7.0),
        Some("8") => Some(8.0),
        Some("9") => Some(9.0),
        Some("10") => Some(10.0),
        Some("Jack") => Some(11.0),
        Some("Queen") => Some(12.0),
        Some("King") => Some(13.0),
        Some("Ace") => Some(14.0),
        _ => None,
    }
}

#[inline]
pub fn poker_hand_id(name: &str) -> Option<usize> {
    POKER_HAND_NAMES.iter().position(|&n| n == name)
}

#[inline]
fn suit_norm(code: usize) -> f64 {
    (code as f64 + 1.0) / 4.0
}

/// Fill the unencoded public round/economy fields from the canonical snapshot.
pub fn fill_snapshot_physics(summary: &mut PhysicsSummary, snapshot: &StateSnapshot) {
    use ps_idx::*;

    if let Some(suit) = snapshot.round_idol_suit.as_deref()
        && let Some(code) = suit_code(Some(suit))
    {
        summary.set_bool(ROUND_IDOL_SUIT_VALID, true);
        summary.set(ROUND_IDOL_SUIT_ID, suit_norm(code));
    }
    if let Some(rank) = snapshot.round_idol_rank.as_deref()
        && let Some(v) = rank_value(Some(rank))
    {
        summary.set_bool(ROUND_IDOL_RANK_VALID, true);
        summary.set(ROUND_IDOL_RANK_ID, v / 14.0);
    }
    if let Some(rank) = snapshot.round_mail_rank.as_deref()
        && let Some(v) = rank_value(Some(rank))
    {
        summary.set_bool(ROUND_MAIL_RANK_VALID, true);
        summary.set(ROUND_MAIL_RANK_ID, v / 14.0);
    }
    if let Some(suit) = snapshot.round_ancient_suit.as_deref()
        && let Some(code) = suit_code(Some(suit))
    {
        summary.set_bool(ROUND_ANCIENT_SUIT_VALID, true);
        summary.set(ROUND_ANCIENT_SUIT_ID, suit_norm(code));
    }
    if let Some(suit) = snapshot.round_castle_suit.as_deref()
        && let Some(code) = suit_code(Some(suit))
    {
        summary.set_bool(ROUND_CASTLE_SUIT_VALID, true);
        summary.set(ROUND_CASTLE_SUIT_ID, suit_norm(code));
    }
    if let Some(blind) = snapshot.blind.as_ref() {
        if let Some(hand) = blind.mouth_hand.as_deref()
            && let Some(ht_id) = poker_hand_id(hand)
        {
            summary.set_bool(BLIND_MOUTH_HAND_VALID, true);
            summary.set(BLIND_MOUTH_HAND_ID, ht_id as f64 / 11.0);
        }
        summary.set(
            BLIND_EYE_HANDS_COUNT_12,
            (blind.eye_hands.len().min(12) as f64) / 12.0,
        );
    }
    summary.set(
        INTEREST_AMOUNT_25,
        (snapshot.interest_amount.max(0) as f64) / 25.0,
    );
    summary.set(RENTAL_RATE_10, (snapshot.rental_rate.max(0) as f64) / 10.0);
    summary.set(DOLLARS_100, (snapshot.dollars as f64) / 100.0);
    let free_slots = (snapshot.joker_limit as f64 - snapshot.jokers.len() as f64).max(0.0);
    summary.set(JOKER_SLOTS_FREE_8, free_slots / 8.0);

    // H3 public-state economy / shop / pack / hand / consumable features (slots 50..63).
    let mut rental_count = 0usize;
    let mut perishable_count = 0usize;
    let mut perishable_expiring = false;
    let mut perishable_min_tally: Option<f64> = None;
    for joker in &snapshot.jokers {
        if joker.rental {
            rental_count += 1;
        }
        if joker.perishable {
            perishable_count += 1;
            let tally = joker.perish_tally;
            if tally.is_finite() {
                if tally > 0.0 && tally <= 1.0 {
                    perishable_expiring = true;
                }
                perishable_min_tally =
                    Some(perishable_min_tally.map_or(tally, |current| current.min(tally)));
            }
        }
    }
    let rental_rate = snapshot.rental_rate.max(0) as f64;
    summary.set(
        RENTAL_UPKEEP_10,
        (rental_count as f64 * rental_rate).clamp(0.0, 30.0) / 10.0,
    );
    summary.set_bool(PERISHABLE_EXPIRING_1, perishable_expiring);
    summary.set(RENTAL_JOKER_COUNT_5, (rental_count.min(10) as f64) / 5.0);
    summary.set(
        PERISHABLE_JOKER_COUNT_5,
        (perishable_count.min(10) as f64) / 5.0,
    );
    summary.set(
        PERISHABLE_MIN_TALLY_5,
        perishable_min_tally.map_or(0.0, |tally| tally.clamp(0.0, 5.0) / 5.0),
    );
    summary.set(
        INTEREST_HELD_10,
        interest_held(snapshot).clamp(0.0, 20.0) / 10.0,
    );
    summary.set_bool(NO_INTEREST_1, snapshot.no_interest);
    summary.set(
        INTEREST_CAP_100,
        (snapshot.interest_cap as f64).clamp(0.0, 200.0) / 100.0,
    );
    summary.set(
        FREE_REROLLS_3,
        (snapshot.free_rerolls as f64).clamp(0.0, 3.0) / 3.0,
    );
    summary.set(
        REROLL_COST_15,
        (snapshot.reroll_cost as f64).clamp(0.0, 30.0) / 15.0,
    );
    summary.set_bool(SHOP_FREE_1, snapshot.shop_free);
    summary.set(
        PACK_CHOICES_LEFT_2,
        (snapshot.pack_choices_left as f64).clamp(0.0, 4.0) / 2.0,
    );
    summary.set(
        HAND_SIZE_12,
        (snapshot.hand_size as f64).clamp(0.0, 24.0) / 12.0,
    );
    let free_consumables = snapshot
        .consumable_limit
        .saturating_sub(snapshot.consumables.len()) as f64;
    summary.set(
        CONSUMABLE_SLOTS_FREE_4,
        free_consumables.clamp(0.0, 8.0) / 4.0,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{BlindView, StateSnapshot};

    fn sample_snapshot() -> StateSnapshot {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/selecting_hand.json"))
                .expect("fixture json");
        let mut snap: StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("snapshot");
        snap.round_idol_suit = Some("Hearts".to_string().into());
        snap.round_idol_rank = Some("Ace".to_string().into());
        snap.round_mail_rank = Some("10".to_string().into());
        snap.round_ancient_suit = Some("Spades".to_string().into());
        snap.round_castle_suit = Some("Clubs".to_string().into());
        snap.blind = Some(BlindView {
            key: Some("bl_mouth".to_string().into()),
            name: "The Mouth".to_string().into(),
            slot: Some("Boss".to_string().into()),
            chips_required: 1000.0,
            is_boss: true,
            disabled: false,
            mouth_hand: Some("Flush".to_string().into()),
            eye_hands: vec!["Pair".to_string().into(), "Flush".to_string().into()],
        });
        snap.interest_amount = 2;
        snap.rental_rate = 5;
        snap.dollars = 37;
        snap.joker_limit = 5;
        snap
    }

    #[test]
    fn snapshot_physics_normalization_and_finiteness() {
        use ps_idx::*;
        let snap = sample_snapshot();
        let mut s = PhysicsSummary::default();
        fill_snapshot_physics(&mut s, &snap);
        assert_eq!(s.get(ROUND_IDOL_SUIT_VALID), 1.0);
        assert!((s.get(ROUND_IDOL_SUIT_ID) - 0.25).abs() < 1e-6);
        assert_eq!(s.get(ROUND_IDOL_RANK_VALID), 1.0);
        assert!((s.get(ROUND_IDOL_RANK_ID) - 1.0).abs() < 1e-6);
        assert_eq!(s.get(ROUND_MAIL_RANK_VALID), 1.0);
        assert!((s.get(ROUND_MAIL_RANK_ID) - 10.0 / 14.0).abs() < 1e-6);
        assert_eq!(s.get(ROUND_ANCIENT_SUIT_VALID), 1.0);
        assert!((s.get(ROUND_ANCIENT_SUIT_ID) - 1.0).abs() < 1e-6);
        assert_eq!(s.get(ROUND_CASTLE_SUIT_VALID), 1.0);
        assert!((s.get(ROUND_CASTLE_SUIT_ID) - 0.75).abs() < 1e-6);
        assert_eq!(s.get(BLIND_MOUTH_HAND_VALID), 1.0);
        assert!((s.get(BLIND_MOUTH_HAND_ID) - 6.0 / 11.0).abs() < 1e-6);
        assert!((s.get(BLIND_EYE_HANDS_COUNT_12) - 2.0 / 12.0).abs() < 1e-6);
        assert!((s.get(INTEREST_AMOUNT_25) - 2.0 / 25.0).abs() < 1e-6);
        assert!((s.get(RENTAL_RATE_10) - 0.5).abs() < 1e-6);
        assert!((s.get(DOLLARS_100) - 0.37).abs() < 1e-6);
        assert!(s.values.iter().all(|v| v.is_finite()));
        assert_eq!(PHYSICS_SUMMARY_FIELD_NAMES.len(), PHYSICS_SUMMARY_DIM);
    }

    #[test]
    fn summary_sanitizes_non_finite_and_clamps() {
        let mut s = PhysicsSummary::default();
        s.set(0, f64::NAN);
        s.set(1, f64::INFINITY);
        s.set(2, 99.0);
        s.set(3, -99.0);
        assert_eq!(s.get(0), 0.0);
        assert_eq!(s.get(1), 0.0);
        assert_eq!(s.get(2), 10.0);
        assert_eq!(s.get(3), -10.0);
    }
}
