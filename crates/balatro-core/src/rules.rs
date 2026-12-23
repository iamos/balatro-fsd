//! Single source of truth for shared Balatro scoring/economy rule formulas.
//!
//! These helpers are consumed by `balatro-core` encoders and `balatro-solver` so that
//! stake scaling, boss target chips, and interest/rental economics cannot drift.

use crate::schema::StateSnapshot;

/// F1 stake scaling level (`G.GAME.modifiers.scaling`): 1 White/Red, 2 Green/Blue, 3 Purple/Gold.
#[inline]
pub fn stake_scaling_level(stake: u8) -> u8 {
    if stake >= 6 {
        3
    } else if stake >= 3 {
        2
    } else {
        1
    }
}

/// F1 boss blind chip multiplier (The Wall 4x, Violet Vessel 6x, The Needle 1x, standard 2x).
#[inline]
pub fn boss_chip_mult(key: &str) -> f64 {
    match key {
        "bl_wall" => 4.0,
        "bl_final_vessel" => 6.0,
        "bl_needle" => 1.0,
        _ => 2.0,
    }
}

/// F1 public-state boss target chips for `ante` using `jackdaw_data::blind_amount`.
///
/// `actual` is the public `blind.chips_required` when the active boss is already selected.
/// `key` is the public boss key (active or upcoming) when known; `None` uses the standard
/// 2x boss multiplier for future/unknown bosses.
pub fn boss_target_chips(
    snapshot: &StateSnapshot,
    ante: u32,
    key: Option<&str>,
    actual: Option<f64>,
) -> f64 {
    if let Some(chips) = actual.filter(|&c| c.is_finite() && c > 0.0) {
        return chips;
    }
    let scaling = stake_scaling_level(snapshot.stake);
    let base = jackdaw_data::blind_amount(scaling, ante.max(1) as i64);
    if !base.is_finite() || !snapshot.ante_scaling.is_finite() {
        return 0.0;
    }
    base * key.map(boss_chip_mult).unwrap_or(2.0) * snapshot.ante_scaling
}

/// Dollar interest earned/held at round end for `dollars`: `interest_amount *
/// min(floor(max(dollars, 0) / 5), interest_cap / 5)` (matches engine f64 formula).
pub fn interest_for_dollars(snapshot: &StateSnapshot, dollars: i64) -> f64 {
    if snapshot.no_interest || snapshot.interest_cap <= 0 {
        return 0.0;
    }
    let cap_ticks = snapshot.interest_cap as f64 / 5.0;
    if !cap_ticks.is_finite() {
        return 0.0;
    }
    let ticks = ((dollars.max(0) as f64) / 5.0).floor().min(cap_ticks);
    (snapshot.interest_amount as f64) * ticks
}

/// Dollar interest currently held at cash-out (not a tick count / fraction).
pub fn interest_held(snapshot: &StateSnapshot) -> f64 {
    interest_for_dollars(snapshot, snapshot.dollars)
}

/// Dollar interest lost by buying an item at `cost` (plus the round-end `rental_rate`
/// deduction when `is_rental` is true).
pub fn interest_loss_if_bought(snapshot: &StateSnapshot, cost: i64, is_rental: bool) -> f64 {
    if snapshot.no_interest || snapshot.interest_cap <= 0 {
        return 0.0;
    }
    let curr = interest_held(snapshot);
    let rental_deduction = if is_rental {
        snapshot.rental_rate.max(0) as i64
    } else {
        0
    };
    let after_dollars = snapshot
        .dollars
        .saturating_sub(cost.max(0))
        .saturating_sub(rental_deduction);
    let after = interest_for_dollars(snapshot, after_dollars);
    (curr - after).max(0.0)
}
