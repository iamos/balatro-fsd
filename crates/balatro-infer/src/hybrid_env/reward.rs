//! Reward configuration and pure progress/power shaping helpers.

use super::*;

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct RewardConfig {
    pub consumable_use_bonus: f64,
    pub unused_consumable_penalty: f64,
    pub interest_cap_bonus: f64,
    pub reroll_rich_bonus: f64,
    pub early_joker_bonus: f64,
    pub sell_upgrade_bonus: f64,
    pub joker_upgrade_bonus: f64,
    pub skip_good_tag_bonus: f64,
    pub voucher_buy_bonus: f64,
    pub planet_levelup_bonus: f64,
    pub boss_clear_bonus: f64,
    pub win_bonus: f64,
    pub zero_discard_penalty: f64,
    /// Opt-in negative terminal-loss score penalty coefficient (default 0.0 = OFF).
    /// At a non-refused terminal loss, rewards
    /// `-coef * (1 - clamp(chips / blind_chips, 0, 1))` in `[-coef, 0.0]`.
    pub loss_terminal_score_coef: f64,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            consumable_use_bonus: 0.35,
            unused_consumable_penalty: 0.25,
            interest_cap_bonus: 0.35,
            reroll_rich_bonus: 0.12,
            early_joker_bonus: 0.05,
            sell_upgrade_bonus: 0.20,
            joker_upgrade_bonus: 0.35,
            skip_good_tag_bonus: 0.50,
            voucher_buy_bonus: 0.15,
            planet_levelup_bonus: 0.15,
            boss_clear_bonus: 4.0,
            win_bonus: 100.0,
            zero_discard_penalty: 0.0,
            loss_terminal_score_coef: 0.0,
        }
    }
}

/// Pure-physics `convex_progress_win` reward constants/helpers.
/// Blind index `b = clamp((ante - 1) * 3 + blind_slot, 1, 24)` where
/// Small=1, Big=2, Boss=3; clear credit is `C * (b / 24)^2` (no heuristics).
pub(super) const CONVEX_PROGRESS_C: f64 = 0.035;

#[inline]
pub(super) fn convex_progress_blind_index(ante: u32, slot: Option<&str>, is_boss: bool) -> i32 {
    let slot_num = match slot {
        Some("Small") | Some("small") => 1,
        Some("Big") | Some("big") => 2,
        Some("Boss") | Some("boss") => 3,
        _ => {
            if is_boss {
                3
            } else {
                1
            }
        }
    };
    let b = (ante.max(1).saturating_sub(1) as i32) * 3 + slot_num;
    b.clamp(1, 24)
}

#[inline]
pub(super) fn convex_progress_clear_reward(ante: u32, slot: Option<&str>, is_boss: bool) -> f64 {
    let b = convex_progress_blind_index(ante, slot, is_boss) as f64;
    CONVEX_PROGRESS_C * (b / 24.0).powi(2)
}

#[inline]
pub(super) fn convex_progress_partial_reward(
    ante: u32,
    slot: Option<&str>,
    is_boss: bool,
    blind_target: f64,
    chips_scored: f64,
) -> f64 {
    if blind_target <= 0.0 || chips_scored <= 0.0 {
        return 0.0;
    }
    let denom = (1.0 + blind_target).ln();
    if denom <= 0.0 {
        return 0.0;
    }
    let frac = ((1.0 + chips_scored).ln() / denom).min(0.95);
    convex_progress_clear_reward(ante, slot, is_boss) * frac
}

/// Opt-in negative terminal-loss score penalty (pure-physics score progress).
/// Returns `-coef * (1 - clamp(chips/required, 0, 1))` in `[-coef, 0.0]`.
#[inline]
pub(super) fn loss_terminal_score_penalty(
    coef: f64,
    blind_required: f64,
    chips_scored: f64,
) -> f64 {
    if !coef.is_finite() || coef <= 0.0 {
        return 0.0;
    }
    let ratio = if blind_required.is_finite()
        && chips_scored.is_finite()
        && blind_required > 0.0
        && chips_scored > 0.0
    {
        (chips_scored / blind_required).clamp(0.0, 1.0)
    } else {
        // Degenerate or non-finite progress (including inf/inf) has no usable ratio;
        // fall back to zero progress instead of leaking NaN.
        0.0
    };
    let penalty = -(coef * (1.0 - ratio));
    if penalty.is_finite() { penalty } else { 0.0 }
}

#[inline]
pub(super) fn is_high_value_tag(tag: &str) -> bool {
    matches!(
        tag,
        "tag_investment"
            | "tag_negative"
            | "tag_polychrome"
            | "tag_rare"
            | "tag_double"
            | "tag_coupon"
            | "tag_voucher"
    )
}

#[inline]
pub(super) fn joker_power_score_parts(
    x_mult_val: f64,
    mult_val: f64,
    chips_val: f64,
    is_scaling: bool,
) -> f64 {
    let xm = x_mult_val.max(1.0);
    let xm_bonus = if xm > 1.0 { (xm - 1.0) * 60.0 } else { 0.0 };
    xm_bonus + mult_val + chips_val * 0.25 + if is_scaling { 25.0 } else { 0.0 }
}

#[inline]
pub(super) fn held_joker_power_score(j: &JokerView) -> f64 {
    joker_power_score_parts(j.x_mult_val, j.mult_val, j.chips_val, j.is_scaling)
}

#[inline]
pub(super) fn shop_item_power_score(item: &ShopItemView) -> f64 {
    joker_power_score_parts(
        item.x_mult_val,
        item.mult_val,
        item.chips_val,
        item.is_scaling,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loss_terminal_score_penalty_preserves_finite_behavior() {
        let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-12, "{got} != {want}");
        close(loss_terminal_score_penalty(0.01, 100.0, 0.0), -0.01);
        close(loss_terminal_score_penalty(0.01, 100.0, 50.0), -0.005);
        close(loss_terminal_score_penalty(0.01, 100.0, 100.0), 0.0);
        close(loss_terminal_score_penalty(0.01, 100.0, 250.0), 0.0);
        close(loss_terminal_score_penalty(0.0, 100.0, 50.0), 0.0);
        close(loss_terminal_score_penalty(f64::NAN, 100.0, 50.0), 0.0);
        close(loss_terminal_score_penalty(f64::INFINITY, 100.0, 50.0), 0.0);
    }

    #[test]
    fn loss_terminal_score_penalty_never_leaks_nan_for_nonfinite_progress() {
        let cases = [
            (f64::INFINITY, f64::INFINITY),
            (f64::NAN, f64::NAN),
            (f64::INFINITY, 10.0),
            (10.0, f64::INFINITY),
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, 10.0),
            (10.0, f64::NAN),
            (10.0, f64::NEG_INFINITY),
            (f64::INFINITY, 0.0),
        ];
        for (blind_required, chips_scored) in cases {
            let penalty = loss_terminal_score_penalty(0.01, blind_required, chips_scored);
            assert!(
                penalty.is_finite(),
                "penalty must be finite for required={blind_required}, chips={chips_scored}"
            );
            assert!(
                (-0.01 - 1e-12..=1e-12).contains(&penalty),
                "penalty must stay within [-coef, 0], got {penalty}"
            );
        }
    }
}
