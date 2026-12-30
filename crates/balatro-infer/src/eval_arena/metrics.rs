//! Evaluation arena outcome and card/economy/boss telemetry accumulators.

use super::*;

#[derive(Clone, Default)]
pub(super) struct GameOutcome {
    pub(super) seed: String,
    pub(super) won: bool,
    pub(super) ante: u32,
    pub(super) boss_key: Option<String>,
    pub(super) boss_name: Option<String>,
    pub(super) final_score: f64,
    pub(super) blind_chips: f64,
    pub(super) score_ratio: f64,
    pub(super) hands_left: u32,
    pub(super) reroll_boss_available: bool,
    pub(super) reroll_boss_used: bool,
}

#[derive(Default)]
pub(super) struct ArenaMetrics {
    pub(super) completed: usize,
    pub(super) softlocks: usize,
    pub(super) refused_actions: usize,
    pub(super) card_mask_attempts: usize,
    pub(super) card_mask_fallbacks: usize,
    pub(super) guard_overrides: usize,
    pub(super) wins: usize,
    pub(super) total_ante: u64,
    pub(super) max_ante: u32,
    pub(super) total_blinds: u64,
    pub(super) total_steps: u64,
    pub(super) decisions: u64,
    pub(super) ante_dist: BTreeMap<u32, usize>,

    pub(super) death_by_ante: [usize; 8],
    pub(super) boss_deaths: FxHashMap<String, usize>,
    pub(super) dead_runs: usize,
    pub(super) unused_consumables_at_death_sum: f64,
    pub(super) shop_exit_dollars_sum: f64,
    pub(super) shop_exit_count: usize,
    pub(super) shop_exit_at_cap_count: usize,
    pub(super) total_rerolls: usize,
    pub(super) ante4_jokers_sum: f64,
    pub(super) ante4_jokers_samples: usize,
    pub(super) oneshot_opportunities: usize,
    pub(super) missed_oneshot_clears: usize,
    pub(super) oneshot_opportunities_hands1: usize,
    pub(super) missed_oneshot_clears_hands1: usize,
    pub(super) oneshot_opportunities_lost_runs: usize,
    pub(super) missed_oneshot_clears_lost_runs: usize,
    pub(super) discard_eval_total: usize,
    pub(super) discard_zero_gain: usize,
    pub(super) hand_play_count: usize,
    pub(super) hand_discard_count: usize,
    pub(super) shop_buy_count: usize,
    pub(super) shop_buy_and_use_count: usize,
    pub(super) shop_reroll_count: usize,
    pub(super) shop_next_round_count: usize,
    // Death-shape telemetry (loss-only score ratio at death, hands left, boss/reroll-boss state).
    pub(super) death_ratio_bucket_lt_0_5: usize,
    pub(super) death_ratio_bucket_0_5_to_0_8: usize,
    pub(super) death_ratio_bucket_0_8_to_1_0: usize,
    pub(super) death_ratio_bucket_ge_1_0: usize,
    pub(super) death_hands_left_dist: BTreeMap<u32, usize>,
    pub(super) reroll_boss_available_decisions: usize,
    pub(super) reroll_boss_used_decisions: usize,
    pub(super) reroll_boss_available_runs: usize,
    pub(super) reroll_boss_used_runs: usize,
    pub(super) reroll_boss_available_lost_runs: usize,
    pub(super) reroll_boss_used_lost_runs: usize,
    pub(super) reroll_boss_available_unused_lost_runs: usize,
    pub(super) reroll_boss_boss_deaths_available: usize,
    pub(super) reroll_boss_boss_deaths_available_unused: usize,
    // Won/lost split economy telemetry (per-run sums, normalized at summary time).
    pub(super) won_shop_exit_dollars_sum: f64,
    pub(super) won_shop_exit_count: usize,
    pub(super) won_shop_exit_at_cap_count: usize,
    pub(super) won_shop_action_count: usize,
    pub(super) won_buy_and_use_count: usize,
    pub(super) won_rerolls_sum: usize,
    pub(super) won_ante4_jokers_sum: f64,
    pub(super) won_ante4_jokers_samples: usize,
    pub(super) won_end_jokers_sum: f64,
    pub(super) won_end_jokers_samples: usize,
    pub(super) lost_shop_exit_dollars_sum: f64,
    pub(super) lost_shop_exit_count: usize,
    pub(super) lost_shop_exit_at_cap_count: usize,
    pub(super) lost_shop_action_count: usize,
    pub(super) lost_buy_and_use_count: usize,
    pub(super) lost_rerolls_sum: usize,
    pub(super) lost_ante4_jokers_sum: f64,
    pub(super) lost_ante4_jokers_samples: usize,
    pub(super) lost_end_jokers_sum: f64,
    pub(super) lost_end_jokers_samples: usize,
    pub(super) runs_reached_ante4: usize,
    pub(super) runs_reached_ante6: usize,
    pub(super) runs_hit_interest_cap: usize,
    pub(super) runs_bought_voucher: usize,
    pub(super) runs_leveled_planet: usize,
    pub(super) runs_filled_jokers: usize,
    pub(super) runs_did_reroll: usize,
    pub(super) total_vouchers_bought: usize,
    pub(super) total_planet_levels_gained: u64,
    pub(super) outcomes: Vec<GameOutcome>,
    // Observation-only card telemetry (offer -> pick rates, generated counts, held-run win rate,
    // final scaling, consumable `used` counts). Never affects decisions, rewards, schema, or tokens.
    pub(super) card_offers: FxHashMap<String, usize>,
    pub(super) card_picks: FxHashMap<String, usize>,
    pub(super) card_generated: FxHashMap<String, usize>,
    pub(super) card_seen_runs: FxHashMap<String, usize>,
    pub(super) card_win_runs: FxHashMap<String, usize>,
    pub(super) card_used: FxHashMap<String, usize>,
    pub(super) card_scaling_sum: FxHashMap<String, f64>,
    pub(super) card_scaling_runs: FxHashMap<String, usize>,
    pub(super) card_names: FxHashMap<String, String>,
    // Observation-only poker hand counts across won runs (matches strategic_diversity.py).
    pub(super) winning_hand_type_counts: FxHashMap<String, usize>,
    // Pure-physics order optimization telemetry (PlayHand executions only).
    pub(super) order_played_hands: usize,
    pub(super) order_improved_hands: usize,
    pub(super) order_joker_rearranged_hands: usize,
    pub(super) order_card_rearranged_hands: usize,
    pub(super) order_score_gain_ratio_sum: f64,
    // Legacy auto `SwapJokersRight` loop telemetry (optimize_order=false).
    pub(super) auto_swap_events: usize,
    pub(super) auto_swap_hands: usize,
    pub(super) auto_swap_hands_played: usize,
    pub(super) auto_swap_hands_discarded: usize,
    pub(super) auto_swap_cap_hits: usize,
    pub(super) auto_swap_cap_blocked: usize,
    pub(super) auto_swap_identical_events: usize,
    // Mean played-hand score telemetry (`last_score.total` per successful PlayHand).
    pub(super) hand_score_sum: f64,
    pub(super) hand_score_count: usize,
    pub(super) upstream_panic_resets: usize,
    // Additive latency breakdown accumulators (ms).
    pub(super) encode_ms: f64,
    pub(super) step_physics_ms: f64,
}

/// Telemetry key prefix classification for Jokers and consumables. Prefix alone is not
/// sufficient because Standard Pack playing-card centers may also share the card prefix;
/// recording additionally requires the card-set allowlist below.
pub(super) fn is_card_telemetry_key(key: &str) -> bool {
    key.starts_with("j_") || key.starts_with("c_")
}

/// Telemetry set allowlist for card offers/picks/uses (`Joker`/`Tarot`/`Planet`/
/// `Spectral`). Playing-card sets (`Default`, `Enhanced`) are intentionally excluded.
pub(super) fn is_card_telemetry_set(set: &str) -> bool {
    matches!(set, "Joker" | "Tarot" | "Planet" | "Spectral")
}

#[inline]
fn is_card_telemetry_recording(key: &str, card_set: &str) -> bool {
    is_card_telemetry_key(key) && is_card_telemetry_set(card_set)
}

#[inline]
pub(super) fn bump_count_map(map: &mut FxHashMap<String, usize>, key: &str) {
    add_count_map(map, key, 1);
}

#[inline]
pub(super) fn add_count_map(map: &mut FxHashMap<String, usize>, key: &str, delta: usize) {
    if let Some(count) = map.get_mut(key) {
        *count += delta;
    } else {
        map.insert(key.to_string(), delta);
    }
}

#[inline]
pub(super) fn add_sum_map(map: &mut FxHashMap<String, f64>, key: &str, delta: f64) {
    if let Some(sum) = map.get_mut(key) {
        *sum += delta;
    } else {
        map.insert(key.to_string(), delta);
    }
}

#[inline]
fn ensure_card_name(metrics: &mut ArenaMetrics, key: &str, name: &str) {
    if !metrics.card_names.contains_key(key) {
        metrics.card_names.insert(key.to_string(), name.to_string());
    }
}

pub(super) fn merge_count_maps(dst: &mut FxHashMap<String, usize>, src: FxHashMap<String, usize>) {
    for (k, v) in src {
        *dst.entry(k).or_insert(0) += v;
    }
}

pub(super) fn merge_sum_maps(dst: &mut FxHashMap<String, f64>, src: FxHashMap<String, f64>) {
    for (k, v) in src {
        *dst.entry(k).or_insert(0.0) += v;
    }
}

pub(super) fn record_card_offer(metrics: &mut ArenaMetrics, key: &str, name: &str, card_set: &str) {
    if !is_card_telemetry_recording(key, card_set) {
        return;
    }
    bump_count_map(&mut metrics.card_offers, key);
    ensure_card_name(metrics, key, name);
}

pub(super) fn record_card_pick(metrics: &mut ArenaMetrics, key: &str, name: &str, card_set: &str) {
    if !is_card_telemetry_recording(key, card_set) {
        return;
    }
    bump_count_map(&mut metrics.card_picks, key);
    ensure_card_name(metrics, key, name);
}

pub(super) fn record_card_generated(
    metrics: &mut ArenaMetrics,
    key: &str,
    name: &str,
    card_set: &str,
) {
    if !is_card_telemetry_recording(key, card_set) {
        return;
    }
    bump_count_map(&mut metrics.card_generated, key);
    ensure_card_name(metrics, key, name);
}

pub(super) fn record_card_used(metrics: &mut ArenaMetrics, key: &str, name: &str, card_set: &str) {
    if !is_card_telemetry_recording(key, card_set) {
        return;
    }
    bump_count_map(&mut metrics.card_used, key);
    ensure_card_name(metrics, key, name);
}

pub(super) fn observe_card_telemetry(
    metrics: &mut ArenaMetrics,
    run_held_jokers: &mut FxHashSet<String>,
    run_held_consumables: &mut FxHashSet<String>,
    last_obs_phase: &mut Option<PhaseKind>,
    shop_offers_pending: &mut bool,
    snap: &StateSnapshot,
) {
    for joker in &snap.jokers {
        if is_card_telemetry_key(&joker.key) {
            ensure_card_name(metrics, &joker.key, &joker.name);
            if !run_held_jokers.contains(joker.key.as_ref()) {
                run_held_jokers.insert(joker.key.to_string());
            }
        }
    }
    for consumable in &snap.consumables {
        if is_card_telemetry_recording(&consumable.key, &consumable.set) {
            ensure_card_name(metrics, &consumable.key, &consumable.name);
            if !run_held_consumables.contains(consumable.key.as_ref()) {
                run_held_consumables.insert(consumable.key.to_string());
            }
        }
    }
    let phase_changed = *last_obs_phase != Some(snap.phase);
    *last_obs_phase = Some(snap.phase);
    match snap.phase {
        PhaseKind::Shop => {
            if phase_changed || *shop_offers_pending {
                *shop_offers_pending = false;
                for item in &snap.shop_items {
                    record_card_offer(metrics, &item.key, &item.name, &item.set);
                }
            }
        }
        PhaseKind::PackOpening if phase_changed => {
            for item in &snap.pack_cards {
                record_card_offer(metrics, &item.key, &item.name, &item.set);
            }
        }
        _ => {}
    }
}

impl ArenaMetrics {
    pub(super) fn merge_from(&mut self, o: ArenaMetrics) {
        self.completed += o.completed;
        self.softlocks += o.softlocks;
        self.refused_actions += o.refused_actions;
        self.card_mask_attempts += o.card_mask_attempts;
        self.card_mask_fallbacks += o.card_mask_fallbacks;
        self.guard_overrides += o.guard_overrides;
        self.wins += o.wins;
        self.total_ante += o.total_ante;
        self.max_ante = self.max_ante.max(o.max_ante);
        self.total_blinds += o.total_blinds;
        self.total_steps += o.total_steps;
        self.decisions += o.decisions;
        for (k, v) in o.ante_dist {
            *self.ante_dist.entry(k).or_insert(0) += v;
        }
        for i in 0..8 {
            self.death_by_ante[i] += o.death_by_ante[i];
        }
        for (k, v) in o.boss_deaths {
            *self.boss_deaths.entry(k).or_insert(0) += v;
        }
        self.dead_runs += o.dead_runs;
        self.unused_consumables_at_death_sum += o.unused_consumables_at_death_sum;
        self.shop_exit_dollars_sum += o.shop_exit_dollars_sum;
        self.shop_exit_count += o.shop_exit_count;
        self.shop_exit_at_cap_count += o.shop_exit_at_cap_count;
        self.total_rerolls += o.total_rerolls;
        self.ante4_jokers_sum += o.ante4_jokers_sum;
        self.ante4_jokers_samples += o.ante4_jokers_samples;
        self.oneshot_opportunities += o.oneshot_opportunities;
        self.missed_oneshot_clears += o.missed_oneshot_clears;
        self.oneshot_opportunities_hands1 += o.oneshot_opportunities_hands1;
        self.missed_oneshot_clears_hands1 += o.missed_oneshot_clears_hands1;
        self.oneshot_opportunities_lost_runs += o.oneshot_opportunities_lost_runs;
        self.missed_oneshot_clears_lost_runs += o.missed_oneshot_clears_lost_runs;
        self.discard_eval_total += o.discard_eval_total;
        self.discard_zero_gain += o.discard_zero_gain;
        self.hand_play_count += o.hand_play_count;
        self.hand_discard_count += o.hand_discard_count;
        self.shop_buy_count += o.shop_buy_count;
        self.shop_buy_and_use_count += o.shop_buy_and_use_count;
        self.shop_reroll_count += o.shop_reroll_count;
        self.shop_next_round_count += o.shop_next_round_count;
        self.death_ratio_bucket_lt_0_5 += o.death_ratio_bucket_lt_0_5;
        self.death_ratio_bucket_0_5_to_0_8 += o.death_ratio_bucket_0_5_to_0_8;
        self.death_ratio_bucket_0_8_to_1_0 += o.death_ratio_bucket_0_8_to_1_0;
        self.death_ratio_bucket_ge_1_0 += o.death_ratio_bucket_ge_1_0;
        for (k, v) in o.death_hands_left_dist {
            *self.death_hands_left_dist.entry(k).or_insert(0) += v;
        }
        self.reroll_boss_available_decisions += o.reroll_boss_available_decisions;
        self.reroll_boss_used_decisions += o.reroll_boss_used_decisions;
        self.reroll_boss_available_runs += o.reroll_boss_available_runs;
        self.reroll_boss_used_runs += o.reroll_boss_used_runs;
        self.reroll_boss_available_lost_runs += o.reroll_boss_available_lost_runs;
        self.reroll_boss_used_lost_runs += o.reroll_boss_used_lost_runs;
        self.reroll_boss_available_unused_lost_runs += o.reroll_boss_available_unused_lost_runs;
        self.reroll_boss_boss_deaths_available += o.reroll_boss_boss_deaths_available;
        self.reroll_boss_boss_deaths_available_unused += o.reroll_boss_boss_deaths_available_unused;
        self.won_shop_exit_dollars_sum += o.won_shop_exit_dollars_sum;
        self.won_shop_exit_count += o.won_shop_exit_count;
        self.won_shop_exit_at_cap_count += o.won_shop_exit_at_cap_count;
        self.won_shop_action_count += o.won_shop_action_count;
        self.won_buy_and_use_count += o.won_buy_and_use_count;
        self.won_rerolls_sum += o.won_rerolls_sum;
        self.won_ante4_jokers_sum += o.won_ante4_jokers_sum;
        self.won_ante4_jokers_samples += o.won_ante4_jokers_samples;
        self.won_end_jokers_sum += o.won_end_jokers_sum;
        self.won_end_jokers_samples += o.won_end_jokers_samples;
        self.lost_shop_exit_dollars_sum += o.lost_shop_exit_dollars_sum;
        self.lost_shop_exit_count += o.lost_shop_exit_count;
        self.lost_shop_exit_at_cap_count += o.lost_shop_exit_at_cap_count;
        self.lost_shop_action_count += o.lost_shop_action_count;
        self.lost_buy_and_use_count += o.lost_buy_and_use_count;
        self.lost_rerolls_sum += o.lost_rerolls_sum;
        self.lost_ante4_jokers_sum += o.lost_ante4_jokers_sum;
        self.lost_ante4_jokers_samples += o.lost_ante4_jokers_samples;
        self.lost_end_jokers_sum += o.lost_end_jokers_sum;
        self.lost_end_jokers_samples += o.lost_end_jokers_samples;
        self.runs_reached_ante4 += o.runs_reached_ante4;
        self.runs_reached_ante6 += o.runs_reached_ante6;
        self.runs_hit_interest_cap += o.runs_hit_interest_cap;
        self.runs_bought_voucher += o.runs_bought_voucher;
        self.runs_leveled_planet += o.runs_leveled_planet;
        self.runs_filled_jokers += o.runs_filled_jokers;
        self.runs_did_reroll += o.runs_did_reroll;
        self.total_vouchers_bought += o.total_vouchers_bought;
        self.total_planet_levels_gained += o.total_planet_levels_gained;
        merge_count_maps(&mut self.card_offers, o.card_offers);
        merge_count_maps(&mut self.card_picks, o.card_picks);
        merge_count_maps(&mut self.card_generated, o.card_generated);
        merge_count_maps(&mut self.card_seen_runs, o.card_seen_runs);
        merge_count_maps(&mut self.card_win_runs, o.card_win_runs);
        merge_count_maps(&mut self.card_used, o.card_used);
        merge_sum_maps(&mut self.card_scaling_sum, o.card_scaling_sum);
        merge_count_maps(&mut self.card_scaling_runs, o.card_scaling_runs);
        for (k, v) in o.card_names {
            self.card_names.entry(k).or_insert(v);
        }
        merge_count_maps(
            &mut self.winning_hand_type_counts,
            o.winning_hand_type_counts,
        );
        self.order_played_hands += o.order_played_hands;
        self.order_improved_hands += o.order_improved_hands;
        self.order_joker_rearranged_hands += o.order_joker_rearranged_hands;
        self.order_card_rearranged_hands += o.order_card_rearranged_hands;
        self.order_score_gain_ratio_sum += o.order_score_gain_ratio_sum;
        self.auto_swap_events += o.auto_swap_events;
        self.auto_swap_hands += o.auto_swap_hands;
        self.auto_swap_hands_played += o.auto_swap_hands_played;
        self.auto_swap_hands_discarded += o.auto_swap_hands_discarded;
        self.auto_swap_cap_hits += o.auto_swap_cap_hits;
        self.auto_swap_cap_blocked += o.auto_swap_cap_blocked;
        self.auto_swap_identical_events += o.auto_swap_identical_events;
        self.hand_score_sum += o.hand_score_sum;
        self.hand_score_count += o.hand_score_count;
        self.upstream_panic_resets += o.upstream_panic_resets;
        self.encode_ms += o.encode_ms;
        self.step_physics_ms += o.step_physics_ms;
        self.outcomes.extend(o.outcomes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_generated_filters_and_merges_with_fx_maps() {
        let mut a = ArenaMetrics::default();
        record_card_generated(&mut a, "c_fool", "The Fool", "Tarot");
        record_card_generated(&mut a, "c_base", "Default Base", "Default");
        record_card_generated(&mut a, "j_joker", "Joker", "Joker");
        let mut b = ArenaMetrics::default();
        record_card_generated(&mut b, "c_fool", "The Fool", "Tarot");
        record_card_generated(&mut b, "c_hermit", "The Hermit", "Tarot");
        a.merge_from(b);
        assert_eq!(a.card_generated.get("c_fool").copied(), Some(2));
        assert_eq!(a.card_generated.get("c_hermit").copied(), Some(1));
        assert_eq!(a.card_generated.get("j_joker").copied(), Some(1));
        assert_eq!(a.card_generated.get("c_base"), None);
        assert_eq!(
            a.card_names.get("c_fool").map(String::as_str),
            Some("The Fool")
        );
    }

    #[test]
    fn add_count_map_updates_existing_and_inserts_new() {
        let mut map = FxHashMap::default();
        add_count_map(&mut map, "Pair", 3);
        add_count_map(&mut map, "Pair", 2);
        bump_count_map(&mut map, "Pair");
        assert_eq!(map.get("Pair").copied(), Some(6));
    }

    #[test]
    fn latency_breakdown_merges_additively() {
        let mut a = ArenaMetrics {
            encode_ms: 1.25,
            step_physics_ms: 3.5,
            ..ArenaMetrics::default()
        };
        let b = ArenaMetrics {
            encode_ms: 0.75,
            step_physics_ms: 1.5,
            ..ArenaMetrics::default()
        };
        a.merge_from(b);
        assert!(a.encode_ms.is_finite() && (a.encode_ms - 2.0).abs() < 1e-12);
        assert!(a.step_physics_ms.is_finite() && (a.step_physics_ms - 5.0).abs() < 1e-12);
    }
}
