//! Rollout steering, economy split, and stake-bucket telemetry.

use super::*;

/// Observation-only run-level steering telemetry emitted when an episode finishes.
/// Never feeds observation, reward, or policy computations.
#[derive(Clone, Debug, Default)]
pub struct SteeringEpisode {
    pub(super) stake: u8,
    /// Deck key metadata (Some only for non-legacy multi-deck or non-default deck runs).
    pub(super) deck: Option<String>,
    pub(super) won: bool,
    pub(super) truncated: bool,
    pub(super) ante: u32,
    pub(super) boss_key: Option<String>,
    pub(super) boss_name: Option<String>,
    pub(super) is_boss: bool,
    pub(super) score_ratio: f64,
    pub(super) hands_left: u32,
    pub(super) shop_exit_dollars_sum: f64,
    pub(super) shop_exit_count: u64,
    pub(super) shop_exit_at_cap_count: u64,
    pub(super) shop_action_count: u64,
    pub(super) buy_and_use_count: u64,
    pub(super) rerolls: u64,
    pub(super) ante4_jokers: Option<u32>,
    pub(super) end_jokers: u32,
    pub(super) reroll_boss_available_decisions: u64,
    pub(super) reroll_boss_used_decisions: u64,
    pub(super) oneshot_opportunities: u64,
    pub(super) missed_oneshot_clears: u64,
}

#[derive(Clone, Copy, Default)]
pub(super) struct SplitEconomyMetrics {
    pub(super) runs: u64,
    pub(super) shop_exit_dollars_sum: f64,
    pub(super) shop_exit_count: u64,
    pub(super) shop_exit_at_cap_count: u64,
    pub(super) shop_action_count: u64,
    pub(super) buy_and_use_count: u64,
    pub(super) rerolls_sum: u64,
    pub(super) ante4_jokers_sum: f64,
    pub(super) ante4_jokers_samples: u64,
    pub(super) end_jokers_sum: f64,
    pub(super) end_jokers_samples: u64,
}

impl SplitEconomyMetrics {
    pub(super) fn observe(&mut self, ep: &SteeringEpisode) {
        self.runs += 1;
        self.shop_exit_dollars_sum += ep.shop_exit_dollars_sum;
        self.shop_exit_count += ep.shop_exit_count;
        self.shop_exit_at_cap_count += ep.shop_exit_at_cap_count;
        self.shop_action_count += ep.shop_action_count;
        self.buy_and_use_count += ep.buy_and_use_count;
        self.rerolls_sum += ep.rerolls;
        if let Some(j) = ep.ante4_jokers {
            self.ante4_jokers_sum += f64::from(j);
            self.ante4_jokers_samples += 1;
        }
        self.end_jokers_sum += f64::from(ep.end_jokers);
        self.end_jokers_samples += 1;
    }

    pub(super) fn economy_json(&self) -> Value {
        let runs_f = self.runs.max(1) as f64;
        json!({
            "runs": self.runs,
            "mean_dollars_at_shop_exit": self.shop_exit_dollars_sum / (self.shop_exit_count.max(1) as f64),
            "pct_rounds_at_interest_cap_25": (self.shop_exit_at_cap_count as f64 / (self.shop_exit_count.max(1) as f64)) * 100.0,
            "mean_rerolls_per_run": self.rerolls_sum as f64 / runs_f,
            "mean_buy_and_use_per_run": self.buy_and_use_count as f64 / runs_f,
            "buy_and_use_share_of_shop_actions_pct": (self.buy_and_use_count as f64 / (self.shop_action_count.max(1) as f64)) * 100.0,
            "mean_jokers_at_ante4": self.ante4_jokers_sum / (self.ante4_jokers_samples.max(1) as f64),
            "mean_jokers_at_end": self.end_jokers_sum / (self.end_jokers_samples.max(1) as f64),
            "shop_exit_samples": self.shop_exit_count,
            "ante4_joker_samples": self.ante4_jokers_samples,
        })
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct StakeBucketMetrics {
    pub(super) episodes: u64,
    pub(super) wins: u64,
    pub(super) ante_sum: f64,
}

impl StakeBucketMetrics {
    pub(super) fn observe(&mut self, ep: &SteeringEpisode) {
        self.episodes += 1;
        if ep.won {
            self.wins += 1;
        }
        self.ante_sum += f64::from(ep.ante);
    }

    pub(super) fn to_json(self) -> Value {
        let episodes_f = self.episodes.max(1) as f64;
        json!({
            "episodes": self.episodes,
            "wins": self.wins,
            "win_rate_pct": (self.wins as f64 / episodes_f) * 100.0,
            "mean_ante": self.ante_sum / episodes_f,
        })
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct DeckStakeBucketMetrics {
    pub(super) episodes: u64,
    pub(super) wins: u64,
    pub(super) losses: u64,
    pub(super) truncated: u64,
    pub(super) ante_sum: f64,
    pub(super) deaths_ante_1_3: u64,
    pub(super) deaths_ante_4_5: u64,
    pub(super) deaths_ante_6_7: u64,
    pub(super) deaths_ante_8plus: u64,
}

impl DeckStakeBucketMetrics {
    pub(super) fn observe(&mut self, ep: &SteeringEpisode) {
        self.episodes += 1;
        self.ante_sum += f64::from(ep.ante);
        if ep.won {
            self.wins += 1;
            return;
        }
        if ep.truncated {
            self.truncated += 1;
            return;
        }
        self.losses += 1;
        match ep.ante {
            1..=3 => self.deaths_ante_1_3 += 1,
            4..=5 => self.deaths_ante_4_5 += 1,
            6..=7 => self.deaths_ante_6_7 += 1,
            _ => self.deaths_ante_8plus += 1,
        }
    }

    pub(super) fn to_json(&self, deck: &str, stake: u8) -> Value {
        let episodes_f = self.episodes.max(1) as f64;
        json!({
            "deck": deck,
            "stake": stake,
            "episodes": self.episodes,
            "wins": self.wins,
            "losses": self.losses,
            "truncated": self.truncated,
            "win_rate_pct": (self.wins as f64 / episodes_f) * 100.0,
            "mean_ante": self.ante_sum / episodes_f,
            "death_ante_buckets": {
                "ante_1_3": self.deaths_ante_1_3,
                "ante_4_5": self.deaths_ante_4_5,
                "ante_6_7": self.deaths_ante_6_7,
                "ante_8plus": self.deaths_ante_8plus,
            },
        })
    }
}

#[derive(Default)]
pub(super) struct SteeringMetrics {
    pub(super) episodes_finished: u64,
    pub(super) wins: u64,
    pub(super) losses: u64,
    pub(super) truncated: u64,
    pub(super) deaths_ante_1_3: u64,
    pub(super) deaths_ante_4_5: u64,
    pub(super) deaths_ante_6_7: u64,
    pub(super) deaths_ante_8plus: u64,
    pub(super) boss_deaths: BTreeMap<String, u64>,
    pub(super) boss_deaths_total: u64,
    pub(super) near_losses: u64,
    pub(super) death_ratio_bucket_lt_0_5: u64,
    pub(super) death_ratio_bucket_0_5_to_0_8: u64,
    pub(super) death_ratio_bucket_0_8_to_1_0: u64,
    pub(super) death_ratio_bucket_ge_1_0: u64,
    pub(super) death_hands_left: BTreeMap<u32, u64>,
    pub(super) reroll_boss_available_decisions: u64,
    pub(super) reroll_boss_used_decisions: u64,
    pub(super) reroll_boss_available_runs: u64,
    pub(super) reroll_boss_used_runs: u64,
    pub(super) reroll_boss_available_lost_runs: u64,
    pub(super) reroll_boss_used_lost_runs: u64,
    pub(super) reroll_boss_available_unused_lost_runs: u64,
    pub(super) reroll_boss_boss_deaths_available: u64,
    pub(super) reroll_boss_boss_deaths_available_unused: u64,
    pub(super) oneshot_opportunities_lost: u64,
    pub(super) missed_oneshot_clears_lost: u64,
    pub(super) lost_runs_with_missed_oneshot: u64,
    pub(super) won: SplitEconomyMetrics,
    pub(super) lost: SplitEconomyMetrics,
    pub(super) stake_white: StakeBucketMetrics,
    pub(super) stake_mid: StakeBucketMetrics,
    pub(super) stake_gold: StakeBucketMetrics,
    pub(super) by_deck_stake: BTreeMap<String, DeckStakeBucketMetrics>,
    pub(super) upstream_panic_resets: u64,
}

impl SteeringMetrics {
    pub(super) fn observe(&mut self, ep: &SteeringEpisode) {
        match ep.stake {
            1 => self.stake_white.observe(ep),
            2..=7 => self.stake_mid.observe(ep),
            _ => self.stake_gold.observe(ep),
        }
        if let Some(deck) = ep.deck.as_deref() {
            let key = format!("{deck}:s{}", ep.stake);
            self.by_deck_stake.entry(key).or_default().observe(ep);
        }
        self.episodes_finished += 1;
        self.reroll_boss_available_decisions += ep.reroll_boss_available_decisions;
        self.reroll_boss_used_decisions += ep.reroll_boss_used_decisions;
        if ep.reroll_boss_available_decisions > 0 {
            self.reroll_boss_available_runs += 1;
        }
        if ep.reroll_boss_used_decisions > 0 {
            self.reroll_boss_used_runs += 1;
        }

        if ep.won {
            self.wins += 1;
            self.won.observe(ep);
            return;
        }
        if ep.truncated {
            self.truncated += 1;
            return;
        }

        self.losses += 1;
        self.lost.observe(ep);
        match ep.ante {
            1..=3 => self.deaths_ante_1_3 += 1,
            4..=5 => self.deaths_ante_4_5 += 1,
            6..=7 => self.deaths_ante_6_7 += 1,
            _ => self.deaths_ante_8plus += 1,
        }
        if ep.is_boss {
            let key = ep
                .boss_name
                .clone()
                .or_else(|| ep.boss_key.clone())
                .unwrap_or_else(|| "unknown".to_string());
            *self.boss_deaths.entry(key).or_insert(0) += 1;
            self.boss_deaths_total += 1;
        }
        if ep.score_ratio >= 0.8 {
            self.near_losses += 1;
        }
        if ep.score_ratio < 0.5 {
            self.death_ratio_bucket_lt_0_5 += 1;
        } else if ep.score_ratio < 0.8 {
            self.death_ratio_bucket_0_5_to_0_8 += 1;
        } else if ep.score_ratio < 1.0 {
            self.death_ratio_bucket_0_8_to_1_0 += 1;
        } else {
            self.death_ratio_bucket_ge_1_0 += 1;
        }
        *self.death_hands_left.entry(ep.hands_left).or_insert(0) += 1;
        self.oneshot_opportunities_lost += ep.oneshot_opportunities;
        self.missed_oneshot_clears_lost += ep.missed_oneshot_clears;
        if ep.missed_oneshot_clears > 0 {
            self.lost_runs_with_missed_oneshot += 1;
        }
        if ep.reroll_boss_available_decisions > 0 {
            self.reroll_boss_available_lost_runs += 1;
            if ep.reroll_boss_used_decisions == 0 {
                self.reroll_boss_available_unused_lost_runs += 1;
            }
            if ep.is_boss {
                self.reroll_boss_boss_deaths_available += 1;
                if ep.reroll_boss_used_decisions == 0 {
                    self.reroll_boss_boss_deaths_available_unused += 1;
                }
            }
        }
        if ep.reroll_boss_used_decisions > 0 {
            self.reroll_boss_used_lost_runs += 1;
        }
    }

    #[cfg(test)]
    pub(super) fn to_json(&self) -> Value {
        self.to_json_with_panic_resets(self.upstream_panic_resets)
    }

    pub(super) fn to_json_with_panic_resets(&self, total_panics: u64) -> Value {
        let losses_f = self.losses.max(1) as f64;
        let episodes_f = self.episodes_finished.max(1) as f64;
        let available_dec_f = self.reroll_boss_available_decisions.max(1) as f64;
        let available_runs_f = self.reroll_boss_available_runs.max(1) as f64;
        let available_lost_f = self.reroll_boss_available_lost_runs.max(1) as f64;
        let available_boss_deaths_f = self.reroll_boss_boss_deaths_available.max(1) as f64;
        let mut killer_vec: Vec<(&String, &u64)> = self.boss_deaths.iter().collect();
        killer_vec.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let top_killers: Vec<Value> = killer_vec
            .into_iter()
            .take(3)
            .map(|(boss, deaths)| json!({ "boss": boss, "deaths": deaths }))
            .collect();
        let hands_left: BTreeMap<String, u64> = self
            .death_hands_left
            .iter()
            .map(|(&k, &v)| (k.to_string(), v))
            .collect();
        let mut value = json!({
            "scope": "episode_end_rollout_counters",
            "episodes_finished": self.episodes_finished,
            "wins": self.wins,
            "losses": self.losses,
            "truncated": self.truncated,
            "upstream_panic_resets": total_panics,
            "win_rate_pct": (self.wins as f64 / episodes_f) * 100.0,
            "death_ante_buckets": {
                "ante_1_3": self.deaths_ante_1_3,
                "ante_4_5": self.deaths_ante_4_5,
                "ante_6_7": self.deaths_ante_6_7,
                "ante_8plus": self.deaths_ante_8plus,
            },
            "death_ante_bucket_share_pct": {
                "ante_1_3": (self.deaths_ante_1_3 as f64 / losses_f) * 100.0,
                "ante_4_5": (self.deaths_ante_4_5 as f64 / losses_f) * 100.0,
                "ante_6_7": (self.deaths_ante_6_7 as f64 / losses_f) * 100.0,
                "ante_8plus": (self.deaths_ante_8plus as f64 / losses_f) * 100.0,
            },
            "boss_deaths_total": self.boss_deaths_total,
            "boss_death_share_pct": (self.boss_deaths_total as f64 / losses_f) * 100.0,
            "top_killer_bosses": top_killers,
            "boss_deaths_by_name": &self.boss_deaths,
            "near_loss_count": self.near_losses,
            "near_loss_rate_pct": (self.near_losses as f64 / losses_f) * 100.0,
            "score_ratio_buckets": {
                "lt_0.5": self.death_ratio_bucket_lt_0_5,
                "0.5_to_0.8": self.death_ratio_bucket_0_5_to_0_8,
                "0.8_to_1.0": self.death_ratio_bucket_0_8_to_1_0,
                "ge_1.0": self.death_ratio_bucket_ge_1_0,
            },
            "hands_left_at_death": hands_left,
            "reroll_boss_available_decisions": self.reroll_boss_available_decisions,
            "reroll_boss_used_decisions": self.reroll_boss_used_decisions,
            "reroll_boss_used_when_available_rate_pct": (self.reroll_boss_used_decisions as f64 / available_dec_f) * 100.0,
            "reroll_boss_available_runs": self.reroll_boss_available_runs,
            "reroll_boss_used_runs": self.reroll_boss_used_runs,
            "reroll_boss_used_when_available_run_rate_pct": (self.reroll_boss_used_runs as f64 / available_runs_f) * 100.0,
            "reroll_boss_available_lost_runs": self.reroll_boss_available_lost_runs,
            "reroll_boss_used_lost_runs": self.reroll_boss_used_lost_runs,
            "reroll_boss_available_unused_lost_runs": self.reroll_boss_available_unused_lost_runs,
            "reroll_boss_available_unused_lost_rate_pct": (self.reroll_boss_available_unused_lost_runs as f64 / available_lost_f) * 100.0,
            "reroll_boss_boss_deaths_available": self.reroll_boss_boss_deaths_available,
            "reroll_boss_boss_deaths_available_unused": self.reroll_boss_boss_deaths_available_unused,
            "reroll_boss_boss_deaths_available_unused_rate_pct": (self.reroll_boss_boss_deaths_available_unused as f64 / available_boss_deaths_f) * 100.0,
            "missed_oneshot_clear_on_loss_rate_pct": (self.missed_oneshot_clears_lost as f64 / (self.oneshot_opportunities_lost.max(1) as f64)) * 100.0,
            "missed_oneshot_clear_on_loss_lost_opportunities": self.oneshot_opportunities_lost,
            "missed_oneshot_clear_on_loss_missed_clears": self.missed_oneshot_clears_lost,
            "lost_runs_with_missed_oneshot_clear_rate_pct": (self.lost_runs_with_missed_oneshot as f64 / losses_f) * 100.0,
            "economy_won": self.won.economy_json(),
            "economy_lost": self.lost.economy_json(),
            "by_stake_bucket": {
                "white_1": self.stake_white.to_json(),
                "mid_2_7": self.stake_mid.to_json(),
                "gold_8": self.stake_gold.to_json(),
            },
        });
        if !self.by_deck_stake.is_empty() {
            let mut by_deck = serde_json::Map::new();
            for (key, bucket) in &self.by_deck_stake {
                let (deck, stake) = key
                    .rsplit_once(":s")
                    .and_then(|(d, s)| s.parse::<u8>().ok().map(|st| (d, st)))
                    .unwrap_or((key.as_str(), 0));
                by_deck.insert(key.clone(), bucket.to_json(deck, stake));
            }
            if let Some(obj) = value.as_object_mut() {
                obj.insert("by_deck_stake".to_string(), Value::Object(by_deck));
            }
        }
        value
    }
}
