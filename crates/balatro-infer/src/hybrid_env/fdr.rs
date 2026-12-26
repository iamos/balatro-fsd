//! Pure-infrastructure Failure-Driven Restart (FDR) snapshot ring for the native env.
//!
//! Snapshots are captured only at decision boundaries inside the configured ante window
//! (Shop entry or the first turn of a blind), kept as one pending candidate per env, and
//! moved into a shared fixed-capacity ring only when that episode ends in a loss. A win or
//! truncation discards the pending candidate. Restores copy the saved `Game` with
//! `Game::clone_from`, then re-seed the engine RNG with the new episode's seed and shuffle the
//! remaining hidden draw pile using that fresh RNG stream. No strategy or card-value logic
//! lives here.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use super::lock_unpoisoned;

use balatro_core::PhaseKind;
use jackdaw_core::area::AreaId;
use jackdaw_core::game::Game;
use jackdaw_core::rng::Rng;
use jackdaw_core::run::RunSpec;
use jackdaw_data::CenterId;
use serde_json::{Value, json};

use super::stable_seed_u64;

/// Runtime configuration for Rust-internal Failure-Driven Restart.
#[derive(Clone, Copy, Debug)]
pub struct FdrConfig {
    /// Probability of restoring a buffered snapshot on an eligible reset. `0.0` is OFF.
    pub mix_ratio: f64,
    /// Inclusive lower bound on the snapshot's ante.
    pub min_ante: u8,
    /// Inclusive upper bound on the snapshot's ante.
    pub max_ante: u8,
    /// Fixed ring-buffer capacity (stored snapshots).
    pub ring_cap: usize,
    /// Maximum number of times one stored snapshot may be restored.
    pub max_replays: u32,
}

impl Default for FdrConfig {
    fn default() -> Self {
        Self {
            mix_ratio: 0.0,
            min_ante: 2,
            max_ante: 5,
            ring_cap: 512,
            max_replays: 4,
        }
    }
}

impl FdrConfig {
    /// Validate configuration values coming from Python / external callers.
    pub fn validated(self) -> Result<Self, String> {
        if !self.mix_ratio.is_finite() || !(0.0..=1.0).contains(&self.mix_ratio) {
            return Err(format!(
                "fdr_mix_ratio must be finite and in [0, 1], got {}",
                self.mix_ratio
            ));
        }
        if !(1..=8).contains(&self.min_ante) || !(1..=8).contains(&self.max_ante) {
            return Err(format!(
                "fdr ante bounds must be in 1..=8, got {}..={}",
                self.min_ante, self.max_ante
            ));
        }
        if self.min_ante > self.max_ante {
            return Err(format!(
                "fdr_min_ante ({}) must be <= fdr_max_ante ({})",
                self.min_ante, self.max_ante
            ));
        }
        if self.ring_cap == 0 {
            return Err("fdr_ring_cap must be >= 1".to_string());
        }
        if self.max_replays == 0 {
            return Err("fdr_max_replays must be >= 1".to_string());
        }
        Ok(self)
    }

    /// FDR is active only when the mixing probability is positive and the ring is usable.
    #[inline]
    pub fn enabled(&self) -> bool {
        self.mix_ratio > 0.0
            && self.ring_cap > 0
            && self.max_replays > 0
            && self.min_ante <= self.max_ante
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FdrRestoreMeta {
    pub source_ante: u8,
}

struct PendingFdrSnapshot {
    game: Game,
    source_ante: u8,
}

struct FdrSnapshot {
    game: Game,
    source_ante: u8,
    replays: u32,
}

#[derive(Clone, Copy, Default)]
struct FdrRingStats {
    captured: u64,
    sampled: u64,
    expired: u64,
    evicted: u64,
    discarded_wins: u64,
    discarded_truncated: u64,
}

pub(super) struct FdrSnapshotRing {
    cap: usize,
    max_replays: u32,
    entries: VecDeque<FdrSnapshot>,
    stats: FdrRingStats,
}

impl FdrSnapshotRing {
    pub(super) fn new(cap: usize, max_replays: u32) -> Self {
        Self {
            cap,
            max_replays,
            entries: VecDeque::with_capacity(cap),
            stats: FdrRingStats::default(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn push(&mut self, game: Game, source_ante: u8) {
        if self.cap == 0 {
            return;
        }
        let mut game = game;
        sanitize_game_sort_ids(&mut game);
        if self.entries.len() >= self.cap {
            self.entries.pop_front();
            self.stats.evicted += 1;
        }
        self.entries.push_back(FdrSnapshot {
            game,
            source_ante,
            replays: 0,
        });
        self.stats.captured += 1;
    }

    pub(super) fn note_discarded_win(&mut self) {
        self.stats.discarded_wins += 1;
    }

    pub(super) fn note_discarded_truncated(&mut self) {
        self.stats.discarded_truncated += 1;
    }

    pub(super) fn pick_index(&self, unit: f64) -> Option<usize> {
        let n = self.entries.len();
        if n == 0 {
            return None;
        }
        let u = if unit.is_finite() {
            unit.clamp(0.0, 1.0 - f64::EPSILON)
        } else {
            0.0
        };
        Some(((u * n as f64) as usize).min(n - 1))
    }

    /// Restore `entries[idx]` into `dst` via `Game::clone_from`, increment its replay count,
    /// and remove it once `max_replays` restores have been consumed.
    pub(super) fn restore_into(&mut self, idx: usize, dst: &mut Game) -> Option<FdrRestoreMeta> {
        let (source_ante, replays) = {
            let entry = self.entries.get_mut(idx)?;
            dst.clone_from(&entry.game);
            sanitize_game_sort_ids(dst);
            entry.replays += 1;
            (entry.source_ante, entry.replays)
        };
        self.stats.sampled += 1;
        if self.max_replays == 0 || replays >= self.max_replays {
            self.entries.remove(idx);
            self.stats.expired += 1;
        }
        Some(FdrRestoreMeta { source_ante })
    }

    pub(super) fn stats_json(&self, config: FdrConfig) -> Value {
        json!({
            "enabled": config.enabled(),
            "mix_ratio": config.mix_ratio,
            "min_ante": config.min_ante,
            "max_ante": config.max_ante,
            "ring_cap": self.cap,
            "max_replays": self.max_replays,
            "ring_len": self.entries.len(),
            "captured": self.stats.captured,
            "sampled": self.stats.sampled,
            "expired": self.stats.expired,
            "evicted": self.stats.evicted,
            "discarded_wins": self.stats.discarded_wins,
            "discarded_truncated": self.stats.discarded_truncated,
        })
    }
}

pub(super) struct FdrRuntime {
    pub(super) config: FdrConfig,
    pub(super) ring: Arc<Mutex<FdrSnapshotRing>>,
    rng_state: u64,
    pending: Option<PendingFdrSnapshot>,
}

impl FdrRuntime {
    pub(super) fn new(
        config: FdrConfig,
        seed_prefix: &str,
        shared_ring: Option<Arc<Mutex<FdrSnapshotRing>>>,
    ) -> Option<Self> {
        if !config.enabled() {
            return None;
        }
        let ring = shared_ring.unwrap_or_else(|| {
            Arc::new(Mutex::new(FdrSnapshotRing::new(
                config.ring_cap,
                config.max_replays,
            )))
        });
        Some(Self {
            config,
            ring,
            rng_state: stable_seed_u64(&format!("{seed_prefix}FDR")),
            pending: None,
        })
    }

    #[inline]
    fn draw_unit(state: &mut u64) -> f64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    pub(super) fn pending_source_ante(&self) -> Option<u8> {
        self.pending.as_ref().map(|p| p.source_ante)
    }

    pub(super) fn clear_pending(&mut self) {
        self.pending = None;
    }

    pub(super) fn stats_json(&self) -> Value {
        let mut value = lock_unpoisoned(&self.ring).stats_json(self.config);
        let pending_ante = self.pending_source_ante();
        if let Some(obj) = value.as_object_mut() {
            obj.insert("pending".to_string(), Value::Bool(pending_ante.is_some()));
            obj.insert(
                "pending_source_ante".to_string(),
                pending_ante.map_or(Value::Null, Value::from),
            );
        }
        value
    }

    pub(super) fn snapshot_game(&mut self, game: &Game, ante: u32) {
        self.pending = Some(PendingFdrSnapshot {
            game: game.clone(),
            source_ante: ante.min(u32::from(u8::MAX)) as u8,
        });
    }

    pub(super) fn finalize_episode(&mut self, done: bool, truncated: bool, won: bool) {
        let Some(pending) = self.pending.take() else {
            return;
        };
        let mut ring = lock_unpoisoned(&self.ring);
        if done && !won {
            ring.push(pending.game, pending.source_ante);
        } else if truncated {
            ring.note_discarded_truncated();
        } else {
            ring.note_discarded_win();
        }
    }
}

/// Capture-timing predicate: Shop entry or the first turn of a blind, inside `[min, max]`.
#[inline]
pub(super) fn should_capture_fdr_snapshot(
    prev_phase: PhaseKind,
    next_phase: PhaseKind,
    ante: u32,
    hands_played: f64,
    config: &FdrConfig,
) -> bool {
    if ante < u32::from(config.min_ante) || ante > u32::from(config.max_ante) {
        return false;
    }
    let shop_entry = next_phase == PhaseKind::Shop && prev_phase != PhaseKind::Shop;
    let blind_first_turn = next_phase == PhaseKind::SelectingHand
        && prev_phase != PhaseKind::SelectingHand
        && hands_played <= 0.0;
    shop_entry || blind_first_turn
}

/// Ensure `game.gs.sim.next_sort_id` stays strictly above every card `sort_id` across ALL
/// areas (playing + non-playing) and `pending_deck_bottom`, preventing upstream unchecked
/// bitmap indexing panics such as `jackdaw-core/src/round.rs:275:17`.
pub(super) fn sanitize_game_sort_ids(game: &mut Game) {
    let mut max_sort_id = 0u32;
    for area in AreaId::ALL {
        for c in game.gs.areas.get(area).iter() {
            if c.sort_id > max_sort_id {
                max_sort_id = c.sort_id;
            }
        }
    }
    for c in &game.gs.sim.pending_deck_bottom {
        if c.sort_id > max_sort_id {
            max_sort_id = c.sort_id;
        }
    }
    if game.gs.sim.next_sort_id <= max_sort_id {
        game.gs.sim.next_sort_id = max_sort_id.saturating_add(1);
    }
}

/// Public-State-Only fairness reseed for a restored snapshot: replace every prior RNG stream
/// with a fresh stream keyed by the new episode seed, then re-shuffle only the hidden remaining
/// draw pile (`AreaId::Deck`) using that fresh seed. Card sets and all visible/public areas
/// (hand, jokers, shop inventory, blind) are left exactly as captured.
pub(super) fn reseed_fdr_restored_game(game: &mut Game, episode_seed: &str) {
    game.gs.rng = Rng::new(episode_seed);
    game.gs
        .areas
        .shuffle(AreaId::Deck, &mut game.gs.rng, "shuffle");
    sanitize_game_sort_ids(game);
}

pub(super) fn fdr_disabled_stats_json(config: FdrConfig) -> Value {
    json!({
        "enabled": false,
        "mix_ratio": config.mix_ratio,
        "min_ante": config.min_ante,
        "max_ante": config.max_ante,
        "ring_cap": config.ring_cap,
        "max_replays": config.max_replays,
        "ring_len": 0,
        "captured": 0,
        "sampled": 0,
        "expired": 0,
        "evicted": 0,
        "discarded_wins": 0,
        "discarded_truncated": 0,
        "pending": false,
        "pending_source_ante": Value::Null,
    })
}

/// Try to restore a buffered snapshot for the reset that is starting a new episode seeded with
/// `episode_seed`. The ring lock is held only for the clone/restore bookkeeping; the RNG reseed
/// and hidden draw-pile shuffle run after releasing it.
pub(super) fn try_restore_fdr_snapshot(
    fdr: &mut FdrRuntime,
    episode_seed: &str,
    old_game: &mut Option<Game>,
    back: CenterId,
    stake: u8,
) -> Result<Option<(Game, FdrRestoreMeta)>, String> {
    let config = fdr.config;
    let mut state = fdr.rng_state;
    let mut restored: Option<(Game, FdrRestoreMeta)> = None;
    {
        let mut ring = lock_unpoisoned(&fdr.ring);
        if ring.is_empty() {
            return Ok(None);
        }
        let roll = FdrRuntime::draw_unit(&mut state);
        if roll < config.mix_ratio {
            let pick = FdrRuntime::draw_unit(&mut state);
            if let Some(idx) = ring.pick_index(pick) {
                let mut target = match old_game.take() {
                    Some(game) => game,
                    None => Game::new_run(&RunSpec {
                        back,
                        stake,
                        seed: episode_seed.to_string(),
                        challenge: None,
                    })?,
                };
                match ring.restore_into(idx, &mut target) {
                    Some(meta) => restored = Some((target, meta)),
                    None => *old_game = Some(target),
                }
            }
        }
    }
    fdr.rng_state = state;
    if let Some((mut game, _meta)) = restored.take() {
        reseed_fdr_restored_game(&mut game, episode_seed);
        return Ok(Some((game, _meta)));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_data::centers;

    fn sample_game(seed: &str) -> Game {
        Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: seed.to_string(),
            challenge: None,
        })
        .expect("new run")
    }

    fn deck_order(game: &Game) -> Vec<u32> {
        game.gs.areas.deck().iter().map(|c| c.sort_id).collect()
    }

    #[test]
    fn capture_predicate_only_fires_at_shop_entry_or_blind_first_turn_in_ante_window() {
        let cfg = FdrConfig {
            mix_ratio: 1.0,
            min_ante: 2,
            max_ante: 5,
            ring_cap: 4,
            max_replays: 2,
        };
        // Shop entry inside the window.
        assert!(should_capture_fdr_snapshot(
            PhaseKind::SelectingHand,
            PhaseKind::Shop,
            2,
            0.0,
            &cfg
        ));
        assert!(should_capture_fdr_snapshot(
            PhaseKind::RoundEval,
            PhaseKind::Shop,
            5,
            0.0,
            &cfg
        ));
        // Already in Shop is not a new Shop entry.
        assert!(!should_capture_fdr_snapshot(
            PhaseKind::Shop,
            PhaseKind::Shop,
            3,
            0.0,
            &cfg
        ));
        // Blind first turn (SelectingHand entered with zero hands played).
        assert!(should_capture_fdr_snapshot(
            PhaseKind::BlindSelect,
            PhaseKind::SelectingHand,
            2,
            0.0,
            &cfg
        ));
        assert!(should_capture_fdr_snapshot(
            PhaseKind::BlindSelect,
            PhaseKind::SelectingHand,
            5,
            0.0,
            &cfg
        ));
        // Mid-blind SelectingHand continuation must not overwrite a pending snapshot.
        assert!(!should_capture_fdr_snapshot(
            PhaseKind::SelectingHand,
            PhaseKind::SelectingHand,
            3,
            0.0,
            &cfg
        ));
        assert!(!should_capture_fdr_snapshot(
            PhaseKind::BlindSelect,
            PhaseKind::SelectingHand,
            3,
            1.0,
            &cfg
        ));
        // Outside the ante window.
        assert!(!should_capture_fdr_snapshot(
            PhaseKind::SelectingHand,
            PhaseKind::Shop,
            1,
            0.0,
            &cfg
        ));
        assert!(!should_capture_fdr_snapshot(
            PhaseKind::SelectingHand,
            PhaseKind::Shop,
            6,
            0.0,
            &cfg
        ));
        // Non-trigger phase transitions.
        assert!(!should_capture_fdr_snapshot(
            PhaseKind::Shop,
            PhaseKind::PackOpening,
            3,
            0.0,
            &cfg
        ));
        assert!(!should_capture_fdr_snapshot(
            PhaseKind::SelectingHand,
            PhaseKind::Shop,
            0,
            0.0,
            &cfg
        ));
    }

    #[test]
    fn ring_evicts_oldest_fifo_and_expires_at_max_replays() {
        let mut ring = FdrSnapshotRing::new(2, 2);
        ring.push(sample_game("RING_A"), 2);
        ring.push(sample_game("RING_B"), 3);
        assert_eq!(ring.len(), 2);
        // Third push evicts the oldest (ante 2), keeping ante 3 then ante 4.
        ring.push(sample_game("RING_C"), 4);
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.stats.evicted, 1);

        let mut dst = sample_game("RING_DST");
        let idx = ring.pick_index(0.0).expect("index");
        let meta = ring.restore_into(idx, &mut dst).expect("first restore");
        assert_eq!(meta.source_ante, 3, "oldest surviving entry is ante 3");
        assert_eq!(ring.len(), 2, "one replay keeps the entry alive");
        let idx = ring.pick_index(0.0).expect("index");
        let meta = ring.restore_into(idx, &mut dst).expect("second restore");
        assert_eq!(meta.source_ante, 3);
        assert_eq!(ring.len(), 1, "max_replays=2 removes the entry");
        assert_eq!(ring.stats.expired, 1);
        let idx = ring.pick_index(0.0).expect("index");
        let meta = ring.restore_into(idx, &mut dst).expect("next entry");
        assert_eq!(meta.source_ante, 4);
        assert_eq!(ring.len(), 1, "ante 4 entry has one replay left");
        let idx = ring.pick_index(0.0).expect("index");
        let meta = ring.restore_into(idx, &mut dst).expect("last replay");
        assert_eq!(meta.source_ante, 4);
        assert_eq!(ring.len(), 0);
        assert!(ring.restore_into(0, &mut dst).is_none());
        assert_eq!(ring.stats.sampled, 4);
    }

    #[test]
    fn restore_reseeds_rng_and_reshuffles_hidden_deck_deterministically() {
        let src = sample_game("FDR_OLD_SEED");
        // Advance the source RNG so it has a populated stream table from the old run.
        let mut src = src;
        src.gs
            .areas
            .shuffle(AreaId::Deck, &mut src.gs.rng, "shuffle");
        let src_order = deck_order(&src);
        let src_seed = src.gs.rng.seed_str().to_string();

        let mut dst_a = sample_game("FDR_DST_A");
        dst_a.clone_from(&src);
        reseed_fdr_restored_game(&mut dst_a, "FDR_NEW_EPISODE_A");
        assert_eq!(dst_a.gs.rng.seed_str(), "FDR_NEW_EPISODE_A");
        assert_ne!(dst_a.gs.rng.seed_str(), src_seed);
        assert_eq!(dst_a.gs.rng.stream_count(), 1);
        assert!(dst_a.gs.rng.stream("shuffle").is_some());
        assert_ne!(
            deck_order(&dst_a),
            src_order,
            "hidden draw pile must be re-shuffled"
        );

        let mut dst_b = sample_game("FDR_DST_B");
        dst_b.clone_from(&src);
        reseed_fdr_restored_game(&mut dst_b, "FDR_NEW_EPISODE_A");
        assert_eq!(
            deck_order(&dst_a),
            deck_order(&dst_b),
            "same episode seed must reproduce the same hidden shuffle"
        );

        let mut dst_c = sample_game("FDR_DST_C");
        dst_c.clone_from(&src);
        reseed_fdr_restored_game(&mut dst_c, "FDR_NEW_EPISODE_B");
        assert_ne!(
            deck_order(&dst_a),
            deck_order(&dst_c),
            "different episode seeds must produce different hidden shuffles"
        );
    }

    #[test]
    fn restore_via_ring_uses_new_episode_seed_and_updates_stats() {
        let cfg = FdrConfig {
            mix_ratio: 1.0,
            min_ante: 2,
            max_ante: 5,
            ring_cap: 4,
            max_replays: 3,
        };
        let mut runtime = FdrRuntime::new(cfg, "FDR_UT_", None).expect("enabled runtime");
        let src = sample_game("FDR_RING_SRC");
        let src_order = deck_order(&src);
        runtime.ring.lock().unwrap().push(src, 4);

        let mut old = None;
        let (game, meta) =
            try_restore_fdr_snapshot(&mut runtime, "FDR_RING_NEW", &mut old, centers::B_RED, 1)
                .expect("restore result")
                .expect("restored snapshot");
        assert_eq!(meta.source_ante, 4);
        assert_eq!(game.gs.rng.seed_str(), "FDR_RING_NEW");
        assert_ne!(deck_order(&game), src_order);
        let stats = runtime.stats_json();
        assert_eq!(stats["sampled"], 1);
        assert_eq!(stats["ring_len"], 1);
        assert_eq!(stats["pending"], false);

        // Empty ring must return None without drawing or allocating a fresh game.
        runtime.ring.lock().unwrap().entries.clear();
        let mut old = None;
        assert!(
            try_restore_fdr_snapshot(&mut runtime, "FDR_RING_NEW2", &mut old, centers::B_RED, 1)
                .expect("empty ring")
                .is_none()
        );
    }

    #[test]
    fn default_config_is_disabled_and_allocates_no_runtime() {
        let cfg = FdrConfig::default();
        assert!(!cfg.enabled());
        assert!(FdrRuntime::new(cfg, "FDR_OFF_", None).is_none());
        assert!(cfg.validated().is_ok());

        let bad = FdrConfig {
            mix_ratio: 1.5,
            ..FdrConfig::default()
        };
        assert!(bad.validated().is_err());
    }
}
