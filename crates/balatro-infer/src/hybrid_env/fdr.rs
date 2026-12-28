//! Pure-infrastructure Failure-Driven Restart (FDR) snapshot ring for the native env.
//!
//! Snapshots are captured only at decision boundaries inside the configured ante window
//! (Shop entry or the first turn of a blind), kept as one pending candidate per env, and
//! moved into a shared fixed-capacity ring only when that episode ends in a loss. A win or a
//! truncation discards the pending candidate. Only the public `PlayerView` (plus ante metadata)
//! is stored: no raw `Game`, RNG state, or hidden card order is kept in the ring. Restores
//! rebuild a determinized `Game` from that public view under the new episode's seed, then
//! reset the engine RNG and shuffle the hidden remaining draw pile from that fresh seed. No
//! strategy or card-value logic lives here.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use super::{lock_unpoisoned, sanitize_game_sort_ids};

use balatro_core::PhaseKind;
use balatro_core::public_reseed::PublicSnapshot;
use jackdaw_core::area::AreaId;
use jackdaw_core::game::Game;
use jackdaw_core::rng::Rng;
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
        if self.ring_cap > crate::MAX_FDR_RING_CAP {
            return Err(format!(
                "fdr_ring_cap must be <= {}, got {}",
                crate::MAX_FDR_RING_CAP,
                self.ring_cap
            ));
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
    snapshot: PublicSnapshot,
    source_ante: u8,
}

struct FdrSnapshot {
    snapshot: PublicSnapshot,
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

    pub(super) fn push(&mut self, snapshot: PublicSnapshot, source_ante: u8) {
        if self.cap == 0 {
            return;
        }
        if self.entries.len() >= self.cap {
            self.entries.pop_front();
            self.stats.evicted += 1;
        }
        self.entries.push_back(FdrSnapshot {
            snapshot,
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

    /// Take a copy of `entries[idx]` for a restore, increment its replay count, and remove it
    /// once `max_replays` restores have been consumed.
    pub(super) fn take_restore(&mut self, idx: usize) -> Option<(PublicSnapshot, FdrRestoreMeta)> {
        let (snapshot, source_ante, replays) = {
            let entry = self.entries.get_mut(idx)?;
            entry.replays += 1;
            (entry.snapshot.clone(), entry.source_ante, entry.replays)
        };
        self.stats.sampled += 1;
        if self.max_replays == 0 || replays >= self.max_replays {
            self.entries.remove(idx);
            self.stats.expired += 1;
        }
        Some((snapshot, FdrRestoreMeta { source_ante }))
    }

    /// Remove a snapshot whose restore failed so it cannot be retried forever. Matches the
    /// stored public snapshot by equality, which is safe if the ring changed concurrently.
    pub(super) fn discard_failed(&mut self, snapshot: &PublicSnapshot, source_ante: u8) -> bool {
        if let Some(pos) = self
            .entries
            .iter()
            .position(|entry| entry.snapshot == *snapshot && entry.source_ante == source_ante)
        {
            self.entries.remove(pos);
            self.stats.expired += 1;
            return true;
        }
        false
    }

    /// Determinized restore of `entries[idx]` into `dst` under `episode_seed`: rebuild from the
    /// stored public view with the fresh seed, then reset the RNG and reshuffle hidden cards.
    #[cfg(test)]
    pub(super) fn restore_into(
        &mut self,
        idx: usize,
        dst: &mut Game,
        episode_seed: &str,
    ) -> Result<Option<FdrRestoreMeta>, String> {
        let Some((snapshot, meta)) = self.take_restore(idx) else {
            return Ok(None);
        };
        let mut game = match snapshot.restore(episode_seed) {
            Ok(game) => game,
            Err(_) => {
                self.discard_failed(&snapshot, meta.source_ante);
                return Ok(None);
            }
        };
        finalize_fdr_restored_game(&mut game, episode_seed);
        *dst = game;
        Ok(Some(meta))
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
        if !config.enabled() || config.ring_cap > crate::MAX_FDR_RING_CAP {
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
            snapshot: PublicSnapshot::capture_default(game),
            source_ante: ante.min(u32::from(u8::MAX)) as u8,
        });
    }

    pub(super) fn finalize_episode(&mut self, done: bool, truncated: bool, won: bool) {
        let Some(pending) = self.pending.take() else {
            return;
        };
        let mut ring = lock_unpoisoned(&self.ring);
        if done && !won {
            ring.push(pending.snapshot, pending.source_ante);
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

/// Reset the restored run's RNG to a clean stream keyed by `episode_seed` and re-shuffle only
/// the hidden remaining draw pile (`AreaId::Deck`). Visible areas and every public field stay
/// as rebuilt from the public view.
fn finalize_fdr_restored_game(game: &mut Game, episode_seed: &str) {
    game.gs.rng = Rng::new(episode_seed);
    game.gs
        .areas
        .shuffle(AreaId::Deck, &mut game.gs.rng, "shuffle");
    sanitize_game_sort_ids(game);
}

/// Public-State-Only fairness reseed for a restored snapshot: rebuild `game` from its public
/// `PlayerView` under `episode_seed` (resampling hidden face-down cards, unrevealed future
/// rolls, and draw order), then replace every prior RNG stream with a fresh stream keyed by
/// the new episode seed and re-shuffle the hidden remaining draw pile. Public state is
/// preserved exactly.
#[cfg(test)]
pub(super) fn reseed_fdr_restored_game(game: &mut Game, episode_seed: &str) -> bool {
    if balatro_core::public_reseed::reseed_game_from_public_view(game, episode_seed).is_err() {
        return false;
    }
    finalize_fdr_restored_game(game, episode_seed);
    true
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
/// `episode_seed`. The ring lock is held only to pick the public snapshot and update restore
/// bookkeeping; rebuilding the game from the public view with the fresh seed, the RNG reset,
/// and the hidden draw-pile shuffle run after releasing it.
pub(super) fn try_restore_fdr_snapshot(
    fdr: &mut FdrRuntime,
    episode_seed: &str,
    _old_game: &mut Option<Game>,
    _back: CenterId,
    _stake: u8,
) -> Result<Option<(Game, FdrRestoreMeta)>, String> {
    let config = fdr.config;
    let mut state = fdr.rng_state;
    let mut picked = None;
    {
        let mut ring = lock_unpoisoned(&fdr.ring);
        if ring.is_empty() {
            return Ok(None);
        }
        let roll = FdrRuntime::draw_unit(&mut state);
        if roll < config.mix_ratio {
            let pick = FdrRuntime::draw_unit(&mut state);
            if let Some(idx) = ring.pick_index(pick) {
                picked = ring.take_restore(idx);
            }
        }
    }
    fdr.rng_state = state;
    if let Some((snapshot, meta)) = picked {
        match snapshot.restore(episode_seed) {
            Ok(mut game) => {
                finalize_fdr_restored_game(&mut game, episode_seed);
                return Ok(Some((game, meta)));
            }
            Err(_) => {
                // Fail safe: discard the invalid snapshot (never reinsert it) and let the
                // caller fall back to its fresh-seed reset path.
                let mut ring = lock_unpoisoned(&fdr.ring);
                ring.discard_failed(&snapshot, meta.source_ante);
                return Ok(None);
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::action::Action;
    use jackdaw_core::card::Facing;
    use jackdaw_core::rebuild::same_view;
    use jackdaw_core::run::RunSpec;
    use jackdaw_data::{center_by_key, centers};

    const TEST_VIEW_KEY: u64 = 0x5EED_F0D2;

    type HiddenSample = (
        Vec<Option<u8>>,
        Vec<Option<u8>>,
        Option<jackdaw_data::CenterId>,
    );

    fn sample_game(seed: &str) -> Game {
        Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: seed.to_string(),
            challenge: None,
        })
        .expect("new run")
    }

    fn corrupt_public_snapshot() -> PublicSnapshot {
        let mut game = sample_game("FDR_CORRUPT_VIEW");
        game.step(&Action::SelectBlind).expect("select blind");
        let mut view = game.player_view(TEST_VIEW_KEY);
        view.as_object_mut().expect("view object").remove("run");
        PublicSnapshot::from_view(view).expect("metadata-valid corrupt view")
    }

    fn deck_order(game: &Game) -> Vec<u32> {
        game.gs.areas.deck().iter().map(|c| c.sort_id).collect()
    }

    fn hidden_fronts(game: &Game) -> Vec<Option<u8>> {
        game.gs
            .areas
            .hand()
            .iter()
            .map(|c| c.base.map(|b| b.front.0))
            .collect()
    }

    fn deck_fronts(game: &Game) -> Vec<Option<u8>> {
        game.gs
            .areas
            .deck()
            .iter()
            .map(|c| c.base.map(|b| b.front.0))
            .collect()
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
        ring.push(PublicSnapshot::capture_default(&sample_game("RING_A")), 2);
        ring.push(PublicSnapshot::capture_default(&sample_game("RING_B")), 3);
        assert_eq!(ring.len(), 2);
        // Third push evicts the oldest (ante 2), keeping ante 3 then ante 4.
        ring.push(PublicSnapshot::capture_default(&sample_game("RING_C")), 4);
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.stats.evicted, 1);

        let mut dst = sample_game("RING_DST");
        let idx = ring.pick_index(0.0).expect("index");
        let meta = ring
            .restore_into(idx, &mut dst, "RING_SEED_1")
            .expect("restore ok")
            .expect("first restore");
        assert_eq!(meta.source_ante, 3, "oldest surviving entry is ante 3");
        assert_eq!(ring.len(), 2, "one replay keeps the entry alive");
        let idx = ring.pick_index(0.0).expect("index");
        let meta = ring
            .restore_into(idx, &mut dst, "RING_SEED_2")
            .expect("restore ok")
            .expect("second restore");
        assert_eq!(meta.source_ante, 3);
        assert_eq!(ring.len(), 1, "max_replays=2 removes the entry");
        assert_eq!(ring.stats.expired, 1);
        let idx = ring.pick_index(0.0).expect("index");
        let meta = ring
            .restore_into(idx, &mut dst, "RING_SEED_3")
            .expect("restore ok")
            .expect("next entry");
        assert_eq!(meta.source_ante, 4);
        assert_eq!(ring.len(), 1, "ante 4 entry has one replay left");
        let idx = ring.pick_index(0.0).expect("index");
        let meta = ring
            .restore_into(idx, &mut dst, "RING_SEED_4")
            .expect("restore ok")
            .expect("last replay");
        assert_eq!(meta.source_ante, 4);
        assert_eq!(ring.len(), 0);
        assert!(
            ring.restore_into(0, &mut dst, "RING_SEED_5")
                .expect("restore ok")
                .is_none()
        );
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
        runtime
            .ring
            .lock()
            .unwrap()
            .push(PublicSnapshot::capture_default(&src), 4);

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
    fn restore_from_public_view_preserves_public_state_and_resamples_hidden_state() {
        let mut src = sample_game("FDR_HIDDEN_SRC");
        src.step(&Action::SelectBlind).expect("select blind");
        let hand_ids: Vec<u32> = src.gs.areas.hand().iter().map(|c| c.sort_id).collect();
        for id in hand_ids {
            let card = src.gs.areas.card_mut(id).expect("hand card");
            card.facing = Facing::Back;
            card.wheel_flipped = true;
        }
        let hidden_voucher = center_by_key("v_blank").expect("voucher");
        src.gs.current_round.voucher = Some(hidden_voucher);
        let original_view = src.player_view(TEST_VIEW_KEY);
        let original_hidden = hidden_fronts(&src);
        let original_deck = deck_fronts(&src);
        let original_voucher = src.gs.current_round.voucher;

        let cfg = FdrConfig {
            mix_ratio: 1.0,
            min_ante: 2,
            max_ante: 5,
            ring_cap: 4,
            max_replays: 64,
        };
        let mut runtime = FdrRuntime::new(cfg, "FDR_HIDDEN_", None).expect("enabled runtime");
        runtime.snapshot_game(&src, 3);
        runtime.finalize_episode(true, false, false);
        assert_eq!(runtime.ring.lock().unwrap().len(), 1);

        let mut old = None;
        let mut samples: Vec<HiddenSample> = Vec::new();
        let mut distinct_snapshots = std::collections::HashSet::new();
        for i in 0..16 {
            let seed = format!("FDR_HIDDEN_SEED_{i}");
            let (game, meta) =
                try_restore_fdr_snapshot(&mut runtime, &seed, &mut old, centers::B_RED, 1)
                    .expect("restore result")
                    .expect("restored snapshot");
            assert_eq!(meta.source_ante, 3);
            assert_eq!(game.gs.rng.seed_str(), seed);
            assert!(
                same_view(&original_view, &game.player_view(TEST_VIEW_KEY)),
                "restore {i} must preserve every public field"
            );
            let sample = (
                hidden_fronts(&game),
                deck_fronts(&game),
                game.gs.current_round.voucher,
            );
            assert_ne!(
                sample.0, original_hidden,
                "restore {i} leaked the original hidden face-down card identities"
            );
            assert_ne!(
                sample.1, original_deck,
                "restore {i} leaked the original hidden draw order"
            );
            distinct_snapshots.insert(game.snapshot().to_string());
            samples.push(sample);
        }
        assert!(
            samples.iter().any(|s| s.0 != samples[0].0),
            "different episode seeds must vary hidden face-down identities"
        );
        assert!(
            samples.iter().any(|s| s.1 != samples[0].1),
            "different episode seeds must vary hidden draw order"
        );
        assert!(
            samples.iter().any(|s| s.2 != original_voucher),
            "restore leaked the original unrevealed voucher"
        );
        assert!(
            samples.iter().any(|s| s.2 != samples[0].2),
            "different episode seeds must vary the unrevealed voucher"
        );
        assert!(
            distinct_snapshots.len() > 1,
            "different episode seeds must produce different hidden states"
        );

        // Same episode seed deterministically reproduces the same hidden state.
        let mut old = None;
        let (a, _) =
            try_restore_fdr_snapshot(&mut runtime, "FDR_HIDDEN_DET", &mut old, centers::B_RED, 1)
                .expect("restore result")
                .expect("restored a");
        let (b, _) =
            try_restore_fdr_snapshot(&mut runtime, "FDR_HIDDEN_DET", &mut old, centers::B_RED, 1)
                .expect("restore result")
                .expect("restored b");
        assert_eq!(a.snapshot(), b.snapshot());
    }

    #[test]
    fn restore_error_discards_failed_snapshot_and_returns_none() {
        let cfg = FdrConfig {
            mix_ratio: 1.0,
            min_ante: 2,
            max_ante: 5,
            ring_cap: 4,
            max_replays: 4,
        };
        let mut runtime = FdrRuntime::new(cfg, "FDR_CORRUPT_", None).expect("enabled runtime");
        let corrupt = corrupt_public_snapshot();
        assert!(corrupt.restore("FDR_CORRUPT_CHECK").is_err());
        runtime.ring.lock().unwrap().push(corrupt, 3);

        let mut old = Some(sample_game("FDR_CORRUPT_OLD"));
        let restored =
            try_restore_fdr_snapshot(&mut runtime, "FDR_CORRUPT_NEW", &mut old, centers::B_RED, 1)
                .expect("restore failure must not propagate Err");
        assert!(restored.is_none());
        assert_eq!(
            runtime.ring.lock().unwrap().len(),
            0,
            "failed snapshot must be discarded even with replays remaining"
        );
        assert!(old.is_some(), "old game must be retained for fallback");
        let stats = runtime.stats_json();
        assert_eq!(stats["sampled"], 1);
        assert_eq!(stats["expired"], 1);
        assert_eq!(stats["ring_len"], 0);

        // No retry loop: the next reset sees an empty ring and returns Ok(None).
        let mut old = None;
        let restored = try_restore_fdr_snapshot(
            &mut runtime,
            "FDR_CORRUPT_NEXT",
            &mut old,
            centers::B_RED,
            1,
        )
        .expect("empty ring restore must stay Ok(None)");
        assert!(restored.is_none());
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
