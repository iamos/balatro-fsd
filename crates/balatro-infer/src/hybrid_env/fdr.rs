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

use std::collections::{BTreeMap, VecDeque};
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

/// Staleness weight `rho` in the canonical additive PLR mixture
/// `(1 - rho) * P_S + rho * P_C`. Keeping `rho < 0.5` guarantees that the normalized
/// priority mass strictly dominates the staleness component.
const FDR_STALENESS_MIX_RHO: f64 = 0.25;
/// Upper bound applied to sanitized priority scores before normalization so ring sums
/// stay finite even for adversarial external priority values.
const FDR_PRIORITY_SCORE_CAP: f64 = 1e12;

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
    /// Opt-in PLR weighted snapshot selection (priority * staleness).
    /// Default `false` keeps the exact legacy uniform selection path.
    pub weighted_selection: bool,
}

impl Default for FdrConfig {
    fn default() -> Self {
        Self {
            mix_ratio: 0.0,
            min_ante: 2,
            max_ante: 5,
            ring_cap: 512,
            max_replays: 4,
            weighted_selection: false,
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
    /// Snapshot PLR priority metadata (default 1.0; settable via `set_fdr_priority`).
    pub priority: f64,
    /// Number of ring clock ticks since this snapshot was last captured/restored.
    pub staleness: u32,
    /// Ring clock value when this snapshot was last captured/restored.
    pub last_generation: u64,
    /// Deck metadata captured with the snapshot (if known).
    pub deck: Option<CenterId>,
}

struct PendingFdrSnapshot {
    snapshot: PublicSnapshot,
    source_ante: u8,
    deck: Option<CenterId>,
}

struct FdrSnapshot {
    snapshot: PublicSnapshot,
    source_ante: u8,
    replays: u32,
    priority: f64,
    last_generation: u64,
    deck: Option<CenterId>,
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
    /// Monotonic ring clock advanced on every capture/restore (staleness source).
    generation: u64,
    /// Priority applied to snapshots captured without a matching deck-specific override.
    default_priority: f64,
    /// Per-deck priority overrides (key = canonical deck key).
    deck_priorities: BTreeMap<String, f64>,
}

impl FdrSnapshotRing {
    pub(super) fn new(cap: usize, max_replays: u32) -> Self {
        Self {
            cap,
            max_replays,
            entries: VecDeque::with_capacity(cap),
            stats: FdrRingStats::default(),
            generation: 0,
            default_priority: 1.0,
            deck_priorities: BTreeMap::new(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    pub(super) fn push(&mut self, snapshot: PublicSnapshot, source_ante: u8) {
        self.push_with_deck(snapshot, source_ante, None);
    }

    pub(super) fn push_with_deck(
        &mut self,
        snapshot: PublicSnapshot,
        source_ante: u8,
        deck: Option<CenterId>,
    ) {
        if self.cap == 0 {
            return;
        }
        self.generation = self.generation.saturating_add(1);
        let priority = deck
            .and_then(|d| self.deck_priorities.get(d.key()).copied())
            .unwrap_or(self.default_priority);
        if self.entries.len() >= self.cap {
            self.entries.pop_front();
            self.stats.evicted += 1;
        }
        self.entries.push_back(FdrSnapshot {
            snapshot,
            source_ante,
            replays: 0,
            priority,
            last_generation: self.generation,
            deck,
        });
        self.stats.captured += 1;
    }

    /// Set PLR priority metadata for existing snapshots and future captures.
    /// `deck = None` updates the global default (and all existing entries); `deck = Some(id)`
    /// updates entries captured on that deck and records a future per-deck override.
    /// Returns the number of existing snapshots updated.
    pub(super) fn set_priority(&mut self, priority: f64, deck: Option<CenterId>) -> usize {
        let mut updated = 0usize;
        match deck {
            Some(id) => {
                for entry in &mut self.entries {
                    if entry.deck == Some(id) {
                        entry.priority = priority;
                        updated += 1;
                    }
                }
                self.deck_priorities.insert(id.key().to_string(), priority);
            }
            None => {
                self.default_priority = priority;
                for entry in &mut self.entries {
                    entry.priority = priority;
                    updated += 1;
                }
            }
        }
        updated
    }

    /// Sanitized priority score used by the normalized priority distribution `P_S`.
    /// Non-finite priorities are treated as zero; negative values are clamped to zero.
    /// The `+1` smoothing mirrors the legacy formula and keeps every snapshot selectable.
    #[inline]
    fn priority_mass(priority: f64) -> f64 {
        let sanitized = if priority.is_finite() {
            priority.max(0.0)
        } else {
            0.0
        };
        // Bound the score so a huge external priority cannot overflow the ring sum.
        sanitized.min(FDR_PRIORITY_SCORE_CAP) + 1.0
    }

    /// Staleness score used by the normalized staleness distribution `P_C`.
    /// Bounded to the same `u32` range reported in `FdrRestoreMeta::staleness`.
    #[inline]
    fn staleness_mass(staleness: u64) -> f64 {
        let capped = staleness.min(u64::from(u32::MAX));
        1.0 + capped as f64
    }

    /// `(priority_total, staleness_total)` normalized to finite positive sums.
    fn selection_masses(&self) -> (f64, f64) {
        let mut priority_total = 0.0;
        let mut staleness_total = 0.0;
        for entry in &self.entries {
            priority_total += Self::priority_mass(entry.priority);
            staleness_total +=
                Self::staleness_mass(self.generation.saturating_sub(entry.last_generation));
        }
        (priority_total, staleness_total)
    }

    /// Canonical additive PLR mixture weight:
    /// `(1 - rho) * P_S + rho * P_C` where `P_S` and `P_C` are normalized priority and
    /// staleness distributions. With `rho = 0.25`, priority carries 75% of the mass and
    /// staleness is bounded at 25%, so staleness alone can never overwhelm priority.
    #[inline]
    fn mixed_weight(
        entry: &FdrSnapshot,
        generation: u64,
        priority_total: f64,
        staleness_total: f64,
    ) -> f64 {
        if !priority_total.is_finite()
            || priority_total <= 0.0
            || !staleness_total.is_finite()
            || staleness_total <= 0.0
        {
            return 0.0;
        }
        let priority_prob = Self::priority_mass(entry.priority) / priority_total;
        let staleness_prob = Self::staleness_mass(generation.saturating_sub(entry.last_generation))
            / staleness_total;
        (1.0 - FDR_STALENESS_MIX_RHO) * priority_prob + FDR_STALENESS_MIX_RHO * staleness_prob
    }

    #[cfg(test)]
    fn mixed_weights(&self) -> Vec<f64> {
        let (priority_total, staleness_total) = self.selection_masses();
        self.entries
            .iter()
            .map(|entry| {
                Self::mixed_weight(entry, self.generation, priority_total, staleness_total)
            })
            .collect()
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

    /// Opt-in PLR weighted selection using the canonical additive mixture
    /// `weight_i = (1 - rho) * P_S(i) + rho * P_C(i)` with normalized priority `P_S`
    /// and normalized staleness `P_C` (`rho = 0.25` bounded so priority dominates).
    /// Deterministic given `unit`; falls back to uniform when weights are invalid.
    pub(super) fn pick_index_weighted(&self, unit: f64) -> Option<usize> {
        let n = self.entries.len();
        if n == 0 {
            return None;
        }
        let u = if unit.is_finite() {
            unit.clamp(0.0, 1.0 - f64::EPSILON)
        } else {
            0.0
        };
        let (priority_total, staleness_total) = self.selection_masses();
        let total: f64 = self
            .entries
            .iter()
            .map(|entry| {
                Self::mixed_weight(entry, self.generation, priority_total, staleness_total)
            })
            .sum();
        if !total.is_finite() || total <= 0.0 {
            return self.pick_index(u);
        }
        let target = u * total;
        let mut acc = 0.0;
        for (idx, entry) in self.entries.iter().enumerate() {
            acc += Self::mixed_weight(entry, self.generation, priority_total, staleness_total);
            if target < acc {
                return Some(idx);
            }
        }
        Some(n - 1)
    }

    /// Take a copy of `entries[idx]` for a restore, increment its replay count, and remove it
    /// once `max_replays` restores have been consumed.
    pub(super) fn take_restore(&mut self, idx: usize) -> Option<(PublicSnapshot, FdrRestoreMeta)> {
        let current_generation = self.generation;
        let (snapshot, meta, replays) = {
            let entry = self.entries.get_mut(idx)?;
            entry.replays += 1;
            let staleness = current_generation.saturating_sub(entry.last_generation);
            let meta = FdrRestoreMeta {
                source_ante: entry.source_ante,
                priority: entry.priority,
                staleness: staleness.min(u64::from(u32::MAX)) as u32,
                last_generation: entry.last_generation,
                deck: entry.deck,
            };
            entry.last_generation = current_generation;
            (entry.snapshot.clone(), meta, entry.replays)
        };
        self.generation = self.generation.saturating_add(1);
        self.stats.sampled += 1;
        if self.max_replays == 0 || replays >= self.max_replays {
            self.entries.remove(idx);
            self.stats.expired += 1;
        }
        Some((snapshot, meta))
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
            "weighted_selection": config.weighted_selection,
            "generation": self.generation,
            "default_priority": self.default_priority,
            "deck_priorities": self.deck_priorities,
            "ring_by_deck": self.ring_by_deck(),
        })
    }

    fn ring_by_deck(&self) -> BTreeMap<String, u64> {
        let mut out = BTreeMap::new();
        for entry in &self.entries {
            let key = entry.deck.map_or("unknown", |d| d.key());
            *out.entry(key.to_string()).or_insert(0) += 1;
        }
        out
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

    #[cfg(test)]
    pub(super) fn snapshot_game(&mut self, game: &Game, ante: u32) {
        self.snapshot_game_with_deck(game, ante, None);
    }

    pub(super) fn snapshot_game_with_deck(
        &mut self,
        game: &Game,
        ante: u32,
        deck: Option<CenterId>,
    ) {
        self.pending = Some(PendingFdrSnapshot {
            snapshot: PublicSnapshot::capture_default(game),
            source_ante: ante.min(u32::from(u8::MAX)) as u8,
            deck,
        });
    }

    pub(super) fn finalize_episode(&mut self, done: bool, truncated: bool, won: bool) {
        let Some(pending) = self.pending.take() else {
            return;
        };
        let mut ring = lock_unpoisoned(&self.ring);
        if done && !won {
            ring.push_with_deck(pending.snapshot, pending.source_ante, pending.deck);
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
        "weighted_selection": config.weighted_selection,
        "generation": 0,
        "default_priority": 1.0,
        "deck_priorities": {},
        "ring_by_deck": {},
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
            let picked_idx = if config.weighted_selection {
                ring.pick_index_weighted(pick)
            } else {
                ring.pick_index(pick)
            };
            if let Some(idx) = picked_idx {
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
            weighted_selection: false,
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
            weighted_selection: false,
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
            weighted_selection: false,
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
            weighted_selection: false,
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

    #[test]
    fn weighted_selection_metadata_priority_staleness_and_uniform_default() {
        let mut ring = FdrSnapshotRing::new(4, 10);
        ring.set_priority(10.0, Some(centers::B_RED));
        ring.set_priority(0.0, Some(centers::B_BLUE));
        // Future captures of each deck inherit the per-deck priority override.
        ring.push_with_deck(
            PublicSnapshot::capture_default(&sample_game("WEIGHT_A")),
            2,
            Some(centers::B_RED),
        );
        ring.push_with_deck(
            PublicSnapshot::capture_default(&sample_game("WEIGHT_B")),
            3,
            Some(centers::B_BLUE),
        );
        assert_eq!(ring.len(), 2);
        assert_eq!(ring.entries[0].priority, 10.0);
        assert_eq!(ring.entries[0].last_generation, 1);
        assert_eq!(ring.entries[0].deck, Some(centers::B_RED));
        assert_eq!(ring.entries[1].priority, 0.0);
        assert_eq!(ring.entries[1].last_generation, 2);
        // Additive mixture (rho=0.25):
        // P_S red=11/12, blue=1/12; P_C red=2/3, blue=1/3.
        // w_red = 0.75*(11/12) + 0.25*(2/3) = 0.8541667; w_blue = 0.1458333.
        let weights = ring.mixed_weights();
        assert!((weights[0] - 0.854_166_666_666_666_7).abs() < 1e-12);
        assert!((weights[1] - 0.145_833_333_333_333_33).abs() < 1e-12);
        // Uniform index for unit 0.5 is 1 (blue); weighted picks 0 (red).
        assert_eq!(ring.pick_index(0.5), Some(1));
        assert_eq!(ring.pick_index_weighted(0.5), Some(0));
        assert_eq!(ring.pick_index_weighted(0.85), Some(0));
        assert_eq!(ring.pick_index_weighted(0.9), Some(1));
        assert_eq!(ring.pick_index_weighted(0.99), Some(1));
        assert_eq!(ring.pick_index_weighted(f64::NAN), Some(0));

        // Restoring consumes clock advancement and reports snapshot metadata.
        let (_, meta) = ring.take_restore(0).expect("restore");
        assert_eq!(meta.source_ante, 2);
        assert_eq!(meta.priority, 10.0);
        assert_eq!(meta.staleness, 1);
        assert_eq!(meta.last_generation, 1);
        assert_eq!(meta.deck, Some(centers::B_RED));
        assert_eq!(ring.generation, 3);
        assert_eq!(ring.entries[0].last_generation, 2);
        // Blue now has staleness (3-2)=1 while red was just sampled.
        // P_S red=11/12, blue=1/12; P_C red=1/2, blue=1/2.
        // w_red = 0.75*(11/12)+0.25*0.5 = 0.8125 > w_blue = 0.1875.
        assert_eq!(ring.pick_index_weighted(0.0), Some(0));
        assert_eq!(ring.pick_index_weighted(0.81), Some(0));
        assert_eq!(ring.pick_index_weighted(0.82), Some(1));

        // Global set_priority updates every existing snapshot and the default.
        assert_eq!(ring.set_priority(2.0, None), 2);
        assert_eq!(ring.entries[0].priority, 2.0);
        assert_eq!(ring.entries[1].priority, 2.0);
        assert_eq!(ring.default_priority, 2.0);
        // Per-deck setter updates only matching entries.
        assert_eq!(ring.set_priority(7.0, Some(centers::B_BLUE)), 1);
        assert_eq!(ring.entries[0].priority, 2.0);
        assert_eq!(ring.entries[1].priority, 7.0);

        let stats = ring.stats_json(FdrConfig::default());
        assert_eq!(stats["weighted_selection"], false);
        assert_eq!(stats["generation"], 3);
        assert_eq!(stats["default_priority"], 2.0);
        assert_eq!(stats["deck_priorities"]["b_red"], 10.0);
        assert_eq!(stats["deck_priorities"]["b_blue"], 7.0);
        assert_eq!(stats["ring_by_deck"]["b_red"], 1);
        assert_eq!(stats["ring_by_deck"]["b_blue"], 1);
    }

    #[test]
    fn runtime_captures_deck_metadata_and_weighted_restore_selects_high_priority() {
        let cfg = FdrConfig {
            mix_ratio: 1.0,
            min_ante: 1,
            max_ante: 8,
            ring_cap: 4,
            max_replays: 8,
            weighted_selection: true,
        };
        let mut runtime = FdrRuntime::new(cfg, "FDR_W_", None).expect("runtime");
        let red_game = sample_game("FDR_W_RED");
        let blue_game = Game::new_run(&RunSpec {
            back: centers::B_BLUE,
            stake: 1,
            seed: "FDR_W_BLUE".to_string(),
            challenge: None,
        })
        .expect("blue game");
        // Capture both as pending snapshots and finalize as losses.
        runtime.snapshot_game_with_deck(&red_game, 2, Some(centers::B_RED));
        runtime.finalize_episode(true, false, false);
        runtime.snapshot_game_with_deck(&blue_game, 3, Some(centers::B_BLUE));
        runtime.finalize_episode(true, false, false);
        {
            let mut ring = runtime.ring.lock().unwrap();
            assert_eq!(ring.len(), 2);
            assert_eq!(ring.entries[0].deck, Some(centers::B_RED));
            assert_eq!(ring.entries[1].deck, Some(centers::B_BLUE));
            // Make red much higher priority than blue.
            ring.set_priority(20.0, Some(centers::B_RED));
            ring.set_priority(0.0, Some(centers::B_BLUE));
        }
        let stats = runtime.stats_json();
        assert_eq!(stats["weighted_selection"], true);
        assert_eq!(stats["ring_by_deck"]["b_red"], 1);
        assert_eq!(stats["ring_by_deck"]["b_blue"], 1);
        // Deterministically picks red at unit=0.5 with weighted selection.
        let mut old = None;
        let (game, meta) =
            try_restore_fdr_snapshot(&mut runtime, "FDR_W_NEXT", &mut old, centers::B_RED, 1)
                .expect("restore")
                .expect("snapshot");
        assert_eq!(meta.deck, Some(centers::B_RED));
        assert_eq!(meta.priority, 20.0);
        assert_eq!(meta.source_ante, 2);
        assert_eq!(meta.staleness, 1);
        assert_eq!(game.gs.back, centers::B_RED);
    }

    #[test]
    fn weighted_mixture_weights_are_finite_positive_and_normalized() {
        let mut ring = FdrSnapshotRing::new(8, 4);
        assert!(ring.mixed_weights().is_empty(), "empty ring has no weights");
        assert_eq!(ring.pick_index_weighted(0.5), None);

        ring.set_priority(100.0, Some(centers::B_RED));
        ring.set_priority(0.0, Some(centers::B_BLUE));
        ring.push_with_deck(
            PublicSnapshot::capture_default(&sample_game("MIX_RED")),
            2,
            Some(centers::B_RED),
        );
        ring.push_with_deck(
            PublicSnapshot::capture_default(&sample_game("MIX_BLUE")),
            3,
            Some(centers::B_BLUE),
        );
        // Third entry has the default priority 1.0 and no deck override.
        ring.push_with_deck(
            PublicSnapshot::capture_default(&sample_game("MIX_DEFAULT")),
            4,
            None,
        );
        let weights = ring.mixed_weights();
        assert_eq!(weights.len(), 3);
        assert!(weights.iter().all(|w| w.is_finite() && *w > 0.0));
        let sum: f64 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "mixture weights must sum to 1");
        assert!(weights[0] > weights[1] && weights[0] > weights[2]);
        assert!(
            weights[0] > 0.7,
            "high-priority entry must retain dominant mass, got {}",
            weights[0]
        );

        // Deterministic ordering and total coverage over a unit grid.
        let mut prev = 0usize;
        for step in 0..=1000 {
            let unit = f64::from(step) / 1000.0;
            let idx = ring.pick_index_weighted(unit).expect("index");
            assert!(idx >= prev, "weighted selection must be monotone in unit");
            assert_eq!(idx, ring.pick_index_weighted(unit).expect("repeat"));
            prev = idx;
        }
        assert_eq!(
            ring.pick_index_weighted(f64::NAN),
            ring.pick_index_weighted(0.0)
        );
        assert_eq!(
            ring.pick_index_weighted(f64::INFINITY),
            ring.pick_index_weighted(0.0)
        );
        assert_eq!(
            ring.pick_index_weighted(f64::NEG_INFINITY),
            ring.pick_index_weighted(0.0)
        );
    }

    #[test]
    fn weighted_mixture_staleness_cannot_overwhelm_priority() {
        let mut ring = FdrSnapshotRing::new(4, 4);
        ring.set_priority(0.0, Some(centers::B_BLUE));
        ring.push_with_deck(
            PublicSnapshot::capture_default(&sample_game("STALE_HIGH_PRIORITY")),
            2,
            Some(centers::B_RED),
        );
        ring.entries[0].priority = 100.0;
        ring.push_with_deck(
            PublicSnapshot::capture_default(&sample_game("FRESH_LOW_PRIORITY")),
            3,
            Some(centers::B_BLUE),
        );
        // Priority entry is freshly captured; low-priority entry is maximally stale.
        ring.generation = 1_000_000_000;
        ring.entries[0].last_generation = ring.generation;
        ring.entries[1].last_generation = 0;
        let weights = ring.mixed_weights();
        assert!(weights.iter().all(|w| w.is_finite() && *w > 0.0));
        assert!(
            weights[0] > weights[1],
            "priority must dominate unbounded staleness: {weights:?}"
        );
        assert!(
            weights[1] < FDR_STALENESS_MIX_RHO + 0.02,
            "staleness component is bounded by rho: {weights:?}"
        );
        assert_eq!(ring.pick_index_weighted(0.5), Some(0));
    }

    #[test]
    fn weighted_mixture_sanitizes_negative_nonfinite_and_huge_scores() {
        assert_eq!(FdrSnapshotRing::priority_mass(f64::NAN), 1.0);
        assert_eq!(FdrSnapshotRing::priority_mass(f64::INFINITY), 1.0);
        assert_eq!(FdrSnapshotRing::priority_mass(f64::NEG_INFINITY), 1.0);
        assert_eq!(FdrSnapshotRing::priority_mass(-5.0), 1.0);
        assert_eq!(FdrSnapshotRing::priority_mass(0.0), 1.0);
        assert_eq!(FdrSnapshotRing::priority_mass(10.0), 11.0);
        let huge = FdrSnapshotRing::priority_mass(f64::MAX);
        assert!(huge.is_finite());
        assert_eq!(huge, FDR_PRIORITY_SCORE_CAP + 1.0);
        assert_eq!(FdrSnapshotRing::staleness_mass(0), 1.0);
        assert_eq!(FdrSnapshotRing::staleness_mass(u64::MAX), 4_294_967_296.0);

        let mut ring = FdrSnapshotRing::new(4, 4);
        ring.push(
            PublicSnapshot::capture_default(&sample_game("MIX_SINGLE")),
            2,
        );
        assert_eq!(ring.mixed_weights(), vec![1.0]);
        for unit in [0.0, 0.5, 0.999999] {
            assert_eq!(ring.pick_index_weighted(unit), Some(0));
        }

        ring.set_priority(f64::MAX, None);
        ring.push_with_deck(
            PublicSnapshot::capture_default(&sample_game("MIX_HUGE_A")),
            3,
            None,
        );
        ring.push_with_deck(
            PublicSnapshot::capture_default(&sample_game("MIX_NAN_B")),
            4,
            None,
        );
        ring.entries[2].priority = f64::NAN;
        let weights = ring.mixed_weights();
        assert!(weights.iter().all(|w| w.is_finite() && *w > 0.0));
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(ring.pick_index_weighted(0.25), Some(0));
    }
}
