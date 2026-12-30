//! Batched `NativeEvalArenaCore` driver and JSON summary emission.

use super::*;
use crate::{
    MAX_CLOSED_LOOP_WORLDS, MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE, MAX_LOOKAHEAD_CANDIDATES,
};
use std::sync::atomic::AtomicU64;

use balatro_core::public_reseed::{DEFAULT_VIEW_KEY, PublicSnapshot};

pub(super) fn percentile_u32(sorted: &[u32], p: f64) -> u32 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub(super) fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Multi-slot batched evaluation arena running entirely in Rust threads with batched model inference.
pub struct NativeEvalArenaCore {
    pub(super) slots: Vec<EvalSlot>,
    pub(super) active_slot_indices: Vec<usize>,
    pub(super) slot_pointer_actions: Vec<Option<(usize, usize, u32, u32)>>,
    pub(super) slot_actions: Vec<Option<usize>>,
    pub(super) slot_cards: Vec<Option<u32>>,
    pub(super) slot_followups: Vec<Option<i64>>,
    pub(super) next_seed_idx: AtomicUsize,
    pub(super) n_games: usize,
    pub(super) seed_offset: usize,
    pub(super) seed_prefix: String,
    pub(super) hard_seeds: Vec<String>,
    pub(super) stake: u8,
    pub(super) back: CenterId,
    pub(super) max_steps: u64,
    pub(super) num_macro_actions: usize,
    pub(super) stop_on_win: bool,
    pub(super) optimize_order: bool,
    pub(super) token_version: TokenVersion,
    pub(super) n_threads: usize,
    pub(super) latencies_ms: Vec<f64>,
    pub(super) encode_ns_total: AtomicU64,
    pub(super) encode_calls: AtomicU64,
    pub(super) step_physics_ns_total: AtomicU64,
    pub(super) step_physics_calls: AtomicU64,
    pub(super) t0: Instant,
}

impl NativeEvalArenaCore {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_games: usize,
        seed_offset: usize,
        seed_prefix: String,
        stake: u8,
        n_slots: usize,
        n_threads: usize,
        max_steps: u64,
        num_macro_actions: usize,
        stop_on_win: bool,
    ) -> Result<Self, String> {
        Self::new_with_order(
            n_games,
            seed_offset,
            seed_prefix,
            stake,
            n_slots,
            n_threads,
            max_steps,
            num_macro_actions,
            stop_on_win,
            false,
            TokenVersion::V7,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_order(
        n_games: usize,
        seed_offset: usize,
        seed_prefix: String,
        stake: u8,
        n_slots: usize,
        n_threads: usize,
        max_steps: u64,
        num_macro_actions: usize,
        stop_on_win: bool,
        optimize_order: bool,
        token_version: TokenVersion,
    ) -> Result<Self, String> {
        Self::new_with_order_and_back(
            n_games,
            seed_offset,
            seed_prefix,
            stake,
            n_slots,
            n_threads,
            max_steps,
            num_macro_actions,
            stop_on_win,
            optimize_order,
            token_version,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_order_and_back(
        n_games: usize,
        seed_offset: usize,
        seed_prefix: String,
        stake: u8,
        n_slots: usize,
        n_threads: usize,
        max_steps: u64,
        num_macro_actions: usize,
        stop_on_win: bool,
        optimize_order: bool,
        token_version: TokenVersion,
        back: Option<CenterId>,
    ) -> Result<Self, String> {
        Self::new_with_order_back_and_seeds(
            n_games,
            seed_offset,
            seed_prefix,
            stake,
            n_slots,
            n_threads,
            max_steps,
            num_macro_actions,
            stop_on_win,
            optimize_order,
            token_version,
            back,
            Vec::new(),
        )
    }

    /// Same as `new_with_order_and_back`, but when `hard_seeds` is non-empty the arena runs
    /// exactly those seed strings in order instead of the contiguous `seed_prefix + seed_offset`
    /// range. This is used by post-game review chunk replay over arbitrary lost-seed subsets.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_order_back_and_seeds(
        n_games: usize,
        seed_offset: usize,
        seed_prefix: String,
        stake: u8,
        n_slots: usize,
        n_threads: usize,
        max_steps: u64,
        num_macro_actions: usize,
        stop_on_win: bool,
        optimize_order: bool,
        token_version: TokenVersion,
        back: Option<CenterId>,
        hard_seeds: Vec<String>,
    ) -> Result<Self, String> {
        let back = back.unwrap_or(centers::B_RED);
        let n_games = if hard_seeds.is_empty() {
            n_games.max(1)
        } else {
            hard_seeds.len()
        };
        if n_games > crate::MAX_ENV_COUNT || n_slots > crate::MAX_ENV_COUNT {
            return Err(format!(
                "n_games and n_slots must be <= {}, got n_games={n_games} n_slots={n_slots}",
                crate::MAX_ENV_COUNT
            ));
        }
        if n_threads > crate::MAX_THREAD_COUNT {
            return Err(format!(
                "n_threads must be <= {}, got {n_threads}",
                crate::MAX_THREAD_COUNT
            ));
        }
        if hard_seeds.iter().any(|seed| seed.is_empty()) {
            return Err("hard_seeds must contain non-empty seed strings".to_string());
        }
        let n_slots = n_slots.clamp(1, n_games);
        let n_threads = n_threads.max(1).min(n_slots);
        let num_macro_actions = num_macro_actions.clamp(1, NUM_MACRO_ACTIONS);

        let mut arena = Self {
            slots: (0..n_slots)
                .map(|_| {
                    let mut slot = EvalSlot::new();
                    slot.optimize_order = optimize_order;
                    slot.token_version = token_version;
                    slot.token = EntityTokens::zeroed_for(token_version);
                    slot
                })
                .collect(),
            active_slot_indices: Vec::with_capacity(n_slots),
            slot_pointer_actions: vec![None; n_slots],
            slot_actions: vec![None; n_slots],
            slot_cards: vec![None; n_slots],
            slot_followups: vec![None; n_slots],
            next_seed_idx: AtomicUsize::new(0),
            n_games,
            seed_offset,
            seed_prefix,
            hard_seeds,
            stake,
            back,
            max_steps,
            num_macro_actions,
            stop_on_win,
            optimize_order,
            token_version,
            n_threads,
            latencies_ms: Vec::with_capacity(2048),
            encode_ns_total: AtomicU64::new(0),
            encode_calls: AtomicU64::new(0),
            step_physics_ns_total: AtomicU64::new(0),
            step_physics_calls: AtomicU64::new(0),
            t0: Instant::now(),
        };

        let chunk_size = arena.slots.len().div_ceil(arena.n_threads);
        let next_idx = &arena.next_seed_idx;
        let cfg = ArenaCfg {
            n_games: arena.n_games,
            seed_offset: arena.seed_offset,
            seed_prefix: arena.seed_prefix.as_str(),
            hard_seeds: &arena.hard_seeds,
            stake: arena.stake,
            back: arena.back,
            max_steps: arena.max_steps,
            num_macro_actions: arena.num_macro_actions,
            stop_on_win: arena.stop_on_win,
        };

        std::thread::scope(|s| -> Result<(), String> {
            let mut handles = Vec::with_capacity(arena.n_threads);
            for chunk in arena.slots.chunks_mut(chunk_size) {
                handles.push(s.spawn(move || -> Result<(), String> {
                    for slot in chunk {
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            slot.start_next_game_guarded(next_idx, cfg)
                        })) {
                            Ok(Ok(_)) => {}
                            Ok(Err(err)) => return Err(err),
                            Err(_) => {
                                slot.metrics.upstream_panic_resets += 1;
                                slot.active = false;
                                slot.game = None;
                            }
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| "eval arena init thread panicked".to_string())??;
            }
            Ok(())
        })?;

        arena.refresh_active_indices();
        Ok(arena)
    }

    pub(super) fn refresh_active_indices(&mut self) {
        self.active_slot_indices.clear();
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.active {
                self.active_slot_indices.push(idx);
            }
        }
    }

    pub fn token_version(&self) -> TokenVersion {
        self.token_version
    }

    /// Deck/back center used for every new run in this arena.
    pub fn deck_back(&self) -> CenterId {
        self.back
    }

    pub fn max_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn active_count(&self) -> usize {
        self.active_slot_indices.len()
    }

    /// Read-only seed identities for active rows (aligned with `write_batch_into` rows).
    pub fn active_slot_seeds(&self) -> Vec<String> {
        self.active_slot_indices
            .iter()
            .map(|&slot_idx| self.slots[slot_idx].current_seed.clone())
            .collect()
    }

    /// Capture the public-only `PlayerView` JSON for active `row_index` (aligned with
    /// `write_batch_into` / `active_seed` rows). No hidden game/RNG/deck state is exposed.
    pub fn capture_public_snapshot_json(
        &self,
        row_index: usize,
        key: Option<u64>,
    ) -> Result<String, String> {
        let slot_idx = self
            .active_slot_indices
            .get(row_index)
            .copied()
            .ok_or_else(|| {
                format!("capture_public_snapshot_json row_index out of range: {row_index}")
            })?;
        let slot = &self.slots[slot_idx];
        let game = slot
            .game
            .as_ref()
            .ok_or_else(|| "capture_public_snapshot_json row has no active game".to_string())?;
        let snapshot = PublicSnapshot::capture(game, key.unwrap_or(DEFAULT_VIEW_KEY));
        snapshot.view_json().map_err(|err| err.to_string())
    }

    /// Opt-in per-slot `PublicSnapshotRing<3>` for recent-Ante public snapshots. `max_ante` caps
    /// the recorded Antes (0 = unlimited); default early-Ante extraction uses 3. Active rows are
    /// seeded with their current public state immediately; new episodes clear the ring.
    pub fn enable_recent_ante_ring(&mut self, max_ante: u32) -> Result<(), String> {
        if max_ante > 8 {
            return Err(format!(
                "recent ante ring max_ante must be <= 8 (0 = unlimited), got {max_ante}"
            ));
        }
        for slot in &mut self.slots {
            slot.enable_recent_ante_ring(max_ante);
        }
        Ok(())
    }

    /// JSON array (oldest-to-newest) of the public-only snapshots stored in active row
    /// `row_index`'s recent-Ante ring. Contains `jackdaw.player_view/1` documents only.
    pub fn recent_ante_snapshots_json(&self, row_index: usize) -> Result<String, String> {
        let slot_idx = self
            .active_slot_indices
            .get(row_index)
            .copied()
            .ok_or_else(|| {
                format!("recent_ante_snapshots_json row_index out of range: {row_index}")
            })?;
        self.slots[slot_idx].recent_ante_snapshots_json()
    }

    /// Combat lookahead Phase 0 (public-state-only, opt-in read-only).
    ///
    /// For each active row, evaluates up to `max_candidates` candidate Play/Discard actions on
    /// scratch clones: shuffles only the remaining draw-pile cards with external deterministic
    /// CRN seeds (same K shuffles shared across all candidates of a row), re-seeds the clone RNG
    /// externally (never reads live hidden RNG or hidden deck order), and returns successor
    /// entity tokens (or explicit terminal markers) for Python Value-Head scoring.
    #[allow(clippy::too_many_arguments)]
    pub fn write_combat_lookahead_into(
        &self,
        action_types: &[u8],
        card_masks: &[u32],
        counts: &[u8],
        max_candidates: usize,
        k_shuffles: usize,
        budget_ms: f64,
        debug_hidden_deck_salt: u64,
        cand_flags_out: &mut [u8],
        terminal_out: &mut [u8],
        global_out: &mut [f32],
        group_out: &mut [f32],
        cat_out: &mut [i64],
        pad_out: &mut [u8],
        summary_out: Option<&mut [f32]>,
    ) -> Result<usize, String> {
        let rows: Vec<LookaheadRowState<'_>> = self
            .active_slot_indices
            .iter()
            .map(|&slot_idx| {
                let slot = &self.slots[slot_idx];
                LookaheadRowState {
                    game: slot.game.as_ref(),
                    snap: slot.snap.as_ref(),
                    optimize_order: slot.optimize_order,
                }
            })
            .collect();
        write_combat_lookahead_into(
            &rows,
            self.token_version,
            self.n_threads,
            action_types,
            card_masks,
            counts,
            max_candidates,
            k_shuffles,
            budget_ms,
            debug_hidden_deck_salt,
            cand_flags_out,
            terminal_out,
            global_out,
            group_out,
            cat_out,
            pad_out,
            summary_out,
        )
    }

    /// Deterministic Shop / Pack / Joker-order lookahead (public-state-only, opt-in read-only).
    ///
    /// Each candidate `(a1, a2)` is decoded and validated against the current legal actions on a
    /// scratch clone whose hidden RNG is overwritten with a public-state-derived deterministic
    /// seed and whose hidden deck order is canonicalized. Deterministic candidates are simulated
    /// (up to 2 plies), then a fresh `compute_physics_hint_cached` is recomputed on the successor
    /// before encoding entity tokens. Invalid, stochastic, or deadline-aborted candidates are
    /// marked `valid = 0` (explicit flags available through the lookahead engine).
    #[allow(clippy::too_many_arguments)]
    pub fn write_shop_lookahead_into(
        &self,
        actions_flat: &[i64],
        counts: &[i64],
        max_candidates: usize,
        budget_ms: f64,
        valid_out: &mut [u8],
        flags_out: Option<&mut [u8]>,
        global_out: &mut [f32],
        group_out: &mut [f32],
        cat_out: &mut [i64],
        pad_out: &mut [u8],
        summary_out: Option<&mut [f32]>,
    ) -> Result<usize, String> {
        let rows: Vec<ShopLookaheadRowState<'_>> = self
            .active_slot_indices
            .iter()
            .map(|&slot_idx| {
                let slot = &self.slots[slot_idx];
                ShopLookaheadRowState {
                    game: slot.game.as_ref(),
                    snap: slot.snap.as_ref(),
                    mask: slot.mask.as_ref(),
                    physics_cache: Some(&slot.physics_cache),
                }
            })
            .collect();
        write_shop_lookahead_into(
            &rows,
            self.token_version,
            self.n_threads,
            actions_flat,
            counts,
            max_candidates,
            budget_ms,
            valid_out,
            flags_out,
            global_out,
            group_out,
            cat_out,
            pad_out,
            summary_out,
        )
    }

    pub fn is_done(&self) -> bool {
        self.active_slot_indices.is_empty()
    }

    /// Opt-in audit switch: disable legacy auto `SwapJokersRight` loop.
    /// Default OFF (auto swaps ON) preserves existing evaluation behavior.
    pub fn disable_auto_joker_swaps(&mut self) {
        for slot in &mut self.slots {
            slot.disable_auto_joker_swaps = true;
        }
    }

    /// Opt-in postmortem capture: record the final canonical StateSnapshot for
    /// every completed episode. Default OFF keeps existing evaluation behavior.
    pub fn enable_postmortem_capture(&mut self) {
        for slot in &mut self.slots {
            slot.capture_postmortem = true;
        }
    }

    /// Drain captured postmortem records as a JSON array string (used only when
    /// postmortem capture is enabled from Python).
    pub fn take_postmortem_records_json(&mut self) -> String {
        let mut records: Vec<Value> = Vec::new();
        for slot in &mut self.slots {
            records.append(&mut slot.postmortem_records);
        }
        serde_json::to_string(&records).unwrap_or_else(|_| "[]".to_string())
    }

    /// Deterministically replay saved pointer action history for one seed using
    /// a fresh EvalSlot with the same config and return final snapshot JSON.
    pub fn replay_pointer_actions_json(
        &self,
        seed: &str,
        action_types: &[u8],
        entity_slots: &[u8],
        card_masks: &[u32],
        target_masks: &[u32],
    ) -> Result<String, String> {
        if seed.is_empty() {
            return Err("replay seed must be non-empty".to_string());
        }
        if action_types.len() != entity_slots.len()
            || action_types.len() != card_masks.len()
            || action_types.len() != target_masks.len()
        {
            return Err("replay action buffer lengths must match".to_string());
        }
        let mut slot = EvalSlot::new();
        slot.optimize_order = self.optimize_order;
        slot.token_version = self.token_version;
        slot.token = EntityTokens::zeroed_for(self.token_version);
        slot.capture_postmortem = true;
        let hard_seeds = vec![seed.to_string()];
        let cfg = ArenaCfg {
            n_games: 1,
            seed_offset: 0,
            seed_prefix: "",
            hard_seeds: &hard_seeds,
            stake: self.stake,
            back: self.back,
            max_steps: self.max_steps,
            num_macro_actions: self.num_macro_actions,
            stop_on_win: self.stop_on_win,
        };
        let next_idx = AtomicUsize::new(0);
        slot.start_next_game_guarded(&next_idx, cfg)?;
        for i in 0..action_types.len() {
            if !slot.active {
                return Err(format!(
                    "replay finished before action index {i} ({} actions provided)",
                    action_types.len()
                ));
            }
            let _ = slot.step_pointer_action_internal(
                action_types[i] as usize,
                entity_slots[i] as usize,
                card_masks[i],
                target_masks[i],
                &next_idx,
                cfg,
            )?;
        }
        if let Some(record) = slot.postmortem_records.last() {
            return serde_json::to_string(record).map_err(|e| e.to_string());
        }
        if let Some(ref game) = slot.game {
            let snapshot =
                serde_json::to_value(extract_snapshot(game)).map_err(|e| e.to_string())?;
            return serde_json::to_string(&json!({
                "seed": seed,
                "won": snapshot.get("won").and_then(|v| v.as_bool()).unwrap_or(false),
                "snapshot": snapshot,
            }))
            .map_err(|e| e.to_string());
        }
        Err("replay produced no final snapshot".to_string())
    }

    /// Start a stateful public-state-only closed-loop rollout batch from the current active
    /// slots (independent shuffled worlds per row/candidate). No arena state is mutated.
    #[allow(clippy::too_many_arguments)]
    pub fn start_closed_loop_rollout(
        &self,
        mode: crate::closed_loop::ClosedLoopMode,
        row_indices: &[usize],
        action_types: &[u8],
        entity_slots: &[u8],
        card_masks: &[u32],
        target_masks: &[u32],
        counts: &[u8],
        max_candidates: usize,
        worlds_per_candidate: usize,
        max_play_actions: u32,
        max_steps: u32,
        budget_ms: f64,
    ) -> Result<crate::closed_loop::ClosedLoopRollout, String> {
        self.start_closed_loop_rollout_strided(
            mode,
            row_indices,
            action_types,
            entity_slots,
            card_masks,
            target_masks,
            counts,
            max_candidates,
            worlds_per_candidate,
            max_play_actions,
            max_steps,
            budget_ms,
            worlds_per_candidate,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_closed_loop_rollout_strided(
        &self,
        mode: crate::closed_loop::ClosedLoopMode,
        row_indices: &[usize],
        action_types: &[u8],
        entity_slots: &[u8],
        card_masks: &[u32],
        target_masks: &[u32],
        counts: &[u8],
        max_candidates: usize,
        worlds_per_candidate: usize,
        max_play_actions: u32,
        max_steps: u32,
        budget_ms: f64,
        world_stride: usize,
        world_k_offset: usize,
    ) -> Result<crate::closed_loop::ClosedLoopRollout, String> {
        let rows: Vec<crate::closed_loop::ClosedLoopRow<'_>> = row_indices
            .iter()
            .map(|&row_idx| {
                let slot_idx = self
                    .active_slot_indices
                    .get(row_idx)
                    .copied()
                    .unwrap_or(usize::MAX);
                if slot_idx == usize::MAX {
                    return crate::closed_loop::ClosedLoopRow {
                        game: None,
                        snap: None,
                        physics_cache: None,
                    };
                }
                let slot = &self.slots[slot_idx];
                crate::closed_loop::ClosedLoopRow {
                    game: slot.game.as_ref(),
                    snap: slot.snap.as_ref(),
                    physics_cache: Some(&slot.physics_cache),
                }
            })
            .collect();
        crate::closed_loop::start_closed_loop_rollout_strided(
            &rows,
            self.token_version,
            mode,
            action_types,
            entity_slots,
            card_masks,
            target_masks,
            counts,
            max_candidates,
            worlds_per_candidate,
            max_play_actions,
            max_steps,
            budget_ms,
            world_stride,
            world_k_offset,
        )
    }

    /// Snapshot the current active row into an owned closed-loop pool task.
    /// No arena state is mutated; the base clone is sanitized and public-seed hashed.
    #[allow(clippy::too_many_arguments)]
    pub fn create_closed_loop_task(
        &self,
        row_index: usize,
        mode: crate::closed_loop::ClosedLoopMode,
        action_types: &[u8],
        entity_slots: &[u8],
        card_masks: &[u32],
        target_masks: &[u32],
        max_candidates: usize,
        worlds_per_candidate: usize,
        max_play_actions: u32,
        max_steps: u32,
        budget_ms: f64,
        seed_index: u32,
        decision_index: u32,
        inflection_idx: u16,
    ) -> Result<crate::closed_loop_pool::ClosedLoopTaskSpec, String> {
        let slot_idx = self
            .active_slot_indices
            .get(row_index)
            .copied()
            .ok_or_else(|| format!("closed-loop task row_index out of range: {row_index}"))?;
        // B4-05: validate budget/bounds before cloning/preparing the base.
        if !budget_ms.is_finite() || budget_ms < 0.0 {
            return Err("closed-loop task budget_ms must be finite and >= 0".to_string());
        }
        if max_candidates == 0 || worlds_per_candidate == 0 {
            return Err("max_candidates and worlds_per_candidate must be > 0".to_string());
        }
        if max_candidates > MAX_LOOKAHEAD_CANDIDATES {
            return Err(format!(
                "closed-loop max_candidates must be <= {MAX_LOOKAHEAD_CANDIDATES}, got {max_candidates}"
            ));
        }
        if worlds_per_candidate > MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE {
            return Err(format!(
                "closed-loop worlds_per_candidate must be <= {MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE}, got {worlds_per_candidate}"
            ));
        }
        let total_worlds = max_candidates
            .checked_mul(worlds_per_candidate)
            .ok_or_else(|| "closed-loop task world count overflow".to_string())?;
        if total_worlds > MAX_CLOSED_LOOP_WORLDS {
            return Err(format!(
                "closed-loop task worlds must be <= {MAX_CLOSED_LOOP_WORLDS}, got {total_worlds}"
            ));
        }
        if action_types.len() < max_candidates
            || entity_slots.len() < max_candidates
            || card_masks.len() < max_candidates
            || target_masks.len() < max_candidates
        {
            return Err("closed-loop task candidate buffers too small".to_string());
        }
        if action_types[..max_candidates]
            .iter()
            .any(|&t| t as usize >= NUM_POINTER_ACTION_TYPES)
        {
            return Err("closed-loop task pointer action type out of range".to_string());
        }
        let slot = &self.slots[slot_idx];
        let row = crate::closed_loop::ClosedLoopRow {
            game: slot.game.as_ref(),
            snap: slot.snap.as_ref(),
            physics_cache: Some(&slot.physics_cache),
        };
        let base = crate::closed_loop::prepare_closed_loop_base(row)?;
        Ok(crate::closed_loop_pool::ClosedLoopTaskSpec {
            seed_index,
            decision_index,
            inflection_idx,
            mode,
            action_types: action_types[..max_candidates].to_vec(),
            entity_slots: entity_slots[..max_candidates].to_vec(),
            card_masks: card_masks[..max_candidates].to_vec(),
            target_masks: target_masks[..max_candidates].to_vec(),
            max_candidates,
            worlds_per_candidate,
            max_play_actions,
            max_steps,
            budget_ms,
            base,
            world_seeds: Vec::new(),
        })
    }

    pub fn num_macro_actions(&self) -> usize {
        self.num_macro_actions
    }

    pub fn write_batch_into(
        &self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
    ) -> Result<usize, String> {
        let t_enc = Instant::now();
        let k = self.active_slot_indices.len();
        if obs_out.len() < k * HYBRID_OBS_DIM || mask_out.len() < k * self.num_macro_actions {
            return Err("eval arena output buffer too small".to_string());
        }
        for (row, &slot_idx) in self.active_slot_indices.iter().enumerate() {
            let slot = &self.slots[slot_idx];
            obs_out[row * HYBRID_OBS_DIM..(row + 1) * HYBRID_OBS_DIM].copy_from_slice(&slot.obs);
            let m_dst =
                &mut mask_out[row * self.num_macro_actions..(row + 1) * self.num_macro_actions];
            for (d, &val) in m_dst
                .iter_mut()
                .zip(slot.action_mask[..self.num_macro_actions].iter())
            {
                *d = u8::from(val);
            }
        }
        let elapsed_ns = t_enc.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.encode_ns_total
            .fetch_add(elapsed_ns, Ordering::Relaxed);
        self.encode_calls.fetch_add(1, Ordering::Relaxed);
        Ok(k)
    }

    pub fn write_token_batch_into(
        &self,
        global_out: &mut [f32],
        group_out: &mut [f32],
        cat_out: &mut [i64],
        pad_out: &mut [u8],
    ) -> Result<usize, String> {
        let t_enc = Instant::now();
        let k = self.active_slot_indices.len();
        let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
        let version = self.token_version;
        let g_dim = version.global_dim();
        let grp_dim = version.group_flat_dim();
        if global_out.len() < k * g_dim
            || group_out.len() < k * grp_dim
            || cat_out.len() < k * cat_stride
            || pad_out.len() < k * TOKEN_SEQ_LEN
        {
            return Err("eval arena token output buffer too small".to_string());
        }
        for (row, &slot_idx) in self.active_slot_indices.iter().enumerate() {
            let slot = &self.slots[slot_idx];
            global_out[row * g_dim..(row + 1) * g_dim].copy_from_slice(&slot.token.global[..g_dim]);
            group_out[row * grp_dim..(row + 1) * grp_dim]
                .copy_from_slice(&slot.token.group_feats[..grp_dim]);
            cat_out[row * cat_stride..(row + 1) * cat_stride].copy_from_slice(&slot.token.cat_ids);
            pad_out[row * TOKEN_SEQ_LEN..(row + 1) * TOKEN_SEQ_LEN]
                .copy_from_slice(&slot.token.pad_mask);
        }
        let elapsed_ns = t_enc.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.encode_ns_total
            .fetch_add(elapsed_ns, Ordering::Relaxed);
        self.encode_calls.fetch_add(1, Ordering::Relaxed);
        Ok(k)
    }

    /// Write v34 `physics_summary` rows for active slots (read-only).
    pub fn write_physics_summary_into(&self, summary_out: &mut [f32]) -> Result<usize, String> {
        let k = self.active_slot_indices.len();
        if summary_out.len() < k * PHYSICS_SUMMARY_DIM {
            return Err("eval arena physics_summary buffer too small".to_string());
        }
        for (row, &slot_idx) in self.active_slot_indices.iter().enumerate() {
            let start = row * PHYSICS_SUMMARY_DIM;
            summary_out[start..start + PHYSICS_SUMMARY_DIM]
                .copy_from_slice(self.slots[slot_idx].physics_summary.as_slice());
        }
        Ok(k)
    }

    /// Read-only solver PlayHand/Discard bitmasks for active slots (BC warm-up only).
    pub fn write_solver_card_masks_into(
        &self,
        play_out: &mut [u32],
        discard_out: &mut [u32],
    ) -> Result<usize, String> {
        let k = self.active_slot_indices.len();
        if play_out.len() < k || discard_out.len() < k {
            return Err("eval arena card mask buffer too small".to_string());
        }
        for (row, &slot_idx) in self.active_slot_indices.iter().enumerate() {
            let (play, discard) = self.slots[slot_idx].solver_card_masks();
            play_out[row] = play;
            discard_out[row] = discard;
        }
        Ok(k)
    }

    /// Write K_PLAY play + K_DISC discard pure-physics candidates for active slots.
    #[allow(clippy::too_many_arguments)]
    pub fn write_combat_candidates_into(
        &self,
        play_feats_out: &mut [f32],
        play_masks_out: &mut [u32],
        play_valid_out: &mut [u8],
        disc_feats_out: &mut [f32],
        disc_masks_out: &mut [u32],
        disc_valid_out: &mut [u8],
    ) -> Result<usize, String> {
        let k = self.active_slot_indices.len();
        let checks = [
            ("play_feats", play_feats_out.len(), k * PLAY_FEAT_ROW),
            ("play_masks", play_masks_out.len(), k * K_PLAY),
            ("play_valid", play_valid_out.len(), k * K_PLAY),
            ("disc_feats", disc_feats_out.len(), k * DISC_FEAT_ROW),
            ("disc_masks", disc_masks_out.len(), k * K_DISC),
            ("disc_valid", disc_valid_out.len(), k * K_DISC),
        ];
        for (name, got, exp) in checks {
            if got < exp {
                return Err(format!(
                    "eval arena combat candidate buffer too small: {name} {got} (need {exp})"
                ));
            }
        }
        for (row, &slot_idx) in self.active_slot_indices.iter().enumerate() {
            let (play_cands, disc_cands) = self.slots[slot_idx].combat_candidates();
            write_candidates_row(
                &play_cands,
                &disc_cands,
                &mut play_feats_out[row * PLAY_FEAT_ROW..(row + 1) * PLAY_FEAT_ROW],
                &mut play_masks_out[row * K_PLAY..(row + 1) * K_PLAY],
                &mut play_valid_out[row * K_PLAY..(row + 1) * K_PLAY],
                &mut disc_feats_out[row * DISC_FEAT_ROW..(row + 1) * DISC_FEAT_ROW],
                &mut disc_masks_out[row * K_DISC..(row + 1) * K_DISC],
                &mut disc_valid_out[row * K_DISC..(row + 1) * K_DISC],
            );
        }
        Ok(k)
    }

    /// Write sorted pure-physics play/discard subsets for active slots.
    #[allow(clippy::too_many_arguments)]
    pub fn write_combat_subsets_into(
        &self,
        play_masks_out: &mut [u16],
        play_feats_out: &mut [f32],
        play_count_out: &mut [i32],
        disc_masks_out: &mut [u16],
        disc_feats_out: &mut [f32],
        disc_count_out: &mut [i32],
    ) -> Result<usize, String> {
        let k = self.active_slot_indices.len();
        let checks = [
            ("play_masks", play_masks_out.len(), k * SUBSET_MAX),
            ("play_feats", play_feats_out.len(), k * SUBSET_FEAT_ROW),
            ("play_count", play_count_out.len(), k),
            ("disc_masks", disc_masks_out.len(), k * SUBSET_MAX),
            ("disc_feats", disc_feats_out.len(), k * SUBSET_FEAT_ROW),
            ("disc_count", disc_count_out.len(), k),
        ];
        for (name, got, exp) in checks {
            if got < exp {
                return Err(format!(
                    "eval arena combat subset buffer too small: {name} {got} (need {exp})"
                ));
            }
        }
        for (row, &slot_idx) in self.active_slot_indices.iter().enumerate() {
            let slot = &self.slots[slot_idx];
            let selecting = slot.game.as_ref().map(|g| g.gs.phase) == Some(Phase::SelectingHand);
            let play_items: &[PlaySubset] = if selecting {
                &slot.play_subsets.items
            } else {
                &[]
            };
            let mut scratch = slot
                .disc_scratch
                .lock()
                .map_err(|_| "discard scratch lock poisoned".to_string())?;
            let mut disc_buf = slot
                .disc_buf
                .lock()
                .map_err(|_| "discard buffer lock poisoned".to_string())?;
            disc_buf.clear();
            if selecting && let (Some(snap), Some(mask)) = (slot.snap.as_ref(), slot.mask.as_ref())
            {
                extract_discard_subsets_with_scratch(snap, mask, &mut scratch, &mut disc_buf);
            }
            write_subsets_row(
                play_items,
                &disc_buf,
                &mut play_masks_out[row * SUBSET_MAX..(row + 1) * SUBSET_MAX],
                &mut play_feats_out[row * SUBSET_FEAT_ROW..(row + 1) * SUBSET_FEAT_ROW],
                &mut play_count_out[row],
                &mut disc_masks_out[row * SUBSET_MAX..(row + 1) * SUBSET_MAX],
                &mut disc_feats_out[row * SUBSET_FEAT_ROW..(row + 1) * SUBSET_FEAT_ROW],
                &mut disc_count_out[row],
            );
        }
        Ok(k)
    }

    /// Write derived pointer-policy legality metadata for active slots.
    #[allow(clippy::too_many_arguments)]
    pub fn write_pointer_mask_batch_into(
        &self,
        action_type_mask_out: &mut [u32],
        entity_mask_out: &mut [u64],
        card_active_out: &mut [u8],
        card_min_out: &mut [u8],
        card_max_out: &mut [u8],
        card_allowed_out: &mut [u32],
        card_forced_out: &mut [u32],
    ) -> Result<usize, String> {
        let k = self.active_slot_indices.len();
        let c = POINTER_NUM_CARD_ENTITIES;
        let checks = [
            ("action_type_mask", action_type_mask_out.len(), k),
            (
                "entity_mask",
                entity_mask_out.len(),
                k * NUM_POINTER_ACTION_TYPES,
            ),
            ("card_active", card_active_out.len(), k * c),
            ("card_min", card_min_out.len(), k * c),
            ("card_max", card_max_out.len(), k * c),
            ("card_allowed", card_allowed_out.len(), k * c),
            ("card_forced", card_forced_out.len(), k * c),
        ];
        for (name, got, exp) in checks {
            if got < exp {
                return Err(format!(
                    "eval arena pointer mask buffer too small: {name} {got} (need {exp})"
                ));
            }
        }
        let default_mask = PointerMask::default();
        for (row, &slot_idx) in self.active_slot_indices.iter().enumerate() {
            let pm = self.slots[slot_idx]
                .pointer_mask
                .as_ref()
                .unwrap_or(&default_mask);
            action_type_mask_out[row] = pm.action_type_mask;
            entity_mask_out[row * NUM_POINTER_ACTION_TYPES..(row + 1) * NUM_POINTER_ACTION_TYPES]
                .copy_from_slice(&pm.entity_mask);
            card_active_out[row * c..(row + 1) * c].copy_from_slice(&pm.card_active);
            card_min_out[row * c..(row + 1) * c].copy_from_slice(&pm.card_min);
            card_max_out[row * c..(row + 1) * c].copy_from_slice(&pm.card_max);
            card_allowed_out[row * c..(row + 1) * c].copy_from_slice(&pm.card_allowed_mask);
            card_forced_out[row * c..(row + 1) * c].copy_from_slice(&pm.card_forced_mask);
        }
        Ok(k)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_pointer(
        &mut self,
        action_types: &[u8],
        entity_slots: &[u8],
        card_masks: &[u32],
        target_masks: &[u32],
        batch_latency_ms: f64,
    ) -> Result<usize, String> {
        let k = self.active_slot_indices.len();
        if action_types.len() != k
            || entity_slots.len() != k
            || card_masks.len() != k
            || target_masks.len() != k
        {
            return Err(format!(
                "expected {k} pointer actions/slots/card masks/target masks"
            ));
        }
        if action_types
            .iter()
            .any(|&t| t as usize >= NUM_POINTER_ACTION_TYPES)
        {
            return Err("pointer action type out of range".to_string());
        }
        if k == 0 {
            return Ok(0);
        }
        if batch_latency_ms >= 0.0 && batch_latency_ms.is_finite() {
            self.latencies_ms.push(batch_latency_ms);
        }
        self.slot_pointer_actions.fill(None);
        for (i, &slot_idx) in self.active_slot_indices.iter().enumerate() {
            self.slot_pointer_actions[slot_idx] = Some((
                action_types[i] as usize,
                entity_slots[i] as usize,
                card_masks[i],
                target_masks[i],
            ));
        }

        let slots = &mut self.slots;
        let slot_pointer_actions = &self.slot_pointer_actions;
        let n_threads = self.n_threads;
        let chunk_size = slots.len().div_ceil(n_threads);
        let next_idx = &self.next_seed_idx;
        let cfg = ArenaCfg {
            n_games: self.n_games,
            seed_offset: self.seed_offset,
            seed_prefix: self.seed_prefix.as_str(),
            hard_seeds: &self.hard_seeds,
            stake: self.stake,
            back: self.back,
            max_steps: self.max_steps,
            num_macro_actions: self.num_macro_actions,
            stop_on_win: self.stop_on_win,
        };

        let t_step = Instant::now();
        std::thread::scope(|s| -> Result<(), String> {
            let mut handles = Vec::with_capacity(n_threads);
            for (slot_chunk, act_chunk) in slots
                .chunks_mut(chunk_size)
                .zip(slot_pointer_actions.chunks(chunk_size))
            {
                handles.push(s.spawn(move || -> Result<(), String> {
                    for (slot, maybe_act) in slot_chunk.iter_mut().zip(act_chunk.iter()) {
                        if let Some((at, slot_idx, cm, tm)) = maybe_act {
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                slot.step_pointer_action_internal(
                                    *at, *slot_idx, *cm, *tm, next_idx, cfg,
                                )
                            })) {
                                Ok(Ok(_)) => {}
                                Ok(Err(err)) => return Err(err),
                                Err(_) => {
                                    slot.isolate_panicked_episode(next_idx, cfg)?;
                                }
                            }
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| "eval arena step thread panicked".to_string())??;
            }
            Ok(())
        })?;
        let step_elapsed_ns = t_step.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.step_physics_ns_total
            .fetch_add(step_elapsed_ns, Ordering::Relaxed);
        self.step_physics_calls.fetch_add(1, Ordering::Relaxed);
        self.refresh_active_indices();
        Ok(self.active_slot_indices.len())
    }

    pub fn step_batch(
        &mut self,
        actions: &[usize],
        batch_latency_ms: f64,
    ) -> Result<usize, String> {
        self.step_batch_internal(actions, None, None, batch_latency_ms)
    }

    pub fn step_batch_with_cards(
        &mut self,
        actions: &[usize],
        card_masks: &[u32],
        batch_latency_ms: f64,
    ) -> Result<usize, String> {
        self.step_batch_internal(actions, Some(card_masks), None, batch_latency_ms)
    }

    /// Execute main macro action plus an optional immediate follow-up macro (2-ply shop combo).
    pub fn step_batch_with_cards_followups(
        &mut self,
        actions: &[usize],
        card_masks: &[u32],
        followups: &[i64],
        batch_latency_ms: f64,
    ) -> Result<usize, String> {
        self.step_batch_internal(actions, Some(card_masks), Some(followups), batch_latency_ms)
    }

    pub(super) fn step_batch_internal(
        &mut self,
        actions: &[usize],
        card_masks: Option<&[u32]>,
        followups: Option<&[i64]>,
        batch_latency_ms: f64,
    ) -> Result<usize, String> {
        let k = self.active_slot_indices.len();
        if actions.len() != k {
            return Err(format!("expected {k} actions, got {}", actions.len()));
        }
        if let Some(cm) = card_masks
            && cm.len() != k
        {
            return Err(format!("expected {k} card masks, got {}", cm.len()));
        }
        if let Some(fu) = followups
            && fu.len() != k
        {
            return Err(format!("expected {k} followups, got {}", fu.len()));
        }
        if let Some(fu) = followups {
            for &f in fu {
                validate_followup_macro_id(f, self.num_macro_actions)?;
            }
        }
        for &act in actions {
            validate_macro_action_id(act, self.num_macro_actions)?;
        }
        if k == 0 {
            return Ok(0);
        }
        if batch_latency_ms >= 0.0 && batch_latency_ms.is_finite() {
            self.latencies_ms.push(batch_latency_ms);
        }

        self.slot_actions.fill(None);
        for (&slot_idx, &act) in self.active_slot_indices.iter().zip(actions.iter()) {
            self.slot_actions[slot_idx] = Some(act);
        }
        self.slot_cards.fill(None);
        if let Some(cms) = card_masks {
            for (&slot_idx, &cm) in self.active_slot_indices.iter().zip(cms.iter()) {
                self.slot_cards[slot_idx] = Some(cm);
            }
        }
        self.slot_followups.fill(None);
        if let Some(fus) = followups {
            for (&slot_idx, &f) in self.active_slot_indices.iter().zip(fus.iter()) {
                self.slot_followups[slot_idx] = Some(f);
            }
        }

        let slots = &mut self.slots;
        let slot_actions = &self.slot_actions;
        let slot_cards = &self.slot_cards;
        let slot_followups = &self.slot_followups;
        let n_threads = self.n_threads;
        let chunk_size = slots.len().div_ceil(n_threads);
        let next_idx = &self.next_seed_idx;
        let cfg = ArenaCfg {
            n_games: self.n_games,
            seed_offset: self.seed_offset,
            seed_prefix: self.seed_prefix.as_str(),
            hard_seeds: &self.hard_seeds,
            stake: self.stake,
            back: self.back,
            max_steps: self.max_steps,
            num_macro_actions: self.num_macro_actions,
            stop_on_win: self.stop_on_win,
        };

        let t_step = Instant::now();
        std::thread::scope(|s| -> Result<(), String> {
            let mut handles = Vec::with_capacity(n_threads);
            for (((slot_chunk, act_chunk), card_chunk), follow_chunk) in slots
                .chunks_mut(chunk_size)
                .zip(slot_actions.chunks(chunk_size))
                .zip(slot_cards.chunks(chunk_size))
                .zip(slot_followups.chunks(chunk_size))
            {
                handles.push(s.spawn(move || -> Result<(), String> {
                    for (((slot, maybe_act), maybe_card), maybe_follow) in slot_chunk
                        .iter_mut()
                        .zip(act_chunk.iter())
                        .zip(card_chunk.iter())
                        .zip(follow_chunk.iter())
                    {
                        if let Some(act) = maybe_act {
                            let follow = match maybe_follow {
                                Some(f) if *f >= 0 => Some(*f as usize),
                                _ => None,
                            };
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                slot.step_action_internal(*act, *maybe_card, follow, next_idx, cfg)
                            })) {
                                Ok(Ok(_)) => {}
                                Ok(Err(err)) => return Err(err),
                                Err(_) => {
                                    slot.isolate_panicked_episode(next_idx, cfg)?;
                                }
                            }
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| "eval arena step thread panicked".to_string())??;
            }
            Ok(())
        })?;
        let step_elapsed_ns = t_step.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.step_physics_ns_total
            .fetch_add(step_elapsed_ns, Ordering::Relaxed);
        self.step_physics_calls.fetch_add(1, Ordering::Relaxed);

        self.refresh_active_indices();
        Ok(self.active_slot_indices.len())
    }

    pub fn summary_json(&mut self) -> String {
        let mut agg = ArenaMetrics::default();
        for slot in &mut self.slots {
            agg.merge_from(std::mem::take(&mut slot.metrics));
        }
        let mut sorted_lat = self.latencies_ms.clone();
        sorted_lat.sort_by(|a, b| a.total_cmp(b));
        let latency_p50_ms = percentile_ms(&sorted_lat, 0.50);
        let latency_p95_ms = percentile_ms(&sorted_lat, 0.95);
        let latency_p99_ms = percentile_ms(&sorted_lat, 0.99);
        let latency_mean_ms = if sorted_lat.is_empty() {
            0.0
        } else {
            sorted_lat.iter().sum::<f64>() / (sorted_lat.len() as f64)
        };
        let encode_total_ms =
            agg.encode_ms + (self.encode_ns_total.load(Ordering::Relaxed) as f64) / 1_000_000.0;
        let encode_calls = self.encode_calls.load(Ordering::Relaxed);
        let encode_mean_ms = if encode_calls > 0 {
            encode_total_ms / (encode_calls as f64)
        } else {
            0.0
        };
        let step_physics_total_ms = agg.step_physics_ms
            + (self.step_physics_ns_total.load(Ordering::Relaxed) as f64) / 1_000_000.0;
        let step_physics_calls = self.step_physics_calls.load(Ordering::Relaxed);
        let step_physics_mean_ms = if step_physics_calls > 0 {
            step_physics_total_ms / (step_physics_calls as f64)
        } else {
            0.0
        };

        let boss_deaths_by_name: BTreeMap<String, usize> =
            agg.boss_deaths.clone().into_iter().collect();
        let mut killer_vec: Vec<(String, usize)> = agg
            .boss_deaths
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        killer_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_killers: Vec<Value> = killer_vec
            .into_iter()
            .take(5)
            .map(|(boss, deaths)| json!({ "boss": boss, "deaths": deaths }))
            .collect();

        let mut expanded_antes: Vec<u32> = Vec::with_capacity(self.n_games);
        for (&a, &cnt) in &agg.ante_dist {
            expanded_antes.extend(std::iter::repeat_n(a, cnt));
        }
        expanded_antes.sort_unstable();
        let ante_p50 = percentile_u32(&expanded_antes, 0.50);
        let ante_p90 = percentile_u32(&expanded_antes, 0.90);
        let ante_p99 = percentile_u32(&expanded_antes, 0.99);

        let hand_total = (agg.hand_play_count + agg.hand_discard_count).max(1) as f64;
        let shop_total =
            (agg.shop_buy_count + agg.shop_reroll_count + agg.shop_next_round_count).max(1) as f64;
        let elapsed = self.t0.elapsed().as_secs_f64();
        let n_games_f = self.n_games.max(1) as f64;

        let milestone_pcts = [
            (agg.runs_reached_ante4 as f64 / n_games_f) * 100.0,
            (agg.runs_reached_ante6 as f64 / n_games_f) * 100.0,
            (agg.runs_hit_interest_cap as f64 / n_games_f) * 100.0,
            (agg.runs_bought_voucher as f64 / n_games_f) * 100.0,
            (agg.runs_leveled_planet as f64 / n_games_f) * 100.0,
            (agg.runs_filled_jokers as f64 / n_games_f) * 100.0,
            (agg.runs_did_reroll as f64 / n_games_f) * 100.0,
        ];
        let crafter_prod: f64 = milestone_pcts.iter().map(|p| 1.0 + p).product();
        let crafter_score_pct = crafter_prod.powf(1.0 / (milestone_pcts.len() as f64)) - 1.0;
        let mut outcomes_sorted = agg.outcomes.clone();
        outcomes_sorted.sort_by(|a, b| a.seed.cmp(&b.seed));
        let hands_left_at_death: BTreeMap<String, usize> = agg
            .death_hands_left_dist
            .iter()
            .map(|(&k, &v)| (k.to_string(), v))
            .collect();
        let death_ante_buckets = json!({
            "ante_1_3": agg.death_by_ante[0] + agg.death_by_ante[1] + agg.death_by_ante[2],
            "ante_4_5": agg.death_by_ante[3] + agg.death_by_ante[4],
            "ante_6_7": agg.death_by_ante[5] + agg.death_by_ante[6],
            "ante_8plus": agg.death_by_ante[7],
        });
        let near_loss_count = agg.death_ratio_bucket_0_8_to_1_0 + agg.death_ratio_bucket_ge_1_0;
        let dead_f = agg.dead_runs.max(1) as f64;
        let won_f = agg.wins.max(1) as f64;
        let lost_f = dead_f;
        let economy_split = json!({
            "won": {
                "runs": agg.wins,
                "mean_dollars_at_shop_exit": agg.won_shop_exit_dollars_sum / (agg.won_shop_exit_count.max(1) as f64),
                "pct_rounds_at_interest_cap_25": (agg.won_shop_exit_at_cap_count as f64 / (agg.won_shop_exit_count.max(1) as f64)) * 100.0,
                "mean_rerolls_per_run": agg.won_rerolls_sum as f64 / won_f,
                "mean_buy_and_use_per_run": agg.won_buy_and_use_count as f64 / won_f,
                "buy_and_use_share_of_shop_actions_pct": (agg.won_buy_and_use_count as f64 / (agg.won_shop_action_count.max(1) as f64)) * 100.0,
                "mean_jokers_at_ante4": agg.won_ante4_jokers_sum / (agg.won_ante4_jokers_samples.max(1) as f64),
                "mean_jokers_at_end": agg.won_end_jokers_sum / (agg.won_end_jokers_samples.max(1) as f64),
                "shop_exit_samples": agg.won_shop_exit_count,
                "ante4_joker_samples": agg.won_ante4_jokers_samples,
            },
            "lost": {
                "runs": agg.dead_runs,
                "mean_dollars_at_shop_exit": agg.lost_shop_exit_dollars_sum / (agg.lost_shop_exit_count.max(1) as f64),
                "pct_rounds_at_interest_cap_25": (agg.lost_shop_exit_at_cap_count as f64 / (agg.lost_shop_exit_count.max(1) as f64)) * 100.0,
                "mean_rerolls_per_run": agg.lost_rerolls_sum as f64 / lost_f,
                "mean_buy_and_use_per_run": agg.lost_buy_and_use_count as f64 / lost_f,
                "buy_and_use_share_of_shop_actions_pct": (agg.lost_buy_and_use_count as f64 / (agg.lost_shop_action_count.max(1) as f64)) * 100.0,
                "mean_jokers_at_ante4": agg.lost_ante4_jokers_sum / (agg.lost_ante4_jokers_samples.max(1) as f64),
                "mean_jokers_at_end": agg.lost_end_jokers_sum / (agg.lost_end_jokers_samples.max(1) as f64),
                "shop_exit_samples": agg.lost_shop_exit_count,
                "ante4_joker_samples": agg.lost_ante4_jokers_samples,
            },
        });

        let mut token_trunc = [0u64; TOKEN_GROUPS];
        for slot in &self.slots {
            for (dst, &src) in token_trunc
                .iter_mut()
                .zip(slot.token_truncation_total.iter())
            {
                *dst += src;
            }
        }
        let token_trunc_total: u64 = token_trunc.iter().sum();
        let token_trunc_counts: BTreeMap<&str, u64> = GROUP_NAMES
            .iter()
            .enumerate()
            .map(|(i, &name)| (name, token_trunc.get(i).copied().unwrap_or(0)))
            .collect();
        let death_breakdown = json!({
            "death_ante_buckets": death_ante_buckets,
            "score_ratio_buckets": {
                "lt_0.5": agg.death_ratio_bucket_lt_0_5,
                "0.5_to_0.8": agg.death_ratio_bucket_0_5_to_0_8,
                "0.8_to_1.0": agg.death_ratio_bucket_0_8_to_1_0,
                "ge_1.0": agg.death_ratio_bucket_ge_1_0,
            },
            "near_loss_count": near_loss_count,
            "near_loss_rate_pct": (near_loss_count as f64 / dead_f) * 100.0,
            "hands_left_at_death": hands_left_at_death,
            "reroll_boss_available_decisions": agg.reroll_boss_available_decisions,
            "reroll_boss_used_decisions": agg.reroll_boss_used_decisions,
            "reroll_boss_used_when_available_rate_pct": (agg.reroll_boss_used_decisions as f64 / (agg.reroll_boss_available_decisions.max(1) as f64)) * 100.0,
            "reroll_boss_available_runs": agg.reroll_boss_available_runs,
            "reroll_boss_used_runs": agg.reroll_boss_used_runs,
            "reroll_boss_available_lost_runs": agg.reroll_boss_available_lost_runs,
            "reroll_boss_used_lost_runs": agg.reroll_boss_used_lost_runs,
            "reroll_boss_available_unused_lost_runs": agg.reroll_boss_available_unused_lost_runs,
            "reroll_boss_available_unused_lost_rate_pct": (agg.reroll_boss_available_unused_lost_runs as f64 / (agg.reroll_boss_available_lost_runs.max(1) as f64)) * 100.0,
            "reroll_boss_boss_deaths_available": agg.reroll_boss_boss_deaths_available,
            "reroll_boss_boss_deaths_available_unused": agg.reroll_boss_boss_deaths_available_unused,
            "reroll_boss_boss_deaths_available_unused_rate_pct": (agg.reroll_boss_boss_deaths_available_unused as f64 / (agg.reroll_boss_boss_deaths_available.max(1) as f64)) * 100.0,
        });
        let economy_health = json!({
            "mean_dollars_at_shop_exit": agg.shop_exit_dollars_sum / (agg.shop_exit_count.max(1) as f64),
            "pct_rounds_at_interest_cap_25": (agg.shop_exit_at_cap_count as f64 / (agg.shop_exit_count.max(1) as f64)) * 100.0,
            "mean_rerolls_per_run": agg.total_rerolls as f64 / n_games_f,
            "mean_jokers_held_ante4": agg.ante4_jokers_sum / (agg.ante4_jokers_samples.max(1) as f64),
        });
        let tactical_errors = json!({
            "missed_oneshot_clear_rate_pct": (agg.missed_oneshot_clears as f64 / (agg.oneshot_opportunities.max(1) as f64)) * 100.0,
            "missed_oneshot_clear_rate_hands_left_1_pct": (agg.missed_oneshot_clears_hands1 as f64 / (agg.oneshot_opportunities_hands1.max(1) as f64)) * 100.0,
            "missed_oneshot_clear_rate_lost_runs_pct": (agg.missed_oneshot_clears_lost_runs as f64 / (agg.oneshot_opportunities_lost_runs.max(1) as f64)) * 100.0,
            "oneshot_opportunities_hands_left_1": agg.oneshot_opportunities_hands1,
            "missed_oneshot_clears_hands_left_1": agg.missed_oneshot_clears_hands1,
            "oneshot_opportunities_lost_runs": agg.oneshot_opportunities_lost_runs,
            "missed_oneshot_clears_lost_runs": agg.missed_oneshot_clears_lost_runs,
            "zero_score_discard_waste_rate_pct": (agg.discard_zero_gain as f64 / (agg.discard_eval_total.max(1) as f64)) * 100.0,
            "unused_consumables_at_death_avg": agg.unused_consumables_at_death_sum / (agg.dead_runs.max(1) as f64),
        });
        let phase_action_distribution = json!({
            "selecting_hand_play_pct": (agg.hand_play_count as f64 / hand_total) * 100.0,
            "selecting_hand_discard_pct": (agg.hand_discard_count as f64 / hand_total) * 100.0,
            "shop_buy_pct": (agg.shop_buy_count as f64 / shop_total) * 100.0,
            "shop_buy_and_use_pct": (agg.shop_buy_and_use_count as f64 / shop_total) * 100.0,
            "shop_buy_and_use_count": agg.shop_buy_and_use_count,
            "shop_reroll_pct": (agg.shop_reroll_count as f64 / shop_total) * 100.0,
            "shop_next_round_pct": (agg.shop_next_round_count as f64 / shop_total) * 100.0,
        });
        let milestones = json!({
            "reach_ante4_pct": milestone_pcts[0],
            "reach_ante6_pct": milestone_pcts[1],
            "interest_cap_run_pct": milestone_pcts[2],
            "voucher_run_pct": milestone_pcts[3],
            "planet_levelup_run_pct": milestone_pcts[4],
            "full_jokers_run_pct": milestone_pcts[5],
            "reroll_run_pct": milestone_pcts[6],
            "crafter_score_pct": crafter_score_pct,
            "mean_vouchers_per_run": agg.total_vouchers_bought as f64 / n_games_f,
            "mean_planet_levels_per_run": agg.total_planet_levels_gained as f64 / n_games_f,
        });
        let failure_telemetry = json!({
            "death_by_ante": {
                "ante_1": agg.death_by_ante[0],
                "ante_2": agg.death_by_ante[1],
                "ante_3": agg.death_by_ante[2],
                "ante_4": agg.death_by_ante[3],
                "ante_5": agg.death_by_ante[4],
                "ante_6": agg.death_by_ante[5],
                "ante_7": agg.death_by_ante[6],
                "ante_8": agg.death_by_ante[7],
            },
            "top_killer_bosses": top_killers,
            "boss_deaths_by_name": boss_deaths_by_name,
            "death_breakdown": death_breakdown,
            "economy_split": economy_split,
            "economy_health": economy_health,
            "tactical_errors": tactical_errors,
            "phase_action_distribution": phase_action_distribution,
            "ante_quantiles": {
                "p50": ante_p50,
                "p90": ante_p90,
                "p99": ante_p99,
                "max": agg.max_ante,
            },
            "milestones": milestones,
        });
        let outcomes_json: Vec<serde_json::Value> = outcomes_sorted
            .iter()
            .map(|o| {
                let mut v = json!({
                    "seed": o.seed,
                    "won": o.won,
                    "ante": o.ante,
                });
                if !o.won {
                    v["death"] = json!({
                        "boss_key": o.boss_key,
                        "boss_name": o.boss_name,
                        "final_score": o.final_score,
                        "blind_chips": o.blind_chips,
                        "score_ratio": o.score_ratio,
                        "hands_left": o.hands_left,
                        "reroll_boss_available": o.reroll_boss_available,
                        "reroll_boss_used": o.reroll_boss_used,
                    });
                }
                v
            })
            .collect();
        let mut telemetry_keys: BTreeSet<String> = BTreeSet::new();
        telemetry_keys.extend(agg.card_offers.keys().cloned());
        telemetry_keys.extend(agg.card_picks.keys().cloned());
        telemetry_keys.extend(agg.card_generated.keys().cloned());
        telemetry_keys.extend(agg.card_seen_runs.keys().cloned());
        telemetry_keys.extend(agg.card_used.keys().cloned());
        let mut joker_entries = serde_json::Map::new();
        let mut consumable_entries = serde_json::Map::new();
        let round2 = |v: f64| (v * 100.0).round() / 100.0;
        for key in telemetry_keys {
            let offers = agg.card_offers.get(&key).copied().unwrap_or(0);
            let picks = agg.card_picks.get(&key).copied().unwrap_or(0);
            let generated = agg.card_generated.get(&key).copied().unwrap_or(0);
            let seen = agg.card_seen_runs.get(&key).copied().unwrap_or(0);
            let wins = agg.card_win_runs.get(&key).copied().unwrap_or(0);
            let used = agg.card_used.get(&key).copied().unwrap_or(0);
            let scaling_runs = agg.card_scaling_runs.get(&key).copied().unwrap_or(0);
            let scaling_sum = agg.card_scaling_sum.get(&key).copied().unwrap_or(0.0);
            let entry = json!({
                "name": agg.card_names.get(&key).cloned().unwrap_or_default(),
                "offers": offers,
                "picks": picks,
                "generated": generated,
                "offer_pick_rate_pct": round2(if offers > 0 {
                    picks as f64 / offers as f64 * 100.0
                } else {
                    0.0
                }),
                "seen_runs": seen,
                "win_runs": wins,
                "win_rate_when_held_pct": round2(if seen > 0 {
                    wins as f64 / seen as f64 * 100.0
                } else {
                    0.0
                }),
                "final_scaling_mean": round2(if scaling_runs > 0 {
                    scaling_sum / scaling_runs as f64
                } else {
                    0.0
                }),
                "final_scaling_runs": scaling_runs,
                "used": used,
            });
            if key.starts_with("j_") {
                joker_entries.insert(key, entry);
            } else {
                consumable_entries.insert(key, entry);
            }
        }
        let card_telemetry = json!({
            "jokers": joker_entries,
            "consumables": consumable_entries,
        });
        let order_played = agg.order_played_hands.max(1) as f64;
        let order_improved = agg.order_improved_hands.max(1) as f64;
        let order_optimization = json!({
            "enabled": self.optimize_order,
            "played_hands": agg.order_played_hands,
            "improved_hands": agg.order_improved_hands,
            "pct_hands_improved": (agg.order_improved_hands as f64 / order_played) * 100.0,
            "joker_rearrangement_hands": agg.order_joker_rearranged_hands,
            "joker_rearrangement_rate_pct": (agg.order_joker_rearranged_hands as f64 / order_played) * 100.0,
            "card_rearrangement_hands": agg.order_card_rearranged_hands,
            "card_rearrangement_rate_pct": (agg.order_card_rearranged_hands as f64 / order_played) * 100.0,
            "mean_score_gain_ratio": agg.order_score_gain_ratio_sum / order_improved,
        });
        let hand_actions = agg.hand_play_count + agg.hand_discard_count;
        let auto_swap_rate_played = if agg.hand_play_count > 0 {
            (agg.auto_swap_hands_played as f64 / agg.hand_play_count as f64) * 100.0
        } else {
            0.0
        };
        let auto_swap_rate_actions = if hand_actions > 0 {
            (agg.auto_swap_hands as f64 / hand_actions as f64) * 100.0
        } else {
            0.0
        };
        let auto_joker_swap = json!({
            "enabled": !self.slots.first().is_some_and(|s| s.disable_auto_joker_swaps),
            "events": agg.auto_swap_events,
            "swap_hands": agg.auto_swap_hands,
            "played_hands_with_swap": agg.auto_swap_hands_played,
            "discarded_hands_with_swap": agg.auto_swap_hands_discarded,
            "played_hands": agg.hand_play_count,
            "discarded_hands": agg.hand_discard_count,
            "hand_actions": hand_actions,
            "swap_hand_rate_pct_vs_played_hands": auto_swap_rate_played,
            "swap_hand_rate_pct_vs_hand_actions": auto_swap_rate_actions,
            "cap_hits": agg.auto_swap_cap_hits,
            "cap_blocked": agg.auto_swap_cap_blocked,
            "identical_key_events": agg.auto_swap_identical_events,
        });
        let hand_score = json!({
            "played_hands": agg.hand_score_count,
            "sum": agg.hand_score_sum,
            "mean": if agg.hand_score_count > 0 {
                agg.hand_score_sum / agg.hand_score_count as f64
            } else {
                0.0
            },
        });
        let winning_hand_type_counts: BTreeMap<String, usize> =
            agg.winning_hand_type_counts.into_iter().collect();
        let summary = json!({
            "order_optimization": order_optimization,
            "auto_joker_swap": auto_joker_swap,
            "hand_score": hand_score,
            "token_truncation": {
                "total": token_trunc_total,
                "counts": token_trunc_counts,
            },
            "card_telemetry": card_telemetry,
            "winning_hand_type_counts": winning_hand_type_counts,
            "games": self.n_games,
            "stake": self.stake,
            "seed_prefix": self.seed_prefix,
            "completed": agg.completed,
            "softlocks": agg.softlocks,
            "refused_actions": agg.refused_actions,
            "card_mask_attempts": agg.card_mask_attempts,
            "card_mask_fallbacks": agg.card_mask_fallbacks,
            "guard_overrides": agg.guard_overrides,
            "upstream_panic_resets": agg.upstream_panic_resets,
            "wins": agg.wins,
            "win_rate": agg.wins as f64 / n_games_f,
            "mean_ante": agg.total_ante as f64 / n_games_f,
            "max_ante": agg.max_ante,
            "mean_blinds_beaten": agg.total_blinds as f64 / n_games_f,
            "mean_episode_len": agg.total_steps as f64 / n_games_f,
            "ante_distribution": agg.ante_dist,
            "total_steps": agg.total_steps,
            "http_calls": agg.decisions,
            "outcomes": outcomes_json,
            "mean_decision_latency_ms": latency_mean_ms,
            "mean_batch_latency_ms": latency_mean_ms,
            "encode_ms": encode_total_ms,
            "encode_mean_ms": encode_mean_ms,
            "step_physics_ms": step_physics_total_ms,
            "step_physics_mean_ms": step_physics_mean_ms,
            "latency_p50_ms": latency_p50_ms,
            "latency_p95_ms": latency_p95_ms,
            "latency_p99_ms": latency_p99_ms,
            "failure_telemetry": failure_telemetry,
            "elapsed_s": elapsed,
        });
        serde_json::to_string_pretty(&summary).unwrap_or_else(|_| "{}".to_string())
    }
}

#[cfg(test)]
mod latency_tests {
    use super::*;

    #[test]
    fn summary_json_reports_additive_latency_buckets_finite_nonneg() {
        let mut arena = NativeEvalArenaCore::new_with_order(
            1,
            0,
            "LATENCY_UNIT_".to_string(),
            1,
            1,
            1,
            10,
            36,
            true,
            false,
            TokenVersion::V9AllDeck,
        )
        .expect("arena init");
        let mut obs = vec![0.0f32; HYBRID_OBS_DIM];
        let mut masks = vec![0u8; 36];
        let k = arena.write_batch_into(&mut obs, &mut masks).expect("write");
        assert_eq!(k, 1);
        let action = masks.iter().position(|&b| b != 0).unwrap_or(0);
        arena.step_batch(&[action], 1.25).expect("step");
        let summary: Value = serde_json::from_str(&arena.summary_json()).expect("summary json");
        let mean_dec = summary["mean_decision_latency_ms"].as_f64().unwrap();
        let mean_batch = summary["mean_batch_latency_ms"].as_f64().unwrap();
        assert_eq!(mean_dec.to_bits(), mean_batch.to_bits());
        assert!((mean_dec - 1.25).abs() < 1e-12);
        for key in [
            "encode_ms",
            "encode_mean_ms",
            "step_physics_ms",
            "step_physics_mean_ms",
        ] {
            let v = summary[key].as_f64().expect("additive latency key");
            assert!(v.is_finite() && v >= 0.0, "{key}={v}");
        }
    }
}
