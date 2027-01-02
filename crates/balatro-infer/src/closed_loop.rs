//! Public-state-only closed-loop rollout batcher for Combat/Boss and 1-round Shop search.
//!
//! Rust owns only the engine simulation of independent shuffled worlds. At every rollout
//! step Python receives public-state tokens + exact `physics_summary` + pointer/subset masks
//! (the same public observation schema as `NativeEvalArena`) and returns greedy policy
//! actions. No privileged features or strategy heuristics exist here.

use std::time::{Duration, Instant};

use balatro_core::action_map::{ActionPolicy, resolve_pointer_action};
use balatro_core::encoder::CombatHint;
use balatro_core::physics_summary::{PHYSICS_SUMMARY_DIM, PhysicsSummary, ProbePhysicsDetail};
use balatro_core::pointer::{NUM_POINTER_ACTION_TYPES, POINTER_NUM_CARD_ENTITIES, PointerMask};
use balatro_core::public_reseed::PublicSnapshot;
use balatro_core::token_encoder::{
    ENTITY_SLOTS, EntityTokens, NUM_CAT_FIELDS, TOKEN_SEQ_LEN, TokenVersion,
    encode_entity_tokens_into,
};
use balatro_core::{
    ActionMask, StateSnapshot, extract_action_mask, extract_action_mask_and_pointer_mask,
    extract_action_mask_and_pointer_mask_into, extract_snapshot, extract_snapshot_into,
    repair_deadlocked_pack, sanitize_game_sort_ids,
};
use balatro_solver::{
    CombatSolution, PhysicsProbeCache, PlaySubsets, SUBSET_FEAT_DIM, SUBSET_MAX, SolverScratch,
    compute_physics_hint_cached_with_detail, estimate_boss_impact_detail,
    sanitize_hidden_public_cards_in_place, solve_combat_with_subsets_opt,
};
use jackdaw_core::action::Action;
use jackdaw_core::game::Game;
use jackdaw_core::state::Phase;

use crate::discard_subsets::{DiscardScratch, DiscardSubset, extract_discard_subsets_with_scratch};
use crate::enrich_combat_features;
use crate::hybrid_env::{build_physics_summary, write_subsets_row};
use crate::lookahead::{
    LookaheadLeafScratch, checked_mul_len, lookahead_public_seed,
    reseed_and_shuffle_remaining_deck_with_scratch,
};
use crate::{
    MAX_CLOSED_LOOP_WORLDS, MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE, MAX_LOOKAHEAD_CANDIDATES,
    MAX_LOOKAHEAD_TOTAL_CANDS,
};

struct ClosedLoopActionPolicy;

impl ActionPolicy for ClosedLoopActionPolicy {
    fn play_indices(
        &self,
        _snapshot: &StateSnapshot,
        _mask: &ActionMask,
        _phase: Phase,
    ) -> Vec<usize> {
        Vec::new()
    }

    fn discard_picks(
        &self,
        _snapshot: &StateSnapshot,
        _mask: &ActionMask,
        _phase: Phase,
    ) -> Vec<usize> {
        Vec::new()
    }

    fn consumable_targets(
        &self,
        _snapshot: &StateSnapshot,
        _mask: &ActionMask,
        _index: usize,
    ) -> Option<Vec<usize>> {
        None
    }

    fn pack_targets(
        &self,
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        index: usize,
    ) -> Option<Vec<usize>> {
        let _ = (snapshot, mask, index);
        None
    }
}

pub const CL_STATUS_RUNNING: u8 = 0;
pub const CL_STATUS_CLEARED: u8 = 1;
pub const CL_STATUS_LOST: u8 = 2;
pub const CL_STATUS_ABORTED: u8 = 3;
pub const CL_STATUS_INVALID: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosedLoopMode {
    Combat,
    CombatMulti(u32),
    MacroAntes(u32),
    Shop,
    Pack,
    Blind,
}

impl ClosedLoopMode {
    pub fn parse(value: &str) -> Option<Self> {
        let normalized = value.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "combat" => Some(Self::Combat),
            "shop" => Some(Self::Shop),
            "pack" => Some(Self::Pack),
            "blind" => Some(Self::Blind),
            "combat_multi" => Some(Self::CombatMulti(2)),
            "macro_antes" => Some(Self::MacroAntes(1)),
            _ => normalized
                .strip_prefix("combat_multi:")
                .and_then(|s| s.parse::<u32>().ok())
                .filter(|n| (1..=8).contains(n))
                .map(Self::CombatMulti)
                .or_else(|| {
                    normalized
                        .strip_prefix("macro_antes:")
                        .and_then(|s| s.parse::<u32>().ok())
                        .filter(|n| (1..=3).contains(n))
                        .map(Self::MacroAntes)
                }),
        }
    }
}

#[derive(Clone, Copy)]
pub struct ClosedLoopRow<'a> {
    pub game: Option<&'a Game>,
    pub snap: Option<&'a StateSnapshot>,
    pub physics_cache: Option<&'a PhysicsProbeCache>,
}

pub(crate) struct RolloutWorld {
    pub(crate) game: Option<Game>,
    pub(crate) snap: Option<StateSnapshot>,
    pub(crate) mask: Option<ActionMask>,
    pub(crate) pointer_mask: Option<PointerMask>,
    pub(crate) combat: Option<CombatSolution>,
    pub(crate) play_subsets: PlaySubsets,
    pub(crate) disc_subsets: Vec<DiscardSubset>,
    pub(crate) disc_scratch: DiscardScratch,
    pub(crate) token: EntityTokens,
    pub(crate) physics_summary: PhysicsSummary,
    pub(crate) status: u8,
    pub(crate) steps_done: u32,
    pub(crate) plays_done: u32,
    pub(crate) blinds_cleared: u32,
    pub(crate) start_ante: u32,
    /// True only when the most recent step actually cleared a blind (left
    /// `SelectingHand` with the round won, or for CombatMulti advanced past a
    /// blind). Phase-boundary episode transitions in Shop/Pack/Blind never set
    /// this flag, so they can never be mistaken for a terminal win.
    pub(crate) blind_cleared: bool,
    pub(crate) rerolls_this_shop: usize,
    pub(crate) entered_target_blind: bool,
    pub(crate) in_blind_phase: bool,
    pub(crate) guard_overrides: u32,
    pub(crate) last_guard_overridden: bool,
    pub(crate) solver_scratch: SolverScratch,
    pub(crate) physics_cache: PhysicsProbeCache,
    #[cfg(test)]
    pub(crate) panic_next_step: bool,
}

impl RolloutWorld {
    pub(crate) fn empty(version: TokenVersion, status: u8) -> Self {
        Self {
            game: None,
            snap: None,
            mask: None,
            pointer_mask: None,
            combat: None,
            play_subsets: PlaySubsets::default(),
            disc_subsets: Vec::new(),
            disc_scratch: DiscardScratch::default(),
            token: EntityTokens::zeroed_for(version),
            physics_summary: PhysicsSummary::default(),
            status,
            steps_done: 0,
            plays_done: 0,
            blinds_cleared: 0,
            start_ante: 0,
            blind_cleared: false,
            rerolls_this_shop: 0,
            entered_target_blind: false,
            in_blind_phase: false,
            guard_overrides: 0,
            last_guard_overridden: false,
            solver_scratch: SolverScratch::default(),
            physics_cache: PhysicsProbeCache::default(),
            #[cfg(test)]
            panic_next_step: false,
        }
    }
}

pub struct ClosedLoopRollout {
    worlds: Vec<RolloutWorld>,
    version: TokenVersion,
    mode: ClosedLoopMode,
    n_rows: usize,
    max_candidates: usize,
    worlds_per_candidate: usize,
    max_play_actions: u32,
    max_steps: u32,
    deadline: Instant,
}

impl ClosedLoopRollout {
    pub fn world_count(&self) -> usize {
        self.worlds.len()
    }

    pub fn max_candidates(&self) -> usize {
        self.max_candidates
    }

    pub fn worlds_per_candidate(&self) -> usize {
        self.worlds_per_candidate
    }

    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    pub fn guard_override_count(&self) -> usize {
        self.worlds.iter().map(|w| w.guard_overrides as usize).sum()
    }

    /// Public terminal/leaf outcomes for diagnostic scoring extensions.
    /// Returns `(status, blinds_cleared, final_score_ratio)` per world in row order.
    pub fn world_outcomes(&self) -> Vec<(u8, u32, f32)> {
        self.worlds
            .iter()
            .map(|w| (w.status, w.blinds_cleared, world_final_score_ratio(w)))
            .collect()
    }

    fn deadline_hit(&self) -> bool {
        Instant::now() >= self.deadline
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_obs(
        &self,
        status_out: &mut [u8],
        global_out: &mut [f32],
        group_out: &mut [f32],
        cat_out: &mut [i64],
        pad_out: &mut [u8],
        summary_out: &mut [f32],
        action_type_mask_out: &mut [u32],
        entity_mask_out: &mut [u64],
        card_active_out: &mut [u8],
        card_min_out: &mut [u8],
        card_max_out: &mut [u8],
        card_allowed_out: &mut [u32],
        card_forced_out: &mut [u32],
        play_masks_out: &mut [u16],
        play_feats_out: &mut [f32],
        play_counts_out: &mut [i32],
        disc_masks_out: &mut [u16],
        disc_feats_out: &mut [f32],
        disc_counts_out: &mut [i32],
    ) -> Result<usize, String> {
        let n = self.worlds.len();
        let g_dim = self.version.global_dim();
        let grp_dim = self.version.group_flat_dim();
        let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
        let c_cards = POINTER_NUM_CARD_ENTITIES;
        let checks = [
            ("status", status_out.len(), n),
            ("global", global_out.len(), n * g_dim),
            ("group", group_out.len(), n * grp_dim),
            ("cat", cat_out.len(), n * cat_stride),
            ("pad", pad_out.len(), n * TOKEN_SEQ_LEN),
            ("summary", summary_out.len(), n * PHYSICS_SUMMARY_DIM),
            ("action_type_mask", action_type_mask_out.len(), n),
            (
                "entity_mask",
                entity_mask_out.len(),
                n * NUM_POINTER_ACTION_TYPES,
            ),
            ("card_active", card_active_out.len(), n * c_cards),
            ("card_min", card_min_out.len(), n * c_cards),
            ("card_max", card_max_out.len(), n * c_cards),
            ("card_allowed", card_allowed_out.len(), n * c_cards),
            ("card_forced", card_forced_out.len(), n * c_cards),
            ("play_masks", play_masks_out.len(), n * SUBSET_MAX),
            (
                "play_feats",
                play_feats_out.len(),
                n * SUBSET_MAX * SUBSET_FEAT_DIM,
            ),
            ("play_counts", play_counts_out.len(), n),
            ("disc_masks", disc_masks_out.len(), n * SUBSET_MAX),
            (
                "disc_feats",
                disc_feats_out.len(),
                n * SUBSET_MAX * SUBSET_FEAT_DIM,
            ),
            ("disc_counts", disc_counts_out.len(), n),
        ];
        for (name, got, need) in checks {
            if got < need {
                return Err(format!(
                    "closed-loop output buffer too small: {name} got {got} need {need}"
                ));
            }
        }
        let empty_pm = PointerMask::default();
        for (i, w) in self.worlds.iter().enumerate() {
            status_out[i] = w.status;
            let g0 = i * g_dim;
            let grp0 = i * grp_dim;
            let cat0 = i * cat_stride;
            let pad0 = i * TOKEN_SEQ_LEN;
            let ps0 = i * PHYSICS_SUMMARY_DIM;
            let em0 = i * NUM_POINTER_ACTION_TYPES;
            let card0 = i * c_cards;
            let sub0 = i * SUBSET_MAX;
            let feat0 = i * SUBSET_MAX * SUBSET_FEAT_DIM;
            if w.status == CL_STATUS_RUNNING || w.status == CL_STATUS_CLEARED {
                global_out[g0..g0 + g_dim].copy_from_slice(&w.token.global[..g_dim]);
                group_out[grp0..grp0 + grp_dim].copy_from_slice(&w.token.group_feats[..grp_dim]);
                cat_out[cat0..cat0 + cat_stride].copy_from_slice(&w.token.cat_ids[..cat_stride]);
                pad_out[pad0..pad0 + TOKEN_SEQ_LEN]
                    .copy_from_slice(&w.token.pad_mask[..TOKEN_SEQ_LEN]);
                summary_out[ps0..ps0 + PHYSICS_SUMMARY_DIM]
                    .copy_from_slice(w.physics_summary.as_slice());
                let pm = w.pointer_mask.as_ref().unwrap_or(&empty_pm);
                action_type_mask_out[i] = pm.action_type_mask;
                entity_mask_out[em0..em0 + NUM_POINTER_ACTION_TYPES]
                    .copy_from_slice(&pm.entity_mask);
                card_active_out[card0..card0 + c_cards].copy_from_slice(&pm.card_active);
                card_min_out[card0..card0 + c_cards].copy_from_slice(&pm.card_min);
                card_max_out[card0..card0 + c_cards].copy_from_slice(&pm.card_max);
                card_allowed_out[card0..card0 + c_cards].copy_from_slice(&pm.card_allowed_mask);
                card_forced_out[card0..card0 + c_cards].copy_from_slice(&pm.card_forced_mask);
                if w.status == CL_STATUS_RUNNING {
                    let play_items: &[balatro_solver::PlaySubset] =
                        if w.snap.as_ref().map(|s| s.phase)
                            == Some(balatro_core::PhaseKind::SelectingHand)
                        {
                            &w.play_subsets.items
                        } else {
                            &[]
                        };
                    let disc_items: &[DiscardSubset] = if w.snap.as_ref().map(|s| s.phase)
                        == Some(balatro_core::PhaseKind::SelectingHand)
                    {
                        &w.disc_subsets
                    } else {
                        &[]
                    };
                    write_subsets_row(
                        play_items,
                        disc_items,
                        &mut play_masks_out[sub0..sub0 + SUBSET_MAX],
                        &mut play_feats_out[feat0..feat0 + SUBSET_MAX * SUBSET_FEAT_DIM],
                        &mut play_counts_out[i],
                        &mut disc_masks_out[sub0..sub0 + SUBSET_MAX],
                        &mut disc_feats_out[feat0..feat0 + SUBSET_MAX * SUBSET_FEAT_DIM],
                        &mut disc_counts_out[i],
                    );
                } else {
                    play_masks_out[sub0..sub0 + SUBSET_MAX].fill(0);
                    play_feats_out[feat0..feat0 + SUBSET_MAX * SUBSET_FEAT_DIM].fill(0.0);
                    play_counts_out[i] = 0;
                    disc_masks_out[sub0..sub0 + SUBSET_MAX].fill(0);
                    disc_feats_out[feat0..feat0 + SUBSET_MAX * SUBSET_FEAT_DIM].fill(0.0);
                    disc_counts_out[i] = 0;
                }
            } else {
                global_out[g0..g0 + g_dim].fill(0.0);
                group_out[grp0..grp0 + grp_dim].fill(0.0);
                cat_out[cat0..cat0 + cat_stride].fill(0);
                pad_out[pad0..pad0 + TOKEN_SEQ_LEN].fill(0);
                summary_out[ps0..ps0 + PHYSICS_SUMMARY_DIM].fill(0.0);
                action_type_mask_out[i] = 0;
                entity_mask_out[em0..em0 + NUM_POINTER_ACTION_TYPES].fill(0);
                card_active_out[card0..card0 + c_cards].fill(0);
                card_min_out[card0..card0 + c_cards].fill(0);
                card_max_out[card0..card0 + c_cards].fill(0);
                card_allowed_out[card0..card0 + c_cards].fill(0);
                card_forced_out[card0..card0 + c_cards].fill(0);
                play_masks_out[sub0..sub0 + SUBSET_MAX].fill(0);
                play_feats_out[feat0..feat0 + SUBSET_MAX * SUBSET_FEAT_DIM].fill(0.0);
                play_counts_out[i] = 0;
                disc_masks_out[sub0..sub0 + SUBSET_MAX].fill(0);
                disc_feats_out[feat0..feat0 + SUBSET_MAX * SUBSET_FEAT_DIM].fill(0.0);
                disc_counts_out[i] = 0;
            }
        }
        Ok(n)
    }

    pub fn step_pointer(
        &mut self,
        action_types: &[u8],
        entity_slots: &[u8],
        card_masks: &[u32],
        target_masks: &[u32],
    ) -> Result<usize, String> {
        let n = self.worlds.len();
        if action_types.len() < n
            || entity_slots.len() < n
            || card_masks.len() < n
            || target_masks.len() < n
        {
            return Err("closed-loop action buffers too small".to_string());
        }
        let timed_out = self.deadline_hit();
        let mode = self.mode;
        let version = self.version;
        let max_play_actions = self.max_play_actions;
        let max_steps = self.max_steps;
        let deadline = self.deadline;
        let mut running = 0usize;
        for i in 0..n {
            if self.worlds[i].status != CL_STATUS_RUNNING {
                continue;
            }
            if timed_out {
                self.worlds[i].status = CL_STATUS_ABORTED;
                continue;
            }
            if step_world_pointer(
                &mut self.worlds[i],
                action_types[i],
                entity_slots[i],
                card_masks[i],
                target_masks[i],
                mode,
                version,
                max_play_actions,
                max_steps,
                deadline,
            ) {
                running += 1;
            }
        }
        Ok(running)
    }

    pub fn abort_running(&mut self) {
        for w in &mut self.worlds {
            if w.status == CL_STATUS_RUNNING {
                w.status = CL_STATUS_ABORTED;
            }
        }
    }
}

pub(crate) fn advance_auto_steps(world: &mut RolloutWorld) {
    let Some(game) = world.game.as_mut() else {
        return;
    };
    loop {
        if balatro_core::is_true_win(&game.gs) || game.gs.phase == Phase::GameOver {
            break;
        }
        if repair_deadlocked_pack(game) {
            world.steps_done = world.steps_done.saturating_add(1);
            continue;
        }
        if game.gs.phase == Phase::RoundEval {
            let mask = extract_action_mask(game);
            if mask.can_cash_out && game.step_in_place(&Action::CashOut).is_ok() {
                world.steps_done = world.steps_done.saturating_add(1);
                continue;
            }
        }
        break;
    }
}

/// Public terminal/leaf `chips / required` ratio for one rollout world.
pub(crate) fn world_final_score_ratio(world: &RolloutWorld) -> f32 {
    let Some(game) = world.game.as_ref() else {
        return 0.0;
    };
    let blind_chips = game.gs.blind.as_ref().map_or(0.0, |b| b.chips);
    if blind_chips.is_finite() && blind_chips > 0.0 {
        let ratio = game.gs.chips / blind_chips;
        if ratio.is_finite() {
            return ratio.max(0.0) as f32;
        }
    }
    0.0
}

/// Whether a rollout cleared at least its first blind (single-blind clear signal).
pub(crate) fn world_single_blind_cleared(
    world: &RolloutWorld,
    mode: ClosedLoopMode,
    status: u8,
) -> bool {
    match mode {
        ClosedLoopMode::CombatMulti(_) => world.blinds_cleared >= 1,
        ClosedLoopMode::Combat => status == CL_STATUS_CLEARED,
        _ => false,
    }
}

/// Whether `status` is a genuine combat blind clear (not a Shop/Pack/Blind
/// episode-boundary `CL_STATUS_CLEARED`). Only meaningful for Combat modes; the
/// flag is set exclusively in the combat branches of `update_world_status`.
pub(crate) fn world_cleared_blind(world: &RolloutWorld, status: u8) -> bool {
    status == CL_STATUS_CLEARED && world.blind_cleared
}

pub(crate) fn update_world_status(
    world: &mut RolloutWorld,
    mode: ClosedLoopMode,
    prev_phase: Phase,
    max_play_actions: u32,
    max_steps: u32,
) {
    world.blind_cleared = false;
    let Some(game) = world.game.as_ref() else {
        world.status = CL_STATUS_ABORTED;
        return;
    };
    let phase = game.gs.phase;
    if balatro_core::is_true_win(&game.gs) {
        world.status = CL_STATUS_CLEARED;
        return;
    }
    if phase == Phase::GameOver {
        world.status = CL_STATUS_LOST;
        return;
    }
    match mode {
        ClosedLoopMode::Shop => {
            // A Shop episode starts in Shop and ends when the policy leaves the
            // current shop for the next blind. Buying/rerolling/pack-opening keeps
            // the world RUNNING until the policy chooses NextRound; the legacy
            // post-blind return-to-shop check is kept only for compatibility when
            // a world somehow enters from a blind phase.
            //
            // IMPORTANT: `CL_STATUS_CLEARED` here is an episode-boundary signal,
            // not a won run and not a value of 1.0. Anytime-PIMC leaf scoring
            // must evaluate the resulting public state on the same value scale
            // as every other candidate (see `anytime_pimc::evaluate_leaf`).
            if prev_phase == Phase::Shop
                && matches!(phase, Phase::BlindSelect | Phase::SelectingHand)
            {
                world.status = CL_STATUS_CLEARED;
                return;
            }
            if phase == Phase::BlindSelect || phase == Phase::SelectingHand {
                world.entered_target_blind = true;
                world.in_blind_phase = true;
            }
            if phase == Phase::Shop && world.in_blind_phase {
                world.in_blind_phase = false;
                world.status = CL_STATUS_CLEARED;
                return;
            }
        }
        ClosedLoopMode::Pack => {
            // A Pack episode ends as soon as the pack phase is left (picked card
            // or SkipPack returning to Shop / next phase). `CL_STATUS_CLEARED`
            // is only an episode boundary; leaf value comes from the successor
            // public state, never from the status code alone.
            if prev_phase == Phase::PackOpening && phase != Phase::PackOpening {
                world.status = CL_STATUS_CLEARED;
                return;
            }
        }
        ClosedLoopMode::Blind => {
            // A BlindSelect decision is evaluated at its immediate post-action
            // public state (SelectBlind -> SelectingHand, SkipBlind -> next
            // BlindSelect, RerollBoss -> refreshed BlindSelect). This status is
            // an episode boundary, not a terminal win bonus.
            if prev_phase == Phase::BlindSelect {
                world.status = CL_STATUS_CLEARED;
                return;
            }
        }
        ClosedLoopMode::Combat => {
            if prev_phase == Phase::SelectingHand && phase != Phase::SelectingHand {
                // The engine only leaves SelectingHand after an applied PlayHand
                // actually met `chips >= blind_chips` (a losing round goes to
                // GameOver/LOST above). This is a genuine blind clear.
                world.blind_cleared = true;
                world.status = CL_STATUS_CLEARED;
                return;
            }
        }
        ClosedLoopMode::CombatMulti(target_blinds) => {
            if prev_phase == Phase::SelectingHand && phase != Phase::SelectingHand {
                world.blinds_cleared = world.blinds_cleared.saturating_add(1);
                world.blind_cleared = true;
                if world.blinds_cleared >= target_blinds {
                    world.status = CL_STATUS_CLEARED;
                    return;
                }
            }
        }
        ClosedLoopMode::MacroAntes(target_antes) => {
            if prev_phase == Phase::SelectingHand && phase != Phase::SelectingHand {
                world.blinds_cleared = world.blinds_cleared.saturating_add(1);
                world.blind_cleared = true;
            }
            if (game.gs.round_resets.ante as u32) >= world.start_ante.saturating_add(target_antes) {
                world.status = CL_STATUS_CLEARED;
                return;
            }
        }
    }
    if world.steps_done >= max_steps
        || (mode == ClosedLoopMode::Combat && world.plays_done >= max_play_actions)
    {
        world.status = CL_STATUS_ABORTED;
        return;
    }
    world.status = CL_STATUS_RUNNING;
}

pub(crate) fn prepare_observation(world: &mut RolloutWorld, version: TokenVersion) {
    let Some(game) = world.game.as_ref() else {
        return;
    };
    let snap = match world.snap.take() {
        Some(mut reusable) => {
            extract_snapshot_into(game, &mut reusable);
            reusable
        }
        None => extract_snapshot(game),
    };
    let mut mask = world.mask.take().unwrap_or_default();
    let mut pointer_mask = world.pointer_mask.take().unwrap_or_default();
    extract_action_mask_and_pointer_mask_into(game, &mut mask, &mut pointer_mask);
    let selecting = game.gs.phase == Phase::SelectingHand;
    if selecting {
        let mut sol = solve_combat_with_subsets_opt(
            game,
            false,
            false,
            &mut world.solver_scratch,
            &mut world.play_subsets,
        );
        if let Some(s) = sol.as_mut() {
            enrich_combat_features(&snap, &mask, s);
        }
        world.combat = sol;
        world.disc_subsets.clear();
        extract_discard_subsets_with_scratch(
            &snap,
            &mask,
            &mut world.disc_scratch,
            &mut world.disc_subsets,
        );
    } else {
        world.combat = None;
        world.play_subsets.clear();
        world.disc_subsets.clear();
    }
    let (boss_impact, boss_detail) = estimate_boss_impact_detail(&snap);
    let (physics_hint, probe_detail) = if version.uses_v8_layout() {
        let (h, d) = compute_physics_hint_cached_with_detail(game, &mut world.physics_cache);
        (Some(h), d)
    } else {
        (None, ProbePhysicsDetail::default())
    };
    let physics_summary = build_physics_summary(
        &snap,
        world.combat.as_ref(),
        &world.play_subsets,
        &boss_detail,
        &probe_detail,
    );
    let hint = world.combat.as_ref().map(|s| CombatHint {
        expected_score: s.expected_score,
        clears_blind: s.clears_blind,
        hand_type: s.hand_type.clone(),
        best_discard_ev: s.best_discard_ev,
        discard_upgrade_prob: s.discard_upgrade_prob,
        best_chips: s.best_chips,
        best_mult: s.best_mult,
    });
    encode_entity_tokens_into(
        version,
        &snap,
        hint.as_ref(),
        Some(&boss_impact),
        physics_hint.as_ref(),
        &mut world.token,
    );
    world.physics_summary = physics_summary;
    world.snap = Some(snap);
    world.mask = Some(mask);
    world.pointer_mask = Some(pointer_mask);
}

/// Advance one RUNNING rollout world by a single pointer action.
/// Returns true iff the world is still RUNNING after the step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_world_pointer(
    world: &mut RolloutWorld,
    action_type: u8,
    entity_slot: u8,
    card_mask: u32,
    target_mask: u32,
    mode: ClosedLoopMode,
    version: TokenVersion,
    max_play_actions: u32,
    max_steps: u32,
    deadline: Instant,
) -> bool {
    if world.status != CL_STATUS_RUNNING {
        return false;
    }
    if Instant::now() >= deadline {
        world.status = CL_STATUS_ABORTED;
        return false;
    }
    let resolved = {
        let Some(game) = world.game.as_ref() else {
            world.status = CL_STATUS_ABORTED;
            return false;
        };
        let Some(snap) = world.snap.as_ref() else {
            world.status = CL_STATUS_ABORTED;
            return false;
        };
        let Some(mask) = world.mask.as_ref() else {
            world.status = CL_STATUS_ABORTED;
            return false;
        };
        let Some(pm) = world.pointer_mask.as_ref() else {
            world.status = CL_STATUS_ABORTED;
            return false;
        };
        let policy = ClosedLoopActionPolicy;
        let mut rerolls = world.rerolls_this_shop;
        match resolve_pointer_action(
            action_type as usize,
            entity_slot as usize,
            card_mask,
            target_mask,
            game.gs.phase,
            snap,
            mask,
            pm,
            &policy,
            &mut rerolls,
        ) {
            Ok(res) => (res.action, res.guard_overridden, rerolls),
            Err(_) => {
                world.status = CL_STATUS_ABORTED;
                return false;
            }
        }
    };
    let (action, guard_overridden, new_rerolls) = resolved;
    world.rerolls_this_shop = new_rerolls;
    world.last_guard_overridden = guard_overridden;
    if guard_overridden {
        world.guard_overrides = world.guard_overrides.saturating_add(1);
    }
    let prev_phase = world
        .game
        .as_ref()
        .map(|g| g.gs.phase)
        .unwrap_or(Phase::GameOver);
    let is_play = matches!(action, Action::PlayHand(_));
    let step_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        #[cfg(test)]
        if std::mem::take(&mut world.panic_next_step) {
            panic!("injected closed-loop step panic");
        }
        let step_ok = world
            .game
            .as_mut()
            .is_some_and(|g| g.step_in_place(&action).is_ok());
        if !step_ok {
            world.status = CL_STATUS_ABORTED;
            return false;
        }
        world.steps_done = world.steps_done.saturating_add(1);
        if is_play {
            world.plays_done = world.plays_done.saturating_add(1);
        }
        advance_auto_steps(world);
        world.blind_cleared = false;
        update_world_status(world, mode, prev_phase, max_play_actions, max_steps);
        if world.status != CL_STATUS_RUNNING {
            if world.status == CL_STATUS_CLEARED {
                prepare_observation(world, version);
            }
            return false;
        }
        if Instant::now() >= deadline {
            world.status = CL_STATUS_ABORTED;
            return false;
        }
        prepare_observation(world, version);
        true
    }));
    match step_outcome {
        Ok(running) => running,
        Err(_) => {
            world.game = None;
            world.status = CL_STATUS_ABORTED;
            false
        }
    }
}

/// Base game source shared by all rollout worlds of one task: either a sanitized raw game
/// clone (legacy per-candidate CRN path) or a public-only `PublicSnapshot` restored per world
/// seed with `from_player_view` + fresh RNG/deck finalization (paired-CRN snapshot path).
pub enum ClosedLoopBaseSource {
    Game(Box<Game>),
    PublicSnapshot(PublicSnapshot),
}

/// Sanitized public base snapshot shared by all rollout worlds of one task.
pub struct ClosedLoopBase {
    pub(crate) source: ClosedLoopBaseSource,
    pub(crate) public_seed: u64,
    pub(crate) physics_cache: Option<PhysicsProbeCache>,
}

impl ClosedLoopBase {
    pub fn is_public_snapshot(&self) -> bool {
        matches!(self.source, ClosedLoopBaseSource::PublicSnapshot(_))
    }
}

/// Clone + sanitize a public base row exactly like `start_closed_loop_rollout`.
pub fn prepare_closed_loop_base(row: ClosedLoopRow<'_>) -> Result<ClosedLoopBase, String> {
    let (Some(base_raw), Some(base_snap)) = (row.game, row.snap) else {
        return Err("closed-loop base row is missing game or snapshot".to_string());
    };
    let physics_cache = row.physics_cache.cloned();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut base = base_raw.clone();
        sanitize_game_sort_ids(&mut base);
        sanitize_hidden_public_cards_in_place(&mut base);
        let public_seed = lookahead_public_seed(base_snap);
        ClosedLoopBase {
            source: ClosedLoopBaseSource::Game(Box::new(base)),
            public_seed,
            physics_cache,
        }
    }));
    result.map_err(|_| "closed-loop base setup panicked".to_string())
}

/// Initialize one independent shuffled rollout world from a sanitized public base.
///
/// Legacy `Game` bases ignore `world_seed` and use the deterministic public-seed/`k` reshuffle.
/// `PublicSnapshot` bases require `world_seed` and restore hidden state via
/// `PublicSnapshot::restore_for_rollout(world_seed)`; the restore seed is independent of the
/// candidate index so all candidates of a task see identical paired-CRN worlds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn init_rollout_world(
    base: &ClosedLoopBase,
    version: TokenVersion,
    mode: ClosedLoopMode,
    action_type: u8,
    entity_slot: u8,
    card_mask: u32,
    target_mask: u32,
    k: usize,
    world_seed: Option<&str>,
    max_play_actions: u32,
    max_steps: u32,
    deadline: Instant,
    leaf: &mut LookaheadLeafScratch,
) -> RolloutWorld {
    let mut world = RolloutWorld::empty(version, CL_STATUS_RUNNING);
    init_rollout_world_into(
        &mut world,
        base,
        version,
        mode,
        action_type,
        entity_slot,
        card_mask,
        target_mask,
        k,
        world_seed,
        max_play_actions,
        max_steps,
        deadline,
        leaf,
        true,
    );
    world
}

/// Reinitialize a reusable rollout world in place. When `prepare_obs` is false the engine
/// still restores the paired-CRN public snapshot, resolves + applies the pointer action,
/// advances auto steps, and computes terminal status; only the unused token/physics
/// observation encoding is skipped (for lightweight anytime leaf evaluation).
#[allow(clippy::too_many_arguments)]
pub(crate) fn init_rollout_world_into(
    world: &mut RolloutWorld,
    base: &ClosedLoopBase,
    version: TokenVersion,
    mode: ClosedLoopMode,
    action_type: u8,
    entity_slot: u8,
    card_mask: u32,
    target_mask: u32,
    k: usize,
    world_seed: Option<&str>,
    max_play_actions: u32,
    max_steps: u32,
    deadline: Instant,
    leaf: &mut LookaheadLeafScratch,
    prepare_obs: bool,
) {
    world.game = None;
    world.snap = None;
    world.mask = None;
    world.pointer_mask = None;
    world.combat = None;
    world.play_subsets.clear();
    world.disc_subsets.clear();
    world.token = EntityTokens::zeroed_for(version);
    world.physics_summary = PhysicsSummary::default();
    world.status = CL_STATUS_RUNNING;
    world.steps_done = 0;
    world.plays_done = 0;
    world.blinds_cleared = 0;
    world.start_ante = 0;
    world.blind_cleared = false;
    world.rerolls_this_shop = 0;
    world.entered_target_blind = false;
    world.in_blind_phase = false;
    world.guard_overrides = 0;
    world.last_guard_overridden = false;
    if let Some(cache) = base.physics_cache.as_ref() {
        world.physics_cache.reset_from_base(cache);
    } else {
        world.physics_cache = PhysicsProbeCache::default();
    }
    let mut game = match (&base.source, world_seed) {
        (ClosedLoopBaseSource::PublicSnapshot(snapshot), Some(seed)) => {
            match snapshot.restore_for_rollout(seed) {
                Ok(game) => game,
                Err(_) => {
                    world.status = CL_STATUS_INVALID;
                    return;
                }
            }
        }
        (ClosedLoopBaseSource::Game(base_game), _) => {
            let mut game = (**base_game).clone();
            sanitize_game_sort_ids(&mut game);
            reseed_and_shuffle_remaining_deck_with_scratch(&mut game, base.public_seed, k, leaf);
            game
        }
        (ClosedLoopBaseSource::PublicSnapshot(_), None) => {
            world.status = CL_STATUS_INVALID;
            return;
        }
    };
    let snap0 = extract_snapshot(&game);
    let (mask0, pm0) = extract_action_mask_and_pointer_mask(&game);
    let policy = ClosedLoopActionPolicy;
    let mut rerolls = 0usize;
    let resolution = resolve_pointer_action(
        action_type as usize,
        entity_slot as usize,
        card_mask,
        target_mask,
        game.gs.phase,
        &snap0,
        &mask0,
        &pm0,
        &policy,
        &mut rerolls,
    );
    let Ok(resolution) = resolution else {
        world.status = CL_STATUS_INVALID;
        return;
    };
    let guard_overridden = resolution.guard_overridden;
    let prev_phase = game.gs.phase;
    world.start_ante = game.gs.round_resets.ante as u32;
    let action = resolution.action;
    let is_play = matches!(action, Action::PlayHand(_));
    if game.step_in_place(&action).is_err() {
        world.status = CL_STATUS_INVALID;
        return;
    }
    world.mask = Some(mask0);
    world.pointer_mask = Some(pm0);
    world.game = Some(game);
    world.rerolls_this_shop = rerolls;
    world.last_guard_overridden = guard_overridden;
    if guard_overridden {
        world.guard_overrides = world.guard_overrides.saturating_add(1);
    }
    world.steps_done = 1;
    world.plays_done = u32::from(is_play);
    advance_auto_steps(world);
    update_world_status(world, mode, prev_phase, max_play_actions, max_steps);
    if world.status == CL_STATUS_RUNNING && Instant::now() >= deadline {
        world.status = CL_STATUS_ABORTED;
    }
    if prepare_obs && (world.status == CL_STATUS_RUNNING || world.status == CL_STATUS_CLEARED) {
        prepare_observation(world, version);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn start_closed_loop_rollout(
    rows: &[ClosedLoopRow<'_>],
    version: TokenVersion,
    mode: ClosedLoopMode,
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
) -> Result<ClosedLoopRollout, String> {
    start_closed_loop_rollout_strided(
        rows,
        version,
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
        worlds_per_candidate,
        0,
    )
}

/// Staged-prefix variant: active worlds_per_candidate per candidate are placed at
/// fixed full-K stride/world offset so `k = cand * world_stride + world_k_offset + w`
/// is bit-identical to the first n_min worlds of a full-K single rollout.
#[allow(clippy::too_many_arguments)]
pub fn start_closed_loop_rollout_strided(
    rows: &[ClosedLoopRow<'_>],
    version: TokenVersion,
    mode: ClosedLoopMode,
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
) -> Result<ClosedLoopRollout, String> {
    if max_candidates == 0 || worlds_per_candidate == 0 {
        return Err("max_candidates and worlds_per_candidate must be > 0".to_string());
    }
    if !budget_ms.is_finite() || budget_ms < 0.0 {
        return Err("closed-loop budget_ms must be finite and >= 0".to_string());
    }
    let offset_end = world_k_offset
        .checked_add(worlds_per_candidate)
        .ok_or_else(|| "closed-loop world_k_offset overflow".to_string())?;
    if world_stride < worlds_per_candidate || offset_end > world_stride {
        return Err(format!(
            "closed-loop world_stride/offset invalid: stride={world_stride} offset={world_k_offset} active={worlds_per_candidate}"
        ));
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
    let n_rows = rows.len();
    let needed = checked_mul_len(n_rows, max_candidates, "closed-loop candidates")?;
    if needed > MAX_LOOKAHEAD_TOTAL_CANDS {
        return Err(format!(
            "closed-loop total candidates must be <= {MAX_LOOKAHEAD_TOTAL_CANDS}, got {needed}"
        ));
    }
    if action_types.len() < needed
        || entity_slots.len() < needed
        || card_masks.len() < needed
        || target_masks.len() < needed
        || counts.len() < n_rows
    {
        return Err("closed-loop candidate input buffers too small".to_string());
    }
    let n_worlds = checked_mul_len(needed, worlds_per_candidate, "closed-loop worlds")?;
    if n_worlds > MAX_CLOSED_LOOP_WORLDS {
        return Err(format!(
            "closed-loop total worlds must be <= {MAX_CLOSED_LOOP_WORLDS}, got {n_worlds}"
        ));
    }
    let row_worlds = checked_mul_len(
        max_candidates,
        worlds_per_candidate,
        "closed-loop worlds per row",
    )?;
    let deadline = if budget_ms.is_finite() && budget_ms > 0.0 {
        Instant::now() + Duration::from_secs_f64(budget_ms / 1000.0)
    } else {
        Instant::now()
    };
    let mut worlds = Vec::with_capacity(n_worlds);
    let mut leaf = LookaheadLeafScratch::default();
    for row_idx in 0..n_rows {
        let row = rows[row_idx];
        let base_raw = row.game;
        let base_snap = row.snap;
        let valid_row = base_raw.is_some() && base_snap.is_some();
        let row_setup = if valid_row {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut base = base_raw?.clone();
                sanitize_game_sort_ids(&mut base);
                sanitize_hidden_public_cards_in_place(&mut base);
                let public_seed = lookahead_public_seed(base_snap?);
                Some((base, public_seed))
            }))
        } else {
            Ok(None)
        };
        let (base_game, public_seed) = match row_setup {
            Ok(Some((base, seed))) => (Some(base), seed),
            Ok(None) => (None, 0u64),
            Err(_) => {
                worlds.extend(
                    (0..row_worlds).map(|_| RolloutWorld::empty(version, CL_STATUS_ABORTED)),
                );
                continue;
            }
        };
        let n_cand = if base_game.is_some() {
            usize::from(counts[row_idx]).min(max_candidates)
        } else {
            0
        };
        for cand in 0..max_candidates {
            let flat_cand = row_idx * max_candidates + cand;
            let at = action_types[flat_cand];
            let slot = entity_slots[flat_cand];
            let cm = card_masks[flat_cand];
            let tm = target_masks[flat_cand];
            for w_idx in 0..worlds_per_candidate {
                if base_game.is_none() || cand >= n_cand {
                    worlds.push(RolloutWorld::empty(version, CL_STATUS_INVALID));
                    continue;
                }
                if Instant::now() >= deadline {
                    worlds.push(RolloutWorld::empty(version, CL_STATUS_ABORTED));
                    continue;
                }
                let Some(ref base) = base_game else {
                    worlds.push(RolloutWorld::empty(version, CL_STATUS_INVALID));
                    continue;
                };
                let mut world = RolloutWorld::empty(version, CL_STATUS_RUNNING);
                let k = cand * world_stride + world_k_offset + w_idx;
                let init_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if let Some(cache) = row.physics_cache {
                        world.physics_cache.reset_from_base(cache);
                    }
                    let mut game = base.clone();
                    sanitize_game_sort_ids(&mut game);
                    reseed_and_shuffle_remaining_deck_with_scratch(
                        &mut game,
                        public_seed,
                        k,
                        &mut leaf,
                    );
                    let snap0 = extract_snapshot(&game);
                    let (mask0, pm0) = extract_action_mask_and_pointer_mask(&game);
                    let policy = ClosedLoopActionPolicy;
                    let mut rerolls = 0usize;
                    let resolution = resolve_pointer_action(
                        at as usize,
                        slot as usize,
                        cm,
                        tm,
                        game.gs.phase,
                        &snap0,
                        &mask0,
                        &pm0,
                        &policy,
                        &mut rerolls,
                    );
                    let Ok(resolution) = resolution else {
                        world.status = CL_STATUS_INVALID;
                        return;
                    };
                    let guard_overridden = resolution.guard_overridden;
                    let prev_phase = game.gs.phase;
                    let action = resolution.action;
                    let is_play = matches!(action, Action::PlayHand(_));
                    if game.step_in_place(&action).is_err() {
                        world.status = CL_STATUS_INVALID;
                        return;
                    }
                    world.mask = Some(mask0);
                    world.pointer_mask = Some(pm0);
                    world.game = Some(game);
                    world.rerolls_this_shop = rerolls;
                    world.last_guard_overridden = guard_overridden;
                    if guard_overridden {
                        world.guard_overrides = world.guard_overrides.saturating_add(1);
                    }
                    world.steps_done = 1;
                    world.plays_done = u32::from(is_play);
                    advance_auto_steps(&mut world);
                    update_world_status(&mut world, mode, prev_phase, max_play_actions, max_steps);
                    if world.status == CL_STATUS_RUNNING && Instant::now() >= deadline {
                        world.status = CL_STATUS_ABORTED;
                    }
                    if world.status == CL_STATUS_RUNNING || world.status == CL_STATUS_CLEARED {
                        prepare_observation(&mut world, version);
                    }
                }));
                if init_res.is_err() {
                    world.game = None;
                    world.status = CL_STATUS_ABORTED;
                }
                worlds.push(world);
            }
        }
    }
    Ok(ClosedLoopRollout {
        worlds,
        version,
        mode,
        n_rows,
        max_candidates,
        worlds_per_candidate,
        max_play_actions,
        max_steps,
        deadline,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval_arena::NativeEvalArenaCore;
    use balatro_core::encoder::HYBRID_OBS_DIM;

    fn phase_index(arena: &NativeEvalArenaCore) -> usize {
        let k = arena.active_count();
        assert_eq!(k, 1);
        let tv = TokenVersion::V9AllDeck;
        let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
        let mut g = vec![0.0f32; k * tv.global_dim()];
        let mut grp = vec![0.0f32; k * tv.group_flat_dim()];
        let mut cat = vec![0i64; k * cat_stride];
        let mut pad = vec![0u8; k * TOKEN_SEQ_LEN];
        let written = arena
            .write_token_batch_into(&mut g, &mut grp, &mut cat, &mut pad)
            .expect("write tokens");
        assert_eq!(written, k);
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &val) in g.iter().take(6).enumerate() {
            if val > best_v {
                best_v = val;
                best = i;
            }
        }
        best
    }

    fn arena_at_phase(target: Phase) -> NativeEvalArenaCore {
        let mut arena = NativeEvalArenaCore::new_with_order_and_back(
            1,
            0,
            "CL_UNIT_".to_string(),
            1,
            1,
            1,
            2000,
            36,
            false,
            false,
            TokenVersion::V9AllDeck,
            None,
        )
        .expect("arena init");
        let target_idx = match target {
            Phase::SelectingHand => 1,
            Phase::Shop => 3,
            Phase::BlindSelect => 0,
            _ => panic!("unsupported test target phase"),
        };
        let mut obs = vec![0.0f32; HYBRID_OBS_DIM];
        let mut masks = vec![0u8; 36];
        for _ in 0..400 {
            let p = phase_index(&arena);
            if p == target_idx {
                return arena;
            }
            let k = arena.write_batch_into(&mut obs, &mut masks).expect("write");
            assert_eq!(k, 1);
            let preferred = match p {
                0 => 0usize, // SelectBlind
                1 => 3usize, // PlayHand (solver fallback)
                3 => 19usize,
                _ => 19usize,
            };
            let action = if masks[preferred] != 0 {
                preferred
            } else {
                masks.iter().position(|&m| m != 0).unwrap_or(19)
            };
            arena.step_batch(&[action], 0.0).expect("step");
        }
        panic!("failed to reach target phase {target:?}");
    }

    fn combat_candidates(arena: &NativeEvalArenaCore) -> (Vec<u8>, Vec<u8>, Vec<u32>, Vec<u32>) {
        let k = arena.active_count();
        assert_eq!(k, 1);
        let mut play_masks = vec![0u16; SUBSET_MAX];
        let mut play_feats = vec![0.0f32; SUBSET_MAX * SUBSET_FEAT_DIM];
        let mut play_counts = vec![0i32; 1];
        let mut disc_masks = vec![0u16; SUBSET_MAX];
        let mut disc_feats = vec![0.0f32; SUBSET_MAX * SUBSET_FEAT_DIM];
        let mut disc_counts = vec![0i32; 1];
        arena
            .write_combat_subsets_into(
                &mut play_masks,
                &mut play_feats,
                &mut play_counts,
                &mut disc_masks,
                &mut disc_feats,
                &mut disc_counts,
            )
            .expect("subsets");
        let mut ats = Vec::new();
        let mut slots = Vec::new();
        let mut cms = Vec::new();
        let mut tms = Vec::new();
        if disc_counts[0] > 0 && disc_masks[0] != 0 {
            ats.push(4u8);
            slots.push(0u8);
            cms.push(u32::from(disc_masks[0]));
            tms.push(0u32);
        }
        if play_counts[0] > 0 && play_masks[0] != 0 {
            ats.push(3u8);
            slots.push(0u8);
            cms.push(u32::from(play_masks[0]));
            tms.push(0u32);
        } else if ats.is_empty() && disc_counts[0] > 0 && disc_masks[0] != 0 {
            ats.push(4u8);
            slots.push(0u8);
            cms.push(u32::from(disc_masks[0]));
            tms.push(0u32);
        }
        assert!(ats.len() >= 2, "need two combat candidates");
        (ats, slots, cms, tms)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_rollout_obs(
        rollout: &ClosedLoopRollout,
        status: &mut [u8],
        g: &mut [f32],
        grp: &mut [f32],
        cat: &mut [i64],
        pad: &mut [u8],
        summary: &mut [f32],
        atm: &mut [u32],
        em: &mut [u64],
        ca: &mut [u8],
        cmin: &mut [u8],
        cmax: &mut [u8],
        call: &mut [u32],
        cfor: &mut [u32],
        pm: &mut [u16],
        pf: &mut [f32],
        pc: &mut [i32],
        dm: &mut [u16],
        df: &mut [f32],
        dc: &mut [i32],
    ) {
        rollout
            .write_obs(
                status, g, grp, cat, pad, summary, atm, em, ca, cmin, cmax, call, cfor, pm, pf, pc,
                dm, df, dc,
            )
            .expect("write obs");
    }

    #[test]
    fn closed_loop_determinism_and_reshuffle_independence() {
        let arena = arena_at_phase(Phase::SelectingHand);
        let (ats, slots, cms, tms) = combat_candidates(&arena);
        let max_c = ats.len();
        let counts = vec![max_c as u8];
        let worlds = 4usize;
        let budget_ms = 1000.0;
        let make = || {
            arena
                .start_closed_loop_rollout(
                    ClosedLoopMode::Combat,
                    &[0],
                    &ats,
                    &slots,
                    &cms,
                    &tms,
                    &counts,
                    max_c,
                    worlds,
                    4,
                    16,
                    budget_ms,
                )
                .expect("start rollout")
        };
        let r_a = make();
        let r_b = make();
        let n = r_a.world_count();
        assert_eq!(n, max_c * worlds);
        let tv = TokenVersion::V9AllDeck;
        let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
        let mut bufs = Vec::new();
        for _ in 0..2 {
            bufs.push((
                vec![0u8; n],
                vec![0f32; n * tv.global_dim()],
                vec![0f32; n * tv.group_flat_dim()],
                vec![0i64; n * cat_stride],
                vec![0u8; n * TOKEN_SEQ_LEN],
                vec![0f32; n * PHYSICS_SUMMARY_DIM],
                vec![0u32; n],
                vec![0u64; n * NUM_POINTER_ACTION_TYPES],
                vec![0u8; n * POINTER_NUM_CARD_ENTITIES],
                vec![0u8; n * POINTER_NUM_CARD_ENTITIES],
                vec![0u8; n * POINTER_NUM_CARD_ENTITIES],
                vec![0u32; n * POINTER_NUM_CARD_ENTITIES],
                vec![0u32; n * POINTER_NUM_CARD_ENTITIES],
                vec![0u16; n * SUBSET_MAX],
                vec![0f32; n * SUBSET_MAX * SUBSET_FEAT_DIM],
                vec![0i32; n],
                vec![0u16; n * SUBSET_MAX],
                vec![0f32; n * SUBSET_MAX * SUBSET_FEAT_DIM],
                vec![0i32; n],
            ));
        }
        for (
            idx,
            (
                status,
                g,
                grp,
                cat,
                pad,
                summary,
                atm,
                em,
                ca,
                cmin,
                cmax,
                call,
                cfor,
                pm,
                pf,
                pc,
                dm,
                df,
                dc,
            ),
        ) in bufs.iter_mut().enumerate()
        {
            let r = if idx == 0 { &r_a } else { &r_b };
            write_rollout_obs(
                r, status, g, grp, cat, pad, summary, atm, em, ca, cmin, cmax, call, cfor, pm, pf,
                pc, dm, df, dc,
            );
        }
        // Determinism at t=0 (bitwise float compare).
        let a = &bufs[0];
        let b = &bufs[1];
        assert_eq!(a.0, b.0);
        assert_eq!(a.1.len(), b.1.len());
        for i in 0..a.1.len() {
            assert_eq!(a.1[i].to_bits(), b.1[i].to_bits(), "global bit diff at {i}");
        }
        for i in 0..a.3.len() {
            assert_eq!(a.3[i], b.3[i]);
        }
        for i in 0..a.5.len() {
            assert_eq!(
                a.5[i].to_bits(),
                b.5[i].to_bits(),
                "summary bit diff at {i}"
            );
        }
        // Physics summary rows are finite and H3 snapshot features are populated.
        for w in 0..n {
            if a.0[w] == CL_STATUS_RUNNING || a.0[w] == CL_STATUS_CLEARED {
                let row = &a.5[w * PHYSICS_SUMMARY_DIM..(w + 1) * PHYSICS_SUMMARY_DIM];
                assert!(row.iter().all(|v| v.is_finite()));
                assert!(row[50..].iter().all(|v| v.is_finite()));
            }
        }
        // Same discard/play candidate in independent shuffled worlds should yield distinct
        // public observations once the draw pile is shuffled.
        let w0_g = &a.1[..tv.global_dim()];
        let w1_g = &a.1[tv.global_dim()..2 * tv.global_dim()];
        // Candidate 0 worlds occupy 0..worlds if ats[0] discards; compare any two worlds.
        let mut distinct = false;
        let base = 0usize;
        for w in 1..worlds {
            let row0 = &a.1[base * tv.global_dim()..(base + 1) * tv.global_dim()];
            let roww = &a.1[w * tv.global_dim()..(w + 1) * tv.global_dim()];
            if row0
                .iter()
                .zip(roww.iter())
                .any(|(x, y)| x.to_bits() != y.to_bits())
            {
                distinct = true;
                break;
            }
            let grp0 = &a.2[base * tv.group_flat_dim()..(base + 1) * tv.group_flat_dim()];
            let grpw = &a.2[w * tv.group_flat_dim()..(w + 1) * tv.group_flat_dim()];
            if grp0
                .iter()
                .zip(grpw.iter())
                .any(|(x, y)| x.to_bits() != y.to_bits())
            {
                distinct = true;
                break;
            }
        }
        assert!(
            distinct,
            "worlds must be independent after reshuffle (w0={:?}, w1={:?}, w1_g sample={:?})",
            &w0_g[..4],
            &w1_g[..4],
            &a.1[tv.global_dim()..tv.global_dim() + 4]
        );
        // Step determinism through one closed-loop action on both rollouts.
        let n_run = n;
        let mut at_step = vec![0u8; n_run];
        let mut slot_step = vec![0u8; n_run];
        let mut cm_step = vec![0u32; n_run];
        let tm_step = vec![0u32; n_run];
        for w in 0..n_run {
            if a.0[w] == CL_STATUS_RUNNING {
                let bits = a.6[w];
                let at = (0..17).find(|&t| (bits >> t) & 1 == 1).unwrap_or(0) as u8;
                at_step[w] = at;
                let em = a.7[w * NUM_POINTER_ACTION_TYPES + at as usize];
                slot_step[w] = (0..49).find(|&s| (em >> s) & 1 == 1).unwrap_or(0) as u8;
                if at == 3 || at == 4 {
                    let cnt = if at == 3 { a.15[w] } else { a.18[w] };
                    if cnt > 0 {
                        cm_step[w] = if at == 3 {
                            u32::from(a.13[w * SUBSET_MAX])
                        } else {
                            u32::from(a.16[w * SUBSET_MAX])
                        };
                    }
                }
            }
        }
        let mut ra = r_a;
        let mut rb = r_b;
        ra.step_pointer(&at_step, &slot_step, &cm_step, &tm_step)
            .expect("step a");
        rb.step_pointer(&at_step, &slot_step, &cm_step, &tm_step)
            .expect("step b");
        let mut oa = bufs[0].clone();
        let mut ob = bufs[1].clone();
        write_rollout_obs(
            &ra, &mut oa.0, &mut oa.1, &mut oa.2, &mut oa.3, &mut oa.4, &mut oa.5, &mut oa.6,
            &mut oa.7, &mut oa.8, &mut oa.9, &mut oa.10, &mut oa.11, &mut oa.12, &mut oa.13,
            &mut oa.14, &mut oa.15, &mut oa.16, &mut oa.17, &mut oa.18,
        );
        write_rollout_obs(
            &rb, &mut ob.0, &mut ob.1, &mut ob.2, &mut ob.3, &mut ob.4, &mut ob.5, &mut ob.6,
            &mut ob.7, &mut ob.8, &mut ob.9, &mut ob.10, &mut ob.11, &mut ob.12, &mut ob.13,
            &mut ob.14, &mut ob.15, &mut ob.16, &mut ob.17, &mut ob.18,
        );
        assert_eq!(oa.0, ob.0);
        for i in 0..oa.1.len() {
            assert_eq!(oa.1[i].to_bits(), ob.1[i].to_bits());
        }
        for i in 0..oa.5.len() {
            assert_eq!(oa.5[i].to_bits(), ob.5[i].to_bits());
        }
    }

    #[test]
    fn closed_loop_timeout_guard_aborts_running_worlds() {
        let arena = arena_at_phase(Phase::SelectingHand);
        let (ats, slots, cms, tms) = combat_candidates(&arena);
        let max_c = ats.len();
        let counts = vec![max_c as u8];
        let worlds = 2usize;
        let rollout = arena
            .start_closed_loop_rollout(
                ClosedLoopMode::Combat,
                &[0],
                &ats,
                &slots,
                &cms,
                &tms,
                &counts,
                max_c,
                worlds,
                4,
                16,
                0.0,
            )
            .expect("start rollout timeout");
        let n = rollout.world_count();
        let tv = TokenVersion::V9AllDeck;
        let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
        let mut status = vec![0u8; n];
        let mut g = vec![0.0f32; n * tv.global_dim()];
        let mut grp = vec![0.0f32; n * tv.group_flat_dim()];
        let mut cat = vec![0i64; n * cat_stride];
        let mut pad = vec![0u8; n * TOKEN_SEQ_LEN];
        let mut summary = vec![0.0f32; n * PHYSICS_SUMMARY_DIM];
        let mut atm = vec![0u32; n];
        let mut em = vec![0u64; n * NUM_POINTER_ACTION_TYPES];
        let mut ca = vec![0u8; n * POINTER_NUM_CARD_ENTITIES];
        let mut cmin = vec![0u8; n * POINTER_NUM_CARD_ENTITIES];
        let mut cmax = vec![0u8; n * POINTER_NUM_CARD_ENTITIES];
        let mut call = vec![0u32; n * POINTER_NUM_CARD_ENTITIES];
        let mut cfor = vec![0u32; n * POINTER_NUM_CARD_ENTITIES];
        let mut pm = vec![0u16; n * SUBSET_MAX];
        let mut pf = vec![0f32; n * SUBSET_MAX * SUBSET_FEAT_DIM];
        let mut pc = vec![0i32; n];
        let mut dm = vec![0u16; n * SUBSET_MAX];
        let mut df = vec![0f32; n * SUBSET_MAX * SUBSET_FEAT_DIM];
        let mut dc = vec![0i32; n];
        write_rollout_obs(
            &rollout,
            &mut status,
            &mut g,
            &mut grp,
            &mut cat,
            &mut pad,
            &mut summary,
            &mut atm,
            &mut em,
            &mut ca,
            &mut cmin,
            &mut cmax,
            &mut call,
            &mut cfor,
            &mut pm,
            &mut pf,
            &mut pc,
            &mut dm,
            &mut df,
            &mut dc,
        );
        assert!(
            status.iter().all(|&s| s != CL_STATUS_RUNNING),
            "timeout guard left running worlds: {status:?}"
        );
    }

    #[test]
    fn closed_loop_shop_mode_round_trip_is_deterministic() {
        let arena = arena_at_phase(Phase::Shop);
        // Use NextRound (10) and Reroll (9) when legal; shop pointer mask gives legality.
        let mut at_mask = vec![0u32; 1];
        let mut ent_mask = vec![0u64; NUM_POINTER_ACTION_TYPES];
        let mut ca = vec![0u8; POINTER_NUM_CARD_ENTITIES];
        let mut cmin = vec![0u8; POINTER_NUM_CARD_ENTITIES];
        let mut cmax = vec![0u8; POINTER_NUM_CARD_ENTITIES];
        let mut call = vec![0u32; POINTER_NUM_CARD_ENTITIES];
        let mut cfor = vec![0u32; POINTER_NUM_CARD_ENTITIES];
        arena
            .write_pointer_mask_batch_into(
                &mut at_mask,
                &mut ent_mask,
                &mut ca,
                &mut cmin,
                &mut cmax,
                &mut call,
                &mut cfor,
            )
            .expect("pointer masks");
        let bits = at_mask[0];
        let mut cands: Vec<(u8, u8, u32)> = Vec::new();
        for at in [10u8, 9u8, 5u8] {
            if (bits >> at) & 1 == 1 {
                if at == 5 {
                    let em = ent_mask[at as usize];
                    if let Some(slot) = (31..39).find(|&s| (em >> s) & 1 == 1) {
                        cands.push((at, slot as u8, 0));
                    }
                } else {
                    cands.push((at, 0, 0));
                }
            }
        }
        assert!(cands.len() >= 2, "need two shop candidates: {cands:?}");
        let max_c = cands.len();
        let ats: Vec<u8> = cands.iter().map(|c| c.0).collect();
        let slots: Vec<u8> = cands.iter().map(|c| c.1).collect();
        let cms: Vec<u32> = cands.iter().map(|c| c.2).collect();
        let tms = vec![0u32; max_c];
        let counts = vec![max_c as u8];
        let rollout = arena
            .start_closed_loop_rollout(
                ClosedLoopMode::Shop,
                &[0],
                &ats,
                &slots,
                &cms,
                &tms,
                &counts,
                max_c,
                2,
                4,
                16,
                1000.0,
            )
            .expect("shop rollout start");
        let n = rollout.world_count();
        assert_eq!(n, max_c * 2);
        let tv = TokenVersion::V9AllDeck;
        let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
        let mut status = vec![0u8; n];
        let mut g = vec![0.0f32; n * tv.global_dim()];
        let mut grp = vec![0.0f32; n * tv.group_flat_dim()];
        let mut cat = vec![0i64; n * cat_stride];
        let mut pad = vec![0u8; n * TOKEN_SEQ_LEN];
        let mut summary = vec![0.0f32; n * PHYSICS_SUMMARY_DIM];
        let mut atm = vec![0u32; n];
        let mut em = vec![0u64; n * NUM_POINTER_ACTION_TYPES];
        let mut c_a = vec![0u8; n * POINTER_NUM_CARD_ENTITIES];
        let mut cmin2 = vec![0u8; n * POINTER_NUM_CARD_ENTITIES];
        let mut cmax2 = vec![0u8; n * POINTER_NUM_CARD_ENTITIES];
        let mut call2 = vec![0u32; n * POINTER_NUM_CARD_ENTITIES];
        let mut cfor2 = vec![0u32; n * POINTER_NUM_CARD_ENTITIES];
        let mut pm = vec![0u16; n * SUBSET_MAX];
        let mut pf = vec![0f32; n * SUBSET_MAX * SUBSET_FEAT_DIM];
        let mut pc = vec![0i32; n];
        let mut dm = vec![0u16; n * SUBSET_MAX];
        let mut df = vec![0f32; n * SUBSET_MAX * SUBSET_FEAT_DIM];
        let mut dc = vec![0i32; n];
        write_rollout_obs(
            &rollout,
            &mut status,
            &mut g,
            &mut grp,
            &mut cat,
            &mut pad,
            &mut summary,
            &mut atm,
            &mut em,
            &mut c_a,
            &mut cmin2,
            &mut cmax2,
            &mut call2,
            &mut cfor2,
            &mut pm,
            &mut pf,
            &mut pc,
            &mut dm,
            &mut df,
            &mut dc,
        );
        // Every world should be running or terminal (never invalid) for valid legal actions.
        assert!(status.iter().all(|&s| s != CL_STATUS_INVALID));
    }

    #[test]
    fn closed_loop_rejects_unbounded_dimensions_and_overflow() {
        assert!(checked_mul_len(usize::MAX, 2, "test overflow").is_err());
        let rows: [ClosedLoopRow<'_>; 0] = [];
        let empty_u8: &[u8] = &[];
        let empty_u32: &[u32] = &[];
        let err = match start_closed_loop_rollout(
            &rows,
            TokenVersion::V8Physics,
            ClosedLoopMode::Shop,
            empty_u8,
            empty_u8,
            empty_u32,
            empty_u32,
            empty_u8,
            crate::MAX_LOOKAHEAD_CANDIDATES + 1,
            1,
            4,
            16,
            10.0,
        ) {
            Ok(_) => panic!("oversized max_candidates must be rejected"),
            Err(err) => err,
        };
        assert!(err.contains("max_candidates"), "{err}");
        let err = match start_closed_loop_rollout(
            &rows,
            TokenVersion::V8Physics,
            ClosedLoopMode::Shop,
            empty_u8,
            empty_u8,
            empty_u32,
            empty_u32,
            empty_u8,
            1,
            crate::MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE + 1,
            4,
            16,
            10.0,
        ) {
            Ok(_) => panic!("oversized worlds_per_candidate must be rejected"),
            Err(err) => err,
        };
        assert!(err.contains("worlds_per_candidate"), "{err}");
    }

    #[test]
    fn closed_loop_mode_parse_supports_combat_multi() {
        assert_eq!(
            ClosedLoopMode::parse("combat"),
            Some(ClosedLoopMode::Combat)
        );
        assert_eq!(ClosedLoopMode::parse("shop"), Some(ClosedLoopMode::Shop));
        assert_eq!(ClosedLoopMode::parse("pack"), Some(ClosedLoopMode::Pack));
        assert_eq!(ClosedLoopMode::parse("blind"), Some(ClosedLoopMode::Blind));
        assert_eq!(
            ClosedLoopMode::parse("combat_multi"),
            Some(ClosedLoopMode::CombatMulti(2))
        );
        assert_eq!(
            ClosedLoopMode::parse("combat_multi:2"),
            Some(ClosedLoopMode::CombatMulti(2))
        );
        assert_eq!(
            ClosedLoopMode::parse("COMBAT_MULTI:3"),
            Some(ClosedLoopMode::CombatMulti(3))
        );
        assert_eq!(
            ClosedLoopMode::parse("combat_multi:8"),
            Some(ClosedLoopMode::CombatMulti(8))
        );
        assert_eq!(ClosedLoopMode::parse("combat_multi:0"), None);
        assert_eq!(ClosedLoopMode::parse("combat_multi:9"), None);
        assert_eq!(ClosedLoopMode::parse("combat_multi:abc"), None);
        assert_eq!(
            ClosedLoopMode::parse("macro_antes"),
            Some(ClosedLoopMode::MacroAntes(1))
        );
        assert_eq!(
            ClosedLoopMode::parse("macro_antes:2"),
            Some(ClosedLoopMode::MacroAntes(2))
        );
        assert_eq!(
            ClosedLoopMode::parse("MACRO_ANTES:3"),
            Some(ClosedLoopMode::MacroAntes(3))
        );
        assert_eq!(ClosedLoopMode::parse("macro_antes:0"), None);
        assert_eq!(ClosedLoopMode::parse("macro_antes:4"), None);
        assert_eq!(ClosedLoopMode::parse("unknown"), None);
    }

    #[test]
    fn closed_loop_macro_antes_stops_at_target_ante() {
        let mut game = Game::new_run(&jackdaw_core::run::RunSpec {
            back: jackdaw_data::centers::B_RED,
            stake: 1,
            seed: "CL_MACRO_ANTES".to_string(),
            challenge: None,
        })
        .expect("new_run");
        game.gs.phase = Phase::Shop;
        game.gs.round_resets.ante = 2.0;

        let mut world = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        world.start_ante = 1;
        world.game = Some(game);
        update_world_status(
            &mut world,
            ClosedLoopMode::MacroAntes(2),
            Phase::Shop,
            4,
            128,
        );
        assert_eq!(world.status, CL_STATUS_RUNNING);

        world.game.as_mut().expect("game").gs.round_resets.ante = 3.0;
        update_world_status(
            &mut world,
            ClosedLoopMode::MacroAntes(2),
            Phase::Shop,
            4,
            128,
        );
        assert_eq!(world.status, CL_STATUS_CLEARED);
    }

    #[test]
    fn closed_loop_combat_multi_continues_after_first_blind_clear() {
        let mut shop_game = Game::new_run(&jackdaw_core::run::RunSpec {
            back: jackdaw_data::centers::B_RED,
            stake: 1,
            seed: "CL_MULTI_TEST".to_string(),
            challenge: None,
        })
        .expect("new_run");
        shop_game.gs.phase = Phase::Shop;

        let mut world = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        world.game = Some(shop_game);

        // Clearing Blind 1 (SelectingHand -> Shop) in CombatMulti(2) keeps running.
        update_world_status(
            &mut world,
            ClosedLoopMode::CombatMulti(2),
            Phase::SelectingHand,
            4,
            96,
        );
        assert_eq!(world.blinds_cleared, 1);
        assert_eq!(world.status, CL_STATUS_RUNNING);

        // Same transition in single-blind Combat stops immediately as cleared.
        let mut single = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        single.game = world.game.clone();
        update_world_status(
            &mut single,
            ClosedLoopMode::Combat,
            Phase::SelectingHand,
            4,
            96,
        );
        assert_eq!(single.status, CL_STATUS_CLEARED);

        // Clearing Blind 2 reaches target_blinds and marks CL_STATUS_CLEARED.
        update_world_status(
            &mut world,
            ClosedLoopMode::CombatMulti(2),
            Phase::SelectingHand,
            4,
            96,
        );
        assert_eq!(world.blinds_cleared, 2);
        assert_eq!(world.status, CL_STATUS_CLEARED);

        // CombatMulti ignores max_play_actions and relies on max_steps instead.
        let mut steps_world = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        steps_world.game = world.game.clone();
        steps_world.plays_done = 99;
        steps_world.steps_done = 10;
        update_world_status(
            &mut steps_world,
            ClosedLoopMode::CombatMulti(2),
            Phase::Shop,
            4,
            96,
        );
        assert_eq!(steps_world.status, CL_STATUS_RUNNING);
    }

    #[test]
    fn closed_loop_combat_multi_counts_blinds_when_started_from_shop_pack_or_blind() {
        let base = Game::new_run(&jackdaw_core::run::RunSpec {
            back: jackdaw_data::centers::B_RED,
            stake: 1,
            seed: "CL_MULTI_NONCOMBAT_START".to_string(),
            challenge: None,
        })
        .expect("new_run");
        let starts = [Phase::Shop, Phase::PackOpening, Phase::BlindSelect];
        for start in starts {
            let mut game = base.clone();
            game.gs.phase = start;
            let mut world = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
            world.game = Some(game);
            let mut step = |prev: Phase, next: Phase, status: u8, cleared: u32, steps: u32| {
                let game = world.game.as_mut().expect("game");
                game.gs.phase = next;
                world.steps_done = steps;
                update_world_status(&mut world, ClosedLoopMode::CombatMulti(2), prev, 4, 128);
                assert_eq!(
                    world.status, status,
                    "start={start:?} prev={prev:?} next={next:?}"
                );
                assert_eq!(
                    world.blinds_cleared, cleared,
                    "start={start:?} prev={prev:?} next={next:?}"
                );
            };
            match start {
                Phase::Shop => {
                    // SellJoker / other shop actions keep the world RUNNING.
                    step(Phase::Shop, Phase::Shop, CL_STATUS_RUNNING, 0, 1);
                    step(Phase::Shop, Phase::BlindSelect, CL_STATUS_RUNNING, 0, 2);
                }
                Phase::PackOpening => {
                    // Picking/skipping a pack leaves PackOpening into Shop, not CLEARED.
                    step(Phase::PackOpening, Phase::Shop, CL_STATUS_RUNNING, 0, 1);
                    step(Phase::Shop, Phase::BlindSelect, CL_STATUS_RUNNING, 0, 2);
                }
                Phase::BlindSelect => {
                    // Selecting/skipping a blind alone does not count a blind clear.
                    step(
                        Phase::BlindSelect,
                        Phase::SelectingHand,
                        CL_STATUS_RUNNING,
                        0,
                        1,
                    );
                }
                _ => unreachable!(),
            }
            if start != Phase::BlindSelect {
                step(
                    Phase::BlindSelect,
                    Phase::SelectingHand,
                    CL_STATUS_RUNNING,
                    0,
                    3,
                );
            }
            // First actual blind clear keeps RUNNING for CombatMulti(2).
            step(Phase::SelectingHand, Phase::Shop, CL_STATUS_RUNNING, 1, 4);
            // Second blind via next shop -> blind select -> hand keeps counting.
            step(Phase::Shop, Phase::BlindSelect, CL_STATUS_RUNNING, 1, 5);
            step(
                Phase::BlindSelect,
                Phase::SelectingHand,
                CL_STATUS_RUNNING,
                1,
                6,
            );
            step(Phase::SelectingHand, Phase::Shop, CL_STATUS_CLEARED, 2, 7);
        }
    }

    #[test]
    fn closed_loop_shop_pack_blind_modes_have_bounded_terminal_conditions() {
        let mut game = Game::new_run(&jackdaw_core::run::RunSpec {
            back: jackdaw_data::centers::B_RED,
            stake: 1,
            seed: "CL_SHOP_PACK_BLIND_TEST".to_string(),
            challenge: None,
        })
        .expect("new_run");

        // Shop stays RUNNING while still Shop, then clears on leaving Shop.
        game.gs.phase = Phase::Shop;
        let mut shop_world = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        shop_world.game = Some(game.clone());
        update_world_status(&mut shop_world, ClosedLoopMode::Shop, Phase::Shop, 4, 96);
        assert_eq!(shop_world.status, CL_STATUS_RUNNING);
        game.gs.phase = Phase::BlindSelect;
        shop_world.game = Some(game.clone());
        update_world_status(&mut shop_world, ClosedLoopMode::Shop, Phase::Shop, 4, 96);
        assert_eq!(shop_world.status, CL_STATUS_CLEARED);

        // Pack stays RUNNING while still PackOpening, then clears when pack exits.
        game.gs.phase = Phase::PackOpening;
        let mut pack_world = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        pack_world.game = Some(game.clone());
        update_world_status(
            &mut pack_world,
            ClosedLoopMode::Pack,
            Phase::PackOpening,
            4,
            96,
        );
        assert_eq!(pack_world.status, CL_STATUS_RUNNING);
        game.gs.phase = Phase::Shop;
        pack_world.game = Some(game.clone());
        update_world_status(
            &mut pack_world,
            ClosedLoopMode::Pack,
            Phase::PackOpening,
            4,
            96,
        );
        assert_eq!(pack_world.status, CL_STATUS_CLEARED);

        // BlindSelect candidate resolves on its immediate post-action state.
        game.gs.phase = Phase::SelectingHand;
        let mut blind_world = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        blind_world.game = Some(game.clone());
        update_world_status(
            &mut blind_world,
            ClosedLoopMode::Blind,
            Phase::BlindSelect,
            4,
            96,
        );
        assert_eq!(blind_world.status, CL_STATUS_CLEARED);

        // Horizon still aborts non-terminal worlds in the new modes.
        game.gs.phase = Phase::PackOpening;
        let mut timeout_world = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        timeout_world.game = Some(game);
        timeout_world.steps_done = 96;
        update_world_status(
            &mut timeout_world,
            ClosedLoopMode::Pack,
            Phase::PackOpening,
            4,
            96,
        );
        assert_eq!(timeout_world.status, CL_STATUS_ABORTED);
    }

    #[test]
    fn closed_loop_strided_prefix_matches_full_k_prefix_bit_exact() {
        let arena = arena_at_phase(Phase::SelectingHand);
        let (ats_all, slots_all, cms_all, tms_all) = combat_candidates(&arena);
        let max_c = 2usize;
        let ats = ats_all[..max_c].to_vec();
        let slots = slots_all[..max_c].to_vec();
        let cms = cms_all[..max_c].to_vec();
        let tms = tms_all[..max_c].to_vec();
        let counts = vec![max_c as u8];
        let full_k = 4usize;
        let n_min = 2usize;
        let budget_ms = 1000.0;
        let full = arena
            .start_closed_loop_rollout(
                ClosedLoopMode::Combat,
                &[0],
                &ats,
                &slots,
                &cms,
                &tms,
                &counts,
                max_c,
                full_k,
                4,
                16,
                budget_ms,
            )
            .expect("full rollout");
        let stage0 = arena
            .start_closed_loop_rollout_strided(
                ClosedLoopMode::Combat,
                &[0],
                &ats,
                &slots,
                &cms,
                &tms,
                &counts,
                max_c,
                n_min,
                4,
                16,
                budget_ms,
                full_k,
                0,
            )
            .expect("stage0 rollout");
        let stage1 = arena
            .start_closed_loop_rollout_strided(
                ClosedLoopMode::Combat,
                &[0],
                &ats,
                &slots,
                &cms,
                &tms,
                &counts,
                max_c,
                n_min,
                4,
                16,
                budget_ms,
                full_k,
                n_min,
            )
            .expect("stage1 rollout");
        type ObsBuf = (
            Vec<u8>,
            Vec<f32>,
            Vec<f32>,
            Vec<i64>,
            Vec<u8>,
            Vec<f32>,
            Vec<u32>,
            Vec<u64>,
            Vec<u8>,
            Vec<u8>,
            Vec<u8>,
            Vec<u32>,
            Vec<u32>,
            Vec<u16>,
            Vec<f32>,
            Vec<i32>,
            Vec<u16>,
            Vec<f32>,
            Vec<i32>,
        );
        let tv = TokenVersion::V9AllDeck;
        let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
        let alloc = |n: usize| -> ObsBuf {
            (
                vec![0u8; n],
                vec![0f32; n * tv.global_dim()],
                vec![0f32; n * tv.group_flat_dim()],
                vec![0i64; n * cat_stride],
                vec![0u8; n * TOKEN_SEQ_LEN],
                vec![0f32; n * PHYSICS_SUMMARY_DIM],
                vec![0u32; n],
                vec![0u64; n * NUM_POINTER_ACTION_TYPES],
                vec![0u8; n * POINTER_NUM_CARD_ENTITIES],
                vec![0u8; n * POINTER_NUM_CARD_ENTITIES],
                vec![0u8; n * POINTER_NUM_CARD_ENTITIES],
                vec![0u32; n * POINTER_NUM_CARD_ENTITIES],
                vec![0u32; n * POINTER_NUM_CARD_ENTITIES],
                vec![0u16; n * SUBSET_MAX],
                vec![0f32; n * SUBSET_MAX * SUBSET_FEAT_DIM],
                vec![0i32; n],
                vec![0u16; n * SUBSET_MAX],
                vec![0f32; n * SUBSET_MAX * SUBSET_FEAT_DIM],
                vec![0i32; n],
            )
        };
        let write = |r: &ClosedLoopRollout, b: &mut ObsBuf| {
            write_rollout_obs(
                r, &mut b.0, &mut b.1, &mut b.2, &mut b.3, &mut b.4, &mut b.5, &mut b.6, &mut b.7,
                &mut b.8, &mut b.9, &mut b.10, &mut b.11, &mut b.12, &mut b.13, &mut b.14,
                &mut b.15, &mut b.16, &mut b.17, &mut b.18,
            );
        };
        let mut bf = alloc(max_c * full_k);
        let mut b0 = alloc(max_c * n_min);
        let mut b1 = alloc(max_c * n_min);
        write(&full, &mut bf);
        write(&stage0, &mut b0);
        write(&stage1, &mut b1);
        for cand in 0..max_c {
            for r in 0..n_min {
                let fi = cand * full_k + r;
                let si0 = cand * n_min + r;
                let fi1 = cand * full_k + n_min + r;
                let si1 = cand * n_min + r;
                assert_eq!(bf.0[fi], b0.0[si0], "stage0 status cand={cand} r={r}");
                assert_eq!(bf.0[fi1], b1.0[si1], "stage1 status cand={cand} r={r}");
                for (name, full_slice, stage_slice) in [
                    (
                        "global",
                        &bf.1[fi * tv.global_dim()..(fi + 1) * tv.global_dim()],
                        &b0.1[si0 * tv.global_dim()..(si0 + 1) * tv.global_dim()],
                    ),
                    (
                        "group",
                        &bf.2[fi * tv.group_flat_dim()..(fi + 1) * tv.group_flat_dim()],
                        &b0.2[si0 * tv.group_flat_dim()..(si0 + 1) * tv.group_flat_dim()],
                    ),
                ] {
                    for (x, y) in full_slice.iter().zip(stage_slice.iter()) {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "stage0 {name} bit diff cand={cand} r={r}"
                        );
                    }
                }
                for (x, y) in bf.4[fi * TOKEN_SEQ_LEN..(fi + 1) * TOKEN_SEQ_LEN]
                    .iter()
                    .zip(b0.4[si0 * TOKEN_SEQ_LEN..(si0 + 1) * TOKEN_SEQ_LEN].iter())
                {
                    assert_eq!(*x, *y, "stage0 pad diff cand={cand} r={r}");
                }
                for (x, y) in bf.1[fi1 * tv.global_dim()..(fi1 + 1) * tv.global_dim()]
                    .iter()
                    .zip(b1.1[si1 * tv.global_dim()..(si1 + 1) * tv.global_dim()].iter())
                {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "stage1 global bit diff cand={cand} r={r}"
                    );
                }
            }
        }
    }

    #[test]
    fn closed_loop_records_guard_override_count() {
        let arena = arena_at_phase(Phase::Shop);
        let mut at_mask = vec![0u32; 1];
        let mut ent_mask = vec![0u64; NUM_POINTER_ACTION_TYPES];
        let mut ca = vec![0u8; POINTER_NUM_CARD_ENTITIES];
        let mut cmin = vec![0u8; POINTER_NUM_CARD_ENTITIES];
        let mut cmax = vec![0u8; POINTER_NUM_CARD_ENTITIES];
        let mut call = vec![0u32; POINTER_NUM_CARD_ENTITIES];
        let mut cfor = vec![0u32; POINTER_NUM_CARD_ENTITIES];
        arena
            .write_pointer_mask_batch_into(
                &mut at_mask,
                &mut ent_mask,
                &mut ca,
                &mut cmin,
                &mut cmax,
                &mut call,
                &mut cfor,
            )
            .expect("pointer masks");
        assert_ne!(at_mask[0] & (1 << 9), 0, "Reroll must be legal in Shop");
        let mut rollout = arena
            .start_closed_loop_rollout(
                ClosedLoopMode::Shop,
                &[0],
                &[9u8],
                &[0u8],
                &[0u32],
                &[0u32],
                &[1u8],
                1,
                1,
                4,
                32,
                60000.0,
            )
            .expect("shop reroll rollout");
        assert_eq!(rollout.world_count(), 1);
        assert_eq!(rollout.guard_override_count(), 0);
        rollout.worlds[0].rerolls_this_shop =
            balatro_core::action_map::MAX_SHOP_REROLLS_SAFETY_BOUND;
        rollout
            .step_pointer(&[9u8], &[0u8], &[0u32], &[0u32])
            .expect("guard-overridden reroll step");
        assert!(rollout.worlds[0].last_guard_overridden);
        assert_eq!(rollout.guard_override_count(), 1);
    }

    #[test]
    fn closed_loop_terminal_status_uses_true_win_for_ante8_boss_defeat() {
        let mut game = Game::new_run(&jackdaw_core::run::RunSpec {
            back: jackdaw_data::centers::B_RED,
            stake: 1,
            seed: "CL_ANTE8_TRUE_WIN_TEST".to_string(),
            challenge: None,
        })
        .expect("new_run");
        // Raw vendor Ante-8 Boss defeat: won=true, GameOver, ante == win_ante.
        game.gs.won = true;
        game.gs.phase = Phase::GameOver;
        game.gs.round_resets.ante = 8.0;
        game.gs.win_ante = 8.0;
        let mut world = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        world.game = Some(game.clone());
        update_world_status(
            &mut world,
            ClosedLoopMode::Combat,
            Phase::SelectingHand,
            4,
            96,
        );
        assert_eq!(
            world.status, CL_STATUS_LOST,
            "Ante-8 Boss defeat must be LOST, not CLEARED"
        );

        // Genuine Ante-8 win advances ante to 9 via EaseAnte (non-GameOver).
        game.gs.phase = Phase::Shop;
        game.gs.round_resets.ante = 9.0;
        let mut win_world = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        win_world.game = Some(game.clone());
        update_world_status(
            &mut win_world,
            ClosedLoopMode::Combat,
            Phase::SelectingHand,
            4,
            96,
        );
        assert_eq!(win_world.status, CL_STATUS_CLEARED);

        // Endless loss after a genuine win (ante 9 > win_ante 8) remains CLEARED.
        game.gs.phase = Phase::GameOver;
        let mut endless_world = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        endless_world.game = Some(game);
        update_world_status(
            &mut endless_world,
            ClosedLoopMode::Combat,
            Phase::SelectingHand,
            4,
            96,
        );
        assert_eq!(endless_world.status, CL_STATUS_CLEARED);
    }
    #[test]
    fn closed_loop_phase_boundary_cleared_is_not_a_blind_clear() {
        let mut game = Game::new_run(&jackdaw_core::run::RunSpec {
            back: jackdaw_data::centers::B_RED,
            stake: 1,
            seed: "CL_PHASE_BOUNDARY_CLEAR_TEST".to_string(),
            challenge: None,
        })
        .expect("new_run");

        // Shop -> BlindSelect (NextRound) is an episode boundary only.
        game.gs.phase = Phase::BlindSelect;
        let mut shop = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        shop.game = Some(game.clone());
        update_world_status(&mut shop, ClosedLoopMode::Shop, Phase::Shop, 4, 96);
        assert_eq!(shop.status, CL_STATUS_CLEARED);
        assert!(!shop.blind_cleared);
        assert!(!world_cleared_blind(&shop, shop.status));

        // PackOpening -> Shop (leave pack) is an episode boundary only.
        game.gs.phase = Phase::Shop;
        let mut pack = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        pack.game = Some(game.clone());
        update_world_status(&mut pack, ClosedLoopMode::Pack, Phase::PackOpening, 4, 96);
        assert_eq!(pack.status, CL_STATUS_CLEARED);
        assert!(!pack.blind_cleared);
        assert!(!world_cleared_blind(&pack, pack.status));

        // BlindSelect -> SelectingHand (choose/skip blind) is an episode boundary only.
        game.gs.phase = Phase::SelectingHand;
        let mut blind = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        blind.game = Some(game.clone());
        update_world_status(&mut blind, ClosedLoopMode::Blind, Phase::BlindSelect, 4, 96);
        assert_eq!(blind.status, CL_STATUS_CLEARED);
        assert!(!blind.blind_cleared);
        assert!(!world_cleared_blind(&blind, blind.status));

        // Combat SelectingHand -> next phase is a genuine blind clear only when
        // update_world_status observes the combat transition.
        game.gs.phase = Phase::Shop;
        let mut combat = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        combat.game = Some(game.clone());
        update_world_status(
            &mut combat,
            ClosedLoopMode::Combat,
            Phase::SelectingHand,
            4,
            96,
        );
        assert_eq!(combat.status, CL_STATUS_CLEARED);
        assert!(combat.blind_cleared);
        assert!(world_cleared_blind(&combat, combat.status));

        // A bare CLEARED status without the combat flag is never a clear.
        let mut fake = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_CLEARED);
        fake.game = Some(game);
        assert!(!fake.blind_cleared);
        assert!(!world_cleared_blind(&fake, CL_STATUS_CLEARED));
    }
}
