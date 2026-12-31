//! Single-environment `HybridEnvCore` state machine and auto-step advancement.

use super::*;

#[inline]
pub(super) fn to_combat_hint(sol: Option<&CombatSolution>) -> Option<CombatHint> {
    sol.map(|s| CombatHint {
        expected_score: s.expected_score,
        clears_blind: s.clears_blind,
        hand_type: s.hand_type.clone(),
        best_discard_ev: s.best_discard_ev,
        discard_upgrade_prob: s.discard_upgrade_prob,
        best_chips: s.best_chips,
        best_mult: s.best_mult,
    })
}

pub(super) fn encode_env_obs_and_mask(
    token_version: TokenVersion,
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    combat: Option<&CombatHint>,
    num_macro_actions: usize,
) -> ([f32; HYBRID_OBS_DIM], [bool; NUM_MACRO_ACTIONS]) {
    if token_version.uses_v8_layout() {
        // v8_physics/v9_all_deck policies consume entity tokens only; macro mask comes from the
        // shared core helper without building the legacy obs_v4 entity/observation tensor.
        (
            [0.0f32; HYBRID_OBS_DIM],
            encode_macro_mask(snapshot, mask, combat, num_macro_actions),
        )
    } else {
        encode_hybrid_obs_and_mask(snapshot, mask, combat, num_macro_actions)
    }
}

/// Auto-step `RoundEval` (`CashOut`) and `SelectingHand` strictly-improving joker swaps,
/// returning the latest `CombatSolution` so callers avoid solving combat twice.
pub fn advance_env_auto_steps(
    game: &mut Game,
    swaps_this_hand: &mut usize,
    scratch: &mut SolverScratch,
) -> Option<CombatSolution> {
    let mut candidates = CombatCandidates::default();
    advance_env_auto_steps_with_candidates(game, swaps_this_hand, scratch, &mut candidates)
}

/// Same as [`advance_env_auto_steps`] while also filling PlayHand candidates for the final
/// `SelectingHand` decision (zeros when the returned decision is not `SelectingHand`).
pub fn advance_env_auto_steps_with_candidates(
    game: &mut Game,
    swaps_this_hand: &mut usize,
    scratch: &mut SolverScratch,
    candidates_out: &mut CombatCandidates,
) -> Option<CombatSolution> {
    *candidates_out = CombatCandidates::default();
    while game.gs.phase != Phase::GameOver {
        if game.gs.phase == Phase::RoundEval {
            // `step` itself validates legality; avoid extracting a full ActionMask just for this.
            if game.step_in_place(&Action::CashOut).is_ok() {
                *swaps_this_hand = 0;
                continue;
            }
            return None;
        }
        if game.gs.phase == Phase::SelectingHand {
            let check_swaps = *swaps_this_hand < 4;
            let (combat, candidates) = solve_combat_with_candidates(game, check_swaps, scratch);
            if check_swaps
                && let Some(ref sol) = combat
                && let Some(&swap_idx) = sol.joker_swaps.first()
                && game
                    .step_in_place(&Action::SwapJokersRight(swap_idx))
                    .is_ok()
            {
                *swaps_this_hand += 1;
                continue;
            }
            *candidates_out = candidates;
            return combat;
        }
        return None;
    }
    None
}

/// Same as [`advance_env_auto_steps_with_candidates`] while also capturing the sorted
/// pure-physics PlayHand subset list for the final `SelectingHand` decision.
pub fn advance_env_auto_steps_with_subsets_and_candidates(
    game: &mut Game,
    swaps_this_hand: &mut usize,
    scratch: &mut SolverScratch,
    subsets_out: &mut PlaySubsets,
    candidates_out: &mut CombatCandidates,
) -> Option<CombatSolution> {
    advance_env_auto_steps_with_subsets_and_candidates_opt(
        game,
        swaps_this_hand,
        scratch,
        subsets_out,
        candidates_out,
        false,
    )
}

/// Pure-physics order-optimization variant of
/// [`advance_env_auto_steps_with_subsets_and_candidates`]. `optimize_order=false`
/// preserves the exact legacy behavior (including the auto `SwapJokersRight` loop);
/// `optimize_order=true` defers ordering to `optimize_hand_order_with_scratch` at
/// execution time in the caller.
pub fn advance_env_auto_steps_with_subsets_and_candidates_opt(
    game: &mut Game,
    swaps_this_hand: &mut usize,
    scratch: &mut SolverScratch,
    subsets_out: &mut PlaySubsets,
    candidates_out: &mut CombatCandidates,
    optimize_order: bool,
) -> Option<CombatSolution> {
    subsets_out.clear();
    *candidates_out = CombatCandidates::default();
    while game.gs.phase != Phase::GameOver {
        if game.gs.phase == Phase::RoundEval {
            if game.step_in_place(&Action::CashOut).is_ok() {
                *swaps_this_hand = 0;
                continue;
            }
            return None;
        }
        if game.gs.phase == Phase::SelectingHand {
            let check_swaps = *swaps_this_hand < 4;
            let (combat, candidates) = if optimize_order {
                solve_combat_with_subsets_and_candidates_opt(
                    game,
                    check_swaps,
                    true,
                    scratch,
                    subsets_out,
                )
            } else {
                solve_combat_with_subsets_and_candidates(game, check_swaps, scratch, subsets_out)
            };
            if !optimize_order
                && check_swaps
                && let Some(ref sol) = combat
                && let Some(&swap_idx) = sol.joker_swaps.first()
                && game
                    .step_in_place(&Action::SwapJokersRight(swap_idx))
                    .is_ok()
            {
                *swaps_this_hand += 1;
                continue;
            }
            *candidates_out = candidates;
            return combat;
        }
        return None;
    }
    None
}

/// Variant of [`advance_env_auto_steps_with_subsets_and_candidates_opt`] that skips
/// constructing unused legacy K_PLAY `CombatCandidates` (used by `step_pointer`).
pub fn advance_env_auto_steps_with_subsets_opt(
    game: &mut Game,
    swaps_this_hand: &mut usize,
    scratch: &mut SolverScratch,
    subsets_out: &mut PlaySubsets,
    optimize_order: bool,
) -> Option<CombatSolution> {
    subsets_out.clear();
    while game.gs.phase != Phase::GameOver {
        if game.gs.phase == Phase::RoundEval {
            if game.step_in_place(&Action::CashOut).is_ok() {
                *swaps_this_hand = 0;
                continue;
            }
            return None;
        }
        if game.gs.phase == Phase::SelectingHand {
            let check_swaps = *swaps_this_hand < 4;
            let combat = solve_combat_with_subsets_opt(
                game,
                check_swaps,
                optimize_order,
                scratch,
                subsets_out,
            );
            if !optimize_order
                && check_swaps
                && let Some(ref sol) = combat
                && let Some(&swap_idx) = sol.joker_swaps.first()
                && game
                    .step_in_place(&Action::SwapJokersRight(swap_idx))
                    .is_ok()
            {
                *swaps_this_hand += 1;
                continue;
            }
            return combat;
        }
        return None;
    }
    None
}

pub type StepBatchVecs = (Vec<f32>, Vec<u8>, Vec<StepOutcome>);

pub const TOKEN_CAT_STRIDE: usize = ENTITY_SLOTS * NUM_CAT_FIELDS;

/// Compact pre-reset entity-token payload captured exclusively on `TimeLimit.truncated`
/// transitions (wrapped in `Option<Box<_>>` on `StepOutcome` so non-truncated steps
/// incur zero heap allocations).
#[derive(Clone, Debug)]
pub struct TerminalTokenObs {
    pub obs_version: TokenVersion,
    pub global: Vec<f32>,
    pub group_feats: Vec<f32>,
    pub cat_ids: [i64; ENTITY_SLOTS * NUM_CAT_FIELDS],
    pub pad_mask: [u8; TOKEN_SEQ_LEN],
    pub physics_summary: [f32; PHYSICS_SUMMARY_DIM],
    pub privileged: Option<[f32; PRIV_DIM]>,
}

/// Output of a single `HybridEnvCore::step` (with SB3 auto-reset when `done || truncated`).
#[derive(Clone, Debug, Default)]
pub struct StepOutcome {
    pub reward: f32,
    pub done: bool,
    pub truncated: bool,
    pub ante: u32,
    pub dollars: i64,
    pub blinds_beaten: u64,
    pub won: bool,
    pub refused: bool,
    pub refused_error: Option<String>,
    pub steps: usize,
    pub terminal_obs: Option<Box<[f32; HYBRID_OBS_DIM]>>,
    pub terminal_token_obs: Option<Box<TerminalTokenObs>>,
    pub token_truncation: [u32; TOKEN_GROUPS],
    pub steering: Option<SteeringEpisode>,
    pub card_mask_attempt: bool,
    pub card_mask_fallback: bool,
    /// Exact run seed of the episode that just ended (training infra telemetry only).
    pub episode_seed: Option<String>,
    /// Exact stake of the episode that just ended (training infra telemetry only).
    pub episode_stake: u8,
    /// Exact deck key of the episode that just ended (training infra telemetry only).
    /// `None` for legacy default single-`b_red` runs to keep serialized metadata unchanged.
    pub episode_deck: Option<String>,
    /// True when the current episode was started from an FDR snapshot restore.
    pub is_fdr_restart: bool,
    /// Ante of the restored FDR snapshot (0 when not an FDR restart).
    pub fdr_source_ante: u8,
    /// True when an upstream engine panic was caught during step and the env was safely reset.
    pub upstream_panic_reset: bool,
}

/// Single-instance stateful Rust environment mirroring Python `BalatroHybridEnv` + `balatro-infer --env-stdio`.
/// Deterministic 64-bit FNV-1a + SplitMix64 finalizer for stake sampling from run seeds.
pub(super) fn stable_seed_u64(seed: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in seed.as_bytes() {
        h ^= u64::from(*byte);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut z = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Convert a 64-bit hash to a uniform `[0, 1)` f64 using the top 53 bits so the
/// mantissa is exact and the result can never round up to `1.0`.
#[inline]
pub(super) fn unit_from_u64(value: u64) -> f64 {
    ((value >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
}

/// Parse a deck/back center key (`b_red`, ..., `b_erratic`) into its `CenterId`.
/// Only the 15 standard deck backs are accepted; invalid keys return an error.
pub fn parse_deck_back(key: &str) -> Result<CenterId, String> {
    let norm = key.trim().to_ascii_lowercase();
    let id = jackdaw_data::center_by_key(&norm)
        .ok_or_else(|| format!("unknown deck/back key: {key}"))?;
    if id.get().set != CenterSet::Back || id == centers::B_CHALLENGE {
        return Err(format!("unsupported deck/back key: {key}"));
    }
    Ok(id)
}

/// Parse a `(deck_key, weight)` mixture into `(CenterId, weight)` pairs.
///
/// Unknown or unsupported deck keys are rejected. Non-finite / non-positive weights are
/// filtered out exactly like `stake_mixture`; an empty result preserves the fixed `back`.
pub fn parse_deck_mixture(entries: Vec<(String, f64)>) -> Result<Vec<(CenterId, f64)>, String> {
    let mut out = Vec::with_capacity(entries.len());
    for (key, weight) in entries {
        let id = parse_deck_back(&key)?;
        if weight.is_finite() && weight > 0.0 {
            out.push((id, weight));
        }
    }
    Ok(out)
}

/// Pure training-infrastructure reset request queued for PLR-style replay.
/// `deck = None` preserves legacy behavior (sample deterministically from the run seed,
/// which resolves to `back` when `deck_mixture` is empty).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResetTask {
    pub seed: String,
    pub stake: u8,
    pub deck: Option<CenterId>,
}

impl ResetTask {
    pub fn new(seed: impl Into<String>, stake: u8) -> Self {
        Self {
            seed: seed.into(),
            stake,
            deck: None,
        }
    }

    pub fn with_deck(seed: impl Into<String>, stake: u8, deck: Option<CenterId>) -> Self {
        Self {
            seed: seed.into(),
            stake,
            deck,
        }
    }
}

pub struct HybridEnvCore {
    pub(super) stake: u8,
    /// `(stake, weight)` mixture; empty = always use fixed `stake`.
    pub(super) stake_mixture: Vec<(u8, f64)>,
    pub(super) current_stake: u8,
    /// Fixed/default deck back. Preserved bit-exact when `deck_mixture` is empty.
    pub(super) back: CenterId,
    /// `(deck, weight)` mixture; empty = always use fixed `back`.
    pub(super) deck_mixture: Vec<(CenterId, f64)>,
    /// Deck sampled/selected for the current episode.
    pub(super) current_back: CenterId,
    pub(super) seed_prefix: String,
    pub(super) max_steps: usize,
    pub(super) stop_on_win: bool,
    /// Pure-physics execution-time joker/card order optimization for selected PlayHands.
    /// Default `false` preserves bit-for-bit legacy behavior.
    pub(super) optimize_order: bool,
    pub(super) reward_mode_v2: bool,
    pub(super) reward_mode_pure_win: bool,
    pub(super) reward_mode_pure_progress_win: bool,
    pub(super) reward_mode_convex_progress_win: bool,
    pub(super) reward_config: RewardConfig,
    pub(super) hard_seeds: Vec<String>,
    pub(super) hard_seed_offset: usize,
    /// Pure training-infrastructure FIFO of explicit `(run_seed, stake, deck?)` reset requests.
    pub(super) reset_queue: Arc<Mutex<VecDeque<ResetTask>>>,
    pub(super) current_run_seed: String,
    pub(super) panic_seed_buf: String,
    pub(super) num_macro_actions: usize,
    /// Rust-internal Failure-Driven Restart runtime (`None` = OFF, zero-allocation hot path).
    pub(super) fdr: Option<FdrRuntime>,
    pub(super) fdr_config: FdrConfig,
    pub(super) episode_fdr_restart: bool,
    pub(super) episode_fdr_source_ante: u8,

    pub(super) game: Option<Game>,
    #[cfg(test)]
    pub(super) panic_after_queue_peek: bool,
    pub(super) episode_counter: usize,
    pub(super) steps: usize,
    pub(super) blinds_beaten: u64,
    pub(super) prev_blinds: u64,
    pub(super) prev_ante: u32,
    pub(super) prev_planet_levels: u64,
    pub(super) prev_chip_ratio: f64,
    pub(super) prev_won: bool,
    pub(super) swaps_this_hand: usize,
    pub(super) rerolls_this_shop: usize,
    pub(super) sells_this_shop: usize,
    pub(super) last_sold_joker_score: Option<f64>,
    pub(super) last_phase: Option<PhaseKind>,
    // Telemetry-only per-run accumulators (never read by observation/reward/policy paths).
    pub(super) run_shop_exit_dollars_sum: f64,
    pub(super) run_shop_exit_count: u64,
    pub(super) run_shop_exit_at_cap_count: u64,
    pub(super) run_shop_action_count: u64,
    pub(super) run_buy_and_use_count: u64,
    pub(super) run_rerolls: u64,
    pub(super) run_ante4_jokers: Option<u32>,
    pub(super) run_reroll_boss_available_decisions: u64,
    pub(super) run_reroll_boss_used_decisions: u64,
    pub(super) run_oneshot_opportunities: u64,
    pub(super) run_missed_oneshot_clears: u64,

    pub obs: [f32; HYBRID_OBS_DIM],
    pub action_mask: [bool; NUM_MACRO_ACTIONS],
    pub token: EntityTokens,
    pub(super) token_version: TokenVersion,
    pub(super) physics_cache: PhysicsProbeCache,
    /// Training-only privileged critic features (never part of public observation/tokens).
    pub(super) privileged: [f32; PRIV_DIM],
    pub(super) snapshot: StateSnapshot,
    pub(super) snapshot_prev: StateSnapshot,
    pub(super) mask: ActionMask,
    pub(super) pointer_mask: PointerMask,
    pub(super) combat: Option<CombatSolution>,
    pub(super) play_candidates: CombatCandidates,
    pub(super) play_subsets: PlaySubsets,
    pub(super) solver_scratch: SolverScratch,
    pub(super) prev_subset_ptrs: (usize, usize),
    pub(super) prev_play_count: usize,
    pub(super) prev_disc_count: usize,
    pub(super) boss_impact_cache_key: Option<u64>,
    pub(super) boss_impact_cache_val: balatro_core::encoder::BossImpactHint,
    pub(super) boss_impact_detail_cache_val: BossImpactDetail,
    pub physics_summary: PhysicsSummary,
}

impl HybridEnvCore {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        stake: u8,
        stake_mixture: Vec<(u8, f64)>,
        seed_prefix: String,
        max_steps: usize,
        reward_mode: &str,
        reward_config: RewardConfig,
        hard_seeds: Vec<String>,
        num_macro_actions: usize,
        stop_on_win: bool,
        optimize_order: bool,
        token_version: TokenVersion,
    ) -> Result<Self, String> {
        Self::new_with_back(
            stake,
            stake_mixture,
            seed_prefix,
            max_steps,
            reward_mode,
            reward_config,
            hard_seeds,
            num_macro_actions,
            stop_on_win,
            optimize_order,
            token_version,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_back(
        stake: u8,
        stake_mixture: Vec<(u8, f64)>,
        seed_prefix: String,
        max_steps: usize,
        reward_mode: &str,
        reward_config: RewardConfig,
        hard_seeds: Vec<String>,
        num_macro_actions: usize,
        stop_on_win: bool,
        optimize_order: bool,
        token_version: TokenVersion,
        back: Option<CenterId>,
    ) -> Result<Self, String> {
        Self::new_with_back_fdr(
            stake,
            stake_mixture,
            seed_prefix,
            max_steps,
            reward_mode,
            reward_config,
            hard_seeds,
            num_macro_actions,
            stop_on_win,
            optimize_order,
            token_version,
            back,
            FdrConfig::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_back_fdr(
        stake: u8,
        stake_mixture: Vec<(u8, f64)>,
        seed_prefix: String,
        max_steps: usize,
        reward_mode: &str,
        reward_config: RewardConfig,
        hard_seeds: Vec<String>,
        num_macro_actions: usize,
        stop_on_win: bool,
        optimize_order: bool,
        token_version: TokenVersion,
        back: Option<CenterId>,
        fdr_config: FdrConfig,
    ) -> Result<Self, String> {
        Self::new_with_back_fdr_and_decks(
            stake,
            stake_mixture,
            seed_prefix,
            max_steps,
            reward_mode,
            reward_config,
            hard_seeds,
            num_macro_actions,
            stop_on_win,
            optimize_order,
            token_version,
            back,
            fdr_config,
            Vec::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_back_fdr_and_decks(
        stake: u8,
        stake_mixture: Vec<(u8, f64)>,
        seed_prefix: String,
        max_steps: usize,
        reward_mode: &str,
        reward_config: RewardConfig,
        hard_seeds: Vec<String>,
        num_macro_actions: usize,
        stop_on_win: bool,
        optimize_order: bool,
        token_version: TokenVersion,
        back: Option<CenterId>,
        fdr_config: FdrConfig,
        deck_mixture: Vec<(CenterId, f64)>,
    ) -> Result<Self, String> {
        Self::new_with_back_fdr_shared(
            stake,
            stake_mixture,
            seed_prefix,
            max_steps,
            reward_mode,
            reward_config,
            hard_seeds,
            num_macro_actions,
            stop_on_win,
            optimize_order,
            token_version,
            back,
            fdr_config,
            None,
            deck_mixture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_with_back_fdr_shared(
        stake: u8,
        stake_mixture: Vec<(u8, f64)>,
        seed_prefix: String,
        max_steps: usize,
        reward_mode: &str,
        reward_config: RewardConfig,
        hard_seeds: Vec<String>,
        num_macro_actions: usize,
        stop_on_win: bool,
        optimize_order: bool,
        token_version: TokenVersion,
        back: Option<CenterId>,
        fdr_config: FdrConfig,
        fdr_ring: Option<Arc<Mutex<FdrSnapshotRing>>>,
        deck_mixture: Vec<(CenterId, f64)>,
    ) -> Result<Self, String> {
        let back = back.unwrap_or(centers::B_RED);
        if fdr_config.ring_cap > crate::MAX_FDR_RING_CAP {
            return Err(format!(
                "fdr_ring_cap must be <= {}, got {}",
                crate::MAX_FDR_RING_CAP,
                fdr_config.ring_cap
            ));
        }
        let num_macro_actions = num_macro_actions.clamp(1, NUM_MACRO_ACTIONS);
        let stake_mixture: Vec<(u8, f64)> = stake_mixture
            .into_iter()
            .filter(|&(_, weight)| weight.is_finite() && weight > 0.0)
            .map(|(stake, weight)| (stake.clamp(1, 8), weight))
            .collect();
        let deck_mixture: Vec<(CenterId, f64)> = deck_mixture
            .into_iter()
            .filter(|&(_, weight)| weight.is_finite() && weight > 0.0)
            .collect();
        let fdr = FdrRuntime::new(fdr_config, &seed_prefix, fdr_ring);
        let mut dummy_game = Game::new_run(&RunSpec {
            back,
            stake,
            seed: format!("{seed_prefix}INIT"),
            challenge: None,
        })?;
        let mut swaps = 0usize;
        let mut solver_scratch = SolverScratch::default();
        let mut play_candidates = CombatCandidates::default();
        let mut play_subsets = PlaySubsets::default();
        let combat = advance_env_auto_steps_with_subsets_and_candidates_opt(
            &mut dummy_game,
            &mut swaps,
            &mut solver_scratch,
            &mut play_subsets,
            &mut play_candidates,
            optimize_order,
        );
        let snap = extract_snapshot(&dummy_game);
        let (mask, pointer_mask) = balatro_core::extract_action_mask_and_pointer_mask(&dummy_game);
        let hint = to_combat_hint(combat.as_ref());
        let (obs, amask) = encode_env_obs_and_mask(
            token_version,
            &snap,
            &mask,
            hint.as_ref(),
            num_macro_actions,
        );
        let init_planet_levels = total_planet_levels_gained(&dummy_game);
        let mut env = Self {
            stake,
            stake_mixture,
            current_stake: stake,
            back,
            deck_mixture,
            current_back: back,
            seed_prefix,
            max_steps,
            stop_on_win,
            optimize_order,
            reward_mode_v2: reward_mode == "v2",
            reward_mode_pure_win: reward_mode == "pure_win",
            reward_mode_pure_progress_win: reward_mode == "pure_progress_win",
            reward_mode_convex_progress_win: reward_mode == "convex_progress_win",
            reward_config,
            hard_seeds: hard_seeds
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
            hard_seed_offset: 0,
            reset_queue: Arc::new(Mutex::new(VecDeque::new())),
            current_run_seed: String::new(),
            panic_seed_buf: String::new(),
            num_macro_actions,
            fdr,
            fdr_config,
            episode_fdr_restart: false,
            episode_fdr_source_ante: 0,
            game: Some(dummy_game),
            #[cfg(test)]
            panic_after_queue_peek: false,
            episode_counter: 0,
            steps: 0,
            blinds_beaten: 0,
            prev_blinds: 0,
            prev_ante: 1,
            prev_planet_levels: init_planet_levels,
            prev_chip_ratio: 0.0,
            prev_won: false,
            swaps_this_hand: 0,
            rerolls_this_shop: 0,
            sells_this_shop: 0,
            last_sold_joker_score: None,
            last_phase: None,
            run_shop_exit_dollars_sum: 0.0,
            run_shop_exit_count: 0,
            run_shop_exit_at_cap_count: 0,
            run_shop_action_count: 0,
            run_buy_and_use_count: 0,
            run_rerolls: 0,
            run_ante4_jokers: None,
            run_reroll_boss_available_decisions: 0,
            run_reroll_boss_used_decisions: 0,
            run_oneshot_opportunities: 0,
            run_missed_oneshot_clears: 0,
            obs,
            action_mask: amask,
            token: EntityTokens::zeroed_for(token_version),
            token_version,
            physics_cache: PhysicsProbeCache::default(),
            privileged: [0.0; PRIV_DIM],
            snapshot_prev: snap.clone(),
            snapshot: snap,
            mask,
            pointer_mask,
            combat,
            play_candidates,
            play_subsets,
            solver_scratch,
            prev_subset_ptrs: (0, 0),
            prev_play_count: crate::hybrid_env::SUBSET_MAX,
            prev_disc_count: crate::hybrid_env::SUBSET_MAX,
            boss_impact_cache_key: None,
            boss_impact_cache_val: balatro_core::encoder::BossImpactHint::default(),
            boss_impact_detail_cache_val: BossImpactDetail::default(),
            physics_summary: PhysicsSummary::default(),
        };
        env.reset(None)?;
        // Keep `episode_counter == 0` until the caller's first explicit `reset` / `reset_all`.
        env.episode_counter = 0;
        Ok(env)
    }

    /// Seed selected for the current `episode_counter` slot.
    ///
    /// Vector envs assign each rank a distinct `hard_seed_offset` (rank) so only 1/4 of
    /// envs replay a hard seed at any given episode and the chosen hard-seed index is
    /// offset per rank (avoiding all envs duplicating `hard_seeds[0]` at cycle start).
    pub(super) fn next_run_seed(&self, seed: Option<u64>) -> String {
        if let Some(s) = seed {
            return format!("{}{}", self.seed_prefix, s);
        }
        let hard_pos = self.episode_counter + self.hard_seed_offset;
        if !self.hard_seeds.is_empty() && hard_pos.is_multiple_of(4) {
            let idx = ((hard_pos / 4) + self.hard_seed_offset) % self.hard_seeds.len();
            return self.hard_seeds[idx].clone();
        }
        format!("{}{}", self.seed_prefix, self.episode_counter)
    }

    /// Sample the episode stake from the configured mixture using a deterministic hash of
    /// the episode's run seed (so `reset(seed)` reproduces the same stake on replay).
    pub(super) fn sample_stake(&self, run_seed: &str) -> u8 {
        if self.stake_mixture.is_empty() {
            return self.stake;
        }
        let total: f64 = self.stake_mixture.iter().map(|&(_, weight)| weight).sum();
        if total <= 0.0 {
            return self.stake;
        }
        let unit = unit_from_u64(stable_seed_u64(run_seed));
        let target = unit * total;
        let mut acc = 0.0;
        for &(stake, weight) in &self.stake_mixture {
            acc += weight;
            if target < acc {
                return stake;
            }
        }
        self.stake_mixture
            .last()
            .map_or(self.stake, |&(stake, _)| stake)
    }

    /// Sample the episode deck from the configured mixture using a deterministic,
    /// domain-separated hash of the episode's run seed. Empty mixture keeps `self.back`.
    pub(super) fn sample_deck(&self, run_seed: &str) -> CenterId {
        if self.deck_mixture.is_empty() {
            return self.back;
        }
        let total: f64 = self.deck_mixture.iter().map(|&(_, weight)| weight).sum();
        if total <= 0.0 {
            return self.back;
        }
        // Domain separation ("unit separator" + "deck") keeps deck sampling independent
        // from stake sampling for the same run seed.
        let mut hash_input = String::with_capacity(run_seed.len() + 6);
        hash_input.push_str(run_seed);
        hash_input.push('\u{001f}');
        hash_input.push_str("deck");
        let unit = unit_from_u64(stable_seed_u64(&hash_input));
        let target = unit * total;
        let mut acc = 0.0;
        for &(deck, weight) in &self.deck_mixture {
            acc += weight;
            if target < acc {
                return deck;
            }
        }
        self.deck_mixture
            .last()
            .map_or(self.back, |&(deck, _)| deck)
    }

    /// Training-infrastructure telemetry: deck key emitted only for non-legacy deck runs.
    /// Default single-`b_red` runs return `None` to keep serialized metadata byte-identical.
    pub(super) fn deck_telemetry(&self) -> Option<String> {
        if !self.deck_mixture.is_empty() || self.current_back != centers::B_RED {
            Some(self.current_back.key().to_string())
        } else {
            None
        }
    }

    pub(super) fn reset_run_telemetry(&mut self) {
        self.run_shop_exit_dollars_sum = 0.0;
        self.run_shop_exit_count = 0;
        self.run_shop_exit_at_cap_count = 0;
        self.run_shop_action_count = 0;
        self.run_buy_and_use_count = 0;
        self.run_rerolls = 0;
        self.run_ante4_jokers = None;
        self.run_reroll_boss_available_decisions = 0;
        self.run_reroll_boss_used_decisions = 0;
        self.run_oneshot_opportunities = 0;
        self.run_missed_oneshot_clears = 0;
    }

    pub(super) fn clear_state_for_panic_recovery(&mut self) {
        self.game = None;
        self.physics_cache.clear();
        self.play_subsets.clear();
        self.play_candidates = CombatCandidates::default();
        self.solver_scratch = SolverScratch::default();
        self.token = EntityTokens::zeroed_for(self.token_version);
        self.obs = [0.0; HYBRID_OBS_DIM];
        self.action_mask = [false; NUM_MACRO_ACTIONS];
        self.privileged = [0.0; PRIV_DIM];
        self.physics_summary = PhysicsSummary::default();
        self.snapshot = StateSnapshot::default();
        self.snapshot_prev = StateSnapshot::default();
        self.mask = ActionMask::default();
        self.pointer_mask = PointerMask::default();
        self.combat = None;
        self.prev_subset_ptrs = (0, 0);
        self.prev_play_count = SUBSET_MAX;
        self.prev_disc_count = SUBSET_MAX;
        self.boss_impact_cache_key = None;
        self.boss_impact_cache_val = balatro_core::encoder::BossImpactHint::default();
        self.boss_impact_detail_cache_val = BossImpactDetail::default();
        self.current_run_seed.clear();
        self.panic_seed_buf.clear();
        self.current_stake = self.stake;
        self.current_back = self.back;
        self.steps = 0;
        self.blinds_beaten = 0;
        self.prev_blinds = 0;
        self.prev_ante = 1;
        self.prev_planet_levels = 0;
        self.prev_chip_ratio = 0.0;
        self.prev_won = false;
        self.swaps_this_hand = 0;
        self.rerolls_this_shop = 0;
        self.sells_this_shop = 0;
        self.last_sold_joker_score = None;
        self.last_phase = None;
        self.episode_fdr_restart = false;
        self.episode_fdr_source_ante = 0;
        self.reset_run_telemetry();
        if let Some(fdr) = self.fdr.as_mut() {
            fdr.clear_pending();
        }
    }

    pub fn reset(&mut self, seed: Option<u64>) -> Result<(), String> {
        self.reset_inner(seed, true)
    }

    pub(super) fn reset_inner(
        &mut self,
        seed: Option<u64>,
        compute_obs_v4: bool,
    ) -> Result<(), String> {
        // Peek the queued task and commit its removal only after the reset succeeds. A panic
        // during reset must not consume/lose a PLR task.
        let queued = if seed.is_none() {
            lock_unpoisoned(&self.reset_queue).front().cloned()
        } else {
            None
        };
        #[cfg(test)]
        if self.panic_after_queue_peek {
            self.panic_after_queue_peek = false;
            panic!("synthetic reset panic after queue peek");
        }
        let from_queue = queued.is_some();
        let (run_seed, stake, queued_deck) = match queued {
            Some(task) => (task.seed, task.stake, task.deck),
            None => {
                let run_seed = self.next_run_seed(seed);
                let stake = self.sample_stake(&run_seed);
                (run_seed, stake, None)
            }
        };
        let deck = queued_deck.unwrap_or_else(|| self.sample_deck(&run_seed));
        self.current_run_seed = run_seed.clone();
        self.current_stake = stake;
        self.current_back = deck;
        self.episode_counter += 1;
        self.steps = 0;
        self.blinds_beaten = 0;
        self.swaps_this_hand = 0;
        self.rerolls_this_shop = 0;
        self.sells_this_shop = 0;
        self.last_sold_joker_score = None;
        self.episode_fdr_restart = false;
        self.episode_fdr_source_ante = 0;
        if let Some(fdr) = self.fdr.as_mut() {
            fdr.clear_pending();
        }
        self.reset_run_telemetry();

        let mut old_game = self.game.take();
        let restored = if seed.is_none() && !from_queue {
            match self.fdr.as_mut() {
                Some(fdr) => {
                    // An invalid FDR snapshot must never abort the reset or discard old_game:
                    // fall through to the fresh-seed reset path below.
                    try_restore_fdr_snapshot(fdr, &run_seed, &mut old_game, self.back, stake)
                        .unwrap_or_default()
                }
                None => None,
            }
        } else {
            None
        };
        let restored_fdr = restored.is_some();
        let mut g = match restored {
            Some((game, meta)) => {
                self.episode_fdr_restart = true;
                self.episode_fdr_source_ante = meta.source_ante;
                self.current_stake = (game.gs.stake.round() as u8).clamp(1, 8);
                self.current_back = game.gs.back;
                game
            }
            None => match Game::new_run(&RunSpec {
                back: deck,
                stake,
                seed: run_seed,
                challenge: None,
            }) {
                Ok(game) => {
                    drop(old_game.take());
                    game
                }
                Err(err) => {
                    self.game = old_game;
                    return Err(err);
                }
            },
        };
        let mut play_candidates = CombatCandidates::default();
        let mut play_subsets = PlaySubsets::default();
        let mut combat = if restored_fdr {
            if g.gs.phase == Phase::SelectingHand {
                let (sol, cands) = solve_combat_with_subsets_and_candidates_opt(
                    &g,
                    false,
                    self.optimize_order,
                    &mut self.solver_scratch,
                    &mut play_subsets,
                );
                play_candidates = cands;
                sol
            } else {
                None
            }
        } else {
            advance_env_auto_steps_with_subsets_and_candidates_opt(
                &mut g,
                &mut self.swaps_this_hand,
                &mut self.solver_scratch,
                &mut play_subsets,
                &mut play_candidates,
                self.optimize_order,
            )
        };
        repair_deadlocked_pack(&mut g);

        let snap = extract_snapshot(&g);
        balatro_core::extract_action_mask_and_pointer_mask_into(
            &g,
            &mut self.mask,
            &mut self.pointer_mask,
        );
        if let Some(sol) = combat.as_mut() {
            enrich_combat_features(&snap, &self.mask, sol);
        }
        let hint = to_combat_hint(combat.as_ref());
        let (obs, amask) = if compute_obs_v4 {
            encode_env_obs_and_mask(
                self.token_version,
                &snap,
                &self.mask,
                hint.as_ref(),
                self.num_macro_actions,
            )
        } else {
            (self.obs, self.action_mask)
        };
        let boss_key = boss_impact_cache_key(&snap);
        let (boss_impact, boss_detail) = estimate_boss_impact_detail(&snap);
        self.boss_impact_cache_key = Some(boss_key);
        self.boss_impact_cache_val = boss_impact;
        self.boss_impact_detail_cache_val = boss_detail;
        let (physics_hint, probe_detail) = if self.token_version.uses_v8_layout() {
            let (h, d) = compute_physics_hint_cached_with_detail(&g, &mut self.physics_cache);
            (Some(h), d)
        } else {
            (None, ProbePhysicsDetail::default())
        };
        balatro_core::token_encoder::encode_entity_tokens_into(
            self.token_version,
            &snap,
            hint.as_ref(),
            Some(&boss_impact),
            physics_hint.as_ref(),
            &mut self.token,
        );
        let physics_summary = build_physics_summary(
            &snap,
            combat.as_ref(),
            &play_subsets,
            &boss_detail,
            &probe_detail,
        );
        let privileged = privileged_vec(&g);

        let blind_chips = snap.blind_chips.max(1.0);
        self.prev_blinds = 0;
        self.prev_ante = (g.gs.round_resets.ante.max(1.0)) as u32;
        self.prev_planet_levels = total_planet_levels_gained(&g);
        self.prev_chip_ratio = (snap.chips / blind_chips).min(1.0);
        self.prev_won = balatro_core::is_true_win(&g.gs);
        self.last_phase = Some(snap.phase);

        self.obs = obs;
        self.action_mask = amask;
        self.physics_summary = physics_summary;
        self.privileged = privileged;
        self.snapshot = snap;
        self.combat = combat;
        self.play_candidates = play_candidates;
        self.play_subsets = play_subsets;
        if from_queue {
            let commit_seed = self.current_run_seed.clone();
            let commit_stake = self.current_stake;
            let commit_deck = self.current_back;
            let mut queue = lock_unpoisoned(&self.reset_queue);
            if queue.front().is_some_and(|task| {
                task.seed == commit_seed
                    && task.stake == commit_stake
                    && task.deck.is_none_or(|d| d == commit_deck)
            }) {
                queue.pop_front();
            }
        }
        self.game = Some(g);
        Ok(())
    }

    #[inline]
    pub fn fdr_enabled(&self) -> bool {
        self.fdr_config.enabled()
    }

    pub fn fdr_stats_json(&self) -> String {
        match self.fdr.as_ref() {
            Some(fdr) => fdr.stats_json().to_string(),
            None => fdr_disabled_stats_json(self.fdr_config).to_string(),
        }
    }

    #[cfg(test)]
    pub(super) fn fdr_ring_len(&self) -> usize {
        self.fdr
            .as_ref()
            .map_or(0, |fdr| lock_unpoisoned(&fdr.ring).len())
    }

    #[cfg(test)]
    pub(super) fn fdr_pending_ante(&self) -> Option<u8> {
        self.fdr.as_ref().and_then(|fdr| fdr.pending_source_ante())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn fdr_after_step(
        &mut self,
        prev_phase: PhaseKind,
        next_phase: PhaseKind,
        ante: u32,
        hands_played: f64,
        done: bool,
        truncated: bool,
        won: bool,
    ) {
        let Some(fdr) = self.fdr.as_mut() else {
            return;
        };
        if done || truncated {
            fdr.finalize_episode(done, truncated, won);
            return;
        }
        if should_capture_fdr_snapshot(prev_phase, next_phase, ante, hands_played, &fdr.config)
            && let Some(game) = self.game.as_ref()
        {
            fdr.snapshot_game_with_deck(game, ante, Some(self.current_back));
        }
    }

    pub(super) fn resolve_direct_action(&mut self, macro_id: usize, phase: Phase) -> Action {
        let canonical_op = canonical_op_for_macro(macro_id);
        let mut rerolls = self.rerolls_this_shop;
        let action = {
            let policy = crate::env_common::DefaultActionPolicy {
                combat: self.combat.as_ref(),
            };
            resolve_macro_action(
                macro_id,
                phase,
                &self.snapshot,
                &self.mask,
                &policy,
                &mut rerolls,
            )
        };
        self.rerolls_this_shop = rerolls;
        if canonical_op == MacroOp::UseConsumable {
            let idx = macro_id - 31;
            if self
                .mask
                .usable_consumable_choices
                .iter()
                .any(|c| c.index == idx)
            {
                self.swaps_this_hand = 0;
            }
        }
        if phase == Phase::SelectingHand
            && matches!(
                canonical_op,
                MacroOp::PlayHand | MacroOp::SwapJokersRight | MacroOp::Discard | MacroOp::SellCard
            )
        {
            self.swaps_this_hand = 0;
        }
        action
    }

    pub fn step(&mut self, macro_id: usize, auto_reset: bool) -> Result<StepOutcome, String> {
        self.step_internal(macro_id, None, auto_reset)
    }

    pub fn step_with_card_mask(
        &mut self,
        macro_id: usize,
        card_mask: u32,
        auto_reset: bool,
    ) -> Result<StepOutcome, String> {
        self.step_internal(macro_id, Some(card_mask), auto_reset)
    }

    pub fn pointer_mask(&self) -> &PointerMask {
        &self.pointer_mask
    }

    pub(super) fn step_internal(
        &mut self,
        macro_id: usize,
        card_mask: Option<u32>,
        auto_reset: bool,
    ) -> Result<StepOutcome, String> {
        validate_macro_action_id(macro_id, self.num_macro_actions)?;
        let canonical_op = canonical_op_for_macro(macro_id);
        let cur_phase = self
            .game
            .as_ref()
            .ok_or_else(|| "HybridEnvCore game missing".to_string())?
            .gs
            .phase;

        if cur_phase != Phase::SelectingHand {
            self.swaps_this_hand = 0;
        }
        if cur_phase != Phase::Shop {
            self.rerolls_this_shop = 0;
        }

        let legacy_action = self.resolve_direct_action(macro_id, cur_phase);
        let mut card_mask_attempt = false;
        let mut card_mask_fallback = false;
        let mut direct_action: Option<Action> = None;
        if let Some(mask) = card_mask
            && mask != 0
            && matches!(macro_id, 3 | 4)
            && cur_phase == Phase::SelectingHand
        {
            card_mask_attempt = true;
            match decode_card_mask(mask, self.snapshot.hand.len()) {
                Some(indices) => {
                    self.swaps_this_hand = 0;
                    direct_action = Some(if macro_id == 3 {
                        Action::PlayHand(indices)
                    } else {
                        Action::Discard(indices)
                    });
                }
                None => {
                    card_mask_fallback = true;
                }
            }
        }
        let used_direct = direct_action.is_some();
        let action = direct_action.unwrap_or_else(|| legacy_action.clone());
        let context = canonical_action_context(macro_id, canonical_op);
        let fallback = used_direct.then_some(legacy_action);
        self.step_action_tail(
            action,
            fallback,
            context,
            card_mask_attempt,
            card_mask_fallback,
            auto_reset,
            true,
            true,
            true,
        )
    }

    /// Pointer-policy step: action type + absolute entity token slot + subset card mask +
    /// card-target hand-slot mask. Mirrors legacy guard overrides and reward/telemetry.
    pub fn step_pointer(
        &mut self,
        action_type: usize,
        entity_slot: usize,
        card_mask: u32,
        target_mask: u32,
        auto_reset: bool,
    ) -> Result<StepOutcome, String> {
        self.step_pointer_with_obs(
            action_type,
            entity_slot,
            card_mask,
            target_mask,
            auto_reset,
            true,
        )
    }

    pub(super) fn step_pointer_with_obs(
        &mut self,
        action_type: usize,
        entity_slot: usize,
        card_mask: u32,
        target_mask: u32,
        auto_reset: bool,
        compute_obs_v4: bool,
    ) -> Result<StepOutcome, String> {
        self.step_pointer_with_obs_and_priv(
            action_type,
            entity_slot,
            card_mask,
            target_mask,
            auto_reset,
            compute_obs_v4,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_pointer_with_obs_and_priv(
        &mut self,
        action_type: usize,
        entity_slot: usize,
        card_mask: u32,
        target_mask: u32,
        auto_reset: bool,
        compute_obs_v4: bool,
        compute_privileged: bool,
    ) -> Result<StepOutcome, String> {
        if pointer_action_macro_op(action_type).is_none() {
            return Err(format!("unknown pointer action type: {action_type}"));
        }
        let cur_phase = self
            .game
            .as_ref()
            .ok_or_else(|| "HybridEnvCore game missing".to_string())?
            .gs
            .phase;

        if cur_phase != Phase::SelectingHand {
            self.swaps_this_hand = 0;
        }
        if cur_phase != Phase::Shop {
            self.rerolls_this_shop = 0;
        }

        let mut rerolls = self.rerolls_this_shop;
        let resolution = {
            let policy = crate::env_common::DefaultActionPolicy {
                combat: self.combat.as_ref(),
            };
            resolve_pointer_action(
                action_type,
                entity_slot,
                card_mask,
                target_mask,
                cur_phase,
                &self.snapshot,
                &self.mask,
                &self.pointer_mask,
                &policy,
                &mut rerolls,
            )?
        };
        self.rerolls_this_shop = rerolls;
        let context = ActionContext {
            op: resolution.op,
            sell_joker_index: resolution.sell_joker_index,
            buy_card_index: if resolution.op == MacroOp::BuyCard {
                resolution.buy_index
            } else {
                None
            },
            voucher_index: resolution.voucher_index,
        };
        if resolution.use_consumable_legal {
            self.swaps_this_hand = 0;
        }
        if cur_phase == Phase::SelectingHand
            && matches!(
                action_type,
                POINTER_ACT_PLAY_SUBSET
                    | POINTER_ACT_DISCARD_SUBSET
                    | POINTER_ACT_SELL_JOKER
                    | POINTER_ACT_SELL_CONSUMABLE
            )
        {
            self.swaps_this_hand = 0;
        }

        self.step_action_tail(
            resolution.action,
            resolution.fallback_action,
            context,
            resolution.card_mask_attempt,
            resolution.card_mask_fallback,
            auto_reset,
            false,
            compute_obs_v4,
            compute_privileged,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_action_tail(
        &mut self,
        mut action: Action,
        fallback_action: Option<Action>,
        context: ActionContext,
        card_mask_attempt: bool,
        mut card_mask_fallback: bool,
        auto_reset: bool,
        include_candidates: bool,
        compute_obs_v4: bool,
        compute_privileged: bool,
    ) -> Result<StepOutcome, String> {
        let prev_phase = self.snapshot.phase;
        if Some(prev_phase) != self.last_phase {
            if prev_phase != PhaseKind::Shop {
                self.sells_this_shop = 0;
                self.last_sold_joker_score = None;
            }
            self.last_phase = Some(prev_phase);
        }
        let canonical_op = context.op;
        let prev_combat_score = self.combat.as_ref().map_or(0.0, |c| c.expected_score);
        let prev_clears_blind = self.combat.as_ref().is_some_and(|c| c.clears_blind);

        let optimize_order = self.optimize_order;
        let g = self
            .game
            .as_mut()
            .ok_or_else(|| "HybridEnvCore game missing".to_string())?;

        let was_selecting = g.gs.phase == Phase::SelectingHand;

        // Pure-physics execution-time order optimization: apply legal joker/hand swaps
        // for the selected PlayHand before executing it. Off by default (legacy path).
        if optimize_order && was_selecting && matches!(&action, Action::PlayHand(_)) {
            let selected: Vec<usize> = match &action {
                Action::PlayHand(v) => v.clone(),
                _ => Vec::new(),
            };
            if !selected.is_empty() {
                let mut indices = selected;
                indices.sort_unstable();
                indices.dedup();
                if let Some(opt) =
                    optimize_hand_order_with_scratch(g, &indices, &mut self.solver_scratch)
                {
                    for &idx in &opt.joker_swaps {
                        if g.step_in_place(&Action::SwapJokersRight(idx)).is_ok() {
                            self.steps += 1;
                        } else {
                            break;
                        }
                    }
                    for &idx in &opt.hand_swaps {
                        if g.step_in_place(&Action::SwapHandRight(idx)).is_ok() {
                            self.steps += 1;
                        } else {
                            break;
                        }
                    }
                    if let Action::PlayHand(v) = &mut action {
                        v.sort_unstable();
                        v.dedup();
                    }
                }
            }
        }

        let mut refused = false;
        let mut refused_error: Option<String> = None;

        let mut step_result = g.step_in_place(&action);
        if step_result.is_err()
            && let Some(fallback) = fallback_action
        {
            // Illegal selection (e.g. boss constraint): fall back to the legacy solver action.
            card_mask_fallback = true;
            step_result = g.step_in_place(&fallback);
        }

        let mut next_candidates = CombatCandidates::default();
        let mut next_subsets = std::mem::take(&mut self.play_subsets);
        next_subsets.clear();
        let mut next_combat = match step_result {
            Ok(()) => {
                if was_selecting && g.gs.phase == Phase::RoundEval {
                    self.blinds_beaten += 1;
                }
                if self.stop_on_win && balatro_core::is_true_win(&g.gs) && !self.prev_won {
                    // Stop the episode at the Ante-8 win transition; do not let
                    // `advance_env_auto_steps` / Endless carry the game further.
                    None
                } else if include_candidates {
                    advance_env_auto_steps_with_subsets_and_candidates_opt(
                        g,
                        &mut self.swaps_this_hand,
                        &mut self.solver_scratch,
                        &mut next_subsets,
                        &mut next_candidates,
                        self.optimize_order,
                    )
                } else {
                    advance_env_auto_steps_with_subsets_opt(
                        g,
                        &mut self.swaps_this_hand,
                        &mut self.solver_scratch,
                        &mut next_subsets,
                        self.optimize_order,
                    )
                }
            }
            Err(err) => {
                refused = true;
                refused_error = Some(err.to_string());
                if include_candidates {
                    let (sol, cands) = solve_combat_with_subsets_and_candidates_opt(
                        g,
                        false,
                        self.optimize_order,
                        &mut self.solver_scratch,
                        &mut next_subsets,
                    );
                    next_candidates = cands;
                    sol
                } else {
                    solve_combat_with_subsets_opt(
                        g,
                        false,
                        self.optimize_order,
                        &mut self.solver_scratch,
                        &mut next_subsets,
                    )
                }
            }
        };
        if next_combat.is_none() || g.gs.phase != Phase::SelectingHand {
            next_candidates = CombatCandidates::default();
            next_subsets.clear();
        }

        repair_deadlocked_pack(g);
        self.steps += 1;

        balatro_core::extract_snapshot_into(g, &mut self.snapshot_prev);
        let next_snap = &self.snapshot_prev;
        let prev_can_reroll_boss = self.mask.can_reroll_boss;
        balatro_core::extract_action_mask_and_pointer_mask_into(
            g,
            &mut self.mask,
            &mut self.pointer_mask,
        );
        let next_mask = &self.mask;
        if let Some(sol) = next_combat.as_mut() {
            enrich_combat_features(next_snap, next_mask, sol);
        }
        let next_hint = to_combat_hint(next_combat.as_ref());
        let next_obs_amask = if compute_obs_v4 {
            Some(encode_env_obs_and_mask(
                self.token_version,
                next_snap,
                next_mask,
                next_hint.as_ref(),
                self.num_macro_actions,
            ))
        } else {
            None
        };
        let boss_key = boss_impact_cache_key(next_snap);
        let (next_boss_impact, next_boss_detail) = if self.boss_impact_cache_key == Some(boss_key) {
            (
                self.boss_impact_cache_val,
                self.boss_impact_detail_cache_val,
            )
        } else {
            let (val, detail) = estimate_boss_impact_detail(next_snap);
            self.boss_impact_cache_key = Some(boss_key);
            self.boss_impact_cache_val = val;
            self.boss_impact_detail_cache_val = detail;
            (val, detail)
        };
        let (next_physics_hint, next_probe_detail) = if self.token_version.uses_v8_layout() {
            let (h, d) = compute_physics_hint_cached_with_detail(g, &mut self.physics_cache);
            (Some(h), d)
        } else {
            (None, ProbePhysicsDetail::default())
        };
        balatro_core::token_encoder::encode_entity_tokens_into(
            self.token_version,
            next_snap,
            next_hint.as_ref(),
            Some(&next_boss_impact),
            next_physics_hint.as_ref(),
            &mut self.token,
        );
        let next_physics_summary = build_physics_summary(
            next_snap,
            next_combat.as_ref(),
            &next_subsets,
            &next_boss_detail,
            &next_probe_detail,
        );
        let next_privileged = if compute_privileged {
            Some(privileged_vec(g))
        } else {
            None
        };
        let token_truncation = self.token.truncation;

        let new_blinds = self.blinds_beaten;
        let new_ante = (g.gs.round_resets.ante.max(1.0)) as u32;
        let new_planet_levels = total_planet_levels_gained(g);
        let fdr_hands_played = g.gs.current_round.hands_played;
        let won = balatro_core::is_true_win(&g.gs);
        let won_transition = won && !self.prev_won;
        let done = g.gs.phase == Phase::GameOver || (self.stop_on_win && won_transition);
        let truncated = !done && self.steps >= self.max_steps;

        let blind_chips = next_snap.blind_chips.max(1.0);
        let chip_ratio = if blind_chips > 1.0 {
            (next_snap.chips / blind_chips).min(1.0)
        } else {
            0.0
        };

        // Exact reward_v3.1 computation matching `hybrid_env.py`
        let prev_snap = &self.snapshot;
        let mut reward = 0.0f64;
        let cfg = &self.reward_config;
        if refused {
            reward -= 1.0;
        } else if self.reward_mode_pure_progress_win {
            // Pure-progress objective: only blind clears (+0.03 each) and the Ante-8
            // win (+1.0) shape reward; every other config/hardcoded shaping term is 0.
            if new_blinds > self.prev_blinds {
                reward += 0.03 * ((new_blinds - self.prev_blinds) as f64);
            }
            if won_transition {
                reward += 1.0;
            }
        } else if self.reward_mode_convex_progress_win {
            // Pure-physics late-convex progress objective: blind clear credit
            // c*(b/24)^2 grows quadratically with blind index b (1..=24), Ante-8
            // win adds +1.0, and a loss terminates with at most 95% of the final
            // blind's clear credit proportional to log chips progress. No economy
            // or joker/strategy heuristics.
            if new_blinds > self.prev_blinds {
                let prev_blind = prev_snap.blind.as_ref();
                let r_clear = convex_progress_clear_reward(
                    prev_snap.ante,
                    prev_blind.and_then(|b| b.slot.as_deref()),
                    prev_blind.is_some_and(|b| b.is_boss),
                );
                reward += r_clear * ((new_blinds - self.prev_blinds) as f64);
            }
            if won_transition {
                reward += 1.0;
            }
            if done && !won {
                let loss_snap = if next_snap.blind_chips > 0.0 {
                    next_snap
                } else {
                    prev_snap
                };
                let loss_blind = loss_snap.blind.as_ref();
                reward += convex_progress_partial_reward(
                    loss_snap.ante,
                    loss_blind.and_then(|b| b.slot.as_deref()),
                    loss_blind.is_some_and(|b| b.is_boss),
                    loss_snap.blind_chips,
                    next_snap.chips,
                );
            }
        } else if self.reward_mode_pure_win {
            if won_transition {
                reward += 1.0;
            }
        } else {
            if new_blinds > self.prev_blinds {
                reward += 1.5 * ((new_blinds - self.prev_blinds) as f64);
                if self.reward_mode_v2 && prev_snap.blind.as_ref().is_some_and(|b| b.is_boss) {
                    reward += cfg.boss_clear_bonus;
                }
            }
            if new_ante > self.prev_ante {
                let ante_mult = if self.reward_mode_v2 {
                    2.5 * (new_ante as f64)
                } else {
                    3.0
                };
                reward += ante_mult * ((new_ante - self.prev_ante) as f64);
            }
            if won && !self.prev_won {
                reward += cfg.win_bonus;
            }
            if chip_ratio > self.prev_chip_ratio {
                reward += 0.25 * (chip_ratio - self.prev_chip_ratio);
            }
            if prev_phase == PhaseKind::Shop && canonical_op == MacroOp::NextRound {
                if self.reward_mode_v2 {
                    let cap = prev_snap.interest_cap.max(25);
                    let brackets = prev_snap.dollars.clamp(0, cap) / 5;
                    if brackets > 0 {
                        reward += ((brackets as f64) / 5.0).min(1.5) * cfg.interest_cap_bonus;
                    }
                } else if prev_snap.dollars >= 25 {
                    reward += 0.10;
                }
            }

            if self.reward_mode_v2 {
                match canonical_op {
                    MacroOp::UseConsumable => {
                        reward += cfg.consumable_use_bonus;
                    }
                    MacroOp::BuyAndUse => {
                        reward += 0.10;
                    }
                    MacroOp::PickPackCard => {
                        reward += 0.08;
                    }
                    MacroOp::RedeemVoucher if prev_phase == PhaseKind::Shop => {
                        let v_idx = context.voucher_index.unwrap_or(0);
                        let cost = prev_snap.shop_vouchers.get(v_idx).map_or(10, |v| v.cost);
                        if prev_snap.dollars - cost >= 15 {
                            reward += cfg.voucher_buy_bonus;
                        }
                    }
                    MacroOp::SkipBlind => {
                        let slot_name = prev_snap
                            .blind
                            .as_ref()
                            .and_then(|b| b.slot.as_deref())
                            .unwrap_or("");
                        let tag_idx = match slot_name {
                            "Small" => Some(0),
                            "Big" => Some(1),
                            _ => None,
                        };
                        if let Some(ti) = tag_idx
                            && let Some(Some(tag)) = prev_snap.blind_tags.get(ti)
                            && is_high_value_tag(tag)
                        {
                            reward += cfg.skip_good_tag_bonus;
                        }
                    }
                    MacroOp::SellCard => {
                        let is_joker_sell = context.sell_joker_index.is_some();
                        if is_joker_sell {
                            self.sells_this_shop += 1;
                            let verdant_active = prev_phase == PhaseKind::SelectingHand
                                && prev_snap
                                    .blind
                                    .as_ref()
                                    .is_some_and(|b| b.name == "Verdant Leaf" && !b.disabled);
                            let sell_idx = context.sell_joker_index.unwrap_or(0);
                            if let Some(j) = prev_snap.jokers.get(sell_idx) {
                                self.last_sold_joker_score = Some(held_joker_power_score(j));
                            }
                            if verdant_active {
                                reward += cfg.sell_upgrade_bonus;
                            } else if prev_phase == PhaseKind::Shop {
                                if self.sells_this_shop == 1
                                    && prev_snap.jokers.len() >= prev_snap.joker_limit
                                {
                                    reward += cfg.sell_upgrade_bonus;
                                } else if self.sells_this_shop > 2 {
                                    reward -= 0.10;
                                }
                            }
                        }
                    }
                    MacroOp::BuyCard if prev_phase == PhaseKind::Shop => {
                        let item_idx = context.buy_card_index.unwrap_or(0);
                        if let Some(bought_item) = prev_snap.shop_items.get(item_idx)
                            && bought_item.set == "Joker"
                        {
                            if let Some(sold_score) = self.last_sold_joker_score {
                                if shop_item_power_score(bought_item) > sold_score + 10.0 {
                                    reward += cfg.joker_upgrade_bonus;
                                }
                                self.last_sold_joker_score = None;
                            }
                            if prev_snap.ante <= 3 && prev_snap.jokers.len() < prev_snap.joker_limit
                            {
                                reward += cfg.early_joker_bonus;
                            }
                        }
                    }
                    MacroOp::Reroll
                        if prev_phase == PhaseKind::Shop
                            && (prev_snap.dollars - prev_snap.reroll_cost) >= 20 =>
                    {
                        reward += cfg.reroll_rich_bonus;
                    }
                    MacroOp::Discard
                        if prev_phase == PhaseKind::SelectingHand && prev_clears_blind =>
                    {
                        reward -= 0.10;
                    }
                    _ => {}
                }

                if prev_phase == PhaseKind::SelectingHand
                    && canonical_op == MacroOp::Discard
                    && next_snap.phase == PhaseKind::SelectingHand
                {
                    let post_score = next_combat.as_ref().map_or(0.0, |c| c.expected_score);
                    if post_score <= prev_combat_score {
                        reward -= cfg.zero_discard_penalty;
                    }
                }
                if new_planet_levels > self.prev_planet_levels {
                    reward += cfg.planet_levelup_bonus
                        * ((new_planet_levels - self.prev_planet_levels) as f64);
                }
                if done && !won {
                    reward -= cfg.unused_consumable_penalty * (next_snap.consumables.len() as f64);
                }
            }
        }

        // Opt-in negative terminal-loss score penalty (default coef=0.0 = exact OFF).
        // Wins keep +1.0, refused stays -1.0, non-terminal stays unchanged.
        if !refused && done && !won && cfg.loss_terminal_score_coef > 0.0 {
            let loss_snap = if next_snap.blind_chips > 0.0 {
                next_snap
            } else {
                prev_snap
            };
            reward += loss_terminal_score_penalty(
                cfg.loss_terminal_score_coef,
                loss_snap.blind_chips,
                loss_snap.chips,
            );
        }

        // Telemetry-only counters (observation/reward/policy paths above are unchanged).
        if prev_can_reroll_boss {
            self.run_reroll_boss_available_decisions += 1;
        }
        if canonical_op == MacroOp::RerollBoss {
            self.run_reroll_boss_used_decisions += 1;
        }
        if prev_phase == PhaseKind::SelectingHand && prev_clears_blind {
            self.run_oneshot_opportunities += 1;
            if canonical_op == MacroOp::Discard {
                self.run_missed_oneshot_clears += 1;
            }
        }
        if !refused && prev_phase == PhaseKind::Shop {
            let is_shop_action = matches!(
                canonical_op,
                MacroOp::BuyCard
                    | MacroOp::BuyAndUse
                    | MacroOp::RedeemVoucher
                    | MacroOp::OpenBooster
                    | MacroOp::Reroll
                    | MacroOp::NextRound
            );
            if is_shop_action {
                self.run_shop_action_count += 1;
            }
            if canonical_op == MacroOp::BuyAndUse {
                self.run_buy_and_use_count += 1;
            }
            if canonical_op == MacroOp::Reroll {
                self.run_rerolls += 1;
            }
            if canonical_op == MacroOp::NextRound {
                self.run_shop_exit_dollars_sum += prev_snap.dollars as f64;
                self.run_shop_exit_count += 1;
                if prev_snap.dollars >= prev_snap.interest_cap {
                    self.run_shop_exit_at_cap_count += 1;
                }
            }
        }
        if self.run_ante4_jokers.is_none() && new_ante >= 4 {
            self.run_ante4_jokers = Some(next_snap.jokers.len() as u32);
        }
        let ended = done || truncated;
        let next_phase = next_snap.phase;
        let next_dollars = next_snap.dollars;
        let steering = if ended && !self.episode_fdr_restart {
            let blind = next_snap.blind.as_ref();
            let boss_key = blind.and_then(|b| b.key.as_ref().map(|k| k.to_string()));
            let boss_name = blind.map(|b| b.name.to_string());
            let is_boss = blind.is_some_and(|b| b.is_boss);
            let final_score = next_snap.chips;
            let blind_chips = next_snap.blind_chips;
            let score_ratio = if blind_chips > 0.0 {
                final_score / blind_chips
            } else {
                0.0
            };
            let ep = SteeringEpisode {
                stake: self.current_stake,
                deck: self.deck_telemetry(),
                won,
                truncated,
                ante: new_ante,
                boss_key,
                boss_name,
                is_boss,
                score_ratio,
                hands_left: next_snap.hands_left,
                shop_exit_dollars_sum: self.run_shop_exit_dollars_sum,
                shop_exit_count: self.run_shop_exit_count,
                shop_exit_at_cap_count: self.run_shop_exit_at_cap_count,
                shop_action_count: self.run_shop_action_count,
                buy_and_use_count: self.run_buy_and_use_count,
                rerolls: self.run_rerolls,
                ante4_jokers: self.run_ante4_jokers,
                end_jokers: next_snap.jokers.len() as u32,
                reroll_boss_available_decisions: self.run_reroll_boss_available_decisions,
                reroll_boss_used_decisions: self.run_reroll_boss_used_decisions,
                oneshot_opportunities: self.run_oneshot_opportunities,
                missed_oneshot_clears: self.run_missed_oneshot_clears,
            };
            self.reset_run_telemetry();
            Some(ep)
        } else {
            if ended {
                self.reset_run_telemetry();
            }
            None
        };

        let prev_blinds_before_update = self.prev_blinds;
        self.prev_blinds = new_blinds;
        self.prev_ante = new_ante;
        self.prev_planet_levels = new_planet_levels;
        self.prev_chip_ratio = if new_blinds == prev_blinds_before_update {
            chip_ratio
        } else {
            0.0
        };
        self.prev_won = won;

        if next_phase != PhaseKind::Shop {
            self.sells_this_shop = 0;
            self.last_sold_joker_score = None;
        }
        self.last_phase = Some(next_phase);

        let steps_taken = self.steps;
        if let Some((next_obs, next_amask)) = next_obs_amask {
            self.obs = next_obs;
            self.action_mask = next_amask;
        }
        self.physics_summary = next_physics_summary;
        if let Some(priv_vec) = next_privileged {
            self.privileged = priv_vec;
        }
        std::mem::swap(&mut self.snapshot, &mut self.snapshot_prev);
        self.combat = next_combat;
        self.play_candidates = next_candidates;
        self.play_subsets = next_subsets;

        if self.fdr.is_some() {
            self.fdr_after_step(
                prev_phase,
                next_phase,
                new_ante,
                fdr_hands_played,
                done,
                truncated,
                won,
            );
        }
        let outcome_is_fdr_restart = self.episode_fdr_restart;
        let outcome_fdr_source_ante = self.episode_fdr_source_ante;

        let ended_episode_seed = if done || truncated {
            Some(self.current_run_seed.clone())
        } else {
            None
        };
        let ended_episode_stake = self.current_stake;
        let ended_episode_deck = if done || truncated {
            self.deck_telemetry()
        } else {
            None
        };

        let (terminal_obs, terminal_token_obs) = if (done || truncated) && auto_reset {
            let term = if compute_obs_v4 {
                Some(Box::new(self.obs))
            } else if truncated {
                // Preserve a genuine pre-reset observation on TimeLimit truncation even when
                // legacy obs_v4 computation is disabled so bootstrap callers never see `None`.
                let obs = if self.token_version.uses_v8_layout() {
                    [0.0f32; HYBRID_OBS_DIM]
                } else {
                    let hint = to_combat_hint(self.combat.as_ref());
                    encode_env_obs_and_mask(
                        self.token_version,
                        &self.snapshot,
                        &self.mask,
                        hint.as_ref(),
                        self.num_macro_actions,
                    )
                    .0
                };
                Some(Box::new(obs))
            } else {
                None
            };
            let term_tok = if truncated && !done {
                Some(Box::new(TerminalTokenObs {
                    obs_version: self.token.version,
                    global: self.token.global_active().to_vec(),
                    group_feats: self.token.group_active().to_vec(),
                    cat_ids: self.token.cat_ids,
                    pad_mask: self.token.pad_mask,
                    physics_summary: self.physics_summary.values,
                    privileged: if compute_privileged {
                        Some(self.privileged)
                    } else {
                        None
                    },
                }))
            } else {
                None
            };
            self.reset_inner(None, compute_obs_v4)?;
            (term, term_tok)
        } else {
            (None, None)
        };

        Ok(StepOutcome {
            reward: reward as f32,
            done,
            truncated,
            ante: new_ante,
            dollars: next_dollars,
            blinds_beaten: new_blinds,
            won,
            refused,
            refused_error,
            steps: steps_taken,
            terminal_obs,
            terminal_token_obs,
            token_truncation,
            steering,
            card_mask_attempt,
            card_mask_fallback,
            episode_seed: ended_episode_seed,
            episode_stake: ended_episode_stake,
            episode_deck: ended_episode_deck,
            is_fdr_restart: outcome_is_fdr_restart,
            fdr_source_ante: outcome_fdr_source_ante,
            upstream_panic_reset: false,
        })
    }

    /// Read-only solver PlayHand/Discard bitmasks for the current state (BC warm-up only).
    #[inline]
    pub fn solver_card_masks(&self) -> (u32, u32) {
        if self.snapshot.phase != PhaseKind::SelectingHand {
            return (0, 0);
        }
        let play_indices: Vec<usize> = if let Some(ref sol) = self.combat {
            sol.play_indices.clone()
        } else if !self.mask.forced_hand_indices.is_empty() {
            self.mask
                .forced_hand_indices
                .iter()
                .take(5)
                .copied()
                .collect()
        } else if !self.snapshot.hand.is_empty() {
            vec![0]
        } else {
            Vec::new()
        };
        let discard_indices =
            smart_discard_indices(&self.snapshot, &self.mask, self.combat.as_ref());
        (
            card_mask_from_indices(&play_indices),
            card_mask_from_indices(&discard_indices),
        )
    }

    /// Pure-physics play/discard candidates for the current decision (zeros outside SelectingHand).
    pub fn combat_candidates(&self) -> (CombatCandidates, DiscardCandidates) {
        if self.snapshot.phase != PhaseKind::SelectingHand {
            return (CombatCandidates::default(), DiscardCandidates::default());
        }
        (
            self.play_candidates,
            extract_discard_candidates(&self.snapshot, &self.mask, self.combat.as_ref()),
        )
    }

    /// Sorted pure-physics PlayHand subsets for the current decision (empty outside SelectingHand).
    #[inline]
    pub fn play_subsets(&self) -> &[PlaySubset] {
        if self.snapshot.phase != PhaseKind::SelectingHand {
            return &[];
        }
        &self.play_subsets.items
    }

    /// Fill `out` with pure-physics Discard subsets using caller-owned scratch (0 steady-state allocs).
    #[inline]
    pub fn discard_subsets_into_scratch(
        &self,
        scratch: &mut crate::discard_subsets::DiscardScratch,
        out: &mut Vec<DiscardSubset>,
    ) {
        if self.snapshot.phase != PhaseKind::SelectingHand {
            out.clear();
            return;
        }
        crate::discard_subsets::extract_discard_subsets_with_scratch(
            &self.snapshot,
            &self.mask,
            scratch,
            out,
        );
    }

    #[inline]
    pub fn write_into(&self, obs_dst: &mut [f32], mask_dst: &mut [u8], num_macro_actions: usize) {
        let obs_len = obs_dst.len().min(self.obs.len());
        obs_dst[..obs_len].copy_from_slice(&self.obs[..obs_len]);
        let n = num_macro_actions
            .min(self.action_mask.len())
            .min(mask_dst.len());
        for (dst, &val) in mask_dst[..n].iter_mut().zip(self.action_mask[..n].iter()) {
            *dst = u8::from(val);
        }
    }

    #[inline]
    pub fn write_token_into(
        &self,
        global_dst: &mut [f32],
        group_dst: &mut [f32],
        cat_dst: &mut [i64],
        pad_dst: &mut [u8],
    ) {
        self.token
            .write_into(global_dst, group_dst, cat_dst, pad_dst);
    }

    #[inline]
    pub fn write_priv_into(&self, priv_dst: &mut [f32]) {
        priv_dst.copy_from_slice(&self.privileged);
    }

    #[inline]
    pub fn write_physics_summary_into(&self, summary_dst: &mut [f32]) {
        summary_dst.copy_from_slice(self.physics_summary.as_slice());
    }
}

/// Assemble the fixed-width pure-physics summary from already-computed public-state/solver data.
pub fn build_physics_summary(
    snapshot: &StateSnapshot,
    combat: Option<&CombatSolution>,
    play_subsets: &PlaySubsets,
    boss_detail: &BossImpactDetail,
    probe_detail: &ProbePhysicsDetail,
) -> PhysicsSummary {
    use ps_idx::*;
    let mut summary = PhysicsSummary::default();
    if let Some(sol) = combat {
        let ps = &play_subsets.summary;
        let total = ps.total_subsets.max(play_subsets.items.len() as u32);
        let clearing = ps.clearing_subsets;
        let any_clears = clearing > 0;
        let best_score = if sol.expected_score.is_finite() {
            sol.expected_score.max(0.0)
        } else {
            0.0
        };
        let best_chips = if sol.best_chips.is_finite() {
            sol.best_chips.max(0.0)
        } else {
            0.0
        };
        let best_mult = if sol.best_mult.is_finite() {
            sol.best_mult.max(0.0)
        } else {
            0.0
        };
        let blind_chips = snapshot.blind_chips.max(0.0);
        let chips_remaining = (blind_chips - snapshot.chips).max(0.0);
        let hl1 = snapshot.hands_left == 1;
        summary.set_bool(ANY_SUBSET_CLEARS, any_clears);
        summary.set(
            NUM_CLEARING_SUBSETS,
            (clearing as f64 / SUBSET_MAX as f64).clamp(0.0, 1.0),
        );
        summary.set(CLEAR_FRACTION, clearing as f64 / (total.max(1) as f64));
        summary.set(
            MAX_SUBSET_SCORE_RATIO,
            (best_score / chips_remaining.max(1.0)).min(4.0),
        );
        summary.set(BEST_SCORE_LOG1P_20, log1p_scaled(best_score, 20.0));
        summary.set(BEST_CHIPS_LOG1P_16, log1p_scaled(best_chips, 16.0));
        summary.set(BEST_MULT_LOG1P_16, log1p_scaled(best_mult, 16.0));
        let ht_id =
            poker_hand_id(&sol.hand_type).unwrap_or_else(|| usize::from(ps.best_ht_id).min(11));
        summary.set(BEST_HAND_TYPE_11, ht_id as f64 / 11.0);
        let best_len = if sol.play_indices.is_empty() {
            usize::from(ps.best_len)
        } else {
            sol.play_indices.len().min(5)
        };
        summary.set(BEST_LEN_5, best_len as f64 / 5.0);
        summary.set(BEST_SCORING_COUNT_5, f64::from(ps.best_scoring_count) / 5.0);
        summary.set_bool(HANDS_LEFT_1, hl1);
        summary.set_bool(DISCARDS_LEFT_0, snapshot.discards_left == 0);
        summary.set(HANDS_LEFT_6, snapshot.hands_left as f64 / 6.0);
        summary.set(DISCARDS_LEFT_6, snapshot.discards_left as f64 / 6.0);
        summary.set_bool(CLEARS_AND_HL1, any_clears && hl1);
        summary.set(
            CHIPS_REMAINING_LOG1P_20,
            log1p_scaled(chips_remaining, 20.0),
        );
        summary.set_bool(
            CLEARS_WITH_CHIPS,
            sol.clears_blind || (blind_chips > 0.0 && snapshot.chips + best_score >= blind_chips),
        );
    }
    summary.set(
        BOSS_UNRESTRICTED_LOG1P_20,
        log1p_scaled(boss_detail.unrestricted_score, 20.0),
    );
    summary.set(
        BOSS_UNDER_BOSS_LOG1P_20,
        log1p_scaled(boss_detail.under_boss_score, 20.0),
    );
    summary.set(
        BOSS_CHIPS_TARGET_LOG1P_20,
        log1p_scaled(boss_detail.chips_target, 20.0),
    );
    summary.set(
        BOSS_AVAILABLE_HANDS_6,
        boss_detail.available_hands.max(0.0) / 6.0,
    );
    summary.set(
        BOSS_ROUNDS_UNTIL_3,
        boss_detail.rounds_until_boss.max(0.0) / 3.0,
    );
    summary.set(
        JOKER_AGG_CHIPS_LOG1P_16,
        log1p_scaled(boss_detail.joker_chips, 16.0),
    );
    summary.set(
        JOKER_AGG_MULT_LOG1P_16,
        log1p_scaled(boss_detail.joker_mult, 16.0),
    );
    summary.set(
        JOKER_AGG_XMULT_LOG1P_8,
        log1p_scaled(boss_detail.joker_x_mult, 8.0),
    );
    summary.set(JOKER_AGG_COUNT_10, boss_detail.joker_count.max(0.0) / 10.0);
    summary.set(PROBE_BASE_SCORE_LOG1P_20, probe_detail.base_score_mean);
    summary.set(PROBE_BASE_CHIPS_LOG1P_16, probe_detail.base_chips_mean);
    summary.set(PROBE_BASE_MULT_LOG1P_16, probe_detail.base_mult_mean);
    summary.set(SHOP_DELTA_SCORE_MIN, probe_detail.shop_delta_score_min);
    summary.set(SHOP_DELTA_SCORE_MAX, probe_detail.shop_delta_score_max);
    summary.set(SHOP_DELTA_SCORE_MEAN, probe_detail.shop_delta_score_mean);
    summary.set_bool(SHOP_SELL_REQUIRED, probe_detail.shop_sell_required);
    fill_snapshot_physics(&mut summary, snapshot);
    summary
}

/// Exact public-state cache key for `estimate_boss_impact`.
/// Hashes every snapshot field `estimate_boss_impact` reads, including `hand` cards when the
/// active/upcoming boss is The Flint (`bl_flint`).
fn boss_impact_cache_key(s: &StateSnapshot) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x1000_0000_01b3;
    let mut h = FNV_OFFSET;
    let mix_u64 = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(FNV_PRIME);
    };
    let mix_str = |h: &mut u64, st: &str| {
        mix_u64(h, st.len() as u64);
        for &b in st.as_bytes() {
            mix_u64(h, u64::from(b));
        }
    };
    let mix_f64 = |h: &mut u64, v: f64| {
        let norm = if v == 0.0 { 0.0 } else { v };
        mix_u64(h, norm.to_bits());
    };

    mix_u64(&mut h, u64::from(s.ante));
    mix_u64(&mut h, u64::from(s.stake));
    mix_u64(&mut h, u64::from(s.round));
    mix_u64(&mut h, u64::from(s.hands_left));
    mix_u64(&mut h, s.deck_total as u64);
    mix_u64(&mut h, s.deck_summary.face_cards as u64);
    for &c in &s.deck_summary.suit_counts {
        mix_u64(&mut h, c as u64);
    }
    for &c in &s.deck_summary.full_deck_rank_counts {
        mix_u64(&mut h, c as u64);
    }
    mix_f64(&mut h, s.blind_chips);
    mix_f64(&mut h, s.ante_scaling);
    mix_f64(&mut h, s.stake_scaling);
    mix_str(&mut h, &s.back);
    mix_str(&mut h, s.blind_on_deck.as_deref().unwrap_or(""));
    mix_str(&mut h, s.upcoming_boss_key.as_deref().unwrap_or(""));
    let mut is_flint = s.upcoming_boss_key.as_deref() == Some("bl_flint");
    if let Some(b) = s.blind.as_ref() {
        mix_u64(&mut h, 1);
        mix_u64(&mut h, u64::from(b.is_boss));
        mix_u64(&mut h, u64::from(b.disabled));
        mix_f64(&mut h, b.chips_required);
        mix_str(&mut h, b.key.as_deref().unwrap_or(""));
        mix_str(&mut h, &b.name);
        mix_str(&mut h, b.slot.as_deref().unwrap_or(""));
        mix_str(&mut h, b.mouth_hand.as_deref().unwrap_or(""));
        mix_u64(&mut h, b.eye_hands.len() as u64);
        for eh in &b.eye_hands {
            mix_str(&mut h, eh);
        }
        if b.is_boss && b.key.as_deref() == Some("bl_flint") {
            is_flint = true;
        }
    } else {
        mix_u64(&mut h, 0);
    }
    mix_u64(&mut h, s.round_played_hands.len() as u64);
    for &p in &s.round_played_hands {
        mix_u64(&mut h, u64::from(p));
    }
    mix_u64(&mut h, s.poker_hands.len() as u64);
    for ph in &s.poker_hands {
        mix_str(&mut h, &ph.name);
        mix_u64(&mut h, u64::from(ph.level));
        mix_f64(&mut h, ph.chips);
        mix_f64(&mut h, ph.mult);
    }
    mix_u64(&mut h, s.jokers.len() as u64);
    for j in &s.jokers {
        mix_str(&mut h, &j.key);
        mix_str(&mut h, j.edition.as_deref().unwrap_or(""));
        mix_u64(&mut h, u64::from(j.debuffed));
        mix_u64(&mut h, u64::from(j.perishable));
        mix_f64(&mut h, j.perish_tally);
        mix_f64(&mut h, j.chips_val);
        mix_f64(&mut h, j.mult_val);
        mix_f64(&mut h, j.x_mult_val);
        mix_f64(&mut h, j.scaling_counter);
    }
    mix_u64(&mut h, s.used_vouchers.len() as u64);
    for v in &s.used_vouchers {
        mix_str(&mut h, v);
    }
    // `actual_hand_index` reads `snapshot.hand` only when `key == "bl_flint"`.
    if is_flint {
        mix_u64(&mut h, s.hand.len() as u64);
        for c in &s.hand {
            mix_str(&mut h, c.rank.as_deref().unwrap_or(""));
            mix_str(&mut h, c.suit.as_deref().unwrap_or(""));
            mix_str(&mut h, c.enhancement.as_deref().unwrap_or(""));
            mix_u64(&mut h, u64::from(c.debuffed));
            mix_u64(&mut h, u64::from(c.forced_selection));
            mix_f64(&mut h, c.base_chips);
        }
    }
    h
}
