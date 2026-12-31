//! Single-game `EvalSlot` state machine.

use super::*;
use std::sync::Mutex;

use balatro_core::public_reseed::{DEFAULT_VIEW_KEY, PublicSnapshot, RecentAnteRing};

/// Return the consumable `(key, name)` to record in `card_used` for immediate-use actions
/// (`BuyAndUse` / `PickPackCard`) when the picked/bought offer's `set` is a consumable
/// (`Tarot`, `Planet`, or `Spectral`).
/// Jokers and playing cards (`Default` / `Enhanced`) are excluded, and `UseConsumable` is
/// handled separately to avoid double-counting.
pub(super) fn resolve_direct_use_card(
    chosen_op_str: &str,
    pick_offer: Option<&(String, String)>,
    pick_set: Option<&str>,
) -> Option<(String, String)> {
    if matches!(chosen_op_str, "BuyAndUse" | "PickPackCard")
        && matches!(pick_set, Some("Tarot" | "Planet" | "Spectral"))
    {
        pick_offer.cloned()
    } else {
        None
    }
}

/// Pure-physics best one-hand score from a public snapshot (read-only, postmortem only).
fn snapshot_max_hand_score(snapshot: &StateSnapshot) -> Option<f64> {
    let mut work = snapshot.clone();
    work.phase = PhaseKind::SelectingHand;
    work.hands_left = work.hands_left.max(1);
    let game = crate::public_game_from_snapshot(&work).ok()?;
    let mut scratch = SolverScratch::default();
    let mut subsets = PlaySubsets::default();
    solve_combat_with_subsets_opt(&game, true, false, &mut scratch, &mut subsets)
        .map(|sol| sol.expected_score)
}

/// Track newly created jokers/consumables by `sort_id` diff without heuristics.
/// When a shop/pack pick places a card directly into `jokers`/`consumables`, `held_pick_key`
/// skips that single card so picks are not double-counted as generated.
fn sync_held_card_telemetry(
    game: &Game,
    prev_sort_ids: &mut Vec<u32>,
    cur_sort_ids: &mut Vec<u32>,
    metrics: &mut ArenaMetrics,
    held_pick_key: Option<&str>,
) {
    cur_sort_ids.clear();
    let mut skip_key = held_pick_key;
    for card in game
        .gs
        .areas
        .jokers()
        .iter()
        .chain(game.gs.areas.consumables().iter())
    {
        let id = card.sort_id;
        cur_sort_ids.push(id);
        if !prev_sort_ids.contains(&id) {
            let key = card.center.key();
            if skip_key == Some(key) {
                skip_key = None;
            } else {
                record_card_generated(metrics, key, card.name(), card.set().name());
            }
        }
    }
    std::mem::swap(prev_sort_ids, cur_sort_ids);
}

pub(super) struct EvalSlot {
    pub(super) active: bool,
    pub(super) optimize_order: bool,
    pub(super) disable_auto_joker_swaps: bool,
    pub(super) auto_swap_this_hand: bool,
    pub(super) game: Option<Game>,
    pub(super) solver_scratch: SolverScratch,
    pub(super) steps: u64,
    pub(super) blinds_beaten: u64,
    pub(super) swaps_this_hand: usize,
    pub(super) rerolls_this_shop: usize,
    pub(super) last_phase: Option<Phase>,
    pub(super) recorded_ante4_jokers: bool,
    pub(super) run_hit_interest_cap: bool,
    pub(super) run_bought_voucher: bool,
    pub(super) run_filled_jokers: bool,
    pub(super) run_rerolls: usize,
    pub(super) pending_discard_prev_score: Option<f64>,
    pub(super) last_blind_name: Option<String>,
    pub(super) last_blind_is_boss: bool,
    pub(super) last_consumables_len: usize,
    pub(super) run_oneshot_opportunities: usize,
    pub(super) run_missed_oneshot_clears: usize,
    pub(super) run_shop_exit_dollars_sum: f64,
    pub(super) run_shop_exit_count: usize,
    pub(super) run_shop_exit_at_cap_count: usize,
    pub(super) run_shop_action_count: usize,
    pub(super) run_buy_and_use_count: usize,
    pub(super) run_ante4_jokers: Option<usize>,
    pub(super) run_reroll_boss_available: bool,
    pub(super) run_reroll_boss_used: bool,
    pub(super) run_reroll_boss_available_decisions: usize,
    pub(super) run_reroll_boss_used_decisions: usize,
    pub(super) run_held_jokers: FxHashSet<String>,
    pub(super) run_held_consumables: FxHashSet<String>,
    pub(super) prev_held_sort_ids: Vec<u32>,
    pub(super) cur_held_sort_ids: Vec<u32>,
    pub(super) last_obs_phase: Option<PhaseKind>,
    pub(super) shop_offers_pending: bool,
    pub(super) current_seed: String,
    pub(super) capture_postmortem: bool,
    pub(super) postmortem_records: Vec<Value>,
    pub(super) postmortem_blind_entry: Option<StateSnapshot>,
    pub(super) postmortem_last_hand_entry: Option<StateSnapshot>,
    pub(super) postmortem_last_hand_score: Option<f64>,
    /// Opt-in recent-Ante public snapshot ring (stores only public PlayerView documents).
    pub(super) recent_ante_ring: Option<RecentAnteRing>,
    /// Max Ante recorded in the ring (0 = unlimited; default 3 for early-Ante anchors).
    pub(super) recent_ante_max_ante: u32,
    /// Last public Ante observed for the active episode, including out-of-window Antes that were
    /// not pushed, so a rollback (e.g. Hieroglyph/Petroglyph) back to an already-stored Ante
    /// label is still detected as a transition and recorded.
    pub(super) recent_ante_last_observed: Option<u32>,

    pub(super) snap: Option<StateSnapshot>,
    pub(super) mask: Option<ActionMask>,
    pub(super) pointer_mask: Option<PointerMask>,
    pub(super) combat: Option<CombatSolution>,
    pub(super) play_candidates: CombatCandidates,
    pub(super) play_subsets: PlaySubsets,
    pub(super) disc_scratch: Mutex<crate::discard_subsets::DiscardScratch>,
    pub(super) disc_buf: Mutex<Vec<DiscardSubset>>,
    pub(super) obs: [f32; HYBRID_OBS_DIM],
    pub(super) action_mask: [bool; NUM_MACRO_ACTIONS],
    pub(super) token: EntityTokens,
    pub(super) physics_summary: PhysicsSummary,
    pub(super) token_version: TokenVersion,
    pub(super) physics_cache: PhysicsProbeCache,
    pub(super) token_truncation_total: [u64; TOKEN_GROUPS],
    pub(super) metrics: ArenaMetrics,
    #[cfg(test)]
    pub(super) panic_seed_indices: Vec<usize>,
    /// Test-only per-slot count of completed episodes that entered the postmortem capture branch.
    #[cfg(test)]
    pub(super) postmortem_capture_branch_count: usize,
}

#[derive(Clone, Copy)]
pub(super) struct ArenaCfg<'a> {
    pub(super) n_games: usize,
    pub(super) seed_offset: usize,
    pub(super) seed_prefix: &'a str,
    pub(super) hard_seeds: &'a [String],
    pub(super) stake: u8,
    pub(super) back: CenterId,
    pub(super) max_steps: u64,
    pub(super) num_macro_actions: usize,
    pub(super) stop_on_win: bool,
}

impl EvalSlot {
    pub(super) fn new() -> Self {
        Self {
            active: false,
            optimize_order: false,
            disable_auto_joker_swaps: false,
            auto_swap_this_hand: false,
            game: None,
            solver_scratch: SolverScratch::default(),
            steps: 0,
            blinds_beaten: 0,
            swaps_this_hand: 0,
            rerolls_this_shop: 0,
            last_phase: None,
            recorded_ante4_jokers: false,
            run_hit_interest_cap: false,
            run_bought_voucher: false,
            run_filled_jokers: false,
            run_rerolls: 0,
            pending_discard_prev_score: None,
            last_blind_name: None,
            last_blind_is_boss: false,
            last_consumables_len: 0,
            run_oneshot_opportunities: 0,
            run_missed_oneshot_clears: 0,
            run_shop_exit_dollars_sum: 0.0,
            run_shop_exit_count: 0,
            run_shop_exit_at_cap_count: 0,
            run_shop_action_count: 0,
            run_buy_and_use_count: 0,
            run_ante4_jokers: None,
            run_reroll_boss_available: false,
            run_reroll_boss_used: false,
            run_reroll_boss_available_decisions: 0,
            run_reroll_boss_used_decisions: 0,
            run_held_jokers: FxHashSet::default(),
            run_held_consumables: FxHashSet::default(),
            prev_held_sort_ids: Vec::new(),
            cur_held_sort_ids: Vec::new(),
            last_obs_phase: None,
            shop_offers_pending: false,
            current_seed: String::new(),
            capture_postmortem: false,
            postmortem_records: Vec::new(),
            postmortem_blind_entry: None,
            postmortem_last_hand_entry: None,
            postmortem_last_hand_score: None,
            recent_ante_ring: None,
            recent_ante_max_ante: 3,
            recent_ante_last_observed: None,
            snap: None,
            mask: None,
            pointer_mask: None,
            combat: None,
            play_candidates: CombatCandidates::default(),
            play_subsets: PlaySubsets::default(),
            disc_scratch: Mutex::new(crate::discard_subsets::DiscardScratch::default()),
            disc_buf: Mutex::new(Vec::new()),
            obs: [0.0; HYBRID_OBS_DIM],
            action_mask: [false; NUM_MACRO_ACTIONS],
            token: EntityTokens::zeroed(),
            physics_summary: PhysicsSummary::default(),
            token_version: TokenVersion::V7,
            physics_cache: PhysicsProbeCache::default(),
            token_truncation_total: [0; TOKEN_GROUPS],
            metrics: ArenaMetrics::default(),
            #[cfg(test)]
            panic_seed_indices: Vec::new(),
            #[cfg(test)]
            postmortem_capture_branch_count: 0,
        }
    }

    pub(super) fn start_next_game(
        &mut self,
        next_idx: &AtomicUsize,
        cfg: ArenaCfg<'_>,
    ) -> Result<bool, String> {
        loop {
            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= cfg.n_games {
                self.active = false;
                self.game = None;
                return Ok(false);
            }
            let seed = match cfg.hard_seeds.get(idx) {
                Some(seed) => seed.clone(),
                None => format!("{}{}", cfg.seed_prefix, cfg.seed_offset + idx),
            };
            self.current_seed = seed.clone();
            #[cfg(test)]
            if self.panic_seed_indices.contains(&idx) {
                panic!("synthetic eval slot init panic for seed index {idx}");
            }
            let game = Game::new_run(&RunSpec {
                back: cfg.back,
                stake: cfg.stake,
                seed,
                challenge: None,
            })?;
            self.steps = 0;
            self.blinds_beaten = 0;
            self.swaps_this_hand = 0;
            self.auto_swap_this_hand = false;
            self.rerolls_this_shop = 0;
            self.last_phase = None;
            self.recorded_ante4_jokers = false;
            self.run_hit_interest_cap = false;
            self.run_bought_voucher = false;
            self.run_filled_jokers = false;
            self.run_rerolls = 0;
            self.pending_discard_prev_score = None;
            self.last_blind_name = None;
            self.last_blind_is_boss = false;
            self.last_consumables_len = 0;
            self.run_oneshot_opportunities = 0;
            self.run_missed_oneshot_clears = 0;
            self.run_shop_exit_dollars_sum = 0.0;
            self.run_shop_exit_count = 0;
            self.run_shop_exit_at_cap_count = 0;
            self.run_shop_action_count = 0;
            self.run_buy_and_use_count = 0;
            self.run_ante4_jokers = None;
            self.run_reroll_boss_available = false;
            self.run_reroll_boss_used = false;
            self.run_reroll_boss_available_decisions = 0;
            self.run_reroll_boss_used_decisions = 0;
            self.run_held_jokers.clear();
            self.run_held_consumables.clear();
            self.prev_held_sort_ids.clear();
            self.cur_held_sort_ids.clear();
            sync_held_card_telemetry(
                &game,
                &mut self.prev_held_sort_ids,
                &mut self.cur_held_sort_ids,
                &mut self.metrics,
                None,
            );
            self.last_obs_phase = None;
            self.shop_offers_pending = false;
            self.postmortem_blind_entry = None;
            self.postmortem_last_hand_entry = None;
            self.postmortem_last_hand_score = None;
            self.game = Some(game);
            self.clear_recent_ante_ring();

            if self.prepare_decision(cfg.max_steps, cfg.num_macro_actions, cfg.stop_on_win)? {
                self.active = true;
                return Ok(true);
            }
            self.finish_current_game(cfg.max_steps, false, cfg.stop_on_win);
        }
    }

    /// Advance auto steps (`CashOut`, `SwapJokersRight`) until a policy decision is needed or game ends.
    pub(super) fn prepare_decision(
        &mut self,
        max_steps: u64,
        num_macro_actions: usize,
        stop_on_win: bool,
    ) -> Result<bool, String> {
        let Some(ref mut game) = self.game else {
            return Ok(false);
        };
        self.play_candidates = CombatCandidates::default();
        self.play_subsets.clear();

        while game.gs.phase != Phase::GameOver && self.steps < max_steps {
            if stop_on_win && balatro_core::is_true_win(&game.gs) {
                break;
            }
            if self.swaps_this_hand == 0 {
                self.auto_swap_this_hand = false;
            }
            if repair_deadlocked_pack(game) {
                continue;
            }
            if self.last_phase != Some(game.gs.phase) {
                if game.gs.phase != Phase::SelectingHand {
                    self.swaps_this_hand = 0;
                }
                if game.gs.phase != Phase::Shop {
                    self.rerolls_this_shop = 0;
                }
                self.last_phase = Some(game.gs.phase);
            }
            if self.capture_postmortem && game.gs.phase != Phase::SelectingHand {
                self.postmortem_blind_entry = None;
            }

            if game.gs.phase == Phase::RoundEval {
                let mask = extract_action_mask(game);
                if mask.can_cash_out && game.step_in_place(&Action::CashOut).is_ok() {
                    self.steps += 1;
                    self.swaps_this_hand = 0;
                    sync_held_card_telemetry(
                        game,
                        &mut self.prev_held_sort_ids,
                        &mut self.cur_held_sort_ids,
                        &mut self.metrics,
                        None,
                    );
                    continue;
                }
            }

            let mut play_candidates = CombatCandidates::default();
            let mut play_subsets = PlaySubsets::default();
            let mut combat = if game.gs.phase == Phase::SelectingHand {
                let check_swaps = self.swaps_this_hand < 4;
                let (sol, cands) = solve_combat_with_subsets_and_candidates_opt(
                    game,
                    check_swaps,
                    self.optimize_order,
                    &mut self.solver_scratch,
                    &mut play_subsets,
                );
                play_candidates = cands;
                if !self.optimize_order && !self.disable_auto_joker_swaps && !check_swaps {
                    // Audit-only diagnostic: would a 5th greedy swap still improve?
                    if balatro_solver::solve_combat_with_scratch(
                        game,
                        true,
                        &mut self.solver_scratch,
                    )
                    .is_some_and(|s| !s.joker_swaps.is_empty())
                    {
                        self.metrics.auto_swap_cap_blocked += 1;
                    }
                }
                if !self.optimize_order
                    && !self.disable_auto_joker_swaps
                    && check_swaps
                    && let Some(ref s) = sol
                    && let Some(&swap_idx) = s.joker_swaps.first()
                    && game
                        .step_in_place(&Action::SwapJokersRight(swap_idx))
                        .is_ok()
                {
                    // Equivalent-center duplicates can make a non-canonical solver
                    // sequence start by swapping identical jokers; count for audit.
                    let same_pair = game
                        .gs
                        .areas
                        .jokers()
                        .get(swap_idx)
                        .zip(game.gs.areas.jokers().get(swap_idx + 1))
                        .is_some_and(|(a, b)| a.center == b.center);
                    if same_pair {
                        self.metrics.auto_swap_identical_events += 1;
                    }
                    if self.swaps_this_hand == 0 {
                        self.metrics.auto_swap_hands += 1;
                    }
                    if self.swaps_this_hand == 3 {
                        self.metrics.auto_swap_cap_hits += 1;
                    }
                    self.metrics.auto_swap_events += 1;
                    self.auto_swap_this_hand = true;
                    self.steps += 1;
                    self.swaps_this_hand += 1;
                    continue;
                }
                sol
            } else {
                None
            };

            let mut snap = self.snap.take().unwrap_or_default();
            balatro_core::extract_snapshot_into(game, &mut snap);
            if self.capture_postmortem
                && game.gs.phase == Phase::SelectingHand
                && self.postmortem_blind_entry.is_none()
            {
                self.postmortem_blind_entry = Some(snap.clone());
            }
            let mut mask = self.mask.take().unwrap_or_default();
            let mut pointer_mask = self.pointer_mask.take().unwrap_or_default();
            extract_action_mask_and_pointer_mask_into(game, &mut mask, &mut pointer_mask);
            if let Some(sol) = combat.as_mut() {
                enrich_combat_features(&snap, &mask, sol);
            }
            observe_card_telemetry(
                &mut self.metrics,
                &mut self.run_held_jokers,
                &mut self.run_held_consumables,
                &mut self.last_obs_phase,
                &mut self.shop_offers_pending,
                &snap,
            );

            self.last_consumables_len = snap.consumables.len();
            if let Some(ref b) = snap.blind {
                self.last_blind_name = Some(b.name.to_string());
                self.last_blind_is_boss = b.is_boss;
            }
            if snap.joker_limit > 0 && snap.jokers.len() >= snap.joker_limit {
                self.run_filled_jokers = true;
            }
            if !self.recorded_ante4_jokers
                && snap.ante == 4
                && game.gs.phase == Phase::SelectingHand
            {
                self.metrics.ante4_jokers_sum += snap.jokers.len() as f64;
                self.metrics.ante4_jokers_samples += 1;
                self.run_ante4_jokers = Some(snap.jokers.len());
                self.recorded_ante4_jokers = true;
            }
            if game.gs.phase == Phase::SelectingHand
                && let Some(prev_score) = self.pending_discard_prev_score.take()
            {
                let cur_score = combat.as_ref().map_or(0.0, |c| c.expected_score);
                self.metrics.discard_eval_total += 1;
                if cur_score <= prev_score {
                    self.metrics.discard_zero_gain += 1;
                }
            }

            let hint = combat.as_ref().map(|s| CombatHint {
                expected_score: s.expected_score,
                clears_blind: s.clears_blind,
                hand_type: s.hand_type.clone(),
                best_discard_ev: s.best_discard_ev,
                discard_upgrade_prob: s.discard_upgrade_prob,
                best_chips: s.best_chips,
                best_mult: s.best_mult,
            });
            let (obs, amask) = if self.token_version.uses_v8_layout() {
                (
                    [0.0f32; HYBRID_OBS_DIM],
                    encode_macro_mask(&snap, &mask, hint.as_ref(), num_macro_actions),
                )
            } else {
                encode_hybrid_obs_and_mask(&snap, &mask, hint.as_ref(), num_macro_actions)
            };
            let (boss_impact, boss_detail) = estimate_boss_impact_detail(&snap);
            let (physics_hint, probe_detail) = if self.token_version.uses_v8_layout() {
                let (h, d) = compute_physics_hint_cached_with_detail(game, &mut self.physics_cache);
                (Some(h), d)
            } else {
                (None, ProbePhysicsDetail::default())
            };
            let physics_summary = build_physics_summary(
                &snap,
                combat.as_ref(),
                &play_subsets,
                &boss_detail,
                &probe_detail,
            );
            encode_entity_tokens_into(
                self.token_version,
                &snap,
                hint.as_ref(),
                Some(&boss_impact),
                physics_hint.as_ref(),
                &mut self.token,
            );
            let truncation = self.token.truncation;
            for (total, &count) in self
                .token_truncation_total
                .iter_mut()
                .zip(truncation.iter())
            {
                *total += u64::from(count);
            }
            self.physics_summary = physics_summary;
            self.obs = obs;
            self.action_mask = amask;
            self.snap = Some(snap);
            self.mask = Some(mask);
            self.pointer_mask = Some(pointer_mask);
            self.combat = combat;
            if game.gs.phase == Phase::SelectingHand {
                self.play_candidates = play_candidates;
                self.play_subsets = play_subsets;
            } else {
                self.play_subsets.clear();
            }
            self.record_recent_ante_snapshot();
            return Ok(true);
        }

        Ok(false)
    }

    pub(super) fn enable_recent_ante_ring(&mut self, max_ante: u32) {
        self.recent_ante_ring = Some(RecentAnteRing::new());
        self.recent_ante_max_ante = max_ante;
        self.recent_ante_last_observed = None;
        self.record_recent_ante_snapshot();
    }

    fn clear_recent_ante_ring(&mut self) {
        if let Some(ring) = self.recent_ante_ring.as_mut() {
            ring.clear();
        }
        self.recent_ante_last_observed = None;
    }

    pub(super) fn record_recent_ante_snapshot(&mut self) {
        let Some(game) = self.game.as_ref() else {
            return;
        };
        if self.recent_ante_ring.is_none() {
            return;
        }
        let ante = game.gs.round_resets.ante;
        if !ante.is_finite() || ante <= 0.0 {
            return;
        }
        let ante_u32 = ante.round().min(f64::from(u32::MAX)) as u32;
        let changed = self.recent_ante_last_observed != Some(ante_u32);
        self.recent_ante_last_observed = Some(ante_u32);
        if !changed {
            return;
        }
        // Only capture Antes inside the configured window, but always push on a real observed
        // Ante transition (including rollback to an Ante label already present in the ring and
        // transitions returning from an out-of-window Ante). Using raw capture_and_push avoids
        // record_ante_if_changed skipping because the newest retained entry has the same label.
        if self.recent_ante_max_ante != 0 && ante_u32 > self.recent_ante_max_ante {
            return;
        }
        let Some(ring) = self.recent_ante_ring.as_mut() else {
            return;
        };
        let _ = ring.capture_and_push(game, DEFAULT_VIEW_KEY);
    }

    pub(super) fn recent_ante_snapshots_json(&self) -> Result<String, String> {
        let ring = self
            .recent_ante_ring
            .as_ref()
            .ok_or_else(|| "recent ante ring is not enabled".to_string())?;
        let views: Vec<&Value> = ring.iter().map(PublicSnapshot::view).collect();
        serde_json::to_string(&views).map_err(|err| err.to_string())
    }

    /// Read-only solver PlayHand/Discard bitmasks for the current state (BC warm-up only).
    pub(super) fn solver_card_masks(&self) -> (u32, u32) {
        let Some(ref snap) = self.snap else {
            return (0, 0);
        };
        let Some(ref mask) = self.mask else {
            return (0, 0);
        };
        if self.game.as_ref().map(|g| g.gs.phase) != Some(Phase::SelectingHand) {
            return (0, 0);
        }
        let play_indices: Vec<usize> = if let Some(ref sol) = self.combat {
            sol.play_indices.clone()
        } else if !mask.forced_hand_indices.is_empty() {
            mask.forced_hand_indices.iter().take(5).copied().collect()
        } else {
            vec![0]
        };
        let mut discard_indices = smart_discard_indices(snap, mask, self.combat.as_ref());
        if discard_indices.is_empty() {
            discard_indices = fallback_discard_picks(snap, mask);
        }
        (
            card_mask_from_indices(&play_indices),
            card_mask_from_indices(&discard_indices),
        )
    }

    pub(super) fn combat_candidates(&self) -> (CombatCandidates, DiscardCandidates) {
        if self.game.as_ref().map(|g| g.gs.phase) != Some(Phase::SelectingHand) {
            return (CombatCandidates::default(), DiscardCandidates::default());
        }
        let (Some(snap), Some(mask)) = (self.snap.as_ref(), self.mask.as_ref()) else {
            return (CombatCandidates::default(), DiscardCandidates::default());
        };
        (
            self.play_candidates,
            extract_discard_candidates(snap, mask, self.combat.as_ref()),
        )
    }

    pub(super) fn step_action_internal(
        &mut self,
        macro_id: usize,
        card_mask: Option<u32>,
        followup_macro: Option<usize>,
        next_idx: &AtomicUsize,
        cfg: ArenaCfg<'_>,
    ) -> Result<bool, String> {
        validate_macro_action_id(macro_id, cfg.num_macro_actions)?;
        if !self.active {
            return Ok(false);
        }

        let Some(ref mut game) = self.game else {
            self.active = false;
            return Ok(false);
        };
        let Some(ref snap) = self.snap else {
            self.active = false;
            return Ok(false);
        };
        let Some(ref mask) = self.mask else {
            self.active = false;
            return Ok(false);
        };

        self.metrics.decisions += 1;
        if mask.can_reroll_boss {
            self.run_reroll_boss_available = true;
            self.run_reroll_boss_available_decisions += 1;
        }

        let cur_phase = game.gs.phase;
        let cur_combat_clears = self.combat.as_ref().is_some_and(|c| c.clears_blind);
        let cur_combat_score = self.combat.as_ref().map(|c| c.expected_score);

        let canonical_op = canonical_op_for_macro(macro_id);
        let was_reroll_guard = cur_phase == Phase::Shop
            && canonical_op == MacroOp::Reroll
            && self.rerolls_this_shop >= MAX_SHOP_REROLLS_SAFETY_BOUND;
        let mut rerolls = self.rerolls_this_shop;
        let legacy_action = {
            let policy = crate::env_common::DefaultActionPolicy {
                combat: self.combat.as_ref(),
            };
            resolve_macro_action(macro_id, cur_phase, snap, mask, &policy, &mut rerolls)
        };
        self.rerolls_this_shop = rerolls;
        let chosen_op_str: &'static str = if was_reroll_guard {
            "NextRound"
        } else if canonical_op == MacroOp::SwapJokersRight && cur_phase == Phase::SelectingHand {
            "PlayHand"
        } else {
            canonical_op.as_str()
        };
        if was_reroll_guard {
            self.metrics.guard_overrides += 1;
        }
        if cur_phase == Phase::SelectingHand && matches!(macro_id, 3 | 4 | 5 | 26..=30) {
            self.swaps_this_hand = 0;
        }
        if canonical_op == MacroOp::UseConsumable {
            let idx = macro_id - 31;
            if mask
                .usable_consumable_choices
                .iter()
                .any(|c| c.index == idx)
            {
                self.swaps_this_hand = 0;
            }
        }
        let mut card_mask_attempt = false;
        let mut card_mask_fallback = false;
        let mut action = legacy_action.clone();
        if let Some(mask) = card_mask
            && mask != 0
            && matches!(macro_id, 3 | 4)
            && cur_phase == Phase::SelectingHand
        {
            card_mask_attempt = true;
            match decode_card_mask(mask, snap.hand.len()) {
                Some(indices) => {
                    self.swaps_this_hand = 0;
                    action = if macro_id == 3 {
                        Action::PlayHand(indices)
                    } else {
                        Action::Discard(indices)
                    };
                }
                None => {
                    card_mask_fallback = true;
                    action = legacy_action.clone();
                }
            }
        }
        if card_mask_attempt {
            self.metrics.card_mask_attempts += 1;
        }

        let mut order_telemetry: Option<(f64, f64, bool, bool)> = None;
        if self.optimize_order
            && cur_phase == Phase::SelectingHand
            && matches!(&action, Action::PlayHand(_))
        {
            let selected: Vec<usize> = match &action {
                Action::PlayHand(v) => v.clone(),
                _ => Vec::new(),
            };
            if !selected.is_empty() {
                let mut indices = selected;
                indices.sort_unstable();
                indices.dedup();
                if let Some(opt) =
                    optimize_hand_order_with_scratch(game, &indices, &mut self.solver_scratch)
                {
                    for &idx in &opt.joker_swaps {
                        if game.step_in_place(&Action::SwapJokersRight(idx)).is_ok() {
                            self.steps += 1;
                        } else {
                            break;
                        }
                    }
                    for &idx in &opt.hand_swaps {
                        if game.step_in_place(&Action::SwapHandRight(idx)).is_ok() {
                            self.steps += 1;
                        } else {
                            break;
                        }
                    }
                    if let Action::PlayHand(v) = &mut action {
                        v.sort_unstable();
                        v.dedup();
                    }
                    order_telemetry = Some((
                        opt.base_score,
                        opt.optimized_score,
                        opt.joker_reordered,
                        opt.cards_reordered,
                    ));
                }
            }
        }

        if chosen_op_str == "RerollBoss" {
            self.run_reroll_boss_used = true;
            self.run_reroll_boss_used_decisions += 1;
        }

        if cur_phase == Phase::SelectingHand {
            if cur_combat_clears {
                let last_hand = snap.hands_left <= 1;
                self.metrics.oneshot_opportunities += 1;
                self.run_oneshot_opportunities += 1;
                if last_hand {
                    self.metrics.oneshot_opportunities_hands1 += 1;
                }
                if chosen_op_str == "Discard" {
                    self.metrics.missed_oneshot_clears += 1;
                    self.run_missed_oneshot_clears += 1;
                    if last_hand {
                        self.metrics.missed_oneshot_clears_hands1 += 1;
                    }
                }
            }
            match chosen_op_str {
                "PlayHand" => self.metrics.hand_play_count += 1,
                "Discard" => {
                    self.metrics.hand_discard_count += 1;
                    self.pending_discard_prev_score = cur_combat_score;
                }
                _ => {}
            }
        } else if cur_phase == Phase::Shop {
            match chosen_op_str {
                "BuyCard" | "BuyAndUse" | "RedeemVoucher" | "OpenBooster" => {
                    self.metrics.shop_buy_count += 1;
                    self.run_shop_action_count += 1;
                    if chosen_op_str == "BuyAndUse" {
                        self.metrics.shop_buy_and_use_count += 1;
                        self.run_buy_and_use_count += 1;
                    }
                }
                "Reroll" => {
                    self.metrics.shop_reroll_count += 1;
                    self.metrics.total_rerolls += 1;
                    self.run_shop_action_count += 1;
                }
                "NextRound" => {
                    self.metrics.shop_next_round_count += 1;
                    self.metrics.shop_exit_count += 1;
                    self.metrics.shop_exit_dollars_sum += snap.dollars as f64;
                    self.run_shop_action_count += 1;
                    self.run_shop_exit_count += 1;
                    self.run_shop_exit_dollars_sum += snap.dollars as f64;
                    if snap.dollars >= snap.interest_cap {
                        self.metrics.shop_exit_at_cap_count += 1;
                        self.run_shop_exit_at_cap_count += 1;
                    }
                }
                _ => {}
            }
        }

        let shop_dollars = snap.dollars;
        let (pick_offer, pick_set): (Option<(String, String)>, Option<String>) = match chosen_op_str
        {
            "BuyCard" => snap
                .shop_items
                .iter()
                .find(|c| c.index == macro_id - 6)
                .map(|c| ((c.key.to_string(), c.name.to_string()), c.set.to_string()))
                .unzip(),
            "BuyAndUse" => snap
                .shop_items
                .iter()
                .find(|c| c.index == macro_id - 10)
                .map(|c| ((c.key.to_string(), c.name.to_string()), c.set.to_string()))
                .unzip(),
            "PickPackCard" => snap
                .pack_cards
                .iter()
                .find(|c| c.index == macro_id - 20)
                .map(|c| ((c.key.to_string(), c.name.to_string()), c.set.to_string()))
                .unzip(),
            _ => (None, None),
        };
        let used_card: Option<(String, String, String)> = if chosen_op_str == "UseConsumable" {
            snap.consumables
                .iter()
                .find(|c| c.index == macro_id - 31)
                .map(|c| (c.key.to_string(), c.name.to_string(), c.set.to_string()))
        } else {
            resolve_direct_use_card(chosen_op_str, pick_offer.as_ref(), pick_set.as_deref())
                .map(|(key, name)| (key, name, pick_set.clone().unwrap_or_else(String::new)))
        };
        let pick_offer =
            pick_offer.map(|(key, name)| (key, name, pick_set.clone().unwrap_or_else(String::new)));
        self.finish_action_execution(
            action,
            Some(legacy_action),
            chosen_op_str,
            cur_phase,
            shop_dollars,
            pick_offer,
            used_card,
            card_mask_attempt,
            card_mask_fallback,
            order_telemetry,
            followup_macro,
            next_idx,
            cfg,
        )
    }

    pub(super) fn step_pointer_action_internal(
        &mut self,
        action_type: usize,
        entity_slot: usize,
        card_mask: u32,
        target_mask: u32,
        next_idx: &AtomicUsize,
        cfg: ArenaCfg<'_>,
    ) -> Result<bool, String> {
        if !self.active {
            return Ok(false);
        }
        if self.game.is_none()
            || self.snap.is_none()
            || self.mask.is_none()
            || self.pointer_mask.is_none()
        {
            self.active = false;
            return Ok(false);
        }

        self.metrics.decisions += 1;
        let can_reroll_boss = self.mask.as_ref().is_some_and(|m| m.can_reroll_boss);
        if can_reroll_boss {
            self.run_reroll_boss_available = true;
            self.run_reroll_boss_available_decisions += 1;
        }

        let (
            cur_phase,
            cur_combat_clears,
            cur_combat_score,
            snap_dollars,
            hands_left,
            interest_cap,
        ) = {
            let Some(ref game) = self.game else {
                self.active = false;
                return Ok(false);
            };
            let Some(ref snap) = self.snap else {
                self.active = false;
                return Ok(false);
            };
            (
                game.gs.phase,
                self.combat.as_ref().is_some_and(|c| c.clears_blind),
                self.combat.as_ref().map(|c| c.expected_score),
                snap.dollars,
                snap.hands_left,
                snap.interest_cap,
            )
        };

        let mut rerolls = self.rerolls_this_shop;
        let resolution = {
            let Some(ref snap) = self.snap else {
                self.active = false;
                return Ok(false);
            };
            let Some(ref mask) = self.mask else {
                self.active = false;
                return Ok(false);
            };
            let Some(ref pm) = self.pointer_mask else {
                self.active = false;
                return Ok(false);
            };
            let policy = crate::env_common::DefaultActionPolicy {
                combat: self.combat.as_ref(),
            };
            resolve_pointer_action(
                action_type,
                entity_slot,
                card_mask,
                target_mask,
                cur_phase,
                snap,
                mask,
                pm,
                &policy,
                &mut rerolls,
            )?
        };
        self.rerolls_this_shop = rerolls;
        let chosen_op_str: &'static str = if resolution.guard_overridden {
            self.metrics.guard_overrides += 1;
            "NextRound"
        } else {
            resolution.op.as_str()
        };
        let action = resolution.action;
        let buy_index = resolution.buy_index;
        let pack_index = resolution.pack_index;
        let use_index = resolution.use_index;
        let card_mask_attempt = resolution.card_mask_attempt;
        let card_mask_fallback = resolution.card_mask_fallback;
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

        if card_mask_attempt {
            self.metrics.card_mask_attempts += 1;
        }
        let mut order_telemetry: Option<(f64, f64, bool, bool)> = None;
        if self.optimize_order
            && cur_phase == Phase::SelectingHand
            && matches!(&action, Action::PlayHand(_))
        {
            let selected: Vec<usize> = match &action {
                Action::PlayHand(v) => v.clone(),
                _ => Vec::new(),
            };
            if !selected.is_empty() {
                let mut indices = selected;
                indices.sort_unstable();
                indices.dedup();
                if let Some(opt) = {
                    let Some(ref mut game) = self.game else {
                        return Ok(false);
                    };
                    optimize_hand_order_with_scratch(game, &indices, &mut self.solver_scratch)
                } {
                    if let Some(ref mut game) = self.game {
                        for &idx in &opt.joker_swaps {
                            if game.step_in_place(&Action::SwapJokersRight(idx)).is_ok() {
                                self.steps += 1;
                            } else {
                                break;
                            }
                        }
                        for &idx in &opt.hand_swaps {
                            if game.step_in_place(&Action::SwapHandRight(idx)).is_ok() {
                                self.steps += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    order_telemetry = Some((
                        opt.base_score,
                        opt.optimized_score,
                        opt.joker_reordered,
                        opt.cards_reordered,
                    ));
                }
            }
        }

        if chosen_op_str == "RerollBoss" {
            self.run_reroll_boss_used = true;
            self.run_reroll_boss_used_decisions += 1;
        }

        if cur_phase == Phase::SelectingHand {
            if cur_combat_clears {
                let last_hand = hands_left <= 1;
                self.metrics.oneshot_opportunities += 1;
                self.run_oneshot_opportunities += 1;
                if last_hand {
                    self.metrics.oneshot_opportunities_hands1 += 1;
                }
                if chosen_op_str == "Discard" {
                    self.metrics.missed_oneshot_clears += 1;
                    self.run_missed_oneshot_clears += 1;
                    if last_hand {
                        self.metrics.missed_oneshot_clears_hands1 += 1;
                    }
                }
            }
            match chosen_op_str {
                "PlayHand" => self.metrics.hand_play_count += 1,
                "Discard" => {
                    self.metrics.hand_discard_count += 1;
                    self.pending_discard_prev_score = cur_combat_score;
                }
                _ => {}
            }
        } else if cur_phase == Phase::Shop {
            match chosen_op_str {
                "BuyCard" | "BuyAndUse" | "RedeemVoucher" | "OpenBooster" => {
                    self.metrics.shop_buy_count += 1;
                    self.run_shop_action_count += 1;
                    if chosen_op_str == "BuyAndUse" {
                        self.metrics.shop_buy_and_use_count += 1;
                        self.run_buy_and_use_count += 1;
                    }
                }
                "Reroll" => {
                    self.metrics.shop_reroll_count += 1;
                    self.metrics.total_rerolls += 1;
                    self.run_shop_action_count += 1;
                }
                "NextRound" => {
                    self.metrics.shop_next_round_count += 1;
                    self.metrics.shop_exit_count += 1;
                    self.metrics.shop_exit_dollars_sum += snap_dollars as f64;
                    self.run_shop_action_count += 1;
                    self.run_shop_exit_count += 1;
                    self.run_shop_exit_dollars_sum += snap_dollars as f64;
                    if snap_dollars >= interest_cap {
                        self.metrics.shop_exit_at_cap_count += 1;
                        self.run_shop_exit_at_cap_count += 1;
                    }
                }
                _ => {}
            }
        }

        let (pick_offer, used_card) = {
            let Some(ref snap) = self.snap else {
                self.active = false;
                return Ok(false);
            };
            let (pick_offer, pick_set): (Option<(String, String)>, Option<String>) =
                match chosen_op_str {
                    "BuyCard" | "BuyAndUse" => buy_index
                        .and_then(|idx| {
                            snap.shop_items.iter().find(|c| c.index == idx).map(|c| {
                                ((c.key.to_string(), c.name.to_string()), c.set.to_string())
                            })
                        })
                        .unzip(),
                    "PickPackCard" => pack_index
                        .and_then(|idx| {
                            snap.pack_cards.iter().find(|c| c.index == idx).map(|c| {
                                ((c.key.to_string(), c.name.to_string()), c.set.to_string())
                            })
                        })
                        .unzip(),
                    _ => (None, None),
                };
            let used_card: Option<(String, String, String)> = if chosen_op_str == "UseConsumable" {
                use_index.and_then(|idx| {
                    snap.consumables
                        .iter()
                        .find(|c| c.index == idx)
                        .map(|c| (c.key.to_string(), c.name.to_string(), c.set.to_string()))
                })
            } else {
                resolve_direct_use_card(chosen_op_str, pick_offer.as_ref(), pick_set.as_deref())
                    .map(|(key, name)| (key, name, pick_set.clone().unwrap_or_else(String::new)))
            };
            let pick_offer = pick_offer
                .map(|(key, name)| (key, name, pick_set.clone().unwrap_or_else(String::new)));
            (pick_offer, used_card)
        };

        self.finish_action_execution(
            action,
            None,
            chosen_op_str,
            cur_phase,
            snap_dollars,
            pick_offer,
            used_card,
            card_mask_attempt,
            card_mask_fallback,
            order_telemetry,
            None,
            next_idx,
            cfg,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_action_execution(
        &mut self,
        mut action: Action,
        legacy_action: Option<Action>,
        chosen_op_str: &'static str,
        cur_phase: Phase,
        shop_dollars: i64,
        pick_offer: Option<(String, String, String)>,
        used_card: Option<(String, String, String)>,
        card_mask_attempt: bool,
        mut card_mask_fallback: bool,
        order_telemetry: Option<(f64, f64, bool, bool)>,
        followup_macro: Option<usize>,
        next_idx: &AtomicUsize,
        cfg: ArenaCfg<'_>,
    ) -> Result<bool, String> {
        let pre_action_snapshot = if self.capture_postmortem && cur_phase == Phase::SelectingHand {
            self.snap.clone()
        } else {
            None
        };
        let Some(ref mut game) = self.game else {
            return Ok(false);
        };
        let was_selecting = cur_phase == Phase::SelectingHand;
        let mut refused = false;
        let used_direct = card_mask_attempt && !card_mask_fallback;
        let mut step_result = game.step_in_place(&action);
        if step_result.is_err()
            && used_direct
            && let Some(fallback) = legacy_action
        {
            // Illegal selection (e.g. boss constraint): fall back to the legacy solver action.
            card_mask_fallback = true;
            action = fallback;
            step_result = game.step_in_place(&action);
        }
        if card_mask_fallback {
            self.metrics.card_mask_fallbacks += 1;
        }
        let played_hand = matches!(&action, Action::PlayHand(_));
        let discarded_hand = matches!(&action, Action::Discard(_));
        match step_result {
            Ok(()) => {
                self.steps += 1;
                if played_hand && let Some(score) = game.gs.sim.last_score {
                    self.metrics.hand_score_sum += score.total;
                    self.metrics.hand_score_count += 1;
                    if self.capture_postmortem {
                        if let Some(ref entry) = pre_action_snapshot {
                            self.postmortem_last_hand_entry = Some(entry.clone());
                        }
                        self.postmortem_last_hand_score = Some(score.total);
                    }
                }
                if self.auto_swap_this_hand {
                    if played_hand {
                        self.metrics.auto_swap_hands_played += 1;
                        self.auto_swap_this_hand = false;
                    } else if discarded_hand {
                        self.metrics.auto_swap_hands_discarded += 1;
                        self.auto_swap_this_hand = false;
                    }
                }
                if let Some((key, name, card_set)) = &pick_offer {
                    record_card_pick(&mut self.metrics, key, name, card_set);
                }
                if let Some((key, name, card_set)) = &used_card {
                    record_card_used(&mut self.metrics, key, name, card_set);
                }
                let held_pick_key = pick_offer.as_ref().and_then(|(key, _, card_set)| {
                    if chosen_op_str == "BuyCard"
                        || (chosen_op_str == "PickPackCard" && card_set == "Joker")
                    {
                        Some(key.as_str())
                    } else {
                        None
                    }
                });
                sync_held_card_telemetry(
                    game,
                    &mut self.prev_held_sort_ids,
                    &mut self.cur_held_sort_ids,
                    &mut self.metrics,
                    held_pick_key,
                );
                if !card_mask_fallback
                    && let Some((base_score, optimized_score, joker_re, card_re)) = order_telemetry
                {
                    self.metrics.order_played_hands += 1;
                    if optimized_score > base_score + 1e-9 {
                        self.metrics.order_improved_hands += 1;
                        let gain = if base_score > 0.0 {
                            (optimized_score - base_score) / base_score
                        } else {
                            0.0
                        };
                        self.metrics.order_score_gain_ratio_sum += gain;
                    }
                    if joker_re {
                        self.metrics.order_joker_rearranged_hands += 1;
                    }
                    if card_re {
                        self.metrics.order_card_rearranged_hands += 1;
                    }
                }
                if was_selecting && game.gs.phase == Phase::RoundEval {
                    self.blinds_beaten += 1;
                }
                if cur_phase == Phase::Shop {
                    match chosen_op_str {
                        "NextRound" if shop_dollars >= 25 => {
                            self.run_hit_interest_cap = true;
                        }
                        "RedeemVoucher" => {
                            self.run_bought_voucher = true;
                            self.metrics.total_vouchers_bought += 1;
                        }
                        "Reroll" => {
                            self.run_rerolls += 1;
                            self.shop_offers_pending = true;
                        }
                        _ => {}
                    }
                }
            }
            Err(_) => {
                self.metrics.refused_actions += 1;
                refused = true;
            }
        }

        if !refused && let Some(follow_macro) = followup_macro {
            let followup = (|| -> Result<(), String> {
                let Some(ref mut game) = self.game else {
                    return Err("followup without active game".to_string());
                };
                let snap2 = extract_snapshot(game);
                let legal2 = game.legal_actions();
                let mask2 = extract_action_mask_from_legal_ref(game, &legal2);
                let mut rerolls = self.rerolls_this_shop;
                let policy = crate::env_common::DefaultActionPolicy {
                    combat: self.combat.as_ref(),
                };
                let action2 = resolve_macro_action(
                    follow_macro,
                    game.gs.phase,
                    &snap2,
                    &mask2,
                    &policy,
                    &mut rerolls,
                );
                self.rerolls_this_shop = rerolls;
                game.step_in_place(&action2).map_err(|e| e.to_string())?;
                self.steps += 1;
                sync_held_card_telemetry(
                    game,
                    &mut self.prev_held_sort_ids,
                    &mut self.cur_held_sort_ids,
                    &mut self.metrics,
                    None,
                );
                if snap2.phase == PhaseKind::Shop {
                    match canonical_op_for_macro(follow_macro) {
                        MacroOp::BuyCard | MacroOp::BuyAndUse | MacroOp::RedeemVoucher => {
                            self.metrics.shop_buy_count += 1;
                            self.run_shop_action_count += 1;
                            if matches!(canonical_op_for_macro(follow_macro), MacroOp::BuyAndUse) {
                                self.metrics.shop_buy_and_use_count += 1;
                                self.run_buy_and_use_count += 1;
                            }
                        }
                        _ => {}
                    }
                }
                Ok(())
            })();
            if followup.is_err() {
                self.metrics.refused_actions += 1;
                refused = true;
            }
        }

        if !refused
            && self.prepare_decision(cfg.max_steps, cfg.num_macro_actions, cfg.stop_on_win)?
        {
            return Ok(true);
        }

        self.finish_current_game(cfg.max_steps, refused, cfg.stop_on_win);
        self.start_next_game_guarded(next_idx, cfg)
    }

    fn record_panicked_episode(&mut self) {
        self.metrics.upstream_panic_resets += 1;
        self.metrics.completed += 1;
        self.metrics.outcomes.push(GameOutcome {
            seed: self.current_seed.clone(),
            won: false,
            ante: self
                .game
                .as_ref()
                .map_or(1, |g| g.gs.round_resets.ante.max(1.0) as u32),
            ..GameOutcome::default()
        });
    }

    fn clear_panicked_episode_state(&mut self) {
        self.game = None;
        self.active = false;
        self.snap = None;
        self.mask = None;
        self.pointer_mask = None;
        self.combat = None;
        self.play_subsets.clear();
        self.play_candidates = CombatCandidates::default();
        self.solver_scratch = SolverScratch::default();
        self.physics_cache.clear();
        self.obs = [0.0; HYBRID_OBS_DIM];
        self.action_mask = [false; NUM_MACRO_ACTIONS];
        self.token = EntityTokens::zeroed_for(self.token_version);
        self.physics_summary = PhysicsSummary::default();
        self.prev_held_sort_ids.clear();
        self.cur_held_sort_ids.clear();
        self.clear_recent_ante_ring();
    }

    /// Advance to the next seed while isolating any panic during seed initialization. Each
    /// panicked seed consumes one `next_idx` slot and is recorded, then the loop continues to
    /// the following seed instead of silently deactivating the slot.
    pub(super) fn start_next_game_guarded(
        &mut self,
        next_idx: &AtomicUsize,
        cfg: ArenaCfg<'_>,
    ) -> Result<bool, String> {
        loop {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.start_next_game(next_idx, cfg)
            })) {
                Ok(res) => return res,
                Err(_) => {
                    self.record_panicked_episode();
                    self.clear_panicked_episode_state();
                }
            }
        }
    }

    /// Safely isolate an episode that triggered an upstream panic: record it as a loss
    /// (`won = false`, `upstream_panic_resets += 1`), clear state, and advance to the next seed.
    pub(super) fn isolate_panicked_episode(
        &mut self,
        next_idx: &AtomicUsize,
        cfg: ArenaCfg<'_>,
    ) -> Result<bool, String> {
        self.record_panicked_episode();
        self.clear_panicked_episode_state();
        self.start_next_game_guarded(next_idx, cfg)
    }

    pub(super) fn finish_current_game(&mut self, max_steps: u64, refused: bool, stop_on_win: bool) {
        let Some(ref game) = self.game else {
            return;
        };
        if !refused {
            let stop_on_win_finish = stop_on_win && balatro_core::is_true_win(&game.gs);
            if self.steps >= max_steps && game.gs.phase != Phase::GameOver && !stop_on_win_finish {
                self.metrics.softlocks += 1;
            } else {
                self.metrics.completed += 1;
            }
        }
        let ante = game.gs.round_resets.ante.max(1.0) as u32;
        let won = balatro_core::is_true_win(&game.gs);
        let final_score = game.gs.chips;
        let blind_chips = game.gs.blind.as_ref().map_or(0.0, |b| b.chips);
        let score_ratio = if blind_chips > 0.0 {
            final_score / blind_chips
        } else {
            0.0
        };
        let hands_left = game.gs.current_round.hands_left.max(0.0) as u32;
        let (boss_key, boss_name) = match game.gs.blind.as_ref().and_then(|b| b.key) {
            Some(k) => (Some(k.key().to_string()), Some(k.get().name.to_string())),
            None => (None, None),
        };
        let end_jokers = game.gs.areas.jokers().len();
        if self.capture_postmortem {
            #[cfg(test)]
            {
                self.postmortem_capture_branch_count += 1;
            }
            let snapshot = extract_snapshot(game);
            let final_blind_score_ratio = if blind_chips > 0.0 {
                (final_score / blind_chips).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let final_joker_count = snapshot.jokers.len();
            let current_max_score = self
                .postmortem_last_hand_entry
                .as_ref()
                .and_then(snapshot_max_hand_score);
            let retained_max_score = match (
                self.postmortem_last_hand_entry.as_ref(),
                self.postmortem_blind_entry.as_ref(),
            ) {
                (Some(last), Some(entry)) => {
                    let mut retained = last.clone();
                    retained.jokers = entry.jokers.clone();
                    snapshot_max_hand_score(&retained)
                }
                _ => None,
            };
            let actual_last_hand_score = self.postmortem_last_hand_score;
            let effort_current = actual_last_hand_score
                .zip(current_max_score)
                .and_then(|(actual, max_score)| (max_score > 0.0).then_some(actual / max_score));
            let effort_retained = actual_last_hand_score
                .zip(retained_max_score)
                .and_then(|(actual, max_score)| (max_score > 0.0).then_some(actual / max_score));
            let joker_count_drop = self
                .postmortem_blind_entry
                .as_ref()
                .map(|entry| entry.jokers.len().saturating_sub(final_joker_count))
                .unwrap_or(0);
            let blind_entry_json = self.postmortem_blind_entry.as_ref().map(|entry| {
                json!({
                    "joker_count": entry.jokers.len(),
                    "jokers": serde_json::to_value(&entry.jokers).unwrap_or(Value::Null),
                    "poker_hands": serde_json::to_value(&entry.poker_hands).unwrap_or(Value::Null),
                })
            });
            let last_hand_entry_json = self.postmortem_last_hand_entry.as_ref().map(|entry| {
                json!({
                    "actual_score": actual_last_hand_score,
                    "max_score_current": current_max_score,
                    "max_score_retained": retained_max_score,
                    "hand": serde_json::to_value(&entry.hand).unwrap_or(Value::Null),
                    "jokers": serde_json::to_value(&entry.jokers).unwrap_or(Value::Null),
                    "poker_hands": serde_json::to_value(&entry.poker_hands).unwrap_or(Value::Null),
                })
            });
            let snapshot_json = serde_json::to_value(snapshot).unwrap_or(Value::Null);
            self.postmortem_records.push(json!({
                "seed": self.current_seed.clone(),
                "won": won,
                "snapshot": snapshot_json,
                "final_blind_score_ratio": final_blind_score_ratio,
                "final_hand_effort_current": effort_current,
                "final_hand_effort_retained": effort_retained,
                "joker_count_drop": joker_count_drop,
                "blind_entry": blind_entry_json,
                "last_hand_entry": last_hand_entry_json,
            }));
        }
        self.metrics.outcomes.push(GameOutcome {
            seed: self.current_seed.clone(),
            won,
            ante,
            boss_key,
            boss_name,
            final_score,
            blind_chips,
            score_ratio,
            hands_left,
            reroll_boss_available: self.run_reroll_boss_available,
            reroll_boss_used: self.run_reroll_boss_used,
        });
        self.metrics.reroll_boss_available_decisions += self.run_reroll_boss_available_decisions;
        self.metrics.reroll_boss_used_decisions += self.run_reroll_boss_used_decisions;
        if self.run_reroll_boss_available {
            self.metrics.reroll_boss_available_runs += 1;
        }
        if self.run_reroll_boss_used {
            self.metrics.reroll_boss_used_runs += 1;
        }
        if won {
            self.metrics.wins += 1;
            for ht in jackdaw_core::hand_eval::HandType::ALL {
                let played = game.gs.hands[ht.index()].played;
                if played.is_finite() && played > 0.0 {
                    add_count_map(
                        &mut self.metrics.winning_hand_type_counts,
                        ht.name(),
                        played as usize,
                    );
                }
            }
            self.metrics.won_shop_exit_dollars_sum += self.run_shop_exit_dollars_sum;
            self.metrics.won_shop_exit_count += self.run_shop_exit_count;
            self.metrics.won_shop_exit_at_cap_count += self.run_shop_exit_at_cap_count;
            self.metrics.won_shop_action_count += self.run_shop_action_count;
            self.metrics.won_buy_and_use_count += self.run_buy_and_use_count;
            self.metrics.won_rerolls_sum += self.run_rerolls;
            if let Some(j) = self.run_ante4_jokers {
                self.metrics.won_ante4_jokers_sum += j as f64;
                self.metrics.won_ante4_jokers_samples += 1;
            }
            self.metrics.won_end_jokers_sum += end_jokers as f64;
            self.metrics.won_end_jokers_samples += 1;
        } else {
            self.metrics.dead_runs += 1;
            self.metrics.oneshot_opportunities_lost_runs += self.run_oneshot_opportunities;
            self.metrics.missed_oneshot_clears_lost_runs += self.run_missed_oneshot_clears;
            if score_ratio < 0.5 {
                self.metrics.death_ratio_bucket_lt_0_5 += 1;
            } else if score_ratio < 0.8 {
                self.metrics.death_ratio_bucket_0_5_to_0_8 += 1;
            } else if score_ratio < 1.0 {
                self.metrics.death_ratio_bucket_0_8_to_1_0 += 1;
            } else {
                self.metrics.death_ratio_bucket_ge_1_0 += 1;
            }
            *self
                .metrics
                .death_hands_left_dist
                .entry(hands_left)
                .or_insert(0) += 1;
            if self.run_reroll_boss_available {
                self.metrics.reroll_boss_available_lost_runs += 1;
                if !self.run_reroll_boss_used {
                    self.metrics.reroll_boss_available_unused_lost_runs += 1;
                }
            }
            if self.run_reroll_boss_used {
                self.metrics.reroll_boss_used_lost_runs += 1;
            }
            if self.last_blind_is_boss && self.run_reroll_boss_available {
                self.metrics.reroll_boss_boss_deaths_available += 1;
                if !self.run_reroll_boss_used {
                    self.metrics.reroll_boss_boss_deaths_available_unused += 1;
                }
            }
            let d_idx = (ante.clamp(1, 8) - 1) as usize;
            self.metrics.death_by_ante[d_idx] += 1;
            self.metrics.unused_consumables_at_death_sum += self.last_consumables_len as f64;
            if self.last_blind_is_boss
                && let Some(ref bname) = self.last_blind_name
            {
                bump_count_map(&mut self.metrics.boss_deaths, bname);
            }
            self.metrics.lost_shop_exit_dollars_sum += self.run_shop_exit_dollars_sum;
            self.metrics.lost_shop_exit_count += self.run_shop_exit_count;
            self.metrics.lost_shop_exit_at_cap_count += self.run_shop_exit_at_cap_count;
            self.metrics.lost_shop_action_count += self.run_shop_action_count;
            self.metrics.lost_buy_and_use_count += self.run_buy_and_use_count;
            self.metrics.lost_rerolls_sum += self.run_rerolls;
            if let Some(j) = self.run_ante4_jokers {
                self.metrics.lost_ante4_jokers_sum += j as f64;
                self.metrics.lost_ante4_jokers_samples += 1;
            }
            self.metrics.lost_end_jokers_sum += end_jokers as f64;
            self.metrics.lost_end_jokers_samples += 1;
        }
        self.metrics.total_steps += self.steps;
        self.metrics.total_ante += u64::from(ante);
        self.metrics.max_ante = self.metrics.max_ante.max(ante);
        self.metrics.total_blinds += self.blinds_beaten;
        *self.metrics.ante_dist.entry(ante).or_insert(0) += 1;
        if ante >= 4 {
            self.metrics.runs_reached_ante4 += 1;
        }
        if ante >= 6 {
            self.metrics.runs_reached_ante6 += 1;
        }
        if self.run_hit_interest_cap {
            self.metrics.runs_hit_interest_cap += 1;
        }
        if self.run_bought_voucher {
            self.metrics.runs_bought_voucher += 1;
        }
        if self.run_filled_jokers {
            self.metrics.runs_filled_jokers += 1;
        }
        if self.run_rerolls > 0 {
            self.metrics.runs_did_reroll += 1;
        }
        let planet_lvls = total_planet_levels_gained(game);
        if planet_lvls > 0 {
            self.metrics.runs_leveled_planet += 1;
            self.metrics.total_planet_levels_gained += planet_lvls;
        }
        for key in self
            .run_held_jokers
            .iter()
            .chain(self.run_held_consumables.iter())
        {
            bump_count_map(&mut self.metrics.card_seen_runs, key);
            if won {
                bump_count_map(&mut self.metrics.card_win_runs, key);
            }
        }
        if let Some(ref end_snap) = self.snap {
            for joker in &end_snap.jokers {
                if is_card_telemetry_key(&joker.key) {
                    add_sum_map(
                        &mut self.metrics.card_scaling_sum,
                        &joker.key,
                        joker.scaling_counter,
                    );
                    bump_count_map(&mut self.metrics.card_scaling_runs, &joker.key);
                }
            }
        }
        self.run_held_jokers.clear();
        self.run_held_consumables.clear();
        self.prev_held_sort_ids.clear();
        self.cur_held_sort_ids.clear();
        self.last_obs_phase = None;
        self.shop_offers_pending = false;
        self.run_oneshot_opportunities = 0;
        self.run_missed_oneshot_clears = 0;
        self.run_shop_exit_dollars_sum = 0.0;
        self.run_shop_exit_count = 0;
        self.run_shop_exit_at_cap_count = 0;
        self.run_shop_action_count = 0;
        self.run_buy_and_use_count = 0;
        self.run_ante4_jokers = None;
        self.run_reroll_boss_available = false;
        self.run_reroll_boss_used = false;
        self.run_reroll_boss_available_decisions = 0;
        self.run_reroll_boss_used_decisions = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_held_card_telemetry_tracks_generated_and_skips_one_held_pick() {
        let game = Game::new_run(&RunSpec {
            back: centers::B_MAGIC,
            stake: 1,
            seed: "ORDER5_MAGIC_GEN".to_string(),
            challenge: None,
        })
        .expect("magic deck run");
        assert_eq!(game.gs.areas.consumables().len(), 2);
        let starting_key = game.gs.areas.consumables().at(0).center.key();

        let mut prev = Vec::new();
        let mut cur = Vec::new();
        let mut metrics = ArenaMetrics::default();
        // Starting Magic Deck consumables: both count as generated when no pick occurred.
        sync_held_card_telemetry(&game, &mut prev, &mut cur, &mut metrics, None);
        assert_eq!(metrics.card_generated.get(starting_key).copied(), Some(2));

        // Re-syncing unchanged held cards must not double-count.
        sync_held_card_telemetry(&game, &mut prev, &mut cur, &mut metrics, None);
        assert_eq!(metrics.card_generated.get(starting_key).copied(), Some(2));

        // If one matching card is treated as a shop/pack pick, only the remaining card counts.
        let mut prev2 = Vec::new();
        let mut cur2 = Vec::new();
        let mut metrics2 = ArenaMetrics::default();
        sync_held_card_telemetry(
            &game,
            &mut prev2,
            &mut cur2,
            &mut metrics2,
            Some(starting_key),
        );
        assert_eq!(metrics2.card_generated.get(starting_key).copied(), Some(1));
    }
}
