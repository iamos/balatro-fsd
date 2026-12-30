//! Persistent multi-threaded `HybridVecEnvCore` work-stealing pool and zero-copy writers.
//!
//! All `n_envs` live inside a single `EnvArena` (`Box<[UnsafeCell<HybridEnvCore>]>`).
//! Within each epoch (synchronized by `cmd_cv` -> work -> `done_cv`), background workers
//! and the calling thread claim strictly disjoint `[start, end)` index chunks via a
//! cache-padded `AtomicUsize::fetch_add`. This eliminates static-partition stragglers
//! (especially on asymmetric Apple Silicon P/E-core CPUs) with zero Speed Bias and
//! deterministic index-ordered telemetry/outcome aggregation.

use super::*;

#[derive(Clone, Copy)]
pub(super) enum WorkerCommand {
    Reset {
        epoch: u64,
        obs_ptr: usize,
        mask_ptr: usize,
        token: TokenPtrs,
        privileged: PrivilegedPtrs,
        summary: PhysicsSummaryPtrs,
    },
    SolverMasks {
        epoch: u64,
        play_ptr: usize,
        discard_ptr: usize,
    },
    Candidates {
        epoch: u64,
        play_feats_ptr: usize,
        play_masks_ptr: usize,
        play_valid_ptr: usize,
        disc_feats_ptr: usize,
        disc_masks_ptr: usize,
        disc_valid_ptr: usize,
    },
    Subsets {
        epoch: u64,
        play_masks_ptr: usize,
        play_feats_ptr: usize,
        play_count_ptr: usize,
        disc_masks_ptr: usize,
        disc_feats_ptr: usize,
        disc_count_ptr: usize,
    },
    Step {
        epoch: u64,
        actions_ptr: usize,
        card_masks_ptr: usize,
        obs_ptr: usize,
        mask_ptr: usize,
        outcomes_ptr: usize,
        token: TokenPtrs,
        privileged: PrivilegedPtrs,
        summary: PhysicsSummaryPtrs,
    },
    StepPointer {
        epoch: u64,
        action_types_ptr: usize,
        entity_slots_ptr: usize,
        card_masks_ptr: usize,
        target_masks_ptr: usize,
        obs_ptr: usize,
        mask_ptr: usize,
        outcomes_ptr: usize,
        token: TokenPtrs,
        privileged: PrivilegedPtrs,
        summary: PhysicsSummaryPtrs,
    },
    StepPointerFull {
        epoch: u64,
        action_types_ptr: usize,
        entity_slots_ptr: usize,
        card_masks_ptr: usize,
        target_masks_ptr: usize,
        obs_ptr: usize,
        mask_ptr: usize,
        outcomes_ptr: usize,
        token: TokenPtrs,
        privileged: PrivilegedPtrs,
        summary: PhysicsSummaryPtrs,
        play_masks_ptr: usize,
        play_feats_ptr: usize,
        play_count_ptr: usize,
        disc_masks_ptr: usize,
        disc_feats_ptr: usize,
        disc_count_ptr: usize,
        action_type_mask_ptr: usize,
        entity_mask_ptr: usize,
        card_active_ptr: usize,
        card_min_ptr: usize,
        card_max_ptr: usize,
        card_allowed_ptr: usize,
        card_forced_ptr: usize,
    },
    PointerMasks {
        epoch: u64,
        action_type_mask_ptr: usize,
        entity_mask_ptr: usize,
        card_active_ptr: usize,
        card_min_ptr: usize,
        card_max_ptr: usize,
        card_allowed_ptr: usize,
        card_forced_ptr: usize,
    },
    Shutdown,
}

#[repr(align(128))]
pub(super) struct CachePaddedAtomicUsize(AtomicUsize);

#[repr(align(128))]
pub(super) struct CachePaddedAtomicU64(AtomicU64);

/// Fixed-size env storage supporting disjoint concurrent mutable access across workers.
///
/// Safety invariant: within any epoch between `cmd_cv.notify_all()` and `wait_pool_barrier`,
/// each index `0..self.0.len()` is claimed at most once via `PoolShared::next_idx`.
pub(super) struct EnvArena(Box<[UnsafeCell<HybridEnvCore>]>);

// SAFETY: `HybridEnvCore` is `Send`, and the work-stealing epoch protocol ensures
// no two threads access the same slot concurrently.
unsafe impl Sync for EnvArena {}

impl EnvArena {
    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }

    /// SAFETY: Caller must hold exclusive logical claim to `idx` in the current epoch.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn env_mut(&self, idx: usize) -> &mut HybridEnvCore {
        unsafe { &mut *self.0[idx].get() }
    }

    /// SAFETY: Caller must hold exclusive logical claim to `idx` in the current epoch.
    #[inline]
    unsafe fn env_ref(&self, idx: usize) -> &HybridEnvCore {
        unsafe { &*self.0[idx].get() }
    }
}

pub(super) struct PoolShared {
    pub(super) arena: EnvArena,
    pub(super) n_envs: usize,
    pub(super) num_macro_actions: usize,
    pub(super) steal_chunk: usize,
    pub(super) next_idx: CachePaddedAtomicUsize,
    pub(super) cmd_state: Mutex<WorkerCommand>,
    pub(super) cmd_cv: Condvar,
    pub(super) done_count: CachePaddedAtomicUsize,
    pub(super) done_err: Mutex<Option<String>>,
    pub(super) done_mu: Mutex<()>,
    pub(super) done_cv: Condvar,
    pub(super) n_bg: usize,
    pub(super) shutting_down: AtomicBool,
    pub(super) upstream_panic_resets_atomic: CachePaddedAtomicU64,
}

/// Persistent worker-pool batch environment executing `n_envs` `HybridEnvCore` instances in
/// parallel across `n_threads - 1` background workers plus the calling thread using dynamic
/// `AtomicUsize` work-stealing.
pub(super) type ResetQueue = Arc<Mutex<VecDeque<ResetTask>>>;

pub struct HybridVecEnvCore {
    pub(super) n_envs: usize,
    pub(super) num_macro_actions: usize,
    pub(super) shared: Arc<PoolShared>,
    pub(super) workers: Vec<JoinHandle<()>>,
    pub(super) epoch: u64,
    pub(super) token_truncation_total: [u64; TOKEN_GROUPS],
    pub(super) steering: SteeringMetrics,
    pub(super) card_mask_fallbacks: u64,
    pub(super) card_mask_attempts: u64,
    /// Shared handles to each env's training-infra reset queue (rank order).
    pub(super) reset_queues: Vec<ResetQueue>,
    pub(super) token_version: TokenVersion,
    pub(super) back: CenterId,
    pub(super) fdr_config: FdrConfig,
    pub(super) fdr_ring: Option<Arc<Mutex<FdrSnapshotRing>>>,
    pub(super) disc_buf: Vec<DiscardSubset>,
    pub(super) disc_scratch: crate::discard_subsets::DiscardScratch,
    outcomes_buf: Vec<StepOutcome>,
}

impl HybridVecEnvCore {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_envs: usize,
        n_threads: usize,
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
            n_envs,
            n_threads,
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
        n_envs: usize,
        n_threads: usize,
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
            n_envs,
            n_threads,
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
        n_envs: usize,
        n_threads: usize,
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
        Self::new_with_back_fdr_and_deck_mixture(
            n_envs,
            n_threads,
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
    pub fn new_with_back_fdr_and_deck_mixture(
        n_envs: usize,
        n_threads: usize,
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
        let back = back.unwrap_or(centers::B_RED);
        if n_envs > crate::MAX_ENV_COUNT {
            return Err(format!(
                "n_envs must be <= {}, got {n_envs}",
                crate::MAX_ENV_COUNT
            ));
        }
        if n_threads > crate::MAX_THREAD_COUNT {
            return Err(format!(
                "n_threads must be <= {}, got {n_threads}",
                crate::MAX_THREAD_COUNT
            ));
        }
        if fdr_config.ring_cap > crate::MAX_FDR_RING_CAP {
            return Err(format!(
                "fdr_ring_cap must be <= {}, got {}",
                crate::MAX_FDR_RING_CAP,
                fdr_config.ring_cap
            ));
        }
        let n_envs = n_envs.max(1);
        let n_threads = n_threads.max(1).min(n_envs);
        let num_macro_actions = num_macro_actions.clamp(1, NUM_MACRO_ACTIONS);
        let fdr_ring = if fdr_config.enabled() {
            Some(Arc::new(Mutex::new(FdrSnapshotRing::new(
                fdr_config.ring_cap,
                fdr_config.max_replays,
            ))))
        } else {
            None
        };

        let mut all_envs = Vec::with_capacity(n_envs);
        let mut init_panics = 0u64;
        for rank in 0..n_envs {
            let mut env = None;
            let mut last_err = String::new();
            for attempt in 0..8u64 {
                let seed_pfx = if attempt == 0 {
                    format!("{seed_prefix}W{rank}_")
                } else {
                    format!("{seed_prefix}W{rank}_R{attempt}_")
                };
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    HybridEnvCore::new_with_back_fdr_shared(
                        stake,
                        stake_mixture.clone(),
                        seed_pfx,
                        max_steps,
                        reward_mode,
                        reward_config.clone(),
                        hard_seeds.clone(),
                        num_macro_actions,
                        stop_on_win,
                        optimize_order,
                        token_version,
                        Some(back),
                        fdr_config,
                        fdr_ring.clone(),
                        deck_mixture.clone(),
                    )
                })) {
                    Ok(Ok(mut e)) => {
                        e.hard_seed_offset = rank;
                        env = Some(e);
                        break;
                    }
                    Ok(Err(e)) => {
                        last_err = e;
                        break;
                    }
                    Err(payload) => {
                        init_panics += 1;
                        let msg = format_panic_payload(payload.as_ref());
                        eprintln!(
                            "[balatro-vec-pool] caught init panic for env {rank} attempt {attempt}: {msg}"
                        );
                        last_err = format!("init panic: {msg}");
                    }
                }
            }
            let Some(env) = env else {
                return Err(last_err);
            };
            all_envs.push(env);
        }

        let reset_queues: Vec<ResetQueue> = all_envs
            .iter()
            .map(|env| Arc::clone(&env.reset_queue))
            .collect();
        let arena_cells: Box<[UnsafeCell<HybridEnvCore>]> =
            all_envs.into_iter().map(UnsafeCell::new).collect();
        let n_bg = n_threads.saturating_sub(1);
        let steal_chunk = 4;
        let shared = Arc::new(PoolShared {
            arena: EnvArena(arena_cells),
            n_envs,
            num_macro_actions,
            steal_chunk,
            next_idx: CachePaddedAtomicUsize(AtomicUsize::new(n_envs)),
            cmd_state: Mutex::new(WorkerCommand::Reset {
                epoch: 0,
                obs_ptr: 0,
                mask_ptr: 0,
                token: TokenPtrs::default(),
                privileged: PrivilegedPtrs::default(),
                summary: PhysicsSummaryPtrs::default(),
            }),
            cmd_cv: Condvar::new(),
            done_count: CachePaddedAtomicUsize(AtomicUsize::new(0)),
            done_err: Mutex::new(None),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            n_bg,
            shutting_down: AtomicBool::new(false),
            upstream_panic_resets_atomic: CachePaddedAtomicU64(AtomicU64::new(init_panics)),
        });

        let mut workers = Vec::with_capacity(n_bg);
        for tid in 0..n_bg {
            let shared_cl = Arc::clone(&shared);
            match thread::Builder::new()
                .name(format!("balatro-worker-{tid}"))
                .spawn(move || worker_loop(shared_cl))
            {
                Ok(handle) => workers.push(handle),
                Err(e) => {
                    shutdown_worker_pool(&shared, &mut workers);
                    return Err(format!("failed to spawn worker thread: {e}"));
                }
            }
        }

        Ok(Self {
            n_envs,
            num_macro_actions,
            shared,
            workers,
            epoch: 0,
            token_truncation_total: [0; TOKEN_GROUPS],
            steering: SteeringMetrics::default(),
            card_mask_fallbacks: 0,
            card_mask_attempts: 0,
            reset_queues,
            token_version,
            back,
            fdr_config,
            fdr_ring,
            disc_buf: Vec::new(),
            disc_scratch: crate::discard_subsets::DiscardScratch::default(),
            outcomes_buf: vec![StepOutcome::default(); n_envs],
        })
    }

    #[cfg(test)]
    pub(super) fn env_mut(&mut self, idx: usize) -> &mut HybridEnvCore {
        assert!(idx < self.n_envs);
        // SAFETY: Called only on `&mut self` while all worker threads are parked at the barrier.
        unsafe { self.shared.arena.env_mut(idx) }
    }

    fn dispatch(&mut self, cmd: WorkerCommand) -> Result<(), String> {
        let n_bg = self.workers.len();
        if n_bg > 0 {
            self.shared.next_idx.0.store(0, Ordering::Release);
            self.shared.done_count.0.store(0, Ordering::Release);
            *lock_unpoisoned(&self.shared.done_err) = None;
            {
                let mut guard = lock_unpoisoned(&self.shared.cmd_state);
                *guard = cmd;
            }
            self.shared.cmd_cv.notify_all();
            let local_res = steal_loop(
                &self.shared,
                cmd,
                &mut self.disc_buf,
                &mut self.disc_scratch,
            );
            wait_pool_barrier(&self.shared, n_bg)?;
            local_res
        } else {
            execute_range(
                &self.shared.arena,
                0,
                self.n_envs,
                self.num_macro_actions,
                cmd,
                &mut self.disc_buf,
                &mut self.disc_scratch,
                Some(&self.shared.upstream_panic_resets_atomic.0),
            )
        }
    }

    pub fn outcomes(&self) -> &[StepOutcome] {
        &self.outcomes_buf
    }

    fn reset_outcomes_buf(&mut self) {
        if self.outcomes_buf.len() != self.n_envs {
            self.outcomes_buf.clear();
            self.outcomes_buf
                .resize_with(self.n_envs, StepOutcome::default);
        } else {
            for out in &mut self.outcomes_buf {
                *out = StepOutcome::default();
            }
        }
    }

    fn aggregate_outcomes_buf(&mut self) {
        let Self {
            outcomes_buf,
            token_truncation_total,
            steering,
            card_mask_attempts,
            card_mask_fallbacks,
            ..
        } = self;
        for out in outcomes_buf.iter() {
            for (total, &count) in token_truncation_total
                .iter_mut()
                .zip(out.token_truncation.iter())
            {
                *total += u64::from(count);
            }
            if let Some(ep) = out.steering.as_ref() {
                steering.observe(ep);
            }
            if out.card_mask_attempt {
                *card_mask_attempts += 1;
            }
            if out.card_mask_fallback {
                *card_mask_fallbacks += 1;
            }
            if out.upstream_panic_reset {
                steering.upstream_panic_resets += 1;
            }
        }
    }

    fn aggregate_outcomes(&mut self, outcomes: &[StepOutcome]) {
        for out in outcomes {
            for (total, &count) in self
                .token_truncation_total
                .iter_mut()
                .zip(out.token_truncation.iter())
            {
                *total += u64::from(count);
            }
            if let Some(ep) = out.steering.as_ref() {
                self.steering.observe(ep);
            }
            if out.card_mask_attempt {
                self.card_mask_attempts += 1;
            }
            if out.card_mask_fallback {
                self.card_mask_fallbacks += 1;
            }
            if out.upstream_panic_reset {
                self.steering.upstream_panic_resets += 1;
            }
        }
    }

    /// Append one explicit `(seed, stake)` reset request to an env's FIFO queue.
    /// Deck is sampled deterministically from the seed (or fixed `back` when no mixture).
    pub fn push_reset_seed(
        &mut self,
        env_idx: usize,
        seed: String,
        stake: u8,
    ) -> Result<usize, String> {
        self.push_reset_seed_with_deck(env_idx, seed, stake, None)
    }

    /// Append one explicit `(seed, stake, optional deck)` reset request.
    pub fn push_reset_seed_with_deck(
        &mut self,
        env_idx: usize,
        seed: String,
        stake: u8,
        deck: Option<CenterId>,
    ) -> Result<usize, String> {
        if env_idx >= self.n_envs {
            return Err(format!(
                "env_idx {env_idx} out of range for {} envs",
                self.n_envs
            ));
        }
        let seed = seed.trim().to_string();
        if seed.is_empty() {
            return Err("reset seed must be non-empty".to_string());
        }
        if !(1..=8).contains(&stake) {
            return Err(format!("reset stake must be in 1..=8, got {stake}"));
        }
        let mut queue = lock_unpoisoned(&self.reset_queues[env_idx]);
        queue.push_back(ResetTask::with_deck(seed, stake, deck));
        Ok(queue.len())
    }

    pub fn pending_reset_counts(&self) -> Vec<usize> {
        self.reset_queues
            .iter()
            .map(|q| lock_unpoisoned(q).len())
            .collect()
    }

    pub fn len(&self) -> usize {
        self.n_envs
    }

    pub fn is_empty(&self) -> bool {
        self.n_envs == 0
    }

    pub fn num_macro_actions(&self) -> usize {
        self.num_macro_actions
    }

    pub fn deck_back(&self) -> CenterId {
        self.back
    }

    pub fn token_truncation_totals(&self) -> [u64; TOKEN_GROUPS] {
        self.token_truncation_total
    }

    pub fn steering_metrics_json(&self) -> String {
        self.steering
            .to_json_with_panic_resets(self.upstream_panic_resets())
            .to_string()
    }

    pub fn card_mask_fallbacks(&self) -> u64 {
        self.card_mask_fallbacks
    }

    pub fn card_mask_attempts(&self) -> u64 {
        self.card_mask_attempts
    }

    pub fn upstream_panic_resets(&self) -> u64 {
        self.steering.upstream_panic_resets
            + self
                .shared
                .upstream_panic_resets_atomic
                .0
                .load(Ordering::Relaxed)
    }

    #[inline]
    pub fn fdr_enabled(&self) -> bool {
        self.fdr_config.enabled()
    }

    pub fn fdr_ring_len(&self) -> usize {
        self.fdr_ring
            .as_ref()
            .map_or(0, |ring| lock_unpoisoned(ring).len())
    }

    pub fn fdr_stats_json(&self) -> String {
        match self.fdr_ring.as_ref() {
            Some(ring) => lock_unpoisoned(ring)
                .stats_json(self.fdr_config)
                .to_string(),
            None => fdr_disabled_stats_json(self.fdr_config).to_string(),
        }
    }

    /// Set PLR priority metadata for FDR snapshots. `deck = None` updates the default and
    /// all existing snapshots; `deck = Some(id)` updates that deck's snapshots and future
    /// captures. Returns the number of existing snapshots updated (0 when FDR is OFF).
    pub fn set_fdr_priority(
        &mut self,
        priority: f64,
        deck: Option<CenterId>,
    ) -> Result<usize, String> {
        if !priority.is_finite() {
            return Err(format!("fdr priority must be finite, got {priority}"));
        }
        match self.fdr_ring.as_ref() {
            Some(ring) => Ok(lock_unpoisoned(ring).set_priority(priority, deck)),
            None => Ok(0),
        }
    }

    pub fn write_solver_card_masks_into(
        &mut self,
        play_out: &mut [u32],
        discard_out: &mut [u32],
    ) -> Result<(), String> {
        if play_out.len() != self.n_envs || discard_out.len() != self.n_envs {
            return Err(format!(
                "card mask buffer size mismatch: play {} discard {} (exp {})",
                play_out.len(),
                discard_out.len(),
                self.n_envs
            ));
        }
        self.epoch += 1;
        let cmd = WorkerCommand::SolverMasks {
            epoch: self.epoch,
            play_ptr: play_out.as_mut_ptr() as usize,
            discard_ptr: discard_out.as_mut_ptr() as usize,
        };
        self.dispatch(cmd)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_combat_candidates_into(
        &mut self,
        play_feats_out: &mut [f32],
        play_masks_out: &mut [u32],
        play_valid_out: &mut [u8],
        disc_feats_out: &mut [f32],
        disc_masks_out: &mut [u32],
        disc_valid_out: &mut [u8],
    ) -> Result<(), String> {
        let n = self.n_envs;
        let checks = [
            ("play_feats", play_feats_out.len(), n * PLAY_FEAT_ROW),
            ("play_masks", play_masks_out.len(), n * K_PLAY),
            ("play_valid", play_valid_out.len(), n * K_PLAY),
            ("disc_feats", disc_feats_out.len(), n * DISC_FEAT_ROW),
            ("disc_masks", disc_masks_out.len(), n * K_DISC),
            ("disc_valid", disc_valid_out.len(), n * K_DISC),
        ];
        for (name, got, exp) in checks {
            if got != exp {
                return Err(format!(
                    "combat candidate buffer size mismatch: {name} {got} (exp {exp})"
                ));
            }
        }
        self.epoch += 1;
        let cmd = WorkerCommand::Candidates {
            epoch: self.epoch,
            play_feats_ptr: play_feats_out.as_mut_ptr() as usize,
            play_masks_ptr: play_masks_out.as_mut_ptr() as usize,
            play_valid_ptr: play_valid_out.as_mut_ptr() as usize,
            disc_feats_ptr: disc_feats_out.as_mut_ptr() as usize,
            disc_masks_ptr: disc_masks_out.as_mut_ptr() as usize,
            disc_valid_ptr: disc_valid_out.as_mut_ptr() as usize,
        };
        self.dispatch(cmd)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_combat_subsets_into(
        &mut self,
        play_masks_out: &mut [u16],
        play_feats_out: &mut [f32],
        play_count_out: &mut [i32],
        disc_masks_out: &mut [u16],
        disc_feats_out: &mut [f32],
        disc_count_out: &mut [i32],
    ) -> Result<(), String> {
        let n = self.n_envs;
        let checks = [
            ("play_masks", play_masks_out.len(), n * SUBSET_MAX),
            ("play_feats", play_feats_out.len(), n * SUBSET_FEAT_ROW),
            ("play_count", play_count_out.len(), n),
            ("disc_masks", disc_masks_out.len(), n * SUBSET_MAX),
            ("disc_feats", disc_feats_out.len(), n * SUBSET_FEAT_ROW),
            ("disc_count", disc_count_out.len(), n),
        ];
        for (name, got, exp) in checks {
            if got != exp {
                return Err(format!(
                    "combat subset buffer size mismatch: {name} {got} (exp {exp})"
                ));
            }
        }
        self.epoch += 1;
        let cmd = WorkerCommand::Subsets {
            epoch: self.epoch,
            play_masks_ptr: play_masks_out.as_mut_ptr() as usize,
            play_feats_ptr: play_feats_out.as_mut_ptr() as usize,
            play_count_ptr: play_count_out.as_mut_ptr() as usize,
            disc_masks_ptr: disc_masks_out.as_mut_ptr() as usize,
            disc_feats_ptr: disc_feats_out.as_mut_ptr() as usize,
            disc_count_ptr: disc_count_out.as_mut_ptr() as usize,
        };
        self.dispatch(cmd)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_pointer_masks_into(
        &mut self,
        action_type_mask_out: &mut [u32],
        entity_mask_out: &mut [u64],
        card_active_out: &mut [u8],
        card_min_out: &mut [u8],
        card_max_out: &mut [u8],
        card_allowed_out: &mut [u32],
        card_forced_out: &mut [u32],
    ) -> Result<(), String> {
        let n = self.n_envs;
        let c = POINTER_NUM_CARD_ENTITIES;
        let checks = [
            ("action_type_mask", action_type_mask_out.len(), n),
            (
                "entity_mask",
                entity_mask_out.len(),
                n * NUM_POINTER_ACTION_TYPES,
            ),
            ("card_active", card_active_out.len(), n * c),
            ("card_min", card_min_out.len(), n * c),
            ("card_max", card_max_out.len(), n * c),
            ("card_allowed", card_allowed_out.len(), n * c),
            ("card_forced", card_forced_out.len(), n * c),
        ];
        for (name, got, exp) in checks {
            if got != exp {
                return Err(format!(
                    "pointer mask buffer size mismatch: {name} {got} (exp {exp})"
                ));
            }
        }
        self.epoch += 1;
        let cmd = WorkerCommand::PointerMasks {
            epoch: self.epoch,
            action_type_mask_ptr: action_type_mask_out.as_mut_ptr() as usize,
            entity_mask_ptr: entity_mask_out.as_mut_ptr() as usize,
            card_active_ptr: card_active_out.as_mut_ptr() as usize,
            card_min_ptr: card_min_out.as_mut_ptr() as usize,
            card_max_ptr: card_max_out.as_mut_ptr() as usize,
            card_allowed_ptr: card_allowed_out.as_mut_ptr() as usize,
            card_forced_ptr: card_forced_out.as_mut_ptr() as usize,
        };
        self.dispatch(cmd)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_pointer_into(
        &mut self,
        action_types: &[u8],
        entity_slots: &[u8],
        card_masks: &[u32],
        target_masks: &[u32],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: TokenBatchOut<'_>,
        privileged: PrivilegedBatchOut<'_>,
    ) -> Result<Vec<StepOutcome>, String> {
        self.step_batch_pointer_into_reuse(
            action_types,
            entity_slots,
            card_masks,
            target_masks,
            obs_out,
            mask_out,
            tokens,
            privileged,
        )?;
        Ok(std::mem::take(&mut self.outcomes_buf))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_pointer_into_reuse(
        &mut self,
        action_types: &[u8],
        entity_slots: &[u8],
        card_masks: &[u32],
        target_masks: &[u32],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: TokenBatchOut<'_>,
        privileged: PrivilegedBatchOut<'_>,
    ) -> Result<(), String> {
        self.step_batch_pointer_into_reuse_with_summary(
            action_types,
            entity_slots,
            card_masks,
            target_masks,
            obs_out,
            mask_out,
            tokens,
            privileged,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_pointer_into_reuse_with_summary(
        &mut self,
        action_types: &[u8],
        entity_slots: &[u8],
        card_masks: &[u32],
        target_masks: &[u32],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: TokenBatchOut<'_>,
        privileged: PrivilegedBatchOut<'_>,
        physics_summary: Option<&mut [f32]>,
    ) -> Result<(), String> {
        let n = self.n_envs;
        if action_types.len() != n
            || entity_slots.len() != n
            || card_masks.len() != n
            || target_masks.len() != n
        {
            return Err(format!(
                "pointer step buffer size mismatch: expected {n} actions/slots/card/target masks"
            ));
        }
        if action_types
            .iter()
            .any(|&t| t as usize >= NUM_POINTER_ACTION_TYPES)
        {
            return Err("pointer action type out of range".to_string());
        }
        if obs_out.len() != n * HYBRID_OBS_DIM || mask_out.len() != n * self.num_macro_actions {
            return Err(format!(
                "buffer size mismatch: obs {} (exp {}), mask {} (exp {})",
                obs_out.len(),
                n * HYBRID_OBS_DIM,
                mask_out.len(),
                n * self.num_macro_actions
            ));
        }
        tokens.validate(n, self.token_version)?;
        privileged.validate(n)?;
        if let Some(ref s) = physics_summary
            && s.len() != n * PHYSICS_SUMMARY_DIM
        {
            return Err(format!(
                "physics_summary buffer size mismatch: {} (exp {})",
                s.len(),
                n * PHYSICS_SUMMARY_DIM
            ));
        }
        let token_ptrs = TokenPtrs::from_out(Some(&tokens), self.token_version);
        let priv_ptrs = PrivilegedPtrs::from_out(Some(&privileged));
        let summary_ptrs = PhysicsSummaryPtrs::from_out(physics_summary);
        self.reset_outcomes_buf();
        let outcomes_ptr = self.outcomes_buf.as_mut_ptr() as usize;
        self.epoch += 1;
        let cmd = WorkerCommand::StepPointer {
            epoch: self.epoch,
            action_types_ptr: action_types.as_ptr() as usize,
            entity_slots_ptr: entity_slots.as_ptr() as usize,
            card_masks_ptr: card_masks.as_ptr() as usize,
            target_masks_ptr: target_masks.as_ptr() as usize,
            obs_ptr: obs_out.as_mut_ptr() as usize,
            mask_ptr: mask_out.as_mut_ptr() as usize,
            outcomes_ptr,
            token: token_ptrs,
            privileged: priv_ptrs,
            summary: summary_ptrs,
        };
        self.dispatch(cmd)?;
        self.aggregate_outcomes_buf();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_pointer_full_into(
        &mut self,
        action_types: &[u8],
        entity_slots: &[u8],
        card_masks: &[u32],
        target_masks: &[u32],
        obs_out: Option<&mut [f32]>,
        mask_out: Option<&mut [u8]>,
        tokens: TokenBatchOut<'_>,
        privileged: PrivilegedBatchOut<'_>,
        play_masks: &mut [u16],
        play_feats: &mut [f32],
        play_count: &mut [i32],
        disc_masks: &mut [u16],
        disc_feats: &mut [f32],
        disc_count: &mut [i32],
        action_type_mask_out: &mut [u32],
        entity_mask_out: &mut [u64],
        card_active_out: &mut [u8],
        card_min_out: &mut [u8],
        card_max_out: &mut [u8],
        card_allowed_out: &mut [u32],
        card_forced_out: &mut [u32],
    ) -> Result<Vec<StepOutcome>, String> {
        self.step_batch_pointer_full_into_reuse(
            action_types,
            entity_slots,
            card_masks,
            target_masks,
            obs_out,
            mask_out,
            tokens,
            privileged,
            play_masks,
            play_feats,
            play_count,
            disc_masks,
            disc_feats,
            disc_count,
            action_type_mask_out,
            entity_mask_out,
            card_active_out,
            card_min_out,
            card_max_out,
            card_allowed_out,
            card_forced_out,
        )?;
        Ok(std::mem::take(&mut self.outcomes_buf))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_pointer_full_into_reuse(
        &mut self,
        action_types: &[u8],
        entity_slots: &[u8],
        card_masks: &[u32],
        target_masks: &[u32],
        obs_out: Option<&mut [f32]>,
        mask_out: Option<&mut [u8]>,
        tokens: TokenBatchOut<'_>,
        privileged: PrivilegedBatchOut<'_>,
        play_masks: &mut [u16],
        play_feats: &mut [f32],
        play_count: &mut [i32],
        disc_masks: &mut [u16],
        disc_feats: &mut [f32],
        disc_count: &mut [i32],
        action_type_mask_out: &mut [u32],
        entity_mask_out: &mut [u64],
        card_active_out: &mut [u8],
        card_min_out: &mut [u8],
        card_max_out: &mut [u8],
        card_allowed_out: &mut [u32],
        card_forced_out: &mut [u32],
    ) -> Result<(), String> {
        self.step_batch_pointer_full_into_reuse_with_summary(
            action_types,
            entity_slots,
            card_masks,
            target_masks,
            obs_out,
            mask_out,
            tokens,
            privileged,
            play_masks,
            play_feats,
            play_count,
            disc_masks,
            disc_feats,
            disc_count,
            action_type_mask_out,
            entity_mask_out,
            card_active_out,
            card_min_out,
            card_max_out,
            card_allowed_out,
            card_forced_out,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_pointer_full_into_reuse_with_summary(
        &mut self,
        action_types: &[u8],
        entity_slots: &[u8],
        card_masks: &[u32],
        target_masks: &[u32],
        obs_out: Option<&mut [f32]>,
        mask_out: Option<&mut [u8]>,
        tokens: TokenBatchOut<'_>,
        privileged: PrivilegedBatchOut<'_>,
        play_masks: &mut [u16],
        play_feats: &mut [f32],
        play_count: &mut [i32],
        disc_masks: &mut [u16],
        disc_feats: &mut [f32],
        disc_count: &mut [i32],
        action_type_mask_out: &mut [u32],
        entity_mask_out: &mut [u64],
        card_active_out: &mut [u8],
        card_min_out: &mut [u8],
        card_max_out: &mut [u8],
        card_allowed_out: &mut [u32],
        card_forced_out: &mut [u32],
        physics_summary: Option<&mut [f32]>,
    ) -> Result<(), String> {
        let n = self.n_envs;
        if action_types.len() != n
            || entity_slots.len() != n
            || card_masks.len() != n
            || target_masks.len() != n
        {
            return Err(format!(
                "pointer step buffer size mismatch: expected {n} actions/slots/card/target masks"
            ));
        }
        if action_types
            .iter()
            .any(|&t| t as usize >= NUM_POINTER_ACTION_TYPES)
        {
            return Err("pointer action type out of range".to_string());
        }
        if let Some(ref obs) = obs_out
            && obs.len() != n * HYBRID_OBS_DIM
        {
            return Err(format!(
                "obs buffer size mismatch: {} (exp {})",
                obs.len(),
                n * HYBRID_OBS_DIM
            ));
        }
        if let Some(ref mask) = mask_out
            && mask.len() != n * self.num_macro_actions
        {
            return Err(format!(
                "mask buffer size mismatch: {} (exp {})",
                mask.len(),
                n * self.num_macro_actions
            ));
        }
        if play_masks.len() != n * SUBSET_MAX
            || play_feats.len() != n * SUBSET_FEAT_ROW
            || play_count.len() != n
            || disc_masks.len() != n * SUBSET_MAX
            || disc_feats.len() != n * SUBSET_FEAT_ROW
            || disc_count.len() != n
        {
            return Err("subset buffer size mismatch".to_string());
        }
        let c = POINTER_NUM_CARD_ENTITIES;
        if action_type_mask_out.len() != n
            || entity_mask_out.len() != n * NUM_POINTER_ACTION_TYPES
            || card_active_out.len() != n * c
            || card_min_out.len() != n * c
            || card_max_out.len() != n * c
            || card_allowed_out.len() != n * c
            || card_forced_out.len() != n * c
        {
            return Err("pointer mask buffer size mismatch".to_string());
        }
        tokens.validate(n, self.token_version)?;
        privileged.validate(n)?;
        if let Some(ref s) = physics_summary
            && s.len() != n * PHYSICS_SUMMARY_DIM
        {
            return Err(format!(
                "physics_summary buffer size mismatch: {} (exp {})",
                s.len(),
                n * PHYSICS_SUMMARY_DIM
            ));
        }
        let token_ptrs = TokenPtrs::from_out(Some(&tokens), self.token_version);
        let priv_ptrs = PrivilegedPtrs::from_out(Some(&privileged));
        let summary_ptrs = PhysicsSummaryPtrs::from_out(physics_summary);
        let obs_ptr = obs_out.map_or(0, |s| s.as_mut_ptr() as usize);
        let mask_ptr = mask_out.map_or(0, |s| s.as_mut_ptr() as usize);
        self.reset_outcomes_buf();
        let outcomes_ptr = self.outcomes_buf.as_mut_ptr() as usize;
        self.epoch += 1;
        let cmd = WorkerCommand::StepPointerFull {
            epoch: self.epoch,
            action_types_ptr: action_types.as_ptr() as usize,
            entity_slots_ptr: entity_slots.as_ptr() as usize,
            card_masks_ptr: card_masks.as_ptr() as usize,
            target_masks_ptr: target_masks.as_ptr() as usize,
            obs_ptr,
            mask_ptr,
            outcomes_ptr,
            token: token_ptrs,
            privileged: priv_ptrs,
            summary: summary_ptrs,
            play_masks_ptr: play_masks.as_mut_ptr() as usize,
            play_feats_ptr: play_feats.as_mut_ptr() as usize,
            play_count_ptr: play_count.as_mut_ptr() as usize,
            disc_masks_ptr: disc_masks.as_mut_ptr() as usize,
            disc_feats_ptr: disc_feats.as_mut_ptr() as usize,
            disc_count_ptr: disc_count.as_mut_ptr() as usize,
            action_type_mask_ptr: action_type_mask_out.as_mut_ptr() as usize,
            entity_mask_ptr: entity_mask_out.as_mut_ptr() as usize,
            card_active_ptr: card_active_out.as_mut_ptr() as usize,
            card_min_ptr: card_min_out.as_mut_ptr() as usize,
            card_max_ptr: card_max_out.as_mut_ptr() as usize,
            card_allowed_ptr: card_allowed_out.as_mut_ptr() as usize,
            card_forced_ptr: card_forced_out.as_mut_ptr() as usize,
        };
        self.dispatch(cmd)?;
        self.aggregate_outcomes_buf();
        Ok(())
    }

    pub fn reset_all_into(
        &mut self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
    ) -> Result<(), String> {
        self.reset_all_internal(obs_out, mask_out, None, None, None)
    }

    pub fn reset_all_with_tokens_into(
        &mut self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: TokenBatchOut<'_>,
    ) -> Result<(), String> {
        self.reset_all_internal(obs_out, mask_out, Some(tokens), None, None)
    }

    pub fn reset_all_with_priv_into(
        &mut self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        privileged: PrivilegedBatchOut<'_>,
    ) -> Result<(), String> {
        self.reset_all_internal(obs_out, mask_out, None, Some(privileged), None)
    }

    pub fn reset_all_with_tokens_and_priv_into(
        &mut self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: TokenBatchOut<'_>,
        privileged: PrivilegedBatchOut<'_>,
    ) -> Result<(), String> {
        self.reset_all_internal(obs_out, mask_out, Some(tokens), Some(privileged), None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reset_all_with_tokens_and_priv_and_summary_into(
        &mut self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: TokenBatchOut<'_>,
        privileged: PrivilegedBatchOut<'_>,
        physics_summary: Option<&mut [f32]>,
    ) -> Result<(), String> {
        self.reset_all_internal(
            obs_out,
            mask_out,
            Some(tokens),
            Some(privileged),
            physics_summary,
        )
    }

    pub(super) fn reset_all_internal(
        &mut self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: Option<TokenBatchOut<'_>>,
        privileged: Option<PrivilegedBatchOut<'_>>,
        physics_summary: Option<&mut [f32]>,
    ) -> Result<(), String> {
        let expected_obs = self.n_envs * HYBRID_OBS_DIM;
        let expected_mask = self.n_envs * self.num_macro_actions;
        if obs_out.len() != expected_obs || mask_out.len() != expected_mask {
            return Err(format!(
                "buffer size mismatch: obs {} (exp {}), mask {} (exp {})",
                obs_out.len(),
                expected_obs,
                mask_out.len(),
                expected_mask
            ));
        }
        if let Some(ref t) = tokens {
            t.validate(self.n_envs, self.token_version)?;
        }
        if let Some(ref p) = privileged {
            p.validate(self.n_envs)?;
        }
        if let Some(ref s) = physics_summary
            && s.len() != self.n_envs * PHYSICS_SUMMARY_DIM
        {
            return Err(format!(
                "physics_summary buffer size mismatch: {} (exp {})",
                s.len(),
                self.n_envs * PHYSICS_SUMMARY_DIM
            ));
        }
        let token_ptrs = TokenPtrs::from_out(tokens.as_ref(), self.token_version);
        let priv_ptrs = PrivilegedPtrs::from_out(privileged.as_ref());
        let summary_ptrs = PhysicsSummaryPtrs::from_out(physics_summary);
        self.epoch += 1;
        let cmd = WorkerCommand::Reset {
            epoch: self.epoch,
            obs_ptr: obs_out.as_mut_ptr() as usize,
            mask_ptr: mask_out.as_mut_ptr() as usize,
            token: token_ptrs,
            privileged: priv_ptrs,
            summary: summary_ptrs,
        };
        self.dispatch(cmd)
    }

    pub fn step_batch_into(
        &mut self,
        actions: &[usize],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
    ) -> Result<Vec<StepOutcome>, String> {
        self.step_batch_internal(actions, None, obs_out, mask_out, None, None)
    }

    pub fn step_batch_with_cards_into(
        &mut self,
        actions: &[usize],
        card_masks: &[u32],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
    ) -> Result<Vec<StepOutcome>, String> {
        self.step_batch_internal(actions, Some(card_masks), obs_out, mask_out, None, None)
    }

    pub fn step_batch_with_tokens_into(
        &mut self,
        actions: &[usize],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: TokenBatchOut<'_>,
    ) -> Result<Vec<StepOutcome>, String> {
        self.step_batch_internal(actions, None, obs_out, mask_out, Some(tokens), None)
    }

    pub fn step_batch_with_cards_and_tokens_into(
        &mut self,
        actions: &[usize],
        card_masks: &[u32],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: TokenBatchOut<'_>,
    ) -> Result<Vec<StepOutcome>, String> {
        self.step_batch_internal(
            actions,
            Some(card_masks),
            obs_out,
            mask_out,
            Some(tokens),
            None,
        )
    }

    pub fn step_batch_with_cards_and_tokens_and_priv_into(
        &mut self,
        actions: &[usize],
        card_masks: &[u32],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: TokenBatchOut<'_>,
        privileged: PrivilegedBatchOut<'_>,
    ) -> Result<Vec<StepOutcome>, String> {
        self.step_batch_internal(
            actions,
            Some(card_masks),
            obs_out,
            mask_out,
            Some(tokens),
            Some(privileged),
        )
    }

    pub fn step_batch_with_priv_into(
        &mut self,
        actions: &[usize],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        privileged: PrivilegedBatchOut<'_>,
    ) -> Result<Vec<StepOutcome>, String> {
        self.step_batch_internal(actions, None, obs_out, mask_out, None, Some(privileged))
    }

    pub fn step_batch_with_tokens_and_priv_into(
        &mut self,
        actions: &[usize],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: TokenBatchOut<'_>,
        privileged: PrivilegedBatchOut<'_>,
    ) -> Result<Vec<StepOutcome>, String> {
        self.step_batch_internal(
            actions,
            None,
            obs_out,
            mask_out,
            Some(tokens),
            Some(privileged),
        )
    }

    pub(super) fn step_batch_internal(
        &mut self,
        actions: &[usize],
        card_masks: Option<&[u32]>,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: Option<TokenBatchOut<'_>>,
        privileged: Option<PrivilegedBatchOut<'_>>,
    ) -> Result<Vec<StepOutcome>, String> {
        if actions.len() != self.n_envs {
            return Err(format!(
                "action len {} != n_envs {}",
                actions.len(),
                self.n_envs
            ));
        }
        for &action in actions {
            validate_macro_action_id(action, self.num_macro_actions)?;
        }
        if let Some(cm) = card_masks
            && cm.len() != self.n_envs
        {
            return Err(format!(
                "card_masks len {} != n_envs {}",
                cm.len(),
                self.n_envs
            ));
        }
        let expected_obs = self.n_envs * HYBRID_OBS_DIM;
        let expected_mask = self.n_envs * self.num_macro_actions;
        if obs_out.len() != expected_obs || mask_out.len() != expected_mask {
            return Err(format!(
                "buffer size mismatch: obs {} (exp {}), mask {} (exp {})",
                obs_out.len(),
                expected_obs,
                mask_out.len(),
                expected_mask
            ));
        }
        if let Some(ref t) = tokens {
            t.validate(self.n_envs, self.token_version)?;
        }
        if let Some(ref p) = privileged {
            p.validate(self.n_envs)?;
        }
        let token_ptrs = TokenPtrs::from_out(tokens.as_ref(), self.token_version);
        let priv_ptrs = PrivilegedPtrs::from_out(privileged.as_ref());
        let mut outcomes: Vec<StepOutcome> =
            (0..self.n_envs).map(|_| StepOutcome::default()).collect();
        self.epoch += 1;
        let cmd = WorkerCommand::Step {
            epoch: self.epoch,
            actions_ptr: actions.as_ptr() as usize,
            card_masks_ptr: card_masks.map_or(0, |cm| cm.as_ptr() as usize),
            obs_ptr: obs_out.as_mut_ptr() as usize,
            mask_ptr: mask_out.as_mut_ptr() as usize,
            outcomes_ptr: outcomes.as_mut_ptr() as usize,
            token: token_ptrs,
            privileged: priv_ptrs,
            summary: PhysicsSummaryPtrs::default(),
        };
        self.dispatch(cmd)?;
        self.aggregate_outcomes(&outcomes);
        Ok(outcomes)
    }

    pub fn token_version(&self) -> TokenVersion {
        self.token_version
    }

    pub fn reset_all_vecs(&mut self) -> Result<(Vec<f32>, Vec<u8>), String> {
        let mut obs = vec![0.0f32; self.n_envs * HYBRID_OBS_DIM];
        let mut mask = vec![0u8; self.n_envs * self.num_macro_actions];
        self.reset_all_into(&mut obs, &mut mask)?;
        Ok((obs, mask))
    }

    pub fn step_batch_vecs(&mut self, actions: &[usize]) -> Result<StepBatchVecs, String> {
        let mut obs = vec![0.0f32; self.n_envs * HYBRID_OBS_DIM];
        let mut mask = vec![0u8; self.n_envs * self.num_macro_actions];
        let outcomes = self.step_batch_into(actions, &mut obs, &mut mask)?;
        Ok((obs, mask, outcomes))
    }
}

fn shutdown_worker_pool(shared: &PoolShared, workers: &mut Vec<JoinHandle<()>>) {
    if workers.is_empty() {
        return;
    }
    shared.shutting_down.store(true, Ordering::Release);
    {
        let mut cmd = lock_unpoisoned(&shared.cmd_state);
        *cmd = WorkerCommand::Shutdown;
    }
    shared.cmd_cv.notify_all();
    {
        let _g = lock_unpoisoned(&shared.done_mu);
        shared.done_cv.notify_all();
    }
    for handle in workers.drain(..) {
        let _ = handle.join();
    }
}

impl Drop for HybridVecEnvCore {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        shutdown_worker_pool(&self.shared, &mut self.workers);
    }
}

pub(crate) const PLAY_FEAT_ROW: usize = K_PLAY * PLAY_CAND_FEAT_DIM;
pub(crate) const DISC_FEAT_ROW: usize = K_DISC * DISC_CAND_FEAT_DIM;
pub(crate) const SUBSET_FEAT_ROW: usize = SUBSET_MAX * SUBSET_FEAT_DIM;

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_candidates_row(
    play_cands: &CombatCandidates,
    disc_cands: &DiscardCandidates,
    play_feats: &mut [f32],
    play_masks: &mut [u32],
    play_valid: &mut [u8],
    disc_feats: &mut [f32],
    disc_masks: &mut [u32],
    disc_valid: &mut [u8],
) {
    play_feats.fill(0.0);
    play_masks.fill(0);
    play_valid.fill(0);
    disc_feats.fill(0.0);
    disc_masks.fill(0);
    disc_valid.fill(0);
    for k in 0..K_PLAY {
        let cand = &play_cands.play[k];
        if cand.valid && cand.mask != 0 {
            play_masks[k] = cand.mask;
            play_valid[k] = 1;
            play_feats[k * PLAY_CAND_FEAT_DIM..(k + 1) * PLAY_CAND_FEAT_DIM]
                .copy_from_slice(&cand.feats);
        }
    }
    for k in 0..K_DISC {
        let cand = &disc_cands.disc[k];
        if cand.valid && cand.mask != 0 {
            disc_masks[k] = cand.mask;
            disc_valid[k] = 1;
            disc_feats[k * DISC_CAND_FEAT_DIM..(k + 1) * DISC_CAND_FEAT_DIM]
                .copy_from_slice(&cand.feats);
        }
    }
}

/// Write one env's play/discard subset slots into fixed-size row slices.
/// Uses `prev_pc` / `prev_dc` (initialized to `SUBSET_MAX` on first use or buffer change)
/// so reused buffers skip zeroing slots that are already zero.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_subsets_row_tail(
    play_items: &[PlaySubset],
    disc_items: &[DiscardSubset],
    play_masks: &mut [u16],
    play_feats: &mut [f32],
    play_count: &mut i32,
    disc_masks: &mut [u16],
    disc_feats: &mut [f32],
    disc_count: &mut i32,
    prev_pc: usize,
    prev_dc: usize,
) -> (usize, usize) {
    let pc = play_items.len().min(SUBSET_MAX);
    for (k, item) in play_items.iter().take(pc).enumerate() {
        play_masks[k] = item.mask;
        play_feats[k * SUBSET_FEAT_DIM..(k + 1) * SUBSET_FEAT_DIM].copy_from_slice(&item.feats);
    }
    if pc < prev_pc {
        let end_m = prev_pc.min(SUBSET_MAX);
        play_masks[pc..end_m].fill(0);
        play_feats[pc * SUBSET_FEAT_DIM..end_m * SUBSET_FEAT_DIM].fill(0.0);
    }
    *play_count = pc as i32;
    let dc = disc_items.len().min(SUBSET_MAX);
    for (k, item) in disc_items.iter().take(dc).enumerate() {
        disc_masks[k] = item.mask;
        disc_feats[k * SUBSET_FEAT_DIM..(k + 1) * SUBSET_FEAT_DIM].copy_from_slice(&item.feats);
    }
    if dc < prev_dc {
        let end_m = prev_dc.min(SUBSET_MAX);
        disc_masks[dc..end_m].fill(0);
        disc_feats[dc * SUBSET_FEAT_DIM..end_m * SUBSET_FEAT_DIM].fill(0.0);
    }
    *disc_count = dc as i32;
    (pc, dc)
}

/// Write one env's play/discard subset slots into fixed-size row slices (full tail zeroing).
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_subsets_row(
    play_items: &[PlaySubset],
    disc_items: &[DiscardSubset],
    play_masks: &mut [u16],
    play_feats: &mut [f32],
    play_count: &mut i32,
    disc_masks: &mut [u16],
    disc_feats: &mut [f32],
    disc_count: &mut i32,
) {
    let _ = write_subsets_row_tail(
        play_items, disc_items, play_masks, play_feats, play_count, disc_masks, disc_feats,
        disc_count, SUBSET_MAX, SUBSET_MAX,
    );
}

#[inline]
unsafe fn write_token_row(env: &HybridEnvCore, token: TokenPtrs, i: usize) {
    if !token.enabled() {
        return;
    }
    let g_dim = token.version.global_dim();
    let grp_dim = token.version.group_flat_dim();
    unsafe {
        let g_dst =
            std::slice::from_raw_parts_mut((token.global_ptr as *mut f32).add(i * g_dim), g_dim);
        let grp_dst =
            std::slice::from_raw_parts_mut((token.group_ptr as *mut f32).add(i * grp_dim), grp_dim);
        let cat_dst = std::slice::from_raw_parts_mut(
            (token.cat_ptr as *mut i64).add(i * TOKEN_CAT_STRIDE),
            TOKEN_CAT_STRIDE,
        );
        let pad_dst = std::slice::from_raw_parts_mut(
            (token.pad_ptr as *mut u8).add(i * TOKEN_SEQ_LEN),
            TOKEN_SEQ_LEN,
        );
        env.write_token_into(g_dst, grp_dst, cat_dst, pad_dst);
    }
}

#[inline]
unsafe fn write_priv_row(env: &HybridEnvCore, privileged: PrivilegedPtrs, i: usize) {
    if !privileged.enabled() {
        return;
    }
    unsafe {
        let priv_dst = std::slice::from_raw_parts_mut(
            (privileged.privileged_ptr as *mut f32).add(i * PRIV_DIM),
            PRIV_DIM,
        );
        env.write_priv_into(priv_dst);
    }
}

#[inline]
unsafe fn write_physics_summary_row(env: &HybridEnvCore, summary: PhysicsSummaryPtrs, i: usize) {
    if !summary.enabled() {
        return;
    }
    unsafe {
        let dst = std::slice::from_raw_parts_mut(
            (summary.summary_ptr as *mut f32).add(i * PHYSICS_SUMMARY_DIM),
            PHYSICS_SUMMARY_DIM,
        );
        env.write_physics_summary_into(dst);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn write_pointer_mask_row(
    env: &HybridEnvCore,
    i: usize,
    action_type_mask_ptr: usize,
    entity_mask_ptr: usize,
    card_active_ptr: usize,
    card_min_ptr: usize,
    card_max_ptr: usize,
    card_allowed_ptr: usize,
    card_forced_ptr: usize,
) {
    let pm = env.pointer_mask();
    let c = POINTER_NUM_CARD_ENTITIES;
    unsafe {
        *(action_type_mask_ptr as *mut u32).add(i) = pm.action_type_mask;
        std::slice::from_raw_parts_mut(
            (entity_mask_ptr as *mut u64).add(i * NUM_POINTER_ACTION_TYPES),
            NUM_POINTER_ACTION_TYPES,
        )
        .copy_from_slice(&pm.entity_mask);
        std::slice::from_raw_parts_mut((card_active_ptr as *mut u8).add(i * c), c)
            .copy_from_slice(&pm.card_active);
        std::slice::from_raw_parts_mut((card_min_ptr as *mut u8).add(i * c), c)
            .copy_from_slice(&pm.card_min);
        std::slice::from_raw_parts_mut((card_max_ptr as *mut u8).add(i * c), c)
            .copy_from_slice(&pm.card_max);
        std::slice::from_raw_parts_mut((card_allowed_ptr as *mut u32).add(i * c), c)
            .copy_from_slice(&pm.card_allowed_mask);
        std::slice::from_raw_parts_mut((card_forced_ptr as *mut u32).add(i * c), c)
            .copy_from_slice(&pm.card_forced_mask);
    }
}

fn format_panic_payload(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

const MAX_PANIC_RECOVERY_ATTEMPTS: u64 = 8;

/// Panic-proof reset wrapper for `HybridEnvCore::reset_inner(None, compute_obs_v4)`.
///
/// Returns `Ok(true)` if an upstream panic occurred and the env recovered cleanly via a
/// fresh non-FDR seed retry, `Ok(false)` on normal reset, or `Err(...)` if all retries fail.
pub(super) fn reset_env_guarded(
    env: &mut HybridEnvCore,
    compute_obs_v4: bool,
) -> Result<bool, String> {
    reset_env_guarded_with(env, compute_obs_v4, |e, seed| {
        e.reset_inner(seed, compute_obs_v4)
    })
}

pub(super) fn reset_env_guarded_with<F>(
    env: &mut HybridEnvCore,
    _compute_obs_v4: bool,
    mut reset_fn: F,
) -> Result<bool, String>
where
    F: FnMut(&mut HybridEnvCore, Option<u64>) -> Result<(), String>,
{
    let queued_before = !lock_unpoisoned(&env.reset_queue).is_empty();
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| reset_fn(env, None))) {
        Ok(Ok(())) => return Ok(false),
        Ok(Err(e)) => {
            if queued_before {
                return Err(e);
            }
            eprintln!("[balatro-vec-pool] reset error (retrying fresh seed): {e}");
        }
        Err(payload) => {
            let msg = format_panic_payload(payload.as_ref());
            eprintln!("[balatro-vec-pool] caught upstream env reset panic: {msg}");
            if queued_before {
                env.clear_state_for_panic_recovery();
                return Err(format!("reset panic: {msg}"));
            }
        }
    }
    env.clear_state_for_panic_recovery();
    let mut last_err: Option<String> = None;
    for attempt in 1..=MAX_PANIC_RECOVERY_ATTEMPTS {
        let fresh_seed = (env.episode_counter as u64)
            .wrapping_add(0x9E37_79B9)
            .wrapping_add(attempt);
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            reset_fn(env, Some(fresh_seed))
        })) {
            Ok(Ok(())) => return Ok(true),
            Ok(Err(e)) => {
                last_err = Some(e);
            }
            Err(reset_payload) => {
                let rmsg = format_panic_payload(reset_payload.as_ref());
                eprintln!(
                    "[balatro-vec-pool] caught panic during fresh reset retry {attempt}: {rmsg}"
                );
                last_err = Some(format!("reset panic: {rmsg}"));
            }
        }
        env.clear_state_for_panic_recovery();
    }
    Err(last_err.unwrap_or_else(|| "panic recovery reset failed".to_string()))
}

pub(super) fn step_env_guarded<F>(env: &mut HybridEnvCore, f: F) -> Result<StepOutcome, String>
where
    F: FnOnce(&mut HybridEnvCore) -> Result<StepOutcome, String>,
{
    // Capture the in-flight episode metadata before the fallible step so panic recovery
    // reports the aborted episode (not the auto-reset successor). This keeps Python
    // outcome labels and PLR active-task bookkeeping in sync.
    env.panic_seed_buf.clear();
    env.panic_seed_buf.push_str(&env.current_run_seed);
    let ended_stake = env.current_stake;
    let ended_ante = env.snapshot.ante;
    let ended_dollars = env.snapshot.dollars;
    let ended_blinds = env.blinds_beaten;
    let ended_steps = env.steps;

    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(env))) {
        Ok(res) => res,
        Err(payload) => {
            let ended_seed = env.panic_seed_buf.clone();
            let msg = format_panic_payload(payload.as_ref());
            eprintln!("[balatro-vec-pool] caught upstream env panic (resetting env): {msg}");
            let queued_before = !lock_unpoisoned(&env.reset_queue).is_empty();
            let mut last_err: Option<String> = None;
            let mut recovered = false;
            for attempt in 0..MAX_PANIC_RECOVERY_ATTEMPTS {
                // Always clear partially mutated state before any recovery reset (including
                // attempt 0, which used to retry reset on the corrupted game/caches).
                env.clear_state_for_panic_recovery();
                let reset_result = if attempt == 0 || queued_before {
                    // Normal auto-reset path: consumes a pending PLR/FDR reset task (or
                    // advances the deterministic seed stream) exactly like `step()` does.
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| env.reset(None)))
                } else {
                    let fresh_seed = (env.episode_counter as u64)
                        .wrapping_add(0x9E37_79B9)
                        .wrapping_add(attempt);
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        env.reset(Some(fresh_seed))
                    }))
                };
                match reset_result {
                    Ok(Ok(())) => {
                        recovered = true;
                        break;
                    }
                    Ok(Err(e)) => {
                        last_err = Some(e);
                    }
                    Err(reset_payload) => {
                        let rmsg = format_panic_payload(reset_payload.as_ref());
                        eprintln!(
                            "[balatro-vec-pool] caught panic during fresh reset attempt {attempt}: {rmsg}"
                        );
                        last_err = Some(format!("reset panic: {rmsg}"));
                    }
                }
                if queued_before {
                    // Preserve the queued PLR task (reset_queue only commits the pop after a
                    // successful reset) and surface the error instead of stealing/desyncing
                    // active IDs by retrying with a different task.
                    break;
                }
            }
            if !recovered {
                return Err(last_err.unwrap_or_else(|| "panic recovery reset failed".to_string()));
            }
            Ok(StepOutcome {
                reward: 0.0,
                done: false,
                truncated: true,
                ante: ended_ante,
                dollars: ended_dollars,
                blinds_beaten: ended_blinds,
                steps: ended_steps,
                episode_seed: Some(ended_seed),
                episode_stake: ended_stake,
                upstream_panic_reset: true,
                ..StepOutcome::default()
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_range(
    arena: &EnvArena,
    start: usize,
    end: usize,
    num_macro_actions: usize,
    cmd: WorkerCommand,
    disc_buf: &mut Vec<DiscardSubset>,
    disc_scratch: &mut crate::discard_subsets::DiscardScratch,
    reset_panics: Option<&AtomicU64>,
) -> Result<(), String> {
    let end = end.min(arena.len());
    // SAFETY: Caller guarantees exclusive claim to indices `start..end` in the current epoch,
    // and caller-owned output buffers are valid and disjoint across rows `0..n_envs`.
    unsafe {
        match cmd {
            WorkerCommand::Reset {
                obs_ptr,
                mask_ptr,
                token,
                privileged,
                summary,
                ..
            } => {
                let compute_obs_v4 = obs_ptr != 0 && mask_ptr != 0;
                for i in start..end {
                    let env = arena.env_mut(i);
                    let panicked = reset_env_guarded(env, compute_obs_v4)?;
                    if panicked && let Some(counter) = reset_panics {
                        counter.fetch_add(1, Ordering::Relaxed);
                    }
                    let obs_dst = std::slice::from_raw_parts_mut(
                        (obs_ptr as *mut f32).add(i * HYBRID_OBS_DIM),
                        HYBRID_OBS_DIM,
                    );
                    let mask_dst = std::slice::from_raw_parts_mut(
                        (mask_ptr as *mut u8).add(i * num_macro_actions),
                        num_macro_actions,
                    );
                    env.write_into(obs_dst, mask_dst, num_macro_actions);
                    write_token_row(env, token, i);
                    write_priv_row(env, privileged, i);
                    write_physics_summary_row(env, summary, i);
                }
            }
            WorkerCommand::SolverMasks {
                play_ptr,
                discard_ptr,
                ..
            } => {
                for i in start..end {
                    let (play, discard) = arena.env_ref(i).solver_card_masks();
                    *(play_ptr as *mut u32).add(i) = play;
                    *(discard_ptr as *mut u32).add(i) = discard;
                }
            }
            WorkerCommand::Candidates {
                play_feats_ptr,
                play_masks_ptr,
                play_valid_ptr,
                disc_feats_ptr,
                disc_masks_ptr,
                disc_valid_ptr,
                ..
            } => {
                for i in start..end {
                    let (play_cands, disc_cands) = arena.env_ref(i).combat_candidates();
                    write_candidates_row(
                        &play_cands,
                        &disc_cands,
                        std::slice::from_raw_parts_mut(
                            (play_feats_ptr as *mut f32).add(i * PLAY_FEAT_ROW),
                            PLAY_FEAT_ROW,
                        ),
                        std::slice::from_raw_parts_mut(
                            (play_masks_ptr as *mut u32).add(i * K_PLAY),
                            K_PLAY,
                        ),
                        std::slice::from_raw_parts_mut(
                            (play_valid_ptr as *mut u8).add(i * K_PLAY),
                            K_PLAY,
                        ),
                        std::slice::from_raw_parts_mut(
                            (disc_feats_ptr as *mut f32).add(i * DISC_FEAT_ROW),
                            DISC_FEAT_ROW,
                        ),
                        std::slice::from_raw_parts_mut(
                            (disc_masks_ptr as *mut u32).add(i * K_DISC),
                            K_DISC,
                        ),
                        std::slice::from_raw_parts_mut(
                            (disc_valid_ptr as *mut u8).add(i * K_DISC),
                            K_DISC,
                        ),
                    );
                }
            }
            WorkerCommand::Subsets {
                play_masks_ptr,
                play_feats_ptr,
                play_count_ptr,
                disc_masks_ptr,
                disc_feats_ptr,
                disc_count_ptr,
                ..
            } => {
                for i in start..end {
                    let env = arena.env_ref(i);
                    env.discard_subsets_into_scratch(disc_scratch, disc_buf);
                    write_subsets_row(
                        env.play_subsets(),
                        disc_buf,
                        std::slice::from_raw_parts_mut(
                            (play_masks_ptr as *mut u16).add(i * SUBSET_MAX),
                            SUBSET_MAX,
                        ),
                        std::slice::from_raw_parts_mut(
                            (play_feats_ptr as *mut f32).add(i * SUBSET_FEAT_ROW),
                            SUBSET_FEAT_ROW,
                        ),
                        &mut *(play_count_ptr as *mut i32).add(i),
                        std::slice::from_raw_parts_mut(
                            (disc_masks_ptr as *mut u16).add(i * SUBSET_MAX),
                            SUBSET_MAX,
                        ),
                        std::slice::from_raw_parts_mut(
                            (disc_feats_ptr as *mut f32).add(i * SUBSET_FEAT_ROW),
                            SUBSET_FEAT_ROW,
                        ),
                        &mut *(disc_count_ptr as *mut i32).add(i),
                    );
                }
            }
            WorkerCommand::PointerMasks {
                action_type_mask_ptr,
                entity_mask_ptr,
                card_active_ptr,
                card_min_ptr,
                card_max_ptr,
                card_allowed_ptr,
                card_forced_ptr,
                ..
            } => {
                for i in start..end {
                    write_pointer_mask_row(
                        arena.env_ref(i),
                        i,
                        action_type_mask_ptr,
                        entity_mask_ptr,
                        card_active_ptr,
                        card_min_ptr,
                        card_max_ptr,
                        card_allowed_ptr,
                        card_forced_ptr,
                    );
                }
            }
            WorkerCommand::Step {
                actions_ptr,
                card_masks_ptr,
                obs_ptr,
                mask_ptr,
                outcomes_ptr,
                token,
                privileged,
                summary,
                ..
            } => {
                for i in start..end {
                    let env = arena.env_mut(i);
                    let act = *(actions_ptr as *const usize).add(i);
                    let out = step_env_guarded(env, |e| {
                        if card_masks_ptr != 0 {
                            let cm = *(card_masks_ptr as *const u32).add(i);
                            e.step_with_card_mask(act, cm, true)
                        } else {
                            e.step(act, true)
                        }
                    })?;
                    *(outcomes_ptr as *mut StepOutcome).add(i) = out;
                    let obs_dst = std::slice::from_raw_parts_mut(
                        (obs_ptr as *mut f32).add(i * HYBRID_OBS_DIM),
                        HYBRID_OBS_DIM,
                    );
                    let mask_dst = std::slice::from_raw_parts_mut(
                        (mask_ptr as *mut u8).add(i * num_macro_actions),
                        num_macro_actions,
                    );
                    env.write_into(obs_dst, mask_dst, num_macro_actions);
                    write_token_row(env, token, i);
                    write_priv_row(env, privileged, i);
                    write_physics_summary_row(env, summary, i);
                }
            }
            WorkerCommand::StepPointer {
                action_types_ptr,
                entity_slots_ptr,
                card_masks_ptr,
                target_masks_ptr,
                obs_ptr,
                mask_ptr,
                outcomes_ptr,
                token,
                privileged,
                summary,
                ..
            } => {
                for i in start..end {
                    let env = arena.env_mut(i);
                    let action_type = *(action_types_ptr as *const u8).add(i) as usize;
                    let entity_slot = *(entity_slots_ptr as *const u8).add(i) as usize;
                    let card_mask = *(card_masks_ptr as *const u32).add(i);
                    let target_mask = *(target_masks_ptr as *const u32).add(i);
                    let out = step_env_guarded(env, |e| {
                        e.step_pointer(action_type, entity_slot, card_mask, target_mask, true)
                    })?;
                    *(outcomes_ptr as *mut StepOutcome).add(i) = out;
                    let obs_dst = std::slice::from_raw_parts_mut(
                        (obs_ptr as *mut f32).add(i * HYBRID_OBS_DIM),
                        HYBRID_OBS_DIM,
                    );
                    let mask_dst = std::slice::from_raw_parts_mut(
                        (mask_ptr as *mut u8).add(i * num_macro_actions),
                        num_macro_actions,
                    );
                    env.write_into(obs_dst, mask_dst, num_macro_actions);
                    write_token_row(env, token, i);
                    write_priv_row(env, privileged, i);
                    write_physics_summary_row(env, summary, i);
                }
            }
            WorkerCommand::StepPointerFull {
                action_types_ptr,
                entity_slots_ptr,
                card_masks_ptr,
                target_masks_ptr,
                obs_ptr,
                mask_ptr,
                outcomes_ptr,
                token,
                privileged,
                summary,
                play_masks_ptr,
                play_feats_ptr,
                play_count_ptr,
                disc_masks_ptr,
                disc_feats_ptr,
                disc_count_ptr,
                action_type_mask_ptr,
                entity_mask_ptr,
                card_active_ptr,
                card_min_ptr,
                card_max_ptr,
                card_allowed_ptr,
                card_forced_ptr,
                ..
            } => {
                let compute_obs_v4 = obs_ptr != 0 && mask_ptr != 0;
                let compute_privileged = privileged.enabled();
                for i in start..end {
                    let env = arena.env_mut(i);
                    let action_type = *(action_types_ptr as *const u8).add(i) as usize;
                    let entity_slot = *(entity_slots_ptr as *const u8).add(i) as usize;
                    let card_mask = *(card_masks_ptr as *const u32).add(i);
                    let target_mask = *(target_masks_ptr as *const u32).add(i);
                    let out = step_env_guarded(env, |e| {
                        e.step_pointer_with_obs_and_priv(
                            action_type,
                            entity_slot,
                            card_mask,
                            target_mask,
                            true,
                            compute_obs_v4,
                            compute_privileged,
                        )
                    })?;
                    *(outcomes_ptr as *mut StepOutcome).add(i) = out;
                    if compute_obs_v4 {
                        let obs_dst = std::slice::from_raw_parts_mut(
                            (obs_ptr as *mut f32).add(i * HYBRID_OBS_DIM),
                            HYBRID_OBS_DIM,
                        );
                        let mask_dst = std::slice::from_raw_parts_mut(
                            (mask_ptr as *mut u8).add(i * num_macro_actions),
                            num_macro_actions,
                        );
                        env.write_into(obs_dst, mask_dst, num_macro_actions);
                    }
                    write_token_row(env, token, i);
                    write_priv_row(env, privileged, i);
                    write_physics_summary_row(env, summary, i);
                    env.discard_subsets_into_scratch(disc_scratch, disc_buf);
                    let (prev_pc, prev_dc) =
                        if env.prev_subset_ptrs == (play_masks_ptr, disc_masks_ptr) {
                            (env.prev_play_count, env.prev_disc_count)
                        } else {
                            (SUBSET_MAX, SUBSET_MAX)
                        };
                    let (new_pc, new_dc) = write_subsets_row_tail(
                        env.play_subsets(),
                        disc_buf,
                        std::slice::from_raw_parts_mut(
                            (play_masks_ptr as *mut u16).add(i * SUBSET_MAX),
                            SUBSET_MAX,
                        ),
                        std::slice::from_raw_parts_mut(
                            (play_feats_ptr as *mut f32).add(i * SUBSET_FEAT_ROW),
                            SUBSET_FEAT_ROW,
                        ),
                        &mut *(play_count_ptr as *mut i32).add(i),
                        std::slice::from_raw_parts_mut(
                            (disc_masks_ptr as *mut u16).add(i * SUBSET_MAX),
                            SUBSET_MAX,
                        ),
                        std::slice::from_raw_parts_mut(
                            (disc_feats_ptr as *mut f32).add(i * SUBSET_FEAT_ROW),
                            SUBSET_FEAT_ROW,
                        ),
                        &mut *(disc_count_ptr as *mut i32).add(i),
                        prev_pc,
                        prev_dc,
                    );
                    env.prev_subset_ptrs = (play_masks_ptr, disc_masks_ptr);
                    env.prev_play_count = new_pc;
                    env.prev_disc_count = new_dc;
                    write_pointer_mask_row(
                        env,
                        i,
                        action_type_mask_ptr,
                        entity_mask_ptr,
                        card_active_ptr,
                        card_min_ptr,
                        card_max_ptr,
                        card_allowed_ptr,
                        card_forced_ptr,
                    );
                }
            }
            WorkerCommand::Shutdown => {}
        }
    }
    Ok(())
}

#[inline]
fn steal_loop(
    shared: &PoolShared,
    cmd: WorkerCommand,
    disc_buf: &mut Vec<DiscardSubset>,
    disc_scratch: &mut crate::discard_subsets::DiscardScratch,
) -> Result<(), String> {
    let n = shared.n_envs;
    let base_chunk = shared.steal_chunk.max(1);
    let active_threads = shared.n_bg + 1;
    let tail_threshold = active_threads.saturating_mul(2);
    loop {
        if shared.shutting_down.load(Ordering::Acquire) {
            break;
        }
        let (start, end) = {
            let mut cur = shared.next_idx.0.load(Ordering::Relaxed);
            loop {
                if cur >= n {
                    return Ok(());
                }
                let remaining = n - cur;
                let chunk = if remaining > tail_threshold {
                    base_chunk
                } else {
                    1
                };
                let next = (cur + chunk).min(n);
                match shared.next_idx.0.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break (cur, next),
                    Err(actual) => cur = actual,
                }
            }
        };
        execute_range(
            &shared.arena,
            start,
            end,
            shared.num_macro_actions,
            cmd,
            disc_buf,
            disc_scratch,
            Some(&shared.upstream_panic_resets_atomic.0),
        )?;
    }
    Ok(())
}

struct DoneGuard<'a> {
    shared: &'a PoolShared,
}

impl Drop for DoneGuard<'_> {
    fn drop(&mut self) {
        let prev = self.shared.done_count.0.fetch_add(1, Ordering::AcqRel);
        if prev + 1 >= self.shared.n_bg {
            let _g = lock_unpoisoned(&self.shared.done_mu);
            self.shared.done_cv.notify_all();
        }
    }
}

fn worker_loop(shared: Arc<PoolShared>) {
    let mut last_epoch = 0u64;
    let mut disc_buf: Vec<DiscardSubset> = Vec::new();
    let mut disc_scratch = crate::discard_subsets::DiscardScratch::default();

    loop {
        let cmd = {
            let mut guard = lock_unpoisoned(&shared.cmd_state);
            loop {
                if shared.shutting_down.load(Ordering::Acquire) {
                    return;
                }
                match *guard {
                    WorkerCommand::Shutdown => return,
                    WorkerCommand::Reset { epoch, .. }
                    | WorkerCommand::Step { epoch, .. }
                    | WorkerCommand::StepPointer { epoch, .. }
                    | WorkerCommand::StepPointerFull { epoch, .. }
                    | WorkerCommand::PointerMasks { epoch, .. }
                    | WorkerCommand::SolverMasks { epoch, .. }
                    | WorkerCommand::Candidates { epoch, .. }
                    | WorkerCommand::Subsets { epoch, .. } => {
                        if epoch > last_epoch {
                            last_epoch = epoch;
                            break *guard;
                        }
                    }
                }
                guard = wait_unpoisoned(&shared.cmd_cv, guard);
            }
        };

        let _done_guard = DoneGuard { shared: &shared };
        let res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            steal_loop(&shared, cmd, &mut disc_buf, &mut disc_scratch)
        })) {
            Ok(inner) => inner,
            Err(payload) => Err(format!(
                "worker panic: {}",
                format_panic_payload(payload.as_ref())
            )),
        };
        if let Err(err) = res {
            let mut err_guard = lock_unpoisoned(&shared.done_err);
            if err_guard.is_none() {
                *err_guard = Some(err);
            }
        }
    }
}

#[inline]
pub(super) fn wait_pool_barrier(shared: &PoolShared, n_bg: usize) -> Result<(), String> {
    for _ in 0..200 {
        if shared.done_count.0.load(Ordering::Acquire) >= n_bg
            || shared.shutting_down.load(Ordering::Acquire)
        {
            break;
        }
        std::hint::spin_loop();
    }
    if shared.done_count.0.load(Ordering::Acquire) < n_bg
        && !shared.shutting_down.load(Ordering::Acquire)
    {
        let mut guard = lock_unpoisoned(&shared.done_mu);
        while shared.done_count.0.load(Ordering::Acquire) < n_bg
            && !shared.shutting_down.load(Ordering::Acquire)
        {
            guard = wait_unpoisoned(&shared.done_cv, guard);
        }
    }
    if let Some(err) = lock_unpoisoned(&shared.done_err).take() {
        return Err(err);
    }
    Ok(())
}
