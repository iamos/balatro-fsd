//! Persistent multi-threaded `HybridVecEnvCore` worker pool and zero-copy writers.

use super::*;

#[derive(Clone, Copy)]
pub(super) enum WorkerCommand {
    Reset {
        epoch: u64,
        obs_ptr: usize,
        mask_ptr: usize,
        token: TokenPtrs,
        privileged: PrivilegedPtrs,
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

#[repr(align(64))]
pub(super) struct CachePaddedAtomicUsize(AtomicUsize);

pub(super) struct PoolShared {
    pub(super) cmd_state: Mutex<WorkerCommand>,
    pub(super) cmd_cv: Condvar,
    pub(super) done_count: CachePaddedAtomicUsize,
    pub(super) done_err: Mutex<Option<String>>,
    pub(super) done_mu: Mutex<()>,
    pub(super) done_cv: Condvar,
    pub(super) n_bg: usize,
    pub(super) shutting_down: AtomicBool,
}

pub(super) struct WorkerSlot {
    pub(super) start_idx: usize,
    pub(super) count: usize,
    pub(super) handle: Option<JoinHandle<()>>,
}

/// Persistent worker-pool batch environment executing `n_envs` `HybridEnvCore` instances in
/// parallel across `n_threads - 1` persistent worker threads plus the calling thread.
pub(super) type ResetQueue = Arc<Mutex<VecDeque<(String, u8)>>>;

pub struct HybridVecEnvCore {
    pub(super) local_envs: Vec<HybridEnvCore>,
    pub(super) n_envs: usize,
    pub(super) num_macro_actions: usize,
    pub(super) shared: Arc<PoolShared>,
    pub(super) workers: Vec<WorkerSlot>,
    pub(super) epoch: u64,
    pub(super) token_truncation_total: [u64; TOKEN_GROUPS],
    pub(super) steering: SteeringMetrics,
    pub(super) card_mask_fallbacks: u64,
    pub(super) card_mask_attempts: u64,
    /// Shared handles to each env's training-infra reset queue (rank order).
    pub(super) reset_queues: Vec<ResetQueue>,
    pub(super) token_version: TokenVersion,
    pub(super) back: CenterId,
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
        let back = back.unwrap_or(centers::B_RED);
        let n_envs = n_envs.max(1);
        let n_threads = n_threads.max(1).min(n_envs);
        let num_macro_actions = num_macro_actions.clamp(1, NUM_MACRO_ACTIONS);

        let mut all_envs = Vec::with_capacity(n_envs);
        for rank in 0..n_envs {
            let mut env = HybridEnvCore::new_with_back(
                stake,
                stake_mixture.clone(),
                format!("{seed_prefix}W{rank}_"),
                max_steps,
                reward_mode,
                reward_config.clone(),
                hard_seeds.clone(),
                num_macro_actions,
                stop_on_win,
                optimize_order,
                token_version,
                Some(back),
            )?;
            env.hard_seed_offset = rank;
            all_envs.push(env);
        }

        let reset_queues: Vec<ResetQueue> = all_envs
            .iter()
            .map(|env| Arc::clone(&env.reset_queue))
            .collect();
        let chunk_size = n_envs.div_ceil(n_threads);
        let n_bg_expected = if n_threads > 1 {
            n_envs.saturating_sub(chunk_size).div_ceil(chunk_size)
        } else {
            0
        };
        let shared = Arc::new(PoolShared {
            cmd_state: Mutex::new(WorkerCommand::Reset {
                epoch: 0,
                obs_ptr: 0,
                mask_ptr: 0,
                token: TokenPtrs::default(),
                privileged: PrivilegedPtrs::default(),
            }),
            cmd_cv: Condvar::new(),
            done_count: CachePaddedAtomicUsize(AtomicUsize::new(0)),
            done_err: Mutex::new(None),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            n_bg: n_bg_expected,
            shutting_down: AtomicBool::new(false),
        });
        let mut iter = all_envs.into_iter();
        let local_envs: Vec<HybridEnvCore> = iter.by_ref().take(chunk_size).collect();
        let mut start_idx = local_envs.len();
        let mut workers = Vec::with_capacity(n_threads.saturating_sub(1));

        while start_idx < n_envs {
            let chunk: Vec<HybridEnvCore> = iter.by_ref().take(chunk_size).collect();
            let count = chunk.len();
            let my_start = start_idx;
            start_idx += count;

            let shared_cl = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("balatro-worker-{my_start}"))
                .spawn(move || {
                    worker_loop(chunk, my_start, num_macro_actions, shared_cl);
                })
                .map_err(|e| format!("failed to spawn worker thread: {e}"))?;
            workers.push(WorkerSlot {
                start_idx: my_start,
                count,
                handle: Some(handle),
            });
        }

        Ok(Self {
            local_envs,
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
        })
    }

    /// Append one explicit `(seed, stake)` reset request to an env's FIFO queue.
    /// Pure infrastructure for Prioritized Level Replay; no game/strategy logic.
    pub fn push_reset_seed(
        &mut self,
        env_idx: usize,
        seed: String,
        stake: u8,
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
        let mut queue = self.reset_queues[env_idx].lock().unwrap();
        queue.push_back((seed, stake));
        Ok(queue.len())
    }

    pub fn pending_reset_counts(&self) -> Vec<usize> {
        self.reset_queues
            .iter()
            .map(|q| q.lock().unwrap().len())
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

    /// Deck/back center used for every new run in this vec-env.
    pub fn deck_back(&self) -> CenterId {
        self.back
    }

    pub fn token_truncation_totals(&self) -> [u64; TOKEN_GROUPS] {
        self.token_truncation_total
    }

    pub fn steering_metrics_json(&self) -> String {
        self.steering.to_json().to_string()
    }

    pub fn card_mask_fallbacks(&self) -> u64 {
        self.card_mask_fallbacks
    }

    pub fn card_mask_attempts(&self) -> u64 {
        self.card_mask_attempts
    }

    /// Read-only solver PlayHand/Discard bitmasks for all envs (BC warm-up only).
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
        let n_bg = self.workers.len();
        debug_assert_eq!(n_bg, self.shared.n_bg);
        if n_bg > 0 {
            let play_ptr = play_out.as_mut_ptr() as usize;
            let discard_ptr = discard_out.as_mut_ptr() as usize;
            self.shared.done_count.0.store(0, Ordering::Release);
            *self.shared.done_err.lock().unwrap() = None;
            self.epoch += 1;
            {
                let mut cmd = self.shared.cmd_state.lock().unwrap();
                *cmd = WorkerCommand::SolverMasks {
                    epoch: self.epoch,
                    play_ptr,
                    discard_ptr,
                };
            }
            self.shared.cmd_cv.notify_all();
        }
        let local_n = self.local_envs.len();
        write_solver_masks_chunk(
            &self.local_envs,
            &mut play_out[..local_n],
            &mut discard_out[..local_n],
        );
        if n_bg > 0 {
            wait_pool_barrier(&self.shared, n_bg)?;
        }
        Ok(())
    }

    /// Write K_PLAY play + K_DISC discard pure-physics candidates for all envs.
    /// Rows outside `SelectingHand` are all zeros (masks/valid 0, features 0).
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
        let n_bg = self.workers.len();
        debug_assert_eq!(n_bg, self.shared.n_bg);
        if n_bg > 0 {
            self.shared.done_count.0.store(0, Ordering::Release);
            *self.shared.done_err.lock().unwrap() = None;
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
            {
                let mut guard = self.shared.cmd_state.lock().unwrap();
                *guard = cmd;
            }
            self.shared.cmd_cv.notify_all();
        }
        let local_n = self.local_envs.len();
        write_candidates_slices(
            &self.local_envs,
            0,
            &mut play_feats_out[..local_n * PLAY_FEAT_ROW],
            &mut play_masks_out[..local_n * K_PLAY],
            &mut play_valid_out[..local_n * K_PLAY],
            &mut disc_feats_out[..local_n * DISC_FEAT_ROW],
            &mut disc_masks_out[..local_n * K_DISC],
            &mut disc_valid_out[..local_n * K_DISC],
        );
        if n_bg > 0 {
            wait_pool_barrier(&self.shared, n_bg)?;
        }
        Ok(())
    }

    /// Write sorted pure-physics play/discard subsets (`SUBSET_MAX` slots per env) for all envs.
    /// Rows outside `SelectingHand` or with no legal action have count 0 and zeroed masks/feats.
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
        let n_bg = self.workers.len();
        debug_assert_eq!(n_bg, self.shared.n_bg);
        if n_bg > 0 {
            self.shared.done_count.0.store(0, Ordering::Release);
            *self.shared.done_err.lock().unwrap() = None;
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
            {
                let mut guard = self.shared.cmd_state.lock().unwrap();
                *guard = cmd;
            }
            self.shared.cmd_cv.notify_all();
        }
        let local_n = self.local_envs.len();
        write_subsets_slices(
            &self.local_envs,
            0,
            &mut play_masks_out[..local_n * SUBSET_MAX],
            &mut play_feats_out[..local_n * SUBSET_FEAT_ROW],
            &mut play_count_out[..local_n],
            &mut disc_masks_out[..local_n * SUBSET_MAX],
            &mut disc_feats_out[..local_n * SUBSET_FEAT_ROW],
            &mut disc_count_out[..local_n],
        );
        if n_bg > 0 {
            wait_pool_barrier(&self.shared, n_bg)?;
        }
        Ok(())
    }

    /// Write derived pointer-policy legality metadata for all envs (diagnostics/telemetry).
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
        let checks = [
            ("action_type_mask", action_type_mask_out.len(), n),
            (
                "entity_mask",
                entity_mask_out.len(),
                n * NUM_POINTER_ACTION_TYPES,
            ),
            (
                "card_active",
                card_active_out.len(),
                n * POINTER_NUM_CARD_ENTITIES,
            ),
            (
                "card_min",
                card_min_out.len(),
                n * POINTER_NUM_CARD_ENTITIES,
            ),
            (
                "card_max",
                card_max_out.len(),
                n * POINTER_NUM_CARD_ENTITIES,
            ),
            (
                "card_allowed",
                card_allowed_out.len(),
                n * POINTER_NUM_CARD_ENTITIES,
            ),
            (
                "card_forced",
                card_forced_out.len(),
                n * POINTER_NUM_CARD_ENTITIES,
            ),
        ];
        for (name, got, exp) in checks {
            if got != exp {
                return Err(format!(
                    "pointer mask buffer size mismatch: {name} {got} (exp {exp})"
                ));
            }
        }
        let n_bg = self.workers.len();
        debug_assert_eq!(n_bg, self.shared.n_bg);
        if n_bg > 0 {
            self.shared.done_count.0.store(0, Ordering::Release);
            *self.shared.done_err.lock().unwrap() = None;
            self.epoch += 1;
            {
                let mut cmd = self.shared.cmd_state.lock().unwrap();
                *cmd = WorkerCommand::PointerMasks {
                    epoch: self.epoch,
                    action_type_mask_ptr: action_type_mask_out.as_mut_ptr() as usize,
                    entity_mask_ptr: entity_mask_out.as_mut_ptr() as usize,
                    card_active_ptr: card_active_out.as_mut_ptr() as usize,
                    card_min_ptr: card_min_out.as_mut_ptr() as usize,
                    card_max_ptr: card_max_out.as_mut_ptr() as usize,
                    card_allowed_ptr: card_allowed_out.as_mut_ptr() as usize,
                    card_forced_ptr: card_forced_out.as_mut_ptr() as usize,
                };
            }
            self.shared.cmd_cv.notify_all();
        }
        let local_n = self.local_envs.len();
        write_pointer_masks_slices(
            &self.local_envs,
            0,
            &mut action_type_mask_out[..local_n],
            &mut entity_mask_out[..local_n * NUM_POINTER_ACTION_TYPES],
            &mut card_active_out[..local_n * POINTER_NUM_CARD_ENTITIES],
            &mut card_min_out[..local_n * POINTER_NUM_CARD_ENTITIES],
            &mut card_max_out[..local_n * POINTER_NUM_CARD_ENTITIES],
            &mut card_allowed_out[..local_n * POINTER_NUM_CARD_ENTITIES],
            &mut card_forced_out[..local_n * POINTER_NUM_CARD_ENTITIES],
        );
        if n_bg > 0 {
            wait_pool_barrier(&self.shared, n_bg)?;
        }
        Ok(())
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
        let expected_obs = n * HYBRID_OBS_DIM;
        let expected_mask = n * self.num_macro_actions;
        if obs_out.len() != expected_obs || mask_out.len() != expected_mask {
            return Err(format!(
                "buffer size mismatch: obs {} (exp {}), mask {} (exp {})",
                obs_out.len(),
                expected_obs,
                mask_out.len(),
                expected_mask
            ));
        }
        tokens.validate(n, self.token_version)?;
        privileged.validate(n)?;
        let token_ptrs = TokenPtrs::from_out(Some(&tokens), self.token_version);
        let priv_ptrs = PrivilegedPtrs::from_out(Some(&privileged));
        let mut tokens = Some(tokens);
        let mut privileged = Some(privileged);

        let mut outcomes: Vec<StepOutcome> = (0..n).map(|_| StepOutcome::default()).collect();
        let n_bg = self.workers.len();
        debug_assert_eq!(n_bg, self.shared.n_bg);
        if n_bg > 0 {
            self.shared.done_count.0.store(0, Ordering::Release);
            *self.shared.done_err.lock().unwrap() = None;
            self.epoch += 1;
            {
                let mut cmd = self.shared.cmd_state.lock().unwrap();
                *cmd = WorkerCommand::StepPointer {
                    epoch: self.epoch,
                    action_types_ptr: action_types.as_ptr() as usize,
                    entity_slots_ptr: entity_slots.as_ptr() as usize,
                    card_masks_ptr: card_masks.as_ptr() as usize,
                    target_masks_ptr: target_masks.as_ptr() as usize,
                    obs_ptr: obs_out.as_mut_ptr() as usize,
                    mask_ptr: mask_out.as_mut_ptr() as usize,
                    outcomes_ptr: outcomes.as_mut_ptr() as usize,
                    token: token_ptrs,
                    privileged: priv_ptrs,
                };
            }
            self.shared.cmd_cv.notify_all();
        }

        let local_n = self.local_envs.len();
        let local_tokens = tokens.as_mut().map(|t| TokenChunk {
            global: &mut t.global[..local_n * self.token_version.global_dim()],
            group_feats: &mut t.group_feats[..local_n * self.token_version.group_flat_dim()],
            cat_ids: &mut t.cat_ids[..local_n * TOKEN_CAT_STRIDE],
            pad_mask: &mut t.pad_mask[..local_n * TOKEN_SEQ_LEN],
            version: self.token_version,
        });
        let local_priv = privileged.as_mut().map(|p| PrivilegedChunk {
            privileged: &mut p.privileged[..local_n * PRIV_DIM],
        });
        let local_res = run_pointer_step_chunk(
            &mut self.local_envs,
            0,
            self.num_macro_actions,
            &action_types[..local_n],
            &entity_slots[..local_n],
            &card_masks[..local_n],
            &target_masks[..local_n],
            &mut obs_out[..local_n * HYBRID_OBS_DIM],
            &mut mask_out[..local_n * self.num_macro_actions],
            &mut outcomes[..local_n],
            local_tokens,
            local_priv,
        );

        if n_bg > 0 {
            wait_pool_barrier(&self.shared, n_bg)?;
        }
        local_res?;
        for out in &outcomes {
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
        }
        Ok(outcomes)
    }

    /// Fused pointer step + tokens + privileged + play/disc subsets + pointer masks
    /// in a single worker-pool barrier (skips dead 769-dim `obs`/macro `mask` copies when empty).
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
        let token_ptrs = TokenPtrs::from_out(Some(&tokens), self.token_version);
        let priv_ptrs = PrivilegedPtrs::from_out(Some(&privileged));
        let mut tokens = Some(tokens);
        let mut privileged = Some(privileged);
        let obs_ptr = obs_out.as_ref().map_or(0, |s| s.as_ptr() as usize);
        let mask_ptr = mask_out.as_ref().map_or(0, |s| s.as_ptr() as usize);

        let mut outcomes: Vec<StepOutcome> = (0..n).map(|_| StepOutcome::default()).collect();
        let n_bg = self.workers.len();
        if n_bg > 0 {
            self.shared.done_count.0.store(0, Ordering::Release);
            *self.shared.done_err.lock().unwrap() = None;
            self.epoch += 1;
            {
                let mut cmd = self.shared.cmd_state.lock().unwrap();
                *cmd = WorkerCommand::StepPointerFull {
                    epoch: self.epoch,
                    action_types_ptr: action_types.as_ptr() as usize,
                    entity_slots_ptr: entity_slots.as_ptr() as usize,
                    card_masks_ptr: card_masks.as_ptr() as usize,
                    target_masks_ptr: target_masks.as_ptr() as usize,
                    obs_ptr,
                    mask_ptr,
                    outcomes_ptr: outcomes.as_mut_ptr() as usize,
                    token: token_ptrs,
                    privileged: priv_ptrs,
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
            }
            self.shared.cmd_cv.notify_all();
        }

        let local_n = self.local_envs.len();
        let local_tokens = tokens.as_mut().map(|t| TokenChunk {
            global: &mut t.global[..local_n * self.token_version.global_dim()],
            group_feats: &mut t.group_feats[..local_n * self.token_version.group_flat_dim()],
            cat_ids: &mut t.cat_ids[..local_n * TOKEN_CAT_STRIDE],
            pad_mask: &mut t.pad_mask[..local_n * TOKEN_SEQ_LEN],
            version: self.token_version,
        });
        let local_priv = privileged.as_mut().map(|p| PrivilegedChunk {
            privileged: &mut p.privileged[..local_n * PRIV_DIM],
        });
        let obs_opt = obs_out.map(|s| &mut s[..local_n * HYBRID_OBS_DIM]);
        let mask_opt = mask_out.map(|s| &mut s[..local_n * self.num_macro_actions]);
        let local_res = run_pointer_step_full_chunk(
            &mut self.local_envs,
            self.num_macro_actions,
            &action_types[..local_n],
            &entity_slots[..local_n],
            &card_masks[..local_n],
            &target_masks[..local_n],
            obs_opt,
            mask_opt,
            &mut outcomes[..local_n],
            local_tokens,
            local_priv,
            &mut play_masks[..local_n * SUBSET_MAX],
            &mut play_feats[..local_n * SUBSET_FEAT_ROW],
            &mut play_count[..local_n],
            &mut disc_masks[..local_n * SUBSET_MAX],
            &mut disc_feats[..local_n * SUBSET_FEAT_ROW],
            &mut disc_count[..local_n],
            &mut action_type_mask_out[..local_n],
            &mut entity_mask_out[..local_n * NUM_POINTER_ACTION_TYPES],
            &mut card_active_out[..local_n * c],
            &mut card_min_out[..local_n * c],
            &mut card_max_out[..local_n * c],
            &mut card_allowed_out[..local_n * c],
            &mut card_forced_out[..local_n * c],
        );
        if n_bg > 0 {
            wait_pool_barrier(&self.shared, n_bg)?;
        }
        local_res?;
        for out in &outcomes {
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
        }
        Ok(outcomes)
    }

    pub fn reset_all_into(
        &mut self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
    ) -> Result<(), String> {
        self.reset_all_internal(obs_out, mask_out, None, None)
    }

    pub fn reset_all_with_tokens_into(
        &mut self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: TokenBatchOut<'_>,
    ) -> Result<(), String> {
        self.reset_all_internal(obs_out, mask_out, Some(tokens), None)
    }

    pub fn reset_all_with_priv_into(
        &mut self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        privileged: PrivilegedBatchOut<'_>,
    ) -> Result<(), String> {
        self.reset_all_internal(obs_out, mask_out, None, Some(privileged))
    }

    pub fn reset_all_with_tokens_and_priv_into(
        &mut self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        tokens: TokenBatchOut<'_>,
        privileged: PrivilegedBatchOut<'_>,
    ) -> Result<(), String> {
        self.reset_all_internal(obs_out, mask_out, Some(tokens), Some(privileged))
    }

    pub(super) fn reset_all_internal(
        &mut self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        mut tokens: Option<TokenBatchOut<'_>>,
        mut privileged: Option<PrivilegedBatchOut<'_>>,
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
        let token_ptrs = TokenPtrs::from_out(tokens.as_ref(), self.token_version);
        let priv_ptrs = PrivilegedPtrs::from_out(privileged.as_ref());

        let obs_ptr = obs_out.as_mut_ptr() as usize;
        let mask_ptr = mask_out.as_mut_ptr() as usize;

        let n_bg = self.workers.len();
        debug_assert_eq!(n_bg, self.shared.n_bg);
        if n_bg > 0 {
            self.shared.done_count.0.store(0, Ordering::Release);
            *self.shared.done_err.lock().unwrap() = None;
            self.epoch += 1;
            {
                let mut cmd = self.shared.cmd_state.lock().unwrap();
                *cmd = WorkerCommand::Reset {
                    epoch: self.epoch,
                    obs_ptr,
                    mask_ptr,
                    token: token_ptrs,
                    privileged: priv_ptrs,
                };
            }
            self.shared.cmd_cv.notify_all();
        }

        let local_n = self.local_envs.len();
        let local_tokens = tokens.as_mut().map(|t| TokenChunk {
            global: &mut t.global[..local_n * self.token_version.global_dim()],
            group_feats: &mut t.group_feats[..local_n * self.token_version.group_flat_dim()],
            cat_ids: &mut t.cat_ids[..local_n * TOKEN_CAT_STRIDE],
            pad_mask: &mut t.pad_mask[..local_n * TOKEN_SEQ_LEN],
            version: self.token_version,
        });
        let local_priv = privileged.as_mut().map(|p| PrivilegedChunk {
            privileged: &mut p.privileged[..local_n * PRIV_DIM],
        });
        // Calling thread executes chunk 0 while background workers run their chunks.
        let local_res = run_reset_chunk(
            &mut self.local_envs,
            0,
            self.num_macro_actions,
            &mut obs_out[..local_n * HYBRID_OBS_DIM],
            &mut mask_out[..local_n * self.num_macro_actions],
            local_tokens,
            local_priv,
        );

        if n_bg > 0 {
            wait_pool_barrier(&self.shared, n_bg)?;
        }
        local_res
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
        mut tokens: Option<TokenBatchOut<'_>>,
        mut privileged: Option<PrivilegedBatchOut<'_>>,
    ) -> Result<Vec<StepOutcome>, String> {
        if actions.len() != self.n_envs {
            return Err(format!(
                "expected {} actions, got {}",
                self.n_envs,
                actions.len()
            ));
        }
        if let Some(cm) = card_masks
            && cm.len() != self.n_envs
        {
            return Err(format!(
                "expected {} card masks, got {}",
                self.n_envs,
                cm.len()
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

        let n_bg = self.workers.len();
        debug_assert_eq!(n_bg, self.shared.n_bg);
        if n_bg > 0 {
            let actions_ptr = actions.as_ptr() as usize;
            let card_masks_ptr = card_masks.map_or(0, |cm| cm.as_ptr() as usize);
            let obs_ptr = obs_out.as_mut_ptr() as usize;
            let mask_ptr = mask_out.as_mut_ptr() as usize;
            let outcomes_ptr = outcomes.as_mut_ptr() as usize;

            self.shared.done_count.0.store(0, Ordering::Release);
            *self.shared.done_err.lock().unwrap() = None;
            self.epoch += 1;
            {
                let mut cmd = self.shared.cmd_state.lock().unwrap();
                *cmd = WorkerCommand::Step {
                    epoch: self.epoch,
                    actions_ptr,
                    card_masks_ptr,
                    obs_ptr,
                    mask_ptr,
                    outcomes_ptr,
                    token: token_ptrs,
                    privileged: priv_ptrs,
                };
            }
            self.shared.cmd_cv.notify_all();
        }

        let local_n = self.local_envs.len();
        let local_tokens = tokens.as_mut().map(|t| TokenChunk {
            global: &mut t.global[..local_n * self.token_version.global_dim()],
            group_feats: &mut t.group_feats[..local_n * self.token_version.group_flat_dim()],
            cat_ids: &mut t.cat_ids[..local_n * TOKEN_CAT_STRIDE],
            pad_mask: &mut t.pad_mask[..local_n * TOKEN_SEQ_LEN],
            version: self.token_version,
        });
        let local_priv = privileged.as_mut().map(|p| PrivilegedChunk {
            privileged: &mut p.privileged[..local_n * PRIV_DIM],
        });
        let local_cards = card_masks.map(|cm| &cm[..local_n]);
        let local_res = run_step_chunk(
            &mut self.local_envs,
            0,
            self.num_macro_actions,
            &actions[..local_n],
            local_cards,
            &mut obs_out[..local_n * HYBRID_OBS_DIM],
            &mut mask_out[..local_n * self.num_macro_actions],
            &mut outcomes[..local_n],
            local_tokens,
            local_priv,
        );

        if n_bg > 0 {
            wait_pool_barrier(&self.shared, n_bg)?;
        }
        local_res?;
        for out in &outcomes {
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
        }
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

impl Drop for HybridVecEnvCore {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        self.shared.shutting_down.store(true, Ordering::Release);
        {
            let mut cmd = self.shared.cmd_state.lock().unwrap();
            *cmd = WorkerCommand::Shutdown;
        }
        self.shared.cmd_cv.notify_all();
        for slot in &mut self.workers {
            let _ = slot.start_idx + slot.count;
            if let Some(handle) = slot.handle.take() {
                let _ = handle.join();
            }
        }
    }
}

pub(super) fn run_reset_chunk(
    envs: &mut [HybridEnvCore],
    start_idx: usize,
    num_macro_actions: usize,
    obs_slice: &mut [f32],
    mask_slice: &mut [u8],
    mut token_chunk: Option<TokenChunk<'_>>,
    mut priv_chunk: Option<PrivilegedChunk<'_>>,
) -> Result<(), String> {
    let _ = start_idx;
    for (i, env) in envs.iter_mut().enumerate() {
        env.reset(None)?;
        let obs_dst = &mut obs_slice[i * HYBRID_OBS_DIM..(i + 1) * HYBRID_OBS_DIM];
        let mask_dst = &mut mask_slice[i * num_macro_actions..(i + 1) * num_macro_actions];
        env.write_into(obs_dst, mask_dst, num_macro_actions);
        if let Some(ref mut t) = token_chunk {
            let g_dim = t.version.global_dim();
            let grp_dim = t.version.group_flat_dim();
            let g_dst = &mut t.global[i * g_dim..(i + 1) * g_dim];
            let grp_dst = &mut t.group_feats[i * grp_dim..(i + 1) * grp_dim];
            let cat_dst = &mut t.cat_ids[i * TOKEN_CAT_STRIDE..(i + 1) * TOKEN_CAT_STRIDE];
            let pad_dst = &mut t.pad_mask[i * TOKEN_SEQ_LEN..(i + 1) * TOKEN_SEQ_LEN];
            env.write_token_into(g_dst, grp_dst, cat_dst, pad_dst);
        }
        if let Some(ref mut p) = priv_chunk {
            let priv_dst = &mut p.privileged[i * PRIV_DIM..(i + 1) * PRIV_DIM];
            env.write_priv_into(priv_dst);
        }
    }
    Ok(())
}

pub(super) fn write_solver_masks_chunk(
    envs: &[HybridEnvCore],
    play_slice: &mut [u32],
    discard_slice: &mut [u32],
) {
    for (i, env) in envs.iter().enumerate() {
        let (play, discard) = env.solver_card_masks();
        play_slice[i] = play;
        discard_slice[i] = discard;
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

#[allow(clippy::too_many_arguments)]
pub(super) fn write_candidates_slices(
    envs: &[HybridEnvCore],
    start_idx: usize,
    play_feats: &mut [f32],
    play_masks: &mut [u32],
    play_valid: &mut [u8],
    disc_feats: &mut [f32],
    disc_masks: &mut [u32],
    disc_valid: &mut [u8],
) {
    for (i, env) in envs.iter().enumerate() {
        let row = start_idx + i;
        let (play_cands, disc_cands) = env.combat_candidates();
        write_candidates_row(
            &play_cands,
            &disc_cands,
            &mut play_feats[row * PLAY_FEAT_ROW..(row + 1) * PLAY_FEAT_ROW],
            &mut play_masks[row * K_PLAY..(row + 1) * K_PLAY],
            &mut play_valid[row * K_PLAY..(row + 1) * K_PLAY],
            &mut disc_feats[row * DISC_FEAT_ROW..(row + 1) * DISC_FEAT_ROW],
            &mut disc_masks[row * K_DISC..(row + 1) * K_DISC],
            &mut disc_valid[row * K_DISC..(row + 1) * K_DISC],
        );
    }
}

/// Write one env's play/discard subset slots into fixed-size row slices.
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
    play_masks.fill(0);
    play_feats.fill(0.0);
    disc_masks.fill(0);
    disc_feats.fill(0.0);
    let pc = play_items.len().min(SUBSET_MAX);
    for (k, item) in play_items.iter().take(pc).enumerate() {
        play_masks[k] = item.mask;
        play_feats[k * SUBSET_FEAT_DIM..(k + 1) * SUBSET_FEAT_DIM].copy_from_slice(&item.feats);
    }
    *play_count = pc as i32;
    let dc = disc_items.len().min(SUBSET_MAX);
    for (k, item) in disc_items.iter().take(dc).enumerate() {
        disc_masks[k] = item.mask;
        disc_feats[k * SUBSET_FEAT_DIM..(k + 1) * SUBSET_FEAT_DIM].copy_from_slice(&item.feats);
    }
    *disc_count = dc as i32;
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_subsets_slices(
    envs: &[HybridEnvCore],
    start_idx: usize,
    play_masks: &mut [u16],
    play_feats: &mut [f32],
    play_count: &mut [i32],
    disc_masks: &mut [u16],
    disc_feats: &mut [f32],
    disc_count: &mut [i32],
) {
    let mut disc_buf: Vec<DiscardSubset> = Vec::new();
    for (i, env) in envs.iter().enumerate() {
        let row = start_idx + i;
        env.discard_subsets_into(&mut disc_buf);
        write_subsets_row(
            env.play_subsets(),
            &disc_buf,
            &mut play_masks[row * SUBSET_MAX..(row + 1) * SUBSET_MAX],
            &mut play_feats[row * SUBSET_FEAT_ROW..(row + 1) * SUBSET_FEAT_ROW],
            &mut play_count[row],
            &mut disc_masks[row * SUBSET_MAX..(row + 1) * SUBSET_MAX],
            &mut disc_feats[row * SUBSET_FEAT_ROW..(row + 1) * SUBSET_FEAT_ROW],
            &mut disc_count[row],
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn write_pointer_masks_slices(
    envs: &[HybridEnvCore],
    start_idx: usize,
    action_type_mask: &mut [u32],
    entity_mask: &mut [u64],
    card_active: &mut [u8],
    card_min: &mut [u8],
    card_max: &mut [u8],
    card_allowed: &mut [u32],
    card_forced: &mut [u32],
) {
    for (i, env) in envs.iter().enumerate() {
        let row = start_idx + i;
        let pm = env.pointer_mask();
        action_type_mask[row] = pm.action_type_mask;
        entity_mask[row * NUM_POINTER_ACTION_TYPES..(row + 1) * NUM_POINTER_ACTION_TYPES]
            .copy_from_slice(&pm.entity_mask);
        let c = POINTER_NUM_CARD_ENTITIES;
        card_active[row * c..(row + 1) * c].copy_from_slice(&pm.card_active);
        card_min[row * c..(row + 1) * c].copy_from_slice(&pm.card_min);
        card_max[row * c..(row + 1) * c].copy_from_slice(&pm.card_max);
        card_allowed[row * c..(row + 1) * c].copy_from_slice(&pm.card_allowed_mask);
        card_forced[row * c..(row + 1) * c].copy_from_slice(&pm.card_forced_mask);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_pointer_step_full_chunk(
    envs: &mut [HybridEnvCore],
    num_macro_actions: usize,
    action_types: &[u8],
    entity_slots: &[u8],
    card_masks: &[u32],
    target_masks: &[u32],
    mut obs_slice: Option<&mut [f32]>,
    mut mask_slice: Option<&mut [u8]>,
    outcomes_slice: &mut [StepOutcome],
    mut token_chunk: Option<TokenChunk<'_>>,
    mut priv_chunk: Option<PrivilegedChunk<'_>>,
    play_masks: &mut [u16],
    play_feats: &mut [f32],
    play_count: &mut [i32],
    disc_masks: &mut [u16],
    disc_feats: &mut [f32],
    disc_count: &mut [i32],
    action_type_mask: &mut [u32],
    entity_mask: &mut [u64],
    card_active: &mut [u8],
    card_min: &mut [u8],
    card_max: &mut [u8],
    card_allowed: &mut [u32],
    card_forced: &mut [u32],
) -> Result<(), String> {
    let mut disc_buf: Vec<DiscardSubset> = Vec::new();
    let c = POINTER_NUM_CARD_ENTITIES;
    for i in 0..envs.len() {
        let env = &mut envs[i];
        outcomes_slice[i] = env.step_pointer(
            action_types[i] as usize,
            entity_slots[i] as usize,
            card_masks[i],
            target_masks[i],
            true,
        )?;
        if let (Some(obs_s), Some(mask_s)) = (obs_slice.as_deref_mut(), mask_slice.as_deref_mut()) {
            let obs_dst = &mut obs_s[i * HYBRID_OBS_DIM..(i + 1) * HYBRID_OBS_DIM];
            let mask_dst = &mut mask_s[i * num_macro_actions..(i + 1) * num_macro_actions];
            env.write_into(obs_dst, mask_dst, num_macro_actions);
        }
        if let Some(ref mut t) = token_chunk {
            let g_dim = t.version.global_dim();
            let grp_dim = t.version.group_flat_dim();
            let g_dst = &mut t.global[i * g_dim..(i + 1) * g_dim];
            let grp_dst = &mut t.group_feats[i * grp_dim..(i + 1) * grp_dim];
            let cat_dst = &mut t.cat_ids[i * TOKEN_CAT_STRIDE..(i + 1) * TOKEN_CAT_STRIDE];
            let pad_dst = &mut t.pad_mask[i * TOKEN_SEQ_LEN..(i + 1) * TOKEN_SEQ_LEN];
            env.write_token_into(g_dst, grp_dst, cat_dst, pad_dst);
        }
        if let Some(ref mut p) = priv_chunk {
            let priv_dst = &mut p.privileged[i * PRIV_DIM..(i + 1) * PRIV_DIM];
            env.write_priv_into(priv_dst);
        }
        env.discard_subsets_into(&mut disc_buf);
        write_subsets_row(
            env.play_subsets(),
            &disc_buf,
            &mut play_masks[i * SUBSET_MAX..(i + 1) * SUBSET_MAX],
            &mut play_feats[i * SUBSET_FEAT_ROW..(i + 1) * SUBSET_FEAT_ROW],
            &mut play_count[i],
            &mut disc_masks[i * SUBSET_MAX..(i + 1) * SUBSET_MAX],
            &mut disc_feats[i * SUBSET_FEAT_ROW..(i + 1) * SUBSET_FEAT_ROW],
            &mut disc_count[i],
        );
        let pm = env.pointer_mask();
        action_type_mask[i] = pm.action_type_mask;
        entity_mask[i * NUM_POINTER_ACTION_TYPES..(i + 1) * NUM_POINTER_ACTION_TYPES]
            .copy_from_slice(&pm.entity_mask);
        card_active[i * c..(i + 1) * c].copy_from_slice(&pm.card_active);
        card_min[i * c..(i + 1) * c].copy_from_slice(&pm.card_min);
        card_max[i * c..(i + 1) * c].copy_from_slice(&pm.card_max);
        card_allowed[i * c..(i + 1) * c].copy_from_slice(&pm.card_allowed_mask);
        card_forced[i * c..(i + 1) * c].copy_from_slice(&pm.card_forced_mask);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_pointer_step_chunk(
    envs: &mut [HybridEnvCore],
    start_idx: usize,
    num_macro_actions: usize,
    action_types: &[u8],
    entity_slots: &[u8],
    card_masks: &[u32],
    target_masks: &[u32],
    obs_slice: &mut [f32],
    mask_slice: &mut [u8],
    outcomes_slice: &mut [StepOutcome],
    mut token_chunk: Option<TokenChunk<'_>>,
    mut priv_chunk: Option<PrivilegedChunk<'_>>,
) -> Result<(), String> {
    let _ = start_idx;
    for i in 0..envs.len() {
        let env = &mut envs[i];
        outcomes_slice[i] = env.step_pointer(
            action_types[i] as usize,
            entity_slots[i] as usize,
            card_masks[i],
            target_masks[i],
            true,
        )?;
        let obs_dst = &mut obs_slice[i * HYBRID_OBS_DIM..(i + 1) * HYBRID_OBS_DIM];
        let mask_dst = &mut mask_slice[i * num_macro_actions..(i + 1) * num_macro_actions];
        env.write_into(obs_dst, mask_dst, num_macro_actions);
        if let Some(ref mut t) = token_chunk {
            let g_dim = t.version.global_dim();
            let grp_dim = t.version.group_flat_dim();
            let g_dst = &mut t.global[i * g_dim..(i + 1) * g_dim];
            let grp_dst = &mut t.group_feats[i * grp_dim..(i + 1) * grp_dim];
            let cat_dst = &mut t.cat_ids[i * TOKEN_CAT_STRIDE..(i + 1) * TOKEN_CAT_STRIDE];
            let pad_dst = &mut t.pad_mask[i * TOKEN_SEQ_LEN..(i + 1) * TOKEN_SEQ_LEN];
            env.write_token_into(g_dst, grp_dst, cat_dst, pad_dst);
        }
        if let Some(ref mut p) = priv_chunk {
            let priv_dst = &mut p.privileged[i * PRIV_DIM..(i + 1) * PRIV_DIM];
            env.write_priv_into(priv_dst);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_step_chunk(
    envs: &mut [HybridEnvCore],
    start_idx: usize,
    num_macro_actions: usize,
    actions: &[usize],
    card_masks: Option<&[u32]>,
    obs_slice: &mut [f32],
    mask_slice: &mut [u8],
    outcomes_slice: &mut [StepOutcome],
    mut token_chunk: Option<TokenChunk<'_>>,
    mut priv_chunk: Option<PrivilegedChunk<'_>>,
) -> Result<(), String> {
    let _ = start_idx;
    for (i, ((env, &act), out_dst)) in envs
        .iter_mut()
        .zip(actions.iter())
        .zip(outcomes_slice.iter_mut())
        .enumerate()
    {
        *out_dst = match card_masks {
            Some(cms) => env.step_with_card_mask(act, cms[i], true)?,
            None => env.step(act, true)?,
        };
        let obs_dst = &mut obs_slice[i * HYBRID_OBS_DIM..(i + 1) * HYBRID_OBS_DIM];
        let mask_dst = &mut mask_slice[i * num_macro_actions..(i + 1) * num_macro_actions];
        env.write_into(obs_dst, mask_dst, num_macro_actions);
        if let Some(ref mut t) = token_chunk {
            let g_dim = t.version.global_dim();
            let grp_dim = t.version.group_flat_dim();
            let g_dst = &mut t.global[i * g_dim..(i + 1) * g_dim];
            let grp_dst = &mut t.group_feats[i * grp_dim..(i + 1) * grp_dim];
            let cat_dst = &mut t.cat_ids[i * TOKEN_CAT_STRIDE..(i + 1) * TOKEN_CAT_STRIDE];
            let pad_dst = &mut t.pad_mask[i * TOKEN_SEQ_LEN..(i + 1) * TOKEN_SEQ_LEN];
            env.write_token_into(g_dst, grp_dst, cat_dst, pad_dst);
        }
        if let Some(ref mut p) = priv_chunk {
            let priv_dst = &mut p.privileged[i * PRIV_DIM..(i + 1) * PRIV_DIM];
            env.write_priv_into(priv_dst);
        }
    }
    Ok(())
}

pub(super) fn worker_loop(
    mut envs: Vec<HybridEnvCore>,
    start_idx: usize,
    num_macro_actions: usize,
    shared: Arc<PoolShared>,
) {
    let count = envs.len();
    let mut last_epoch = 0u64;

    loop {
        let cmd = {
            let mut guard = shared.cmd_state.lock().unwrap();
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
                    | WorkerCommand::Subsets { epoch, .. }
                        if epoch > last_epoch =>
                    {
                        last_epoch = epoch;
                        break *guard;
                    }
                    _ => {
                        guard = shared.cmd_cv.wait(guard).unwrap();
                    }
                }
            }
        };

        let res: Result<(), String> = match cmd {
            WorkerCommand::SolverMasks {
                play_ptr,
                discard_ptr,
                ..
            } => {
                // SAFETY: Disjoint `(start_idx..start_idx + count)` partition under `done_cv` barrier.
                let play_slice = unsafe {
                    std::slice::from_raw_parts_mut((play_ptr as *mut u32).add(start_idx), count)
                };
                let discard_slice = unsafe {
                    std::slice::from_raw_parts_mut((discard_ptr as *mut u32).add(start_idx), count)
                };
                write_solver_masks_chunk(&envs, play_slice, discard_slice);
                Ok(())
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
                // SAFETY: Disjoint `(start_idx..start_idx + count)` rows under `done_cv` barrier.
                let (play_feats, play_masks, play_valid, disc_feats, disc_masks, disc_valid) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(
                            (play_feats_ptr as *mut f32).add(start_idx * PLAY_FEAT_ROW),
                            count * PLAY_FEAT_ROW,
                        ),
                        std::slice::from_raw_parts_mut(
                            (play_masks_ptr as *mut u32).add(start_idx * K_PLAY),
                            count * K_PLAY,
                        ),
                        std::slice::from_raw_parts_mut(
                            (play_valid_ptr as *mut u8).add(start_idx * K_PLAY),
                            count * K_PLAY,
                        ),
                        std::slice::from_raw_parts_mut(
                            (disc_feats_ptr as *mut f32).add(start_idx * DISC_FEAT_ROW),
                            count * DISC_FEAT_ROW,
                        ),
                        std::slice::from_raw_parts_mut(
                            (disc_masks_ptr as *mut u32).add(start_idx * K_DISC),
                            count * K_DISC,
                        ),
                        std::slice::from_raw_parts_mut(
                            (disc_valid_ptr as *mut u8).add(start_idx * K_DISC),
                            count * K_DISC,
                        ),
                    )
                };
                write_candidates_slices(
                    &envs, 0, play_feats, play_masks, play_valid, disc_feats, disc_masks,
                    disc_valid,
                );
                Ok(())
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
                // SAFETY: Disjoint `(start_idx..start_idx + count)` rows under `done_cv` barrier.
                let (play_masks, play_feats, play_count, disc_masks, disc_feats, disc_count) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(
                            (play_masks_ptr as *mut u16).add(start_idx * SUBSET_MAX),
                            count * SUBSET_MAX,
                        ),
                        std::slice::from_raw_parts_mut(
                            (play_feats_ptr as *mut f32).add(start_idx * SUBSET_FEAT_ROW),
                            count * SUBSET_FEAT_ROW,
                        ),
                        std::slice::from_raw_parts_mut(
                            (play_count_ptr as *mut i32).add(start_idx),
                            count,
                        ),
                        std::slice::from_raw_parts_mut(
                            (disc_masks_ptr as *mut u16).add(start_idx * SUBSET_MAX),
                            count * SUBSET_MAX,
                        ),
                        std::slice::from_raw_parts_mut(
                            (disc_feats_ptr as *mut f32).add(start_idx * SUBSET_FEAT_ROW),
                            count * SUBSET_FEAT_ROW,
                        ),
                        std::slice::from_raw_parts_mut(
                            (disc_count_ptr as *mut i32).add(start_idx),
                            count,
                        ),
                    )
                };
                write_subsets_slices(
                    &envs, 0, play_masks, play_feats, play_count, disc_masks, disc_feats,
                    disc_count,
                );
                Ok(())
            }
            WorkerCommand::Reset {
                obs_ptr,
                mask_ptr,
                token,
                privileged,
                ..
            } => {
                // SAFETY: Calling thread waits on `done_cv` until all workers finish, and each worker's
                // `(start_idx..start_idx + count)` range is pairwise disjoint within `obs_ptr`, `mask_ptr`,
                // and the optional token/privileged buffers.
                let obs_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (obs_ptr as *mut f32).add(start_idx * HYBRID_OBS_DIM),
                        count * HYBRID_OBS_DIM,
                    )
                };
                let mask_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (mask_ptr as *mut u8).add(start_idx * num_macro_actions),
                        count * num_macro_actions,
                    )
                };
                let token_chunk = if token.enabled() {
                    let g_dim = token.version.global_dim();
                    let grp_dim = token.version.group_flat_dim();
                    Some(unsafe {
                        TokenChunk {
                            global: std::slice::from_raw_parts_mut(
                                (token.global_ptr as *mut f32).add(start_idx * g_dim),
                                count * g_dim,
                            ),
                            group_feats: std::slice::from_raw_parts_mut(
                                (token.group_ptr as *mut f32).add(start_idx * grp_dim),
                                count * grp_dim,
                            ),
                            cat_ids: std::slice::from_raw_parts_mut(
                                (token.cat_ptr as *mut i64).add(start_idx * TOKEN_CAT_STRIDE),
                                count * TOKEN_CAT_STRIDE,
                            ),
                            pad_mask: std::slice::from_raw_parts_mut(
                                (token.pad_ptr as *mut u8).add(start_idx * TOKEN_SEQ_LEN),
                                count * TOKEN_SEQ_LEN,
                            ),
                            version: token.version,
                        }
                    })
                } else {
                    None
                };
                let priv_chunk = if privileged.enabled() {
                    Some(unsafe {
                        PrivilegedChunk {
                            privileged: std::slice::from_raw_parts_mut(
                                (privileged.privileged_ptr as *mut f32).add(start_idx * PRIV_DIM),
                                count * PRIV_DIM,
                            ),
                        }
                    })
                } else {
                    None
                };
                run_reset_chunk(
                    &mut envs,
                    start_idx,
                    num_macro_actions,
                    obs_slice,
                    mask_slice,
                    token_chunk,
                    priv_chunk,
                )
            }
            WorkerCommand::Step {
                actions_ptr,
                card_masks_ptr,
                obs_ptr,
                mask_ptr,
                outcomes_ptr,
                token,
                privileged,
                ..
            } => {
                // SAFETY: Same disjoint partition invariant under caller synchronization via `done_cv`.
                let actions_slice = unsafe {
                    std::slice::from_raw_parts((actions_ptr as *const usize).add(start_idx), count)
                };
                let card_masks_slice = if card_masks_ptr != 0 {
                    Some(unsafe {
                        std::slice::from_raw_parts(
                            (card_masks_ptr as *const u32).add(start_idx),
                            count,
                        )
                    })
                } else {
                    None
                };
                let obs_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (obs_ptr as *mut f32).add(start_idx * HYBRID_OBS_DIM),
                        count * HYBRID_OBS_DIM,
                    )
                };
                let mask_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (mask_ptr as *mut u8).add(start_idx * num_macro_actions),
                        count * num_macro_actions,
                    )
                };
                let outcomes_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (outcomes_ptr as *mut StepOutcome).add(start_idx),
                        count,
                    )
                };
                let token_chunk = if token.enabled() {
                    let g_dim = token.version.global_dim();
                    let grp_dim = token.version.group_flat_dim();
                    Some(unsafe {
                        TokenChunk {
                            global: std::slice::from_raw_parts_mut(
                                (token.global_ptr as *mut f32).add(start_idx * g_dim),
                                count * g_dim,
                            ),
                            group_feats: std::slice::from_raw_parts_mut(
                                (token.group_ptr as *mut f32).add(start_idx * grp_dim),
                                count * grp_dim,
                            ),
                            cat_ids: std::slice::from_raw_parts_mut(
                                (token.cat_ptr as *mut i64).add(start_idx * TOKEN_CAT_STRIDE),
                                count * TOKEN_CAT_STRIDE,
                            ),
                            pad_mask: std::slice::from_raw_parts_mut(
                                (token.pad_ptr as *mut u8).add(start_idx * TOKEN_SEQ_LEN),
                                count * TOKEN_SEQ_LEN,
                            ),
                            version: token.version,
                        }
                    })
                } else {
                    None
                };
                let priv_chunk = if privileged.enabled() {
                    Some(unsafe {
                        PrivilegedChunk {
                            privileged: std::slice::from_raw_parts_mut(
                                (privileged.privileged_ptr as *mut f32).add(start_idx * PRIV_DIM),
                                count * PRIV_DIM,
                            ),
                        }
                    })
                } else {
                    None
                };
                run_step_chunk(
                    &mut envs,
                    start_idx,
                    num_macro_actions,
                    actions_slice,
                    card_masks_slice,
                    obs_slice,
                    mask_slice,
                    outcomes_slice,
                    token_chunk,
                    priv_chunk,
                )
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
                // SAFETY: Disjoint `(start_idx..start_idx + count)` partitions under `done_cv` barrier.
                let c = POINTER_NUM_CARD_ENTITIES;
                let action_type_mask = unsafe {
                    std::slice::from_raw_parts_mut(
                        (action_type_mask_ptr as *mut u32).add(start_idx),
                        count,
                    )
                };
                let entity_mask = unsafe {
                    std::slice::from_raw_parts_mut(
                        (entity_mask_ptr as *mut u64).add(start_idx * NUM_POINTER_ACTION_TYPES),
                        count * NUM_POINTER_ACTION_TYPES,
                    )
                };
                let card_active = unsafe {
                    std::slice::from_raw_parts_mut(
                        (card_active_ptr as *mut u8).add(start_idx * c),
                        count * c,
                    )
                };
                let card_min = unsafe {
                    std::slice::from_raw_parts_mut(
                        (card_min_ptr as *mut u8).add(start_idx * c),
                        count * c,
                    )
                };
                let card_max = unsafe {
                    std::slice::from_raw_parts_mut(
                        (card_max_ptr as *mut u8).add(start_idx * c),
                        count * c,
                    )
                };
                let card_allowed = unsafe {
                    std::slice::from_raw_parts_mut(
                        (card_allowed_ptr as *mut u32).add(start_idx * c),
                        count * c,
                    )
                };
                let card_forced = unsafe {
                    std::slice::from_raw_parts_mut(
                        (card_forced_ptr as *mut u32).add(start_idx * c),
                        count * c,
                    )
                };
                write_pointer_masks_slices(
                    &envs,
                    0,
                    action_type_mask,
                    entity_mask,
                    card_active,
                    card_min,
                    card_max,
                    card_allowed,
                    card_forced,
                );
                Ok(())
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
                // SAFETY: Same disjoint partition invariant under caller synchronization via `done_cv`.
                let c = POINTER_NUM_CARD_ENTITIES;
                let action_types_slice = unsafe {
                    std::slice::from_raw_parts(
                        (action_types_ptr as *const u8).add(start_idx),
                        count,
                    )
                };
                let entity_slots_slice = unsafe {
                    std::slice::from_raw_parts(
                        (entity_slots_ptr as *const u8).add(start_idx),
                        count,
                    )
                };
                let card_masks_slice = unsafe {
                    std::slice::from_raw_parts((card_masks_ptr as *const u32).add(start_idx), count)
                };
                let target_masks_slice = unsafe {
                    std::slice::from_raw_parts(
                        (target_masks_ptr as *const u32).add(start_idx),
                        count,
                    )
                };
                let obs_slice = if obs_ptr != 0 {
                    Some(unsafe {
                        std::slice::from_raw_parts_mut(
                            (obs_ptr as *mut f32).add(start_idx * HYBRID_OBS_DIM),
                            count * HYBRID_OBS_DIM,
                        )
                    })
                } else {
                    None
                };
                let mask_slice = if mask_ptr != 0 {
                    Some(unsafe {
                        std::slice::from_raw_parts_mut(
                            (mask_ptr as *mut u8).add(start_idx * num_macro_actions),
                            count * num_macro_actions,
                        )
                    })
                } else {
                    None
                };
                let outcomes_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (outcomes_ptr as *mut StepOutcome).add(start_idx),
                        count,
                    )
                };
                let token_chunk = if token.enabled() {
                    let g_dim = token.version.global_dim();
                    let grp_dim = token.version.group_flat_dim();
                    Some(unsafe {
                        TokenChunk {
                            global: std::slice::from_raw_parts_mut(
                                (token.global_ptr as *mut f32).add(start_idx * g_dim),
                                count * g_dim,
                            ),
                            group_feats: std::slice::from_raw_parts_mut(
                                (token.group_ptr as *mut f32).add(start_idx * grp_dim),
                                count * grp_dim,
                            ),
                            cat_ids: std::slice::from_raw_parts_mut(
                                (token.cat_ptr as *mut i64).add(start_idx * TOKEN_CAT_STRIDE),
                                count * TOKEN_CAT_STRIDE,
                            ),
                            pad_mask: std::slice::from_raw_parts_mut(
                                (token.pad_ptr as *mut u8).add(start_idx * TOKEN_SEQ_LEN),
                                count * TOKEN_SEQ_LEN,
                            ),
                            version: token.version,
                        }
                    })
                } else {
                    None
                };
                let priv_chunk = if privileged.enabled() {
                    Some(unsafe {
                        PrivilegedChunk {
                            privileged: std::slice::from_raw_parts_mut(
                                (privileged.privileged_ptr as *mut f32).add(start_idx * PRIV_DIM),
                                count * PRIV_DIM,
                            ),
                        }
                    })
                } else {
                    None
                };
                let play_masks_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (play_masks_ptr as *mut u16).add(start_idx * SUBSET_MAX),
                        count * SUBSET_MAX,
                    )
                };
                let play_feats_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (play_feats_ptr as *mut f32).add(start_idx * SUBSET_FEAT_ROW),
                        count * SUBSET_FEAT_ROW,
                    )
                };
                let play_count_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (play_count_ptr as *mut i32).add(start_idx),
                        count,
                    )
                };
                let disc_masks_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (disc_masks_ptr as *mut u16).add(start_idx * SUBSET_MAX),
                        count * SUBSET_MAX,
                    )
                };
                let disc_feats_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (disc_feats_ptr as *mut f32).add(start_idx * SUBSET_FEAT_ROW),
                        count * SUBSET_FEAT_ROW,
                    )
                };
                let disc_count_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (disc_count_ptr as *mut i32).add(start_idx),
                        count,
                    )
                };
                let at_mask_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (action_type_mask_ptr as *mut u32).add(start_idx),
                        count,
                    )
                };
                let ent_mask_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (entity_mask_ptr as *mut u64).add(start_idx * NUM_POINTER_ACTION_TYPES),
                        count * NUM_POINTER_ACTION_TYPES,
                    )
                };
                let card_active_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (card_active_ptr as *mut u8).add(start_idx * c),
                        count * c,
                    )
                };
                let card_min_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (card_min_ptr as *mut u8).add(start_idx * c),
                        count * c,
                    )
                };
                let card_max_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (card_max_ptr as *mut u8).add(start_idx * c),
                        count * c,
                    )
                };
                let card_allowed_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (card_allowed_ptr as *mut u32).add(start_idx * c),
                        count * c,
                    )
                };
                let card_forced_s = unsafe {
                    std::slice::from_raw_parts_mut(
                        (card_forced_ptr as *mut u32).add(start_idx * c),
                        count * c,
                    )
                };
                run_pointer_step_full_chunk(
                    &mut envs,
                    num_macro_actions,
                    action_types_slice,
                    entity_slots_slice,
                    card_masks_slice,
                    target_masks_slice,
                    obs_slice,
                    mask_slice,
                    outcomes_slice,
                    token_chunk,
                    priv_chunk,
                    play_masks_s,
                    play_feats_s,
                    play_count_s,
                    disc_masks_s,
                    disc_feats_s,
                    disc_count_s,
                    at_mask_s,
                    ent_mask_s,
                    card_active_s,
                    card_min_s,
                    card_max_s,
                    card_allowed_s,
                    card_forced_s,
                )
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
                ..
            } => {
                // SAFETY: Same disjoint partition invariant under caller synchronization via `done_cv`.
                let action_types_slice = unsafe {
                    std::slice::from_raw_parts(
                        (action_types_ptr as *const u8).add(start_idx),
                        count,
                    )
                };
                let entity_slots_slice = unsafe {
                    std::slice::from_raw_parts(
                        (entity_slots_ptr as *const u8).add(start_idx),
                        count,
                    )
                };
                let card_masks_slice = unsafe {
                    std::slice::from_raw_parts((card_masks_ptr as *const u32).add(start_idx), count)
                };
                let target_masks_slice = unsafe {
                    std::slice::from_raw_parts(
                        (target_masks_ptr as *const u32).add(start_idx),
                        count,
                    )
                };
                let obs_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (obs_ptr as *mut f32).add(start_idx * HYBRID_OBS_DIM),
                        count * HYBRID_OBS_DIM,
                    )
                };
                let mask_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (mask_ptr as *mut u8).add(start_idx * num_macro_actions),
                        count * num_macro_actions,
                    )
                };
                let outcomes_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        (outcomes_ptr as *mut StepOutcome).add(start_idx),
                        count,
                    )
                };
                let token_chunk = if token.enabled() {
                    let g_dim = token.version.global_dim();
                    let grp_dim = token.version.group_flat_dim();
                    Some(unsafe {
                        TokenChunk {
                            global: std::slice::from_raw_parts_mut(
                                (token.global_ptr as *mut f32).add(start_idx * g_dim),
                                count * g_dim,
                            ),
                            group_feats: std::slice::from_raw_parts_mut(
                                (token.group_ptr as *mut f32).add(start_idx * grp_dim),
                                count * grp_dim,
                            ),
                            cat_ids: std::slice::from_raw_parts_mut(
                                (token.cat_ptr as *mut i64).add(start_idx * TOKEN_CAT_STRIDE),
                                count * TOKEN_CAT_STRIDE,
                            ),
                            pad_mask: std::slice::from_raw_parts_mut(
                                (token.pad_ptr as *mut u8).add(start_idx * TOKEN_SEQ_LEN),
                                count * TOKEN_SEQ_LEN,
                            ),
                            version: token.version,
                        }
                    })
                } else {
                    None
                };
                let priv_chunk = if privileged.enabled() {
                    Some(unsafe {
                        PrivilegedChunk {
                            privileged: std::slice::from_raw_parts_mut(
                                (privileged.privileged_ptr as *mut f32).add(start_idx * PRIV_DIM),
                                count * PRIV_DIM,
                            ),
                        }
                    })
                } else {
                    None
                };
                run_pointer_step_chunk(
                    &mut envs,
                    start_idx,
                    num_macro_actions,
                    action_types_slice,
                    entity_slots_slice,
                    card_masks_slice,
                    target_masks_slice,
                    obs_slice,
                    mask_slice,
                    outcomes_slice,
                    token_chunk,
                    priv_chunk,
                )
            }
            WorkerCommand::Shutdown => return,
        };

        if let Err(err) = res {
            let mut err_guard = shared.done_err.lock().unwrap();
            if err_guard.is_none() {
                *err_guard = Some(err);
            }
        }
        let prev = shared.done_count.0.fetch_add(1, Ordering::AcqRel);
        if prev + 1 == shared.n_bg {
            let _g = shared.done_mu.lock().unwrap();
            shared.done_cv.notify_one();
        }
    }
}

#[inline]
pub(super) fn wait_pool_barrier(shared: &PoolShared, n_bg: usize) -> Result<(), String> {
    for _ in 0..200 {
        if shared.done_count.0.load(Ordering::Acquire) >= n_bg {
            break;
        }
        std::hint::spin_loop();
    }
    if shared.done_count.0.load(Ordering::Acquire) < n_bg {
        let mut guard = shared.done_mu.lock().unwrap();
        while shared.done_count.0.load(Ordering::Acquire) < n_bg {
            guard = shared.done_cv.wait(guard).unwrap();
        }
    }
    if let Some(err) = shared.done_err.lock().unwrap().take() {
        return Err(err);
    }
    Ok(())
}
