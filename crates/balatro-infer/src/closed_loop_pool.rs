//! Fixed-capacity public-state-only closed-loop rollout pool.
//!
//! This module is the Phase-1B single-pool engine from the RFC:
//! - Every slot is a fixed row in a preallocated NumPy buffer set.
//! - Python forwards all slots at a fixed shape; Rust only steps RUNNING slots.
//! - FREE and AWAIT_PWIN rows get a dummy legal action-type bit so fp32 masked
//!   policy heads never receive an all-masked row; their outputs are ignored.
//! - CLEARED/ABORTED rows are scored inside the same fixed-shape forward via
//!   `p_win`, removing the legacy `last_*` copies and separate leaf forwards.
//! - Completed slots are refilled immediately from a FIFO pending task queue.
//! - Slot execution is parallelized with rayon over disjoint row sub-slices.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use balatro_core::PhaseKind;
use balatro_core::pointer::{
    NUM_POINTER_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN, POINTER_NUM_CARD_ENTITIES,
};
use balatro_core::public_reseed::PublicSnapshot;
use balatro_core::token_encoder::{ENTITY_SLOTS, NUM_CAT_FIELDS, TOKEN_SEQ_LEN, TokenVersion};
use balatro_solver::{SUBSET_FEAT_DIM, SUBSET_MAX};
use rayon::prelude::*;

use crate::closed_loop::{
    CL_STATUS_ABORTED, CL_STATUS_CLEARED, CL_STATUS_INVALID, CL_STATUS_RUNNING, ClosedLoopBase,
    ClosedLoopBaseSource, ClosedLoopMode, RolloutWorld, init_rollout_world, step_world_pointer,
    world_final_score_ratio, world_single_blind_cleared,
};
use crate::lookahead::LookaheadLeafScratch;
use crate::{
    MAX_CLOSED_LOOP_WORLDS, MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE, MAX_ENV_COUNT,
    MAX_LOOKAHEAD_CANDIDATES, MAX_THREAD_COUNT,
};

pub const SLOT_PHASE_FREE: u8 = 0;
pub const SLOT_PHASE_RUNNING: u8 = 1;
pub const SLOT_PHASE_AWAIT_PWIN: u8 = 2;

pub type TaskId = u64;

#[derive(Clone, Debug)]
pub struct PoolConfig {
    pub capacity: usize,
    pub obs_version: TokenVersion,
    pub rayon_threads: usize,
    pub seed_max_index: u32,
}

pub struct ClosedLoopTaskSpec {
    pub seed_index: u32,
    pub decision_index: u32,
    pub inflection_idx: u16,
    pub mode: ClosedLoopMode,
    pub action_types: Vec<u8>,
    pub entity_slots: Vec<u8>,
    pub card_masks: Vec<u32>,
    pub target_masks: Vec<u32>,
    pub max_candidates: usize,
    pub worlds_per_candidate: usize,
    pub max_play_actions: u32,
    pub max_steps: u32,
    pub budget_ms: f64,
    pub base: ClosedLoopBase,
    /// Paired-CRN restore seeds for `PublicSnapshot` bases: `world_seeds[rollout_k]` is shared
    /// by every candidate of the task. Empty for legacy `Game` bases.
    pub world_seeds: Vec<String>,
}

fn validate_world_seeds(world_seeds: &[String], worlds_per_candidate: usize) -> Result<(), String> {
    if world_seeds.len() != worlds_per_candidate {
        return Err(format!(
            "world_seeds length {} must equal worlds_per_candidate {worlds_per_candidate}",
            world_seeds.len()
        ));
    }
    let mut seen: HashSet<&str> = HashSet::with_capacity(world_seeds.len());
    for seed in world_seeds {
        if seed.is_empty() {
            return Err("world_seeds must contain non-empty seed strings".to_string());
        }
        if !seen.insert(seed.as_str()) {
            return Err(format!("world_seeds must be unique; duplicate {seed:?}"));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_snapshot_task_args(
    mode: ClosedLoopMode,
    action_types: &[u8],
    entity_slots: &[u8],
    card_masks: &[u32],
    target_masks: &[u32],
    max_candidates: usize,
    worlds_per_candidate: usize,
    budget_ms: f64,
    world_seeds: &[String],
) -> Result<(), String> {
    let _ = mode;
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
    validate_world_seeds(world_seeds, worlds_per_candidate)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn snapshot_closed_loop_task_from_view_validated(
    view: serde_json::Value,
    mode: ClosedLoopMode,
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
    world_seeds: &[String],
) -> Result<ClosedLoopTaskSpec, String> {
    let snapshot = PublicSnapshot::from_view(view).map_err(|err| err.to_string())?;
    Ok(ClosedLoopTaskSpec {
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
        base: ClosedLoopBase {
            source: ClosedLoopBaseSource::PublicSnapshot(snapshot),
            public_seed: 0,
            physics_cache: None,
        },
        world_seeds: world_seeds.to_vec(),
    })
}

/// Build an owned closed-loop pool task directly from a parsed `serde_json::Value`
/// `PlayerView`, avoiding JSON re-serialization and re-parsing round-trips.
#[allow(clippy::too_many_arguments)]
pub fn snapshot_closed_loop_task_from_view(
    view: serde_json::Value,
    mode: ClosedLoopMode,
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
    world_seeds: &[String],
) -> Result<ClosedLoopTaskSpec, String> {
    validate_snapshot_task_args(
        mode,
        action_types,
        entity_slots,
        card_masks,
        target_masks,
        max_candidates,
        worlds_per_candidate,
        budget_ms,
        world_seeds,
    )?;
    snapshot_closed_loop_task_from_view_validated(
        view,
        mode,
        action_types,
        entity_slots,
        card_masks,
        target_masks,
        max_candidates,
        worlds_per_candidate,
        max_play_actions,
        max_steps,
        budget_ms,
        seed_index,
        decision_index,
        inflection_idx,
        world_seeds,
    )
}

/// Build an owned closed-loop pool task from a public-only `PlayerView` snapshot JSON plus
/// explicit candidate-independent paired-CRN world seeds. No raw `Game` or hidden state is
/// accepted; every world restore uses `PublicSnapshot::restore_for_rollout(world_seeds[k])`.
#[allow(clippy::too_many_arguments)]
pub fn snapshot_closed_loop_task(
    snapshot_json: &str,
    mode: ClosedLoopMode,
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
    world_seeds: &[String],
) -> Result<ClosedLoopTaskSpec, String> {
    validate_snapshot_task_args(
        mode,
        action_types,
        entity_slots,
        card_masks,
        target_masks,
        max_candidates,
        worlds_per_candidate,
        budget_ms,
        world_seeds,
    )?;
    let view: serde_json::Value = serde_json::from_str(snapshot_json)
        .map_err(|err| format!("snapshot_json is not valid JSON: {err}"))?;
    snapshot_closed_loop_task_from_view_validated(
        view,
        mode,
        action_types,
        entity_slots,
        card_masks,
        target_masks,
        max_candidates,
        worlds_per_candidate,
        max_play_actions,
        max_steps,
        budget_ms,
        seed_index,
        decision_index,
        inflection_idx,
        world_seeds,
    )
}

#[derive(Clone, Copy, Debug)]
pub struct CompletedRollout {
    pub task_id: TaskId,
    pub candidate_idx: u8,
    pub rollout_k: u16,
    pub status: u8,
    pub score: f32,
    pub final_score_ratio: f32,
    pub single_blind_cleared: bool,
}

#[derive(Default, Debug)]
pub struct StepReport {
    pub completed: Vec<CompletedRollout>,
    pub stale_actions: usize,
    pub guard_overrides: usize,
    pub initialized: usize,
    pub active_slots: usize,
    pub init_ms: f64,
    pub step_ms: f64,
}

pub struct SlotObsRowMut<'a> {
    pub slot_state: &'a mut [u8],
    pub slot_gen: &'a mut [u32],
    pub global: &'a mut [f32],
    pub group: &'a mut [f32],
    pub cat: &'a mut [i64],
    pub pad: &'a mut [u8],
    pub physics: &'a mut [f32],
    pub at_mask: &'a mut [u8],
    pub entity_mask: &'a mut [u8],
    pub card_active: &'a mut [i64],
    pub card_min: &'a mut [i64],
    pub card_max: &'a mut [i64],
    pub card_allowed: &'a mut [i64],
    pub card_forced: &'a mut [i64],
    pub play_masks: &'a mut [i64],
    pub play_feats: &'a mut [f32],
    pub play_counts: &'a mut [i64],
    pub disc_masks: &'a mut [i64],
    pub disc_feats: &'a mut [f32],
    pub disc_counts: &'a mut [i64],
}

pub struct ActionRows<'a> {
    pub action_types: &'a [u8],
    pub entity_slots: &'a [u8],
    pub card_masks: &'a [u32],
    pub target_masks: &'a [u32],
    pub action_gen: &'a [u32],
    pub p_win: &'a [f32],
}

#[derive(Clone)]
struct WorldRequest {
    task_id: TaskId,
    candidate_idx: u8,
    rollout_k: u16,
    spec: Arc<ClosedLoopTaskSpec>,
}

struct TaskState {
    spec: Arc<ClosedLoopTaskSpec>,
    next_world_idx: usize,
    total_worlds: usize,
}

struct PoolSlot {
    phase: u8,
    world: Option<RolloutWorld>,
    leaf_scratch: LookaheadLeafScratch,
    task_id: TaskId,
    candidate_idx: u8,
    rollout_k: u16,
    generation: u32,
    result_status: u8,
    mode: ClosedLoopMode,
    max_play_actions: u32,
    max_steps: u32,
    deadline: Instant,
    row_is_clean_free: bool,
    #[cfg(test)]
    panic_next_init: bool,
}

impl PoolSlot {
    fn new() -> Self {
        Self {
            phase: SLOT_PHASE_FREE,
            world: None,
            leaf_scratch: LookaheadLeafScratch::default(),
            task_id: 0,
            candidate_idx: 0,
            rollout_k: 0,
            generation: 0,
            result_status: 0,
            mode: ClosedLoopMode::Combat,
            max_play_actions: 4,
            max_steps: 32,
            deadline: Instant::now(),
            row_is_clean_free: false,
            #[cfg(test)]
            panic_next_init: false,
        }
    }
}

#[derive(Default, Clone, Copy)]
struct SlotStepOutcome {
    completed: Option<CompletedRollout>,
    stale: usize,
    guard_overrides: usize,
    freed: bool,
}

pub struct ClosedLoopPool {
    config: PoolConfig,
    slots: Vec<PoolSlot>,
    tasks: Vec<Option<TaskState>>,
    pending: VecDeque<usize>,
    thread_pool: rayon::ThreadPool,
    free_slots: Vec<usize>,
    active_slots: usize,
    step_outcomes: Vec<SlotStepOutcome>,
    init_requests: Vec<Option<WorldRequest>>,
    freed_scratch: Vec<usize>,
    free_merge: Vec<usize>,
    init_outcomes: Vec<InitOutcome>,
}

impl ClosedLoopPool {
    pub fn new(config: PoolConfig) -> Result<Self, String> {
        if config.capacity == 0 || config.capacity > MAX_ENV_COUNT {
            return Err(format!(
                "closed-loop pool capacity must be in 1..={MAX_ENV_COUNT}, got {}",
                config.capacity
            ));
        }
        if config.rayon_threads == 0 || config.rayon_threads > MAX_THREAD_COUNT {
            return Err(format!(
                "closed-loop pool rayon_threads must be in 1..={MAX_THREAD_COUNT}, got {}",
                config.rayon_threads
            ));
        }
        let threads = config.rayon_threads;
        let capacity = config.capacity;
        let thread_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            // Large inlined init/step frames can recurse across Rayon's parallel split
            // joins and exceed the default worker stack; give workers headroom.
            .stack_size(8 * 1024 * 1024)
            .thread_name(|i| format!("closed-loop-pool-{i}"))
            .build()
            .map_err(|err| format!("closed-loop pool rayon init failed: {err}"))?;
        let free_slots: Vec<usize> = (0..capacity).collect();
        Ok(Self {
            config,
            slots: (0..capacity).map(|_| PoolSlot::new()).collect(),
            tasks: Vec::new(),
            pending: VecDeque::new(),
            thread_pool,
            free_slots,
            active_slots: 0,
            step_outcomes: Vec::with_capacity(capacity),
            init_requests: (0..capacity).map(|_| None).collect(),
            freed_scratch: Vec::with_capacity(capacity),
            free_merge: Vec::with_capacity(capacity),
            init_outcomes: Vec::with_capacity(capacity),
        })
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn obs_version(&self) -> TokenVersion {
        self.config.obs_version
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn active_slot_states(&self) -> Vec<u8> {
        self.slots.iter().map(|slot| slot.phase).collect()
    }

    pub fn enqueue_task(&mut self, spec: ClosedLoopTaskSpec) -> Result<TaskId, String> {
        let m = spec.max_candidates;
        let k = spec.worlds_per_candidate;
        if m == 0 || k == 0 {
            return Err("max_candidates and worlds_per_candidate must be > 0".to_string());
        }
        if m > MAX_LOOKAHEAD_CANDIDATES {
            return Err(format!(
                "closed-loop max_candidates must be <= {MAX_LOOKAHEAD_CANDIDATES}, got {m}"
            ));
        }
        if k > MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE {
            return Err(format!(
                "closed-loop worlds_per_candidate must be <= {MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE}, got {k}"
            ));
        }
        let total_worlds = m
            .checked_mul(k)
            .ok_or_else(|| "closed-loop task world count overflow".to_string())?;
        if total_worlds > MAX_CLOSED_LOOP_WORLDS {
            return Err(format!(
                "closed-loop task worlds must be <= {MAX_CLOSED_LOOP_WORLDS}, got {total_worlds}"
            ));
        }
        if spec.seed_index > self.config.seed_max_index {
            return Err(format!(
                "seed_index {} exceeds allowed max {}",
                spec.seed_index, self.config.seed_max_index
            ));
        }
        if spec.action_types.len() < m
            || spec.entity_slots.len() < m
            || spec.card_masks.len() < m
            || spec.target_masks.len() < m
        {
            return Err("closed-loop task candidate buffers too small".to_string());
        }
        if !spec.budget_ms.is_finite() || spec.budget_ms < 0.0 {
            return Err("closed-loop task budget_ms must be finite and >= 0".to_string());
        }
        if spec.base.is_public_snapshot() {
            validate_world_seeds(&spec.world_seeds, k)?;
        } else if !spec.world_seeds.is_empty() {
            return Err(
                "world_seeds is only supported for PublicSnapshot closed-loop bases".to_string(),
            );
        }
        let task_idx = self.tasks.len();
        self.tasks.push(Some(TaskState {
            spec: Arc::new(spec),
            next_world_idx: 0,
            total_worlds,
        }));
        self.pending.push_back(task_idx);
        Ok(task_idx as TaskId)
    }

    fn claim_next_request(&mut self) -> Option<WorldRequest> {
        loop {
            let &task_idx = self.pending.front()?;
            let Some(task) = self.tasks[task_idx].as_mut() else {
                self.pending.pop_front();
                continue;
            };
            if task.next_world_idx >= task.total_worlds {
                self.pending.pop_front();
                self.tasks[task_idx] = None;
                continue;
            }
            let world_idx = task.next_world_idx;
            task.next_world_idx += 1;
            let k = task.spec.worlds_per_candidate;
            let candidate_idx = world_idx / k;
            let rollout_k = world_idx % k;
            let exhausted = task.next_world_idx >= task.total_worlds;
            let request = WorldRequest {
                task_id: task_idx as TaskId,
                candidate_idx: candidate_idx as u8,
                rollout_k: rollout_k as u16,
                spec: Arc::clone(&task.spec),
            };
            if exhausted {
                self.pending.pop_front();
                self.tasks[task_idx] = None;
            }
            return Some(request);
        }
    }

    pub fn initial_fill(
        &mut self,
        rows: &mut [SlotObsRowMut<'_>],
        report: &mut StepReport,
    ) -> Result<usize, String> {
        if rows.len() != self.slots.len() {
            return Err(format!(
                "initial_fill expected {} rows, got {}",
                self.slots.len(),
                rows.len()
            ));
        }
        for slot in &mut self.slots {
            slot.phase = SLOT_PHASE_FREE;
            slot.world = None;
            slot.row_is_clean_free = false;
        }
        self.free_slots.clear();
        self.free_slots.extend(0..self.slots.len());
        self.active_slots = 0;
        self.fill_free_slots(rows, report);
        report.active_slots = self.active_slots;
        Ok(report.active_slots)
    }

    pub fn step_and_refill(
        &mut self,
        rows: &mut [SlotObsRowMut<'_>],
        actions: ActionRows<'_>,
        report: &mut StepReport,
    ) -> Result<(), String> {
        let n = self.slots.len();
        if rows.len() != n {
            return Err(format!(
                "step_and_refill expected {n} rows, got {}",
                rows.len()
            ));
        }
        if actions.action_types.len() != n
            || actions.entity_slots.len() != n
            || actions.card_masks.len() != n
            || actions.target_masks.len() != n
            || actions.action_gen.len() != n
            || actions.p_win.len() != n
        {
            return Err(format!(
                "step_and_refill action/p_win buffers must each have length {n}"
            ));
        }
        if actions
            .p_win
            .iter()
            .any(|&p| !p.is_finite() || !(0.0..=1.0).contains(&p))
        {
            return Err("closed-loop pool p_win must be finite and in [0, 1]".to_string());
        }
        let t_step = Instant::now();
        let version = self.config.obs_version;
        let mut slots = std::mem::take(&mut self.slots);
        let mut outcomes = std::mem::take(&mut self.step_outcomes);
        outcomes.clear();
        if outcomes.capacity() < n {
            outcomes.reserve(n - outcomes.capacity());
        }
        self.thread_pool.install(|| {
            slots
                .par_iter_mut()
                .zip(rows.par_iter_mut())
                .enumerate()
                .map(|(slot_idx, (slot, row))| consume_slot(slot, row, slot_idx, &actions, version))
                .collect_into_vec(&mut outcomes);
        });
        let mut freed_scratch = std::mem::take(&mut self.freed_scratch);
        freed_scratch.clear();
        for (slot_idx, outcome) in outcomes.iter().enumerate() {
            if let Some(completed) = outcome.completed {
                report.completed.push(completed);
            }
            report.stale_actions += outcome.stale;
            report.guard_overrides += outcome.guard_overrides;
            if outcome.freed {
                freed_scratch.push(slot_idx);
            }
        }
        self.step_outcomes = outcomes;
        self.slots = slots;
        if !freed_scratch.is_empty() {
            // `free_slots` and `freed_scratch` are each ascending; merge in O(free)
            // using preallocated scratch vectors (no steady-state allocation).
            let free = std::mem::take(&mut self.free_slots);
            let mut merged = std::mem::take(&mut self.free_merge);
            merged.clear();
            merged.reserve(free.len() + freed_scratch.len());
            let (mut i, mut j) = (0usize, 0usize);
            while i < free.len() && j < freed_scratch.len() {
                if free[i] < freed_scratch[j] {
                    merged.push(free[i]);
                    i += 1;
                } else if free[i] > freed_scratch[j] {
                    merged.push(freed_scratch[j]);
                    j += 1;
                } else {
                    merged.push(free[i]);
                    i += 1;
                    j += 1;
                }
            }
            merged.extend_from_slice(&free[i..]);
            merged.extend_from_slice(&freed_scratch[j..]);
            self.free_merge = free;
            self.free_slots = merged;
        }
        self.freed_scratch = freed_scratch;
        self.active_slots = self.slots.len() - self.free_slots.len();
        report.step_ms += t_step.elapsed().as_secs_f64() * 1000.0;

        self.fill_free_slots(rows, report);
        report.active_slots = self.active_slots;
        Ok(())
    }

    fn fill_free_slots(&mut self, rows: &mut [SlotObsRowMut<'_>], report: &mut StepReport) {
        let t_init = Instant::now();
        let version = self.config.obs_version;
        loop {
            if self.free_slots.is_empty() || self.pending.is_empty() {
                break;
            }
            let mut requests = std::mem::take(&mut self.init_requests);
            requests.fill(None);
            let mut any = false;
            let free_len = self.free_slots.len();
            for i in 0..free_len {
                let slot_idx = self.free_slots[i];
                match self.claim_next_request() {
                    Some(request) => {
                        requests[slot_idx] = Some(request);
                        any = true;
                    }
                    None => break,
                }
            }
            if !any {
                self.init_requests = requests;
                break;
            }
            let mut slots = std::mem::take(&mut self.slots);
            let mut init_outcomes = std::mem::take(&mut self.init_outcomes);
            init_outcomes.clear();
            if init_outcomes.capacity() < slots.len() {
                init_outcomes.reserve(slots.len() - init_outcomes.capacity());
            }
            self.thread_pool.install(|| {
                slots
                    .par_iter_mut()
                    .zip(rows.par_iter_mut())
                    .zip(requests.par_iter_mut())
                    .map(|((slot, row), request)| match request.take() {
                        Some(request) => init_slot_worker(slot, row, request, version),
                        None => InitOutcome::default(),
                    })
                    .collect_into_vec(&mut init_outcomes);
            });
            self.init_requests = requests;
            // Keep only slots that are still FREE (including instant-completion slots).
            let mut free = std::mem::take(&mut self.free_slots);
            free.retain(|&idx| slots[idx].phase == SLOT_PHASE_FREE);
            self.free_slots = free;
            self.slots = slots;
            for outcome in &init_outcomes {
                if let Some(completed) = outcome.completed {
                    report.completed.push(completed);
                }
                report.guard_overrides += outcome.guard_overrides;
                report.initialized += usize::from(outcome.active);
            }
            self.init_outcomes = init_outcomes;
            self.active_slots = self.slots.len() - self.free_slots.len();
        }
        // All slots that remain FREE get a safe dummy row exactly once (dummy legal bit
        // at action type 0). Consecutive steps that leave a slot FREE skip the full-row
        // clear because its observation buffers are already clean.
        let free_len = self.free_slots.len();
        for i in 0..free_len {
            let slot_idx = self.free_slots[i];
            let slot = &mut self.slots[slot_idx];
            if slot.phase == SLOT_PHASE_FREE && !slot.row_is_clean_free {
                write_free_row(&mut rows[slot_idx], slot.generation);
                slot.row_is_clean_free = true;
            }
        }
        self.active_slots = self.slots.len() - self.free_slots.len();
        report.init_ms += t_init.elapsed().as_secs_f64() * 1000.0;
    }
}

#[derive(Default, Clone, Copy)]
struct InitOutcome {
    completed: Option<CompletedRollout>,
    guard_overrides: usize,
    active: bool,
}

fn consume_slot(
    slot: &mut PoolSlot,
    row: &mut SlotObsRowMut<'_>,
    slot_idx: usize,
    actions: &ActionRows<'_>,
    version: TokenVersion,
) -> SlotStepOutcome {
    match slot.phase {
        SLOT_PHASE_FREE => SlotStepOutcome::default(),
        SLOT_PHASE_AWAIT_PWIN => {
            let score = actions.p_win[slot_idx];
            let (final_score_ratio, single_blind_cleared) =
                slot.world.as_ref().map_or((0.0, false), |world| {
                    (
                        world_final_score_ratio(world),
                        world_single_blind_cleared(world, slot.mode, slot.result_status),
                    )
                });
            let completed = CompletedRollout {
                task_id: slot.task_id,
                candidate_idx: slot.candidate_idx,
                rollout_k: slot.rollout_k,
                status: slot.result_status,
                score,
                final_score_ratio,
                single_blind_cleared,
            };
            slot.phase = SLOT_PHASE_FREE;
            slot.world = None;
            SlotStepOutcome {
                completed: Some(completed),
                freed: true,
                ..SlotStepOutcome::default()
            }
        }
        SLOT_PHASE_RUNNING => {
            if actions.action_gen[slot_idx] != slot.generation {
                if let Some(world) = slot.world.as_ref() {
                    write_world_row(
                        world,
                        row,
                        version,
                        SLOT_PHASE_RUNNING,
                        slot.generation,
                        true,
                    );
                }
                return SlotStepOutcome {
                    stale: 1,
                    ..SlotStepOutcome::default()
                };
            }
            let Some(world) = slot.world.as_mut() else {
                slot.phase = SLOT_PHASE_FREE;
                return SlotStepOutcome {
                    freed: true,
                    ..SlotStepOutcome::default()
                };
            };
            let _ = step_world_pointer(
                world,
                actions.action_types[slot_idx],
                actions.entity_slots[slot_idx],
                actions.card_masks[slot_idx],
                actions.target_masks[slot_idx],
                slot.mode,
                version,
                slot.max_play_actions,
                slot.max_steps,
                slot.deadline,
            );
            let guard_override = usize::from(world.last_guard_overridden);
            match world.status {
                CL_STATUS_RUNNING => {
                    write_world_row(
                        world,
                        row,
                        version,
                        SLOT_PHASE_RUNNING,
                        slot.generation,
                        true,
                    );
                    SlotStepOutcome {
                        guard_overrides: guard_override,
                        ..SlotStepOutcome::default()
                    }
                }
                CL_STATUS_CLEARED => {
                    slot.phase = SLOT_PHASE_AWAIT_PWIN;
                    slot.result_status = CL_STATUS_CLEARED;
                    write_world_row(
                        world,
                        row,
                        version,
                        SLOT_PHASE_AWAIT_PWIN,
                        slot.generation,
                        false,
                    );
                    SlotStepOutcome {
                        guard_overrides: guard_override,
                        ..SlotStepOutcome::default()
                    }
                }
                CL_STATUS_ABORTED if world.snap.is_some() => {
                    slot.phase = SLOT_PHASE_AWAIT_PWIN;
                    slot.result_status = CL_STATUS_ABORTED;
                    write_world_row(
                        world,
                        row,
                        version,
                        SLOT_PHASE_AWAIT_PWIN,
                        slot.generation,
                        false,
                    );
                    SlotStepOutcome {
                        guard_overrides: guard_override,
                        ..SlotStepOutcome::default()
                    }
                }
                status => {
                    let score = if status == CL_STATUS_INVALID {
                        f32::NAN
                    } else {
                        0.0
                    };
                    let final_score_ratio = world_final_score_ratio(world);
                    let single_blind_cleared = world_single_blind_cleared(world, slot.mode, status);
                    let completed = CompletedRollout {
                        task_id: slot.task_id,
                        candidate_idx: slot.candidate_idx,
                        rollout_k: slot.rollout_k,
                        status,
                        score,
                        final_score_ratio,
                        single_blind_cleared,
                    };
                    slot.phase = SLOT_PHASE_FREE;
                    slot.world = None;
                    SlotStepOutcome {
                        completed: Some(completed),
                        guard_overrides: guard_override,
                        freed: true,
                        ..SlotStepOutcome::default()
                    }
                }
            }
        }
        _ => SlotStepOutcome::default(),
    }
}

fn init_slot_worker(
    slot: &mut PoolSlot,
    row: &mut SlotObsRowMut<'_>,
    request: WorldRequest,
    version: TokenVersion,
) -> InitOutcome {
    let spec = request.spec;
    let budget_ms = spec.budget_ms;
    let deadline = if budget_ms.is_finite() && budget_ms > 0.0 {
        Instant::now() + Duration::from_secs_f64(budget_ms / 1000.0)
    } else {
        Instant::now()
    };
    slot.generation = slot.generation.wrapping_add(1);
    slot.task_id = request.task_id;
    slot.candidate_idx = request.candidate_idx;
    slot.rollout_k = request.rollout_k;
    slot.mode = spec.mode;
    slot.max_play_actions = spec.max_play_actions;
    slot.max_steps = spec.max_steps;
    slot.deadline = deadline;
    slot.result_status = 0;
    slot.phase = SLOT_PHASE_FREE;
    slot.world = None;
    slot.row_is_clean_free = false;

    let candidate_idx = usize::from(request.candidate_idx);
    if candidate_idx >= spec.max_candidates {
        return InitOutcome {
            completed: Some(CompletedRollout {
                task_id: request.task_id,
                candidate_idx: request.candidate_idx,
                rollout_k: request.rollout_k,
                status: CL_STATUS_INVALID,
                score: f32::NAN,
                final_score_ratio: 0.0,
                single_blind_cleared: false,
            }),
            guard_overrides: 0,
            active: false,
        };
    }
    let native_k = candidate_idx
        .saturating_mul(spec.worlds_per_candidate)
        .saturating_add(usize::from(request.rollout_k));
    let world_seed = if spec.world_seeds.is_empty() {
        None
    } else {
        spec.world_seeds
            .get(usize::from(request.rollout_k))
            .map(String::as_str)
    };
    let at = spec.action_types[candidate_idx];
    let entity_slot = spec.entity_slots[candidate_idx];
    let card_mask = spec.card_masks[candidate_idx];
    let target_mask = spec.target_masks[candidate_idx];
    let base = &spec.base;
    let init_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        #[cfg(test)]
        if std::mem::take(&mut slot.panic_next_init) {
            panic!("injected closed-loop pool init panic");
        }
        init_rollout_world(
            base,
            version,
            spec.mode,
            at,
            entity_slot,
            card_mask,
            target_mask,
            native_k,
            world_seed,
            spec.max_play_actions,
            spec.max_steps,
            deadline,
            &mut slot.leaf_scratch,
        )
    }));
    let Ok(world) = init_result else {
        return InitOutcome {
            completed: Some(CompletedRollout {
                task_id: request.task_id,
                candidate_idx: request.candidate_idx,
                rollout_k: request.rollout_k,
                status: CL_STATUS_ABORTED,
                score: 0.0,
                final_score_ratio: 0.0,
                single_blind_cleared: false,
            }),
            guard_overrides: 0,
            active: false,
        };
    };
    let guard_overrides = world.guard_overrides as usize;
    let init_final_score_ratio = world_final_score_ratio(&world);
    let init_single_blind_cleared = world_single_blind_cleared(&world, spec.mode, world.status);
    match world.status {
        CL_STATUS_RUNNING => {
            write_world_row(
                &world,
                row,
                version,
                SLOT_PHASE_RUNNING,
                slot.generation,
                true,
            );
            slot.phase = SLOT_PHASE_RUNNING;
            slot.world = Some(world);
            InitOutcome {
                completed: None,
                guard_overrides,
                active: true,
            }
        }
        CL_STATUS_CLEARED => {
            write_world_row(
                &world,
                row,
                version,
                SLOT_PHASE_AWAIT_PWIN,
                slot.generation,
                false,
            );
            slot.phase = SLOT_PHASE_AWAIT_PWIN;
            slot.result_status = CL_STATUS_CLEARED;
            slot.world = Some(world);
            InitOutcome {
                completed: None,
                guard_overrides,
                active: true,
            }
        }
        CL_STATUS_ABORTED if world.snap.is_some() => {
            write_world_row(
                &world,
                row,
                version,
                SLOT_PHASE_AWAIT_PWIN,
                slot.generation,
                false,
            );
            slot.phase = SLOT_PHASE_AWAIT_PWIN;
            slot.result_status = CL_STATUS_ABORTED;
            slot.world = Some(world);
            InitOutcome {
                completed: None,
                guard_overrides,
                active: true,
            }
        }
        status => InitOutcome {
            completed: Some(CompletedRollout {
                task_id: request.task_id,
                candidate_idx: request.candidate_idx,
                rollout_k: request.rollout_k,
                status,
                score: if status == CL_STATUS_INVALID {
                    f32::NAN
                } else {
                    0.0
                },
                final_score_ratio: init_final_score_ratio,
                single_blind_cleared: init_single_blind_cleared,
            }),
            guard_overrides,
            active: false,
        },
    }
}

fn clear_row(row: &mut SlotObsRowMut<'_>) {
    row.slot_state.fill(0);
    row.slot_gen.fill(0);
    row.global.fill(0.0);
    row.group.fill(0.0);
    row.cat.fill(0);
    row.pad.fill(0);
    row.physics.fill(0.0);
    row.at_mask.fill(0);
    row.entity_mask.fill(0);
    row.card_active.fill(0);
    row.card_min.fill(0);
    row.card_max.fill(0);
    row.card_allowed.fill(0);
    row.card_forced.fill(0);
    row.play_masks.fill(0);
    row.play_feats.fill(0.0);
    row.play_counts.fill(0);
    row.disc_masks.fill(0);
    row.disc_feats.fill(0.0);
    row.disc_counts.fill(0);
}

fn write_free_row(row: &mut SlotObsRowMut<'_>, generation: u32) {
    clear_row(row);
    row.slot_state[0] = SLOT_PHASE_FREE;
    row.slot_gen[0] = generation;
    // Dummy legal action type 0 prevents an all-masked fp32 policy distribution.
    if let Some(first) = row.at_mask.first_mut() {
        *first = 1;
    }
}

fn write_world_row(
    world: &RolloutWorld,
    row: &mut SlotObsRowMut<'_>,
    version: TokenVersion,
    state: u8,
    generation: u32,
    policy_active: bool,
) {
    row.slot_state[0] = state;
    row.slot_gen[0] = generation;

    let g_dim = version.global_dim();
    let grp_dim = version.group_flat_dim();
    let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
    // Token/physics buffers are fully overwritten below; only policy/subset fields
    // are state-dependent and must be cleared/populated accordingly.
    row.global[..g_dim].copy_from_slice(&world.token.global[..g_dim]);
    row.group[..grp_dim].copy_from_slice(&world.token.group_feats[..grp_dim]);
    row.cat[..cat_stride].copy_from_slice(&world.token.cat_ids[..cat_stride]);
    row.pad[..TOKEN_SEQ_LEN].copy_from_slice(&world.token.pad_mask[..TOKEN_SEQ_LEN]);
    row.physics
        .copy_from_slice(world.physics_summary.as_slice());

    if !policy_active {
        // AWAIT_PWIN rows only need calibrated p_win; policy/subset heads are ignored.
        // Clear every policy-dependent field in one place and install the dummy legal
        // action-type 0 bit so fp32 masked distributions never see an all-masked row.
        row.at_mask.fill(0);
        if let Some(first) = row.at_mask.first_mut() {
            *first = 1;
        }
        row.entity_mask.fill(0);
        row.card_active.fill(0);
        row.card_min.fill(0);
        row.card_max.fill(0);
        row.card_allowed.fill(0);
        row.card_forced.fill(0);
        row.play_masks.fill(0);
        row.play_feats.fill(0.0);
        row.play_counts.fill(0);
        row.disc_masks.fill(0);
        row.disc_feats.fill(0.0);
        row.disc_counts.fill(0);
        return;
    }

    let empty_pm = balatro_core::pointer::PointerMask::default();
    let pm = world.pointer_mask.as_ref().unwrap_or(&empty_pm);
    let action_bits = pm.action_type_mask;
    let mut any_legal = false;
    for t in 0..row.at_mask.len() {
        let bit = if t < NUM_POINTER_ACTION_TYPES {
            let b = u8::from((action_bits >> t) & 1 == 1);
            any_legal |= b == 1;
            b
        } else {
            0
        };
        row.at_mask[t] = bit;
    }
    if !any_legal && let Some(first) = row.at_mask.first_mut() {
        *first = 1;
    }

    let n_card = POINTER_NUM_CARD_ENTITIES;
    let entity_stride = POINTER_ENTITY_SEQ_LEN;
    for (t, &word) in pm
        .entity_mask
        .iter()
        .enumerate()
        .take(NUM_POINTER_ACTION_TYPES)
    {
        let base = t * entity_stride;
        for s in 0..entity_stride {
            row.entity_mask[base + s] = u8::from((word >> s) & 1 == 1);
        }
    }
    // Keep any trailing bytes (if a caller supplied oversized rows) clean.
    let entity_used = NUM_POINTER_ACTION_TYPES * entity_stride;
    if row.entity_mask.len() > entity_used {
        row.entity_mask[entity_used..].fill(0);
    }
    for c in 0..n_card {
        row.card_active[c] = i64::from(pm.card_active[c]);
        row.card_min[c] = i64::from(pm.card_min[c]);
        row.card_max[c] = i64::from(pm.card_max[c]);
        row.card_allowed[c] = i64::from(pm.card_allowed_mask[c]);
        row.card_forced[c] = i64::from(pm.card_forced_mask[c]);
    }

    let selecting = world.snap.as_ref().map(|s| s.phase) == Some(PhaseKind::SelectingHand);
    if selecting {
        let play_items = &world.play_subsets.items;
        let disc_items = &world.disc_subsets;
        let pc = play_items.len().min(SUBSET_MAX);
        if pc < row.play_masks.len() {
            row.play_masks[pc..].fill(0);
        }
        if pc < SUBSET_MAX {
            row.play_feats[pc * SUBSET_FEAT_DIM..].fill(0.0);
        }
        for (k, item) in play_items.iter().take(pc).enumerate() {
            row.play_masks[k] = i64::from(item.mask);
            let dst = &mut row.play_feats[k * SUBSET_FEAT_DIM..(k + 1) * SUBSET_FEAT_DIM];
            dst.copy_from_slice(&item.feats);
        }
        row.play_counts.fill(0);
        row.play_counts[0] = pc as i64;
        let dc = disc_items.len().min(SUBSET_MAX);
        if dc < row.disc_masks.len() {
            row.disc_masks[dc..].fill(0);
        }
        if dc < SUBSET_MAX {
            row.disc_feats[dc * SUBSET_FEAT_DIM..].fill(0.0);
        }
        for (k, item) in disc_items.iter().take(dc).enumerate() {
            row.disc_masks[k] = i64::from(item.mask);
            let dst = &mut row.disc_feats[k * SUBSET_FEAT_DIM..(k + 1) * SUBSET_FEAT_DIM];
            dst.copy_from_slice(&item.feats);
        }
        row.disc_counts.fill(0);
        row.disc_counts[0] = dc as i64;
    } else {
        row.play_masks.fill(0);
        row.play_feats.fill(0.0);
        row.play_counts.fill(0);
        row.disc_masks.fill(0);
        row.disc_feats.fill(0.0);
        row.disc_counts.fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::closed_loop::{CL_STATUS_ABORTED, ClosedLoopMode};
    use crate::eval_arena::NativeEvalArenaCore;
    use balatro_core::physics_summary::ps_idx;
    use balatro_core::token_encoder::{ENTITY_SLOTS, NUM_CAT_FIELDS, TOKEN_SEQ_LEN};

    impl ClosedLoopPool {
        fn arm_next_init_panic(&mut self, slot_idx: usize) {
            self.slots[slot_idx].panic_next_init = true;
        }

        fn arm_next_step_panic(&mut self, slot_idx: usize) {
            self.slots[slot_idx]
                .world
                .as_mut()
                .expect("slot world must be initialized")
                .panic_next_step = true;
        }
    }

    struct TestRows {
        slot_state: Vec<u8>,
        slot_gen: Vec<u32>,
        global: Vec<f32>,
        group: Vec<f32>,
        cat: Vec<i64>,
        pad: Vec<u8>,
        physics: Vec<f32>,
        at_mask: Vec<u8>,
        entity_mask: Vec<u8>,
        card_active: Vec<i64>,
        card_min: Vec<i64>,
        card_max: Vec<i64>,
        card_allowed: Vec<i64>,
        card_forced: Vec<i64>,
        play_masks: Vec<i64>,
        play_feats: Vec<f32>,
        play_counts: Vec<i64>,
        disc_masks: Vec<i64>,
        disc_feats: Vec<f32>,
        disc_counts: Vec<i64>,
    }

    impl TestRows {
        fn new(n: usize, version: TokenVersion) -> Self {
            let g_dim = version.global_dim();
            let grp_dim = version.group_flat_dim();
            let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
            let feat_len = SUBSET_MAX * SUBSET_FEAT_DIM;
            Self {
                slot_state: vec![0; n],
                slot_gen: vec![0; n],
                global: vec![0.0; n * g_dim],
                group: vec![0.0; n * grp_dim],
                cat: vec![0; n * cat_stride],
                pad: vec![0; n * TOKEN_SEQ_LEN],
                physics: vec![0.0; n * 64],
                at_mask: vec![0; n * NUM_POINTER_ACTION_TYPES],
                entity_mask: vec![0; n * NUM_POINTER_ACTION_TYPES * POINTER_ENTITY_SEQ_LEN],
                card_active: vec![0; n * POINTER_NUM_CARD_ENTITIES],
                card_min: vec![0; n * POINTER_NUM_CARD_ENTITIES],
                card_max: vec![0; n * POINTER_NUM_CARD_ENTITIES],
                card_allowed: vec![0; n * POINTER_NUM_CARD_ENTITIES],
                card_forced: vec![0; n * POINTER_NUM_CARD_ENTITIES],
                play_masks: vec![0; n * SUBSET_MAX],
                play_feats: vec![0.0; n * feat_len],
                play_counts: vec![0; n],
                disc_masks: vec![0; n * SUBSET_MAX],
                disc_feats: vec![0.0; n * feat_len],
                disc_counts: vec![0; n],
            }
        }

        #[allow(clippy::chunks_exact_to_as_chunks)]
        fn rows_mut(&mut self, n: usize, version: TokenVersion) -> Vec<SlotObsRowMut<'_>> {
            let g_dim = version.global_dim();
            let grp_dim = version.group_flat_dim();
            let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
            let feat_len = SUBSET_MAX * SUBSET_FEAT_DIM;
            let mut slot_state = self.slot_state.chunks_exact_mut(1);
            let mut slot_gen = self.slot_gen.chunks_exact_mut(1);
            let mut global = self.global.chunks_exact_mut(g_dim);
            let mut group = self.group.chunks_exact_mut(grp_dim);
            let mut cat = self.cat.chunks_exact_mut(cat_stride);
            let mut pad = self.pad.chunks_exact_mut(TOKEN_SEQ_LEN);
            let mut physics = self.physics.chunks_exact_mut(64);
            let mut at_mask = self.at_mask.chunks_exact_mut(NUM_POINTER_ACTION_TYPES);
            let mut entity_mask = self
                .entity_mask
                .chunks_exact_mut(NUM_POINTER_ACTION_TYPES * POINTER_ENTITY_SEQ_LEN);
            let mut card_active = self.card_active.chunks_exact_mut(POINTER_NUM_CARD_ENTITIES);
            let mut card_min = self.card_min.chunks_exact_mut(POINTER_NUM_CARD_ENTITIES);
            let mut card_max = self.card_max.chunks_exact_mut(POINTER_NUM_CARD_ENTITIES);
            let mut card_allowed = self
                .card_allowed
                .chunks_exact_mut(POINTER_NUM_CARD_ENTITIES);
            let mut card_forced = self.card_forced.chunks_exact_mut(POINTER_NUM_CARD_ENTITIES);
            let mut play_masks = self.play_masks.chunks_exact_mut(SUBSET_MAX);
            let mut play_feats = self.play_feats.chunks_exact_mut(feat_len);
            let mut play_counts = self.play_counts.chunks_exact_mut(1);
            let mut disc_masks = self.disc_masks.chunks_exact_mut(SUBSET_MAX);
            let mut disc_feats = self.disc_feats.chunks_exact_mut(feat_len);
            let mut disc_counts = self.disc_counts.chunks_exact_mut(1);
            (0..n)
                .map(|_| SlotObsRowMut {
                    slot_state: slot_state.next().unwrap(),
                    slot_gen: slot_gen.next().unwrap(),
                    global: global.next().unwrap(),
                    group: group.next().unwrap(),
                    cat: cat.next().unwrap(),
                    pad: pad.next().unwrap(),
                    physics: physics.next().unwrap(),
                    at_mask: at_mask.next().unwrap(),
                    entity_mask: entity_mask.next().unwrap(),
                    card_active: card_active.next().unwrap(),
                    card_min: card_min.next().unwrap(),
                    card_max: card_max.next().unwrap(),
                    card_allowed: card_allowed.next().unwrap(),
                    card_forced: card_forced.next().unwrap(),
                    play_masks: play_masks.next().unwrap(),
                    play_feats: play_feats.next().unwrap(),
                    play_counts: play_counts.next().unwrap(),
                    disc_masks: disc_masks.next().unwrap(),
                    disc_feats: disc_feats.next().unwrap(),
                    disc_counts: disc_counts.next().unwrap(),
                })
                .collect()
        }
    }

    fn arena_at_start() -> NativeEvalArenaCore {
        NativeEvalArenaCore::new_with_order_and_back(
            1,
            0,
            "POOL_UNIT_".to_string(),
            1,
            1,
            1,
            200,
            36,
            false,
            false,
            TokenVersion::V9AllDeck,
            None,
        )
        .expect("arena init")
    }

    fn make_task(arena: &NativeEvalArenaCore) -> ClosedLoopTaskSpec {
        arena
            .create_closed_loop_task(
                0,
                ClosedLoopMode::Combat,
                &[0],
                &[0],
                &[0],
                &[0],
                1,
                1,
                4,
                32,
                60000.0,
                0,
                0,
                0,
            )
            .expect("task")
    }

    #[test]
    fn test_pool_init_panic_is_isolated_to_one_slot() {
        let arena = arena_at_start();
        let version = TokenVersion::V9AllDeck;
        let mut pool = ClosedLoopPool::new(PoolConfig {
            capacity: 1,
            obs_version: version,
            rayon_threads: 1,
            seed_max_index: 1999,
        })
        .expect("pool");
        pool.enqueue_task(make_task(&arena)).expect("enqueue");
        let mut rows_buf = TestRows::new(1, version);
        let mut rows = rows_buf.rows_mut(1, version);
        pool.arm_next_init_panic(0);
        let mut report = StepReport::default();
        let active = pool.initial_fill(&mut rows, &mut report).expect("fill");
        assert_eq!(active, 0);
        assert_eq!(report.completed.len(), 1);
        assert_eq!(report.completed[0].status, CL_STATUS_ABORTED);
        assert_eq!(report.completed[0].score, 0.0);
        assert_eq!(pool.active_slot_states(), vec![SLOT_PHASE_FREE]);
    }

    #[test]
    fn test_pool_step_panic_becomes_aborted_await_pwin_leaf() {
        let arena = arena_at_start();
        let version = TokenVersion::V9AllDeck;
        let mut pool = ClosedLoopPool::new(PoolConfig {
            capacity: 1,
            obs_version: version,
            rayon_threads: 1,
            seed_max_index: 1999,
        })
        .expect("pool");
        pool.enqueue_task(make_task(&arena)).expect("enqueue");
        let mut rows_buf = TestRows::new(1, version);
        let mut rows = rows_buf.rows_mut(1, version);
        let mut report = StepReport::default();
        assert_eq!(pool.initial_fill(&mut rows, &mut report).expect("fill"), 1);
        let slot_generation = rows[0].slot_gen[0];
        assert_eq!(rows[0].slot_state[0], SLOT_PHASE_RUNNING);
        pool.arm_next_step_panic(0);
        let actions = ActionRows {
            action_types: &[0],
            entity_slots: &[0],
            card_masks: &[0],
            target_masks: &[0],
            action_gen: &[slot_generation],
            p_win: &[0.0],
        };
        let mut step_report = StepReport::default();
        pool.step_and_refill(&mut rows, actions, &mut step_report)
            .expect("step");
        assert!(step_report.completed.is_empty());
        assert_eq!(step_report.active_slots, 1);
        assert_eq!(rows[0].slot_state[0], SLOT_PHASE_AWAIT_PWIN);
        assert_eq!(pool.active_slot_states(), vec![SLOT_PHASE_AWAIT_PWIN]);
        let finish_actions = ActionRows {
            action_types: &[0],
            entity_slots: &[0],
            card_masks: &[0],
            target_masks: &[0],
            action_gen: &[slot_generation],
            p_win: &[0.42],
        };
        let mut finish_report = StepReport::default();
        pool.step_and_refill(&mut rows, finish_actions, &mut finish_report)
            .expect("finish");
        assert!(report.init_ms.is_finite() && report.init_ms >= 0.0);
        assert!(step_report.step_ms.is_finite() && step_report.step_ms >= 0.0);
        assert!(step_report.init_ms.is_finite() && step_report.init_ms >= 0.0);
        assert!(finish_report.step_ms.is_finite() && finish_report.step_ms >= 0.0);
        assert!(finish_report.init_ms.is_finite() && finish_report.init_ms >= 0.0);
        assert_eq!(finish_report.completed.len(), 1);
        assert_eq!(finish_report.completed[0].status, CL_STATUS_ABORTED);
        assert!((finish_report.completed[0].score - 0.42).abs() < 1e-6);
        assert_eq!(pool.active_slot_states(), vec![SLOT_PHASE_FREE]);
    }
    fn run_snapshot_initial_fill(
        snapshot_json: &str,
        action_types: &[u8],
        world_seeds: &[String],
    ) -> TestRows {
        let version = TokenVersion::V9AllDeck;
        let max_candidates = action_types.len();
        let worlds = world_seeds.len();
        let task = snapshot_closed_loop_task(
            snapshot_json,
            ClosedLoopMode::Combat,
            action_types,
            &vec![0u8; max_candidates],
            &vec![0u32; max_candidates],
            &vec![0u32; max_candidates],
            max_candidates,
            worlds,
            4,
            32,
            60000.0,
            0,
            0,
            0,
            world_seeds,
        )
        .expect("snapshot task");
        let mut pool = ClosedLoopPool::new(PoolConfig {
            capacity: max_candidates * worlds,
            obs_version: version,
            rayon_threads: 1,
            seed_max_index: 1999,
        })
        .expect("pool");
        pool.enqueue_task(task).expect("enqueue snapshot task");
        let mut rows_buf = TestRows::new(max_candidates * worlds, version);
        {
            let mut rows = rows_buf.rows_mut(max_candidates * worlds, version);
            let mut report = StepReport::default();
            let active = pool
                .initial_fill(&mut rows, &mut report)
                .expect("initial fill");
            assert_eq!(active, max_candidates * worlds);
            assert!(report.completed.is_empty());
        }
        rows_buf
    }

    #[test]
    fn test_snapshot_pool_task_validates_world_seeds_and_pairs_worlds_across_candidates() {
        let arena = arena_at_start();
        let snapshot_json = arena
            .capture_public_snapshot_json(0, None)
            .expect("capture snapshot");
        let world_seeds = vec!["FRESH_WORLD_A".to_string(), "FRESH_WORLD_B".to_string()];
        let bad_dup = vec!["FRESH_WORLD_A".to_string(), "FRESH_WORLD_A".to_string()];
        let bad_len = vec!["FRESH_WORLD_A".to_string()];
        let base_args = (
            &snapshot_json,
            ClosedLoopMode::Combat,
            &[0u8, 0u8][..],
            &[0u8, 0u8][..],
            &[0u32, 0u32][..],
            &[0u32, 0u32][..],
            2usize,
            2usize,
        );
        assert!(
            snapshot_closed_loop_task(
                base_args.0,
                base_args.1,
                base_args.2,
                base_args.3,
                base_args.4,
                base_args.5,
                base_args.6,
                base_args.7,
                4,
                32,
                60000.0,
                0,
                0,
                0,
                &bad_dup,
            )
            .is_err()
        );
        assert!(
            snapshot_closed_loop_task(
                base_args.0,
                base_args.1,
                base_args.2,
                base_args.3,
                base_args.4,
                base_args.5,
                base_args.6,
                base_args.7,
                4,
                32,
                60000.0,
                0,
                0,
                0,
                &bad_len,
            )
            .is_err()
        );
        assert!(
            snapshot_closed_loop_task(
                "not-json",
                ClosedLoopMode::Combat,
                &[0u8],
                &[0u8],
                &[0u32],
                &[0u32],
                1,
                1,
                4,
                32,
                60000.0,
                0,
                0,
                0,
                &["FRESH_WORLD_A".to_string()],
            )
            .is_err()
        );
        // Legacy Game-base tasks reject explicit world_seeds.
        let mut legacy = make_task(&arena);
        legacy.world_seeds = world_seeds.clone();
        let mut pool = ClosedLoopPool::new(PoolConfig {
            capacity: 1,
            obs_version: TokenVersion::V9AllDeck,
            rayon_threads: 1,
            seed_max_index: 1999,
        })
        .expect("pool");
        assert!(pool.enqueue_task(legacy).is_err());

        // Two candidates share the exact same restore world seeds (paired CRN):
        // same action + same world seed must give bit-identical initial rows.
        let rows = run_snapshot_initial_fill(&snapshot_json, &[0u8, 0u8], &world_seeds);
        let g_dim = TokenVersion::V9AllDeck.global_dim();
        let grp_dim = TokenVersion::V9AllDeck.group_flat_dim();
        let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
        let g_rows = rows.global.chunks_exact(g_dim).collect::<Vec<_>>();
        let grp_rows = rows.group.chunks_exact(grp_dim).collect::<Vec<_>>();
        let cat_rows = rows.cat.chunks_exact(cat_stride).collect::<Vec<_>>();
        let (pad_rows, _) = rows.pad.as_chunks::<TOKEN_SEQ_LEN>();
        let (ps_rows, _) = rows.physics.as_chunks::<64>();
        let (at_rows, _) = rows.at_mask.as_chunks::<NUM_POINTER_ACTION_TYPES>();
        for (equal, label) in [
            (g_rows[0] == g_rows[2], "global w0"),
            (g_rows[1] == g_rows[3], "global w1"),
            (grp_rows[0] == grp_rows[2], "group w0"),
            (grp_rows[1] == grp_rows[3], "group w1"),
            (cat_rows[0] == cat_rows[2], "cat w0"),
            (cat_rows[1] == cat_rows[3], "cat w1"),
            (pad_rows[0] == pad_rows[2], "pad w0"),
            (pad_rows[1] == pad_rows[3], "pad w1"),
            (ps_rows[0] == ps_rows[2], "physics w0"),
            (ps_rows[1] == ps_rows[3], "physics w1"),
            (at_rows[0] == at_rows[2], "at_mask w0"),
            (at_rows[1] == at_rows[3], "at_mask w1"),
        ] {
            assert!(
                equal,
                "{label}: candidate worlds must share paired CRN restore seeds"
            );
        }
        // Same snapshot + same world_seeds are deterministic across independent pools.
        let rows_again = run_snapshot_initial_fill(&snapshot_json, &[0u8, 0u8], &world_seeds);
        assert_eq!(rows.global, rows_again.global);
        assert_eq!(rows.group, rows_again.group);
        assert_eq!(rows.cat, rows_again.cat);
        assert_eq!(rows.pad, rows_again.pad);
        assert_eq!(rows.physics, rows_again.physics);
        // Different world seeds must yield different hidden-world continuations (public tokens
        // include the dealt hand after SelectBlind).
        let other_seeds = vec!["FRESH_WORLD_C".to_string(), "FRESH_WORLD_D".to_string()];
        let rows_other = run_snapshot_initial_fill(&snapshot_json, &[0u8, 0u8], &other_seeds);
        assert_eq!(rows.global.len(), rows_other.global.len());
        assert!(
            rows.global != rows_other.global
                || rows.group != rows_other.group
                || rows.cat != rows_other.cat,
            "different world seeds must produce different hidden-world observations"
        );
    }

    #[test]
    fn test_pool_await_pwin_and_free_row_invariants() {
        let version = TokenVersion::V9AllDeck;
        let mut rows_buf = TestRows::new(1, version);
        let mut rows = rows_buf.rows_mut(1, version);
        let mut world = RolloutWorld::empty(version, CL_STATUS_CLEARED);
        world.token.pad_mask[0] = 0;
        world.token.global[0] = 0.25;
        world.token.group_feats[0] = -0.5;
        world.token.cat_ids[0] = 7;
        world.token.pad_mask[1] = 0;
        world.physics_summary.set(ps_idx::DOLLARS_100, 0.42);
        write_world_row(
            &world,
            &mut rows[0],
            version,
            SLOT_PHASE_AWAIT_PWIN,
            9,
            false,
        );
        assert_eq!(rows[0].slot_state[0], SLOT_PHASE_AWAIT_PWIN);
        assert_eq!(rows[0].slot_gen[0], 9);
        assert_eq!(rows[0].at_mask[0], 1);
        assert!(rows[0].at_mask[1..].iter().all(|&v| v == 0));
        assert!(rows[0].entity_mask.iter().all(|&v| v == 0));
        assert!(rows[0].card_active.iter().all(|&v| v == 0));
        assert!(rows[0].card_allowed.iter().all(|&v| v == 0));
        assert!(rows[0].play_masks.iter().all(|&v| v == 0));
        assert!(rows[0].play_feats.iter().all(|&v| v == 0.0));
        assert!(rows[0].disc_masks.iter().all(|&v| v == 0));
        assert!(rows[0].disc_feats.iter().all(|&v| v == 0.0));
        assert_eq!(rows[0].global[0], 0.25);
        assert_eq!(rows[0].group[0], -0.5);
        assert_eq!(rows[0].cat[0], 7);
        assert_eq!(rows[0].pad[0], 0);
        assert_eq!(rows[0].pad[1], 0);
        assert_eq!(rows[0].physics[ps_idx::DOLLARS_100], 0.42);

        write_free_row(&mut rows[0], 11);
        assert_eq!(rows[0].slot_state[0], SLOT_PHASE_FREE);
        assert_eq!(rows[0].slot_gen[0], 11);
        assert_eq!(rows[0].at_mask[0], 1);
        assert!(rows[0].at_mask[1..].iter().all(|&v| v == 0));
        assert!(rows[0].global.iter().all(|&v| v == 0.0));
        assert!(rows[0].physics.iter().all(|&v| v == 0.0));
        assert!(rows[0].play_masks.iter().all(|&v| v == 0));
        assert!(rows[0].disc_feats.iter().all(|&v| v == 0.0));
    }
}
