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

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use balatro_core::PhaseKind;
use balatro_core::pointer::{
    NUM_POINTER_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN, POINTER_NUM_CARD_ENTITIES,
};
use balatro_core::token_encoder::{ENTITY_SLOTS, NUM_CAT_FIELDS, TOKEN_SEQ_LEN, TokenVersion};
use balatro_solver::{SUBSET_FEAT_DIM, SUBSET_MAX};
use rayon::prelude::*;

use crate::closed_loop::{
    CL_STATUS_ABORTED, CL_STATUS_CLEARED, CL_STATUS_INVALID, CL_STATUS_RUNNING, ClosedLoopBase,
    ClosedLoopMode, RolloutWorld, init_rollout_world, step_world_pointer,
};
use crate::lookahead::LookaheadLeafScratch;
use crate::{
    MAX_CLOSED_LOOP_WORLDS, MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE, MAX_LOOKAHEAD_CANDIDATES,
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
    pub seed_max_index: u16,
}

pub struct ClosedLoopTaskSpec {
    pub seed_index: u16,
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
}

#[derive(Clone, Copy, Debug)]
pub struct CompletedRollout {
    pub task_id: TaskId,
    pub candidate_idx: u8,
    pub rollout_k: u16,
    pub status: u8,
    pub score: f32,
}

#[derive(Default, Debug)]
pub struct StepReport {
    pub completed: Vec<CompletedRollout>,
    pub stale_actions: usize,
    pub initialized: usize,
    pub active_slots: usize,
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
        }
    }
}

pub struct ClosedLoopPool {
    config: PoolConfig,
    slots: Vec<PoolSlot>,
    tasks: Vec<Option<TaskState>>,
    pending: VecDeque<usize>,
    thread_pool: rayon::ThreadPool,
}

impl ClosedLoopPool {
    pub fn new(config: PoolConfig) -> Result<Self, String> {
        if config.capacity == 0 {
            return Err("closed-loop pool capacity must be > 0".to_string());
        }
        let threads = config.rayon_threads.max(1);
        let capacity = config.capacity;
        let thread_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("closed-loop-pool-{i}"))
            .build()
            .map_err(|err| format!("closed-loop pool rayon init failed: {err}"))?;
        Ok(Self {
            config,
            slots: (0..capacity).map(|_| PoolSlot::new()).collect(),
            tasks: Vec::new(),
            pending: VecDeque::new(),
            thread_pool,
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
        }
        self.fill_free_slots(rows, report);
        report.active_slots = self.active_count();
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
        let version = self.config.obs_version;
        let mut slots = std::mem::take(&mut self.slots);
        let consume_outcomes: Vec<(Vec<CompletedRollout>, usize)> =
            self.thread_pool.install(|| {
                slots
                    .par_iter_mut()
                    .zip(rows.par_iter_mut())
                    .enumerate()
                    .map(|(slot_idx, (slot, row))| {
                        consume_slot(slot, row, slot_idx, &actions, version)
                    })
                    .collect()
            });
        for (completed, stale) in consume_outcomes {
            report.completed.extend(completed);
            report.stale_actions += stale;
        }
        self.slots = slots;

        self.fill_free_slots(rows, report);
        report.active_slots = self.active_count();
        Ok(())
    }

    fn fill_free_slots(&mut self, rows: &mut [SlotObsRowMut<'_>], report: &mut StepReport) {
        let version = self.config.obs_version;
        let n = self.slots.len();
        loop {
            let free_indices: Vec<usize> = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, slot)| slot.phase == SLOT_PHASE_FREE)
                .map(|(idx, _)| idx)
                .collect();
            if free_indices.is_empty() || self.pending.is_empty() {
                break;
            }
            let mut requests: Vec<Option<WorldRequest>> = (0..n).map(|_| None).collect();
            let mut any = false;
            for slot_idx in free_indices {
                match self.claim_next_request() {
                    Some(request) => {
                        requests[slot_idx] = Some(request);
                        any = true;
                    }
                    None => break,
                }
            }
            if !any {
                break;
            }
            let mut slots = std::mem::take(&mut self.slots);
            let init_outcomes: Vec<InitOutcome> = self.thread_pool.install(|| {
                slots
                    .par_iter_mut()
                    .zip(rows.par_iter_mut())
                    .zip(requests.into_par_iter())
                    .map(|((slot, row), request)| match request {
                        Some(request) => init_slot_worker(slot, row, request, version),
                        None => InitOutcome::default(),
                    })
                    .collect()
            });
            self.slots = slots;
            for outcome in init_outcomes {
                report.completed.extend(outcome.completed);
                report.initialized += usize::from(outcome.active);
            }
        }
        // All slots that remain FREE get a safe dummy row (dummy legal bit at action type 0).
        for (slot, row) in self.slots.iter().zip(rows.iter_mut()) {
            if slot.phase == SLOT_PHASE_FREE {
                write_free_row(row, slot.generation);
            }
        }
    }

    fn active_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.phase != SLOT_PHASE_FREE)
            .count()
    }
}

#[derive(Default)]
struct InitOutcome {
    completed: Vec<CompletedRollout>,
    active: bool,
}

fn consume_slot(
    slot: &mut PoolSlot,
    row: &mut SlotObsRowMut<'_>,
    slot_idx: usize,
    actions: &ActionRows<'_>,
    version: TokenVersion,
) -> (Vec<CompletedRollout>, usize) {
    match slot.phase {
        SLOT_PHASE_FREE => (Vec::new(), 0),
        SLOT_PHASE_AWAIT_PWIN => {
            let score = actions.p_win[slot_idx];
            let completed = CompletedRollout {
                task_id: slot.task_id,
                candidate_idx: slot.candidate_idx,
                rollout_k: slot.rollout_k,
                status: slot.result_status,
                score,
            };
            slot.phase = SLOT_PHASE_FREE;
            slot.world = None;
            (vec![completed], 0)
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
                return (Vec::new(), 1);
            }
            let Some(world) = slot.world.as_mut() else {
                slot.phase = SLOT_PHASE_FREE;
                return (Vec::new(), 0);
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
                    (Vec::new(), 0)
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
                    (Vec::new(), 0)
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
                    (Vec::new(), 0)
                }
                status => {
                    let score = if status == CL_STATUS_INVALID {
                        f32::NAN
                    } else {
                        0.0
                    };
                    let completed = CompletedRollout {
                        task_id: slot.task_id,
                        candidate_idx: slot.candidate_idx,
                        rollout_k: slot.rollout_k,
                        status,
                        score,
                    };
                    slot.phase = SLOT_PHASE_FREE;
                    slot.world = None;
                    (vec![completed], 0)
                }
            }
        }
        _ => (Vec::new(), 0),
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

    let candidate_idx = usize::from(request.candidate_idx);
    if candidate_idx >= spec.max_candidates {
        return InitOutcome {
            completed: vec![CompletedRollout {
                task_id: request.task_id,
                candidate_idx: request.candidate_idx,
                rollout_k: request.rollout_k,
                status: CL_STATUS_INVALID,
                score: f32::NAN,
            }],
            active: false,
        };
    }
    let native_k = candidate_idx
        .saturating_mul(spec.worlds_per_candidate)
        .saturating_add(usize::from(request.rollout_k));
    let at = spec.action_types[candidate_idx];
    let entity_slot = spec.entity_slots[candidate_idx];
    let card_mask = spec.card_masks[candidate_idx];
    let target_mask = spec.target_masks[candidate_idx];
    let base = &spec.base;
    let init_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        init_rollout_world(
            base,
            version,
            spec.mode,
            at,
            entity_slot,
            card_mask,
            target_mask,
            native_k,
            spec.max_play_actions,
            spec.max_steps,
            deadline,
            &mut slot.leaf_scratch,
        )
    }));
    let Ok(world) = init_result else {
        return InitOutcome {
            completed: vec![CompletedRollout {
                task_id: request.task_id,
                candidate_idx: request.candidate_idx,
                rollout_k: request.rollout_k,
                status: CL_STATUS_ABORTED,
                score: 0.0,
            }],
            active: false,
        };
    };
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
                completed: Vec::new(),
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
                completed: Vec::new(),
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
                completed: Vec::new(),
                active: true,
            }
        }
        status => InitOutcome {
            completed: vec![CompletedRollout {
                task_id: request.task_id,
                candidate_idx: request.candidate_idx,
                rollout_k: request.rollout_k,
                status,
                score: if status == CL_STATUS_INVALID {
                    f32::NAN
                } else {
                    0.0
                },
            }],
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
    clear_row(row);
    row.slot_state[0] = state;
    row.slot_gen[0] = generation;

    let g_dim = version.global_dim();
    let grp_dim = version.group_flat_dim();
    let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
    row.global[..g_dim].copy_from_slice(&world.token.global[..g_dim]);
    row.group[..grp_dim].copy_from_slice(&world.token.group_feats[..grp_dim]);
    row.cat[..cat_stride].copy_from_slice(&world.token.cat_ids[..cat_stride]);
    row.pad[..TOKEN_SEQ_LEN].copy_from_slice(&world.token.pad_mask[..TOKEN_SEQ_LEN]);
    row.physics
        .copy_from_slice(world.physics_summary.as_slice());

    if !policy_active {
        // AWAIT_PWIN rows only need calibrated p_win; policy/subset heads are ignored.
        if let Some(first) = row.at_mask.first_mut() {
            *first = 1;
        }
        return;
    }

    let empty_pm = balatro_core::pointer::PointerMask::default();
    let pm = world.pointer_mask.as_ref().unwrap_or(&empty_pm);
    let action_bits = pm.action_type_mask;
    let mut any_legal = false;
    for (t, dst) in row
        .at_mask
        .iter_mut()
        .enumerate()
        .take(NUM_POINTER_ACTION_TYPES)
    {
        let bit = u8::from((action_bits >> t) & 1 == 1);
        *dst = bit;
        any_legal |= bit == 1;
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
            if (word >> s) & 1 == 1 {
                row.entity_mask[base + s] = 1;
            }
        }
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
        for (k, item) in play_items.iter().take(pc).enumerate() {
            row.play_masks[k] = i64::from(item.mask);
            let dst = &mut row.play_feats[k * SUBSET_FEAT_DIM..(k + 1) * SUBSET_FEAT_DIM];
            dst.copy_from_slice(&item.feats);
        }
        row.play_counts[0] = pc as i64;
        let dc = disc_items.len().min(SUBSET_MAX);
        for (k, item) in disc_items.iter().take(dc).enumerate() {
            row.disc_masks[k] = i64::from(item.mask);
            let dst = &mut row.disc_feats[k * SUBSET_FEAT_DIM..(k + 1) * SUBSET_FEAT_DIM];
            dst.copy_from_slice(&item.feats);
        }
        row.disc_counts[0] = dc as i64;
    }
}
