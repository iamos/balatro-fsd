//! Anytime chunked public-state-only PIMC core (additive to the synchronous pool).
//!
//! The session restores deterministic paired-CRN hidden worlds from a public
//! `jackdaw.player_view/1` snapshot with the existing closed-loop engine and evaluates the
//! caller's explicit pointer-action candidates. No raw `Game`, hidden deck order, hidden RNG,
//! or strategy heuristic is used. The default rollout horizon is one applied candidate action
//! followed by a public-state leaf value estimate on a single fair scale:
//! - True run win / genuine combat blind clear (engine left `SelectingHand` after the
//!   applied action actually cleared the blind) -> `1.0`.
//! - Phase-boundary `CL_STATUS_CLEARED` in Shop/Pack/Blind modes is **not** terminal value:
//!   all shop/pack/blind candidates are scored by the same public-state potential (money,
//!   owned cards, run capacity, and positive net shop/pack option value), so `NextRound`,
//!   `SkipBlind`, `PickPackCard`, `BuyCard`, `OpenBooster`, `RedeemVoucher` and `Reroll`
//!   are compared on equal terms.
//! - Non-lethal combat `CL_STATUS_RUNNING` uses blind progress plus remaining hands and
//!   discards (with hand consumption priced above discard consumption), so a weak non-lethal
//!   `PlayHand` cannot outrank `Discard`, while a genuine lethal `PlayHand` still scores 1.0.
//! - `CL_STATUS_LOST` / `CL_STATUS_ABORTED` / invalid -> `0.0` (invalid candidate excluded).
//!
//! All non-terminal leaf scores are in `(0, 0.99)`, strictly below a terminal clear.
//!
//! Work is scheduled world-major (every legal candidate sees the same world seed before the
//! next world starts), so cumulative means are paired-CRN and deterministic. Chunks execute at
//! most `chunk_size` candidate-world rollouts and the cancellation flag is polled before/after
//! every chunk and between individual rollouts.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use balatro_core::pointer::NUM_POINTER_ACTION_TYPES;
use balatro_core::token_encoder::TokenVersion;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Card, EditionKind, Extra, ExtraVal};
use jackdaw_core::game::Game;
use jackdaw_core::state::Phase;
use rayon::prelude::*;
use serde_json::Value;

use crate::MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE;
use crate::closed_loop::{
    CL_STATUS_ABORTED, CL_STATUS_CLEARED, CL_STATUS_INVALID, CL_STATUS_LOST, CL_STATUS_RUNNING,
    ClosedLoopBase, ClosedLoopMode, RolloutWorld, init_rollout_world_into, world_cleared_blind,
};
use crate::closed_loop_pool::snapshot_closed_loop_task_from_view;
use crate::lookahead::LookaheadLeafScratch;

pub const DEFAULT_WORLDS_PER_CANDIDATE: usize = 16;
pub const DEFAULT_MAX_PLAY_ACTIONS: u32 = 4;
pub const DEFAULT_MAX_STEPS: u32 = 32;
pub const DEFAULT_BUDGET_MS: f64 = 60_000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PimcAction {
    pub action_type: u8,
    pub entity_slot: u8,
    pub card_mask: u32,
    pub target_mask: u32,
}

/// Thread-safe cooperative cancellation flag shared between Python threads and an in-flight
/// anytime search. `cancel()`/`reset()` are race-free atomic stores; callers should `reset()`
/// before starting a new search rather than concurrently with cancellation they intend to keep.
#[derive(Clone, Debug, Default)]
pub struct AnytimePimcCancel {
    flag: Arc<AtomicBool>,
}

impl AnytimePimcCancel {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub fn reset(&self) {
        self.flag.store(false, Ordering::SeqCst);
    }
}

#[derive(Clone, Debug)]
pub struct AnytimePimcResult {
    /// Candidate index in the caller-supplied candidate list (legal_mask order preserved), or
    /// the first legal candidate before any finite rollout exists.
    pub best_action: i64,
    pub best_action_pointer: (u8, u8, u32, u32),
    pub scores: Vec<f64>,
    pub q_values: Vec<f64>,
    pub rollout_counts: Vec<usize>,
    pub valid_rollout_counts: Vec<usize>,
    pub chunks_done: usize,
    pub rollouts_done: usize,
    pub elapsed_ms: f64,
    pub call_elapsed_ms: f64,
    pub world_init_ms: f64,
    pub eval_ms: f64,
    pub early_stop_check_ms: f64,
    pub chunks_this_call: usize,
    pub rollouts_this_call: usize,
    pub early_stopped: bool,
    pub cancelled: bool,
    pub finished: bool,
    pub top1_top2_margin: f64,
    pub early_stop_reason: Option<String>,
    pub guard_overrides: usize,
    pub total_rollouts: usize,
    pub legal_candidates: usize,
    pub worlds_per_candidate: usize,
}

struct CandidateAcc {
    attempts: usize,
    valid: usize,
    invalid: usize,
    /// Number of valid rollouts whose leaf is a genuine terminal success (true run win or
    /// actual combat blind clear), never a phase-boundary episode status.
    terminal_wins: usize,
    sum_score: f64,
}

impl CandidateAcc {
    fn new() -> Self {
        Self {
            attempts: 0,
            valid: 0,
            invalid: 0,
            terminal_wins: 0,
            sum_score: 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RequestKey {
    view_hash: u64,
    view_bytes: Vec<u8>,
    mode: ClosedLoopMode,
    candidates: Vec<PimcAction>,
    legal: Vec<bool>,
    world_seeds: Vec<String>,
    max_play_actions: u32,
    max_steps: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct UnitOutcome {
    executed: bool,
    cand_idx: usize,
    status: u8,
    guard_overrides: usize,
    score: f64,
    terminal_success: bool,
}

struct ParsedRequest {
    key: RequestKey,
    base: ClosedLoopBase,
    mode: ClosedLoopMode,
    candidates: Vec<PimcAction>,
    legal: Vec<bool>,
    world_seeds: Vec<String>,
    worlds_per_candidate: usize,
    max_play_actions: u32,
    max_steps: u32,
    budget_ms: f64,
}

struct ActiveSearch {
    key: RequestKey,
    base: ClosedLoopBase,
    mode: ClosedLoopMode,
    candidates: Vec<PimcAction>,
    legal: Vec<bool>,
    legal_indices: Vec<usize>,
    world_seeds: Vec<String>,
    worlds_per_candidate: usize,
    max_play_actions: u32,
    max_steps: u32,
    budget_ms: f64,
    next_unit: usize,
    total_units: usize,
    acc: Vec<CandidateAcc>,
    chunks_done: usize,
    rollouts_done: usize,
    elapsed_ms: f64,
    world_init_ms: f64,
    eval_ms: f64,
    early_stop_check_ms: f64,
    guard_overrides: usize,
    early_stopped: bool,
    early_stop_reason: Option<String>,
    forced_best: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct TimingSummary {
    call_elapsed_ms: f64,
    elapsed_ms: f64,
    world_init_ms: f64,
    eval_ms: f64,
    early_stop_check_ms: f64,
}

impl ActiveSearch {
    fn from_parsed(parsed: ParsedRequest) -> Self {
        let m = parsed.candidates.len();
        let legal_indices: Vec<usize> = parsed
            .legal
            .iter()
            .enumerate()
            .filter_map(|(i, &ok)| ok.then_some(i))
            .collect();
        let total_units = legal_indices.len() * parsed.worlds_per_candidate;
        Self {
            key: parsed.key,
            base: parsed.base,
            mode: parsed.mode,
            candidates: parsed.candidates,
            legal: parsed.legal,
            legal_indices,
            world_seeds: parsed.world_seeds,
            worlds_per_candidate: parsed.worlds_per_candidate,
            max_play_actions: parsed.max_play_actions,
            max_steps: parsed.max_steps,
            budget_ms: parsed.budget_ms,
            next_unit: 0,
            total_units,
            acc: (0..m).map(|_| CandidateAcc::new()).collect(),
            chunks_done: 0,
            rollouts_done: 0,
            elapsed_ms: 0.0,
            world_init_ms: 0.0,
            eval_ms: 0.0,
            early_stop_check_ms: 0.0,
            guard_overrides: 0,
            early_stopped: false,
            early_stop_reason: None,
            forced_best: None,
        }
    }

    fn is_finished(&self) -> bool {
        self.early_stopped || self.next_unit >= self.total_units
    }

    fn unit_map(&self, unit_idx: usize) -> (usize, usize) {
        let legal_count = self.legal_indices.len();
        let world_idx = unit_idx / legal_count;
        let cand_idx = self.legal_indices[unit_idx % legal_count];
        (world_idx, cand_idx)
    }

    fn compute_stats(&self) -> (Vec<f64>, i64, f64, usize) {
        let m = self.candidates.len();
        let mut q = vec![f64::NEG_INFINITY; m];
        for (i, acc) in self.acc.iter().enumerate() {
            if self.legal[i] && acc.invalid == 0 && acc.valid > 0 {
                q[i] = acc.sum_score / acc.valid as f64;
            }
        }
        let mut best: Option<(usize, f64)> = None;
        for (i, &ok) in self.legal.iter().enumerate() {
            if !ok || !q[i].is_finite() {
                continue;
            }
            match best {
                Some((_, best_score)) if q[i] <= best_score => {}
                _ => best = Some((i, q[i])),
            }
        }
        let best_idx = if let Some(forced) = self.forced_best {
            forced as i64
        } else if let Some((idx, _)) = best {
            idx as i64
        } else {
            self.legal_indices.first().copied().unwrap_or(0) as i64
        };
        let mut finite: Vec<f64> = self
            .legal
            .iter()
            .enumerate()
            .filter_map(|(i, &ok)| (ok && q[i].is_finite()).then_some(q[i]))
            .collect();
        finite.sort_by(|a, b| b.total_cmp(a));
        let (margin, finite_count) = if finite.len() >= 2 {
            (finite[0] - finite[1], finite.len())
        } else {
            (0.0, finite.len())
        };
        (q, best_idx, margin, finite_count)
    }

    fn all_legal_touched(&self) -> bool {
        self.legal_indices
            .iter()
            .all(|&idx| self.acc[idx].attempts > 0)
    }

    fn evaluate_early_stop(&mut self, early_stop_margin: f64) {
        let k = self.worlds_per_candidate;
        let deterministic = self.legal_indices.iter().copied().find(|&idx| {
            let acc = &self.acc[idx];
            acc.attempts == k && acc.valid == k && acc.invalid == 0 && acc.terminal_wins == k
        });
        if let Some(idx) = deterministic {
            self.forced_best = Some(idx);
            self.early_stopped = true;
            self.early_stop_reason = Some("deterministic_terminal_dominance".to_string());
            return;
        }
        let (_, _, margin, finite_count) = self.compute_stats();
        if finite_count >= 2 && self.all_legal_touched() && margin >= early_stop_margin {
            self.early_stopped = true;
            self.early_stop_reason = Some("margin".to_string());
        }
    }

    fn build_result(
        &self,
        cancelled: bool,
        chunks_this_call: usize,
        rollouts_this_call: usize,
        timings: TimingSummary,
    ) -> AnytimePimcResult {
        let (q, best_idx, margin, _) = self.compute_stats();
        let best_action = best_idx as usize;
        let best_pointer = self
            .candidates
            .get(best_action)
            .copied()
            .map(|a| (a.action_type, a.entity_slot, a.card_mask, a.target_mask))
            .unwrap_or((0, 0, 0, 0));
        let rollout_counts = self.acc.iter().map(|a| a.attempts).collect();
        let valid_rollout_counts = self.acc.iter().map(|a| a.valid).collect();
        AnytimePimcResult {
            best_action: best_idx,
            best_action_pointer: best_pointer,
            scores: q.clone(),
            q_values: q,
            rollout_counts,
            valid_rollout_counts,
            chunks_done: self.chunks_done,
            rollouts_done: self.rollouts_done,
            elapsed_ms: timings.elapsed_ms,
            call_elapsed_ms: timings.call_elapsed_ms,
            world_init_ms: timings.world_init_ms,
            eval_ms: timings.eval_ms,
            early_stop_check_ms: timings.early_stop_check_ms,
            chunks_this_call,
            rollouts_this_call,
            early_stopped: self.early_stopped,
            cancelled,
            finished: self.is_finished(),
            top1_top2_margin: margin,
            early_stop_reason: self.early_stop_reason.clone(),
            guard_overrides: self.guard_overrides,
            total_rollouts: self.total_units,
            legal_candidates: self.legal_indices.len(),
            worlds_per_candidate: self.worlds_per_candidate,
        }
    }
}

pub struct AnytimePimcSession {
    version: TokenVersion,
    seed_max_index: u32,
    rayon_threads: usize,
    thread_pool: Option<rayon::ThreadPool>,
    active: Option<ActiveSearch>,
    world_scratch: RolloutWorld,
    leaf_scratch: LookaheadLeafScratch,
    chunk_outcomes: Vec<UnitOutcome>,
}

impl AnytimePimcSession {
    pub fn new(
        version: TokenVersion,
        seed_max_index: u32,
        rayon_threads: usize,
    ) -> Result<Self, String> {
        if rayon_threads == 0 || rayon_threads > crate::MAX_THREAD_COUNT {
            return Err(format!(
                "anytime PIMC rayon_threads must be in 1..={}, got {rayon_threads}",
                crate::MAX_THREAD_COUNT
            ));
        }
        let thread_pool = if rayon_threads > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(rayon_threads)
                    .stack_size(8 * 1024 * 1024)
                    .thread_name(|i| format!("anytime-pimc-{i}"))
                    .build()
                    .map_err(|err| format!("anytime PIMC rayon init failed: {err}"))?,
            )
        } else {
            None
        };
        Ok(Self {
            version,
            seed_max_index,
            rayon_threads,
            thread_pool,
            active: None,
            world_scratch: RolloutWorld::empty(version, CL_STATUS_INVALID),
            leaf_scratch: LookaheadLeafScratch::default(),
            chunk_outcomes: Vec::new(),
        })
    }

    pub fn rayon_threads(&self) -> usize {
        self.rayon_threads
    }

    /// Drop the active search state while keeping reusable scratch buffers for the next call.
    pub fn reset(&mut self) {
        self.active = None;
    }

    pub fn has_active_search(&self) -> bool {
        self.active.is_some()
    }

    /// Pre-parse and install an active search without running any rollouts.
    ///
    /// Returns `Ok(true)` if an existing unfinished search with an identical request key was
    /// preserved (skipping `PublicSnapshot::from_view`), or `Ok(false)` if a new search was
    /// installed.
    pub fn prepare(
        &mut self,
        obs_payload: &Value,
        legal_mask: Option<&Value>,
    ) -> Result<bool, String> {
        self.prepare_owned(obs_payload.clone(), legal_mask.cloned())
    }

    /// Owned variant of [`Self::prepare`] that avoids top-level `Value` cloning.
    pub fn prepare_owned(
        &mut self,
        obs_payload: Value,
        legal_mask: Option<Value>,
    ) -> Result<bool, String> {
        let active_key = self
            .active
            .as_ref()
            .filter(|active| !active.is_finished())
            .map(|active| &active.key);
        match parse_request_owned(obs_payload, legal_mask, active_key, self.seed_max_index)? {
            ParseOutcome::CacheHit => Ok(true),
            ParseOutcome::NewSearch(parsed) => {
                self.active = Some(ActiveSearch::from_parsed(*parsed));
                Ok(false)
            }
        }
    }

    /// Execute up to `max_chunks` continuation chunks against the already-prepared active
    /// search without re-walking payloads, cloning snapshots, or re-parsing `PlayerView`.
    pub fn run_prepared_chunks(
        &mut self,
        chunk_size: usize,
        max_chunks: usize,
        early_stop_margin: f64,
        cancel: Option<&AnytimePimcCancel>,
    ) -> Result<AnytimePimcResult, String> {
        validate_run_args(chunk_size, early_stop_margin)?;
        if self.active.is_none() {
            return Err("anytime PIMC has no prepared active search".to_string());
        }
        self.run_active_chunks(chunk_size, max_chunks, early_stop_margin, cancel)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_or_run_chunks(
        &mut self,
        obs_payload: &Value,
        legal_mask: Option<&Value>,
        chunk_size: usize,
        max_chunks: usize,
        early_stop_margin: f64,
        cancel: Option<&AnytimePimcCancel>,
    ) -> Result<AnytimePimcResult, String> {
        validate_run_args(chunk_size, early_stop_margin)?;
        let _ = self.prepare(obs_payload, legal_mask)?;
        self.run_active_chunks(chunk_size, max_chunks, early_stop_margin, cancel)
    }

    /// Owned variant of [`Self::start_or_run_chunks`] that avoids top-level `Value` cloning.
    #[allow(clippy::too_many_arguments)]
    pub fn start_or_run_chunks_owned(
        &mut self,
        obs_payload: Value,
        legal_mask: Option<Value>,
        chunk_size: usize,
        max_chunks: usize,
        early_stop_margin: f64,
        cancel: Option<&AnytimePimcCancel>,
    ) -> Result<AnytimePimcResult, String> {
        validate_run_args(chunk_size, early_stop_margin)?;
        let _ = self.prepare_owned(obs_payload, legal_mask)?;
        self.run_active_chunks(chunk_size, max_chunks, early_stop_margin, cancel)
    }

    fn run_active_chunks(
        &mut self,
        chunk_size: usize,
        max_chunks: usize,
        early_stop_margin: f64,
        cancel: Option<&AnytimePimcCancel>,
    ) -> Result<AnytimePimcResult, String> {
        let call_start = Instant::now();
        let cancel_ref = cancel;
        let mut cancelled = cancel_ref.is_some_and(|c| c.is_cancelled());
        let mut chunks_this_call = 0usize;
        let mut rollouts_this_call = 0usize;
        let mut world_init_ns = 0u128;
        let mut eval_ns = 0u128;
        let mut early_stop_check_ns = 0u128;
        let version = self.version;

        {
            let active = self
                .active
                .as_mut()
                .ok_or_else(|| "anytime PIMC active search missing".to_string())?;
            let mut chunk_iter = 0usize;
            while chunk_iter < max_chunks
                && !cancelled
                && !active.early_stopped
                && active.next_unit < active.total_units
            {
                if cancel_ref.is_some_and(|c| c.is_cancelled()) {
                    cancelled = true;
                    break;
                }
                let units_budget = chunk_size.min(active.total_units - active.next_unit);
                if let Some(pool) = self.thread_pool.as_ref()
                    && units_budget > 1
                {
                    let start_unit = active.next_unit;
                    let base = &active.base;
                    let mode = active.mode;
                    let candidates = &active.candidates;
                    let legal_indices = &active.legal_indices;
                    let world_seeds = &active.world_seeds;
                    let max_play_actions = active.max_play_actions;
                    let max_steps = active.max_steps;
                    let budget_ms = active.budget_ms;
                    let legal_count = legal_indices.len();
                    let mut outcomes = std::mem::take(&mut self.chunk_outcomes);
                    outcomes.clear();
                    if outcomes.capacity() < units_budget {
                        outcomes.reserve(units_budget - outcomes.capacity());
                    }
                    let t_init = Instant::now();
                    pool.install(|| {
                        (0..units_budget)
                            .into_par_iter()
                            .map_init(
                                || {
                                    (
                                        RolloutWorld::empty(version, CL_STATUS_INVALID),
                                        LookaheadLeafScratch::default(),
                                    )
                                },
                                |(world_scratch, leaf_scratch), offset| {
                                    if cancel_ref.is_some_and(|c| c.is_cancelled()) {
                                        return UnitOutcome::default();
                                    }
                                    let unit_idx = start_unit + offset;
                                    let world_idx = unit_idx / legal_count;
                                    let cand_idx = legal_indices[unit_idx % legal_count];
                                    let cand = candidates[cand_idx];
                                    let deadline = if budget_ms > 0.0 {
                                        Instant::now() + Duration::from_secs_f64(budget_ms / 1000.0)
                                    } else {
                                        Instant::now()
                                    };
                                    init_rollout_world_into(
                                        world_scratch,
                                        base,
                                        version,
                                        mode,
                                        cand.action_type,
                                        cand.entity_slot,
                                        cand.card_mask,
                                        cand.target_mask,
                                        0,
                                        Some(&world_seeds[world_idx]),
                                        max_play_actions,
                                        max_steps,
                                        deadline,
                                        leaf_scratch,
                                        false,
                                    );
                                    let status = world_scratch.status;
                                    let leaf = if status == CL_STATUS_INVALID {
                                        LeafValue::zero()
                                    } else {
                                        evaluate_leaf(world_scratch, status, mode)
                                    };
                                    UnitOutcome {
                                        executed: true,
                                        cand_idx,
                                        status,
                                        guard_overrides: world_scratch.guard_overrides as usize,
                                        score: leaf.score,
                                        terminal_success: leaf.terminal_success,
                                    }
                                },
                            )
                            .collect_into_vec(&mut outcomes);
                    });
                    world_init_ns += t_init.elapsed().as_nanos();
                    // Reduce in exact world-major ascending order for bit-identical parity
                    // with single-threaded execution and contiguous cancel prefix semantics.
                    let t_eval = Instant::now();
                    for outcome in &outcomes {
                        if !outcome.executed {
                            cancelled = true;
                            break;
                        }
                        apply_outcome(active, *outcome);
                        rollouts_this_call += 1;
                    }
                    eval_ns += t_eval.elapsed().as_nanos();
                    self.chunk_outcomes = outcomes;
                } else {
                    let mut executed = 0usize;
                    while executed < units_budget {
                        if cancel_ref.is_some_and(|c| c.is_cancelled()) {
                            cancelled = true;
                            break;
                        }
                        let (world_idx, cand_idx) = active.unit_map(active.next_unit);
                        let cand = active.candidates[cand_idx];
                        let deadline = if active.budget_ms > 0.0 {
                            Instant::now() + Duration::from_secs_f64(active.budget_ms / 1000.0)
                        } else {
                            Instant::now()
                        };
                        let t_init = Instant::now();
                        init_rollout_world_into(
                            &mut self.world_scratch,
                            &active.base,
                            version,
                            active.mode,
                            cand.action_type,
                            cand.entity_slot,
                            cand.card_mask,
                            cand.target_mask,
                            0,
                            Some(&active.world_seeds[world_idx]),
                            active.max_play_actions,
                            active.max_steps,
                            deadline,
                            &mut self.leaf_scratch,
                            false,
                        );
                        world_init_ns += t_init.elapsed().as_nanos();
                        let t_eval = Instant::now();
                        let status = self.world_scratch.status;
                        let leaf = if status == CL_STATUS_INVALID {
                            LeafValue::zero()
                        } else {
                            evaluate_leaf(&self.world_scratch, status, active.mode)
                        };
                        apply_outcome(
                            active,
                            UnitOutcome {
                                executed: true,
                                cand_idx,
                                status,
                                guard_overrides: self.world_scratch.guard_overrides as usize,
                                score: leaf.score,
                                terminal_success: leaf.terminal_success,
                            },
                        );
                        eval_ns += t_eval.elapsed().as_nanos();
                        executed += 1;
                        rollouts_this_call += 1;
                    }
                }
                if cancelled {
                    break;
                }
                active.chunks_done += 1;
                chunks_this_call += 1;
                chunk_iter += 1;
                if cancel_ref.is_some_and(|c| c.is_cancelled()) {
                    cancelled = true;
                    break;
                }
                let t_es = Instant::now();
                active.evaluate_early_stop(early_stop_margin);
                early_stop_check_ns += t_es.elapsed().as_nanos();
                if active.early_stopped || active.next_unit >= active.total_units {
                    break;
                }
            }
        }

        let call_elapsed_ms = call_start.elapsed().as_secs_f64() * 1000.0;
        let active = self
            .active
            .as_ref()
            .ok_or_else(|| "anytime PIMC active search missing".to_string())?;
        let elapsed_ms = active.elapsed_ms + call_elapsed_ms;
        let world_init_ms = active.world_init_ms + (world_init_ns as f64) / 1_000_000.0;
        let eval_ms = active.eval_ms + (eval_ns as f64) / 1_000_000.0;
        let early_stop_check_ms =
            active.early_stop_check_ms + (early_stop_check_ns as f64) / 1_000_000.0;
        let timings = TimingSummary {
            call_elapsed_ms,
            elapsed_ms,
            world_init_ms,
            eval_ms,
            early_stop_check_ms,
        };
        let result = active.build_result(cancelled, chunks_this_call, rollouts_this_call, timings);
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| "anytime PIMC active search missing".to_string())?;
        active.elapsed_ms = elapsed_ms;
        active.world_init_ms = world_init_ms;
        active.eval_ms = eval_ms;
        active.early_stop_check_ms = early_stop_check_ms;
        Ok(result)
    }
}

#[inline]
fn validate_run_args(chunk_size: usize, early_stop_margin: f64) -> Result<(), String> {
    if chunk_size == 0 {
        return Err("chunk_size must be >= 1".to_string());
    }
    if early_stop_margin.is_nan() || early_stop_margin < 0.0 {
        return Err("early_stop_margin must be non-negative and not NaN".to_string());
    }
    Ok(())
}

#[inline]
fn apply_outcome(active: &mut ActiveSearch, outcome: UnitOutcome) {
    active.guard_overrides += outcome.guard_overrides;
    let acc = &mut active.acc[outcome.cand_idx];
    acc.attempts += 1;
    if outcome.status == CL_STATUS_INVALID {
        acc.invalid += 1;
    } else {
        acc.valid += 1;
        if outcome.terminal_success {
            acc.terminal_wins += 1;
        }
        acc.sum_score += outcome.score;
    }
    active.next_unit += 1;
    active.rollouts_done += 1;
}

/// Non-terminal scores stay strictly below the terminal-success value `1.0`.
const NONTERMINAL_SCORE_CEILING: f64 = 0.99;

/// Combat continuation potential weights. A standard 4-hand / 4-discard round is
/// normalized against `COMBAT_RESOURCE_NORMALIZER = 8`, so one consumed hand costs
/// `0.55 / 8` and one consumed discard costs `0.10 / 8`. Progress toward the blind
/// (`chips / blind_chips`) is weighted `0.35`. Thus a weak non-lethal PlayHand must
/// add more than `(0.55 - 0.10) / 8 / 0.35 = 16.1%` of the blind target to be worth
/// a hand, while preserving strong non-lethal plays and all lethal clears.
const COMBAT_PROGRESS_WEIGHT: f64 = 0.35;
const COMBAT_HAND_WEIGHT: f64 = 0.55;
const COMBAT_DISCARD_WEIGHT: f64 = 0.10;
const COMBAT_RESOURCE_NORMALIZER: f64 = 8.0;

/// Monotonic squashing scale for the public-state potential (money-equivalent points).
/// Stretching by this scale keeps ordering differences well above f64 noise while
/// guaranteeing every non-terminal value stays inside `(0, 0.99)`.
const PUBLIC_POTENTIAL_SQUASH_SCALE: f64 = 100.0;

/// Permanent run-capacity/economy values (dollar-equivalent points, expressed as
/// deviations from the standard starting configuration so only state changes move
/// the potential). These let voucher redemptions that change hand size / slots /
/// economy fields score on the same scale as cards and money.
const RUN_BASE_HAND_SIZE: f64 = 8.0;
const RUN_BASE_JOKER_SLOTS: f64 = 5.0;
const RUN_BASE_CONSUMABLE_SLOTS: f64 = 2.0;
const RUN_BASE_INTEREST_CAP: f64 = 25.0;
const RUN_BASE_REROLL_COST: f64 = 5.0;
const RUN_HAND_SIZE_VALUE: f64 = 12.0;
const RUN_JOKER_SLOT_VALUE: f64 = 10.0;
const RUN_CONSUMABLE_SLOT_VALUE: f64 = 5.0;
const RUN_INTEREST_CAP_VALUE: f64 = 0.2;
const RUN_DISCOUNT_PERCENT_VALUE: f64 = 0.2;
const RUN_FREE_REROLL_VALUE: f64 = 1.0;
const RUN_REROLL_COST_VALUE: f64 = 0.5;
const RUN_HAND_LEVEL_VALUE: f64 = 2.0;

#[derive(Clone, Copy, Debug, Default)]
struct LeafValue {
    score: f64,
    /// True only for a genuine terminal success: true run win or a combat blind clear
    /// that the engine actually accepted (never a Shop/Pack/Blind phase boundary).
    terminal_success: bool,
}

impl LeafValue {
    fn zero() -> Self {
        Self {
            score: 0.0,
            terminal_success: false,
        }
    }

    fn terminal() -> Self {
        Self {
            score: 1.0,
            terminal_success: true,
        }
    }

    fn nonterminal(score: f64) -> Self {
        let score = if score.is_finite() {
            score.clamp(0.0, NONTERMINAL_SCORE_CEILING)
        } else {
            0.0
        };
        Self {
            score,
            terminal_success: false,
        }
    }
}

/// Single fair leaf evaluation for one applied candidate action.
///
/// Invariants:
/// - `INVALID`, `ABORTED`, `LOST`, null game, or a non-winning `GameOver` score `0.0`.
/// - True run wins (`balatro_core::is_true_win`) score the terminal `1.0`.
/// - Only a genuine combat blind clear (`CL_STATUS_CLEARED` + `world.blind_cleared`,
///   set exclusively when the engine left `SelectingHand` after the action cleared
///   the blind) scores terminal `1.0`. A phase-boundary `CL_STATUS_CLEARED` in Shop,
///   Pack, or Blind modes is evaluated as an ordinary successor state instead.
/// - Combat non-lethal states use progress + remaining hand/discard continuation value,
///   so hand consumption is priced and weak non-lethal PlayHand cannot beat Discard.
/// - Shop/Pack/Blind successors share one public-state potential (money + owned card
///   assets + run capacity + positive net shop/pack option value), meaning all shop
///   actions are ordered by the same value scale and NextRound only wins when its
///   successor state is genuinely at least as valuable.
fn evaluate_leaf(world: &RolloutWorld, status: u8, mode: ClosedLoopMode) -> LeafValue {
    if matches!(
        status,
        CL_STATUS_INVALID | CL_STATUS_ABORTED | CL_STATUS_LOST
    ) {
        return LeafValue::zero();
    }
    let Some(game) = world.game.as_ref() else {
        return LeafValue::zero();
    };
    if balatro_core::is_true_win(&game.gs) {
        return LeafValue::terminal();
    }
    if game.gs.phase == Phase::GameOver {
        return LeafValue::zero();
    }
    match mode {
        ClosedLoopMode::Combat | ClosedLoopMode::CombatMulti(_) => {
            if matches!(status, CL_STATUS_CLEARED | CL_STATUS_RUNNING)
                && world_cleared_blind(world, status)
            {
                return LeafValue::terminal();
            }
            LeafValue::nonterminal(combat_continuation_score(world, game, mode))
        }
        ClosedLoopMode::Shop
        | ClosedLoopMode::Pack
        | ClosedLoopMode::Blind
        | ClosedLoopMode::MacroAntes(_) => {
            // Episode-boundary `CL_STATUS_CLEARED` is deliberately ignored here:
            // the successor public state (not the status code) determines value.
            LeafValue::nonterminal(public_state_score(game))
        }
    }
}

fn combat_continuation_score(world: &RolloutWorld, game: &Game, mode: ClosedLoopMode) -> f64 {
    let blind_chips = game.gs.blind.as_ref().map_or(0.0, |b| b.chips);
    let chip_ratio = if blind_chips.is_finite() && blind_chips > 0.0 && game.gs.chips.is_finite() {
        (game.gs.chips / blind_chips).clamp(0.0, NONTERMINAL_SCORE_CEILING)
    } else {
        0.0
    };
    let progress = match mode {
        ClosedLoopMode::CombatMulti(target) if target > 0 => {
            let cleared = world.blinds_cleared as f64;
            ((cleared + chip_ratio) / f64::from(target)).clamp(0.0, NONTERMINAL_SCORE_CEILING)
        }
        _ => chip_ratio,
    };
    let hands_left = game.gs.current_round.hands_left.max(0.0);
    let discards_left = game.gs.current_round.discards_left.max(0.0);
    let hand_term = (hands_left / COMBAT_RESOURCE_NORMALIZER).clamp(0.0, 1.0);
    let discard_term = (discards_left / COMBAT_RESOURCE_NORMALIZER).clamp(0.0, 1.0);
    let raw = COMBAT_PROGRESS_WEIGHT * progress
        + COMBAT_HAND_WEIGHT * hand_term
        + COMBAT_DISCARD_WEIGHT * discard_term;
    if raw.is_finite() {
        raw.clamp(0.0, NONTERMINAL_SCORE_CEILING)
    } else {
        0.0
    }
}

/// Public-state asset value in approximate dollar-equivalent points. Uses only
/// public card fields (sale value for non-playing cards and numeric ability/edition
/// effects); never inspects center keys or hidden state.
fn card_asset_value(card: &Card) -> f64 {
    let ability = &card.ability;
    let mut value = 0.0;
    if !matches!(
        card.set(),
        jackdaw_data::CenterSet::Default | jackdaw_data::CenterSet::Enhanced
    ) {
        value += card.sell_cost.max(0.0);
    }
    value += ability.mult.max(0.0) * 0.75;
    value += ability.h_mult.max(0.0) * 0.5;
    value += (ability.x_mult - 1.0).max(0.0) * 3.0;
    value += ability.t_mult.max(0.0) * 0.5;
    value += ability.t_chips.max(0.0) / 50.0;
    value += ability.bonus.max(0.0) / 25.0;
    value += ability.perma_bonus.max(0.0) / 25.0;
    value += ability.h_dollars.max(0.0) * 0.5;
    value += ability.p_dollars.max(0.0) * 0.5;
    value += ability.h_size.max(0.0) * 2.0;
    value += ability.d_size.max(0.0) * 1.0;
    value += ability.extra_value.max(0.0) * 0.5;
    // Generic bounded contribution from public numeric `extra` values. This
    // captures effect tables (e.g. x-mult / scaling numbers) without inspecting
    // center keys, and saturates so large rules values cannot dominate value.
    let extra_contribution = |x: f64| {
        if x.is_finite() {
            2.0 * (x.abs() / (1.0 + x.abs()))
        } else {
            0.0
        }
    };
    match &ability.extra {
        Extra::Num(x) => value += extra_contribution(*x),
        Extra::Table(table) => {
            for (_, entry) in table.entries() {
                if let ExtraVal::Num(x) = entry {
                    value += extra_contribution(*x);
                }
            }
        }
        Extra::Nil | Extra::Str(_) => {}
    }
    if let Some(base) = card.base.as_ref() {
        value += base.nominal().max(0.0) / 20.0;
    }
    if let Some(edition) = card.edition {
        if let Some(chips) = edition.chips.get() {
            value += chips.max(0.0) / 50.0;
        }
        if let Some(mult) = edition.mult.get() {
            value += mult.max(0.0) * 0.75;
        }
        if let Some(x_mult) = edition.x_mult.get() {
            value += (x_mult - 1.0).max(0.0) * 3.0;
        }
        if edition.kind == EditionKind::Negative {
            value += 3.0;
        }
    }
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

/// Public-state potential for Shop/Pack/Blind successors:
/// money + owned cards (jokers, consumables, playing cards) + permanent run
/// capacity/economy + positive net value of currently accessible shop offers +
/// positive value of currently open pack choices (top `choices_remaining`).
/// Phase identity itself carries no bonus, so leaving a shop via NextRound only
/// wins when no available action produces a higher-value successor state.
fn public_state_potential(game: &Game) -> f64 {
    let gs = &game.gs;
    let mut raw = gs.dollars;
    for card in gs.areas.jokers().iter() {
        raw += card_asset_value(card);
    }
    for card in gs.areas.consumables().iter() {
        raw += card_asset_value(card);
    }
    for area in [AreaId::Deck, AreaId::Hand, AreaId::Discard, AreaId::Play] {
        for card in gs.areas.get(area).iter() {
            raw += card_asset_value(card);
        }
    }
    raw += (gs.hand_size.max(0.0) - RUN_BASE_HAND_SIZE) * RUN_HAND_SIZE_VALUE;
    raw += (gs.joker_slots.max(0.0) - RUN_BASE_JOKER_SLOTS) * RUN_JOKER_SLOT_VALUE;
    raw += (gs.consumable_slots.max(0.0) - RUN_BASE_CONSUMABLE_SLOTS) * RUN_CONSUMABLE_SLOT_VALUE;
    raw += (gs.interest_cap.max(0.0) - RUN_BASE_INTEREST_CAP) * RUN_INTEREST_CAP_VALUE;
    raw += gs.discount_percent.max(0.0) * RUN_DISCOUNT_PERCENT_VALUE;
    raw += gs.current_round.free_rerolls.max(0.0) * RUN_FREE_REROLL_VALUE;
    raw -= (gs.base_reroll_cost.max(0.0) - RUN_BASE_REROLL_COST) * RUN_REROLL_COST_VALUE;
    for hand in &gs.hands {
        raw += (hand.level - 1.0).max(0.0) * RUN_HAND_LEVEL_VALUE;
    }
    let pack_returns_to_shop = gs
        .pack
        .as_ref()
        .is_some_and(|pack| pack.return_phase == Phase::Shop);
    let shop_visible =
        gs.phase == Phase::Shop || (gs.phase == Phase::PackOpening && pack_returns_to_shop);
    if shop_visible {
        for offer in gs.areas.shop_jokers().iter() {
            raw += (card_asset_value(offer) - offer.cost).max(0.0);
        }
        for voucher in gs.areas.shop_vouchers().iter() {
            raw += (card_asset_value(voucher) - voucher.cost).max(0.0);
        }
        // Unopened shop booster contents are hidden until OpenBooster; no
        // speculative hidden-information value is assigned here.
    }
    if gs.phase == Phase::PackOpening
        && let Some(pack) = gs.pack.as_ref()
        && pack.choices_remaining.is_finite()
        && pack.choices_remaining > 0.0
    {
        let mut options: Vec<f64> = gs.areas.pack_cards().iter().map(card_asset_value).collect();
        options.sort_by(|a, b| b.total_cmp(a));
        let picks = (pack.choices_remaining.ceil() as usize).min(options.len());
        raw += options.into_iter().take(picks).sum::<f64>();
    }
    if raw.is_finite() { raw } else { 0.0 }
}

fn public_state_score(game: &Game) -> f64 {
    squash_nonterminal_potential(public_state_potential(game))
}

fn squash_nonterminal_potential(raw: f64) -> f64 {
    if !raw.is_finite() {
        return 0.0;
    }
    let x = raw / PUBLIC_POTENTIAL_SQUASH_SCALE;
    let unit = 0.5 + 0.5 * (x / (1.0 + x.abs()));
    (unit * NONTERMINAL_SCORE_CEILING).clamp(0.0, NONTERMINAL_SCORE_CEILING)
}

enum ParseOutcome {
    CacheHit,
    NewSearch(Box<ParsedRequest>),
}

fn parse_request_owned(
    obs_payload: Value,
    legal_mask: Option<Value>,
    active_key: Option<&RequestKey>,
    seed_max_index: u32,
) -> Result<ParseOutcome, String> {
    let payload = match obs_payload {
        Value::String(s) => serde_json::from_str::<Value>(&s)
            .map_err(|err| format!("obs_payload string is not valid JSON: {err}"))?,
        other => other,
    };
    let mut payload_obj = match payload {
        Value::Object(map) => map,
        _ => return Err("obs_payload must be a JSON object (or JSON string)".to_string()),
    };
    let nested_view = payload_obj
        .remove("snapshot")
        .or_else(|| payload_obj.remove("player_view"))
        .or_else(|| payload_obj.remove("view"))
        .or_else(|| payload_obj.remove("snapshot_json"));
    let is_direct_view = nested_view.is_none() && payload_obj.contains_key("format");
    if nested_view.is_none() && !is_direct_view {
        return Err(
            "obs_payload requires a public view under snapshot/player_view/view/snapshot_json (or a direct jackdaw.player_view/1 object)".to_string(),
        );
    }

    let mode_opt = payload_obj
        .get("mode")
        .and_then(Value::as_str)
        .map(str::to_string);
    let cand_value = payload_obj
        .get("candidates")
        .or_else(|| payload_obj.get("suggestions"));
    let (candidates, candidates_from_mask) = if let Some(v) = cand_value {
        (parse_candidates(v)?, false)
    } else if let Some(v) = legal_mask.as_ref() {
        if looks_like_action_spec_list(v) {
            (parse_candidates(v)?, true)
        } else {
            return Err(
                "obs_payload requires non-empty \"candidates\" (or \"suggestions\")".to_string(),
            );
        }
    } else {
        return Err(
            "obs_payload requires non-empty \"candidates\" (or \"suggestions\")".to_string(),
        );
    };

    let legal = if candidates_from_mask {
        vec![true; candidates.len()]
    } else {
        parse_legal_mask(legal_mask.as_ref(), &candidates)?
    };
    if !legal.iter().any(|&ok| ok) {
        return Err("legal_mask leaves no legal candidates".to_string());
    }

    let explicit_world_seeds = payload_obj.contains_key("world_seeds");
    let mut world_seeds = if let Some(v) = payload_obj.get("world_seeds") {
        let arr = v
            .as_array()
            .ok_or_else(|| "world_seeds must be an array of strings".to_string())?;
        if arr.is_empty() {
            return Err("world_seeds must be non-empty when provided".to_string());
        }
        let mut seeds = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item
                .as_str()
                .ok_or_else(|| "world_seeds must contain only strings".to_string())?;
            seeds.push(s.to_string());
        }
        seeds
    } else {
        Vec::new()
    };
    let explicit_k = payload_obj
        .get("worlds_per_candidate")
        .or_else(|| payload_obj.get("worlds_k"))
        .or_else(|| payload_obj.get("worlds"))
        .or_else(|| payload_obj.get("num_worlds"))
        .map(|v| parse_usize(v, "worlds_per_candidate"))
        .transpose()?;
    let worlds_per_candidate = match (explicit_k, explicit_world_seeds) {
        (Some(k), true) => {
            if k != world_seeds.len() {
                return Err(format!(
                    "worlds_per_candidate {k} must equal world_seeds length {}",
                    world_seeds.len()
                ));
            }
            k
        }
        (Some(k), false) => k,
        (None, true) => world_seeds.len(),
        (None, false) => DEFAULT_WORLDS_PER_CANDIDATE,
    };
    if worlds_per_candidate == 0 {
        return Err("worlds_per_candidate must be > 0".to_string());
    }
    if worlds_per_candidate > MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE {
        return Err(format!(
            "worlds_per_candidate must be <= {MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE}, got {worlds_per_candidate}"
        ));
    }
    let world_offset = if !explicit_world_seeds {
        payload_obj
            .get("world_offset")
            .map(|v| parse_usize(v, "world_offset"))
            .transpose()?
            .unwrap_or(0)
    } else {
        0
    };

    let max_play_actions = payload_obj
        .get("max_play_actions")
        .map(|v| parse_u32(v, "max_play_actions"))
        .transpose()?
        .unwrap_or(DEFAULT_MAX_PLAY_ACTIONS);
    let max_steps = payload_obj
        .get("max_steps")
        .map(|v| parse_u32(v, "max_steps"))
        .transpose()?
        .unwrap_or(DEFAULT_MAX_STEPS);
    if max_steps == 0 {
        return Err("max_steps must be >= 1".to_string());
    }
    let budget_ms = payload_obj
        .get("budget_ms")
        .or_else(|| payload_obj.get("rollout_budget_ms"))
        .map(|v| parse_f64(v, "budget_ms"))
        .transpose()?
        .unwrap_or(DEFAULT_BUDGET_MS);
    if !budget_ms.is_finite() || budget_ms < 0.0 {
        return Err("budget_ms must be finite and >= 0".to_string());
    }
    let seed_index = payload_obj
        .get("seed_index")
        .map(|v| parse_u32(v, "seed_index"))
        .transpose()?
        .unwrap_or(0);
    if seed_index > seed_max_index {
        return Err(format!(
            "seed_index {seed_index} exceeds allowed max {seed_max_index}"
        ));
    }
    let decision_index = payload_obj
        .get("decision_index")
        .map(|v| parse_u32(v, "decision_index"))
        .transpose()?
        .unwrap_or(0);
    let inflection_idx = payload_obj
        .get("inflection_idx")
        .map(|v| {
            let n = parse_u32(v, "inflection_idx")?;
            u16::try_from(n).map_err(|_| "inflection_idx exceeds u16".to_string())
        })
        .transpose()?
        .unwrap_or(0);

    // Move `view_value` without cloning (handles both nested and direct PlayerView payloads).
    let view_value = match nested_view {
        Some(Value::String(s)) => serde_json::from_str::<Value>(&s)
            .map_err(|err| format!("snapshot JSON string is invalid: {err}"))?,
        Some(other) => other,
        None => Value::Object(payload_obj),
    };
    if view_value.get("format").and_then(Value::as_str).is_none() {
        return Err("public snapshot is missing string \"format\"".to_string());
    }
    let mode_str = match mode_opt.as_deref() {
        None | Some("") | Some("auto") => auto_mode_for_view(&view_value)?,
        Some(other) => other.to_string(),
    };
    let mode = ClosedLoopMode::parse(&mode_str)
        .ok_or_else(|| format!("unknown closed-loop mode: {mode_str}"))?;

    // Single serialization of `view_value`, reused for both seed derivation and exact cache key.
    let view_bytes = serde_json::to_vec(&view_value)
        .map_err(|err| format!("failed to serialize public snapshot: {err}"))?;
    let view_hash = fnv1a_64(&view_bytes);
    if !explicit_world_seeds {
        world_seeds = derive_world_seeds_from_hash(view_hash, worlds_per_candidate, world_offset);
    }

    let key = RequestKey {
        view_hash,
        view_bytes,
        mode,
        candidates,
        legal,
        world_seeds,
        max_play_actions,
        max_steps,
    };
    if let Some(existing) = active_key
        && existing == &key
    {
        return Ok(ParseOutcome::CacheHit);
    }

    let action_types: Vec<u8> = key.candidates.iter().map(|c| c.action_type).collect();
    let entity_slots: Vec<u8> = key.candidates.iter().map(|c| c.entity_slot).collect();
    let card_masks: Vec<u32> = key.candidates.iter().map(|c| c.card_mask).collect();
    let target_masks: Vec<u32> = key.candidates.iter().map(|c| c.target_mask).collect();
    let spec = snapshot_closed_loop_task_from_view(
        view_value,
        mode,
        &action_types,
        &entity_slots,
        &card_masks,
        &target_masks,
        key.candidates.len(),
        worlds_per_candidate,
        max_play_actions,
        max_steps,
        budget_ms,
        seed_index,
        decision_index,
        inflection_idx,
        &key.world_seeds,
    )?;
    let candidates = key.candidates.clone();
    let legal = key.legal.clone();
    let world_seeds = key.world_seeds.clone();
    Ok(ParseOutcome::NewSearch(Box::new(ParsedRequest {
        key,
        base: spec.base,
        mode: spec.mode,
        candidates,
        legal,
        world_seeds,
        worlds_per_candidate,
        max_play_actions,
        max_steps,
        budget_ms,
    })))
}

fn auto_mode_for_view(view: &Value) -> Result<String, String> {
    let phase = view
        .get("phase")
        .and_then(Value::as_str)
        .ok_or_else(|| "public snapshot is missing string \"phase\"".to_string())?;
    match phase {
        "selecting_hand" => Ok("combat".to_string()),
        "shop" | "round_eval" => Ok("shop".to_string()),
        "pack_opening" => Ok("pack".to_string()),
        "blind_select" => Ok("blind".to_string()),
        other => Err(format!("unsupported phase for auto mode: {other}")),
    }
}

fn parse_candidates(value: &Value) -> Result<Vec<PimcAction>, String> {
    let arr = value
        .as_array()
        .ok_or_else(|| "candidates must be an array".to_string())?;
    if arr.is_empty() {
        return Err("candidates must be non-empty".to_string());
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let action = match item {
            Value::Object(map) => {
                let at = map
                    .get("action_type")
                    .or_else(|| map.get("type"))
                    .or_else(|| map.get("at"))
                    .ok_or_else(|| format!("candidates[{idx}] missing action_type"))?;
                let action_type = parse_u8(at, "candidate action_type")?;
                let entity_slot = map
                    .get("entity_slot")
                    .or_else(|| map.get("slot"))
                    .or_else(|| map.get("es"))
                    .map(|v| parse_u8(v, "candidate entity_slot"))
                    .transpose()?
                    .unwrap_or(0);
                let card_mask = map
                    .get("card_mask")
                    .or_else(|| map.get("card"))
                    .or_else(|| map.get("cm"))
                    .map(|v| parse_u32(v, "candidate card_mask"))
                    .transpose()?
                    .unwrap_or(0);
                let target_mask = map
                    .get("target_mask")
                    .or_else(|| map.get("target"))
                    .or_else(|| map.get("tm"))
                    .map(|v| parse_u32(v, "candidate target_mask"))
                    .transpose()?
                    .unwrap_or(0);
                PimcAction {
                    action_type,
                    entity_slot,
                    card_mask,
                    target_mask,
                }
            }
            Value::Array(items) if (2..=4).contains(&items.len()) => {
                let action_type = parse_u8(&items[0], "candidate action_type")?;
                let entity_slot = parse_u8(&items[1], "candidate entity_slot")?;
                let card_mask = if items.len() >= 3 {
                    parse_u32(&items[2], "candidate card_mask")?
                } else {
                    0
                };
                let target_mask = if items.len() >= 4 {
                    parse_u32(&items[3], "candidate target_mask")?
                } else {
                    0
                };
                PimcAction {
                    action_type,
                    entity_slot,
                    card_mask,
                    target_mask,
                }
            }
            _ => {
                return Err(format!(
                    "candidates[{idx}] must be an action object or [action_type, entity_slot, card_mask?, target_mask?]"
                ));
            }
        };
        if action.action_type as usize >= NUM_POINTER_ACTION_TYPES {
            return Err(format!(
                "candidates[{idx}] action_type {} >= {NUM_POINTER_ACTION_TYPES}",
                action.action_type
            ));
        }
        out.push(action);
    }
    Ok(out)
}

fn looks_like_action_spec_list(value: &Value) -> bool {
    let Some(arr) = value.as_array() else {
        return false;
    };
    let Some(first) = arr.first() else {
        return false;
    };
    match first {
        Value::Object(map) => {
            map.contains_key("action_type") || map.contains_key("type") || map.contains_key("at")
        }
        Value::Array(items) => {
            (2..=4).contains(&items.len()) && items.iter().all(|v| v.is_number())
        }
        _ => false,
    }
}

fn value_truthy(v: &Value) -> Result<bool, String> {
    match v {
        Value::Bool(b) => Ok(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i != 0)
            } else if let Some(u) = n.as_u64() {
                Ok(u != 0)
            } else if let Some(f) = n.as_f64() {
                Ok(f.is_finite() && f != 0.0)
            } else {
                Err("numeric mask entry is not representable".to_string())
            }
        }
        Value::Null => Ok(false),
        _ => Err("mask entries must be booleans or numbers".to_string()),
    }
}

fn parse_legal_mask(value: Option<&Value>, candidates: &[PimcAction]) -> Result<Vec<bool>, String> {
    let m = candidates.len();
    let Some(value) = value else {
        return Ok(vec![true; m]);
    };
    match value {
        Value::Null => Ok(vec![true; m]),
        Value::Bool(b) => Ok(vec![*b; m]),
        Value::Number(n) => {
            let raw = n.as_u64().ok_or_else(|| {
                "legal_mask numeric bitmask must be a non-negative integer".to_string()
            })?;
            Ok((0..m).map(|i| i < 64 && ((raw >> i) & 1) == 1).collect())
        }
        Value::Array(arr) => {
            if arr.len() == m
                && arr
                    .iter()
                    .all(|v| v.is_boolean() || v.is_number() || v.is_null())
            {
                arr.iter().map(value_truthy).collect()
            } else if arr.len() == NUM_POINTER_ACTION_TYPES
                && arr
                    .iter()
                    .all(|v| v.is_boolean() || v.is_number() || v.is_null())
            {
                let mut type_mask = 0u32;
                for (i, v) in arr.iter().enumerate() {
                    if value_truthy(v)? {
                        type_mask |= 1u32 << i;
                    }
                }
                Ok(candidates
                    .iter()
                    .map(|c| ((type_mask >> c.action_type) & 1) == 1)
                    .collect())
            } else {
                Err(format!(
                    "legal_mask array length {} must equal candidate count {m} (or {NUM_POINTER_ACTION_TYPES} action-type bits)",
                    arr.len()
                ))
            }
        }
        Value::Object(map) => {
            if let Some(inner) = map.get("legal").or_else(|| map.get("mask")) {
                return parse_legal_mask(Some(inner), candidates);
            }
            let at_raw = map.get("action_type_mask").ok_or_else(|| {
                "legal_mask object requires action_type_mask or legal array".to_string()
            })?;
            let at_mask = parse_u64(at_raw, "legal_mask.action_type_mask")?;
            let entity_masks: Option<Vec<u64>> = match map.get("entity_mask") {
                Some(Value::Array(arr)) => Some(
                    arr.iter()
                        .map(|v| parse_u64(v, "legal_mask.entity_mask entry"))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                Some(_) => return Err("legal_mask.entity_mask must be an array".to_string()),
                None => None,
            };
            let mut out = Vec::with_capacity(m);
            for c in candidates {
                let at = c.action_type as usize;
                let mut ok = at < 64 && ((at_mask >> at) & 1) == 1;
                if ok
                    && let Some(em) = entity_masks.as_ref()
                    && let Some(&mask) = em.get(at)
                    && mask != 0
                    && c.entity_slot < 64
                {
                    ok = ((mask >> c.entity_slot) & 1) == 1;
                }
                out.push(ok);
            }
            Ok(out)
        }
        _ => Err("unsupported legal_mask type".to_string()),
    }
}

fn parse_u8(value: &Value, what: &str) -> Result<u8, String> {
    let n = parse_u64(value, what)?;
    u8::try_from(n).map_err(|_| format!("{what} exceeds u8"))
}

fn parse_u32(value: &Value, what: &str) -> Result<u32, String> {
    let n = parse_u64(value, what)?;
    u32::try_from(n).map_err(|_| format!("{what} exceeds u32"))
}

fn parse_u64(value: &Value, what: &str) -> Result<u64, String> {
    value
        .as_u64()
        .ok_or_else(|| format!("{what} must be a non-negative integer"))
}

fn parse_usize(value: &Value, what: &str) -> Result<usize, String> {
    let n = parse_u64(value, what)?;
    usize::try_from(n).map_err(|_| format!("{what} exceeds usize"))
}

fn parse_f64(value: &Value, what: &str) -> Result<f64, String> {
    value
        .as_f64()
        .ok_or_else(|| format!("{what} must be a number"))
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn derive_world_seeds_from_hash(view_hash: u64, count: usize, offset: usize) -> Vec<String> {
    (0..count)
        .map(|i| {
            let world = offset.saturating_add(i);
            let mut tok = view_hash ^ (world as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            tok ^= tok >> 33;
            tok = tok.wrapping_mul(0xff51_afd7_ed55_8ccd);
            tok ^= tok >> 33;
            format!("ANYTIME_PIMC_{view_hash:016x}_w{world}_{tok:016x}")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval_arena::NativeEvalArenaCore;
    use balatro_core::encoder::HYBRID_OBS_DIM;
    use balatro_core::public_reseed::PublicSnapshot;
    use balatro_core::token_encoder::{ENTITY_SLOTS, NUM_CAT_FIELDS, TOKEN_SEQ_LEN};
    use balatro_solver::{SUBSET_FEAT_DIM, SUBSET_MAX};
    use jackdaw_core::action::Action;
    use jackdaw_core::card::CostContext;
    use jackdaw_core::run::RunSpec;
    use jackdaw_core::state::{BlindState, PackState, Phase};
    use serde_json::json;

    fn phase_index(arena: &NativeEvalArenaCore) -> usize {
        let k = arena.active_count();
        assert_eq!(k, 1);
        let tv = TokenVersion::V9AllDeck;
        let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
        let mut g = vec![0.0f32; k * tv.global_dim()];
        let mut grp = vec![0.0f32; k * tv.group_flat_dim()];
        let mut cat = vec![0i64; k * cat_stride];
        let mut pad = vec![0u8; k * TOKEN_SEQ_LEN];
        arena
            .write_token_batch_into(&mut g, &mut grp, &mut cat, &mut pad)
            .expect("write tokens");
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
            "ANYTIME_PIMC_UNIT_".to_string(),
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
            let action = if masks[0] != 0 {
                0usize
            } else {
                masks.iter().position(|&m| m != 0).unwrap_or(3)
            };
            arena.step_batch(&[action], 0.0).expect("step");
        }
        panic!("failed to reach target phase {target:?}");
    }

    fn combat_candidates(arena: &NativeEvalArenaCore) -> Vec<PimcAction> {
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
        let mut out = Vec::new();
        if disc_counts[0] > 0 && disc_masks[0] != 0 {
            out.push(PimcAction {
                action_type: 4,
                entity_slot: 0,
                card_mask: u32::from(disc_masks[0]),
                target_mask: 0,
            });
        }
        if play_counts[0] > 0 && play_masks[0] != 0 {
            out.push(PimcAction {
                action_type: 3,
                entity_slot: 0,
                card_mask: u32::from(play_masks[0]),
                target_mask: 0,
            });
        }
        if out.len() < 2 {
            // Fallback: duplicate the first legal combat candidate to keep paired comparisons.
            let first = out.first().copied().expect("at least one combat candidate");
            out.push(first);
        }
        out
    }

    fn payload_for(snapshot_json: &str, candidates: &[PimcAction], worlds: usize) -> Value {
        json!({
            "snapshot": snapshot_json,
            "mode": "auto",
            "candidates": candidates.iter().map(|c| json!({
                "action_type": c.action_type,
                "entity_slot": c.entity_slot,
                "card_mask": c.card_mask,
                "target_mask": c.target_mask,
            })).collect::<Vec<_>>(),
            "worlds_per_candidate": worlds,
        })
    }

    #[test]
    fn anytime_chunked_accumulates_and_reuses_session() {
        let arena = arena_at_phase(Phase::SelectingHand);
        let snap = arena
            .capture_public_snapshot_json(0, None)
            .expect("snapshot");
        let cands = combat_candidates(&arena);
        let payload = payload_for(&snap, &cands, 4);
        let m = cands.len();
        assert!(m >= 2);
        let mut session = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("sess");
        let r1 = session
            .start_or_run_chunks(&payload, None, 1, 1, f64::INFINITY, None)
            .expect("chunk 1");
        assert_eq!(r1.rollouts_done, 1);
        assert_eq!(r1.chunks_done, 1);
        assert_eq!(r1.chunks_this_call, 1);
        assert!(!r1.finished);
        assert_eq!(r1.scores.len(), m);
        assert!(r1.scores[0].is_finite());
        assert!(r1.scores[1..].iter().all(|s| s == &f64::NEG_INFINITY));
        assert_eq!(r1.best_action, 0);

        let r2 = session
            .start_or_run_chunks(&payload, None, m, 2, f64::INFINITY, None)
            .expect("chunk 2");
        assert_eq!(r2.rollouts_done, 1 + 2 * m);
        assert_eq!(r2.chunks_done, 3);
        assert_eq!(r2.rollouts_this_call, 2 * m);
        assert_eq!(r2.chunks_this_call, 2);
        assert!(r2.scores.iter().any(|s| s.is_finite()));

        let r3 = session
            .start_or_run_chunks(&payload, None, m + 1, 100, f64::INFINITY, None)
            .expect("finish");
        assert!(r3.finished);
        assert!(!r3.early_stopped);
        assert_eq!(r3.rollouts_done, m * 4);
        assert!(r3.scores.iter().all(|s| s.is_finite()));
        assert_eq!(r3.rollout_counts.iter().sum::<usize>(), m * 4);
        assert_eq!(r3.guard_overrides, 0);

        // Deterministic paired-CRN equivalence with a fresh single-call session.
        let mut fresh = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("fresh");
        let full = fresh
            .start_or_run_chunks(&payload, None, 8, 100, f64::INFINITY, None)
            .expect("full");
        assert_eq!(r3.scores, full.scores);
        assert_eq!(r3.best_action, full.best_action);
        assert_eq!(r3.rollouts_done, full.rollouts_done);
    }

    #[test]
    fn anytime_legal_mask_filters_candidates() {
        let arena = arena_at_phase(Phase::SelectingHand);
        let snap = arena
            .capture_public_snapshot_json(0, None)
            .expect("snapshot");
        let cands = combat_candidates(&arena);
        let payload = payload_for(&snap, &cands, 2);
        let mask = json!([true, false]);
        let mut session = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("sess");
        let result = session
            .start_or_run_chunks(&payload, Some(&mask), 16, 10, f64::INFINITY, None)
            .expect("run");
        assert_eq!(result.legal_candidates, 1);
        assert_eq!(result.total_rollouts, 2);
        assert_eq!(result.rollouts_done, 2);
        assert!(result.scores[0].is_finite());
        assert!(!result.scores[1].is_finite());
        assert_eq!(result.best_action, 0);
        // Changing legal_mask is a new request key and resets accumulators.
        let mask2 = json!([false, true]);
        let result2 = session
            .start_or_run_chunks(&payload, Some(&mask2), 16, 10, f64::INFINITY, None)
            .expect("run 2");
        assert_eq!(result2.legal_candidates, 1);
        assert!(result2.scores[1].is_finite());
        assert!(!result2.scores[0].is_finite());
        assert_eq!(result2.best_action, 1);
    }

    #[test]
    fn anytime_early_stop_on_margin_stops_before_max_chunks() {
        let arena = arena_at_phase(Phase::SelectingHand);
        let snap = arena
            .capture_public_snapshot_json(0, None)
            .expect("snapshot");
        let cands = combat_candidates(&arena);
        let payload = payload_for(&snap, &cands, 8);
        let mut session = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("sess");
        let result = session
            .start_or_run_chunks(&payload, None, cands.len(), 32, 0.01, None)
            .expect("run");
        assert!(result.early_stopped);
        assert_eq!(result.early_stop_reason.as_deref(), Some("margin"));
        assert!(result.chunks_done < 32);
        assert!(result.rollouts_done < cands.len() * 8);
        assert!(result.top1_top2_margin >= 0.01);
    }

    #[test]
    fn anytime_blind_select_phase_transition_is_not_terminal_dominance() {
        let arena = arena_at_phase(Phase::BlindSelect);
        let snap = arena
            .capture_public_snapshot_json(0, None)
            .expect("snapshot");
        let cands = vec![
            PimcAction {
                action_type: 0,
                entity_slot: 0,
                card_mask: 0,
                target_mask: 0,
            },
            PimcAction {
                action_type: 0,
                entity_slot: 0,
                card_mask: 0,
                target_mask: 0,
            },
        ];
        let payload = payload_for(&snap, &cands, 2);
        let mut session = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("sess");
        let result = session
            .start_or_run_chunks(&payload, None, 2, 50, f64::INFINITY, None)
            .expect("run");
        assert!(result.finished);
        // SelectBlind -> SelectingHand is an episode-boundary transition, not a
        // terminal win: it must not be scored 1.0 nor trigger deterministic dominance.
        assert!(!result.early_stopped);
        assert_ne!(
            result.early_stop_reason.as_deref(),
            Some("deterministic_terminal_dominance")
        );
        assert_eq!(result.chunks_done, 2);
        assert_eq!(result.rollouts_done, 4);
        assert!(result.scores.iter().all(|&s| s > 0.0 && s < 0.99));
        assert_eq!(result.best_action, 0);
    }

    #[test]
    fn anytime_cancel_lifecycle_and_session_resume() {
        let arena = arena_at_phase(Phase::SelectingHand);
        let snap = arena
            .capture_public_snapshot_json(0, None)
            .expect("snapshot");
        let cands = combat_candidates(&arena);
        let payload = payload_for(&snap, &cands, 16);
        let mut session = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("sess");
        let cancel = AnytimePimcCancel::new();
        cancel.cancel();
        assert!(cancel.is_cancelled());
        let immediate = session
            .start_or_run_chunks(&payload, None, 4, 100, f64::INFINITY, Some(&cancel))
            .expect("cancel before start");
        assert!(immediate.cancelled);
        assert_eq!(immediate.rollouts_done, 0);
        assert_eq!(immediate.chunks_done, 0);
        assert!(!immediate.finished);
        assert!(immediate.call_elapsed_ms < 1.0);
        assert_eq!(immediate.best_action, 0);
        cancel.reset();
        assert!(!cancel.is_cancelled());

        let prefix = session
            .start_or_run_chunks(&payload, None, 2, 2, f64::INFINITY, Some(&cancel))
            .expect("prefix");
        assert!(!prefix.cancelled);
        assert_eq!(prefix.rollouts_done, 4);
        cancel.cancel();
        let resumed_cancel = session
            .start_or_run_chunks(&payload, None, 2, 100, f64::INFINITY, Some(&cancel))
            .expect("cancel after prefix");
        assert!(resumed_cancel.cancelled);
        assert_eq!(resumed_cancel.rollouts_done, prefix.rollouts_done);
        assert_eq!(resumed_cancel.best_action, prefix.best_action);
        cancel.reset();
        let finished = session
            .start_or_run_chunks(&payload, None, 4, 100, f64::INFINITY, Some(&cancel))
            .expect("resume to finish");
        assert!(finished.finished);
        assert_eq!(finished.rollouts_done, cands.len() * 16);
        assert!(finished.scores.iter().all(|s| s.is_finite()));
        session.reset();
        assert!(!session.has_active_search());
    }

    #[test]
    fn anytime_cancel_from_other_thread_interrupts_promptly() {
        let arena = arena_at_phase(Phase::SelectingHand);
        let snap = arena
            .capture_public_snapshot_json(0, None)
            .expect("snapshot");
        let cands = combat_candidates(&arena);
        let payload = payload_for(&snap, &cands, 512);
        let mut session = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("sess");
        let warmup = session
            .start_or_run_chunks(&payload, None, 1, 1, f64::INFINITY, None)
            .expect("warmup");
        assert!(warmup.rollouts_done >= 1);
        assert!(!warmup.cancelled);
        let cancel = AnytimePimcCancel::new();
        let cancel_thread = cancel.clone();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let barrier_thread = std::sync::Arc::clone(&barrier);
        let (tx, rx) = std::sync::mpsc::channel::<(AnytimePimcResult, f64)>();
        let handle = std::thread::spawn(move || {
            barrier_thread.wait();
            let started = Instant::now();
            let result = session
                .start_or_run_chunks(
                    &payload,
                    None,
                    1,
                    100_000,
                    f64::INFINITY,
                    Some(&cancel_thread),
                )
                .expect("run");
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            tx.send((result, elapsed)).expect("send");
        });
        barrier.wait();
        std::thread::sleep(Duration::from_millis(10));
        let cancel_at = Instant::now();
        cancel.cancel();
        let (result, elapsed) = rx.recv().expect("recv");
        let cancel_latency_ms = cancel_at.elapsed().as_secs_f64() * 1000.0;
        handle.join().expect("join");
        assert!(result.cancelled);
        assert!(result.rollouts_done > 0);
        assert!(result.rollouts_done < cands.len() * 512);
        assert!(result.best_action >= 0);
        assert!(result.call_elapsed_ms >= elapsed * 0.0);
        assert!(
            cancel_latency_ms < 500.0,
            "cancel latency {cancel_latency_ms} ms too slow (total {elapsed} ms)"
        );
    }

    #[test]
    fn anytime_prepare_and_run_prepared_reuses_session_without_reparse() {
        let arena = arena_at_phase(Phase::SelectingHand);
        let snap = arena
            .capture_public_snapshot_json(0, None)
            .expect("snapshot");
        let cands = combat_candidates(&arena);
        let payload = payload_for(&snap, &cands, 4);
        let m = cands.len();

        let mut prepared = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("sess");
        assert!(
            prepared
                .run_prepared_chunks(1, 1, f64::INFINITY, None)
                .is_err()
        );
        let hit0 = prepared.prepare(&payload, None).expect("prepare");
        assert!(!hit0);
        assert!(prepared.has_active_search());

        let r1 = prepared
            .run_prepared_chunks(m, 1, f64::INFINITY, None)
            .expect("chunk 1");
        assert_eq!(r1.rollouts_done, m);
        assert!(!r1.finished);

        // Calling prepare() again with the exact same unfinished request hits the cache.
        let hit1 = prepared.prepare(&payload, None).expect("prepare cache hit");
        assert!(hit1);

        let r2 = prepared
            .run_prepared_chunks(m, 10, f64::INFINITY, None)
            .expect("finish");
        assert!(r2.finished);
        assert_eq!(r2.rollouts_done, m * 4);

        let mut baseline =
            AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("baseline");
        let full = baseline
            .start_or_run_chunks(&payload, None, m, 10, f64::INFINITY, None)
            .expect("full");
        assert_eq!(
            r2.scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            full.scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(r2.best_action, full.best_action);
        assert_eq!(r2.rollouts_done, full.rollouts_done);
        assert_eq!(r2.guard_overrides, full.guard_overrides);
    }

    #[test]
    fn anytime_rayon_multithread_matches_single_thread_bitwise() {
        let arena = arena_at_phase(Phase::SelectingHand);
        let snap = arena
            .capture_public_snapshot_json(0, None)
            .expect("snapshot");
        let cands = combat_candidates(&arena);
        let payload = payload_for(&snap, &cands, 8);
        let m = cands.len();

        let mut st = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("st");
        let mut mt = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 4).expect("mt");
        assert_eq!(st.rayon_threads(), 1);
        assert_eq!(mt.rayon_threads(), 4);

        let r_st = st
            .start_or_run_chunks(&payload, None, 2 * m + 1, 20, f64::INFINITY, None)
            .expect("st run");
        let r_mt = mt
            .start_or_run_chunks(&payload, None, 2 * m + 1, 20, f64::INFINITY, None)
            .expect("mt run");

        assert!(r_st.finished);
        assert!(r_mt.finished);
        assert_eq!(r_st.rollouts_done, r_mt.rollouts_done);
        assert_eq!(r_st.chunks_done, r_mt.chunks_done);
        assert_eq!(r_st.best_action, r_mt.best_action);
        assert_eq!(r_st.guard_overrides, r_mt.guard_overrides);
        assert_eq!(
            r_st.top1_top2_margin.to_bits(),
            r_mt.top1_top2_margin.to_bits()
        );
        assert_eq!(
            r_st.scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            r_mt.scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(r_st.rollout_counts, r_mt.rollout_counts);
        assert_eq!(r_st.valid_rollout_counts, r_mt.valid_rollout_counts);
        for res in [&r_st, &r_mt] {
            assert!(res.world_init_ms.is_finite() && res.world_init_ms >= 0.0);
            assert!(res.eval_ms.is_finite() && res.eval_ms >= 0.0);
            assert!(res.early_stop_check_ms.is_finite() && res.early_stop_check_ms >= 0.0);
        }
    }

    fn test_run_game(seed: &str) -> Game {
        Game::new_run(&RunSpec {
            back: jackdaw_data::centers::B_RED,
            stake: 1,
            seed: seed.to_string(),
            challenge: None,
        })
        .expect("new_run")
    }

    fn test_card(sort_id: u32, center: jackdaw_data::CenterId) -> Card {
        Card::new(sort_id, center, None, 0.0, &CostContext::default())
    }

    fn push_new_card(game: &mut Game, area: AreaId, center: jackdaw_data::CenterId) {
        let sort_id = game.gs.next_sort_id();
        game.gs.areas.push(area, test_card(sort_id, center));
    }

    fn leaf_world(game: Game, status: u8, blind_cleared: bool) -> RolloutWorld {
        let mut world = RolloutWorld::empty(TokenVersion::V9AllDeck, status);
        world.game = Some(game);
        world.blind_cleared = blind_cleared;
        world
    }

    fn shop_base_game(seed: &str) -> Game {
        let mut game = test_run_game(seed);
        game.gs.phase = Phase::Shop;
        game.gs.dollars = 10.0;
        for area in [
            AreaId::ShopJokers,
            AreaId::ShopVouchers,
            AreaId::ShopBooster,
            AreaId::PackCards,
        ] {
            game.gs.areas.clear(area);
        }
        game
    }

    fn combat_state_game(
        seed: &str,
        chips: f64,
        blind_chips: f64,
        hands_left: f64,
        discards_left: f64,
    ) -> Game {
        let mut game = test_run_game(seed);
        game.gs.phase = Phase::SelectingHand;
        game.gs.chips = chips;
        game.gs.current_round.hands_left = hands_left;
        game.gs.current_round.discards_left = discards_left;
        game.gs.blind = Some(BlindState {
            key: None,
            chips: blind_chips,
            mult: 1.0,
            dollars: 0.0,
            boss: false,
            disabled: false,
            triggered: false,
            prepped: false,
            eye_hands: Vec::new(),
            mouth_hand: None,
            discards_sub: None,
            hands_sub: None,
        });
        game
    }

    #[test]
    fn anytime_shop_leaf_next_round_is_not_terminal_and_buy_or_booster_beats_it() {
        let base = shop_base_game("PIMC_SHOP_LEAF");

        // NextRound: Shop episode boundary (`CL_STATUS_CLEARED` from closed_loop),
        // leaving the shop with the same $10 and no shop options.
        let mut next_round = base.clone();
        next_round.gs.phase = Phase::BlindSelect;
        let next_world = leaf_world(next_round, CL_STATUS_CLEARED, false);
        let next_leaf = evaluate_leaf(&next_world, CL_STATUS_CLEARED, ClosedLoopMode::Shop);
        assert!(!next_leaf.terminal_success);
        assert!(next_leaf.score > 0.0 && next_leaf.score < 0.99);

        // BuyCard successor: spend $4 on a strong public joker (Cavendish x3).
        let mut buy = base.clone();
        buy.gs.dollars = 6.0;
        push_new_card(&mut buy, AreaId::Jokers, jackdaw_data::centers::J_CAVENDISH);
        let buy_world = leaf_world(buy, CL_STATUS_RUNNING, false);
        let buy_leaf = evaluate_leaf(&buy_world, CL_STATUS_RUNNING, ClosedLoopMode::Shop);
        assert!(!buy_leaf.terminal_success);
        assert!(buy_leaf.score < 0.99);
        assert!(
            buy_leaf.score > next_leaf.score + 1e-6,
            "BuyCard successor {:.6} must beat NextRound {:.6}",
            buy_leaf.score,
            next_leaf.score
        );

        // OpenBooster successor: spend $4 on a booster whose revealed choices
        // include a strong public joker (the pack is opened in the successor).
        let mut open = base.clone();
        open.gs.dollars = 6.0;
        open.gs.phase = Phase::PackOpening;
        open.gs.pack = Some(PackState {
            kind: "Buffoon".to_string(),
            choices_remaining: 1.0,
            dealt: Vec::new(),
            return_phase: Phase::Shop,
        });
        push_new_card(
            &mut open,
            AreaId::PackCards,
            jackdaw_data::centers::J_CAVENDISH,
        );
        let open_world = leaf_world(open, CL_STATUS_RUNNING, false);
        let open_leaf = evaluate_leaf(&open_world, CL_STATUS_RUNNING, ClosedLoopMode::Shop);
        assert!(!open_leaf.terminal_success);
        assert!(open_leaf.score < 0.99);
        assert!(
            open_leaf.score > next_leaf.score + 1e-6,
            "OpenBooster successor {:.6} must beat NextRound {:.6}",
            open_leaf.score,
            next_leaf.score
        );

        // Reroll / RedeemVoucher successors use the exact same value scale and are
        // never terminal either (they remain ordinary nonterminal shop states).
        let mut reroll = base.clone();
        reroll.gs.dollars = 5.0;
        let reroll_world = leaf_world(reroll, CL_STATUS_RUNNING, false);
        let reroll_leaf = evaluate_leaf(&reroll_world, CL_STATUS_RUNNING, ClosedLoopMode::Shop);
        assert!(!reroll_leaf.terminal_success);
        assert!(reroll_leaf.score < next_leaf.score);
        assert!(reroll_leaf.score < 0.99);
    }

    #[test]
    fn anytime_shop_next_round_selected_when_shop_empty_and_no_better_action() {
        // Genuine empty shop with no affordable reroll / no offers: NextRound must
        // still be selected normally, just without the artificial 1.0 bonus.
        let mut empty = shop_base_game("PIMC_SHOP_EMPTY");
        empty.gs.dollars = 0.0;
        empty.gs.current_round.reroll_cost = 5.0;
        let snap = PublicSnapshot::capture(&empty, 7)
            .view_json()
            .expect("view json");
        let cands = vec![
            PimcAction {
                action_type: 10, // NextRound
                entity_slot: 0,
                card_mask: 0,
                target_mask: 0,
            },
            PimcAction {
                action_type: 9, // Reroll (unaffordable here)
                entity_slot: 0,
                card_mask: 0,
                target_mask: 0,
            },
        ];
        let payload = payload_for(&snap, &cands, 4);
        let mut session = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("sess");
        let result = session
            .start_or_run_chunks(&payload, None, 4, 100, f64::INFINITY, None)
            .expect("run");
        assert!(result.finished);
        assert_eq!(result.best_action, 0, "empty shop should keep NextRound");
        assert!(result.scores[0].is_finite());
        assert!(result.scores[0] > 0.0 && result.scores[0] < 0.99);
        assert_ne!(
            result.early_stop_reason.as_deref(),
            Some("deterministic_terminal_dominance")
        );
    }

    #[test]
    fn anytime_shop_session_buy_card_beats_next_round_without_terminal_100() {
        let mut shop = shop_base_game("PIMC_SHOP_SESSION_BUY");
        push_new_card(
            &mut shop,
            AreaId::ShopJokers,
            jackdaw_data::centers::J_CAVENDISH,
        );
        let snap = PublicSnapshot::capture(&shop, 13)
            .view_json()
            .expect("view json");
        let cands = vec![
            PimcAction {
                action_type: 10, // NextRound
                entity_slot: 0,
                card_mask: 0,
                target_mask: 0,
            },
            PimcAction {
                action_type: 5, // BuyCard slot 31 => shop index 0
                entity_slot: 31,
                card_mask: 0,
                target_mask: 0,
            },
        ];
        let payload = payload_for(&snap, &cands, 4);
        let mut session = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("sess");
        let result = session
            .start_or_run_chunks(&payload, None, 8, 100, f64::INFINITY, None)
            .expect("run");
        assert!(result.finished);
        assert!(result.scores.iter().all(|s| s.is_finite()));
        assert!(
            result.scores[0] > 0.0 && result.scores[0] < 0.99,
            "NextRound must not get artificial 1.0: {:?}",
            result.scores
        );
        assert!(
            result.scores[1] > result.scores[0] + 1e-6,
            "BuyCard ({}) should outscore NextRound ({})",
            result.scores[1],
            result.scores[0]
        );
        assert_eq!(result.best_action, 1, "PIMC should select BuyCard");
        assert_ne!(
            result.early_stop_reason.as_deref(),
            Some("deterministic_terminal_dominance")
        );
    }

    #[test]
    fn anytime_combat_nonlethal_weak_play_does_not_beat_discard() {
        let discard_game = combat_state_game("PIMC_COMBAT_NONLETHAL", 0.0, 600.0, 4.0, 3.0);
        let weak_play_game = combat_state_game("PIMC_COMBAT_NONLETHAL", 56.0, 600.0, 3.0, 4.0);
        let discard_world = leaf_world(discard_game, CL_STATUS_RUNNING, false);
        let play_world = leaf_world(weak_play_game, CL_STATUS_RUNNING, false);
        let discard_leaf = evaluate_leaf(&discard_world, CL_STATUS_RUNNING, ClosedLoopMode::Combat);
        let play_leaf = evaluate_leaf(&play_world, CL_STATUS_RUNNING, ClosedLoopMode::Combat);
        assert!(!discard_leaf.terminal_success);
        assert!(!play_leaf.terminal_success);
        assert!(discard_leaf.score < 0.99 && play_leaf.score < 0.99);
        assert!(
            discard_leaf.score > play_leaf.score + 1e-6,
            "Discard continuation {:.6} must beat weak PlayHand(56) {:.6}",
            discard_leaf.score,
            play_leaf.score
        );

        // A substantial non-lethal play (200/600) still can beat Discard: this is a
        // value trade-off, not an unconditional PlayHand block.
        let strong_play_game = combat_state_game("PIMC_COMBAT_NONLETHAL", 200.0, 600.0, 3.0, 4.0);
        let strong_world = leaf_world(strong_play_game, CL_STATUS_RUNNING, false);
        let strong_leaf = evaluate_leaf(&strong_world, CL_STATUS_RUNNING, ClosedLoopMode::Combat);
        assert!(strong_leaf.score > discard_leaf.score + 1e-6);
        assert!(strong_leaf.score < 0.99 && !strong_leaf.terminal_success);
    }

    #[test]
    fn anytime_combat_lethal_clear_gets_terminal_priority_only_on_real_clear() {
        let lethal_game = combat_state_game("PIMC_COMBAT_LETHAL", 600.0, 600.0, 3.0, 4.0);
        let lethal_world = leaf_world(lethal_game, CL_STATUS_CLEARED, true);
        let lethal_leaf = evaluate_leaf(&lethal_world, CL_STATUS_CLEARED, ClosedLoopMode::Combat);
        assert!(lethal_leaf.terminal_success);
        assert_eq!(lethal_leaf.score, 1.0);

        let discard_game = combat_state_game("PIMC_COMBAT_LETHAL", 0.0, 600.0, 4.0, 3.0);
        let discard_world = leaf_world(discard_game, CL_STATUS_RUNNING, false);
        let discard_leaf = evaluate_leaf(&discard_world, CL_STATUS_RUNNING, ClosedLoopMode::Combat);
        assert!(!discard_leaf.terminal_success);
        assert!(lethal_leaf.score > discard_leaf.score + 0.5);

        // A status-only `CL_STATUS_CLEARED` without the engine's actual
        // blind-clear flag must not receive the terminal 1.0 bonus.
        let fake_clear_game = combat_state_game("PIMC_COMBAT_LETHAL", 0.0, 600.0, 4.0, 4.0);
        let fake_world = leaf_world(fake_clear_game, CL_STATUS_CLEARED, false);
        let fake_leaf = evaluate_leaf(&fake_world, CL_STATUS_CLEARED, ClosedLoopMode::Combat);
        assert!(!fake_leaf.terminal_success);
        assert!(fake_leaf.score < 0.99);

        // Non-terminal machine checks remain 0 / excluded semantics.
        let mut lost_game = combat_state_game("PIMC_COMBAT_LETHAL", 0.0, 600.0, 0.0, 0.0);
        lost_game.gs.phase = Phase::GameOver;
        let lost_world = leaf_world(lost_game, CL_STATUS_LOST, false);
        assert_eq!(
            evaluate_leaf(&lost_world, CL_STATUS_LOST, ClosedLoopMode::Combat).score,
            0.0
        );
        let aborted_world = leaf_world(
            combat_state_game("PIMC_COMBAT_LETHAL", 0.0, 600.0, 4.0, 4.0),
            CL_STATUS_ABORTED,
            false,
        );
        assert_eq!(
            evaluate_leaf(&aborted_world, CL_STATUS_ABORTED, ClosedLoopMode::Combat).score,
            0.0
        );
        let invalid_world = leaf_world(
            combat_state_game("PIMC_COMBAT_LETHAL", 0.0, 600.0, 4.0, 4.0),
            CL_STATUS_INVALID,
            false,
        );
        assert_eq!(
            evaluate_leaf(&invalid_world, CL_STATUS_INVALID, ClosedLoopMode::Combat).score,
            0.0
        );
    }

    #[test]
    fn anytime_combat_session_lethal_play_beats_discard() {
        let mut game = test_run_game("PIMC_COMBAT_SESSION_LETHAL");
        game.step_in_place(&Action::SelectBlind)
            .expect("select blind");
        assert_eq!(game.gs.phase, Phase::SelectingHand);
        game.gs.blind.as_mut().expect("blind").chips = 1.0;
        game.gs.chips = 0.0;
        let snap = PublicSnapshot::capture(&game, 17)
            .view_json()
            .expect("view json");
        let cands = vec![
            PimcAction {
                action_type: 4, // Discard
                entity_slot: 0,
                card_mask: 1,
                target_mask: 0,
            },
            PimcAction {
                action_type: 3, // PlayHand
                entity_slot: 0,
                card_mask: 1,
                target_mask: 0,
            },
        ];
        let payload = payload_for(&snap, &cands, 4);
        let mut session = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("sess");
        let result = session
            .start_or_run_chunks(&payload, None, 8, 100, f64::INFINITY, None)
            .expect("run");
        assert!(result.finished);
        assert_eq!(result.scores[1], 1.0, "lethal PlayHand must score 1.0");
        assert!(
            result.scores[0] < 0.99,
            "Discard must stay nonterminal: {}",
            result.scores[0]
        );
        assert_eq!(result.best_action, 1, "PIMC must select lethal PlayHand");
    }
    #[test]
    fn anytime_combat_session_nonlethal_weak_play_keeps_discard() {
        let mut game = test_run_game("PIMC_COMBAT_SESSION_NONLETHAL");
        game.step_in_place(&Action::SelectBlind)
            .expect("select blind");
        assert_eq!(game.gs.phase, Phase::SelectingHand);
        game.gs.blind.as_mut().expect("blind").chips = 600.0;
        game.gs.chips = 0.0;
        game.gs.current_round.hands_left = 4.0;
        game.gs.current_round.discards_left = 4.0;
        let snap = PublicSnapshot::capture(&game, 19)
            .view_json()
            .expect("view json");
        let cands = vec![
            PimcAction {
                action_type: 3, // PlayHand first (simulates policy preference)
                entity_slot: 0,
                card_mask: 1,
                target_mask: 0,
            },
            PimcAction {
                action_type: 4, // Discard
                entity_slot: 0,
                card_mask: 1,
                target_mask: 0,
            },
        ];
        let payload = payload_for(&snap, &cands, 4);
        let mut session = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("sess");
        let result = session
            .start_or_run_chunks(&payload, None, 8, 100, f64::INFINITY, None)
            .expect("run");
        assert!(result.finished);
        assert!(result.scores.iter().all(|s| s.is_finite()));
        assert!(
            result.scores[1] > result.scores[0],
            "Discard ({}) should beat weak non-lethal PlayHand ({})",
            result.scores[1],
            result.scores[0]
        );
        assert!(result.scores[0] < 0.99 && result.scores[1] < 0.99);
        assert_eq!(result.best_action, 1, "PIMC should keep Discard");
    }

    #[test]
    fn anytime_shop_session_free_booster_beats_next_round() {
        let mut shop = shop_base_game("PIMC_SHOP_SESSION_BOOSTER");
        let sort_id = shop.gs.next_sort_id();
        let mut booster = test_card(sort_id, jackdaw_data::centers::P_BUFFOON_NORMAL_1);
        booster.cost = 0.0;
        shop.gs.areas.push(AreaId::ShopBooster, booster);
        let snap = PublicSnapshot::capture(&shop, 23)
            .view_json()
            .expect("view json");
        let cands = vec![
            PimcAction {
                action_type: 10, // NextRound
                entity_slot: 0,
                card_mask: 0,
                target_mask: 0,
            },
            PimcAction {
                action_type: 8, // OpenBooster slot 31 => shop index 0 (no jokers/vouchers)
                entity_slot: 31,
                card_mask: 0,
                target_mask: 0,
            },
        ];
        let payload = payload_for(&snap, &cands, 4);
        let mut session = AnytimePimcSession::new(TokenVersion::V9AllDeck, 1999, 1).expect("sess");
        let result = session
            .start_or_run_chunks(&payload, None, 8, 100, f64::INFINITY, None)
            .expect("run");
        assert!(result.finished);
        assert!(result.scores.iter().all(|s| s.is_finite()));
        assert!(
            result.scores[0] > 0.0 && result.scores[0] < 0.99,
            "NextRound must not get artificial 1.0: {:?}",
            result.scores
        );
        assert!(
            result.scores[1] > result.scores[0] + 1e-6,
            "OpenBooster ({}) should outscore NextRound ({})",
            result.scores[1],
            result.scores[0]
        );
        assert_eq!(result.best_action, 1, "PIMC should select OpenBooster");
    }

    #[test]
    fn anytime_leaf_helper_bounds_and_status_semantics() {
        let samples = [-10_000.0, -10.0, -0.5, 0.0, 0.5, 10.0, 10_000.0];
        let squashed: Vec<f64> = samples
            .iter()
            .map(|&raw| squash_nonterminal_potential(raw))
            .collect();
        for &score in &squashed {
            assert!(score.is_finite());
            assert!(score > 0.0 && score < 0.99, "score out of bounds: {score}");
        }
        for pair in squashed.windows(2) {
            assert!(pair[0] < pair[1], "squash must be strictly monotone");
        }

        // Status machine semantics: INVALID/ABORTED/LOST are zero; RUNNING and
        // episode-boundary CLEARED share the same nonterminal successor value in
        // Shop/Pack/Blind modes (status never grants artificial 1.0).
        let mut game = test_run_game("PIMC_LEAF_HELPERS");
        game.gs.dollars = 10.0;
        for mode in [
            ClosedLoopMode::Shop,
            ClosedLoopMode::Pack,
            ClosedLoopMode::Blind,
        ] {
            let running = leaf_world(game.clone(), CL_STATUS_RUNNING, false);
            let cleared = leaf_world(game.clone(), CL_STATUS_CLEARED, false);
            let lost = leaf_world(game.clone(), CL_STATUS_LOST, false);
            let aborted = leaf_world(game.clone(), CL_STATUS_ABORTED, false);
            let invalid = leaf_world(game.clone(), CL_STATUS_INVALID, false);
            let r = evaluate_leaf(&running, CL_STATUS_RUNNING, mode);
            let c = evaluate_leaf(&cleared, CL_STATUS_CLEARED, mode);
            assert!(!r.terminal_success && !c.terminal_success);
            assert!(r.score > 0.0 && r.score < 0.99);
            assert_eq!(r.score, c.score);
            assert_eq!(evaluate_leaf(&lost, CL_STATUS_LOST, mode).score, 0.0);
            assert_eq!(evaluate_leaf(&aborted, CL_STATUS_ABORTED, mode).score, 0.0);
            assert_eq!(evaluate_leaf(&invalid, CL_STATUS_INVALID, mode).score, 0.0);
        }

        // Null game and true-win terminal semantics.
        let null_world = RolloutWorld::empty(TokenVersion::V9AllDeck, CL_STATUS_RUNNING);
        assert_eq!(
            evaluate_leaf(&null_world, CL_STATUS_RUNNING, ClosedLoopMode::Shop).score,
            0.0
        );
        let mut win_game = test_run_game("PIMC_LEAF_TRUE_WIN");
        win_game.gs.won = true;
        win_game.gs.win_ante = 8.0;
        win_game.gs.round_resets.ante = 9.0;
        win_game.gs.phase = Phase::Shop;
        let win_world = leaf_world(win_game, CL_STATUS_CLEARED, false);
        let win_leaf = evaluate_leaf(&win_world, CL_STATUS_CLEARED, ClosedLoopMode::Shop);
        assert!(win_leaf.terminal_success);
        assert_eq!(win_leaf.score, 1.0);
    }
}
