//! Combat Lookahead Phase 0 engine (public-state-only, opt-in read-only).
//!
//! R1 zero-copy refactor: leaf tokens are written directly into caller-provided flat output
//! slices with no per-leaf `Vec<Option<EntityTokens>>` allocation, and task dispatch uses
//! lock-free atomics instead of `Mutex<Vec<...>>` pools.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use balatro_core::action_map::{
    ActionPolicy, MacroOp, canonical_op_for_macro, decode_card_mask, resolve_macro_action,
};
use balatro_core::encoder::{CombatHint, PhysicsHint};
use balatro_core::physics_summary::{PHYSICS_SUMMARY_DIM, PhysicsSummary, ProbePhysicsDetail};
use balatro_core::token_encoder::{
    ENTITY_SLOTS, EntityTokens, NUM_CAT_FIELDS, TOKEN_SEQ_LEN, TokenVersion,
    encode_entity_tokens_for,
};
use balatro_core::{
    ActionMask, StateSnapshot, extract_action_mask, extract_action_mask_from_legal_ref,
    extract_snapshot, sanitize_game_sort_ids,
};
use balatro_solver::{
    PhysicsProbeCache, PlaySubsets, SolverScratch, compute_physics_hint_cached_with_detail,
    estimate_boss_impact_detail, optimize_hand_order_with_scratch, solve_combat_probe_play,
};
use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::Card;
use jackdaw_core::game::Game;
use jackdaw_core::rng::{Rng, shuffle};
use jackdaw_core::state::Phase;

use crate::hybrid_env::build_physics_summary;
use crate::{
    MAX_LOOKAHEAD_CANDIDATES, MAX_LOOKAHEAD_SHUFFLES, MAX_LOOKAHEAD_TOTAL_CANDS,
    MAX_LOOKAHEAD_TOTAL_ROWS, MAX_THREAD_COUNT, choose_consumable_targets,
    choose_pack_card_targets, enrich_combat_features,
};

/// Combat lookahead Phase 0 (public-state-only) candidate flag bits returned to Python.
pub const LA_FLAG_VALID: u8 = 1 << 0;
pub const LA_FLAG_INSTANT_WIN: u8 = 1 << 1;
pub const LA_FLAG_INSTANT_LOSS: u8 = 1 << 2;
pub const LA_FLAG_EVALUATED: u8 = 1 << 3;
pub const LA_FLAG_ABORTED: u8 = 1 << 4;
pub const LA_FLAG_INVALID: u8 = 1 << 5;

const LA_TERMINAL_NONE: u8 = 0;
const LA_TERMINAL_WIN: u8 = 1;
const LA_TERMINAL_LOSS: u8 = 2;

pub(crate) fn checked_mul_len(a: usize, b: usize, what: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("integer overflow while computing {what}"))
}

fn la_mix_u64(h: &mut u64, value: u64) {
    *h ^= value;
    *h = h.wrapping_mul(0x100000001b3);
    *h ^= *h >> 33;
}

fn la_mix_f64(h: &mut u64, value: f64) {
    let v = if value == 0.0 { 0.0f64 } else { value };
    la_mix_u64(h, v.to_bits());
}

fn la_mix_bytes(h: &mut u64, bytes: &[u8]) {
    la_mix_u64(h, bytes.len() as u64);
    for chunk in bytes.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        la_mix_u64(h, u64::from_le_bytes(buf));
    }
}

/// Stable public-state fingerprint for external CRN seed derivation. It serializes only the
/// public `StateSnapshot` (never hidden deck order, game RNG state, or shop/pack RNG results).
pub(crate) fn lookahead_public_seed(snap: &StateSnapshot) -> u64 {
    let bytes = serde_json::to_vec(snap).unwrap_or_default();
    let mut h = 0xcbf29ce484222325u64;
    for chunk in bytes.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        la_mix_u64(&mut h, u64::from_le_bytes(buf));
    }
    h
}

/// Canonical public sort key for a remaining-deck card (never current deck position / sort_id).
fn lookahead_card_key(card: &Card) -> (u64, u32) {
    let mut h = 0xcbf29ce484222325u64;
    la_mix_u64(&mut h, u64::from(card.center.0));
    la_mix_bytes(&mut h, card.set().name().as_bytes());
    if let Some(base) = card.base {
        la_mix_u64(&mut h, u64::from(base.front.0));
        la_mix_u64(&mut h, u64::from(base.value.id()));
        la_mix_bytes(&mut h, base.suit.name().as_bytes());
        la_mix_f64(&mut h, base.times_played);
    }
    if let Some(edition) = card.edition {
        la_mix_bytes(&mut h, edition.kind.name().as_bytes());
    }
    if let Some(seal) = card.seal {
        la_mix_bytes(&mut h, seal.name().as_bytes());
    }
    la_mix_f64(&mut h, card.ability.mult);
    la_mix_f64(&mut h, card.ability.h_mult);
    la_mix_f64(&mut h, card.ability.h_x_mult);
    la_mix_f64(&mut h, card.ability.t_mult);
    la_mix_f64(&mut h, card.ability.t_chips);
    la_mix_f64(&mut h, card.ability.x_mult);
    la_mix_f64(&mut h, card.ability.bonus);
    la_mix_f64(&mut h, card.ability.perma_bonus);
    la_mix_f64(&mut h, card.ability.extra_value);
    la_mix_u64(&mut h, u64::from(card.debuff));
    la_mix_u64(&mut h, u64::from(card.ability.eternal));
    la_mix_u64(&mut h, u64::from(card.ability.perishable));
    la_mix_u64(&mut h, u64::from(card.ability.rental));
    // Tie-break only for completely identical public cards (sort_id is creation-order identity,
    // never hidden draw order).
    (h, card.sort_id)
}

fn la_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Default)]
pub(crate) struct LookaheadLeafScratch {
    keyed: Vec<(u64, u32, usize)>,
    order: Vec<usize>,
    seed_buf: String,
    indices_buf: Vec<usize>,
    physics_cache: PhysicsProbeCache,
}

/// Reorder only the remaining draw-pile cards in the cloned game. The canonical input order is
/// derived solely from public card properties (plus sort_id tie-break for identical cards), and
/// the permutation is driven solely by the external deterministic CRN seed.
pub(crate) fn reseed_and_shuffle_remaining_deck_with_scratch(
    game: &mut Game,
    public_seed: u64,
    k: usize,
    leaf: &mut LookaheadLeafScratch,
) -> bool {
    let n = game.gs.areas.deck().len();
    if n > 1 {
        leaf.keyed.clear();
        leaf.keyed
            .extend(game.gs.areas.deck().iter().enumerate().map(|(i, c)| {
                let (h, sid) = lookahead_card_key(c);
                (h, sid, i)
            }));
        leaf.keyed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        leaf.order.clear();
        leaf.order.extend(leaf.keyed.iter().map(|e| e.2));
        use std::fmt::Write as _;
        leaf.seed_buf.clear();
        let _ = write!(
            &mut leaf.seed_buf,
            "FSD_COMBAT_LOOKAHEAD_P0_{public_seed:016x}_{k:02}"
        );
        let mut ext_rng = Rng::new(&leaf.seed_buf);
        let shuffle_seed = ext_rng.seed("deck_shuffle");
        shuffle(&mut leaf.order, shuffle_seed);
        game.gs.areas.reorder(AreaId::Deck, &leaf.order);
    }
    use std::fmt::Write as _;
    leaf.seed_buf.clear();
    let _ = write!(
        &mut leaf.seed_buf,
        "FSD_COMBAT_LOOKAHEAD_STEP_{public_seed:016x}_{k:02}"
    );
    game.gs.rng = Rng::new(&leaf.seed_buf);
    true
}

/// Test-only hidden-order perturbation of a scratch clone (used by the leakage gate).
pub(crate) fn debug_permute_hidden_deck(game: &mut Game, salt: u64) {
    let n = game.gs.areas.deck().len();
    if n <= 1 {
        return;
    }
    let mut order: Vec<usize> = (0..n).collect();
    let mut state = salt ^ 0xA5A5_5A5A_DEAD_BEEF;
    for i in (1..n).rev() {
        let j = (la_splitmix64(&mut state) % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    game.gs.areas.reorder(AreaId::Deck, &order);
}

fn lookahead_apply_action(
    game: &mut Game,
    action_type: u8,
    indices: &[usize],
    order_plan: Option<&(Vec<usize>, Vec<usize>)>,
    leaf: &mut LookaheadLeafScratch,
) -> Result<(), String> {
    if let Some((joker_swaps, hand_swaps)) = order_plan {
        for &idx in joker_swaps {
            if game.step_in_place(&Action::SwapJokersRight(idx)).is_err() {
                break;
            }
        }
        for &idx in hand_swaps {
            if game.step_in_place(&Action::SwapHandRight(idx)).is_err() {
                break;
            }
        }
    }
    let mut idxs = std::mem::take(&mut leaf.indices_buf);
    idxs.clear();
    idxs.extend_from_slice(indices);
    idxs.sort_unstable();
    idxs.dedup();
    let action = if action_type == 3 {
        Action::PlayHand(idxs)
    } else {
        Action::Discard(idxs)
    };
    let result = game
        .step_in_place(&action)
        .map_err(|e| format!("lookahead candidate step failed: {e:?}"));
    match action {
        Action::PlayHand(v) | Action::Discard(v) => leaf.indices_buf = v,
        _ => {}
    }
    result
}

fn lookahead_encode_successor(
    game: &Game,
    physics_hint: &PhysicsHint,
    probe_detail: &ProbePhysicsDetail,
    version: TokenVersion,
    scratch: &mut SolverScratch,
) -> (EntityTokens, PhysicsSummary) {
    let snap = extract_snapshot(game);
    let mask = extract_action_mask(game);
    let mut sol = solve_combat_probe_play(game, false, scratch);
    if let Some(s) = sol.as_mut() {
        enrich_combat_features(&snap, &mask, s);
    }
    let hint = sol.as_ref().map(|s| CombatHint {
        expected_score: s.expected_score,
        clears_blind: s.clears_blind,
        hand_type: s.hand_type.clone(),
        best_discard_ev: s.best_discard_ev,
        discard_upgrade_prob: s.discard_upgrade_prob,
        best_chips: s.best_chips,
        best_mult: s.best_mult,
    });
    let (boss_impact, boss_detail) = estimate_boss_impact_detail(&snap);
    let summary = build_physics_summary(
        &snap,
        sol.as_ref(),
        &PlaySubsets::default(),
        &boss_detail,
        probe_detail,
    );
    let tokens = encode_entity_tokens_for(
        version,
        &snap,
        hint.as_ref(),
        Some(&boss_impact),
        Some(physics_hint),
    );
    (tokens, summary)
}

#[allow(clippy::too_many_arguments)]
fn lookahead_eval_one_with_scratch(
    base: &Game,
    public_seed: u64,
    k: usize,
    action_type: u8,
    indices: &[usize],
    order_plan: Option<&(Vec<usize>, Vec<usize>)>,
    version: TokenVersion,
    scratch: &mut SolverScratch,
    leaf: &mut LookaheadLeafScratch,
) -> Result<(u8, Option<(EntityTokens, PhysicsSummary)>), String> {
    let mut g = base.clone();
    sanitize_game_sort_ids(&mut g);
    reseed_and_shuffle_remaining_deck_with_scratch(&mut g, public_seed, k, leaf);
    lookahead_apply_action(&mut g, action_type, indices, order_plan, leaf)?;
    let phase = g.gs.phase;
    let terminal = if balatro_core::is_true_win(&g.gs) {
        LA_TERMINAL_WIN
    } else if phase == Phase::GameOver {
        LA_TERMINAL_LOSS
    } else if phase != Phase::SelectingHand {
        LA_TERMINAL_WIN
    } else {
        LA_TERMINAL_NONE
    };
    if terminal != LA_TERMINAL_NONE {
        return Ok((terminal, None));
    }
    // Recompute successor physics from the successor public state (never copy the parent hint).
    // v7 tokens ignore physics features, so skip the probe work there.
    let (physics_hint, probe_detail) = if version.uses_v8_layout() {
        compute_physics_hint_cached_with_detail(&g, &mut leaf.physics_cache)
    } else {
        (PhysicsHint::default(), ProbePhysicsDetail::default())
    };
    let out = lookahead_encode_successor(&g, &physics_hint, &probe_detail, version, scratch);
    Ok((terminal, Some(out)))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn lookahead_eval_one(
    base: &Game,
    public_seed: u64,
    k: usize,
    action_type: u8,
    indices: &[usize],
    order_plan: Option<&(Vec<usize>, Vec<usize>)>,
    _physics_hint: &PhysicsHint,
    version: TokenVersion,
    scratch: &mut SolverScratch,
) -> Result<(u8, Option<(EntityTokens, PhysicsSummary)>), String> {
    let mut leaf = LookaheadLeafScratch::default();
    lookahead_eval_one_with_scratch(
        base,
        public_seed,
        k,
        action_type,
        indices,
        order_plan,
        version,
        scratch,
        &mut leaf,
    )
}

#[derive(Clone, Copy)]
pub(crate) struct LookaheadRowState<'a> {
    pub game: Option<&'a Game>,
    pub snap: Option<&'a StateSnapshot>,
    pub optimize_order: bool,
}

struct LookaheadPendingTask {
    flat_cand: usize,
    base: Game,
    public_seed: u64,
    action_type: u8,
    indices: Vec<usize>,
    order_plan: Option<(Vec<usize>, Vec<usize>)>,
    terminal0: u8,
    tokens0: Option<Box<EntityTokens>>,
    summary0: Option<Box<PhysicsSummary>>,
}

#[derive(Clone, Copy)]
struct OutputPtrs {
    terminal: *mut u8,
    global: *mut f32,
    group: *mut f32,
    cat: *mut i64,
    pad: *mut u8,
    summary: *mut f32,
    g_dim: usize,
    grp_dim: usize,
    cat_stride: usize,
    k_shuffles: usize,
}

// SAFETY: every worker writes only to the disjoint `(row, candidate, shuffle)` output region
// assigned to its task; the caller validates the full flat buffer lengths before spawning.
unsafe impl Send for OutputPtrs {}
// SAFETY: see above; OutputPtrs is a shared handle to disjoint regions protected by task
// partitioning rather than interior mutation of shared slots.
unsafe impl Sync for OutputPtrs {}

impl OutputPtrs {
    #[inline]
    unsafe fn write_terminal(&self, flat_row: usize, value: u8) {
        // SAFETY: flat_row < total_rows validated by caller; writes are disjoint per leaf.
        unsafe {
            *self.terminal.add(flat_row) = value;
        }
    }

    #[inline]
    unsafe fn fill_terminal(&self, flat_base: usize, value: u8) {
        // SAFETY: flat_base..flat_base+k_shuffles is owned by this candidate region.
        unsafe {
            for kk in 0..self.k_shuffles {
                *self.terminal.add(flat_base + kk) = value;
            }
        }
    }

    #[inline]
    unsafe fn write_leaf(&self, flat_row: usize, tok: &EntityTokens, summary: &PhysicsSummary) {
        // SAFETY: each flat_row maps to a unique disjoint slice in every output buffer.
        unsafe {
            let global =
                std::slice::from_raw_parts_mut(self.global.add(flat_row * self.g_dim), self.g_dim);
            let group = std::slice::from_raw_parts_mut(
                self.group.add(flat_row * self.grp_dim),
                self.grp_dim,
            );
            let cat = std::slice::from_raw_parts_mut(
                self.cat.add(flat_row * self.cat_stride),
                self.cat_stride,
            );
            let pad = std::slice::from_raw_parts_mut(
                self.pad.add(flat_row * TOKEN_SEQ_LEN),
                TOKEN_SEQ_LEN,
            );
            tok.write_into(global, group, cat, pad);
            if !self.summary.is_null() {
                std::slice::from_raw_parts_mut(
                    self.summary.add(flat_row * PHYSICS_SUMMARY_DIM),
                    PHYSICS_SUMMARY_DIM,
                )
                .copy_from_slice(summary.as_slice());
            }
        }
    }

    #[inline]
    unsafe fn zero_leaf(&self, flat_row: usize) {
        // SAFETY: caller owns the flat row and validated the full output buffers.
        unsafe {
            std::slice::from_raw_parts_mut(self.global.add(flat_row * self.g_dim), self.g_dim)
                .fill(0.0);
            std::slice::from_raw_parts_mut(self.group.add(flat_row * self.grp_dim), self.grp_dim)
                .fill(0.0);
            std::slice::from_raw_parts_mut(
                self.cat.add(flat_row * self.cat_stride),
                self.cat_stride,
            )
            .fill(0);
            std::slice::from_raw_parts_mut(self.pad.add(flat_row * TOKEN_SEQ_LEN), TOKEN_SEQ_LEN)
                .fill(0);
            if !self.summary.is_null() {
                std::slice::from_raw_parts_mut(
                    self.summary.add(flat_row * PHYSICS_SUMMARY_DIM),
                    PHYSICS_SUMMARY_DIM,
                )
                .fill(0.0);
            }
        }
    }
}

fn lookahead_deadline_hit(aborted: &AtomicBool, deadline: Instant) -> bool {
    if aborted.load(Ordering::Relaxed) || Instant::now() >= deadline {
        aborted.store(true, Ordering::Relaxed);
        true
    } else {
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn lookahead_pre_row_zero_copy(
    flat_start: usize,
    base_game: &Game,
    snap: &StateSnapshot,
    version: TokenVersion,
    optimize_order: bool,
    action_types: &[u8],
    card_masks: &[u32],
    n_cand: usize,
    k_shuffles: usize,
    debug_hidden_deck_salt: u64,
    deadline: Instant,
    aborted: &AtomicBool,
    row_flags: &[AtomicU8],
    ptrs: OutputPtrs,
    scratch: &mut SolverScratch,
    leaf: &mut LookaheadLeafScratch,
) -> Vec<LookaheadPendingTask> {
    let mut tasks: Vec<LookaheadPendingTask> = Vec::new();
    if n_cand == 0 {
        return tasks;
    }
    if base_game.gs.phase != Phase::SelectingHand {
        for flag in row_flags.iter().take(n_cand) {
            flag.store(LA_FLAG_ABORTED, Ordering::Relaxed);
        }
        return tasks;
    }
    let setup = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut base = base_game.clone();
        sanitize_game_sort_ids(&mut base);
        balatro_solver::sanitize_hidden_public_cards_in_place(&mut base);
        if debug_hidden_deck_salt != 0 {
            debug_permute_hidden_deck(&mut base, debug_hidden_deck_salt);
        }
        let public_seed = lookahead_public_seed(snap);
        (base, public_seed)
    }));
    let (base, public_seed) = match setup {
        Ok(v) => v,
        Err(_) => {
            for flag in row_flags.iter().take(n_cand) {
                flag.store(LA_FLAG_INVALID, Ordering::Relaxed);
            }
            return tasks;
        }
    };
    let hand_len = snap.hand.len();
    let hands_left = snap.hands_left;

    for c in 0..n_cand {
        if lookahead_deadline_hit(aborted, deadline) {
            row_flags[c].store(LA_FLAG_ABORTED, Ordering::Relaxed);
            continue;
        }
        let action_type = action_types[c];
        let mask = card_masks[c];
        if !(action_type == 3 || action_type == 4) {
            row_flags[c].store(LA_FLAG_INVALID, Ordering::Relaxed);
            continue;
        }
        let Some(indices) = decode_card_mask(mask, hand_len) else {
            row_flags[c].store(LA_FLAG_INVALID, Ordering::Relaxed);
            continue;
        };
        let mut idxs = indices;
        idxs.sort_unstable();
        idxs.dedup();
        if idxs.is_empty() || idxs.len() > 5 {
            row_flags[c].store(LA_FLAG_INVALID, Ordering::Relaxed);
            continue;
        }
        let order_plan = if action_type == 3 && optimize_order {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut opt_base = base.clone();
                sanitize_game_sort_ids(&mut opt_base);
                reseed_and_shuffle_remaining_deck_with_scratch(&mut opt_base, public_seed, 0, leaf);
                optimize_hand_order_with_scratch(&opt_base, &idxs, scratch)
                    .map(|o| (o.joker_swaps, o.hand_swaps))
            })) {
                Ok(plan) => plan,
                Err(_) => {
                    row_flags[c].store(LA_FLAG_INVALID, Ordering::Relaxed);
                    continue;
                }
            }
        } else {
            None
        };
        let first = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            lookahead_eval_one_with_scratch(
                &base,
                public_seed,
                0,
                action_type,
                &idxs,
                order_plan.as_ref(),
                version,
                scratch,
                leaf,
            )
        })) {
            Ok(res) => res,
            Err(_) => {
                row_flags[c].store(LA_FLAG_INVALID, Ordering::Relaxed);
                continue;
            }
        };
        let (t0, tok0) = match first {
            Ok(v) => v,
            Err(_) => {
                row_flags[c].store(LA_FLAG_INVALID, Ordering::Relaxed);
                continue;
            }
        };
        let flat_cand = flat_start + c;
        if t0 == LA_TERMINAL_WIN {
            row_flags[c].store(
                LA_FLAG_VALID | LA_FLAG_INSTANT_WIN | LA_FLAG_EVALUATED,
                Ordering::Relaxed,
            );
            // SAFETY: this candidate's terminal slots are exclusively owned by this row worker.
            unsafe {
                ptrs.fill_terminal(flat_cand * k_shuffles, LA_TERMINAL_WIN);
            }
            continue;
        }
        if t0 == LA_TERMINAL_LOSS && hands_left <= 1 && action_type == 3 {
            row_flags[c].store(
                LA_FLAG_VALID | LA_FLAG_INSTANT_LOSS | LA_FLAG_EVALUATED,
                Ordering::Relaxed,
            );
            // SAFETY: this candidate's terminal slots are exclusively owned by this row worker.
            unsafe {
                ptrs.fill_terminal(flat_cand * k_shuffles, LA_TERMINAL_LOSS);
            }
            continue;
        }
        let (tokens0, summary0) = match tok0 {
            Some((tok, summary)) => (Some(Box::new(tok)), Some(Box::new(summary))),
            None => (None, None),
        };
        let task_base = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut cloned = base.clone();
            sanitize_game_sort_ids(&mut cloned);
            cloned
        })) {
            Ok(cloned) => cloned,
            Err(_) => {
                row_flags[c].store(LA_FLAG_INVALID, Ordering::Relaxed);
                continue;
            }
        };
        tasks.push(LookaheadPendingTask {
            flat_cand,
            base: task_base,
            public_seed,
            action_type,
            indices: idxs,
            order_plan,
            terminal0: t0,
            tokens0,
            summary0,
        });
    }
    tasks
}

#[allow(clippy::too_many_arguments)]
fn lookahead_finish_task_zero_copy(
    task: &LookaheadPendingTask,
    version: TokenVersion,
    k_shuffles: usize,
    deadline: Instant,
    aborted: &AtomicBool,
    flags: &[AtomicU8],
    ptrs: OutputPtrs,
    scratch: &mut SolverScratch,
    leaf: &mut LookaheadLeafScratch,
) {
    let flat_base = task.flat_cand * k_shuffles;
    // SAFETY: leaf 0 region belongs to this task's candidate and is not written elsewhere.
    unsafe {
        ptrs.write_terminal(flat_base, task.terminal0);
        if let (Some(tok), Some(summary)) = (task.tokens0.as_deref(), task.summary0.as_deref()) {
            ptrs.write_leaf(flat_base, tok, summary);
        }
    }
    if lookahead_deadline_hit(aborted, deadline) {
        flags[task.flat_cand].store(LA_FLAG_VALID | LA_FLAG_ABORTED, Ordering::Relaxed);
        return;
    }
    let mut complete = true;
    for kk in 1..k_shuffles {
        if lookahead_deadline_hit(aborted, deadline) {
            complete = false;
            break;
        }
        let out = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            lookahead_eval_one_with_scratch(
                &task.base,
                task.public_seed,
                kk,
                task.action_type,
                &task.indices,
                task.order_plan.as_ref(),
                version,
                scratch,
                leaf,
            )
        })) {
            Ok(res) => res,
            Err(_) => Err("lookahead leaf panicked".to_string()),
        };
        match out {
            Ok((t, tok)) => {
                // SAFETY: leaf (flat_cand, kk) is exclusively owned by this task.
                unsafe {
                    ptrs.write_terminal(flat_base + kk, t);
                    if let Some((tok, summary)) = tok.as_ref() {
                        ptrs.write_leaf(flat_base + kk, tok, summary);
                    }
                }
            }
            Err(_) => {
                complete = false;
                break;
            }
        }
    }
    if complete {
        flags[task.flat_cand].store(LA_FLAG_VALID | LA_FLAG_EVALUATED, Ordering::Relaxed);
    } else {
        flags[task.flat_cand].store(LA_FLAG_VALID | LA_FLAG_ABORTED, Ordering::Relaxed);
        aborted.store(true, Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_combat_lookahead_into(
    rows: &[LookaheadRowState<'_>],
    version: TokenVersion,
    n_threads: usize,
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
    let k_active = rows.len();
    if max_candidates == 0 || k_shuffles == 0 {
        return Err("lookahead max_candidates and k_shuffles must be > 0".to_string());
    }
    if !budget_ms.is_finite() || budget_ms < 0.0 {
        return Err("lookahead budget_ms must be finite and >= 0".to_string());
    }
    if max_candidates > MAX_LOOKAHEAD_CANDIDATES {
        return Err(format!(
            "lookahead max_candidates must be <= {MAX_LOOKAHEAD_CANDIDATES}, got {max_candidates}"
        ));
    }
    if k_shuffles > MAX_LOOKAHEAD_SHUFFLES {
        return Err(format!(
            "lookahead k_shuffles must be <= {MAX_LOOKAHEAD_SHUFFLES}, got {k_shuffles}"
        ));
    }
    if n_threads > MAX_THREAD_COUNT {
        return Err(format!(
            "lookahead n_threads must be <= {MAX_THREAD_COUNT}, got {n_threads}"
        ));
    }
    let total_cands = checked_mul_len(k_active, max_candidates, "total_candidates")?;
    if total_cands > MAX_LOOKAHEAD_TOTAL_CANDS {
        return Err(format!(
            "lookahead total candidates must be <= {MAX_LOOKAHEAD_TOTAL_CANDS}, got {total_cands}"
        ));
    }
    if action_types.len() < total_cands || card_masks.len() < total_cands || counts.len() < k_active
    {
        return Err("lookahead input buffers too small for active batch".to_string());
    }
    let total_rows = checked_mul_len(total_cands, k_shuffles, "total_rows")?;
    if total_rows > MAX_LOOKAHEAD_TOTAL_ROWS {
        return Err(format!(
            "lookahead total rows must be <= {MAX_LOOKAHEAD_TOTAL_ROWS}, got {total_rows}"
        ));
    }
    let g_dim = version.global_dim();
    let grp_dim = version.group_flat_dim();
    let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
    let global_len = checked_mul_len(total_rows, g_dim, "global_out length")?;
    let group_len = checked_mul_len(total_rows, grp_dim, "group_out length")?;
    let cat_len = checked_mul_len(total_rows, cat_stride, "cat_out length")?;
    let pad_len = checked_mul_len(total_rows, TOKEN_SEQ_LEN, "pad_out length")?;
    if cand_flags_out.len() < total_cands
        || terminal_out.len() < total_rows
        || global_out.len() < global_len
        || group_out.len() < group_len
        || cat_out.len() < cat_len
        || pad_out.len() < pad_len
    {
        return Err("lookahead output buffers too small for active batch".to_string());
    }
    if let Some(ref s) = summary_out {
        let summary_len =
            checked_mul_len(total_rows, PHYSICS_SUMMARY_DIM, "physics_summary length")?;
        if s.len() < summary_len {
            return Err("lookahead summary output buffer too small for active batch".to_string());
        }
    }
    for v in cand_flags_out[..total_cands].iter_mut() {
        *v = 0;
    }
    for v in terminal_out[..total_rows].iter_mut() {
        *v = LA_TERMINAL_NONE;
    }
    if k_active == 0 {
        return Ok(0);
    }
    let deadline = if budget_ms.is_finite() && budget_ms > 0.0 {
        Instant::now() + Duration::from_secs_f64(budget_ms / 1000.0)
    } else {
        Instant::now()
    };
    let aborted = AtomicBool::new(false);
    let flags: Vec<AtomicU8> = (0..total_cands).map(|_| AtomicU8::new(0)).collect();
    let summary_ptr = summary_out.map_or(0, |s| s.as_mut_ptr() as usize);
    let ptrs = OutputPtrs {
        terminal: terminal_out.as_mut_ptr(),
        global: global_out.as_mut_ptr(),
        group: group_out.as_mut_ptr(),
        cat: cat_out.as_mut_ptr(),
        pad: pad_out.as_mut_ptr(),
        summary: summary_ptr as *mut f32,
        g_dim,
        grp_dim,
        cat_stride,
        k_shuffles,
    };
    let next_row = AtomicUsize::new(0);
    let n_row_workers = n_threads.max(1).min(k_active);
    let phase_a_out = std::thread::scope(|s| -> Result<Vec<Vec<LookaheadPendingTask>>, String> {
        let mut handles = Vec::with_capacity(n_row_workers);
        for _ in 0..n_row_workers {
            let next_row_ref = &next_row;
            let aborted_ref = &aborted;
            let flags_ref = &flags;
            handles.push(
                s.spawn(move || -> Result<Vec<LookaheadPendingTask>, String> {
                    let mut scratch = SolverScratch::default();
                    let mut leaf = LookaheadLeafScratch::default();
                    let mut out = Vec::new();
                    loop {
                        let row = next_row_ref.fetch_add(1, Ordering::Relaxed);
                        if row >= k_active {
                            break;
                        }
                        let n_cand = usize::from(counts[row]).min(max_candidates);
                        if n_cand == 0 {
                            continue;
                        }
                        let cand_start = row * max_candidates;
                        let row_state = rows[row];
                        let Some(game) = row_state.game else {
                            for c in 0..n_cand {
                                flags_ref[cand_start + c].store(LA_FLAG_ABORTED, Ordering::Relaxed);
                            }
                            continue;
                        };
                        let Some(snap) = row_state.snap else {
                            for c in 0..n_cand {
                                flags_ref[cand_start + c].store(LA_FLAG_ABORTED, Ordering::Relaxed);
                            }
                            continue;
                        };
                        let tasks =
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                lookahead_pre_row_zero_copy(
                                    cand_start,
                                    game,
                                    snap,
                                    version,
                                    row_state.optimize_order,
                                    &action_types[cand_start..cand_start + n_cand],
                                    &card_masks[cand_start..cand_start + n_cand],
                                    n_cand,
                                    k_shuffles,
                                    debug_hidden_deck_salt,
                                    deadline,
                                    aborted_ref,
                                    &flags_ref[cand_start..cand_start + n_cand],
                                    ptrs,
                                    &mut scratch,
                                    &mut leaf,
                                )
                            })) {
                                Ok(tasks) => tasks,
                                Err(_) => {
                                    for c in 0..n_cand {
                                        flags_ref[cand_start + c]
                                            .store(LA_FLAG_INVALID, Ordering::Relaxed);
                                    }
                                    continue;
                                }
                            };
                        out.extend(tasks);
                    }
                    Ok(out)
                }),
            );
        }
        let mut all = Vec::with_capacity(n_row_workers);
        for h in handles {
            all.push(
                h.join()
                    .map_err(|_| "lookahead pre worker thread panicked".to_string())??,
            );
        }
        Ok(all)
    })?;
    let mut pending_tasks: Vec<LookaheadPendingTask> = Vec::new();
    for chunk_out in phase_a_out {
        pending_tasks.extend(chunk_out);
    }
    if !pending_tasks.is_empty() {
        let tasks = pending_tasks;
        let next_task = AtomicUsize::new(0);
        let n_task_workers = n_threads.max(1).min(total_cands).max(1);
        std::thread::scope(|s| -> Result<(), String> {
            let mut handles = Vec::with_capacity(n_task_workers);
            for _ in 0..n_task_workers {
                let tasks_ref = &tasks;
                let next_task_ref = &next_task;
                let aborted_ref = &aborted;
                let flags_ref = &flags;
                handles.push(s.spawn(move || {
                    let mut scratch = SolverScratch::default();
                    let mut leaf = LookaheadLeafScratch::default();
                    loop {
                        let slot_i = next_task_ref.fetch_add(1, Ordering::Relaxed);
                        if slot_i >= tasks_ref.len() {
                            break;
                        }
                        // Match the legacy LIFO task-pop order.
                        let task = &tasks_ref[tasks_ref.len() - 1 - slot_i];
                        lookahead_finish_task_zero_copy(
                            task,
                            version,
                            k_shuffles,
                            deadline,
                            aborted_ref,
                            flags_ref,
                            ptrs,
                            &mut scratch,
                            &mut leaf,
                        );
                    }
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| "lookahead task worker thread panicked".to_string())?;
            }
            Ok(())
        })?;
    }
    for i in 0..total_cands {
        cand_flags_out[i] = flags[i].load(Ordering::Relaxed);
    }
    // Never leave stale token rows on invalid/aborted/terminal candidates: previous calls may
    // have reused the caller's buffers.
    for (flat_row, &term) in terminal_out.iter().take(total_rows).enumerate() {
        let cand = flat_row / k_shuffles;
        let flag = flags[cand].load(Ordering::Relaxed);
        let evaluated = flag & LA_FLAG_VALID != 0 && flag & LA_FLAG_EVALUATED != 0;
        if !evaluated || term != LA_TERMINAL_NONE {
            // SAFETY: all worker threads have joined; each flat_row is owned by this call.
            unsafe {
                ptrs.zero_leaf(flat_row);
            }
        }
    }
    Ok(k_active)
}

// ---------------------------------------------------------------------------
// Phase R2-A: deterministic Shop / Pack / Joker-Order lookahead
// ---------------------------------------------------------------------------

pub const SHOP_LA_FLAG_VALID: u8 = 1 << 0;
pub const SHOP_LA_FLAG_STOCHASTIC: u8 = 1 << 1;
pub const SHOP_LA_FLAG_INVALID: u8 = 1 << 2;
pub const SHOP_LA_FLAG_ABORTED: u8 = 1 << 3;
pub const SHOP_LA_FLAG_EVALUATED: u8 = 1 << 4;

#[derive(Clone, Copy)]
pub(crate) struct ShopLookaheadRowState<'a> {
    pub game: Option<&'a Game>,
    pub snap: Option<&'a StateSnapshot>,
    pub mask: Option<&'a ActionMask>,
    pub physics_cache: Option<&'a PhysicsProbeCache>,
}

struct ShopRowInfo<'a> {
    base: Arc<Game>,
    snap: &'a StateSnapshot,
    mask: &'a ActionMask,
    physics_cache: &'a PhysicsProbeCache,
    legal: Vec<Action>,
    public_seed: u64,
}

struct ShopJob {
    row: usize,
    flat_cand: usize,
    a1: i64,
    a2: i64,
}

struct ShopActionPolicy;

impl ActionPolicy for ShopActionPolicy {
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
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        index: usize,
    ) -> Option<Vec<usize>> {
        choose_consumable_targets(snapshot, mask, index)
    }

    fn pack_targets(
        &self,
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        index: usize,
    ) -> Option<Vec<usize>> {
        choose_pack_card_targets(snapshot, mask, index)
    }
}

#[derive(Clone, Copy)]
struct ShopTokenPtrs {
    global: *mut f32,
    group: *mut f32,
    cat: *mut i64,
    pad: *mut u8,
    summary: *mut f32,
    g_dim: usize,
    grp_dim: usize,
    cat_stride: usize,
}

// SAFETY: each candidate flat row is written by exactly one worker task.
unsafe impl Send for ShopTokenPtrs {}
// SAFETY: see above; writes target disjoint candidate rows.
unsafe impl Sync for ShopTokenPtrs {}

impl ShopTokenPtrs {
    #[inline]
    unsafe fn zero_leaf(&self, flat_cand: usize) {
        // SAFETY: caller owns the flat candidate row and validated buffer lengths.
        unsafe {
            std::slice::from_raw_parts_mut(self.global.add(flat_cand * self.g_dim), self.g_dim)
                .fill(0.0);
            std::slice::from_raw_parts_mut(self.group.add(flat_cand * self.grp_dim), self.grp_dim)
                .fill(0.0);
            std::slice::from_raw_parts_mut(
                self.cat.add(flat_cand * self.cat_stride),
                self.cat_stride,
            )
            .fill(0);
            std::slice::from_raw_parts_mut(self.pad.add(flat_cand * TOKEN_SEQ_LEN), TOKEN_SEQ_LEN)
                .fill(0);
            if !self.summary.is_null() {
                std::slice::from_raw_parts_mut(
                    self.summary.add(flat_cand * PHYSICS_SUMMARY_DIM),
                    PHYSICS_SUMMARY_DIM,
                )
                .fill(0.0);
            }
        }
    }

    #[inline]
    unsafe fn write_leaf(&self, flat_cand: usize, tok: &EntityTokens, summary: &PhysicsSummary) {
        // SAFETY: caller owns the flat candidate row and validated buffer lengths.
        unsafe {
            let global =
                std::slice::from_raw_parts_mut(self.global.add(flat_cand * self.g_dim), self.g_dim);
            let group = std::slice::from_raw_parts_mut(
                self.group.add(flat_cand * self.grp_dim),
                self.grp_dim,
            );
            let cat = std::slice::from_raw_parts_mut(
                self.cat.add(flat_cand * self.cat_stride),
                self.cat_stride,
            );
            let pad = std::slice::from_raw_parts_mut(
                self.pad.add(flat_cand * TOKEN_SEQ_LEN),
                TOKEN_SEQ_LEN,
            );
            tok.write_into(global, group, cat, pad);
            if !self.summary.is_null() {
                std::slice::from_raw_parts_mut(
                    self.summary.add(flat_cand * PHYSICS_SUMMARY_DIM),
                    PHYSICS_SUMMARY_DIM,
                )
                .copy_from_slice(summary.as_slice());
            }
        }
    }
}

fn canonicalize_hidden_deck(game: &mut Game) {
    let deck = game.gs.areas.deck();
    let n = deck.len();
    if n <= 1 {
        return;
    }
    let mut keyed: Vec<((u64, u32), usize)> = deck
        .iter()
        .enumerate()
        .map(|(i, c)| (lookahead_card_key(c), i))
        .collect();
    keyed.sort_by_key(|a| a.0);
    let order: Vec<usize> = keyed.into_iter().map(|(_, i)| i).collect();
    game.gs.areas.reorder(AreaId::Deck, &order);
}

fn reseed_shop_rng(
    game: &mut Game,
    seed_buf: &mut String,
    public_seed: u64,
    flat_cand: usize,
    ply: usize,
) {
    use std::fmt::Write as _;
    seed_buf.clear();
    let _ = write!(
        seed_buf,
        "FSD_SHOP_LOOKAHEAD_P0_{public_seed:016x}_{flat_cand:04}_{ply}"
    );
    game.gs.rng = Rng::new(seed_buf);
}

fn is_stochastic_macro_code(macro_id: i64) -> bool {
    if !(0..=35).contains(&macro_id) {
        return false;
    }
    matches!(
        canonical_op_for_macro(macro_id as usize),
        MacroOp::Reroll | MacroOp::OpenBooster | MacroOp::RerollBoss | MacroOp::NextRound
    )
}

fn action_is_legal(legal: &[Action], action: &Action) -> bool {
    match action {
        Action::UseConsumable { index, .. } => legal
            .iter()
            .any(|a| matches!(a, Action::UseConsumable { index: i, .. } if i == index)),
        Action::BuyAndUse { index, .. } => legal
            .iter()
            .any(|a| matches!(a, Action::BuyAndUse { index: i, .. } if i == index)),
        Action::PickPackCard { index, .. } => legal
            .iter()
            .any(|a| matches!(a, Action::PickPackCard { index: i, .. } if i == index)),
        _ => legal.iter().any(|a| a == action),
    }
}

fn resolve_shop_action(
    macro_id: i64,
    phase: Phase,
    snapshot: &StateSnapshot,
    mask: &ActionMask,
) -> Option<Action> {
    if !(0..=35).contains(&macro_id) {
        return None;
    }
    let mut rerolls = 0usize;
    let action = resolve_macro_action(
        macro_id as usize,
        phase,
        snapshot,
        mask,
        &ShopActionPolicy,
        &mut rerolls,
    );
    Some(action)
}

fn rng_was_consumed(game: &Game) -> bool {
    game.gs.rng.stream_count() > 0
}

fn tokens_are_finite(tokens: &EntityTokens) -> bool {
    tokens.global_active().iter().all(|v| v.is_finite())
        && tokens.group_active().iter().all(|v| v.is_finite())
}

#[allow(clippy::too_many_arguments)]
fn evaluate_shop_candidate(
    row: &ShopRowInfo<'_>,
    job: &ShopJob,
    version: TokenVersion,
    scratch: &mut SolverScratch,
    game_work: &mut Option<Game>,
    seed_buf: &mut String,
    physics_cache: &mut PhysicsProbeCache,
) -> (u8, Option<(EntityTokens, PhysicsSummary)>) {
    let Some(action1) = resolve_shop_action(job.a1, row.base.gs.phase, row.snap, row.mask) else {
        return (SHOP_LA_FLAG_INVALID, None);
    };
    if !action_is_legal(&row.legal, &action1) {
        return (SHOP_LA_FLAG_INVALID, None);
    }
    let game = game_work.get_or_insert_with(|| {
        let mut cloned = (*row.base).clone();
        sanitize_game_sort_ids(&mut cloned);
        cloned
    });
    game.clone_from(&row.base);
    sanitize_game_sort_ids(game);
    reseed_shop_rng(game, seed_buf, row.public_seed, job.flat_cand, 0);
    if game.step_in_place(&action1).is_err() {
        return (SHOP_LA_FLAG_INVALID, None);
    }
    if rng_was_consumed(game) {
        return (SHOP_LA_FLAG_STOCHASTIC, None);
    }

    if job.a2 >= 0 {
        if is_stochastic_macro_code(job.a2) {
            return (SHOP_LA_FLAG_STOCHASTIC, None);
        }
        let snap1 = extract_snapshot(game);
        let legal2 = game.legal_actions();
        let mask1 = extract_action_mask_from_legal_ref(game, &legal2);
        let Some(action2) = resolve_shop_action(job.a2, game.gs.phase, &snap1, &mask1) else {
            return (SHOP_LA_FLAG_INVALID, None);
        };
        if !action_is_legal(&legal2, &action2) {
            return (SHOP_LA_FLAG_INVALID, None);
        }
        reseed_shop_rng(game, seed_buf, row.public_seed, job.flat_cand, 1);
        if game.step_in_place(&action2).is_err() {
            return (SHOP_LA_FLAG_INVALID, None);
        }
        if rng_was_consumed(game) {
            return (SHOP_LA_FLAG_STOCHASTIC, None);
        }
    }

    let snap = extract_snapshot(game);
    physics_cache.reset_from_base(row.physics_cache);
    let (physics, probe_detail) = compute_physics_hint_cached_with_detail(game, physics_cache);
    let (boss_impact, boss_detail) = estimate_boss_impact_detail(&snap);
    let combat_sol = if game.gs.phase == Phase::SelectingHand {
        let mask = extract_action_mask(game);
        let mut sol = solve_combat_probe_play(game, false, scratch);
        if let Some(s) = sol.as_mut() {
            enrich_combat_features(&snap, &mask, s);
        }
        sol
    } else {
        None
    };
    let combat_hint = combat_sol.as_ref().map(|s| CombatHint {
        expected_score: s.expected_score,
        clears_blind: s.clears_blind,
        hand_type: s.hand_type.clone(),
        best_discard_ev: s.best_discard_ev,
        discard_upgrade_prob: s.discard_upgrade_prob,
        best_chips: s.best_chips,
        best_mult: s.best_mult,
    });
    let summary = build_physics_summary(
        &snap,
        combat_sol.as_ref(),
        &PlaySubsets::default(),
        &boss_detail,
        &probe_detail,
    );
    let tokens = encode_entity_tokens_for(
        version,
        &snap,
        combat_hint.as_ref(),
        Some(&boss_impact),
        Some(&physics),
    );
    if !tokens_are_finite(&tokens) {
        return (SHOP_LA_FLAG_INVALID, None);
    }
    (
        SHOP_LA_FLAG_VALID | SHOP_LA_FLAG_EVALUATED,
        Some((tokens, summary)),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_shop_lookahead_into(
    rows: &[ShopLookaheadRowState<'_>],
    version: TokenVersion,
    n_threads: usize,
    actions_flat: &[i64],
    counts: &[i64],
    max_candidates: usize,
    budget_ms: f64,
    valid_out: &mut [u8],
    mut flags_out: Option<&mut [u8]>,
    global_out: &mut [f32],
    group_out: &mut [f32],
    cat_out: &mut [i64],
    pad_out: &mut [u8],
    summary_out: Option<&mut [f32]>,
) -> Result<usize, String> {
    let k_active = rows.len();
    if max_candidates == 0 {
        return Err("shop lookahead max_candidates must be > 0".to_string());
    }
    if !budget_ms.is_finite() || budget_ms < 0.0 {
        return Err("shop lookahead budget_ms must be finite and >= 0".to_string());
    }
    if max_candidates > MAX_LOOKAHEAD_CANDIDATES {
        return Err(format!(
            "shop lookahead max_candidates must be <= {MAX_LOOKAHEAD_CANDIDATES}, got {max_candidates}"
        ));
    }
    if n_threads > MAX_THREAD_COUNT {
        return Err(format!(
            "shop lookahead n_threads must be <= {MAX_THREAD_COUNT}, got {n_threads}"
        ));
    }
    if counts.len() < k_active {
        return Err("shop lookahead counts buffer too small for active batch".to_string());
    }
    let total_cands = checked_mul_len(k_active, max_candidates, "shop total_candidates")?;
    if total_cands > MAX_LOOKAHEAD_TOTAL_CANDS {
        return Err(format!(
            "shop lookahead total candidates must be <= {MAX_LOOKAHEAD_TOTAL_CANDS}, got {total_cands}"
        ));
    }
    let needed_actions = checked_mul_len(total_cands, 2, "shop actions length")?;
    if actions_flat.len() < needed_actions {
        return Err("shop lookahead action buffer too small for active batch".to_string());
    }
    let g_dim = version.global_dim();
    let grp_dim = version.group_flat_dim();
    let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
    let global_len = checked_mul_len(total_cands, g_dim, "shop global_out length")?;
    let group_len = checked_mul_len(total_cands, grp_dim, "shop group_out length")?;
    let cat_len = checked_mul_len(total_cands, cat_stride, "shop cat_out length")?;
    let pad_len = checked_mul_len(total_cands, TOKEN_SEQ_LEN, "shop pad_out length")?;
    if valid_out.len() < total_cands
        || global_out.len() < global_len
        || group_out.len() < group_len
        || cat_out.len() < cat_len
        || pad_out.len() < pad_len
    {
        return Err("shop lookahead output buffer too small for active batch".to_string());
    }
    if let Some(ref s) = summary_out {
        let summary_len = checked_mul_len(
            total_cands,
            PHYSICS_SUMMARY_DIM,
            "shop physics_summary length",
        )?;
        if s.len() < summary_len {
            return Err("shop lookahead summary buffer too small for active batch".to_string());
        }
    }
    if let Some(f) = flags_out.as_deref()
        && f.len() < total_cands
    {
        return Err("shop lookahead flags buffer too small for active batch".to_string());
    }
    valid_out[..total_cands].fill(0);
    if let Some(f) = flags_out.as_deref_mut() {
        f[..total_cands].fill(SHOP_LA_FLAG_INVALID);
    }
    if k_active == 0 {
        return Ok(0);
    }
    let deadline = if budget_ms.is_finite() && budget_ms > 0.0 {
        Instant::now() + Duration::from_secs_f64(budget_ms / 1000.0)
    } else {
        Instant::now()
    };
    let aborted = AtomicBool::new(false);
    let flags: Vec<AtomicU8> = (0..total_cands)
        .map(|_| AtomicU8::new(SHOP_LA_FLAG_INVALID))
        .collect();
    let ptrs = ShopTokenPtrs {
        global: global_out.as_mut_ptr(),
        group: group_out.as_mut_ptr(),
        cat: cat_out.as_mut_ptr(),
        pad: pad_out.as_mut_ptr(),
        summary: summary_out.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
        g_dim,
        grp_dim,
        cat_stride,
    };

    let mut row_infos: Vec<Option<ShopRowInfo<'_>>> = (0..k_active).map(|_| None).collect();
    let mut jobs: Vec<ShopJob> = Vec::new();
    for row in 0..k_active {
        let n_cand = usize::try_from(counts[row])
            .unwrap_or(0)
            .min(max_candidates);
        if n_cand == 0 {
            continue;
        }
        let flat_start = row * max_candidates;
        let row_state = rows[row];
        let (Some(game), Some(snap), Some(mask), Some(physics_cache)) = (
            row_state.game,
            row_state.snap,
            row_state.mask,
            row_state.physics_cache,
        ) else {
            for c in 0..n_cand {
                flags[flat_start + c].store(SHOP_LA_FLAG_INVALID, Ordering::Relaxed);
            }
            continue;
        };
        if !matches!(game.gs.phase, Phase::Shop | Phase::PackOpening) {
            for c in 0..n_cand {
                flags[flat_start + c].store(SHOP_LA_FLAG_INVALID, Ordering::Relaxed);
            }
            continue;
        }
        let setup = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || -> (Game, Vec<Action>, u64, Vec<ShopJob>) {
                let mut base = game.clone();
                sanitize_game_sort_ids(&mut base);
                canonicalize_hidden_deck(&mut base);
                base.gs.rng = Rng::new("FSD_SHOP_LOOKAHEAD_BASE");
                let legal = base.legal_actions();
                let public_seed = lookahead_public_seed(snap);
                let mut row_jobs = Vec::new();
                for c in 0..n_cand {
                    let pos = (flat_start + c) * 2;
                    let a1 = actions_flat[pos];
                    let a2 = actions_flat[pos + 1];
                    if a1 < 0 {
                        flags[flat_start + c].store(SHOP_LA_FLAG_INVALID, Ordering::Relaxed);
                        continue;
                    }
                    row_jobs.push(ShopJob {
                        row,
                        flat_cand: flat_start + c,
                        a1,
                        a2,
                    });
                }
                (base, legal, public_seed, row_jobs)
            },
        ));
        match setup {
            Ok((base, legal, public_seed, row_jobs)) => {
                row_infos[row] = Some(ShopRowInfo {
                    base: Arc::new(base),
                    snap,
                    mask,
                    physics_cache,
                    legal,
                    public_seed,
                });
                jobs.extend(row_jobs);
            }
            Err(_) => {
                for c in 0..n_cand {
                    flags[flat_start + c].store(SHOP_LA_FLAG_INVALID, Ordering::Relaxed);
                }
            }
        }
    }

    if !jobs.is_empty() {
        // Stable partition: schedule cheap 1-ply candidates first so expensive physics-heavy
        // 2-ply tasks start early across workers.
        jobs.sort_by_key(|j| j.a2 >= 0);
        let run_worker_jobs = |jobs_ref: &[ShopJob]| -> Result<(), String> {
            let mut scratch = SolverScratch::default();
            let mut game_work: Option<Game> = None;
            let mut seed_buf = String::new();
            let mut physics_cache = PhysicsProbeCache::default();
            for job in jobs_ref {
                if lookahead_deadline_hit(&aborted, deadline) {
                    flags[job.flat_cand].store(SHOP_LA_FLAG_ABORTED, Ordering::Relaxed);
                    continue;
                }
                if is_stochastic_macro_code(job.a1) {
                    flags[job.flat_cand].store(SHOP_LA_FLAG_STOCHASTIC, Ordering::Relaxed);
                    continue;
                }
                let Some(row_info) = row_infos[job.row].as_ref() else {
                    flags[job.flat_cand].store(SHOP_LA_FLAG_INVALID, Ordering::Relaxed);
                    continue;
                };
                let (flag, maybe_tokens) =
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        evaluate_shop_candidate(
                            row_info,
                            job,
                            version,
                            &mut scratch,
                            &mut game_work,
                            &mut seed_buf,
                            &mut physics_cache,
                        )
                    })) {
                        Ok(res) => res,
                        Err(_) => (SHOP_LA_FLAG_INVALID, None),
                    };
                if flag & SHOP_LA_FLAG_VALID == 0 {
                    flags[job.flat_cand].store(flag, Ordering::Relaxed);
                    continue;
                }
                if lookahead_deadline_hit(&aborted, deadline) {
                    flags[job.flat_cand].store(SHOP_LA_FLAG_ABORTED, Ordering::Relaxed);
                    continue;
                }
                if let Some((tokens, summary)) = maybe_tokens.as_ref() {
                    // SAFETY: flat_cand belongs exclusively to this job.
                    unsafe {
                        ptrs.write_leaf(job.flat_cand, tokens, summary);
                    }
                }
                flags[job.flat_cand].store(flag, Ordering::Relaxed);
            }
            Ok(())
        };
        let n_workers = n_threads.max(1).min(jobs.len());
        if n_workers == 1 {
            // Keep the calling thread (and its thread-local physics plan cache) warm.
            run_worker_jobs(&jobs)?;
        } else {
            let next_job = AtomicUsize::new(0);
            let row_infos_ref = &row_infos;
            std::thread::scope(|scope| -> Result<(), String> {
                let mut handles = Vec::with_capacity(n_workers);
                for _ in 0..n_workers {
                    let jobs_ref = &jobs;
                    let next_job_ref = &next_job;
                    let aborted_ref = &aborted;
                    let flags_ref = &flags;
                    let ptrs_ref = ptrs;
                    handles.push(scope.spawn(move || -> Result<(), String> {
                        let mut scratch = SolverScratch::default();
                        let mut game_work: Option<Game> = None;
                        let mut seed_buf = String::new();
                        let mut physics_cache = PhysicsProbeCache::default();
                        loop {
                            let job_idx = next_job_ref.fetch_add(1, Ordering::Relaxed);
                            if job_idx >= jobs_ref.len() {
                                break;
                            }
                            let job = &jobs_ref[job_idx];
                            if lookahead_deadline_hit(aborted_ref, deadline) {
                                flags_ref[job.flat_cand]
                                    .store(SHOP_LA_FLAG_ABORTED, Ordering::Relaxed);
                                break;
                            }
                            if is_stochastic_macro_code(job.a1) {
                                flags_ref[job.flat_cand]
                                    .store(SHOP_LA_FLAG_STOCHASTIC, Ordering::Relaxed);
                                continue;
                            }
                            let Some(row_info) = row_infos_ref[job.row].as_ref() else {
                                flags_ref[job.flat_cand]
                                    .store(SHOP_LA_FLAG_INVALID, Ordering::Relaxed);
                                continue;
                            };
                            let (flag, maybe_tokens) =
                                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    evaluate_shop_candidate(
                                        row_info,
                                        job,
                                        version,
                                        &mut scratch,
                                        &mut game_work,
                                        &mut seed_buf,
                                        &mut physics_cache,
                                    )
                                })) {
                                    Ok(res) => res,
                                    Err(_) => (SHOP_LA_FLAG_INVALID, None),
                                };
                            if flag & SHOP_LA_FLAG_VALID == 0 {
                                flags_ref[job.flat_cand].store(flag, Ordering::Relaxed);
                                continue;
                            }
                            if lookahead_deadline_hit(aborted_ref, deadline) {
                                flags_ref[job.flat_cand]
                                    .store(SHOP_LA_FLAG_ABORTED, Ordering::Relaxed);
                                continue;
                            }
                            if let Some((tokens, summary)) = maybe_tokens.as_ref() {
                                // SAFETY: flat_cand belongs exclusively to this job.
                                unsafe {
                                    ptrs_ref.write_leaf(job.flat_cand, tokens, summary);
                                }
                            }
                            flags_ref[job.flat_cand].store(flag, Ordering::Relaxed);
                        }
                        Ok(())
                    }));
                }
                for handle in handles {
                    handle
                        .join()
                        .map_err(|_| "shop lookahead worker thread panicked".to_string())??;
                }
                Ok(())
            })?;
        }
    }

    for i in 0..total_cands {
        let flag = flags[i].load(Ordering::Relaxed);
        let is_valid = flag & SHOP_LA_FLAG_VALID != 0;
        valid_out[i] = u8::from(is_valid);
        if let Some(f) = flags_out.as_deref_mut() {
            f[i] = flag;
        }
        if !is_valid {
            // SAFETY: the worker threads joined above; `i` is a unique active flat row.
            unsafe {
                ptrs.zero_leaf(i);
            }
        }
    }
    Ok(k_active)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::run::RunSpec;
    use jackdaw_data::centers;

    fn ante8_boss_selecting_game(seed: &str, losing: bool) -> Game {
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: seed.to_string(),
            challenge: None,
        })
        .expect("game init");
        game.step(&Action::SelectBlind).expect("select blind");
        assert_eq!(game.gs.phase, Phase::SelectingHand);
        game.gs.round_resets.ante = 8.0;
        game.gs.win_ante = 8.0;
        game.gs.won = false;
        let boss_id = jackdaw_data::blind_by_key("bl_hook").expect("boss blind");
        let blind = game.gs.blind.as_mut().expect("active blind");
        blind.key = Some(boss_id);
        blind.boss = true;
        blind.disabled = false;
        blind.chips = if losing { 1_000_000.0 } else { 1.0 };
        game.gs.chips = 0.0;
        game.gs.current_round.hands_left = 1.0;
        game
    }

    #[test]
    fn lookahead_terminal_distinguishes_ante8_boss_defeat_from_genuine_win() {
        let mut scratch = SolverScratch::default();
        let loss_game = ante8_boss_selecting_game("LA_ANTE8_LOSS_0", true);
        let (loss_terminal, loss_tokens) = lookahead_eval_one(
            &loss_game,
            0,
            0,
            3,
            &[0],
            None,
            &PhysicsHint::default(),
            TokenVersion::V7,
            &mut scratch,
        )
        .expect("loss eval");
        assert_eq!(
            loss_terminal, LA_TERMINAL_LOSS,
            "Ante-8 Boss defeat must classify as terminal loss"
        );
        assert!(loss_tokens.is_none());

        let win_game = ante8_boss_selecting_game("LA_ANTE8_WIN_0", false);
        let (win_terminal, _win_tokens) = lookahead_eval_one(
            &win_game,
            0,
            0,
            3,
            &[0],
            None,
            &PhysicsHint::default(),
            TokenVersion::V7,
            &mut scratch,
        )
        .expect("win eval");
        assert_eq!(
            win_terminal, LA_TERMINAL_WIN,
            "genuine Ante-8 Boss win must classify as terminal win"
        );
    }
}
