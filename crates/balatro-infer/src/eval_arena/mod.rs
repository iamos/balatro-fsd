//! Parallel Rust-native Dual-Gate evaluation arena with zero HTTP/JSON overhead and full
//! `failure_telemetry` parity with `balatro-infer --bench-external`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Deterministic local non-cryptographic Fx hasher for internal telemetry maps/sets
/// (trusted keys only; mirrors `balatro-solver::physics_probe` without adding a dependency).
#[derive(Default)]
struct FxHasher(u64);

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl FxHasher {
    #[inline]
    fn add_to_hash(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while let Some((chunk, rest)) = bytes.split_first_chunk::<8>() {
            self.add_to_hash(u64::from_ne_bytes(*chunk));
            bytes = rest;
        }
        if let Some((chunk, rest)) = bytes.split_first_chunk::<4>() {
            self.add_to_hash(u64::from(u32::from_ne_bytes(*chunk)));
            bytes = rest;
        }
        if let Some((chunk, rest)) = bytes.split_first_chunk::<2>() {
            self.add_to_hash(u64::from(u16::from_ne_bytes(*chunk)));
            bytes = rest;
        }
        if let Some(&b) = bytes.first() {
            self.add_to_hash(u64::from(b));
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(u64::from(i));
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_to_hash(u64::from(i));
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
type FxHashSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

use balatro_core::action_map::{
    MAX_SHOP_REROLLS_SAFETY_BOUND, MacroOp, canonical_op_for_macro, card_mask_from_indices,
    decode_card_mask, fallback_discard_picks, resolve_macro_action, resolve_pointer_action,
    validate_followup_macro_id, validate_macro_action_id,
};
use balatro_core::encoder::{
    CombatHint, HYBRID_OBS_DIM, NUM_MACRO_ACTIONS, encode_hybrid_obs_and_mask, encode_macro_mask,
};
use balatro_core::physics_summary::{PHYSICS_SUMMARY_DIM, PhysicsSummary, ProbePhysicsDetail};
use balatro_core::pointer::{
    NUM_POINTER_ACTION_TYPES, POINTER_ACT_DISCARD_SUBSET, POINTER_ACT_PLAY_SUBSET,
    POINTER_ACT_SELL_CONSUMABLE, POINTER_ACT_SELL_JOKER, POINTER_NUM_CARD_ENTITIES, PointerMask,
};
use balatro_core::token_encoder::{
    ENTITY_SLOTS, EntityTokens, GROUP_NAMES, NUM_CAT_FIELDS, TOKEN_GROUPS, TOKEN_SEQ_LEN,
    TokenVersion, encode_entity_tokens_into,
};
use balatro_core::{
    ActionMask, PhaseKind, StateSnapshot, extract_action_mask,
    extract_action_mask_and_pointer_mask_into, extract_action_mask_from_legal_ref,
    extract_snapshot, repair_deadlocked_pack,
};
use balatro_solver::{
    CombatCandidates, CombatSolution, K_PLAY, PhysicsProbeCache, PlaySubset, PlaySubsets,
    SUBSET_MAX, SolverScratch, compute_physics_hint_cached_with_detail,
    estimate_boss_impact_detail, optimize_hand_order_with_scratch,
    solve_combat_with_subsets_and_candidates_opt, solve_combat_with_subsets_opt,
};
#[cfg(test)]
use balatro_solver::{compute_physics_hint_cached, estimate_boss_impact};
use jackdaw_core::action::Action;
use jackdaw_core::game::Game;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::Phase;
use jackdaw_data::{CenterId, centers};
use serde_json::{Value, json};

use crate::hybrid_env::{
    DISC_FEAT_ROW, PLAY_FEAT_ROW, SUBSET_FEAT_ROW, build_physics_summary, write_candidates_row,
    write_subsets_row,
};
pub use crate::lookahead::{
    LA_FLAG_ABORTED, LA_FLAG_EVALUATED, LA_FLAG_INSTANT_LOSS, LA_FLAG_INSTANT_WIN, LA_FLAG_INVALID,
    LA_FLAG_VALID,
};
use crate::lookahead::{
    LookaheadRowState, ShopLookaheadRowState, write_combat_lookahead_into,
    write_shop_lookahead_into,
};
use crate::{
    DiscardCandidates, DiscardSubset, K_DISC, enrich_combat_features, extract_discard_candidates,
    extract_discard_subsets_with_scratch, smart_discard_indices, total_planet_levels_gained,
};
#[cfg(test)]
use jackdaw_core::area::AreaId;

mod arena;
mod metrics;
mod slot;
#[cfg(test)]
mod tests;

pub use arena::*;
use metrics::*;
use slot::*;
