//! Pure-Rust Hybrid-Env (`obs_v4` + `macro_v3` + `balatro-solver` + `reward_v3.1`) and
//! persistent multi-threaded `HybridVecEnvCore` eliminating JSON/IPC/thread-spawn overhead.

use std::cell::UnsafeCell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};

/// Acquire a `Mutex` guard without propagating poison panics across worker boundaries.
#[inline]
pub(super) fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Wait on a `Condvar` without propagating poison panics across worker boundaries.
#[inline]
pub(super) fn wait_unpoisoned<'a, T>(cv: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(guard).unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
use balatro_core::action_map::decode_target_mask;
use balatro_core::action_map::{
    ActionContext, MacroOp, canonical_action_context, canonical_op_for_macro,
    card_mask_from_indices, decode_card_mask, pointer_action_macro_op, resolve_macro_action,
    resolve_pointer_action, validate_macro_action_id,
};
use balatro_core::encoder::{
    CombatHint, HYBRID_OBS_DIM, NUM_MACRO_ACTIONS, encode_hybrid_obs_and_mask, encode_macro_mask,
};
use balatro_core::physics_summary::{
    BossImpactDetail, PHYSICS_SUMMARY_DIM, PhysicsSummary, ProbePhysicsDetail,
    fill_snapshot_physics, log1p_scaled, poker_hand_id, ps_idx,
};
use balatro_core::pointer::{
    NUM_POINTER_ACTION_TYPES, POINTER_ACT_DISCARD_SUBSET, POINTER_ACT_PLAY_SUBSET,
    POINTER_ACT_SELL_CONSUMABLE, POINTER_ACT_SELL_JOKER, POINTER_NUM_CARD_ENTITIES, PointerMask,
};
#[cfg(test)]
use balatro_core::pointer::{
    POINTER_ACT_BUY_AND_USE_SHOP_ITEM, POINTER_ACT_BUY_PACK, POINTER_ACT_BUY_SHOP_ITEM,
    POINTER_ACT_BUY_VOUCHER, POINTER_ACT_CASH_OUT, POINTER_ACT_NEXT_ROUND,
    POINTER_ACT_PICK_PACK_ITEM, POINTER_ACT_REROLL_BOSS, POINTER_ACT_REROLL_SHOP,
    POINTER_ACT_SELECT_BLIND, POINTER_ACT_SKIP_BLIND, POINTER_ACT_SKIP_PACK,
    POINTER_ACT_USE_CONSUMABLE, POINTER_CONSUMABLE_TOKEN_START, POINTER_JOKER_TOKEN_START,
    POINTER_PACK_TOKEN_START, POINTER_SHOP_TOKEN_START, pointer_card_entity_index,
};
use balatro_core::privileged::{PRIV_DIM, privileged_vec};
#[cfg(test)]
use balatro_core::token_encoder::encode_entity_tokens_for;
use balatro_core::token_encoder::{
    ENTITY_SLOTS, EntityTokens, NUM_CAT_FIELDS, TOKEN_GROUPS, TOKEN_SEQ_LEN, TokenVersion,
};
use balatro_core::{
    ActionMask, JokerView, PhaseKind, ShopItemView, StateSnapshot, extract_snapshot,
    repair_deadlocked_pack,
};
use balatro_solver::{
    CombatCandidates, CombatSolution, K_PLAY, PLAY_CAND_FEAT_DIM, PhysicsProbeCache, PlaySubset,
    PlaySubsets, SUBSET_FEAT_DIM, SUBSET_MAX, SolverScratch,
    compute_physics_hint_cached_with_detail, estimate_boss_impact_detail,
    optimize_hand_order_with_scratch, solve_combat_with_candidates,
    solve_combat_with_subsets_and_candidates, solve_combat_with_subsets_and_candidates_opt,
    solve_combat_with_subsets_opt,
};
#[cfg(test)]
use balatro_solver::{compute_physics_hint_cached, estimate_boss_impact};
use jackdaw_core::action::Action;
#[cfg(test)]
use jackdaw_core::area::AreaId;
use jackdaw_core::game::Game;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::Phase;
use jackdaw_data::{CenterId, CenterSet, centers};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    DISC_CAND_FEAT_DIM, DiscardCandidates, DiscardSubset, K_DISC, enrich_combat_features,
    extract_discard_candidates, smart_discard_indices, total_planet_levels_gained,
};
pub use balatro_core::sanitize_game_sort_ids;

mod fdr;
mod reward;
mod single;
mod steering;
#[cfg(test)]
mod tests;
mod vec_pool;

#[allow(unused_imports)]
use self::{fdr::*, reward::*, single::*, steering::*, vec_pool::*};
pub use fdr::*;
pub use reward::*;
pub use single::*;
pub use steering::*;
pub use vec_pool::*;

pub struct TokenBatchOut<'a> {
    pub global: &'a mut [f32],
    pub group_feats: &'a mut [f32],
    pub cat_ids: &'a mut [i64],
    pub pad_mask: &'a mut [u8],
}

impl TokenBatchOut<'_> {
    pub(super) fn validate(&self, n_envs: usize, version: TokenVersion) -> Result<(), String> {
        let checks = [
            ("global", self.global.len(), n_envs * version.global_dim()),
            (
                "group_feats",
                self.group_feats.len(),
                n_envs * version.group_flat_dim(),
            ),
            ("cat_ids", self.cat_ids.len(), n_envs * TOKEN_CAT_STRIDE),
            ("pad_mask", self.pad_mask.len(), n_envs * TOKEN_SEQ_LEN),
        ];
        for (name, got, expected) in checks {
            if got != expected {
                return Err(format!(
                    "token buffer size mismatch: {name} {got} (exp {expected})"
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct TokenPtrs {
    pub(super) global_ptr: usize,
    group_ptr: usize,
    cat_ptr: usize,
    pad_ptr: usize,
    pub(super) version: TokenVersion,
}

impl TokenPtrs {
    pub(super) fn from_out(out: Option<&TokenBatchOut<'_>>, version: TokenVersion) -> Self {
        match out {
            Some(o) => Self {
                global_ptr: o.global.as_ptr() as usize,
                group_ptr: o.group_feats.as_ptr() as usize,
                cat_ptr: o.cat_ids.as_ptr() as usize,
                pad_ptr: o.pad_mask.as_ptr() as usize,
                version,
            },
            None => Self::default(),
        }
    }

    #[inline]
    pub(super) fn enabled(&self) -> bool {
        self.global_ptr != 0
    }
}

/// Optional zero-copy privileged critic output buffer for a batch of `n_envs` environments.
///
/// Training-only: never exposed through `StateSnapshot`, token encoder, Lua bridge, or
/// `NativeEvalArena`.
pub struct PrivilegedBatchOut<'a> {
    pub privileged: &'a mut [f32],
}

impl PrivilegedBatchOut<'_> {
    pub(super) fn validate(&self, n_envs: usize) -> Result<(), String> {
        let expected = n_envs * PRIV_DIM;
        if self.privileged.len() != expected {
            return Err(format!(
                "privileged buffer size mismatch: privileged {} (exp {expected})",
                self.privileged.len()
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct PrivilegedPtrs {
    pub(super) privileged_ptr: usize,
}

impl PrivilegedPtrs {
    pub(super) fn from_out(out: Option<&PrivilegedBatchOut<'_>>) -> Self {
        match out {
            Some(o) => Self {
                privileged_ptr: o.privileged.as_ptr() as usize,
            },
            None => Self::default(),
        }
    }

    #[inline]
    pub(super) fn enabled(&self) -> bool {
        self.privileged_ptr != 0
    }
}

/// Optional zero-copy v34 `physics_summary` output buffer for a batch of `n_envs`.
#[derive(Clone, Copy, Default)]
pub(super) struct PhysicsSummaryPtrs {
    pub(super) summary_ptr: usize,
}

impl PhysicsSummaryPtrs {
    pub(super) fn from_out(out: Option<&mut [f32]>) -> Self {
        match out {
            Some(o) => Self {
                summary_ptr: o.as_mut_ptr() as usize,
            },
            None => Self::default(),
        }
    }

    #[inline]
    pub(super) fn enabled(&self) -> bool {
        self.summary_ptr != 0
    }
}
