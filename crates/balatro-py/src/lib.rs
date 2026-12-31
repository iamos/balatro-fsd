//! PyO3 native `VecEnv` and `obs_v4` encoder bindings (`balatro_fsd._native`).

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::collections::HashSet;
use std::fs;

use balatro_core::encoder::PhysicsHint;
use balatro_core::encoder::{
    BossImpactHint, CombatHint, HYBRID_OBS_DIM, MACRO_ID_REROLL_BOSS, NUM_MACRO_ACTIONS,
    encode_hybrid_obs_and_mask,
};
use balatro_core::physics_summary::PHYSICS_SUMMARY_DIM;
use balatro_core::pointer::{NUM_POINTER_ACTION_TYPES, POINTER_NUM_CARD_ENTITIES};
use balatro_core::privileged::PRIV_DIM;
use balatro_core::token_encoder::{
    ENTITY_SLOTS, NUM_CAT_FIELDS, TOKEN_GROUPS, TOKEN_SEQ_LEN, TokenVersion,
    encode_entity_tokens_for,
};
use balatro_core::{ActionMask, StateSnapshot};
use balatro_infer::eval_arena::NativeEvalArenaCore;
use balatro_infer::hybrid_env::{
    FdrConfig, HybridVecEnvCore, PrivilegedBatchOut, RewardConfig, StepOutcome, TokenBatchOut,
    parse_deck_back, parse_deck_mixture,
};
use balatro_infer::{DISC_CAND_FEAT_DIM, K_DISC};
use balatro_solver::{
    K_PLAY, PLAY_CAND_FEAT_DIM, SUBSET_FEAT_DIM, SUBSET_MAX, estimate_boss_impact,
};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict};
use serde::Deserialize;
use serde_json::json;

mod anytime_pimc;
mod buf;
mod closed_loop;
mod closed_loop_pool;
mod eval_arena;
mod json_api;
mod vec_env;

pub(crate) use anytime_pimc::*;
pub(crate) use buf::*;
pub(crate) use closed_loop::*;
pub(crate) use closed_loop_pool::*;
pub(crate) use eval_arena::*;
pub(crate) use json_api::*;
pub(crate) use vec_env::*;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AnytimePimcSession>()?;
    m.add_class::<AnytimePimcResult>()?;
    m.add_class::<PimcCancelHandle>()?;
    m.add_class::<NativeHybridVecEnv>()?;
    m.add_class::<NativeEvalArena>()?;
    m.add_class::<NativeClosedLoopRollout>()?;
    m.add_class::<NativeClosedLoopTask>()?;
    m.add_class::<NativeClosedLoopPool>()?;
    m.add_class::<NativePoolStepReport>()?;
    m.add_function(wrap_pyfunction!(encode_hybrid_obs_and_mask_json, m)?)?;
    m.add_function(wrap_pyfunction!(encode_entity_tokens_json, m)?)?;
    m.add_function(wrap_pyfunction!(encode_live_frame_json, m)?)?;
    m.add_function(wrap_pyfunction!(
        encode_live_frame_from_player_view_json,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        score_hand_subset_from_player_view_json,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        build_play_subsets_from_player_view_json,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(estimate_boss_impact_json, m)?)?;
    m.add_function(wrap_pyfunction!(joker_reorder_json, m)?)?;
    m.add_function(wrap_pyfunction!(physics_summary_json, m)?)?;
    m.add_function(wrap_pyfunction!(physics_summary_version, m)?)?;
    m.add_function(wrap_pyfunction!(load_warmstart_jsonl, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_obs_dim, m)?)?;
    m.add_function(wrap_pyfunction!(num_macro_actions, m)?)?;
    Ok(())
}
