//! Canonical schemas and state extraction shared across the simulator, solver, and live bridge.

pub mod action_map;
pub mod encoder;
pub mod extract;
pub mod physics_summary;
pub mod pointer;
pub mod privileged;
pub mod public_reseed;
pub mod rules;
pub mod schema;
pub mod token_encoder;
pub mod vocab;

pub use extract::{
    extract_action_mask, extract_action_mask_and_pointer_mask,
    extract_action_mask_and_pointer_mask_into, extract_action_mask_from_legal,
    extract_action_mask_from_legal_into, extract_action_mask_from_legal_ref,
    extract_action_mask_from_legal_ref_into, extract_action_mask_into, extract_snapshot,
    extract_snapshot_into, is_true_win, repair_deadlocked_pack, sanitize_game_sort_ids,
};
pub use pointer::{
    extract_pointer_mask, extract_pointer_mask_from_legal, extract_pointer_mask_from_legal_into,
    extract_pointer_mask_into,
};
pub use schema::{
    ActionDecision, ActionMask, ActionProposal, BlindView, CardView, ConsumableView, JokerView,
    OperationMode, PhaseKind, SCHEMA_VERSION, ShopItemView, StateSnapshot, TargetedActionChoice,
};
