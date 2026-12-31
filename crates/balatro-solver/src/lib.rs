//! Deterministic bit-exact combat and joker-order solver built on `jackdaw-core`.

mod boss;
mod combat;
#[cfg(test)]
mod combat_tests;
mod discard;
mod fallback;
mod order_opt;
mod physics_probe;
mod types;

pub use types::{
    CombatCandidates, CombatSolution, DiscardFeatureInput, HandOrderOptimization, HandSubsetScore,
    K_PLAY, ORDER_OPT_TOP_K, PLAY_CAND_FEAT_DIM, PhysicsProbeCache, PhysicsProbeKey, PlayCandidate,
    PlaySubset, PlaySubsetSummary, PlaySubsets, SUBSET_FEAT_DIM, SUBSET_MAX, SolverScratch,
};

pub use boss::{estimate_boss_impact, estimate_boss_impact_detail};
pub use combat::{
    has_order_sensitive_joker, optimize_hand_order, optimize_hand_order_with_scratch,
    sanitize_hidden_public_cards_in_place, sanitized_public_game, score_hand_subset,
    score_hand_subset_with_scratch, solve_combat, solve_combat_probe_play,
    solve_combat_with_candidates, solve_combat_with_options, solve_combat_with_scratch,
    solve_combat_with_subsets_and_candidates, solve_combat_with_subsets_and_candidates_opt,
    solve_combat_with_subsets_opt,
};
pub use discard::estimate_discard_features;
pub use fallback::solve_from_snapshot;
pub use physics_probe::{
    compute_physics_hint, compute_physics_hint_cached, compute_physics_hint_cached_with_detail,
};
