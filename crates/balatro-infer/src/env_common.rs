//! Shared `ActionPolicy` implementation reused across `hybrid_env` and `eval_arena`.

use balatro_core::action_map::{ActionPolicy, fallback_discard_picks};
use balatro_core::{ActionMask, StateSnapshot};
use balatro_solver::CombatSolution;
use jackdaw_core::state::Phase;

use crate::{choose_consumable_targets, choose_pack_card_targets, smart_discard_indices};

/// Default `ActionPolicy` wrapping `balatro-infer` combat/discard/target helpers.
pub(crate) struct DefaultActionPolicy<'a> {
    pub(crate) combat: Option<&'a CombatSolution>,
}

impl ActionPolicy for DefaultActionPolicy<'_> {
    fn play_indices(
        &self,
        _snapshot: &StateSnapshot,
        mask: &ActionMask,
        phase: Phase,
    ) -> Vec<usize> {
        if phase == Phase::SelectingHand {
            if let Some(sol) = self.combat {
                sol.play_indices.clone()
            } else if !mask.forced_hand_indices.is_empty() {
                mask.forced_hand_indices.iter().take(5).copied().collect()
            } else {
                vec![0]
            }
        } else {
            vec![0]
        }
    }

    fn discard_picks(
        &self,
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        phase: Phase,
    ) -> Vec<usize> {
        if phase == Phase::SelectingHand {
            let picks = smart_discard_indices(snapshot, mask, self.combat);
            if !picks.is_empty() {
                return picks;
            }
        }
        fallback_discard_picks(snapshot, mask)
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
