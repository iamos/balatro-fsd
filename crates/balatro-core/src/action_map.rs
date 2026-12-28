//! Shared policy-action (<-> `jackdaw_core::action::Action`) mapping helpers.
//!
//! `hybrid_env`, `eval_arena`, and the stdio sidecar all consume these mappings so macro ids,
//! pointer action types, entity slot decoding, and hand card masks stay in one place.

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::state::Phase;

use crate::encoder::{MACRO_ID_REROLL_BOSS, NUM_MACRO_ACTIONS};
use crate::pointer::{
    POINTER_ACT_BUY_AND_USE_SHOP_ITEM, POINTER_ACT_BUY_PACK, POINTER_ACT_BUY_SHOP_ITEM,
    POINTER_ACT_BUY_VOUCHER, POINTER_ACT_CASH_OUT, POINTER_ACT_DISCARD_SUBSET,
    POINTER_ACT_NEXT_ROUND, POINTER_ACT_PICK_PACK_ITEM, POINTER_ACT_PLAY_SUBSET,
    POINTER_ACT_REROLL_BOSS, POINTER_ACT_REROLL_SHOP, POINTER_ACT_SELECT_BLIND,
    POINTER_ACT_SELL_CONSUMABLE, POINTER_ACT_SELL_JOKER, POINTER_ACT_SKIP_BLIND,
    POINTER_ACT_SKIP_PACK, POINTER_ACT_USE_CONSUMABLE, POINTER_CONSUMABLE_MAX_SLOTS,
    POINTER_CONSUMABLE_TOKEN_START, POINTER_JOKER_MAX_SLOTS, POINTER_JOKER_TOKEN_START,
    POINTER_PACK_MAX_SLOTS, POINTER_PACK_TOKEN_START, POINTER_SHOP_MAX_SLOTS,
    POINTER_SHOP_TOKEN_START, PointerMask, pointer_card_entity_index,
};
use crate::schema::{ActionMask, StateSnapshot};

/// Safety bound for shop rerolls (replaces the artificial 3-reroll cap; prevents
/// unbounded loop behavior while relying on existing max_steps/deadline guards).
pub const MAX_SHOP_REROLLS_SAFETY_BOUND: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MacroOp {
    SelectBlind,
    SkipBlind,
    CashOut,
    PlayHand,
    Discard,
    SwapJokersRight,
    BuyCard,
    BuyAndUse,
    RedeemVoucher,
    OpenBooster,
    Reroll,
    NextRound,
    PickPackCard,
    SkipPack,
    SellCard,
    UseConsumable,
    RerollBoss,
}

impl MacroOp {
    pub fn as_str(self) -> &'static str {
        match self {
            MacroOp::SelectBlind => "SelectBlind",
            MacroOp::SkipBlind => "SkipBlind",
            MacroOp::CashOut => "CashOut",
            MacroOp::PlayHand => "PlayHand",
            MacroOp::Discard => "Discard",
            MacroOp::SwapJokersRight => "SwapJokersRight",
            MacroOp::BuyCard => "BuyCard",
            MacroOp::BuyAndUse => "BuyAndUse",
            MacroOp::RedeemVoucher => "RedeemVoucher",
            MacroOp::OpenBooster => "OpenBooster",
            MacroOp::Reroll => "Reroll",
            MacroOp::NextRound => "NextRound",
            MacroOp::PickPackCard => "PickPackCard",
            MacroOp::SkipPack => "SkipPack",
            MacroOp::SellCard => "SellCard",
            MacroOp::UseConsumable => "UseConsumable",
            MacroOp::RerollBoss => "RerollBoss",
        }
    }
}

#[derive(Clone, Copy)]
pub struct ActionContext {
    pub op: MacroOp,
    pub sell_joker_index: Option<usize>,
    pub buy_card_index: Option<usize>,
    pub voucher_index: Option<usize>,
}

#[inline]
pub fn canonical_action_context(macro_id: usize, op: MacroOp) -> ActionContext {
    ActionContext {
        op,
        sell_joker_index: (26..=30).contains(&macro_id).then(|| macro_id - 26),
        buy_card_index: (6..=9).contains(&macro_id).then(|| macro_id - 6),
        voucher_index: (14..=15).contains(&macro_id).then(|| macro_id - 14),
    }
}

#[inline]
pub fn pointer_action_macro_op(action_type: usize) -> Option<MacroOp> {
    Some(match action_type {
        POINTER_ACT_SELECT_BLIND => MacroOp::SelectBlind,
        POINTER_ACT_SKIP_BLIND => MacroOp::SkipBlind,
        POINTER_ACT_CASH_OUT => MacroOp::CashOut,
        POINTER_ACT_PLAY_SUBSET => MacroOp::PlayHand,
        POINTER_ACT_DISCARD_SUBSET => MacroOp::Discard,
        POINTER_ACT_BUY_SHOP_ITEM => MacroOp::BuyCard,
        POINTER_ACT_BUY_AND_USE_SHOP_ITEM => MacroOp::BuyAndUse,
        POINTER_ACT_BUY_VOUCHER => MacroOp::RedeemVoucher,
        POINTER_ACT_BUY_PACK => MacroOp::OpenBooster,
        POINTER_ACT_REROLL_SHOP => MacroOp::Reroll,
        POINTER_ACT_NEXT_ROUND => MacroOp::NextRound,
        POINTER_ACT_PICK_PACK_ITEM => MacroOp::PickPackCard,
        POINTER_ACT_SKIP_PACK => MacroOp::SkipPack,
        POINTER_ACT_SELL_JOKER | POINTER_ACT_SELL_CONSUMABLE => MacroOp::SellCard,
        POINTER_ACT_USE_CONSUMABLE => MacroOp::UseConsumable,
        POINTER_ACT_REROLL_BOSS => MacroOp::RerollBoss,
        _ => return None,
    })
}

#[inline]
pub fn decode_target_mask(mask: u32) -> Vec<usize> {
    let mut indices = Vec::with_capacity(5);
    let mut bits = mask;
    while bits != 0 {
        let idx = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        indices.push(idx);
    }
    indices
}

pub const INVALID_POINTER_ENTITY_INDEX: usize = 255;

#[inline]
pub fn pointer_shop_slot_index(slot: usize) -> Option<usize> {
    slot.checked_sub(POINTER_SHOP_TOKEN_START)
        .filter(|&offset| offset < POINTER_SHOP_MAX_SLOTS)
}

#[inline]
pub fn pointer_joker_slot_index(slot: usize) -> Option<usize> {
    slot.checked_sub(POINTER_JOKER_TOKEN_START)
        .filter(|&offset| offset < POINTER_JOKER_MAX_SLOTS)
}

#[inline]
pub fn pointer_consumable_slot_index(slot: usize) -> Option<usize> {
    slot.checked_sub(POINTER_CONSUMABLE_TOKEN_START)
        .filter(|&offset| offset < POINTER_CONSUMABLE_MAX_SLOTS)
}

#[inline]
pub fn pointer_pack_slot_index(slot: usize) -> Option<usize> {
    slot.checked_sub(POINTER_PACK_TOKEN_START)
        .filter(|&offset| offset < POINTER_PACK_MAX_SLOTS)
}

#[inline]
pub fn pointer_card_targets(
    mask: &PointerMask,
    entity_slot: usize,
    target_mask: u32,
) -> Option<Vec<usize>> {
    validated_pointer_card_targets(mask, entity_slot, target_mask)
        .ok()
        .flatten()
}

/// Validate a pointer card-target mask against the public pointer metadata.
///
/// `None` means the entity is not a card-target entity; `Err` means the mask is illegal
/// (out-of-bounds bits, missing forced card, or cardinality outside `card_min..=card_max`).
pub(crate) fn validated_pointer_card_targets(
    mask: &PointerMask,
    entity_slot: usize,
    target_mask: u32,
) -> Result<Option<Vec<usize>>, String> {
    let Some(meta_idx) = pointer_card_entity_index(entity_slot) else {
        return Ok(None);
    };
    if mask.card_active.get(meta_idx).copied().unwrap_or(0) == 0 {
        return Ok(None);
    }
    let bits = target_mask & 0xFFFF;
    let allowed = mask.card_allowed_mask.get(meta_idx).copied().unwrap_or(0) & 0xFFFF;
    let forced = mask.card_forced_mask.get(meta_idx).copied().unwrap_or(0) & 0xFFFF;
    if bits & !allowed != 0 {
        return Err(format!(
            "pointer card target mask {bits:#06x} escapes allowed mask {allowed:#06x}"
        ));
    }
    if bits & forced != forced {
        return Err(format!(
            "pointer card target mask {bits:#06x} omits forced card mask {forced:#06x}"
        ));
    }
    let count = bits.count_ones() as u8;
    let min_k = mask.card_min.get(meta_idx).copied().unwrap_or(0);
    let max_k = mask.card_max.get(meta_idx).copied().unwrap_or(0);
    if count < min_k || count > max_k {
        return Err(format!(
            "pointer card target count {count} outside {min_k}..={max_k}"
        ));
    }
    Ok(Some(decode_target_mask(bits)))
}

/// Validate a 0-based macro action id against the active action-space limit.
#[inline]
pub fn validate_macro_action_id(macro_id: usize, num_macro_actions: usize) -> Result<(), String> {
    let limit = num_macro_actions.min(NUM_MACRO_ACTIONS);
    if macro_id >= limit {
        return Err(format!(
            "macro action id {macro_id} out of range 0..{limit}"
        ));
    }
    Ok(())
}

/// Validate an optional follow-up macro id: only `-1` is accepted as the no-followup
/// sentinel; any other negative or out-of-range value is rejected.
#[inline]
pub fn validate_followup_macro_id(followup: i64, num_macro_actions: usize) -> Result<(), String> {
    if followup == -1 {
        return Ok(());
    }
    if followup < 0 {
        return Err(format!(
            "followup macro id must be -1 sentinel or >= 0, got {followup}"
        ));
    }
    let limit = num_macro_actions.min(NUM_MACRO_ACTIONS);
    if followup >= limit as i64 {
        return Err(format!(
            "followup macro id {followup} out of range 0..{limit}"
        ));
    }
    Ok(())
}

#[inline]
pub fn canonical_op_for_macro(macro_id: usize) -> MacroOp {
    match macro_id {
        0 => MacroOp::SelectBlind,
        1 => MacroOp::SkipBlind,
        2 => MacroOp::CashOut,
        3 => MacroOp::PlayHand,
        4 => MacroOp::Discard,
        5 => MacroOp::SwapJokersRight,
        6..=9 => MacroOp::BuyCard,
        10..=13 => MacroOp::BuyAndUse,
        14..=15 => MacroOp::RedeemVoucher,
        16..=17 => MacroOp::OpenBooster,
        18 => MacroOp::Reroll,
        19 => MacroOp::NextRound,
        20..=24 => MacroOp::PickPackCard,
        25 => MacroOp::SkipPack,
        26..=30 => MacroOp::SellCard,
        31..=32 => MacroOp::UseConsumable,
        MACRO_ID_REROLL_BOSS => MacroOp::RerollBoss,
        34..=35 => MacroOp::SellCard,
        _ => MacroOp::NextRound,
    }
}

#[inline]
pub fn card_mask_from_indices(indices: &[usize]) -> u32 {
    let mut mask = 0u32;
    for &idx in indices {
        if idx < 32 {
            mask |= 1u32 << idx;
        }
    }
    mask
}

/// Decode a non-zero hand-slot bitmask into a legal 1..=5 card index list.
/// Returns `None` for empty, out-of-range, or >5-card selections so callers can fall back.
#[inline]
pub fn decode_card_mask(mask: u32, hand_len: usize) -> Option<Vec<usize>> {
    if mask == 0 {
        return None;
    }
    let mut indices = Vec::with_capacity(5);
    let mut bits = mask;
    while bits != 0 {
        let idx = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        if idx >= hand_len || idx >= 32 {
            return None;
        }
        indices.push(idx);
    }
    if indices.is_empty() || indices.len() > 5 {
        return None;
    }
    Some(indices)
}

/// Fallback discard picks: forced cards first, then the lowest hand indices up to 5.
pub fn fallback_discard_picks(snapshot: &StateSnapshot, mask: &ActionMask) -> Vec<usize> {
    let mut picks = mask.forced_hand_indices.clone();
    for i in 0..snapshot.hand.len() {
        if picks.len() >= 5 {
            break;
        }
        if !picks.contains(&i) {
            picks.push(i);
        }
    }
    picks.truncate(5);
    picks
}

/// Caller-supplied policy resolution for actions whose defaults depend on solver/heuristic
/// state (combat play/discard picks and deterministic consumable/pack targets).
pub trait ActionPolicy {
    fn play_indices(&self, snapshot: &StateSnapshot, mask: &ActionMask, phase: Phase)
    -> Vec<usize>;
    fn discard_picks(
        &self,
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        phase: Phase,
    ) -> Vec<usize>;
    fn consumable_targets(
        &self,
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        index: usize,
    ) -> Option<Vec<usize>>;
    fn pack_targets(
        &self,
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        index: usize,
    ) -> Option<Vec<usize>>;
}

pub fn resolve_macro_action(
    macro_id: usize,
    phase: Phase,
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    policy: &dyn ActionPolicy,
    rerolls_this_shop: &mut usize,
) -> Action {
    let canonical_op = canonical_op_for_macro(macro_id);

    if canonical_op == MacroOp::UseConsumable {
        let idx = macro_id - 31;
        if let Some(choice) = mask
            .usable_consumable_choices
            .iter()
            .find(|c| c.index == idx)
        {
            let targets = if choice.targets.is_some() {
                policy.consumable_targets(snapshot, mask, idx)
            } else {
                None
            };
            return Action::UseConsumable {
                index: idx,
                targets,
            };
        }
        return Action::UseConsumable {
            index: idx,
            targets: None,
        };
    }

    if canonical_op == MacroOp::PickPackCard {
        let idx = macro_id - 20;
        if let Some(choice) = mask.pickable_pack_choices.iter().find(|c| c.index == idx) {
            let targets = if choice.targets.is_some() {
                policy.pack_targets(snapshot, mask, idx)
            } else {
                None
            };
            return Action::PickPackCard {
                index: idx,
                targets,
            };
        }
        return Action::PickPackCard {
            index: idx,
            targets: None,
        };
    }

    if phase == Phase::SelectingHand {
        if matches!(canonical_op, MacroOp::PlayHand | MacroOp::SwapJokersRight) {
            return Action::PlayHand(policy.play_indices(snapshot, mask, phase));
        }
        if canonical_op == MacroOp::Discard {
            return Action::Discard(policy.discard_picks(snapshot, mask, phase));
        }
    } else if phase == Phase::Shop && canonical_op == MacroOp::Reroll {
        if *rerolls_this_shop >= MAX_SHOP_REROLLS_SAFETY_BOUND {
            return Action::NextRound;
        }
        *rerolls_this_shop += 1;
        return Action::Reroll;
    }

    match macro_id {
        0 => Action::SelectBlind,
        1 => Action::SkipBlind,
        2 => Action::CashOut,
        3 => Action::PlayHand(policy.play_indices(snapshot, mask, phase)),
        4 => Action::Discard(policy.discard_picks(snapshot, mask, phase)),
        5 => Action::SwapJokersRight(0),
        6..=9 => Action::BuyCard(macro_id - 6),
        10..=13 => {
            let idx = macro_id - 10;
            let targets = mask
                .buy_and_use_choices
                .iter()
                .find(|c| c.index == idx)
                .and_then(|c| c.targets.clone());
            Action::BuyAndUse {
                index: idx,
                targets,
            }
        }
        14..=15 => Action::RedeemVoucher(macro_id - 14),
        16..=17 => Action::OpenBooster(macro_id - 16),
        18 => Action::Reroll,
        19 => Action::NextRound,
        20..=24 => {
            let idx = macro_id - 20;
            let targets = mask
                .pickable_pack_choices
                .iter()
                .find(|c| c.index == idx)
                .and_then(|c| c.targets.clone());
            Action::PickPackCard {
                index: idx,
                targets,
            }
        }
        25 => Action::SkipPack,
        26..=30 => Action::SellCard {
            area: AreaId::Jokers,
            index: macro_id - 26,
        },
        MACRO_ID_REROLL_BOSS => Action::RerollBoss,
        34..=35 => Action::SellCard {
            area: AreaId::Consumables,
            index: macro_id - 34,
        },
        _ => Action::NextRound,
    }
}

pub struct PointerActionResolution {
    pub op: MacroOp,
    pub action: Action,
    pub card_mask_attempt: bool,
    pub card_mask_fallback: bool,
    pub fallback_action: Option<Action>,
    pub buy_index: Option<usize>,
    pub pack_index: Option<usize>,
    pub use_index: Option<usize>,
    pub sell_joker_index: Option<usize>,
    pub voucher_index: Option<usize>,
    pub guard_overridden: bool,
    pub use_consumable_legal: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn resolve_pointer_action(
    action_type: usize,
    entity_slot: usize,
    card_mask: u32,
    target_mask: u32,
    phase: Phase,
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    pointer_mask: &PointerMask,
    policy: &dyn ActionPolicy,
    rerolls_this_shop: &mut usize,
) -> Result<PointerActionResolution, String> {
    let op = pointer_action_macro_op(action_type)
        .ok_or_else(|| format!("unknown pointer action type: {action_type}"))?;
    let hand_len = snapshot.hand.len();
    let shop_items = snapshot.shop_items.len();
    let shop_vouchers = snapshot.shop_vouchers.len();
    let shop_index = pointer_shop_slot_index(entity_slot);
    let mut card_mask_attempt = false;
    let mut card_mask_fallback = false;
    let mut fallback_action = None;
    let mut buy_index = None;
    let mut pack_index = None;
    let mut use_index = None;
    let mut sell_joker_index = None;
    let mut voucher_index = None;
    let mut guard_overridden = false;
    let mut use_consumable_legal = false;

    let action = match action_type {
        POINTER_ACT_SELECT_BLIND => Action::SelectBlind,
        POINTER_ACT_SKIP_BLIND => Action::SkipBlind,
        POINTER_ACT_CASH_OUT => Action::CashOut,
        POINTER_ACT_PLAY_SUBSET | POINTER_ACT_DISCARD_SUBSET => {
            let is_play = action_type == POINTER_ACT_PLAY_SUBSET;
            if phase == Phase::SelectingHand {
                let solver = if is_play {
                    Action::PlayHand(policy.play_indices(snapshot, mask, phase))
                } else {
                    Action::Discard(policy.discard_picks(snapshot, mask, phase))
                };
                if card_mask != 0 {
                    card_mask_attempt = true;
                    match decode_card_mask(card_mask, hand_len) {
                        Some(indices) if is_play => {
                            fallback_action = Some(solver);
                            Action::PlayHand(indices)
                        }
                        Some(indices) => {
                            fallback_action = Some(solver);
                            Action::Discard(indices)
                        }
                        None => {
                            card_mask_fallback = true;
                            solver
                        }
                    }
                } else {
                    solver
                }
            } else if is_play {
                Action::PlayHand(Vec::new())
            } else {
                Action::Discard(Vec::new())
            }
        }
        POINTER_ACT_BUY_SHOP_ITEM => {
            let index = shop_index.unwrap_or(INVALID_POINTER_ENTITY_INDEX);
            buy_index = Some(index);
            Action::BuyCard(index)
        }
        POINTER_ACT_BUY_AND_USE_SHOP_ITEM => {
            let index = shop_index.unwrap_or(INVALID_POINTER_ENTITY_INDEX);
            buy_index = Some(index);
            let targets = mask
                .buy_and_use_choices
                .iter()
                .find(|c| c.index == index)
                .and_then(|c| c.targets.clone());
            Action::BuyAndUse { index, targets }
        }
        POINTER_ACT_BUY_VOUCHER => {
            let index = shop_index
                .and_then(|offset| {
                    offset
                        .checked_sub(shop_items)
                        .filter(|&i| i < shop_vouchers)
                })
                .unwrap_or(INVALID_POINTER_ENTITY_INDEX);
            voucher_index = Some(index);
            Action::RedeemVoucher(index)
        }
        POINTER_ACT_BUY_PACK => {
            let index = shop_index
                .and_then(|offset| offset.checked_sub(shop_items + shop_vouchers))
                .unwrap_or(INVALID_POINTER_ENTITY_INDEX);
            Action::OpenBooster(index)
        }
        POINTER_ACT_REROLL_SHOP => {
            if phase == Phase::Shop && *rerolls_this_shop >= MAX_SHOP_REROLLS_SAFETY_BOUND {
                guard_overridden = true;
                Action::NextRound
            } else {
                if phase == Phase::Shop {
                    *rerolls_this_shop += 1;
                }
                Action::Reroll
            }
        }
        POINTER_ACT_NEXT_ROUND => Action::NextRound,
        POINTER_ACT_PICK_PACK_ITEM => {
            let index =
                pointer_pack_slot_index(entity_slot).unwrap_or(INVALID_POINTER_ENTITY_INDEX);
            pack_index = Some(index);
            let targets = validated_pointer_card_targets(pointer_mask, entity_slot, target_mask)?;
            Action::PickPackCard { index, targets }
        }
        POINTER_ACT_SKIP_PACK => Action::SkipPack,
        POINTER_ACT_SELL_JOKER => {
            let index =
                pointer_joker_slot_index(entity_slot).unwrap_or(INVALID_POINTER_ENTITY_INDEX);
            sell_joker_index = Some(index);
            Action::SellCard {
                area: AreaId::Jokers,
                index,
            }
        }
        POINTER_ACT_SELL_CONSUMABLE => {
            let index =
                pointer_consumable_slot_index(entity_slot).unwrap_or(INVALID_POINTER_ENTITY_INDEX);
            Action::SellCard {
                area: AreaId::Consumables,
                index,
            }
        }
        POINTER_ACT_USE_CONSUMABLE => {
            let index =
                pointer_consumable_slot_index(entity_slot).unwrap_or(INVALID_POINTER_ENTITY_INDEX);
            use_index = Some(index);
            use_consumable_legal = mask
                .usable_consumable_choices
                .iter()
                .any(|c| c.index == index);
            let targets = validated_pointer_card_targets(pointer_mask, entity_slot, target_mask)?;
            Action::UseConsumable { index, targets }
        }
        POINTER_ACT_REROLL_BOSS => Action::RerollBoss,
        _ => return Err(format!("unknown pointer action type: {action_type}")),
    };

    Ok(PointerActionResolution {
        op,
        action,
        card_mask_attempt,
        card_mask_fallback,
        fallback_action,
        buy_index,
        pack_index,
        use_index,
        sell_joker_index,
        voucher_index,
        guard_overridden,
        use_consumable_legal,
    })
}

#[inline]
pub fn cash_out_action() -> Action {
    Action::CashOut
}

#[inline]
pub fn swap_jokers_right_action(index: usize) -> Action {
    Action::SwapJokersRight(index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::NUM_MACRO_ACTIONS;
    use crate::pointer::{POINTER_ACT_REROLL_SHOP, PointerMask};

    struct EmptyPolicy;

    impl ActionPolicy for EmptyPolicy {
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
            _snapshot: &StateSnapshot,
            _mask: &ActionMask,
            _index: usize,
        ) -> Option<Vec<usize>> {
            None
        }

        fn pack_targets(
            &self,
            _snapshot: &StateSnapshot,
            _mask: &ActionMask,
            _index: usize,
        ) -> Option<Vec<usize>> {
            None
        }
    }

    #[test]
    fn macro_action_domain_rejects_negative_and_out_of_range() {
        assert!(validate_macro_action_id(0, NUM_MACRO_ACTIONS).is_ok());
        assert!(validate_macro_action_id(35, NUM_MACRO_ACTIONS).is_ok());
        assert!(validate_macro_action_id(36, NUM_MACRO_ACTIONS).is_err());
        assert!(validate_macro_action_id(usize::MAX, NUM_MACRO_ACTIONS).is_err());
        assert!(validate_followup_macro_id(-1, NUM_MACRO_ACTIONS).is_ok());
        assert!(validate_followup_macro_id(0, NUM_MACRO_ACTIONS).is_ok());
        assert!(validate_followup_macro_id(35, NUM_MACRO_ACTIONS).is_ok());
        assert!(validate_followup_macro_id(-2, NUM_MACRO_ACTIONS).is_err());
        assert!(validate_followup_macro_id(36, NUM_MACRO_ACTIONS).is_err());
    }

    #[test]
    fn shop_reroll_cap_removed_and_safety_bound_preserved() {
        assert_eq!(MAX_SHOP_REROLLS_SAFETY_BOUND, 64);
        let snap = StateSnapshot::default();
        let mask = ActionMask::default();
        let policy = EmptyPolicy;
        let mut rerolls = 3usize;
        let action = resolve_macro_action(18, Phase::Shop, &snap, &mask, &policy, &mut rerolls);
        assert!(matches!(action, Action::Reroll));
        assert_eq!(rerolls, 4);

        let mut rerolls = MAX_SHOP_REROLLS_SAFETY_BOUND;
        let action = resolve_macro_action(18, Phase::Shop, &snap, &mask, &policy, &mut rerolls);
        assert!(matches!(action, Action::NextRound));
        assert_eq!(rerolls, MAX_SHOP_REROLLS_SAFETY_BOUND);

        let pointer_mask = PointerMask::default();
        let mut rerolls = 3usize;
        let res = resolve_pointer_action(
            POINTER_ACT_REROLL_SHOP,
            0,
            0,
            0,
            Phase::Shop,
            &snap,
            &mask,
            &pointer_mask,
            &policy,
            &mut rerolls,
        )
        .expect("pointer reroll");
        assert!(matches!(res.action, Action::Reroll));
        assert!(!res.guard_overridden);
        assert_eq!(rerolls, 4);

        let mut rerolls = MAX_SHOP_REROLLS_SAFETY_BOUND;
        let res = resolve_pointer_action(
            POINTER_ACT_REROLL_SHOP,
            0,
            0,
            0,
            Phase::Shop,
            &snap,
            &mask,
            &pointer_mask,
            &policy,
            &mut rerolls,
        )
        .expect("pointer reroll guard");
        assert!(matches!(res.action, Action::NextRound));
        assert!(res.guard_overridden);
        assert_eq!(rerolls, MAX_SHOP_REROLLS_SAFETY_BOUND);
    }
}
