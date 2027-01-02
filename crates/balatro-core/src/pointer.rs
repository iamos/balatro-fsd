//! Pointer policy (`pointer_v1`) action legality metadata derived from the public engine state.
//!
//! `PointerMask` is a derived view of `Game::legal_actions()` and never enters schema fixtures.
//! The 17 action types cover every non-swap/sort decision the simulator exposes; each pointer
//! bearing type carries a legal entity mask over absolute entity token indices `1..=43`, plus
//! per-card selection metadata for the 4 consumable and 5 pack-card token slots.

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::Card;
use jackdaw_core::game::Game;

/// Number of pointer action types (`action_type_mask` is a 17-bit mask).
pub const NUM_POINTER_ACTION_TYPES: usize = 17;

pub const POINTER_ACT_SELECT_BLIND: usize = 0;
pub const POINTER_ACT_SKIP_BLIND: usize = 1;
pub const POINTER_ACT_CASH_OUT: usize = 2;
pub const POINTER_ACT_PLAY_SUBSET: usize = 3;
pub const POINTER_ACT_DISCARD_SUBSET: usize = 4;
pub const POINTER_ACT_BUY_SHOP_ITEM: usize = 5;
pub const POINTER_ACT_BUY_AND_USE_SHOP_ITEM: usize = 6;
pub const POINTER_ACT_BUY_VOUCHER: usize = 7;
pub const POINTER_ACT_BUY_PACK: usize = 8;
pub const POINTER_ACT_REROLL_SHOP: usize = 9;
pub const POINTER_ACT_NEXT_ROUND: usize = 10;
pub const POINTER_ACT_PICK_PACK_ITEM: usize = 11;
pub const POINTER_ACT_SKIP_PACK: usize = 12;
pub const POINTER_ACT_SELL_JOKER: usize = 13;
pub const POINTER_ACT_SELL_CONSUMABLE: usize = 14;
pub const POINTER_ACT_USE_CONSUMABLE: usize = 15;
pub const POINTER_ACT_REROLL_BOSS: usize = 16;

/// Canonical action-type names, in index order (for diagnostics and reports).
pub const POINTER_ACTION_TYPE_NAMES: [&str; NUM_POINTER_ACTION_TYPES] = [
    "select_blind",
    "skip_blind",
    "cash_out",
    "play_subset",
    "discard_subset",
    "buy_shop_item",
    "buy_and_use_shop_item",
    "buy_voucher",
    "buy_pack",
    "reroll_shop",
    "next_round",
    "pick_pack_item",
    "skip_pack",
    "sell_joker",
    "sell_consumable",
    "use_consumable",
    "reroll_boss",
];

/// Absolute entity-token index layout (token 0 is GLOBAL): hand 1..=16, jokers 17..=26,
/// consumables 27..=30, shop 31..=38, pack 39..=43, then context tokens 44..=48.
pub const POINTER_ENTITY_SEQ_LEN: usize = 49;
pub const POINTER_HAND_TOKEN_START: usize = 1;
pub const POINTER_HAND_MAX_SLOTS: usize = 16;
pub const POINTER_JOKER_TOKEN_START: usize = 17;
pub const POINTER_JOKER_MAX_SLOTS: usize = 10;
pub const POINTER_CONSUMABLE_TOKEN_START: usize = 27;
pub const POINTER_CONSUMABLE_MAX_SLOTS: usize = 4;
pub const POINTER_SHOP_TOKEN_START: usize = 31;
pub const POINTER_SHOP_MAX_SLOTS: usize = 8;
pub const POINTER_PACK_TOKEN_START: usize = 39;
pub const POINTER_PACK_MAX_SLOTS: usize = 5;

/// Card-target metadata is stored for these 9 entity token slots, in this order.
pub const POINTER_CARD_ENTITY_SLOTS: [usize; POINTER_NUM_CARD_ENTITIES] = [
    POINTER_CONSUMABLE_TOKEN_START,
    POINTER_CONSUMABLE_TOKEN_START + 1,
    POINTER_CONSUMABLE_TOKEN_START + 2,
    POINTER_CONSUMABLE_TOKEN_START + 3,
    POINTER_PACK_TOKEN_START,
    POINTER_PACK_TOKEN_START + 1,
    POINTER_PACK_TOKEN_START + 2,
    POINTER_PACK_TOKEN_START + 3,
    POINTER_PACK_TOKEN_START + 4,
];
pub const POINTER_NUM_CARD_ENTITIES: usize = 9;

/// Return the metadata array index for an absolute entity token slot, if it is a card entity.
pub fn pointer_card_entity_index(token_slot: usize) -> Option<usize> {
    POINTER_CARD_ENTITY_SLOTS
        .iter()
        .position(|&slot| slot == token_slot)
}

/// Derived pointer-head legality masks for the current decision point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointerMask {
    /// 17-bit mask of legal pointer action types ([`POINTER_ACT_*`]). Entity-bearing types
    /// are set only when at least one representable entity token slot exists; actions whose
    /// entity index exceeds the token-slot cap are omitted from pointer space (F5/F24).
    pub action_type_mask: u32,
    /// Per action type, legal entity bits indexed by absolute token index `0..=48`.
    /// Only pointer-bearing action types are populated.
    pub entity_mask: [u64; NUM_POINTER_ACTION_TYPES],
    /// Per card entity (`POINTER_CARD_ENTITY_SLOTS` order), whether card selection is active.
    pub card_active: [u8; POINTER_NUM_CARD_ENTITIES],
    /// Minimum number of selected cards before `<STOP>` is allowed (inclusive).
    pub card_min: [u8; POINTER_NUM_CARD_ENTITIES],
    /// Maximum number of selected cards (inclusive, at most 5).
    pub card_max: [u8; POINTER_NUM_CARD_ENTITIES],
    /// Allowed hand-slot bits (slot `i` -> bit `i`, width 16).
    pub card_allowed_mask: [u32; POINTER_NUM_CARD_ENTITIES],
    /// Forced hand-slot bits (Cerulean Bell), if any.
    pub card_forced_mask: [u32; POINTER_NUM_CARD_ENTITIES],
}

impl Default for PointerMask {
    fn default() -> Self {
        Self {
            action_type_mask: 0,
            entity_mask: [0; NUM_POINTER_ACTION_TYPES],
            card_active: [0; POINTER_NUM_CARD_ENTITIES],
            card_min: [0; POINTER_NUM_CARD_ENTITIES],
            card_max: [0; POINTER_NUM_CARD_ENTITIES],
            card_allowed_mask: [0; POINTER_NUM_CARD_ENTITIES],
            card_forced_mask: [0; POINTER_NUM_CARD_ENTITIES],
        }
    }
}

impl PointerMask {
    /// Whether a pointer action type is legal.
    #[inline]
    pub fn allows_action_type(&self, action_type: usize) -> bool {
        action_type < NUM_POINTER_ACTION_TYPES && (self.action_type_mask >> action_type) & 1 == 1
    }

    /// Whether absolute token `token_slot` is legal for `action_type`.
    #[inline]
    pub fn allows_entity(&self, action_type: usize, token_slot: usize) -> bool {
        action_type < NUM_POINTER_ACTION_TYPES
            && token_slot < 64
            && (self.entity_mask[action_type] >> token_slot) & 1 == 1
    }
}

#[inline]
fn set_action(mask: &mut PointerMask, action_type: usize) {
    mask.action_type_mask |= 1u32 << action_type;
}

#[inline]
fn set_entity(mask: &mut PointerMask, action_type: usize, token_slot: usize) -> bool {
    if token_slot >= POINTER_ENTITY_SEQ_LEN {
        return false;
    }
    mask.entity_mask[action_type] |= 1u64 << token_slot;
    true
}

struct HandContext {
    all_mask: u32,
    editionless_mask: u32,
    forced_pos: Option<usize>,
    forced_mask: u32,
}

impl HandContext {
    fn from_game(game: &Game) -> Self {
        let hand = game.gs.areas.hand();
        let len = hand.len().min(POINTER_HAND_MAX_SLOTS);
        let all_mask = if len == 0 { 0 } else { (1u32 << len) - 1 };
        let mut editionless_mask = 0u32;
        for i in 0..len {
            if hand.get(i).is_some_and(|c| c.edition.is_none()) {
                editionless_mask |= 1u32 << i;
            }
        }
        let forced_pos = hand.iter().position(|c| c.ability.forced_selection);
        let forced_mask = forced_pos
            .filter(|&i| i < POINTER_HAND_MAX_SLOTS)
            .map_or(0, |i| 1u32 << i);
        Self {
            all_mask,
            editionless_mask,
            forced_pos,
            forced_mask,
        }
    }
}

fn fill_card_meta(mask: &mut PointerMask, meta_idx: usize, card: &Card, ctx: &HandContext) {
    let center = card.center();
    let (min_k, max_k, allowed) = if center.name == "Aura" {
        // Aura: exactly one editionless hand card; with a forced card that card is the only
        // selectable target (or none if it already carries an edition).
        let allowed = if ctx.forced_pos.is_some() {
            ctx.editionless_mask & ctx.forced_mask
        } else {
            ctx.editionless_mask
        };
        (1u8, 1u8, allowed)
    } else {
        let Some(max_raw) = center.config_num("max_highlighted") else {
            return;
        };
        let max_k = max_raw.clamp(0.0, 5.0).floor() as u8;
        let min_raw = center.config_num("min_highlighted").unwrap_or(1.0);
        let min_k = min_raw.clamp(0.0, 5.0).ceil() as u8;
        let allowed = if ctx.forced_pos.is_some() && max_k <= 1 {
            ctx.forced_mask
        } else {
            ctx.all_mask
        };
        (min_k, max_k, allowed)
    };
    mask.card_active[meta_idx] = 1;
    mask.card_min[meta_idx] = min_k;
    mask.card_max[meta_idx] = max_k;
    mask.card_allowed_mask[meta_idx] = allowed & ctx.all_mask;
    mask.card_forced_mask[meta_idx] = ctx.forced_mask;
}

/// Extract pointer action-type, entity, and card-target masks from `game.legal_actions()`.
pub fn extract_pointer_mask(game: &Game) -> PointerMask {
    let mut mask = PointerMask::default();
    extract_pointer_mask_into(game, &mut mask);
    mask
}

/// In-place variant of [`extract_pointer_mask`].
pub fn extract_pointer_mask_into(game: &Game, mask: &mut PointerMask) {
    let legal = game.legal_actions();
    extract_pointer_mask_from_legal_into(game, &legal, mask);
}

/// Build [`PointerMask`] from an already-computed `game.legal_actions()` slice.
pub fn extract_pointer_mask_from_legal(game: &Game, legal: &[Action]) -> PointerMask {
    let mut mask = PointerMask::default();
    extract_pointer_mask_from_legal_into(game, legal, &mut mask);
    mask
}

/// In-place variant of [`extract_pointer_mask_from_legal`].
pub fn extract_pointer_mask_from_legal_into(game: &Game, legal: &[Action], mask: &mut PointerMask) {
    let hand_ctx = HandContext::from_game(game);
    let shop_items = game.gs.areas.shop_jokers().len();
    let shop_vouchers = game.gs.areas.shop_vouchers().len();

    *mask = PointerMask::default();
    let mut use_card_targets = [false; POINTER_CONSUMABLE_MAX_SLOTS];
    let mut pick_card_targets = [false; POINTER_PACK_MAX_SLOTS];

    for act in legal {
        match act {
            Action::SelectBlind => set_action(&mut *mask, POINTER_ACT_SELECT_BLIND),
            Action::SkipBlind => set_action(&mut *mask, POINTER_ACT_SKIP_BLIND),
            Action::CashOut => set_action(&mut *mask, POINTER_ACT_CASH_OUT),
            Action::PlayHand(_) => set_action(&mut *mask, POINTER_ACT_PLAY_SUBSET),
            Action::Discard(_) => set_action(&mut *mask, POINTER_ACT_DISCARD_SUBSET),
            Action::BuyCard(index) => {
                if *index < POINTER_SHOP_MAX_SLOTS {
                    set_action(&mut *mask, POINTER_ACT_BUY_SHOP_ITEM);
                    set_entity(
                        &mut *mask,
                        POINTER_ACT_BUY_SHOP_ITEM,
                        POINTER_SHOP_TOKEN_START + *index,
                    );
                }
            }
            Action::BuyAndUse { index, .. } => {
                if *index < POINTER_SHOP_MAX_SLOTS {
                    set_action(&mut *mask, POINTER_ACT_BUY_AND_USE_SHOP_ITEM);
                    set_entity(
                        &mut *mask,
                        POINTER_ACT_BUY_AND_USE_SHOP_ITEM,
                        POINTER_SHOP_TOKEN_START + *index,
                    );
                }
            }
            Action::RedeemVoucher(index) => {
                let slot = shop_items.saturating_add(*index);
                if slot < POINTER_SHOP_MAX_SLOTS {
                    set_action(&mut *mask, POINTER_ACT_BUY_VOUCHER);
                    set_entity(
                        &mut *mask,
                        POINTER_ACT_BUY_VOUCHER,
                        POINTER_SHOP_TOKEN_START + slot,
                    );
                }
            }
            Action::OpenBooster(index) => {
                let slot = shop_items
                    .saturating_add(shop_vouchers)
                    .saturating_add(*index);
                if slot < POINTER_SHOP_MAX_SLOTS {
                    set_action(&mut *mask, POINTER_ACT_BUY_PACK);
                    set_entity(
                        &mut *mask,
                        POINTER_ACT_BUY_PACK,
                        POINTER_SHOP_TOKEN_START + slot,
                    );
                }
            }
            Action::Reroll => set_action(&mut *mask, POINTER_ACT_REROLL_SHOP),
            Action::NextRound => set_action(&mut *mask, POINTER_ACT_NEXT_ROUND),
            Action::PickPackCard { index, targets } => {
                if *index < POINTER_PACK_MAX_SLOTS {
                    set_action(&mut *mask, POINTER_ACT_PICK_PACK_ITEM);
                    set_entity(
                        &mut *mask,
                        POINTER_ACT_PICK_PACK_ITEM,
                        POINTER_PACK_TOKEN_START + *index,
                    );
                    if targets.is_some() {
                        pick_card_targets[*index] = true;
                    }
                }
            }
            Action::SkipPack => set_action(&mut *mask, POINTER_ACT_SKIP_PACK),
            Action::SellCard { area, index } => match area {
                AreaId::Jokers if *index < POINTER_JOKER_MAX_SLOTS => {
                    set_action(&mut *mask, POINTER_ACT_SELL_JOKER);
                    set_entity(
                        &mut *mask,
                        POINTER_ACT_SELL_JOKER,
                        POINTER_JOKER_TOKEN_START + *index,
                    );
                }
                AreaId::Consumables if *index < POINTER_CONSUMABLE_MAX_SLOTS => {
                    set_action(&mut *mask, POINTER_ACT_SELL_CONSUMABLE);
                    set_entity(
                        &mut *mask,
                        POINTER_ACT_SELL_CONSUMABLE,
                        POINTER_CONSUMABLE_TOKEN_START + *index,
                    );
                }
                _ => {}
            },
            Action::UseConsumable { index, targets } => {
                if *index < POINTER_CONSUMABLE_MAX_SLOTS {
                    set_action(&mut *mask, POINTER_ACT_USE_CONSUMABLE);
                    set_entity(
                        &mut *mask,
                        POINTER_ACT_USE_CONSUMABLE,
                        POINTER_CONSUMABLE_TOKEN_START + *index,
                    );
                    if targets.is_some() {
                        use_card_targets[*index] = true;
                    }
                }
            }
            Action::RerollBoss => set_action(&mut *mask, POINTER_ACT_REROLL_BOSS),
            // Swap/Sort actions are not represented in the pointer action space.
            _ => {}
        }
    }

    let consumables = game.gs.areas.consumables();
    for (index, active) in use_card_targets.into_iter().enumerate() {
        if !active {
            continue;
        }
        if let Some(card) = consumables.get(index) {
            fill_card_meta(&mut *mask, index, card, &hand_ctx);
            if mask.card_active[index] != 0
                && mask.card_min[index] >= 1
                && mask.card_allowed_mask[index] == 0
            {
                let slot = POINTER_CONSUMABLE_TOKEN_START + index;
                if slot < POINTER_ENTITY_SEQ_LEN {
                    mask.entity_mask[POINTER_ACT_USE_CONSUMABLE] &= !(1u64 << slot);
                }
                mask.card_active[index] = 0;
                mask.card_min[index] = 0;
                mask.card_max[index] = 0;
                mask.card_allowed_mask[index] = 0;
                mask.card_forced_mask[index] = 0;
                if mask.entity_mask[POINTER_ACT_USE_CONSUMABLE] == 0 {
                    mask.action_type_mask &= !(1u32 << POINTER_ACT_USE_CONSUMABLE);
                }
            }
        }
    }
    let pack_cards = game.gs.areas.pack_cards();
    for (index, active) in pick_card_targets.into_iter().enumerate() {
        if !active {
            continue;
        }
        if let Some(card) = pack_cards.get(index) {
            let meta_idx = POINTER_CONSUMABLE_MAX_SLOTS + index;
            fill_card_meta(&mut *mask, meta_idx, card, &hand_ctx);
            if mask.card_active[meta_idx] != 0
                && mask.card_min[meta_idx] >= 1
                && mask.card_allowed_mask[meta_idx] == 0
            {
                let slot = POINTER_PACK_TOKEN_START + index;
                if slot < POINTER_ENTITY_SEQ_LEN {
                    mask.entity_mask[POINTER_ACT_PICK_PACK_ITEM] &= !(1u64 << slot);
                }
                mask.card_active[meta_idx] = 0;
                mask.card_min[meta_idx] = 0;
                mask.card_max[meta_idx] = 0;
                mask.card_allowed_mask[meta_idx] = 0;
                mask.card_forced_mask[meta_idx] = 0;
                if mask.entity_mask[POINTER_ACT_PICK_PACK_ITEM] == 0 {
                    mask.action_type_mask &= !(1u32 << POINTER_ACT_PICK_PACK_ITEM);
                }
            }
        }
    }

    // mask is updated in place
}

#[cfg(test)]
mod tests {
    use jackdaw_core::card::{Card, CostContext, Edition, EditionKind};
    use jackdaw_core::game::LuaState;
    use jackdaw_core::run::RunSpec;
    use jackdaw_core::state::{PackState, Phase};
    use jackdaw_data::centers;

    use super::*;
    use crate::extract::extract_action_mask;

    fn test_run(seed: &str) -> Game {
        Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: seed.to_string(),
            challenge: None,
        })
        .expect("valid run")
    }

    fn in_round(seed: &str) -> Game {
        let mut game = test_run(seed);
        game.step(&Action::SelectBlind).expect("select blind");
        game
    }

    fn card(id: u32, center: jackdaw_data::CenterId) -> Card {
        Card::new(id, center, None, 0.0, &CostContext::default())
    }

    #[test]
    fn pointer_mask_blind_select_and_hand_parity() {
        let mut game = test_run("PTR_BLIND_HAND");
        let mask = extract_pointer_mask(&game);
        assert_eq!(
            mask.action_type_mask,
            (1 << POINTER_ACT_SELECT_BLIND) | (1 << POINTER_ACT_SKIP_BLIND)
        );
        assert!(mask.entity_mask.iter().all(|&bits| bits == 0));

        game.step(&Action::SelectBlind).expect("select blind");
        let action_mask = extract_action_mask(&game);
        let mask = extract_pointer_mask(&game);
        assert_eq!(
            mask.allows_action_type(POINTER_ACT_PLAY_SUBSET),
            action_mask.can_play_hand
        );
        assert_eq!(
            mask.allows_action_type(POINTER_ACT_DISCARD_SUBSET),
            action_mask.can_discard
        );
        // Play/discard use the subset scorer, not an entity pointer.
        assert_eq!(mask.entity_mask[POINTER_ACT_PLAY_SUBSET], 0);
        assert_eq!(mask.entity_mask[POINTER_ACT_DISCARD_SUBSET], 0);
        assert!(!mask.allows_action_type(POINTER_ACT_SELECT_BLIND));

        // Add a joker, a no-selection consumable, and a selection-taking consumable.
        game.gs
            .areas
            .push(AreaId::Jokers, card(9001, centers::J_JOKER));
        game.gs
            .areas
            .push(AreaId::Consumables, card(9002, centers::C_JUPITER));
        game.gs
            .areas
            .push(AreaId::Consumables, card(9003, centers::C_STRENGTH));
        let action_mask = extract_action_mask(&game);
        assert_eq!(action_mask.sellable_joker_indices, vec![0]);
        assert_eq!(action_mask.sellable_consumable_indices, vec![0, 1]);
        assert!(action_mask.usable_consumable_indices.contains(&0));
        assert!(action_mask.usable_consumable_indices.contains(&1));

        let mask = extract_pointer_mask(&game);
        assert!(mask.allows_action_type(POINTER_ACT_SELL_JOKER));
        assert_eq!(
            mask.entity_mask[POINTER_ACT_SELL_JOKER],
            1u64 << POINTER_JOKER_TOKEN_START
        );
        assert!(mask.allows_action_type(POINTER_ACT_SELL_CONSUMABLE));
        assert_eq!(
            mask.entity_mask[POINTER_ACT_SELL_CONSUMABLE],
            (1u64 << POINTER_CONSUMABLE_TOKEN_START)
                | (1u64 << (POINTER_CONSUMABLE_TOKEN_START + 1))
        );
        assert!(mask.allows_action_type(POINTER_ACT_USE_CONSUMABLE));
        assert_eq!(
            mask.entity_mask[POINTER_ACT_USE_CONSUMABLE],
            (1u64 << POINTER_CONSUMABLE_TOKEN_START)
                | (1u64 << (POINTER_CONSUMABLE_TOKEN_START + 1))
        );
        // Jupiter takes no card target; Strength (max_highlighted 2) is active.
        assert_eq!(mask.card_active[0], 0);
        assert_eq!(mask.card_active[1], 1);
        assert_eq!(mask.card_min[1], 1);
        assert_eq!(mask.card_max[1], 2);
        assert_eq!(
            mask.card_allowed_mask[1],
            (1u32 << action_mask.hand_size) - 1
        );
        assert_eq!(mask.card_forced_mask[1], 0);
        // Metadata for entity slots without an active card target stays zero.
        assert!(mask.card_active[2..].iter().all(|&a| a == 0));
    }

    #[test]
    fn pointer_mask_shop_entities_and_guards() {
        let mut game = in_round("PTR_SHOP");
        game.gs.phase = Phase::Shop;
        game.rt.state = LuaState::Shop;
        game.rt.state_complete = true;
        game.gs.dollars = 100.0;

        // Two shop items: a joker and a shop-usable consumable (BuyAndUse).
        game.gs
            .areas
            .push(AreaId::ShopJokers, card(9101, centers::J_JOKER));
        game.gs
            .areas
            .push(AreaId::ShopJokers, card(9102, centers::C_JUPITER));
        game.gs
            .areas
            .push(AreaId::ShopVouchers, card(9103, centers::V_HONE));
        game.gs
            .areas
            .push(AreaId::ShopBooster, card(9104, centers::P_ARCANA_NORMAL_1));
        game.gs
            .areas
            .push(AreaId::Jokers, card(9105, centers::J_JOKER));
        game.gs
            .areas
            .push(AreaId::Consumables, card(9106, centers::C_TOWER));

        let action_mask = extract_action_mask(&game);
        assert!(action_mask.buyable_shop_indices.contains(&0));
        assert_eq!(action_mask.buy_and_use_choices.len(), 1);
        assert!(action_mask.redeemable_voucher_indices.contains(&0));
        assert!(action_mask.openable_booster_indices.contains(&0));

        let mask = extract_pointer_mask(&game);
        let shop_start = POINTER_SHOP_TOKEN_START as u64;
        assert!(mask.allows_action_type(POINTER_ACT_BUY_SHOP_ITEM));
        assert_eq!(
            mask.entity_mask[POINTER_ACT_BUY_SHOP_ITEM],
            (1u64 << shop_start) | (1u64 << (shop_start + 1))
        );
        assert!(mask.allows_action_type(POINTER_ACT_BUY_AND_USE_SHOP_ITEM));
        assert_eq!(
            mask.entity_mask[POINTER_ACT_BUY_AND_USE_SHOP_ITEM],
            1u64 << (shop_start + 1)
        );
        // Voucher sits at shop offset 2, booster at offset 3.
        assert_eq!(
            mask.entity_mask[POINTER_ACT_BUY_VOUCHER],
            1u64 << (shop_start + 2)
        );
        assert_eq!(
            mask.entity_mask[POINTER_ACT_BUY_PACK],
            1u64 << (shop_start + 3)
        );
        assert!(mask.allows_action_type(POINTER_ACT_REROLL_SHOP));
        assert!(mask.allows_action_type(POINTER_ACT_NEXT_ROUND));
        assert!(!mask.allows_action_type(POINTER_ACT_REROLL_BOSS));
        assert!(!mask.allows_action_type(POINTER_ACT_PLAY_SUBSET));
        assert!(mask.allows_action_type(POINTER_ACT_SELL_JOKER));
        assert!(mask.allows_action_type(POINTER_ACT_SELL_CONSUMABLE));
        // Shop actions have no card-target pointer stage; the held Tower is sellable but
        // hand-targeting consumables cannot be used from the shop.
        assert_eq!(
            mask.entity_mask[POINTER_ACT_SELL_CONSUMABLE],
            1u64 << POINTER_CONSUMABLE_TOKEN_START
        );
        assert!(mask.card_active.iter().all(|&a| a == 0));

        // Overflowing shop items are clamped to the 8 token slots.
        for i in 0..8 {
            game.gs
                .areas
                .push(AreaId::ShopJokers, card(9200 + i as u32, centers::J_JOKER));
        }
        let mask = extract_pointer_mask(&game);
        // Only token slots 31..=38 may be set.
        let allowed_shop_bits = 0xFFu64 << POINTER_SHOP_TOKEN_START;
        assert_eq!(
            mask.entity_mask[POINTER_ACT_BUY_SHOP_ITEM] & !allowed_shop_bits,
            0
        );
        assert_eq!(
            mask.entity_mask[POINTER_ACT_BUY_SHOP_ITEM],
            allowed_shop_bits
        );
        // Voucher/booster offsets now overflow the 8-slot shop token region and are dropped.
        assert_eq!(mask.entity_mask[POINTER_ACT_BUY_VOUCHER], 0);
        assert_eq!(mask.entity_mask[POINTER_ACT_BUY_PACK], 0);
    }

    #[test]
    fn pointer_mask_shop_partial_overflow_drops_only_truncated_slots() {
        let mut game = in_round("PTR_SHOP_PARTIAL");
        game.gs.phase = Phase::Shop;
        game.rt.state = LuaState::Shop;
        game.rt.state_complete = true;
        game.gs.dollars = 100.0;
        for i in 0..2 {
            game.gs
                .areas
                .push(AreaId::ShopJokers, card(9300 + i, centers::J_JOKER));
        }
        for i in 0..2 {
            game.gs
                .areas
                .push(AreaId::ShopVouchers, card(9310 + i, centers::V_HONE));
        }
        for i in 0..8 {
            game.gs.areas.push(
                AreaId::ShopBooster,
                card(9320 + i, centers::P_ARCANA_NORMAL_1),
            );
        }
        let action_mask = extract_action_mask(&game);
        assert_eq!(action_mask.redeemable_voucher_indices, vec![0, 1]);
        assert_eq!(action_mask.openable_booster_indices.len(), 8);
        let mask = extract_pointer_mask(&game);
        let shop_start = POINTER_SHOP_TOKEN_START as u64;
        let bit = |slot: usize| 1u64 << (shop_start + slot as u64);
        // 2 items occupy 0..2; 2 vouchers 2..4; first 4 boosters 4..8; last 4 overflow.
        assert_eq!(mask.entity_mask[POINTER_ACT_BUY_SHOP_ITEM], bit(0) | bit(1));
        assert_eq!(mask.entity_mask[POINTER_ACT_BUY_VOUCHER], bit(2) | bit(3));
        assert_eq!(
            mask.entity_mask[POINTER_ACT_BUY_PACK],
            bit(4) | bit(5) | bit(6) | bit(7)
        );
        assert!(mask.allows_action_type(POINTER_ACT_BUY_VOUCHER));
        assert!(mask.allows_action_type(POINTER_ACT_BUY_PACK));
        assert_eq!(
            mask.entity_mask[POINTER_ACT_BUY_VOUCHER]
                | mask.entity_mask[POINTER_ACT_BUY_PACK]
                | mask.entity_mask[POINTER_ACT_BUY_SHOP_ITEM],
            0xFFu64 << POINTER_SHOP_TOKEN_START
        );
    }

    #[test]
    fn pointer_mask_pack_entities_and_card_metadata() {
        let mut game = in_round("PTR_PACK");
        game.gs.phase = Phase::PackOpening;
        game.rt.state = LuaState::TarotPack;
        game.rt.state_complete = true;
        game.gs.pack = Some(PackState {
            kind: "Tarot".to_string(),
            choices_remaining: 1.0,
            dealt: Vec::new(),
            return_phase: Phase::Shop,
        });
        game.gs
            .areas
            .push(AreaId::PackCards, card(9301, centers::C_STRENGTH));
        game.gs
            .areas
            .push(AreaId::PackCards, card(9302, centers::C_TOWER));
        game.gs
            .areas
            .push(AreaId::PackCards, card(9303, centers::J_JOKER));
        game.gs
            .areas
            .push(AreaId::PackCards, card(9304, centers::C_AURA));

        let action_mask = extract_action_mask(&game);
        assert_eq!(action_mask.pickable_pack_indices, vec![0, 1, 2, 3]);
        assert!(action_mask.pickable_pack_choices[2].targets.is_none());
        assert!(action_mask.pickable_pack_choices[3].targets.is_some());

        let mask = extract_pointer_mask(&game);
        assert!(mask.allows_action_type(POINTER_ACT_PICK_PACK_ITEM));
        let entity_mask = mask.entity_mask[POINTER_ACT_PICK_PACK_ITEM];
        assert_eq!(entity_mask, 0b1111u64 << POINTER_PACK_TOKEN_START);
        assert!(mask.allows_action_type(POINTER_ACT_SKIP_PACK));
        // Pack card metadata starts at array index 4 (entity slot 39).
        assert_eq!(mask.card_active[4], 1); // Strength: 1..=2
        assert_eq!((mask.card_min[4], mask.card_max[4]), (1, 2));
        assert_eq!(mask.card_active[5], 1); // Tower: max 1
        assert_eq!((mask.card_min[5], mask.card_max[5]), (1, 1));
        assert_eq!(mask.card_active[6], 0); // Joker: no card target
        assert_eq!(mask.card_active[7], 1); // Aura: 1..=1 editionless
        assert_eq!((mask.card_min[7], mask.card_max[7]), (1, 1));
        let hand_len = game.gs.areas.hand().len();
        assert_eq!(mask.card_allowed_mask[4], (1u32 << hand_len) - 1);
        assert_eq!(mask.card_allowed_mask[5], (1u32 << hand_len) - 1);
        assert_eq!(mask.card_allowed_mask[7], (1u32 << hand_len) - 1);
        assert_eq!(mask.card_forced_mask[4], 0);
        // Slots 27..=30 are unused in a pack-only state.
        assert!(mask.card_active[..4].iter().all(|&a| a == 0));
    }

    #[test]
    fn pointer_mask_forced_card_and_aura_rules() {
        let mut game = test_run("PTR_FORCED");
        game.apply_setup_op(&serde_json::json!({"op": "force_boss", "key": "bl_final_bell"}))
            .expect("force cerulean bell");
        game.step(&Action::SelectBlind).expect("select blind");
        assert_eq!(game.rt.state, LuaState::SelectingHand);
        let forced = game
            .gs
            .areas
            .hand()
            .iter()
            .position(|c| c.ability.forced_selection)
            .expect("forced card");
        let hand_len = game.gs.areas.hand().len();
        let all_hand = (1u32 << hand_len) - 1;
        let forced_bit = 1u32 << forced;
        assert_ne!(forced, 0);

        // Hand card 1 carries an edition (excluded from Aura's editionless targets).
        game.gs.areas.hand_mut()[1].edition = Some(Edition::new(EditionKind::Foil));

        game.gs
            .areas
            .push(AreaId::Consumables, card(9401, centers::C_STRENGTH));
        game.gs
            .areas
            .push(AreaId::Consumables, card(9402, centers::C_TOWER));
        game.gs
            .areas
            .push(AreaId::Consumables, card(9403, centers::C_AURA));

        let mask = extract_pointer_mask(&game);
        // Strength (max_k 2 > 1): all hand slots selectable, forced slot selected first.
        assert_eq!(mask.card_active[0], 1);
        assert_eq!((mask.card_min[0], mask.card_max[0]), (1, 2));
        assert_eq!(mask.card_allowed_mask[0], all_hand);
        assert_eq!(mask.card_forced_mask[0], forced_bit);
        // Tower (max_k 1): only the forced bit is selectable.
        assert_eq!(mask.card_active[1], 1);
        assert_eq!((mask.card_min[1], mask.card_max[1]), (1, 1));
        assert_eq!(mask.card_allowed_mask[1], forced_bit);
        assert_eq!(mask.card_forced_mask[1], forced_bit);
        // Aura with a forced card: only the forced card (if editionless) is allowed.
        assert_eq!(mask.card_active[2], 1);
        assert_eq!((mask.card_min[2], mask.card_max[2]), (1, 1));
        assert_eq!(mask.card_allowed_mask[2], forced_bit);
        assert_eq!(mask.card_forced_mask[2], forced_bit);

        // Without a forced card, Aura allows every editionless hand slot.
        let mut game = in_round("PTR_AURA");
        game.gs.areas.hand_mut()[1].edition = Some(Edition::new(EditionKind::Foil));
        game.gs
            .areas
            .push(AreaId::Consumables, card(9404, centers::C_AURA));
        let mask = extract_pointer_mask(&game);
        let hand_len = game.gs.areas.hand().len();
        let expected = ((1u32 << hand_len) - 1) & !(1u32 << 1);
        assert_eq!(mask.card_active[0], 1);
        assert_eq!((mask.card_min[0], mask.card_max[0]), (1, 1));
        assert_eq!(mask.card_allowed_mask[0], expected);
        assert_eq!(mask.card_forced_mask[0], 0);
    }

    #[test]
    fn pointer_mask_drops_unsatisfiable_aura_target() {
        // Forced hand card already has an edition -> Aura has card_min=1, allowed_mask=0.
        let mut game = in_round("PTR_AURA_UNSAT");
        game.gs.areas.hand_mut()[0].ability.forced_selection = true;
        game.gs.areas.hand_mut()[0].edition = Some(Edition::new(EditionKind::Foil));
        game.gs
            .areas
            .push(AreaId::Consumables, card(9501, centers::C_AURA));
        let mask = extract_pointer_mask(&game);
        assert!(!mask.allows_entity(POINTER_ACT_USE_CONSUMABLE, POINTER_CONSUMABLE_TOKEN_START));
        assert!(!mask.allows_action_type(POINTER_ACT_USE_CONSUMABLE));
        assert_eq!(mask.card_active[0], 0);
        assert_eq!(mask.card_min[0], 0);
        assert_eq!(mask.card_max[0], 0);
        assert_eq!(mask.card_allowed_mask[0], 0);
        assert_eq!(mask.card_forced_mask[0], 0);
    }
}
