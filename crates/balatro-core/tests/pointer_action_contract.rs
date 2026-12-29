//! Pointer action contract: legal pointer action/entity combinations resolve to valid actions,
//! unrepresentable `jackdaw_core::Action` variants are explicitly allowlisted (F23), and
//! pointer-resolution behaviors are pinned as current behavior. F18-F26 are closed as explicit
//! `intentional_omit` excludes; F24 shop-overflow mask parity is fixed (entity-bearing action
//! types whose entity index exceeds the token slot cap are omitted from the pointer mask in
//! both Rust and Python).

use std::collections::BTreeSet;

use balatro_core::action_map::{
    ActionPolicy, decode_card_mask, decode_target_mask, pointer_action_macro_op,
    resolve_pointer_action,
};
use balatro_core::extract::{extract_action_mask, extract_snapshot};
use balatro_core::pointer::*;
use balatro_core::schema::{ActionMask, StateSnapshot};
use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Card, CostContext, Edition, EditionKind};
use jackdaw_core::debug::SetField;
use jackdaw_core::game::{Game, LuaState};
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::{PackState, Phase};
use jackdaw_data::{card_by_key, center_by_key, centers};
use serde_json::Value;

const MANIFEST_JSON: &str = include_str!("manifests/unrepresentable_actions.json");

fn ctx() -> CostContext {
    CostContext::default()
}

fn new_game(seed: &str) -> Game {
    Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: seed.to_owned(),
        challenge: None,
    })
    .expect("new run")
}

fn joker(id: u32, key: &str) -> Card {
    Card::new(id, center_by_key(key).expect(key), None, 0.0, &ctx())
}

fn consumable(id: u32, key: &str) -> Card {
    Card::new(id, center_by_key(key).expect(key), None, 0.0, &ctx())
}

fn enter_shop(game: &mut Game) {
    game.step(&Action::SelectBlind).expect("select blind");
    game.debug_set(SetField::Chips(1_000_000.0));
    game.step(&Action::PlayHand(vec![0])).expect("score hand");
    if game.gs.phase.name() == "round_eval" {
        game.step(&Action::CashOut).expect("cash out");
    }
    assert_eq!(game.gs.phase.name(), "shop", "expected shop phase");
}

struct Policy;

impl ActionPolicy for Policy {
    fn play_indices(
        &self,
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        _phase: Phase,
    ) -> Vec<usize> {
        if let Some(&forced) = mask.forced_hand_indices.first() {
            vec![forced]
        } else if !snapshot.hand.is_empty() {
            vec![0]
        } else {
            Vec::new()
        }
    }

    fn discard_picks(
        &self,
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        phase: Phase,
    ) -> Vec<usize> {
        self.play_indices(snapshot, mask, phase)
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

fn blind_select_state() -> Game {
    new_game("PTR_CONTRACT_BLIND")
}

fn blind_select_rich_state() -> Game {
    let mut game = new_game("PTR_CONTRACT_BLIND_RICH");
    game.gs.dollars = 50.0;
    game.gs.sets.used_vouchers.insert(centers::V_RETCON);
    game.gs.areas.push(AreaId::Jokers, joker(7001, "j_joker"));
    game.gs
        .areas
        .push(AreaId::Jokers, joker(7002, "j_greedy_joker"));
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(7003, "c_pluto"));
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(7004, "c_fool"));
    game
}

fn selecting_hand_state() -> Game {
    let mut game = new_game("PTR_CONTRACT_HAND");
    game.step(&Action::SelectBlind).expect("select blind");
    game.gs.dollars = 50.0;
    game.gs.areas.push(AreaId::Jokers, joker(7101, "j_joker"));
    game.gs
        .areas
        .push(AreaId::Jokers, joker(7102, "j_greedy_joker"));
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(7103, "c_pluto"));
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(7104, "c_strength"));
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(7105, "c_tower"));
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(7106, "c_aura"));
    game
}

fn selecting_hand_bell_state() -> Game {
    let mut game = new_game("PTR_FORCED");
    game.apply_setup_op(&serde_json::json!({"op": "force_boss", "key": "bl_final_bell"}))
        .expect("force cerulean bell");
    game.step(&Action::SelectBlind).expect("select blind");
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(7201, "c_strength"));
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(7202, "c_tower"));
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(7203, "c_aura"));
    game
}

fn round_eval_state() -> Game {
    let mut game = new_game("PTR_CONTRACT_EVAL");
    game.step(&Action::SelectBlind).expect("select blind");
    game.debug_set(SetField::Chips(1_000_000.0));
    game.gs.areas.push(AreaId::Jokers, joker(7301, "j_joker"));
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(7302, "c_fool"));
    game.step(&Action::PlayHand(vec![0])).expect("play");
    assert_eq!(game.gs.phase, Phase::RoundEval);
    game
}

fn shop_state() -> Game {
    let mut game = new_game("PTR_CONTRACT_SHOP");
    enter_shop(&mut game);
    game.gs.dollars = 100.0;
    game.gs.areas.clear(AreaId::ShopJokers);
    game.gs.areas.clear(AreaId::ShopVouchers);
    game.gs.areas.clear(AreaId::ShopBooster);
    game.gs
        .areas
        .push(AreaId::ShopJokers, joker(7401, "j_joker"));
    game.gs
        .areas
        .push(AreaId::ShopJokers, consumable(7402, "c_strength"));
    game.gs
        .areas
        .push(AreaId::ShopVouchers, consumable(7403, "v_hone"));
    game.gs
        .areas
        .push(AreaId::ShopBooster, consumable(7404, "p_arcana_normal_1"));
    game.gs.areas.push(AreaId::Jokers, joker(7405, "j_joker"));
    game.gs
        .areas
        .push(AreaId::Jokers, joker(7406, "j_greedy_joker"));
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(7407, "c_fool"));
    game
}

fn shop_with_hand_state() -> Game {
    let mut game = new_game("PTR_CONTRACT_SHOP_HAND");
    enter_shop(&mut game);
    game.gs.dollars = 100.0;
    game.gs.areas.clear(AreaId::ShopJokers);
    game.gs.areas.clear(AreaId::ShopVouchers);
    game.gs.areas.clear(AreaId::ShopBooster);
    game.gs
        .areas
        .push(AreaId::ShopJokers, joker(7451, "j_joker"));
    game.gs
        .areas
        .push(AreaId::ShopJokers, consumable(7452, "c_jupiter"));
    for (offset, front) in ["S_A", "H_K"].iter().enumerate() {
        let card = Card::new(
            7700 + offset as u32,
            centers::C_BASE,
            Some(card_by_key(front).expect(front)),
            0.0,
            &ctx(),
        );
        game.gs.areas.push(AreaId::Hand, card);
    }
    game
}

fn pack_state() -> Game {
    let mut game = new_game("PTR_CONTRACT_PACK");
    game.step(&Action::SelectBlind).expect("select blind");
    game.gs.phase = Phase::PackOpening;
    game.rt.state = LuaState::TarotPack;
    game.rt.state_complete = true;
    game.gs.pack = Some(PackState {
        kind: "Arcana".to_string(),
        choices_remaining: 1.0,
        dealt: Vec::new(),
        return_phase: Phase::Shop,
    });
    game.gs
        .areas
        .push(AreaId::PackCards, consumable(7501, "c_strength"));
    game.gs
        .areas
        .push(AreaId::PackCards, consumable(7502, "c_tower"));
    game.gs
        .areas
        .push(AreaId::PackCards, joker(7503, "j_joker"));
    game.gs
        .areas
        .push(AreaId::PackCards, consumable(7504, "c_aura"));
    game.gs.areas.push(AreaId::Jokers, joker(7505, "j_joker"));
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(7506, "c_pluto"));
    game
}

fn overflow_state() -> Game {
    let mut game = new_game("PTR_OVERFLOW");
    enter_shop(&mut game);
    game.gs.dollars = 1000.0;
    game.gs.areas.clear(AreaId::ShopJokers);
    game.gs.areas.clear(AreaId::ShopVouchers);
    game.gs.areas.clear(AreaId::ShopBooster);
    for i in 0..9 {
        game.gs
            .areas
            .push(AreaId::ShopJokers, joker(7600 + i, "j_joker"));
    }
    game.gs
        .areas
        .push(AreaId::ShopJokers, consumable(7610, "c_jupiter"));
    game.gs
        .areas
        .push(AreaId::ShopVouchers, consumable(7611, "v_hone"));
    game.gs
        .areas
        .push(AreaId::ShopBooster, consumable(7612, "p_arcana_normal_1"));
    game
}

fn corpus() -> Vec<(&'static str, Game)> {
    vec![
        ("blind_select", blind_select_state()),
        ("blind_select_rich", blind_select_rich_state()),
        ("selecting_hand", selecting_hand_state()),
        ("selecting_hand_bell", selecting_hand_bell_state()),
        ("round_eval", round_eval_state()),
        ("shop", shop_state()),
        ("shop_with_hand", shop_with_hand_state()),
        ("pack", pack_state()),
    ]
}

fn pointer_action_type_for(action: &Action) -> Option<usize> {
    match action {
        Action::SelectBlind => Some(POINTER_ACT_SELECT_BLIND),
        Action::SkipBlind => Some(POINTER_ACT_SKIP_BLIND),
        Action::CashOut => Some(POINTER_ACT_CASH_OUT),
        Action::PlayHand(_) => Some(POINTER_ACT_PLAY_SUBSET),
        Action::Discard(_) => Some(POINTER_ACT_DISCARD_SUBSET),
        Action::BuyCard(_) => Some(POINTER_ACT_BUY_SHOP_ITEM),
        Action::BuyAndUse { .. } => Some(POINTER_ACT_BUY_AND_USE_SHOP_ITEM),
        Action::RedeemVoucher(_) => Some(POINTER_ACT_BUY_VOUCHER),
        Action::OpenBooster(_) => Some(POINTER_ACT_BUY_PACK),
        Action::Reroll => Some(POINTER_ACT_REROLL_SHOP),
        Action::NextRound => Some(POINTER_ACT_NEXT_ROUND),
        Action::PickPackCard { .. } => Some(POINTER_ACT_PICK_PACK_ITEM),
        Action::SkipPack => Some(POINTER_ACT_SKIP_PACK),
        Action::SellCard { area, .. } => match area {
            AreaId::Jokers => Some(POINTER_ACT_SELL_JOKER),
            AreaId::Consumables => Some(POINTER_ACT_SELL_CONSUMABLE),
            _ => None,
        },
        Action::UseConsumable { .. } => Some(POINTER_ACT_USE_CONSUMABLE),
        Action::RerollBoss => Some(POINTER_ACT_REROLL_BOSS),
        // F23: sort/swap actions are not represented in the 17 pointer action types.
        Action::SortHand(_)
        | Action::SwapHandLeft(_)
        | Action::SwapHandRight(_)
        | Action::SwapJokersLeft(_)
        | Action::SwapJokersRight(_) => None,
    }
}

fn action_variant_name(action: &Action) -> &'static str {
    match action {
        Action::SelectBlind => "SelectBlind",
        Action::SkipBlind => "SkipBlind",
        Action::PlayHand(_) => "PlayHand",
        Action::Discard(_) => "Discard",
        Action::BuyCard(_) => "BuyCard",
        Action::SellCard { .. } => "SellCard",
        Action::UseConsumable { .. } => "UseConsumable",
        Action::RedeemVoucher(_) => "RedeemVoucher",
        Action::OpenBooster(_) => "OpenBooster",
        Action::Reroll => "Reroll",
        Action::NextRound => "NextRound",
        Action::PickPackCard { .. } => "PickPackCard",
        Action::SkipPack => "SkipPack",
        Action::CashOut => "CashOut",
        Action::SortHand(_) => "SortHand",
        Action::SwapHandLeft(_) => "SwapHandLeft",
        Action::SwapHandRight(_) => "SwapHandRight",
        Action::SwapJokersLeft(_) => "SwapJokersLeft",
        Action::SwapJokersRight(_) => "SwapJokersRight",
        Action::RerollBoss => "RerollBoss",
        Action::BuyAndUse { .. } => "BuyAndUse",
    }
}

fn all_action_variant_probes() -> Vec<Action> {
    vec![
        Action::SelectBlind,
        Action::SkipBlind,
        Action::PlayHand(vec![0]),
        Action::Discard(vec![0]),
        Action::BuyCard(0),
        Action::SellCard {
            area: AreaId::Jokers,
            index: 0,
        },
        Action::UseConsumable {
            index: 0,
            targets: None,
        },
        Action::RedeemVoucher(0),
        Action::OpenBooster(0),
        Action::Reroll,
        Action::NextRound,
        Action::PickPackCard {
            index: 0,
            targets: None,
        },
        Action::SkipPack,
        Action::CashOut,
        Action::SortHand(jackdaw_core::state::HandSort::Desc),
        Action::SwapHandLeft(1),
        Action::SwapHandRight(0),
        Action::SwapJokersLeft(1),
        Action::SwapJokersRight(0),
        Action::RerollBoss,
        Action::BuyAndUse {
            index: 0,
            targets: None,
        },
    ]
}

fn manifest() -> Value {
    serde_json::from_str(MANIFEST_JSON).expect("parse pointer contract manifest")
}

fn manifest_unrepresentable() -> BTreeSet<String> {
    let manifest = manifest();
    manifest["unrepresentable_actions"]
        .as_array()
        .expect("unrepresentable_actions array")
        .iter()
        .map(|entry| {
            assert_eq!(entry["f_tag"].as_str(), Some("F23"));
            entry["variant"].as_str().expect("variant").to_string()
        })
        .collect()
}

fn assert_exception(f_tag: &str, id: &str) {
    let manifest = manifest();
    let entries = manifest["resolution_exceptions"]
        .as_array()
        .expect("resolution_exceptions array");
    assert!(
        entries
            .iter()
            .any(|entry| entry["f_tag"].as_str() == Some(f_tag) && entry["id"].as_str() == Some(id)),
        "manifest must declare resolution exception {id} tagged {f_tag}"
    );
}

fn expect_resolution_err(
    result: Result<balatro_core::action_map::PointerActionResolution, String>,
    context: &str,
) -> String {
    match result {
        Err(err) => err,
        Ok(_) => panic!("expected resolution error: {context}"),
    }
}

fn expected_pointer_masks(
    snapshot: &StateSnapshot,
    legal: &[Action],
) -> (u32, [u64; NUM_POINTER_ACTION_TYPES]) {
    let mut action_types = 0u32;
    let mut entities = [0u64; NUM_POINTER_ACTION_TYPES];
    let shop_items = snapshot.shop_items.len();
    let shop_vouchers = snapshot.shop_vouchers.len();
    let mut set_action = |at: usize| {
        action_types |= 1u32 << at;
    };
    let mut set_entity = |at: usize, slot: usize| {
        if slot < POINTER_ENTITY_SEQ_LEN {
            entities[at] |= 1u64 << slot;
        }
    };
    for action in legal {
        match action {
            Action::SelectBlind => set_action(POINTER_ACT_SELECT_BLIND),
            Action::SkipBlind => set_action(POINTER_ACT_SKIP_BLIND),
            Action::CashOut => set_action(POINTER_ACT_CASH_OUT),
            Action::PlayHand(_) => set_action(POINTER_ACT_PLAY_SUBSET),
            Action::Discard(_) => set_action(POINTER_ACT_DISCARD_SUBSET),
            Action::BuyCard(index) => {
                if *index < POINTER_SHOP_MAX_SLOTS {
                    set_action(POINTER_ACT_BUY_SHOP_ITEM);
                    set_entity(POINTER_ACT_BUY_SHOP_ITEM, POINTER_SHOP_TOKEN_START + *index);
                }
            }
            Action::BuyAndUse { index, .. } => {
                if *index < POINTER_SHOP_MAX_SLOTS {
                    set_action(POINTER_ACT_BUY_AND_USE_SHOP_ITEM);
                    set_entity(
                        POINTER_ACT_BUY_AND_USE_SHOP_ITEM,
                        POINTER_SHOP_TOKEN_START + *index,
                    );
                }
            }
            Action::RedeemVoucher(index) => {
                let slot = shop_items.saturating_add(*index);
                if slot < POINTER_SHOP_MAX_SLOTS {
                    set_action(POINTER_ACT_BUY_VOUCHER);
                    set_entity(POINTER_ACT_BUY_VOUCHER, POINTER_SHOP_TOKEN_START + slot);
                }
            }
            Action::OpenBooster(index) => {
                let slot = shop_items
                    .saturating_add(shop_vouchers)
                    .saturating_add(*index);
                if slot < POINTER_SHOP_MAX_SLOTS {
                    set_action(POINTER_ACT_BUY_PACK);
                    set_entity(POINTER_ACT_BUY_PACK, POINTER_SHOP_TOKEN_START + slot);
                }
            }
            Action::Reroll => set_action(POINTER_ACT_REROLL_SHOP),
            Action::NextRound => set_action(POINTER_ACT_NEXT_ROUND),
            Action::PickPackCard { index, .. } => {
                if *index < POINTER_PACK_MAX_SLOTS {
                    set_action(POINTER_ACT_PICK_PACK_ITEM);
                    set_entity(
                        POINTER_ACT_PICK_PACK_ITEM,
                        POINTER_PACK_TOKEN_START + *index,
                    );
                }
            }
            Action::SkipPack => set_action(POINTER_ACT_SKIP_PACK),
            Action::SellCard { area, index } => match area {
                AreaId::Jokers if *index < POINTER_JOKER_MAX_SLOTS => {
                    set_action(POINTER_ACT_SELL_JOKER);
                    set_entity(POINTER_ACT_SELL_JOKER, POINTER_JOKER_TOKEN_START + *index);
                }
                AreaId::Consumables if *index < POINTER_CONSUMABLE_MAX_SLOTS => {
                    set_action(POINTER_ACT_SELL_CONSUMABLE);
                    set_entity(
                        POINTER_ACT_SELL_CONSUMABLE,
                        POINTER_CONSUMABLE_TOKEN_START + *index,
                    );
                }
                _ => {}
            },
            Action::UseConsumable { index, .. } => {
                if *index < POINTER_CONSUMABLE_MAX_SLOTS {
                    set_action(POINTER_ACT_USE_CONSUMABLE);
                    set_entity(
                        POINTER_ACT_USE_CONSUMABLE,
                        POINTER_CONSUMABLE_TOKEN_START + *index,
                    );
                }
            }
            Action::RerollBoss => set_action(POINTER_ACT_REROLL_BOSS),
            Action::SortHand(_)
            | Action::SwapHandLeft(_)
            | Action::SwapHandRight(_)
            | Action::SwapJokersLeft(_)
            | Action::SwapJokersRight(_) => {}
        }
    }
    (action_types, entities)
}

fn legal_target_mask(pm: &PointerMask, slot: usize) -> u32 {
    if let Some(meta_idx) = pointer_card_entity_index(slot)
        && pm.card_active[meta_idx] == 1
    {
        let forced = pm.card_forced_mask[meta_idx];
        let min_k = u32::from(pm.card_min[meta_idx]);
        let allowed = pm.card_allowed_mask[meta_idx];
        let mut mask = forced;
        let mut bits = allowed & !mask;
        while mask.count_ones() < min_k && bits != 0 {
            let bit = bits.isolate_lowest_one();
            mask |= bit;
            bits &= bits - 1;
        }
        return mask & 0xFFFF;
    }
    0
}

fn hand_card_mask(snapshot: &StateSnapshot, mask: &ActionMask) -> u32 {
    if let Some(&forced) = mask.forced_hand_indices.first() {
        return 1u32 << forced;
    }
    if snapshot.hand.len() >= 2 {
        1u32 << 1
    } else {
        1
    }
}

#[test]
fn action_variants_and_legal_actions_match_unrepresentable_allowlist() {
    let allowed_unrepresentable = manifest_unrepresentable();
    let probes = all_action_variant_probes();
    let probe_unrepresentable: BTreeSet<String> = probes
        .iter()
        .filter(|action| pointer_action_type_for(action).is_none())
        .map(|action| action_variant_name(action).to_string())
        .collect();
    assert_eq!(
        probe_unrepresentable, allowed_unrepresentable,
        "exhaustive Action variant classification differs from manifest unrepresentable_actions"
    );
    // Every manifest variant must be backed by a real variant probe.
    let probe_names: BTreeSet<String> = probes
        .iter()
        .map(|action| action_variant_name(action).to_string())
        .collect();
    for name in &allowed_unrepresentable {
        assert!(
            probe_names.contains(name),
            "manifest unrepresentable action {name} has no probe variant"
        );
    }

    let mut observed_unrepresentable = BTreeSet::new();
    for (state_name, game) in corpus() {
        let snapshot = extract_snapshot(&game);
        let legal = game.legal_actions();
        let pm = extract_pointer_mask(&game);
        let (want_mask, want_entities) = expected_pointer_masks(&snapshot, &legal);
        assert_eq!(
            pm.action_type_mask, want_mask,
            "{state_name}: pointer action_type_mask differs from legal actions"
        );
        assert_eq!(
            pm.entity_mask, want_entities,
            "{state_name}: pointer entity_mask differs from legal actions"
        );
        for action in &legal {
            if pointer_action_type_for(action).is_some() {
                let at = pointer_action_type_for(action).expect("representable");
                assert!(
                    pm.allows_action_type(at),
                    "{state_name}: representable legal action {action:?} missing pointer type {at}"
                );
            } else {
                let name = action_variant_name(action);
                assert!(
                    allowed_unrepresentable.contains(name),
                    "{state_name}: unrepresentable legal action {name} not in manifest"
                );
                observed_unrepresentable.insert(name.to_string());
            }
        }
    }
    assert_eq!(
        observed_unrepresentable, allowed_unrepresentable,
        "every allowlisted unrepresentable action must be legal in the representative corpus"
    );
}

#[test]
fn legal_pointer_combinations_resolve_and_step_with_fidelity() {
    let policy = Policy;
    let mut covered_types = BTreeSet::new();
    for (state_name, game) in corpus() {
        let snapshot = extract_snapshot(&game);
        let mask = extract_action_mask(&game);
        let pm = extract_pointer_mask(&game);
        let shop_items = snapshot.shop_items.len();
        let shop_vouchers = snapshot.shop_vouchers.len();

        // Card-target metadata invariants: forced subset allowed, cardinality legal, within hand.
        let hand_bits = if snapshot.hand.is_empty() {
            0
        } else {
            (1u32 << snapshot.hand.len().min(16)) - 1
        };
        for meta_idx in 0..POINTER_NUM_CARD_ENTITIES {
            if pm.card_active[meta_idx] == 0 {
                assert_eq!(pm.card_min[meta_idx], 0);
                assert_eq!(pm.card_max[meta_idx], 0);
                assert_eq!(pm.card_allowed_mask[meta_idx], 0);
                assert_eq!(pm.card_forced_mask[meta_idx], 0);
                continue;
            }
            let allowed = pm.card_allowed_mask[meta_idx];
            let forced = pm.card_forced_mask[meta_idx];
            assert_eq!(
                allowed & !hand_bits,
                0,
                "{state_name}: allowed escapes hand bits"
            );
            assert_eq!(forced & !allowed, 0, "{state_name}: forced escapes allowed");
            assert!(
                pm.card_min[meta_idx] <= pm.card_max[meta_idx],
                "{state_name}: min>max card target"
            );
            assert!(
                forced.count_ones() <= u32::from(pm.card_max[meta_idx]),
                "{state_name}: forced count exceeds max"
            );
        }

        let zero_entity_types = [
            POINTER_ACT_SELECT_BLIND,
            POINTER_ACT_SKIP_BLIND,
            POINTER_ACT_CASH_OUT,
            POINTER_ACT_PLAY_SUBSET,
            POINTER_ACT_DISCARD_SUBSET,
            POINTER_ACT_REROLL_SHOP,
            POINTER_ACT_NEXT_ROUND,
            POINTER_ACT_SKIP_PACK,
            POINTER_ACT_REROLL_BOSS,
        ];
        let mut rerolls = 0usize;
        for at in 0..NUM_POINTER_ACTION_TYPES {
            if !pm.allows_action_type(at) {
                continue;
            }
            let bits = pm.entity_mask[at];
            let entities: Vec<usize> = if bits == 0 {
                assert!(
                    zero_entity_types.contains(&at),
                    "{state_name}: entity-bearing pointer type {at} has zero entities"
                );
                vec![0]
            } else {
                (0..POINTER_ENTITY_SEQ_LEN)
                    .filter(|&slot| bits & (1u64 << slot) != 0)
                    .collect()
            };
            for slot in entities {
                let card_mask = if at == POINTER_ACT_PLAY_SUBSET || at == POINTER_ACT_DISCARD_SUBSET
                {
                    hand_card_mask(&snapshot, &mask)
                } else {
                    0
                };
                let target_mask =
                    if at == POINTER_ACT_USE_CONSUMABLE || at == POINTER_ACT_PICK_PACK_ITEM {
                        legal_target_mask(&pm, slot)
                    } else {
                        0
                    };
                let resolution = resolve_pointer_action(
                    at,
                    slot,
                    card_mask,
                    target_mask,
                    game.gs.phase,
                    &snapshot,
                    &mask,
                    &pm,
                    &policy,
                    &mut rerolls,
                )
                .unwrap_or_else(|err| {
                    panic!("{state_name}: pointer at={at} slot={slot} resolution error: {err}")
                });
                assert_eq!(
                    resolution.op,
                    pointer_action_macro_op(at).expect("macro op"),
                    "{state_name}: op mismatch"
                );
                assert!(
                    !resolution.guard_overridden,
                    "{state_name}: unexpected reroll guard override at={at}"
                );

                let expected_action = match at {
                    POINTER_ACT_SELECT_BLIND => Action::SelectBlind,
                    POINTER_ACT_SKIP_BLIND => Action::SkipBlind,
                    POINTER_ACT_CASH_OUT => Action::CashOut,
                    POINTER_ACT_PLAY_SUBSET => Action::PlayHand(
                        decode_card_mask(card_mask, snapshot.hand.len()).expect("card mask"),
                    ),
                    POINTER_ACT_DISCARD_SUBSET => Action::Discard(
                        decode_card_mask(card_mask, snapshot.hand.len()).expect("card mask"),
                    ),
                    POINTER_ACT_BUY_SHOP_ITEM => Action::BuyCard(slot - POINTER_SHOP_TOKEN_START),
                    POINTER_ACT_BUY_AND_USE_SHOP_ITEM => {
                        let index = slot - POINTER_SHOP_TOKEN_START;
                        let targets = mask
                            .buy_and_use_choices
                            .iter()
                            .find(|choice| choice.index == index)
                            .and_then(|choice| choice.targets.clone());
                        Action::BuyAndUse { index, targets }
                    }
                    POINTER_ACT_BUY_VOUCHER => {
                        Action::RedeemVoucher(slot - POINTER_SHOP_TOKEN_START - shop_items)
                    }
                    POINTER_ACT_BUY_PACK => Action::OpenBooster(
                        slot - POINTER_SHOP_TOKEN_START - shop_items - shop_vouchers,
                    ),
                    POINTER_ACT_REROLL_SHOP => Action::Reroll,
                    POINTER_ACT_NEXT_ROUND => Action::NextRound,
                    POINTER_ACT_PICK_PACK_ITEM => {
                        let index = slot - POINTER_PACK_TOKEN_START;
                        let targets = pointer_card_entity_index(slot)
                            .filter(|&meta_idx| pm.card_active[meta_idx] == 1)
                            .map(|_| decode_target_mask(target_mask));
                        Action::PickPackCard { index, targets }
                    }
                    POINTER_ACT_SKIP_PACK => Action::SkipPack,
                    POINTER_ACT_SELL_JOKER => Action::SellCard {
                        area: AreaId::Jokers,
                        index: slot - POINTER_JOKER_TOKEN_START,
                    },
                    POINTER_ACT_SELL_CONSUMABLE => Action::SellCard {
                        area: AreaId::Consumables,
                        index: slot - POINTER_CONSUMABLE_TOKEN_START,
                    },
                    POINTER_ACT_USE_CONSUMABLE => {
                        let index = slot - POINTER_CONSUMABLE_TOKEN_START;
                        let targets = pointer_card_entity_index(slot)
                            .filter(|&meta_idx| pm.card_active[meta_idx] == 1)
                            .map(|_| decode_target_mask(target_mask));
                        Action::UseConsumable { index, targets }
                    }
                    POINTER_ACT_REROLL_BOSS => Action::RerollBoss,
                    other => panic!("unhandled pointer action type {other}"),
                };
                assert_eq!(
                    resolution.action, expected_action,
                    "{state_name}: pointer action fidelity mismatch at={at} slot={slot}"
                );

                let is_play_discard =
                    at == POINTER_ACT_PLAY_SUBSET || at == POINTER_ACT_DISCARD_SUBSET;
                if is_play_discard {
                    assert!(resolution.card_mask_attempt);
                    assert!(!resolution.card_mask_fallback);
                    let solver = if at == POINTER_ACT_PLAY_SUBSET {
                        Action::PlayHand(policy.play_indices(&snapshot, &mask, game.gs.phase))
                    } else {
                        Action::Discard(policy.discard_picks(&snapshot, &mask, game.gs.phase))
                    };
                    assert_eq!(resolution.fallback_action, Some(solver));
                } else {
                    assert!(!resolution.card_mask_attempt);
                    assert!(!resolution.card_mask_fallback);
                    assert_eq!(resolution.fallback_action, None);
                }

                match at {
                    POINTER_ACT_BUY_SHOP_ITEM | POINTER_ACT_BUY_AND_USE_SHOP_ITEM => {
                        assert_eq!(resolution.buy_index, Some(slot - POINTER_SHOP_TOKEN_START));
                    }
                    POINTER_ACT_BUY_VOUCHER => {
                        assert_eq!(
                            resolution.voucher_index,
                            Some(slot - POINTER_SHOP_TOKEN_START - shop_items)
                        );
                    }
                    POINTER_ACT_PICK_PACK_ITEM => {
                        assert_eq!(resolution.pack_index, Some(slot - POINTER_PACK_TOKEN_START));
                    }
                    POINTER_ACT_USE_CONSUMABLE => {
                        let index = slot - POINTER_CONSUMABLE_TOKEN_START;
                        assert_eq!(resolution.use_index, Some(index));
                        assert_eq!(
                            resolution.use_consumable_legal,
                            mask.usable_consumable_choices
                                .iter()
                                .any(|choice| choice.index == index)
                        );
                    }
                    POINTER_ACT_SELL_JOKER => {
                        assert_eq!(
                            resolution.sell_joker_index,
                            Some(slot - POINTER_JOKER_TOKEN_START)
                        );
                    }
                    _ => {}
                }

                let mut stepped = game.clone();
                stepped.step(&resolution.action).unwrap_or_else(|err| {
                    panic!(
                        "{state_name}: pointer at={at} slot={slot} action {:?} failed step: {err}",
                        resolution.action
                    )
                });
                assert_ne!(
                    extract_snapshot(&stepped),
                    snapshot,
                    "{state_name}: pointer at={at} slot={slot} action {:?} left state unchanged",
                    resolution.action
                );
                covered_types.insert(at);
            }
        }
    }
    let missing: Vec<usize> = (0..NUM_POINTER_ACTION_TYPES)
        .filter(|at| !covered_types.contains(at))
        .collect();
    assert!(
        missing.is_empty(),
        "representative corpus did not exercise pointer action types: {missing:?}"
    );
}

#[test]
fn f18_illegal_mask_selection_not_prevalidated() {
    assert_exception("F18", "mask_legality_not_enforced");
    let game = blind_select_state();
    let snapshot = extract_snapshot(&game);
    let mask = extract_action_mask(&game);
    let pm = extract_pointer_mask(&game);
    let policy = Policy;
    let mut rerolls = 0usize;

    // PointerMask does not allow USE_CONSUMABLE here, yet resolve returns Ok with index 255.
    let res = resolve_pointer_action(
        POINTER_ACT_USE_CONSUMABLE,
        0,
        0,
        0,
        game.gs.phase,
        &snapshot,
        &mask,
        &pm,
        &policy,
        &mut rerolls,
    )
    .expect("current contract: no mask legality validation");
    assert_eq!(
        res.action,
        Action::UseConsumable {
            index: 255,
            targets: None
        }
    );
    let mut stepped = game.clone();
    assert!(stepped.step(&res.action).is_err());

    // PlaySubset outside SelectingHand resolves to an empty PlayHand with an empty policy.
    let res = resolve_pointer_action(
        POINTER_ACT_PLAY_SUBSET,
        0,
        0,
        0,
        game.gs.phase,
        &snapshot,
        &mask,
        &pm,
        &policy,
        &mut rerolls,
    )
    .expect("current contract: no phase/mask validation");
    assert_eq!(res.action, Action::PlayHand(Vec::new()));
    assert!(stepped.step(&res.action).is_err());
}

#[test]
fn f19_malformed_target_mask_returns_err() {
    assert_exception("F19", "malformed_target_mask_returns_err");
    let game = selecting_hand_state();
    let snapshot = extract_snapshot(&game);
    let mask = extract_action_mask(&game);
    let pm = extract_pointer_mask(&game);
    let policy = Policy;
    let mut rerolls = 0usize;
    let strength_slot = POINTER_CONSUMABLE_TOKEN_START + 1;
    assert_eq!(pm.card_active[1], 1);
    let hand_len = snapshot.hand.len();
    assert!(hand_len < 16);

    // Cardinality below min (Strength min=1) and above max (Strength max=2).
    let err = expect_resolution_err(
        resolve_pointer_action(
            POINTER_ACT_USE_CONSUMABLE,
            strength_slot,
            0,
            0,
            game.gs.phase,
            &snapshot,
            &mask,
            &pm,
            &policy,
            &mut rerolls,
        ),
        "zero target mask must fail for Strength",
    );
    assert!(err.contains("outside 1..=2"), "unexpected Err: {err}");
    let err = expect_resolution_err(
        resolve_pointer_action(
            POINTER_ACT_USE_CONSUMABLE,
            strength_slot,
            0,
            0b111,
            game.gs.phase,
            &snapshot,
            &mask,
            &pm,
            &policy,
            &mut rerolls,
        ),
        "three target cards must fail for Strength",
    );
    assert!(err.contains("outside 1..=2"), "unexpected Err: {err}");

    // Out-of-allowed bit (bit 15 is outside an 8-card hand mask).
    let err = expect_resolution_err(
        resolve_pointer_action(
            POINTER_ACT_USE_CONSUMABLE,
            strength_slot,
            0,
            1 << 15,
            game.gs.phase,
            &snapshot,
            &mask,
            &pm,
            &policy,
            &mut rerolls,
        ),
        "target mask escaping allowed bits must fail",
    );
    assert!(
        err.contains("escapes allowed mask"),
        "unexpected Err: {err}"
    );

    // Cerulean Bell: omitting the forced card must fail, including it succeeds.
    let bell = selecting_hand_bell_state();
    let bell_snapshot = extract_snapshot(&bell);
    let bell_mask = extract_action_mask(&bell);
    let bell_pm = extract_pointer_mask(&bell);
    let forced = bell_mask.forced_hand_indices[0];
    assert_ne!(forced, 0);
    // Strength (max 2) allows non-forced bits too, so a non-forced selection triggers the
    // missing-forced-card check rather than the allowed-mask escape check.
    let bell_strength_slot = POINTER_CONSUMABLE_TOKEN_START;
    let bell_meta = pointer_card_entity_index(bell_strength_slot).expect("card entity");
    assert_eq!(bell_pm.card_active[bell_meta], 1);
    assert_eq!(bell_pm.card_forced_mask[bell_meta], 1 << forced);
    let omitted_mask = 1u32 << 0;
    let err = expect_resolution_err(
        resolve_pointer_action(
            POINTER_ACT_USE_CONSUMABLE,
            bell_strength_slot,
            0,
            omitted_mask,
            bell.gs.phase,
            &bell_snapshot,
            &bell_mask,
            &bell_pm,
            &policy,
            &mut rerolls,
        ),
        "omitting forced card must fail",
    );
    assert!(
        err.contains("omits forced card mask"),
        "unexpected Err: {err}"
    );
    let included = resolve_pointer_action(
        POINTER_ACT_USE_CONSUMABLE,
        bell_strength_slot,
        0,
        1 << forced,
        bell.gs.phase,
        &bell_snapshot,
        &bell_mask,
        &bell_pm,
        &policy,
        &mut rerolls,
    )
    .expect("including forced card in Strength must succeed");
    assert_eq!(
        included.action,
        Action::UseConsumable {
            index: 0,
            targets: Some(vec![forced])
        }
    );
}

#[test]
fn f20_play_discard_fallback_contract() {
    assert_exception("F20", "play_discard_fallback_semantics");
    let game = selecting_hand_state();
    let snapshot = extract_snapshot(&game);
    let mask = extract_action_mask(&game);
    let pm = extract_pointer_mask(&game);
    let policy = Policy;
    let mut rerolls = 0usize;
    let chosen = if snapshot.hand.len() > 1 { 1 } else { 0 };
    assert!(!mask.forced_hand_indices.contains(&chosen));
    let chosen_mask = 1u32 << chosen;

    let res = resolve_pointer_action(
        POINTER_ACT_PLAY_SUBSET,
        0,
        chosen_mask,
        0,
        game.gs.phase,
        &snapshot,
        &mask,
        &pm,
        &policy,
        &mut rerolls,
    )
    .expect("explicit play card mask");
    assert_eq!(res.action, Action::PlayHand(vec![chosen]));
    assert!(res.card_mask_attempt);
    assert!(!res.card_mask_fallback);
    assert_eq!(
        res.fallback_action,
        Some(Action::PlayHand(policy.play_indices(
            &snapshot,
            &mask,
            game.gs.phase
        )))
    );

    // Invalid non-zero mask (bit 31 out of range for 8-card hand) falls back to solver.
    let bad_mask = 1u32 << 31;
    assert!(decode_card_mask(bad_mask, snapshot.hand.len()).is_none());
    let res = resolve_pointer_action(
        POINTER_ACT_DISCARD_SUBSET,
        0,
        bad_mask,
        0,
        game.gs.phase,
        &snapshot,
        &mask,
        &pm,
        &policy,
        &mut rerolls,
    )
    .expect("invalid mask falls back");
    assert_eq!(
        res.action,
        Action::Discard(policy.discard_picks(&snapshot, &mask, game.gs.phase))
    );
    assert!(res.card_mask_attempt);
    assert!(res.card_mask_fallback);
    assert_eq!(res.fallback_action, None);

    // Zero mask uses solver without raising attempt/fallback flags.
    let res = resolve_pointer_action(
        POINTER_ACT_PLAY_SUBSET,
        0,
        0,
        0,
        game.gs.phase,
        &snapshot,
        &mask,
        &pm,
        &policy,
        &mut rerolls,
    )
    .expect("zero mask solver");
    assert_eq!(
        res.action,
        Action::PlayHand(policy.play_indices(&snapshot, &mask, game.gs.phase))
    );
    assert!(!res.card_mask_attempt);
    assert!(!res.card_mask_fallback);
    assert_eq!(res.fallback_action, None);
}

#[test]
fn f21_reroll_safety_cap_substitutes_next_round() {
    assert_exception("F21", "reroll_safety_cap_substitutes_next_round");
    let game = shop_state();
    let snapshot = extract_snapshot(&game);
    let mask = extract_action_mask(&game);
    let pm = extract_pointer_mask(&game);
    let policy = Policy;

    let mut rerolls = 64usize;
    let res = resolve_pointer_action(
        POINTER_ACT_REROLL_SHOP,
        0,
        0,
        0,
        game.gs.phase,
        &snapshot,
        &mask,
        &pm,
        &policy,
        &mut rerolls,
    )
    .expect("guard override resolution");
    assert_eq!(res.action, Action::NextRound);
    assert!(res.guard_overridden);
    assert_eq!(rerolls, 64);

    let mut rerolls = 63usize;
    let res = resolve_pointer_action(
        POINTER_ACT_REROLL_SHOP,
        0,
        0,
        0,
        game.gs.phase,
        &snapshot,
        &mask,
        &pm,
        &policy,
        &mut rerolls,
    )
    .expect("reroll before cap");
    assert_eq!(res.action, Action::Reroll);
    assert!(!res.guard_overridden);
    assert_eq!(rerolls, 64);
}

#[test]
fn f22_buy_and_use_targets_from_action_mask() {
    assert_exception(
        "F22",
        "buy_and_use_targets_from_action_mask_not_target_mask",
    );
    let game = shop_with_hand_state();
    let snapshot = extract_snapshot(&game);
    let mask = extract_action_mask(&game);
    let pm = extract_pointer_mask(&game);
    let policy = Policy;
    let choice = mask
        .buy_and_use_choices
        .iter()
        .find(|choice| choice.index == 1)
        .expect("BuyAndUse choice for shop Jupiter")
        .clone();
    assert_eq!(choice.targets, None);
    let slot = POINTER_SHOP_TOKEN_START + 1;
    let mut rerolls = 0usize;
    for target_mask in [0u32, 1, 0xFFFF] {
        let res = resolve_pointer_action(
            POINTER_ACT_BUY_AND_USE_SHOP_ITEM,
            slot,
            0,
            target_mask,
            game.gs.phase,
            &snapshot,
            &mask,
            &pm,
            &policy,
            &mut rerolls,
        )
        .expect("BuyAndUse resolution");
        assert_eq!(
            res.action,
            Action::BuyAndUse {
                index: 1,
                targets: None
            },
            "target_mask {target_mask:#x} must not override ActionMask targets"
        );
        let mut stepped = game.clone();
        stepped.step(&res.action).expect("BuyAndUse step");
    }

    // With an ActionMask carrying explicit targets (no hand-target BuyAndUse is legal in
    // vanilla Shop), the resolver still copies mask targets and ignores target_mask.
    let mut with_targets = mask.clone();
    with_targets.buy_and_use_choices = vec![balatro_core::TargetedActionChoice {
        index: 1,
        targets: Some(vec![0, 1]),
    }];
    for target_mask in [0u32, 1, 0xFFFF] {
        let res = resolve_pointer_action(
            POINTER_ACT_BUY_AND_USE_SHOP_ITEM,
            slot,
            0,
            target_mask,
            game.gs.phase,
            &snapshot,
            &with_targets,
            &pm,
            &policy,
            &mut rerolls,
        )
        .expect("BuyAndUse resolution with mask targets");
        assert_eq!(
            res.action,
            Action::BuyAndUse {
                index: 1,
                targets: Some(vec![0, 1])
            }
        );
        let mut stepped = game.clone();
        stepped
            .step(&res.action)
            .expect("BuyAndUse step with mask targets");
    }
}

#[test]
fn f24_shop_overflow_rust_pointer_contract() {
    assert_exception("F24", "shop_overflow_entity_cap_aligned");
    let game = overflow_state();
    let snapshot = extract_snapshot(&game);
    let mask = extract_action_mask(&game);
    let pm = extract_pointer_mask(&game);
    assert_eq!(snapshot.shop_items.len(), 10);
    assert_eq!(snapshot.shop_vouchers.len(), 1);
    assert_eq!(snapshot.shop_boosters.len(), 1);
    assert_eq!(mask.buyable_shop_indices, (0..10).collect::<Vec<_>>());
    assert_eq!(mask.buy_and_use_choices.len(), 1);
    assert_eq!(mask.buy_and_use_choices[0].index, 9);
    assert_eq!(mask.redeemable_voucher_indices, vec![0]);
    assert_eq!(mask.openable_booster_indices, vec![0]);

    // Entity-bearing pointer types without a representable token slot are omitted from the
    // pointer action mask (aligned with Python `_pointer_legal_masks`).
    let expected_action_types = (1 << POINTER_ACT_BUY_SHOP_ITEM)
        | (1 << POINTER_ACT_REROLL_SHOP)
        | (1 << POINTER_ACT_NEXT_ROUND);
    assert_eq!(pm.action_type_mask, expected_action_types);
    assert_eq!(pm.action_type_mask, 0x620);
    assert_eq!(
        pm.entity_mask[POINTER_ACT_BUY_SHOP_ITEM],
        ((1u64 << 8) - 1) << POINTER_SHOP_TOKEN_START
    );
    assert_eq!(pm.entity_mask[POINTER_ACT_BUY_AND_USE_SHOP_ITEM], 0);
    assert_eq!(pm.entity_mask[POINTER_ACT_BUY_VOUCHER], 0);
    assert_eq!(pm.entity_mask[POINTER_ACT_BUY_PACK], 0);

    // Overflowed offer classes expose neither action bit nor entity slot in Rust.
    assert!(!pm.allows_action_type(POINTER_ACT_BUY_AND_USE_SHOP_ITEM));
    assert!(!pm.allows_action_type(POINTER_ACT_BUY_VOUCHER));
    assert!(!pm.allows_action_type(POINTER_ACT_BUY_PACK));
    assert_eq!(pm.entity_mask[POINTER_ACT_BUY_SHOP_ITEM].count_ones(), 8);

    // Exact parity with the canonical legal-action mask builder.
    let legal = game.legal_actions();
    let (want_mask, want_entities) = expected_pointer_masks(&snapshot, &legal);
    assert_eq!(pm.action_type_mask, want_mask);
    assert_eq!(pm.entity_mask, want_entities);
}

#[test]
fn f25_card_target_mask_16bit_sorted_forced_rules() {
    assert_exception("F25", "card_target_mask_16bit_and_sorted_forced_rules");
    let mut game = selecting_hand_state();
    // Make hand card 1 carry an edition to verify Aura excludes it from allowed targets.
    game.gs.areas.hand_mut()[1].edition = Some(Edition::new(EditionKind::Foil));
    let snapshot = extract_snapshot(&game);
    let mask = extract_action_mask(&game);
    let pm = extract_pointer_mask(&game);
    let policy = Policy;
    let mut rerolls = 0usize;
    let hand_len = snapshot.hand.len();
    let all_hand = if hand_len == 0 {
        0
    } else {
        (1u32 << hand_len) - 1
    };

    // Consumables order: [c_pluto(no target), c_strength(1..=2), c_tower(1..=1), c_aura(1..=1)].
    assert_eq!(pm.card_active[0], 0); // Pluto takes no card target
    assert_eq!(pm.card_active[1], 1);
    assert_eq!((pm.card_min[1], pm.card_max[1]), (1, 2));
    assert_eq!(pm.card_allowed_mask[1], all_hand);
    assert_eq!(pm.card_active[2], 1);
    assert_eq!((pm.card_min[2], pm.card_max[2]), (1, 1));
    assert_eq!(pm.card_allowed_mask[2], all_hand);
    assert_eq!(pm.card_active[3], 1);
    assert_eq!((pm.card_min[3], pm.card_max[3]), (1, 1));
    let expected_aura = all_hand & !(1u32 << 1);
    assert_eq!(pm.card_allowed_mask[3], expected_aura);
    assert_eq!(pm.card_forced_mask[3], 0);

    // Strength target mask >16 bits is truncated to 16 bits; bits decode ascending.
    let slot = POINTER_CONSUMABLE_TOKEN_START + 1;
    let res = resolve_pointer_action(
        POINTER_ACT_USE_CONSUMABLE,
        slot,
        0,
        0x1_0003,
        game.gs.phase,
        &snapshot,
        &mask,
        &pm,
        &policy,
        &mut rerolls,
    )
    .expect("16-bit masked Strength targets");
    assert_eq!(
        res.action,
        Action::UseConsumable {
            index: 1,
            targets: Some(vec![0, 1])
        }
    );

    // Tower cardinality max=1 rejects 2-card mask.
    let tower_slot = POINTER_CONSUMABLE_TOKEN_START + 2;
    let err = expect_resolution_err(
        resolve_pointer_action(
            POINTER_ACT_USE_CONSUMABLE,
            tower_slot,
            0,
            0b11,
            game.gs.phase,
            &snapshot,
            &mask,
            &pm,
            &policy,
            &mut rerolls,
        ),
        "Tower max 1 target",
    );
    assert!(err.contains("outside 1..=1"), "unexpected Err: {err}");

    // Forced card inclusion decoded in ascending order in Cerulean Bell state.
    let bell = selecting_hand_bell_state();
    let bell_snapshot = extract_snapshot(&bell);
    let bell_mask = extract_action_mask(&bell);
    let bell_pm = extract_pointer_mask(&bell);
    let forced = bell_mask.forced_hand_indices[0];
    assert_ne!(forced, 0);
    let bell_strength_slot = POINTER_CONSUMABLE_TOKEN_START;
    let meta = pointer_card_entity_index(bell_strength_slot).expect("card entity");
    assert_eq!(bell_pm.card_active[meta], 1);
    assert_eq!(bell_pm.card_forced_mask[meta], 1 << forced);
    let target_mask = (1u32 << forced) | 1u32;
    let res = resolve_pointer_action(
        POINTER_ACT_USE_CONSUMABLE,
        bell_strength_slot,
        0,
        target_mask,
        bell.gs.phase,
        &bell_snapshot,
        &bell_mask,
        &bell_pm,
        &policy,
        &mut rerolls,
    )
    .expect("forced Strength targets");
    assert_eq!(
        res.action,
        Action::UseConsumable {
            index: 0,
            targets: Some(vec![0, forced])
        }
    );
}

#[test]
fn f26_caller_refusal_accounting_manifest_pinned() {
    assert_exception("F26", "caller_refusal_accounting_out_of_core_scope");
}

#[test]
fn pointer_manifest_explicit_exclude_closure() {
    let manifest = manifest();
    let rules = manifest["classification_rules"]
        .as_object()
        .expect("classification_rules");
    assert!(rules.contains_key("intentional_omit"));
    assert!(!rules.contains_key("known_gap_p2"));
    let unrepresentable = manifest["unrepresentable_actions"]
        .as_array()
        .expect("unrepresentable_actions");
    assert!(!unrepresentable.is_empty());
    for entry in unrepresentable {
        assert_eq!(entry["f_tag"].as_str(), Some("F23"));
        assert_eq!(entry["status"].as_str(), Some("intentional_omit"));
        assert!(
            entry["rationale"]
                .as_str()
                .is_some_and(|s| !s.trim().is_empty()),
            "F23 rationale required"
        );
    }
    let exceptions = manifest["resolution_exceptions"]
        .as_array()
        .expect("resolution_exceptions");
    for entry in exceptions {
        let tag = entry["f_tag"].as_str().expect("f_tag");
        let status = entry["status"].as_str().expect("status");
        assert!(
            entry["rationale"]
                .as_str()
                .is_some_and(|s| !s.trim().is_empty()),
            "{tag}: rationale required"
        );
        assert!(
            matches!(
                tag,
                "F18" | "F19" | "F20" | "F21" | "F22" | "F24" | "F25" | "F26"
            ),
            "unexpected exception tag {tag}"
        );
        assert_eq!(status, "intentional_omit", "{tag}");
    }
}
