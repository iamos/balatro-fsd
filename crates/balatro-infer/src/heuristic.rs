//! Legacy heuristic strategy (`legacy-heuristic` feature; excluded from `_native` default builds).

use balatro_core::action_map::MAX_SHOP_REROLLS_SAFETY_BOUND;
use balatro_core::{
    ActionDecision, ActionMask, ActionProposal, OperationMode, PhaseKind, SCHEMA_VERSION,
    ShopItemView, StateSnapshot, TargetedActionChoice,
};
use balatro_solver::{CombatSolution, solve_from_snapshot};
use serde_json::{Value, json};

use crate::action_helpers::{choose_discard_indices, choose_pack_card_targets};
use crate::{GuardContext, StrategyPolicy};

#[derive(Default)]
pub struct HeuristicStrategy;

fn is_xmult_joker(name: &str) -> bool {
    matches!(
        name,
        "Blueprint"
            | "Brainstorm"
            | "Cavendish"
            | "Hologram"
            | "Constellation"
            | "Card Sharp"
            | "Driver's License"
            | "Steel Joker"
            | "Blackboard"
            | "Ramen"
            | "Throwback"
            | "Lucky Cat"
            | "Vampire"
            | "Campfire"
            | "Canio"
            | "Triboulet"
            | "Yorick"
            | "The Duo"
            | "The Trio"
            | "The Family"
            | "The Order"
            | "The Tribe"
            | "Acrobat"
            | "Baseball Card"
            | "Baron"
            | "Glass Joker"
            | "Seeing Double"
            | "Photograph"
            | "Hanging Chad"
            | "Stuntman"
            | "Wee Joker"
    )
}

#[allow(clippy::too_many_arguments)]
fn joker_priority(
    name: &str,
    edition: Option<&str>,
    rental: bool,
    perishable: bool,
    debuffed: bool,
    ante: u32,
    has_xmult: bool,
    existing_jokers: usize,
) -> i32 {
    let mut score = if matches!(
        name,
        "Blueprint" | "Brainstorm" | "Cavendish" | "Triboulet" | "Yorick" | "Canio"
    ) {
        120
    } else if is_xmult_joker(name) {
        100
    } else if matches!(
        name,
        "Gros Michel"
            | "Ride the Bus"
            | "Green Joker"
            | "Supernova"
            | "Spare Trousers"
            | "Red Card"
            | "Swashbuckler"
            | "Abstract Joker"
            | "Fortune Teller"
            | "Flash Card"
            | "Erosion"
            | "Bootstraps"
            | "Fibonacci"
            | "Half Joker"
            | "Mystic Summit"
            | "Raised Fist"
            | "Popcorn"
            | "Smiley Face"
            | "Even Steven"
            | "Odd Todd"
            | "Scholar"
            | "Shoot the Moon"
            | "Walkie Talkie"
            | "Misprint"
            | "Joker"
            | "Droll Joker"
            | "Sly Joker"
            | "Jolly Joker"
            | "Zany Joker"
            | "Mad Joker"
            | "Crazy Joker"
            | "Crafty Joker"
            | "Wily Joker"
            | "Clever Joker"
            | "Devious Joker"
    ) {
        75
    } else if matches!(
        name,
        "Blue Joker"
            | "Runner"
            | "Square Joker"
            | "Bull"
            | "Castle"
            | "Ice Cream"
            | "Banner"
            | "Scary Face"
            | "Arrowhead"
            | "Onyx Agate"
            | "Bloodstone"
            | "Rough Gem"
            | "Hiker"
            | "Golden Joker"
            | "Rocket"
            | "To the Moon"
            | "Cloud 9"
            | "Mail-In Rebate"
            | "Egg"
            | "Gift Card"
            | "Satellite"
            | "Delayed Gratification"
            | "Business Card"
            | "Chaos the Clown"
    ) {
        60
    } else {
        30
    };

    if is_xmult_joker(name) && !has_xmult && existing_jokers >= 2 {
        score += 35;
    }
    if ante >= 4 && matches!(name, "Popcorn" | "Ice Cream" | "Ramen" | "Egg") {
        score -= 15;
    }
    if matches!(name, "Ceremonial Dagger" | "Madness") {
        score -= 50;
    }

    match edition {
        Some("negative") => score += 60,
        Some("polychrome") => score += 45,
        Some("holo") => score += 25,
        Some("foil") => score += 15,
        _ => {}
    }

    if debuffed {
        score -= 80;
    }
    if rental {
        score -= 35;
    }
    if perishable {
        score -= 20;
    }
    score
}

fn shop_joker_priority(item: &ShopItemView, snapshot: &StateSnapshot) -> i32 {
    let has_xmult = snapshot.jokers.iter().any(|j| is_xmult_joker(&j.name));
    joker_priority(
        &item.name,
        item.edition.as_deref(),
        false,
        false,
        false,
        snapshot.ante,
        has_xmult,
        snapshot.jokers.len(),
    )
}

fn is_high_value_voucher(name: &str) -> bool {
    matches!(
        name,
        "Grabber"
            | "Nacho Tong"
            | "Wasteful"
            | "Recyclomancy"
            | "Paint Brush"
            | "Palette"
            | "Seed Money"
            | "Money Tree"
            | "Overstock"
            | "Overstock Plus"
            | "Clearance Sale"
            | "Liquidation"
            | "Hone"
            | "Glow Up"
            | "Crystal Ball"
            | "Telescope"
            | "Observatory"
            | "Director's Cut"
            | "Retcon"
            | "Blank"
            | "Antimatter"
    )
}

fn is_priority_voucher(name: &str) -> bool {
    matches!(name, "Grabber" | "Paint Brush" | "Overstock" | "Antimatter")
}

fn is_beneficial_consumable(name: &str, set: &str, snapshot: &StateSnapshot) -> bool {
    if set == "Planet" {
        return true;
    }
    match name {
        "The Hermit"
        | "Temperance"
        | "The Wheel of Fortune"
        | "The Emperor"
        | "The High Priestess"
        | "The Fool" => true,
        "Judgement" => snapshot.jokers.len() < snapshot.joker_limit,
        _ => false,
    }
}

fn beneficial_consumable_choice<'a>(
    snapshot: &'a StateSnapshot,
    mask: &'a ActionMask,
) -> Option<(&'a TargetedActionChoice, &'a str)> {
    for choice in &mask.usable_consumable_choices {
        if let Some(c) = snapshot.consumables.get(choice.index)
            && is_beneficial_consumable(&c.name, &c.set, snapshot)
        {
            return Some((choice, c.name.as_ref()));
        }
    }
    None
}
impl StrategyPolicy for HeuristicStrategy {
    fn name(&self) -> &'static str {
        "heuristic-v3"
    }

    fn decide(
        &self,
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        combat: Option<&CombatSolution>,
        guard: &GuardContext,
    ) -> ActionDecision {
        let mut proposals = Vec::new();
        let mut expected_score = None;

        let (chosen, source) = match snapshot.phase {
            PhaseKind::BlindSelect => {
                if let Some((choice, name)) = beneficial_consumable_choice(snapshot, mask) {
                    let act = match &choice.targets {
                        Some(t) => json!(["UseConsumable", choice.index, t]),
                        None => json!(["UseConsumable", choice.index, Value::Null]),
                    };
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 1.5,
                        prob: 0.95,
                        label: format!("Use consumable: {name}"),
                    });
                    (Some(act), "heuristic-consumable")
                } else {
                    proposals.push(ActionProposal {
                        action: json!(["SelectBlind"]),
                        score: 1.0,
                        prob: 0.95,
                        label: "Enter blind".to_string(),
                    });
                    if mask.can_skip_blind {
                        proposals.push(ActionProposal {
                            action: json!(["SkipBlind"]),
                            score: 0.1,
                            prob: 0.05,
                            label: "Skip blind".to_string(),
                        });
                    }
                    (Some(json!(["SelectBlind"])), "heuristic-blind")
                }
            }
            PhaseKind::RoundEval => {
                if let Some((choice, name)) = beneficial_consumable_choice(snapshot, mask) {
                    let act = match &choice.targets {
                        Some(t) => json!(["UseConsumable", choice.index, t]),
                        None => json!(["UseConsumable", choice.index, Value::Null]),
                    };
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 1.5,
                        prob: 0.95,
                        label: format!("Use consumable: {name}"),
                    });
                    (Some(act), "heuristic-consumable")
                } else {
                    proposals.push(ActionProposal {
                        action: json!(["CashOut"]),
                        score: 1.0,
                        prob: 1.0,
                        label: "Cash out round rewards".to_string(),
                    });
                    (Some(json!(["CashOut"])), "heuristic-round-eval")
                }
            }
            PhaseKind::SelectingHand => {
                let owned_sol;
                let sol_opt = match combat {
                    Some(s) => Some(s),
                    None => {
                        owned_sol = solve_from_snapshot(snapshot);
                        owned_sol.as_ref()
                    }
                };

                if let Some(sol) = sol_opt {
                    expected_score = Some(sol.expected_score);
                    if let Some(&swap_idx) = sol.joker_swaps.first()
                        && guard.swaps_this_hand < 4
                    {
                        let act = json!(["SwapJokersRight", swap_idx]);
                        proposals.push(ActionProposal {
                            action: act.clone(),
                            score: sol.expected_score,
                            prob: 0.99,
                            label: format!(
                                "Optimize joker order (target {:.0} chips)",
                                sol.expected_score
                            ),
                        });
                        (Some(act), "balatro-solver")
                    } else {
                        let remaining = (snapshot.blind_chips - snapshot.chips).max(0.0);
                        let discard_ids = if mask.can_discard
                            && snapshot.discards_left > 0
                            && snapshot.hands_left > 1
                            && !sol.clears_blind
                            && remaining > 0.0
                        {
                            choose_discard_indices(
                                snapshot,
                                &sol.play_indices,
                                remaining,
                                sol.expected_score,
                                Some(sol),
                            )
                        } else {
                            Vec::new()
                        };

                        if !discard_ids.is_empty() {
                            let act = json!(["Discard", discard_ids]);
                            proposals.push(ActionProposal {
                                action: act.clone(),
                                score: sol.expected_score,
                                prob: 0.70,
                                label: format!(
                                    "Discard {} cards (best hand {:.0}/{:.0})",
                                    act[1].as_array().map_or(0, Vec::len),
                                    sol.expected_score,
                                    remaining
                                ),
                            });
                            proposals.push(ActionProposal {
                                action: json!(["PlayHand", sol.play_indices]),
                                score: sol.expected_score,
                                prob: 0.30,
                                label: format!(
                                    "{} ({:.0} chips)",
                                    sol.hand_type, sol.expected_score
                                ),
                            });
                            (Some(act), "heuristic-discard")
                        } else {
                            let max_s = sol
                                .top_hands
                                .iter()
                                .map(|(_, s, _)| *s)
                                .fold(1.0_f64, f64::max);
                            let sum_s: f64 = sol
                                .top_hands
                                .iter()
                                .map(|(_, s, _)| (s / max_s).max(0.05))
                                .sum::<f64>()
                                .max(1e-6);
                            for (idx, score, hand_name) in &sol.top_hands {
                                proposals.push(ActionProposal {
                                    action: json!(["PlayHand", idx]),
                                    score: *score,
                                    prob: ((score / max_s).max(0.05)) / sum_s,
                                    label: format!("{} ({:.0} chips)", hand_name, score),
                                });
                            }
                            let act = json!(["PlayHand", sol.play_indices]);
                            (Some(act), "balatro-solver")
                        }
                    }
                } else if mask.can_play_hand && !snapshot.hand.is_empty() {
                    let act = json!(["PlayHand", [0]]);
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 0.0,
                        prob: 1.0,
                        label: "Fallback play first card".to_string(),
                    });
                    (Some(act), "heuristic-fallback")
                } else {
                    (None, "heuristic-none")
                }
            }
            PhaseKind::Shop => {
                let interest_cap = snapshot.interest_cap.clamp(0, 25);
                let interest_floor = if snapshot.ante <= 1 {
                    0
                } else if snapshot.jokers.len() < 3 {
                    10.min(interest_cap)
                } else {
                    interest_cap
                };
                let has_xmult = snapshot.jokers.iter().any(|j| is_xmult_joker(&j.name));
                let mut chosen_action: Option<Value> = None;

                // 1. Use any beneficial held consumable immediately.
                if let Some((choice, name)) = beneficial_consumable_choice(snapshot, mask) {
                    let act = match &choice.targets {
                        Some(t) => json!(["UseConsumable", choice.index, t]),
                        None => json!(["UseConsumable", choice.index, Value::Null]),
                    };
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 90.0,
                        prob: 0.92,
                        label: format!("Use consumable: {name}"),
                    });
                    chosen_action = Some(act);
                }

                // 2. Buy best Joker if slot available (or Negative edition); Tier-S xMult may dip to $10.
                if chosen_action.is_none() {
                    let mut best_joker: Option<(usize, i32, &ShopItemView)> = None;
                    for &idx in &mask.buyable_shop_indices {
                        if let Some(item) = snapshot.shop_items.get(idx)
                            && item.set == "Joker"
                        {
                            let prio = shop_joker_priority(item, snapshot);
                            let min_keep = if prio >= 100 || is_xmult_joker(&item.name) {
                                10.min(interest_floor)
                            } else {
                                interest_floor
                            };
                            if (snapshot.dollars - item.cost) >= min_keep
                                && (prio > 0 || snapshot.jokers.is_empty())
                                && best_joker.is_none_or(|(_, bp, _)| prio > bp)
                            {
                                best_joker = Some((idx, prio, item));
                            }
                        }
                    }
                    if let Some((idx, prio, item)) = best_joker {
                        let act = json!(["BuyCard", idx]);
                        proposals.push(ActionProposal {
                            action: act.clone(),
                            score: f64::from(prio),
                            prob: 0.88,
                            label: format!("Buy Joker: {} (${})", item.name, item.cost),
                        });
                        chosen_action = Some(act);
                    }
                }

                // 3. Upgrade-Sell (up to 2/shop): sell weaker joker if shop offers stronger upgrade or xMult.
                if chosen_action.is_none()
                    && snapshot.jokers.len() >= snapshot.joker_limit
                    && guard.sells_this_shop < 2
                    && !mask.sellable_joker_indices.is_empty()
                {
                    let weakest = mask
                        .sellable_joker_indices
                        .iter()
                        .filter_map(|&idx| {
                            snapshot.jokers.get(idx).map(|j| {
                                let prio = joker_priority(
                                    &j.name,
                                    j.edition.as_deref(),
                                    j.rental,
                                    j.perishable,
                                    j.debuffed,
                                    snapshot.ante,
                                    has_xmult,
                                    snapshot.jokers.len(),
                                );
                                (idx, prio, j)
                            })
                        })
                        .min_by_key(|(_, prio, _)| *prio);

                    if let Some((weak_idx, weak_prio, weak_joker)) = weakest {
                        let upgrade_exists = snapshot.shop_items.iter().any(|item| {
                            if item.set != "Joker" {
                                return false;
                            }
                            let shop_prio = shop_joker_priority(item, snapshot);
                            let is_needed_xmult = !has_xmult
                                && is_xmult_joker(&item.name)
                                && !is_xmult_joker(&weak_joker.name);
                            let min_keep = if is_needed_xmult || shop_prio >= 100 {
                                10.min(interest_floor)
                            } else {
                                interest_floor
                            };
                            (snapshot.dollars + weak_joker.sell_cost - item.cost) >= min_keep
                                && (shop_prio >= weak_prio + 20 || is_needed_xmult)
                        });
                        if upgrade_exists {
                            let act = json!(["SellCard", "jokers", weak_idx]);
                            proposals.push(ActionProposal {
                                action: act.clone(),
                                score: 70.0,
                                prob: 0.80,
                                label: format!(
                                    "Sell {} (+${}) for stronger shop Joker",
                                    weak_joker.name, weak_joker.sell_cost
                                ),
                            });
                            chosen_action = Some(act);
                        }
                    }
                }

                // 4. BuyAndUse Planet (prioritizing core hands) or economic/helpful Tarot.
                if chosen_action.is_none() {
                    for choice in &mask.buy_and_use_choices {
                        if let Some(item) = snapshot.shop_items.get(choice.index)
                            && is_beneficial_consumable(&item.name, &item.set, snapshot)
                        {
                            let min_keep = if snapshot.ante <= 3 && item.set == "Planet" {
                                10.min(interest_floor)
                            } else if snapshot.ante <= 2
                                && item.cost <= 4
                                && (item.set == "Planet" || item.name == "The Hermit")
                            {
                                0
                            } else {
                                interest_floor
                            };
                            if (snapshot.dollars - item.cost) >= min_keep {
                                let act = match &choice.targets {
                                    Some(t) => json!(["BuyAndUse", choice.index, t]),
                                    None => json!(["BuyAndUse", choice.index, Value::Null]),
                                };
                                proposals.push(ActionProposal {
                                    action: act.clone(),
                                    score: 55.0,
                                    prob: 0.82,
                                    label: format!("Buy & Use {}: (${})", item.name, item.cost),
                                });
                                chosen_action = Some(act);
                                break;
                            }
                        }
                    }
                }

                // 5. Redeem high-value Voucher when affordable.
                if chosen_action.is_none() {
                    for &idx in &mask.redeemable_voucher_indices {
                        if let Some(v) = snapshot.shop_vouchers.get(idx)
                            && is_high_value_voucher(&v.name)
                        {
                            let min_keep = if is_priority_voucher(&v.name) {
                                0.max(interest_floor - 10)
                            } else {
                                interest_floor
                            };
                            if (snapshot.dollars - v.cost) >= min_keep {
                                let act = json!(["RedeemVoucher", idx]);
                                proposals.push(ActionProposal {
                                    action: act.clone(),
                                    score: 65.0,
                                    prob: 0.85,
                                    label: format!("Redeem Voucher: {} (${})", v.name, v.cost),
                                });
                                chosen_action = Some(act);
                                break;
                            }
                        }
                    }
                }

                // 6. Open Buffoon / Celestial / Arcana booster pack if affordable.
                if chosen_action.is_none() {
                    for &idx in &mask.openable_booster_indices {
                        if let Some(pack) = snapshot.shop_boosters.get(idx) {
                            let is_buffoon = pack.name.contains("Buffoon")
                                && snapshot.jokers.len() < snapshot.joker_limit;
                            let is_celestial_or_arcana =
                                pack.name.contains("Celestial") || pack.name.contains("Arcana");
                            if !is_buffoon && !is_celestial_or_arcana {
                                continue;
                            }
                            let min_keep =
                                if is_buffoon && snapshot.ante <= 2 && snapshot.jokers.len() < 3 {
                                    5.min(interest_floor)
                                } else if is_buffoon {
                                    interest_floor
                                } else {
                                    interest_cap
                                };
                            if (snapshot.dollars - pack.cost) >= min_keep {
                                let act = json!(["OpenBooster", idx]);
                                proposals.push(ActionProposal {
                                    action: act.clone(),
                                    score: 40.0,
                                    prob: 0.72,
                                    label: format!("Open Pack: {} (${})", pack.name, pack.cost),
                                });
                                chosen_action = Some(act);
                                break;
                            }
                        }
                    }
                }

                // 7. Controlled reroll (max 3 per shop) when rich and seeking jokers/xMult.
                if chosen_action.is_none()
                    && mask.can_reroll
                    && guard.rerolls_this_shop < MAX_SHOP_REROLLS_SAFETY_BOUND
                    && (snapshot.jokers.len() < snapshot.joker_limit
                        || (snapshot.ante >= 3 && !has_xmult))
                    && (snapshot.dollars - snapshot.reroll_cost) >= 30
                {
                    let act = json!(["Reroll"]);
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 20.0,
                        prob: 0.60,
                        label: format!("Reroll shop (${})", snapshot.reroll_cost),
                    });
                    chosen_action = Some(act);
                }

                // 8. Leave shop.
                if chosen_action.is_none() {
                    let act = json!(["NextRound"]);
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 10.0,
                        prob: 0.90,
                        label: "Leave shop for next blind".to_string(),
                    });
                    chosen_action = Some(act);
                } else {
                    proposals.push(ActionProposal {
                        action: json!(["NextRound"]),
                        score: 5.0,
                        prob: 0.15,
                        label: "Leave shop".to_string(),
                    });
                }

                (chosen_action, "heuristic-shop")
            }
            PhaseKind::PackOpening => {
                let best_choice = mask.pickable_pack_choices.iter().max_by_key(|c| {
                    snapshot.pack_cards.get(c.index).map_or(0, |item| {
                        if item.set == "Joker" {
                            50 + shop_joker_priority(item, snapshot)
                        } else if item.set == "Planet" {
                            45
                        } else if item.set == "Spectral" {
                            30
                        } else if item.set == "Tarot" {
                            25
                        } else {
                            10
                        }
                    })
                });

                if let Some(choice) = best_choice {
                    let act = match &choice.targets {
                        Some(_) => match choose_pack_card_targets(snapshot, mask, choice.index) {
                            Some(t) => json!(["PickPackCard", choice.index, t]),
                            None => json!(["PickPackCard", choice.index, Value::Null]),
                        },
                        None => json!(["PickPackCard", choice.index, Value::Null]),
                    };
                    let item_name = snapshot
                        .pack_cards
                        .get(choice.index)
                        .map_or("card", |c| c.name.as_ref());
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 1.0,
                        prob: 0.90,
                        label: format!("Pick {item_name}"),
                    });
                    (Some(act), "heuristic-pack")
                } else if mask.can_skip_pack {
                    let act = json!(["SkipPack"]);
                    proposals.push(ActionProposal {
                        action: act.clone(),
                        score: 0.5,
                        prob: 1.0,
                        label: "Skip booster pack".to_string(),
                    });
                    (Some(act), "heuristic-pack")
                } else {
                    (None, "heuristic-pack-empty")
                }
            }
            PhaseKind::GameOver => (None, "game-over"),
        };

        ActionDecision {
            schema_version: SCHEMA_VERSION.to_string(),
            mode: OperationMode::Fsd,
            should_execute: false,
            action: chosen,
            proposals,
            expected_score,
            p_win: None,
            latency_ms: 0.0,
            source: source.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action_helpers::choose_hand_targets;
    use std::borrow::Cow;

    fn card(index: usize, base_chips: f64) -> balatro_core::CardView {
        balatro_core::CardView {
            index,
            sort_id: index as u32,
            rank: Some(Cow::Borrowed("Ace")),
            suit: Some(Cow::Borrowed("Spades")),
            enhancement: None,
            edition: None,
            seal: None,
            debuffed: false,
            forced_selection: false,
            base_chips,
        }
    }

    #[test]
    fn choose_hand_targets_ignores_out_of_range_forced_hand_index() {
        let snapshot = StateSnapshot {
            hand: vec![card(0, 10.0), card(1, 30.0), card(2, 20.0)],
            ..StateSnapshot::default()
        };
        let mask = ActionMask {
            forced_hand_indices: vec![99, usize::MAX],
            ..ActionMask::default()
        };
        let targets = choose_hand_targets(&snapshot, &mask, "c_death", "Death", &[0, 1]);
        assert_eq!(targets, vec![0, 1]);
        assert!(targets.iter().all(|&i| i < snapshot.hand.len()));
    }
}
