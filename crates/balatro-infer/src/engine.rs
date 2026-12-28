//! `DecisionEngine` wrapper applying `UXGuard` and phase-aware legal fallback.

use std::time::Instant;

use balatro_core::action_map::MAX_SHOP_REROLLS_SAFETY_BOUND;
use balatro_core::{ActionDecision, ActionMask, OperationMode, PhaseKind, StateSnapshot};
use serde_json::{Value, json};

#[cfg(feature = "legacy-heuristic")]
use crate::HeuristicStrategy;
use crate::{DecideRequest, GuardContext, StrategyPolicy, choose_pack_card_targets};

/// Deterministic safety guard + OperationMode authority gate.
pub struct DecisionEngine {
    policy: Box<dyn StrategyPolicy>,
    guard: GuardContext,
}

impl DecisionEngine {
    pub fn new(policy: Box<dyn StrategyPolicy>) -> Self {
        Self {
            policy,
            guard: GuardContext::default(),
        }
    }

    #[cfg(feature = "legacy-heuristic")]
    pub fn heuristic() -> Self {
        Self::new(Box::new(HeuristicStrategy))
    }

    pub fn decide_request(&mut self, req: &DecideRequest) -> ActionDecision {
        let t0 = Instant::now();
        self.guard.on_phase(req.snapshot.phase, req.snapshot.round);

        let mut decision =
            self.policy
                .decide(&req.snapshot, &req.mask, req.combat.as_ref(), &self.guard);

        decision.action = self.ux_guard(&req.snapshot, &req.mask, decision.action);
        if let Some(ref act) = decision.action {
            self.guard.record_action(act);
        }

        decision.mode = req.mode;
        decision.should_execute = match req.mode {
            OperationMode::Advisor => false,
            OperationMode::Autopilot => {
                req.snapshot.phase == PhaseKind::SelectingHand
                    && decision
                        .action
                        .as_ref()
                        .and_then(|a| a.get(0))
                        .and_then(Value::as_str)
                        .is_some_and(|op| {
                            matches!(
                                op,
                                "PlayHand" | "Discard" | "SwapJokersRight" | "SwapJokersLeft"
                            )
                        })
            }
            OperationMode::Fsd => decision.action.is_some(),
        };
        decision.latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        decision
    }

    fn ux_guard(
        &self,
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        proposed: Option<Value>,
    ) -> Option<Value> {
        let Some(act) = proposed else {
            return fallback_legal_action(snapshot, mask);
        };
        let op = act.get(0).and_then(Value::as_str);
        match (snapshot.phase, op) {
            (PhaseKind::SelectingHand, Some("PlayHand")) => {
                let valid = act.get(1).and_then(Value::as_array).is_some_and(|arr| {
                    !arr.is_empty()
                        && arr.len() <= 5
                        && mask
                            .forced_hand_indices
                            .iter()
                            .all(|f| arr.iter().any(|v| v.as_u64() == Some(*f as u64)))
                });
                if valid && mask.can_play_hand {
                    Some(act)
                } else {
                    fallback_legal_action(snapshot, mask)
                }
            }
            (PhaseKind::SelectingHand, Some("Discard")) => {
                let valid = act.get(1).and_then(Value::as_array).is_some_and(|arr| {
                    !arr.is_empty()
                        && arr.len() <= 5
                        && mask
                            .forced_hand_indices
                            .iter()
                            .all(|f| arr.iter().any(|v| v.as_u64() == Some(*f as u64)))
                });
                if valid && mask.can_discard {
                    Some(act)
                } else {
                    fallback_legal_action(snapshot, mask)
                }
            }
            (PhaseKind::SelectingHand, Some("SwapJokersRight")) => {
                if self.guard.swaps_this_hand < 4 {
                    Some(act)
                } else {
                    fallback_legal_action(snapshot, mask)
                }
            }
            (PhaseKind::Shop, Some("Reroll")) => {
                if self.guard.rerolls_this_shop < MAX_SHOP_REROLLS_SAFETY_BOUND && mask.can_reroll {
                    Some(act)
                } else {
                    Some(json!(["NextRound"]))
                }
            }
            (PhaseKind::Shop, Some("SellCard")) => {
                let idx = act.get(2).and_then(Value::as_u64).map(|v| v as usize);
                let area = act.get(1).and_then(Value::as_str);
                if self.guard.sells_this_shop < 2
                    && area == Some("jokers")
                    && idx.is_some_and(|i| mask.sellable_joker_indices.contains(&i))
                {
                    Some(act)
                } else {
                    fallback_legal_action(snapshot, mask)
                }
            }
            (PhaseKind::Shop, Some("BuyCard")) => {
                let idx = act.get(1).and_then(Value::as_u64).map(|v| v as usize);
                if idx.is_some_and(|i| mask.buyable_shop_indices.contains(&i)) {
                    Some(act)
                } else {
                    fallback_legal_action(snapshot, mask)
                }
            }
            (PhaseKind::Shop, Some("BuyAndUse")) => {
                let idx = act.get(1).and_then(Value::as_u64).map(|v| v as usize);
                if idx.is_some_and(|i| mask.buy_and_use_choices.iter().any(|c| c.index == i)) {
                    Some(act)
                } else {
                    fallback_legal_action(snapshot, mask)
                }
            }
            (PhaseKind::Shop, Some("RedeemVoucher")) => {
                let idx = act.get(1).and_then(Value::as_u64).map(|v| v as usize);
                if idx.is_some_and(|i| mask.redeemable_voucher_indices.contains(&i)) {
                    Some(act)
                } else {
                    fallback_legal_action(snapshot, mask)
                }
            }
            (PhaseKind::Shop, Some("OpenBooster")) => {
                let idx = act.get(1).and_then(Value::as_u64).map(|v| v as usize);
                if idx.is_some_and(|i| mask.openable_booster_indices.contains(&i)) {
                    Some(act)
                } else {
                    fallback_legal_action(snapshot, mask)
                }
            }
            (_, Some("UseConsumable")) => {
                let idx = act.get(1).and_then(Value::as_u64).map(|v| v as usize);
                if idx.is_some_and(|i| mask.usable_consumable_indices.contains(&i)) {
                    Some(act)
                } else {
                    fallback_legal_action(snapshot, mask)
                }
            }
            (PhaseKind::PackOpening, Some("PickPackCard")) => {
                let idx = act.get(1).and_then(Value::as_u64).map(|v| v as usize);
                if idx.is_some_and(|i| mask.pickable_pack_indices.contains(&i)) {
                    Some(act)
                } else {
                    fallback_legal_action(snapshot, mask)
                }
            }
            _ => Some(act),
        }
    }
}

fn fallback_legal_action(snapshot: &StateSnapshot, mask: &ActionMask) -> Option<Value> {
    match snapshot.phase {
        PhaseKind::BlindSelect => mask.can_select_blind.then(|| json!(["SelectBlind"])),
        PhaseKind::RoundEval => mask.can_cash_out.then(|| json!(["CashOut"])),
        PhaseKind::SelectingHand => {
            if mask.can_play_hand && !snapshot.hand.is_empty() {
                let mut indices = mask.forced_hand_indices.clone();
                if indices.is_empty() {
                    indices.push(0);
                }
                indices.truncate(5);
                Some(json!(["PlayHand", indices]))
            } else {
                None
            }
        }
        PhaseKind::Shop => mask.can_next_round.then(|| json!(["NextRound"])),
        PhaseKind::PackOpening => {
            if let Some(c) = mask.pickable_pack_choices.first() {
                match &c.targets {
                    Some(_) => Some(match choose_pack_card_targets(snapshot, mask, c.index) {
                        Some(t) => json!(["PickPackCard", c.index, t]),
                        None => json!(["PickPackCard", c.index, Value::Null]),
                    }),
                    None => Some(json!(["PickPackCard", c.index, Value::Null])),
                }
            } else if mask.can_skip_pack {
                Some(json!(["SkipPack"]))
            } else {
                None
            }
        }
        PhaseKind::GameOver => None,
    }
}
