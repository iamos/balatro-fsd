#![cfg(feature = "legacy-heuristic")]

use std::fs;
use std::path::PathBuf;

use balatro_core::{ActionDecision, ActionMask, OperationMode, StateSnapshot};
use balatro_infer::{DecideRequest, DecisionEngine};
use serde::Deserialize;

#[derive(Deserialize)]
struct GoldenFixture {
    snapshot: StateSnapshot,
    mask: ActionMask,
    expected_decision: ActionDecision,
}

#[test]
fn golden_fixtures_roundtrip_and_decide_cleanly() {
    let fixtures_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures");

    let mut engine = DecisionEngine::heuristic();
    for name in [
        "blind_select",
        "selecting_hand",
        "round_eval",
        "shop",
        "pack_opening",
    ] {
        let path = fixtures_dir.join(format!("{name}.json"));
        let raw = fs::read_to_string(&path).expect("read golden fixture");
        let fixture: GoldenFixture = serde_json::from_str(&raw).expect("parse golden fixture");
        assert!(
            fixture.mask.legal_action_count > 0,
            "{name} has no legal actions"
        );
        assert!(
            fixture.expected_decision.action.is_some(),
            "{name} missing action"
        );

        let decision = engine.decide_request(&DecideRequest {
            mode: OperationMode::Fsd,
            snapshot: fixture.snapshot,
            mask: fixture.mask,
            combat: None,
        });
        assert!(decision.should_execute, "{name} should_execute in FSD mode");
        assert!(decision.action.is_some(), "{name} decision action present");
    }
}
