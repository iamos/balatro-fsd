//! Zero-drop contract: every public `jackdaw.player_view/1` leaf and every `schema.rs` struct
//! field is classified in `tests/manifests/public_field_allowlist.json`.
//!
//! F1 (hidden RNG round-card leak), F2/F3/F8 (P1 public fields), and F6/F10 (v11_zero_drop_p2
//! round/usage scalars + last_tarot_planet one-hot) are sealed/mapped. EXPLICIT_EXCLUDE tags
//! F4/F9/F11/F13/F14/F15 are closed via `intentional_omit`/`mapped` statuses and rationale;
//! remaining F5/F7/F12/F16/F17 are OPTIONAL_LOW known gaps pinned as current behavior. Any new
//! public PlayerView field (observed leaf or source literal) or schema field fails the test
//! until classified.

use std::collections::{BTreeMap, BTreeSet};

use balatro_core::action_map::{MacroOp, canonical_op_for_macro, pointer_action_macro_op};
use balatro_core::encoder::{NUM_MACRO_ACTIONS, encode_macro_mask};
use balatro_core::extract::{extract_action_mask, extract_snapshot};
use balatro_core::pointer::{POINTER_ACT_REROLL_BOSS, extract_pointer_mask};
use balatro_core::schema::StateSnapshot;
use balatro_core::token_encoder::{
    GLOBAL_TOKEN_DIM_V10, GLOBAL_TOKEN_DIM_V11, TokenVersion, V11_LAST_TAROT_PLANET_DIM,
    V11_PLANET_KEYS, V11_ROUND_USAGE_FEAT_DIM, V11_TAROT_KEYS, encode_entity_tokens_for,
};
use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{
    Card, CostContext, Edition, EditionKind, Facing, OptF64, Rank, Seal, Suit,
};
use jackdaw_core::debug::SetField;
use jackdaw_core::game::{Game, LuaState};
use jackdaw_core::hand_eval::HandType;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::{BlindSlot, HeldTag, LastScore, PackState, Phase};
use jackdaw_core::trace::{PlayTrace, ScoreEvent, ScoreKind};
use jackdaw_data::{card_by_key, center_by_key, centers, tag_by_key};
use serde_json::{Value, json};

const KEY: u64 = 0x51A7_0B5E_55ED;

const MANIFEST_JSON: &str = include_str!("manifests/public_field_allowlist.json");
const SCHEMA_RS: &str = include_str!("../src/schema.rs");
const PLAYER_VIEW_RS: &str =
    include_str!("../../../vendor/jackdaw-balatro/crates/jackdaw-core/src/player_view.rs");
const SNAPSHOT_RS: &str =
    include_str!("../../../vendor/jackdaw-balatro/crates/jackdaw-core/src/snapshot.rs");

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

fn playing(id: u32, front: &str) -> Card {
    Card::new(
        id,
        centers::C_BASE,
        Some(card_by_key(front).expect(front)),
        0.0,
        &ctx(),
    )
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

fn rich_selecting() -> Game {
    let mut game = new_game("CONTRACT_RICH_ROUND");
    game.step(&Action::SelectBlind).expect("select blind");

    game.gs.dollars = 37.0;
    game.gs.round_resets.ante = 3.0;
    game.gs.round = 7.0;
    game.gs.current_round.hands_left = 2.0;
    game.gs.current_round.discards_left = 1.0;
    game.gs.current_round.hands_played = 2.0;
    game.gs.current_round.discards_used = 3.0;
    game.gs.current_round.free_rerolls = 1.0;
    game.gs.current_round.reroll_cost = 7.0;
    game.gs.sim.pending_cashout = 12.0;
    game.gs.skips = 2.0;
    game.gs.hands_played = 9.0;
    game.gs.unused_discards = 4.0;
    game.gs.challenge = Some("c_omelette_1".to_string());
    game.gs.last_tarot_planet = Some(center_by_key("c_pluto").expect("pluto"));
    game.gs.last_hand_played = Some(HandType::Flush);
    game.gs.current_round.most_played_poker_hand = HandType::Flush;
    game.gs.round_resets.boss_rerolled = true;
    game.gs.round_resets.blind_choices[2] =
        Some(jackdaw_data::blind_by_key("bl_wall").expect("boss"));
    game.gs.blind_on_deck = Some(BlindSlot::Boss);
    if let Some(blind) = game.gs.blind.as_mut() {
        blind.boss = true;
        blind.mouth_hand = Some(HandType::Flush);
        blind.eye_hands = vec![HandType::Pair, HandType::Flush];
    }
    game.gs.round_resets.blind_tags = Some([
        Some(tag_by_key("tag_orbital").expect("tag")),
        Some(tag_by_key("tag_investment").expect("tag")),
    ]);
    let mut orbital = [HandType::HighCard; 3];
    orbital[0] = HandType::Flush;
    orbital[1] = HandType::Straight;
    orbital[2] = HandType::Pair;
    game.gs.orbital_choices.insert("3".to_string(), orbital);
    game.gs
        .tags
        .push(HeldTag::new(tag_by_key("tag_handy").expect("tag")));
    game.gs
        .sets
        .used_vouchers
        .insert(center_by_key("v_hone").expect("voucher"));
    game.gs
        .consumeable_usage
        .totals
        .insert("tarot".to_string(), 1.0);
    game.gs
        .consumeable_usage
        .totals
        .insert("planet".to_string(), 2.0);
    game.gs
        .consumeable_usage
        .totals
        .insert("spectral".to_string(), 3.0);
    game.gs
        .consumeable_usage
        .totals
        .insert("all".to_string(), 6.0);
    game.gs.consumeable_usage.by_key.insert("c_pluto", 2.0);

    let mut idol = joker(5001, "j_idol");
    idol.edition = Some(Edition::new(EditionKind::Foil));
    game.gs.areas.push(AreaId::Jokers, idol);
    let mut mail = joker(5002, "j_mail");
    mail.ability.perishable = true;
    mail.ability.perish_tally = OptF64::some(3.0);
    mail.ability.rental = true;
    mail.pinned = true;
    mail.debuff = true;
    game.gs.areas.push(AreaId::Jokers, mail);
    game.gs.areas.push(AreaId::Jokers, joker(5003, "j_ancient"));
    let mut castle = joker(5004, "j_castle");
    castle.ability.eternal = true;
    game.gs.areas.push(AreaId::Jokers, castle);
    let mut loyalty = joker(5005, "j_loyalty_card");
    loyalty.ability.to_do_poker_hand = Some(HandType::Flush);
    loyalty.ability.loyalty_remaining = OptF64::some(2.0);
    loyalty.ability.burnt_hand = OptF64::some(1.0);
    loyalty.ability.invis_rounds = OptF64::some(1.0);
    loyalty.ability.caino_xmult = OptF64::some(2.0);
    loyalty.ability.yorick_discards = OptF64::some(5.0);
    loyalty.ability.couponed = true;
    loyalty.ability.played_this_ante = true;
    loyalty.ability.perma_debuff = true;
    loyalty.ability.queue_negative_removal = true;
    game.gs.areas.push(AreaId::Jokers, loyalty);
    let mut face_down = joker(5006, "j_joker");
    face_down.facing = Facing::Back;
    game.gs.areas.push(AreaId::Jokers, face_down);
    game.gs
        .areas
        .push(AreaId::Jokers, joker(5007, "j_blue_joker"));
    game.gs
        .areas
        .push(AreaId::Jokers, joker(5008, "j_green_joker"));

    let mut fool = consumable(5101, "c_fool");
    fool.edition = Some(Edition::new(EditionKind::Holo));
    game.gs.areas.push(AreaId::Consumables, fool);
    let mut pluto = consumable(5102, "c_pluto");
    pluto.edition = Some(Edition::new(EditionKind::Polychrome));
    game.gs.areas.push(AreaId::Consumables, pluto);
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(5103, "c_familiar"));

    let mut c1 = playing(5201, "S_A");
    c1.center = center_by_key("m_glass").expect("m_glass");
    c1.edition = Some(Edition::new(EditionKind::Polychrome));
    c1.seal = Some(Seal::Red);
    c1.ability.perma_bonus = 7.0;
    game.gs.areas.push(AreaId::Hand, c1);
    let mut c2 = playing(5202, "H_K");
    c2.ability.forced_selection = true;
    c2.debuff = true;
    game.gs.areas.push(AreaId::Hand, c2);
    let mut c3 = playing(5203, "D_5");
    c3.center = centers::M_STONE;
    c3.facing = Facing::Back;
    c3.wheel_flipped = true;
    game.gs.areas.push(AreaId::Hand, c3);
    let mut c4 = playing(5204, "C_9");
    c4.facing = Facing::Back;
    c4.wheel_flipped = false;
    game.gs.areas.push(AreaId::Hand, c4);
    game.gs.areas.push(AreaId::Hand, playing(5205, "S_2"));
    game.gs.areas.push(AreaId::Play, playing(5301, "H_A"));

    let ev_all = ScoreEvent::new(ScoreKind::Card, Some(5201), 100.0, 8.0)
        .target(5202)
        .chips(30.0)
        .mult(4.0)
        .x_mult(1.5)
        .dollars(2.0)
        .level(2.0)
        .swapped()
        .shattered(true);
    let ev_plain = ScoreEvent::new(ScoreKind::Hand, None, 10.0, 2.0);
    game.trace.play = Some(PlayTrace {
        hand: HandType::Flush,
        level: 1.0,
        played: vec![5201, 5202],
        scoring: vec![5201],
        events: vec![ev_all, ev_plain],
        epochs: vec![(5201, 0)],
    });
    game.gs.sim.last_score = Some(LastScore {
        hand_type: HandType::Flush,
        chips: 100.0,
        mult: 8.0,
        total: 800.0,
        dollars: 3.0,
        debuffed: false,
    });
    game
}

fn shop_state() -> Game {
    let mut game = new_game("CONTRACT_SHOP");
    enter_shop(&mut game);
    let mut j = joker(6001, "j_greedy_joker");
    j.edition = Some(Edition::new(EditionKind::Foil));
    j.ability.eternal = true;
    game.gs.areas.push(AreaId::ShopJokers, j);
    let mut buy_use = consumable(6002, "c_strength");
    buy_use.edition = Some(Edition::new(EditionKind::Negative));
    game.gs.areas.push(AreaId::ShopJokers, buy_use);
    let mut voucher = consumable(6003, "v_hone");
    voucher.edition = Some(Edition::new(EditionKind::Polychrome));
    game.gs.areas.push(AreaId::ShopVouchers, voucher);
    let mut booster = consumable(6004, "p_arcana_normal_1");
    booster.edition = Some(Edition::new(EditionKind::Foil));
    game.gs.areas.push(AreaId::ShopBooster, booster);
    game.gs.areas.push(AreaId::Jokers, joker(6005, "j_joker"));
    game.gs
        .areas
        .push(AreaId::Consumables, consumable(6006, "c_fool"));
    game
}

fn pack_state() -> Game {
    let mut game = new_game("CONTRACT_PACK");
    game.step(&Action::SelectBlind).expect("select blind");
    game.gs.phase = Phase::PackOpening;
    game.rt.state = LuaState::TarotPack;
    game.rt.state_complete = true;
    game.gs.pack = Some(PackState {
        kind: "Arcana".to_string(),
        choices_remaining: 2.0,
        dealt: Vec::new(),
        return_phase: Phase::Shop,
    });
    let mut j = joker(6101, "j_greedy_joker");
    j.edition = Some(Edition::new(EditionKind::Holo));
    j.ability.eternal = true;
    j.ability.perishable = true;
    j.ability.perish_tally = OptF64::some(2.0);
    j.ability.rental = true;
    game.gs.areas.push(AreaId::PackCards, j);
    let mut cons = consumable(6102, "c_strength");
    cons.edition = Some(Edition::new(EditionKind::Foil));
    game.gs.areas.push(AreaId::PackCards, cons);
    let mut pc = playing(6103, "S_A");
    pc.center = center_by_key("m_steel").expect("m_steel");
    pc.edition = Some(Edition::new(EditionKind::Polychrome));
    pc.seal = Some(Seal::Blue);
    pc.ability.perma_bonus = 4.0;
    game.gs.areas.push(AreaId::PackCards, pc);
    let mut stone = playing(6104, "H_2");
    stone.center = centers::M_STONE;
    game.gs.areas.push(AreaId::PackCards, stone);
    game
}

fn round_eval_state() -> Game {
    let mut game = new_game("CONTRACT_ROUND_EVAL");
    game.step(&Action::SelectBlind).expect("select blind");
    game.debug_set(SetField::Chips(1_000_000.0));
    game.step(&Action::PlayHand(vec![0])).expect("play");
    assert_eq!(game.gs.phase, Phase::RoundEval);
    game
}

fn game_over_state() -> Game {
    let mut game = new_game("CONTRACT_GAME_OVER");
    game.gs.phase = Phase::GameOver;
    game.rt.state = LuaState::GameOver;
    game
}

fn challenge_state() -> Game {
    Game::new_run(&RunSpec {
        back: centers::B_CHALLENGE,
        stake: 1,
        seed: "CONTRACT_CHALLENGE".to_owned(),
        challenge: Some("c_omelette_1"),
    })
    .expect("challenge run")
}

fn corpus() -> Vec<(&'static str, Game)> {
    vec![
        ("blind_select", new_game("CONTRACT_BLIND")),
        ("rich_round", rich_selecting()),
        ("shop", shop_state()),
        ("pack", pack_state()),
        ("round_eval", round_eval_state()),
        ("game_over", game_over_state()),
        ("challenge", challenge_state()),
    ]
}

fn flatten(value: &Value, prefix: &str, out: &mut BTreeSet<String>) {
    match value {
        Value::Object(map) => {
            if map.is_empty() {
                return;
            }
            let dynamic_hand_map = prefix == "hands";
            let dynamic_usage_map = prefix == "consumable_usage";
            let dynamic_extra_map = prefix.ends_with(".ability.extra");
            for (k, v) in map {
                let key = if dynamic_hand_map || dynamic_usage_map || dynamic_extra_map {
                    "*"
                } else {
                    k.as_str()
                };
                let next = if prefix.is_empty() {
                    key.to_string()
                } else {
                    format!("{prefix}.{key}")
                };
                flatten(v, &next, out);
            }
        }
        Value::Array(items) => {
            if items.is_empty() {
                return;
            }
            for item in items {
                flatten(item, &format!("{prefix}[]"), out);
            }
        }
        _ => {
            out.insert(prefix.to_string());
        }
    }
}

fn observed_player_view_paths() -> BTreeSet<String> {
    let mut all = BTreeSet::new();
    for (_name, game) in corpus() {
        let view = game.player_view(KEY);
        let mut paths = BTreeSet::new();
        flatten(&view, "", &mut paths);
        all.extend(paths);
    }
    all
}

fn valid_f_tags(manifest: &Value) -> BTreeSet<String> {
    manifest["known_gap_registry"]
        .as_array()
        .expect("known_gap_registry array")
        .iter()
        .map(|entry| {
            entry["id"]
                .as_str()
                .expect("registry id")
                .to_ascii_uppercase()
        })
        .collect()
}

fn validate_status(
    context: &str,
    status: &str,
    f_tag: Option<&str>,
    valid_f_tags: &BTreeSet<String>,
) {
    match status {
        "mapped" | "intentional_omit" => {
            assert!(
                f_tag.is_none(),
                "{context}: {status} entry must not carry an f_tag (got {f_tag:?})"
            );
        }
        "known_gap_p1" | "known_gap_p2" => {
            let tag = f_tag.unwrap_or_else(|| panic!("{context}: {status} requires an f_tag"));
            assert!(
                valid_f_tags.contains(&tag.to_ascii_uppercase()),
                "{context}: f_tag {tag:?} is not declared in known_gap_registry"
            );
        }
        other => panic!("{context}: unknown classification status {other:?}"),
    }
}

#[test]
fn player_view_leaf_paths_match_allowlist() {
    let manifest: Value = serde_json::from_str(MANIFEST_JSON).expect("parse allowlist manifest");
    let valid_f_tags = valid_f_tags(&manifest);
    let entries = manifest["player_view_leaves"]
        .as_array()
        .expect("player_view_leaves array");
    let mut manifest_paths = BTreeSet::new();
    for entry in entries {
        let path = entry["path"].as_str().expect("path");
        assert!(
            manifest_paths.insert(path.to_string()),
            "duplicate manifest path: {path}"
        );
        let status = entry["status"].as_str().expect("status");
        let f_tag = entry["f_tag"].as_str();
        validate_status(
            &format!("player_view_leaves[{path}]"),
            status,
            f_tag,
            &valid_f_tags,
        );
    }

    let observed = observed_player_view_paths();
    let unclassified: Vec<&String> = observed.difference(&manifest_paths).collect();
    assert!(
        unclassified.is_empty(),
        "unclassified public PlayerView leaf paths (add to manifest or map): {unclassified:#?}"
    );
    let stale: Vec<&String> = manifest_paths.difference(&observed).collect();
    assert!(
        stale.is_empty(),
        "stale manifest paths not observed in representative corpus: {stale:#?}"
    );
}

#[test]
fn player_view_source_keys_are_classified() {
    let manifest: Value = serde_json::from_str(MANIFEST_JSON).expect("parse allowlist manifest");
    let non_keys: BTreeSet<String> = manifest["non_key_source_literals"]
        .as_array()
        .expect("non_key_source_literals array")
        .iter()
        .map(|v| v.as_str().expect("literal").to_string())
        .collect();
    let paths = manifest["player_view_leaves"]
        .as_array()
        .expect("player_view_leaves");
    let mut segments = BTreeSet::new();
    for entry in paths {
        let path = entry["path"].as_str().expect("path");
        for segment in path.split('.') {
            let segment = segment.strip_suffix("[]").unwrap_or(segment);
            if segment != "*" {
                segments.insert(segment.to_string());
            }
        }
    }

    let check_source = |label: &str, source: &str, skip: &BTreeSet<String>| {
        let mut missing = BTreeSet::new();
        for literal in string_literals(source) {
            if literal.is_empty() || skip.contains(&literal) {
                continue;
            }
            if !segments.contains(&literal) {
                missing.insert(literal);
            }
        }
        assert!(
            missing.is_empty(),
            "{label}: source literal keys not present in public_field_allowlist paths: {missing:#?}"
        );
    };

    check_source("vendor player_view.rs", PLAYER_VIEW_RS, &non_keys);
    let empty = BTreeSet::new();
    for marker in [
        "pub(crate) fn ability_json",
        "pub(crate) fn hands_json",
        "pub(crate) fn last_score_json",
    ] {
        let body = function_body(SNAPSHOT_RS, marker);
        check_source(&format!("vendor snapshot.rs::{marker}"), body, &empty);
    }
}

fn string_literals(source: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = source.chars();
    while let Some(ch) = chars.next() {
        if ch != '"' {
            continue;
        }
        let mut literal = String::new();
        while let Some(next) = chars.next() {
            match next {
                '\\' => {
                    if let Some(escaped) = chars.next() {
                        literal.push(escaped);
                    }
                }
                '"' => break,
                other => literal.push(other),
            }
        }
        out.push(literal);
    }
    out
}

fn function_body<'a>(source: &'a str, marker: &str) -> &'a str {
    let start = source
        .find(marker)
        .unwrap_or_else(|| panic!("missing function marker {marker:?}"));
    let bytes = source.as_bytes();
    let mut i = start;
    let mut depth = 0i32;
    let mut seen_open = false;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                depth += 1;
                seen_open = true;
            }
            b'}' => {
                depth -= 1;
                if seen_open && depth == 0 {
                    return &source[start..=i];
                }
            }
            _ => {}
        }
        i += 1;
    }
    panic!("unterminated function body for {marker:?}");
}

fn schema_struct_fields() -> BTreeMap<String, BTreeSet<String>> {
    let uncommented: String = SCHEMA_RS
        .lines()
        .map(|line| line.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    let mut structs: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut current: Option<String> = None;
    let mut fields = BTreeSet::new();
    for line in uncommented.lines() {
        let trimmed = line.trim();
        if current.is_none() {
            if let Some(rest) = trimmed.strip_prefix("pub struct ") {
                let name = rest
                    .split(|c: char| c.is_whitespace() || c == '{')
                    .next()
                    .expect("struct name")
                    .to_string();
                current = Some(name);
                fields = BTreeSet::new();
                if trimmed.contains('{') && trimmed.contains('}') {
                    structs.insert(current.take().expect("name"), fields.clone());
                }
            }
            continue;
        }
        if trimmed.starts_with('}') {
            structs.insert(
                current.take().expect("struct name"),
                std::mem::take(&mut fields),
            );
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("pub ")
            && let Some((name, _)) = rest.split_once(':')
            && !name.trim().is_empty()
        {
            fields.insert(name.trim().to_string());
        }
    }
    assert!(current.is_none(), "unterminated struct in schema.rs");
    structs
}

#[test]
fn schema_rs_struct_fields_match_allowlist() {
    let manifest: Value = serde_json::from_str(MANIFEST_JSON).expect("parse allowlist manifest");
    let valid_f_tags = valid_f_tags(&manifest);
    let entries = manifest["schema_fields"]
        .as_array()
        .expect("schema_fields array");
    let mut manifest_fields: BTreeMap<(String, String), (String, Option<String>)> = BTreeMap::new();
    for entry in entries {
        let struct_name = entry["struct"].as_str().expect("struct").to_string();
        let field = entry["field"].as_str().expect("field").to_string();
        let status = entry["status"].as_str().expect("status").to_string();
        let f_tag = entry["f_tag"].as_str().map(str::to_string);
        validate_status(
            &format!("schema_fields[{struct_name}.{field}]"),
            &status,
            f_tag.as_deref(),
            &valid_f_tags,
        );
        let key = (struct_name, field);
        assert!(
            manifest_fields.insert(key, (status, f_tag)).is_none(),
            "duplicate schema_fields entry"
        );
    }

    let parsed = schema_struct_fields();
    let mut parsed_fields = BTreeSet::new();
    for (struct_name, fields) in &parsed {
        for field in fields {
            parsed_fields.insert((struct_name.clone(), field.clone()));
        }
    }
    let manifest_keys: BTreeSet<(String, String)> = manifest_fields.keys().cloned().collect();
    let missing: Vec<&(String, String)> = parsed_fields.difference(&manifest_keys).collect();
    assert!(
        missing.is_empty(),
        "schema.rs fields missing from allowlist: {missing:#?}"
    );
    let stale: Vec<&(String, String)> = manifest_keys.difference(&parsed_fields).collect();
    assert!(
        stale.is_empty(),
        "stale schema_fields allowlist entries: {stale:#?}"
    );
}

fn set_round_cards(game: &mut Game) {
    game.gs.current_round.idol_card = (Suit::Hearts, Rank::Ace);
    game.gs.current_round.mail_card = Rank::Ten;
    game.gs.current_round.ancient_card = Some(Suit::Spades);
    game.gs.current_round.castle_card = Suit::Clubs;
}

fn round_card_expected(field: &str) -> Value {
    match field {
        "idol_card" => json!({"suit": "Hearts", "rank": "Ace"}),
        "mail_card" => json!({"rank": "10"}),
        "ancient_card" => json!({"suit": "Spades"}),
        "castle_card" => json!({"suit": "Clubs"}),
        other => panic!("unknown round card field {other}"),
    }
}

fn assert_extract_round_cards_hidden(snap: &StateSnapshot, context: &str) {
    assert!(
        snap.round_idol_suit.is_none(),
        "{context}: round_idol_suit must be None without a face-up Idol joker"
    );
    assert!(
        snap.round_idol_rank.is_none(),
        "{context}: round_idol_rank must be None without a face-up Idol joker"
    );
    assert!(
        snap.round_mail_rank.is_none(),
        "{context}: round_mail_rank must be None without a face-up Mail-In Rebate joker"
    );
    assert!(
        snap.round_ancient_suit.is_none(),
        "{context}: round_ancient_suit must be None without a face-up Ancient Joker"
    );
    assert!(
        snap.round_castle_suit.is_none(),
        "{context}: round_castle_suit must be None without a face-up Castle joker"
    );
}

fn assert_extract_round_card(snap: &StateSnapshot, field: &str, context: &str) {
    let (idol_suit, idol_rank, mail_rank, ancient_suit, castle_suit) = match field {
        "idol_card" => (Some("Hearts"), Some("Ace"), None, None, None),
        "mail_card" => (None, None, Some("10"), None, None),
        "ancient_card" => (None, None, None, Some("Spades"), None),
        "castle_card" => (None, None, None, None, Some("Clubs")),
        other => panic!("unknown round card field {other}"),
    };
    assert_eq!(
        snap.round_idol_suit.as_deref(),
        idol_suit,
        "{context}: round_idol_suit"
    );
    assert_eq!(
        snap.round_idol_rank.as_deref(),
        idol_rank,
        "{context}: round_idol_rank"
    );
    assert_eq!(
        snap.round_mail_rank.as_deref(),
        mail_rank,
        "{context}: round_mail_rank"
    );
    assert_eq!(
        snap.round_ancient_suit.as_deref(),
        ancient_suit,
        "{context}: round_ancient_suit"
    );
    assert_eq!(
        snap.round_castle_suit.as_deref(),
        castle_suit,
        "{context}: round_castle_suit"
    );
}

#[test]
fn f1_round_card_visibility_contract() {
    // F1 sealed: extract mirrors vendor PlayerView round_cards visibility
    // (player_view.rs:270-300). Each round-card value is public only while the matching joker
    // is face-up in Jokers, ShopJokers, or PackCards; absent/face-down/other-area -> None.
    const ROUND_FIELDS: [&str; 4] = ["idol_card", "mail_card", "ancient_card", "castle_card"];

    let mut hidden = new_game("F1_HIDDEN_ROUND_CARDS");
    hidden.step(&Action::SelectBlind).expect("select blind");
    set_round_cards(&mut hidden);
    let view = hidden.player_view(KEY);
    let current_round = view["current_round"]
        .as_object()
        .expect("current_round object");
    for field in ROUND_FIELDS {
        assert!(
            !current_round.contains_key(field),
            "PlayerView must not expose {field} without the matching joker"
        );
    }
    assert_extract_round_cards_hidden(&extract_snapshot(&hidden), "no relevant joker");

    // Visibility per joker: face-up in Jokers shows only the matching card value in both
    // PlayerView and extract; face-down hides all round-card fields.
    let cases = [
        ("j_idol", "The Idol", "idol_card"),
        ("j_mail", "Mail-In Rebate", "mail_card"),
        ("j_ancient", "Ancient Joker", "ancient_card"),
        ("j_castle", "Castle", "castle_card"),
    ];
    for (joker_key, _joker_name, field) in cases {
        let mut game = new_game(&format!("F1_SHOW_{field}"));
        game.step(&Action::SelectBlind).expect("select blind");
        set_round_cards(&mut game);
        game.gs.areas.push(AreaId::Jokers, joker(9001, joker_key));
        let view = game.player_view(KEY);
        let current_round = view["current_round"]
            .as_object()
            .expect("current_round object");
        for other in ROUND_FIELDS {
            if other == field {
                assert_eq!(
                    view["current_round"].get(other),
                    Some(&round_card_expected(other)),
                    "face-up {joker_key} must expose {other}"
                );
            } else {
                assert!(
                    !current_round.contains_key(other),
                    "face-up {joker_key} must not expose {other}"
                );
            }
        }
        assert_extract_round_card(
            &extract_snapshot(&game),
            field,
            &format!("face-up {joker_key} in Jokers"),
        );

        let mut face_down = new_game(&format!("F1_HIDE_{field}"));
        face_down.step(&Action::SelectBlind).expect("select blind");
        set_round_cards(&mut face_down);
        let mut card = joker(9002, joker_key);
        card.facing = Facing::Back;
        face_down.gs.areas.push(AreaId::Jokers, card);
        let view = face_down.player_view(KEY);
        assert!(
            !view["current_round"]
                .as_object()
                .expect("current_round object")
                .contains_key(field),
            "face-down {joker_key} must hide {field}"
        );
        assert_extract_round_cards_hidden(
            &extract_snapshot(&face_down),
            &format!("face-down {joker_key} in Jokers"),
        );
    }

    // Visibility also holds when the joker is face-up in ShopJokers or PackCards; face-down
    // hides the value in those areas for extract as well.
    for area in [AreaId::ShopJokers, AreaId::PackCards] {
        for (joker_key, _joker_name, field) in cases {
            let mut game = new_game(&format!("F1_AREA_{field}"));
            game.step(&Action::SelectBlind).expect("select blind");
            set_round_cards(&mut game);
            let mut card = joker(9003, joker_key);
            card.facing = Facing::Back;
            game.gs.areas.push(area, card);
            assert!(
                !game.player_view(KEY)["current_round"]
                    .as_object()
                    .expect("current_round object")
                    .contains_key(field),
                "face-down {joker_key} in {} must hide {field}",
                area.name()
            );
            assert_extract_round_cards_hidden(
                &extract_snapshot(&game),
                &format!("face-down {joker_key} in {}", area.name()),
            );
            let card = game.gs.areas.card_mut(9003).expect("card");
            card.facing = Facing::Front;
            assert_eq!(
                game.player_view(KEY)["current_round"].get(field),
                Some(&round_card_expected(field)),
                "face-up {joker_key} in {} must expose {field}",
                area.name()
            );
            assert_extract_round_card(
                &extract_snapshot(&game),
                field,
                &format!("face-up {joker_key} in {}", area.name()),
            );
        }
    }

    // Vendor shown() scans only Jokers/ShopJokers/PackCards; a joker placed elsewhere never
    // exposes the round card in PlayerView or extract.
    for area in [AreaId::ShopVouchers, AreaId::Consumables] {
        let mut game = new_game("F1_OTHER_AREA");
        game.step(&Action::SelectBlind).expect("select blind");
        set_round_cards(&mut game);
        game.gs.areas.push(area, joker(9004, "j_idol"));
        assert!(
            !game.player_view(KEY)["current_round"]
                .as_object()
                .expect("current_round object")
                .contains_key("idol_card"),
            "joker in {} must not expose idol_card",
            area.name()
        );
        assert_extract_round_cards_hidden(
            &extract_snapshot(&game),
            &format!("joker in {}", area.name()),
        );
    }
}

#[test]
fn f2_f8_public_ability_and_orbital_hand_contract() {
    let rich = rich_selecting();
    let snap = extract_snapshot(&rich);
    let view = rich.player_view(KEY);
    // F2: loyalty joker (index 4) public ability counters/targets survive extraction 1:1.
    let loyalty = &snap.jokers[4];
    assert_eq!(loyalty.to_do_poker_hand.as_deref(), Some("Flush"));
    assert_eq!(loyalty.loyalty_remaining, Some(2.0));
    assert_eq!(loyalty.burnt_hand, Some(1.0));
    assert_eq!(loyalty.invis_rounds, Some(1.0));
    assert_eq!(loyalty.caino_xmult, Some(2.0));
    assert_eq!(loyalty.yorick_discards, Some(5.0));
    assert!(loyalty.couponed);
    assert!(loyalty.played_this_ante);
    assert!(loyalty.perma_debuff);
    assert!(loyalty.queue_negative_removal);
    assert_eq!(
        view["jokers"][4]["ability"]["to_do_poker_hand"],
        json!("Flush")
    );
    assert_eq!(view["jokers"][4]["ability"]["loyalty_remaining"], json!(2));
    // Face-down joker (index 5) keeps public visibility sentinel and no ability payload.
    let hidden = &snap.jokers[5];
    assert_eq!(hidden.key.as_ref(), "hidden");
    assert!(hidden.extra.is_none());
    assert_eq!(hidden.mult, 0.0);
    assert!(view["jokers"][5]["ability"].is_null());

    // F2 also applies to shop/pack ShopItemView payloads (joker shop item ability fields).
    let shop = shop_state();
    let shop_snap = extract_snapshot(&shop);
    let greedy = shop_snap
        .shop_items
        .iter()
        .find(|item| item.key.as_ref() == "j_greedy_joker")
        .expect("shop greedy joker");
    assert_eq!(greedy.x_mult, 1.0);
    assert_eq!(greedy.mult, 0.0);
    let pack = pack_state();
    let pack_snap = extract_snapshot(&pack);
    let pack_joker = pack_snap
        .pack_cards
        .iter()
        .find(|item| item.key.as_ref() == "j_greedy_joker")
        .expect("pack greedy joker");
    assert_eq!(pack_joker.x_mult, 1.0);
    assert_eq!(pack_joker.perish_tally, 2.0);

    // F8: Orbital Tag selected hands mirror PlayerView blinds()[slot].orbital_hand
    // (only while that slot's skip tag is tag_orbital; Boss has no skip tag).
    assert_eq!(snap.orbital_hand_small.as_deref(), Some("Flush"));
    assert_eq!(snap.orbital_hand_big, None);
    assert_eq!(snap.orbital_hand_boss, None);
    assert_eq!(view["blinds"]["Small"]["orbital_hand"], json!("Flush"));
    assert!(view["blinds"]["Big"]["orbital_hand"].is_null());
    assert!(view["blinds"]["Boss"]["orbital_hand"].is_null());

    // Future-ante orbital_choices are hidden RNG state when the current ante has no entry;
    // without tag_orbital the current ante value is hidden too.
    let mut hidden_orbital = new_game("F8_HIDDEN_ORBITAL");
    hidden_orbital.gs.round_resets.ante = 4.0;
    let mut hands = [HandType::HighCard; 3];
    hands[0] = HandType::Flush;
    hidden_orbital
        .gs
        .orbital_choices
        .insert("3".to_string(), hands);
    hidden_orbital.gs.round_resets.blind_tags = Some([
        Some(tag_by_key("tag_orbital").expect("orbital tag")),
        Some(tag_by_key("tag_orbital").expect("orbital tag")),
    ]);
    let hidden_snap = extract_snapshot(&hidden_orbital);
    assert_eq!(hidden_snap.orbital_hand_small, None);
    assert_eq!(hidden_snap.orbital_hand_big, None);
    assert_eq!(hidden_snap.orbital_hand_boss, None);
    let hidden_view = hidden_orbital.player_view(KEY);
    assert!(hidden_view["blinds"]["Small"]["orbital_hand"].is_null());
    assert!(hidden_view["blinds"]["Big"]["orbital_hand"].is_null());
    hidden_orbital.gs.round_resets.ante = 3.0;
    hidden_orbital.gs.round_resets.blind_tags = Some([
        Some(tag_by_key("tag_skip").expect("skip tag")),
        Some(tag_by_key("tag_orbital").expect("orbital tag")),
    ]);
    let gated_snap = extract_snapshot(&hidden_orbital);
    assert_eq!(gated_snap.orbital_hand_small, None);
    assert_eq!(gated_snap.orbital_hand_big, Some("High Card".into()));
    assert_eq!(gated_snap.orbital_hand_boss, None);
    let gated_view = hidden_orbital.player_view(KEY);
    assert!(gated_view["blinds"]["Small"]["orbital_hand"].is_null());
    assert_eq!(
        gated_view["blinds"]["Big"]["orbital_hand"],
        json!("High Card")
    );
}

#[test]
fn zero_drop_registry_closure_contract() {
    let manifest: Value = serde_json::from_str(MANIFEST_JSON).expect("parse allowlist manifest");
    let registry: BTreeMap<String, Value> = manifest["known_gap_registry"]
        .as_array()
        .expect("known_gap_registry")
        .iter()
        .map(|e| {
            (
                e["id"].as_str().expect("registry id").to_string(),
                e.clone(),
            )
        })
        .collect();
    let expected_optional: BTreeSet<String> = ["F5", "F7", "F12", "F16", "F17"]
        .into_iter()
        .map(str::to_string)
        .collect();
    assert_eq!(
        registry.keys().cloned().collect::<BTreeSet<_>>(),
        expected_optional,
        "known_gap_registry must keep only OPTIONAL_LOW gaps"
    );
    for (id, entry) in &registry {
        assert_eq!(entry["priority"].as_str(), Some("OPTIONAL_LOW"), "{id}");
        assert_eq!(entry["severity"].as_str(), Some("P2"), "{id}");
    }

    let explicit: BTreeMap<String, Value> = manifest["explicit_exclude_registry"]
        .as_array()
        .expect("explicit_exclude_registry")
        .iter()
        .map(|e| {
            (
                e["id"].as_str().expect("explicit id").to_string(),
                e.clone(),
            )
        })
        .collect();
    let expected_explicit: BTreeSet<String> = ["F4", "F9", "F11", "F13", "F14", "F15"]
        .into_iter()
        .map(str::to_string)
        .collect();
    assert_eq!(
        explicit.keys().cloned().collect::<BTreeSet<_>>(),
        expected_explicit,
        "explicit_exclude_registry must close F4/F9/F11/F13/F14/F15"
    );
    for (id, entry) in &explicit {
        let status = entry["status"].as_str().expect("explicit status");
        assert!(
            matches!(status, "mapped" | "intentional_omit"),
            "{id}: explicit exclude status must be mapped/intentional_omit, got {status}"
        );
        assert!(
            entry.get("f_tag").is_none(),
            "{id}: explicit exclude must not carry f_tag"
        );
        let rationale = entry["rationale"].as_str().expect("rationale");
        assert!(!rationale.trim().is_empty(), "{id}: rationale required");
        assert!(
            !registry.contains_key(id),
            "{id}: still in known_gap_registry"
        );
    }
    let closed_tags: BTreeSet<String> = expected_explicit
        .union(
            &["F1", "F2", "F3", "F6", "F8", "F10"]
                .into_iter()
                .map(str::to_string)
                .collect(),
        )
        .cloned()
        .collect();
    for entry in manifest["player_view_leaves"]
        .as_array()
        .expect("player_view_leaves")
        .iter()
        .chain(
            manifest["schema_fields"]
                .as_array()
                .expect("schema_fields")
                .iter(),
        )
    {
        if let Some(tag) = entry["f_tag"].as_str() {
            assert!(
                !closed_tags.contains(tag),
                "closed/resolved tag {tag} still attached to entry {}",
                entry
            );
        }
        if entry["status"].as_str() == Some("intentional_omit") {
            let note = entry["note"].as_str().unwrap_or("");
            assert!(
                !note.trim().is_empty(),
                "intentional_omit entry needs rationale note"
            );
        }
    }
    let leaves: BTreeMap<String, Value> = manifest["player_view_leaves"]
        .as_array()
        .expect("player_view_leaves")
        .iter()
        .map(|e| (e["path"].as_str().expect("path").to_string(), e.clone()))
        .collect();
    for path in [
        "current_round.hands_played",
        "current_round.discards_used",
        "current_round.cash_out",
        "consumable_usage.*",
        "game.last_tarot_planet",
    ] {
        assert_eq!(leaves[path]["status"], "mapped", "{path}");
        assert!(leaves[path]["f_tag"].is_null(), "{path}");
    }
    let schema_fields: BTreeMap<(String, String), Value> = manifest["schema_fields"]
        .as_array()
        .expect("schema_fields")
        .iter()
        .map(|e| {
            (
                (
                    e["struct"].as_str().expect("struct").to_string(),
                    e["field"].as_str().expect("field").to_string(),
                ),
                e.clone(),
            )
        })
        .collect();
    for field in [
        "round_hands_played",
        "round_discards_used",
        "round_cash_out",
        "usage_tarot",
        "usage_planet",
        "usage_spectral",
        "usage_all",
    ] {
        let entry = &schema_fields[&("StateSnapshot".to_string(), field.to_string())];
        assert_eq!(entry["status"], "mapped", "{field}");
        assert!(entry["f_tag"].is_null(), "{field}");
    }
}

#[test]
fn f6_f10_v11_global_extension_contract() {
    let rich = rich_selecting();
    let snap = extract_snapshot(&rich);
    assert_eq!(snap.round_hands_played, 2);
    assert_eq!(snap.round_discards_used, 3);
    assert_eq!(snap.round_cash_out, 12.0);
    assert_eq!(snap.usage_tarot, 1);
    assert_eq!(snap.usage_planet, 2);
    assert_eq!(snap.usage_spectral, 3);
    assert_eq!(snap.usage_all, 6);
    assert_eq!(snap.last_tarot_planet.as_deref(), Some("c_pluto"));
    let view = rich.player_view(KEY);
    assert_eq!(view["current_round"]["hands_played"], json!(2));
    assert_eq!(view["current_round"]["discards_used"], json!(3));
    assert_eq!(view["current_round"]["cash_out"], json!(12));
    assert_eq!(view["consumable_usage"]["all"], json!(6));

    let v10 = encode_entity_tokens_for(TokenVersion::V10ZeroDrop, &snap, None, None, None);
    let v11 = encode_entity_tokens_for(TokenVersion::V11ZeroDropP2, &snap, None, None, None);
    assert_eq!(v11.global_active().len(), GLOBAL_TOKEN_DIM_V11);
    assert_eq!(
        v11.global[..GLOBAL_TOKEN_DIM_V10],
        v10.global[..GLOBAL_TOKEN_DIM_V10]
    );
    assert_eq!(v11.group_active(), v10.group_active());
    assert_eq!(v11.cat_ids, v10.cat_ids);
    assert_eq!(v11.pad_mask, v10.pad_mask);
    assert_eq!(
        v11.global[176], 1.0,
        "prefix last_tarot_planet boolean unchanged"
    );
    assert_eq!(v11.global[211], 0.25);
    assert_eq!(v11.global[212], 0.5);
    assert!((v11.global[213] - (12.0f64.ln_1p() / 4.0) as f32).abs() < 1e-6);
    assert!((v11.global[214] - (1.0f64.ln_1p() / 4.0) as f32).abs() < 1e-6);
    assert!((v11.global[215] - (2.0f64.ln_1p() / 4.0) as f32).abs() < 1e-6);
    assert!((v11.global[216] - (3.0f64.ln_1p() / 4.0) as f32).abs() < 1e-6);
    assert!((v11.global[217] - (6.0f64.ln_1p() / 4.0) as f32).abs() < 1e-6);
    let onehot_base = GLOBAL_TOKEN_DIM_V10 + V11_ROUND_USAGE_FEAT_DIM;
    for (idx, key) in V11_TAROT_KEYS
        .iter()
        .chain(V11_PLANET_KEYS.iter())
        .enumerate()
    {
        let mut keyed = snap.clone();
        keyed.last_tarot_planet = Some((*key).to_string().into());
        let tokens =
            encode_entity_tokens_for(TokenVersion::V11ZeroDropP2, &keyed, None, None, None);
        for j in 0..V11_LAST_TAROT_PLANET_DIM {
            assert_eq!(
                tokens.global[onehot_base + j],
                if j == idx { 1.0 } else { 0.0 },
                "key {key} slot {j}"
            );
        }
        assert_eq!(tokens.global[176], 1.0);
    }
    let mut none = snap.clone();
    none.last_tarot_planet = None;
    let none_tokens =
        encode_entity_tokens_for(TokenVersion::V11ZeroDropP2, &none, None, None, None);
    assert_eq!(none_tokens.global[176], 0.0);
    assert!(
        none_tokens.global[onehot_base..onehot_base + V11_LAST_TAROT_PLANET_DIM]
            .iter()
            .all(|&v| v == 0.0)
    );
}

#[test]
fn reroll_boss_mask_pointer_macro_slot_alignment_contract() {
    let mut game = new_game("REROLL_BOSS_ALIGN");
    game.gs.dollars = 50.0;
    game.gs
        .sets
        .used_vouchers
        .insert(center_by_key("v_directors_cut").expect("directors cut"));
    let snap = extract_snapshot(&game);
    let mask = extract_action_mask(&game);
    let pm = extract_pointer_mask(&game);
    assert!(mask.can_reroll_boss);
    assert!(pm.allows_action_type(POINTER_ACT_REROLL_BOSS));
    assert_eq!(pm.entity_mask[POINTER_ACT_REROLL_BOSS], 0);
    assert_eq!(POINTER_ACT_REROLL_BOSS, 16);
    let amask = encode_macro_mask(&snap, &mask, None, NUM_MACRO_ACTIONS);
    assert!(amask[33], "macro slot 33 must align with RerollBoss");
    assert_eq!(canonical_op_for_macro(33), MacroOp::RerollBoss);
    assert_eq!(
        pointer_action_macro_op(POINTER_ACT_REROLL_BOSS),
        Some(MacroOp::RerollBoss)
    );

    // Director's Cut is single-use per run; Retcon remains reusable; affordability gates both.
    game.gs.round_resets.boss_rerolled = true;
    let after = extract_action_mask(&game);
    let after_pm = extract_pointer_mask(&game);
    assert!(!after.can_reroll_boss);
    assert!(!after_pm.allows_action_type(POINTER_ACT_REROLL_BOSS));
    game.gs
        .sets
        .used_vouchers
        .insert(center_by_key("v_retcon").expect("retcon"));
    let retcon = extract_action_mask(&game);
    assert!(retcon.can_reroll_boss);
    game.gs.dollars = 9.0;
    assert!(!extract_action_mask(&game).can_reroll_boss);
}

#[test]
fn state_snapshot_serialization_keys_are_declared() {
    let manifest: Value = serde_json::from_str(MANIFEST_JSON).expect("parse allowlist manifest");
    let declared: BTreeMap<String, BTreeSet<String>> = manifest["schema_fields"]
        .as_array()
        .expect("schema_fields")
        .iter()
        .fold(BTreeMap::new(), |mut acc, entry| {
            let struct_name = entry["struct"].as_str().expect("struct").to_string();
            let field = entry["field"].as_str().expect("field").to_string();
            acc.entry(struct_name).or_default().insert(field);
            acc
        });
    let snap = serde_json::to_value(extract_snapshot(&new_game("FIELD_SER_CHECK")))
        .expect("serialize snapshot");
    let top = snap.as_object().expect("snapshot object");
    let declared_top = declared
        .get("StateSnapshot")
        .expect("StateSnapshot declared");
    for key in top.keys() {
        assert!(
            declared_top.contains(key),
            "StateSnapshot serialized key {key:?} not declared in schema_fields"
        );
    }
    // Nested card/joker/blind structs serialize with their declared field names.
    for (key, struct_name) in [("blind", "BlindView")] {
        if let Some(obj) = snap.get(key).and_then(Value::as_object) {
            let want = declared.get(struct_name).expect("nested struct declared");
            for field in obj.keys() {
                assert!(
                    want.contains(field),
                    "{struct_name} serialized key {field:?} not declared"
                );
            }
        }
    }
}
