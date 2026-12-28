//! Public-view hydrate/reseed and multi-ante snapshot ring tests.

use std::collections::HashSet;

use balatro_core::PhaseKind;
use balatro_core::public_reseed::{
    PublicSnapshot, PublicSnapshotRing, RecentAnteRing, reseed_game_from_public_view,
    restore_game_from_public_view, restore_rollout_game_from_public_view,
};
use jackdaw_core::action::Action;
use jackdaw_core::card::{EditionKind, Facing, Seal};
use jackdaw_core::debug::{AddKey, AddSpec, SetField};
use jackdaw_core::game::Game;
use jackdaw_core::rebuild::{same_view, without_ids};
use jackdaw_core::run::RunSpec;
use jackdaw_data::{card_by_key, center_by_key, centers};

const KEY: u64 = 0x51A7_0B5E_55ED;

fn new_game(seed: &str) -> Game {
    Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: seed.to_owned(),
        challenge: None,
    })
    .expect("new run")
}

fn add_joker(game: &mut Game, key: &str, configure: impl FnOnce(&mut AddSpec)) {
    let mut spec = AddSpec::new(AddKey::Joker(center_by_key(key).expect("joker center")));
    configure(&mut spec);
    game.debug_add(&spec).expect("add joker");
}

fn add_consumable(game: &mut Game, key: &str) {
    let spec = AddSpec::new(AddKey::Consumable(
        center_by_key(key).expect("consumable center"),
    ));
    game.debug_add(&spec).expect("add consumable");
}

fn hidden_hand_fronts(game: &Game) -> Vec<Option<u8>> {
    game.gs
        .areas
        .hand()
        .iter()
        .map(|card| card.base.map(|base| base.front.0))
        .collect()
}

fn deck_fronts(game: &Game) -> Vec<Option<u8>> {
    game.gs
        .areas
        .deck()
        .iter()
        .map(|card| card.base.map(|base| base.front.0))
        .collect()
}

fn assert_same_public_view(expected: &serde_json::Value, game: &Game, context: &str) {
    let actual = game.player_view(KEY);
    assert!(
        same_view(expected, &actual),
        "{context}: public view differs:\nexpected {}\nactual   {}",
        without_ids(expected),
        without_ids(&actual)
    );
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

#[test]
fn public_state_round_and_shop_preserved_100_percent_after_reseed() {
    // Rich SelectingHand state: counters, stickers, consumables, vouchers, tags, enhancement,
    // seal, edition, face-down hand cards.
    let mut round = new_game("PUBLIC_ROUND_STATE");
    round.step(&Action::SelectBlind).expect("select blind");
    add_joker(&mut round, "j_joker", |spec| {
        spec.eternal = true;
        spec.edition = Some(EditionKind::Foil);
    });
    add_joker(&mut round, "j_half", |spec| {
        spec.perishable = Some(3.0);
        spec.rental = true;
    });
    add_joker(&mut round, "j_wee", |_| {});
    add_consumable(&mut round, "c_fool");
    add_consumable(&mut round, "c_pluto");
    let mut playing = AddSpec::new(AddKey::Playing(card_by_key("S_A").expect("card")));
    playing.enhancement = center_by_key("m_glass");
    playing.seal = Some(Seal::Red);
    round.debug_add(&playing).expect("add playing card");
    round.debug_set(SetField::Money(37.0));
    round.debug_set(SetField::Ante(3.0));
    round.debug_set(SetField::Round(7.0));
    round.debug_set(SetField::Hands(2.0));
    round.debug_set(SetField::Discards(1.0));
    round
        .gs
        .sets
        .used_vouchers
        .insert(center_by_key("v_hone").expect("voucher"));
    round.gs.tags.push(jackdaw_core::state::HeldTag::new(
        jackdaw_data::tag_by_key("tag_handy").expect("tag"),
    ));
    round
        .gs
        .sim
        .tag_history
        .push(jackdaw_data::tag_by_key("tag_handy").expect("tag"));
    let hand_ids: Vec<u32> = round.gs.areas.hand().iter().map(|c| c.sort_id).collect();
    for id in hand_ids.into_iter().take(2) {
        let card = round.gs.areas.card_mut(id).expect("hand card");
        card.facing = Facing::Back;
        card.wheel_flipped = true;
    }

    let key = 0x1234_5678_9ABC_DEF0;
    let snapshot = PublicSnapshot::capture(&round, key);
    assert_eq!(snapshot.ante(), 3);
    assert_eq!(snapshot.round(), 7);
    assert_eq!(snapshot.phase(), PhaseKind::SelectingHand);
    let expected_view = round.player_view(key);
    assert!(snapshot.matches_game(&round, key));
    assert_eq!(snapshot.view(), &expected_view);

    let parsed = PublicSnapshot::from_view(snapshot.view().clone()).expect("parse public view");
    assert_eq!(parsed.ante(), snapshot.ante());
    assert_eq!(parsed.round(), snapshot.round());
    assert_eq!(parsed.phase(), snapshot.phase());

    let restored_a = snapshot
        .restore("PUBLIC_RESTORE_SEED_A")
        .expect("restore A");
    let restored_b = snapshot
        .restore("PUBLIC_RESTORE_SEED_B")
        .expect("restore B");
    assert_same_public_view(&expected_view, &restored_a, "round restore A");
    assert_same_public_view(&expected_view, &restored_b, "round restore B");
    assert_eq!(
        without_ids(&restored_a.player_view(KEY)),
        without_ids(&restored_b.player_view(KEY)),
        "different seeds must preserve identical public views"
    );

    // In-place public reseed helper also preserves the public view.
    let mut target = new_game("PUBLIC_ROUND_TARGET");
    snapshot
        .restore_into(&mut target, "PUBLIC_TARGET_SEED")
        .expect("restore into");
    assert_same_public_view(&expected_view, &target, "restore_into");
    reseed_game_from_public_view(&mut target, "PUBLIC_TARGET_SEED_2").expect("reseed in place");
    assert_same_public_view(&expected_view, &target, "reseed in place");
    let direct = restore_game_from_public_view(snapshot.view(), "PUBLIC_DIRECT_SEED")
        .expect("direct restore");
    assert_same_public_view(&expected_view, &direct, "direct restore");

    // Shop state: public shop jokers/vouchers/boosters plus counters and a voucher redemption.
    let mut shop = new_game("PUBLIC_SHOP_STATE");
    enter_shop(&mut shop);
    add_joker(&mut shop, "j_greedy_joker", |_spec| {});
    let voucher_spec = AddSpec::new(AddKey::Voucher(
        center_by_key("v_antimatter").expect("voucher center"),
    ));
    shop.debug_add(&voucher_spec).expect("add shop voucher");
    shop.debug_set(SetField::Money(55.0));
    shop.debug_set(SetField::Ante(4.0));
    shop.debug_set(SetField::Round(11.0));
    shop.gs
        .sets
        .used_vouchers
        .insert(center_by_key("v_hone").expect("voucher center"));
    let shop_snapshot = PublicSnapshot::capture(&shop, key);
    assert_eq!(shop_snapshot.phase(), PhaseKind::Shop);
    assert_eq!(shop_snapshot.ante(), 4);
    assert_eq!(shop_snapshot.round(), 11);
    let shop_view = shop.player_view(key);
    assert!(shop_view.get("shop").is_some_and(|v| !v.is_null()));
    let restored_shop = shop_snapshot
        .restore("PUBLIC_SHOP_RESTORE_SEED")
        .expect("restore shop");
    assert_same_public_view(&shop_view, &restored_shop, "shop restore");
}

#[test]
fn hidden_face_down_draw_order_and_unrevealed_voucher_are_resampled_not_leaked() {
    let mut original = new_game("PUBLIC_HIDDEN_SOURCE");
    original.step(&Action::SelectBlind).expect("select blind");
    let hand_ids: Vec<u32> = original.gs.areas.hand().iter().map(|c| c.sort_id).collect();
    for id in hand_ids {
        let card = original.gs.areas.card_mut(id).expect("hand card");
        card.facing = Facing::Back;
        card.wheel_flipped = true;
    }
    let hidden_voucher = center_by_key("v_blank").expect("voucher");
    original.gs.current_round.voucher = Some(hidden_voucher);
    // Hidden future-pool / set state that the public view never shows.
    let hidden_used_joker = center_by_key("j_baron").expect("joker");
    original.gs.sets.used_jokers.insert(hidden_used_joker);
    let hidden_pending_pack = center_by_key("p_arcana_normal_1").expect("booster");
    original.gs.sim.pending_tag_packs.push(hidden_pending_pack);

    let original_view = original.player_view(KEY);
    let original_hidden = hidden_hand_fronts(&original);
    let original_deck = deck_fronts(&original);
    let original_voucher = original.gs.current_round.voucher;
    assert!(
        original_view["hand"]
            .as_array()
            .expect("hand array")
            .iter()
            .all(|card| card["key"].is_null()),
        "all hand cards must be hidden in the public view"
    );

    let snapshot = PublicSnapshot::capture_default(&original);
    let mut hidden_samples = Vec::new();
    let mut deck_samples = Vec::new();
    let mut voucher_samples = Vec::new();
    let mut snapshots = HashSet::new();

    for i in 0..16 {
        let seed = format!("PUBLIC_HIDDEN_SEED_{i}");
        let restored = snapshot.restore(&seed).expect("restore");
        assert_same_public_view(&original_view, &restored, &seed);
        let hidden = hidden_hand_fronts(&restored);
        let deck = deck_fronts(&restored);
        let voucher = restored.gs.current_round.voucher;
        assert_ne!(deck, original_deck, "{seed}: hidden draw order was leaked");
        assert!(
            !restored.gs.sets.used_jokers.contains(hidden_used_joker),
            "{seed}: hidden used_jokers state was leaked"
        );
        assert!(
            restored.gs.sim.pending_tag_packs.is_empty(),
            "{seed}: hidden pending tag packs were leaked"
        );
        snapshots.insert(restored.snapshot().to_string());
        hidden_samples.push(hidden);
        deck_samples.push(deck);
        voucher_samples.push(voucher);
    }

    assert!(
        hidden_samples
            .iter()
            .any(|sample| sample != &original_hidden),
        "restored face-down card identities must not be fixed to the original hidden state"
    );
    assert!(
        hidden_samples
            .iter()
            .any(|sample| sample != &hidden_samples[0]),
        "different seeds must vary hidden face-down card identities"
    );
    assert!(
        voucher_samples
            .iter()
            .any(|sample| sample != &original_voucher),
        "reseeded unrevealed voucher must not stay fixed to the original"
    );
    assert!(
        voucher_samples
            .iter()
            .any(|sample| sample != &voucher_samples[0]),
        "different seeds must vary the unrevealed voucher"
    );
    assert!(
        deck_samples.iter().any(|sample| sample != &deck_samples[0]),
        "different seeds must vary the hidden draw order"
    );
    assert!(
        snapshots.len() > 1,
        "different seeds must vary hidden state"
    );

    // Deterministic given the same public view and new seed.
    let a = snapshot
        .restore("PUBLIC_HIDDEN_DETERMINISTIC")
        .expect("restore a");
    let b = snapshot
        .restore("PUBLIC_HIDDEN_DETERMINISTIC")
        .expect("restore b");
    assert_eq!(a.snapshot(), b.snapshot());
    assert_same_public_view(&original_view, &a, "deterministic restore");
}

#[test]
fn rollout_restore_preserves_public_view_and_resamples_hidden_state_deterministically() {
    let mut original = new_game("PUBLIC_ROLLOUT_SOURCE");
    original.step(&Action::SelectBlind).expect("select blind");
    add_joker(&mut original, "j_joker", |spec| {
        spec.eternal = true;
    });
    let hand_ids: Vec<u32> = original.gs.areas.hand().iter().map(|c| c.sort_id).collect();
    for id in hand_ids.into_iter().take(3) {
        let card = original.gs.areas.card_mut(id).expect("hand card");
        card.facing = Facing::Back;
        card.wheel_flipped = true;
    }
    // Hidden future-pool / voucher state must not survive into rollout restores.
    original.gs.current_round.voucher = Some(center_by_key("v_blank").expect("voucher"));
    original
        .gs
        .sets
        .used_jokers
        .insert(center_by_key("j_baron").expect("joker"));
    original
        .gs
        .sim
        .pending_tag_packs
        .push(center_by_key("p_arcana_normal_1").expect("booster"));
    let expected_view = original.player_view(KEY);
    let original_deck = deck_fronts(&original);
    let original_hidden = hidden_hand_fronts(&original);
    let original_voucher = original.gs.current_round.voucher;

    let snapshot = PublicSnapshot::capture(&original, KEY);
    let snapshot_json = snapshot.view_json().expect("serialize snapshot view");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&snapshot_json).expect("parse view json"),
        expected_view
    );

    let mut deck_samples = Vec::new();
    let mut hidden_samples = Vec::new();
    let mut voucher_samples = Vec::new();
    let mut snapshots = HashSet::new();
    for i in 0..12 {
        let seed = format!("PUBLIC_ROLLOUT_SEED_{i}");
        let restored = snapshot
            .restore_for_rollout(&seed)
            .expect("restore_for_rollout");
        assert_same_public_view(&expected_view, &restored, &seed);
        let deck = deck_fronts(&restored);
        let hidden = hidden_hand_fronts(&restored);
        let voucher = restored.gs.current_round.voucher;
        assert_ne!(
            deck, original_deck,
            "{seed}: rollout restore leaked deck order"
        );
        assert!(
            !restored
                .gs
                .sets
                .used_jokers
                .contains(center_by_key("j_baron").unwrap()),
            "{seed}: rollout restore leaked hidden used jokers"
        );
        assert!(
            restored.gs.sim.pending_tag_packs.is_empty(),
            "{seed}: rollout restore leaked hidden pending packs"
        );
        assert!(
            voucher != original_voucher || i > 0,
            "{seed}: rollout restore never resampled the unrevealed voucher"
        );
        snapshots.insert(restored.snapshot().to_string());
        deck_samples.push(deck);
        hidden_samples.push(hidden);
        voucher_samples.push(voucher);
    }
    assert!(
        hidden_samples.iter().any(|s| s != &original_hidden),
        "rollout restore face-down cards must not stay fixed to the original hidden state"
    );
    assert!(
        hidden_samples.iter().any(|s| s != &hidden_samples[0]),
        "different rollout seeds must vary hidden face-down card identities"
    );
    assert!(
        deck_samples.iter().any(|s| s != &deck_samples[0]),
        "different rollout seeds must vary the hidden draw order"
    );
    assert!(
        voucher_samples.iter().any(|s| s != &voucher_samples[0]),
        "different rollout seeds must vary the unrevealed voucher"
    );
    assert!(
        snapshots.len() > 1,
        "rollout restores must vary hidden state"
    );

    // Deterministic for the same public snapshot + world seed, including direct JSON restore.
    let a = snapshot
        .restore_for_rollout("PUBLIC_ROLLOUT_DETERMINISTIC")
        .expect("restore a");
    let b = snapshot
        .restore_for_rollout("PUBLIC_ROLLOUT_DETERMINISTIC")
        .expect("restore b");
    assert_eq!(a.snapshot(), b.snapshot());
    assert_same_public_view(&expected_view, &a, "deterministic rollout restore");
    let parsed_view: serde_json::Value = serde_json::from_str(&snapshot_json).expect("parse");
    let direct =
        restore_rollout_game_from_public_view(&parsed_view, "PUBLIC_ROLLOUT_DETERMINISTIC")
            .expect("direct rollout restore");
    assert_eq!(a.snapshot(), direct.snapshot());
    assert_same_public_view(&expected_view, &direct, "direct rollout restore");
}

#[test]
fn multi_ante_ring_stores_only_recent_three_and_restores_public_views() {
    let mut ring = PublicSnapshotRing::<3>::new();
    assert_eq!(ring.capacity(), 3);
    assert!(ring.is_empty());
    assert_eq!(ring.evicted(), 0);
    assert!(ring.newest().is_none());
    assert!(ring.oldest().is_none());

    let mut views = Vec::new();
    for ante in 2..=5 {
        let mut game = new_game(&format!("PUBLIC_RING_{ante}"));
        game.debug_set(SetField::Ante(f64::from(ante)));
        views.push((ante, game.player_view(KEY)));
        let pushed = ring.capture_and_push(&game, KEY).expect("capture_and_push");
        assert_eq!(pushed.ante(), ante);
    }
    assert_eq!(ring.len(), 3, "recent 3 Ante snapshots are kept");
    assert_eq!(ring.evicted(), 1, "oldest Ante 2 snapshot was evicted");
    let antes: Vec<u32> = ring.iter().map(PublicSnapshot::ante).collect();
    assert_eq!(antes, vec![3, 4, 5]);
    assert_eq!(ring.oldest().map(PublicSnapshot::ante), Some(3));
    assert_eq!(ring.newest().map(PublicSnapshot::ante), Some(5));
    assert_eq!(ring.get(0).map(PublicSnapshot::ante), Some(3));
    assert_eq!(ring.get(2).map(PublicSnapshot::ante), Some(5));
    assert!(ring.get(3).is_none());

    let restored = ring
        .restore(0, "PUBLIC_RING_SEED")
        .expect("restore ring[0]");
    assert_same_public_view(&views[1].1, &restored, "ring restore ante 3");
    let newest = ring
        .restore_newest("PUBLIC_RING_SEED_2")
        .expect("newest exists")
        .expect("restore newest");
    assert_same_public_view(&views[3].1, &newest, "ring restore newest ante 5");
    assert!(ring.restore(3, "PUBLIC_RING_SEED_3").is_err());

    // Ante-transition recording only captures when the public ante changes.
    let mut transition_ring = PublicSnapshotRing::<3>::new();
    let mut game = new_game("PUBLIC_TRANSITION");
    game.debug_set(SetField::Ante(2.0));
    assert!(transition_ring.record_ante_if_changed(&game, KEY).is_some());
    assert!(transition_ring.record_ante_if_changed(&game, KEY).is_none());
    assert_eq!(transition_ring.len(), 1);
    game.debug_set(SetField::Ante(3.0));
    assert!(transition_ring.record_ante_if_changed(&game, KEY).is_some());
    assert_eq!(transition_ring.len(), 2);

    let mut cleared = RecentAnteRing::default();
    assert_eq!(cleared.capacity(), 3);
    assert!(cleared.is_empty());
    cleared.capture_and_push(&game, KEY);
    assert_eq!(cleared.len(), 1);
    cleared.clear();
    assert!(cleared.is_empty());

    // Zero-capacity ring is a strict no-op (opt-in, no retained snapshots).
    let mut zero = PublicSnapshotRing::<0>::new();
    assert!(zero.capture_and_push(&game, KEY).is_none());
    assert!(zero.is_empty());
    assert_eq!(zero.evicted(), 1);
    assert!(zero.restore_newest("ANY").is_none());
}

#[test]
fn recent_ante_ring_keeps_older_antes_across_same_ante_rounds_and_clears_on_new_episode() {
    let mut ring = RecentAnteRing::new();
    let mut views = Vec::new();
    for ante in 2..=4 {
        let mut game = new_game(&format!("PUBLIC_ANTE_ROUNDS_{ante}"));
        game.debug_set(SetField::Ante(f64::from(ante)));
        game.debug_set(SetField::Round(1.0));
        views.push((ante, game.player_view(KEY)));
        ring.record_ante_if_changed(&game, KEY)
            .expect("first snapshot of each ante");
    }
    assert_eq!(ring.len(), 3);
    assert_eq!(ring.evicted(), 0);

    // Repeated rounds/branch points in the same Ante must not push or evict older Antes.
    let mut same_ante = new_game("PUBLIC_ANTE_4_REPEAT");
    same_ante.debug_set(SetField::Ante(4.0));
    for round in 2..=6 {
        same_ante.debug_set(SetField::Round(f64::from(round)));
        assert!(
            ring.record_ante_if_changed(&same_ante, KEY).is_none(),
            "round {round} in Ante 4 must not create a duplicate snapshot"
        );
    }
    assert_eq!(ring.len(), 3);
    assert_eq!(
        ring.evicted(),
        0,
        "older Antes must not be prematurely evicted"
    );
    assert_eq!(
        ring.iter().map(PublicSnapshot::ante).collect::<Vec<_>>(),
        vec![2, 3, 4]
    );
    let restored_ante_2 = ring
        .restore(0, "PUBLIC_ANTE_SEED")
        .expect("restore oldest retained Ante");
    assert_same_public_view(&views[0].1, &restored_ante_2, "retained Ante 2 view");

    // A new Ante evicts only the oldest Ante (FIFO), retaining the recent three Antes.
    same_ante.debug_set(SetField::Ante(5.0));
    same_ante.debug_set(SetField::Round(1.0));
    assert!(ring.record_ante_if_changed(&same_ante, KEY).is_some());
    assert_eq!(ring.len(), 3);
    assert_eq!(ring.evicted(), 1);
    assert_eq!(
        ring.iter().map(PublicSnapshot::ante).collect::<Vec<_>>(),
        vec![3, 4, 5]
    );

    // Raw capture_and_push is FIFO and may evict within one Ante; documented behavior.
    let mut raw = PublicSnapshotRing::<2>::new();
    let mut raw_game = new_game("PUBLIC_RAW_SAME_ANTE");
    raw_game.debug_set(SetField::Ante(4.0));
    for round in 1..=3 {
        raw_game.debug_set(SetField::Round(f64::from(round)));
        raw.capture_and_push(&raw_game, KEY).expect("raw push");
    }
    assert_eq!(raw.len(), 2);
    assert_eq!(raw.evicted(), 1);

    // New-episode reset uses explicit clear() so prior-run snapshots cannot remain.
    ring.clear();
    assert!(ring.is_empty());
    assert!(ring.newest().is_none());
    assert!(ring.restore_newest("PUBLIC_ANTE_SEED_2").is_none());
    assert_eq!(ring.capacity(), 3);
    let mut new_episode = new_game("PUBLIC_NEW_EPISODE");
    new_episode.debug_set(SetField::Ante(2.0));
    ring.record_ante_if_changed(&new_episode, KEY)
        .expect("new episode first snapshot");
    assert_eq!(ring.len(), 1);
    assert_eq!(ring.newest().map(PublicSnapshot::ante), Some(2));
    assert!(
        ring.newest()
            .is_some_and(|snap| !same_view(snap.view(), &views[0].1)),
        "new episode ring must not contain prior-run snapshot state"
    );
}

#[test]
fn recent_ante_ring_records_rollback_back_to_existing_ante_label() {
    let mut ring = RecentAnteRing::new();
    let mut game = new_game("PUBLIC_ANTE_ROLLBACK");
    game.debug_set(SetField::Ante(3.0));
    game.debug_set(SetField::Round(5.0));
    game.debug_set(SetField::Money(10.0));
    ring.record_ante_if_changed(&game, KEY)
        .expect("initial Ante 3 capture");
    let ante3_old = ring.newest().expect("old Ante 3").view().clone();
    assert_eq!(ring.newest().map(PublicSnapshot::ante), Some(3));

    game.debug_set(SetField::Ante(4.0));
    game.debug_set(SetField::Round(6.0));
    game.debug_set(SetField::Money(20.0));
    ring.record_ante_if_changed(&game, KEY)
        .expect("Ante 4 capture");
    assert_eq!(ring.newest().map(PublicSnapshot::ante), Some(4));

    // Ante rollback (Hieroglyph/Petroglyph) back to an already-stored label must capture the
    // rolled-back state instead of treating the Ante label as unchanged.
    game.debug_set(SetField::Ante(3.0));
    game.debug_set(SetField::Round(7.0));
    game.debug_set(SetField::Money(30.0));
    ring.record_ante_if_changed(&game, KEY)
        .expect("rollback Ante 3 capture");
    assert_eq!(ring.len(), 3);
    assert_eq!(ring.evicted(), 0);
    assert_eq!(
        ring.iter().map(PublicSnapshot::ante).collect::<Vec<_>>(),
        vec![3, 4, 3]
    );
    let rolled = ring.newest().expect("rolled-back Ante 3");
    assert_eq!(rolled.ante(), 3);
    assert_eq!(rolled.round(), 7);
    assert_ne!(rolled.view(), &ante3_old);
    assert!(same_view(rolled.view(), &game.player_view(KEY)));
    let restored = ring
        .restore_newest("PUBLIC_ANTE_ROLLBACK_SEED")
        .expect("newest exists")
        .expect("restore rolled-back newest");
    assert_same_public_view(rolled.view(), &restored, "rolled-back Ante 3 restore");
}

#[test]
fn public_snapshot_from_view_rejects_malformed_documents() {
    let mut bad = new_game("PUBLIC_BAD_VIEW").player_view(KEY);
    bad["format"] = serde_json::json!("jackdaw.player_view/0");
    assert!(PublicSnapshot::from_view(bad).is_err());
    let mut bad = new_game("PUBLIC_BAD_VIEW").player_view(KEY);
    bad["phase"] = serde_json::json!("not_a_phase");
    assert!(PublicSnapshot::from_view(bad).is_err());
    let mut bad = new_game("PUBLIC_BAD_VIEW").player_view(KEY);
    bad["game"]["ante"] = serde_json::json!("three");
    assert!(PublicSnapshot::from_view(bad).is_err());
    // Ensure the API remains usable after malformed inputs.
    let mut game = new_game("PUBLIC_VALID_VIEW");
    game.step(&Action::SelectBlind).expect("select blind");
    let snap = PublicSnapshot::from_view(game.player_view(KEY)).expect("valid view");
    assert_eq!(snap.phase(), PhaseKind::SelectingHand);
    let restored = snap.restore("PUBLIC_VALID_SEED").expect("restore valid");
    assert_same_public_view(&game.player_view(KEY), &restored, "valid restore");
}
