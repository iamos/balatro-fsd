//! Canonical JSON input/output schema shared by jackdaw-balatro, balatro-infer, and Lua bridge.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const SCHEMA_VERSION: &str = "1.0.0";

/// Execution authority mode layered on top of the unified FSD decision core.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationMode {
    /// Advisory HUD only: recommends actions/scores without executing anything.
    Advisor,
    /// Combat autopilot: executes hand plays, discards, and joker swaps; user handles shop/blinds.
    Autopilot,
    /// Full Self-Driving: executes all legal phases autonomously.
    Fsd,
}

/// Normalized Balatro decision phase (`G.STATE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseKind {
    BlindSelect,
    SelectingHand,
    RoundEval,
    Shop,
    PackOpening,
    GameOver,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BlindView {
    #[serde(default)]
    pub key: Option<Cow<'static, str>>,
    pub name: Cow<'static, str>,
    pub slot: Option<Cow<'static, str>>,
    pub chips_required: f64,
    pub is_boss: bool,
    pub disabled: bool,
    /// The Mouth: exact hand type locked by the first played hand, when known.
    #[serde(default)]
    pub mouth_hand: Option<Cow<'static, str>>,
    /// The Eye: exact hand types already played/recorded this round.
    #[serde(default)]
    pub eye_hands: Vec<Cow<'static, str>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CardView {
    pub index: usize,
    pub sort_id: u32,
    pub rank: Option<Cow<'static, str>>,
    pub suit: Option<Cow<'static, str>>,
    pub enhancement: Option<Cow<'static, str>>,
    pub edition: Option<Cow<'static, str>>,
    pub seal: Option<Cow<'static, str>>,
    pub debuffed: bool,
    pub forced_selection: bool,
    pub base_chips: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JokerView {
    pub index: usize,
    pub sort_id: u32,
    pub key: Cow<'static, str>,
    pub name: Cow<'static, str>,
    pub edition: Option<Cow<'static, str>>,
    pub sell_cost: i64,
    pub eternal: bool,
    pub perishable: bool,
    pub rental: bool,
    pub debuffed: bool,
    #[serde(default)]
    pub chips_val: f64,
    #[serde(default)]
    pub mult_val: f64,
    #[serde(default)]
    pub x_mult_val: f64,
    #[serde(default)]
    pub is_scaling: bool,
    #[serde(default)]
    pub scaling_counter: f64,
    /// Remaining `ability.perish_tally` rounds for a Perishable sticker (`0` otherwise).
    #[serde(default)]
    pub perish_tally: f64,
    /// Public `ability` numeric fields (F2 zero-drop: preserved 1:1 from PlayerView).
    #[serde(default)]
    pub mult: f64,
    #[serde(default)]
    pub h_mult: f64,
    #[serde(default)]
    pub h_x_mult: f64,
    #[serde(default)]
    pub h_dollars: f64,
    #[serde(default)]
    pub p_dollars: f64,
    #[serde(default)]
    pub t_mult: f64,
    #[serde(default)]
    pub t_chips: f64,
    #[serde(default)]
    pub x_mult: f64,
    #[serde(default)]
    pub h_size: f64,
    #[serde(default)]
    pub d_size: f64,
    #[serde(default)]
    pub extra_value: f64,
    #[serde(default)]
    pub perma_bonus: f64,
    #[serde(default)]
    pub bonus: f64,
    #[serde(default)]
    pub hands_played_at_create: f64,
    #[serde(default)]
    pub extra: Option<Value>,
    #[serde(default)]
    pub forced_selection: bool,
    #[serde(default)]
    pub invis_rounds: Option<f64>,
    #[serde(default)]
    pub caino_xmult: Option<f64>,
    #[serde(default)]
    pub yorick_discards: Option<f64>,
    #[serde(default)]
    pub burnt_hand: Option<f64>,
    #[serde(default)]
    pub loyalty_remaining: Option<f64>,
    #[serde(default)]
    pub to_do_poker_hand: Option<Cow<'static, str>>,
    #[serde(default)]
    pub couponed: bool,
    #[serde(default)]
    pub played_this_ante: bool,
    #[serde(default)]
    pub perma_debuff: bool,
    #[serde(default)]
    pub queue_negative_removal: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConsumableView {
    pub index: usize,
    pub sort_id: u32,
    pub key: Cow<'static, str>,
    pub name: Cow<'static, str>,
    pub set: Cow<'static, str>,
    pub sell_cost: i64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShopItemView {
    pub index: usize,
    pub key: Cow<'static, str>,
    pub name: Cow<'static, str>,
    pub set: Cow<'static, str>,
    pub cost: i64,
    pub edition: Option<Cow<'static, str>>,
    #[serde(default)]
    pub chips_val: f64,
    #[serde(default)]
    pub mult_val: f64,
    #[serde(default)]
    pub x_mult_val: f64,
    #[serde(default)]
    pub is_scaling: bool,
    #[serde(default)]
    pub scaling_counter: f64,
    #[serde(default)]
    pub eternal: bool,
    #[serde(default)]
    pub perishable: bool,
    #[serde(default)]
    pub rental: bool,
    /// Remaining `ability.perish_tally` rounds for a Perishable sticker (`0` otherwise).
    #[serde(default)]
    pub perish_tally: f64,
    /// Playing-card rank name (`"Ace"`, `"10"`, ...) for Standard/Enhanced pack cards.
    #[serde(default)]
    pub rank: Option<Cow<'static, str>>,
    /// Playing-card suit name (`"Hearts"`, ...) for Standard/Enhanced pack cards.
    #[serde(default)]
    pub suit: Option<Cow<'static, str>>,
    /// Playing-card base chips (rank nominal + bonus/perma_bonus).
    #[serde(default)]
    pub base_chips: f64,
    /// True for `Default`/`Enhanced` playing cards (including Standard Pack offers).
    #[serde(default)]
    pub is_playing_card: bool,
    /// Playing-card enhancement key (`m_bonus`, ...) for Standard/Enhanced pack cards.
    #[serde(default)]
    pub enhancement: Option<Cow<'static, str>>,
    /// Playing-card seal name for Standard/Enhanced pack cards.
    #[serde(default)]
    pub seal: Option<Cow<'static, str>>,
    /// Public `ability` numeric fields (F2 zero-drop: preserved 1:1 from PlayerView).
    #[serde(default)]
    pub mult: f64,
    #[serde(default)]
    pub h_mult: f64,
    #[serde(default)]
    pub h_x_mult: f64,
    #[serde(default)]
    pub h_dollars: f64,
    #[serde(default)]
    pub p_dollars: f64,
    #[serde(default)]
    pub t_mult: f64,
    #[serde(default)]
    pub t_chips: f64,
    #[serde(default)]
    pub x_mult: f64,
    #[serde(default)]
    pub h_size: f64,
    #[serde(default)]
    pub d_size: f64,
    #[serde(default)]
    pub extra_value: f64,
    #[serde(default)]
    pub perma_bonus: f64,
    #[serde(default)]
    pub bonus: f64,
    #[serde(default)]
    pub hands_played_at_create: f64,
    #[serde(default)]
    pub extra: Option<Value>,
    #[serde(default)]
    pub forced_selection: bool,
    #[serde(default)]
    pub invis_rounds: Option<f64>,
    #[serde(default)]
    pub caino_xmult: Option<f64>,
    #[serde(default)]
    pub yorick_discards: Option<f64>,
    #[serde(default)]
    pub burnt_hand: Option<f64>,
    #[serde(default)]
    pub loyalty_remaining: Option<f64>,
    #[serde(default)]
    pub to_do_poker_hand: Option<Cow<'static, str>>,
    #[serde(default)]
    pub couponed: bool,
    #[serde(default)]
    pub played_this_ante: bool,
    #[serde(default)]
    pub perma_debuff: bool,
    #[serde(default)]
    pub queue_negative_removal: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub struct PokerHandView {
    pub name: Cow<'static, str>,
    pub level: u32,
    pub chips: f64,
    pub mult: f64,
    pub played: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct DeckSummaryView {
    /// `[Hearts, Diamonds, Clubs, Spades]` counts across the full deck (`AreaId::PLAYING`).
    pub suit_counts: [usize; 4],
    pub face_cards: usize,
    pub aces: usize,
    pub enhanced_cards: usize,
    pub steel_cards: usize,
    pub glass_cards: usize,
    pub gold_cards: usize,
    pub edition_cards: usize,
    pub seal_cards: usize,
    /// `[2..=Ace]` rank counts across the full deck (`AreaId::PLAYING`).
    #[serde(default)]
    pub full_deck_rank_counts: [usize; 13],
    /// `[Hearts, Diamonds, Clubs, Spades]` counts remaining in the draw pile (`AreaId::Deck`).
    #[serde(default)]
    pub remaining_suit_counts: [usize; 4],
    /// `[2..=Ace]` rank counts remaining in the draw pile (`AreaId::Deck`).
    #[serde(default)]
    pub remaining_rank_counts: [usize; 13],
    /// v8 full-deck breakdowns: `[m_bonus, m_mult, m_wild, m_glass, m_steel, m_stone, m_gold, m_lucky]`.
    #[serde(default)]
    pub full_enhancement_counts: [usize; 8],
    /// v8 full-deck seal counts: `[red, blue, purple, gold]`.
    #[serde(default)]
    pub full_seal_counts: [usize; 4],
    /// v8 full-deck edition counts: `[foil, holo, polychrome, negative]`.
    #[serde(default)]
    pub full_edition_counts: [usize; 4],
    /// v8 remaining draw-pile breakdowns (same canonical order as the full deck).
    #[serde(default)]
    pub remaining_enhancement_counts: [usize; 8],
    #[serde(default)]
    pub remaining_seal_counts: [usize; 4],
    #[serde(default)]
    pub remaining_edition_counts: [usize; 4],
}

/// Canonical observable game state shared between simulator and live Steamodded client.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateSnapshot {
    pub schema_version: Cow<'static, str>,
    pub phase: PhaseKind,
    pub ante: u32,
    pub round: u32,
    pub stake: u8,
    pub won: bool,
    #[serde(default)]
    pub dollars: i64,
    #[serde(default = "default_interest_cap")]
    pub interest_cap: i64,
    #[serde(default = "default_reroll_cost")]
    pub reroll_cost: i64,
    pub hands_left: u32,
    pub discards_left: u32,
    pub chips: f64,
    pub blind_chips: f64,
    pub blind: Option<BlindView>,
    pub hand: Vec<CardView>,
    pub jokers: Vec<JokerView>,
    #[serde(default = "default_joker_limit")]
    pub joker_limit: usize,
    pub consumables: Vec<ConsumableView>,
    #[serde(default = "default_consumable_limit")]
    pub consumable_limit: usize,
    pub shop_items: Vec<ShopItemView>,
    pub shop_vouchers: Vec<ShopItemView>,
    pub shop_boosters: Vec<ShopItemView>,
    pub pack_cards: Vec<ShopItemView>,
    pub deck_remaining: usize,
    pub deck_total: usize,
    #[serde(default)]
    pub poker_hands: Vec<PokerHandView>,
    #[serde(default)]
    pub deck_summary: DeckSummaryView,
    #[serde(default)]
    pub upcoming_boss_key: Option<Cow<'static, str>>,
    #[serde(default)]
    pub blind_tags: Vec<Option<Cow<'static, str>>>,
    /// Orbital Tag selected hands for the current ante's Small/Big/Boss blinds (F8).
    /// Exposed only when the matching skip tag is `tag_orbital`, mirroring PlayerView `blinds()`.
    #[serde(default)]
    pub orbital_hand_small: Option<Cow<'static, str>>,
    #[serde(default)]
    pub orbital_hand_big: Option<Cow<'static, str>>,
    #[serde(default)]
    pub orbital_hand_boss: Option<Cow<'static, str>>,
    #[serde(default)]
    pub used_vouchers: Vec<Cow<'static, str>>,
    #[serde(default)]
    pub free_rerolls: u32,
    #[serde(default)]
    pub held_tags: Vec<Cow<'static, str>>,
    #[serde(default)]
    pub blind_on_deck: Option<Cow<'static, str>>,
    #[serde(default)]
    pub pack_choices_left: u32,
    #[serde(default)]
    pub last_tarot_planet: Option<Cow<'static, str>>,
    #[serde(default)]
    pub round_played_hands: Vec<bool>,
    #[serde(default)]
    pub most_played_hand: Option<Cow<'static, str>>,
    #[serde(default)]
    pub round_idol_suit: Option<Cow<'static, str>>,
    #[serde(default)]
    pub round_idol_rank: Option<Cow<'static, str>>,
    #[serde(default)]
    pub round_mail_rank: Option<Cow<'static, str>>,
    #[serde(default)]
    pub round_ancient_suit: Option<Cow<'static, str>>,
    #[serde(default)]
    pub round_castle_suit: Option<Cow<'static, str>>,
    #[serde(default)]
    pub skips: u32,
    #[serde(default)]
    pub hands_played: u32,
    #[serde(default)]
    pub unused_discards: u32,
    #[serde(default = "default_hand_size")]
    pub hand_size: u32,
    #[serde(default)]
    pub bankrupt_at: i64,
    #[serde(default)]
    pub shop_free: bool,
    #[serde(default)]
    pub back: Cow<'static, str>,
    /// Stake modifier flags (`G.GAME.modifiers`, populated by `apply_stake`).
    #[serde(default)]
    pub no_blind_reward_small: bool,
    #[serde(default)]
    pub stake_scaling: f64,
    #[serde(default)]
    pub enable_eternals_in_shop: bool,
    #[serde(default)]
    pub enable_perishables_in_shop: bool,
    #[serde(default)]
    pub enable_rentals_in_shop: bool,
    /// `G.GAME.modifiers.no_interest` (Green Deck): interest is disabled.
    #[serde(default = "default_no_interest")]
    pub no_interest: bool,
    /// `G.GAME.interest_amount` (default `1`, raised by To the Moon).
    #[serde(default = "default_interest_amount")]
    pub interest_amount: i32,
    /// `G.GAME.rental_rate` (default `3`): dollars deducted per Rental card at round end.
    #[serde(default = "default_rental_rate")]
    pub rental_rate: i32,
    /// `G.GAME.starting_params.ante_scaling` (Plasma Deck uses `2.0`).
    #[serde(default = "default_ante_scaling")]
    pub ante_scaling: f64,
    /// `G.GAME.modifiers.money_per_hand` (default `1`).
    #[serde(default = "default_money_per_hand")]
    pub money_per_hand: i32,
    /// `G.GAME.modifiers.money_per_discard` (default `0`).
    #[serde(default = "default_money_per_discard")]
    pub money_per_discard: i32,
    /// `G.GAME.spectral_rate` (Ghost Deck starting spectral rate).
    #[serde(default = "default_spectral_rate")]
    pub spectral_rate: f64,
    /// `G.GAME.current_round.hands_played` (F6 public round counter; v11).
    #[serde(default)]
    pub round_hands_played: u32,
    /// `G.GAME.current_round.discards_used` (F6 public round counter; v11).
    #[serde(default)]
    pub round_discards_used: u32,
    /// `G.GAME.sim.pending_cashout` (F6 public Cash Out payout; v11).
    #[serde(default)]
    pub round_cash_out: f64,
    /// `G.GAME.consumeable_usage.totals["tarot"]` (F6 public usage counter; v11).
    #[serde(default)]
    pub usage_tarot: u32,
    /// `G.GAME.consumeable_usage.totals["planet"]` (F6 public usage counter; v11).
    #[serde(default)]
    pub usage_planet: u32,
    /// `G.GAME.consumeable_usage.totals["spectral"]` (F6 public usage counter; v11).
    #[serde(default)]
    pub usage_spectral: u32,
    /// `G.GAME.consumeable_usage.totals["all"]` (F6 public usage counter; v11).
    #[serde(default)]
    pub usage_all: u32,
}

impl Default for StateSnapshot {
    fn default() -> Self {
        Self {
            schema_version: Cow::Borrowed(SCHEMA_VERSION),
            phase: PhaseKind::GameOver,
            ante: 0,
            round: 0,
            stake: 0,
            won: false,
            dollars: 0,
            interest_cap: 0,
            reroll_cost: 0,
            hands_left: 0,
            discards_left: 0,
            chips: 0.0,
            blind_chips: 0.0,
            blind: None,
            hand: Vec::new(),
            jokers: Vec::new(),
            joker_limit: 0,
            consumables: Vec::new(),
            consumable_limit: 0,
            shop_items: Vec::new(),
            shop_vouchers: Vec::new(),
            shop_boosters: Vec::new(),
            pack_cards: Vec::new(),
            deck_remaining: 0,
            deck_total: 0,
            poker_hands: Vec::new(),
            deck_summary: DeckSummaryView::default(),
            upcoming_boss_key: None,
            blind_tags: Vec::new(),
            orbital_hand_small: None,
            orbital_hand_big: None,
            orbital_hand_boss: None,
            used_vouchers: Vec::new(),
            free_rerolls: 0,
            held_tags: Vec::new(),
            blind_on_deck: None,
            pack_choices_left: 0,
            last_tarot_planet: None,
            round_played_hands: Vec::new(),
            most_played_hand: None,
            round_idol_suit: None,
            round_idol_rank: None,
            round_mail_rank: None,
            round_ancient_suit: None,
            round_castle_suit: None,
            skips: 0,
            hands_played: 0,
            unused_discards: 0,
            hand_size: 0,
            bankrupt_at: 0,
            shop_free: false,
            back: Cow::Borrowed(""),
            no_blind_reward_small: false,
            stake_scaling: 0.0,
            enable_eternals_in_shop: false,
            enable_perishables_in_shop: false,
            enable_rentals_in_shop: false,
            no_interest: false,
            interest_amount: 0,
            rental_rate: 0,
            ante_scaling: 1.0,
            money_per_hand: 0,
            money_per_discard: 0,
            spectral_rate: 0.0,
            round_hands_played: 0,
            round_discards_used: 0,
            round_cash_out: 0.0,
            usage_tarot: 0,
            usage_planet: 0,
            usage_spectral: 0,
            usage_all: 0,
        }
    }
}

impl Default for ActionMask {
    fn default() -> Self {
        Self {
            phase: PhaseKind::GameOver,
            can_select_blind: false,
            can_skip_blind: false,
            can_reroll_boss: false,
            can_play_hand: false,
            can_discard: false,
            hand_size: 0,
            forced_hand_indices: Vec::new(),
            can_cash_out: false,
            can_reroll: false,
            can_next_round: false,
            buyable_shop_indices: Vec::new(),
            redeemable_voucher_indices: Vec::new(),
            openable_booster_indices: Vec::new(),
            sellable_joker_indices: Vec::new(),
            sellable_consumable_indices: Vec::new(),
            usable_consumable_indices: Vec::new(),
            usable_consumable_choices: Vec::new(),
            buy_and_use_choices: Vec::new(),
            pickable_pack_indices: Vec::new(),
            pickable_pack_choices: Vec::new(),
            can_skip_pack: false,
            legal_action_count: 0,
        }
    }
}

fn default_hand_size() -> u32 {
    8
}

fn default_no_interest() -> bool {
    false
}

fn default_interest_amount() -> i32 {
    1
}

fn default_rental_rate() -> i32 {
    3
}

fn default_interest_cap() -> i64 {
    25
}

fn default_reroll_cost() -> i64 {
    5
}

fn default_joker_limit() -> usize {
    5
}

fn default_consumable_limit() -> usize {
    2
}

fn default_ante_scaling() -> f64 {
    1.0
}

fn default_money_per_hand() -> i32 {
    1
}

fn default_money_per_discard() -> i32 {
    0
}

fn default_spectral_rate() -> f64 {
    0.0
}

/// Legal card/pack choice with its exact pre-validated target hand indices (if required).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetedActionChoice {
    pub index: usize,
    pub targets: Option<Vec<usize>>,
}

/// Legal action mask derived from the current game state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionMask {
    pub phase: PhaseKind,
    pub can_select_blind: bool,
    pub can_skip_blind: bool,
    #[serde(default)]
    pub can_reroll_boss: bool,
    pub can_play_hand: bool,
    pub can_discard: bool,
    pub hand_size: usize,
    pub forced_hand_indices: Vec<usize>,
    pub can_cash_out: bool,
    pub can_reroll: bool,
    pub can_next_round: bool,
    pub buyable_shop_indices: Vec<usize>,
    pub redeemable_voucher_indices: Vec<usize>,
    pub openable_booster_indices: Vec<usize>,
    pub sellable_joker_indices: Vec<usize>,
    #[serde(default)]
    pub sellable_consumable_indices: Vec<usize>,
    pub usable_consumable_indices: Vec<usize>,
    pub usable_consumable_choices: Vec<TargetedActionChoice>,
    #[serde(default)]
    pub buy_and_use_choices: Vec<TargetedActionChoice>,
    pub pickable_pack_indices: Vec<usize>,
    pub pickable_pack_choices: Vec<TargetedActionChoice>,
    pub can_skip_pack: bool,
    pub legal_action_count: usize,
}

/// Ranked candidate action returned for HUD display and logging.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionProposal {
    pub action: Value,
    pub score: f64,
    pub prob: f64,
    pub label: String,
}

/// Final decision payload returned by `balatro-infer` / strategy engine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionDecision {
    pub schema_version: String,
    pub mode: OperationMode,
    pub should_execute: bool,
    pub action: Option<Value>,
    pub proposals: Vec<ActionProposal>,
    pub expected_score: Option<f64>,
    pub p_win: Option<f64>,
    pub latency_ms: f64,
    pub source: String,
}
