//! Bit-exact entity-group token encoder (`entity_token_v7` / `v8_physics` / `v9_all_deck` /
//! `v10_zero_drop` / `v11_zero_drop_p2`, 49 tokens) mirroring Python
//! `balatro_fsd.training.token_encoder.encode_entity_tokens`.
//!
//! One game object (hand card, joker, consumable, shop item/voucher/booster, pack card)
//! becomes one token in the canonical group order `hand(16) -> jokers(10) -> consumables(4)
//! -> shop(8) -> pack(5)`, preceded by one GLOBAL token (index 0, legacy 177 features +
//! 4 solver hints + 5 v7 stake-modifier flags = 186) and followed by five singleton context
//! tokens `boss(1) -> hand_levels(1) -> deck_summary(1) -> vouchers(1) -> tags(1)`.
//!
//! `v8_physics` keeps the same 49 tokens and appends feature dimensions only:
//! GLOBAL 186->190, jokers 11->15, shop 12->16, pack 11->15, boss 64->75,
//! hand_levels 60->84, deck_summary 68->100.
//! `v9_all_deck` keeps `v8_physics` GLOBAL[0..190] and all 825 group features bit-identical
//! and appends 21 GLOBAL values at 190..211: 15 deck one-hots + 6 deck-rule scalars.
//! `v10_zero_drop` keeps the full v9 prefix (`GLOBAL[0..211]` and each group's v8/v9 columns)
//! bit-identical and appends F2 joker ability fields (jokers/shop/pack), F3 pack joker
//! functional stats, and F8 Orbital Tag `orbital_hand` values (boss group).
//! `v11_zero_drop_p2` keeps the full v10 prefix (`GLOBAL[0..211]`, all 1497 group features,
//! cat ids and pad mask bit-identical) and appends 41 GLOBAL features only:
//! F6 round/usage scalars (7) + F10 `last_tarot_planet` canonical one-hot (22 Tarot + 12
//! Planet = 34). No token slots or group dims change.
//! Numeric features are computed in `f64` and stored as `f32` to match Python's list ->
//! `np.float32` conversion bit-for-bit.

use crate::encoder::{
    BossImpactHint, CombatHint, GLOBAL_DIM, PhysicsHint, TAG_KEYS, VOUCHER_KEYS, boss_key_index,
    encode_global_feats, encode_solver_feats, item_key_id, rank_value, suit_index, tag_key_index,
    voucher_key_index,
};
#[cfg(test)]
use crate::rules::interest_held;
use crate::rules::{boss_chip_mult, boss_target_chips, interest_loss_if_bought};
use crate::schema::{CardView, ConsumableView, JokerView, PhaseKind, ShopItemView, StateSnapshot};
use serde_json::Value;

pub const TOKEN_GROUPS: usize = 10;
pub const GROUP_NAMES: [&str; TOKEN_GROUPS] = [
    "hand",
    "jokers",
    "consumables",
    "shop",
    "pack",
    "boss",
    "hand_levels",
    "deck_summary",
    "vouchers",
    "tags",
];
pub const GROUP_MAX_SLOTS: [usize; TOKEN_GROUPS] = [16, 10, 4, 8, 5, 1, 1, 1, 1, 1];

// ---------------------------------------------------------------------------------------
// v7 layout (default, frozen bit-for-bit).
// ---------------------------------------------------------------------------------------
pub const DECK_SUMMARY_FEAT_DIM: usize = 68;
pub const GROUP_DIMS: [usize; TOKEN_GROUPS] = [8, 11, 1, 12, 11, 64, 60, 68, 33, 48];
pub const GROUP_SLOT_OFFSETS: [usize; TOKEN_GROUPS + 1] =
    [0, 16, 26, 30, 38, 43, 44, 45, 46, 47, 48];
pub const GROUP_FLAT_OFFSETS: [usize; TOKEN_GROUPS + 1] =
    [0, 128, 238, 242, 338, 393, 457, 517, 585, 618, 666];
pub const GROUP_FLAT_DIM: usize = 666;
pub const ENTITY_SLOTS: usize = 48;
pub const TOKEN_SEQ_LEN: usize = 1 + ENTITY_SLOTS;
pub const VOUCHER_FEAT_DIM: usize = VOUCHER_KEYS.len() + 1;
pub const TAG_FEAT_DIM: usize = 2 * TAG_KEYS.len();
pub const POKER_HAND_NAMES: [&str; 12] = [
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
];
/// 177 `obs_v4` globals + 4 solver hint features + 5 v7 stake-modifier flags.
pub const GLOBAL_TOKEN_DIM: usize = GLOBAL_DIM + 4 + 5;

// ---------------------------------------------------------------------------------------
// v8_physics layout (append-only; 49 tokens unchanged).
// ---------------------------------------------------------------------------------------
pub const GLOBAL_TOKEN_DIM_V8: usize = 190;
pub const GROUP_DIMS_V8: [usize; TOKEN_GROUPS] = [8, 15, 1, 16, 15, 75, 84, 100, 33, 48];
pub const GROUP_FLAT_OFFSETS_V8: [usize; TOKEN_GROUPS + 1] =
    [0, 128, 278, 282, 410, 485, 560, 644, 744, 777, 825];
pub const GROUP_FLAT_DIM_V8: usize = 825;
pub const DECK_SUMMARY_FEAT_DIM_V8: usize = 100;

// ---------------------------------------------------------------------------------------
// v9_all_deck layout (v8_physics prefix + 21 deck identity/rule GLOBAL features).
// ---------------------------------------------------------------------------------------
pub const GLOBAL_TOKEN_DIM_V9: usize = 211;
/// Fixed 15 standard deck one-hot order for `v9_all_deck` GLOBAL[190..205].
pub const V9_DECK_KEYS: [&str; 15] = [
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_magic",
    "b_nebula",
    "b_ghost",
    "b_abandoned",
    "b_checkered",
    "b_zodiac",
    "b_painted",
    "b_anaglyph",
    "b_plasma",
    "b_erratic",
];
pub const V9_DECK_RULE_DIM: usize = 6;

// ---------------------------------------------------------------------------------------
// v10_zero_drop layout (append-only on top of v9; zero-drop F2/F3/F8 public fields).
// ---------------------------------------------------------------------------------------
pub const JOKER_ABILITY_FEAT_DIM: usize = 28;
pub const PACK_JOKER_FUNC_FEAT_DIM: usize = 5;
pub const BOSS_ORBITAL_FEAT_DIM: usize = 3;
pub const GLOBAL_TOKEN_DIM_V10: usize = GLOBAL_TOKEN_DIM_V9;
pub const GROUP_DIMS_V10: [usize; TOKEN_GROUPS] = [
    8,
    15 + JOKER_ABILITY_FEAT_DIM,
    1,
    16 + JOKER_ABILITY_FEAT_DIM,
    15 + PACK_JOKER_FUNC_FEAT_DIM + JOKER_ABILITY_FEAT_DIM,
    75 + BOSS_ORBITAL_FEAT_DIM,
    84,
    100,
    33,
    48,
];
pub const GROUP_FLAT_OFFSETS_V10: [usize; TOKEN_GROUPS + 1] =
    [0, 128, 558, 562, 914, 1154, 1232, 1316, 1416, 1449, 1497];
pub const GROUP_FLAT_DIM_V10: usize = 1497;

// ---------------------------------------------------------------------------------------
// v11_zero_drop_p2 layout (append-only GLOBAL features on top of v10; groups unchanged).
// ---------------------------------------------------------------------------------------
pub const V11_ROUND_USAGE_FEAT_DIM: usize = 7;
/// Fixed 22 Tarot keys (canonical order, matching repo consumable key spelling).
pub const V11_TAROT_KEYS: [&str; 22] = [
    "c_fool",
    "c_magician",
    "c_high_priestess",
    "c_empress",
    "c_emperor",
    "c_heirophant",
    "c_lovers",
    "c_chariot",
    "c_justice",
    "c_hermit",
    "c_wheel_of_fortune",
    "c_strength",
    "c_hanged_man",
    "c_death",
    "c_temperance",
    "c_devil",
    "c_tower",
    "c_star",
    "c_moon",
    "c_sun",
    "c_judgement",
    "c_world",
];
/// Fixed 12 Planet keys (canonical order).
pub const V11_PLANET_KEYS: [&str; 12] = [
    "c_pluto",
    "c_mercury",
    "c_uranus",
    "c_venus",
    "c_saturn",
    "c_jupiter",
    "c_earth",
    "c_mars",
    "c_neptune",
    "c_planet_x",
    "c_ceres",
    "c_eris",
];
pub const V11_LAST_TAROT_PLANET_DIM: usize = V11_TAROT_KEYS.len() + V11_PLANET_KEYS.len();
pub const GLOBAL_TOKEN_DIM_V11: usize =
    GLOBAL_TOKEN_DIM_V10 + V11_ROUND_USAGE_FEAT_DIM + V11_LAST_TAROT_PLANET_DIM;
pub const GROUP_DIMS_V11: [usize; TOKEN_GROUPS] = GROUP_DIMS_V10;
pub const GROUP_FLAT_OFFSETS_V11: [usize; TOKEN_GROUPS + 1] = GROUP_FLAT_OFFSETS_V10;
pub const GROUP_FLAT_DIM_V11: usize = GROUP_FLAT_DIM_V10;

/// Maximum-width storage sizes (v11). v7/v8/v9/v10 active prefixes are `186/666`, `190/825`,
/// `211/825`, and `211/1497` respectively.
pub const MAX_GLOBAL_TOKEN_DIM: usize = GLOBAL_TOKEN_DIM_V11;
pub const MAX_GROUP_FLAT_DIM: usize = GROUP_FLAT_DIM_V11;

/// Active observation/token version.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TokenVersion {
    #[default]
    V7,
    V8Physics,
    V9AllDeck,
    V10ZeroDrop,
    V11ZeroDropP2,
}

impl TokenVersion {
    /// Parse the canonical CLI/Python spelling.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_lowercase().as_str() {
            "" | "v7" | "entity_token_v7" => Some(Self::V7),
            "v8_physics" | "entity_token_v8_physics" | "v8" => Some(Self::V8Physics),
            "v9_all_deck" | "entity_token_v9_all_deck" | "v9" => Some(Self::V9AllDeck),
            "v10_zero_drop" | "entity_token_v10_zero_drop" | "v10" => Some(Self::V10ZeroDrop),
            "v11_zero_drop_p2" | "entity_token_v11_zero_drop_p2" | "v11" => {
                Some(Self::V11ZeroDropP2)
            }
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::V7 => "v7",
            Self::V8Physics => "v8_physics",
            Self::V9AllDeck => "v9_all_deck",
            Self::V10ZeroDrop => "v10_zero_drop",
            Self::V11ZeroDropP2 => "v11_zero_drop_p2",
        }
    }

    /// True for append-only physics layouts that include the v8 group/global features.
    #[inline]
    pub fn uses_v8_layout(self) -> bool {
        matches!(
            self,
            Self::V8Physics | Self::V9AllDeck | Self::V10ZeroDrop | Self::V11ZeroDropP2
        )
    }

    #[inline]
    pub fn global_dim(self) -> usize {
        match self {
            Self::V7 => GLOBAL_TOKEN_DIM,
            Self::V8Physics => GLOBAL_TOKEN_DIM_V8,
            Self::V9AllDeck | Self::V10ZeroDrop => GLOBAL_TOKEN_DIM_V9,
            Self::V11ZeroDropP2 => GLOBAL_TOKEN_DIM_V11,
        }
    }

    #[inline]
    pub fn group_dims(self) -> &'static [usize; TOKEN_GROUPS] {
        match self {
            Self::V7 => &GROUP_DIMS,
            Self::V8Physics | Self::V9AllDeck => &GROUP_DIMS_V8,
            Self::V10ZeroDrop => &GROUP_DIMS_V10,
            Self::V11ZeroDropP2 => &GROUP_DIMS_V11,
        }
    }

    #[inline]
    pub fn group_flat_offsets(self) -> &'static [usize; TOKEN_GROUPS + 1] {
        match self {
            Self::V7 => &GROUP_FLAT_OFFSETS,
            Self::V8Physics | Self::V9AllDeck => &GROUP_FLAT_OFFSETS_V8,
            Self::V10ZeroDrop => &GROUP_FLAT_OFFSETS_V10,
            Self::V11ZeroDropP2 => &GROUP_FLAT_OFFSETS_V11,
        }
    }

    #[inline]
    pub fn group_flat_dim(self) -> usize {
        match self {
            Self::V7 => GROUP_FLAT_DIM,
            Self::V8Physics | Self::V9AllDeck => GROUP_FLAT_DIM_V8,
            Self::V10ZeroDrop => GROUP_FLAT_DIM_V10,
            Self::V11ZeroDropP2 => GROUP_FLAT_DIM_V11,
        }
    }
}

pub const NUM_CAT_FIELDS: usize = 7;
pub const CAT_FIELDS: [&str; NUM_CAT_FIELDS] = [
    "item_id",
    "subtype",
    "rank",
    "suit",
    "edition",
    "enhancement",
    "seal",
];
pub const CAT_VOCAB: [usize; NUM_CAT_FIELDS] = [320, 8, 15, 5, 5, 10, 5];

const SUBTYPE_NONE: i64 = 0;
const SUBTYPE_JOKER: i64 = 1;
const SUBTYPE_TAROT: i64 = 2;
const SUBTYPE_PLANET: i64 = 3;
const SUBTYPE_SPECTRAL: i64 = 4;
const SUBTYPE_VOUCHER: i64 = 5;
const SUBTYPE_BOOSTER: i64 = 6;
const SUBTYPE_PLAYING_CARD: i64 = 7;

/// Token payload for one canonical snapshot, laid out exactly like the Python numpy arrays.
#[derive(Clone, Debug)]
pub struct EntityTokens {
    pub version: TokenVersion,
    pub global: [f32; MAX_GLOBAL_TOKEN_DIM],
    /// Concatenated group features in `GROUP_NAMES` order, each `[max_slots, dim]` row-major.
    pub group_feats: [f32; MAX_GROUP_FLAT_DIM],
    /// `[ENTITY_SLOTS, NUM_CAT_FIELDS]` flattened catalog IDs in group-slot order.
    pub cat_ids: [i64; ENTITY_SLOTS * NUM_CAT_FIELDS],
    /// `[TOKEN_SEQ_LEN]` padding mask (`1` = empty/padded slot; index 0 GLOBAL is always `0`).
    pub pad_mask: [u8; TOKEN_SEQ_LEN],
    /// Per-group truncation counts for this call (one entry per `GROUP_NAMES`).
    pub truncation: [u32; TOKEN_GROUPS],
}

impl EntityTokens {
    pub fn zeroed() -> Self {
        Self::zeroed_for(TokenVersion::V7)
    }

    pub fn zeroed_for(version: TokenVersion) -> Self {
        Self {
            version,
            global: [0.0; MAX_GLOBAL_TOKEN_DIM],
            group_feats: [0.0; MAX_GROUP_FLAT_DIM],
            cat_ids: [0; ENTITY_SLOTS * NUM_CAT_FIELDS],
            pad_mask: [1; TOKEN_SEQ_LEN],
            truncation: [0; TOKEN_GROUPS],
        }
    }

    #[inline]
    pub fn global_active(&self) -> &[f32] {
        &self.global[..self.version.global_dim()]
    }

    #[inline]
    pub fn group_active(&self) -> &[f32] {
        &self.group_feats[..self.version.group_flat_dim()]
    }

    /// Write this payload (active version prefix) into caller-provided slices (token batch buffers).
    #[inline]
    pub fn write_into(
        &self,
        global_dst: &mut [f32],
        group_dst: &mut [f32],
        cat_dst: &mut [i64],
        pad_dst: &mut [u8],
    ) {
        let g_dim = self.version.global_dim();
        let grp_dim = self.version.group_flat_dim();
        global_dst[..g_dim].copy_from_slice(&self.global[..g_dim]);
        group_dst[..grp_dim].copy_from_slice(&self.group_feats[..grp_dim]);
        cat_dst.copy_from_slice(&self.cat_ids);
        pad_dst.copy_from_slice(&self.pad_mask);
    }
}

#[inline]
fn flag(value: bool) -> f64 {
    if value { 1.0 } else { 0.0 }
}

#[inline]
fn clamp01(value: f64) -> f64 {
    clamp_finite(value, 0.0, 1.0)
}

#[inline]
fn clamp_finite(value: f64, lo: f64, hi: f64) -> f64 {
    if value.is_nan() {
        lo
    } else {
        value.clamp(lo, hi)
    }
}

#[inline]
fn log_scale(value: f64, scale: f64) -> f64 {
    value.max(0.0).ln_1p() / scale
}

/// v8 absolute score/chips/mult normalization: `log1p(max(x, 0)) / 16`.
#[inline]
fn abs_log_scale(value: f64) -> f64 {
    value.max(0.0).ln_1p() / 16.0
}

/// v8 delta / log-ratio normalization: `(log1p(a) - log1p(b)).clamp(-10, 10) / 5`.
#[inline]
pub fn log_ratio_norm(a: f64, b: f64) -> f64 {
    ((a.max(0.0).ln_1p() - b.max(0.0).ln_1p()).clamp(-10.0, 10.0)) / 5.0
}

#[inline]
fn norm_lower_eq(value: &str, target: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.is_ascii() {
        trimmed.eq_ignore_ascii_case(target)
    } else {
        trimmed.to_lowercase() == target
    }
}

fn edition_id(value: Option<&str>) -> i64 {
    let Some(value) = value else {
        return 0;
    };
    if norm_lower_eq(value, "foil") {
        1
    } else if norm_lower_eq(value, "holo") {
        2
    } else if norm_lower_eq(value, "polychrome") {
        3
    } else if norm_lower_eq(value, "negative") {
        4
    } else {
        0
    }
}

fn enhancement_id(value: Option<&str>) -> i64 {
    let Some(value) = value else {
        return 0;
    };
    if value.trim().is_empty() {
        return 0;
    }
    if norm_lower_eq(value, "m_bonus") {
        1
    } else if norm_lower_eq(value, "m_mult") {
        2
    } else if norm_lower_eq(value, "m_wild") {
        3
    } else if norm_lower_eq(value, "m_glass") {
        4
    } else if norm_lower_eq(value, "m_steel") {
        5
    } else if norm_lower_eq(value, "m_stone") {
        6
    } else if norm_lower_eq(value, "m_gold") {
        7
    } else if norm_lower_eq(value, "m_lucky") {
        8
    } else {
        9
    }
}

fn seal_id(value: Option<&str>) -> i64 {
    let Some(value) = value else {
        return 0;
    };
    if norm_lower_eq(value, "red") {
        1
    } else if norm_lower_eq(value, "blue") {
        2
    } else if norm_lower_eq(value, "purple") {
        3
    } else if norm_lower_eq(value, "gold") {
        4
    } else {
        0
    }
}

#[inline]
fn rank_id(rank: Option<&str>) -> i64 {
    rank_value(rank) as i64
}

#[inline]
fn suit_id(suit: Option<&str>) -> i64 {
    suit_index(suit).map_or(0, |idx| (idx + 1) as i64)
}

#[inline]
fn item_id(key: &str) -> i64 {
    item_key_id(key) as i64
}

fn subtype_from_set(set_name: &str) -> i64 {
    if norm_lower_eq(set_name, "joker") {
        SUBTYPE_JOKER
    } else if norm_lower_eq(set_name, "tarot") {
        SUBTYPE_TAROT
    } else if norm_lower_eq(set_name, "planet") {
        SUBTYPE_PLANET
    } else if norm_lower_eq(set_name, "spectral") {
        SUBTYPE_SPECTRAL
    } else if norm_lower_eq(set_name, "voucher") {
        SUBTYPE_VOUCHER
    } else if norm_lower_eq(set_name, "booster") {
        SUBTYPE_BOOSTER
    } else if norm_lower_eq(set_name, "default") || norm_lower_eq(set_name, "enhanced") {
        SUBTYPE_PLAYING_CARD
    } else {
        SUBTYPE_NONE
    }
}

/// Ghost Deck spectral offer keys that can appear with an absent/empty `set` and must
/// fall back to `SUBTYPE_SPECTRAL` instead of the default `c_` -> Tarot heuristic.
const GHOST_SPECTRAL_KEYS: [&str; 18] = [
    "c_familiar",
    "c_grim",
    "c_incantation",
    "c_talisman",
    "c_aura",
    "c_wraith",
    "c_sigil",
    "c_ouija",
    "c_ectoplasm",
    "c_immolate",
    "c_ankh",
    "c_deja_vu",
    "c_hex",
    "c_trance",
    "c_medium",
    "c_cryptid",
    "c_soul",
    "c_black_hole",
];

/// Mirror Python `_subtype_for_item(card, default)`: explicit non-empty `set` wins
/// (unknown -> 0); an absent/empty `set` falls back to key-prefix heuristics + `default`.
fn subtype_for_item(set: Option<&str>, key: &str, default: i64) -> i64 {
    if let Some(set_name) = set.map(str::trim).filter(|s| !s.is_empty()) {
        return subtype_from_set(set_name);
    }
    if key.starts_with("j_") {
        SUBTYPE_JOKER
    } else if key.starts_with("c_") {
        if GHOST_SPECTRAL_KEYS.contains(&key) {
            SUBTYPE_SPECTRAL
        } else {
            SUBTYPE_TAROT
        }
    } else if key.starts_with("v_") {
        SUBTYPE_VOUCHER
    } else if key.starts_with("p_") {
        SUBTYPE_BOOSTER
    } else {
        default
    }
}

fn encode_hand_card(card: &CardView) -> ([f64; 8], [i64; NUM_CAT_FIELDS]) {
    let is_stone = card
        .enhancement
        .as_deref()
        .is_some_and(|v| norm_lower_eq(v, "m_stone"));
    let rank = if is_stone { None } else { card.rank.as_deref() };
    let suit = if is_stone { None } else { card.suit.as_deref() };
    let feats = [
        clamp01(rank_value(rank) / 14.0),
        flag(suit == Some("Hearts")),
        flag(suit == Some("Diamonds")),
        flag(suit == Some("Clubs")),
        flag(suit == Some("Spades")),
        clamp01(card.base_chips / 50.0),
        flag(card.debuffed),
        flag(card.forced_selection),
    ];
    let cats = [
        0,
        SUBTYPE_PLAYING_CARD,
        rank_id(rank),
        suit_id(suit),
        edition_id(card.edition.as_deref()),
        enhancement_id(card.enhancement.as_deref()),
        seal_id(card.seal.as_deref()),
    ];
    (feats, cats)
}

fn extra_summary(extra: Option<&Value>) -> (f64, f64) {
    let Some(value) = extra else {
        return (0.0, 0.0);
    };
    let num = match value {
        Value::Number(n) => n.as_f64().unwrap_or(0.0),
        Value::Object(map) => map.values().filter_map(|v| v.as_f64()).sum::<f64>(),
        Value::Bool(b) => flag(*b),
        _ => 0.0,
    };
    let feat = clamp_finite(log_scale(num, 4.0), 0.0, 3.0);
    (feat, 1.0)
}

macro_rules! joker_ability_feats {
    ($x:expr) => {{
        let x = $x;
        let (extra_feat, extra_present) = extra_summary(x.extra.as_ref());
        let todo_idx = x
            .to_do_poker_hand
            .as_deref()
            .and_then(|h| POKER_HAND_NAMES.iter().position(|&n| n == h));
        let todo_valid = if todo_idx.is_some() { 1.0 } else { 0.0 };
        let todo_id = todo_idx.map_or(0.0, |idx| (idx as f64 + 1.0) / 12.0);
        let invis = x.invis_rounds.unwrap_or(0.0);
        let caino = x.caino_xmult.unwrap_or(0.0);
        let yorick = x.yorick_discards.unwrap_or(0.0);
        let burnt = x.burnt_hand.unwrap_or(0.0);
        let loyalty = x.loyalty_remaining.unwrap_or(0.0);
        [
            clamp_finite(x.mult / 30.0, 0.0, 3.0),
            clamp_finite(x.h_mult / 30.0, 0.0, 3.0),
            clamp_finite(log_scale(x.h_x_mult, 2.0), 0.0, 3.0),
            clamp_finite(x.h_dollars / 10.0, 0.0, 3.0),
            clamp_finite(x.p_dollars / 10.0, 0.0, 3.0),
            clamp_finite(x.t_mult / 30.0, 0.0, 3.0),
            clamp_finite(x.t_chips / 100.0, 0.0, 2.5),
            clamp_finite(log_scale((x.x_mult.max(1.0) - 1.0).max(0.0), 2.0), 0.0, 3.0),
            clamp_finite(x.h_size / 10.0, 0.0, 3.0),
            clamp_finite(x.d_size / 10.0, 0.0, 3.0),
            clamp_finite(x.extra_value / 10.0, 0.0, 3.0),
            clamp_finite(x.perma_bonus / 50.0, 0.0, 2.0),
            clamp_finite(x.bonus / 50.0, 0.0, 2.0),
            clamp_finite(x.hands_played_at_create / 40.0, 0.0, 2.0),
            flag(x.forced_selection),
            clamp_finite(invis / 5.0, 0.0, 2.0),
            clamp_finite(log_scale((caino.max(1.0) - 1.0).max(0.0), 2.0), 0.0, 3.0),
            clamp_finite(yorick / 20.0, 0.0, 2.0),
            clamp_finite(burnt / 5.0, 0.0, 2.0),
            clamp_finite(loyalty / 10.0, 0.0, 2.0),
            todo_valid,
            todo_id,
            flag(x.couponed),
            flag(x.played_this_ante),
            flag(x.perma_debuff),
            flag(x.queue_negative_removal),
            extra_feat,
            extra_present,
        ]
    }};
}

fn pack_joker_func_feats(item: &ShopItemView) -> [f64; PACK_JOKER_FUNC_FEAT_DIM] {
    let xm = item.x_mult_val.max(1.0);
    [
        clamp_finite(item.chips_val / 100.0, 0.0, 2.5),
        clamp_finite(item.mult_val / 30.0, 0.0, 3.0),
        clamp_finite(log_scale((xm - 1.0).max(0.0), 2.0), 0.0, 3.0),
        flag(item.is_scaling),
        log_scale(item.scaling_counter, 4.0).min(3.0),
    ]
}

fn encode_joker(
    joker: &JokerView,
    drop_delta: [f64; 3],
) -> ([f64; 15 + JOKER_ABILITY_FEAT_DIM], [i64; NUM_CAT_FIELDS]) {
    let xm = joker.x_mult_val.max(1.0);
    let mut feats = [0.0f64; 15 + JOKER_ABILITY_FEAT_DIM];
    feats[..15].copy_from_slice(&[
        clamp_finite(joker.chips_val / 100.0, 0.0, 2.5),
        clamp_finite(joker.mult_val / 30.0, 0.0, 3.0),
        clamp_finite(log_scale((xm - 1.0).max(0.0), 2.0), 0.0, 3.0),
        flag(joker.is_scaling),
        log_scale(joker.scaling_counter, 4.0).min(3.0),
        clamp_finite(joker.sell_cost as f64 / 15.0, 0.0, 1.0),
        flag(joker.debuffed),
        flag(joker.eternal),
        flag(joker.perishable),
        flag(joker.rental),
        clamp_finite(joker.perish_tally / 5.0, 0.0, 1.0),
        drop_delta[0],
        drop_delta[1],
        drop_delta[2],
        0.0,
    ]);
    feats[15..].copy_from_slice(&joker_ability_feats!(joker));
    let cats = [
        item_id(&joker.key),
        SUBTYPE_JOKER,
        0,
        0,
        edition_id(joker.edition.as_deref()),
        0,
        0,
    ];
    (feats, cats)
}

fn encode_consumable(cons: &ConsumableView) -> ([f64; 1], [i64; NUM_CAT_FIELDS]) {
    let feats = [(cons.sell_cost as f64 / 10.0).clamp(0.0, 1.0)];
    let cats = [
        item_id(&cons.key),
        subtype_for_item(Some(cons.set.as_ref()), &cons.key, SUBTYPE_TAROT),
        0,
        0,
        0,
        0,
        0,
    ];
    (feats, cats)
}

fn encode_shop_item(
    item: &ShopItemView,
    subtype_override: Option<i64>,
    deltas: [f64; 3],
    interest_loss: f64,
) -> ([f64; 16 + JOKER_ABILITY_FEAT_DIM], [i64; NUM_CAT_FIELDS]) {
    let subtype = subtype_override
        .unwrap_or_else(|| subtype_for_item(Some(item.set.as_ref()), &item.key, SUBTYPE_NONE));
    let is_joker = subtype == SUBTYPE_JOKER;
    let xm = item.x_mult_val.max(1.0);
    let mut feats = [0.0f64; 16 + JOKER_ABILITY_FEAT_DIM];
    feats[..16].copy_from_slice(&[
        clamp01(item.cost as f64 / 15.0),
        if is_joker {
            clamp_finite(item.chips_val / 100.0, 0.0, 2.5)
        } else {
            0.0
        },
        if is_joker {
            clamp_finite(item.mult_val / 30.0, 0.0, 3.0)
        } else {
            0.0
        },
        if is_joker {
            clamp_finite(log_scale((xm - 1.0).max(0.0), 2.0), 0.0, 3.0)
        } else {
            0.0
        },
        if is_joker && item.is_scaling {
            1.0
        } else {
            0.0
        },
        if is_joker {
            log_scale(item.scaling_counter, 4.0).min(3.0)
        } else {
            0.0
        },
        flag(subtype == SUBTYPE_VOUCHER),
        flag(subtype == SUBTYPE_BOOSTER),
        flag(is_joker && item.eternal),
        flag(is_joker && item.perishable),
        flag(is_joker && item.rental),
        if is_joker {
            clamp_finite(item.perish_tally / 5.0, 0.0, 1.0)
        } else {
            0.0
        },
        deltas[0],
        deltas[1],
        deltas[2],
        interest_loss,
    ]);
    if is_joker {
        feats[16..].copy_from_slice(&joker_ability_feats!(item));
    }
    let cats = [
        item_id(&item.key),
        subtype,
        0,
        0,
        edition_id(item.edition.as_deref()),
        0,
        0,
    ];
    (feats, cats)
}

fn encode_pack_card(
    item: &ShopItemView,
    deltas: [f64; 3],
) -> (
    [f64; 15 + PACK_JOKER_FUNC_FEAT_DIM + JOKER_ABILITY_FEAT_DIM],
    [i64; NUM_CAT_FIELDS],
) {
    // Mirrors Python `_encode_pack_card`: Standard/Enhanced playing cards carry rank/suit/
    // base_chips into the pack token without changing the fixed group dimension.
    let subtype = if item.is_playing_card {
        SUBTYPE_PLAYING_CARD
    } else {
        subtype_for_item(Some(item.set.as_ref()), &item.key, SUBTYPE_PLAYING_CARD)
    };
    let is_playing_card = subtype == SUBTYPE_PLAYING_CARD;
    let is_joker = subtype == SUBTYPE_JOKER;
    let is_stone = is_playing_card
        && item
            .enhancement
            .as_deref()
            .is_some_and(|v| norm_lower_eq(v, "m_stone"));
    let rank = if is_playing_card && !is_stone {
        item.rank.as_deref()
    } else {
        None
    };
    let suit = if is_playing_card && !is_stone {
        item.suit.as_deref()
    } else {
        None
    };
    let mut feats = [0.0f64; 15 + PACK_JOKER_FUNC_FEAT_DIM + JOKER_ABILITY_FEAT_DIM];
    feats[..15].copy_from_slice(&[
        if is_playing_card {
            clamp01(rank_value(rank) / 14.0)
        } else {
            0.0
        },
        flag(is_playing_card && suit == Some("Hearts")),
        flag(is_playing_card && suit == Some("Diamonds")),
        flag(is_playing_card && suit == Some("Clubs")),
        flag(is_playing_card && suit == Some("Spades")),
        if is_playing_card {
            clamp_finite(item.base_chips / 50.0, 0.0, 1.0)
        } else {
            0.0
        },
        if is_playing_card { 0.0 } else { 1.0 },
        flag(is_joker && item.eternal),
        flag(is_joker && item.perishable),
        flag(is_joker && item.rental),
        if is_joker {
            clamp_finite(item.perish_tally / 5.0, 0.0, 1.0)
        } else {
            0.0
        },
        deltas[0],
        deltas[1],
        deltas[2],
        0.0,
    ]);
    if is_joker {
        feats[15..15 + PACK_JOKER_FUNC_FEAT_DIM].copy_from_slice(&pack_joker_func_feats(item));
        feats[15 + PACK_JOKER_FUNC_FEAT_DIM..].copy_from_slice(&joker_ability_feats!(item));
    }
    let cats = [
        if is_playing_card {
            0
        } else {
            item_id(&item.key)
        },
        subtype,
        if is_playing_card { rank_id(rank) } else { 0 },
        if is_playing_card { suit_id(suit) } else { 0 },
        edition_id(item.edition.as_deref()),
        enhancement_id(item.enhancement.as_deref()),
        seal_id(item.seal.as_deref()),
    ];
    (feats, cats)
}

#[allow(clippy::too_many_arguments)]
fn push_row(
    tokens: &mut EntityTokens,
    group: usize,
    real_counts: &mut [usize; TOKEN_GROUPS],
    feats: &[f64],
    cats: &[i64; NUM_CAT_FIELDS],
    dims: &[usize; TOKEN_GROUPS],
    offsets: &[usize; TOKEN_GROUPS + 1],
) {
    let slot = real_counts[group];
    if slot >= GROUP_MAX_SLOTS[group] {
        tokens.truncation[group] += 1;
        return;
    }
    let dim = dims[group];
    let feat_start = offsets[group] + slot * dim;
    for (dst, &src) in tokens.group_feats[feat_start..feat_start + dim]
        .iter_mut()
        .zip(feats.iter().take(dim))
    {
        *dst = src as f32;
    }
    let cat_start = (GROUP_SLOT_OFFSETS[group] + slot) * NUM_CAT_FIELDS;
    tokens.cat_ids[cat_start..cat_start + NUM_CAT_FIELDS].copy_from_slice(cats);
    real_counts[group] += 1;
}

fn encode_boss_context(
    snapshot: &StateSnapshot,
    combat: Option<&CombatHint>,
    version: TokenVersion,
) -> [f64; 75 + BOSS_ORBITAL_FEAT_DIM] {
    let mut feats = [0.0f64; 75 + BOSS_ORBITAL_FEAT_DIM];
    if let Some(upcoming) = snapshot
        .upcoming_boss_key
        .as_deref()
        .filter(|key| !key.is_empty())
    {
        if let Some(idx) = boss_key_index(upcoming) {
            feats[28 + idx] = 1.0;
        }
        feats[62] = 1.0;
    }
    if let Some(blind) = snapshot.blind.as_ref() {
        if let Some(key) = blind.key.as_deref().filter(|key| !key.is_empty())
            && let Some(idx) = boss_key_index(key)
        {
            feats[idx] = 1.0;
        }
        feats[56] = flag(blind.is_boss);
        feats[57] = flag(blind.disabled);
        feats[58] = 1.0;
    }
    match snapshot.blind_on_deck.as_deref() {
        Some("Small") => feats[59] = 1.0,
        Some("Big") => feats[60] = 1.0,
        Some("Boss") => feats[61] = 1.0,
        _ => {}
    }
    if version.uses_v8_layout() {
        // 64..68: Play/Discard only (SelectingHand phase and combat hint present).
        let in_play = snapshot.phase == PhaseKind::SelectingHand;
        if let Some(c) = combat.filter(|_| in_play) {
            feats[64] = abs_log_scale(c.best_chips);
            feats[65] = abs_log_scale(c.best_mult);
            feats[66] = flag(
                snapshot.blind_chips > 0.0
                    && snapshot.chips + c.expected_score >= snapshot.blind_chips,
            );
            let chips_remaining = (snapshot.blind_chips - snapshot.chips).max(0.0);
            let per_hand = chips_remaining / (snapshot.hands_left.max(1) as f64);
            feats[67] = log_ratio_norm(c.expected_score, chips_remaining);
            feats[68] = log_ratio_norm(c.expected_score, per_hand);
        }
        // 69..74: all phases boss chip context.
        let active_blind = snapshot.blind.as_ref().filter(|b| b.is_boss);
        let active_key = active_blind
            .and_then(|b| b.key.as_deref())
            .filter(|k| !k.is_empty());
        let upcoming_key = snapshot
            .upcoming_boss_key
            .as_deref()
            .filter(|k| !k.is_empty());
        let actual_curr =
            active_blind.and_then(|b| (b.chips_required > 0.0).then_some(b.chips_required));
        let curr_key = active_key.or(upcoming_key);
        let ante = snapshot.ante.max(1);
        let curr_chips = boss_target_chips(snapshot, ante, curr_key, actual_curr);
        let next_chips = boss_target_chips(snapshot, ante + 1, None, None);
        let (ante8_key, ante8_actual) = if ante == 8 {
            (curr_key, actual_curr)
        } else {
            (None, None)
        };
        let ante8_chips = boss_target_chips(snapshot, 8, ante8_key, ante8_actual);
        feats[69] = abs_log_scale(curr_chips);
        feats[70] = abs_log_scale(next_chips);
        feats[71] = abs_log_scale(ante8_chips);
        if let Some(c) = combat.filter(|_| in_play) {
            feats[72] = log_ratio_norm(c.expected_score, curr_chips);
            feats[73] = log_ratio_norm(c.expected_score, next_chips);
        }
        feats[74] = ((8.0 - snapshot.ante as f64).max(0.0) / 8.0).clamp(0.0, 1.0);
    }
    if matches!(
        version,
        TokenVersion::V10ZeroDrop | TokenVersion::V11ZeroDropP2
    ) {
        let orbital_slots = [
            snapshot.orbital_hand_small.as_deref(),
            snapshot.orbital_hand_big.as_deref(),
            snapshot.orbital_hand_boss.as_deref(),
        ];
        for (offset, hand) in orbital_slots.into_iter().enumerate() {
            feats[75 + offset] = hand
                .and_then(|name| POKER_HAND_NAMES.iter().position(|&n| n == name))
                .map_or(0.0, |idx| (idx as f64 + 1.0) / 12.0);
        }
    }
    feats
}

fn encode_hand_levels_context(snapshot: &StateSnapshot) -> [f64; 84] {
    let mut feats = [0.0f64; 84];
    for h_idx in 0..12 {
        let base = h_idx * 4;
        if let Some(h) = snapshot.poker_hands.get(h_idx) {
            let level = h.level as f64;
            feats[base] = ((level - 1.0).max(0.0) / 8.0).min(2.0);
            feats[base + 1] = log_scale((h.chips * h.mult).max(0.0), 12.0).min(3.0);
            feats[base + 2] = (h.played as f64 / 20.0).clamp(0.0, 1.5);
            // v8: per-hand absolute base chips/mult (append-only 60..84, interleaved).
            feats[60 + h_idx * 2] = abs_log_scale(h.chips);
            feats[60 + h_idx * 2 + 1] = abs_log_scale(h.mult);
        }
        if snapshot
            .round_played_hands
            .get(h_idx)
            .copied()
            .unwrap_or(false)
        {
            feats[base + 3] = 1.0;
        }
    }
    if let Some(most_played) = snapshot.most_played_hand.as_deref()
        && let Some(idx) = POKER_HAND_NAMES
            .iter()
            .position(|&name| name == most_played)
    {
        feats[48 + idx] = 1.0;
    }
    feats
}

const LN_4: f64 = 1.3862943611198906; // ln(4), shared literal with Python for bit parity

struct SuitShapeDerived {
    fracs: [f64; 4],
    dom: usize,
    max_f: f64,
    min_f: f64,
    spread: f64,
    entropy: f64,
}

fn suit_shape_derived(vals: [f64; 4], denom: f64) -> SuitShapeDerived {
    let fracs = [
        (vals[0] / denom).min(1.5),
        (vals[1] / denom).min(1.5),
        (vals[2] / denom).min(1.5),
        (vals[3] / denom).min(1.5),
    ];
    let total = vals[0] + vals[1] + vals[2] + vals[3];
    let mut dom = 0usize;
    for i in 1..4 {
        if vals[i] > vals[dom] {
            dom = i;
        }
    }
    let mut max_f = fracs[0];
    let mut min_f = fracs[0];
    for &f in &fracs[1..] {
        if f > max_f {
            max_f = f;
        }
        if f < min_f {
            min_f = f;
        }
    }
    let spread = max_f - min_f;
    let mut entropy = 0.0f64;
    if total > 0.0 {
        for &v in &vals {
            let p = v / total;
            if p > 0.0 {
                entropy -= p * p.ln();
            }
        }
        entropy = (entropy / LN_4).clamp(0.0, 1.0);
    }
    SuitShapeDerived {
        fracs,
        dom,
        max_f,
        min_f,
        spread,
        entropy,
    }
}

fn encode_deck_summary_context(
    snapshot: &StateSnapshot,
    combat: Option<&CombatHint>,
    boss_impact: Option<&BossImpactHint>,
    version: TokenVersion,
) -> [f64; DECK_SUMMARY_FEAT_DIM_V8] {
    let mut feats = [0.0f64; DECK_SUMMARY_FEAT_DIM_V8];
    let ds = &snapshot.deck_summary;
    let deck_tot = snapshot.deck_total.max(1) as f64;
    let deck_rem = snapshot.deck_remaining.max(1) as f64;
    let full_suit_vals = [
        ds.suit_counts[0] as f64,
        ds.suit_counts[1] as f64,
        ds.suit_counts[2] as f64,
        ds.suit_counts[3] as f64,
    ];
    let full = suit_shape_derived(full_suit_vals, deck_tot);
    feats[0..4].copy_from_slice(&full.fracs);
    let deck_stats = [
        ds.face_cards,
        ds.aces,
        ds.enhanced_cards,
        ds.steel_cards,
        ds.glass_cards,
        ds.gold_cards,
        ds.edition_cards,
        ds.seal_cards,
    ];
    for (i, &value) in deck_stats.iter().enumerate() {
        feats[4 + i] = (value as f64 / deck_tot).min(1.5);
    }
    for i in 0..13 {
        feats[12 + i] = (ds.full_deck_rank_counts[i] as f64 / deck_tot).min(1.5);
    }
    let rem_suit_vals = [
        ds.remaining_suit_counts[0] as f64,
        ds.remaining_suit_counts[1] as f64,
        ds.remaining_suit_counts[2] as f64,
        ds.remaining_suit_counts[3] as f64,
    ];
    let rem = suit_shape_derived(rem_suit_vals, deck_rem);
    feats[25..29].copy_from_slice(&rem.fracs);
    for i in 0..13 {
        feats[29 + i] = (ds.remaining_rank_counts[i] as f64 / deck_rem).min(1.5);
    }
    feats[42] = (snapshot.deck_remaining as f64 / deck_tot).min(1.5);
    feats[43] = (snapshot.hand_size as f64 / 12.0).min(2.0);
    // Derived full-deck suit shape (48..63): dominant suit one-hot, deviation from the
    // uniform 25% share, max/min/spread, normalized entropy; remaining draw-pile shape.
    if full_suit_vals.iter().sum::<f64>() > 0.0 {
        feats[48 + full.dom] = 1.0;
    }
    for i in 0..4 {
        feats[52 + i] = full.fracs[i] - 0.25;
    }
    feats[56] = full.max_f;
    feats[57] = full.min_f;
    feats[58] = full.spread;
    feats[59] = full.entropy;
    feats[60] = rem.max_f;
    feats[61] = rem.min_f;
    feats[62] = rem.spread;
    feats[63] = rem.entropy;
    // v5 discard counterfactual scalars (64..65): passed in via CombatHint only;
    // sentinel 0 when combat/discard is unavailable.
    if let Some(c) = combat {
        let blind_chips = snapshot.blind_chips.max(1.0);
        feats[64] = (c.best_discard_ev.max(0.0) / blind_chips).min(2.0);
        feats[65] = clamp01(c.discard_upgrade_prob);
    }
    // v6 boss-impact scalars (66..67): passed in via `BossImpactHint` only;
    // sentinel 0 when the hint is unavailable.
    if let Some(b) = boss_impact {
        feats[66] = b.boss_score_ratio.clamp(0.0, 2.0);
        feats[67] = b.boss_expected_hands_ratio.clamp(0.0, 4.0);
    }
    if version.uses_v8_layout() {
        // 68..83: full deck enhancement(8), seal(4), edition(4) counts / deck_total.
        for i in 0..8 {
            feats[68 + i] = (ds.full_enhancement_counts[i] as f64 / deck_tot).min(1.5);
        }
        for i in 0..4 {
            feats[76 + i] = (ds.full_seal_counts[i] as f64 / deck_tot).min(1.5);
        }
        for i in 0..4 {
            feats[80 + i] = (ds.full_edition_counts[i] as f64 / deck_tot).min(1.5);
        }
        // 84..99: remaining draw-pile breakdowns / deck_remaining.
        for i in 0..8 {
            feats[84 + i] = (ds.remaining_enhancement_counts[i] as f64 / deck_rem).min(1.5);
        }
        for i in 0..4 {
            feats[92 + i] = (ds.remaining_seal_counts[i] as f64 / deck_rem).min(1.5);
        }
        for i in 0..4 {
            feats[96 + i] = (ds.remaining_edition_counts[i] as f64 / deck_rem).min(1.5);
        }
    }
    feats
}

fn encode_vouchers_context(snapshot: &StateSnapshot) -> ([f64; VOUCHER_FEAT_DIM], bool) {
    let mut feats = [0.0f64; VOUCHER_FEAT_DIM];
    let mut has_any = false;
    let mut count = 0usize;
    for v_key in &snapshot.used_vouchers {
        if v_key.is_empty() {
            continue;
        }
        has_any = true;
        count += 1;
        if let Some(v_idx) = voucher_key_index(v_key.as_ref()) {
            feats[v_idx] = 1.0;
        }
    }
    feats[VOUCHER_KEYS.len()] = (count as f64 / 8.0).min(2.0);
    (feats, has_any)
}

fn encode_tags_context(snapshot: &StateSnapshot) -> ([f64; TAG_FEAT_DIM], bool) {
    let mut feats = [0.0f64; TAG_FEAT_DIM];
    let mut has_any = false;
    let tag_offset = TAG_KEYS.len();
    for t_key in &snapshot.held_tags {
        if t_key.is_empty() {
            continue;
        }
        has_any = true;
        if let Some(t_idx) = tag_key_index(t_key.as_ref()) {
            feats[t_idx] = 1.0;
        }
    }
    for t_key in snapshot.blind_tags.iter().flatten() {
        if t_key.is_empty() {
            continue;
        }
        has_any = true;
        if let Some(t_idx) = tag_key_index(t_key.as_ref()) {
            feats[tag_offset + t_idx] = 1.0;
        }
    }
    (feats, has_any)
}

fn encode_v8_global_extra(snapshot: &StateSnapshot) -> [f64; 4] {
    let joker_limit = snapshot.joker_limit.max(1) as f64;
    let joker_free = ((snapshot.joker_limit as f64 - snapshot.jokers.len() as f64).max(0.0)
        / joker_limit)
        .clamp(0.0, 1.0);
    let consumable_limit = snapshot.consumable_limit.max(1) as f64;
    let cons_free = ((snapshot.consumable_limit as f64 - snapshot.consumables.len() as f64)
        .max(0.0)
        / consumable_limit)
        .clamp(0.0, 1.0);
    let interest_progress = if snapshot.no_interest || snapshot.interest_cap <= 0 {
        0.0
    } else {
        (snapshot.dollars.max(0) as f64 / snapshot.interest_cap as f64).clamp(0.0, 1.0)
    };
    let spendable = ((snapshot.dollars.rem_euclid(5)) as f64 / 5.0).clamp(0.0, 1.0);
    [joker_free, cons_free, interest_progress, spendable]
}

/// v9_all_deck GLOBAL[190..211]: 15 standard deck one-hots + 6 pure deck-rule scalars.
fn encode_v9_deck_extra(snapshot: &StateSnapshot) -> [f64; 15 + V9_DECK_RULE_DIM] {
    let mut feats = [0.0f64; 15 + V9_DECK_RULE_DIM];
    let back = snapshot.back.trim();
    for (idx, key) in V9_DECK_KEYS.iter().enumerate() {
        if back.eq_ignore_ascii_case(key) {
            feats[idx] = 1.0;
            break;
        }
    }
    feats[15] = flag(snapshot.no_interest);
    feats[16] = clamp_finite(snapshot.ante_scaling / 2.0, 0.0, 4.0);
    feats[17] = f64::from(snapshot.money_per_hand).clamp(0.0, 4.0) / 2.0;
    feats[18] = f64::from(snapshot.money_per_discard).clamp(0.0, 4.0);
    feats[19] = clamp_finite(snapshot.spectral_rate / 2.0, 0.0, 1.0);
    feats[20] = flag(norm_lower_eq(back, "b_plasma") || norm_lower_eq(back, "plasma deck"));
    feats
}

/// v11_zero_drop_p2 GLOBAL[211..252]: F6 round/usage scalars (+7) + F10
/// `last_tarot_planet` canonical one-hot (22 Tarot + 12 Planet = 34).
///
/// Normalization (documented in docs/ZERO_DROP_CONTRACT_NOTES.md):
/// - `round_hands_played / 8` clamped `[0, 2]`
/// - `round_discards_used / 6` clamped `[0, 2]`
/// - `log1p(max(round_cash_out, 0)) / 4` clamped `[0, 3]`
/// - `log1p(usage_*) / 4` clamped `[0, 3]` for tarot/planet/spectral/all
/// - canonical key one-hot: Tarot 22 followed by Planet 12; `None` or unknown all zero.
fn encode_v11_p2_global_extra(
    snapshot: &StateSnapshot,
) -> [f64; V11_ROUND_USAGE_FEAT_DIM + V11_LAST_TAROT_PLANET_DIM] {
    let mut feats = [0.0f64; V11_ROUND_USAGE_FEAT_DIM + V11_LAST_TAROT_PLANET_DIM];
    feats[0] = clamp_finite(snapshot.round_hands_played as f64 / 8.0, 0.0, 2.0);
    feats[1] = clamp_finite(snapshot.round_discards_used as f64 / 6.0, 0.0, 2.0);
    feats[2] = clamp_finite(log_scale(snapshot.round_cash_out, 4.0), 0.0, 3.0);
    feats[3] = clamp_finite(log_scale(snapshot.usage_tarot as f64, 4.0), 0.0, 3.0);
    feats[4] = clamp_finite(log_scale(snapshot.usage_planet as f64, 4.0), 0.0, 3.0);
    feats[5] = clamp_finite(log_scale(snapshot.usage_spectral as f64, 4.0), 0.0, 3.0);
    feats[6] = clamp_finite(log_scale(snapshot.usage_all as f64, 4.0), 0.0, 3.0);
    if let Some(key) = snapshot.last_tarot_planet.as_deref() {
        let key = key.trim();
        if let Some(idx) = V11_TAROT_KEYS
            .iter()
            .chain(V11_PLANET_KEYS.iter())
            .position(|candidate| key.eq_ignore_ascii_case(candidate))
        {
            feats[V11_ROUND_USAGE_FEAT_DIM + idx] = 1.0;
        }
    }
    feats
}

/// Encode a canonical snapshot (plus optional combat/boss-impact hints) into 49 v7 tokens.
pub fn encode_entity_tokens(
    snapshot: &StateSnapshot,
    combat: Option<&CombatHint>,
    boss_impact: Option<&BossImpactHint>,
) -> EntityTokens {
    encode_entity_tokens_for(TokenVersion::V7, snapshot, combat, boss_impact, None)
}

/// Encode a canonical snapshot into 49 tokens for the selected layout version.
pub fn encode_entity_tokens_for(
    version: TokenVersion,
    snapshot: &StateSnapshot,
    combat: Option<&CombatHint>,
    boss_impact: Option<&BossImpactHint>,
    physics: Option<&PhysicsHint>,
) -> EntityTokens {
    let mut tokens = EntityTokens::zeroed_for(version);
    encode_entity_tokens_impl(version, snapshot, combat, boss_impact, physics, &mut tokens);
    tokens
}

/// Encode into caller-provided `EntityTokens` storage, resetting it to the exact
/// `zeroed_for(version)` state so repeated calls are bit-identical to `_for`.
pub fn encode_entity_tokens_into(
    version: TokenVersion,
    snapshot: &StateSnapshot,
    combat: Option<&CombatHint>,
    boss_impact: Option<&BossImpactHint>,
    physics: Option<&PhysicsHint>,
    tokens: &mut EntityTokens,
) {
    tokens.version = version;
    tokens.global.fill(0.0);
    tokens.group_feats.fill(0.0);
    tokens.cat_ids.fill(0);
    tokens.pad_mask.fill(1);
    tokens.truncation.fill(0);
    encode_entity_tokens_impl(version, snapshot, combat, boss_impact, physics, tokens);
}

fn encode_entity_tokens_impl(
    version: TokenVersion,
    snapshot: &StateSnapshot,
    combat: Option<&CombatHint>,
    boss_impact: Option<&BossImpactHint>,
    physics: Option<&PhysicsHint>,
    tokens: &mut EntityTokens,
) {
    tokens.version = version;
    tokens.pad_mask[0] = 0; // GLOBAL token is never masked
    let dims = version.group_dims();
    let offsets = version.group_flat_offsets();

    let g = encode_global_feats(snapshot);
    for (dst, &src) in tokens.global[..GLOBAL_DIM].iter_mut().zip(g.iter()) {
        *dst = src as f32;
    }
    let s = encode_solver_feats(snapshot, combat);
    let solver_end = GLOBAL_DIM + s.len();
    for (dst, &src) in tokens.global[GLOBAL_DIM..solver_end]
        .iter_mut()
        .zip(s.iter())
    {
        *dst = src as f32;
    }
    // v7 stake-modifier flags (5 features after `obs_v4` global + 4 solver hints).
    let modifier_feats = [
        flag(snapshot.no_blind_reward_small),
        (snapshot.stake_scaling.max(0.0) / 3.0).clamp(0.0, 1.0),
        flag(snapshot.enable_eternals_in_shop),
        flag(snapshot.enable_perishables_in_shop),
        flag(snapshot.enable_rentals_in_shop),
    ];
    for (dst, &src) in tokens.global[solver_end..GLOBAL_TOKEN_DIM]
        .iter_mut()
        .zip(modifier_feats.iter())
    {
        *dst = src as f32;
    }
    if version.uses_v8_layout() {
        let extra = encode_v8_global_extra(snapshot);
        for (dst, &src) in tokens.global[GLOBAL_TOKEN_DIM..GLOBAL_TOKEN_DIM_V8]
            .iter_mut()
            .zip(extra.iter())
        {
            *dst = src as f32;
        }
    }
    if matches!(
        version,
        TokenVersion::V9AllDeck | TokenVersion::V10ZeroDrop | TokenVersion::V11ZeroDropP2
    ) {
        let extra = encode_v9_deck_extra(snapshot);
        for (dst, &src) in tokens.global[GLOBAL_TOKEN_DIM_V8..GLOBAL_TOKEN_DIM_V9]
            .iter_mut()
            .zip(extra.iter())
        {
            *dst = src as f32;
        }
    }
    if version == TokenVersion::V11ZeroDropP2 {
        let extra = encode_v11_p2_global_extra(snapshot);
        for (dst, &src) in tokens.global[GLOBAL_TOKEN_DIM_V10..GLOBAL_TOKEN_DIM_V11]
            .iter_mut()
            .zip(extra.iter())
        {
            *dst = src as f32;
        }
    }

    let mut real_counts = [0usize; TOKEN_GROUPS];
    const HAND: usize = 0;
    const JOKERS: usize = 1;
    const CONSUMABLES: usize = 2;
    const SHOP: usize = 3;
    const PACK: usize = 4;
    const BOSS: usize = 5;
    const HAND_LEVELS: usize = 6;
    const DECK_SUMMARY: usize = 7;
    const VOUCHERS: usize = 8;
    const TAGS: usize = 9;

    for card in &snapshot.hand {
        let (feats, cats) = encode_hand_card(card);
        push_row(tokens, HAND, &mut real_counts, &feats, &cats, dims, offsets);
    }
    for (j_idx, joker) in snapshot.jokers.iter().enumerate() {
        let drop_delta = match physics {
            Some(p) if j_idx < 10 => [
                p.joker_drop_delta_score[j_idx],
                p.joker_drop_delta_chips[j_idx],
                p.joker_drop_delta_mult[j_idx],
            ],
            _ => [0.0; 3],
        };
        let (feats, cats) = encode_joker(joker, drop_delta);
        push_row(
            tokens,
            JOKERS,
            &mut real_counts,
            &feats,
            &cats,
            dims,
            offsets,
        );
    }
    for cons in &snapshot.consumables {
        let (feats, cats) = encode_consumable(cons);
        push_row(
            tokens,
            CONSUMABLES,
            &mut real_counts,
            &feats,
            &cats,
            dims,
            offsets,
        );
    }
    let mut shop_slot = 0usize;
    let mut shop_row = |item: &ShopItemView,
                        subtype_override: Option<i64>,
                        tokens: &mut EntityTokens,
                        real_counts: &mut [usize; TOKEN_GROUPS]| {
        let deltas = match physics {
            Some(p) if shop_slot < 8 => [
                p.shop_delta_score[shop_slot],
                p.shop_delta_chips[shop_slot],
                p.shop_delta_mult[shop_slot],
            ],
            _ => [0.0; 3],
        };
        let interest_loss = if version.uses_v8_layout() {
            interest_loss_if_bought(snapshot, item.cost, item.rental)
        } else {
            0.0
        };
        let (feats, cats) = encode_shop_item(item, subtype_override, deltas, interest_loss);
        push_row(tokens, SHOP, real_counts, &feats, &cats, dims, offsets);
        shop_slot += 1;
    };
    for item in &snapshot.shop_items {
        shop_row(item, None, tokens, &mut real_counts);
    }
    for voucher in &snapshot.shop_vouchers {
        shop_row(voucher, Some(SUBTYPE_VOUCHER), tokens, &mut real_counts);
    }
    for booster in &snapshot.shop_boosters {
        shop_row(booster, Some(SUBTYPE_BOOSTER), tokens, &mut real_counts);
    }
    for (p_idx, card) in snapshot.pack_cards.iter().enumerate() {
        let deltas = match physics {
            Some(p) if p_idx < 5 => [
                p.pack_delta_score[p_idx],
                p.pack_delta_chips[p_idx],
                p.pack_delta_mult[p_idx],
            ],
            _ => [0.0; 3],
        };
        let (feats, cats) = encode_pack_card(card, deltas);
        push_row(tokens, PACK, &mut real_counts, &feats, &cats, dims, offsets);
    }
    let zero_cats = [0i64; NUM_CAT_FIELDS];
    let boss_feats = encode_boss_context(snapshot, combat, version);
    push_row(
        tokens,
        BOSS,
        &mut real_counts,
        &boss_feats,
        &zero_cats,
        dims,
        offsets,
    );
    let hand_feats = encode_hand_levels_context(snapshot);
    push_row(
        tokens,
        HAND_LEVELS,
        &mut real_counts,
        &hand_feats,
        &zero_cats,
        dims,
        offsets,
    );
    let deck_feats = encode_deck_summary_context(snapshot, combat, boss_impact, version);
    push_row(
        tokens,
        DECK_SUMMARY,
        &mut real_counts,
        &deck_feats,
        &zero_cats,
        dims,
        offsets,
    );
    let (voucher_feats, has_vouchers) = encode_vouchers_context(snapshot);
    if has_vouchers {
        push_row(
            tokens,
            VOUCHERS,
            &mut real_counts,
            &voucher_feats,
            &zero_cats,
            dims,
            offsets,
        );
    }
    let (tag_feats, has_tags) = encode_tags_context(snapshot);
    if has_tags {
        push_row(
            tokens,
            TAGS,
            &mut real_counts,
            &tag_feats,
            &zero_cats,
            dims,
            offsets,
        );
    }

    // Padding mask: 0 for real entity slots, 1 for empty/padded slots (index 0 GLOBAL is 0).
    // `[VOUCHERS]`/`[TAGS]` stay masked when their source fields are all empty.
    for gi in 0..TOKEN_GROUPS {
        let slot_offset = GROUP_SLOT_OFFSETS[gi];
        for slot in 0..GROUP_MAX_SLOTS[gi] {
            tokens.pad_mask[1 + slot_offset + slot] = u8::from(slot >= real_counts[gi]);
        }
    }
}

/// Convenience for v8 physics with an optional physics hint.
pub fn encode_entity_tokens_v8(
    snapshot: &StateSnapshot,
    combat: Option<&CombatHint>,
    boss_impact: Option<&BossImpactHint>,
    physics: Option<&PhysicsHint>,
) -> EntityTokens {
    encode_entity_tokens_for(
        TokenVersion::V8Physics,
        snapshot,
        combat,
        boss_impact,
        physics,
    )
}

/// F3: deterministic public-state deck baseline probe (implemented in `balatro-solver`,
/// re-exported via `crate::token_encoder` consumers). This module defines only the layout
/// and boss-target helpers used by the probe.
pub fn boss_mult_for_v8(key: &str) -> f64 {
    boss_chip_mult(key)
}

/// F1 test helper: exact stake x ante boss target table used by V1 verification.
pub fn v1_boss_target(snapshot: &StateSnapshot, ante: u32, key: Option<&str>) -> f64 {
    boss_target_chips(snapshot, ante, key, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::PhysicsHint;

    #[test]
    fn layout_constants_are_consistent() {
        assert_eq!(GROUP_SLOT_OFFSETS[TOKEN_GROUPS], ENTITY_SLOTS);
        assert_eq!(TOKEN_SEQ_LEN, 49);
        assert_eq!(ENTITY_SLOTS, 48);
        assert_eq!(GROUP_FLAT_DIM, 666);
        assert_eq!(GROUP_FLAT_DIM_V8, 825);
        assert_eq!(GROUP_FLAT_DIM_V10, 1497);
        assert_eq!(DECK_SUMMARY_FEAT_DIM, 68);
        assert_eq!(DECK_SUMMARY_FEAT_DIM_V8, 100);
        assert_eq!(GROUP_FLAT_OFFSETS[8], 585);
        assert_eq!(GROUP_FLAT_OFFSETS[9], 618);
        assert_eq!(GROUP_FLAT_OFFSETS_V8[8], 744);
        assert_eq!(GROUP_FLAT_OFFSETS_V8[9], 777);
        assert_eq!(GROUP_FLAT_OFFSETS_V10[8], 1416);
        assert_eq!(GROUP_FLAT_OFFSETS_V10[9], 1449);
        assert_eq!(GLOBAL_TOKEN_DIM, 186);
        assert_eq!(GLOBAL_TOKEN_DIM_V8, 190);
        assert_eq!(GLOBAL_TOKEN_DIM_V9, 211);
        assert_eq!(GLOBAL_TOKEN_DIM_V10, 211);
        assert_eq!(GLOBAL_TOKEN_DIM_V11, 252);
        assert_eq!(GROUP_FLAT_DIM_V11, 1497);
        assert_eq!(V11_ROUND_USAGE_FEAT_DIM, 7);
        assert_eq!(V11_TAROT_KEYS.len(), 22);
        assert_eq!(V11_PLANET_KEYS.len(), 12);
        assert_eq!(V11_LAST_TAROT_PLANET_DIM, 34);
        assert_eq!(V9_DECK_KEYS.len(), 15);
        assert_eq!(VOUCHER_FEAT_DIM, 33);
        assert_eq!(TAG_FEAT_DIM, 48);
        assert_eq!(GROUP_DIMS_V10[1], 43);
        assert_eq!(GROUP_DIMS_V10[3], 44);
        assert_eq!(GROUP_DIMS_V10[4], 48);
        assert_eq!(GROUP_DIMS_V10[5], 78);
        let mut flat = 0usize;
        for gi in 0..TOKEN_GROUPS {
            assert_eq!(GROUP_FLAT_OFFSETS[gi], flat);
            flat += GROUP_MAX_SLOTS[gi] * GROUP_DIMS[gi];
        }
        assert_eq!(flat, GROUP_FLAT_DIM);
        assert_eq!(GROUP_FLAT_OFFSETS[TOKEN_GROUPS], GROUP_FLAT_DIM);
        let mut flat8 = 0usize;
        for gi in 0..TOKEN_GROUPS {
            assert_eq!(GROUP_FLAT_OFFSETS_V8[gi], flat8);
            flat8 += GROUP_MAX_SLOTS[gi] * GROUP_DIMS_V8[gi];
        }
        assert_eq!(flat8, GROUP_FLAT_DIM_V8);
        assert_eq!(GROUP_FLAT_OFFSETS_V8[TOKEN_GROUPS], GROUP_FLAT_DIM_V8);
        let mut flat10 = 0usize;
        for gi in 0..TOKEN_GROUPS {
            assert_eq!(GROUP_FLAT_OFFSETS_V10[gi], flat10);
            flat10 += GROUP_MAX_SLOTS[gi] * GROUP_DIMS_V10[gi];
        }
        assert_eq!(flat10, GROUP_FLAT_DIM_V10);
        assert_eq!(GROUP_FLAT_OFFSETS_V10[TOKEN_GROUPS], GROUP_FLAT_DIM_V10);
        assert_eq!(GROUP_DIMS_V11, GROUP_DIMS_V10);
        assert_eq!(GROUP_FLAT_OFFSETS_V11, GROUP_FLAT_OFFSETS_V10);
        assert_eq!(GROUP_FLAT_DIM_V11, GROUP_FLAT_DIM_V10);
    }

    #[test]
    fn f5_shop_overflow_preserves_canonical_item_voucher_booster_order_and_telemetry() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/shop.json"))
                .expect("fixture json");
        let base: StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("fixture snapshot");
        let item = base.shop_items[0].clone();
        let voucher = base.shop_vouchers[0].clone();
        let booster = base.shop_boosters[0].clone();

        // 8 items fill the shop region; voucher + boosters overflow and are counted.
        let mut snap = base.clone();
        snap.shop_items = (0..8)
            .map(|i| {
                let mut it = item.clone();
                it.index = i;
                it.cost = 1 + i as i64;
                it
            })
            .collect();
        snap.shop_vouchers = vec![voucher.clone()];
        snap.shop_boosters = vec![booster.clone(), booster.clone()];
        let tokens = encode_entity_tokens_for(TokenVersion::V11ZeroDropP2, &snap, None, None, None);
        assert_eq!(tokens.version, TokenVersion::V11ZeroDropP2);
        assert_eq!(tokens.global_active().len(), 252);
        assert_eq!(tokens.group_active().len(), 1497);
        assert_eq!(tokens.truncation[3], 3, "1 voucher + 2 boosters truncated");
        assert_eq!(tokens.truncation.iter().sum::<u32>(), 3);
        let shop_slot_base = GROUP_SLOT_OFFSETS[3];
        for slot in 0..8 {
            let subtype = tokens.cat_ids[(shop_slot_base + slot) * NUM_CAT_FIELDS + 1];
            assert_ne!(subtype, SUBTYPE_VOUCHER);
            assert_ne!(subtype, SUBTYPE_BOOSTER);
            assert_eq!(tokens.pad_mask[1 + shop_slot_base + slot], 0);
        }

        // Mixed overflow: 2 items + 1 voucher + 6 boosters (9 total) keeps first 5 boosters.
        let mut mixed = base.clone();
        mixed.shop_items = (0..2)
            .map(|i| {
                let mut it = item.clone();
                it.index = i;
                it
            })
            .collect();
        mixed.shop_vouchers = vec![voucher.clone()];
        mixed.shop_boosters = (0..6)
            .map(|i| {
                let mut b = booster.clone();
                b.index = i;
                b.key = format!("p_arcana_normal_{}", i + 1).into();
                b
            })
            .collect();
        let mixed_tokens =
            encode_entity_tokens_for(TokenVersion::V11ZeroDropP2, &mixed, None, None, None);
        assert_eq!(
            mixed_tokens.truncation[3], 1,
            "9 shop entries -> 1 truncated"
        );
        assert_eq!(mixed_tokens.truncation.iter().sum::<u32>(), 1);
        let subtype =
            |slot: usize| mixed_tokens.cat_ids[(shop_slot_base + slot) * NUM_CAT_FIELDS + 1];
        assert_eq!(
            subtype(2),
            SUBTYPE_VOUCHER,
            "voucher occupies shop offset 2"
        );
        for slot in 3..8 {
            assert_eq!(
                subtype(slot),
                SUBTYPE_BOOSTER,
                "booster occupies shop offset {slot}"
            );
        }
        // Shop feature flags at slots 2/3 indicate voucher/booster subtype respectively.
        let shop_off = GROUP_FLAT_OFFSETS_V11[3];
        let shop_dim = GROUP_DIMS_V11[3];
        assert_eq!(mixed_tokens.group_feats[shop_off + 2 * shop_dim + 6], 1.0);
        assert_eq!(mixed_tokens.group_feats[shop_off + 3 * shop_dim + 7], 1.0);
        // No layout dimension changes for v11 (append-only invariant).
        assert_eq!(GROUP_MAX_SLOTS, [16, 10, 4, 8, 5, 1, 1, 1, 1, 1]);
        assert_eq!(GROUP_FLAT_OFFSETS_V11, GROUP_FLAT_OFFSETS_V10);
        assert_eq!(GROUP_DIMS_V11, GROUP_DIMS_V10);
    }

    #[test]
    fn fixture_tokens_have_zero_truncation_and_expected_padding() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/shop.json"))
                .expect("fixture json");
        let snap: StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("fixture snapshot");
        let tokens = encode_entity_tokens(&snap, None, None);
        assert_eq!(tokens.version, TokenVersion::V7);
        assert_eq!(tokens.truncation, [0; TOKEN_GROUPS]);
        assert_eq!(tokens.pad_mask[0], 0);
        let real = tokens.pad_mask.iter().filter(|&&p| p == 0).count();
        assert!(real >= 1);
        assert!(tokens.group_feats.iter().all(|v| v.is_finite()));
        assert!(tokens.global.iter().all(|v| v.is_finite()));
        let tokens8 = encode_entity_tokens_v8(&snap, None, None, None);
        assert_eq!(tokens8.version, TokenVersion::V8Physics);
        assert_eq!(tokens8.global_active().len(), 190);
        assert_eq!(tokens8.group_active().len(), 825);
        assert_eq!(tokens8.pad_mask, tokens.pad_mask);
        assert!(tokens8.group_feats.iter().all(|v| v.is_finite()));
        // v7 prefix bit-identical inside v8? Groups differ offsets after jokers, so only
        // GLOBAL prefix and hand/pack layout match; check GLOBAL base 186 is bit-identical.
        assert_eq!(
            tokens.global[..GLOBAL_TOKEN_DIM]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            tokens8.global[..GLOBAL_TOKEN_DIM]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    #[allow(clippy::type_complexity)]
    fn v9_all_deck_one_hot_rules_and_v8_prefix_parity() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/selecting_hand.json"))
                .expect("fixture json");
        let base_snap: StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("fixture snapshot");
        assert_eq!(
            TokenVersion::parse("v9_all_deck"),
            Some(TokenVersion::V9AllDeck)
        );
        assert_eq!(TokenVersion::V9AllDeck.as_str(), "v9_all_deck");
        assert_eq!(TokenVersion::V9AllDeck.global_dim(), 211);
        assert_eq!(TokenVersion::V9AllDeck.group_flat_dim(), 825);

        for (idx, key) in V9_DECK_KEYS.iter().enumerate() {
            let mut snap = base_snap.clone();
            snap.back = (*key).to_string().into();
            let v8 = encode_entity_tokens_for(TokenVersion::V8Physics, &snap, None, None, None);
            let v9 = encode_entity_tokens_for(TokenVersion::V9AllDeck, &snap, None, None, None);
            assert_eq!(v8.global_active().len(), 190);
            assert_eq!(v9.global_active().len(), 211);
            assert_eq!(v8.group_active().len(), 825);
            assert_eq!(v9.group_active().len(), 825);
            for (j, expected) in (0..15).map(|j| (j, if j == idx { 1.0f32 } else { 0.0f32 })) {
                assert_eq!(
                    v9.global[GLOBAL_TOKEN_DIM_V8 + j],
                    expected,
                    "deck {key} one-hot {j}"
                );
            }
            for (slot, &value) in v9.global[GLOBAL_TOKEN_DIM_V8..GLOBAL_TOKEN_DIM_V9]
                .iter()
                .enumerate()
            {
                if slot < 15 {
                    assert_eq!(value, if slot == idx { 1.0 } else { 0.0 });
                } else {
                    assert!(value.is_finite(), "deck rule slot {slot} finite");
                }
            }
            let prefix_diff = v8
                .global_active()
                .iter()
                .zip(v9.global_active().iter())
                .map(|(a, b)| (*a - *b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(prefix_diff, 0.0, "Global[0..190] differs for deck {key}");
            assert_eq!(
                v8.group_active(),
                v9.group_active(),
                "Group differs for deck {key}"
            );
            assert_eq!(v8.cat_ids, v9.cat_ids);
            assert_eq!(v8.pad_mask, v9.pad_mask);
        }

        let rule_cases: [(&str, bool, f64, i32, i32, f64, [f32; 6]); 4] = [
            (
                "b_plasma",
                false,
                2.0,
                1,
                0,
                0.0,
                [0.0, 1.0, 0.5, 0.0, 0.0, 1.0],
            ),
            (
                "b_green",
                true,
                1.0,
                2,
                1,
                0.0,
                [1.0, 0.5, 1.0, 1.0, 0.0, 0.0],
            ),
            (
                "b_ghost",
                false,
                1.0,
                1,
                0,
                2.0,
                [0.0, 0.5, 0.5, 0.0, 1.0, 0.0],
            ),
            (
                "Plasma Deck",
                false,
                2.0,
                1,
                0,
                0.0,
                [0.0, 1.0, 0.5, 0.0, 0.0, 1.0],
            ),
        ];
        for (back, no_interest, ante_scaling, mph, mpd, spectral, expected) in rule_cases {
            let mut snap = base_snap.clone();
            snap.back = back.to_string().into();
            snap.no_interest = no_interest;
            snap.ante_scaling = ante_scaling;
            snap.money_per_hand = mph;
            snap.money_per_discard = mpd;
            snap.spectral_rate = spectral;
            let v9 = encode_entity_tokens_for(TokenVersion::V9AllDeck, &snap, None, None, None);
            assert_eq!(
                &v9.global[GLOBAL_TOKEN_DIM_V8 + 15..GLOBAL_TOKEN_DIM_V9],
                &expected,
                "v9 deck rule vector mismatch for {back}"
            );
        }
    }

    #[test]
    fn deck_summary_derived_suit_shape_features_are_populated() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/selecting_hand.json"))
                .expect("fixture json");
        let mut snap: StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("fixture snapshot");
        snap.deck_summary.suit_counts = [22, 12, 9, 9];
        snap.deck_summary.remaining_suit_counts = [10, 6, 5, 3];
        snap.deck_total = 52;
        snap.deck_remaining = 24;
        let feats = encode_deck_summary_context(&snap, None, None, TokenVersion::V7);
        assert_eq!(feats.len(), DECK_SUMMARY_FEAT_DIM_V8);
        assert_eq!(feats[48], 1.0);
        assert_eq!(&feats[49..52], &[0.0, 0.0, 0.0]);
        assert!((feats[52] - (22.0 / 52.0 - 0.25)).abs() < 1e-12);
        assert!((feats[56] - 22.0 / 52.0).abs() < 1e-12);
        assert!((feats[57] - 9.0 / 52.0).abs() < 1e-12);
        assert!((feats[58] - 13.0 / 52.0).abs() < 1e-12);
        assert!(feats[59] > 0.0 && feats[59] < 1.0);
        assert!((feats[60] - 10.0 / 24.0).abs() < 1e-12);
        assert!((feats[61] - 3.0 / 24.0).abs() < 1e-12);
        assert!((feats[62] - 7.0 / 24.0).abs() < 1e-12);
        assert!(feats[63] > 0.0 && feats[63] < 1.0);
        assert_eq!(feats[64], 0.0);
        assert_eq!(feats[65], 0.0);
        assert_eq!(feats[66], 0.0);
        assert_eq!(feats[67], 0.0);

        snap.blind_chips = 500.0;
        let hint = CombatHint {
            expected_score: 100.0,
            clears_blind: false,
            hand_type: "Pair".to_string(),
            best_discard_ev: 1250.0,
            discard_upgrade_prob: 0.375,
            ..Default::default()
        };
        let with_combat = encode_deck_summary_context(&snap, Some(&hint), None, TokenVersion::V7);
        assert_eq!(with_combat[64], 2.0);
        assert_eq!(with_combat[65], 0.375);
        let hint_small = CombatHint {
            best_discard_ev: 125.0,
            ..hint
        };
        assert_eq!(
            encode_deck_summary_context(&snap, Some(&hint_small), None, TokenVersion::V7)[64],
            0.25
        );

        let impact = BossImpactHint {
            boss_score_ratio: 0.25,
            boss_expected_hands_ratio: 1.75,
        };
        let with_impact = encode_deck_summary_context(&snap, None, Some(&impact), TokenVersion::V7);
        assert_eq!(with_impact[66], 0.25);
        assert_eq!(with_impact[67], 1.75);
        let clamped = BossImpactHint {
            boss_score_ratio: 9.0,
            boss_expected_hands_ratio: -2.0,
        };
        let with_clamped =
            encode_deck_summary_context(&snap, None, Some(&clamped), TokenVersion::V7);
        assert_eq!(with_clamped[66], 2.0);
        assert_eq!(with_clamped[67], 0.0);
    }

    #[test]
    fn v8_boss_feat66_lethal_clear_includes_accumulated_chips() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/selecting_hand.json"))
                .expect("fixture json");
        let mut snap: StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("fixture snapshot");
        snap.phase = PhaseKind::SelectingHand;
        snap.blind_chips = 1000.0;
        let hint_accum_clear = CombatHint {
            expected_score: 150.0,
            clears_blind: false,
            ..Default::default()
        };
        // chips == 0 keeps legacy one-shot behavior (expected < blind -> 0).
        snap.chips = 0.0;
        let zero_feats =
            encode_boss_context(&snap, Some(&hint_accum_clear), TokenVersion::V8Physics);
        assert_eq!(zero_feats[66], 0.0);
        let hint_zero_clear = CombatHint {
            expected_score: 1000.0,
            ..hint_accum_clear.clone()
        };
        let zero_clear_feats =
            encode_boss_context(&snap, Some(&hint_zero_clear), TokenVersion::V8Physics);
        assert_eq!(zero_clear_feats[66], 1.0);
        // chips=900 + expected=150 >= 1000 > 150 -> lethal 1.0.
        snap.chips = 900.0;
        let accum_feats =
            encode_boss_context(&snap, Some(&hint_accum_clear), TokenVersion::V8Physics);
        assert_eq!(accum_feats[66], 1.0);
        let hint_accum_short = CombatHint {
            expected_score: 99.0,
            ..hint_accum_clear
        };
        let short_feats =
            encode_boss_context(&snap, Some(&hint_accum_short), TokenVersion::V8Physics);
        assert_eq!(short_feats[66], 0.0);
    }

    #[test]
    fn voucher_and_tag_tokens_respect_all_zero_padding() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/shop.json"))
                .expect("fixture json");
        let mut snap: StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("fixture snapshot");
        snap.used_vouchers = Vec::new();
        snap.held_tags = Vec::new();
        snap.blind_tags = vec![None, None];
        let tokens = encode_entity_tokens(&snap, None, None);
        assert_eq!(tokens.truncation, [0; TOKEN_GROUPS]);
        assert_eq!(tokens.pad_mask[47], 1);
        assert_eq!(tokens.pad_mask[48], 1);

        snap.used_vouchers = vec![
            "v_telescope".to_string().into(),
            "v_grabber".to_string().into(),
        ];
        snap.held_tags = vec!["tag_double".to_string().into()];
        snap.blind_tags = vec![Some("tag_skip".to_string().into()), None];
        let tokens = encode_entity_tokens(&snap, None, None);
        assert_eq!(tokens.pad_mask[47], 0);
        assert_eq!(tokens.pad_mask[48], 0);
        let vs = GROUP_FLAT_OFFSETS[8];
        assert_eq!(
            tokens.group_feats[vs + voucher_key_index("v_telescope").unwrap()],
            1.0
        );
        assert_eq!(tokens.group_feats[vs + VOUCHER_KEYS.len()], 0.25);
        let ts = GROUP_FLAT_OFFSETS[9];
        assert_eq!(
            tokens.group_feats[ts + tag_key_index("tag_double").unwrap()],
            1.0
        );
        assert_eq!(
            tokens.group_feats[ts + TAG_KEYS.len() + tag_key_index("tag_skip").unwrap()],
            1.0
        );
    }

    #[test]
    fn v8_global_joker_shop_pack_boss_hand_levels_deck_summary_layout() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/shop.json"))
                .expect("fixture json");
        let mut snap: StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("fixture snapshot");
        snap.dollars = 25;
        snap.interest_cap = 25;
        snap.joker_limit = 5;
        snap.consumable_limit = 2;
        snap.jokers = Vec::new();
        snap.consumables = Vec::new();
        let mut phys = PhysicsHint::default();
        phys.joker_drop_delta_score[0] = 0.5;
        let shop_cost = snap.shop_items.first().map_or(0, |i| i.cost);
        snap.shop_items[0].cost = 5;
        let tokens = encode_entity_tokens_v8(&snap, None, None, Some(&phys));
        let g = tokens.global_active();
        assert_eq!(g.len(), 190);
        assert_eq!(g[186], 1.0); // joker_slots_free 5/5
        assert_eq!(g[187], 1.0); // consumable_slots_free 2/2
        assert!((g[188] - 1.0).abs() < 1e-6); // $25 / $25 cap progress == 1.0
        assert_eq!(g[189], 0.0); // 25 % 5 == 0
        let _ = shop_cost;
    }

    #[test]
    fn economy_pack_and_ghost_spectral_fallbacks() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/shop.json"))
                .expect("fixture json");
        let mut snap: StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("fixture snapshot");
        snap.dollars = 27;
        snap.interest_cap = 25;
        snap.no_interest = false;
        snap.interest_amount = 1;
        snap.rental_rate = 3;

        let mut normal = snap.shop_items[0].clone();
        normal.key = "j_joker".to_string().into();
        normal.set = "Joker".to_string().into();
        normal.cost = 5;
        normal.rental = false;
        let mut rental = normal.clone();
        rental.rental = true;
        let mut ghost_spectral = normal.clone();
        ghost_spectral.key = "c_familiar".to_string().into();
        ghost_spectral.set = String::new().into();
        let mut tarot = normal.clone();
        tarot.key = "c_fool".to_string().into();
        tarot.set = "   ".to_string().into();
        snap.shop_items = vec![normal, rental, ghost_spectral, tarot];
        snap.pack_cards = vec![{
            let mut c = snap.shop_items[0].clone();
            c.key = "S_A".to_string().into();
            c.set = "Default".to_string().into();
            c.rank = Some("Ace".to_string().into());
            c.suit = Some("Spades".to_string().into());
            c.base_chips = 11.0;
            c.is_playing_card = true;
            c
        }];
        let tokens = encode_entity_tokens_v8(&snap, None, None, None);
        let shop_off = GROUP_FLAT_OFFSETS_V8[3];
        let shop_dim = GROUP_DIMS_V8[3];
        let mut shop_cats = Vec::new();
        for slot in 0..4 {
            let start = (GROUP_SLOT_OFFSETS[3] + slot) * NUM_CAT_FIELDS;
            shop_cats.push(tokens.cat_ids[start + 1]);
        }
        assert_eq!(
            shop_cats,
            vec![
                SUBTYPE_JOKER,
                SUBTYPE_JOKER,
                SUBTYPE_SPECTRAL,
                SUBTYPE_TAROT
            ]
        );
        // $27 buy $5 -> $22: $5 interest -> $4 = $1 loss. Rental also deducts $3 -> $19 -> $3 = $2.
        assert_eq!(tokens.group_feats[shop_off + 15], 1.0);
        assert_eq!(tokens.group_feats[shop_off + shop_dim + 15], 2.0);

        let pack_off = GROUP_FLAT_OFFSETS_V8[4];
        assert_eq!(tokens.group_feats[pack_off], 1.0); // Ace rank
        assert_eq!(tokens.group_feats[pack_off + 4], 1.0); // Spades one-hot
        assert!((tokens.group_feats[pack_off + 5] - 11.0 / 50.0).abs() < 1e-6);
        assert_eq!(tokens.group_feats[pack_off + 6], 0.0); // playing card marker
        let pack_cat_start = (GROUP_SLOT_OFFSETS[4]) * NUM_CAT_FIELDS;
        assert_eq!(tokens.cat_ids[pack_cat_start], 0);
        assert_eq!(tokens.cat_ids[pack_cat_start + 1], SUBTYPE_PLAYING_CARD);
        assert_eq!(tokens.cat_ids[pack_cat_start + 2], 14);
        assert_eq!(tokens.cat_ids[pack_cat_start + 3], 4);

        // Green Deck: no interest disables both progress and loss features.
        snap.no_interest = true;
        snap.pack_cards.clear();
        let green = encode_entity_tokens_v8(&snap, None, None, None);
        assert_eq!(green.global_active()[188], 0.0);
        assert_eq!(green.group_feats[shop_off + 15], 0.0);
        assert_eq!(interest_held(&snap), 0.0);
        snap.no_interest = false;
        snap.interest_cap = 0;
        assert_eq!(
            encode_entity_tokens_v8(&snap, None, None, None).global_active()[188],
            0.0
        );
        assert_eq!(interest_held(&snap), 0.0);

        // Ante scaling multiplies public boss chip targets.
        snap.interest_cap = 25;
        snap.ante_scaling = 2.0;
        let base = boss_target_chips(&snap, 3, Some("bl_wall"), None);
        snap.ante_scaling = 1.0;
        let unscaled = boss_target_chips(&snap, 3, Some("bl_wall"), None);
        assert!((base - 2.0 * unscaled).abs() < 1e-9);
    }

    #[test]
    fn v10_zero_drop_prefix_parity_and_f2_f3_f8_features() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/pack_opening.json"))
                .expect("fixture json");
        let mut snap: StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("fixture snapshot");
        snap.back = "b_plasma".to_string().into();
        snap.jokers[0].mult = 6.0;
        snap.jokers[0].h_mult = 12.0;
        snap.jokers[0].extra_value = 4.0;
        snap.jokers[0].to_do_poker_hand = Some("Flush".to_string().into());
        snap.jokers[0].couponed = true;
        snap.shop_items[0].mult = 8.0;
        snap.shop_items[0].x_mult = 2.0;
        snap.pack_cards[0].chips_val = 90.0;
        snap.pack_cards[0].mult_val = 25.0;
        snap.pack_cards[0].x_mult_val = 2.5;
        snap.pack_cards[0].is_scaling = true;
        snap.pack_cards[0].scaling_counter = 11.0;
        snap.orbital_hand_small = Some("Flush".to_string().into());
        snap.orbital_hand_big = Some("Pair".to_string().into());
        let v9 = encode_entity_tokens_for(TokenVersion::V9AllDeck, &snap, None, None, None);
        let v10 = encode_entity_tokens_for(TokenVersion::V10ZeroDrop, &snap, None, None, None);
        assert_eq!(
            TokenVersion::parse("v10_zero_drop"),
            Some(TokenVersion::V10ZeroDrop)
        );
        assert_eq!(TokenVersion::parse("v10"), Some(TokenVersion::V10ZeroDrop));
        assert_eq!(TokenVersion::V10ZeroDrop.as_str(), "v10_zero_drop");
        assert_eq!(v10.global_active().len(), 211);
        assert_eq!(v10.group_active().len(), 1497);
        assert_eq!(v9.group_active().len(), 825);
        assert_eq!(v9.global_active(), v10.global_active());
        assert_eq!(v9.cat_ids, v10.cat_ids);
        assert_eq!(v9.pad_mask, v10.pad_mask);
        for gi in 0..TOKEN_GROUPS {
            let old_dim = GROUP_DIMS_V8[gi];
            let old_off = GROUP_FLAT_OFFSETS_V8[gi];
            let new_off = GROUP_FLAT_OFFSETS_V10[gi];
            for slot in 0..GROUP_MAX_SLOTS[gi] {
                let a =
                    &v9.group_feats[old_off + slot * old_dim..old_off + slot * old_dim + old_dim];
                let b = &v10.group_feats[new_off + slot * GROUP_DIMS_V10[gi]
                    ..new_off + slot * GROUP_DIMS_V10[gi] + old_dim];
                assert_eq!(a, b, "v10 prefix mismatch group {gi} slot {slot}");
            }
        }
        // F2 ability slot for jokers[0]: h_mult 12/30 = 0.4 at appended index 16.
        let joker_off = GROUP_FLAT_OFFSETS_V10[1];
        assert!((v10.group_feats[joker_off + 16] - 0.4).abs() < 1e-6);
        // F3 pack joker functional stats appended at indices 15..20.
        let pack_off = GROUP_FLAT_OFFSETS_V10[4];
        assert!((v10.group_feats[pack_off + 15] - 0.9).abs() < 1e-6);
        assert!((v10.group_feats[pack_off + 16] - 25.0 / 30.0).abs() < 1e-6);
        assert_eq!(v10.group_feats[pack_off + 18], 1.0);
        // F8 orbital Small=Flush -> index 6 (0-based) -> 7/12 at boss appended index 75.
        let boss_off = GROUP_FLAT_OFFSETS_V10[5];
        assert!((v10.group_feats[boss_off + 75] - 7.0 / 12.0).abs() < 1e-6);
        assert!((v10.group_feats[boss_off + 76] - 11.0 / 12.0).abs() < 1e-6);
        assert_eq!(v10.group_feats[boss_off + 77], 0.0);
    }

    #[test]
    fn v11_zero_drop_p2_prefix_parity_and_f6_f10_features() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/round_eval.json"))
                .expect("fixture json");
        let base: StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("fixture snapshot");
        assert_eq!(
            TokenVersion::parse("v11_zero_drop_p2"),
            Some(TokenVersion::V11ZeroDropP2)
        );
        assert_eq!(
            TokenVersion::parse("v11"),
            Some(TokenVersion::V11ZeroDropP2)
        );
        assert_eq!(
            TokenVersion::parse("entity_token_v11_zero_drop_p2"),
            Some(TokenVersion::V11ZeroDropP2)
        );
        assert_eq!(TokenVersion::V11ZeroDropP2.as_str(), "v11_zero_drop_p2");
        assert_eq!(TokenVersion::V11ZeroDropP2.global_dim(), 252);
        assert_eq!(TokenVersion::V11ZeroDropP2.group_flat_dim(), 1497);
        assert_eq!(TokenVersion::V11ZeroDropP2.group_dims(), &GROUP_DIMS_V10);
        assert_eq!(
            TokenVersion::V11ZeroDropP2.group_flat_offsets(),
            &GROUP_FLAT_OFFSETS_V10
        );

        let mut snap = base.clone();
        snap.round_hands_played = 6;
        snap.round_discards_used = 3;
        snap.round_cash_out = 12.0;
        snap.usage_tarot = 5;
        snap.usage_planet = 2;
        snap.usage_spectral = 1;
        snap.usage_all = 9;
        snap.last_tarot_planet = Some("c_pluto".to_string().into());
        let v10 = encode_entity_tokens_for(TokenVersion::V10ZeroDrop, &snap, None, None, None);
        let v11 = encode_entity_tokens_for(TokenVersion::V11ZeroDropP2, &snap, None, None, None);
        assert_eq!(v11.global_active().len(), 252);
        assert_eq!(v11.group_active().len(), 1497);
        assert_eq!(v10.global_active(), &v11.global[..GLOBAL_TOKEN_DIM_V10]);
        assert_eq!(v10.group_active(), v11.group_active());
        assert_eq!(v10.cat_ids, v11.cat_ids);
        assert_eq!(v10.pad_mask, v11.pad_mask);
        // Prefix boolean g[176] stays unchanged.
        assert_eq!(v11.global[176], 1.0);
        assert!((v11.global[211] - 6.0 / 8.0).abs() < 1e-6);
        assert!((v11.global[212] - 3.0 / 6.0).abs() < 1e-6);
        assert!((v11.global[213] - (12.0f64.ln_1p() / 4.0) as f32).abs() < 1e-6);
        assert!((v11.global[214] - (5.0f64.ln_1p() / 4.0) as f32).abs() < 1e-6);
        assert!((v11.global[215] - (2.0f64.ln_1p() / 4.0) as f32).abs() < 1e-6);
        assert!((v11.global[216] - (1.0f64.ln_1p() / 4.0) as f32).abs() < 1e-6);
        assert!((v11.global[217] - (9.0f64.ln_1p() / 4.0) as f32).abs() < 1e-6);
        let onehot_start = GLOBAL_TOKEN_DIM_V10 + V11_ROUND_USAGE_FEAT_DIM;
        // c_pluto is first Planet key -> index 22 after 22 Tarot keys.
        assert_eq!(v11.global[onehot_start + 22], 1.0);
        assert_eq!(
            v11.global[onehot_start..onehot_start + V11_LAST_TAROT_PLANET_DIM]
                .iter()
                .filter(|&&v| v == 1.0)
                .count(),
            1
        );

        for (idx, key) in V11_TAROT_KEYS
            .iter()
            .chain(V11_PLANET_KEYS.iter())
            .enumerate()
        {
            let mut keyed = base.clone();
            keyed.last_tarot_planet = Some((*key).to_string().into());
            let tokens =
                encode_entity_tokens_for(TokenVersion::V11ZeroDropP2, &keyed, None, None, None);
            assert_eq!(tokens.global[176], 1.0, "prefix presence for {key}");
            for j in 0..V11_LAST_TAROT_PLANET_DIM {
                assert_eq!(
                    tokens.global[onehot_start + j],
                    if j == idx { 1.0 } else { 0.0 },
                    "key {key} one-hot slot {j}"
                );
            }
        }
        let mut none_snap = base.clone();
        none_snap.last_tarot_planet = None;
        let none_tokens =
            encode_entity_tokens_for(TokenVersion::V11ZeroDropP2, &none_snap, None, None, None);
        assert_eq!(none_tokens.global[176], 0.0);
        assert!(
            none_tokens.global[onehot_start..onehot_start + V11_LAST_TAROT_PLANET_DIM]
                .iter()
                .all(|&v| v == 0.0)
        );
        // Saturation clamps for F6 normalization.
        let mut high = base.clone();
        high.round_hands_played = 100;
        high.round_discards_used = 100;
        high.round_cash_out = 1.0e9;
        high.usage_all = 1_000_000;
        let high_tokens =
            encode_entity_tokens_for(TokenVersion::V11ZeroDropP2, &high, None, None, None);
        assert_eq!(high_tokens.global[211], 2.0);
        assert_eq!(high_tokens.global[212], 2.0);
        assert_eq!(high_tokens.global[213], 3.0);
        assert_eq!(high_tokens.global[217], 3.0);
    }
}
