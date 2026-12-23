//! Bit-exact `obs_v4` (769-dim) observation encoder, `macro_v3` (36-action) mask,
//! `UXGuard`, and macro-to-action mapping shared between Rust VecEnv and inference.

use serde_json::{Value, json};

use crate::schema::{ActionMask, PhaseKind, StateSnapshot};

pub use crate::vocab::*;

/// Lightweight combat summary passed to `encode_hybrid_obs_and_mask`.
#[derive(Clone, Debug, Default)]
pub struct CombatHint {
    pub expected_score: f64,
    pub clears_blind: bool,
    pub hand_type: String,
    /// v5 discard-value estimator raw expected next-turn best score (0 when unavailable).
    pub best_discard_ev: f64,
    /// v5 discard-value estimator probability (`[0,1]`) that one discard beats `expected_score`.
    pub discard_upgrade_prob: f64,
    /// v8: `LastScore.chips` of the best play (0 when unavailable).
    pub best_chips: f64,
    /// v8: `LastScore.mult` of the best play (0 when unavailable).
    pub best_mult: f64,
}

/// v8 public-state physics deltas for held jokers and shop/pack offers.
///
/// Arrays are indexed by the canonical token slot order (`jokers` 0..10, shop
/// `items -> vouchers -> boosters` 0..8, pack 0..5). Each delta is
/// `(log1p(after) - log1p(base)).clamp(-10, 10) / 5` averaged over the K=4 deterministic
/// public-state probe hands. Non-scoring items and unavailable probes are `0.0`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhysicsHint {
    pub joker_drop_delta_score: [f64; 10],
    pub joker_drop_delta_chips: [f64; 10],
    pub joker_drop_delta_mult: [f64; 10],
    pub shop_delta_score: [f64; 8],
    pub shop_delta_chips: [f64; 8],
    pub shop_delta_mult: [f64; 8],
    pub pack_delta_score: [f64; 5],
    pub pack_delta_chips: [f64; 5],
    pub pack_delta_mult: [f64; 5],
}

pub use crate::rules::{boss_chip_mult, boss_target_chips, stake_scaling_level};

/// v6 public-state-only boss-impact hint consumed by `deck_summary[66..68]`.
///
/// `boss_score_ratio` is the post-boss-rule best-hand score divided by the normal best-hand
/// score (neutral `1.0` when no boss applies or the boss is disabled). `boss_expected_hands_ratio`
/// is `(boss_chips / post-boss expected one-hand score) / available_hands`, with `0.0` as the
/// unavailable sentinel when no active/upcoming boss key is public.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BossImpactHint {
    pub boss_score_ratio: f64,
    pub boss_expected_hands_ratio: f64,
}

impl Default for BossImpactHint {
    fn default() -> Self {
        Self {
            boss_score_ratio: 1.0,
            boss_expected_hands_ratio: 0.0,
        }
    }
}

const BLAKE2B_IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const BLAKE2B_SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

#[inline]
fn blake2b_g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; 128], t_lo: u64, is_last: bool) {
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&BLAKE2B_IV);
    v[12] ^= t_lo;
    if is_last {
        v[14] = !v[14];
    }

    let mut m = [0u64; 16];
    for (i, chunk) in block.as_chunks::<8>().0.iter().enumerate() {
        m[i] = u64::from_le_bytes(*chunk);
    }

    for sigma in &BLAKE2B_SIGMA {
        blake2b_g(&mut v, 0, 4, 8, 12, m[sigma[0]], m[sigma[1]]);
        blake2b_g(&mut v, 1, 5, 9, 13, m[sigma[2]], m[sigma[3]]);
        blake2b_g(&mut v, 2, 6, 10, 14, m[sigma[4]], m[sigma[5]]);
        blake2b_g(&mut v, 3, 7, 11, 15, m[sigma[6]], m[sigma[7]]);
        blake2b_g(&mut v, 0, 5, 10, 15, m[sigma[8]], m[sigma[9]]);
        blake2b_g(&mut v, 1, 6, 11, 12, m[sigma[10]], m[sigma[11]]);
        blake2b_g(&mut v, 2, 7, 8, 13, m[sigma[12]], m[sigma[13]]);
        blake2b_g(&mut v, 3, 4, 9, 14, m[sigma[14]], m[sigma[15]]);
    }

    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

/// Exact match to Python `int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=2).digest(), "little") / 65535.0`.
pub fn stable_hash_bucket(key: &str) -> f64 {
    let bytes = key.as_bytes();
    let mut h = BLAKE2B_IV;
    h[0] ^= 0x01010002; // fanout=1, depth=1, keylen=0, digest_size=2

    let mut offset = 0usize;
    while bytes.len().saturating_sub(offset) > 128 {
        let mut block = [0u8; 128];
        block.copy_from_slice(&bytes[offset..offset + 128]);
        offset += 128;
        blake2b_compress(&mut h, &block, offset as u64, false);
    }

    let mut last_block = [0u8; 128];
    let rem = &bytes[offset..];
    last_block[..rem.len()].copy_from_slice(rem);
    blake2b_compress(&mut h, &last_block, bytes.len() as u64, true);

    let le = h[0].to_le_bytes();
    let raw = u16::from_le_bytes([le[0], le[1]]);
    raw as f64 / 65535.0
}

#[inline]
fn log_scale(value: f64, scale: f64) -> f64 {
    value.max(0.0).ln_1p() / scale
}

#[inline]
fn phase_index(phase: PhaseKind) -> usize {
    match phase {
        PhaseKind::BlindSelect => 0,
        PhaseKind::SelectingHand => 1,
        PhaseKind::RoundEval => 2,
        PhaseKind::Shop => 3,
        PhaseKind::PackOpening => 4,
        PhaseKind::GameOver => 5,
    }
}

#[inline]
pub(crate) fn rank_value(rank: Option<&str>) -> f64 {
    match rank {
        Some("2") => 2.0,
        Some("3") => 3.0,
        Some("4") => 4.0,
        Some("5") => 5.0,
        Some("6") => 6.0,
        Some("7") => 7.0,
        Some("8") => 8.0,
        Some("9") => 9.0,
        Some("10") => 10.0,
        Some("Jack") => 11.0,
        Some("Queen") => 12.0,
        Some("King") => 13.0,
        Some("Ace") => 14.0,
        _ => 0.0,
    }
}

#[inline]
pub(crate) fn suit_index(suit: Option<&str>) -> Option<usize> {
    match suit {
        Some("Hearts") => Some(0),
        Some("Diamonds") => Some(1),
        Some("Clubs") => Some(2),
        Some("Spades") => Some(3),
        _ => None,
    }
}

fn encode_joker_functional_fields(
    tok: &mut [f64; ENTITY_DIM],
    chips_val: f64,
    mult_val: f64,
    x_mult_val: f64,
    is_scaling: bool,
    scaling_counter: f64,
    edition: Option<&str>,
) {
    let xm = x_mult_val.max(1.0);
    tok[6] = (chips_val / 100.0).clamp(0.0, 2.5);
    tok[7] = (mult_val / 30.0).clamp(0.0, 3.0);
    tok[8] = log_scale((xm - 1.0).max(0.0), 2.0).min(3.0);
    tok[9] = if is_scaling { 1.0 } else { 0.0 };
    tok[10] = log_scale(scaling_counter.max(0.0), 4.0).min(3.0);
    tok[14] = if edition == Some("negative") {
        1.0
    } else {
        0.0
    };
}

/// Encode the `GLOBAL_DIM` (177-dim) global features portion of `obs_v4`.
pub fn encode_global_feats(snapshot: &StateSnapshot) -> [f64; GLOBAL_DIM] {
    let mut g = [0.0f64; GLOBAL_DIM];

    g[phase_index(snapshot.phase)] = 1.0;

    let ante = snapshot.ante as f64;
    let round_num = snapshot.round as f64;
    let stake = snapshot.stake as f64;
    let dollars = snapshot.dollars as f64;
    let hands_left = snapshot.hands_left as f64;
    let discards_left = snapshot.discards_left as f64;
    let chips = snapshot.chips;
    let blind_chips = snapshot.blind_chips.max(1.0);
    let joker_limit = (snapshot.joker_limit.max(1)) as f64;
    let deck_rem = snapshot.deck_remaining as f64;
    let deck_tot = (snapshot.deck_total.max(1)) as f64;

    g[6] = (ante / 8.0).min(1.5);
    g[7] = (round_num / 24.0).min(1.5);
    g[8] = stake / 8.0;
    g[9] = (dollars / 25.0).clamp(-0.5, 2.0);
    g[10] = hands_left / 6.0;
    g[11] = discards_left / 6.0;
    g[12] = if blind_chips > 1.0 {
        (chips / blind_chips).min(2.0)
    } else {
        0.0
    };
    g[13] = log_scale(blind_chips, 16.0);
    g[14] = snapshot.jokers.len() as f64 / joker_limit;
    g[15] = deck_rem / deck_tot;

    // obs_v2.1 (16..36): Poker hand scaling & levels
    for (h_idx, h) in snapshot.poker_hands.iter().take(12).enumerate() {
        g[16 + h_idx] = log_scale((h.chips * h.mult).max(0.0), 12.0).min(3.0);
    }
    for (std_i, h_idx) in (3..12).enumerate() {
        if let Some(h) = snapshot.poker_hands.get(h_idx) {
            let lvl = h.level as f64;
            g[28 + std_i] = ((lvl - 1.0).max(0.0) / 8.0).min(2.0);
        }
    }

    // obs_v2.1 (37..47): Public View Deck composition ratios
    let ds = &snapshot.deck_summary;
    for s_i in 0..4 {
        g[37 + s_i] = (ds.suit_counts[s_i] as f64 / deck_tot).min(1.5);
    }
    g[41] = (ds.face_cards as f64 / deck_tot).min(1.5);
    g[42] = (ds.aces as f64 / deck_tot).min(1.5);
    g[43] = (ds.enhanced_cards as f64 / deck_tot).min(1.5);
    g[44] = (ds.steel_cards as f64 / deck_tot).min(1.5);
    g[45] = (ds.glass_cards as f64 / deck_tot).min(1.5);
    g[46] = (ds.edition_cards as f64 / deck_tot).min(1.5);
    g[47] = (ds.seal_cards as f64 / deck_tot).min(1.5);

    // obs_v2.1 (48..49): Aggregate held xMult Joker synergy
    let mut xmult_count = 0usize;
    let mut total_xmult = 1.0f64;
    for j in &snapshot.jokers {
        if j.x_mult_val > 1.0 {
            xmult_count += 1;
            total_xmult *= j.x_mult_val;
        }
    }
    g[48] = (xmult_count as f64 / 4.0).min(2.0);
    g[49] = log_scale((total_xmult - 1.0).max(0.0), 4.0).min(3.0);

    // obs_v3 (50..79): Active & upcoming Boss Blind identity + boss/disabled flags
    if let Some(ref ub_key) = snapshot.upcoming_boss_key
        && let Some(ub_idx) = boss_key_index(ub_key.as_str())
    {
        g[50 + ub_idx] = 0.5;
    }
    if let Some(ref blind) = snapshot.blind {
        if let Some(ref ab_key) = blind.key
            && let Some(ab_idx) = boss_key_index(ab_key.as_str())
        {
            g[50 + ab_idx] = 1.0;
        }
        if blind.is_boss {
            g[78] = 1.0;
        }
        if blind.disabled {
            g[79] = 1.0;
        }
    }

    // obs_v3 (80..111): Owned permanent vouchers multi-hot
    for v_key in &snapshot.used_vouchers {
        if let Some(v_idx) = voucher_key_index(v_key.as_str()) {
            g[80 + v_idx] = 1.0;
        }
    }

    // obs_v3 (112..114): Small/Big Blind skip tags & free rerolls
    let tag_denom = TAG_KEYS.len() as f64;
    for t_slot in 0..2 {
        if let Some(Some(t_key)) = snapshot.blind_tags.get(t_slot)
            && let Some(t_idx) = tag_key_index(t_key.as_str())
        {
            g[112 + t_slot] = (t_idx + 1) as f64 / tag_denom;
        }
    }
    g[114] = (snapshot.free_rerolls as f64 / 3.0).min(1.0);

    // obs_v4 (115..176): Remaining full public game state
    match snapshot.blind_on_deck.as_deref() {
        Some("Small") => g[115] = 1.0,
        Some("Big") => g[116] = 1.0,
        Some("Boss") => g[117] = 1.0,
        _ => {}
    }
    g[118] = (snapshot.interest_cap as f64 / 100.0).min(2.0);
    g[119] = (snapshot.reroll_cost as f64 / 15.0).min(2.0);
    g[120] = (snapshot.consumable_limit as f64 / 4.0).min(2.0);
    g[121] = (snapshot.pack_choices_left as f64 / 2.0).min(2.0);
    g[122] = if snapshot.shop_free { 1.0 } else { 0.0 };

    g[123] = (snapshot.skips as f64 / 10.0).min(2.0);
    g[124] = (snapshot.hands_played as f64 / 40.0).min(2.0);
    g[125] = (snapshot.unused_discards as f64 / 30.0).min(2.0);
    g[126] = (snapshot.hand_size as f64 / 12.0).min(2.0);
    g[127] = ((snapshot.bankrupt_at as f64).abs() / 20.0).min(2.0);
    g[128] = (ds.gold_cards as f64 / deck_tot).min(1.5);

    for (h_idx, h) in snapshot.poker_hands.iter().take(12).enumerate() {
        g[129 + h_idx] = (h.played as f64 / 20.0).min(1.5);
    }
    for (h_idx, &played) in snapshot.round_played_hands.iter().take(12).enumerate() {
        if played {
            g[141 + h_idx] = 1.0;
        }
    }

    let rem_deck_denom = deck_rem.max(1.0);
    for (r_idx, &cnt) in ds.remaining_rank_counts.iter().enumerate() {
        g[153 + r_idx] = (cnt as f64 / rem_deck_denom).min(1.5);
    }
    for (s_idx, &cnt) in ds.remaining_suit_counts.iter().enumerate() {
        g[166 + s_idx] = (cnt as f64 / rem_deck_denom).min(1.5);
    }

    let held = &snapshot.held_tags;
    g[170] = (held.len() as f64 / 4.0).min(2.0);
    g[171] = if held.iter().any(|t| t == "tag_double") {
        1.0
    } else {
        0.0
    };
    g[172] = if held.iter().any(|t| {
        matches!(
            t.as_str(),
            "tag_investment" | "tag_economy" | "tag_handy" | "tag_garbage" | "tag_skip"
        )
    }) {
        1.0
    } else {
        0.0
    };
    g[173] = if held
        .iter()
        .any(|t| matches!(t.as_str(), "tag_coupon" | "tag_d_six"))
    {
        1.0
    } else {
        0.0
    };
    g[174] = if held.iter().any(|t| {
        matches!(
            t.as_str(),
            "tag_negative"
                | "tag_polychrome"
                | "tag_holo"
                | "tag_foil"
                | "tag_rare"
                | "tag_uncommon"
        )
    }) {
        1.0
    } else {
        0.0
    };
    g[175] = if held.iter().any(|t| t == "tag_boss") {
        1.0
    } else {
        0.0
    };
    g[176] = if snapshot.last_tarot_planet.is_some() {
        1.0
    } else {
        0.0
    };
    g
}

/// Encode the 4-dim Rust combat solver hint features shared by `obs_v4` and entity tokens.
pub fn encode_solver_feats(snapshot: &StateSnapshot, combat: Option<&CombatHint>) -> [f64; 4] {
    if let Some(c) = combat {
        let best_score = c.expected_score;
        let clears = if c.clears_blind { 1.0 } else { 0.0 };
        let remaining = (snapshot.blind_chips - snapshot.chips).max(1.0);
        [
            log_scale(best_score.max(0.0), 16.0),
            clears,
            (best_score / remaining).min(2.0),
            1.0,
        ]
    } else {
        [0.0; 4]
    }
}

/// Build the 36-dim `macro_v3` action mask (with UXGuard anti-suicide rules) from a
/// canonical snapshot, action mask, and optional combat hint.
pub fn encode_macro_mask(
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    combat: Option<&CombatHint>,
    num_macro_actions: usize,
) -> [bool; NUM_MACRO_ACTIONS] {
    // Macro action mask (macro_v3 = 36 dims)
    let limit = num_macro_actions.min(NUM_MACRO_ACTIONS);
    let mut amask = [false; NUM_MACRO_ACTIONS];
    if mask.can_select_blind {
        amask[0] = true;
    }
    if mask.can_skip_blind {
        amask[1] = true;
    }
    if mask.can_cash_out {
        amask[2] = true;
    }
    if mask.can_play_hand {
        amask[3] = true;
    }
    if mask.can_discard {
        amask[4] = true;
    }
    // Note: SwapJokersRight (macro_id=5) is handled automatically inside Rust worker (`amask[5] = false`).
    for &i in &mask.buyable_shop_indices {
        if i < 4 {
            amask[6 + i] = true;
        }
    }
    for choice in &mask.buy_and_use_choices {
        if choice.index < 4 {
            amask[10 + choice.index] = true;
        }
    }
    for &i in &mask.redeemable_voucher_indices {
        if i < 2 {
            amask[14 + i] = true;
        }
    }
    for &i in &mask.openable_booster_indices {
        if i < 2 {
            amask[16 + i] = true;
        }
    }
    if mask.can_reroll {
        amask[18] = true;
    }
    if mask.can_next_round {
        amask[19] = true;
    }
    for &i in &mask.pickable_pack_indices {
        if i < 5 {
            amask[20 + i] = true;
        }
    }
    if mask.can_skip_pack {
        amask[25] = true;
    }

    // Existing macro IDs cover slots 0..5 jokers / 0..2 consumables. Phase gating must
    // not hide legal sell/use actions in BlindSelect/RoundEval/PackOpening.
    for &i in &mask.sellable_joker_indices {
        if i < 5 {
            amask[26 + i] = true;
        }
    }

    let mut seen_cons = [false; 2];
    for choice in &mask.usable_consumable_choices {
        if choice.index >= 2 || seen_cons[choice.index] {
            continue;
        }
        seen_cons[choice.index] = true;
        amask[31 + choice.index] = true;
    }

    if limit > MACRO_ID_REROLL_BOSS && mask.can_reroll_boss {
        amask[MACRO_ID_REROLL_BOSS] = true;
    }
    if limit > 35 {
        for &i in &mask.sellable_consumable_indices {
            if i < 2 {
                amask[34 + i] = true;
            }
        }
    }

    // UXGuard anti-suicide rules (exact match to Python `encode_hybrid_obs_and_mask`)
    if snapshot.phase == PhaseKind::SelectingHand
        && amask[4]
        && let Some(c) = combat
    {
        if !c.clears_blind && snapshot.hands_left == 1 && snapshot.discards_left > 0 {
            amask[3] = false;
        }
        if let Some(ref blind) = snapshot.blind {
            let is_mouth = blind.key.as_deref() == Some("bl_mouth") || blind.name == "The Mouth";
            if !c.clears_blind
                && is_mouth
                && !blind.disabled
                && snapshot.chips <= 0.0
                && snapshot.hands_left > 1
                && snapshot.discards_left > 0
                && c.hand_type == "High Card"
            {
                let hc_lvl = snapshot.poker_hands.get(11).map_or(1, |h| h.level);
                if hc_lvl <= 2 {
                    amask[3] = false;
                }
            }
        }
        // Zero-score combat (e.g. The Mouth lock with no valid hand, or The Eye repeated
        // hand type): never burn a hand while a discard is still legal.
        if c.expected_score <= 0.0 {
            amask[3] = false;
        }
    }

    // Clamp to num_macro_actions and apply fallback
    for slot in amask.iter_mut().skip(limit) {
        *slot = false;
    }
    if !amask[..limit].iter().any(|&v| v) && snapshot.phase != PhaseKind::GameOver {
        let fallback = match snapshot.phase {
            PhaseKind::BlindSelect => 0,
            PhaseKind::SelectingHand => 3,
            PhaseKind::RoundEval => 2,
            PhaseKind::Shop => 19,
            PhaseKind::PackOpening => 25,
            PhaseKind::GameOver => 19,
        };
        if fallback < limit {
            amask[fallback] = true;
        } else if limit > 19 {
            amask[19] = true;
        }
    }

    amask
}

/// Encode `(StateSnapshot, ActionMask, CombatHint)` into `obs_v4` (769 floats) and `macro_v3`
/// action mask (36 bools) with shared `UXGuard` rules.
pub fn encode_hybrid_obs_and_mask(
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    combat: Option<&CombatHint>,
    num_macro_actions: usize,
) -> ([f32; HYBRID_OBS_DIM], [bool; NUM_MACRO_ACTIONS]) {
    let g = encode_global_feats(snapshot);

    // Entity tokens (MAX_ENTITIES x ENTITY_DIM) + unified item IDs
    let mut entities = [[0.0f64; ENTITY_DIM]; MAX_ENTITIES];
    let mut jids = [0usize; MAX_ENTITIES];
    let mut ent_len = 0usize;

    for (idx, card) in snapshot.hand.iter().enumerate() {
        if ent_len >= MAX_ENTITIES {
            break;
        }
        let tok = &mut entities[ent_len];
        tok[0] = 1.0; // _ENTITY_KIND_HAND
        tok[5] = idx as f64 / 10.0;
        tok[6] = rank_value(card.rank.as_deref()) / 14.0;
        if let Some(si) = suit_index(card.suit.as_deref()) {
            tok[7 + si] = 1.0;
        }
        tok[11] = (card.base_chips / 50.0).min(1.0);
        tok[12] = if card.enhancement.is_some() { 1.0 } else { 0.0 };
        tok[13] = if card.edition.is_some() { 1.0 } else { 0.0 };
        tok[14] = if card.seal.is_some() { 1.0 } else { 0.0 };
        tok[15] = if card.debuffed { 1.0 } else { 0.0 };
        tok[16] = if card.forced_selection { 1.0 } else { 0.0 };
        jids[ent_len] = 0;
        ent_len += 1;
    }

    for (idx, joker) in snapshot.jokers.iter().enumerate() {
        if ent_len >= MAX_ENTITIES {
            break;
        }
        let tok = &mut entities[ent_len];
        tok[1] = 1.0; // _ENTITY_KIND_JOKER
        tok[5] = idx as f64 / 8.0;
        encode_joker_functional_fields(
            tok,
            joker.chips_val,
            joker.mult_val,
            joker.x_mult_val,
            joker.is_scaling,
            joker.scaling_counter,
            joker.edition.as_deref(),
        );
        tok[11] = (joker.sell_cost as f64 / 15.0).min(1.0);
        tok[13] = if joker.edition.is_some() { 1.0 } else { 0.0 };
        tok[15] = if joker.debuffed { 1.0 } else { 0.0 };
        tok[17] = if joker.eternal { 1.0 } else { 0.0 };
        tok[18] = if joker.perishable { 1.0 } else { 0.0 };
        tok[19] = if joker.rental { 1.0 } else { 0.0 };
        jids[ent_len] = item_key_id(joker.key.as_str());
        ent_len += 1;
    }

    for (idx, cons) in snapshot.consumables.iter().enumerate() {
        if ent_len >= MAX_ENTITIES {
            break;
        }
        let tok = &mut entities[ent_len];
        tok[2] = 1.0; // _ENTITY_KIND_CONSUMABLE
        tok[5] = idx as f64 / 4.0;
        tok[6] = stable_hash_bucket(&cons.key);
        tok[11] = (cons.sell_cost as f64 / 10.0).min(1.0);
        jids[ent_len] = item_key_id(cons.key.as_str());
        ent_len += 1;
    }

    for (idx, item) in snapshot.shop_items.iter().enumerate() {
        if ent_len >= MAX_ENTITIES {
            break;
        }
        let tok = &mut entities[ent_len];
        tok[3] = 1.0; // _ENTITY_KIND_SHOP
        tok[5] = idx as f64 / 6.0;
        if item.set == "Joker" {
            encode_joker_functional_fields(
                tok,
                item.chips_val,
                item.mult_val,
                item.x_mult_val,
                item.is_scaling,
                item.scaling_counter,
                item.edition.as_deref(),
            );
        } else {
            tok[6] = stable_hash_bucket(&item.key);
        }
        tok[11] = (item.cost as f64 / 15.0).min(1.0);
        tok[13] = if item.edition.is_some() { 1.0 } else { 0.0 };
        tok[17] = if item.set == "Joker" { 1.0 } else { 0.0 };
        tok[18] = if item.set == "Planet" { 1.0 } else { 0.0 };
        tok[19] = if item.set == "Tarot" { 1.0 } else { 0.0 };
        jids[ent_len] = item_key_id(item.key.as_str());
        ent_len += 1;
    }

    for (idx, v) in snapshot.shop_vouchers.iter().enumerate() {
        if ent_len >= MAX_ENTITIES {
            break;
        }
        let tok = &mut entities[ent_len];
        tok[3] = 1.0; // _ENTITY_KIND_SHOP
        tok[5] = idx as f64 / 4.0;
        tok[6] = stable_hash_bucket(&v.key);
        tok[11] = (v.cost as f64 / 15.0).min(1.0);
        tok[16] = 1.0;
        jids[ent_len] = item_key_id(v.key.as_str());
        ent_len += 1;
    }

    for (idx, b) in snapshot.shop_boosters.iter().enumerate() {
        if ent_len >= MAX_ENTITIES {
            break;
        }
        let tok = &mut entities[ent_len];
        tok[3] = 1.0; // _ENTITY_KIND_SHOP
        tok[5] = idx as f64 / 4.0;
        tok[6] = stable_hash_bucket(&b.key);
        tok[11] = (b.cost as f64 / 15.0).min(1.0);
        tok[12] = 1.0;
        jids[ent_len] = item_key_id(b.key.as_str());
        ent_len += 1;
    }

    for (idx, item) in snapshot.pack_cards.iter().enumerate() {
        if ent_len >= MAX_ENTITIES {
            break;
        }
        let tok = &mut entities[ent_len];
        tok[4] = 1.0; // _ENTITY_KIND_PACK
        tok[5] = idx as f64 / 6.0;
        if item.set == "Joker" {
            encode_joker_functional_fields(
                tok,
                item.chips_val,
                item.mult_val,
                item.x_mult_val,
                item.is_scaling,
                item.scaling_counter,
                item.edition.as_deref(),
            );
        } else {
            tok[6] = stable_hash_bucket(&item.key);
        }
        tok[17] = if item.set == "Joker" { 1.0 } else { 0.0 };
        tok[18] = if item.set == "Planet" { 1.0 } else { 0.0 };
        tok[19] = if matches!(item.set.as_str(), "Tarot" | "Spectral") {
            1.0
        } else {
            0.0
        };
        jids[ent_len] = item_key_id(item.key.as_str());
        ent_len += 1;
    }

    let solver_feats = encode_solver_feats(snapshot, combat);

    let amask = encode_macro_mask(snapshot, mask, combat, num_macro_actions);

    // Flatten into HYBRID_OBS_DIM f32 array
    let mut obs = [0.0f32; HYBRID_OBS_DIM];
    for (dst, &src) in obs[..GLOBAL_DIM].iter_mut().zip(g.iter()) {
        *dst = src as f32;
    }
    let mut pos = GLOBAL_DIM;
    for row in &entities {
        for &val in row {
            obs[pos] = val as f32;
            pos += 1;
        }
    }
    for &val in &solver_feats {
        obs[pos] = val as f32;
        pos += 1;
    }
    for &jid in &jids {
        obs[pos] = jid as f32;
        pos += 1;
    }

    (obs, amask)
}

/// Resolve a `macro_v3` ID into a canonical `jackdaw-core` Action JSON array.
pub fn macro_id_to_action_json(
    macro_id: usize,
    snapshot: &StateSnapshot,
    mask: &ActionMask,
) -> Value {
    match macro_id {
        0 => json!(["SelectBlind"]),
        1 => json!(["SkipBlind"]),
        2 => json!(["CashOut"]),
        3 => {
            let indices: Vec<usize> = if !mask.forced_hand_indices.is_empty() {
                mask.forced_hand_indices.iter().take(5).copied().collect()
            } else if !snapshot.hand.is_empty() {
                vec![0]
            } else {
                Vec::new()
            };
            json!(["PlayHand", indices])
        }
        4 => {
            let mut picks: Vec<usize> = mask.forced_hand_indices.clone();
            for i in 0..snapshot.hand.len() {
                if picks.len() >= 5 {
                    break;
                }
                if !picks.contains(&i) {
                    picks.push(i);
                }
            }
            picks.truncate(5);
            json!(["Discard", picks])
        }
        5 => json!(["SwapJokersRight", 0]),
        6..=9 => json!(["BuyCard", macro_id - 6]),
        10..=13 => {
            let idx = macro_id - 10;
            let targets = mask
                .buy_and_use_choices
                .iter()
                .find(|c| c.index == idx)
                .and_then(|c| c.targets.clone());
            json!(["BuyAndUse", idx, targets])
        }
        14..=15 => json!(["RedeemVoucher", macro_id - 14]),
        16..=17 => json!(["OpenBooster", macro_id - 16]),
        18 => json!(["Reroll"]),
        19 => json!(["NextRound"]),
        20..=24 => {
            let idx = macro_id - 20;
            let targets = mask
                .pickable_pack_choices
                .iter()
                .find(|c| c.index == idx)
                .and_then(|c| c.targets.clone());
            json!(["PickPackCard", idx, targets])
        }
        25 => json!(["SkipPack"]),
        26..=30 => json!(["SellCard", "jokers", macro_id - 26]),
        31..=32 => {
            let idx = macro_id - 31;
            let targets = mask
                .usable_consumable_choices
                .iter()
                .find(|c| c.index == idx)
                .and_then(|c| c.targets.clone());
            json!(["UseConsumable", idx, targets])
        }
        MACRO_ID_REROLL_BOSS => json!(["RerollBoss"]),
        34..=35 => json!(["SellCard", "consumables", macro_id - 34]),
        _ => json!(["NextRound"]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake2b_2bytes_matches_python_hashlib() {
        let cases = [
            ("", 0.9949034866865034f64),
            ("c_pluto", 0.5890592813000687f64),
            ("v_grabber", 0.8022430762188144f64),
            ("p_arcana_normal_1", 0.1679560540169375f64),
        ];
        for (key, expected) in cases {
            let got = stable_hash_bucket(key);
            assert!(
                (got - expected).abs() < 1e-12,
                "mismatch for {key:?}: got {got} expected {expected}"
            );
        }
    }

    #[test]
    fn static_key_tables_are_sorted_and_lookup_matches_offsets() {
        for table in [
            VANILLA_JOKER_KEYS,
            CONSUMABLE_KEYS,
            VOUCHER_KEYS,
            BOOSTER_KEYS,
            BOSS_BLIND_KEYS,
            TAG_KEYS,
        ] {
            for pair in table.windows(2) {
                assert!(pair[0] < pair[1], "table not sorted: {:?}", pair);
            }
        }
        assert_eq!(item_key_id("j_8_ball"), 1);
        assert_eq!(item_key_id("c_ankh"), 151);
        assert_eq!(item_key_id("v_antimatter"), 203);
        assert_eq!(item_key_id("p_arcana_jumbo_1"), 235);
        assert_eq!(item_key_id("unknown"), 0);
        assert_eq!(boss_key_index("bl_arm"), Some(0));
        assert_eq!(
            voucher_key_index("v_wasteful"),
            Some(VOUCHER_KEYS.len() - 1)
        );
        assert_eq!(tag_key_index("tag_boss"), Some(0));
    }

    #[test]
    fn empty_mask_fallback_is_phase_aware() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/pack_opening.json"))
                .expect("fixture json");
        let snap: crate::schema::StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("fixture snapshot");
        let mut mask: crate::schema::ActionMask =
            serde_json::from_value(fixture["mask"].clone()).expect("fixture mask");
        mask.pickable_pack_indices.clear();
        mask.pickable_pack_choices.clear();
        mask.sellable_joker_indices.clear();
        mask.can_skip_pack = false;
        let (_, amask) = encode_hybrid_obs_and_mask(&snap, &mask, None, NUM_MACRO_ACTIONS);
        assert!(amask[25], "PackOpening fallback must be SkipPack");
        assert!(
            !amask[19],
            "PackOpening fallback must not be Shop-only NextRound"
        );

        let mut shop_snap = snap.clone();
        shop_snap.phase = crate::schema::PhaseKind::Shop;
        let (_, shop_amask) =
            encode_hybrid_obs_and_mask(&shop_snap, &mask, None, NUM_MACRO_ACTIONS);
        assert!(shop_amask[19], "Shop fallback stays NextRound");
        assert!(!shop_amask[25]);
    }

    #[test]
    fn zero_score_combat_blocks_play_when_discard_available() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/selecting_hand.json"))
                .expect("fixture json");
        let snap: crate::schema::StateSnapshot =
            serde_json::from_value(fixture["snapshot"].clone()).expect("fixture snapshot");
        let mut mask: crate::schema::ActionMask =
            serde_json::from_value(fixture["mask"].clone()).expect("fixture mask");
        mask.can_play_hand = true;
        mask.can_discard = true;
        let hint = CombatHint {
            expected_score: 0.0,
            clears_blind: false,
            hand_type: "High Card".to_string(),
            best_discard_ev: 0.0,
            discard_upgrade_prob: 0.0,
            best_chips: 0.0,
            best_mult: 0.0,
        };
        let (_, amask) = encode_hybrid_obs_and_mask(&snap, &mask, Some(&hint), NUM_MACRO_ACTIONS);
        assert!(
            !amask[3],
            "zero-score PlayHand must be blocked while Discard is legal"
        );
        assert!(amask[4], "Discard remains legal");

        mask.can_discard = false;
        let (_, amask_no_discard) =
            encode_hybrid_obs_and_mask(&snap, &mask, Some(&hint), NUM_MACRO_ACTIONS);
        assert!(
            amask_no_discard[3],
            "PlayHand must stay legal when Discard is unavailable"
        );
    }
}
