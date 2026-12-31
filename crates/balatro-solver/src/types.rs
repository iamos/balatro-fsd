use std::sync::Arc;

use balatro_core::StateSnapshot;
use balatro_core::encoder::PhysicsHint;
use balatro_core::physics_summary::ProbePhysicsDetail;
use jackdaw_core::card::Card;
use jackdaw_core::game::Game;
use serde::{Deserialize, Serialize};

/// Number of pure-physics PlayHand candidates exposed to the candidate policy head.
pub const K_PLAY: usize = 8;
/// Feature width of one PlayHand candidate.
pub const PLAY_CAND_FEAT_DIM: usize = 12;

/// Maximum number of pure-physics subsets exposed to the subset scorer (play or discard).
pub const SUBSET_MAX: usize = 256;
/// Feature width of one subset (both play and discard).
pub const SUBSET_FEAT_DIM: usize = 10;

/// Number of top base-score PlayHand subsets that receive exact order optimization
/// in `write_combat_subsets_into` when `optimize_order` is enabled.
pub const ORDER_OPT_TOP_K: usize = 16;

/// One pure-physics PlayHand subset in hand-slot bitmask form (`u16`, bit k = slot k).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlaySubset {
    pub mask: u16,
    pub feats: [f32; SUBSET_FEAT_DIM],
}

/// Pure-physics summary accumulated over the existing PlaySubset construction loop.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlaySubsetSummary {
    pub total_subsets: u32,
    pub clearing_subsets: u32,
    pub best_score: f64,
    pub best_chips: f64,
    pub best_mult: f64,
    pub best_ht_id: u8,
    pub best_len: u8,
    pub best_scoring_count: u8,
}

/// Exact single-subset scoring result from `jackdaw-core` public-state simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct HandSubsetScore {
    pub score: f64,
    pub hand_type: &'static str,
    pub chips: f64,
    pub mult: f64,
    pub scoring_count: usize,
    pub debuffed: bool,
}

/// Ordered (by subset priority) PlayHand subsets for the current `SelectingHand` decision.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlaySubsets {
    pub items: Vec<PlaySubset>,
    pub summary: PlaySubsetSummary,
}

impl PlaySubsets {
    #[inline]
    pub fn clear(&mut self) {
        self.items.clear();
        self.summary = PlaySubsetSummary::default();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Scored candidate subset: `(subset, score, hand_type, scoring_count, chips, mult)`.
pub(crate) type ScoredSub = (SmallSub, f64, &'static str, u8, f64, f64);

/// Reusable scratch allocations for `solve_combat_with_scratch`, eliminating steady-state heap allocs.
#[derive(Default)]
pub struct SolverScratch {
    pub(crate) scratch: Option<Game>,
    pub(crate) reordered: Option<Game>,
    pub(crate) order_work: Option<Game>,
    pub(crate) forced: Vec<usize>,
    pub(crate) optional: Vec<usize>,
    pub(crate) ranked_indices: Vec<usize>,
    pub(crate) subsets: Vec<SmallSub>,
    pub(crate) scored: Vec<ScoredSub>,
    pub(crate) play_buf: Vec<usize>,
    /// Reusable play-subset entry buffer (avoids 12 KB alloc/step in `build_play_subsets`).
    pub(crate) subset_entries: Vec<crate::combat::PlaySubsetEntry>,
    pub(crate) subset_required: Vec<bool>,
    /// Played-card swap sequence produced by the last `optimize_order` pass.
    pub(crate) last_hand_swaps: Vec<usize>,
    /// Optional per-call override for `ORDER_OPT_TOP_K` (used by the v8 physics probe).
    pub(crate) order_top_k: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SmallSub {
    pub(crate) indices: [usize; 5],
    pub(crate) len: u8,
}

impl SmallSub {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[usize] {
        &self.indices[..self.len as usize]
    }

    #[inline]
    pub(crate) fn to_vec(self) -> Vec<usize> {
        self.as_slice().to_vec()
    }
}

/// One pure-physics PlayHand candidate slot.
///
/// Invalid slots have `mask == 0`, all-zero `feats`, and `valid == false`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlayCandidate {
    pub mask: u32,
    pub feats: [f32; PLAY_CAND_FEAT_DIM],
    pub valid: bool,
}

/// K_PLAY PlayHand candidates for the current `SelectingHand` decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CombatCandidates {
    pub play: [PlayCandidate; K_PLAY],
}

impl Default for CombatCandidates {
    fn default() -> Self {
        Self {
            play: [PlayCandidate::default(); K_PLAY],
        }
    }
}

/// Result of combat evaluation for `SelectingHand`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CombatSolution {
    /// Optimal 1..=5 card indices in hand to play.
    pub play_indices: Vec<usize>,
    /// Sequence of `SwapJokersRight(idx)` indices to apply before playing (if strictly better).
    pub joker_swaps: Vec<usize>,
    /// Expected score of `play_indices` (after `joker_swaps`, if any).
    pub expected_score: f64,
    /// Poker hand type name (e.g. `"Flush"`, `"Pair"`).
    pub hand_type: String,
    /// Whether `current_chips + expected_score >= blind_chips`.
    pub clears_blind: bool,
    /// Top candidate plays `(indices, score, hand_type)` for Advisor HUD.
    pub top_hands: Vec<(Vec<usize>, f64, String)>,
    /// v5 discard-value estimator: estimated next-turn best play score after `smart_discard_indices`.
    #[serde(default)]
    pub best_discard_ev: f64,
    /// v5 discard-value estimator: probability (`[0,1]`) that one discard beats `expected_score`.
    #[serde(default)]
    pub discard_upgrade_prob: f64,
    /// v8 physics: `LastScore.chips` of the chosen best play.
    #[serde(default)]
    pub best_chips: f64,
    /// v8 physics: `LastScore.mult` of the chosen best play.
    #[serde(default)]
    pub best_mult: f64,
}

///
/// `joker_swaps` is a legal sequence of `Action::SwapJokersRight(idx)` moves from the
/// current joker order; `hand_swaps` is a legal sequence of `Action::SwapHandRight(idx)`
/// moves from the current hand order. Ties always keep the original order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HandOrderOptimization {
    pub base_score: f64,
    pub optimized_score: f64,
    pub base_hand_type: String,
    pub optimized_hand_type: String,
    pub joker_swaps: Vec<usize>,
    pub hand_swaps: Vec<usize>,
    pub joker_reordered: bool,
    pub cards_reordered: bool,
    /// v8 physics: `LastScore.chips` for the base play.
    #[serde(default)]
    pub base_chips: f64,
    /// v8 physics: `LastScore.mult` for the base play.
    #[serde(default)]
    pub base_mult: f64,
    /// v8 physics: `LastScore.chips` for the optimized play.
    #[serde(default)]
    pub optimized_chips: f64,
    /// v8 physics: `LastScore.mult` for the optimized play.
    #[serde(default)]
    pub optimized_mult: f64,
}

///
/// Only public `StateSnapshot` fields are read: hand cards, `deck_summary` remaining
/// rank/suit counts, `discards_left`, `deck_remaining`, jokers, `poker_hands`,
/// `round_played_hands`, `most_played_hand`, and blind key/disabled/name.
pub struct DiscardFeatureInput<'a> {
    pub snapshot: &'a StateSnapshot,
    pub expected_score: f64,
    pub current_hand_type: &'a str,
    pub discard_picks: &'a [usize],
}

/// Cache key for the public-state deck probe. All fields are derived from public state only
/// (sorted full deck multiset, held joker order/attributes, poker-hand levels, visible shop
/// and pack offers). Hidden deck draw order and RNG state are never hashed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhysicsProbeKey {
    pub ante: u32,
    pub round: u32,
    pub full_deck_hash: u64,
    pub owned_jokers_hash: u64,
    pub hand_levels_hash: u64,
    /// Hash of other public state that can affect probe scoring (auxiliary scalars, hand
    /// played counts, vouchers, consumables, modifiers, round-dependent joker targets). This is
    /// part of the cache key only and is intentionally excluded from the probe PRNG seed.
    pub aux_hash: u64,
    pub shop_items_hash: u64,
    pub pack_items_hash: u64,
}

/// Public baseline *solve* key: deterministic probe hands and their solved plays depend on
/// the deck multiset, joker roster/order, hand levels, ante/round (probe PRNG seed), slot
/// geometry, back, and all auxiliary public scoring state. Visible shop/pack offers are
/// excluded because the plan snapshots only held jokers/deck/hand state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct PhysicsPlanKey {
    pub(crate) ante: u32,
    pub(crate) round: u32,
    pub(crate) full_deck_hash: u64,
    pub(crate) owned_jokers_hash: u64,
    pub(crate) hand_levels_hash: u64,
    pub(crate) aux_hash: u64,
    pub(crate) hand_size_bits: u64,
    pub(crate) joker_slots_bits: u64,
    pub(crate) back: u64,
}

/// Solved baseline plays for the K=4 deterministic probe hands. Scores are not cached here:
/// [`materialize_probe_hands`] re-scores these plays against the current public aux state.
#[derive(Clone, Debug)]
pub(crate) struct ProbePlanHand {
    pub(crate) hand_indices: Vec<usize>,
    pub(crate) play_indices: Vec<usize>,
    pub(crate) joker_swaps: Vec<usize>,
    pub(crate) hand_swaps: Vec<usize>,
    pub(crate) fallback_score: f64,
    pub(crate) fallback_chips: f64,
    pub(crate) fallback_mult: f64,
}

/// Order-independent fast lookup key checked before allocating/sorting the full deck.
/// Uses an additive 128-bit multiset signature (no XOR, so duplicate cards never cancel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FastProbeKey {
    pub(crate) ante: u32,
    pub(crate) round: u32,
    pub(crate) deck_sum1: u64,
    pub(crate) deck_sum2: u64,
    pub(crate) deck_len: usize,
    pub(crate) owned_jokers_hash: u64,
    pub(crate) hand_levels_hash: u64,
    pub(crate) aux_hash: u64,
    pub(crate) shop_items_hash: u64,
    pub(crate) pack_items_hash: u64,
}

/// Cache for [`compute_physics_hint_cached`]. The expensive deterministic 4-hand solve is
/// cached separately from the visible shop/pack offers and auxiliary public state so shop
/// actions only recompute the cheap offer deltas; the full hint is additionally memoized by
/// [`PhysicsProbeKey`] and [`FastProbeKey`].
#[derive(Clone, Debug, Default)]
pub struct PhysicsProbeCache {
    pub key: Option<PhysicsProbeKey>,
    pub hint: PhysicsHint,
    pub detail: ProbePhysicsDetail,
    pub(crate) fast_key: Option<FastProbeKey>,
    pub(crate) owned_jokers_hash: Option<u64>,
    pub(crate) plan_key: Option<PhysicsPlanKey>,
    pub(crate) aux_key: Option<u64>,
    pub(crate) plans: Arc<Vec<ProbePlanHand>>,
    pub(crate) hands: Arc<Vec<ProbeHand>>,
    pub(crate) sorted_deck_key: Option<(u64, u64, usize)>,
    pub(crate) full_deck_hash: Option<u64>,
    pub(crate) sorted_deck: Option<Arc<Vec<Card>>>,
    pub(crate) work: Option<Game>,
    pub(crate) play_buf: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct ProbeHand {
    pub(crate) play_indices: Vec<usize>,
    pub(crate) base_probe: Game,
    pub(crate) base_score: f64,
    pub(crate) base_chips: f64,
    pub(crate) base_mult: f64,
}
