use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// Fast non-cryptographic hasher for internal trusted `PhysicsPlanKey` caches.
#[derive(Default)]
struct FxHasher(u64);

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl FxHasher {
    #[inline]
    fn add_to_hash(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while let Some((chunk, rest)) = bytes.split_first_chunk::<8>() {
            self.add_to_hash(u64::from_ne_bytes(*chunk));
            bytes = rest;
        }
        if let Some((chunk, rest)) = bytes.split_first_chunk::<4>() {
            self.add_to_hash(u64::from(u32::from_ne_bytes(*chunk)));
            bytes = rest;
        }
        if let Some((chunk, rest)) = bytes.split_first_chunk::<2>() {
            self.add_to_hash(u64::from(u16::from_ne_bytes(*chunk)));
            bytes = rest;
        }
        if let Some(&b) = bytes.first() {
            self.add_to_hash(u64::from(b));
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(u64::from(i));
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_to_hash(u64::from(i));
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }
}

type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

use balatro_core::encoder::PhysicsHint;
use balatro_core::physics_summary::ProbePhysicsDetail;
use balatro_core::sanitize_game_sort_ids;
use balatro_core::token_encoder::log_ratio_norm;
use jackdaw_core::action::Action;
use jackdaw_core::area::{AreaId, Cards};
use jackdaw_core::card::{Card, EditionKind, Extra, ExtraVal, Facing, Seal, Suit};
use jackdaw_core::game::Game;
use jackdaw_core::rng::Rng;
use jackdaw_core::state::{BlindState, GameState};
use jackdaw_core::state::{LuaValue, Phase};
use jackdaw_data::CenterSet;

use crate::combat::{eval_saved_play, has_order_sensitive_joker, solve_combat_probe_play};
use crate::types::*;

const PROBE_PLAN_CACHE_MAX: usize = 8192;
const GLOBAL_PROBE_PLAN_CACHE_MAX: usize = 32768;

#[derive(Default)]
struct ThreadLocalProbePlanCache {
    entries: FastHashMap<PhysicsPlanKey, (Arc<Vec<ProbePlanHand>>, u64)>,
    tick: u64,
}

thread_local! {
    static PROBE_PLAN_CACHE: RefCell<ThreadLocalProbePlanCache> =
        RefCell::new(ThreadLocalProbePlanCache::default());
}

fn global_probe_plan_cache() -> &'static RwLock<FastHashMap<PhysicsPlanKey, Arc<Vec<ProbePlanHand>>>>
{
    static CACHE: OnceLock<RwLock<FastHashMap<PhysicsPlanKey, Arc<Vec<ProbePlanHand>>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(FastHashMap::default()))
}

type PlanOnce = Arc<OnceLock<Arc<Vec<ProbePlanHand>>>>;

fn global_probe_plan_inflight() -> &'static Mutex<FastHashMap<PhysicsPlanKey, PlanOnce>> {
    static INFLIGHT: OnceLock<Mutex<FastHashMap<PhysicsPlanKey, PlanOnce>>> = OnceLock::new();
    INFLIGHT.get_or_init(|| Mutex::new(FastHashMap::default()))
}

fn probe_plan_cache_get(key: PhysicsPlanKey) -> Option<Arc<Vec<ProbePlanHand>>> {
    let local = PROBE_PLAN_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        cache.tick = cache.tick.wrapping_add(1);
        let tick = cache.tick;
        match cache.entries.get_mut(&key) {
            Some((plans, last_used)) => {
                *last_used = tick;
                Some(Arc::clone(plans))
            }
            None => None,
        }
    });
    if local.is_some() {
        return local;
    }
    // Cross-thread / cross-call reuse for identical public-state plan keys (e.g. shop
    // lookahead worker threads spawned per call). Lookup-only, so contention is minimal.
    let shared = global_probe_plan_cache()
        .read()
        .ok()
        .and_then(|map| map.get(&key).map(Arc::clone))?;
    probe_plan_cache_insert_local(key, Arc::clone(&shared));
    Some(shared)
}

fn probe_plan_cache_insert_local(key: PhysicsPlanKey, plans: Arc<Vec<ProbePlanHand>>) {
    PROBE_PLAN_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        cache.tick = cache.tick.wrapping_add(1);
        let tick = cache.tick;
        if let std::collections::hash_map::Entry::Occupied(mut entry) = cache.entries.entry(key) {
            entry.insert((plans, tick));
            return;
        }
        if cache.entries.len() >= PROBE_PLAN_CACHE_MAX
            && let Some(oldest) = cache
                .entries
                .iter()
                .min_by_key(|(_, (_, last_used))| *last_used)
                .map(|(old_key, _)| *old_key)
        {
            cache.entries.remove(&oldest);
        }
        cache.entries.insert(key, (plans, tick));
    });
}

fn probe_plan_cache_insert(key: PhysicsPlanKey, plans: Arc<Vec<ProbePlanHand>>) {
    probe_plan_cache_insert_local(key, Arc::clone(&plans));
    if let Ok(mut map) = global_probe_plan_cache().write() {
        if map.len() >= GLOBAL_PROBE_PLAN_CACHE_MAX && !map.contains_key(&key) {
            // Simple capacity guard; plan entries are small and rarely reach the cap.
            map.clear();
        }
        map.insert(key, plans);
    }
}

struct ProbePlanInflightGuard {
    key: PhysicsPlanKey,
}

impl Drop for ProbePlanInflightGuard {
    fn drop(&mut self) {
        if let Ok(mut inflight) = global_probe_plan_inflight().lock() {
            inflight.remove(&self.key);
        }
    }
}

fn probe_plan_cache_get_or_build(
    key: PhysicsPlanKey,
    build: impl FnOnce() -> Arc<Vec<ProbePlanHand>>,
) -> Arc<Vec<ProbePlanHand>> {
    if let Some(shared) = probe_plan_cache_get(key) {
        return shared;
    }
    // Single-flight identical public-state plan keys across concurrently spawned lookahead
    // workers. The ready-map read path stays lock-free of this mutex.
    let cell: PlanOnce = {
        let mut inflight = global_probe_plan_inflight()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Ok(ready) = global_probe_plan_cache().read()
            && let Some(shared) = ready.get(&key)
        {
            let shared = Arc::clone(shared);
            drop(inflight);
            probe_plan_cache_insert_local(key, Arc::clone(&shared));
            return shared;
        }
        inflight
            .entry(key)
            .or_insert_with(|| Arc::new(OnceLock::new()))
            .clone()
    };
    let _inflight_guard = ProbePlanInflightGuard { key };
    let built = cell.get_or_init(build).clone();
    probe_plan_cache_insert(key, Arc::clone(&built));
    built
}

impl PhysicsProbeCache {
    pub fn clear(&mut self) {
        self.key = None;
        self.fast_key = None;
        self.hint = PhysicsHint::default();
        self.detail = ProbePhysicsDetail::default();
        self.owned_jokers_hash = None;
        self.plan_key = None;
        self.aux_key = None;
        self.plans = Arc::new(Vec::new());
        self.hands = Arc::new(Vec::new());
        self.sorted_deck_key = None;
        self.full_deck_hash = None;
        self.sorted_deck = None;
        self.play_buf.clear();
    }

    /// Reset cached per-state metadata from a shared base cache while keeping this cache's
    /// reusable `work` Game and `play_buf` allocations alive (no deep `Game` clone).
    pub fn reset_from_base(&mut self, base: &PhysicsProbeCache) {
        self.key = base.key;
        self.hint = base.hint.clone();
        self.detail = base.detail;
        self.fast_key = base.fast_key;
        self.owned_jokers_hash = base.owned_jokers_hash;
        self.plan_key = base.plan_key;
        self.aux_key = base.aux_key;
        self.plans = Arc::clone(&base.plans);
        self.hands = Arc::clone(&base.hands);
        self.sorted_deck_key = base.sorted_deck_key;
        self.full_deck_hash = base.full_deck_hash;
        self.sorted_deck = base.sorted_deck.as_ref().map(Arc::clone);
    }
}

pub(crate) struct ProbeHasher(u64);

impl ProbeHasher {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    #[inline]
    fn mix_u64(&mut self, value: u64) {
        self.0 ^= value;
        self.0 = self.0.wrapping_mul(0x100000001b3);
        self.0 ^= self.0 >> 33;
        self.0 = self.0.wrapping_mul(0xff51afd7ed558ccd);
        self.0 ^= self.0 >> 33;
    }
    #[inline]
    fn mix_f64(&mut self, value: f64) {
        // Normalize -0.0 and NaN payloads so public numeric state hashes stably.
        let v = if value == 0.0 { 0.0f64 } else { value };
        self.mix_u64(v.to_bits());
    }
    #[inline]
    fn mix_bytes(&mut self, bytes: &[u8]) {
        self.mix_u64(bytes.len() as u64);
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.mix_u64(u64::from_le_bytes(buf));
        }
    }
}

pub(crate) fn mix_extra(out: &mut u64, extra: Extra) {
    let mut h = ProbeHasher(*out);
    match extra {
        Extra::Nil => h.mix_u64(0),
        Extra::Num(v) => {
            h.mix_u64(1);
            h.mix_f64(v);
        }
        Extra::Str(s) => {
            h.mix_u64(2);
            h.mix_bytes(s.as_bytes());
        }
        Extra::Table(t) => {
            h.mix_u64(3);
            let mut count = 0u64;
            for (k, v) in t.entries() {
                count += 1;
                h.mix_bytes(k.as_bytes());
                match v {
                    ExtraVal::Num(n) => {
                        h.mix_u64(1);
                        h.mix_f64(*n);
                    }
                    ExtraVal::Str(s) => {
                        h.mix_u64(2);
                        h.mix_bytes(s.as_bytes());
                    }
                    ExtraVal::Bool(b) => {
                        h.mix_u64(3);
                        h.mix_u64(u64::from(*b));
                    }
                }
            }
            h.mix_u64(count);
        }
    }
    *out = h.0;
}

pub(crate) fn probe_suit_code(suit: Suit) -> u64 {
    match suit {
        Suit::Hearts => 0,
        Suit::Diamonds => 1,
        Suit::Clubs => 2,
        Suit::Spades => 3,
    }
}

pub(crate) fn probe_edition_code(kind: EditionKind) -> u64 {
    match kind {
        EditionKind::Foil => 1,
        EditionKind::Holo => 2,
        EditionKind::Polychrome => 3,
        EditionKind::Negative => 4,
    }
}

pub(crate) fn probe_seal_code(seal: Seal) -> u64 {
    match seal {
        Seal::Red => 1,
        Seal::Blue => 2,
        Seal::Purple => 3,
        Seal::Gold => 4,
    }
}

/// Public sort key `(rank, suit, enhancement, edition, seal)` plus a deterministic public
/// tie-break signature that excludes `sort_id`/area order.
type ProbeCardSortKey = (u8, u8, &'static str, u8, u8, u32, u64);

pub(crate) fn probe_card_sort_key(c: &Card) -> ProbeCardSortKey {
    let (rank, suit) = c
        .base
        .map(|b| (b.value.id(), probe_suit_code(b.suit) as u8))
        .unwrap_or((0, 0));
    let enhancement = if c.set() == CenterSet::Enhanced {
        c.center.key()
    } else {
        ""
    };
    let edition = c.edition.map_or(0, |e| probe_edition_code(e.kind) as u8);
    let seal = c.seal.map_or(0, |s| probe_seal_code(s) as u8);
    // Public tie-break: base front + ability/edition/seal/sticker signature; never sort_id.
    let mut h = ProbeHasher::new();
    if let Some(base) = c.base {
        h.mix_u64(u64::from(base.front.0));
        h.mix_f64(base.times_played);
    }
    h.mix_bytes(c.center.key().as_bytes());
    h.mix_f64(c.ability.mult);
    h.mix_f64(c.ability.h_mult);
    h.mix_f64(c.ability.h_x_mult);
    h.mix_f64(c.ability.t_mult);
    h.mix_f64(c.ability.t_chips);
    h.mix_f64(c.ability.x_mult);
    h.mix_f64(c.ability.bonus);
    h.mix_f64(c.ability.perma_bonus);
    h.mix_f64(c.ability.extra_value);
    h.mix_u64(u64::from(c.debuff));
    h.mix_u64(u64::from(c.ability.eternal));
    h.mix_u64(u64::from(c.ability.perishable));
    h.mix_u64(u64::from(c.ability.rental));
    (rank, suit, enhancement, edition, seal, 0, h.0)
}

/// Collect the publicly visible full deck sorted deterministically. Returns `None` when any
/// card is face-down (hidden identity) or the deck is empty.
pub(crate) fn probe_sorted_public_deck(game: &Game) -> Option<Vec<Card>> {
    probe_sorted_public_deck_with_cap(game, 52)
}

pub(crate) fn probe_sorted_public_deck_with_cap(game: &Game, cap: usize) -> Option<Vec<Card>> {
    let mut keyed: Vec<(ProbeCardSortKey, Card)> = Vec::with_capacity(cap);
    for c in game.playing_cards() {
        // Deck/discard cards are normally face-down (`Facing::Back`) while their identities are
        // public; only a card explicitly dealt face-down in hand (`wheel_flipped`) hides identity.
        if c.wheel_flipped {
            return None;
        }
        keyed.push((probe_card_sort_key(c), *c));
    }
    if keyed.is_empty() {
        return None;
    }
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    Some(keyed.into_iter().map(|(_, c)| c).collect())
}

/// Zero-alloc order-independent additive 128-bit multiset signature of the public deck.
/// Uses wrapping addition (NOT XOR) so duplicate cards (e.g. Death/DNA) never cancel.
pub(crate) fn probe_deck_multiset_sig(game: &Game) -> Option<(u64, u64, usize)> {
    const MUL: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut sum1 = 0u64;
    let mut sum2 = 0u64;
    let mut count = 0usize;
    for c in game.playing_cards() {
        if c.wheel_flipped {
            return None;
        }
        let mut h = ProbeHasher::new();
        mix_card_without_sort_id(&mut h, c);
        let hv = h.0;
        sum1 = sum1.wrapping_add(hv);
        sum2 = sum2.wrapping_add(hv.wrapping_mul(MUL).rotate_left(27));
        count += 1;
    }
    if count == 0 {
        return None;
    }
    Some((sum1, sum2, count))
}

pub(crate) fn mix_card_without_sort_id(h: &mut ProbeHasher, c: &Card) {
    // Same fields as `ProbeHasher::mix_card`, minus card identity / temporary flags that the
    // public deck probe normalizes away.
    h.mix_bytes(c.center.key().as_bytes());
    h.mix_bytes(c.set().name().as_bytes());
    if let Some(base) = c.base {
        h.mix_u64(u64::from(base.front.0));
        h.mix_u64(u64::from(base.value.id()));
        h.mix_u64(probe_suit_code(base.suit));
    } else {
        h.mix_u64(0);
    }
    h.mix_f64(c.ability.mult);
    h.mix_f64(c.ability.h_mult);
    h.mix_f64(c.ability.h_x_mult);
    h.mix_f64(c.ability.t_mult);
    h.mix_f64(c.ability.t_chips);
    h.mix_f64(c.ability.x_mult);
    h.mix_f64(c.ability.h_size);
    h.mix_f64(c.ability.d_size);
    h.mix_f64(c.ability.extra_value);
    h.mix_f64(c.ability.bonus);
    h.mix_f64(c.ability.perma_bonus);
    mix_extra(&mut h.0, c.ability.extra);
    h.mix_u64(c.edition.map_or(0, |e| probe_edition_code(e.kind)));
    h.mix_u64(c.seal.map_or(0, probe_seal_code));
    h.mix_u64(u64::from(c.ability.eternal));
    h.mix_u64(u64::from(c.ability.perishable));
    h.mix_u64(u64::from(c.ability.rental));
    h.mix_f64(c.ability.perish_tally.get().unwrap_or(0.0));
}

pub(crate) fn probe_full_deck_hash(cards: &[Card]) -> u64 {
    let mut h = ProbeHasher::new();
    h.mix_u64(cards.len() as u64);
    for c in cards {
        mix_card_without_sort_id(&mut h, c);
    }
    h.0
}

pub(crate) fn probe_jokers_hash(game: &Game) -> Option<u64> {
    let mut h = ProbeHasher::new();
    let jokers = game.gs.areas.jokers();
    h.mix_u64(jokers.len() as u64);
    for c in jokers.iter() {
        if c.facing != Facing::Front {
            // Face-down joker identity is hidden; do not leak it through probe deltas.
            return None;
        }
        mix_card_without_sort_id(&mut h, c);
        h.mix_u64(u64::from(c.debuff));
        h.mix_bytes(c.center.key().as_bytes());
    }
    Some(h.0)
}

pub(crate) fn probe_hand_levels_hash(game: &Game) -> u64 {
    let mut h = ProbeHasher::new();
    for hand in &game.gs.hands {
        h.mix_f64(hand.level);
        h.mix_f64(hand.chips);
        h.mix_f64(hand.mult);
    }
    h.0
}

pub(crate) fn probe_area_hash(area: Cards<'_>) -> u64 {
    let mut h = ProbeHasher::new();
    h.mix_u64(area.len() as u64);
    for c in area.iter() {
        if c.facing != Facing::Front {
            h.mix_u64(0);
            continue;
        }
        mix_card_without_sort_id(&mut h, c);
    }
    h.0
}

fn mix_lua_value(h: &mut ProbeHasher, value: &LuaValue) {
    match value {
        LuaValue::Bool(b) => {
            h.mix_u64(1);
            h.mix_u64(u64::from(*b));
        }
        LuaValue::Num(n) => {
            h.mix_u64(2);
            h.mix_f64(*n);
        }
        LuaValue::Str(s) => {
            h.mix_u64(3);
            h.mix_bytes(s.as_bytes());
        }
        LuaValue::Table(t) => {
            h.mix_u64(4);
            h.mix_u64(t.len() as u64);
            for (k, v) in t {
                h.mix_bytes(k.as_bytes());
                mix_lua_value(h, v);
            }
        }
    }
}

/// Public auxiliary state that the cloned probe game carries into scoring. Kept separate from
/// `hand_levels_hash` so the deterministic probe PRNG seed is unchanged while the cache can
/// never reuse a baseline across public states whose scoring inputs differ.
pub(crate) fn probe_aux_hash(game: &Game) -> u64 {
    let gs = &game.gs;
    let mut h = ProbeHasher::new();
    h.mix_u64(u64::from(gs.back.0));
    h.mix_f64(gs.stake);
    h.mix_f64(gs.dollars);
    h.mix_f64(gs.hand_size);
    h.mix_f64(gs.joker_slots);
    h.mix_f64(gs.consumable_slots);
    h.mix_f64(gs.starting_deck_size);
    h.mix_f64(gs.win_ante);
    h.mix_f64(gs.interest_cap);
    h.mix_f64(gs.interest_amount);
    h.mix_f64(gs.discount_percent);
    h.mix_f64(gs.inflation);
    h.mix_f64(gs.rental_rate);
    h.mix_f64(gs.bankrupt_at);
    h.mix_f64(gs.base_reroll_cost);
    h.mix_f64(gs.edition_rate);
    h.mix_f64(gs.joker_rate);
    h.mix_f64(gs.tarot_rate);
    h.mix_f64(gs.planet_rate);
    h.mix_f64(gs.spectral_rate);
    h.mix_f64(gs.playing_card_rate);
    h.mix_f64(gs.probabilities_normal);
    h.mix_f64(gs.starting_params.dollars);
    h.mix_f64(gs.starting_params.hand_size);
    h.mix_f64(gs.starting_params.discards);
    h.mix_f64(gs.starting_params.joker_slots);
    h.mix_f64(gs.starting_params.consumable_slots);
    h.mix_f64(gs.starting_params.ante_scaling);
    h.mix_u64(u64::from(gs.starting_params.no_faces));
    h.mix_u64(u64::from(gs.starting_params.erratic_suits_and_ranks));
    if let Some(challenge) = &gs.challenge {
        h.mix_u64(1);
        h.mix_bytes(challenge.as_bytes());
    } else {
        h.mix_u64(0);
    }
    h.mix_u64(gs.modifiers.len() as u64);
    for (k, v) in &gs.modifiers {
        h.mix_bytes(k.as_bytes());
        mix_lua_value(&mut h, v);
    }
    h.mix_u64(gs.sets.used_vouchers.iter().count() as u64);
    for c in gs.sets.used_vouchers.iter() {
        h.mix_u64(u64::from(c.0));
    }
    h.mix_u64(probe_area_hash(gs.areas.consumables()));
    for hs in &gs.hands {
        h.mix_f64(hs.played);
        h.mix_f64(hs.played_this_round);
        h.mix_u64(u64::from(hs.visible));
    }
    let cr = &gs.current_round;
    h.mix_u64(probe_suit_code(cr.idol_card.0));
    h.mix_u64(cr.idol_card.1.id() as u64);
    h.mix_u64(cr.mail_card.id() as u64);
    match cr.ancient_card {
        Some(suit) => {
            h.mix_u64(1);
            h.mix_u64(probe_suit_code(suit));
        }
        None => h.mix_u64(0),
    }
    h.mix_u64(probe_suit_code(cr.castle_card));
    h.0
}

pub(crate) fn probe_key(game: &Game, sorted_deck: &[Card]) -> Option<PhysicsProbeKey> {
    let owned_jokers_hash = probe_jokers_hash(game)?;
    let shop_items_hash = {
        let mut h = ProbeHasher::new();
        h.mix_u64(probe_area_hash(game.gs.areas.shop_jokers()));
        // Vouchers/boosters do not score, but their presence is part of the visible shop state.
        h.mix_u64(probe_area_hash(game.gs.areas.shop_vouchers()));
        h.mix_u64(probe_area_hash(game.gs.areas.shop_booster()));
        h.0
    };
    let pack_items_hash = probe_area_hash(game.gs.areas.pack_cards());
    Some(PhysicsProbeKey {
        ante: game.gs.round_resets.ante.max(0.0) as u32,
        round: game.gs.round.max(0.0) as u32,
        full_deck_hash: probe_full_deck_hash(sorted_deck),
        owned_jokers_hash,
        hand_levels_hash: probe_hand_levels_hash(game),
        aux_hash: probe_aux_hash(game),
        shop_items_hash,
        pack_items_hash,
    })
}

pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(crate) fn probe_prng_seed(key: &PhysicsProbeKey) -> u64 {
    let mut h = ProbeHasher::new();
    h.mix_u64(u64::from(key.ante));
    h.mix_u64(u64::from(key.round));
    h.mix_u64(key.full_deck_hash);
    h.mix_u64(key.owned_jokers_hash);
    h.mix_u64(key.hand_levels_hash);
    h.0
}

pub(crate) fn probe_hands(sorted_deck: &[Card], hand_size: usize, seed: u64) -> Vec<Vec<usize>> {
    let n = sorted_deck.len();
    if n == 0 {
        return Vec::new();
    }
    let hand_len = hand_size.max(1).min(n);
    let mut order: Vec<usize> = (0..n).collect();
    let mut state = seed;
    for i in (1..n).rev() {
        let j = (splitmix64(&mut state) % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let mut hands = Vec::with_capacity(4);
    for k in 0..4 {
        let start = k * hand_len;
        if start >= n {
            break;
        }
        let end = (start + hand_len).min(n);
        // Keep full-size hands only when a remainder exists (non-replacement chunks of
        // `min(hand_size, deck.len())`).
        if end - start == hand_len {
            hands.push(order[start..end].to_vec());
        }
    }
    hands
}

pub(crate) fn neutral_probe_blind() -> BlindState {
    BlindState {
        key: None,
        chips: 0.0,
        mult: 0.0,
        dollars: 0.0,
        boss: false,
        disabled: true,
        triggered: false,
        prepped: true,
        eye_hands: Vec::new(),
        mouth_hand: None,
        discards_sub: None,
        hands_sub: None,
    }
}

struct ProbeGameTemplate {
    gs: GameState,
    in_hand: Vec<bool>,
}

impl ProbeGameTemplate {
    fn new(game: &Game, probe_seed: u64) -> Self {
        let mut gs = game.gs.clone();
        // Replace hidden run RNG with a deterministic stream seeded solely from public probe
        // state, so probabilistic card/joker effects never depend on hidden RNG state.
        gs.rng = Rng::new(&format!("FSD_PHYSICS_PROBE_{probe_seed:016x}"));
        gs.phase = Phase::SelectingHand;
        gs.chips = 0.0;
        gs.blind = Some(neutral_probe_blind());
        gs.pack = None;
        gs.sim.last_score = None;
        gs.current_round.hands_left = 2.0;
        gs.current_round.discards_left = 0.0;
        gs.current_round.hands_played = 0.0;
        for area in [AreaId::Deck, AreaId::Hand, AreaId::Discard, AreaId::Play] {
            gs.areas.clear(area);
        }
        Self {
            gs,
            in_hand: Vec::new(),
        }
    }

    fn make_game(&mut self, sorted_deck: &[Card], hand_indices: &[usize]) -> Option<Game> {
        let mut gs = self.gs.clone();
        self.in_hand.clear();
        self.in_hand.resize(sorted_deck.len(), false);
        for &i in hand_indices {
            if i < self.in_hand.len() {
                self.in_hand[i] = true;
            }
        }
        let normalize = |c: &Card, in_hand_area: bool| {
            let mut c = *c;
            c.debuff = false;
            c.ability.perma_debuff = false;
            c.ability.forced_selection = false;
            c.shattered = false;
            c.destroyed = false;
            c.wheel_flipped = false;
            c.facing = if in_hand_area {
                Facing::Front
            } else {
                Facing::Back
            };
            c
        };
        let chosen: Vec<Card> = hand_indices
            .iter()
            .filter_map(|&i| sorted_deck.get(i))
            .map(|c| normalize(c, true))
            .collect();
        let remaining: Vec<Card> = sorted_deck
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.in_hand[*i])
            .map(|(_, c)| normalize(c, false))
            .collect();
        if chosen.is_empty() {
            return None;
        }
        gs.areas.set(AreaId::Hand, chosen);
        gs.areas.set(AreaId::Deck, remaining);
        let mut game = Game::from_state(gs);
        sanitize_game_sort_ids(&mut game);
        Some(game)
    }
}

pub(crate) fn solve_probe_plans(
    game: &Game,
    sorted_deck: &[Card],
    key: &PhysicsProbeKey,
) -> Vec<ProbePlanHand> {
    let hand_size = game.gs.hand_size.max(1.0).floor() as usize;
    let seed = probe_prng_seed(key);
    let hands_idx = probe_hands(sorted_deck, hand_size, seed);
    if hands_idx.is_empty() {
        return Vec::new();
    }
    let mut scratch = SolverScratch::default();
    let mut template = ProbeGameTemplate::new(game, seed);
    let mut plans: Vec<ProbePlanHand> = Vec::with_capacity(hands_idx.len());
    for idxs in &hands_idx {
        let Some(game_for_hand) = template.make_game(sorted_deck, idxs) else {
            continue;
        };
        let prev_top_k = scratch.order_top_k;
        scratch.order_top_k = Some(1);
        let sol = solve_combat_probe_play(&game_for_hand, true, &mut scratch);
        scratch.order_top_k = prev_top_k;
        let Some(sol) = sol else {
            continue;
        };
        if sol.play_indices.is_empty() {
            continue;
        }
        plans.push(ProbePlanHand {
            hand_indices: idxs.clone(),
            play_indices: sol.play_indices,
            joker_swaps: sol.joker_swaps,
            hand_swaps: scratch.last_hand_swaps.clone(),
            fallback_score: sol.expected_score.max(0.0),
            fallback_chips: sol.best_chips.max(0.0),
            fallback_mult: sol.best_mult.max(0.0),
        });
    }
    plans
}

pub(crate) fn materialize_probe_hands(
    game: &Game,
    sorted_deck: &[Card],
    plans: &[ProbePlanHand],
    probe_seed: u64,
) -> Vec<ProbeHand> {
    let mut work: Option<Game> = None;
    let mut template = ProbeGameTemplate::new(game, probe_seed);
    let mut hands: Vec<ProbeHand> = Vec::with_capacity(plans.len());
    for plan in plans {
        let Some(mut base_probe) = template.make_game(sorted_deck, &plan.hand_indices) else {
            continue;
        };
        let mut ok = true;
        for &idx in &plan.joker_swaps {
            if base_probe
                .step_in_place(&Action::SwapJokersRight(idx))
                .is_err()
            {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        for &idx in &plan.hand_swaps {
            if base_probe
                .step_in_place(&Action::SwapHandRight(idx))
                .is_err()
            {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let scored = eval_saved_play(&base_probe, &plan.play_indices, &mut work);
        let (base_score, base_chips, base_mult) = match scored {
            Some(v) => v,
            None => (plan.fallback_score, plan.fallback_chips, plan.fallback_mult),
        };
        hands.push(ProbeHand {
            play_indices: plan.play_indices.clone(),
            base_probe,
            base_score,
            base_chips,
            base_mult,
        });
    }
    hands
}

pub(crate) fn is_negative_card(card: &Card) -> bool {
    card.edition
        .is_some_and(|e| e.kind == EditionKind::Negative)
}

/// Add `card` to the cloned probe's Joker area only when there is room or the offer is
/// Negative (which can exceed the Joker slot count). The slot limit is never raised.
/// When slots are full and the offer is non-Negative the probe is returned unchanged;
/// offer-delta evaluation handles the required sell/replace choice separately.
#[allow(dead_code)]
pub(crate) fn probe_add_joker(base: &Game, mut card: Card) -> Game {
    let mut probe = base.clone();
    sanitize_game_sort_ids(&mut probe);
    let joker_count = probe.gs.areas.jokers().len();
    let has_room = (joker_count as f64) < probe.gs.joker_slots;
    if !has_room && !is_negative_card(&card) {
        return probe;
    }
    card.sort_id = probe.gs.next_sort_id();
    probe.gs.areas.emplace(AreaId::Jokers, card, false, false);
    probe
}

/// Replace one non-Eternal held Joker with `offer` in a cloned probe.
#[allow(dead_code)]
pub(crate) fn probe_replace_joker(
    base: &Game,
    replace_sort_id: u32,
    mut offer: Card,
) -> Option<Game> {
    let removed = base.gs.areas.card(replace_sort_id)?;
    if removed.ability.eternal {
        return None;
    }
    if base.gs.areas.area_of(replace_sort_id) != Some(AreaId::Jokers) {
        return None;
    }
    let mut probe = base.clone();
    sanitize_game_sort_ids(&mut probe);
    probe
        .gs
        .areas
        .remove_card(AreaId::Jokers, Some(replace_sort_id))?;
    offer.sort_id = probe.gs.next_sort_id();
    probe.gs.areas.emplace(AreaId::Jokers, offer, false, false);
    Some(probe)
}

#[allow(dead_code)]
pub(crate) fn probe_drop_joker(base: &Game, sort_id: u32) -> Option<Game> {
    let card = base.gs.areas.card(sort_id)?;
    // Eternal Jokers cannot be sold/removed.
    if card.ability.eternal {
        return None;
    }
    let mut probe = base.clone();
    sanitize_game_sort_ids(&mut probe);
    probe.gs.areas.remove_card(AreaId::Jokers, Some(sort_id))?;
    Some(probe)
}

fn eval_saved_play_with_edit(
    base: &Game,
    indices: &[usize],
    work: &mut Option<Game>,
    play_buf: &mut Vec<usize>,
    edit: impl FnOnce(&mut Game) -> bool,
) -> Option<(f64, f64, f64)> {
    let w = work.get_or_insert_with(|| {
        let mut cloned = base.clone();
        sanitize_game_sort_ids(&mut cloned);
        cloned
    });
    w.clone_from(base);
    sanitize_game_sort_ids(w);
    if !edit(w) {
        return None;
    }
    play_buf.clear();
    play_buf.extend_from_slice(indices);
    let action_vec = std::mem::take(play_buf);
    let action = Action::PlayHand(action_vec);
    let res = w.step_in_place(&action);
    if let Action::PlayHand(mut returned) = action {
        returned.clear();
        *play_buf = returned;
    }
    res.ok()?;
    let last = w.gs.sim.last_score?;
    if last.debuffed {
        Some((0.0, 0.0, 0.0))
    } else {
        Some((last.total.max(0.0), last.chips.max(0.0), last.mult.max(0.0)))
    }
}

#[inline]
pub(crate) fn finite_delta(after: f64, base: f64) -> Option<f64> {
    let value = log_ratio_norm(after, base);
    value.is_finite().then_some(value)
}

fn same_public_joker(a: &Card, b: &Card) -> bool {
    let mut ca = *a;
    let mut cb = *b;
    ca.sort_id = 0;
    cb.sort_id = 0;
    ca.view_epoch = 0;
    cb.view_epoch = 0;
    ca.juice = false;
    cb.juice = false;
    ca == cb
}

pub(crate) fn probe_delta_for_joker_offer(
    hands: &[ProbeHand],
    work: &mut Option<Game>,
    play_buf: &mut Vec<usize>,
    offer: &Card,
    slot: usize,
) -> (f64, f64, f64) {
    let _ = slot;
    if hands.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let full =
        (hands[0].base_probe.gs.areas.jokers().len() as f64) >= hands[0].base_probe.gs.joker_slots;
    if !full || is_negative_card(offer) {
        let mut sum_score = 0.0f64;
        let mut sum_chips = 0.0f64;
        let mut sum_mult = 0.0f64;
        let mut count = 0usize;
        for hand in hands {
            let Some((after_score, after_chips, after_mult)) = eval_saved_play_with_edit(
                &hand.base_probe,
                &hand.play_indices,
                work,
                play_buf,
                |probe| {
                    let joker_count = probe.gs.areas.jokers().len();
                    let has_room = (joker_count as f64) < probe.gs.joker_slots;
                    if !has_room && !is_negative_card(offer) {
                        return true;
                    }
                    let mut card = *offer;
                    card.sort_id = probe.gs.next_sort_id();
                    probe.gs.areas.emplace(AreaId::Jokers, card, false, false);
                    true
                },
            ) else {
                continue;
            };
            let (Some(ds), Some(dc), Some(dm)) = (
                finite_delta(after_score, hand.base_score),
                finite_delta(after_chips, hand.base_chips),
                finite_delta(after_mult, hand.base_mult),
            ) else {
                continue;
            };
            sum_score += ds;
            sum_chips += dc;
            sum_mult += dm;
            count += 1;
        }
        return if count == 0 {
            (0.0, 0.0, 0.0)
        } else {
            let n = count as f64;
            (sum_score / n, sum_chips / n, sum_mult / n)
        };
    }

    // Full Joker slots and non-Negative offer: buying requires selling a non-Eternal held
    // Joker. Evaluate each replaceable Joker deterministically and return the best delta.
    // Keep candidates inline; dedupe held Jokers whose complete public state is identical
    // (safe when order is insensitive, or when they are adjacent identical cards).
    let jokers = hands[0].base_probe.gs.areas.jokers();
    let order_sensitive = has_order_sensitive_joker(jokers.iter());
    let mut candidate_stack: [(u32, usize); 32] = [(0, 0); 32];
    let mut candidate_count = 0usize;
    let mut candidate_overflow: Vec<(u32, usize)> = Vec::new();
    for (pos, held) in jokers.iter().enumerate() {
        if held.ability.eternal {
            continue;
        }
        let duplicate = candidate_stack[..candidate_count]
            .iter()
            .chain(candidate_overflow.iter())
            .any(|&(_, prev_pos)| {
                let prev = jokers.at(prev_pos);
                same_public_joker(held, prev) && (!order_sensitive || pos == prev_pos + 1)
            });
        if duplicate {
            continue;
        }
        let entry = (held.sort_id, pos);
        if candidate_count < candidate_stack.len() {
            candidate_stack[candidate_count] = entry;
            candidate_count += 1;
        } else {
            candidate_overflow.push(entry);
        }
    }
    let mut best: Option<(f64, f64, f64)> = None;
    for (replace_sort_id, _) in candidate_stack[..candidate_count]
        .iter()
        .copied()
        .chain(candidate_overflow.iter().copied())
    {
        let mut sum_score = 0.0f64;
        let mut sum_chips = 0.0f64;
        let mut sum_mult = 0.0f64;
        let mut count = 0usize;
        for hand in hands {
            let Some((after_score, after_chips, after_mult)) = eval_saved_play_with_edit(
                &hand.base_probe,
                &hand.play_indices,
                work,
                play_buf,
                |probe| {
                    let Some(removed) = probe.gs.areas.card(replace_sort_id) else {
                        return false;
                    };
                    if removed.ability.eternal {
                        return false;
                    }
                    if probe.gs.areas.area_of(replace_sort_id) != Some(AreaId::Jokers) {
                        return false;
                    }
                    if probe
                        .gs
                        .areas
                        .remove_card(AreaId::Jokers, Some(replace_sort_id))
                        .is_none()
                    {
                        return false;
                    }
                    let mut card = *offer;
                    card.sort_id = probe.gs.next_sort_id();
                    probe.gs.areas.emplace(AreaId::Jokers, card, false, false);
                    true
                },
            ) else {
                continue;
            };
            let (Some(ds), Some(dc), Some(dm)) = (
                finite_delta(after_score, hand.base_score),
                finite_delta(after_chips, hand.base_chips),
                finite_delta(after_mult, hand.base_mult),
            ) else {
                continue;
            };
            sum_score += ds;
            sum_chips += dc;
            sum_mult += dm;
            count += 1;
        }
        if count == 0 {
            continue;
        }
        let n = count as f64;
        let delta = (sum_score / n, sum_chips / n, sum_mult / n);
        if !delta.0.is_finite() || !delta.1.is_finite() || !delta.2.is_finite() {
            continue;
        }
        if best.is_none_or(|(best_score, _, _)| delta.0 > best_score) {
            best = Some(delta);
        }
    }
    best.unwrap_or((0.0, 0.0, 0.0))
}

pub(crate) fn probe_delta_for_joker_drop(
    hands: &[ProbeHand],
    work: &mut Option<Game>,
    play_buf: &mut Vec<usize>,
    drop_sort_id: u32,
) -> (f64, f64, f64) {
    let mut sum_score = 0.0f64;
    let mut sum_chips = 0.0f64;
    let mut sum_mult = 0.0f64;
    let mut count = 0usize;
    for hand in hands {
        let Some((after_score, after_chips, after_mult)) = eval_saved_play_with_edit(
            &hand.base_probe,
            &hand.play_indices,
            work,
            play_buf,
            |probe| {
                let Some(card) = probe.gs.areas.card(drop_sort_id) else {
                    return false;
                };
                if card.ability.eternal {
                    return false;
                }
                probe
                    .gs
                    .areas
                    .remove_card(AreaId::Jokers, Some(drop_sort_id))
                    .is_some()
            },
        ) else {
            continue;
        };
        let (Some(ds), Some(dc), Some(dm)) = (
            finite_delta(after_score, hand.base_score),
            finite_delta(after_chips, hand.base_chips),
            finite_delta(after_mult, hand.base_mult),
        ) else {
            continue;
        };
        sum_score += ds;
        sum_chips += dc;
        sum_mult += dm;
        count += 1;
    }
    if count == 0 {
        (0.0, 0.0, 0.0)
    } else {
        let n = count as f64;
        (
            if sum_score.is_finite() {
                sum_score / n
            } else {
                0.0
            },
            if sum_chips.is_finite() {
                sum_chips / n
            } else {
                0.0
            },
            if sum_mult.is_finite() {
                sum_mult / n
            } else {
                0.0
            },
        )
    }
}

pub(crate) fn probe_plan_key(game: &Game, key: &PhysicsProbeKey) -> PhysicsPlanKey {
    let norm_f64 = |v: f64| if v == 0.0 { 0.0f64 } else { v };
    PhysicsPlanKey {
        full_deck_hash: key.full_deck_hash,
        owned_jokers_hash: key.owned_jokers_hash,
        hand_levels_hash: key.hand_levels_hash,
        hand_size_bits: norm_f64(game.gs.hand_size.max(1.0).floor()).to_bits(),
        joker_slots_bits: norm_f64(game.gs.joker_slots).to_bits(),
        back: u64::from(game.gs.back.0),
    }
}

pub(crate) fn probe_public_inputs(game: &Game) -> Option<(Vec<Card>, PhysicsProbeKey)> {
    let sorted_deck = probe_sorted_public_deck(game)?;
    // Owned jokers must be face-up; otherwise return neutral zero deltas (no hidden leaks).
    if game
        .gs
        .areas
        .jokers()
        .iter()
        .any(|c| c.facing != Facing::Front)
    {
        return None;
    }
    let key = probe_key(game, &sorted_deck)?;
    Some((sorted_deck, key))
}

pub(crate) fn build_probe_baseline(
    game: &Game,
    sorted_deck: &[Card],
    key: &PhysicsProbeKey,
) -> Vec<ProbeHand> {
    let plans = solve_probe_plans(game, sorted_deck, key);
    let seed = probe_prng_seed(key);
    materialize_probe_hands(game, sorted_deck, &plans, seed)
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ProbeDeltaReuse {
    joker_drop: bool,
    shop: bool,
    pack: bool,
}

pub(crate) fn probe_hint_from_hands(
    game: &Game,
    hands: &[ProbeHand],
    prev_hint: Option<&PhysicsHint>,
    reuse: ProbeDeltaReuse,
    work: &mut Option<Game>,
    play_buf: &mut Vec<usize>,
) -> PhysicsHint {
    if hands.is_empty() {
        return PhysicsHint::default();
    }
    let mut hint = PhysicsHint::default();

    if let (Some(prev), true) = (prev_hint, reuse.joker_drop) {
        hint.joker_drop_delta_score = prev.joker_drop_delta_score;
        hint.joker_drop_delta_chips = prev.joker_drop_delta_chips;
        hint.joker_drop_delta_mult = prev.joker_drop_delta_mult;
    } else {
        // Held joker drop deltas.
        for (j_idx, joker) in game.gs.areas.jokers().iter().enumerate().take(10) {
            let (ds, dc, dm) = probe_delta_for_joker_drop(hands, work, play_buf, joker.sort_id);
            hint.joker_drop_delta_score[j_idx] = ds;
            hint.joker_drop_delta_chips[j_idx] = dc;
            hint.joker_drop_delta_mult[j_idx] = dm;
        }
    }
    if let (Some(prev), true) = (prev_hint, reuse.shop) {
        hint.shop_delta_score = prev.shop_delta_score;
        hint.shop_delta_chips = prev.shop_delta_chips;
        hint.shop_delta_mult = prev.shop_delta_mult;
    } else {
        // Shop joker offers (`shop_items` slots; vouchers/boosters are non-scoring).
        let shop_jokers = game.gs.areas.shop_jokers();
        for i in 0..shop_jokers.len().min(8) {
            let offer = *shop_jokers.at(i);
            if !offer.is_joker() {
                continue;
            }
            let (ds, dc, dm) = probe_delta_for_joker_offer(hands, work, play_buf, &offer, i);
            hint.shop_delta_score[i] = ds;
            hint.shop_delta_chips[i] = dc;
            hint.shop_delta_mult[i] = dm;
        }
    }
    if let (Some(prev), true) = (prev_hint, reuse.pack) {
        hint.pack_delta_score = prev.pack_delta_score;
        hint.pack_delta_chips = prev.pack_delta_chips;
        hint.pack_delta_mult = prev.pack_delta_mult;
    } else {
        // Pack joker offers (`pack_cards` slots; non-joker cards are non-scoring).
        let pack_cards = game.gs.areas.pack_cards();
        for i in 0..pack_cards.len().min(5) {
            let offer = *pack_cards.at(i);
            if !offer.is_joker() {
                continue;
            }
            let (ds, dc, dm) = probe_delta_for_joker_offer(hands, work, play_buf, &offer, i);
            hint.pack_delta_score[i] = ds;
            hint.pack_delta_chips[i] = dc;
            hint.pack_delta_mult[i] = dm;
        }
    }
    hint
}

/// Deterministic public-state deck probe (`v8_physics`).
///
/// Sorts the public full deck by `(rank, suit, enhancement, edition, seal)`, derives a stable
/// PRNG seed from `(ante, round, full_deck_hash, owned_jokers_hash, hand_levels_hash)`, draws
/// up to K=4 non-replacement hands of `min(hand_size, deck.len())`, solves baseline plays with
/// `optimize_order=true`, and estimates held-joker drop / shop / pack joker offer log-ratio
/// deltas by cloning the probe state, applying the single change, and re-scoring the same saved
/// plays. Non-scoring offers and unavailable/facedown states return `0.0` deltas.
pub fn compute_physics_hint(game: &Game) -> PhysicsHint {
    let Some((sorted_deck, key)) = probe_public_inputs(game) else {
        return PhysicsHint::default();
    };
    let hands = build_probe_baseline(game, &sorted_deck, &key);
    let mut work: Option<Game> = None;
    let mut play_buf: Vec<usize> = Vec::new();
    probe_hint_from_hands(
        game,
        &hands,
        None,
        ProbeDeltaReuse::default(),
        &mut work,
        &mut play_buf,
    )
}

fn probe_detail_from_hands(
    game: &Game,
    hands: &[ProbeHand],
    hint: &PhysicsHint,
) -> ProbePhysicsDetail {
    let mut detail = ProbePhysicsDetail::default();
    if !hands.is_empty() {
        let n = hands.len() as f64;
        let mut score_sum = 0.0f64;
        let mut chips_sum = 0.0f64;
        let mut mult_sum = 0.0f64;
        for h in hands {
            score_sum += h.base_score.max(0.0).ln_1p() / 20.0;
            chips_sum += h.base_chips.max(0.0).ln_1p() / 16.0;
            mult_sum += h.base_mult.max(0.0).ln_1p() / 16.0;
        }
        detail.base_score_mean = score_sum / n;
        detail.base_chips_mean = chips_sum / n;
        detail.base_mult_mean = mult_sum / n;
    }
    let shop_jokers = game.gs.areas.shop_jokers();
    let mut offer_count = 0usize;
    let mut min_ds = f64::INFINITY;
    let mut max_ds = f64::NEG_INFINITY;
    let mut sum_ds = 0.0f64;
    for (i, &ds) in hint
        .shop_delta_score
        .iter()
        .enumerate()
        .take(shop_jokers.len().min(8))
    {
        if !shop_jokers.at(i).is_joker() {
            continue;
        }
        if !ds.is_finite() {
            continue;
        }
        offer_count += 1;
        min_ds = min_ds.min(ds);
        max_ds = max_ds.max(ds);
        sum_ds += ds;
    }
    if offer_count > 0 {
        detail.shop_delta_score_min = min_ds;
        detail.shop_delta_score_max = max_ds;
        detail.shop_delta_score_mean = sum_ds / offer_count as f64;
        detail.shop_sell_required = (game.gs.areas.jokers().len() as f64) >= game.gs.joker_slots;
    }
    detail
}

/// Cached variant of [`compute_physics_hint`] returning the already-computed probe detail.
pub fn compute_physics_hint_cached_with_detail(
    game: &Game,
    cache: &mut PhysicsProbeCache,
) -> (PhysicsHint, ProbePhysicsDetail) {
    let default_detail = ProbePhysicsDetail::default();
    let Some(owned_jokers_hash) = probe_jokers_hash(game) else {
        cache.clear();
        return (PhysicsHint::default(), default_detail);
    };
    let Some((deck_sum1, deck_sum2, deck_len)) = probe_deck_multiset_sig(game) else {
        cache.clear();
        return (PhysicsHint::default(), default_detail);
    };
    let ante = game.gs.round_resets.ante.max(0.0) as u32;
    let round = game.gs.round.max(0.0) as u32;
    let hand_levels_hash = probe_hand_levels_hash(game);
    let aux_hash = probe_aux_hash(game);
    let shop_items_hash = {
        let mut h = ProbeHasher::new();
        h.mix_u64(probe_area_hash(game.gs.areas.shop_jokers()));
        h.mix_u64(probe_area_hash(game.gs.areas.shop_vouchers()));
        h.mix_u64(probe_area_hash(game.gs.areas.shop_booster()));
        h.0
    };
    let pack_items_hash = probe_area_hash(game.gs.areas.pack_cards());
    let fast_key = crate::types::FastProbeKey {
        ante,
        round,
        deck_sum1,
        deck_sum2,
        deck_len,
        owned_jokers_hash,
        hand_levels_hash,
        aux_hash,
        shop_items_hash,
        pack_items_hash,
    };
    if cache.fast_key == Some(fast_key) {
        return (cache.hint.clone(), cache.detail);
    }
    let deck_key = (deck_sum1, deck_sum2, deck_len);
    if cache.sorted_deck_key != Some(deck_key)
        || cache.full_deck_hash.is_none()
        || cache.sorted_deck.is_none()
    {
        let Some(sorted_deck_vec) = probe_sorted_public_deck_with_cap(game, deck_len) else {
            cache.clear();
            return (PhysicsHint::default(), default_detail);
        };
        cache.full_deck_hash = Some(probe_full_deck_hash(&sorted_deck_vec));
        cache.sorted_deck_key = Some(deck_key);
        cache.sorted_deck = Some(Arc::new(sorted_deck_vec));
    }
    let (Some(full_deck_hash), Some(sorted_deck)) = (
        cache.full_deck_hash,
        cache.sorted_deck.as_ref().map(Arc::clone),
    ) else {
        cache.clear();
        return (PhysicsHint::default(), default_detail);
    };
    let key = PhysicsProbeKey {
        ante,
        round,
        full_deck_hash,
        owned_jokers_hash,
        hand_levels_hash,
        aux_hash,
        shop_items_hash,
        pack_items_hash,
    };
    if cache.key == Some(key) {
        cache.fast_key = Some(fast_key);
        return (cache.hint.clone(), cache.detail);
    }
    let prev_key = cache.key;
    let plan_key = probe_plan_key(game, &key);
    let plan_changed = cache.plan_key != Some(plan_key);
    if plan_changed {
        cache.plans = probe_plan_cache_get_or_build(plan_key, || {
            Arc::new(solve_probe_plans(game, sorted_deck.as_slice(), &key))
        });
        cache.plan_key = Some(plan_key);
    }
    let aux_changed = plan_changed || cache.aux_key != Some(key.aux_hash);
    if aux_changed {
        let seed = probe_prng_seed(&key);
        cache.hands = Arc::new(materialize_probe_hands(
            game,
            sorted_deck.as_slice(),
            cache.plans.as_slice(),
            seed,
        ));
        cache.aux_key = Some(key.aux_hash);
    }
    let reuse = match prev_key {
        Some(prev) if !plan_changed && !aux_changed => ProbeDeltaReuse {
            joker_drop: true,
            shop: prev.shop_items_hash == key.shop_items_hash,
            pack: prev.pack_items_hash == key.pack_items_hash,
        },
        _ => ProbeDeltaReuse::default(),
    };
    let hint = probe_hint_from_hands(
        game,
        cache.hands.as_slice(),
        Some(&cache.hint),
        reuse,
        &mut cache.work,
        &mut cache.play_buf,
    );
    let detail = probe_detail_from_hands(game, cache.hands.as_slice(), &hint);
    cache.key = Some(key);
    cache.fast_key = Some(fast_key);
    cache.owned_jokers_hash = Some(owned_jokers_hash);
    cache.hint = hint.clone();
    cache.detail = detail;
    (hint, detail)
}

/// Cached variant of [`compute_physics_hint`].
///
/// Fast-checks an order-independent additive 128-bit deck multiset signature + public state
/// hashes before copying/sorting the full deck. On cache hits returns immediately with 0
/// heap allocations for deck sorting.
pub fn compute_physics_hint_cached(game: &Game, cache: &mut PhysicsProbeCache) -> PhysicsHint {
    compute_physics_hint_cached_with_detail(game, cache).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_plan_inflight_guard_cleans_up_on_panic_and_retries_normally() {
        let key = PhysicsPlanKey {
            full_deck_hash: 0xD1B5_4A32_D192_ED03,
            owned_jokers_hash: 0x94D0_49BB_1331_11EB,
            hand_levels_hash: 0xBF58_476D_1CE4_E5B9,
            hand_size_bits: 0x9E37_79B9_7F4A_7C15,
            joker_slots_bits: 0x1234_5678_9ABC_DEF0,
            back: 0x0F0F_0F0F_0F0F_0F0F,
        };
        PROBE_PLAN_CACHE.with(|cell| {
            cell.borrow_mut().entries.remove(&key);
        });
        if let Ok(mut ready) = global_probe_plan_cache().write() {
            ready.remove(&key);
        }
        if let Ok(mut inflight) = global_probe_plan_inflight().lock() {
            inflight.remove(&key);
        }

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            probe_plan_cache_get_or_build(key, || panic!("synthetic probe plan build panic"))
        }));
        assert!(panicked.is_err());
        assert!(
            !global_probe_plan_inflight()
                .lock()
                .expect("inflight lock")
                .contains_key(&key),
            "panic unwind must remove the inflight entry"
        );

        let built = probe_plan_cache_get_or_build(key, || Arc::new(Vec::<ProbePlanHand>::new()));
        assert!(built.is_empty());
        assert!(
            !global_probe_plan_inflight()
                .lock()
                .expect("inflight lock")
                .contains_key(&key),
            "successful build must remove the inflight entry"
        );
        assert!(probe_plan_cache_get(key).is_some());
    }
}
