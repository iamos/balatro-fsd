//! Pure-physics Discard subset enumeration and 10-dim feature extraction.

use balatro_core::{ActionMask, PhaseKind, StateSnapshot};
use balatro_solver::{SUBSET_FEAT_DIM, SUBSET_MAX};

use crate::action_helpers::rank_num;

pub const K_DISC: usize = 4;
/// Feature width of one Discard candidate.
pub const DISC_CAND_FEAT_DIM: usize = 8;

/// One pure-physics Discard candidate slot.
///
/// Invalid slots have `mask == 0`, all-zero `feats`, and `valid == false`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DiscardCandidate {
    pub mask: u32,
    pub feats: [f32; DISC_CAND_FEAT_DIM],
    pub valid: bool,
}

/// K_DISC Discard candidates for the current `SelectingHand` decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscardCandidates {
    pub disc: [DiscardCandidate; K_DISC],
}

impl Default for DiscardCandidates {
    fn default() -> Self {
        Self {
            disc: [DiscardCandidate::default(); K_DISC],
        }
    }
}

/// One pure-physics Discard subset in hand-slot bitmask form (`u16`, bit k = slot k).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DiscardSubset {
    pub mask: u16,
    pub feats: [f32; SUBSET_FEAT_DIM],
}

#[inline]
fn suit_id(card: &balatro_core::CardView) -> u8 {
    match card.suit.as_deref() {
        Some("Hearts") => 1,
        Some("Diamonds") => 2,
        Some("Clubs") => 3,
        Some("Spades") => 4,
        _ => 0,
    }
}

fn kept_straight_span(mut ranks: Vec<u8>) -> u8 {
    let (Some(&hi_min), Some(&hi_max)) = (ranks.iter().min(), ranks.iter().max()) else {
        return 0;
    };
    let hi_span = hi_max - hi_min;
    if ranks.contains(&14) {
        for r in ranks.iter_mut() {
            if *r == 14 {
                *r = 1;
            }
        }
        if let (Some(&lo_min), Some(&lo_max)) = (ranks.iter().min(), ranks.iter().max()) {
            hi_span.min(lo_max - lo_min)
        } else {
            hi_span
        }
    } else {
        hi_span
    }
}

struct DiscardSubsetEntry {
    mask: u16,
    key: u16,
    len: u8,
    feats: [f32; SUBSET_FEAT_DIM],
}

pub(crate) fn discard_subset_features(
    snapshot: &StateSnapshot,
    discarded: &[bool],
    num_discarded: usize,
) -> ([f32; SUBSET_FEAT_DIM], u16) {
    let hand = &snapshot.hand;
    let mut kept_max_rank = 0u8;
    let mut kept_max_suit = 0u8;
    let mut kept_size = 0usize;
    let mut kept_ranks: Vec<u8> = Vec::with_capacity(hand.len());
    let mut kept_steel_count = 0usize;
    let mut kept_blue_seal_count = 0usize;
    let mut kept_gold_count = 0usize;
    let mut discarded_purple_seal_count = 0usize;
    for (i, card) in hand.iter().enumerate() {
        let is_discarded = discarded.get(i).copied().unwrap_or(false);
        if !card.debuffed {
            let is_steel = card.enhancement.as_deref() == Some("m_steel");
            let is_gold = card.enhancement.as_deref() == Some("m_gold");
            let is_blue_seal = card.seal.as_deref() == Some("Blue");
            let is_purple_seal = card.seal.as_deref() == Some("Purple");
            if is_discarded {
                if is_purple_seal {
                    discarded_purple_seal_count += 1;
                }
            } else {
                if is_steel {
                    kept_steel_count += 1;
                }
                if is_blue_seal {
                    kept_blue_seal_count += 1;
                }
                if is_gold {
                    kept_gold_count += 1;
                }
            }
        }
        if is_discarded {
            continue;
        }
        kept_size += 1;
        if let Some(r) = rank_num(card.rank.as_deref()) {
            kept_max_rank = kept_max_rank.max(r);
            kept_ranks.push(r);
        }
        kept_max_suit = kept_max_suit.max(suit_id(card));
    }
    let span = kept_straight_span(kept_ranks);
    let key = u16::from(kept_max_rank) + u16::from(kept_max_suit);
    let feats = [
        num_discarded as f32 / 5.0,
        kept_size as f32 / 12.0,
        kept_max_suit as f32 / 5.0,
        kept_max_rank as f32 / 5.0,
        span as f32 / 5.0,
        f32::from(u8::from(kept_size > 0)),
        (kept_steel_count as f32 / 5.0).clamp(0.0, 2.0),
        (kept_blue_seal_count as f32 / 5.0).clamp(0.0, 2.0),
        (kept_gold_count as f32 / 5.0).clamp(0.0, 2.0),
        (discarded_purple_seal_count as f32 / 5.0).clamp(0.0, 2.0),
    ];
    (feats, key)
}

#[inline]
fn discard_subset_mask(indices: &[usize]) -> u16 {
    let mut mask = 0u16;
    for &idx in indices {
        if idx < 16 {
            mask |= 1u16 << idx;
        }
    }
    mask
}

#[derive(Clone, Copy)]
struct HalfAgg {
    has_rank: bool,
    has_ace: bool,
    hi_min: u8,
    hi_max: u8,
    lo_min: u8,
    lo_max: u8,
    max_suit: u8,
}

const HALF_IDENTITY: HalfAgg = HalfAgg {
    has_rank: false,
    has_ace: false,
    hi_min: u8::MAX,
    hi_max: 0,
    lo_min: u8::MAX,
    lo_max: 0,
    max_suit: 0,
};

#[inline]
fn merge_half(a: HalfAgg, b: HalfAgg) -> HalfAgg {
    let (hi_min, hi_max, lo_min, lo_max) = if !a.has_rank {
        (b.hi_min, b.hi_max, b.lo_min, b.lo_max)
    } else if !b.has_rank {
        (a.hi_min, a.hi_max, a.lo_min, a.lo_max)
    } else {
        (
            a.hi_min.min(b.hi_min),
            a.hi_max.max(b.hi_max),
            a.lo_min.min(b.lo_min),
            a.lo_max.max(b.lo_max),
        )
    };
    HalfAgg {
        has_rank: a.has_rank || b.has_rank,
        has_ace: a.has_ace || b.has_ace,
        hi_min,
        hi_max,
        lo_min,
        lo_max,
        max_suit: a.max_suit.max(b.max_suit),
    }
}

#[inline]
fn half_card_agg(rank: u8, suit: u8) -> HalfAgg {
    let mut agg = HalfAgg {
        max_suit: suit,
        ..HALF_IDENTITY
    };
    if rank != 0 {
        agg.has_rank = true;
        agg.hi_min = rank;
        agg.hi_max = rank;
        if rank == 14 {
            agg.has_ace = true;
            agg.lo_min = 1;
            agg.lo_max = 1;
        } else {
            agg.lo_min = rank;
            agg.lo_max = rank;
        }
    }
    agg
}

fn build_half_lut(ranks: &[u8; 16], suits: &[u8; 16], offset: usize, n: usize) -> [HalfAgg; 256] {
    let mut lut = [HALF_IDENTITY; 256];
    for mask in 1usize..256 {
        let lsb = mask.isolate_lowest_one();
        let bit = lsb.trailing_zeros() as usize;
        let rest = mask ^ lsb;
        let idx = offset + bit;
        lut[mask] = if idx < n {
            merge_half(lut[rest], half_card_agg(ranks[idx], suits[idx]))
        } else {
            lut[rest]
        };
    }
    lut
}

struct HandDiscardMeta {
    n: usize,
    valid_mask: u16,
    steel_mask: u16,
    gold_mask: u16,
    blue_mask: u16,
    purple_mask: u16,
    low_lut: [HalfAgg; 256],
    high_lut: [HalfAgg; 256],
}

impl HandDiscardMeta {
    fn from_hand(hand: &[balatro_core::CardView]) -> Self {
        let n = hand.len();
        let mut steel_mask = 0u16;
        let mut gold_mask = 0u16;
        let mut blue_mask = 0u16;
        let mut purple_mask = 0u16;
        let mut ranks = [0u8; 16];
        let mut suits = [0u8; 16];
        for (i, card) in hand.iter().take(16).enumerate() {
            let bit = 1u16 << i;
            if !card.debuffed {
                match card.enhancement.as_deref() {
                    Some("m_steel") => steel_mask |= bit,
                    Some("m_gold") => gold_mask |= bit,
                    _ => {}
                }
                match card.seal.as_deref() {
                    Some("Blue") => blue_mask |= bit,
                    Some("Purple") => purple_mask |= bit,
                    _ => {}
                }
            }
            if let Some(r) = rank_num(card.rank.as_deref()) {
                ranks[i] = r;
            }
            suits[i] = suit_id(card);
        }
        let low_lut = build_half_lut(&ranks, &suits, 0, n);
        let high_lut = build_half_lut(&ranks, &suits, 8, n);
        Self {
            n,
            valid_mask: if n >= 16 { u16::MAX } else { (1u16 << n) - 1 },
            steel_mask,
            gold_mask,
            blue_mask,
            purple_mask,
            low_lut,
            high_lut,
        }
    }

    #[inline]
    fn features_for_mask(&self, smask: u16, num_discarded: usize) -> ([f32; SUBSET_FEAT_DIM], u16) {
        let held = (!smask) & self.valid_mask;
        let kept_size = self.n - (smask & self.valid_mask).count_ones() as usize;
        let agg = merge_half(
            self.low_lut[(held & 0xFF) as usize],
            self.high_lut[(held >> 8) as usize],
        );
        let span = if !agg.has_rank {
            0u8
        } else if agg.has_ace {
            (agg.hi_max - agg.hi_min).min(agg.lo_max - agg.lo_min)
        } else {
            agg.hi_max - agg.hi_min
        };
        let key = u16::from(agg.hi_max) + u16::from(agg.max_suit);
        let kept_steel = (self.steel_mask & held).count_ones();
        let kept_blue = (self.blue_mask & held).count_ones();
        let kept_gold = (self.gold_mask & held).count_ones();
        let disc_purple = (self.purple_mask & smask).count_ones();
        let feats = [
            num_discarded as f32 / 5.0,
            kept_size as f32 / 12.0,
            agg.max_suit as f32 / 5.0,
            agg.hi_max as f32 / 5.0,
            span as f32 / 5.0,
            f32::from(u8::from(kept_size > 0)),
            (kept_steel as f32 / 5.0).clamp(0.0, 2.0),
            (kept_blue as f32 / 5.0).clamp(0.0, 2.0),
            (kept_gold as f32 / 5.0).clamp(0.0, 2.0),
            (disc_purple as f32 / 5.0).clamp(0.0, 2.0),
        ];
        (feats, key)
    }
}

/// Reusable scratch buffers for `extract_discard_subsets_with_scratch` (0 steady-state allocs).
#[derive(Default)]
pub struct DiscardScratch {
    forced: Vec<usize>,
    entries: Vec<DiscardSubsetEntry>,
    discarded: Vec<bool>,
    picked: Vec<usize>,
    optional: Vec<usize>,
    required: Vec<bool>,
}

/// Enumerate pure-physics Discard subsets for the current `SelectingHand` state.
///
/// `out` receives at most `SUBSET_MAX` subsets sorted by
/// `(kept_max_rank + kept_max_suit) desc, num_discarded desc, mask asc`.
/// Empty when not `SelectingHand`, when discarding is illegal, or when no legal subset exists.
pub fn extract_discard_subsets(
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    out: &mut Vec<DiscardSubset>,
) {
    let mut scratch = DiscardScratch::default();
    extract_discard_subsets_with_scratch(snapshot, mask, &mut scratch, out);
}

#[inline]
fn discard_subset_cmp(a: &DiscardSubsetEntry, b: &DiscardSubsetEntry) -> std::cmp::Ordering {
    b.key
        .cmp(&a.key)
        .then_with(|| b.len.cmp(&a.len))
        .then_with(|| a.mask.cmp(&b.mask))
}

/// Reusable-scratch variant of [`extract_discard_subsets`].
pub fn extract_discard_subsets_with_scratch(
    snapshot: &StateSnapshot,
    mask: &ActionMask,
    scratch: &mut DiscardScratch,
    out: &mut Vec<DiscardSubset>,
) {
    out.clear();
    if snapshot.phase != PhaseKind::SelectingHand || !mask.can_discard {
        return;
    }
    let hand = &snapshot.hand;
    let n = hand.len();
    if n == 0 {
        return;
    }
    let forced = &mut scratch.forced;
    forced.clear();
    for &i in &mask.forced_hand_indices {
        if i < n && !forced.contains(&i) {
            forced.push(i);
        }
    }
    for (i, c) in hand.iter().enumerate() {
        if c.forced_selection && !forced.contains(&i) {
            forced.push(i);
        }
    }
    if forced.len() > 5 || forced.len() > n {
        return;
    }
    forced.sort_unstable();

    let fast_meta = if n <= 16 {
        Some(HandDiscardMeta::from_hand(hand))
    } else {
        None
    };
    let mut forced_mask = 0u16;
    if n <= 16 {
        for &f in forced.iter() {
            forced_mask |= 1u16 << f;
        }
    }

    // Enumerate all legal subsets of size 1..=5 that include every forced card.
    let entries = &mut scratch.entries;
    entries.clear();
    if entries.capacity() < 256 {
        entries.reserve(256 - entries.capacity());
    }
    let discarded = &mut scratch.discarded;
    let picked = &mut scratch.picked;
    if fast_meta.is_none() {
        discarded.clear();
        discarded.resize(n, false);
        picked.clear();
    }
    let optional = &mut scratch.optional;
    optional.clear();
    optional.extend((0..n).filter(|i| !forced.contains(i)));
    let max_extra = 5usize.saturating_sub(forced.len());
    let min_extra = usize::from(forced.is_empty());
    let mut comb = [0usize; 5];
    for extra in min_extra..=max_extra.min(optional.len()) {
        if extra == 0 {
            if let Some(meta) = fast_meta.as_ref() {
                if forced_mask != 0 {
                    let (feats, kept_key) = meta.features_for_mask(forced_mask, forced.len());
                    entries.push(DiscardSubsetEntry {
                        mask: forced_mask,
                        key: kept_key,
                        len: forced.len() as u8,
                        feats,
                    });
                }
            } else {
                for &f in forced.iter() {
                    discarded[f] = true;
                }
                picked.clear();
                picked.extend_from_slice(forced);
                let smask = discard_subset_mask(picked);
                if smask != 0 {
                    let (feats, kept_key) =
                        discard_subset_features(snapshot, discarded, picked.len());
                    entries.push(DiscardSubsetEntry {
                        mask: smask,
                        key: kept_key,
                        len: picked.len() as u8,
                        feats,
                    });
                }
                for &f in forced.iter() {
                    discarded[f] = false;
                }
            }
            continue;
        }
        for (idx, slot) in comb[..extra].iter_mut().enumerate() {
            *slot = idx;
        }
        loop {
            if let Some(meta) = fast_meta.as_ref() {
                let mut smask = forced_mask;
                for &c in &comb[..extra] {
                    smask |= 1u16 << optional[c];
                }
                if smask != 0 {
                    let total_len = forced.len() + extra;
                    let (feats, kept_key) = meta.features_for_mask(smask, total_len);
                    entries.push(DiscardSubsetEntry {
                        mask: smask,
                        key: kept_key,
                        len: total_len as u8,
                        feats,
                    });
                }
            } else {
                for &f in forced.iter() {
                    discarded[f] = true;
                }
                picked.clear();
                picked.extend_from_slice(forced);
                for &c in &comb[..extra] {
                    discarded[optional[c]] = true;
                    picked.push(optional[c]);
                }
                let smask = discard_subset_mask(picked);
                if smask != 0 {
                    let (feats, kept_key) =
                        discard_subset_features(snapshot, discarded, picked.len());
                    entries.push(DiscardSubsetEntry {
                        mask: smask,
                        key: kept_key,
                        len: picked.len() as u8,
                        feats,
                    });
                }
                for &f in forced.iter() {
                    discarded[f] = false;
                }
                for &c in &comb[..extra] {
                    discarded[optional[c]] = false;
                }
            }
            let mut i = extra;
            while i > 0 && comb[i - 1] == i - 1 + optional.len() - extra {
                i -= 1;
            }
            if i == 0 {
                break;
            }
            comb[i - 1] += 1;
            for j in i..extra {
                comb[j] = comb[j - 1] + 1;
            }
        }
    }
    if entries.is_empty() {
        return;
    }
    if n > 8 && entries.len() > SUBSET_MAX {
        let mandatory = entries.iter().filter(|e| e.len == 1 || e.len == 5).count();
        if mandatory >= SUBSET_MAX {
            // Top-256 mandatory-only selection without sorting all enumerated subsets.
            entries.retain(|e| e.len == 1 || e.len == 5);
            entries.select_nth_unstable_by(SUBSET_MAX - 1, discard_subset_cmp);
            entries.truncate(SUBSET_MAX);
            entries.sort_by(discard_subset_cmp);
            out.extend(entries.iter().map(|e| DiscardSubset {
                mask: e.mask,
                feats: e.feats,
            }));
            return;
        }
    }
    entries.sort_by(discard_subset_cmp);
    if n > 8 && entries.len() > SUBSET_MAX {
        let required = &mut scratch.required;
        required.clear();
        required.resize(entries.len(), false);
        let mut mandatory = 0usize;
        for (i, e) in entries.iter().enumerate() {
            if e.len == 1 || e.len == 5 {
                required[i] = true;
                mandatory += 1;
            }
        }
        if mandatory >= SUBSET_MAX {
            // Too many mandatory subsets to fit; keep the top `SUBSET_MAX` in sort order.
            for e in entries
                .iter()
                .filter(|e| e.len == 1 || e.len == 5)
                .take(SUBSET_MAX)
            {
                out.push(DiscardSubset {
                    mask: e.mask,
                    feats: e.feats,
                });
            }
            return;
        }
        let mut selected = mandatory;
        for req in required.iter_mut().take(entries.len()) {
            if selected >= SUBSET_MAX {
                break;
            }
            if !*req {
                *req = true;
                selected += 1;
            }
        }
        for (i, e) in entries.iter().enumerate() {
            if required[i] {
                out.push(DiscardSubset {
                    mask: e.mask,
                    feats: e.feats,
                });
            }
        }
    } else {
        out.extend(entries.iter().map(|e| DiscardSubset {
            mask: e.mask,
            feats: e.feats,
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_core::{CardView, PhaseKind};

    fn make_card(
        index: usize,
        rank: Option<&str>,
        suit: Option<&str>,
        enhancement: Option<&str>,
        seal: Option<&str>,
        debuffed: bool,
    ) -> CardView {
        CardView {
            index,
            sort_id: index as u32 + 1,
            rank: rank.map(|r| r.to_string().into()),
            suit: suit.map(|s| s.to_string().into()),
            enhancement: enhancement.map(|e| e.to_string().into()),
            edition: None,
            seal: seal.map(|s| s.to_string().into()),
            debuffed,
            forced_selection: false,
            base_chips: 10.0,
        }
    }

    fn reference_features(hand: &[CardView], smask: u16) -> ([f32; SUBSET_FEAT_DIM], u16) {
        let n = hand.len();
        let held = !smask;
        let mut kept_max_rank = 0u8;
        let mut kept_max_suit = 0u8;
        let mut kept_size = 0usize;
        let mut hi_min = u8::MAX;
        let mut hi_max = 0u8;
        let mut lo_min = u8::MAX;
        let mut lo_max = 0u8;
        let mut has_rank = false;
        let mut has_ace = false;
        let mut steel = 0usize;
        let mut blue = 0usize;
        let mut gold = 0usize;
        let mut purple = 0usize;
        for (i, card) in hand.iter().enumerate() {
            let discarded = (smask & (1u16 << i)) != 0;
            if !card.debuffed {
                let is_steel = card.enhancement.as_deref() == Some("m_steel");
                let is_gold = card.enhancement.as_deref() == Some("m_gold");
                let is_blue = card.seal.as_deref() == Some("Blue");
                let is_purple = card.seal.as_deref() == Some("Purple");
                if discarded {
                    if is_purple {
                        purple += 1;
                    }
                } else {
                    steel += usize::from(is_steel);
                    blue += usize::from(is_blue);
                    gold += usize::from(is_gold);
                }
            }
            if discarded {
                continue;
            }
            kept_size += 1;
            if let Some(r) = rank_num(card.rank.as_deref()) {
                has_rank = true;
                kept_max_rank = kept_max_rank.max(r);
                hi_min = hi_min.min(r);
                hi_max = hi_max.max(r);
                if r == 14 {
                    has_ace = true;
                    lo_min = lo_min.min(1);
                    lo_max = lo_max.max(1);
                } else {
                    lo_min = lo_min.min(r);
                    lo_max = lo_max.max(r);
                }
            }
            kept_max_suit = kept_max_suit.max(suit_id(card));
        }
        let span = if !has_rank {
            0u8
        } else if has_ace {
            (hi_max - hi_min).min(lo_max - lo_min)
        } else {
            hi_max - hi_min
        };
        let key = u16::from(kept_max_rank) + u16::from(kept_max_suit);
        let num_discarded =
            (smask & if n >= 16 { u16::MAX } else { (1u16 << n) - 1 }).count_ones() as usize;
        let feats = [
            num_discarded as f32 / 5.0,
            kept_size as f32 / 12.0,
            kept_max_suit as f32 / 5.0,
            kept_max_rank as f32 / 5.0,
            span as f32 / 5.0,
            f32::from(u8::from(kept_size > 0)),
            (steel as f32 / 5.0).clamp(0.0, 2.0),
            (blue as f32 / 5.0).clamp(0.0, 2.0),
            (gold as f32 / 5.0).clamp(0.0, 2.0),
            (purple as f32 / 5.0).clamp(0.0, 2.0),
        ];
        let _ = held;
        (feats, key)
    }

    #[test]
    fn lut_features_match_linear_reference() {
        let ranks = [
            None,
            Some("2"),
            Some("7"),
            Some("10"),
            Some("Jack"),
            Some("Ace"),
        ];
        let suits = [None, Some("Hearts"), Some("Clubs"), Some("Spades")];
        let enh = [None, Some("m_steel"), Some("m_gold"), Some("m_bonus")];
        let seals = [None, Some("Blue"), Some("Purple"), Some("Red")];
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        for n in 1..=16usize {
            for _ in 0..6 {
                let hand: Vec<CardView> = (0..n)
                    .map(|i| {
                        make_card(
                            i,
                            ranks[next() % ranks.len()],
                            suits[next() % suits.len()],
                            enh[next() % enh.len()],
                            seals[next() % seals.len()],
                            next() % 5 == 0,
                        )
                    })
                    .collect();
                let meta = HandDiscardMeta::from_hand(&hand);
                for _ in 0..200 {
                    let smask = (next() as u16) & if n >= 16 { u16::MAX } else { (1u16 << n) - 1 };
                    let pop = smask.count_ones() as usize;
                    let got = meta.features_for_mask(smask, pop);
                    let want = reference_features(&hand, smask);
                    assert_eq!(got.1, want.1, "key mismatch n={n} mask={smask:#x}");
                    for (a, b) in got.0.iter().zip(want.0.iter()) {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "feat mismatch n={n} mask={smask:#x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mandatory_top256_selection_matches_full_sort() {
        let raw: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/selecting_hand.json"))
                .expect("fixture json");
        let mut snap: balatro_core::StateSnapshot =
            serde_json::from_value(raw["snapshot"].clone()).expect("snapshot");
        let mut mask: balatro_core::ActionMask =
            serde_json::from_value(raw["mask"].clone()).expect("mask");
        let names = ["Hearts", "Diamonds", "Clubs", "Spades"];
        let ranks = ["2", "5", "7", "10", "Jack", "Ace"];
        snap.phase = PhaseKind::SelectingHand;
        snap.discards_left = 4;
        snap.hand = (0..12usize)
            .map(|i| {
                let mut c = make_card(
                    i,
                    Some(ranks[i % ranks.len()]),
                    Some(names[i % names.len()]),
                    if i % 5 == 0 {
                        Some("m_steel")
                    } else if i % 5 == 1 {
                        Some("m_gold")
                    } else {
                        None
                    },
                    if i % 4 == 0 {
                        Some("Blue")
                    } else if i % 4 == 1 {
                        Some("Purple")
                    } else {
                        None
                    },
                    i % 9 == 0,
                );
                c.forced_selection = i == 0;
                c
            })
            .collect();
        mask.phase = PhaseKind::SelectingHand;
        mask.can_discard = true;
        mask.forced_hand_indices = vec![0];
        mask.hand_size = 12;

        let mut scratch = DiscardScratch::default();
        let mut got = Vec::new();
        extract_discard_subsets_with_scratch(&snap, &mask, &mut scratch, &mut got);

        // Reference: enumerate all optional subsets, full sort, mandatory len1/5 filter, top 256.
        let meta = HandDiscardMeta::from_hand(&snap.hand);
        let mut entries: Vec<DiscardSubsetEntry> = Vec::new();
        let optional: Vec<usize> = (1..12).collect();
        let mut comb = [0usize; 4];
        // extra = 0 (only forced card)
        let (feats, key) = meta.features_for_mask(1, 1);
        entries.push(DiscardSubsetEntry {
            mask: 1,
            key,
            len: 1,
            feats,
        });
        for extra in 1..=4usize {
            for (idx, slot) in comb[..extra].iter_mut().enumerate() {
                *slot = idx;
            }
            loop {
                let mut smask = 1u16;
                for &c in &comb[..extra] {
                    smask |= 1u16 << optional[c];
                }
                let len = 1 + extra;
                let (feats, key) = meta.features_for_mask(smask, len);
                entries.push(DiscardSubsetEntry {
                    mask: smask,
                    key,
                    len: len as u8,
                    feats,
                });
                let mut i = extra;
                while i > 0 && comb[i - 1] == i - 1 + optional.len() - extra {
                    i -= 1;
                }
                if i == 0 {
                    break;
                }
                comb[i - 1] += 1;
                for j in i..extra {
                    comb[j] = comb[j - 1] + 1;
                }
            }
        }
        entries.sort_by(discard_subset_cmp);
        let expected: Vec<DiscardSubset> = entries
            .iter()
            .filter(|e| e.len == 1 || e.len == 5)
            .take(SUBSET_MAX)
            .map(|e| DiscardSubset {
                mask: e.mask,
                feats: e.feats,
            })
            .collect();
        assert_eq!(got.len(), expected.len());
        assert_eq!(got.len(), SUBSET_MAX);
        for (a, b) in got.iter().zip(expected.iter()) {
            assert_eq!(a.mask, b.mask);
            for (x, y) in a.feats.iter().zip(b.feats.iter()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
        }
    }
}
