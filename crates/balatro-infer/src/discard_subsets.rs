//! Pure-physics Discard subset enumeration and 10-dim feature extraction.

use balatro_core::{ActionMask, PhaseKind, StateSnapshot};
use balatro_solver::{SUBSET_FEAT_DIM, SUBSET_MAX};

use crate::heuristic::rank_num;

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
    if ranks.is_empty() {
        return 0;
    }
    let hi_min = *ranks.iter().min().unwrap();
    let hi_max = *ranks.iter().max().unwrap();
    let hi_span = hi_max - hi_min;
    if ranks.contains(&14) {
        for r in ranks.iter_mut() {
            if *r == 14 {
                *r = 1;
            }
        }
        let lo_min = *ranks.iter().min().unwrap();
        let lo_max = *ranks.iter().max().unwrap();
        hi_span.min(lo_max - lo_min)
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

struct HandDiscardMeta {
    n: usize,
    steel_mask: u16,
    gold_mask: u16,
    blue_mask: u16,
    purple_mask: u16,
    ranks: [u8; 16],
    suits: [u8; 16],
}

impl HandDiscardMeta {
    fn from_hand(hand: &[balatro_core::CardView]) -> Self {
        let mut meta = Self {
            n: hand.len(),
            steel_mask: 0,
            gold_mask: 0,
            blue_mask: 0,
            purple_mask: 0,
            ranks: [0; 16],
            suits: [0; 16],
        };
        for (i, card) in hand.iter().take(16).enumerate() {
            let bit = 1u16 << i;
            if !card.debuffed {
                match card.enhancement.as_deref() {
                    Some("m_steel") => meta.steel_mask |= bit,
                    Some("m_gold") => meta.gold_mask |= bit,
                    _ => {}
                }
                match card.seal.as_deref() {
                    Some("Blue") => meta.blue_mask |= bit,
                    Some("Purple") => meta.purple_mask |= bit,
                    _ => {}
                }
            }
            if let Some(r) = rank_num(card.rank.as_deref()) {
                meta.ranks[i] = r;
            }
            meta.suits[i] = suit_id(card);
        }
        meta
    }

    #[inline]
    fn features_for_mask(&self, smask: u16, num_discarded: usize) -> ([f32; SUBSET_FEAT_DIM], u16) {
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
        for i in 0..self.n {
            if (smask & (1u16 << i)) != 0 {
                continue;
            }
            kept_size += 1;
            let r = self.ranks[i];
            if r != 0 {
                has_rank = true;
                if r > kept_max_rank {
                    kept_max_rank = r;
                }
                if r < hi_min {
                    hi_min = r;
                }
                if r > hi_max {
                    hi_max = r;
                }
                if r == 14 {
                    has_ace = true;
                    if 1 < lo_min {
                        lo_min = 1;
                    }
                    if 1 > lo_max {
                        lo_max = 1;
                    }
                } else {
                    if r < lo_min {
                        lo_min = r;
                    }
                    if r > lo_max {
                        lo_max = r;
                    }
                }
            }
            let s = self.suits[i];
            if s > kept_max_suit {
                kept_max_suit = s;
            }
        }
        let span = if !has_rank {
            0u8
        } else if has_ace {
            (hi_max - hi_min).min(lo_max - lo_min)
        } else {
            hi_max - hi_min
        };
        let key = u16::from(kept_max_rank) + u16::from(kept_max_suit);
        let kept_steel = (self.steel_mask & held).count_ones();
        let kept_blue = (self.blue_mask & held).count_ones();
        let kept_gold = (self.gold_mask & held).count_ones();
        let disc_purple = (self.purple_mask & smask).count_ones();
        let feats = [
            num_discarded as f32 / 5.0,
            kept_size as f32 / 12.0,
            kept_max_suit as f32 / 5.0,
            kept_max_rank as f32 / 5.0,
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
    entries.sort_by(|a, b| {
        b.key
            .cmp(&a.key)
            .then_with(|| b.len.cmp(&a.len))
            .then_with(|| a.mask.cmp(&b.mask))
    });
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
