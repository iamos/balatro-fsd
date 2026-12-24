//! Hand and joker order optimization routines (pure physics).

use jackdaw_core::action::Action;
use jackdaw_core::card::{Card, EditionKind, Facing, Seal};
use jackdaw_core::game::Game;
use jackdaw_core::state::Phase;

use crate::combat::{OrderEvalTuple, sanitized_public_game};
use crate::types::{HandOrderOptimization, SolverScratch};

/// Bit-packed public card order key (30 bits total; 0 heap allocs, compact seen_buf):
///   bit 0:      debuff
///   bits 1..4:  seal (0..=4)
///   bits 4..7:  edition (0..=4)
///   bits 7..23: center.0 (u16)
///   bits 23..26: suit (0..=3, 4 = None)
///   bits 26..31: rank (0..=15, 16 = None)
type CardOrderKey = u64;

#[inline]
pub(crate) fn card_order_key(card: &Card) -> CardOrderKey {
    let (rank, suit) = match card.base {
        Some(b) => (u64::from(b.value as u8), u64::from(b.suit as u8)),
        None => (16u64, 4u64),
    };
    let edition = card.edition.map_or(0u64, |e| match e.kind {
        EditionKind::Foil => 1,
        EditionKind::Holo => 2,
        EditionKind::Polychrome => 3,
        EditionKind::Negative => 4,
    });
    let seal = card.seal.map_or(0u64, |s| match s {
        Seal::Gold => 1,
        Seal::Red => 2,
        Seal::Blue => 3,
        Seal::Purple => 4,
    });
    u64::from(card.debuff)
        | (seal << 1)
        | (edition << 4)
        | (u64::from(card.center.0) << 7)
        | (suit << 23)
        | (rank << 26)
}

pub(crate) fn next_permutation(a: &mut [usize]) -> bool {
    if a.len() < 2 {
        return false;
    }
    let mut i = a.len() - 1;
    while i > 0 && a[i - 1] >= a[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = a.len() - 1;
    while a[j] <= a[i - 1] {
        j -= 1;
    }
    a.swap(i - 1, j);
    a[i..].reverse();
    true
}

/// Adjacent swap sequence (`SwapRight(i)` swaps positions `i` and `i+1`) that turns the
/// identity order into `target` (where `target[pos]` is the original index at `pos`).
pub(crate) fn swap_right_sequence_to_target_into(target: &[usize], swaps: &mut Vec<usize>) {
    swaps.clear();
    let len = target.len();
    if len <= 16 {
        let mut arr = [0usize; 16];
        for (i, slot) in arr[..len].iter_mut().enumerate() {
            *slot = i;
        }
        let slice = &mut arr[..len];
        for pos in 0..len {
            if slice[pos] == target[pos] {
                continue;
            }
            let mut j = pos + 1;
            while j < len && slice[j] != target[pos] {
                j += 1;
            }
            if j >= len {
                break;
            }
            while j > pos {
                slice.swap(j - 1, j);
                swaps.push(j - 1);
                j -= 1;
            }
        }
    } else {
        let mut arr: Vec<usize> = (0..len).collect();
        for pos in 0..len {
            if arr[pos] == target[pos] {
                continue;
            }
            let mut j = pos + 1;
            while j < arr.len() && arr[j] != target[pos] {
                j += 1;
            }
            if j >= arr.len() {
                break;
            }
            while j > pos {
                arr.swap(j - 1, j);
                swaps.push(j - 1);
                j -= 1;
            }
        }
    }
}

pub(crate) fn swap_right_sequence_to_target(target: &[usize]) -> Vec<usize> {
    let mut swaps = Vec::new();
    swap_right_sequence_to_target_into(target, &mut swaps);
    swaps
}

pub(crate) fn unpinned_blocks(pinned: &[bool]) -> Vec<(usize, usize)> {
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < pinned.len() {
        if pinned[i] {
            i += 1;
            continue;
        }
        let s = i;
        while i < pinned.len() && !pinned[i] {
            i += 1;
        }
        blocks.push((s, i));
    }
    blocks
}

pub(crate) fn apply_order_swaps_in_place(
    game: &mut Game,
    joker_swaps: &[usize],
    hand_swaps: &[usize],
) -> bool {
    for &idx in joker_swaps {
        if game.step_in_place(&Action::SwapJokersRight(idx)).is_err() {
            return false;
        }
    }
    for &idx in hand_swaps {
        if game.step_in_place(&Action::SwapHandRight(idx)).is_err() {
            return false;
        }
    }
    true
}

pub(crate) fn evaluate_ordered_play(
    base: &Game,
    work: &mut Option<Game>,
    play_buf: &mut Vec<usize>,
    joker_swaps: &[usize],
    hand_swaps: &[usize],
    indices_sorted: &[usize],
) -> Option<(f64, &'static str, f64, f64)> {
    let w = work.get_or_insert_with(|| base.clone());
    w.clone_from(base);
    if !apply_order_swaps_in_place(w, joker_swaps, hand_swaps) {
        return None;
    }
    play_buf.clear();
    play_buf.extend_from_slice(indices_sorted);
    let action = Action::PlayHand(std::mem::take(play_buf));
    let step_res = w.step_in_place(&action);
    if let Action::PlayHand(v) = action {
        *play_buf = v;
    }
    step_res.ok()?;
    let last = w.gs.sim.last_score?;
    if last.debuffed {
        Some((0.0, last.hand_type.name(), 0.0, 0.0))
    } else {
        Some((
            last.total,
            last.hand_type.name(),
            last.chips.max(0.0),
            last.mult.max(0.0),
        ))
    }
}

type OrderNeighbor = (Vec<usize>, Vec<usize>, f64, &'static str, f64, f64);

#[allow(clippy::too_many_arguments)]
pub(crate) fn search_joker_order(
    game: &Game,
    indices_sorted: &[usize],
    base_score: f64,
    base_hand_type: &'static str,
    base_chips: f64,
    base_mult: f64,
    work: &mut Option<Game>,
    play_buf: &mut Vec<usize>,
    fast_order: bool,
) -> (Vec<usize>, f64, &'static str, f64, f64) {
    let jokers = game.gs.areas.jokers();
    let n = jokers.len();
    if n < 2 {
        return (
            Vec::new(),
            base_score,
            base_hand_type,
            base_chips,
            base_mult,
        );
    }
    // Respect face-down jokers (e.g. Amber Acorn): their identities are hidden, so do not
    // reorder them based on hidden information.
    if jokers.iter().any(|c| c.facing != Facing::Front) {
        return (
            Vec::new(),
            base_score,
            base_hand_type,
            base_chips,
            base_mult,
        );
    }
    let mut pinned_buf = [false; 16];
    let pinned_vec: Vec<bool>;
    let pinned: &[bool] = if n <= 16 {
        for (i, c) in jokers.iter().enumerate() {
            pinned_buf[i] = c.pinned;
        }
        &pinned_buf[..n]
    } else {
        pinned_vec = jokers.iter().map(|c| c.pinned).collect();
        &pinned_vec
    };
    let blocks = unpinned_blocks(pinned);
    if blocks.iter().all(|&(s, e)| e - s < 2) {
        return (
            Vec::new(),
            base_score,
            base_hand_type,
            base_chips,
            base_mult,
        );
    }
    let mut best_swaps = Vec::new();
    let mut best_score = base_score;
    let mut best_hand_type = base_hand_type;
    let mut best_chips = base_chips;
    let mut best_mult = base_mult;

    if n <= 5 && !fast_order {
        // Exhaustive reachable permutations respecting pinned jokers (blockwise),
        // iterated on the stack in exact lexicographic product order with zero target Vec allocs.
        let mut target = [0usize; 5];
        for (i, slot) in target[..n].iter_mut().enumerate() {
            *slot = i;
        }
        let mut tmp_swaps = Vec::new();
        let mut eval_target = |tgt: &[usize]| {
            if tgt.iter().enumerate().all(|(i, &v)| i == v) {
                return;
            }
            swap_right_sequence_to_target_into(tgt, &mut tmp_swaps);
            if tmp_swaps
                .iter()
                .any(|&i| i + 1 >= n || pinned[i] || pinned[i + 1])
            {
                return;
            }
            if let Some((score, ht, chips, mult)) =
                evaluate_ordered_play(game, work, play_buf, &tmp_swaps, &[], indices_sorted)
                && score > best_score
            {
                best_score = score;
                best_hand_type = ht;
                best_chips = chips;
                best_mult = mult;
                best_swaps.clear();
                best_swaps.extend_from_slice(&tmp_swaps);
            }
        };
        #[allow(clippy::too_many_arguments)]
        fn visit_blocks(
            blocks: &[(usize, usize)],
            bi: usize,
            n: usize,
            target: &mut [usize; 5],
            visit: &mut impl FnMut(&[usize]),
        ) {
            if bi >= blocks.len() {
                visit(&target[..n]);
                return;
            }
            let (s, e) = blocks[bi];
            let len = e - s;
            if len < 2 {
                visit_blocks(blocks, bi + 1, n, target, visit);
                return;
            }
            let mut vals = [0usize; 5];
            for (k, v) in vals[..len].iter_mut().enumerate() {
                *v = s + k;
            }
            loop {
                target[s..(len + s)].copy_from_slice(&vals[..len]);
                visit_blocks(blocks, bi + 1, n, target, visit);
                if !next_permutation(&mut vals[..len]) {
                    break;
                }
            }
            for k in 0..len {
                target[s + k] = s + k;
            }
        }
        visit_blocks(&blocks, 0, n, &mut target, &mut eval_target);
    } else {
        // Hill-climbing with adjacent and pair swaps until convergence.
        let mut current: Vec<usize> = (0..n).collect();
        let mut current_score = base_score;
        let mut current_ht = base_hand_type;
        let mut current_swaps = Vec::new();
        let mut current_chips = base_chips;
        let mut current_mult = base_mult;
        loop {
            let mut best_neighbor: Option<OrderNeighbor> = None;
            for &(s, e) in &blocks {
                if e - s < 2 {
                    continue;
                }
                for i in s..e {
                    for j in (i + 1)..e {
                        let mut cand = current.clone();
                        cand.swap(i, j);
                        let swaps = swap_right_sequence_to_target(&cand);
                        if swaps
                            .iter()
                            .any(|&idx| idx + 1 >= n || pinned[idx] || pinned[idx + 1])
                        {
                            continue;
                        }
                        if let Some((score, ht, chips, mult)) =
                            evaluate_ordered_play(game, work, play_buf, &swaps, &[], indices_sorted)
                            && score > current_score
                        {
                            let replace = match &best_neighbor {
                                None => true,
                                Some((_, _, best_s, _, _, _)) => score > *best_s,
                            };
                            if replace {
                                best_neighbor = Some((cand, swaps, score, ht, chips, mult));
                            }
                        }
                    }
                }
            }
            match best_neighbor {
                Some((cand, swaps, score, ht, chips, mult)) => {
                    current = cand;
                    current_swaps = swaps;
                    current_score = score;
                    current_ht = ht;
                    current_chips = chips;
                    current_mult = mult;
                }
                None => break,
            }
        }
        best_swaps = current_swaps;
        best_score = current_score;
        best_hand_type = current_ht;
        best_chips = current_chips;
        best_mult = current_mult;
    }
    (
        best_swaps,
        best_score,
        best_hand_type,
        best_chips,
        best_mult,
    )
}

fn hand_swap_sequence_selected_into(
    hand_len: usize,
    selected_sorted: &[usize],
    perm: &[usize],
    swaps_out: &mut Vec<usize>,
) {
    if hand_len <= 16 {
        let mut target = [0usize; 16];
        for (i, slot) in target[..hand_len].iter_mut().enumerate() {
            *slot = i;
        }
        for (slot, &p) in selected_sorted.iter().zip(perm.iter()) {
            if *slot < hand_len && p < selected_sorted.len() {
                target[*slot] = selected_sorted[p];
            }
        }
        swap_right_sequence_to_target_into(&target[..hand_len], swaps_out);
    } else {
        let mut target: Vec<usize> = (0..hand_len).collect();
        for (slot, &p) in selected_sorted.iter().zip(perm.iter()) {
            if *slot < hand_len && p < selected_sorted.len() {
                target[*slot] = selected_sorted[p];
            }
        }
        swap_right_sequence_to_target_into(&target, swaps_out);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn search_card_order(
    base_after_joker: &Game,
    indices_sorted: &[usize],
    base_score: f64,
    base_hand_type: &'static str,
    base_chips: f64,
    base_mult: f64,
    work: &mut Option<Game>,
    play_buf: &mut Vec<usize>,
    fast_order: bool,
) -> (Vec<usize>, f64, &'static str, f64, f64) {
    let m = indices_sorted.len();
    if !(2..=5).contains(&m) {
        return (
            Vec::new(),
            base_score,
            base_hand_type,
            base_chips,
            base_mult,
        );
    }
    let hand = base_after_joker.gs.areas.hand();
    let hand_len = hand.len();
    if indices_sorted.iter().any(|&i| i >= hand_len) {
        return (
            Vec::new(),
            base_score,
            base_hand_type,
            base_chips,
            base_mult,
        );
    }
    // Face-down cards carry hidden identity; keep their original order.
    if indices_sorted
        .iter()
        .any(|&i| hand[i].facing != Facing::Front)
    {
        return (
            Vec::new(),
            base_score,
            base_hand_type,
            base_chips,
            base_mult,
        );
    }
    let mut keys: [CardOrderKey; 5] = [0u64; 5];
    for (k, &i) in indices_sorted.iter().enumerate() {
        keys[k] = card_order_key(&hand[i]);
    }
    let mut seen_buf: [[CardOrderKey; 5]; 128] = [[0u64; 5]; 128];
    let mut seen_len: usize = 0;
    let mut seen_insert = |seq: [CardOrderKey; 5]| -> bool {
        if seen_buf[..seen_len].contains(&seq) {
            return false;
        }
        if seen_len < seen_buf.len() {
            seen_buf[seen_len] = seq;
            seen_len += 1;
        }
        true
    };
    let mut best_swaps = Vec::new();
    let mut tmp_swaps = Vec::new();
    let mut best_score = base_score;
    let mut best_ht = base_hand_type;
    let mut best_chips = base_chips;
    let mut best_mult = base_mult;
    let fill_key_seq = |perm: &[usize], keys: &[CardOrderKey; 5]| -> [CardOrderKey; 5] {
        let mut seq: [CardOrderKey; 5] = [0u64; 5];
        for (k, &p) in perm.iter().enumerate() {
            seq[k] = keys[p];
        }
        seq
    };
    if fast_order && m >= 4 {
        // Probe-only hill-climbing card order search (fewer evaluations than m! per hand).
        let mut current = [0usize; 5];
        for (k, slot) in current[..m].iter_mut().enumerate() {
            *slot = k;
        }
        seen_insert(fill_key_seq(&current[..m], &keys));
        loop {
            let mut step_best: Option<OrderEvalTuple> = None;
            for i in 0..m {
                for j in (i + 1)..m {
                    let mut cand = current;
                    cand.swap(i, j);
                    let key_seq = fill_key_seq(&cand[..m], &keys);
                    if !seen_insert(key_seq) {
                        continue;
                    }
                    hand_swap_sequence_selected_into(
                        hand_len,
                        indices_sorted,
                        &cand[..m],
                        &mut tmp_swaps,
                    );
                    if tmp_swaps.is_empty() {
                        continue;
                    }
                    if let Some((score, ht, chips, mult)) = evaluate_ordered_play(
                        base_after_joker,
                        work,
                        play_buf,
                        &[],
                        &tmp_swaps,
                        indices_sorted,
                    ) && score > best_score
                    {
                        let replace = match &step_best {
                            None => true,
                            Some((_, _, s, _, _, _)) => score > *s,
                        };
                        if replace {
                            step_best = Some((cand, tmp_swaps.clone(), score, ht, chips, mult));
                        }
                    }
                }
            }
            match step_best {
                Some((cand, swaps, score, ht, chips, mult)) => {
                    current = cand;
                    best_swaps = swaps;
                    best_score = score;
                    best_ht = ht;
                    best_chips = chips;
                    best_mult = mult;
                }
                None => break,
            }
        }
        return (best_swaps, best_score, best_ht, best_chips, best_mult);
    }
    let mut perm = [0usize; 5];
    for (k, slot) in perm[..m].iter_mut().enumerate() {
        *slot = k;
    }
    loop {
        let key_seq = fill_key_seq(&perm[..m], &keys);
        if seen_insert(key_seq) {
            hand_swap_sequence_selected_into(hand_len, indices_sorted, &perm[..m], &mut tmp_swaps);
            if !tmp_swaps.is_empty()
                && let Some((score, ht, chips, mult)) = evaluate_ordered_play(
                    base_after_joker,
                    work,
                    play_buf,
                    &[],
                    &tmp_swaps,
                    indices_sorted,
                )
                && score > best_score
            {
                best_score = score;
                best_ht = ht;
                best_chips = chips;
                best_mult = mult;
                best_swaps.clear();
                best_swaps.extend_from_slice(&tmp_swaps);
            }
        }
        if !next_permutation(&mut perm[..m]) {
            break;
        }
    }
    (best_swaps, best_score, best_ht, best_chips, best_mult)
}

pub(crate) fn optimize_hand_order_internal(
    game: &Game,
    hand_indices: &[usize],
    buf: &mut SolverScratch,
    fast_order: bool,
) -> Option<HandOrderOptimization> {
    if game.gs.phase != Phase::SelectingHand || hand_indices.is_empty() {
        return None;
    }
    let sanitized = sanitized_public_game(game);
    let game = sanitized.as_ref().unwrap_or(game);
    let hand_len = game.gs.areas.hand().len();
    let mut indices: Vec<usize> = hand_indices
        .iter()
        .copied()
        .filter(|&i| i < hand_len)
        .collect();
    indices.sort_unstable();
    indices.dedup();
    if indices.is_empty() {
        return None;
    }
    let (base_score, base_ht, base_chips, base_mult) = evaluate_ordered_play(
        game,
        &mut buf.order_work,
        &mut buf.play_buf,
        &[],
        &[],
        &indices,
    )?;
    let (joker_swaps, joker_score, joker_ht, joker_chips, joker_mult) = search_joker_order(
        game,
        &indices,
        base_score,
        base_ht,
        base_chips,
        base_mult,
        &mut buf.order_work,
        &mut buf.play_buf,
        fast_order,
    );
    let mut joker_ok = true;
    let base_after_joker: &Game = if joker_swaps.is_empty() {
        game
    } else {
        let slot = buf.reordered.get_or_insert_with(|| game.clone());
        slot.clone_from(game);
        for &idx in &joker_swaps {
            if slot.step_in_place(&Action::SwapJokersRight(idx)).is_err() {
                joker_ok = false;
                break;
            }
        }
        slot
    };
    if !joker_ok {
        return Some(HandOrderOptimization {
            base_score,
            optimized_score: base_score,
            base_hand_type: base_ht.to_string(),
            optimized_hand_type: base_ht.to_string(),
            joker_swaps: Vec::new(),
            hand_swaps: Vec::new(),
            joker_reordered: false,
            cards_reordered: false,
            base_chips,
            base_mult,
            optimized_chips: base_chips,
            optimized_mult: base_mult,
        });
    }
    let (hand_swaps, card_score, card_ht, card_chips, card_mult) = search_card_order(
        base_after_joker,
        &indices,
        joker_score,
        joker_ht,
        joker_chips,
        joker_mult,
        &mut buf.order_work,
        &mut buf.play_buf,
        fast_order,
    );
    Some(HandOrderOptimization {
        base_score,
        optimized_score: card_score,
        base_hand_type: base_ht.to_string(),
        optimized_hand_type: card_ht.to_string(),
        joker_reordered: !joker_swaps.is_empty(),
        joker_swaps,
        cards_reordered: !hand_swaps.is_empty(),
        hand_swaps,
        base_chips,
        base_mult,
        optimized_chips: card_chips,
        optimized_mult: card_mult,
    })
}

/// Pure-physics order optimization for one selected hand: exhaustive joker permutations for
/// `<=5` jokers (hill-climbing above) followed by exhaustive played-card permutations
/// (`2..=5` cards, duplicate cards pruned), using legal engine swap actions only.
pub fn optimize_hand_order(game: &Game, hand_indices: &[usize]) -> Option<HandOrderOptimization> {
    let mut buf = SolverScratch::default();
    optimize_hand_order_internal(game, hand_indices, &mut buf, false)
}

/// Zero-allocation variant of [`optimize_hand_order`] using caller-owned scratch.
pub fn optimize_hand_order_with_scratch(
    game: &Game,
    hand_indices: &[usize],
    buf: &mut SolverScratch,
) -> Option<HandOrderOptimization> {
    optimize_hand_order_internal(game, hand_indices, buf, false)
}
