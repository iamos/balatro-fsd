//! Public-state-only hydration: project a run to jackdaw's public `PlayerView`, rebuild a
//! determinized [`Game`] from that view with a fresh seed, and keep a lightweight multi-ante
//! snapshot ring.
//!
//! The public view is the only state kept by [`PublicSnapshot`] and
//! [`PublicSnapshotRing`]. Restoring with a new seed reconstructs hidden state (RNG streams,
//! unrevealed draw order, face-down card identities, future shop/voucher rolls) from the public
//! view and that seed; no raw [`Game`] clone, RNG state, or hidden card order is stored.

use std::collections::VecDeque;
use std::fmt;

use jackdaw_core::area::AreaId;
use jackdaw_core::game::Game;
use jackdaw_core::rebuild::{RebuildError, from_player_view, same_view};
use jackdaw_core::rng::Rng;
use jackdaw_core::state::Phase;
use serde_json::Value;

use crate::sanitize_game_sort_ids;
use crate::schema::PhaseKind;

/// Default caller key used for card view ids in internal public snapshots. Callers exposing a
/// view outside the process can supply their own secret key to [`public_player_view`] or
/// [`PublicSnapshot::capture`].
pub const DEFAULT_VIEW_KEY: u64 = 0x5055_424c_4943_5657;

/// Error returned when a public view cannot be validated or rebuilt into a game.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublicReseedError(pub String);

impl fmt::Display for PublicReseedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "public reseed: {}", self.0)
    }
}

impl std::error::Error for PublicReseedError {}

impl From<RebuildError> for PublicReseedError {
    fn from(value: RebuildError) -> Self {
        Self(value.0)
    }
}

/// Result alias for public-state hydration helpers.
pub type PublicReseedResult<T> = Result<T, PublicReseedError>;

/// Project `game` to jackdaw's public `jackdaw.player_view/1` document using `key`.
pub fn public_player_view(game: &Game, key: u64) -> Value {
    jackdaw_core::player_view::player_view(game, key)
}

/// Rebuild a determinized game from a public view with `new_seed` as its fresh RNG seed.
/// Hidden state is resampled from the view and `new_seed`; every public field is preserved.
pub fn restore_game_from_public_view(view: &Value, new_seed: &str) -> PublicReseedResult<Game> {
    let mut game = from_player_view(view, None, Some(new_seed))?.game;
    sanitize_game_sort_ids(&mut game);
    Ok(game)
}

/// Reset a restored game's RNG to a fresh stream keyed by `new_seed` and re-shuffle only the
/// hidden remaining draw pile (`AreaId::Deck`). Visible areas and every public field stay as
/// rebuilt from the public view. This mirrors the FDR snapshot-restore finalization while
/// keeping the helper in the public-reseed module for standalone rollout tasks.
fn finalize_rollout_restored_game(game: &mut Game, new_seed: &str) {
    game.gs.rng = Rng::new(new_seed);
    game.gs
        .areas
        .shuffle(AreaId::Deck, &mut game.gs.rng, "shuffle");
    sanitize_game_sort_ids(game);
}

/// Rebuild a determinized rollout game from a public view under `new_seed`, then reset the RNG
/// stream and reshuffle only the hidden remaining draw pile. Public state is preserved exactly;
/// hidden draw order / face-down identities / future rolls are resampled from the public view
/// and `new_seed`.
pub fn restore_rollout_game_from_public_view(
    view: &Value,
    new_seed: &str,
) -> PublicReseedResult<Game> {
    let mut game = restore_game_from_public_view(view, new_seed)?;
    finalize_rollout_restored_game(&mut game, new_seed);
    Ok(game)
}

/// Replace `game` in place with a determinized rebuild of its public view under `new_seed`.
/// Sort ids of the replaced game are never reused as hidden state; the next sort id is kept
/// strictly above the previous game's maximum so in-place callers cannot collide with it.
pub fn reseed_game_from_public_view(game: &mut Game, new_seed: &str) -> PublicReseedResult<()> {
    let previous_max_sort_id = max_sort_id(game);
    let view = public_player_view(game, DEFAULT_VIEW_KEY);
    let mut restored = restore_game_from_public_view(&view, new_seed)?;
    if let Some(max_id) = previous_max_sort_id
        && restored.gs.sim.next_sort_id <= max_id
    {
        restored.gs.sim.next_sort_id = max_id.saturating_add(1);
    }
    sanitize_game_sort_ids(&mut restored);
    *game = restored;
    Ok(())
}

/// Lightweight public snapshot: the `PlayerView` document plus public ante/round/phase metadata.
/// Contains no hidden game state.
#[derive(Clone, Debug, PartialEq)]
pub struct PublicSnapshot {
    view: Value,
    ante: u32,
    round: u32,
    phase: PhaseKind,
}

impl PublicSnapshot {
    /// Capture the current public state of `game` using `key` for view card ids.
    pub fn capture(game: &Game, key: u64) -> Self {
        let view = public_player_view(game, key);
        Self {
            view,
            ante: float_to_u32(game.gs.round_resets.ante),
            round: float_to_u32(game.gs.round),
            phase: phase_kind(game.gs.phase),
        }
    }

    /// Capture the current public state using [`DEFAULT_VIEW_KEY`].
    pub fn capture_default(game: &Game) -> Self {
        Self::capture(game, DEFAULT_VIEW_KEY)
    }

    /// Build a snapshot from an existing `jackdaw.player_view/1` document, validating its
    /// format and extracting the public ante/round/phase metadata.
    pub fn from_view(view: Value) -> PublicReseedResult<Self> {
        let format = view.get("format").and_then(Value::as_str).ok_or_else(|| {
            PublicReseedError("view is missing a string \"format\" field".to_owned())
        })?;
        if format != jackdaw_core::player_view::FORMAT {
            return Err(PublicReseedError(format!(
                "view format {format:?} is not {:?}",
                jackdaw_core::player_view::FORMAT
            )));
        }
        let phase_name = view.get("phase").and_then(Value::as_str).ok_or_else(|| {
            PublicReseedError("view is missing a string \"phase\" field".to_owned())
        })?;
        let phase = phase_from_name(phase_name)
            .ok_or_else(|| PublicReseedError(format!("view has unknown phase {phase_name:?}")))?;
        let game = view
            .get("game")
            .and_then(Value::as_object)
            .ok_or_else(|| PublicReseedError("view is missing a \"game\" object".to_owned()))?;
        let number = |key: &str| -> PublicReseedResult<u32> {
            let value = game.get(key).and_then(Value::as_f64).ok_or_else(|| {
                PublicReseedError(format!("view.game is missing numeric {key:?}"))
            })?;
            Ok(float_to_u32(value))
        };
        Ok(Self {
            ante: number("ante")?,
            round: number("round")?,
            phase,
            view,
        })
    }

    /// The stored public view document.
    pub fn view(&self) -> &Value {
        &self.view
    }

    /// Serialized public view document (for PyO3 / cross-process snapshot transport).
    pub fn view_json(&self) -> PublicReseedResult<String> {
        serde_json::to_string(&self.view).map_err(|err| PublicReseedError(err.to_string()))
    }

    /// Consume the snapshot and return its public view document.
    pub fn into_view(self) -> Value {
        self.view
    }

    /// Ante recorded at capture time.
    pub fn ante(&self) -> u32 {
        self.ante
    }

    /// Round recorded at capture time.
    pub fn round(&self) -> u32 {
        self.round
    }

    /// Phase recorded at capture time.
    pub fn phase(&self) -> PhaseKind {
        self.phase
    }

    /// Determinized restore from this public snapshot under a new episode seed.
    pub fn restore(&self, new_seed: &str) -> PublicReseedResult<Game> {
        restore_game_from_public_view(&self.view, new_seed)
    }

    /// Determinized restore for closed-loop rollout worlds: public-view rebuild plus fresh RNG
    /// stream reset and hidden draw-pile reshuffle keyed by `new_seed`.
    pub fn restore_for_rollout(&self, new_seed: &str) -> PublicReseedResult<Game> {
        restore_rollout_game_from_public_view(&self.view, new_seed)
    }

    /// Replace `game` with a determinized restore from this snapshot.
    pub fn restore_into(&self, game: &mut Game, new_seed: &str) -> PublicReseedResult<()> {
        *game = self.restore(new_seed)?;
        Ok(())
    }

    /// Whether `game`'s public view under `key` shows the same state as this snapshot (card ids
    /// aside).
    pub fn matches_game(&self, game: &Game, key: u64) -> bool {
        same_view(&self.view, &public_player_view(game, key))
    }
}

/// Default recent-ante capacity for [`RecentAnteRing`].
pub const DEFAULT_RECENT_ANTE_CAPACITY: usize = 3;

/// Fixed-capacity ring of public snapshots (most recent kept). It stores only [`PublicSnapshot`]
/// values: no game clones, RNG state, or hidden card order. Construction is opt-in and
/// allocation-free until the first snapshot is pushed.
///
/// For multi-Ante rewind buffers use [`PublicSnapshotRing::record_ante_if_changed`] (or
/// [`RecentAnteRing`]): repeated rounds/branch points within the same Ante do not push, so
/// `[ante-2, ante-1, ante]` snapshots are retained until the Ante actually changes. Raw
/// [`PublicSnapshotRing::push`] / [`PublicSnapshotRing::capture_and_push`] are FIFO pushes for
/// explicit branch points and can evict older Ante entries if called repeatedly in one Ante.
/// [`PublicSnapshotRing::clear`] is the explicit new-episode reset path that drops every
/// prior-run snapshot so stale state cannot survive into the next episode.
#[derive(Clone, Debug)]
pub struct PublicSnapshotRing<const N: usize> {
    entries: VecDeque<PublicSnapshot>,
    evicted: u64,
}

impl<const N: usize> Default for PublicSnapshotRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> PublicSnapshotRing<N> {
    /// Create an empty ring with capacity `N`. Does not allocate.
    pub fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            evicted: 0,
        }
    }

    /// Configured capacity `N`.
    pub fn capacity(&self) -> usize {
        N
    }

    /// Number of snapshots currently stored.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no snapshots are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total snapshots evicted (oldest-first) because the ring was full, plus pushes to a
    /// zero-capacity ring.
    pub fn evicted(&self) -> u64 {
        self.evicted
    }

    /// Oldest stored snapshot.
    pub fn oldest(&self) -> Option<&PublicSnapshot> {
        self.entries.front()
    }

    /// Most recently stored snapshot.
    pub fn newest(&self) -> Option<&PublicSnapshot> {
        self.entries.back()
    }

    /// Snapshot at `index` in oldest-to-newest insertion order.
    pub fn get(&self, index: usize) -> Option<&PublicSnapshot> {
        self.entries.get(index)
    }

    /// Iterate snapshots oldest-to-newest.
    pub fn iter(&self) -> impl Iterator<Item = &PublicSnapshot> {
        self.entries.iter()
    }

    /// Push `snapshot`, evicting the oldest entry when at capacity. A zero-capacity ring stores
    /// nothing and records the eviction.
    pub fn push(&mut self, snapshot: PublicSnapshot) {
        if N == 0 {
            self.evicted = self.evicted.saturating_add(1);
            return;
        }
        while self.entries.len() >= N {
            self.entries.pop_front();
            self.evicted = self.evicted.saturating_add(1);
        }
        self.entries.push_back(snapshot);
    }

    /// Capture `game`'s public snapshot under `key` and push it into the ring. This is a raw
    /// FIFO push: repeated calls within the same Ante each take a slot and may evict older
    /// Ante entries. Use [`Self::record_ante_if_changed`] for one snapshot per Ante.
    pub fn capture_and_push(&mut self, game: &Game, key: u64) -> Option<&PublicSnapshot> {
        if N == 0 {
            self.evicted = self.evicted.saturating_add(1);
            return None;
        }
        self.push(PublicSnapshot::capture(game, key));
        self.entries.back()
    }

    /// Capture and push only when the ring is empty or `game`'s public ante differs from the
    /// newest stored snapshot, for recording ante transitions. Repeated rounds/branch points
    /// within the same Ante return `None` and do not evict older Ante snapshots.
    pub fn record_ante_if_changed(&mut self, game: &Game, key: u64) -> Option<&PublicSnapshot> {
        let ante = float_to_u32(game.gs.round_resets.ante);
        if self.entries.back().is_some_and(|entry| entry.ante == ante) {
            return None;
        }
        self.capture_and_push(game, key)
    }

    /// Remove every stored snapshot. Call this on new-episode reset so snapshots from a prior
    /// run cannot remain in the ring. The eviction counter is preserved.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Restore the snapshot at `index` under `new_seed`.
    pub fn restore(&self, index: usize, new_seed: &str) -> PublicReseedResult<Game> {
        self.entries
            .get(index)
            .ok_or_else(|| {
                PublicReseedError(format!(
                    "snapshot index {index} out of range for ring length {}",
                    self.entries.len()
                ))
            })?
            .restore(new_seed)
    }

    /// Restore the newest snapshot under `new_seed`, if any.
    pub fn restore_newest(&self, new_seed: &str) -> Option<PublicReseedResult<Game>> {
        self.entries
            .back()
            .map(|snapshot| snapshot.restore(new_seed))
    }
}

/// Ring keeping the most recent three Ante public snapshots.
pub type RecentAnteRing = PublicSnapshotRing<DEFAULT_RECENT_ANTE_CAPACITY>;

fn float_to_u32(value: f64) -> u32 {
    if value.is_finite() && value > 0.0 {
        value.round().min(f64::from(u32::MAX)) as u32
    } else {
        0
    }
}

fn phase_kind(phase: Phase) -> PhaseKind {
    match phase {
        Phase::BlindSelect => PhaseKind::BlindSelect,
        Phase::SelectingHand => PhaseKind::SelectingHand,
        Phase::RoundEval => PhaseKind::RoundEval,
        Phase::Shop => PhaseKind::Shop,
        Phase::PackOpening => PhaseKind::PackOpening,
        Phase::GameOver => PhaseKind::GameOver,
    }
}

fn phase_from_name(name: &str) -> Option<PhaseKind> {
    Some(match name {
        "blind_select" => PhaseKind::BlindSelect,
        "selecting_hand" => PhaseKind::SelectingHand,
        "round_eval" => PhaseKind::RoundEval,
        "shop" => PhaseKind::Shop,
        "pack_opening" => PhaseKind::PackOpening,
        "game_over" => PhaseKind::GameOver,
        _ => return None,
    })
}

fn max_sort_id(game: &Game) -> Option<u32> {
    let mut max_id = None;
    for area in jackdaw_core::area::AreaId::ALL {
        for card in game.gs.areas.get(area).iter() {
            max_id = Some(max_id.map_or(card.sort_id, |current: u32| current.max(card.sort_id)));
        }
    }
    for card in &game.gs.sim.pending_deck_bottom {
        max_id = Some(max_id.map_or(card.sort_id, |current: u32| current.max(card.sort_id)));
    }
    max_id
}
