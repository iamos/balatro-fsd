"""Prioritized Level Replay (PLR) training infrastructure for token PPO.

Pure training-time sampling infrastructure: it never changes game physics, public
observations, rewards, or policy architecture. Episodes are scheduled as explicit
``(seed, stake)`` reset tasks consumed by the native vector env reset queue.

Priority score for an episode is:
- ``abs_gae`` (legacy): mean absolute GAE advantage over all transitions.
- ``pvl`` (Positive Value Loss): mean of ``max(GAE, 0.0)`` over all transitions.

v25b hotfix additions:
- ``temperature`` (paper default ``1.0`` -> ``rank ** -1`` score weighting).
- ``stratified``: independent per-stake priority buffers with per-stake warmup;
  replay chooses a target stake from ``stake_mixture`` then samples only within
  that stake's buffer (below warmup falls back to a fresh seed).
- ``max_replays``: a buffered ``(seed, stake)`` entry is evicted and blocked from
  re-entry once it has been replayed ``max_replays`` times.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

DEFAULT_SEED_PREFIX = "TOKEN_TRAIN_V25_PLR_"
V25B_SEED_PREFIX = "TOKEN_TRAIN_V25B_PLR_"
ALLOWED_TRAINING_PREFIXES = (DEFAULT_SEED_PREFIX, V25B_SEED_PREFIX)
FORBIDDEN_SEED_MARKERS = (
    "GOLD_HOLDOUT1",
    "SEALED_HOLDOUT2",
    "DIAG_PROBE_",
    "STAKE_DIAG_",
    "GOLD_BENCH_",
)
SCORE_MODES = ("abs_gae", "pvl")


def validate_training_seed(seed: str, allowed_prefix: str | None = None) -> str:
    """Reject evaluation/sealed seed prefixes and enforce the training namespace."""
    s = str(seed)
    if not s:
        raise ValueError("PLR seed must be non-empty")
    prefixes = (allowed_prefix,) if allowed_prefix else ALLOWED_TRAINING_PREFIXES
    matched = any(
        s.startswith(prefix) and len(s) > len(prefix) for prefix in prefixes
    )
    if not matched:
        raise ValueError(
            f"PLR seed {s!r} must start with an allowed training prefix "
            f"{prefixes!r} and include a non-empty suffix"
        )
    for marker in FORBIDDEN_SEED_MARKERS:
        if marker in s:
            raise ValueError(
                f"PLR seed {s!r} contains forbidden eval/sealed marker {marker!r}"
            )
    return s


@dataclass
class PLRBufferedEpisode:
    seed: str
    stake: int
    score: float
    last_seen: int
    episodes_played: int
    replay_count: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "stake": int(self.stake),
            "score": float(self.score),
            "last_seen": int(self.last_seen),
            "episodes_played": int(self.episodes_played),
            "replay_count": int(self.replay_count),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PLRBufferedEpisode":
        return cls(
            seed=str(data["seed"]),
            stake=int(data["stake"]),
            score=float(data["score"]),
            last_seen=int(data["last_seen"]),
            episodes_played=int(data["episodes_played"]),
            replay_count=int(data.get("replay_count", 0)),
        )


@dataclass
class PLRTask:
    seed: str
    stake: int
    is_replay: bool
    episode_id: int


class PrioritizedLevelReplayBuffer:
    """Capacity-bounded episode priority buffer with rank + staleness replay mix."""

    def __init__(
        self,
        *,
        capacity: int = 4096,
        staleness_coef: float = 0.30,
        temperature: float = 1.0,
        ready_size: int = 512,
        allowed_prefix: str | None = None,
        max_replays: int | None = None,
    ) -> None:
        self.capacity = max(1, int(capacity))
        self.staleness_coef = min(1.0, max(0.0, float(staleness_coef)))
        self.temperature = max(1e-6, float(temperature))
        self.ready_size = max(1, int(ready_size))
        self.allowed_prefix = allowed_prefix
        self.max_replays = (
            int(max_replays) if max_replays is not None and int(max_replays) > 0 else None
        )
        self.entries: list[PLRBufferedEpisode] = []
        self._index: dict[tuple[str, int], PLRBufferedEpisode] = {}
        # Cumulative replay count per (seed, stake), preserved even when the
        # entry is evicted by capacity. This prevents an in-flight replay
        # completion from re-entering with replay_count reset to 0.
        self.replay_counts: dict[tuple[str, int], int] = {}
        # Evicted keys are blocked from re-entry: (seed, stake) -> replay_count.
        self.evicted: dict[tuple[str, int], int] = {}
        self.max_replay_count_ever = 0
        self.clock = 0

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def ready(self) -> bool:
        return len(self.entries) >= self.ready_size

    @property
    def evicted_keys(self) -> set[tuple[str, int]]:
        return set(self.evicted.keys())

    def _tick(self) -> int:
        self.clock += 1
        return self.clock

    def update(self, seed: str, stake: int, score: float) -> PLRBufferedEpisode | None:
        seed = validate_training_seed(seed, self.allowed_prefix)
        stake = int(stake)
        if not (1 <= stake <= 8):
            raise ValueError(f"PLR stake must be in 1..=8, got {stake}")
        if not math.isfinite(float(score)):
            score = 0.0
        key = (seed, stake)
        if key in self.evicted:
            # Block re-entry once an entry has hit max_replays.
            return None
        prior_replays = int(self.replay_counts.get(key, 0))
        if self.max_replays is not None and prior_replays >= self.max_replays:
            # Permanently block keys whose cumulative replays reached the cap,
            # even if capacity eviction removed the active entry earlier.
            self.evicted[key] = prior_replays
            return None
        now = self._tick()
        entry = self._index.get(key)
        if entry is not None:
            entry.score = float(score)
            entry.last_seen = now
            entry.episodes_played += 1
            if entry.replay_count < prior_replays:
                entry.replay_count = prior_replays
            return entry
        if len(self.entries) >= self.capacity:
            victim = min(
                self.entries,
                key=lambda e: (e.score, e.last_seen, -e.episodes_played),
            )
            victim_key = (victim.seed, int(victim.stake))
            self._index.pop(victim_key, None)
            self.entries.remove(victim)
            # Capacity eviction must not erase the cumulative replay count.
            if victim.replay_count > 0:
                self.replay_counts[victim_key] = max(
                    int(self.replay_counts.get(victim_key, 0)),
                    int(victim.replay_count),
                )
        entry = PLRBufferedEpisode(
            seed=seed,
            stake=stake,
            score=float(score),
            last_seen=now,
            episodes_played=1,
            replay_count=prior_replays,
        )
        self.entries.append(entry)
        self._index[key] = entry
        return entry

    def scoring_distribution(self) -> list[float]:
        """Rank-prioritized probabilities ``rank**(-1/T)`` (highest score = rank 1)."""
        n = len(self.entries)
        if n == 0:
            return []
        order = sorted(
            range(n),
            key=lambda i: (-self.entries[i].score, self.entries[i].last_seen),
        )
        weights = [0.0] * n
        inv_t = 1.0 / self.temperature
        for rank, idx in enumerate(order, start=1):
            weights[idx] = float(rank) ** (-inv_t)
        total = sum(weights)
        if total <= 0.0 or not math.isfinite(total):
            return [1.0 / n] * n
        return [w / total for w in weights]

    def staleness_distribution(self) -> list[float]:
        n = len(self.entries)
        if n == 0:
            return []
        ages = [max(0, self.clock - int(e.last_seen)) for e in self.entries]
        total = float(sum(ages))
        if total <= 0.0:
            return [1.0 / n] * n
        return [a / total for a in ages]

    def sampling_distribution(self) -> list[float]:
        n = len(self.entries)
        if n == 0:
            return []
        ps = self.scoring_distribution()
        pc = self.staleness_distribution()
        rho = self.staleness_coef
        probs = [(1.0 - rho) * a + rho * b for a, b in zip(ps, pc)]
        total = sum(probs)
        if total <= 0.0 or not math.isfinite(total):
            return [1.0 / n] * n
        return [p / total for p in probs]

    def top_k_scoring_mass(self, k: int) -> float:
        ps = self.scoring_distribution()
        if not ps:
            return 0.0
        return float(sum(sorted(ps, reverse=True)[: max(1, int(k))]))

    def top_k_sampling_mass(self, k: int) -> float:
        ps = self.sampling_distribution()
        if not ps:
            return 0.0
        return float(sum(sorted(ps, reverse=True)[: max(1, int(k))]))

    def _evict_entry(self, entry: PLRBufferedEpisode) -> None:
        key = (entry.seed, int(entry.stake))
        self._index.pop(key, None)
        if entry in self.entries:
            self.entries.remove(entry)
        self.replay_counts[key] = max(
            int(self.replay_counts.get(key, 0)), int(entry.replay_count)
        )
        self.evicted[key] = int(entry.replay_count)

    def enforce_max_replays(self) -> None:
        """Evict active entries already at/above the cumulative replay cap."""
        if self.max_replays is None:
            return
        for entry in list(self.entries):
            key = (entry.seed, int(entry.stake))
            tracked = int(self.replay_counts.get(key, 0))
            if entry.replay_count < tracked:
                entry.replay_count = tracked
            if entry.replay_count > 0:
                self.replay_counts[key] = max(
                    int(self.replay_counts.get(key, 0)), int(entry.replay_count)
                )
            if entry.replay_count >= self.max_replays:
                self._evict_entry(entry)

    def _register_replay(self, entry: PLRBufferedEpisode) -> None:
        key = (entry.seed, int(entry.stake))
        tracked = int(self.replay_counts.get(key, 0))
        if entry.replay_count < tracked:
            entry.replay_count = tracked
        if (
            self.max_replays is not None
            and entry.replay_count >= self.max_replays
        ):
            # Defensive: active entries must never be replayed past the cap.
            self._evict_entry(entry)
            return
        entry.last_seen = self._tick()
        entry.replay_count += 1
        self.replay_counts[key] = int(entry.replay_count)
        if entry.replay_count > self.max_replay_count_ever:
            self.max_replay_count_ever = entry.replay_count
        if self.max_replays is not None and entry.replay_count >= self.max_replays:
            self._evict_entry(entry)

    def sample_replay(self, rng: random.Random) -> PLRBufferedEpisode:
        n = len(self.entries)
        if n == 0:
            raise IndexError("cannot sample from an empty PLR buffer")
        if n == 1:
            entry = self.entries[0]
            self._register_replay(entry)
            return entry
        probs = self.sampling_distribution()
        u = float(rng.random())
        acc = 0.0
        chosen = n - 1
        for i, p in enumerate(probs):
            acc += p
            if u < acc:
                chosen = i
                break
        entry = self.entries[chosen]
        self._register_replay(entry)
        return entry

    @property
    def mean_score(self) -> float:
        if not self.entries:
            return 0.0
        return float(sum(e.score for e in self.entries) / len(self.entries))

    @property
    def unique_seeds_in_buffer(self) -> int:
        return len({e.seed for e in self.entries})

    def state_dict(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "staleness_coef": self.staleness_coef,
            "temperature": self.temperature,
            "ready_size": self.ready_size,
            "allowed_prefix": self.allowed_prefix,
            "max_replays": self.max_replays,
            "max_replay_count_ever": int(self.max_replay_count_ever),
            "clock": int(self.clock),
            "entries": [e.as_dict() for e in self.entries],
            "evicted": [
                {"seed": seed, "stake": int(stake), "replay_count": int(count)}
                for (seed, stake), count in sorted(self.evicted.items())
            ],
            "replay_counts": [
                {"seed": seed, "stake": int(stake), "replay_count": int(count)}
                for (seed, stake), count in sorted(self.replay_counts.items())
            ],
        }

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        *,
        allowed_prefix: str | None = None,
    ) -> "PrioritizedLevelReplayBuffer":
        state = state or {}
        state_prefix = state.get("allowed_prefix", None)
        effective_prefix = (
            allowed_prefix
            if allowed_prefix is not None
            else (str(state_prefix) if state_prefix else None)
        )
        max_replays_raw = state.get("max_replays", None)
        buf = cls(
            capacity=int(state.get("capacity", 4096)),
            staleness_coef=float(state.get("staleness_coef", 0.30)),
            temperature=float(state.get("temperature", 1.0)),
            ready_size=int(state.get("ready_size", 512)),
            allowed_prefix=effective_prefix,
            max_replays=(
                int(max_replays_raw) if max_replays_raw is not None else None
            ),
        )
        buf.clock = int(state.get("clock", 0))
        buf.max_replay_count_ever = int(state.get("max_replay_count_ever", 0))
        for raw in state.get("entries") or []:
            entry = PLRBufferedEpisode.from_dict(raw)
            validate_training_seed(entry.seed, buf.allowed_prefix)
            if not (1 <= entry.stake <= 8):
                raise ValueError(f"invalid restored PLR stake {entry.stake}")
            if entry.replay_count > buf.max_replay_count_ever:
                buf.max_replay_count_ever = entry.replay_count
            if entry.replay_count > 0:
                key = (entry.seed, int(entry.stake))
                buf.replay_counts[key] = max(
                    int(buf.replay_counts.get(key, 0)), int(entry.replay_count)
                )
            buf.entries.append(entry)
            buf._index[(entry.seed, entry.stake)] = entry
        for raw in state.get("evicted") or []:
            seed = str(raw["seed"])
            stake = int(raw["stake"])
            replay_count = int(raw.get("replay_count", 0))
            validate_training_seed(seed, buf.allowed_prefix)
            if not (1 <= stake <= 8):
                raise ValueError(f"invalid restored evicted PLR stake {stake}")
            buf.evicted[(seed, stake)] = replay_count
            buf.replay_counts[(seed, stake)] = max(
                int(buf.replay_counts.get((seed, stake), 0)), replay_count
            )
            if replay_count > buf.max_replay_count_ever:
                buf.max_replay_count_ever = replay_count
            # Evicted keys must not remain active in the restored index.
            stale = buf._index.pop((seed, stake), None)
            if stale is not None and stale in buf.entries:
                buf.entries.remove(stale)
        for raw in state.get("replay_counts") or []:
            seed = str(raw["seed"])
            stake = int(raw["stake"])
            replay_count = int(raw.get("replay_count", 0))
            validate_training_seed(seed, buf.allowed_prefix)
            if not (1 <= stake <= 8):
                raise ValueError(f"invalid restored PLR replay-count stake {stake}")
            key = (seed, stake)
            buf.replay_counts[key] = max(
                int(buf.replay_counts.get(key, 0)), replay_count
            )
            if replay_count > buf.max_replay_count_ever:
                buf.max_replay_count_ever = replay_count
        buf.enforce_max_replays()
        return buf


def _buffer_telemetry(buf: PrioritizedLevelReplayBuffer) -> dict[str, Any]:
    return {
        "buffer_size": len(buf),
        "capacity": int(buf.capacity),
        "ready_size": int(buf.ready_size),
        "ready": bool(buf.ready),
        "mean_score": round(buf.mean_score, 6),
        "unique_seeds": int(buf.unique_seeds_in_buffer),
        "max_replays": buf.max_replays,
        "max_replays_observed": int(buf.max_replay_count_ever),
        "evicted_count": len(buf.evicted),
        "top1_scoring_mass": round(buf.top_k_scoring_mass(1), 6),
        "top100_scoring_mass": round(buf.top_k_scoring_mass(100), 6),
        "top1_sampling_mass": round(buf.top_k_sampling_mass(1), 6),
    }


class PLRBatchManager:
    """Schedules new/replay ``(seed, stake)`` reset tasks per vector-env slot."""

    def __init__(
        self,
        buffer: PrioritizedLevelReplayBuffer | None = None,
        seed_prefix: str = DEFAULT_SEED_PREFIX,
        stake_mixture: list[tuple[int, float]] | None = None,
        replay_prob: float = 0.30,
        seed: int = 0,
        *,
        stratified: bool = False,
        capacity: int | None = None,
        warmup_seeds: int | None = None,
        max_replays: int | None = None,
        score_mode: str = "abs_gae",
    ) -> None:
        seed_prefix = str(seed_prefix)
        if not seed_prefix or not any(
            seed_prefix.startswith(p) for p in ALLOWED_TRAINING_PREFIXES
        ):
            raise ValueError(
                f"PLR seed_prefix must start with one of {ALLOWED_TRAINING_PREFIXES!r}, "
                f"got {seed_prefix!r}"
            )
        for marker in FORBIDDEN_SEED_MARKERS:
            if marker in seed_prefix:
                raise ValueError(
                    f"PLR seed_prefix {seed_prefix!r} contains forbidden marker {marker!r}"
                )
        if str(score_mode) not in SCORE_MODES:
            raise ValueError(
                f"PLR score_mode must be one of {SCORE_MODES!r}, got {score_mode!r}"
            )
        self.seed_prefix = seed_prefix
        self.allowed_prefix = seed_prefix
        self.replay_prob = min(1.0, max(0.0, float(replay_prob)))
        self.score_mode = str(score_mode)
        self.stratified = bool(stratified)
        max_r = int(max_replays) if max_replays is not None and int(max_replays) > 0 else None
        if max_r is None and buffer is not None and buffer.max_replays is not None:
            max_r = int(buffer.max_replays)
        self.max_replays = max_r

        mixture: list[tuple[int, float]] = []
        for stake, weight in stake_mixture or []:
            w = float(weight)
            s = int(stake)
            if w > 0.0 and math.isfinite(w) and 1 <= s <= 8:
                mixture.append((s, w))
        if not mixture:
            raise ValueError("PLR requires a non-empty --stake-mix")
        total = sum(w for _, w in mixture)
        self.stake_mixture = [(s, w / total) for s, w in mixture]

        self.buffer: PrioritizedLevelReplayBuffer
        self.buffers: dict[int, PrioritizedLevelReplayBuffer] | None = None
        if self.stratified:
            template = buffer or PrioritizedLevelReplayBuffer(
                allowed_prefix=self.allowed_prefix
            )
            template.allowed_prefix = self.allowed_prefix
            total_cap = int(capacity) if capacity is not None else int(template.capacity)
            total_warmup = (
                int(warmup_seeds) if warmup_seeds is not None else int(template.ready_size)
            )
            stakes: list[int] = []
            for stake, _ in self.stake_mixture:
                if stake not in stakes:
                    stakes.append(stake)
            n_stakes = len(stakes)
            per_cap = max(1, total_cap // n_stakes)
            per_warmup = max(1, total_warmup // n_stakes)
            self.buffers = {
                stake: PrioritizedLevelReplayBuffer(
                    capacity=per_cap,
                    staleness_coef=template.staleness_coef,
                    temperature=template.temperature,
                    ready_size=per_warmup,
                    allowed_prefix=self.allowed_prefix,
                    max_replays=self.max_replays,
                )
                for stake in stakes
            }
            # Backward-compatible attribute; stratified code paths use ``buffers``.
            self.buffer = self.buffers[stakes[0]]
        else:
            if buffer is None:
                buffer = PrioritizedLevelReplayBuffer(
                    capacity=int(capacity) if capacity is not None else 4096,
                    ready_size=int(warmup_seeds) if warmup_seeds is not None else 512,
                    allowed_prefix=self.allowed_prefix,
                    max_replays=self.max_replays,
                )
            buffer.allowed_prefix = self.allowed_prefix
            if self.max_replays is not None:
                buffer.max_replays = self.max_replays
                buffer.enforce_max_replays()
            self.buffer = buffer

        self.rng = random.Random(int(seed))
        self.next_seed_counter = 0
        self.unique_seeds_seen = 0
        self.next_episode_id = 0
        self.active_tasks: list[PLRTask | None] = []
        self.pending_tasks: list[PLRTask | None] = []
        self.episode_accum: dict[int, list[float]] = {}
        self.total_episodes_new = 0
        self.total_episodes_replay = 0
        self.total_replay_scores = 0.0
        self.total_new_scores = 0.0
        stake_keys = [s for s, _ in self.stake_mixture]
        self.total_new_by_stake: dict[int, int] = {s: 0 for s in stake_keys}
        self.total_replay_by_stake: dict[int, int] = {s: 0 for s in stake_keys}
        self._cycle_new = 0
        self._cycle_replay = 0
        self._cycle_new_by_stake: dict[int, int] = {s: 0 for s in stake_keys}
        self._cycle_replay_by_stake: dict[int, int] = {s: 0 for s in stake_keys}
        self._cycle_scores: list[float] = []
        self._pending_pushes = 0

    # ------------------------------------------------------------------ config
    @property
    def n_envs(self) -> int:
        return len(self.active_tasks)

    @property
    def total_buffer_size(self) -> int:
        if self.buffers is not None:
            return sum(len(b) for b in self.buffers.values())
        return len(self.buffer)

    @property
    def total_capacity(self) -> int:
        if self.buffers is not None:
            return sum(int(b.capacity) for b in self.buffers.values())
        return int(self.buffer.capacity)

    @property
    def total_ready_size(self) -> int:
        if self.buffers is not None:
            return sum(int(b.ready_size) for b in self.buffers.values())
        return int(self.buffer.ready_size)

    @property
    def mean_score(self) -> float:
        if self.buffers is not None:
            total_n = sum(len(b) for b in self.buffers.values())
            if total_n == 0:
                return 0.0
            return (
                sum(b.mean_score * len(b) for b in self.buffers.values()) / total_n
            )
        return self.buffer.mean_score

    @property
    def max_replays_observed(self) -> int:
        if self.buffers is not None:
            return max((b.max_replay_count_ever for b in self.buffers.values()), default=0)
        return int(self.buffer.max_replay_count_ever)

    def _sample_stake(self) -> int:
        u = float(self.rng.random())
        acc = 0.0
        for stake, weight in self.stake_mixture:
            acc += weight
            if u < acc:
                return stake
        return self.stake_mixture[-1][0]

    def _new_task(
        self, *, episode_id: int | None = None, stake: int | None = None
    ) -> PLRTask:
        seed = f"{self.seed_prefix}{self.next_seed_counter}"
        self.next_seed_counter += 1
        self.unique_seeds_seen += 1
        validate_training_seed(seed, self.allowed_prefix)
        chosen_stake = self._sample_stake() if stake is None else int(stake)
        eid = self.next_episode_id if episode_id is None else int(episode_id)
        if episode_id is None:
            self.next_episode_id += 1
        return PLRTask(
            seed=seed, stake=chosen_stake, is_replay=False, episode_id=eid
        )

    def _draw_replay_for_stake(self, stake: int) -> PLRTask | None:
        buf = (
            (self.buffers or {}).get(int(stake))
            if self.buffers is not None
            else self.buffer
        )
        if buf is None or not buf.ready or len(buf) == 0:
            return None
        entry = buf.sample_replay(self.rng)
        validate_training_seed(entry.seed, self.allowed_prefix)
        eid = self.next_episode_id
        self.next_episode_id += 1
        return PLRTask(
            seed=entry.seed,
            stake=int(entry.stake),
            is_replay=True,
            episode_id=eid,
        )

    def _draw_task(self) -> PLRTask:
        if self.buffers is not None:
            want_replay = self.rng.random() < self.replay_prob
            if want_replay:
                stake = self._sample_stake()
                task = self._draw_replay_for_stake(stake)
                if task is not None:
                    return task
                return self._new_task(stake=stake)
            return self._new_task()
        if self.buffer.ready and self.rng.random() < self.replay_prob:
            entry = self.buffer.sample_replay(self.rng)
            validate_training_seed(entry.seed, self.allowed_prefix)
            eid = self.next_episode_id
            self.next_episode_id += 1
            return PLRTask(
                seed=entry.seed,
                stake=int(entry.stake),
                is_replay=True,
                episode_id=eid,
            )
        return self._new_task()

    # ------------------------------------------------------------- lifecycle
    def initialize_envs(self, n_envs: int) -> list[tuple[str, int]]:
        """Create initial active episode tasks for a fresh persistent env pool."""
        tasks = [self._draw_task() for _ in range(int(n_envs))]
        self.active_tasks = list(tasks)
        self.pending_tasks = [None] * int(n_envs)
        self.episode_accum = {}
        return [(t.seed, int(t.stake)) for t in tasks]

    def ensure_pending(self, env: Any) -> None:
        """Ensure every env has exactly one queued next-episode reset task."""
        for i in range(self.n_envs):
            if self.pending_tasks[i] is None:
                task = self._draw_task()
                self.pending_tasks[i] = task
                env.push_reset_seed(i, task.seed, int(task.stake))
                self._pending_pushes += 1

    def begin_cycle(self) -> None:
        self._cycle_new = 0
        self._cycle_replay = 0
        self._cycle_new_by_stake = {s: 0 for s in self.total_new_by_stake}
        self._cycle_replay_by_stake = {s: 0 for s in self.total_replay_by_stake}
        self._cycle_scores = []

    def on_env_done(
        self,
        *,
        env: Any,
        env_idx: int,
        ended_task: PLRTask,
        row_idx: int,
        ended_events: list[tuple[int, int, PLRTask]],
    ) -> None:
        """Advance the task state machine immediately after a Rust auto-reset.

        The transition at ``row_idx`` belongs to ``ended_task``. Rust already consumed
        the pending task to start the next episode, so promote pending -> active and
        enqueue a freshly drawn pending task for the following reset.
        """
        pending = self.pending_tasks[env_idx]
        if pending is None:
            raise RuntimeError(
                f"PLR env {env_idx} finished without a queued pending reset seed"
            )
        ended_events.append((int(row_idx), int(ended_task.episode_id), ended_task))
        self.active_tasks[env_idx] = pending
        self.pending_tasks[env_idx] = None
        next_task = self._draw_task()
        self.pending_tasks[env_idx] = next_task
        env.push_reset_seed(env_idx, next_task.seed, int(next_task.stake))
        self._pending_pushes += 1

    def active_episode_ids(self) -> list[int]:
        out: list[int] = []
        for t in self.active_tasks:
            if t is None:
                raise RuntimeError("PLR manager not initialized")
            out.append(int(t.episode_id))
        return out

    def _update_buffer_for_stake(self, seed: str, stake: int, score: float) -> None:
        stake = int(stake)
        if self.buffers is not None:
            buf = self.buffers.get(stake)
            if buf is None:
                raise RuntimeError(f"no stratified PLR buffer for stake {stake}")
            buf.update(seed, stake, score)
            return
        self.buffer.update(seed, stake, score)

    def consume_advantages(
        self,
        advantages: Any,
        row_task_ids: Any,
        ended_events: list[tuple[int, int, PLRTask]],
    ) -> None:
        """Accumulate per-episode GAE score and finalize completed episodes' scores."""
        import numpy as np

        adv = np.asarray(advantages, dtype=np.float64).reshape(-1)
        task_ids = np.asarray(row_task_ids, dtype=np.int64).reshape(-1)
        if adv.shape[0] != task_ids.shape[0]:
            raise ValueError(
                f"PLR advantages/task-id length mismatch: {adv.shape[0]} vs {task_ids.shape[0]}"
            )
        if self.score_mode == "pvl":
            vals = np.maximum(adv, 0.0)
        else:
            vals = np.abs(adv)
        for tid, val in zip(task_ids.tolist(), vals.tolist()):
            slot = self.episode_accum.get(tid)
            if slot is None:
                self.episode_accum[tid] = [float(val), 1.0]
            else:
                slot[0] += float(val)
                slot[1] += 1.0

        for _row_idx, episode_id, task in ended_events:
            slot = self.episode_accum.pop(int(episode_id), None)
            if slot is None or slot[1] <= 0:
                score = 0.0
            else:
                score = float(slot[0] / slot[1])
            self._update_buffer_for_stake(task.seed, int(task.stake), score)
            self._cycle_scores.append(score)
            stake = int(task.stake)
            if task.is_replay:
                self._cycle_replay += 1
                self.total_episodes_replay += 1
                self.total_replay_scores += score
                self._cycle_replay_by_stake[stake] = (
                    self._cycle_replay_by_stake.get(stake, 0) + 1
                )
                self.total_replay_by_stake[stake] = (
                    self.total_replay_by_stake.get(stake, 0) + 1
                )
            else:
                self._cycle_new += 1
                self.total_episodes_new += 1
                self.total_new_scores += score
                self._cycle_new_by_stake[stake] = (
                    self._cycle_new_by_stake.get(stake, 0) + 1
                )
                self.total_new_by_stake[stake] = (
                    self.total_new_by_stake.get(stake, 0) + 1
                )

    def telemetry(self) -> dict[str, Any]:
        completed = self._cycle_replay + self._cycle_new
        replay_fraction = (
            float(self._cycle_replay) / float(completed) if completed > 0 else 0.0
        )
        total_completed = self.total_episodes_replay + self.total_episodes_new
        cumulative_fraction = (
            float(self.total_episodes_replay) / float(total_completed)
            if total_completed > 0
            else 0.0
        )
        mean_cycle_score = (
            float(sum(self._cycle_scores) / len(self._cycle_scores))
            if self._cycle_scores
            else 0.0
        )
        if self.buffers is not None:
            buf_tel = {
                str(stake): _buffer_telemetry(buf)
                for stake, buf in self.buffers.items()
            }
            top1_scoring_max = max(
                (float(v["top1_scoring_mass"]) for v in buf_tel.values()), default=0.0
            )
            top1_sampling_max = max(
                (float(v["top1_sampling_mass"]) for v in buf_tel.values()), default=0.0
            )
            top100_scoring_max = max(
                (float(v["top100_scoring_mass"]) for v in buf_tel.values()), default=0.0
            )
            by_stake: dict[str, Any] = {}
            for stake, buf in self.buffers.items():
                st = str(stake)
                new_c = int(self._cycle_new_by_stake.get(stake, 0))
                rep_c = int(self._cycle_replay_by_stake.get(stake, 0))
                tot_new = int(self.total_new_by_stake.get(stake, 0))
                tot_rep = int(self.total_replay_by_stake.get(stake, 0))
                by_stake[st] = {
                    **buf_tel[st],
                    "cycle_episodes_new": new_c,
                    "cycle_episodes_replay": rep_c,
                    "cycle_replay_fraction": round(
                        rep_c / (new_c + rep_c), 6
                    )
                    if (new_c + rep_c) > 0
                    else 0.0,
                    "total_episodes_new": tot_new,
                    "total_episodes_replay": tot_rep,
                    "cumulative_replay_fraction": round(
                        tot_rep / (tot_new + tot_rep), 6
                    )
                    if (tot_new + tot_rep) > 0
                    else 0.0,
                }
            ready_count = sum(1 for b in self.buffers.values() if b.ready)
            ready_all = ready_count == len(self.buffers)
            unique_seeds = len(
                {e.seed for b in self.buffers.values() for e in b.entries}
            )
            evicted_count = sum(len(b.evicted) for b in self.buffers.values())
            max_replays_observed = self.max_replays_observed
        else:
            buf_tel = {"all": _buffer_telemetry(self.buffer)}
            top1_scoring_max = float(buf_tel["all"]["top1_scoring_mass"])
            top1_sampling_max = float(buf_tel["all"]["top1_sampling_mass"])
            top100_scoring_max = float(buf_tel["all"]["top100_scoring_mass"])
            by_stake = {}
            ready_count = 1 if self.buffer.ready else 0
            ready_all = bool(self.buffer.ready)
            unique_seeds = int(self.buffer.unique_seeds_in_buffer)
            evicted_count = len(self.buffer.evicted)
            max_replays_observed = int(self.buffer.max_replay_count_ever)

        return {
            "plr_buffer_size": int(self.total_buffer_size),
            "plr_unique_seeds_seen": int(self.unique_seeds_seen),
            "plr_unique_seeds_in_buffer": int(unique_seeds),
            "plr_replay_fraction": round(replay_fraction, 6),
            "plr_mean_score": round(self.mean_score, 6),
            "plr_buffer_ready": bool(ready_all),
            "plr_buffers_ready_count": int(ready_count),
            "plr_cycle_episodes_new": int(self._cycle_new),
            "plr_cycle_episodes_replay": int(self._cycle_replay),
            "plr_cycle_mean_score": round(mean_cycle_score, 6),
            "plr_total_episodes_new": int(self.total_episodes_new),
            "plr_total_episodes_replay": int(self.total_episodes_replay),
            "plr_replay_fraction_cumulative": round(cumulative_fraction, 6),
            "plr_pending_resets_pushed": int(self._pending_pushes),
            "plr_ready_size": int(self.total_ready_size),
            "plr_capacity": int(self.total_capacity),
            "plr_stratified": bool(self.stratified),
            "plr_score_mode": str(self.score_mode),
            "plr_max_replays": self.max_replays,
            "plr_max_replays_observed": int(max_replays_observed),
            "plr_evicted_count": int(evicted_count),
            "plr_top1_scoring_mass_max": round(top1_scoring_max, 6),
            "plr_top1_sampling_mass_max": round(top1_sampling_max, 6),
            "plr_top1_sampling_mass": round(top1_sampling_max, 6),
            "plr_top100_scoring_mass_max": round(top100_scoring_max, 6),
            "plr_by_stake": by_stake,
        }

    # ------------------------------------------------------------- checkpoint
    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "version": 2,
            "stratified": bool(self.stratified),
            "score_mode": str(self.score_mode),
            "max_replays": self.max_replays,
            "next_seed_counter": int(self.next_seed_counter),
            "unique_seeds_seen": int(self.unique_seeds_seen),
            "total_episodes_new": int(self.total_episodes_new),
            "total_episodes_replay": int(self.total_episodes_replay),
            "total_replay_scores": float(self.total_replay_scores),
            "total_new_scores": float(self.total_new_scores),
            "total_new_by_stake": {
                str(k): int(v) for k, v in self.total_new_by_stake.items()
            },
            "total_replay_by_stake": {
                str(k): int(v) for k, v in self.total_replay_by_stake.items()
            },
        }
        if self.buffers is not None:
            state["buffers"] = {
                str(stake): buf.state_dict()
                for stake, buf in self.buffers.items()
            }
        else:
            state["buffer"] = self.buffer.state_dict()
        return state

    def _restore_buffer(self, raw: dict[str, Any]) -> PrioritizedLevelReplayBuffer:
        buf = PrioritizedLevelReplayBuffer.from_state_dict(
            raw, allowed_prefix=self.allowed_prefix
        )
        buf.allowed_prefix = self.allowed_prefix
        if "max_replays" not in raw and self.max_replays is not None:
            buf.max_replays = self.max_replays
            buf.enforce_max_replays()
        for entry in buf.entries:
            validate_training_seed(entry.seed, self.allowed_prefix)
        for seed, _stake in list(buf.evicted):
            validate_training_seed(seed, self.allowed_prefix)
        return buf

    def load_state_dict(self, state: dict[str, Any]) -> None:
        state = state or {}
        if self.buffers is not None:
            raw_buffers = state.get("buffers")
            if isinstance(raw_buffers, dict):
                for stake, current in list(self.buffers.items()):
                    raw = raw_buffers.get(str(stake))
                    if raw:
                        restored = self._restore_buffer(raw)
                        # Per-stake buffers must only hold entries for that stake.
                        for entry in restored.entries:
                            if int(entry.stake) != int(stake):
                                raise ValueError(
                                    f"restored PLR buffer for stake {stake} contains "
                                    f"entry with stake {entry.stake}"
                                )
                        for seed, ev_stake in restored.evicted:
                            if int(ev_stake) != int(stake):
                                raise ValueError(
                                    f"restored evicted PLR entry for stake {stake} has "
                                    f"stake {ev_stake}"
                                )
                        self.buffers[stake] = restored
            elif state.get("buffer"):
                # Legacy single-buffer state: distribute entries to per-stake buffers.
                legacy = self._restore_buffer(state["buffer"])
                for entry in legacy.entries:
                    buf = self.buffers.get(int(entry.stake))
                    if buf is not None:
                        added = buf.update(entry.seed, entry.stake, entry.score)
                        if added is not None:
                            added.last_seen = int(entry.last_seen)
                            added.episodes_played = max(
                                1, int(entry.episodes_played)
                            )
                            added.replay_count = int(entry.replay_count)
                            if added.replay_count > 0:
                                key = (added.seed, int(added.stake))
                                buf.replay_counts[key] = max(
                                    int(buf.replay_counts.get(key, 0)),
                                    added.replay_count,
                                )
                            buf.max_replay_count_ever = max(
                                buf.max_replay_count_ever, added.replay_count
                            )
                for (seed, stake), rcount in legacy.evicted.items():
                    buf = self.buffers.get(int(stake))
                    if buf is not None:
                        buf.evicted[(seed, int(stake))] = int(rcount)
                        buf.replay_counts[(seed, int(stake))] = max(
                            int(buf.replay_counts.get((seed, int(stake)), 0)),
                            int(rcount),
                        )
                        buf.max_replay_count_ever = max(
                            buf.max_replay_count_ever, int(rcount)
                        )
                for buf in self.buffers.values():
                    buf.enforce_max_replays()
            if self.buffers is not None and self.buffers:
                self.buffer = self.buffers[next(iter(self.buffers))]
        elif state.get("buffer"):
            self.buffer = self._restore_buffer(state["buffer"])

        self.next_seed_counter = max(
            int(self.next_seed_counter), int(state.get("next_seed_counter", 0))
        )
        self.unique_seeds_seen = max(
            int(self.unique_seeds_seen), int(state.get("unique_seeds_seen", 0))
        )
        self.total_episodes_new = int(state.get("total_episodes_new", 0))
        self.total_episodes_replay = int(state.get("total_episodes_replay", 0))
        self.total_replay_scores = float(state.get("total_replay_scores", 0.0))
        self.total_new_scores = float(state.get("total_new_scores", 0.0))
        raw_new = state.get("total_new_by_stake") or {}
        raw_rep = state.get("total_replay_by_stake") or {}
        for stake in set(self.total_new_by_stake) | {int(k) for k in raw_new}:
            self.total_new_by_stake[int(stake)] = int(
                raw_new.get(str(stake), self.total_new_by_stake.get(int(stake), 0))
            )
        for stake in set(self.total_replay_by_stake) | {int(k) for k in raw_rep}:
            self.total_replay_by_stake[int(stake)] = int(
                raw_rep.get(str(stake), self.total_replay_by_stake.get(int(stake), 0))
            )
