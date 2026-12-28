"""Evaluation-time action/joker diversity collectors (opt-in, CPU-light).

Used by the checkpoint comparison scorecard to detect mode collapse: a newer
generation may improve win rate while concentrating on a tiny set of jokers or
pointer action types. Collection is opt-in at the caller (``compare_checkpoints``);
the default ``eval_token_transformer`` hot path does not import or call this module.

Definitions (completed evaluation episodes only):
  * unique_jokers_held: number of distinct joker item IDs ever held by at least
    one completed episode.
  * joker_entropy_bits: Shannon entropy (bits) over the episode-holding frequency
    distribution of joker kinds (each episode contributes at most 1 per joker).
  * top5_joker_share: share of total episode-joker holdings taken by the top 5
    most frequently held joker kinds.
  * action_type_entropy_bits: Shannon entropy (bits) of the 17-way pointer action
    type distribution aggregated across completed episodes.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from balatro_fsd.training.obs_versions import GROUP_MAX_SLOTS, TOKEN_GROUPS
from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS
from balatro_fsd.training.vocab import ITEM_KEY_TO_ID

ACTION_TYPE_COUNT = 17
JOKER_SLOT_OFFSET = sum(
    int(GROUP_MAX_SLOTS[name])
    for name in TOKEN_GROUPS[: TOKEN_GROUPS.index("jokers")]
)
JOKER_SLOTS = int(GROUP_MAX_SLOTS["jokers"])
_ID_TO_JOKER_NAME: dict[int, str] = {
    int(item_id): str(key) for key, item_id in ITEM_KEY_TO_ID.items()
}


def shannon_entropy_bits(counts: Mapping[Any, int | float]) -> float:
    """Return Shannon entropy in bits for a non-negative count distribution."""
    clean = [float(v) for v in counts.values() if isinstance(v, (int, float)) and float(v) > 0]
    total = float(sum(clean))
    if total <= 0.0:
        return 0.0
    out = 0.0
    for value in clean:
        p = value / total
        out -= p * math.log2(p)
    return float(out)


def joker_name_for_id(item_id: int | str) -> str:
    try:
        return _ID_TO_JOKER_NAME.get(int(item_id), f"joker_id_{int(item_id)}")
    except (TypeError, ValueError):
        return str(item_id)


def summarize_diversity(
    action_type_counts: Mapping[Any, int | float],
    joker_counts: Mapping[Any, int | float],
) -> dict[str, Any]:
    """Compute the 4 diversity metrics from raw count maps.

    ``joker_counts`` may be either episode-holding frequencies (preferred) or
    raw holdings; the metrics are distribution-shape based either way.
    """
    action_clean: dict[int, int] = {}
    for key, value in (action_type_counts or {}).items():
        try:
            k = int(key)
            v = int(value)
        except (TypeError, ValueError):
            continue
        if 0 <= k < ACTION_TYPE_COUNT and v > 0:
            action_clean[k] = action_clean.get(k, 0) + v
    joker_clean: dict[Any, int] = {}
    for key, value in (joker_counts or {}).items():
        try:
            v = int(value)
        except (TypeError, ValueError):
            continue
        if v <= 0:
            continue
        try:
            k: Any = int(key)
        except (TypeError, ValueError):
            k = str(key)
        joker_clean[k] = joker_clean.get(k, 0) + v
    total_joker = int(sum(joker_clean.values()))
    ordered = sorted(
        joker_clean.items(), key=lambda kv: (-kv[1], str(kv[0]))
    )
    top5_count = int(sum(v for _, v in ordered[:5]))
    top_jokers = [
        {
            "id": int(jid) if isinstance(jid, int) else None,
            "name": (
                joker_name_for_id(jid)
                if isinstance(jid, int)
                else str(jid)
            ),
            "count": int(cnt),
            "share": round(float(cnt) / float(total_joker), 6) if total_joker else 0.0,
        }
        for jid, cnt in ordered[:10]
    ]
    return {
        "unique_jokers_held": int(len(joker_clean)),
        "joker_entropy_bits": round(shannon_entropy_bits(joker_clean), 6),
        "top5_joker_share": (
            round(float(top5_count) / float(total_joker), 6) if total_joker else 0.0
        ),
        "action_type_entropy_bits": round(
            shannon_entropy_bits(action_clean), 6
        ),
        "joker_hold_episodes_total": total_joker,
        "action_count_total": int(sum(action_clean.values())),
        "top_jokers": top_jokers,
    }


def default_diversity_summary() -> dict[str, Any]:
    out = summarize_diversity({}, {})
    out["available"] = False
    return out


class EvalDiversityTracker:
    """Track per-episode joker holdings and pointer action types during eval."""

    def __init__(
        self,
        *,
        joker_slot_offset: int = JOKER_SLOT_OFFSET,
        joker_slots: int = JOKER_SLOTS,
        cat_num_fields: int = NUM_CAT_FIELDS,
    ) -> None:
        self.joker_slot_offset = int(joker_slot_offset)
        self.joker_slots = int(joker_slots)
        self.cat_num_fields = int(cat_num_fields)
        self._action_counts: dict[str, Counter[int]] = defaultdict(Counter)
        self._jokers_by_seed: dict[str, set[int]] = defaultdict(set)

    def record_batch(
        self,
        seeds: Sequence[str] | Any,
        actions_np: Any,
        *,
        cat_f: Any | None = None,
        pad_f: Any | None = None,
    ) -> None:
        seeds_list = [str(s) for s in list(seeds)]
        for row, seed in enumerate(seeds_list):
            try:
                action = int(actions_np[row])
            except (IndexError, TypeError, ValueError):
                continue
            self._action_counts[seed][action] += 1
            if cat_f is None or pad_f is None:
                continue
            base = self.joker_slot_offset * self.cat_num_fields
            for j in range(self.joker_slots):
                token_idx = 1 + self.joker_slot_offset + j
                try:
                    if bool(pad_f[row, token_idx]):
                        continue
                    item_id = int(
                        cat_f[row, base + j * self.cat_num_fields]
                    )
                except (IndexError, TypeError, ValueError):
                    continue
                if item_id > 0:
                    self._jokers_by_seed[seed].add(item_id)

    def finalize(self, outcomes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        completed = {
            str(o.get("seed"))
            for o in outcomes
            if isinstance(o, Mapping) and o.get("seed") is not None
        }
        action_counts: Counter[int] = Counter()
        joker_episode_counts: Counter[int] = Counter()
        for seed in completed:
            action_counts.update(self._action_counts.get(seed, {}))
            for jid in self._jokers_by_seed.get(seed, set()):
                joker_episode_counts[int(jid)] += 1
        summary = summarize_diversity(action_counts, joker_episode_counts)
        summary.update(
            {
                "available": bool(
                    action_counts or joker_episode_counts
                ),
                "completed_episodes": int(len(completed)),
                "action_type_counts": {
                    str(k): int(v) for k, v in sorted(action_counts.items())
                },
                "joker_counts": {
                    str(k): int(v)
                    for k, v in sorted(joker_episode_counts.items())
                },
            }
        )
        return summary
