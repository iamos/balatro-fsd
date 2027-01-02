"""Shared evaluation reporting, JSONL I/O, and CPU thread-pinning helpers."""

from __future__ import annotations

import json
import os
import statistics
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from balatro_fsd.training.schemas import DeckEvalSummary, MultiDeckEvalSummary

_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
)


def configure_eval_cpu_threads(n_threads: int = 2) -> dict[str, str]:
    """Set standard BLAS/Rayon thread-count env vars for deterministic CPU eval."""
    val = str(max(1, int(n_threads)))
    applied: dict[str, str] = {}
    for var in _THREAD_ENV_VARS:
        os.environ[var] = val
        applied[var] = val
    return applied


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read newline-delimited JSON objects from ``path``, skipping blank lines."""
    p = Path(path)
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            obj = json.loads(text)
            if isinstance(obj, dict):
                records.append(obj)
    return records


def write_jsonl(path: Path | str, records: Iterable[Mapping[str, Any]]) -> int:
    """Write ``records`` as UTF-8 JSONL to ``path``; returns number of rows written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(dict(rec), ensure_ascii=False) + "\n")
            count += 1
    return count


def summarize_multi_deck_results(
    per_deck: Sequence[DeckEvalSummary],
    *,
    checkpoint: str = "",
) -> MultiDeckEvalSummary:
    """Aggregate per-deck summaries into a canonical 15-deck ``MultiDeckEvalSummary``."""
    by_deck: dict[str, DeckEvalSummary] = {}
    total_games = 0
    total_wins = 0
    weighted_ante = 0.0
    refused = 0
    softlocks = 0
    rates: list[tuple[float, str]] = []

    for item in per_deck:
        deck = str(item.get("deck", ""))
        n_games = int(item.get("n_games", 0))
        wins = int(item.get("wins", 0))
        wr = float(item["win_rate"]) if "win_rate" in item else (
            (wins / n_games) if n_games > 0 else 0.0
        )
        ante = float(item.get("avg_ante", 0.0))
        by_deck[deck] = item
        total_games += n_games
        total_wins += wins
        weighted_ante += ante * n_games
        refused += int(item.get("refused_actions", 0))
        softlocks += int(item.get("softlocks", 0))
        rates.append((wr, deck))

    rates_sorted = sorted(rates, key=lambda x: (x[0], x[1]))
    wr_vals = [r for r, _ in rates_sorted]
    weak3 = [{"deck": d, "win_rate": r} for r, d in rates_sorted[:3]]
    top3 = [{"deck": d, "win_rate": r} for r, d in reversed(rates_sorted[-3:])]

    return {
        "checkpoint": checkpoint,
        "n_decks": len(per_deck),
        "total_games": total_games,
        "total_wins": total_wins,
        "win_rate": (total_wins / total_games) if total_games > 0 else 0.0,
        "avg_ante": (weighted_ante / total_games) if total_games > 0 else 0.0,
        "min_win_rate": wr_vals[0] if wr_vals else 0.0,
        "median_win_rate": float(statistics.median(wr_vals)) if wr_vals else 0.0,
        "max_win_rate": wr_vals[-1] if wr_vals else 0.0,
        "weak3": weak3,
        "top3": top3,
        "refused_actions": refused,
        "softlocks": softlocks,
        "per_deck": by_deck,
    }


__all__ = [
    "configure_eval_cpu_threads",
    "read_jsonl",
    "summarize_multi_deck_results",
    "write_jsonl",
]
