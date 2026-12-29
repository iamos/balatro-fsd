"""Dedicated ``UNSEEN_`` evaluation seed namespace and window registry.

Official promotion evaluations must use the dedicated ``UNSEEN_<index>``
namespace (canonical official window ``UNSEEN_20000..20499``, 500 games).

Historical migration
--------------------
Before this namespace existed, the v39b unseen-500 evaluation used
``EXIT_TRAIN_16000..16499``. That window is recorded in the registry as
``retired`` and must not be reused; future official promotion evaluations use
``--seed-prefix UNSEEN_`` (see ``docs/UNSEEN_SEED_REGISTRY.md``).

The registry also records all reserved/used ``EXIT_TRAIN_`` generation windows,
the ``GOLD_BENCH_`` / ``WHITE_BENCH_`` / diagnostic benchmark windows, and the
sealed holdout namespaces. New ``UNSEEN_`` windows must not overlap any of them.
Standard library only; no model, torch, or native imports.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from balatro_fsd.util.atomic_io import atomic_write_json

UNSEEN_PREFIX = "UNSEEN_"
UNSEEN_NAMESPACE = UNSEEN_PREFIX
UNSEEN_MIN_INDEX = 0
UNSEEN_DEFAULT_START = 0
UNSEEN_DEFAULT_NUM_SEEDS = 500
UNSEEN_DEFAULT_END = UNSEEN_DEFAULT_START + UNSEEN_DEFAULT_NUM_SEEDS - 1
# 2**32 - 1 mirrors the Rust u32 seed index ceiling used by NativeEvalArena.
UNSEEN_INDEX_CEILING = 2**32 - 1
UNSEEN_PROMOTION_MIN_GAMES = 500

# Canonical official unseen-500 window: starts at 20000, strictly after all
# reserved/used EXIT_TRAIN windows (0..19999) and benchmark windows (0..999).
UNSEEN_OFFICIAL_WINDOW_NAME = "official_unseen_500"
UNSEEN_OFFICIAL_START = 20000
UNSEEN_OFFICIAL_NUM_SEEDS = UNSEEN_PROMOTION_MIN_GAMES
UNSEEN_OFFICIAL_END = UNSEEN_OFFICIAL_START + UNSEEN_OFFICIAL_NUM_SEEDS - 1

FORBIDDEN_UNSEEN_SEED_MARKERS: tuple[str, ...] = (
    "SEALED_HOLDOUT",
    "GOLD_HOLDOUT",
    "GOLD_BENCH_",
    "WHITE_BENCH_",
    "EXIT_TRAIN_",
    "DIAG_PROBE_",
    "STAKE_DIAG_",
    "TOKEN_TRAIN_",
    "FSD_BENCH_",
    "BLIND_GEN",
)

HISTORICAL_UNSEEN_WINDOW_NAME = "historical_v39b_unseen_exit_train"
HISTORICAL_UNSEEN_PREFIX = "EXIT_TRAIN_"
HISTORICAL_UNSEEN_START = 16000
HISTORICAL_UNSEEN_END = 16499

# v39d Pure-RL VSR generation window (approved reserved EXIT_TRAIN range).
EXIT_TRAIN_V39D_START = 22000
EXIT_TRAIN_V39D_END = 23999
EXIT_TRAIN_V39D_WINDOW_NAME = "v39d_exit_train"

# Multi-deck tier evaluations reserve fresh ``UNSEEN_`` windows at 24000+ so they
# cannot collide with legacy EXIT_TRAIN_22000..23999 or the frozen Red windows.
MULTIDECK_UNSEEN_MIN_START = 24000
MULTIDECK_UNSEEN_DEFAULT_NUM_SEEDS = 500

WINDOW_STATUSES: tuple[str, ...] = ("reserved", "used", "retired", "sealed")
SEED_REGISTRY_STATE_SCHEMA = "unseen_seed_registry_state_v1"

# Canonical registry snapshot (mirrors cli_presets.V39C_RESERVED_SEED_WINDOWS
# and the benchmark/holdout namespaces without importing review/torch code).
DEFAULT_SEED_WINDOWS: tuple[dict[str, Any], ...] = (
    {
        "name": "legacy_v38c_exit_train",
        "seed_prefix": "EXIT_TRAIN_",
        "start": 0,
        "end": 1999,
        "status": "used",
        "reason": "legacy v38c EXIT_TRAIN generation window",
    },
    {
        "name": "reserved_legacy_2000_5999",
        "seed_prefix": "EXIT_TRAIN_",
        "start": 2000,
        "end": 5999,
        "status": "reserved",
        "reason": "reserved legacy EXIT_TRAIN window",
    },
    {
        "name": "v39a_exit_train",
        "seed_prefix": "EXIT_TRAIN_",
        "start": 6000,
        "end": 7999,
        "status": "used",
        "reason": "v39a EXIT_TRAIN generation window",
    },
    {
        "name": "reserved_8000_9999",
        "seed_prefix": "EXIT_TRAIN_",
        "start": 8000,
        "end": 9999,
        "status": "reserved",
        "reason": "reserved EXIT_TRAIN window",
    },
    {
        "name": "reserved_10000_11999",
        "seed_prefix": "EXIT_TRAIN_",
        "start": 10000,
        "end": 11999,
        "status": "reserved",
        "reason": "reserved EXIT_TRAIN window",
    },
    {
        "name": "eval_reserved_12000_12499",
        "seed_prefix": "EXIT_TRAIN_",
        "start": 12000,
        "end": 12499,
        "status": "reserved",
        "reason": "reserved evaluation window",
    },
    {
        "name": "reserved_12500_13999",
        "seed_prefix": "EXIT_TRAIN_",
        "start": 12500,
        "end": 13999,
        "status": "reserved",
        "reason": "reserved EXIT_TRAIN window",
    },
    {
        "name": "v39b_exit_train",
        "seed_prefix": "EXIT_TRAIN_",
        "start": 14000,
        "end": 15999,
        "status": "used",
        "reason": "v39b EXIT_TRAIN generation window",
    },
    {
        "name": HISTORICAL_UNSEEN_WINDOW_NAME,
        "seed_prefix": HISTORICAL_UNSEEN_PREFIX,
        "start": HISTORICAL_UNSEEN_START,
        "end": HISTORICAL_UNSEEN_END,
        "status": "retired",
        "reason": (
            "historical v39b unseen-500 evaluation window; migrated to the "
            "dedicated UNSEEN_ namespace (canonical UNSEEN_20000..20499)"
        ),
    },
    {
        "name": "reserved_16500_17999",
        "seed_prefix": "EXIT_TRAIN_",
        "start": 16500,
        "end": 17999,
        "status": "reserved",
        "reason": "reserved EXIT_TRAIN window",
    },
    {
        "name": "v39c_exit_train",
        "seed_prefix": "EXIT_TRAIN_",
        "start": 18000,
        "end": 19999,
        "status": "reserved",
        "reason": "v39c EXIT_TRAIN generation window",
    },
    {
        "name": EXIT_TRAIN_V39D_WINDOW_NAME,
        "seed_prefix": "EXIT_TRAIN_",
        "start": EXIT_TRAIN_V39D_START,
        "end": EXIT_TRAIN_V39D_END,
        "status": "reserved",
        "reason": "v39d Pure-RL VSR EXIT_TRAIN generation window",
    },
    {
        "name": "gold_bench_500",
        "seed_prefix": "GOLD_BENCH_",
        "start": 0,
        "end": 499,
        "status": "used",
        "reason": "Gold-500 benchmark namespace",
    },
    {
        "name": "white_bench_100",
        "seed_prefix": "WHITE_BENCH_",
        "start": 0,
        "end": 99,
        "status": "used",
        "reason": "White-100 benchmark namespace",
    },
    {
        "name": "diag_probe_white_100",
        "seed_prefix": "DIAG_PROBE_W_",
        "start": 0,
        "end": 99,
        "status": "used",
        "reason": "White-100 diagnostic probe namespace",
    },
    {
        "name": "stake_diag_100",
        "seed_prefix": "STAKE_DIAG_",
        "start": 0,
        "end": 99,
        "status": "used",
        "reason": "Stake 4-8 diagnostic probe namespace",
    },
    {
        "name": "fsd_bench_500",
        "seed_prefix": "FSD_BENCH_",
        "start": 0,
        "end": 499,
        "status": "reserved",
        "reason": "legacy FSD benchmark namespace",
    },
    {
        "name": "gold_holdout1",
        "seed_prefix": "GOLD_HOLDOUT1_",
        "start": 0,
        "end": 999,
        "status": "sealed",
        "reason": "sealed holdout namespace (Stage D only)",
    },
    {
        "name": "sealed_holdout2",
        "seed_prefix": "SEALED_HOLDOUT2_",
        "start": 0,
        "end": 999,
        "status": "sealed",
        "reason": "sealed holdout namespace (Stage D only)",
    },
    {
        "name": UNSEEN_OFFICIAL_WINDOW_NAME,
        "seed_prefix": UNSEEN_PREFIX,
        "start": UNSEEN_OFFICIAL_START,
        "end": UNSEEN_OFFICIAL_END,
        "status": "reserved",
        "reason": (
            "canonical official unseen-500 promotion window; replaces retired "
            "EXIT_TRAIN_16000..16499"
        ),
    },
)


def _exact_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an exact integer, got {value!r}")
    return int(value)


def _validate_range(
    seeds_start: Any,
    num_seeds: Any,
    *,
    max_index: Any = UNSEEN_INDEX_CEILING,
) -> tuple[int, int]:
    start = _exact_int(seeds_start, "seeds_start")
    count = _exact_int(num_seeds, "num_seeds")
    if max_index is None:
        max_idx = UNSEEN_INDEX_CEILING
    else:
        max_idx = _exact_int(max_index, "max_index")
    if start < UNSEEN_MIN_INDEX:
        raise ValueError(
            f"seeds_start={start} below UNSEEN minimum {UNSEEN_MIN_INDEX}"
        )
    if count <= 0:
        raise ValueError(f"num_seeds must be > 0, got {count}")
    if max_idx < UNSEEN_MIN_INDEX or max_idx > UNSEEN_INDEX_CEILING:
        raise ValueError(
            f"max_index must be in {UNSEEN_MIN_INDEX}..{UNSEEN_INDEX_CEILING}, "
            f"got {max_idx}"
        )
    end = start + count - 1
    if end > UNSEEN_INDEX_CEILING:
        raise ValueError(
            f"UNSEEN window {start}..{end} exceeds max index {UNSEEN_INDEX_CEILING}"
        )
    if end > max_idx:
        raise ValueError(
            f"UNSEEN window {start}..{end} exceeds max index {max_idx}"
        )
    return start, count


def parse_unseen_seed(seed: str) -> int:
    """Parse strict canonical ``UNSEEN_<index>`` seed and return its index."""
    if not isinstance(seed, str):
        raise ValueError(f"UNSEEN seed must be a string, got {type(seed).__name__}")
    s = seed
    upper = s.upper()
    for marker in FORBIDDEN_UNSEEN_SEED_MARKERS:
        if marker in upper:
            raise ValueError(
                f"Refusing forbidden namespace marker {marker!r} in UNSEEN seed {s!r}"
            )
    if not s.startswith(UNSEEN_PREFIX):
        raise ValueError(
            f"Seed {s!r} must use the dedicated {UNSEEN_PREFIX} namespace"
        )
    suffix = s[len(UNSEEN_PREFIX) :]
    if not suffix or not suffix.isascii() or not suffix.isdigit():
        raise ValueError(f"UNSEEN seed {s!r} has a non-numeric index")
    if len(suffix) > 1 and suffix.startswith("0"):
        raise ValueError(
            f"UNSEEN seed {s!r} must use canonical integer formatting"
        )
    idx = int(suffix)
    if idx > UNSEEN_INDEX_CEILING:
        raise ValueError(
            f"UNSEEN seed {s!r} index {idx} exceeds ceiling {UNSEEN_INDEX_CEILING}"
        )
    return idx


def format_unseen_seed(index: int) -> str:
    """Format a canonical ``UNSEEN_<index>`` seed ID."""
    idx = _exact_int(index, "unseen seed index")
    if idx < UNSEEN_MIN_INDEX or idx > UNSEEN_INDEX_CEILING:
        raise ValueError(
            f"UNSEEN index must be in {UNSEEN_MIN_INDEX}..{UNSEEN_INDEX_CEILING}, "
            f"got {idx}"
        )
    return f"{UNSEEN_PREFIX}{idx}"


def unseen_seeds(
    seeds_start: int,
    num_seeds: int,
    *,
    max_index: int = UNSEEN_INDEX_CEILING,
) -> list[str]:
    """Return a validated contiguous list of canonical ``UNSEEN_`` seed IDs."""
    start, count = _validate_range(seeds_start, num_seeds, max_index=max_index)
    return [format_unseen_seed(idx) for idx in range(start, start + count)]


class SeedWindowRegistry:
    """Reserved/used seed window registry with strict validation APIs."""

    def __init__(
        self,
        entries: Iterable[Mapping[str, Any]] | None = None,
        *,
        include_defaults: bool = True,
    ) -> None:
        self._entries: dict[str, dict[str, Any]] = {}
        if include_defaults:
            for entry in DEFAULT_SEED_WINDOWS:
                self._register(dict(entry))
        if entries is not None:
            for entry in entries:
                self._register(dict(entry))

    def _register(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        name = str(entry.get("name", "")).strip()
        seed_prefix = str(entry.get("seed_prefix", "")).strip()
        if not name:
            raise ValueError("seed window name must be non-empty")
        if not seed_prefix:
            raise ValueError(f"seed window {name!r} seed_prefix must be non-empty")
        start = _exact_int(entry.get("start"), "window start")
        end = _exact_int(entry.get("end"), "window end")
        if start < 0 or end < start:
            raise ValueError(
                f"seed window {name!r} has invalid range {start}..{end}"
            )
        status = str(entry.get("status", "reserved")).strip().lower()
        if status not in WINDOW_STATUSES:
            raise ValueError(
                f"seed window {name!r} has unknown status {status!r}; "
                f"expected one of {WINDOW_STATUSES}"
            )
        metadata = entry.get("metadata")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise ValueError(
                f"seed window {name!r} metadata must be an object, "
                f"got {type(metadata).__name__}"
            )
        return self._add(
            name=name,
            seed_prefix=seed_prefix,
            start=start,
            end=end,
            status=status,
            reason=str(entry.get("reason", "")),
            metadata=metadata,
        )

    def _add(
        self,
        *,
        name: str,
        seed_prefix: str,
        start: int,
        end: int,
        status: str,
        reason: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if name in self._entries:
            raise ValueError(f"seed window name {name!r} is already registered")
        record = {
            "name": name,
            "seed_prefix": seed_prefix,
            "start": int(start),
            "end": int(end),
            "status": status,
            "reason": reason,
        }
        if metadata is not None:
            record["metadata"] = dict(metadata)
        self._entries[name] = record
        return dict(record)

    def list_windows(
        self,
        *,
        seed_prefix: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        rows = [dict(entry) for entry in self._entries.values()]
        if seed_prefix is not None:
            rows = [r for r in rows if r["seed_prefix"] == str(seed_prefix)]
        if status is not None:
            status_s = str(status).strip().lower()
            rows = [r for r in rows if r["status"] == status_s]
        rows.sort(key=lambda r: (r["seed_prefix"], r["start"], r["end"], r["name"]))
        return rows

    def lookup(self, name: str) -> dict[str, Any] | None:
        entry = self._entries.get(str(name))
        return dict(entry) if entry is not None else None

    def find_window_for_seed(self, seed: str) -> dict[str, Any] | None:
        s = str(seed)
        prefixes = sorted(
            {str(e["seed_prefix"]) for e in self._entries.values()},
            key=len,
            reverse=True,
        )
        matched_prefix = next((p for p in prefixes if s.startswith(p)), None)
        if matched_prefix is None:
            return None
        suffix = s[len(matched_prefix) :]
        if not suffix or not suffix.isascii() or not suffix.isdigit():
            return None
        idx = int(suffix)
        for entry in sorted(
            self._entries.values(),
            key=lambda e: (e["seed_prefix"], e["start"], e["end"], e["name"]),
        ):
            if (
                entry["seed_prefix"] == matched_prefix
                and int(entry["start"]) <= idx <= int(entry["end"])
            ):
                return dict(entry)
        return None

    def overlapping_windows(
        self,
        start: int,
        end: int,
        *,
        seed_prefix: str | None = None,
    ) -> list[dict[str, Any]]:
        rows = []
        for entry in self._entries.values():
            if seed_prefix is not None and entry["seed_prefix"] != str(seed_prefix):
                continue
            e_start = int(entry["start"])
            e_end = int(entry["end"])
            if start <= e_end and e_start <= end:
                rows.append(dict(entry))
        rows.sort(key=lambda r: (r["seed_prefix"], r["start"], r["end"], r["name"]))
        return rows

    def reserve(
        self,
        name: str,
        seeds_start: int,
        num_seeds: int,
        *,
        seed_prefix: str = UNSEEN_PREFIX,
        status: str = "reserved",
        reason: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        name_s = str(name).strip()
        if not name_s:
            raise ValueError("reserved window name must be non-empty")
        if name_s in self._entries:
            raise ValueError(f"seed window name {name_s!r} is already registered")
        prefix = str(seed_prefix)
        if prefix != UNSEEN_PREFIX:
            raise ValueError(
                f"only {UNSEEN_PREFIX} windows may be reserved for unseen "
                f"evaluation, got {prefix!r}"
            )
        start, count = _validate_range(seeds_start, num_seeds)
        end = start + count - 1
        overlaps = self.overlapping_windows(start, end)
        if overlaps:
            first = overlaps[0]
            raise ValueError(
                f"UNSEEN window {prefix}{start}..{end} overlaps registered window "
                f"{first['name']} ({first['seed_prefix']}{first['start']}.."
                f"{first['end']}, status={first['status']})"
            )
        status_s = str(status).strip().lower()
        if status_s not in WINDOW_STATUSES:
            raise ValueError(
                f"unknown seed window status {status!r}; expected {WINDOW_STATUSES}"
            )
        if metadata is not None and not isinstance(metadata, Mapping):
            raise ValueError(
                f"seed window {name_s!r} metadata must be an object, "
                f"got {type(metadata).__name__}"
            )
        return self._add(
            name=name_s,
            seed_prefix=prefix,
            start=start,
            end=end,
            status=status_s,
            reason=str(reason),
            metadata=metadata,
        )

    def _set_status(
        self, name: str, status: str, *, reason: str | None = None
    ) -> dict[str, Any]:
        entry = self._entries.get(str(name))
        if entry is None:
            raise ValueError(f"unknown seed window name {name!r}")
        status_s = str(status).strip().lower()
        if status_s not in WINDOW_STATUSES:
            raise ValueError(
                f"unknown seed window status {status!r}; expected {WINDOW_STATUSES}"
            )
        entry["status"] = status_s
        if reason is not None:
            entry["reason"] = str(reason)
        return dict(entry)

    def mark_used(self, name: str) -> dict[str, Any]:
        return self._set_status(name, "used")

    def apply_state_entry(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        """Apply persisted state entry: override same-range window or add UNSEEN."""
        if not isinstance(entry, Mapping):
            raise ValueError("state window entry must be an object")
        name = str(entry.get("name", "")).strip()
        if not name:
            raise ValueError("state window name must be non-empty")
        seed_prefix = str(entry.get("seed_prefix", "")).strip()
        if not seed_prefix:
            raise ValueError(f"state window {name!r} seed_prefix must be non-empty")
        start = _exact_int(entry.get("start"), "state window start")
        end = _exact_int(entry.get("end"), "state window end")
        if start < 0 or end < start:
            raise ValueError(
                f"state window {name!r} has invalid range {start}..{end}"
            )
        status = str(entry.get("status", "reserved")).strip().lower()
        if status not in WINDOW_STATUSES:
            raise ValueError(
                f"state window {name!r} has unknown status {status!r}; "
                f"expected {WINDOW_STATUSES}"
            )
        reason = str(entry.get("reason", ""))
        metadata = entry.get("metadata")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise ValueError(
                f"state window {name!r} metadata must be an object, "
                f"got {type(metadata).__name__}"
            )
        existing = self._entries.get(name)
        if existing is not None:
            existing_key = (
                str(existing["seed_prefix"]),
                int(existing["start"]),
                int(existing["end"]),
            )
            if existing_key != (seed_prefix, start, end):
                raise ValueError(
                    f"state window {name!r} {seed_prefix}{start}..{end} conflicts "
                    f"with registered range {existing['seed_prefix']}"
                    f"{existing['start']}..{existing['end']}"
                )
            return self._set_status(
                name, status, reason=reason if reason else str(existing["reason"])
            )
        if seed_prefix != UNSEEN_PREFIX:
            raise ValueError(
                f"state file may only add {UNSEEN_PREFIX} windows, got {seed_prefix!r}"
            )
        overlaps = self.overlapping_windows(start, end)
        if overlaps:
            first = overlaps[0]
            raise ValueError(
                f"state window {name!r} {seed_prefix}{start}..{end} overlaps "
                f"registered window {first['name']} "
                f"({first['seed_prefix']}{first['start']}..{first['end']}, "
                f"status={first['status']})"
            )
        return self._add(
            name=name,
            seed_prefix=seed_prefix,
            start=start,
            end=end,
            status=status,
            reason=reason,
            metadata=metadata,
        )

    def validate_unseen_window(
        self,
        seeds_start: int,
        num_seeds: int,
        *,
        max_index: int = UNSEEN_INDEX_CEILING,
        allow_used: bool = False,
        require_registered: bool = False,
    ) -> tuple[int, int]:
        start, count = _validate_range(
            seeds_start, num_seeds, max_index=max_index
        )
        end = start + count - 1
        overlaps = self.overlapping_windows(start, end)
        matched_reserved = False
        for entry in overlaps:
            entry_status = str(entry["status"])
            entry_prefix = str(entry["seed_prefix"])
            e_start = int(entry["start"])
            e_end = int(entry["end"])
            if entry_status == "retired":
                raise ValueError(
                    f"UNSEEN window {start}..{end} overlaps retired window "
                    f"{entry['name']} ({entry_prefix}{e_start}..{e_end}): "
                    f"{entry['reason']}"
                )
            if entry_status == "sealed":
                raise ValueError(
                    f"UNSEEN window {start}..{end} overlaps sealed holdout window "
                    f"{entry['name']} ({entry_prefix}{e_start}..{e_end})"
                )
            if entry_status == "used":
                if allow_used:
                    continue
                raise ValueError(
                    f"UNSEEN window {start}..{end} overlaps/reuses used window "
                    f"{entry['name']} ({entry_prefix}{e_start}..{e_end}); "
                    "reserve a fresh UNSEEN window"
                )
            if entry_status == "reserved":
                if entry_prefix == UNSEEN_PREFIX and start >= e_start and end <= e_end:
                    matched_reserved = True
                    continue
                raise ValueError(
                    f"UNSEEN window {start}..{end} overlaps reserved window "
                    f"{entry['name']} ({entry_prefix}{e_start}..{e_end}, "
                    f"status=reserved)"
                )
        if require_registered and not matched_reserved:
            raise ValueError(
                f"UNSEEN window {start}..{end} is not registered; reserve it "
                "with reserve_unseen_window before official evaluation"
            )
        return start, count

    def snapshot(self) -> list[dict[str, Any]]:
        return self.list_windows()


_DEFAULT_REGISTRY = SeedWindowRegistry()


def default_registry() -> SeedWindowRegistry:
    """Return the process-wide default registry (pre-populated canonical windows)."""
    return _DEFAULT_REGISTRY


def new_registry(*, include_defaults: bool = True) -> SeedWindowRegistry:
    """Create an isolated registry instance (useful for tests/reservation flows)."""
    return SeedWindowRegistry(include_defaults=include_defaults)


def _resolve_registry(registry: SeedWindowRegistry | None) -> SeedWindowRegistry:
    if registry is None:
        return _DEFAULT_REGISTRY
    if not isinstance(registry, SeedWindowRegistry):
        raise ValueError(
            f"registry must be a SeedWindowRegistry, got {type(registry).__name__}"
        )
    return registry


def list_seed_windows(
    *,
    seed_prefix: str | None = None,
    status: str | None = None,
    registry: SeedWindowRegistry | None = None,
) -> list[dict[str, Any]]:
    return _resolve_registry(registry).list_windows(
        seed_prefix=seed_prefix, status=status
    )


def lookup_seed_window(
    name: str,
    *,
    registry: SeedWindowRegistry | None = None,
) -> dict[str, Any] | None:
    return _resolve_registry(registry).lookup(name)


def find_window_for_seed(
    seed: str,
    *,
    registry: SeedWindowRegistry | None = None,
) -> dict[str, Any] | None:
    return _resolve_registry(registry).find_window_for_seed(seed)


def reserve_unseen_window(
    name: str,
    seeds_start: int,
    num_seeds: int,
    *,
    status: str = "reserved",
    reason: str = "",
    metadata: Mapping[str, Any] | None = None,
    registry: SeedWindowRegistry | None = None,
) -> dict[str, Any]:
    """Reserve a fresh, non-overlapping ``UNSEEN_`` window in the registry."""
    return _resolve_registry(registry).reserve(
        name,
        seeds_start,
        num_seeds,
        seed_prefix=UNSEEN_PREFIX,
        status=status,
        reason=reason,
        metadata=metadata,
    )


def mark_seed_window_used(
    name: str,
    *,
    registry: SeedWindowRegistry | None = None,
) -> dict[str, Any]:
    return _resolve_registry(registry).mark_used(name)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_json(
        path,
        payload,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        trailing_newline=True,
        use_mkstemp=False,
        fsync_dir=True,
    )


def registry_state_payload(
    registry: SeedWindowRegistry | None = None,
) -> dict[str, Any]:
    """Serialize non-default registry changes to a JSON-safe state payload."""
    reg = _resolve_registry(registry)
    default_by_name = {str(e["name"]): e for e in DEFAULT_SEED_WINDOWS}
    keys = ("name", "seed_prefix", "start", "end", "status", "reason", "metadata")
    changes: list[dict[str, Any]] = []
    for entry in reg.list_windows():
        base = default_by_name.get(str(entry["name"]))
        if base is None or any(entry.get(k) != base.get(k) for k in keys):
            changes.append({k: entry[k] for k in keys if k in entry})
    return {
        "schema": SEED_REGISTRY_STATE_SCHEMA,
        "windows": changes,
    }


def load_registry_state(
    path: str | Path,
    *,
    include_defaults: bool = True,
) -> SeedWindowRegistry:
    """Load defaults + optional persisted JSON state (does not mutate defaults)."""
    reg = SeedWindowRegistry(include_defaults=include_defaults)
    p = Path(path)
    if not p.exists():
        return reg
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"failed to read seed registry state {p.name}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    try:
        raw = json.loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(
            f"seed registry state {p.name}: invalid JSON: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ValueError(
            f"seed registry state {p.name}: root must be a JSON object "
            f"(got {type(raw).__name__})"
        )
    schema = raw.get("schema")
    if schema != SEED_REGISTRY_STATE_SCHEMA:
        raise ValueError(
            f"seed registry state {p.name}: unsupported schema {schema!r}; "
            f"expected {SEED_REGISTRY_STATE_SCHEMA!r}"
        )
    windows = raw.get("windows")
    if not isinstance(windows, list):
        raise ValueError(
            f"seed registry state {p.name}: windows must be a JSON list"
        )
    for idx, item in enumerate(windows):
        try:
            reg.apply_state_entry(item)
        except ValueError as exc:
            raise ValueError(
                f"seed registry state {p.name} windows[{idx}]: {exc}"
            ) from exc
    return reg


def save_registry_state(
    path: str | Path,
    registry: SeedWindowRegistry | None = None,
) -> dict[str, Any]:
    """Atomically write non-default registry changes to ``path``."""
    payload = registry_state_payload(registry)
    _atomic_write_json(Path(path), payload)
    return payload


def reserve_unseen_window_in_state(
    path: str | Path,
    name: str,
    seeds_start: int,
    num_seeds: int,
    *,
    reason: str = "",
) -> dict[str, Any]:
    """Reserve a fresh UNSEEN window in ``path`` state and persist atomically."""
    reg = load_registry_state(path)
    entry = reg.reserve(
        name,
        seeds_start,
        num_seeds,
        seed_prefix=UNSEEN_PREFIX,
        status="reserved",
        reason=reason,
    )
    save_registry_state(path, reg)
    return entry


def record_unseen_window_used_in_state(
    path: str | Path,
    *,
    seeds_start: int,
    num_seeds: int,
    name: str | None = None,
) -> dict[str, Any]:
    """Mark the exact registered UNSEEN window as used in persisted state.

    Reloads the state file first so existing entries are preserved (no-clobber),
    verifies the exact window is still ``reserved``, then atomically writes back.
    """
    start, count = _validate_range(seeds_start, num_seeds)
    end = start + count - 1
    reg = load_registry_state(path)
    exact = [
        entry
        for entry in reg.overlapping_windows(start, end)
        if str(entry["seed_prefix"]) == UNSEEN_PREFIX
        and int(entry["start"]) == start
        and int(entry["end"]) == end
        and (name is None or str(entry["name"]) == str(name))
    ]
    if len(exact) != 1:
        raise ValueError(
            f"cannot record used window {UNSEEN_PREFIX}{start}..{end} in "
            f"{Path(path).name}: no unique exact registered UNSEEN window"
        )
    entry = exact[0]
    if str(entry["status"]) != "reserved":
        raise ValueError(
            f"cannot record used window {entry['name']!r} in {Path(path).name}: "
            f"status={entry['status']} (must be reserved)"
        )
    updated = reg._set_status(str(entry["name"]), "used")
    save_registry_state(path, reg)
    return updated


def next_unseen_window(
    num_seeds: int = UNSEEN_OFFICIAL_NUM_SEEDS,
    *,
    start_min: int = UNSEEN_MIN_INDEX,
    registry: SeedWindowRegistry | None = None,
) -> tuple[int, int]:
    """Return the first available free ``(start, count)`` UNSEEN window."""
    reg = _resolve_registry(registry)
    count = _exact_int(num_seeds, "num_seeds")
    if count <= 0:
        raise ValueError(f"num_seeds must be > 0, got {count}")
    start = _exact_int(start_min, "start_min")
    if start < UNSEEN_MIN_INDEX:
        raise ValueError(f"start_min must be >= {UNSEEN_MIN_INDEX}, got {start}")
    all_entries = reg.list_windows()
    while True:
        end = start + count - 1
        if end > UNSEEN_INDEX_CEILING:
            raise ValueError("no free UNSEEN window below the seed index ceiling")
        overlaps = [e for e in all_entries if start <= e["end"] and e["start"] <= end]
        if not overlaps:
            return start, count
        start = max(int(e["end"]) for e in overlaps) + 1


def validate_unseen_window(
    seeds_start: int,
    num_seeds: int,
    *,
    max_index: int = UNSEEN_INDEX_CEILING,
    allow_used: bool = False,
    require_registered: bool = False,
    registry: SeedWindowRegistry | None = None,
) -> tuple[int, int]:
    """Validate a ``UNSEEN_`` window against namespace bounds and registry."""
    return _resolve_registry(registry).validate_unseen_window(
        seeds_start,
        num_seeds,
        max_index=max_index,
        allow_used=allow_used,
        require_registered=require_registered,
    )


def validate_unseen_seed(
    seed: str,
    *,
    max_index: int = UNSEEN_INDEX_CEILING,
    check_registry: bool = False,
    allow_used: bool = False,
    registry: SeedWindowRegistry | None = None,
) -> str:
    """Validate one canonical ``UNSEEN_<index>`` seed ID."""
    idx = parse_unseen_seed(seed)
    max_idx = _exact_int(max_index, "max_index")
    if idx > max_idx:
        raise ValueError(f"UNSEEN seed {seed!r} index {idx} exceeds max index {max_idx}")
    if check_registry:
        validate_unseen_window(
            idx,
            1,
            max_index=max_idx,
            allow_used=allow_used,
            registry=registry,
        )
    return str(seed)


def validate_unseen_seed_ids(
    seed_ids: Sequence[str] | Iterable[str],
    *,
    max_index: int = UNSEEN_INDEX_CEILING,
    check_registry: bool = False,
    allow_used: bool = False,
    registry: SeedWindowRegistry | None = None,
) -> None:
    for raw in seed_ids:
        validate_unseen_seed(
            str(raw),
            max_index=max_index,
            check_registry=check_registry,
            allow_used=allow_used,
            registry=registry,
        )


def validate_eval_seed_window(
    seed_prefix: str,
    seed_start: int,
    num_games: int,
    *,
    registry: SeedWindowRegistry | None = None,
) -> None:
    """Validate evaluation seed window; only special-cases the UNSEEN_ namespace.

    GOLD_BENCH_ / WHITE_BENCH_ / EXIT_TRAIN_ / TEST / diagnostic namespaces keep
    their historical behavior (sealed-holdout guards remain in postmortem/eval).
    """
    prefix = str(seed_prefix)
    if prefix == UNSEEN_PREFIX:
        validate_unseen_window(seed_start, num_games, registry=registry)


def validate_multideck_cell(deck: str, stake: int) -> tuple[str, int]:
    """Validate a multi-deck evaluation cell ``(deck, stake)`` identifier."""
    deck_s = str(deck or "").strip()
    if not deck_s:
        raise ValueError("multi-deck cell deck must be non-empty")
    if isinstance(stake, bool) or not isinstance(stake, int):
        raise ValueError(f"multi-deck cell stake must be an integer, got {stake!r}")
    if not 1 <= int(stake) <= 8:
        raise ValueError(f"multi-deck cell stake must be in 1..8, got {stake}")
    return deck_s, int(stake)


def multideck_cell_key(deck: str, stake: int, seed: str) -> str:
    """Canonical ``(deck,stake,seed)`` pairing key for multi-deck eval outputs."""
    deck_s, stake_i = validate_multideck_cell(deck, stake)
    seed_s = str(seed or "").strip()
    if not seed_s:
        raise ValueError("multi-deck cell seed must be non-empty")
    return f"{deck_s}|{stake_i}|{seed_s}"


def validate_multideck_eval_seed_window(
    seed_prefix: str,
    seed_start: int,
    num_games: int,
    *,
    deck: str,
    stake: int,
    registry: SeedWindowRegistry | None = None,
) -> None:
    """Validate a multi-deck cell window on the 24000+ ``UNSEEN_`` reserve.

    Read-only: never reserves or consumes a window. Callers explicitly manage
    reservation through ``reserve_unseen_window`` / registry state APIs.
    """
    prefix = str(seed_prefix)
    if prefix != UNSEEN_PREFIX:
        raise ValueError(
            f"multi-deck evaluation requires the dedicated {UNSEEN_PREFIX} "
            f"namespace, got {prefix!r}"
        )
    validate_multideck_cell(deck, stake)
    start = _exact_int(seed_start, "seeds_start")
    if start < MULTIDECK_UNSEEN_MIN_START:
        raise ValueError(
            f"multi-deck evaluation window start {start} must be >= "
            f"{MULTIDECK_UNSEEN_MIN_START} (keeps legacy Red windows fixed)"
        )
    validate_eval_seed_window(prefix, start, num_games, registry=registry)


def validate_promotion_seed_window(
    seed_prefix: str,
    seeds_start: int,
    num_seeds: int,
    *,
    registry: SeedWindowRegistry | None = None,
) -> tuple[int, int]:
    """Validate exact official promotion window contract.

    Official promotion requires the dedicated ``UNSEEN_`` namespace and an
    exact, registered, non-used/non-retired ``UNSEEN_`` window (default
    ``official_unseen_500`` = ``UNSEEN_20000..20499``). Legacy prefixes,
    unregistered windows, subsets, retired history, and reserved overlaps are
    rejected. Non-promotion legacy comparisons/evals are unaffected.
    """
    prefix = str(seed_prefix)
    if prefix != UNSEEN_PREFIX:
        extra = ""
        if prefix == HISTORICAL_UNSEEN_PREFIX:
            extra = (
                " The historical EXIT_TRAIN_16000..16499 unseen window is "
                "retired; migrate to --seed-prefix UNSEEN_ --seeds-start "
                f"{UNSEEN_OFFICIAL_START} (official window "
                f"{UNSEEN_PREFIX}{UNSEEN_OFFICIAL_START}..{UNSEEN_OFFICIAL_END})."
            )
        raise ValueError(
            f"official promotion requires the dedicated {UNSEEN_PREFIX} "
            f"namespace (official window {UNSEEN_PREFIX}"
            f"{UNSEEN_OFFICIAL_START}..{UNSEEN_OFFICIAL_END}); got seed prefix "
            f"{prefix!r}.{extra} See docs/UNSEEN_SEED_REGISTRY.md"
        )
    start, count = _validate_range(seeds_start, num_seeds)
    end = start + count - 1
    reg = _resolve_registry(registry)
    reg.validate_unseen_window(
        start,
        count,
        allow_used=False,
        require_registered=True,
    )
    exact = [
        entry
        for entry in reg.overlapping_windows(start, end)
        if str(entry["seed_prefix"]) == UNSEEN_PREFIX
        and int(entry["start"]) == start
        and int(entry["end"]) == end
    ]
    if not exact:
        raise ValueError(
            f"official promotion window {UNSEEN_PREFIX}{start}..{end} must "
            f"exactly match a registered {UNSEEN_PREFIX} window (official "
            f"window {UNSEEN_PREFIX}{UNSEEN_OFFICIAL_START}.."
            f"{UNSEEN_OFFICIAL_END}); reserve a fresh window first"
        )
    entry = exact[0]
    if str(entry["status"]) != "reserved":
        raise ValueError(
            f"official promotion window {entry['name']!r} "
            f"({UNSEEN_PREFIX}{start}..{end}) is not available: "
            f"status={entry['status']}"
        )
    return start, count
