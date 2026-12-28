"""Public-state physics_summary perturbation, parity, non-leakage, and skip tests.

R1 audit test layers:
- L1: single public-field perturbation -> exact expected slot delta and all other
  slots unchanged (supported snapshot slots 33..49; Wave 3 H3 slots 50..63 are
  documented as skipped until their public fields are activated).
- L2: deterministic exact 64-dim summary from fixed combat/boss/probe hints.
- P: Rust<->Python 64-dim ``physics_summary`` f32 parity through the native
  ``physics_summary_json`` helper, including default no-boss detail,
  Needle/Burglar upcoming-boss detail, and the zero ProbePhysicsDetail native
  contract alongside the live Python probe-detail encoding.
- N: hidden-state / RNG keys do not affect the public summary or probe detail.
- H: combat/boss/probe ``None`` still fills snapshot-based features.
- S: synthetic model physics-skip weight sensitivity (linear delta / zero delta).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import struct
import unittest
from pathlib import Path
from typing import Any, Callable

from balatro_fsd.strategy.combat_physics import (
    build_physics_summary_py,
    compute_physics_probe_py,
    estimate_boss_impact_py,
)
from balatro_fsd.training.token_encoder import (
    PHYSICS_SUMMARY_DIM,
    PHYSICS_SUMMARY_FIELDS,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None

try:
    from balatro_fsd import _native as _native_module
except Exception:  # pragma: no cover - native module is built separately
    _native_module = None
HAS_NATIVE_PHYSICS = _native_module is not None and hasattr(
    _native_module, "physics_summary_json"
)

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"

H3_SKIP_REASON = (
    "Wave 3 H3 activation: reserved_50..63 are not implemented yet; current "
    "physics_summary keeps slots 50..63 at 0.0. This test auto-activates once "
    "PHYSICS_SUMMARY_FIELDS[50:64] are renamed/filled with the documented H3 "
    "public-state features."
)


def _f32(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return float(struct.unpack("<f", struct.pack("<f", float(value)))[0])


def _f32_bits(value: float) -> bytes:
    return struct.pack("<f", float(value))


def _clamp(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _expected_slot(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return _f32(_clamp(float(value), -10.0, 10.0))


def _log1p_scaled(value: float, scale: float) -> float:
    return math.log1p(max(0.0, float(value))) / scale


def _fixture_snapshot(name: str) -> dict[str, Any]:
    payload = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return copy.deepcopy(payload["snapshot"])


def _with_explicit_legacy_defaults(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Fixture snapshots omit interest/rental keys; Rust serde defaults are 1/3."""
    out = copy.deepcopy(snapshot)
    if out.get("interest_amount") is None:
        out["interest_amount"] = 1
    if out.get("rental_rate") is None:
        out["rental_rate"] = 3
    return out


def _joker(
    key: str = "j_joker",
    *,
    index: int = 0,
    rental: bool = False,
    perishable: bool = False,
    perish_tally: float = 0.0,
    eternal: bool = False,
    chips: float = 0.0,
    mult: float = 0.0,
    x_mult: float = 1.0,
) -> dict[str, Any]:
    return {
        "index": index,
        "sort_id": index + 1,
        "key": key,
        "name": key,
        "edition": None,
        "sell_cost": 2,
        "eternal": eternal,
        "perishable": perishable,
        "rental": rental,
        "debuffed": False,
        "chips_val": float(chips),
        "mult_val": float(mult),
        "x_mult_val": float(x_mult),
        "is_scaling": False,
        "scaling_counter": 0.0,
        "perish_tally": float(perish_tally),
    }


def _consumable(index: int = 0, key: str = "c_strength") -> dict[str, Any]:
    return {
        "index": index,
        "sort_id": 50 + index,
        "key": key,
        "name": "Strength",
        "set": "Tarot",
        "sell_cost": 1,
    }


def _base_public_snapshot() -> dict[str, Any]:
    """Public snapshot with supported fields populated and H3 fields neutral.

    H3 neutral settings keep all derived H3 slots (50..63) at exactly 0.0 so
    perturbations of supported fields 33..49 do not also move H3 slots once
    Wave 3 H3 is active.
    """
    snap = _fixture_snapshot("selecting_hand")
    snap.update(
        {
            "phase": "selecting_hand",
            "hands_left": 2,
            "discards_left": 1,
            "chips": 0.0,
            "blind_chips": 1000.0,
            "dollars": 37,
            "interest_amount": 2,
            "rental_rate": 5,
            "interest_cap": 0,
            "free_rerolls": 0,
            "reroll_cost": 0,
            "shop_free": False,
            "pack_choices_left": 0,
            "hand_size": 0,
            "consumable_limit": 0,
            "consumables": [],
            "no_interest": False,
            "joker_limit": 5,
            "jokers": [],
            "round_idol_suit": "Hearts",
            "round_idol_rank": "Ace",
            "round_mail_rank": "10",
            "round_ancient_suit": "Spades",
            "round_castle_suit": "Clubs",
        }
    )
    snap["blind"] = {
        "key": "bl_mouth",
        "name": "The Mouth",
        "slot": "Boss",
        "chips_required": 1000.0,
        "is_boss": True,
        "disabled": False,
        "mouth_hand": "Flush",
        "eye_hands": ["Pair", "Flush"],
    }
    return snap


def _base_h3_snapshot() -> dict[str, Any]:
    snap = _base_public_snapshot()
    snap.update(
        {
            "interest_amount": 1,
            "rental_rate": 3,
            "interest_cap": 25,
            "dollars": 20,
            "no_interest": False,
            "free_rerolls": 0,
            "reroll_cost": 5,
            "shop_free": False,
            "pack_choices_left": 0,
            "hand_size": 8,
            "consumable_limit": 2,
            "consumables": [],
            "jokers": [],
        }
    )
    return snap


def _summary(
    snapshot: dict[str, Any],
    combat: dict[str, Any] | None = None,
    play_summary: dict[str, Any] | None = None,
    boss_detail: dict[str, Any] | None = None,
    probe_detail: dict[str, Any] | None = None,
) -> list[float]:
    return build_physics_summary_py(
        snapshot, combat, play_summary, boss_detail, probe_detail
    )


def _expected_h3_slots(snapshot: dict[str, Any]) -> dict[int, float]:
    """H3 concrete slot map (R1 audit) for future Wave 3 activation."""
    slots: dict[int, float] = {}
    jokers = [j for j in (snapshot.get("jokers") or []) if isinstance(j, dict)]
    rentals = [j for j in jokers if j.get("rental")]
    perishables = [j for j in jokers if j.get("perishable")]
    rental_count = len(rentals)
    rental_rate = float(snapshot.get("rental_rate") or 0.0)
    slots[50] = (
        _clamp(rental_count * max(rental_rate, 0.0), 0.0, 30.0) / 10.0
    )
    tallies = [
        float(j.get("perish_tally", 0.0) or 0.0) for j in perishables
    ]
    slots[51] = (
        1.0 if any(0.0 < tally <= 1.0 for tally in tallies) else 0.0
    )
    slots[52] = _clamp(float(rental_count), 0.0, 10.0) / 5.0
    slots[53] = _clamp(float(len(perishables)), 0.0, 10.0) / 5.0
    slots[54] = (
        0.0
        if not tallies
        else _clamp(min(tallies), 0.0, 5.0) / 5.0
    )

    no_interest = bool(snapshot.get("no_interest", False))
    interest_cap = float(snapshot.get("interest_cap", 0) or 0.0)
    interest_amount = float(snapshot.get("interest_amount", 0) or 0.0)
    dollars = float(snapshot.get("dollars", 0) or 0.0)
    if no_interest or interest_cap <= 0.0:
        held = 0.0
    else:
        cap_ticks = interest_cap / 5.0
        ticks = min(math.floor(max(dollars, 0.0) / 5.0), cap_ticks)
        held = interest_amount * ticks
    slots[55] = _clamp(held, 0.0, 20.0) / 10.0
    slots[56] = 1.0 if no_interest else 0.0
    slots[57] = _clamp(interest_cap, 0.0, 200.0) / 100.0
    slots[58] = (
        _clamp(float(snapshot.get("free_rerolls", 0) or 0.0), 0.0, 3.0) / 3.0
    )
    slots[59] = (
        _clamp(float(snapshot.get("reroll_cost", 0) or 0.0), 0.0, 30.0) / 15.0
    )
    slots[60] = 1.0 if snapshot.get("shop_free") else 0.0
    slots[61] = (
        _clamp(float(snapshot.get("pack_choices_left", 0) or 0.0), 0.0, 4.0) / 2.0
    )
    slots[62] = (
        _clamp(float(snapshot.get("hand_size", 0) or 0.0), 0.0, 24.0) / 12.0
    )
    consumable_limit = float(snapshot.get("consumable_limit", 0) or 0.0)
    consumables = snapshot.get("consumables") or []
    free_consumables = max(consumable_limit - len(consumables), 0.0)
    slots[63] = _clamp(free_consumables, 0.0, 8.0) / 4.0
    return {idx: _f32(value) for idx, value in slots.items()}


def _h3_active() -> bool:
    if any(
        not str(name).startswith("reserved_")
        for name in PHYSICS_SUMMARY_FIELDS[50:PHYSICS_SUMMARY_DIM]
    ):
        return True
    return any(value != 0.0 for value in _summary(_base_h3_snapshot())[50:])


def _assert_between(
    testcase: unittest.TestCase,
    before_snapshot: dict[str, Any],
    after_snapshot: dict[str, Any],
    expected_changes: dict[int, tuple[float | None, float]],
    label: str,
) -> None:
    before = _summary(before_snapshot)
    after = _summary(after_snapshot)
    expected = list(before)
    for idx, (old_value, new_value) in expected_changes.items():
        if old_value is not None:
            testcase.assertEqual(
                before[idx],
                _f32(old_value),
                f"{label}: slot {idx} before expected {old_value!r}",
            )
        expected[idx] = _f32(new_value)
    testcase.assertEqual(after, expected, f"{label}: unexpected summary delta")


def _assert_single_perturbation(
    testcase: unittest.TestCase,
    base_snapshot: dict[str, Any],
    mutate: Callable[[dict[str, Any]], None],
    expected_changes: dict[int, tuple[float | None, float]],
    label: str,
) -> None:
    after_snapshot = copy.deepcopy(base_snapshot)
    mutate(after_snapshot)
    _assert_between(testcase, base_snapshot, after_snapshot, expected_changes, label)


def _native_summary(
    snapshot: dict[str, Any], combat: dict[str, Any] | None = None
) -> list[float]:
    assert _native_module is not None
    combat_json = json.dumps(combat) if combat is not None else None
    return [float(v) for v in _native_module.physics_summary_json(json.dumps(snapshot), combat_json)]


def _assert_parity_bits(
    testcase: unittest.TestCase,
    actual: list[float],
    expected: list[float],
    label: str,
) -> None:
    testcase.assertEqual(len(actual), PHYSICS_SUMMARY_DIM, label)
    testcase.assertEqual(len(expected), PHYSICS_SUMMARY_DIM, label)
    for idx, (lhs, rhs) in enumerate(zip(actual, expected, strict=True)):
        if _f32_bits(lhs) != _f32_bits(rhs):
            testcase.fail(
                f"{label}[{idx}]: actual={lhs!r} expected={rhs!r} "
                f"bits={_f32_bits(lhs).hex()} vs {_f32_bits(rhs).hex()}"
            )


class PublicStatePerturbationL1Test(unittest.TestCase):
    def _base(self) -> dict[str, Any]:
        return _base_public_snapshot()

    def _expected_base_slots(self) -> dict[int, float]:
        return {
            33: 1.0,
            34: _f32(0.25),
            35: 1.0,
            36: _f32(14.0 / 14.0),
            37: 1.0,
            38: _f32(10.0 / 14.0),
            39: 1.0,
            40: _f32(1.0),
            41: 1.0,
            42: _f32(0.75),
            43: 1.0,
            44: _f32(6.0 / 11.0),
            45: _f32(2.0 / 12.0),
            46: _f32(2.0 / 25.0),
            47: _f32(5.0 / 10.0),
            48: _f32(37.0 / 100.0),
            49: _f32(5.0 / 8.0),
        }

    def test_l1_supported_base_summary_exact(self) -> None:
        out = _summary(self._base())
        expected = [0.0] * PHYSICS_SUMMARY_DIM
        for idx, value in self._expected_base_slots().items():
            expected[idx] = value
        self.assertEqual(out, expected)

    def test_l1_single_public_field_perturbations_supported_slots(self) -> None:
        base = self._base()
        cases: list[
            tuple[str, Callable[[dict[str, Any]], None], dict[int, tuple[float, float]]]
        ] = [
            (
                "round_idol_suit_value",
                lambda s: s.__setitem__("round_idol_suit", "Spades"),
                {34: (0.25, 1.0)},
            ),
            (
                "round_idol_suit_clear",
                lambda s: s.__setitem__("round_idol_suit", None),
                {33: (1.0, 0.0), 34: (0.25, 0.0)},
            ),
            (
                "round_idol_rank_value",
                lambda s: s.__setitem__("round_idol_rank", "2"),
                {36: (1.0, 2.0 / 14.0)},
            ),
            (
                "round_idol_rank_clear",
                lambda s: s.__setitem__("round_idol_rank", None),
                {35: (1.0, 0.0), 36: (1.0, 0.0)},
            ),
            (
                "round_mail_rank_value",
                lambda s: s.__setitem__("round_mail_rank", "King"),
                {38: (10.0 / 14.0, 13.0 / 14.0)},
            ),
            (
                "round_ancient_suit_value",
                lambda s: s.__setitem__("round_ancient_suit", "Diamonds"),
                {40: (1.0, 0.5)},
            ),
            (
                "round_castle_suit_value",
                lambda s: s.__setitem__("round_castle_suit", "Hearts"),
                {42: (0.75, 0.25)},
            ),
            (
                "blind_mouth_hand_value",
                lambda s: s["blind"].__setitem__("mouth_hand", "Pair"),
                {44: (6.0 / 11.0, 10.0 / 11.0)},
            ),
            (
                "blind_mouth_hand_clear",
                lambda s: s["blind"].__setitem__("mouth_hand", None),
                {43: (1.0, 0.0), 44: (6.0 / 11.0, 0.0)},
            ),
            (
                "blind_eye_hands_clear",
                lambda s: s["blind"].__setitem__("eye_hands", []),
                {45: (2.0 / 12.0, 0.0)},
            ),
            (
                "blind_eye_hands_clamp",
                lambda s: s["blind"].__setitem__("eye_hands", ["Pair"] * 14),
                {45: (2.0 / 12.0, 12.0 / 12.0)},
            ),
            (
                "interest_amount_value",
                lambda s: s.__setitem__("interest_amount", 6),
                {46: (2.0 / 25.0, 6.0 / 25.0)},
            ),
            (
                "interest_amount_negative_clamped",
                lambda s: s.__setitem__("interest_amount", -5),
                {46: (2.0 / 25.0, 0.0)},
            ),
            (
                "rental_rate_zero",
                lambda s: s.__setitem__("rental_rate", 0),
                {47: (5.0 / 10.0, 0.0)},
            ),
            (
                "rental_rate_negative_clamped",
                lambda s: s.__setitem__("rental_rate", -3),
                {47: (5.0 / 10.0, 0.0)},
            ),
            (
                "dollars_value",
                lambda s: s.__setitem__("dollars", 62),
                {48: (37.0 / 100.0, 62.0 / 100.0)},
            ),
            (
                "joker_limit_value",
                lambda s: s.__setitem__("joker_limit", 7),
                {49: (5.0 / 8.0, 7.0 / 8.0)},
            ),
            (
                "joker_added_plain",
                lambda s: s["jokers"].append(_joker("j_joker", index=0)),
                {49: (5.0 / 8.0, 4.0 / 8.0)},
            ),
        ]
        for label, mutate, changes in cases:
            with self.subTest(case=label):
                _assert_single_perturbation(
                    self, base, mutate, changes, f"L1 {label}"
                )


class H3ReservedSlotWave3Test(unittest.TestCase):
    def setUp(self) -> None:
        if not _h3_active():
            self.skipTest(H3_SKIP_REASON)
        self.base = _base_h3_snapshot()

    def test_h3_base_and_clamp_slots_match_documented_map(self) -> None:
        out = _summary(self.base)
        expected = _expected_h3_slots(self.base)
        for idx in range(50, PHYSICS_SUMMARY_DIM):
            self.assertEqual(out[idx], expected[idx], f"base H3 slot {idx}")
        # Spot checks against the H3 spec map.
        self.assertEqual(out[50], _f32(0.0))
        self.assertEqual(out[51], _f32(0.0))
        self.assertEqual(out[52], _f32(0.0))
        self.assertEqual(out[53], _f32(0.0))
        self.assertEqual(out[54], _f32(0.0))
        self.assertEqual(out[55], _f32(0.4))
        self.assertEqual(out[56], _f32(0.0))
        self.assertEqual(out[57], _f32(0.25))
        self.assertEqual(out[58], _f32(0.0))
        self.assertEqual(out[59], _f32(1.0 / 3.0))
        self.assertEqual(out[60], _f32(0.0))
        self.assertEqual(out[61], _f32(0.0))
        self.assertEqual(out[62], _f32(2.0 / 3.0))
        self.assertEqual(out[63], _f32(0.5))

        clamp_snap = copy.deepcopy(self.base)
        clamp_snap["jokers"] = [
            _joker(f"j_rental_{i}", index=i, rental=True) for i in range(12)
        ] + [
            _joker(
                f"j_perish_{i}",
                index=12 + i,
                perishable=True,
                perish_tally=7.0,
            )
            for i in range(12)
        ]
        clamp_snap.update(
            {
                "rental_rate": 3,
                "interest_amount": 10,
                "dollars": 50,
                "interest_cap": 25,
                "free_rerolls": 9,
                "reroll_cost": 99,
                "pack_choices_left": 9,
                "hand_size": 99,
                "consumable_limit": 20,
            }
        )
        clamped = _summary(clamp_snap)
        expected_clamped = _expected_h3_slots(clamp_snap)
        for idx in range(50, PHYSICS_SUMMARY_DIM):
            self.assertEqual(
                clamped[idx], expected_clamped[idx], f"clamped H3 slot {idx}"
            )
        self.assertEqual(clamped[50], _f32(3.0))  # clamp(12*3, 30)/10
        self.assertEqual(clamped[52], _f32(2.0))  # clamp(12, 10)/5
        self.assertEqual(clamped[53], _f32(2.0))  # clamp(12, 10)/5
        self.assertEqual(clamped[54], _f32(1.0))  # clamp(7, 5)/5
        self.assertEqual(clamped[55], _f32(2.0))  # clamp(50, 20)/10
        self.assertEqual(clamped[58], _f32(1.0))
        self.assertEqual(clamped[59], _f32(2.0))
        self.assertEqual(clamped[61], _f32(2.0))
        self.assertEqual(clamped[62], _f32(2.0))
        self.assertEqual(clamped[63], _f32(2.0))

    def test_h3_l1_rental_slots_50_and_52(self) -> None:
        before = copy.deepcopy(self.base)
        before["rental_rate"] = 0
        before["jokers"] = [
            _joker("j_rental_0", index=0, rental=True),
            _joker("j_rental_1", index=1, rental=True),
        ]
        after = copy.deepcopy(before)
        after["rental_rate"] = 3
        _assert_between(
            self,
            before,
            after,
            {47: (0.0, 0.3), 50: (0.0, 0.6)},
            "H3 rental_rate 0 -> 3 with 2 rentals",
        )

        before_neg = copy.deepcopy(before)
        before_neg["rental_rate"] = 5
        after_neg = copy.deepcopy(before_neg)
        after_neg["rental_rate"] = -3
        _assert_between(
            self,
            before_neg,
            after_neg,
            {47: (0.5, 0.0), 50: (1.0, 0.0)},
            "H3 rental_rate negative clamped",
        )

        no_rentals = copy.deepcopy(self.base)
        no_rentals["rental_rate"] = 0
        with_rentals = copy.deepcopy(no_rentals)
        with_rentals["jokers"] = [
            _joker("j_rental_0", index=0, rental=True),
            _joker("j_rental_1", index=1, rental=True),
        ]
        _assert_between(
            self,
            no_rentals,
            with_rentals,
            {49: (5.0 / 8.0, 3.0 / 8.0), 52: (0.0, 0.4)},
            "H3 add 2 rental jokers",
        )

        clamped_rentals = copy.deepcopy(no_rentals)
        clamped_rentals["jokers"] = [
            _joker(f"j_rental_{i}", index=i, rental=True) for i in range(11)
        ]
        clamped_after = copy.deepcopy(clamped_rentals)
        clamped_after["jokers"].append(_joker("j_rental_11", index=11, rental=True))
        _assert_between(
            self,
            clamped_rentals,
            clamped_after,
            {},
            "H3 rental count clamp saturation",
        )
        self.assertEqual(_summary(clamped_after)[52], _f32(2.0))

    def test_h3_l1_perishable_slots_51_53_54(self) -> None:
        snap4 = copy.deepcopy(self.base)
        snap4["jokers"] = [
            _joker("j_perishable", index=0, perishable=True, perish_tally=4.0)
        ]
        before4 = _summary(snap4)
        self.assertEqual(before4[49], _f32(4.0 / 8.0))
        self.assertEqual(before4[51], _f32(0.0))
        self.assertEqual(before4[53], _f32(0.2))
        self.assertEqual(before4[54], _f32(0.8))

        snap3 = copy.deepcopy(snap4)
        snap3["jokers"][0]["perish_tally"] = 3.0
        _assert_between(
            self, snap4, snap3, {54: (0.8, 0.6)}, "H3 perish tally 4 -> 3"
        )
        snap2 = copy.deepcopy(snap3)
        snap2["jokers"][0]["perish_tally"] = 2.0
        _assert_between(
            self, snap3, snap2, {54: (0.6, 0.4)}, "H3 perish tally 3 -> 2"
        )
        snap1 = copy.deepcopy(snap2)
        snap1["jokers"][0]["perish_tally"] = 1.0
        _assert_between(
            self,
            snap2,
            snap1,
            {51: (0.0, 1.0), 54: (0.4, 0.2)},
            "H3 perish tally 2 -> 1",
        )
        snap0 = copy.deepcopy(snap1)
        snap0["jokers"][0]["perish_tally"] = 0.0
        _assert_between(
            self,
            snap1,
            snap0,
            {51: (1.0, 0.0), 54: (0.2, 0.0)},
            "H3 perish tally 1 -> 0",
        )

        snap15 = copy.deepcopy(snap2)
        snap15["jokers"][0]["perish_tally"] = 1.5
        _assert_between(
            self,
            snap2,
            snap15,
            {54: (0.4, 0.3)},
            "H3 perish tally 2 -> 1.5 not expiring yet",
        )
        snap1_from_15 = copy.deepcopy(snap15)
        snap1_from_15["jokers"][0]["perish_tally"] = 1.0
        _assert_between(
            self,
            snap15,
            snap1_from_15,
            {51: (0.0, 1.0), 54: (0.3, 0.2)},
            "H3 perish tally 1.5 -> 1 expiring boundary",
        )

        not_perishable = copy.deepcopy(snap1)
        not_perishable["jokers"][0]["perishable"] = False
        _assert_between(
            self,
            snap1,
            not_perishable,
            {
                51: (1.0, 0.0),
                53: (0.2, 0.0),
                54: (0.2, 0.0),
            },
            "H3 perishable flag off",
        )

        multi_before = copy.deepcopy(self.base)
        multi_before["jokers"] = [
            _joker("j_perish_0", index=0, perishable=True, perish_tally=4.0),
            _joker("j_perish_1", index=1, perishable=True, perish_tally=2.0),
        ]
        before_multi = _summary(multi_before)
        self.assertEqual(before_multi[51], _f32(0.0))
        self.assertEqual(before_multi[53], _f32(0.4))
        self.assertEqual(before_multi[54], _f32(0.4))
        multi_after = copy.deepcopy(multi_before)
        multi_after["jokers"][0]["perish_tally"] = 1.0
        _assert_between(
            self,
            multi_before,
            multi_after,
            {51: (0.0, 1.0), 54: (0.4, 0.2)},
            "H3 perishable min tally with two jokers",
        )

        many_before = copy.deepcopy(self.base)
        many_before["jokers"] = [
            _joker(
                f"j_perish_{i}",
                index=i,
                perishable=True,
                perish_tally=5.0,
            )
            for i in range(12)
        ]
        many_out = _summary(many_before)
        self.assertEqual(many_out[51], _f32(0.0))
        self.assertEqual(many_out[53], _f32(2.0))
        self.assertEqual(many_out[54], _f32(1.0))

    def test_h3_l1_interest_slots_55_56_57(self) -> None:
        cap_binding = copy.deepcopy(self.base)
        cap_binding.update(
            {"dollars": 30, "interest_amount": 1, "interest_cap": 25}
        )
        cap_unbound = copy.deepcopy(cap_binding)
        cap_unbound["interest_cap"] = 50
        _assert_between(
            self,
            cap_binding,
            cap_unbound,
            {55: (0.5, 0.6), 57: (0.25, 0.5)},
            "H3 interest cap binding -> non-binding",
        )
        cap_zero = copy.deepcopy(cap_binding)
        cap_zero["interest_cap"] = 0
        _assert_between(
            self,
            cap_binding,
            cap_zero,
            {55: (0.5, 0.0), 57: (0.25, 0.0)},
            "H3 interest cap zero disables interest",
        )
        no_interest = copy.deepcopy(cap_binding)
        no_interest["no_interest"] = True
        _assert_between(
            self,
            cap_binding,
            no_interest,
            {55: (0.5, 0.0), 56: (0.0, 1.0)},
            "H3 no_interest flag",
        )
        amount_before = copy.deepcopy(self.base)
        amount_after = copy.deepcopy(amount_before)
        amount_after["interest_amount"] = 2
        _assert_between(
            self,
            amount_before,
            amount_after,
            {46: (1.0 / 25.0, 2.0 / 25.0), 55: (0.4, 0.8)},
            "H3 interest_amount 1 -> 2",
        )
        dollars_before = copy.deepcopy(self.base)
        dollars_after = copy.deepcopy(dollars_before)
        dollars_after["dollars"] = 30
        _assert_between(
            self,
            dollars_before,
            dollars_after,
            {48: (20.0 / 100.0, 30.0 / 100.0), 55: (0.4, 0.5)},
            "H3 dollars 20 -> 30 with cap tick binding",
        )
        held_clamp = copy.deepcopy(self.base)
        held_clamp.update(
            {"dollars": 50, "interest_amount": 10, "interest_cap": 25}
        )
        self.assertEqual(_summary(held_clamp)[55], _f32(2.0))

    def test_h3_l1_reroll_shop_pack_hand_consumable_slots_58_63(self) -> None:
        rerolls0 = copy.deepcopy(self.base)
        rerolls1 = copy.deepcopy(rerolls0)
        rerolls1["free_rerolls"] = 1
        _assert_between(
            self,
            rerolls0,
            rerolls1,
            {58: (0.0, 1.0 / 3.0)},
            "H3 free_rerolls 0 -> 1",
        )
        rerolls5 = copy.deepcopy(rerolls1)
        rerolls5["free_rerolls"] = 5
        _assert_between(
            self,
            rerolls1,
            rerolls5,
            {58: (1.0 / 3.0, 1.0)},
            "H3 free_rerolls 1 -> 5 clamp",
        )

        cost5 = copy.deepcopy(self.base)
        cost0 = copy.deepcopy(cost5)
        cost0["reroll_cost"] = 0
        _assert_between(
            self,
            cost5,
            cost0,
            {59: (1.0 / 3.0, 0.0)},
            "H3 reroll_cost 5 -> 0",
        )
        cost45 = copy.deepcopy(cost0)
        cost45["reroll_cost"] = 45
        _assert_between(
            self,
            cost0,
            cost45,
            {59: (0.0, 2.0)},
            "H3 reroll_cost 0 -> 45 clamp",
        )

        shop_paid = copy.deepcopy(self.base)
        shop_free = copy.deepcopy(shop_paid)
        shop_free["shop_free"] = True
        _assert_between(
            self,
            shop_paid,
            shop_free,
            {60: (0.0, 1.0)},
            "H3 shop_free false -> true",
        )

        pack0 = copy.deepcopy(self.base)
        pack1 = copy.deepcopy(pack0)
        pack1["pack_choices_left"] = 1
        _assert_between(
            self,
            pack0,
            pack1,
            {61: (0.0, 0.5)},
            "H3 pack_choices_left 0 -> 1",
        )
        pack6 = copy.deepcopy(pack1)
        pack6["pack_choices_left"] = 6
        _assert_between(
            self,
            pack1,
            pack6,
            {61: (0.5, 2.0)},
            "H3 pack_choices_left 1 -> 6 clamp",
        )

        hand8 = copy.deepcopy(self.base)
        hand0 = copy.deepcopy(hand8)
        hand0["hand_size"] = 0
        _assert_between(
            self,
            hand8,
            hand0,
            {62: (2.0 / 3.0, 0.0)},
            "H3 hand_size 8 -> 0",
        )
        hand30 = copy.deepcopy(hand0)
        hand30["hand_size"] = 30
        _assert_between(
            self,
            hand0,
            hand30,
            {62: (0.0, 2.0)},
            "H3 hand_size 0 -> 30 clamp",
        )

        slots_empty = copy.deepcopy(self.base)
        slots_one = copy.deepcopy(slots_empty)
        slots_one["consumables"] = [_consumable(0)]
        _assert_between(
            self,
            slots_empty,
            slots_one,
            {63: (0.5, 0.25)},
            "H3 consumable_slots_free 2 -> 1",
        )
        slots_two = copy.deepcopy(slots_one)
        slots_two["consumables"] = [_consumable(0), _consumable(1)]
        _assert_between(
            self,
            slots_one,
            slots_two,
            {63: (0.25, 0.0)},
            "H3 consumable_slots_free 1 -> 0",
        )
        slots_limit10 = copy.deepcopy(slots_empty)
        slots_limit10["consumable_limit"] = 10
        _assert_between(
            self,
            slots_empty,
            slots_limit10,
            {63: (0.5, 2.0)},
            "H3 consumable_slots_free clamp 8 -> 2.0",
        )
        slots_overfull = copy.deepcopy(slots_empty)
        slots_overfull["consumable_limit"] = 1
        slots_overfull["consumables"] = [
            _consumable(0),
            _consumable(1),
            _consumable(2),
        ]
        self.assertEqual(_summary(slots_overfull)[63], _f32(0.0))


class SummaryWithFixedHintsL2Test(unittest.TestCase):
    def test_l2_full_summary_with_fixed_hints_exact(self) -> None:
        snap = _base_public_snapshot()
        snap.update(
            {
                "hands_left": 1,
                "discards_left": 0,
                "chips": 120.0,
                "blind_chips": 3000.0,
                "dollars": 37,
                "interest_amount": 2,
                "rental_rate": 5,
                "interest_cap": 0,
                "joker_limit": 5,
                "jokers": [_joker("j_joker", index=0), _joker("j_greedy", index=1)],
            }
        )
        combat = {
            "expected_score": 2500.0,
            "best_chips": 160.0,
            "best_mult": 12.0,
            "hand_type": "Flush",
            "clears_blind": False,
            "play_indices": [0, 1, 2, 3, 4],
        }
        play_summary = {
            "total_subsets": 200,
            "clearing_subsets": 5,
            "best_ht_id": 11,
            "best_len": 3,
            "best_scoring_count": 5,
        }
        boss_detail = {
            "unrestricted_score": 1000.0,
            "under_boss_score": 500.0,
            "chips_target": 2000.0,
            "available_hands": 3.0,
            "rounds_until_boss": 2.0,
            "joker_chips": 50.0,
            "joker_mult": 10.0,
            "joker_x_mult": 2.0,
            "joker_count": 4.0,
        }
        probe_detail = {
            "base_score_mean": 0.5,
            "base_chips_mean": 0.25,
            "base_mult_mean": 0.125,
            "shop_delta_score_min": -0.2,
            "shop_delta_score_max": 0.4,
            "shop_delta_score_mean": 0.1,
            "shop_sell_required": True,
        }
        out = _summary(snap, combat, play_summary, boss_detail, probe_detail)
        self.assertEqual(len(out), PHYSICS_SUMMARY_DIM)

        expected = [0.0] * PHYSICS_SUMMARY_DIM

        def put(idx: int, value: float) -> None:
            expected[idx] = _expected_slot(value)

        chips_remaining = max(0.0, 3000.0 - 120.0)
        put(0, 1.0)
        put(1, _clamp(5.0 / 256.0, 0.0, 1.0))
        put(2, 5.0 / 200.0)
        put(3, min(2500.0 / max(chips_remaining, 1.0), 4.0))
        put(4, _log1p_scaled(2500.0, 20.0))
        put(5, _log1p_scaled(160.0, 16.0))
        put(6, _log1p_scaled(12.0, 16.0))
        put(7, 6.0 / 11.0)
        put(8, 5.0 / 5.0)
        put(9, 5.0 / 5.0)
        put(10, 1.0)
        put(11, 1.0)
        put(12, 1.0 / 6.0)
        put(13, 0.0 / 6.0)
        put(14, 1.0)
        put(15, _log1p_scaled(chips_remaining, 20.0))
        put(
            16,
            1.0
            if (False or (3000.0 > 0.0 and 120.0 + 2500.0 >= 3000.0))
            else 0.0,
        )
        put(17, _log1p_scaled(1000.0, 20.0))
        put(18, _log1p_scaled(500.0, 20.0))
        put(19, _log1p_scaled(2000.0, 20.0))
        put(20, 3.0 / 6.0)
        put(21, 2.0 / 3.0)
        put(22, _log1p_scaled(50.0, 16.0))
        put(23, _log1p_scaled(10.0, 16.0))
        put(24, _log1p_scaled(2.0, 8.0))
        put(25, 4.0 / 10.0)
        put(26, 0.5)
        put(27, 0.25)
        put(28, 0.125)
        put(29, -0.2)
        put(30, 0.4)
        put(31, 0.1)
        put(32, 1.0)
        put(33, 1.0)
        put(34, 0.25)
        put(35, 1.0)
        put(36, 14.0 / 14.0)
        put(37, 1.0)
        put(38, 10.0 / 14.0)
        put(39, 1.0)
        put(40, 1.0)
        put(41, 1.0)
        put(42, 0.75)
        put(43, 1.0)
        put(44, 6.0 / 11.0)
        put(45, 2.0 / 12.0)
        put(46, 2.0 / 25.0)
        put(47, 5.0 / 10.0)
        put(48, 37.0 / 100.0)
        put(49, 3.0 / 8.0)
        # H3-neutral snapshot keeps 50..63 at 0.0 in both legacy and H3 modes.
        self.assertEqual(out, expected)

    def test_l2_clears_with_chips_and_probe_sanitization(self) -> None:
        snap = _base_public_snapshot()
        snap.update({"chips": 100.0, "blind_chips": 500.0, "hands_left": 1, "discards_left": 1})
        combat = {
            "expected_score": 500.0,
            "best_chips": 60.0,
            "best_mult": 5.0,
            "hand_type": "Pair",
            "clears_blind": False,
        }
        probe_detail = {
            "base_score_mean": 99.0,
            "base_chips_mean": float("nan"),
            "base_mult_mean": -99.0,
            "shop_delta_score_min": -99.0,
            "shop_delta_score_max": 99.0,
            "shop_delta_score_mean": float("inf"),
            "shop_sell_required": False,
        }
        out = _summary(
            snap,
            combat,
            {"total_subsets": 10, "clearing_subsets": 0, "best_scoring_count": 0},
            None,
            probe_detail,
        )
        self.assertEqual(out[16], _f32(1.0))  # 100 + 500 >= 500
        self.assertEqual(out[26], _f32(10.0))
        self.assertEqual(out[27], _f32(0.0))
        self.assertEqual(out[28], _f32(-10.0))
        self.assertEqual(out[29], _f32(-10.0))
        self.assertEqual(out[30], _f32(10.0))
        self.assertEqual(out[31], _f32(0.0))
        self.assertEqual(out[32], _f32(0.0))


class SnapshotFeaturesWithoutHintsHTest(unittest.TestCase):
    def test_h_none_combat_boss_probe_still_fills_snapshot_features(self) -> None:
        snap = _base_public_snapshot()
        out_none = _summary(snap, None, None, None, None)
        out_empty = _summary(snap, None, None, {}, {})
        self.assertEqual(out_none, out_empty)
        self.assertEqual(out_none[:33], [0.0] * 33)
        expected = [0.0] * PHYSICS_SUMMARY_DIM
        expected[33:50] = [
            1.0,
            _f32(0.25),
            1.0,
            _f32(14.0 / 14.0),
            1.0,
            _f32(10.0 / 14.0),
            _f32(1.0),
            _f32(1.0),
            _f32(1.0),
            _f32(0.75),
            _f32(1.0),
            _f32(6.0 / 11.0),
            _f32(2.0 / 12.0),
            _f32(2.0 / 25.0),
            _f32(5.0 / 10.0),
            _f32(37.0 / 100.0),
            _f32(5.0 / 8.0),
        ]
        self.assertEqual(out_none, expected)

        out_play_only = _summary(
            snap,
            None,
            {"total_subsets": 100, "clearing_subsets": 2},
            None,
            None,
        )
        self.assertEqual(out_play_only[:17], [0.0] * 17)
        self.assertEqual(out_play_only[17:33], [0.0] * 16)
        self.assertEqual(out_play_only[33:50], expected[33:50])

        out_combat = _summary(
            snap,
            {"expected_score": 100.0, "hand_type": "High Card"},
            None,
            None,
            None,
        )
        self.assertEqual(out_combat[17:33], [0.0] * 16)
        self.assertEqual(out_combat[33:50], expected[33:50])


class HiddenStateNonLeakageNTest(unittest.TestCase):
    def test_n_hidden_state_and_rng_keys_do_not_change_summary_or_probe(self) -> None:
        base = _base_public_snapshot()
        base["jokers"] = [_joker("j_joker", index=0, mult=4.0)]
        base["shop_items"] = [
            {
                "index": 0,
                "key": "j_joker",
                "name": "Joker Offer",
                "set": "Joker",
                "cost": 2,
                "edition": None,
                "chips_val": 0.0,
                "mult_val": 4.0,
                "x_mult_val": 1.0,
                "is_scaling": False,
                "scaling_counter": 0.0,
                "eternal": False,
                "perishable": False,
                "rental": False,
                "perish_tally": 0.0,
            }
        ]
        hidden_mutations: list[tuple[str, dict[str, Any]]] = [
            (
                "rng_and_deck_order",
                {
                    "rng_state": 0x123456789ABCDEF0,
                    "rng": {"seed": "SEED_A", "calls": 17},
                    "deck_order": ["Hearts-2", "Clubs-Ace", "Spades-10"],
                    "future_draws": ["Ace of Spades", "King of Hearts"],
                },
            ),
            (
                "privileged_and_hidden",
                {
                    "privileged": [0.25] * 32,
                    "hidden_state": {"next_shop_seed": 99, "boss_tag": "tag_rare"},
                    "shuffle_seed": "SEED_B",
                    "revealed_deck": [{"rank": "Ace", "suit": "Spades"}],
                },
            ),
        ]
        base_detail = compute_physics_probe_py(base)
        base_summary = _summary(
            base, None, None, None, probe_detail=base_detail[1]
        )
        base_probe = base_detail
        # Repeat calls are deterministic.
        self.assertEqual(
            _summary(base, None, None, None, probe_detail=base_detail[1]),
            base_summary,
        )
        for label, extra in hidden_mutations:
            with self.subTest(case=label):
                variant = copy.deepcopy(base)
                variant.update(copy.deepcopy(extra))
                variant["blind"] = dict(variant["blind"])
                variant["blind"]["hidden_next_blind"] = "bl_wall"
                variant["jokers"][0]["secret_counter"] = 123
                out = _summary(
                    variant, None, None, None, probe_detail=base_detail[1]
                )
                self.assertEqual(out, base_summary, label)
                hint, detail = compute_physics_probe_py(variant)
                self.assertEqual(detail, base_probe[1], label)
                self.assertEqual(hint, base_probe[0], label)


@unittest.skipUnless(
    HAS_NATIVE_PHYSICS, "balatro_fsd._native physics_summary_json unavailable"
)
class RustPythonPhysicsSummaryParityPTest(unittest.TestCase):
    def test_p_fixture_physics_summary_parity_f32_exact(self) -> None:
        for name in (
            "selecting_hand",
            "shop",
            "pack_opening",
            "blind_select",
            "round_eval",
        ):
            with self.subTest(fixture=name):
                snap = _with_explicit_legacy_defaults(_fixture_snapshot(name))
                native = _native_summary(snap)
                _, boss_detail = estimate_boss_impact_py(snap)
                py = _summary(snap, None, None, boss_detail, None)
                _assert_parity_bits(self, native, py, f"P fixture {name}")

    def test_p_enriched_public_fields_and_combat_hint_parity(self) -> None:
        snap = _with_explicit_legacy_defaults(_fixture_snapshot("selecting_hand"))
        snap.update(
            {
                "interest_amount": 4,
                "rental_rate": 7,
                "dollars": 123,
                "joker_limit": 7,
                "round_idol_suit": "Hearts",
                "round_idol_rank": "Ace",
                "round_mail_rank": "10",
                "round_ancient_suit": "Spades",
                "round_castle_suit": "Clubs",
            }
        )
        snap["jokers"] = [_joker("j_joker", index=0, mult=4.0)]
        snap["blind"] = dict(snap["blind"])
        snap["blind"].update({"mouth_hand": "Flush", "eye_hands": ["Pair", "Flush"]})
        combats: tuple[dict[str, Any] | None, ...] = (
            None,
            {
                "expected_score": 1250.5,
                "clears_blind": True,
                "hand_type": "Flush",
                "best_chips": 100.0,
                "best_mult": 12.5,
            },
            {
                "expected_score": 0.0,
                "clears_blind": False,
                "hand_type": "High Card",
            },
        )
        for combat in combats:
            with self.subTest(combat=combat):
                native = _native_summary(snap, combat)
                _, boss_detail = estimate_boss_impact_py(snap)
                py = _summary(snap, combat, None, boss_detail, None)
                _assert_parity_bits(self, native, py, f"P enriched combat={combat}")

    def test_p_legacy_default_slots46_47_rust_defaults(self) -> None:
        snap = _fixture_snapshot("selecting_hand")
        snap.pop("interest_amount", None)
        snap.pop("rental_rate", None)
        native = _native_summary(snap)
        self.assertEqual(native[46], _f32(1.0 / 25.0))
        self.assertEqual(native[47], _f32(3.0 / 10.0))

    def test_p_legacy_default_slots46_47_python_matches_rust(self) -> None:
        """H3 activation: Python defaults 1/3 now match Rust serde defaults (0.04/0.3)."""
        snap = _fixture_snapshot("selecting_hand")
        snap.pop("interest_amount", None)
        snap.pop("rental_rate", None)
        native = _native_summary(snap)
        _, boss_detail = estimate_boss_impact_py(snap)
        py = _summary(snap, None, None, boss_detail, None)
        self.assertEqual(py[46], native[46])
        self.assertEqual(py[47], native[47])

    def test_p_no_boss_key_slot24_parity(self) -> None:
        """No-key detail matches Rust BossImpactDetail::default() (joker_x_mult 0.0)."""
        snap = _with_explicit_legacy_defaults(_fixture_snapshot("selecting_hand"))
        snap["upcoming_boss_key"] = None
        snap["blind"] = dict(snap["blind"], is_boss=False)
        native = _native_summary(snap)
        _, boss_detail = estimate_boss_impact_py(snap)
        py = _summary(snap, None, None, boss_detail, None)
        self.assertEqual(py[24], native[24])
        _assert_parity_bits(self, native, py, "P no boss key")

    def test_p_needle_burglar_boss_detail_parity(self) -> None:
        """Upcoming Needle adds Burglar copies (and target scaling) matching Rust boss.rs."""
        snap = _with_explicit_legacy_defaults(_fixture_snapshot("selecting_hand"))
        snap["upcoming_boss_key"] = "bl_needle"
        snap["blind"] = None
        snap["jokers"] = [_joker("j_burglar", index=0)]
        snap["joker_limit"] = 5
        native = _native_summary(snap)
        _, boss_detail = estimate_boss_impact_py(snap)
        self.assertEqual(boss_detail["available_hands"], 4.0)
        py = _summary(snap, None, None, boss_detail, None)
        _assert_parity_bits(self, native, py, "P needle burglar")

    def test_p_probe_detail_26_32_live_parity(self) -> None:
        """Verify the available Rust native contract (default zero probe detail) and
        that the live Python path computes/encodes real non-zero probe detail.
        """
        snap = _with_explicit_legacy_defaults(_fixture_snapshot("selecting_hand"))
        snap["jokers"] = [_joker("j_joker", index=0, mult=4.0)]
        snap["shop_items"] = [
            {
                "index": 0,
                "key": "j_joker",
                "name": "Joker Offer",
                "set": "Joker",
                "cost": 2,
                "edition": None,
                "chips_val": 0.0,
                "mult_val": 4.0,
                "x_mult_val": 1.0,
                "is_scaling": False,
                "scaling_counter": 0.0,
                "eternal": False,
                "perishable": False,
                "rental": False,
                "perish_tally": 0.0,
            }
        ]
        snap["pack_cards"] = [
            {
                "index": 0,
                "key": "j_joker",
                "name": "Pack Joker",
                "set": "Joker",
                "cost": 2,
                "edition": None,
                "chips_val": 0.0,
                "mult_val": 4.0,
                "x_mult_val": 1.0,
                "is_scaling": False,
                "scaling_counter": 0.0,
                "eternal": False,
                "perishable": False,
                "rental": False,
                "perish_tally": 0.0,
            }
        ]
        native = _native_summary(snap)
        _, boss_detail = estimate_boss_impact_py(snap)
        # Native physics_summary_json takes no probe detail and passes
        # ProbePhysicsDetail::default() (all zeros) into build_physics_summary.
        self.assertEqual(native[26:33], [0.0] * 7)
        py_default = _summary(snap, None, None, boss_detail, None)
        _assert_parity_bits(self, native, py_default, "P probe-detail native contract")
        # Live Python computes non-zero probe detail and encodes slots 26..32.
        _, probe_detail = compute_physics_probe_py(snap)
        for key in (
            "base_score_mean",
            "base_chips_mean",
            "base_mult_mean",
            "shop_delta_score_mean",
        ):
            self.assertGreater(float(probe_detail[key]), 0.0, key)
        py_live = _summary(snap, None, None, boss_detail, probe_detail)
        expected = [
            _expected_slot(probe_detail["base_score_mean"]),
            _expected_slot(probe_detail["base_chips_mean"]),
            _expected_slot(probe_detail["base_mult_mean"]),
            _expected_slot(probe_detail["shop_delta_score_min"]),
            _expected_slot(probe_detail["shop_delta_score_max"]),
            _expected_slot(probe_detail["shop_delta_score_mean"]),
            1.0 if probe_detail["shop_sell_required"] else 0.0,
        ]
        for offset, want in enumerate(expected):
            idx = 26 + offset
            self.assertEqual(
                _f32_bits(py_live[idx]),
                _f32_bits(want),
                f"live probe encoding slot {idx}: got={py_live[idx]} want={want}",
            )
        self.assertGreater(py_live[26], 0.0)
        self.assertGreater(py_live[27], 0.0)
        self.assertGreater(py_live[28], 0.0)
        self.assertGreater(py_live[31], 0.0)
        # Slots outside probe detail still match native bit-for-bit.
        for idx in (*range(26), *range(33, PHYSICS_SUMMARY_DIM)):
            self.assertEqual(
                _f32_bits(py_live[idx]),
                _f32_bits(native[idx]),
                f"probe live parity slot {idx}: rust={native[idx]} py={py_live[idx]}",
            )


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class SyntheticPhysicsSkipSensitivitySTest(unittest.TestCase):
    def test_s_synthetic_model_skip_weight_linear_and_zero_sensitivity(self) -> None:
        import torch

        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(1234)
        model = BalatroEntityTokenTransformer(
            d_model=32,
            nhead=1,
            num_layers=1,
            dim_feedforward=64,
            dropout=0.0,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            use_post_readout_queries=True,
            num_readout_queries=2,
            use_split_phase_heads=True,
            readout_fuse_mode="concat",
            critic_mode="scalar",
            play_score_prior_init=0.0,
            use_bf16_autocast=False,
            use_physics_skip=True,
            physics_skip_dim=PHYSICS_SUMMARY_DIM,
            physics_summary_version=2,
            separate_physics_skip_heads=True,
        )
        model.eval()
        bsz = 1
        global_feats = torch.zeros(bsz, int(model.global_token_dim))
        global_feats[0, 1] = 1.0  # SelectingHand/combat phase
        groups = [
            torch.zeros(
                bsz, int(model.group_max_slots[name]), int(model.group_dims[name])
            )
            for name in model.token_groups
        ]
        cats = torch.zeros(
            bsz,
            int(model.token_seq_len) - 1,
            len(model.cat_fields),
            dtype=torch.long,
        )
        pad = torch.zeros(bsz, int(model.token_seq_len), dtype=torch.bool)

        slot = 50
        zero_ps = torch.zeros(bsz, PHYSICS_SUMMARY_DIM, dtype=torch.float32)
        perturb_ps = torch.zeros(bsz, PHYSICS_SUMMARY_DIM, dtype=torch.float32)
        perturb_ps[0, slot] = 2.5

        with torch.no_grad():
            for head in (
                model.pointer_type_skip_combat,
                model.pointer_type_skip_shop,
                model.value_skip_combat,
                model.value_skip_shop,
            ):
                self.assertIsNotNone(head)
                head.weight.zero_()
            base_out = model(
                global_feats, groups, cats, pad, physics_summary=zero_ps
            )
            zero_out = model(
                global_feats, groups, cats, pad, physics_summary=perturb_ps
            )
            for key in ("policy_logits", "value", "p_win_logit", "ante_pred"):
                self.assertTrue(
                    torch.equal(base_out[key], zero_out[key]),
                    f"all-zero skip weights must give zero delta for {key}",
                )

            model.value_skip_combat.weight[0, slot] = 1.0
            model.pointer_type_skip_combat.weight[:, slot] = 1.0
            base_out = model(
                global_feats, groups, cats, pad, physics_summary=zero_ps
            )
            linear_out = model(
                global_feats, groups, cats, pad, physics_summary=perturb_ps
            )
            value_delta = (linear_out["value"] - base_out["value"]).float()
            self.assertTrue(
                torch.allclose(
                    value_delta,
                    torch.full_like(value_delta, 2.5),
                    atol=1e-5,
                    rtol=0.0,
                ),
                f"value skip weight=1 delta={value_delta.tolist()}",
            )
            policy_delta = (
                linear_out["policy_logits"] - base_out["policy_logits"]
            ).float()
            self.assertTrue(
                torch.allclose(
                    policy_delta,
                    torch.full_like(policy_delta, 2.5),
                    atol=1e-5,
                    rtol=0.0,
                ),
                f"policy skip weight=1 delta={policy_delta.tolist()}",
            )


if __name__ == "__main__":
    unittest.main()
