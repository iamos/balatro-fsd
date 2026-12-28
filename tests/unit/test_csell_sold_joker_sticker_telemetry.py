"""Tests for public-state cSell sold-joker sticker/type diagnostic telemetry."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "csell" / "sold_joker_stickers.json"
CONVERGE_SCRIPT = ROOT / "scripts" / "run_v32a_converge.py"


def _load_converge_driver():
    spec = importlib.util.spec_from_file_location(
        "run_v32a_converge_csell_sticker_mod", CONVERGE_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fixture_rows() -> list[dict]:
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    rows = payload["rows"]
    assert isinstance(rows, list)
    return rows


def _build_token_buffers(
    rows: list[dict],
    *,
    obs_version: str = "v9_all_deck",
) -> dict:
    """Build synthetic public token buffers from compact fixture rows."""
    from balatro_fsd.diagnostics.repr_health import (
        BOSS_TOKEN_IS_BOSS_FEAT_INDEX,
        GLOBAL_ANTE_FEAT_INDEX,
        GLOBAL_ANTE_SCALE,
        GLOBAL_DOLLARS_FEAT_INDEX,
        GLOBAL_DOLLARS_SCALE,
        JOKER_ETERNAL_FEAT_INDEX,
        JOKER_PERISH_TALLY_FEAT_INDEX,
        JOKER_PERISH_TALLY_SCALE,
        JOKER_PERISHABLE_FEAT_INDEX,
        JOKER_RENTAL_FEAT_INDEX,
    )
    from balatro_fsd.training.token_encoder import (
        GLOBAL_TOKEN_DIM_V9,
        GROUP_MAX_SLOTS,
        TOKEN_GROUPS,
        TOKEN_SEQ_LEN,
        group_dims_for_version,
        group_flat_offsets_for_version,
    )

    n = len(rows)
    dims = group_dims_for_version(obs_version)
    offsets = group_flat_offsets_for_version(obs_version)
    offsets_map = dict(zip(TOKEN_GROUPS, offsets, strict=False))
    boss_off = offsets_map["boss"]
    jokers_off = offsets_map["jokers"]
    jokers_dim = int(dims["jokers"])
    global_f = np.zeros((n, GLOBAL_TOKEN_DIM_V9), dtype=np.float32)
    group_f = np.zeros((n, offsets[-1]), dtype=np.float32)
    cat_f = np.zeros((n, 48 * 7), dtype=np.int64)
    pad_f = np.zeros((n, TOKEN_SEQ_LEN), dtype=np.uint8)
    for i, row in enumerate(rows):
        global_f[i, GLOBAL_ANTE_FEAT_INDEX] = row["ante"] / GLOBAL_ANTE_SCALE
        global_f[i, GLOBAL_DOLLARS_FEAT_INDEX] = row["dollars"] / GLOBAL_DOLLARS_SCALE
        group_f[i, boss_off + BOSS_TOKEN_IS_BOSS_FEAT_INDEX] = (
            1.0 if row.get("boss") else 0.0
        )
        for joker in row.get("jokers", []):
            slot = int(joker["slot"])
            assert 0 <= slot < GROUP_MAX_SLOTS["jokers"]
            base = jokers_off + slot * jokers_dim
            group_f[i, base + JOKER_ETERNAL_FEAT_INDEX] = (
                1.0 if joker.get("eternal") else 0.0
            )
            group_f[i, base + JOKER_PERISHABLE_FEAT_INDEX] = (
                1.0 if joker.get("perishable") else 0.0
            )
            group_f[i, base + JOKER_RENTAL_FEAT_INDEX] = (
                1.0 if joker.get("rental") else 0.0
            )
            group_f[i, base + JOKER_PERISH_TALLY_FEAT_INDEX] = (
                float(joker.get("perish_tally", 0)) / JOKER_PERISH_TALLY_SCALE
            )
    entity_slots_np = np.asarray(
        [int(row["entity_slot"]) for row in rows], dtype=np.int64
    )
    return {
        "global_f": global_f,
        "group_f": group_f,
        "cat_f": cat_f,
        "pad_f": pad_f,
        "entity_slots_np": entity_slots_np,
        "boss_group_offset": int(boss_off),
        "jokers_group_offset": int(jokers_off),
        "jokers_group_dim": int(jokers_dim),
    }


def _extract_meta(rows: list[dict], *, obs_version: str = "v9_all_deck") -> tuple[dict, dict]:
    from balatro_fsd.diagnostics.repr_health import extract_csell_public_metadata

    buf = _build_token_buffers(rows, obs_version=obs_version)
    meta = extract_csell_public_metadata(
        buf["global_f"],
        buf["group_f"],
        len(rows),
        boss_group_offset=buf["boss_group_offset"],
        jokers_group_offset=buf["jokers_group_offset"],
        jokers_group_dim=buf["jokers_group_dim"],
        entity_slots_np=buf["entity_slots_np"],
        token_pad_np=buf["pad_f"],
    )
    return meta, buf


def _record_rows(
    tracker,
    rows: list[dict],
    meta: dict,
    *,
    with_sold_joker_meta: bool = True,
) -> None:
    n = len(rows)
    kwargs: dict = {
        "seeds": [str(r["seed"]) for r in rows],
        "phases_np": np.asarray([int(r.get("phase", 1)) for r in rows], dtype=np.int64),
        "play_feats_np": np.zeros((n, 2, 10), dtype=np.float32),
        "play_counts_np": np.zeros((n,), dtype=np.int64),
        "actions_np": np.asarray(
            [int(r.get("action", 13)) for r in rows], dtype=np.int64
        ),
        "chosen_play_slot_by_row": {},
        "hands_left_np": np.asarray(
            [int(r.get("hands_left", 2)) for r in rows], dtype=np.int64
        ),
        "is_verdant_leaf": np.zeros((n,), dtype=bool),
        "ante_np": meta["ante_np"],
        "dollars_np": meta["dollars_np"],
        "is_boss_blind": meta["is_boss_blind_np"],
    }
    if with_sold_joker_meta:
        kwargs["sold_joker_valid_np"] = meta["sold_joker_valid_np"]
        kwargs["sold_joker_flags_np"] = meta["sold_joker_flags_np"]
        kwargs["sold_joker_perish_tally_np"] = meta["sold_joker_perish_tally_np"]
    tracker.record_batch(**kwargs)


class TestCSellSoldJokerStickerTelemetry(unittest.TestCase):
    def test_fixture_decodes_public_sticker_classes_ante_dollars_and_tally(self) -> None:
        from balatro_fsd.diagnostics.repr_health import (
            SOLD_JOKER_CLASS_NAMES,
            SOLD_JOKER_FLAG_COUNT_NAMES,
            MissedOneshotTracker,
        )

        rows = _fixture_rows()
        meta, _buf = _extract_meta(rows)
        self.assertEqual(
            meta["sold_joker_valid_np"].tolist(), [True] * len(rows)
        )
        self.assertEqual(
            meta["sold_joker_flags_np"].tolist(),
            [
                [False, False, False],  # normal
                [False, False, True],  # rental
                [False, True, False],  # perishable
                [True, False, False],  # eternal
                [False, True, True],  # rental + perishable -> multiple
                [False, False, False],  # normal
            ],
        )
        self.assertEqual(
            meta["sold_joker_perish_tally_np"].tolist(), [0, 0, 3, 0, 5, 0]
        )

        tracker = MissedOneshotTracker()
        _record_rows(tracker, rows, meta)
        outcomes = [{"seed": r["seed"], "won": bool(r["won"])} for r in rows]
        res = tracker.finalize(outcomes)
        self.assertEqual(res["combat_sell_joker_count"], 6)
        self.assertEqual(res["combat_sell_joker_runs"], 6)
        bd = res["combat_sell_joker_breakdown"]

        # ---- Pre-existing schema/values remain identical (backward compatibility).
        self.assertEqual(bd["total_events"], 6)
        self.assertEqual(bd["total_runs"], 6)
        self.assertEqual(bd["by_ante"]["1-3"], {"events": 1, "runs": 1})
        self.assertEqual(bd["by_ante"]["4-5"], {"events": 2, "runs": 2})
        self.assertEqual(bd["by_ante"]["6-7"], {"events": 2, "runs": 2})
        self.assertEqual(bd["by_ante"]["8+"], {"events": 1, "runs": 1})
        self.assertEqual(bd["by_blind"]["normal"], {"events": 3, "runs": 3})
        self.assertEqual(bd["by_blind"]["boss"], {"events": 3, "runs": 3})
        self.assertEqual(bd["by_hands_left"]["hl1"], {"events": 3, "runs": 3})
        self.assertEqual(bd["by_hands_left"]["hl_gt1"], {"events": 3, "runs": 3})
        self.assertEqual(bd["by_outcome"]["won"], {"events": 2, "runs": 2})
        self.assertEqual(bd["by_outcome"]["lost"], {"events": 4, "runs": 4})
        ds = bd["dollars_at_sell"]
        self.assertEqual(ds["count"], 6)
        self.assertEqual(ds["missing_count"], 0)
        self.assertAlmostEqual(ds["sum"], 115.0, places=6)
        self.assertAlmostEqual(ds["mean"], 19.166667, places=5)
        self.assertEqual(ds["buckets"]["0"], 1)
        self.assertEqual(ds["buckets"]["5-9"], 1)
        self.assertEqual(ds["buckets"]["10-19"], 1)
        self.assertEqual(ds["buckets"]["20-29"], 1)
        self.assertEqual(ds["buckets"]["30-39"], 1)
        self.assertEqual(ds["buckets"]["50+"], 1)

        # ---- New additive primary class counts/shares.
        cc = bd["sold_joker_class_counts"]
        self.assertEqual(set(cc.keys()), set(SOLD_JOKER_CLASS_NAMES))
        expected_events = {
            "normal": 2,
            "rental": 1,
            "perishable": 1,
            "eternal": 1,
            "multiple": 1,
            "unknown": 0,
        }
        for cls, ev in expected_events.items():
            self.assertEqual(cc[cls]["events"], ev)
            self.assertEqual(cc[cls]["runs"], ev)
            self.assertAlmostEqual(cc[cls]["share"], ev / 6.0, places=4)
            self.assertAlmostEqual(cc[cls]["share_pct"], 100.0 * ev / 6.0, places=2)
        self.assertAlmostEqual(sum(v["share"] for v in cc.values()), 1.0, places=3)
        self.assertAlmostEqual(
            sum(v["share_pct"] for v in cc.values()), 100.0, places=1
        )

        # ---- Independent per-flag totals (overlap explicitly preserved).
        fc = bd["sold_joker_flag_counts"]
        self.assertEqual(set(fc.keys()), set(SOLD_JOKER_FLAG_COUNT_NAMES))
        self.assertEqual(fc["eternal"]["events"], 1)
        self.assertEqual(fc["perishable"]["events"], 2)
        self.assertEqual(fc["rental"]["events"], 2)
        self.assertEqual(fc["no_sticker"]["events"], 2)
        self.assertEqual(fc["unknown"]["events"], 0)
        self.assertAlmostEqual(fc["perishable"]["share_pct"], 33.33, places=2)
        # eternal + perishable + rental = 5 > 2 normal-only events; counts overlap.
        self.assertEqual(
            fc["eternal"]["events"] + fc["perishable"]["events"] + fc["rental"]["events"],
            5,
        )

        # ---- Per-class ante breakdown.
        ba = bd["by_sold_joker_class_ante"]
        self.assertEqual(ba["normal"]["1-3"], {"events": 1, "runs": 1})
        self.assertEqual(ba["normal"]["8+"], {"events": 1, "runs": 1})
        self.assertEqual(ba["rental"]["4-5"], {"events": 1, "runs": 1})
        self.assertEqual(ba["perishable"]["4-5"], {"events": 1, "runs": 1})
        self.assertEqual(ba["eternal"]["6-7"], {"events": 1, "runs": 1})
        self.assertEqual(ba["multiple"]["6-7"], {"events": 1, "runs": 1})
        for cls in SOLD_JOKER_CLASS_NAMES:
            self.assertEqual(
                sum(v["events"] for v in ba[cls].values()), cc[cls]["events"]
            )

        # ---- Per-class selling-time dollars breakdown/buckets.
        bdollars = bd["by_sold_joker_class_dollars"]
        self.assertEqual(bdollars["normal"]["count"], 2)
        self.assertEqual(bdollars["normal"]["missing_count"], 0)
        self.assertAlmostEqual(bdollars["normal"]["sum"], 50.0, places=6)
        self.assertAlmostEqual(bdollars["normal"]["mean"], 25.0, places=6)
        self.assertAlmostEqual(bdollars["normal"]["median"], 25.0, places=6)
        self.assertAlmostEqual(bdollars["normal"]["p10"], 5.0, places=6)
        self.assertAlmostEqual(bdollars["normal"]["p90"], 45.0, places=6)
        self.assertEqual(bdollars["normal"]["buckets"]["0"], 1)
        self.assertEqual(bdollars["normal"]["buckets"]["50+"], 1)
        self.assertEqual(bdollars["rental"]["buckets"]["5-9"], 1)
        self.assertEqual(bdollars["perishable"]["buckets"]["10-19"], 1)
        self.assertEqual(bdollars["eternal"]["buckets"]["20-29"], 1)
        self.assertEqual(bdollars["multiple"]["buckets"]["30-39"], 1)
        self.assertEqual(bdollars["unknown"]["count"], 0)
        for cls in SOLD_JOKER_CLASS_NAMES:
            self.assertEqual(
                sum(bdollars[cls]["buckets"].values()), cc[cls]["events"]
            )

        # ---- Nested by_sold_joker_class is consistent with the flat views.
        by_cls = bd["by_sold_joker_class"]
        for cls in SOLD_JOKER_CLASS_NAMES:
            self.assertEqual(by_cls[cls]["events"], cc[cls]["events"])
            self.assertEqual(by_cls[cls]["by_ante"], ba[cls])
            self.assertEqual(by_cls[cls]["dollars_at_sell"], bdollars[cls])

        # ---- Public perish_tally counter (perishable-flag events only).
        tally = bd["sold_joker_perish_tally"]
        self.assertEqual(tally["events_with_perishable_flag"], 2)
        self.assertEqual(tally["known_count"], 2)
        self.assertEqual(tally["missing_count"], 0)
        self.assertEqual(tally["sum"], 8)
        self.assertAlmostEqual(tally["mean"], 4.0, places=6)
        self.assertEqual(tally["min"], 3)
        self.assertEqual(tally["max"], 5)
        self.assertEqual(tally["buckets"]["3"], 1)
        self.assertEqual(tally["buckets"]["5"], 1)
        self.assertEqual(tally["feature_index"], 10)
        self.assertEqual(tally["scale"], 5.0)

        # ---- Classification metadata documents overlap policy + public indices.
        cls_meta = bd["sold_joker_classification"]
        self.assertEqual(cls_meta["classes"], list(SOLD_JOKER_CLASS_NAMES))
        self.assertEqual(
            cls_meta["flag_count_names"], list(SOLD_JOKER_FLAG_COUNT_NAMES)
        )
        self.assertEqual(cls_meta["feature_indices"]["eternal"], 7)
        self.assertEqual(cls_meta["feature_indices"]["perishable"], 8)
        self.assertEqual(cls_meta["feature_indices"]["rental"], 9)
        self.assertEqual(cls_meta["feature_indices"]["perish_tally"], 10)
        self.assertEqual(cls_meta["flag_threshold"], 0.5)
        self.assertIn("overlap", cls_meta["overlap_policy"].lower())
        self.assertEqual(cls_meta["pointer_joker_token_start"], 17)
        self.assertEqual(cls_meta["pointer_joker_max_slots"], 10)
        json.dumps(res, allow_nan=False)

    def test_existing_fields_invariant_to_metadata_presence_and_legacy_json_compat(self) -> None:
        from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker

        rows = _fixture_rows()
        meta, _buf = _extract_meta(rows)
        outcomes = [{"seed": r["seed"], "won": bool(r["won"])} for r in rows]

        with_meta = MissedOneshotTracker()
        _record_rows(with_meta, rows, meta, with_sold_joker_meta=True)
        res_with = with_meta.finalize(outcomes)

        legacy = MissedOneshotTracker()
        _record_rows(legacy, rows, meta, with_sold_joker_meta=False)
        res_legacy = legacy.finalize(outcomes)

        bd_new = res_with["combat_sell_joker_breakdown"]
        bd_old = res_legacy["combat_sell_joker_breakdown"]
        old_keys = (
            "total_events",
            "total_runs",
            "by_ante",
            "by_blind",
            "by_hands_left",
            "by_outcome",
            "dollars_at_sell",
            "verdant_leaf_excluded",
            "ante_feature_index",
            "ante_scale",
            "blind_feature_index",
        )
        for key in old_keys:
            self.assertEqual(bd_new[key], bd_old[key], key)
        # Existing top-level audit values unchanged.
        for key in (
            "combat_sell_joker_count",
            "combat_sell_joker_runs",
            "missed_oneshot_total",
            "missed_oneshot_macro_sell_joker",
        ):
            self.assertEqual(res_with[key], res_legacy[key], key)
        # Missing metadata is explicitly unknown, never assumed normal.
        self.assertEqual(
            bd_old["sold_joker_class_counts"]["unknown"]["events"], 6
        )
        self.assertEqual(bd_old["sold_joker_class_counts"]["normal"]["events"], 0)
        self.assertEqual(bd_old["sold_joker_flag_counts"]["unknown"]["events"], 6)
        self.assertEqual(bd_old["sold_joker_flag_counts"]["no_sticker"]["events"], 0)
        self.assertEqual(bd_old["by_sold_joker_class_ante"]["unknown"]["1-3"]["events"], 1)
        self.assertEqual(bd_old["by_sold_joker_class_dollars"]["unknown"]["count"], 6)
        self.assertEqual(bd_old["sold_joker_perish_tally"]["known_count"], 0)
        self.assertEqual(
            bd_old["sold_joker_perish_tally"]["events_with_perishable_flag"], 0
        )
        json.dumps(res_legacy, allow_nan=False)

        # Old eval JSON without any new breakdown keys remains readable by the
        # convergence reporting helpers (no required new keys).
        mod = _load_converge_driver()
        old_breakdown = {k: bd_old[k] for k in old_keys}
        payload = {
            "results": {
                "student": {
                    "games": 500,
                    "missed_oneshot_audit": {
                        "missed_oneshot_total": 10,
                        "combat_sell_joker_count": 6,
                        "combat_sell_joker_runs": 6,
                        "combat_sell_joker_breakdown": old_breakdown,
                    },
                }
            }
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "legacy_eval.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            diag = mod.extract_gold_diag_metrics(path)
            self.assertEqual(diag["combat_sell_joker_count"], 6)
            self.assertEqual(diag["combat_sell_joker_runs"], 6)
            self.assertEqual(diag["combat_sell_joker_breakdown"], old_breakdown)
            self.assertNotIn("sold_joker_class_counts", diag)
            dignity = mod.extract_dignity_metrics(path)
            self.assertEqual(dignity["csell_events"], 6)
            self.assertEqual(dignity["csell_runs"], 6)

    def test_public_decoder_edge_cases_threshold_padding_invalid_and_multi_flag(self) -> None:
        from balatro_fsd.diagnostics.repr_health import (
            BOSS_TOKEN_IS_BOSS_FEAT_INDEX,
            GLOBAL_ANTE_FEAT_INDEX,
            GLOBAL_DOLLARS_FEAT_INDEX,
            JOKER_ETERNAL_FEAT_INDEX,
            JOKER_PERISH_TALLY_FEAT_INDEX,
            JOKER_PERISHABLE_FEAT_INDEX,
            JOKER_RENTAL_FEAT_INDEX,
            MissedOneshotTracker,
            extract_csell_public_metadata,
        )
        from balatro_fsd.training.token_encoder import (
            GLOBAL_TOKEN_DIM_V9,
            TOKEN_GROUPS,
            TOKEN_SEQ_LEN,
            group_dims_for_version,
            group_flat_offsets_for_version,
        )

        obs_version = "v9_all_deck"
        dims = group_dims_for_version(obs_version)
        offsets = group_flat_offsets_for_version(obs_version)
        offsets_map = dict(zip(TOKEN_GROUPS, offsets, strict=False))
        jokers_off = offsets_map["jokers"]
        jokers_dim = int(dims["jokers"])
        boss_off = offsets_map["boss"]

        n = 7
        g = np.zeros((n, GLOBAL_TOKEN_DIM_V9), dtype=np.float32)
        grp = np.zeros((n, offsets[-1]), dtype=np.float32)
        pad = np.zeros((n, TOKEN_SEQ_LEN), dtype=np.uint8)
        g[:, GLOBAL_ANTE_FEAT_INDEX] = 4.0 / 8.0
        g[:, GLOBAL_DOLLARS_FEAT_INDEX] = 10.0 / 25.0
        grp[:, boss_off + BOSS_TOKEN_IS_BOSS_FEAT_INDEX] = 0.0
        # Row 0: threshold boundary 0.49/0.50/0.51 -> multiple (>= 0.5 is true):
        # eternal 0.49 false, perishable 0.5 true, rental 0.51 true.
        slots = np.asarray([17, 17, 17, 17, 17, 17, 17], dtype=np.int64)
        base0 = jokers_off
        grp[0, base0 + JOKER_ETERNAL_FEAT_INDEX] = 0.49
        grp[0, base0 + JOKER_PERISHABLE_FEAT_INDEX] = 0.5
        grp[0, base0 + JOKER_RENTAL_FEAT_INDEX] = 0.51
        grp[0, base0 + JOKER_PERISH_TALLY_FEAT_INDEX] = 0.6  # round(3.0)
        # Row 1: perpetual rental with tally 0.8 -> 4.
        grp[1, base0 + JOKER_RENTAL_FEAT_INDEX] = 1.0
        grp[1, base0 + JOKER_PERISH_TALLY_FEAT_INDEX] = 0.8
        # Row 2: padded joker slot (pad=1) with eternal feature set -> unknown.
        slot2 = 18
        base2 = jokers_off + (slot2 - 17) * jokers_dim
        grp[2, base2 + JOKER_ETERNAL_FEAT_INDEX] = 1.0
        pad[2, slot2] = 1
        slots[2] = slot2
        # Row 3: non-joker entity slot (hand token 3) -> unknown.
        slots[3] = 3
        # Row 4: valid normal joker slot (NaN slot tested separately below).
        slots[4] = 17
        # Row 5: finite flag feature NaN -> unknown.
        grp[5, base0 + JOKER_ETERNAL_FEAT_INDEX] = np.nan
        # Row 6: tally clip >1 -> 5, no sticker flags -> normal.
        grp[6, base0 + JOKER_PERISH_TALLY_FEAT_INDEX] = 1.5

        meta = extract_csell_public_metadata(
            g,
            grp,
            n,
            boss_group_offset=boss_off,
            jokers_group_offset=jokers_off,
            jokers_group_dim=jokers_dim,
            entity_slots_np=slots,
            token_pad_np=pad,
        )
        self.assertEqual(
            meta["sold_joker_valid_np"].tolist(),
            [True, True, False, False, True, False, True],
        )
        self.assertEqual(meta["sold_joker_flags_np"][0].tolist(), [False, True, True])
        self.assertEqual(meta["sold_joker_flags_np"][1].tolist(), [False, False, True])
        self.assertEqual(meta["sold_joker_flags_np"][2].tolist(), [False, False, False])
        self.assertEqual(
            meta["sold_joker_perish_tally_np"].tolist(), [3, 4, -1, -1, 0, -1, 5]
        )

        # NaN slot test on a separate array.
        slots_nan = slots.astype(np.float64)
        slots_nan[4] = np.nan
        meta_nan = extract_csell_public_metadata(
            g,
            grp,
            n,
            boss_group_offset=boss_off,
            jokers_group_offset=jokers_off,
            jokers_group_dim=jokers_dim,
            entity_slots_np=slots_nan,
            token_pad_np=pad,
        )
        self.assertFalse(bool(meta_nan["sold_joker_valid_np"][4]))

        # Old-style call without joker layout/entity slots returns None new arrays.
        meta_legacy = extract_csell_public_metadata(
            g, grp, n, boss_group_offset=boss_off
        )
        self.assertIsNone(meta_legacy["sold_joker_valid_np"])
        self.assertIsNone(meta_legacy["sold_joker_flags_np"])
        self.assertIsNone(meta_legacy["sold_joker_perish_tally_np"])
        # Malformed joker layout also degrades to unknown (None).
        meta_bad = extract_csell_public_metadata(
            g,
            grp,
            n,
            boss_group_offset=boss_off,
            jokers_group_offset=-1,
            jokers_group_dim=jokers_dim,
            entity_slots_np=slots,
        )
        self.assertIsNone(meta_bad["sold_joker_flags_np"])

        # Tracker classification for threshold/multiple/unknown rows.
        tracker = MissedOneshotTracker()
        rows = [
            {
                "seed": f"s{i}",
                "phase": 1,
                "action": 13,
                "hands_left": 2,
            }
            for i in range(n)
        ]
        meta_tracker = dict(meta)
        meta_tracker["ante_np"] = np.full((n,), 4, dtype=np.int64)
        meta_tracker["dollars_np"] = np.full((n,), 10, dtype=np.int64)
        meta_tracker["is_boss_blind_np"] = np.zeros((n,), dtype=bool)
        _record_rows(tracker, rows, meta_tracker)
        res = tracker.finalize([{"seed": f"s{i}", "won": False} for i in range(n)])
        bd = res["combat_sell_joker_breakdown"]
        cc = bd["sold_joker_class_counts"]
        self.assertEqual(cc["multiple"]["events"], 1)
        self.assertEqual(cc["rental"]["events"], 1)
        self.assertEqual(cc["normal"]["events"], 2)
        self.assertEqual(cc["unknown"]["events"], 3)
        self.assertEqual(bd["sold_joker_flag_counts"]["perishable"]["events"], 1)
        self.assertEqual(bd["sold_joker_flag_counts"]["rental"]["events"], 2)
        self.assertEqual(bd["sold_joker_flag_counts"]["no_sticker"]["events"], 2)
        self.assertEqual(bd["sold_joker_flag_counts"]["unknown"]["events"], 3)
        tally = bd["sold_joker_perish_tally"]
        self.assertEqual(tally["events_with_perishable_flag"], 1)
        self.assertEqual(tally["known_count"], 1)
        self.assertEqual(tally["sum"], 3)
        self.assertEqual(tally["buckets"]["3"], 1)
        json.dumps(res, allow_nan=False)

    def test_other_joker_slots_and_unrelated_features_do_not_leak(self) -> None:
        from balatro_fsd.diagnostics.repr_health import extract_csell_public_metadata

        rows = _fixture_rows()
        buf = _build_token_buffers(rows)
        base_meta = extract_csell_public_metadata(
            buf["global_f"],
            buf["group_f"],
            len(rows),
            boss_group_offset=buf["boss_group_offset"],
            jokers_group_offset=buf["jokers_group_offset"],
            jokers_group_dim=buf["jokers_group_dim"],
            entity_slots_np=buf["entity_slots_np"],
            token_pad_np=buf["pad_f"],
        )
        # Corrupt every non-selected joker slot and unrelated token columns.
        # Selected-slot values must remain exactly the base public decode.
        grp3 = buf["group_f"].copy()
        for i, row in enumerate(rows):
            sel = int(row["entity_slot"]) - 17
            for slot in range(10):
                if slot == sel:
                    continue
                slot_base = (
                    buf["jokers_group_offset"]
                    + slot * buf["jokers_group_dim"]
                )
                for feat in (7, 8, 9, 10):
                    grp3[i, slot_base + feat] = 1.0
        grp3[:, 0:6] = 0.123
        grp3[:, -3:] = 0.456
        meta3 = extract_csell_public_metadata(
            buf["global_f"],
            grp3,
            len(rows),
            boss_group_offset=buf["boss_group_offset"],
            jokers_group_offset=buf["jokers_group_offset"],
            jokers_group_dim=buf["jokers_group_dim"],
            entity_slots_np=buf["entity_slots_np"],
            token_pad_np=buf["pad_f"],
        )
        self.assertTrue(
            np.array_equal(
                meta3["sold_joker_flags_np"],
                base_meta["sold_joker_flags_np"],
            )
        )
        self.assertTrue(
            np.array_equal(
                meta3["sold_joker_perish_tally_np"],
                base_meta["sold_joker_perish_tally_np"],
            )
        )

    def test_per_class_and_flag_runs_deduplicate_repeated_seed_events(self) -> None:
        from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker

        n = 3
        tracker = MissedOneshotTracker()
        flags = np.zeros((n, 3), dtype=bool)
        flags[0, 2] = True  # rental
        flags[1, 0] = True  # eternal
        flags[2, 1] = True  # perishable
        valid = np.ones((n,), dtype=bool)
        tally = np.asarray([0, 0, 2], dtype=np.int64)
        tracker.record_batch(
            ["same", "same", "same"],
            np.asarray([1, 1, 1], dtype=np.int64),
            np.zeros((n, 2, 4), dtype=np.float32),
            np.zeros((n,), dtype=np.int64),
            np.asarray([13, 13, 13], dtype=np.int64),
            {},
            np.asarray([2, 2, 2], dtype=np.int64),
            is_verdant_leaf=np.zeros((n,), dtype=bool),
            ante_np=np.asarray([4, 4, 4], dtype=np.int64),
            dollars_np=np.asarray([10, 10, 10], dtype=np.int64),
            is_boss_blind=np.zeros((n,), dtype=bool),
            sold_joker_valid_np=valid,
            sold_joker_flags_np=flags,
            sold_joker_perish_tally_np=tally,
        )
        res = tracker.finalize([{"seed": "same", "won": False}])
        bd = res["combat_sell_joker_breakdown"]
        self.assertEqual(bd["total_events"], 3)
        self.assertEqual(bd["total_runs"], 1)
        for cls in ("rental", "eternal", "perishable"):
            self.assertEqual(bd["sold_joker_class_counts"][cls]["events"], 1)
            self.assertEqual(bd["sold_joker_class_counts"][cls]["runs"], 1)
        self.assertEqual(bd["by_sold_joker_class_ante"]["rental"]["4-5"]["runs"], 1)
        self.assertEqual(bd["sold_joker_perish_tally"]["known_count"], 1)
        self.assertEqual(bd["sold_joker_perish_tally"]["buckets"]["2"], 1)
        json.dumps(res, allow_nan=False)

    def test_eval_script_wires_public_sold_joker_metadata(self) -> None:
        src = (ROOT / "scripts" / "eval_token_transformer.py").read_text(
            encoding="utf-8"
        )
        for token in (
            "group_dims_for_version,",
            "group_flat_offsets_for_version,",
            "jokers_group_offset=jokers_group_offset",
            "jokers_group_dim=jokers_group_dim",
            "entity_slots_np=entity_slots_np",
            "token_pad_np=pad_f",
            'sold_joker_valid_np=csell_meta["sold_joker_valid_np"]',
            'sold_joker_flags_np=csell_meta["sold_joker_flags_np"]',
            "sold_joker_perish_tally_np=csell_meta[",
            '"sold_joker_perish_tally_np"',
        ):
            self.assertIn(token, src)


if __name__ == "__main__":
    unittest.main()
