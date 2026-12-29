#!/usr/bin/env python3
"""CPU-only release sign-off verifier for the 5-layer Rust solver audit.

Gates:
  1. Static production-code key-literal scan (j_/c_/v_/bl_) with zero-heuristic rules.
  2. 15 decks x 8 stakes = 120-combination random-legal-action stress fuzz (v8_physics).
  3. 15 decks x 5 real snapshots = 75-state Rust-native vs Python token_encoder parity.

Only reads repository source and invokes the existing native extension or a temporary
verification helper. No production code is modified. CPU-only, <=4 Python worker threads.

Vendored engine policy: temporary helper crates depend on the pinned path snapshot at
``vendor/jackdaw-balatro`` (upstream bytes immutable; see ``vendor/jackdaw-balatro/UPSTREAM.md``).
Future changes to the vendored snapshot require a separate feature-specific commit plus
physics/bit-exact validation (this sign-off and ``verify_bit_exact_256x128.py``).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from balatro_fsd._native import (  # noqa: E402
    NativeEvalArena,
    encode_entity_tokens_json,
    estimate_boss_impact_json,
    hybrid_obs_dim,
)

from balatro_fsd.training.encoder import (  # noqa: E402
    ENTITY_DIM,
    GLOBAL_DIM,
    MAX_ENTITIES,
    encode_hybrid_obs_and_mask,
)
from balatro_fsd.training.obs_versions import (  # noqa: E402
    ENTITY_SLOTS,
    GLOBAL_TOKEN_DIM_V8,
    GLOBAL_TOKEN_DIM_V9,
    GLOBAL_TOKEN_DIM_V10,
    GLOBAL_TOKEN_DIM_V11,
    GROUP_FLAT_DIM_V8,
    GROUP_FLAT_DIM_V10,
    GROUP_MAX_SLOTS,
    OBS_VERSION_V8,
    OBS_VERSION_V9,
    OBS_VERSION_V10,
    OBS_VERSION_V11,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    V9_DECK_KEYS,
    global_token_dim_for_version,
    group_dims_for_version,
    group_flat_dim_for_version,
    group_flat_offsets_for_version,
)
from balatro_fsd.training.token_encoder import (  # noqa: E402
    NUM_CAT_FIELDS,
    encode_entity_tokens,
)

DECKS = [
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_magic",
    "b_nebula",
    "b_ghost",
    "b_abandoned",
    "b_checkered",
    "b_zodiac",
    "b_painted",
    "b_anaglyph",
    "b_plasma",
    "b_erratic",
]
STAKES = list(range(1, 9))
SOLVER_SRC = REPO / "crates" / "balatro-solver" / "src"
INFER_SRC = REPO / "crates" / "balatro-infer" / "src"
CORE_SRC = REPO / "crates" / "balatro-core" / "src"
LOOKAHEAD = INFER_SRC / "lookahead.rs"
RL_STATIC_GATE_FILES = (
    INFER_SRC / "live_order.rs",
    INFER_SRC / "closed_loop.rs",
    INFER_SRC / "closed_loop_pool.rs",
    INFER_SRC / "anytime_pimc.rs",
    INFER_SRC / "env_common.rs",
    INFER_SRC / "discard_subsets.rs",
    INFER_SRC / "engine.rs",
    CORE_SRC / "action_map.rs",
    CORE_SRC / "public_reseed.rs",
)
# Narrow, explicitly documented allowlist for legacy reward_mode_v2 tag bonus
# literals inside hybrid_env/reward.rs::is_high_value_tag.
_REWARD_V2_HIGH_VALUE_TAG_ALLOWLIST = frozenset(
    {
        '"tag_investment"',
        '"tag_negative"',
        '"tag_polychrome"',
        '"tag_rare"',
        '"tag_double"',
        '"tag_coupon"',
        '"tag_voucher"',
    }
)
CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS
HYBRID_OBS_DIM = hybrid_obs_dim()
SOLVER_START = GLOBAL_DIM + MAX_ENTITIES * ENTITY_DIM
KEY_RE = re.compile(r'"(j_|c_|v_|bl_|tag_)[^"]*"')
JACKDAW_VENDOR = REPO / "vendor" / "jackdaw-balatro"
JACKDAW_CORE = JACKDAW_VENDOR / "crates" / "jackdaw-core"
JACKDAW_DATA = JACKDAW_VENDOR / "crates" / "jackdaw-data"


def _production_lines(path: Path) -> list[tuple[int, str]]:
    """Return (1-based line no, text) for production code excluding #[cfg(test)] items/blocks."""
    lines = path.read_text(encoding="utf-8").splitlines()
    out: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        if "#[cfg(test)]" in lines[i]:
            j = i + 1
            while j < len(lines) and (
                not lines[j].strip() or lines[j].strip().startswith("#[")
            ):
                j += 1
            if j < len(lines) and "{" in lines[j]:
                depth = 0
                k = j
                while k < len(lines):
                    depth += lines[k].count("{") - lines[k].count("}")
                    k += 1
                    if depth <= 0:
                        break
                i = k
            else:
                k = j
                while k < len(lines) and ";" not in lines[k]:
                    k += 1
                i = k + 1
            continue
        out.append((i + 1, lines[i]))
        i += 1
    return out


def _static_gate_files() -> list[Path]:
    """Production Rust paths covered by the zero-strategy-heuristic static gate.

    Covers the solver core plus balatro-infer RL / pure-physics paths:
    live_order, closed_loop*, and hybrid_env/* (excluding #[cfg(test)] tests.rs).
    Legacy sidecar/heuristic modules are isolated behind ``legacy-heuristic``.
    """
    hybrid_files = sorted(
        p
        for p in (INFER_SRC / "hybrid_env").rglob("*.rs")
        if p.name != "tests.rs"
    )
    eval_arena_files = sorted(
        p
        for p in (INFER_SRC / "eval_arena").rglob("*.rs")
        if p.name != "tests.rs"
    )
    return (
        list(sorted(SOLVER_SRC.glob("*.rs")))
        + [LOOKAHEAD]
        + list(RL_STATIC_GATE_FILES)
        + hybrid_files
        + eval_arena_files
    )


def static_heuristic_gate() -> tuple[bool, dict[str, Any]]:
    files = _static_gate_files()
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    total_hits = 0
    for path in files:
        prod = _production_lines(path)
        by_prefix = {"j_": 0, "c_": 0, "v_": 0, "bl_": 0, "tag_": 0}
        hits: list[tuple[int, str]] = []
        for lineno, text in prod:
            for m in KEY_RE.finditer(text):
                prefix = m.group(1)
                by_prefix[prefix] += 1
                hits.append((lineno, m.group(0)))
                total_hits += 1
        name = path.name
        rel_posix = path.relative_to(REPO).as_posix()
        if name == "combat.rs":
            # j_ literals are allowed only inside has_order_sensitive_joker function body.
            body_start = None
            body_end = None
            for idx, (_, text) in enumerate(prod):
                if "pub fn has_order_sensitive_joker" in text:
                    body_start = idx
                    depth = 0
                    for k in range(idx, len(prod)):
                        depth += prod[k][1].count("{") - prod[k][1].count("}")
                        if (
                            ("{" in prod[k][1] or depth > 0)
                            and depth <= 0
                            and k > idx
                        ):
                            body_end = k
                            break
                    if body_end is None:
                        body_end = len(prod) - 1
                    break
            for lineno, lit in hits:
                if lit.startswith('"j_'):
                    pos = next(
                        (idx for idx, (ln, _) in enumerate(prod) if ln == lineno), -1
                    )
                    if body_start is None or not (body_start <= pos <= body_end):
                        failures.append(
                            f"combat.rs:{lineno} unexpected j_ literal outside "
                            f"has_order_sensitive_joker: {lit}"
                        )
        elif name == "boss.rs":
            for lineno, lit in hits:
                if lit.startswith('"j_'):
                    failures.append(f"boss.rs:{lineno} forbidden j_ literal: {lit}")
        else:
            for lineno, lit in hits:
                if lit.startswith('"j_') and not (
                    rel_posix
                    in (
                        "crates/balatro-infer/src/eval_arena/arena.rs",
                        "crates/balatro-infer/src/eval_arena/metrics.rs",
                    )
                    and lit == '"j_"'
                ):
                    failures.append(f"{name}:{lineno} forbidden j_ literal: {lit}")
        for lineno, lit in hits:
            if lit.startswith(('"c_', '"v_')) and not (
                rel_posix == "crates/balatro-infer/src/eval_arena/metrics.rs"
                and lit == '"c_"'
            ):
                failures.append(f"{name}:{lineno} unexpected card/voucher literal: {lit}")
            if (
                lit.startswith('"bl_')
                and name not in ("boss.rs", "discard.rs")
                # Pure-physics Flint state-hash key check in hybrid_env/single.rs.
                and not (name == "single.rs" and lit == '"bl_flint"')
            ):
                failures.append(f"{name}:{lineno} unexpected boss literal: {lit}")
            if lit.startswith('"tag_') and not (
                rel_posix == "crates/balatro-infer/src/hybrid_env/reward.rs"
                and lit in _REWARD_V2_HIGH_VALUE_TAG_ALLOWLIST
            ):
                failures.append(f"{name}:{lineno} unexpected tag literal: {lit}")
        rows.append(
            {
                "file": str(path.relative_to(REPO)),
                "j_": by_prefix["j_"],
                "c_": by_prefix["c_"],
                "v_": by_prefix["v_"],
                "bl_": by_prefix["bl_"],
                "tag_": by_prefix["tag_"],
                "total": len(hits),
                "hits": hits if len(hits) <= 8 else hits[:8] + [(-1, f"... +{len(hits)-8}")],
            }
        )
    # Explicit zero-j_ files required by the sign-off contract.
    zero_j_required = {
        "discard.rs",
        "physics_probe.rs",
        "lookahead.rs",
        "order_opt.rs",
        "types.rs",
        "fallback.rs",
        "lib.rs",
        "boss.rs",
    }
    for row in rows:
        name = Path(row["file"]).name
        if name in zero_j_required and row["j_"] != 0:
            failures.append(f"{row['file']}: requires 0 j_ literals, got {row['j_']}")
    scanned = {str(Path(row["file"]).as_posix()) for row in rows}
    for required in (
        "crates/balatro-infer/src/live_order.rs",
        "crates/balatro-infer/src/closed_loop.rs",
        "crates/balatro-infer/src/closed_loop_pool.rs",
        "crates/balatro-infer/src/anytime_pimc.rs",
        "crates/balatro-infer/src/env_common.rs",
        "crates/balatro-infer/src/discard_subsets.rs",
        "crates/balatro-infer/src/engine.rs",
        "crates/balatro-core/src/action_map.rs",
        "crates/balatro-core/src/public_reseed.rs",
        "crates/balatro-infer/src/eval_arena/arena.rs",
        "crates/balatro-infer/src/eval_arena/metrics.rs",
        "crates/balatro-infer/src/hybrid_env/single.rs",
        "crates/balatro-infer/src/hybrid_env/vec_pool.rs",
    ):
        if required not in scanned:
            failures.append(f"static gate missing required RL/pure path: {required}")
    ok = len(rows) >= 8 and not failures
    return ok, {
        "files": len(rows),
        "total_hits": total_hits,
        "rows": rows,
        "failures": failures,
    }


def _fuzz_one(deck: str, stake: int, index: int) -> dict[str, Any]:
    rng = random.Random(20261223 + index)
    arena = NativeEvalArena(
        n_games=1,
        seed_prefix=f"SIGNOFF_FUZZ_{deck}_{stake}_",
        seed_offset=0,
        stake=stake,
        n_slots=1,
        n_threads=1,
        max_steps=150,
        num_macro_actions=36,
        stop_on_win=False,
        optimize_order=False,
        obs_version=OBS_VERSION_V8,
        deck=deck,
    )
    obs = np.empty((1, HYBRID_OBS_DIM), dtype=np.float32)
    masks = np.empty((1, 36), dtype=np.uint8)
    g = np.empty((1, GLOBAL_TOKEN_DIM_V8), dtype=np.float32)
    grp = np.empty((1, GROUP_FLAT_DIM_V8), dtype=np.float32)
    cat = np.empty((1, CAT_STRIDE), dtype=np.int64)
    pad = np.empty((1, TOKEN_SEQ_LEN), dtype=np.uint8)
    stats = {
        "deck": deck,
        "stake": stake,
        "steps": 0,
        "nan": 0,
        "inf": 0,
        "shape_errors": 0,
        "panic": 0,
        "error": None,
    }
    try:
        while not arena.is_done and stats["steps"] < 150:
            k = int(arena.write_batch_into(obs, masks))
            if k <= 0:
                break
            kt = int(arena.write_token_batch_into(g, grp, cat, pad))
            if kt != k or g.shape != (1, GLOBAL_TOKEN_DIM_V8):
                stats["shape_errors"] += 1
            if not np.isfinite(obs[:k]).all():
                stats["nan"] += int(np.isnan(obs[:k]).sum())
                stats["inf"] += int(np.isinf(obs[:k]).sum())
            for arr in (g[:k], grp[:k]):
                if not np.isfinite(arr).all():
                    stats["nan"] += int(np.isnan(arr).sum())
                    stats["inf"] += int(np.isinf(arr).sum())
            legal = np.nonzero(masks[0])[0].tolist()
            action = int(rng.choice(legal)) if legal else 19
            arena.step_batch_i64(
                np.asarray([action], dtype=np.int64), batch_latency_ms=0.0
            )
            stats["steps"] += 1
        summary = json.loads(arena.summary_json())
        stats["softlocks"] = int(summary.get("softlocks", 0))
        stats["refused"] = int(
            summary.get("refused_actions", summary.get("refused", 0))
        )
    except Exception as exc:  # noqa: BLE001
        stats["panic"] = 1
        stats["error"] = f"{deck}/{stake}: {type(exc).__name__}: {exc}"
    return stats


def stress_fuzz() -> tuple[bool, dict[str, Any]]:
    combos = [(deck, stake, i) for i, (deck, stake) in enumerate(
        (d, s) for d in DECKS for s in STAKES
    )]
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_fuzz_one, d, s, i) for d, s, i in combos]
        results.extend(
            fut.result() for fut in concurrent.futures.as_completed(futures)
        )
    total_steps = sum(r["steps"] for r in results)
    panics = sum(r["panic"] for r in results)
    softlocks = sum(r.get("softlocks", 0) for r in results)
    refused = sum(r.get("refused", 0) for r in results)
    nan = sum(r["nan"] for r in results)
    inf = sum(r["inf"] for r in results)
    shape_errors = sum(r["shape_errors"] for r in results)
    errors = [r["error"] for r in results if r.get("error")]
    ok = (
        len(results) == 120
        and panics == 0
        and softlocks == 0
        and refused == 0
        and nan == 0
        and inf == 0
        and shape_errors == 0
    )
    return ok, {
        "combos": len(results),
        "total_steps": total_steps,
        "panics": panics,
        "softlocks": softlocks,
        "refused": refused,
        "nan": nan,
        "inf": inf,
        "shape_errors": shape_errors,
        "errors": errors,
    }


def _parity_helper_source() -> str:
    return textwrap.dedent(
        r"""
        use balatro_core::extract_snapshot;
        use balatro_solver::{compute_physics_hint, solve_combat};
        use jackdaw_core::action::Action;
        use jackdaw_core::game::Game;
        use jackdaw_core::run::RunSpec;
        use jackdaw_core::state::Phase;
        use jackdaw_data::centers::*;
        use serde_json::{json, Value};

        const DECKS: [(&str, jackdaw_data::CenterId); 15] = [
            ("b_red", B_RED), ("b_blue", B_BLUE), ("b_yellow", B_YELLOW),
            ("b_green", B_GREEN), ("b_black", B_BLACK), ("b_magic", B_MAGIC),
            ("b_nebula", B_NEBULA), ("b_ghost", B_GHOST), ("b_abandoned", B_ABANDONED),
            ("b_checkered", B_CHECKERED), ("b_zodiac", B_ZODIAC), ("b_painted", B_PAINTED),
            ("b_anaglyph", B_ANAGLYPH), ("b_plasma", B_PLASMA), ("b_erratic", B_ERRATIC),
        ];

        fn choose_action(game: &Game) -> Option<Action> {
            match game.gs.phase {
                Phase::BlindSelect => Some(Action::SelectBlind),
                Phase::SelectingHand => {
                    if let Some(sol) = solve_combat(game) {
                        if !sol.play_indices.is_empty() {
                            return Some(Action::PlayHand(sol.play_indices));
                        }
                    }
                    let hand = game.gs.areas.hand().len();
                    if hand > 0 { Some(Action::PlayHand(vec![0])) } else { None }
                }
                Phase::RoundEval => Some(Action::CashOut),
                Phase::Shop => Some(Action::NextRound),
                Phase::PackOpening => {
                    let legal = game.legal_actions();
                    legal.iter().find(|a| matches!(a, Action::SkipPack)).cloned()
                        .or_else(|| legal.first().cloned())
                }
                Phase::GameOver => None,
            }
        }

        fn physics_value(h: &balatro_core::encoder::PhysicsHint) -> Value {
            json!({
                "joker_drop_delta_score": h.joker_drop_delta_score,
                "joker_drop_delta_chips": h.joker_drop_delta_chips,
                "joker_drop_delta_mult": h.joker_drop_delta_mult,
                "shop_delta_score": h.shop_delta_score,
                "shop_delta_chips": h.shop_delta_chips,
                "shop_delta_mult": h.shop_delta_mult,
                "pack_delta_score": h.pack_delta_score,
                "pack_delta_chips": h.pack_delta_chips,
                "pack_delta_mult": h.pack_delta_mult,
            })
        }

        fn main() {
            let mut records = 0usize;
            for (deck, back) in DECKS {
                let seed = format!("SIGNOFF_PARITY_{deck}");
                let mut game = Game::new_run(&RunSpec {
                    back,
                    stake: 8,
                    seed,
                    challenge: None,
                }).expect("new_run");
                let mut collected = 0usize;
                let mut steps = 0usize;
                while collected < 5 && steps < 60 {
                    let snap = extract_snapshot(&game);
                    let physics = compute_physics_hint(&game);
                    println!("{}", json!({
                        "deck": deck,
                        "step": steps,
                        "snapshot": snap,
                        "physics": physics_value(&physics),
                    }));
                    records += 1;
                    collected += 1;
                    if collected >= 5 { break; }
                    let Some(action) = choose_action(&game) else { break; };
                    if game.step(&action).is_err() {
                        let legal = game.legal_actions();
                        let Some(fallback) = legal.first().cloned() else { break; };
                        if game.step(&fallback).is_err() { break; }
                    }
                    steps += 1;
                }
            }
            assert_eq!(records, 75, "must extract 15 decks x 5 snapshots");
        }
        """
    )


def _compile_and_run_parity_helper(td: Path) -> list[dict[str, Any]]:
    crate_dir = td / "parity_helper"
    (crate_dir / "src").mkdir(parents=True, exist_ok=True)
    cargo_toml = textwrap.dedent(
        f"""
        [package]
        name = "solver_signoff_parity_helper"
        version = "0.1.0"
        edition = "2024"

        [workspace]

        [dependencies]
        balatro-core = {{ path = "{REPO / 'crates' / 'balatro-core'}" }}
        balatro-solver = {{ path = "{REPO / 'crates' / 'balatro-solver'}" }}
        jackdaw-core = {{ path = "{JACKDAW_CORE}" }}
        jackdaw-data = {{ path = "{JACKDAW_DATA}" }}
        serde_json = "1.0"
        """
    )
    (crate_dir / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
    (crate_dir / "src" / "main.rs").write_text(_parity_helper_source(), encoding="utf-8")
    env = os.environ.copy()
    env["CARGO_BUILD_JOBS"] = "8"
    proc = subprocess.run(
        [
            "nice",
            "-n",
            "15",
            "cargo",
            "run",
            "--quiet",
            "--manifest-path",
            str(crate_dir / "Cargo.toml"),
        ],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"parity helper failed rc={proc.returncode}: {proc.stderr[-1200:]}")
    records = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    if len(records) != 75:
        raise RuntimeError(f"parity helper returned {len(records)} records, expected 75")
    return records


def parity_sample() -> tuple[bool, dict[str, Any]]:
    versions = (
        OBS_VERSION_V8,
        OBS_VERSION_V9,
        OBS_VERSION_V10,
        OBS_VERSION_V11,
    )
    stats: dict[str, dict[str, Any]] = {
        version: {
            "max_abs_diff": 0.0,
            "cat_mismatches": 0,
            "pad_mismatches": 0,
            "prefix_mismatches": 0,
            "group_mismatches": 0,
            "rules_mismatches": 0,
        }
        for version in versions
    }
    per_deck: dict[str, int] = {}
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="solver_signoff_parity_") as td_s:
        try:
            records = _compile_and_run_parity_helper(Path(td_s))
        except Exception as exc:  # noqa: BLE001
            return False, {"records": 0, "error": f"{type(exc).__name__}: {exc}"}
        for rec in records:
            deck = rec["deck"]
            per_deck[deck] = per_deck.get(deck, 0) + 1
            snap = rec["snapshot"]
            physics = rec["physics"]
            snap_json = json.dumps(snap, separators=(",", ":"))
            physics_json = json.dumps(physics, separators=(",", ":"))
            boss_json = estimate_boss_impact_json(snap_json)
            boss = json.loads(boss_json)
            obs_vec, _ = encode_hybrid_obs_and_mask(snap, {}, None)
            obs_arr = np.asarray(obs_vec, dtype=np.float32)
            native_by_version: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for version in versions:
                g_dim = global_token_dim_for_version(version)
                grp_dim = group_flat_dim_for_version(version)
                rs_global, rs_group, rs_cat, rs_pad, rs_trunc = encode_entity_tokens_json(
                    snap_json,
                    None,
                    boss_json,
                    version,
                    physics_json,
                )
                py = encode_entity_tokens(
                    snap,
                    global_feats=obs_arr[:GLOBAL_DIM],
                    solver_feats=obs_arr[SOLVER_START : SOLVER_START + 4],
                    combat=None,
                    boss_impact=boss,
                    obs_version=version,
                    physics=physics,
                )
                py_global = np.asarray(py["global"], dtype=np.float32)
                py_group_flat = np.concatenate(
                    [
                        np.asarray(py["groups"][name], dtype=np.float32).reshape(-1)
                        for name in TOKEN_GROUPS
                    ]
                )
                rs_global_arr = np.asarray(rs_global, dtype=np.float32)
                rs_group_arr = np.asarray(rs_group, dtype=np.float32)
                native_by_version[version] = (rs_global_arr, rs_group_arr)
                if (
                    rs_global_arr.shape != (g_dim,)
                    or py_global.shape != (g_dim,)
                    or rs_group_arr.shape != (grp_dim,)
                    or py_group_flat.shape != (grp_dim,)
                ):
                    errors.append(
                        f"{deck} step {rec['step']} {version}: shape mismatch "
                        f"rs=({rs_global_arr.shape},{rs_group_arr.shape}) "
                        f"py=({py_global.shape},{py_group_flat.shape})"
                    )
                    continue
                diff = max(
                    float(np.max(np.abs(py_global - rs_global_arr))),
                    float(np.max(np.abs(py_group_flat - rs_group_arr))),
                )
                if not math.isfinite(diff):
                    errors.append(f"{deck} step {rec['step']} {version}: non-finite parity diff")
                stats[version]["max_abs_diff"] = max(
                    stats[version]["max_abs_diff"], diff
                )
                if not np.array_equal(
                    np.asarray(py["cat_ids"], dtype=np.int64).reshape(-1),
                    np.asarray(rs_cat, dtype=np.int64),
                ):
                    stats[version]["cat_mismatches"] += 1
                if not np.array_equal(
                    np.asarray(py["pad_mask"], dtype=bool).reshape(-1),
                    np.asarray(rs_pad, dtype=bool),
                ):
                    stats[version]["pad_mismatches"] += 1
                if version in (OBS_VERSION_V9, OBS_VERSION_V10, OBS_VERSION_V11):
                    expected_onehot = [
                        1.0 if key == deck else 0.0 for key in V9_DECK_KEYS
                    ]
                    deck_start = GLOBAL_TOKEN_DIM_V8
                    rules_start = deck_start + len(V9_DECK_KEYS)
                    if py_global[deck_start:rules_start].tolist() != expected_onehot:
                        stats[version]["prefix_mismatches"] += 1
                    expected_rules = [
                        1.0 if bool(snap.get("no_interest")) else 0.0,
                        float(snap.get("ante_scaling", 1.0)) / 2.0,
                        float(snap.get("money_per_hand", 1)) / 2.0,
                        float(snap.get("money_per_discard", 0)),
                        min(1.0, max(0.0, float(snap.get("spectral_rate", 0.0)) / 2.0)),
                        (
                            1.0
                            if str(snap.get("back", "")).strip().lower()
                            in ("b_plasma", "plasma deck")
                            else 0.0
                        ),
                    ]
                    expected_arr = np.asarray(expected_rules, dtype=np.float32)
                    rules_end = rules_start + len(expected_rules)
                    if (
                        np.max(
                            np.abs(py_global[rules_start:rules_end] - expected_arr)
                        )
                        != 0.0
                    ):
                        stats[version]["rules_mismatches"] += 1
                _ = rs_trunc
            if OBS_VERSION_V8 in native_by_version and OBS_VERSION_V9 in native_by_version:
                g8, grp8 = native_by_version[OBS_VERSION_V8]
                g9, grp9 = native_by_version[OBS_VERSION_V9]
                if (
                    g8.shape == (GLOBAL_TOKEN_DIM_V8,)
                    and g9.shape == (GLOBAL_TOKEN_DIM_V9,)
                    and float(
                        np.max(np.abs(g8 - g9[:GLOBAL_TOKEN_DIM_V8]))
                    )
                    != 0.0
                ):
                    stats[OBS_VERSION_V9]["prefix_mismatches"] += 1
                if (
                    grp8.shape == (GROUP_FLAT_DIM_V8,)
                    and grp9.shape == (GROUP_FLAT_DIM_V8,)
                    and not np.array_equal(
                        grp8.view(np.uint32), grp9.view(np.uint32)
                    )
                ):
                    stats[OBS_VERSION_V9]["group_mismatches"] += 1
            if OBS_VERSION_V9 in native_by_version and OBS_VERSION_V10 in native_by_version:
                g9, grp9 = native_by_version[OBS_VERSION_V9]
                g10, grp10 = native_by_version[OBS_VERSION_V10]
                if (
                    g9.shape == (GLOBAL_TOKEN_DIM_V9,)
                    and g10.shape == (GLOBAL_TOKEN_DIM_V9,)
                    and not np.array_equal(g9.view(np.uint32), g10.view(np.uint32))
                ):
                    stats[OBS_VERSION_V10]["prefix_mismatches"] += 1
                old_dims = group_dims_for_version(OBS_VERSION_V9)
                old_offsets = group_flat_offsets_for_version(OBS_VERSION_V9)
                new_dims = group_dims_for_version(OBS_VERSION_V10)
                new_offsets = group_flat_offsets_for_version(OBS_VERSION_V10)
                if (
                    grp9.shape == (GROUP_FLAT_DIM_V8,)
                    and grp10.shape == (GROUP_FLAT_DIM_V10,)
                ):
                    for gi, name in enumerate(TOKEN_GROUPS):
                        old_dim = int(old_dims[name])
                        new_dim = int(new_dims[name])
                        slots = int(GROUP_MAX_SLOTS[name])
                        old_slots = grp9[
                            old_offsets[gi] : old_offsets[gi]
                            + slots * old_dim
                        ]
                        new_slots = grp10[
                            new_offsets[gi] : new_offsets[gi]
                            + slots * new_dim
                        ].reshape(slots, new_dim)[:, :old_dim].reshape(-1)
                        if not np.array_equal(
                            old_slots.view(np.uint32), new_slots.view(np.uint32)
                        ):
                            stats[OBS_VERSION_V10]["group_mismatches"] += 1
                            break
            if OBS_VERSION_V10 in native_by_version and OBS_VERSION_V11 in native_by_version:
                g10, grp10 = native_by_version[OBS_VERSION_V10]
                g11, grp11 = native_by_version[OBS_VERSION_V11]
                if (
                    g10.shape == (GLOBAL_TOKEN_DIM_V10,)
                    and g11.shape == (GLOBAL_TOKEN_DIM_V11,)
                    and not np.array_equal(
                        g10.view(np.uint32),
                        g11[:GLOBAL_TOKEN_DIM_V10].view(np.uint32),
                    )
                ):
                    stats[OBS_VERSION_V11]["prefix_mismatches"] += 1
                if (
                    grp10.shape == (GROUP_FLAT_DIM_V10,)
                    and grp11.shape == (GROUP_FLAT_DIM_V10,)
                    and not np.array_equal(grp10.view(np.uint32), grp11.view(np.uint32))
                ):
                    stats[OBS_VERSION_V11]["group_mismatches"] += 1
    deck_counts_ok = (
        set(per_deck) == set(DECKS) and all(per_deck[d] == 5 for d in DECKS)
    )
    ok = (
        len(records) == 75
        and deck_counts_ok
        and not errors
        and all(
            s["cat_mismatches"] == 0
            and s["pad_mismatches"] == 0
            and s["max_abs_diff"] == 0.0
            for s in stats.values()
        )
        and stats[OBS_VERSION_V9]["prefix_mismatches"] == 0
        and stats[OBS_VERSION_V9]["group_mismatches"] == 0
        and stats[OBS_VERSION_V9]["rules_mismatches"] == 0
        and stats[OBS_VERSION_V10]["prefix_mismatches"] == 0
        and stats[OBS_VERSION_V10]["group_mismatches"] == 0
        and stats[OBS_VERSION_V10]["rules_mismatches"] == 0
        and stats[OBS_VERSION_V11]["prefix_mismatches"] == 0
        and stats[OBS_VERSION_V11]["group_mismatches"] == 0
        and stats[OBS_VERSION_V11]["rules_mismatches"] == 0
    )
    return ok, {
        "records": len(records),
        "decks": len(per_deck),
        "deck_counts_ok": deck_counts_ok,
        "stats": stats,
        "max_abs_diff": max(s["max_abs_diff"] for s in stats.values()),
        "errors": errors,
    }


def main() -> int:
    all_ok = True
    print("=== Static production-code literal gate ===")
    ok_static, st = static_heuristic_gate()
    all_ok = all_ok and ok_static
    print("| file | j_ | c_ | v_ | bl_ |")
    print("|---|---:|---:|---:|---:|")
    for row in st["rows"]:
        print(
            f"| {row['file']} | {row['j_']} | {row['c_']} | {row['v_']} | {row['bl_']} |"
        )
    print(
        f"STATIC_GATE={'PASS' if ok_static else 'FAIL'} files={st['files']} "
        f"total_hits={st['total_hits']}"
    )
    for f in st["failures"]:
        print(f"  FAIL {f}")

    print("=== 120-combination random legal stress fuzz (v8_physics) ===")
    ok_fuzz, fz = stress_fuzz()
    all_ok = all_ok and ok_fuzz
    print(
        f"FUZZ={'PASS' if ok_fuzz else 'FAIL'} combos={fz['combos']} steps={fz['total_steps']} "
        f"panics={fz['panics']} softlocks={fz['softlocks']} refused={fz['refused']} "
        f"nan={fz['nan']} inf={fz['inf']} shape_errors={fz['shape_errors']}"
    )
    for e in fz["errors"]:
        print(f"  FAIL {e}")

    print(
        "=== 15 decks x 5 real snapshots Rust-native vs Python token parity "
        "(v8_physics, v9_all_deck, v10_zero_drop & v11_zero_drop_p2) ==="
    )
    ok_parity, pa = parity_sample()
    all_ok = all_ok and ok_parity
    print(
        f"PARITY={'PASS' if ok_parity else 'FAIL'} records={pa.get('records')} "
        f"decks={pa.get('decks')} max_abs_diff={pa.get('max_abs_diff')}"
    )
    for version, st in (pa.get("stats") or {}).items():
        extra = ""
        if version in (OBS_VERSION_V9, OBS_VERSION_V10, OBS_VERSION_V11):
            extra = (
                f" prefix_mismatches={st['prefix_mismatches']} "
                f"group_mismatches={st['group_mismatches']} "
                f"rules_mismatches={st['rules_mismatches']}"
            )
        print(
            f"PARITY_{version.upper()}={'PASS' if ok_parity else 'FAIL'} "
            f"max_abs_diff={st['max_abs_diff']} cat_mismatches={st['cat_mismatches']} "
            f"pad_mismatches={st['pad_mismatches']}{extra}"
        )
    if pa.get("error"):
        print(f"  FAIL {pa['error']}")
    for e in pa.get("errors", []):
        print(f"  FAIL {e}")
    print(f"[SIGNOFF_VERIFY] {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
