#!/usr/bin/env python3
"""CPU-only audit: combat SellJoker (cSell) pre/post value and p_win deltas.

Runs the same pointer_v1 argmax + subset argmax evaluation policy as
`scripts/eval_token_transformer.py` on `EXIT_TRAIN_0..(N-1)` and records
V(s_after_sell) - V(s_before_sell) for every combat SellJoker action.
Read-only checkpoint access; no training or reward code is touched.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from balatro_fsd._native import NativeEvalArena  # noqa: E402

from balatro_fsd.training.encoder import HYBRID_OBS_DIM  # noqa: E402
from balatro_fsd.training.obs_versions import (  # noqa: E402
    ENTITY_SLOTS,
    GROUP_MAX_SLOTS,
    OBS_VERSION_V9,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_dims_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.token_encoder import (  # noqa: E402
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
)
from balatro_fsd.training.token_model import (  # noqa: E402
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
)
from balatro_fsd.training.token_online import (  # noqa: E402
    POINTER_ENTITY_ACTION_TYPES,
    native_token_tensors,
    sample_pointer_policy,
)

_spec = importlib.util.spec_from_file_location(
    "_audit_eval_helpers", str(_SCRIPT_DIR / "eval_token_transformer.py")
)
assert _spec is not None and _spec.loader is not None
_eval_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _eval_mod
_spec.loader.exec_module(_eval_mod)
_model_out = _eval_mod._model_out
load_token_model = _eval_mod.load_token_model

NUM_MACRO_ACTIONS = 36
CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "positive_ratio": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "median": round(float(np.median(arr)), 6),
        "positive_ratio": round(float((arr > 0.0).mean()), 6),
        "min": round(float(arr.min()), 6),
        "max": round(float(arr.max()), 6),
    }


def run_audit(args: argparse.Namespace) -> dict:
    torch.set_num_threads(int(args.torch_threads))
    device = torch.device("cpu")
    model, cfg = load_token_model(
        Path(args.checkpoint), device, use_ema=bool(args.use_ema)
    )
    model.eval()
    obs_version = normalize_obs_version(str(cfg.get("obs_version", OBS_VERSION_V9)))
    physics_skip = bool(getattr(model, "use_physics_skip", False))
    physics_skip_dim = int(getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM))
    group_dims = getattr(model, "group_dims", group_dims_for_version(obs_version))
    group_flat_dim = sum(
        GROUP_MAX_SLOTS[n] * int(group_dims[n]) for n in TOKEN_GROUPS
    )
    global_dim = int(
        getattr(model, "global_token_dim", global_token_dim_for_version(obs_version))
    )
    n_slots = max(1, min(int(args.games), int(args.n_slots)))
    arena = NativeEvalArena(
        n_games=int(args.games),
        seed_prefix=str(args.seed_prefix),
        seed_offset=int(args.seed_start),
        stake=int(args.stake),
        n_slots=n_slots,
        n_threads=int(args.n_threads),
        max_steps=int(args.max_steps),
        num_macro_actions=NUM_MACRO_ACTIONS,
        stop_on_win=bool(args.stop_on_win),
        optimize_order=False,
        obs_version=obs_version,
        deck=str(args.deck),
        back=None,
    )
    max_slots = int(arena.max_slots)
    obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
    masks = np.empty((max_slots, NUM_MACRO_ACTIONS), dtype=np.uint8)
    global_f = np.empty((max_slots, global_dim), dtype=np.float32)
    group_f = np.empty((max_slots, group_flat_dim), dtype=np.float32)
    cat_f = np.empty((max_slots, CAT_STRIDE), dtype=np.int64)
    pad_f = np.empty((max_slots, TOKEN_SEQ_LEN), dtype=np.uint8)
    physics_f = np.zeros((max_slots, physics_skip_dim), dtype=np.float32)
    play_m = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
    play_f = np.empty((max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    play_c = np.empty((max_slots,), dtype=np.int32)
    disc_m = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
    disc_f = np.empty((max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    disc_c = np.empty((max_slots,), dtype=np.int32)
    at_mask_buf = np.empty((max_slots,), dtype=np.uint32)
    ent_mask_buf = np.empty((max_slots, POINTER_NUM_ACTION_TYPES), dtype=np.uint64)
    card_active_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_min_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_max_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_allowed_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)
    card_forced_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)

    pending: dict[str, dict] = {}
    events: list[dict] = []
    t0 = time.monotonic()
    while not arena.is_done:
        k = int(arena.write_batch_into(obs, masks))
        if k <= 0:
            break
        kt = int(arena.write_token_batch_into(global_f, group_f, cat_f, pad_f))
        if kt != k:
            raise RuntimeError(f"token batch mismatch {kt} != {k}")
        ps_t = None
        if physics_skip:
            ks_ps = int(arena.write_physics_summary_into(physics_f))
            if ks_ps != k:
                raise RuntimeError(f"physics batch mismatch {ks_ps} != {k}")
            ps_t = torch.from_numpy(
                np.ascontiguousarray(physics_f[:k, :physics_skip_dim], dtype=np.float32)
            )
        ks = int(arena.write_combat_subsets_into(play_m, play_f, play_c, disc_m, disc_f, disc_c))
        if ks != k:
            raise RuntimeError(f"subset batch mismatch {ks} != {k}")
        kp = int(
            arena.write_pointer_mask_batch_into(
                at_mask_buf,
                ent_mask_buf,
                card_active_buf,
                card_min_buf,
                card_max_buf,
                card_allowed_buf,
                card_forced_buf,
            )
        )
        if kp != k:
            raise RuntimeError(f"pointer-mask batch mismatch {kp} != {k}")
        g_t, grp_t, cat_t, pad_t = native_token_tensors(
            global_f[:k], group_f[:k], cat_f[:k], pad_f[:k], device=device, obs_version=obs_version
        )
        subset_kwargs = {
            "play_masks": torch.from_numpy(np.ascontiguousarray(play_m[:k], dtype=np.int64)),
            "play_feats": torch.from_numpy(play_f[:k]),
            "play_counts": torch.from_numpy(np.ascontiguousarray(play_c[:k], dtype=np.int64)),
            "disc_masks": torch.from_numpy(np.ascontiguousarray(disc_m[:k], dtype=np.int64)),
            "disc_feats": torch.from_numpy(disc_f[:k]),
            "disc_counts": torch.from_numpy(np.ascontiguousarray(disc_c[:k], dtype=np.int64)),
        }
        at_bits = np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)
        action_type_mask_t = torch.from_numpy(
            ((at_mask_buf[:k, None] >> at_bits[None, :]) & np.uint32(1)).astype(bool)
        )
        ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
        entity_mask_t = torch.from_numpy(
            ((ent_mask_buf[:k, :, None] >> ent_shifts[None, None, :]) & np.uint64(1)).astype(bool)
        )
        card_active_t = torch.from_numpy(card_active_buf[:k].astype(np.int64))
        card_min_t = torch.from_numpy(card_min_buf[:k].astype(np.int64))
        card_max_t = torch.from_numpy(card_max_buf[:k].astype(np.int64))
        card_allowed_t = torch.from_numpy(card_allowed_buf[:k].astype(np.int64))
        card_forced_t = torch.from_numpy(card_forced_buf[:k].astype(np.int64))
        with torch.no_grad():
            out = _model_out(
                model,
                g_t,
                grp_t,
                cat_t,
                pad_t,
                **subset_kwargs,
                entity_mask=entity_mask_t,
                physics_summary=ps_t,
            )
            values_np = out["value"].detach().float().cpu().numpy().reshape(-1)
            pwin_np = (
                out["p_win_prob"].detach().float().cpu().numpy().reshape(-1)
                if "p_win_prob" in out
                else np.full((k,), np.nan, dtype=np.float32)
            )
            ptr = sample_pointer_policy(
                model,
                out,
                action_type_mask=action_type_mask_t,
                entity_mask=entity_mask_t,
                pad_mask=pad_t,
                card_active=card_active_t,
                card_min=card_min_t,
                card_max=card_max_t,
                card_allowed=card_allowed_t,
                card_forced=card_forced_t,
                action_mode="argmax",
            )
            actions_np = ptr["action_types"].detach().cpu().numpy().astype(np.int64)
            entity_slots_np = ptr["entity_slots"].detach().cpu().numpy().astype(np.int64)
            card_targets_np = ptr["card_targets"].detach().cpu().numpy().astype(np.int64)
            card_masks = np.zeros(k, dtype=np.uint32)
            play_logits_np = out["play_subset_logits"].detach().float().cpu().numpy()
            disc_logits_np = out["disc_subset_logits"].detach().float().cpu().numpy()
            selecting = global_f[:k, :6].argmax(axis=1) == 1
            for row in np.nonzero(selecting & (actions_np == 3))[0]:
                cnt = int(play_c[row])
                if cnt > 0:
                    slot = int(np.argmax(play_logits_np[row, :cnt]))
                    card_masks[row] = int(play_m[row, slot])
            for row in np.nonzero(selecting & (actions_np == 4))[0]:
                cnt = int(disc_c[row])
                if cnt > 0:
                    slot = int(np.argmax(disc_logits_np[row, :cnt]))
                    card_masks[row] = int(disc_m[row, slot])
            seeds_k = [str(s) for s in arena.active_seeds()]
            for row, seed in enumerate(seeds_k):
                pend = pending.pop(seed, None)
                if pend is not None:
                    v_after = float(values_np[row])
                    pend["value_after"] = v_after
                    pend["delta_value"] = v_after - float(pend["value_before"])
                    pend["pwin_after"] = (
                        float(pwin_np[row]) if np.isfinite(pwin_np[row]) else None
                    )
                    if pend["pwin_after"] is not None:
                        pend["delta_pwin"] = pend["pwin_after"] - float(
                            pend["pwin_before"]
                        )
                    events.append(pend)
                if selecting[row] and int(actions_np[row]) == 13:
                    ante = int(round(float(global_f[row, 6]) * 8.0))
                    round_num = int(round(float(global_f[row, 7]) * 24.0))
                    pending[seed] = {
                        "seed": seed,
                        "ante": ante,
                        "round": round_num,
                        "value_before": float(values_np[row]),
                        "pwin_before": (
                            float(pwin_np[row]) if np.isfinite(pwin_np[row]) else None
                        ),
                        "value_after": None,
                        "delta_value": None,
                        "pwin_after": None,
                        "delta_pwin": None,
                    }
        entity_slots = np.where(
            np.isin(actions_np, np.asarray(POINTER_ENTITY_ACTION_TYPES, dtype=np.int64)),
            entity_slots_np,
            0,
        ).astype(np.int64)
        arena.step_batch_pointer(
            np.ascontiguousarray(actions_np.astype(np.uint8)),
            np.ascontiguousarray(entity_slots.astype(np.uint8)),
            np.ascontiguousarray(card_masks, dtype=np.uint32),
            np.ascontiguousarray(card_targets_np.astype(np.uint32)),
            batch_latency_ms=0.0,
        )
    # Drop unresolved pending events (episode ended/reset on sell).
    deltas = [float(e["delta_value"]) for e in events if e["delta_value"] is not None]
    pwin_deltas = [
        float(e["delta_pwin"]) for e in events if e.get("delta_pwin") is not None
    ]
    zero_pwin_events = [
        e
        for e in events
        if e.get("pwin_before") is not None and float(e["pwin_before"]) <= 0.005
    ]
    zero_pwin_deltas = [
        float(e["delta_value"]) for e in zero_pwin_events if e["delta_value"] is not None
    ]
    summary = json.loads(arena.summary_json())
    return {
        "checkpoint": Path(args.checkpoint).name,
        "use_ema": bool(args.use_ema),
        "games": int(args.games),
        "seed_prefix": str(args.seed_prefix),
        "seed_start": int(args.seed_start),
        "stake": int(args.stake),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "csell_events": len(events),
        "unresolved_pending": len(pending),
        "delta_value": _stats(deltas),
        "delta_pwin": _stats(pwin_deltas),
        "zero_pwin_csell_events": len(zero_pwin_events),
        "zero_pwin_delta_value": _stats(zero_pwin_deltas),
        "events": events,
        "wins": int(summary.get("wins", 0) or 0),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--seed-prefix", default="EXIT_TRAIN_")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--stake", type=int, default=8)
    parser.add_argument("--deck", default="b_red")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--stop-on-win", action="store_true", default=True)
    parser.add_argument("--n-slots", type=int, default=50)
    parser.add_argument("--n-threads", type=int, default=16)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--use-ema", action="store_true", default=True)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_audit(args)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "events"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
