#!/usr/bin/env python3
"""CPU-only 256 envs x 128 steps bit-exact output-buffer SHA-256 gate.

Loads a specified `_native` extension .so (baseline or candidate), runs a
deterministic pointer-env rollout, and hashes 20 output buffers + steering.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from balatro_fsd.training.obs_versions import (  # noqa: E402
    ENTITY_SLOTS,
    GLOBAL_TOKEN_DIM_V9,
    GROUP_FLAT_DIM_V8,
    OBS_VERSION_V9,
    TOKEN_SEQ_LEN,
)
from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS  # noqa: E402

N_ENVS = 256
STEPS = 128
HYBRID_OBS_DIM = 769
NUM_MACRO_ACTIONS = 36
CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS
PRIV_DIM = 32
POINTER_NUM_ACTION_TYPES = 17
POINTER_NUM_CARD_ENTITIES = 9
SUBSET_MAX = 256
SUBSET_FEAT_DIM = 10


def _load_native(so_path: Path):
    spec = importlib.util.spec_from_file_location("_native", str(so_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load extension {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _first_bit(x: int) -> int:
    if x == 0:
        return 0
    return (int(x) & -int(x)).bit_length() - 1


def run(so_path: Path, n_envs: int, steps: int) -> dict:
    mod = _load_native(so_path)
    env = mod.NativeHybridVecEnv(
        n_envs=n_envs,
        n_threads=8,
        stake=8,
        seed_prefix="BITEXACT_",
        max_steps=2000,
        reward_mode="pure_win",
        reward_config_json=None,
        num_macro_actions=NUM_MACRO_ACTIONS,
        stop_on_win=True,
        obs_version=OBS_VERSION_V9,
        deck="b_red",
    )
    n = n_envs
    obs = np.empty((n, HYBRID_OBS_DIM), dtype=np.float32)
    masks = np.empty((n, NUM_MACRO_ACTIONS), dtype=np.uint8)
    global_f = np.empty((n, GLOBAL_TOKEN_DIM_V9), dtype=np.float32)
    group_f = np.empty((n, GROUP_FLAT_DIM_V8), dtype=np.float32)
    cat = np.empty((n, CAT_STRIDE), dtype=np.int64)
    pad = np.empty((n, TOKEN_SEQ_LEN), dtype=np.uint8)
    rewards = np.empty((n,), dtype=np.float32)
    dones = np.empty((n,), dtype=np.uint8)
    priv = np.zeros((n, PRIV_DIM), dtype=np.float32)
    play_m = np.empty((n, SUBSET_MAX), dtype=np.uint16)
    play_f = np.empty((n, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    play_c = np.empty((n,), dtype=np.int32)
    disc_m = np.empty((n, SUBSET_MAX), dtype=np.uint16)
    disc_f = np.empty((n, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    disc_c = np.empty((n,), dtype=np.int32)
    at_mask = np.empty((n,), dtype=np.uint32)
    ent_mask = np.empty((n, POINTER_NUM_ACTION_TYPES), dtype=np.uint64)
    card_active = np.empty((n, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_min = np.empty((n, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_max = np.empty((n, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_allowed = np.empty((n, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)
    card_forced = np.empty((n, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)
    at_in = np.zeros((n,), dtype=np.uint8)
    es_in = np.zeros((n,), dtype=np.uint8)
    cm_in = np.zeros((n,), dtype=np.uint32)
    tm_in = np.zeros((n,), dtype=np.uint32)
    env.reset_all_tokens_into(obs, masks, global_f, group_f, cat, pad)

    # 20 full-pointer output buffers (rewards/dones/tokens/priv/subsets/pointer masks).
    buffers = {
        "rewards": rewards,
        "dones": dones,
        "global_feats": global_f,
        "group_feats": group_f,
        "cat_ids": cat,
        "pad_mask": pad,
        "privileged": priv,
        "play_masks": play_m,
        "play_feats": play_f,
        "play_count": play_c,
        "disc_masks": disc_m,
        "disc_feats": disc_f,
        "disc_count": disc_c,
        "action_type_mask": at_mask,
        "entity_mask": ent_mask,
        "card_active": card_active,
        "card_min": card_min,
        "card_max": card_max,
        "card_allowed": card_allowed,
        "card_forced": card_forced,
    }
    hashes = {name: hashlib.sha256() for name in buffers}
    for _ in range(steps):
        env.write_pointer_masks_into(
            at_mask, ent_mask, card_active, card_min, card_max, card_allowed, card_forced
        )
        card_slots = (27, 28, 29, 30, 39, 40, 41, 42, 43)
        for row in range(n):
            bits = int(at_mask[row])
            chosen_at = 0
            chosen_es = 0
            if bits:
                cand = [i for i in range(POINTER_NUM_ACTION_TYPES) if (bits >> i) & 1]
                safe = None
                for at_c in cand:
                    e_bits = int(ent_mask[row, at_c])
                    if e_bits == 0:
                        safe = (at_c, 0)
                        break
                    es_c = _first_bit(e_bits)
                    if es_c not in card_slots:
                        safe = (at_c, es_c)
                        break
                if safe is None:
                    at_c = cand[0]
                    e_bits = int(ent_mask[row, at_c])
                    es_c = _first_bit(e_bits) if e_bits else 0
                    safe = (at_c, es_c)
                chosen_at, chosen_es = safe
            at_in[row] = chosen_at
            es_in[row] = chosen_es
            tm = 0
            if chosen_es in card_slots:
                meta = card_slots.index(chosen_es)
                if int(card_active[row, meta]) != 0:
                    allowed = int(card_allowed[row, meta]) & 0xFFFF
                    forced = int(card_forced[row, meta]) & 0xFFFF
                    need = max(int(card_min[row, meta]), forced.bit_count())
                    tm = forced
                    for b in range(16):
                        if tm.bit_count() >= need:
                            break
                        if (allowed >> b) & 1 and not ((tm >> b) & 1):
                            tm |= 1 << b
            tm_in[row] = tm
        env.step_batch_pointer_full_zero_copy(
            at_in,
            es_in,
            cm_in,
            tm_in,
            rewards,
            dones,
            global_f,
            group_f,
            cat,
            pad,
            priv,
            play_m,
            play_f.reshape(n, -1),
            play_c,
            disc_m,
            disc_f.reshape(n, -1),
            disc_c,
            at_mask,
            ent_mask,
            card_active,
            card_min,
            card_max,
            card_allowed,
            card_forced,
            False,
            None,
        )
        for name, arr in buffers.items():
            hashes[name].update(np.ascontiguousarray(arr).tobytes())
    steering = env.steering_metrics_json()
    return {
        "so": so_path.name,
        "n_envs": n,
        "steps": steps,
        "buffer_hashes": {k: v.hexdigest() for k, v in sorted(hashes.items())},
        "steering_sha256": hashlib.sha256(steering.encode()).hexdigest(),
        "steering_exact": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--so", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    result = run(args.so, N_ENVS, STEPS)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
