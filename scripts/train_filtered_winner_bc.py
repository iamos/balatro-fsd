#!/usr/bin/env python3
"""Train a fresh v43 model with filtered clean-winner BC hard-CE.

Creates a fresh v43 4L d=256 EntityTokenTransformer (same architecture/config
lineage as the v42/v43 PPO checkpoints) and runs 1..N epochs of public-state
only pointer_v1 masked hard-CE via ``compute_exit_ce_loss_and_acc`` on a
filtered-winner NPZ produced by ``scripts/collect_filtered_winner_bc.py``.

The saved checkpoint uses ``save_token_checkpoint`` with full EMA copy,
``online_state`` cycles reset to 0, and the complete v43/v42/v41 config flags
so it can warm-start PPO (``scripts/run_v32a_converge.py --start-checkpoint``)
or be evaluated with ``load_token_checkpoint(..., use_ema=True)``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

try:
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    torch = None  # type: ignore[assignment]

from balatro_fsd.review.postgame_review import EXIT_TRAIN_MAX_INDEX  # noqa: E402
from balatro_fsd.training.checkpoint import save_token_checkpoint  # noqa: E402
from balatro_fsd.training.exit_distill import (  # noqa: E402
    ExitDistillationDataset,
    compute_exit_ce_loss_and_acc,
)
from balatro_fsd.training.obs_versions import (  # noqa: E402
    OBS_VERSION_V11,
    normalize_obs_version,
)
from balatro_fsd.training.ppo_trainer import init_fresh_token_model  # noqa: E402

BC_SCHEMA = "v43_filtered_winner_bc_checkpoint_v1"
DEFAULT_OBS_VERSION = OBS_VERSION_V11
# Documented fixed v43 architecture/init defaults (mirrors v42/v43 lineage).
V43_BC_INIT_KWARGS: dict[str, Any] = {
    "enable_subset_scorer": True,
    "use_privileged_critic": False,
    "num_layers": 4,
    "obs_version": DEFAULT_OBS_VERSION,
    "policy_head_mode": "pointer_v1",
    "play_score_prior_init": 10.0,
    "critic_mode": "hl_gauss",
    "critic_num_bins": 51,
    "critic_sigma_ratio": 0.75,
    "critic_vmin": -0.1,
    "critic_vmax": 1.0,
    "use_post_readout_queries": True,
    "num_readout_queries": 4,
    "use_split_phase_heads": True,
    "readout_fuse_mode": "concat",
    "use_physics_skip": True,
    "physics_skip_dim": 64,
    "physics_summary_version": 2,
    "separate_physics_skip_heads": True,
    "use_nonlinear_physics_skip": True,
    "use_context_conditioned_physics_skip": True,
    "use_aux_survival_head": True,
    "use_p_win_head": True,
    "p_win_trunk_grad_scale": 0.15,
    "use_mean_pool_readout_skip": True,
    "use_l2_readout_skip": True,
    "use_phase_readout_adapter": False,
    "use_dual_privileged_critic": True,
    "use_v41_new_feature_adapter": True,
    "v41_new_feature_init_std": 0.02,
    "use_v41_cls_readout": True,
    "v41_cls_readout_init_std": 0.02,
    "v42_readout_mode": "replace",
    "v42_readout_gate_init": -2.0,
    "use_v42_decoupled_readout": False,
    "use_v42_layer_fused_pma": True,
    "v42_pma_pol_queries": 4,
    "v42_pma_val_queries": 4,
    "v43_val_l3_grad_scale": 0.0,
    "use_v43_phase_routed_pma": True,
    "use_v43_combat_macro_gate": True,
}

_V43_FLAG_KEYS: tuple[str, ...] = (
    "obs_version",
    "policy_head_mode",
    "enable_subset_scorer",
    "use_v41_cls_readout",
    "v41_cls_readout_init_std",
    "use_v41_new_feature_adapter",
    "v41_new_feature_init_std",
    "v42_readout_mode",
    "use_v42_layer_fused_pma",
    "v42_pma_pol_queries",
    "v42_pma_val_queries",
    "v43_val_l3_grad_scale",
    "use_v43_phase_routed_pma",
    "use_v43_combat_macro_gate",
    "use_physics_skip",
    "physics_skip_dim",
    "physics_summary_version",
    "separate_physics_skip_heads",
    "use_nonlinear_physics_skip",
    "use_context_conditioned_physics_skip",
    "use_aux_survival_head",
    "use_p_win_head",
    "p_win_trunk_grad_scale",
    "use_mean_pool_readout_skip",
    "use_l2_readout_skip",
    "use_post_readout_queries",
    "num_readout_queries",
    "readout_fuse_mode",
    "use_split_phase_heads",
    "use_dual_privileged_critic",
    "critic_mode",
    "critic_num_bins",
    "critic_sigma_ratio",
    "critic_vmin",
    "critic_vmax",
    "value_v_min",
    "value_v_max",
    "play_score_prior_init",
)


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("torch is required for filtered winner BC training")


def build_fresh_v43_model(
    *, device: torch.device, seed: int = 0
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Deterministically build a fresh v43 model + config + stats."""
    _require_torch()
    torch.manual_seed(int(seed))
    kwargs = dict(V43_BC_INIT_KWARGS)
    model, cfg, stats, _vm, _vs, _online = init_fresh_token_model(
        device=device,
        **kwargs,
    )
    cfg = dict(cfg)
    cfg.setdefault("deck", "b_red")
    cfg.setdefault("back", None)
    model.use_bf16_autocast = False
    return model, cfg, dict(stats)


def load_bc_dataset(
    dataset_path: str | Path,
    *,
    seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
) -> ExitDistillationDataset:
    return ExitDistillationDataset(
        Path(dataset_path),
        exit_seed_max_index=int(seed_max_index),
    )


def train_filtered_winner_bc(
    *,
    dataset: str | Path,
    out_checkpoint: str | Path,
    summary_out: str | Path,
    epochs: int = 1,
    batch_size: int = 64,
    lr: float = 1.0e-4,
    weight_decay: float = 0.0,
    seed: int = 0,
    device: str = "cpu",
    torch_threads: int = 2,
    max_grad_norm: float = 1.0,
    seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
) -> dict[str, Any]:
    """Train fresh v43 on filtered NPZ hard-CE and save PPO-ready checkpoint."""
    _require_torch()
    if int(epochs) < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not math.isfinite(float(lr)) or float(lr) <= 0.0:
        raise ValueError(f"lr must be finite and > 0, got {lr}")
    if not math.isfinite(float(weight_decay)) or float(weight_decay) < 0.0:
        raise ValueError(f"weight_decay must be finite and >= 0, got {weight_decay}")
    if not math.isfinite(float(max_grad_norm)) or float(max_grad_norm) <= 0.0:
        raise ValueError(f"max_grad_norm must be finite and > 0, got {max_grad_norm}")
    torch.set_num_threads(max(1, int(torch_threads)))
    dev = torch.device(str(device).strip().lower())
    dataset_obj = load_bc_dataset(dataset, seed_max_index=int(seed_max_index))
    n_records = int(dataset_obj.size)
    model, cfg, stats = build_fresh_v43_model(device=dev, seed=int(seed))
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(lr),
        weight_decay=float(weight_decay),
    )
    rng = np.random.default_rng(int(seed))
    bs = int(batch_size)
    epochs_i = int(epochs)
    steps_per_epoch = max(1, int(math.ceil(float(n_records) / float(bs))))
    losses: list[float] = []
    accs: list[float] = []
    grad_norms: list[float] = []
    steps_done = 0
    t0 = time.perf_counter()
    for epoch in range(epochs_i):
        for _step in range(steps_per_epoch):
            batch = dataset_obj.sample_batch(bs, device=dev, rng=rng, model=model)
            optimizer.zero_grad(set_to_none=True)
            loss, acc = compute_exit_ce_loss_and_acc(
                model,
                batch,
                device=dev,
                loss_mode="hard_ce",
            )
            loss_val = float(loss.detach().float().cpu().item())
            acc_val = float(acc.detach().float().cpu().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(
                    f"non-finite BC loss at epoch={epoch} step={_step}: {loss_val}"
                )
            if not math.isfinite(acc_val):
                raise RuntimeError(
                    f"non-finite BC accuracy at epoch={epoch} step={_step}: {acc_val}"
                )
            loss.backward()
            gnorm = float(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(max_grad_norm)
                )
            )
            if not math.isfinite(gnorm):
                raise RuntimeError(
                    f"non-finite BC grad norm at epoch={epoch} step={_step}: {gnorm}"
                )
            optimizer.step()
            losses.append(loss_val)
            accs.append(acc_val)
            grad_norms.append(gnorm)
            steps_done += 1
    model.eval()
    elapsed = time.perf_counter() - t0
    if not losses:
        raise RuntimeError("BC training completed zero steps")
    final_loss = float(losses[-1])
    mean_loss = float(sum(losses) / len(losses))
    final_acc = float(accs[-1])
    mean_acc = float(sum(accs) / len(accs))
    state_dict = {
        k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
        for k, v in model.state_dict().items()
    }
    ema_state_dict = {
        k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v)
        for k, v in model.state_dict().items()
    }
    bc_meta = {
        "schema": BC_SCHEMA,
        "dataset": Path(str(dataset)).name,
        "n_records": n_records,
        "epochs": epochs_i,
        "batch_size": bs,
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "steps": steps_done,
        "final_loss": final_loss,
        "mean_loss": mean_loss,
        "final_acc": final_acc,
        "mean_acc": mean_acc,
    }
    stats["filtered_winner_bc"] = dict(bc_meta)
    online_state = {
        "stage": "ppo",
        "critic_cycle": 0,
        "ppo_cycle": 0,
        "global_cycle": 0,
        "next_seed": 0,
        "warm_start": {
            "source": "filtered_winner_bc_v43",
            "bc_schema": BC_SCHEMA,
            "bc_steps": int(steps_done),
            "bc_epochs": int(epochs_i),
        },
        "filtered_winner_bc": dict(bc_meta),
    }
    out_path = Path(out_checkpoint)
    if out_path.parent != Path(""):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    save_token_checkpoint(
        out_path,
        model,
        cfg,
        stats,
        online_state,
        ema_state_dict=ema_state_dict,
        cycle=0,
        global_cycle=0,
        obs_version=normalize_obs_version(cfg.get("obs_version", DEFAULT_OBS_VERSION)),
    )
    summary = {
        "schema": BC_SCHEMA,
        "dataset": Path(str(dataset)).name,
        "out_checkpoint": out_path.name,
        "summary_out": Path(str(summary_out)).name,
        "n_records": n_records,
        "epochs": epochs_i,
        "steps": steps_done,
        "batch_size": bs,
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "seed": int(seed),
        "device": str(dev.type),
        "torch_threads": int(torch_threads),
        "max_grad_norm": float(max_grad_norm),
        "final_loss": final_loss,
        "mean_loss": mean_loss,
        "min_loss": float(min(losses)),
        "final_acc": final_acc,
        "mean_acc": mean_acc,
        "losses_all_finite": bool(all(math.isfinite(x) for x in losses)),
        "grad_norms_all_finite": bool(all(math.isfinite(x) for x in grad_norms)),
        "grad_norm_last": float(grad_norms[-1]),
        "grad_norm_max": float(max(grad_norms)),
        "elapsed_s": round(elapsed, 6),
        "state_dict_keys": int(len(state_dict)),
        "ema_state_dict_keys": int(len(ema_state_dict)),
        "config_flags": {k: cfg.get(k) for k in _V43_FLAG_KEYS if k in cfg},
    }
    summary_path = Path(summary_out)
    if summary_path.parent != Path(""):
        summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out-checkpoint", required=True)
    p.add_argument("--summary-out", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed-max-index", type=int, default=EXIT_TRAIN_MAX_INDEX)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = train_filtered_winner_bc(
        dataset=args.dataset,
        out_checkpoint=args.out_checkpoint,
        summary_out=args.summary_out,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        seed=int(args.seed),
        device=str(args.device),
        torch_threads=int(args.torch_threads),
        max_grad_norm=float(args.max_grad_norm),
        seed_max_index=int(args.seed_max_index),
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
