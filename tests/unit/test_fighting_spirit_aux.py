"""CPU-only tests for fighting-spirit auxiliary features.

Covers opt-in negative terminal-loss penalty, HL-Gauss value v_min metadata and
safe reprojection, and score_ratio tie-break temperature plumbing.
"""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

HAS_TORCH = torch is not None
HAS_NUMPY = np is not None
REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _artifact_path(name: str) -> Path | None:
    candidates = [REPO / "artifacts" / name]
    env_dir = __import__("os").environ.get("BALATRO_FSD_ARTIFACTS_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / name)
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            common = Path(proc.stdout.strip())
            if not common.is_absolute():
                common = (REPO / common).resolve()
            candidates.append(common.parent / "artifacts" / name)
    except Exception:
        pass
    for path in candidates:
        if path.exists():
            return path
    return None


def _val_batch(path: Path, start: int, end: int) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {
            "global_feats": np.array(d["global_obs"][start:end], copy=True),
            "group_feats": np.array(d["group_obs"][start:end], copy=True),
            "cat_ids": np.array(d["cat_ids"][start:end], copy=True),
            "pad_mask": np.array(d["pad_mask"][start:end], copy=True),
            "physics_summary": np.array(d["physics_summary"][start:end], copy=True),
        }


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestFightingSpiritAux(unittest.TestCase):
    def test_default_off_metadata_and_builder_compat_bit_exact(self) -> None:
        from balatro_fsd.training.checkpoint import (
            checkpoint_value_support,
            load_token_checkpoint,
            save_token_checkpoint,
        )
        from balatro_fsd.training.policy_math import hl_gauss_target_probs
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )
        from balatro_fsd.training.ppo_trainer import fresh_token_config

        cfg = fresh_token_config()
        self.assertEqual(cfg["critic_vmin"], 0.0)
        self.assertEqual(cfg["critic_vmax"], 1.0)
        self.assertEqual(cfg["value_v_min"], 0.0)
        self.assertEqual(cfg["value_v_max"], 1.0)
        kw_old = model_kwargs_from_config({"critic_mode": "hl_gauss", "critic_num_bins": 51})
        kw_new = model_kwargs_from_config(
            {
                "critic_mode": "hl_gauss",
                "critic_num_bins": 51,
                "value_v_min": 0.0,
                "value_v_max": 1.0,
            }
        )
        self.assertEqual(kw_old["critic_vmin"], 0.0)
        self.assertEqual(kw_old["critic_vmax"], 1.0)
        self.assertEqual(kw_new["critic_vmin"], 0.0)
        self.assertEqual(kw_new["critic_vmax"], 1.0)

        legacy = {
            "config": {
                "critic_mode": "hl_gauss",
                "critic_num_bins": 51,
                "critic_vmin": 0.0,
                "critic_vmax": 1.0,
            }
        }
        info = checkpoint_value_support(legacy)
        self.assertEqual(info["source"], "legacy_critic_vmin")
        self.assertFalse(info["explicit"])
        self.assertEqual(info["old_v_min"], 0.0)

        # Default target projection matches explicit old v_min=0.0 exactly.
        ys = torch.tensor([0.0, 0.25, 0.5, 0.9, 1.0], dtype=torch.float32)
        q_default = hl_gauss_target_probs(ys, num_bins=51)
        q_explicit = hl_gauss_target_probs(
            ys, num_bins=51, vmin=0.0, vmax=1.0, sigma_ratio=0.75
        )
        self.assertTrue(torch.equal(q_default, q_explicit))

        # A fresh tiny model config with/without explicit value metadata is bit-exact.
        base_cfg = {
            "d_model": 128,
            "nhead": 4,
            "num_layers": 1,
            "dim_feedforward": 256,
            "policy_head_mode": "phase_multi",
            "critic_mode": "hl_gauss",
            "critic_num_bins": 51,
            "obs_version": "v7",
        }
        torch.manual_seed(7)
        model_a = BalatroEntityTokenTransformer(**model_kwargs_from_config(base_cfg))
        torch.manual_seed(7)
        model_b = BalatroEntityTokenTransformer(
            **model_kwargs_from_config(
                {**base_cfg, "value_v_min": 0.0, "value_v_max": 1.0}
            )
        )
        g = torch.zeros((3, model_a.global_token_dim), dtype=torch.float32)
        g[:, 1] = 1.0
        groups = [
            torch.zeros((3, model_a.group_max_slots[n], model_a.group_dims[n]), dtype=torch.float32)
            for n in model_a.token_groups
        ]
        cats = torch.zeros((3, model_a.token_seq_len - 1, len(model_a.cat_fields)), dtype=torch.long)
        pad = torch.zeros((3, model_a.token_seq_len), dtype=torch.bool)
        with torch.no_grad():
            out_a = model_a(g, groups, cats, pad, compute_pointer_entity=False)
            out_b = model_b(g, groups, cats, pad, compute_pointer_entity=False)
        for key in ("policy_logits", "value", "value_logits"):
            self.assertTrue(torch.equal(out_a[key], out_b[key]), key)

        # Round-trip metadata: old checkpoint explicitly detects mismatch unless allowed.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            old_path = tmp / "old.pt"
            save_token_checkpoint(
                old_path,
                model_a,
                dict(base_cfg),
                {},
                {},
            )
            ckpt = torch.load(old_path, map_location="cpu", weights_only=True)
            self.assertEqual(ckpt["value_v_min"], 0.0)
            self.assertEqual(ckpt["value_v_max"], 1.0)
            self.assertEqual(ckpt["config"]["value_v_min"], 0.0)
            # Legacy-style payload (no value_* metadata) loads by default at old v_min.
            legacy_path = tmp / "legacy.pt"
            legacy_payload = dict(ckpt)
            legacy_payload.pop("value_v_min", None)
            legacy_payload.pop("value_v_max", None)
            legacy_payload["config"] = {
                k: v
                for k, v in ckpt["config"].items()
                if k not in ("value_v_min", "value_v_max")
            }
            torch.save(legacy_payload, legacy_path)
            m_old, cfg_old, *_rest, online_old = load_token_checkpoint(
                legacy_path, device="cpu"
            )
            self.assertEqual(m_old.critic_vmin, 0.0)
            self.assertNotIn("value_support_transition", online_old)
            self.assertEqual(cfg_old.get("critic_vmin"), 0.0)
            with self.assertRaises(ValueError):
                load_token_checkpoint(
                    legacy_path,
                    device="cpu",
                    value_v_min=-0.5,
                    allow_value_support_transition=False,
                )
            m_new, _cfg_new, *_rest2, online_new = load_token_checkpoint(
                legacy_path,
                device="cpu",
                value_v_min=-0.5,
                allow_value_support_transition=True,
            )
            self.assertEqual(m_new.critic_vmin, -0.5)
            meta = online_new.get("value_support_transition") or {}
            self.assertTrue(meta.get("pending"))
            self.assertTrue(meta.get("legacy_old_v_min_detected"))
            self.assertEqual(meta["old_v_min"], 0.0)
            self.assertEqual(meta["new_v_min"], -0.5)

        # CLI defaults: v38h-promoted Fighting-Spirit values, opt-out via CLI.
        import train_token_ppo as trainer  # type: ignore[import-not-found]

        parser = trainer.build_parser()
        args = parser.parse_args(["--stage", "ppo"])
        self.assertEqual(args.loss_terminal_score_coef, 0.01)
        self.assertEqual(args.value_v_min, -0.1)
        self.assertEqual(args.critic_warmup_updates, 2)
        self.assertEqual(args.score_ratio_tie_tau, 0.03)
        opt_out = parser.parse_args(
            [
                "--stage",
                "ppo",
                "--loss-terminal-score-coef",
                "0.0",
                "--value-v-min",
                "0.0",
                "--critic-warmup-updates",
                "0",
                "--score-ratio-tie-tau",
                "0.15",
            ]
        )
        self.assertEqual(opt_out.loss_terminal_score_coef, 0.0)
        self.assertEqual(opt_out.value_v_min, 0.0)
        self.assertEqual(opt_out.critic_warmup_updates, 0)
        self.assertEqual(opt_out.score_ratio_tie_tau, 0.15)

    def test_negative_support_precision_monotonic_and_critic_gradient(self) -> None:
        from balatro_fsd.training.policy_math import (
            hl_gauss_bin_edges_and_centers,
            hl_gauss_cross_entropy_loss,
            hl_gauss_target_probs,
        )

        coef = 0.2
        vmin = -0.5
        vmax = 1.0
        num_bins = 51
        ratios = torch.tensor([0.0, 0.2, 0.5, 0.8, 1.0], dtype=torch.float32)
        ys = -coef * (1.0 - ratios)
        q = hl_gauss_target_probs(
            ys, num_bins=num_bins, vmin=vmin, vmax=vmax, sigma_ratio=0.75
        )
        edges, centers = hl_gauss_bin_edges_and_centers(
            num_bins=num_bins, vmin=vmin, vmax=vmax
        )
        self.assertEqual(tuple(q.shape), (5, num_bins))
        self.assertTrue(torch.isfinite(q).all())
        self.assertTrue((q >= 0.0).all())
        # Interior y in [-coef, 0] must not clip to the lower/upper support edge bins.
        self.assertEqual(float(q[:, 0].max().item()), 0.0)
        self.assertLess(float(q[:, -1].max().item()), 1.0e-6)
        # No silent clipping at v_min=0 (legacy would collapse all negatives to one target).
        q_clipped = hl_gauss_target_probs(
            ys, num_bins=num_bins, vmin=0.0, vmax=vmax, sigma_ratio=0.75
        )
        self.assertTrue(torch.equal(q_clipped[0], q_clipped[1]))
        means = (q * centers).sum(dim=-1)
        self.assertTrue(torch.all(means[1:] >= means[:-1]))
        max_err = float((means - ys).abs().max().item())
        self.assertLess(max_err, 1.0e-4, f"max abs expectation error {max_err}")
        # Monotone with larger negative penalty (lower ratio -> more negative E[V]).
        self.assertLess(float(means[1].item()), float(means[3].item()))

        # Critic gradient: ratio=0.2 (larger penalty) separates from ratio=0.8.
        logits = torch.zeros((2, num_bins), dtype=torch.float32, requires_grad=True)
        targets = torch.tensor(
            [-coef * (1.0 - 0.2), -coef * (1.0 - 0.8)], dtype=torch.float32
        )
        loss = hl_gauss_cross_entropy_loss(
            logits, targets, num_bins=num_bins, vmin=vmin, vmax=vmax, sigma_ratio=0.75
        )
        (grad,) = torch.autograd.grad(loss, logits)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float((grad[0] - grad[1]).abs().sum().item()), 1.0e-4)
        with torch.no_grad():
            expect0 = float((F.softmax(logits[0:1] - 0.5 * grad[0:1], dim=-1) * centers).sum().item())
            expect1 = float((F.softmax(logits[1:2] - 0.5 * grad[1:2], dim=-1) * centers).sum().item())
        self.assertLess(expect0, expect1)
        # Short gradient descent drives expectations toward their distinct targets.
        cur = torch.zeros((2, num_bins), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([cur], lr=0.05)
        for _ in range(150):
            opt.zero_grad(set_to_none=True)
            l = hl_gauss_cross_entropy_loss(
                cur, targets, num_bins=num_bins, vmin=vmin, vmax=vmax, sigma_ratio=0.75
            )
            l.backward()
            opt.step()
        with torch.no_grad():
            m_final = (F.softmax(cur.detach(), dim=-1) * centers).sum(dim=-1)
            err0 = abs(float(m_final[0].item()) - float(targets[0].item()))
            err1 = abs(float(m_final[1].item()) - float(targets[1].item()))
        self.assertLess(err0, 0.02)
        self.assertLess(err1, 0.02)
        self.assertLess(float(m_final[0].item()), float(m_final[1].item()))

    def test_warm_start_safe_reprojection_v38f_v38g(self) -> None:
        from balatro_fsd.training.checkpoint import (
            checkpoint_value_support,
            evaluate_hl_gauss_value_support_shift,
            load_token_checkpoint,
            reproject_hl_gauss_value_head,
        )

        cases = [
            ("v38f_grvc.pt", "v38f_grvc_val.npz"),
            ("entity_token_v38g_seg7.pt", "v38g_grvc_val.npz"),
        ]
        ran = 0
        for ckpt_name, val_name in cases:
            ckpt_path = _artifact_path(ckpt_name)
            val_path = _artifact_path(val_name)
            if ckpt_path is None or val_path is None:
                continue
            torch.manual_seed(11)
            raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            support = checkpoint_value_support(raw)
            self.assertFalse(support["explicit"])
            self.assertEqual(support["source"], "legacy_critic_vmin")
            self.assertEqual(support["old_v_min"], 0.0)
            old_model, _cfg, *_rest = load_token_checkpoint(
                ckpt_path, device="cpu", use_ema=True
            )
            new_model, _cfg2, *_rest2 = load_token_checkpoint(
                ckpt_path,
                device="cpu",
                use_ema=True,
                value_v_min=-0.5,
                allow_value_support_transition=True,
            )
            self.assertEqual(new_model.critic_vmin, -0.5)
            self.assertEqual(new_model.critic_vmax, 1.0)
            eval_batch = _val_batch(val_path, 0, 256)
            train_batch = _val_batch(val_path, 256, 2304)
            direct = evaluate_hl_gauss_value_support_shift(
                old_model, new_model, eval_batch, device="cpu"
            )
            self.assertGreater(direct["mae"], 0.05)
            before_policy = {
                k: v.detach().clone()
                for k, v in new_model.state_dict().items()
                if not k.startswith(
                    (
                        "value_head.",
                        "value_head_combat.",
                        "value_head_shop.",
                        "value_skip_combat.",
                        "value_skip_shop.",
                        "value_skip_mlp_combat.",
                        "value_skip_mlp_shop.",
                    )
                )
            }
            safe = reproject_hl_gauss_value_head(
                old_model,
                new_model,
                train_batch,
                device="cpu",
                steps=400,
                lr=1.0e-2,
                eval_batch=eval_batch,
                max_samples=2048,
                tol=1.0e-5,
            )
            self.assertTrue(math.isfinite(safe["mae"]))
            self.assertLess(safe["mae"], direct["mae"] * 0.25)
            self.assertLess(safe["max_abs_diff"], direct["max_abs_diff"] * 0.5)
            self.assertEqual(safe["old_v_min"], 0.0)
            self.assertEqual(safe["new_v_min"], -0.5)
            # Actor/policy/p_win/priv weights are strictly untouched by reprojection.
            after = new_model.state_dict()
            for key, val in before_policy.items():
                self.assertTrue(torch.equal(val, after[key]), key)
            ran += 1
        if ran == 0:
            self.skipTest("v38f/v38g read-only checkpoints not available")


if __name__ == "__main__":
    unittest.main()
