"""Unit tests for zero-init DeckStakeFiLM and fixed-origin anchor L2-Init."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from balatro_fsd.training.checkpoint import load_token_checkpoint
from balatro_fsd.training.obs_versions import (
    GROUP_MAX_SLOTS,
    TOKEN_GROUPS,
    global_token_dim_for_version,
    group_dims_for_version,
)
from balatro_fsd.training.ppo_trainer import (
    apply_decoupled_l2_init_step,
    fresh_token_config,
    load_l2_init_anchor_state_dict,
    snapshot_l2_init_params,
)
from balatro_fsd.training.token_model import (
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    PHYSICS_SKIP_PARAM_PREFIXES,
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
)


def _load_script_module(name: str, rel_path: str):
    path = Path(__file__).resolve().parents[2] / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_dummy_batch(obs_version: str = "v11_zero_drop_p2", batch_size: int = 2):
    g_dim = global_token_dim_for_version(obs_version)
    g_dims = group_dims_for_version(obs_version)
    n_slots = sum(GROUP_MAX_SLOTS[name] for name in TOKEN_GROUPS)
    torch.manual_seed(7)
    g = torch.randn(batch_size, g_dim, dtype=torch.float32) * 0.1
    # Ensure valid stake + deck one-hot fields.
    g[:, 8] = 1.0
    g[:, 181:186] = 0.0
    g[:, 190:211] = 0.0
    g[:, 190] = 1.0  # b_red
    groups = [
        torch.randn(batch_size, GROUP_MAX_SLOTS[name], g_dims[name], dtype=torch.float32) * 0.1
        for name in TOKEN_GROUPS
    ]
    cat_ids = torch.zeros(batch_size, n_slots, 7, dtype=torch.long)
    pad_mask = torch.zeros(batch_size, 1 + n_slots, dtype=torch.bool)
    ps = torch.randn(batch_size, 64, dtype=torch.float32) * 0.1
    return g, groups, cat_ids, pad_mask, ps


def _make_v43_model(
    obs_version: str = "v11_zero_drop_p2",
    *,
    use_deck_stake_film: bool = False,
) -> BalatroEntityTokenTransformer:
    cfg = fresh_token_config(
        d_model=64,
        nhead=2,
        num_layers=2,
        enable_subset_scorer=True,
        obs_version=obs_version,
        policy_head_mode="pointer_v1",
        critic_mode="hl_gauss",
        critic_num_bins=51,
        use_split_phase_heads=True,
        use_physics_skip=True,
        physics_skip_dim=64,
        physics_summary_version=2,
        use_v42_layer_fused_pma=True,
        v42_readout_mode="replace",
        use_v43_phase_routed_pma=True,
        use_v43_combat_macro_gate=True,
        use_p_win_head=True,
        use_deck_stake_film=use_deck_stake_film,
    )
    kwargs = model_kwargs_from_config(cfg, dropout=0.0)
    return BalatroEntityTokenTransformer(**kwargs)


class TestDeckStakeFilmAndAnchorL2Init(unittest.TestCase):
    def test_film_off_adds_zero_keys_and_rejects_short_global_dim(self) -> None:
        self.assertIn("deck_stake_film.", PHYSICS_SKIP_PARAM_PREFIXES)
        m_off = _make_v43_model(use_deck_stake_film=False)
        self.assertFalse(any("deck_stake_film" in k for k in m_off.state_dict()))
        self.assertIsNone(m_off.deck_stake_film)
        with self.assertRaises(ValueError):
            _make_v43_model(obs_version="v8_physics", use_deck_stake_film=True)

    def test_zero_init_film_is_zero_ulp_equivalent_and_learns(self) -> None:
        torch.manual_seed(123)
        m_base = _make_v43_model(use_deck_stake_film=False).eval()
        m_film = _make_v43_model(use_deck_stake_film=True).eval()
        missing, unexpected = m_film.load_state_dict(m_base.state_dict(), strict=False)
        self.assertEqual(unexpected, [])
        self.assertTrue(missing)
        self.assertTrue(all(k.startswith("deck_stake_film.") for k in missing))

        g, groups, cat_ids, pad_mask, ps = _make_dummy_batch()
        with torch.no_grad():
            o_base = m_base(g, groups, cat_ids, pad_mask, physics_summary=ps)
            o_film = m_film(g, groups, cat_ids, pad_mask, physics_summary=ps)
        for key in ("policy_logits", "value", "p_win_logit"):
            if key in o_base and key in o_film:
                diff = float((o_base[key] - o_film[key]).abs().max().item())
                self.assertEqual(diff, 0.0, msg=f"{key} diff={diff}")

        # Verify gradient flow into deck_stake_film and deck sensitivity after 1 step.
        m_film.train()
        opt = torch.optim.AdamW(m_film.deck_stake_film.parameters(), lr=1e-2)
        out = m_film(g, groups, cat_ids, pad_mask, physics_summary=ps)
        loss = out["policy_logits"].sum() + out["value"].sum()
        loss.backward()
        assert m_film.deck_stake_film is not None
        g_norm_out = float(m_film.deck_stake_film[2].weight.grad.norm().item())
        self.assertGreater(g_norm_out, 0.0)
        opt.step()

        m_film.eval()
        g_black = g.clone()
        g_black[:, 190:205] = 0.0
        g_black[:, 194] = 1.0  # b_black
        with torch.no_grad():
            o_red = m_film(g, groups, cat_ids, pad_mask, physics_summary=ps)
            o_blk = m_film(g_black, groups, cat_ids, pad_mask, physics_summary=ps)
        self.assertGreater(
            float((o_red["policy_logits"] - o_blk["policy_logits"]).abs().max().item()),
            0.0,
        )

    def test_fixed_origin_anchor_l2_init_and_film_exclusion(self) -> None:
        torch.manual_seed(0)
        m_anchor = _make_v43_model(use_deck_stake_film=False)
        m_live = _make_v43_model(use_deck_stake_film=True)
        m_live.load_state_dict(m_anchor.state_dict(), strict=False)
        with torch.no_grad():
            m_live.global_proj[0].weight.add_(2.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "anchor.pt"
            torch.save(
                {
                    "state_dict": m_anchor.state_dict(),
                    "ema_state_dict": {
                        k: v.clone() + (0.5 if k == "global_proj.0.weight" else 0.0)
                        for k, v in m_anchor.state_dict().items()
                    },
                },
                ckpt_path,
            )
            anchor_sd = load_l2_init_anchor_state_dict(ckpt_path)

            ckpt_legacy = Path(tmpdir) / "anchor_legacy.pt"
            torch.save({"model_state_dict": m_anchor.state_dict()}, ckpt_legacy)
            legacy_sd = load_l2_init_anchor_state_dict(ckpt_legacy)
            self.assertIn("global_proj.0.weight", legacy_sd)

        snap = snapshot_l2_init_params(m_live, anchor_state_dict=anchor_sd)
        live_names = {id(p): n for n, p in m_live.named_parameters()}
        tracked_names = {live_names[pid] for pid in snap}
        self.assertIn("global_proj.0.weight", tracked_names)
        self.assertFalse(any("deck_stake_film" in n for n in tracked_names))

        # Verify anchor prefers EMA tensor (+0.5 over raw anchor).
        target_w = anchor_sd["global_proj.0.weight"]
        before_w = m_live.global_proj[0].weight.detach().clone()
        opt = torch.optim.AdamW(m_live.parameters(), lr=0.1, weight_decay=0.0)
        apply_decoupled_l2_init_step(opt, snap, l2_init_coef=1.0, base_lr=0.1)
        expected_w = before_w + 0.1 * (target_w - before_w)
        self.assertTrue(torch.allclose(m_live.global_proj[0].weight, expected_w, atol=1e-6))

    def test_real_best_gold_checkpoint_zero_ulp_warmstart(self) -> None:
        ckpt_path = Path(
            "artifacts/v43_phase3/arm_3b_periodic_sp/entity_token_v43_p3_psp_seg1.pt"
        )
        if not ckpt_path.exists():
            self.skipTest("model-v43-best-gold checkpoint not present locally")
        m_base, _cfg, _s, _vm, _vs, _os = load_token_checkpoint(
            ckpt_path, device="cpu", use_ema=True
        )
        m_film, cfg_film, _s2, _vm2, _vs2, _os2 = load_token_checkpoint(
            ckpt_path, device="cpu", use_ema=True, use_deck_stake_film=True
        )
        anchor_sd = load_l2_init_anchor_state_dict(ckpt_path)
        self.assertGreater(len(anchor_sd), 200)
        snap = snapshot_l2_init_params(m_film, anchor_state_dict=anchor_sd)
        self.assertGreater(len(snap), 50)
        self.assertTrue(cfg_film.get("use_deck_stake_film"))
        m_base.eval()
        m_film.eval()
        g, groups, cat_ids, pad_mask, ps = _make_dummy_batch()
        with torch.no_grad():
            o_base = m_base(g, groups, cat_ids, pad_mask, physics_summary=ps)
            o_film = m_film(g, groups, cat_ids, pad_mask, physics_summary=ps)
        for key in ("policy_logits", "value", "p_win_logit"):
            if key in o_base and key in o_film:
                self.assertEqual(
                    float((o_base[key] - o_film[key]).abs().max().item()),
                    0.0,
                    msg=f"real ckpt {key} mismatch",
                )

    def test_converge_cli_parses_15deck_pilot_commands(self) -> None:
        conv_mod = _load_script_module(
            "_test_conv_phase5a", "scripts/run_v32a_converge.py"
        )
        mix = (
            "b_red:1,b_blue:1,b_yellow:1,b_green:1,b_black:1,b_magic:1,b_nebula:1,"
            "b_ghost:1,b_abandoned:1,b_checkered:1,b_zodiac:1,b_painted:1,b_anaglyph:1,"
            "b_plasma:1,b_erratic:1"
        )
        anchor = "artifacts/v43_phase3/arm_3b_periodic_sp/entity_token_v43_p3_psp_seg1.pt"
        common = [
            "--start-checkpoint", anchor,
            "--preset", "v43-mps",
            "--v42-sp-mode", "off",
            "--l2-init-coef", "1.5",
            "--l2-init-anchor-checkpoint", anchor,
            "--deck-mixture", mix,
            "--fdr-weighted-selection",
        ]
        a1 = conv_mod.parse_converge_args(common)
        f1 = conv_mod._extra_v32a_train_flags(a1)
        self.assertFalse(a1.use_deck_stake_film)
        self.assertIn("--l2-init-anchor-checkpoint", f1)
        self.assertIn("--l2-init-coef", f1)

        a2 = conv_mod.parse_converge_args(common + ["--use-deck-stake-film"])
        self.assertTrue(a2.use_deck_stake_film)
        self.assertEqual(a2.deck_mixture, mix)
        self.assertTrue(a2.fdr_weighted_selection)


if __name__ == "__main__":
    unittest.main()
