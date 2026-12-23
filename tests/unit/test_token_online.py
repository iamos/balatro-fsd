import importlib.util
import math
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "torch required")
class TokenOnlineUnitTest(unittest.TestCase):
    def test_compute_gae_hand_expected(self) -> None:
        import numpy as np

        from balatro_fsd.training.token_online import compute_gae

        rewards = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
        values = np.asarray([0.5, 1.0, 1.5], dtype=np.float32)
        dones = np.asarray([False, False, True], dtype=bool)
        next_values = np.asarray([1.0, 1.5, 0.0], dtype=np.float32)
        advantages, returns = compute_gae(
            rewards, values, dones, next_values, gamma=0.9, gae_lambda=0.8
        )
        # delta2=1.5; delta1=2.35 -> adv1=2.35+0.72*1.5=3.43;
        # delta0=1.4 -> adv0=1.4+0.72*3.43=3.8696.
        self.assertAlmostEqual(float(advantages[2]), 1.5, places=5)
        self.assertAlmostEqual(float(advantages[1]), 3.43, places=5)
        self.assertAlmostEqual(float(advantages[0]), 3.8696, places=5)
        self.assertAlmostEqual(float(returns[0]), 4.3696, places=5)
        self.assertAlmostEqual(float(returns[1]), 4.43, places=5)
        self.assertAlmostEqual(float(returns[2]), 3.0, places=5)

    def test_phase_metrics_merge_and_ev(self) -> None:
        from balatro_fsd.training.token_online import PhaseMetrics

        m1 = PhaseMetrics()
        m1.update(
            3,
            kl1=0.1,
            kl15=0.2,
            top1=1.0,
            teacher_ent=0.5,
            student_ent=0.4,
            target_value=1.0,
            pred_value=1.0,
            action=3,
        )
        m1.update(
            3,
            kl1=0.3,
            kl15=0.4,
            top1=0.0,
            teacher_ent=0.5,
            student_ent=0.6,
            target_value=2.0,
            pred_value=1.0,
            action=4,
        )
        m2 = PhaseMetrics()
        m2.update(
            3,
            kl1=0.5,
            kl15=0.6,
            top1=1.0,
            teacher_ent=0.5,
            student_ent=0.2,
            target_value=3.0,
            pred_value=2.0,
            action=3,
        )
        merged = PhaseMetrics()
        merged.merge_state(m1.to_state())
        merged.merge_state(m2.to_state())
        report = merged.metrics(value_std=2.0)
        shop = report["per_phase"]["shop"]
        self.assertEqual(shop["count"], 3)
        self.assertAlmostEqual(shop["kl_t1"], 0.3, places=6)
        self.assertAlmostEqual(shop["kl_t15"], 0.4, places=6)
        self.assertAlmostEqual(shop["top1_match"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(shop["value_mse_norm"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(shop["value_mse_raw"], (2.0 / 3.0) * 4.0, places=6)
        # target=[1,2,3], pred=[1,1,2] -> Var(err)=2/9, Var(target)=2/3 -> EV=2/3.
        self.assertTrue(math.isclose(shop["value_ev"], 2.0 / 3.0, abs_tol=1e-5))
        self.assertEqual(shop["action_counts"]["3"], 2)
        self.assertEqual(report["overall"]["count"], 3)

    def test_kl_schedule_gate_decay_and_cutoff(self) -> None:
        from balatro_fsd.training.token_online import TeacherKlSchedule

        sched = TeacherKlSchedule(
            beta0=0.1,
            decay_fraction=0.3,
            hard_cutoff=0.6,
            stable_approx_kl=0.02,
            stable_ev=0.6,
        )
        # Unstable metrics keep beta at beta0.
        self.assertAlmostEqual(sched.beta(0.1, approx_kl=0.05, explained_variance=0.8), 0.1)
        self.assertFalse(sched.decay_started)
        # Stable metrics start cosine decay.
        self.assertAlmostEqual(sched.beta(0.1, approx_kl=0.01, explained_variance=0.8), 0.1)
        self.assertTrue(sched.decay_started)
        self.assertTrue(math.isclose(sched.beta(0.1, approx_kl=0.01, explained_variance=0.8), 0.1))
        mid = sched.beta(0.25, approx_kl=0.01, explained_variance=0.8)
        self.assertTrue(0.0 < mid < 0.1)
        self.assertAlmostEqual(sched.beta(0.4, approx_kl=0.01, explained_variance=0.8), 0.0)
        # Hard cutoff forces beta=0 even if decay never started.
        sched2 = TeacherKlSchedule(beta0=0.1, hard_cutoff=0.6)
        self.assertAlmostEqual(sched2.beta(0.59, approx_kl=1.0, explained_variance=0.0), 0.1)
        self.assertEqual(sched2.beta(0.6, approx_kl=1.0, explained_variance=0.0), 0.0)
        # State round-trip preserves decay progress.
        restored = TeacherKlSchedule.from_state_dict(sched.state_dict())
        self.assertTrue(restored.decay_started)
        self.assertAlmostEqual(restored.decay_start_progress, 0.1)

    def test_value_bucket_metrics_cell_ev(self) -> None:
        from balatro_fsd.training.token_online import ValueBucketMetrics

        m1 = ValueBucketMetrics()
        m1.update(3, 7.0, target_value=1.0, pred_value=0.8)
        m1.update(3, 8.0, target_value=3.0, pred_value=3.2)
        m1.update(10, 60.0, target_value=2.0, pred_value=2.0)
        m2 = ValueBucketMetrics()
        m2.update(3, 10.0, target_value=5.0, pred_value=4.5)
        merged = ValueBucketMetrics()
        merged.merge_state(m1.to_state())
        merged.merge_state(m2.to_state())
        report = merged.metrics(value_std=2.0, min_cell_count=2)
        self.assertEqual(report["by_ante"]["3"]["count"], 3)
        self.assertEqual(report["by_ante"]["10+"]["count"], 1)
        self.assertEqual(report["by_money"]["5-12"]["count"], 3)
        self.assertEqual(report["by_cell"]["3|5-12"]["count"], 3)
        self.assertEqual(report["by_cell"]["10+|>=50"]["count"], 1)
        self.assertEqual(report["cell_weighted_ev"]["rows"], 3)
        self.assertTrue(math.isfinite(report["cell_weighted_ev"]["ev"]))

    def test_phase_macro_mean_equal_phase_budget(self) -> None:
        import torch

        from balatro_fsd.training.token_online import phase_macro_mean

        values = torch.tensor([1.0, 1.0, 3.0, 5.0])
        phases = torch.tensor([0, 0, 1, 2])
        self.assertAlmostEqual(float(values.mean()), 2.5, places=6)
        # Equal weight per active phase: (mean phase0 + phase1 + phase2) / 3.
        self.assertAlmostEqual(float(phase_macro_mean(values, phases)), 3.0, places=6)

    def test_clipped_value_loss_and_lr_factor(self) -> None:
        import torch

        from balatro_fsd.training.token_online import clipped_value_loss, linear_lr_factor

        returns = torch.tensor([1.0, 1.0])
        old = torch.tensor([0.0, 0.0])
        within = torch.tensor([0.1, 0.1])
        overshoot = torch.tensor([0.5, 0.5])
        # Disabled clip matches MSE.
        self.assertAlmostEqual(
            float(clipped_value_loss(within, old, returns, 0.0)),
            float(((within - returns) ** 2).mean()),
            places=6,
        )
        # Within clip: unclipped error is used.
        self.assertAlmostEqual(
            float(clipped_value_loss(within, old, returns, 0.2)),
            float(((within - returns) ** 2).mean()),
            places=6,
        )
        # Overshoot: max selects the clipped (constant) branch to curb the update.
        self.assertAlmostEqual(
            float(clipped_value_loss(overshoot, old, returns, 0.2)),
            float(((old + 0.2 - returns) ** 2).mean()),
            places=6,
        )
        self.assertAlmostEqual(linear_lr_factor(0.0, 0.25), 1.0, places=6)
        self.assertAlmostEqual(linear_lr_factor(0.5, 0.25), 0.625, places=6)
        self.assertAlmostEqual(linear_lr_factor(1.0, 0.25), 0.25, places=6)

    def test_detach_value_trunk_blocks_critic_gradient(self) -> None:
        import torch

        from balatro_fsd.training.token_encoder import (
            GLOBAL_TOKEN_DIM,
            GROUP_DIMS,
            GROUP_MAX_SLOTS,
            TOKEN_GROUPS,
            TOKEN_SEQ_LEN,
        )
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(0)

        def make_model(detach: bool) -> BalatroEntityTokenTransformer:
            return BalatroEntityTokenTransformer(
                d_model=64,
                nhead=2,
                num_layers=1,
                dim_feedforward=128,
                policy_head_mode="phase_multi",
                detach_value_trunk=detach,
            )

        g = torch.randn(2, GLOBAL_TOKEN_DIM)
        groups = [
            torch.randn(2, GROUP_MAX_SLOTS[name], GROUP_DIMS[name])
            for name in TOKEN_GROUPS
        ]
        cats = torch.zeros(2, TOKEN_SEQ_LEN - 1, 7, dtype=torch.long)
        pad = torch.zeros(2, TOKEN_SEQ_LEN, dtype=torch.bool)

        shared = make_model(False)
        shared.zero_grad(set_to_none=True)
        shared(g, groups, cats, pad)["value"].pow(2).mean().backward()
        self.assertGreater(float(shared.global_proj[0].weight.grad.norm()), 0.0)
        self.assertGreater(float(shared.value_head.weight.grad.norm()), 0.0)

        detached = make_model(True)
        detached.zero_grad(set_to_none=True)
        detached(g, groups, cats, pad)["value"].pow(2).mean().backward()
        trunk_grad = detached.global_proj[0].weight.grad
        self.assertTrue(trunk_grad is None or float(trunk_grad.norm()) == 0.0)
        self.assertGreater(float(detached.value_head.weight.grad.norm()), 0.0)

    def test_privileged_critic_actor_bit_exact_and_critic_gradient_isolated(self) -> None:
        import inspect
        import tempfile
        from pathlib import Path

        import torch

        from balatro_fsd.training.token_encoder import (
            GLOBAL_TOKEN_DIM,
            GROUP_DIMS,
            GROUP_MAX_SLOTS,
            TOKEN_GROUPS,
            TOKEN_SEQ_LEN,
        )
        from balatro_fsd.training.token_model import (
            PRIV_DIM,
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )
        from balatro_fsd.training.token_online import (
            actor_hash,
            load_token_checkpoint,
            save_token_checkpoint,
        )

        torch.manual_seed(3)
        kwargs = dict(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="phase_multi",
        )
        g = torch.randn(3, GLOBAL_TOKEN_DIM)
        groups = [
            torch.randn(3, GROUP_MAX_SLOTS[name], GROUP_DIMS[name])
            for name in TOKEN_GROUPS
        ]
        cats = torch.zeros(3, TOKEN_SEQ_LEN - 1, 7, dtype=torch.long)
        pad = torch.zeros(3, TOKEN_SEQ_LEN, dtype=torch.bool)
        priv = torch.randn(3, PRIV_DIM)

        # Actor logits must be bit-exact with/without privileged and after critic updates.
        legacy = BalatroEntityTokenTransformer(**kwargs)
        privileged = BalatroEntityTokenTransformer(**kwargs, use_privileged_critic=True)
        privileged.load_state_dict(legacy.state_dict(), strict=False)
        with torch.no_grad():
            privileged.critic_mlp.base.weight.copy_(legacy.value_head.weight)
            privileged.critic_mlp.base.bias.copy_(legacy.value_head.bias)
            privileged.critic_mlp.residual[-1].weight.zero_()
            privileged.critic_mlp.residual[-1].bias.zero_()
        self.assertEqual(
            actor_hash(privileged),
            actor_hash(legacy),
        )

        # `privileged` is never an argument of the actor/encoder methods.
        for fn in (
            BalatroEntityTokenTransformer.encode_sequence,
            BalatroEntityTokenTransformer._policy_logits,
        ):
            self.assertNotIn("privileged", inspect.signature(fn).parameters)

        legacy.eval()
        privileged.eval()
        with torch.no_grad():
            pub = legacy(g, groups, cats, pad)
            out0 = privileged(g, groups, cats, pad)
            out_priv = privileged(g, groups, cats, pad, privileged=priv)
            # Function-preserving transplant: value equals public value_head at init.
            self.assertTrue(
                torch.equal(out_priv["value"], pub["value"])
            )
            self.assertTrue(
                torch.equal(out_priv["policy_logits"], pub["policy_logits"])
            )
            self.assertTrue(torch.equal(out_priv["value"], out0["value"]))
            # Perturb the privileged residual: value changes, actor logits stay bit-exact.
            privileged.critic_mlp.residual[-1].weight.normal_(0.0, 0.1)
            out_priv2 = privileged(g, groups, cats, pad, privileged=priv)
            max_logit_diff = (
                out_priv2["policy_logits"] - pub["policy_logits"]
            ).abs().max().item()
            self.assertEqual(max_logit_diff, 0.0)
            self.assertGreater(
                (out_priv2["value"] - out0["value"]).abs().max().item(), 0.0
            )
            self.assertTrue(
                torch.equal(out_priv2["policy_logits"], pub["policy_logits"])
            )

        # Value-only loss with privileged features must not touch trunk/actor/p_win/ante.
        privileged.train()
        privileged.zero_grad(set_to_none=True)
        out = privileged(g, groups, cats, pad, privileged=priv)
        out["value"].pow(2).mean().backward()
        for name, p in privileged.named_parameters():
            if p.grad is None:
                continue
            if name.startswith(("value_head.", "critic_mlp.", "p_win_head.", "ante_head.")):
                continue
            self.assertLessEqual(float(p.grad.norm()), 0.0, msg=f"actor grad leaked: {name}")
        self.assertTrue(
            any(
                p.grad is not None and float(p.grad.norm()) > 0.0
                for name, p in privileged.named_parameters()
                if name.startswith("critic_mlp.")
            )
        )
        # Aux heads also read detached features.
        privileged.zero_grad(set_to_none=True)
        out = privileged(g, groups, cats, pad, privileged=priv)
        (out["p_win_logit"].pow(2).mean() + out["ante_pred"].pow(2).mean()).backward()
        trunk_grad = privileged.global_proj[0].weight.grad
        self.assertTrue(trunk_grad is None or float(trunk_grad.norm()) == 0.0)

        # Stage-1 checkpoint -> privileged critic load transplants value_head exactly.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stage1.pt"
            cfg = dict(kwargs)
            save_token_checkpoint(path, legacy, cfg, {}, {})
            loaded, loaded_cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
                path, device="cpu", use_privileged_critic=True
            )
            self.assertTrue(loaded.use_privileged_critic)
            self.assertIsNotNone(loaded.critic_mlp)
            self.assertNotIn("use_privileged_critic", cfg)
            loaded.eval()
            with torch.no_grad():
                old_val = legacy(g, groups, cats, pad)["value"]
                new_val_priv = loaded(g, groups, cats, pad, privileged=priv)["value"]
            self.assertTrue(torch.equal(old_val, new_val_priv))
            # Saved config can round-trip the privileged critic (Stage-2 eval).
            path2 = Path(tmp) / "stage2.pt"
            save_token_checkpoint(
                path2,
                loaded,
                {
                    **model_kwargs_from_config(loaded_cfg),
                    "use_privileged_critic": True,
                    "priv_dim": PRIV_DIM,
                },
                {},
                {},
            )
            reloaded, _c, _s, _vm, _vs, _o = load_token_checkpoint(path2, device="cpu")
            self.assertTrue(reloaded.use_privileged_critic)
            with torch.no_grad():
                self.assertTrue(
                    torch.equal(
                        reloaded(g, groups, cats, pad, privileged=priv)["value"],
                        new_val_priv,
                    )
                )

    def test_rollout_buffer_shapes_and_batch(self) -> None:
        import numpy as np

        from balatro_fsd.training.token_encoder import (
            ENTITY_SLOTS,
            GLOBAL_TOKEN_DIM,
            GROUP_DIMS,
            GROUP_MAX_SLOTS,
            NUM_CAT_FIELDS,
            TOKEN_GROUPS,
            TOKEN_SEQ_LEN,
        )
        from balatro_fsd.training.token_online import TokenRolloutBuffer

        from balatro_fsd.training.token_model import PRIV_DIM

        buf = TokenRolloutBuffer(2)
        tokens = {
            "global": np.zeros(GLOBAL_TOKEN_DIM, dtype=np.float32),
            "groups": {
                name: np.zeros((GROUP_MAX_SLOTS[name], GROUP_DIMS[name]), dtype=np.float32)
                for name in TOKEN_GROUPS
            },
            "cat_ids": np.zeros((ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=np.int64),
            "pad_mask": np.zeros(TOKEN_SEQ_LEN, dtype=bool),
        }
        mask = np.ones(36, dtype=bool)
        for i in range(2):
            buf.add(
                tokens,
                mask,
                action=i,
                log_prob=-1.0,
                value=0.5,
                reward=0.0,
                done=False,
                teacher_logits=np.zeros(36, dtype=np.float32),
                teacher_value=0.0,
                phase_idx=3,
                privileged=np.full(PRIV_DIM, float(i), dtype=np.float32),
            )
        batch = buf.batch_tensors(device="cpu")
        self.assertEqual(tuple(batch["global"].shape), (2, GLOBAL_TOKEN_DIM))
        self.assertEqual(len(batch["groups"]), len(TOKEN_GROUPS))
        for name in TOKEN_GROUPS:
            self.assertEqual(
                tuple(batch["groups"][TOKEN_GROUPS.index(name)].shape),
                (2, GROUP_MAX_SLOTS[name], GROUP_DIMS[name]),
            )
        self.assertEqual(tuple(batch["cat_ids"].shape), (2, ENTITY_SLOTS, NUM_CAT_FIELDS))
        self.assertEqual(tuple(batch["pad_mask"].shape), (2, TOKEN_SEQ_LEN))
        self.assertEqual(tuple(batch["privileged"].shape), (2, PRIV_DIM))
        self.assertTrue(
            np.array_equal(batch["privileged"].numpy(), np.asarray([[0.0], [1.0]]) * np.ones((1, PRIV_DIM), dtype=np.float32))
        )
        self.assertEqual(tuple(batch["action_mask"].shape), (2, 36))

    def test_subset_scorer_head_masks_counts_and_param_budget(self) -> None:
        import torch

        from balatro_fsd.training.token_encoder import (
            GLOBAL_TOKEN_DIM,
            GROUP_DIMS,
            GROUP_MAX_SLOTS,
            TOKEN_GROUPS,
            TOKEN_SEQ_LEN,
        )
        from balatro_fsd.training.token_model import (
            SUBSET_FEAT_DIM,
            SUBSET_MAX,
            BalatroEntityTokenTransformer,
        )

        torch.manual_seed(0)
        model = BalatroEntityTokenTransformer(
            d_model=256,
            nhead=4,
            num_layers=1,
            dim_feedforward=256,
            dropout=0.0,
            policy_head_mode="phase_multi",
            enable_subset_scorer=True,
        )
        model.eval()
        play_params = sum(p.numel() for p in model.play_scorer.parameters())
        disc_params = sum(p.numel() for p in model.disc_scorer.parameters())
        self.assertGreater(play_params, 0)
        self.assertEqual(play_params, disc_params)
        self.assertLess(play_params, 60_000)
        self.assertLess(play_params + disc_params, 120_000)
        g = torch.randn(2, GLOBAL_TOKEN_DIM)
        groups = [
            torch.randn(2, GROUP_MAX_SLOTS[name], GROUP_DIMS[name])
            for name in TOKEN_GROUPS
        ]
        cats = torch.zeros(2, TOKEN_SEQ_LEN - 1, 7, dtype=torch.long)
        pad = torch.zeros(2, TOKEN_SEQ_LEN, dtype=torch.bool)
        hand_start = 1
        pad[:, hand_start + 5 : hand_start + 16] = True
        play_masks = torch.zeros(2, SUBSET_MAX, dtype=torch.long)
        disc_masks = torch.zeros(2, SUBSET_MAX, dtype=torch.long)
        play_masks[0, 0] = 0b00001
        play_masks[0, 1] = 0b11111
        disc_masks[0, 0] = 0b00010
        play_masks[1, 0] = 0b101
        disc_masks[1, 0] = 0b1001
        self.assertEqual(model.play_scorer.phys_proj.in_features, 3 * SUBSET_FEAT_DIM)
        self.assertEqual(model.disc_scorer.phys_proj.in_features, 3 * SUBSET_FEAT_DIM)
        play_feats = torch.randn(2, SUBSET_MAX, SUBSET_FEAT_DIM)
        disc_feats = torch.randn(2, SUBSET_MAX, SUBSET_FEAT_DIM)
        play_counts = torch.tensor([2, 1])
        disc_counts = torch.tensor([1, 0])
        with torch.no_grad():
            out = model(
                g,
                groups,
                cats,
                pad,
                play_masks=play_masks,
                play_feats=play_feats,
                play_counts=play_counts,
                disc_masks=disc_masks,
                disc_feats=disc_feats,
                disc_counts=disc_counts,
            )
        self.assertEqual(tuple(out["hand_out"].shape), (2, 16, 256))
        self.assertEqual(tuple(out["play_subset_logits"].shape), (2, SUBSET_MAX))
        self.assertEqual(tuple(out["disc_subset_logits"].shape), (2, SUBSET_MAX))
        self.assertTrue(out["hand_pad_mask"][:, 5:].all())
        self.assertTrue(torch.isfinite(out["play_subset_logits"][0, :2]).all())
        self.assertTrue((out["play_subset_logits"][0, 2:] == -1.0e9).all())
        self.assertTrue(torch.isfinite(out["disc_subset_logits"][0, :1]).all())
        self.assertTrue((out["disc_subset_logits"][0, 1:] == -1.0e9).all())
        self.assertTrue((out["disc_subset_logits"][1] == -1.0e9).all())

        # Padded hand tokens must not leak into pooled subset representations.
        groups_pad_changed = [x.clone() for x in groups]
        groups_pad_changed[0][:, 5:, :] = 123.0
        with torch.no_grad():
            out2 = model(
                g,
                groups_pad_changed,
                cats,
                pad,
                play_masks=play_masks,
                play_feats=play_feats,
                play_counts=play_counts,
                disc_masks=disc_masks,
                disc_feats=disc_feats,
                disc_counts=disc_counts,
            )
        self.assertTrue(
            torch.allclose(
                out["play_subset_logits"][0, :2],
                out2["play_subset_logits"][0, :2],
                atol=1e-5,
            )
        )

        # Gradients from subset loss reach both independent scorers.
        model.zero_grad(set_to_none=True)
        out_grad = model(
            g,
            groups,
            cats,
            pad,
            play_masks=play_masks,
            play_feats=play_feats,
            play_counts=play_counts,
            disc_masks=disc_masks,
            disc_feats=disc_feats,
            disc_counts=disc_counts,
        )
        out_grad["play_subset_logits"][0, :2].pow(2).mean().backward()
        self.assertGreater(
            float(model.play_scorer.out.weight.grad.abs().sum()), 0.0
        )
        model.zero_grad(set_to_none=True)
        out_grad2 = model(
            g,
            groups,
            cats,
            pad,
            play_masks=play_masks,
            play_feats=play_feats,
            play_counts=play_counts,
            disc_masks=disc_masks,
            disc_feats=disc_feats,
            disc_counts=disc_counts,
        )
        out_grad2["disc_subset_logits"][0, :1].pow(2).mean().backward()
        self.assertGreater(
            float(model.disc_scorer.out.weight.grad.abs().sum()), 0.0
        )

    def test_v16_checkpoint_subset_scorer_preserves_macro_logits(self) -> None:
        from pathlib import Path

        import torch

        from balatro_fsd.training.token_encoder import (
            GLOBAL_TOKEN_DIM,
            GROUP_DIMS,
            GROUP_MAX_SLOTS,
            TOKEN_GROUPS,
            TOKEN_SEQ_LEN,
        )
        from balatro_fsd.training.token_model import SUBSET_FEAT_DIM, SUBSET_MAX
        from balatro_fsd.training.token_online import load_token_checkpoint

        v16 = (
            Path(__file__).resolve().parents[2]
            / "artifacts"
            / "entity_token_v16_goldfocus_cliff_100m_seg8_100m_512x32k_lr5e5.pt"
        )
        if not v16.exists():
            self.skipTest("v16 checkpoint not present")
        base, _c0, _s0, _vm0, _vs0, _o0 = load_token_checkpoint(
            v16, device="cpu", dropout=0.0, enable_subset_scorer=False
        )
        head, _c1, _s1, _vm1, _vs1, _o1 = load_token_checkpoint(
            v16, device="cpu", dropout=0.0, enable_subset_scorer=True
        )
        base.use_bf16_autocast = False
        head.use_bf16_autocast = False
        base.eval()
        head.eval()
        torch.manual_seed(5)
        g = torch.randn(2, GLOBAL_TOKEN_DIM)
        groups = [
            torch.randn(2, GROUP_MAX_SLOTS[name], GROUP_DIMS[name])
            for name in TOKEN_GROUPS
        ]
        cats = torch.zeros(2, TOKEN_SEQ_LEN - 1, 7, dtype=torch.long)
        pad = torch.zeros(2, TOKEN_SEQ_LEN, dtype=torch.bool)
        pad[:, 1 + 10 : 1 + 16] = True
        play_masks = torch.zeros(2, SUBSET_MAX, dtype=torch.long)
        disc_masks = torch.zeros(2, SUBSET_MAX, dtype=torch.long)
        play_masks[:, 0] = 0b11
        disc_masks[:, 0] = 0b1
        play_feats = torch.randn(2, SUBSET_MAX, SUBSET_FEAT_DIM)
        disc_feats = torch.randn(2, SUBSET_MAX, SUBSET_FEAT_DIM)
        play_counts = torch.tensor([1, 1])
        disc_counts = torch.tensor([1, 1])
        with torch.no_grad():
            out0 = base(g, groups, cats, pad)
            out1 = head(
                g,
                groups,
                cats,
                pad,
                play_masks=play_masks,
                play_feats=play_feats,
                play_counts=play_counts,
                disc_masks=disc_masks,
                disc_feats=disc_feats,
                disc_counts=disc_counts,
            )
        max_logit_diff = float(
            (out0["policy_logits"] - out1["policy_logits"]).abs().max()
        )
        self.assertEqual(max_logit_diff, 0.0)

    def test_subset_helpers_sample_logprob_and_entropy(self) -> None:
        import numpy as np
        import torch

        from balatro_fsd.training.token_online import (
            sample_subset_selection,
            subset_entropy,
            subset_select_log_prob,
        )

        play_logits = torch.tensor(
            [
                [2.0, 1.0, 0.0, -1.0],
                [0.5, 0.4, 0.3, 0.2],
                [1.0, 1.0, 1.0, 1.0],
            ]
        )
        disc_logits = torch.tensor(
            [
                [0.0, 1.0, 2.0, 3.0],
                [1.5, 1.0, 0.5, 0.0],
                [0.1, 0.2, 0.3, 0.4],
            ]
        )
        play_counts = torch.tensor([2, 4, 0])
        disc_counts = torch.tensor([3, 0, 2])
        actions = torch.tensor([3, 4, 5])
        idx, logp = sample_subset_selection(
            play_logits=play_logits,
            disc_logits=disc_logits,
            macro_actions=actions,
            play_counts=play_counts,
            disc_counts=disc_counts,
            generator=torch.Generator().manual_seed(13),
        )
        self.assertIn(int(idx[0]), (0, 1))
        self.assertEqual(int(idx[1]), 0)
        self.assertEqual(int(idx[2]), 0)
        self.assertAlmostEqual(float(logp[1]), 0.0, places=6)
        self.assertAlmostEqual(float(logp[2]), 0.0, places=6)
        joint = subset_select_log_prob(
            play_logits, disc_logits, actions, torch.as_tensor(idx), play_counts, disc_counts
        )
        self.assertTrue(torch.allclose(joint, logp, atol=1e-6))

        ent_p = subset_entropy(play_logits, play_counts)
        ent_d = subset_entropy(disc_logits, disc_counts)
        self.assertTrue(torch.isfinite(ent_p).all())
        self.assertTrue(torch.isfinite(ent_d).all())
        self.assertGreater(float(ent_p[0]), 0.0)
        self.assertAlmostEqual(float(ent_p[2]), 0.0, places=6)
        self.assertAlmostEqual(float(ent_d[1]), 0.0, places=6)

        # Sampling only ever picks valid slots (< count).
        mask_ok = np.zeros(20, dtype=bool)
        for seed in range(20):
            idx2, _ = sample_subset_selection(
                play_logits=play_logits,
                disc_logits=disc_logits,
                macro_actions=actions,
                play_counts=play_counts,
                disc_counts=disc_counts,
                generator=torch.Generator().manual_seed(seed),
            )
            mask_ok[seed] = int(idx2[0]) < 2
        self.assertTrue(mask_ok.all())


if __name__ == "__main__":
    unittest.main()
