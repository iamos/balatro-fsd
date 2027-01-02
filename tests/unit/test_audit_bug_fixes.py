"""Regression unit tests for audit bug fixes (CPU-only)."""

from __future__ import annotations

import ast
import inspect
import math
import unittest
from pathlib import Path
from typing import get_type_hints

import torch

from balatro_fsd.search.belief_macro_spec import belief_macro_kl_loss
from balatro_fsd.training.exit_distill import compute_exit_ce_loss_and_acc
from balatro_fsd.training.resource_monitor import LightweightTBLogger
from balatro_fsd.training.run_foresight import (
    ALL_TARGET_NAMES,
    RunForesightHead,
)


class _StubSubsetModel(torch.nn.Module):
    """Minimal CPU stub model for exercising exit_distill subset-slot guards."""

    enable_subset_scorer = True
    use_physics_skip = False

    def __init__(self) -> None:
        super().__init__()
        self.type_logits = torch.nn.Parameter(torch.zeros(17))
        self.play_scorer_called = False
        self.disc_scorer_called = False

    def play_scorer(self, *args: object) -> torch.Tensor:
        self.play_scorer_called = True
        raise AssertionError("play_scorer must not be called for OOB subset slot")

    def disc_scorer(self, *args: object) -> torch.Tensor:
        self.disc_scorer_called = True
        raise AssertionError("disc_scorer must not be called for OOB subset slot")

    def forward(
        self,
        global_obs: torch.Tensor,
        groups: list[torch.Tensor],
        cat_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        privileged: object = None,
        **kwargs: object,
    ) -> dict[str, torch.Tensor]:
        bsz = int(global_obs.shape[0])
        return {
            "policy_logits": self.type_logits.unsqueeze(0).expand(bsz, -1),
            "features": torch.zeros((bsz, 4), dtype=torch.float32),
            "hand_out": torch.zeros((bsz, 2, 4), dtype=torch.float32),
            "hand_pad_mask": torch.zeros((bsz, 2), dtype=torch.bool),
        }


class TestAuditBugFixes(unittest.TestCase):
    def test_ppo_trainer_subset_entropy_import_not_shadowed(self) -> None:
        """F811 fix: subset_entropy is not imported in ppo_trainer while keyword arg stays intact."""  # noqa: E501
        ppo_path = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "balatro_fsd"
            / "training"
            / "ppo_trainer.py"
        )
        tree = ast.parse(ppo_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    self.assertNotEqual(
                        alias.asname or alias.name,
                        "subset_entropy",
                        "ppo_trainer must not import unused subset_entropy (F811)",
                    )
        optim_path = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "balatro_fsd"
            / "training"
            / "ppo_optim.py"
        )
        optim_tree = ast.parse(optim_path.read_text(encoding="utf-8"))
        fn_node = next(
            node
            for node in optim_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "apply_subset_ent_floor_boost"
        )
        arg_names = [a.arg for a in fn_node.args.args]
        self.assertIn("subset_entropy", arg_names)
        ns: dict[str, object] = {"math": math}
        exec(
            compile(ast.Module(body=[fn_node], type_ignores=[]), str(ppo_path), "exec"),
            ns,
        )
        apply_fn = ns["apply_subset_ent_floor_boost"]
        boosted = apply_fn(  # type: ignore[operator]
            current_coef=0.01,
            subset_entropy=0.1,
            floor=0.5,
            base_coef=0.02,
            max_coef=0.1,
            boost=2.0,
        )
        self.assertAlmostEqual(boosted, 0.03, places=7)
        unboosted = apply_fn(  # type: ignore[operator]
            current_coef=0.01,
            subset_entropy=0.8,
            floor=0.5,
            base_coef=0.02,
            max_coef=0.1,
            boost=2.0,
        )
        self.assertAlmostEqual(unboosted, 0.01, places=7)

    def test_resource_monitor_path_type_hint_resolves(self) -> None:
        """F821 fix: Path is imported at module scope so get_type_hints succeeds."""
        hints = get_type_hints(LightweightTBLogger.__init__)
        self.assertIn("log_dir", hints)

    def test_run_foresight_ignores_nonfinite_weights(self) -> None:
        """NaN/Inf weights in RunForesightHead.compute_loss must not poison total_loss."""
        torch.manual_seed(0)
        head = RunForesightHead(d_model=8, hidden_dim=8, detach_input=True)
        features = torch.randn((4, 8), dtype=torch.float32)
        targets = {name: torch.zeros((4,), dtype=torch.float32) for name in ALL_TARGET_NAMES}
        valid = {name: torch.ones((4,), dtype=torch.float32) for name in ALL_TARGET_NAMES}
        weights = {name: 0.0 for name in ALL_TARGET_NAMES}
        weights["surv_ante_1"] = float("nan")
        weights["boss_clear"] = float("inf")
        weights["econ_interest_25"] = 0.25

        loss, metrics = head.compute_loss(features, targets, valid, weights=weights)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(math.isfinite(metrics["aux_total_loss"]))
        self.assertAlmostEqual(metrics["aux_active_weight"], 0.25, places=6)
        loss.backward()
        for param in head.parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all().item())

    def test_belief_macro_kl_loss_masked_nan_no_support(self) -> None:
        """Masked NaN/Inf logits with empty support must yield finite 0.0 loss and grad."""
        logits = torch.tensor(
            [[float("nan"), float("inf"), float("-inf")], [1.0, 2.0, 3.0]],
            dtype=torch.float32,
            requires_grad=True,
        )
        pi_search = torch.tensor(
            [[0.0, 0.0, 0.0], [0.2, 0.3, 0.5]],
            dtype=torch.float32,
        )
        legal_mask = torch.tensor(
            [[False, False, False], [True, True, True]],
            dtype=torch.bool,
        )
        per_row = belief_macro_kl_loss(logits, pi_search, legal_mask, reduction="none")
        self.assertTrue(torch.isfinite(per_row).all().item())
        self.assertEqual(float(per_row[0].item()), 0.0)
        mean_loss = belief_macro_kl_loss(logits, pi_search, legal_mask, reduction="mean")
        self.assertTrue(torch.isfinite(mean_loss).item())
        mean_loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad[1]).all().item())
        self.assertEqual(float(logits.grad[0].abs().sum().item()), 0.0)

    def test_exit_distill_oob_subset_slot_guarded(self) -> None:
        """Out-of-bounds best_play_slot / best_disc_slot must not raise IndexError."""
        model = _StubSubsetModel()
        bsz = 2
        at_mask = torch.ones((bsz, 17), dtype=torch.bool)
        ent_mask = torch.zeros((bsz, 17, 49), dtype=torch.bool)
        batch = {
            "global": torch.zeros((bsz, 8), dtype=torch.float32),
            "groups": [],
            "cat_ids": torch.zeros((bsz, 1, 1), dtype=torch.long),
            "pad_mask": torch.zeros((bsz, 1), dtype=torch.bool),
            "action_type_mask": at_mask,
            "entity_mask": ent_mask,
            "card_active": torch.zeros((bsz, 8), dtype=torch.long),
            "card_min": torch.zeros((bsz, 8), dtype=torch.long),
            "card_max": torch.zeros((bsz, 8), dtype=torch.long),
            "card_allowed": torch.zeros((bsz, 8), dtype=torch.long),
            "card_forced": torch.zeros((bsz, 8), dtype=torch.long),
            "best_action_type": torch.tensor([3, 4], dtype=torch.long),
            "best_entity_slot": torch.zeros((bsz,), dtype=torch.long),
            "best_target_mask": torch.zeros((bsz,), dtype=torch.long),
            # OOB: >= play_counts / disc_counts (1) and >= mask width (2)
            "best_play_slot": torch.tensor([5, -1], dtype=torch.long),
            "best_disc_slot": torch.tensor([-1, 1], dtype=torch.long),
            "play_counts": torch.tensor([1, 0], dtype=torch.long),
            "disc_counts": torch.tensor([0, 1], dtype=torch.long),
            "play_masks": torch.zeros((bsz, 2), dtype=torch.long),
            "disc_masks": torch.zeros((bsz, 2), dtype=torch.long),
            "play_feats": torch.zeros((bsz, 2, 1), dtype=torch.float32),
            "disc_feats": torch.zeros((bsz, 2, 1), dtype=torch.float32),
        }
        ce, acc = compute_exit_ce_loss_and_acc(
            model, batch, device=torch.device("cpu"), loss_mode="hard_ce"
        )
        self.assertTrue(torch.isfinite(ce).item())
        self.assertTrue(torch.isfinite(acc).item())
        self.assertFalse(model.play_scorer_called)
        self.assertFalse(model.disc_scorer_called)

    def test_exporter_playhand_stall_fix_binds_loop_receiver(self) -> None:
        """B023 fix: receiver_factory lambdas must bind receiver as a default arg."""
        test_path = Path(__file__).with_name("test_exporter_playhand_stall_fix.py")
        tree = ast.parse(test_path.read_text(encoding="utf-8"))
        found = 0
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.keyword)
                and node.arg == "receiver_factory"
                and isinstance(node.value, ast.Lambda)
            ):
                found += 1
                if isinstance(node.value.body, ast.Name) and node.value.body.id == "_receiver":
                    self.assertTrue(any(a.arg == "_receiver" for a in node.value.args.args))
        self.assertGreaterEqual(found, 2)

    def test_grvc_calibration_no_duplicate_train_after_block(self) -> None:
        """grvc_calibration.calibrate_pwin_head should compute train_probs_after once."""
        from balatro_fsd.review.grvc_calibration import calibrate_pwin_head

        src = inspect.getsource(calibrate_pwin_head)
        self.assertEqual(src.count("train_probs_after ="), 1)


if __name__ == "__main__":
    unittest.main()
