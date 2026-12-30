"""CPU unit tests for ARM-4-FILTERED-BC collector/trainer helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

if "balatro_fsd._native" not in sys.modules:
    try:
        import balatro_fsd._native  # type: ignore[import-not-found]  # noqa: F401
    except ModuleNotFoundError:
        _stub_native = types.ModuleType("balatro_fsd._native")
        _stub_native.NativeHybridVecEnv = object  # type: ignore[attr-defined]
        _stub_native.NativeEvalArena = object  # type: ignore[attr-defined]
        _stub_native.NativeClosedLoopRollout = object  # type: ignore[attr-defined]
        sys.modules["balatro_fsd._native"] = _stub_native

from balatro_fsd.review.postgame_review import _run_obs_buffers  # noqa: E402
from balatro_fsd.training.checkpoint import load_token_checkpoint  # noqa: E402
from balatro_fsd.training.exit_distill import (  # noqa: E402
    ExitDistillationDataset,
    compute_exit_ce_loss_and_acc,
)
from balatro_fsd.training.obs_versions import (  # noqa: E402
    TOKEN_GROUPS,
    group_flat_offsets_for_version,
)
from balatro_fsd.training.token_model import (  # noqa: E402
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
)
from balatro_fsd.training.vocab import BOSS_BLIND_KEYS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"


def _load_script(name: str, filename: str) -> Any:
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


COLLECTOR = _load_script(
    "_test_collect_filtered_winner_bc", "collect_filtered_winner_bc.py"
)
TRAINER = _load_script(
    "_test_train_filtered_winner_bc", "train_filtered_winner_bc.py"
)


def _make_step_buffers() -> dict[str, Any]:
    obs_version = "v11_zero_drop_p2"
    buffers = _run_obs_buffers(2, obs_version)
    for arr in buffers.values():
        arr[...] = 0
    buffers["global"][:, 1] = 1.0  # phase = selecting_hand
    buffers["at_mask"][0] = np.uint32((1 << 3) | (1 << 9))
    buffers["at_mask"][1] = np.uint32(1 << 9)
    buffers["play_masks"][0, 0] = 5
    buffers["play_masks"][0, 1] = 7
    buffers["play_counts"][0] = 2
    buffers["play_feats"][0, 0, 2] = 1.0
    buffers["disc_masks"][0, 0] = 3
    buffers["disc_counts"][0] = 1
    buffers["physics"][0, :] = 0.01
    buffers["physics"][1, :] = 0.02
    buffers["mask"][..., :] = 1
    return buffers


def _step_for_seed(
    buffers: dict[str, Any],
    seed_id: str,
    *,
    row: int = 0,
    decision_index: int = 0,
    action_type: int = 3,
    card_mask: int = 5,
    phase_idx: int = 1,
) -> dict[str, Any]:
    return COLLECTOR.build_step_record(
        buffers,
        row,
        action_type=action_type,
        entity_slot=0,
        card_mask=card_mask,
        target_mask=0,
        phase_idx=phase_idx,
        decision_index=decision_index,
        stake=8,
        seed_id=seed_id,
    )


def _make_run_record(
    buffers: dict[str, Any],
    seed_id: str,
    *,
    won: bool,
    csell_count: int,
    hl1_fatal_count: int,
    with_steps: bool = True,
    steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    step_list = (
        list(steps)
        if steps is not None
        else (
            [
                _step_for_seed(buffers, seed_id, decision_index=0),
                _step_for_seed(
                    buffers,
                    seed_id,
                    row=1,
                    decision_index=1,
                    action_type=9,
                    card_mask=0,
                    phase_idx=3,
                ),
            ]
            if with_steps
            else []
        )
    )
    return {
        "seed_id": seed_id,
        "won": won,
        "csell_count": csell_count,
        "hl1_fatal_count": hl1_fatal_count,
        "missed_oneshot_count": csell_count + hl1_fatal_count,
        "steps": step_list,
    }


class TestFilteredWinnerBcHelpers(unittest.TestCase):
    def test_forbidden_seed_prefixes_are_rejected(self) -> None:
        for bad in (
            "GOLD_BENCH_0",
            "WHITE_BENCH_1",
            "GOLD_HOLDOUT1_0",
            "SEALED_HOLDOUT2_9",
            "DIAG_PROBE_W_0",
            "STAKE_DIAG_3",
            "TOKEN_TRAIN_V42_0",
            "FSD_BENCH_0",
            "EXIT_TRAIN_2000",
            "EXIT_TRAIN_000",
            "",
        ):
            with self.subTest(seed=bad), self.assertRaises(ValueError):
                COLLECTOR.validate_filtered_seed(bad)
        self.assertEqual(
            COLLECTOR.validate_filtered_seed("EXIT_TRAIN_1999"), "EXIT_TRAIN_1999"
        )
        with self.assertRaises(ValueError):
            COLLECTOR.filter_run_records(
                [
                    {
                        "seed_id": "GOLD_BENCH_0",
                        "won": True,
                        "csell_count": 0,
                        "hl1_fatal_count": 0,
                        "steps": [{"dummy": 1}],
                    }
                ]
            )

    def test_csell_and_hl1_fatal_predicates(self) -> None:
        phases = np.array([1, 1, 1, 1, 1, 3], dtype=np.int64)
        play_feats = np.zeros((6, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
        play_feats[0, 0, 2] = 1.0
        for row in (1, 2, 3, 4, 5):
            play_feats[row, 0, 2] = 1.0
        play_counts = np.ones((6,), dtype=np.int64)
        actions = np.array([3, 4, 3, 13, 13, 13], dtype=np.int64)
        chosen_slots = {0: 0, 2: 1}  # row 0 clears; row 2 chooses non-clearing slot
        hands_left = np.array([1, 2, 1, 2, 0, 1], dtype=np.int64)
        is_verdant = np.array([False, False, False, False, True, False])
        diags = COLLECTOR.compute_step_diagnostics(
            phases=phases,
            play_feats=play_feats,
            play_counts=play_counts,
            actions=actions,
            chosen_play_slots=chosen_slots,
            hands_left=hands_left,
            is_verdant_leaf=is_verdant,
        )
        self.assertEqual(diags[0]["csell_delta"], 0)
        self.assertEqual(diags[0]["missed_oneshot_delta"], 0)
        self.assertEqual(diags[0]["hl1_fatal_delta"], 0)
        # Discard with clearing play, hands_left=2: missed but not fatal.
        self.assertEqual(diags[1]["missed_oneshot_delta"], 1)
        self.assertEqual(diags[1]["miss_kind"], "macro_discard")
        self.assertEqual(diags[1]["hl1_fatal_delta"], 0)
        # Non-clearing PlayHand subset at hl1 is fatal.
        self.assertEqual(diags[2]["missed_oneshot_delta"], 1)
        self.assertEqual(diags[2]["miss_kind"], "subset")
        self.assertEqual(diags[2]["hl1_fatal_delta"], 1)
        # SellJoker in selecting_hand (non-Verdant) is csell + missed at hl>1.
        self.assertEqual(diags[3]["csell_delta"], 1)
        self.assertEqual(diags[3]["missed_oneshot_delta"], 1)
        self.assertEqual(diags[3]["miss_kind"], "macro_sell_joker")
        self.assertEqual(diags[3]["hl1_fatal_delta"], 0)
        # Verdant Leaf SellJoker is excluded from csell, still missed if lethal.
        self.assertEqual(diags[4]["csell_delta"], 0)
        self.assertEqual(diags[4]["missed_oneshot_delta"], 1)
        self.assertEqual(diags[4]["hl1_fatal_delta"], 1)
        # Shop-phase action is neither csell nor a combat missed-oneshot.
        self.assertEqual(diags[5]["csell_delta"], 0)
        self.assertEqual(diags[5]["missed_oneshot_delta"], 0)
        self.assertEqual(diags[5]["hl1_fatal_delta"], 0)

    def test_verdant_leaf_public_features(self) -> None:
        offsets = group_flat_offsets_for_version("v11_zero_drop_p2")
        boss_off = int(offsets[TOKEN_GROUPS.index("boss")])
        leaf_idx = BOSS_BLIND_KEYS.index("bl_final_leaf")
        group = np.zeros((2, int(offsets[-1])), dtype=np.float32)
        group[0, boss_off + leaf_idx] = 1.0
        group[0, boss_off + 57] = 0.0
        group[1, boss_off + leaf_idx] = 1.0
        group[1, boss_off + 57] = 1.0
        flags = COLLECTOR.compute_is_verdant_leaf(
            group, 2, boss_group_offset=boss_off, verdant_leaf_feat_idx=leaf_idx
        )
        self.assertTrue(bool(flags[0]))
        self.assertFalse(bool(flags[1]))

    def test_filter_run_records_strict_and_relaxed(self) -> None:
        buffers = _make_step_buffers()
        records = [
            _make_run_record(
                buffers, "EXIT_TRAIN_0", won=True, csell_count=0, hl1_fatal_count=0
            ),
            _make_run_record(
                buffers, "EXIT_TRAIN_1", won=True, csell_count=1, hl1_fatal_count=0
            ),
            _make_run_record(
                buffers, "EXIT_TRAIN_2", won=False, csell_count=0, hl1_fatal_count=0
            ),
            _make_run_record(
                buffers, "EXIT_TRAIN_3", won=True, csell_count=0, hl1_fatal_count=1
            ),
            _make_run_record(
                buffers,
                "EXIT_TRAIN_4",
                won=True,
                csell_count=0,
                hl1_fatal_count=0,
                with_steps=False,
            ),
        ]
        kept, summary = COLLECTOR.filter_run_records(
            records, max_csell=0, max_hl1_fatal=0, require_win=True
        )
        self.assertEqual(summary["total_runs"], 5)
        self.assertEqual(summary["kept_runs"], 1)
        self.assertEqual(summary["kept_steps"], 2)
        self.assertEqual(summary["dropped_total"], 4)
        self.assertEqual(
            summary["dropped_by_reason"],
            {
                "not_won": 1,
                "csell_exceeded": 1,
                "hl1_fatal_exceeded": 1,
                "no_steps": 1,
            },
        )
        self.assertEqual([s["seed_id"] for s in kept], ["EXIT_TRAIN_0", "EXIT_TRAIN_0"])
        self.assertEqual([int(s["decision_index"]) for s in kept], [0, 1])

        kept_relaxed, summary_relaxed = COLLECTOR.filter_run_records(
            records, max_csell=1, max_hl1_fatal=1, require_win=True
        )
        self.assertEqual(summary_relaxed["kept_runs"], 3)
        self.assertEqual(summary_relaxed["kept_steps"], 6)
        self.assertEqual(summary_relaxed["dropped_by_reason"]["not_won"], 1)
        self.assertEqual(summary_relaxed["dropped_by_reason"]["no_steps"], 1)
        self.assertEqual(len(kept_relaxed), 6)

        kept_no_win, summary_no_win = COLLECTOR.filter_run_records(
            records, max_csell=0, max_hl1_fatal=0, require_win=False
        )
        # EXIT_TRAIN_2 (lost) becomes eligible; csell/hl1/no_steps still drop.
        self.assertEqual(summary_no_win["kept_runs"], 2)
        self.assertEqual(summary_no_win["kept_steps"], 4)
        self.assertEqual(len(kept_no_win), 4)

    def test_cli_defaults_and_forbidden_parser_inputs(self) -> None:
        parser = COLLECTOR.build_parser()
        args = parser.parse_args(
            ["--out-filtered", "out.npz", "--summary-out", "summary.json"]
        )
        self.assertEqual(args.stake, 8)
        self.assertEqual(args.deck, "b_red")
        self.assertEqual(args.obs_version, "v11_zero_drop_p2")
        self.assertEqual(args.seed_max_index, 1999)
        self.assertTrue(args.require_win)
        self.assertEqual(args.max_csell, 0)
        self.assertEqual(args.max_hl1_fatal, 0)
        self.assertEqual(args.device, "cpu")
        with self.assertRaises(ValueError):
            COLLECTOR.validate_filtered_seed("GOLD_BENCH_0", max_index=1999)
        with self.assertRaises(ValueError):
            COLLECTOR.validate_filtered_seed("SEALED_HOLDOUT2_0", max_index=1999)

    def test_trainer_contract_constants(self) -> None:
        self.assertEqual(TRAINER.V43_BC_INIT_KWARGS["obs_version"], "v11_zero_drop_p2")
        self.assertEqual(TRAINER.V43_BC_INIT_KWARGS["policy_head_mode"], "pointer_v1")
        self.assertEqual(TRAINER.V43_BC_INIT_KWARGS["v43_val_l3_grad_scale"], 0.0)
        self.assertTrue(TRAINER.V43_BC_INIT_KWARGS["use_v43_phase_routed_pma"])
        self.assertTrue(TRAINER.V43_BC_INIT_KWARGS["use_v43_combat_macro_gate"])
        self.assertEqual(TRAINER.V43_BC_INIT_KWARGS["critic_vmin"], -0.1)


class TestFilteredWinnerBcRoundtripAndCheckpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.buffers = _make_step_buffers()
        kept_steps = [
            _step_for_seed(cls.buffers, "EXIT_TRAIN_0", decision_index=0),
            _step_for_seed(
                cls.buffers,
                "EXIT_TRAIN_0",
                row=1,
                decision_index=1,
                action_type=9,
                card_mask=0,
                phase_idx=3,
            ),
        ]
        cls.npz_path = cls.tmp / "filtered_winner_bc.npz"
        COLLECTOR.write_filtered_dataset(
            cls.npz_path, kept_steps, obs_version="v11_zero_drop_p2"
        )
        cls.bc_path = cls.tmp / "entity_token_v43_fbc_bc0.pt"
        cls.bc_summary_path = cls.tmp / "entity_token_v43_fbc_bc0.summary.json"
        cls.bc_summary = TRAINER.train_filtered_winner_bc(
            dataset=cls.npz_path,
            out_checkpoint=cls.bc_path,
            summary_out=cls.bc_summary_path,
            epochs=1,
            batch_size=2,
            lr=1.0e-4,
            weight_decay=0.0,
            seed=0,
            device="cpu",
            torch_threads=1,
            seed_max_index=1999,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_npz_schema_roundtrip_and_hard_ce_backward(self) -> None:
        ds = ExitDistillationDataset(self.npz_path, exit_seed_max_index=1999)
        self.assertEqual(ds.size, 2)
        self.assertEqual(ds.seed_ids, ["EXIT_TRAIN_0", "EXIT_TRAIN_0"])
        self.assertEqual(ds.phases, ["selecting_hand", "shop"])
        self.assertEqual(int(ds.best_play_slot[0]), 0)
        self.assertEqual(int(ds.best_action_type[0]), 3)
        self.assertEqual(int(ds.best_action_type[1]), 9)
        model, cfg, _stats = TRAINER.build_fresh_v43_model(
            device=torch.device("cpu"), seed=1
        )
        model.train()
        batch = ds.sample_batch(
            2,
            device=torch.device("cpu"),
            rng=np.random.default_rng(0),
            model=model,
        )
        self.assertEqual(tuple(batch["global"].shape), (2, 252))
        loss, acc = compute_exit_ce_loss_and_acc(
            model, batch, device=torch.device("cpu"), loss_mode="hard_ce"
        )
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(acc).item())
        self.assertGreaterEqual(float(loss.detach().item()), 0.0)
        loss.backward()
        grad_sum = sum(
            float(p.grad.detach().abs().sum().item())
            for p in model.parameters()
            if p.grad is not None
        )
        self.assertTrue(np.isfinite(grad_sum))
        self.assertGreater(grad_sum, 0.0)
        self.assertEqual(cfg["obs_version"], "v11_zero_drop_p2")
        # Confirm the dataset schema is consumable by the exact NPZ loader
        # boundary (all required keys/dtypes validated above).

    def test_bc_checkpoint_format_ema_and_v43_config(self) -> None:
        self.assertTrue(self.bc_path.exists())
        self.assertTrue(self.bc_summary_path.exists())
        summary = json.loads(self.bc_summary_path.read_text(encoding="utf-8"))
        self.assertTrue(summary["losses_all_finite"])
        self.assertTrue(summary["grad_norms_all_finite"])
        self.assertTrue(np.isfinite(summary["final_loss"]))
        self.assertTrue(np.isfinite(summary["final_acc"]))
        self.assertEqual(summary["steps"], 1)
        self.assertEqual(summary["n_records"], 2)
        payload = torch.load(self.bc_path, map_location="cpu", weights_only=True)
        cfg = payload["config"]
        for key in ("state_dict", "ema_state_dict", "online_state", "stats", "config"):
            self.assertIn(key, payload)
        self.assertEqual(len(payload["state_dict"]), len(payload["ema_state_dict"]))
        self.assertEqual(payload["online_state"]["ppo_cycle"], 0)
        self.assertEqual(payload["online_state"]["global_cycle"], 0)
        self.assertEqual(int(payload["global_cycle"]), 0)
        self.assertEqual(int(payload["cycle"]), 0)
        self.assertEqual(payload["obs_version"], "v11_zero_drop_p2")
        self.assertEqual(int(payload["physics_summary_version"]), 2)
        self.assertEqual(float(payload["value_v_min"]), -0.1)
        self.assertEqual(float(payload["value_v_max"]), 1.0)
        expected = {
            "obs_version": "v11_zero_drop_p2",
            "policy_head_mode": "pointer_v1",
            "enable_subset_scorer": True,
            "use_v41_cls_readout": True,
            "v41_cls_readout_init_std": 0.02,
            "use_v41_new_feature_adapter": True,
            "v41_new_feature_init_std": 0.02,
            "v42_readout_mode": "replace",
            "use_v42_layer_fused_pma": True,
            "v42_pma_pol_queries": 4,
            "v42_pma_val_queries": 4,
            "v43_val_l3_grad_scale": 0.0,
            "use_v43_phase_routed_pma": True,
            "use_v43_combat_macro_gate": True,
            "use_physics_skip": True,
            "physics_skip_dim": 64,
            "physics_summary_version": 2,
            "use_nonlinear_physics_skip": True,
            "use_context_conditioned_physics_skip": True,
            "use_aux_survival_head": True,
            "use_p_win_head": True,
            "p_win_trunk_grad_scale": 0.15,
            "use_post_readout_queries": True,
            "num_readout_queries": 4,
            "readout_fuse_mode": "concat",
            "use_split_phase_heads": True,
            "use_dual_privileged_critic": True,
            "critic_mode": "hl_gauss",
            "critic_num_bins": 51,
            "critic_sigma_ratio": 0.75,
            "value_v_min": -0.1,
            "value_v_max": 1.0,
            "play_score_prior_init": 10.0,
            "use_mean_pool_readout_skip": True,
            "use_l2_readout_skip": True,
        }
        for key, want in expected.items():
            self.assertEqual(cfg.get(key), want, msg=f"config[{key!r}]")

        model_ema, cfg_ema, _stats, vm, vs, online = load_token_checkpoint(
            self.bc_path, device="cpu", use_ema=True
        )
        self.assertEqual(model_ema.policy_head_mode, "pointer_v1")
        self.assertTrue(model_ema.enable_subset_scorer)
        self.assertEqual(float(model_ema.critic_vmin), -0.1)
        self.assertEqual(float(model_ema.critic_vmax), 1.0)
        self.assertEqual(float(model_ema.v43_val_l3_grad_scale), 0.0)
        self.assertTrue(model_ema.use_v43_phase_routed_pma)
        self.assertTrue(model_ema.use_v43_combat_macro_gate)
        self.assertTrue(model_ema.use_v42_layer_fused_pma)
        self.assertEqual(len(model_ema.state_dict()), len(payload["state_dict"]))
        self.assertEqual(cfg_ema.get("physics_summary_version"), 2)
        self.assertEqual(online.get("ppo_cycle"), 0)
        self.assertEqual(float(vm), 0.0)
        self.assertEqual(float(vs), 1.0)
        model_online, _cfg2, *_ = load_token_checkpoint(
            self.bc_path, device="cpu", use_ema=False
        )
        self.assertEqual(len(model_online.state_dict()), len(payload["state_dict"]))
        # Fresh-init architecture is identical to BC0 state_dict for PPO warm start.
        fresh, fresh_cfg, _ = TRAINER.build_fresh_v43_model(
            device=torch.device("cpu"), seed=7
        )
        self.assertEqual(
            set(fresh.state_dict().keys()), set(payload["state_dict"].keys())
        )
        fresh.load_state_dict(payload["state_dict"], strict=True)
        self.assertEqual(
            fresh_cfg["use_v43_phase_routed_pma"],
            cfg["use_v43_phase_routed_pma"],
        )

    def test_converge_parser_accepts_bc0_and_segment_chain(self) -> None:
        from balatro_fsd.training.segment_runner import build_train_cmd

        driver = _load_script(
            "_test_run_v32a_converge_fbc", "run_v32a_converge.py"
        )
        segments_dir = self.tmp / "segments"
        args = driver.parse_converge_args(
            [
                "--start-segment",
                "1",
                "--end-segment",
                "6",
                "--start-checkpoint",
                str(self.bc_path),
                "--segments-dir",
                str(segments_dir),
                "--artifact-prefix",
                "entity_token_v43_fbc_bc",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(int(args.start_segment), 1)
        self.assertEqual(int(args.end_segment), 6)
        lr, min_frac = driver.compute_segment_lr_params(
            args.base_lr, args.lr_min_frac, args.lr_floor, 0
        )
        previous_out: Path | None = None
        for seg_num in range(1, 7):
            spec = driver.build_v32a_segment_spec(
                args,
                seg_num=seg_num,
                lr=lr,
                lr_min_frac=min_frac,
                segments_dir=segments_dir,
            )
            expected_out = segments_dir / f"entity_token_v43_fbc_bc_seg{seg_num}.pt"
            self.assertEqual(spec.checkpoint_out, expected_out)
            self.assertTrue(str(spec.checkpoint_out.name).endswith(f"_seg{seg_num}.pt"))
            if seg_num == 1:
                self.assertEqual(
                    spec.checkpoint_in.resolve(), self.bc_path.resolve()
                )
            else:
                self.assertEqual(spec.checkpoint_in, previous_out)
            cmd = build_train_cmd(spec, root=ROOT)
            self.assertIn("--checkpoint", cmd)
            ckpt_arg = cmd[cmd.index("--checkpoint") + 1]
            self.assertTrue(ckpt_arg.endswith(".pt"))
            if seg_num == 1:
                self.assertEqual(
                    Path(ckpt_arg).resolve(), self.bc_path.resolve()
                )
            else:
                self.assertEqual(
                    Path(ckpt_arg).resolve(), previous_out.resolve()
                )
            self.assertEqual(
                Path(cmd[cmd.index("--out") + 1]).resolve(),
                expected_out.resolve(),
            )
            previous_out = spec.checkpoint_out


if __name__ == "__main__":
    unittest.main()
