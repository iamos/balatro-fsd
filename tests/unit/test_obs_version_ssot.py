"""Unit tests for the single-source obs_version layout module and active consumers."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from balatro_fsd.training import obs_versions as ov

try:
    import torch  # noqa: F401
except ImportError:  # pragma: no cover - lightweight Python env
    torch = None  # type: ignore[assignment]

HAS_TORCH = torch is not None
REPO = Path(__file__).resolve().parents[2]

EXPECTED_GLOBAL_DIMS = {
    "v7": 186,
    "v8_physics": 190,
    "v9_all_deck": 211,
    "v10_zero_drop": 211,
    "v11_zero_drop_p2": 252,
}
EXPECTED_GROUP_FLAT_DIMS = {
    "v7": 666,
    "v8_physics": 825,
    "v9_all_deck": 825,
    "v10_zero_drop": 1497,
    "v11_zero_drop_p2": 1497,
}
EXPECTED_GROUP_FLAT_OFFSETS = {
    "v7": (0, 128, 238, 242, 338, 393, 457, 517, 585, 618, 666),
    "v8_physics": (0, 128, 278, 282, 410, 485, 560, 644, 744, 777, 825),
    "v9_all_deck": (0, 128, 278, 282, 410, 485, 560, 644, 744, 777, 825),
    "v10_zero_drop": (0, 128, 558, 562, 914, 1154, 1232, 1316, 1416, 1449, 1497),
    "v11_zero_drop_p2": (0, 128, 558, 562, 914, 1154, 1232, 1316, 1416, 1449, 1497),
}
EXPECTED_GROUP_DIMS = {
    "v7": {
        "hand": 8,
        "jokers": 11,
        "consumables": 1,
        "shop": 12,
        "pack": 11,
        "boss": 64,
        "hand_levels": 60,
        "deck_summary": 68,
        "vouchers": 33,
        "tags": 48,
    },
    "v8_physics": {
        "hand": 8,
        "jokers": 15,
        "consumables": 1,
        "shop": 16,
        "pack": 15,
        "boss": 75,
        "hand_levels": 84,
        "deck_summary": 100,
        "vouchers": 33,
        "tags": 48,
    },
    "v10_zero_drop": {
        "hand": 8,
        "jokers": 43,
        "consumables": 1,
        "shop": 44,
        "pack": 48,
        "boss": 78,
        "hand_levels": 84,
        "deck_summary": 100,
        "vouchers": 33,
        "tags": 48,
    },
}
EXPECTED_GROUP_DIMS["v9_all_deck"] = EXPECTED_GROUP_DIMS["v8_physics"]
EXPECTED_GROUP_DIMS["v11_zero_drop_p2"] = EXPECTED_GROUP_DIMS["v10_zero_drop"]

LAYOUT_CONST_NAMES = {
    "OBS_VERSION",
    "OBS_VERSION_V7",
    "OBS_VERSION_V8",
    "OBS_VERSION_V9",
    "OBS_VERSION_V10",
    "OBS_VERSION_V11",
    "ENTITY_TOKEN_GROUPS",
    "CONTEXT_GROUPS",
    "TOKEN_GROUPS",
    "VOUCHER_FEAT_DIM",
    "TAG_FEAT_DIM",
    "DECK_SUMMARY_FEAT_DIM",
    "DECK_SUMMARY_FEAT_DIM_V8",
    "GROUP_MAX_SLOTS",
    "GROUP_DIMS",
    "GROUP_DIMS_V8",
    "GROUP_DIMS_V10",
    "JOKER_ABILITY_FEAT_DIM",
    "PACK_JOKER_FUNC_FEAT_DIM",
    "BOSS_ORBITAL_FEAT_DIM",
    "ENTITY_SLOTS",
    "ENTITY_SLOTS_V1",
    "ENTITY_SLOTS_V2",
    "TOKEN_SEQ_LEN",
    "GLOBAL_TOKEN_DIM",
    "GLOBAL_TOKEN_DIM_V8",
    "GLOBAL_TOKEN_DIM_V9",
    "GLOBAL_TOKEN_DIM_V10",
    "GLOBAL_TOKEN_DIM_V11",
    "GROUP_DIMS_V11",
    "GROUP_FLAT_OFFSETS",
    "GROUP_FLAT_DIM",
    "GROUP_FLAT_OFFSETS_V8",
    "GROUP_FLAT_DIM_V8",
    "GROUP_FLAT_OFFSETS_V10",
    "GROUP_FLAT_DIM_V10",
    "GROUP_FLAT_OFFSETS_V11",
    "GROUP_FLAT_DIM_V11",
    "V9_DECK_KEYS",
    "V11_ROUND_USAGE_FEAT_DIM",
    "V11_TAROT_KEYS",
    "V11_PLANET_KEYS",
    "V11_LAST_TAROT_PLANET_KEYS",
    "V11_LAST_TAROT_PLANET_DIM",
}
HELPER_NAMES = {
    "normalize_obs_version",
    "group_dims_for_version",
    "global_token_dim_for_version",
    "group_flat_dim_for_version",
    "group_flat_offsets_for_version",
    "obs_layout_for_version",
}
SENSITIVE_LAYOUT_LITERALS = {186, 190, 211, 252, 666, 825, 1497}


def _parse(rel: str) -> ast.Module:
    return ast.parse((REPO / rel).read_text(encoding="utf-8"), filename=rel)


def _imported_obs_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "balatro_fsd.training.obs_versions"
        ):
            for alias in node.names:
                names.add(alias.asname or alias.name)
    return names


def _load_script_parser(name: str, *, parser_fn: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_obs_ssot_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, parser_fn)()


class TestObsVersionsSSOT(unittest.TestCase):
    def test_canonical_tokens_spellings_and_normalization(self) -> None:
        self.assertEqual(
            ov.CANONICAL_OBS_VERSIONS,
            ("v7", "v8_physics", "v9_all_deck", "v10_zero_drop", "v11_zero_drop_p2"),
        )
        self.assertEqual(ov.OBS_VERSION_CHOICES, ov.CANONICAL_OBS_VERSIONS)
        self.assertEqual(ov.OBS_VERSION_AUTO_CHOICES, ("auto", *ov.CANONICAL_OBS_VERSIONS))
        self.assertEqual(ov.DEFAULT_OBS_VERSION, ov.OBS_VERSION_V7)
        self.assertEqual(ov.OBS_VERSION, "entity_token_v7")

        expected_aliases = {
            "": "v7",
            "v7": "v7",
            "entity_token_v7": "v7",
            "v8_physics": "v8_physics",
            "entity_token_v8_physics": "v8_physics",
            "v8": "v8_physics",
            "v9_all_deck": "v9_all_deck",
            "entity_token_v9_all_deck": "v9_all_deck",
            "v9": "v9_all_deck",
            "v10_zero_drop": "v10_zero_drop",
            "entity_token_v10_zero_drop": "v10_zero_drop",
            "v10": "v10_zero_drop",
            "v11_zero_drop_p2": "v11_zero_drop_p2",
            "entity_token_v11_zero_drop_p2": "v11_zero_drop_p2",
            "v11": "v11_zero_drop_p2",
        }
        for raw, canonical in expected_aliases.items():
            with self.subTest(raw=raw):
                self.assertEqual(ov.normalize_obs_version(raw), canonical)
                self.assertEqual(
                    ov.normalize_obs_version(f"  {raw.upper()}  "),
                    canonical,
                )
        for bad in ("v12", "v12_zero_drop", "unknown", "entity_token_v12"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ov.normalize_obs_version(bad)

    def test_per_version_layout_mapping_equivalence(self) -> None:
        self.assertEqual(set(ov.OBS_VERSION_LAYOUTS), set(ov.CANONICAL_OBS_VERSIONS))
        for version in ov.CANONICAL_OBS_VERSIONS:
            with self.subTest(version=version):
                layout = ov.obs_layout_for_version(version)
                self.assertEqual(layout.version, version)
                self.assertEqual(layout.global_token_dim, EXPECTED_GLOBAL_DIMS[version])
                self.assertEqual(layout.group_dims, EXPECTED_GROUP_DIMS[version])
                self.assertEqual(
                    layout.group_flat_offsets,
                    EXPECTED_GROUP_FLAT_OFFSETS[version],
                )
                self.assertEqual(
                    layout.group_flat_dim,
                    EXPECTED_GROUP_FLAT_DIMS[version],
                )
                self.assertEqual(layout.group_flat_dim, layout.group_flat_offsets[-1])
                self.assertEqual(
                    ov.global_token_dim_for_version(version),
                    layout.global_token_dim,
                )
                self.assertEqual(ov.group_dims_for_version(version), layout.group_dims)
                self.assertEqual(
                    ov.group_flat_offsets_for_version(version),
                    layout.group_flat_offsets,
                )
                self.assertEqual(
                    ov.group_flat_dim_for_version(version),
                    layout.group_flat_dim,
                )
                ids = [
                    (ov.GROUP_MAX_SLOTS[name], layout.group_dims[name])
                    for name in ov.TOKEN_GROUPS
                ]
                expected_offsets = (0,)
                for slots, dim in ids:
                    expected_offsets += (expected_offsets[-1] + slots * dim,)
                self.assertEqual(layout.group_flat_offsets, expected_offsets)
                for spelling in ov.OBS_VERSION_SPELLINGS[version]:
                    self.assertEqual(ov.obs_layout_for_version(spelling), layout)

        self.assertEqual(ov.GLOBAL_TOKEN_DIM, EXPECTED_GLOBAL_DIMS["v7"])
        self.assertEqual(ov.GLOBAL_TOKEN_DIM_V8, EXPECTED_GLOBAL_DIMS["v8_physics"])
        self.assertEqual(ov.GLOBAL_TOKEN_DIM_V9, EXPECTED_GLOBAL_DIMS["v9_all_deck"])
        self.assertEqual(ov.GLOBAL_TOKEN_DIM_V10, EXPECTED_GLOBAL_DIMS["v10_zero_drop"])
        self.assertEqual(ov.GLOBAL_TOKEN_DIM_V11, EXPECTED_GLOBAL_DIMS["v11_zero_drop_p2"])
        self.assertEqual(ov.GROUP_FLAT_DIM, EXPECTED_GROUP_FLAT_DIMS["v7"])
        self.assertEqual(ov.GROUP_FLAT_DIM_V8, EXPECTED_GROUP_FLAT_DIMS["v8_physics"])
        self.assertEqual(ov.GROUP_FLAT_DIM_V10, EXPECTED_GROUP_FLAT_DIMS["v10_zero_drop"])
        self.assertEqual(ov.GROUP_FLAT_DIM_V11, EXPECTED_GROUP_FLAT_DIMS["v11_zero_drop_p2"])
        self.assertEqual(ov.ENTITY_SLOTS, 48)
        self.assertEqual(ov.TOKEN_SEQ_LEN, 49)
        self.assertEqual(len(ov.V9_DECK_KEYS), 15)
        self.assertEqual(ov.GROUP_DIMS_V10["jokers"], 15 + ov.JOKER_ABILITY_FEAT_DIM)
        self.assertEqual(ov.GROUP_DIMS_V10["shop"], 16 + ov.JOKER_ABILITY_FEAT_DIM)
        self.assertEqual(
            ov.GROUP_DIMS_V10["pack"],
            15 + ov.PACK_JOKER_FUNC_FEAT_DIM + ov.JOKER_ABILITY_FEAT_DIM,
        )
        self.assertEqual(ov.GROUP_DIMS_V10["boss"], 75 + ov.BOSS_ORBITAL_FEAT_DIM)
        self.assertEqual(ov.GROUP_DIMS_V11, ov.GROUP_DIMS_V10)
        self.assertEqual(ov.V11_ROUND_USAGE_FEAT_DIM, 7)
        self.assertEqual(len(ov.V11_TAROT_KEYS), 22)
        self.assertEqual(len(ov.V11_PLANET_KEYS), 12)
        self.assertEqual(ov.V11_LAST_TAROT_PLANET_DIM, 34)
        with self.assertRaises(ValueError):
            ov.obs_layout_for_version("v12")

    def test_token_encoder_reexports_ssot_without_duplication(self) -> None:
        from balatro_fsd.training import token_encoder as te

        for name in (
            "OBS_VERSION",
            "OBS_VERSION_V7",
            "OBS_VERSION_V8",
            "OBS_VERSION_V9",
            "OBS_VERSION_V10",
            "OBS_VERSION_V11",
            "DEFAULT_OBS_VERSION",
            "OBS_VERSION_CHOICES",
            "OBS_VERSION_AUTO_CHOICES",
            "OBS_VERSION_SPELLINGS",
            "GLOBAL_TOKEN_DIM",
            "GLOBAL_TOKEN_DIM_V8",
            "GLOBAL_TOKEN_DIM_V9",
            "GLOBAL_TOKEN_DIM_V10",
            "GLOBAL_TOKEN_DIM_V11",
            "GROUP_DIMS",
            "GROUP_DIMS_V8",
            "GROUP_DIMS_V10",
            "GROUP_DIMS_V11",
            "GROUP_FLAT_OFFSETS",
            "GROUP_FLAT_DIM",
            "GROUP_FLAT_OFFSETS_V8",
            "GROUP_FLAT_DIM_V8",
            "GROUP_FLAT_OFFSETS_V10",
            "GROUP_FLAT_DIM_V10",
            "GROUP_FLAT_OFFSETS_V11",
            "GROUP_FLAT_DIM_V11",
            "GROUP_MAX_SLOTS",
            "TOKEN_GROUPS",
            "TOKEN_SEQ_LEN",
            "ENTITY_SLOTS",
            "V9_DECK_KEYS",
            "V11_ROUND_USAGE_FEAT_DIM",
            "V11_TAROT_KEYS",
            "V11_PLANET_KEYS",
            "V11_LAST_TAROT_PLANET_KEYS",
            "V11_LAST_TAROT_PLANET_DIM",
        ):
            with self.subTest(name=name):
                self.assertIn(name, te.__all__)
                self.assertIs(getattr(te, name), getattr(ov, name))
        for name in (
            "normalize_obs_version",
            "group_dims_for_version",
            "global_token_dim_for_version",
            "group_flat_dim_for_version",
            "group_flat_offsets_for_version",
            "obs_layout_for_version",
        ):
            with self.subTest(name=name):
                self.assertIs(getattr(te, name), getattr(ov, name))

    def test_encode_entity_tokens_matches_layout_for_all_versions(self) -> None:
        from balatro_fsd.training.token_encoder import encode_entity_tokens

        payload = json.loads(
            (REPO / "tests" / "fixtures" / "selecting_hand.json").read_text(
                encoding="utf-8"
            )
        )
        snap = payload["snapshot"]
        for version in ov.CANONICAL_OBS_VERSIONS:
            with self.subTest(version=version):
                out = encode_entity_tokens(snap, obs_version=version)
                layout = ov.obs_layout_for_version(version)
                self.assertEqual(len(out["global"]), layout.global_token_dim)
                self.assertEqual(len(out["pad_mask"]), ov.TOKEN_SEQ_LEN)
                flat_len = 0
                for name in ov.TOKEN_GROUPS:
                    rows = out["groups"][name]
                    self.assertEqual(len(rows), ov.GROUP_MAX_SLOTS[name])
                    self.assertTrue(
                        all(len(row) == layout.group_dims[name] for row in rows)
                    )
                    flat_len += len(rows) * len(rows[0])
                self.assertEqual(flat_len, layout.group_flat_dim)

    def test_lightweight_config_consumers_use_ssot(self) -> None:
        from balatro_fsd import cli_presets
        from balatro_fsd.training.segment_runner import SegmentSpec

        preset = cli_presets._train_v38c_auto_preset("cpu")
        self.assertEqual(preset["obs_version"], ov.OBS_VERSION_V9)
        self.assertEqual(
            SegmentSpec.__dataclass_fields__["obs_version"].default,
            ov.OBS_VERSION_V8,
        )

    @unittest.skipUnless(HAS_TORCH, "torch required")
    def test_checkpoint_and_model_config_consumers_use_ssot(self) -> None:
        from balatro_fsd.training.checkpoint import checkpoint_obs_version
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        self.assertEqual(checkpoint_obs_version({}), ov.OBS_VERSION_V7)
        self.assertEqual(
            checkpoint_obs_version({"obs_version": "v9"}),
            ov.OBS_VERSION_V9,
        )
        for version in ov.CANONICAL_OBS_VERSIONS:
            with self.subTest(version=version):
                layout = ov.obs_layout_for_version(version)
                kwargs = model_kwargs_from_config(
                    {
                        "obs_version": version,
                        "d_model": 32,
                        "nhead": 1,
                        "num_layers": 1,
                        "dim_feedforward": 64,
                    }
                )
                self.assertEqual(kwargs["obs_version"], version)
                self.assertEqual(kwargs["global_token_dim"], layout.global_token_dim)
                model = BalatroEntityTokenTransformer(**kwargs)
                self.assertEqual(model.obs_version, version)
                self.assertEqual(model.global_token_dim, layout.global_token_dim)
                self.assertEqual(model.group_dims, layout.group_dims)
                self.assertEqual(model.group_max_slots, ov.GROUP_MAX_SLOTS)
        legacy = model_kwargs_from_config(
            {
                "obs_version": "v7",
                "group_dims": dict(ov.GROUP_DIMS),
                "group_max_slots": dict(ov.GROUP_MAX_SLOTS),
            }
        )
        self.assertEqual(legacy["global_token_dim"], 177 + 4)

    def test_active_script_obs_version_cli_wiring_uses_ssot(self) -> None:
        expected_files = {
            "scripts/audit_gold_losses.py": "OBS_VERSION_AUTO_CHOICES",
            "scripts/audit_resolver_ceiling_pointer.py": "OBS_VERSION_AUTO_CHOICES",
            "scripts/collect_filtered_winner_bc.py": "OBS_VERSION_CHOICES",
            "scripts/eval_closed_loop_search.py": "OBS_VERSION_AUTO_CHOICES",
            "scripts/eval_shop_search.py": "OBS_VERSION_CHOICES",
            "scripts/run_v42.py": "OBS_VERSION_CHOICES",
            "scripts/eval_token_transformer.py": "OBS_VERSION_CHOICES",
            "scripts/run_v31c_converge.py": "OBS_VERSION_CHOICES",
            "scripts/run_v32a_converge.py": "OBS_VERSION_CHOICES",
            "scripts/run_v38_pipeline.py": "OBS_VERSION_CHOICES",
            "scripts/train_token_ppo.py": "OBS_VERSION_CHOICES",
        }
        found: dict[str, str] = {}
        for path in sorted((REPO / "scripts").glob("*.py")):
            rel = path.relative_to(REPO).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            imported = _imported_obs_names(tree)
            local_ssot_aliases = set()
            for node in tree.body:
                if (
                    isinstance(node, ast.Assign)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in imported
                ):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            local_ssot_aliases.add(target.id)
            for node in ast.walk(tree):
                if not (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"
                ):
                    continue
                if not any(
                    isinstance(arg, ast.Constant) and arg.value == "--obs-version"
                    for arg in node.args
                ):
                    continue
                kw = {item.arg: item.value for item in node.keywords if item.arg}
                choices = kw.get("choices")
                self.assertIsInstance(choices, ast.Name, f"{rel}:{node.lineno}")
                assert isinstance(choices, ast.Name)
                self.assertIn(
                    choices.id,
                    {"OBS_VERSION_CHOICES", "OBS_VERSION_AUTO_CHOICES"},
                    f"{rel}:{node.lineno}",
                )
                self.assertIn(choices.id, imported, f"{rel}:{node.lineno}")
                default = kw.get("default")
                if isinstance(default, ast.Constant):
                    self.assertEqual(default.value, "auto", f"{rel}:{node.lineno}")
                else:
                    self.assertIsInstance(default, ast.Name, f"{rel}:{node.lineno}")
                    assert isinstance(default, ast.Name)
                    self.assertTrue(
                        default.id in imported or default.id in local_ssot_aliases,
                        f"{rel}:{node.lineno}",
                    )
                found[rel] = choices.id
        self.assertEqual(found, expected_files)

    def test_active_scripts_have_no_duplicated_obs_layout_or_choices(self) -> None:
        # `scripts/build_native_pgo.sh` is a standalone Stage-3 PGO warmup shell
        # script with an embedded self-contained snippet; it is intentionally not
        # a Python obs SSOT consumer and is excluded from this scan.
        files = sorted((REPO / "scripts").glob("*.py"))
        files.extend(
            path
            for path in sorted((REPO / "src" / "balatro_fsd").rglob("*.py"))
            if path.name != "obs_versions.py"
        )
        forbidden_tokens = set(ov.OBS_VERSION_ALIASES) - {""}
        for path in files:
            rel = path.relative_to(REPO).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    self.assertNotIn(
                        node.value.strip().lower(),
                        forbidden_tokens,
                        f"{rel}:{node.lineno}: hardcoded obs_version literal",
                    )
                if isinstance(node, ast.FunctionDef) and node.name in HELPER_NAMES:
                    self.fail(
                        f"{rel}:{node.lineno}: duplicate obs_version helper "
                        f"{node.name}"
                    )
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if (
                            isinstance(target, ast.Name)
                            and target.id in LAYOUT_CONST_NAMES
                        ):
                            self.fail(
                                f"{rel}:{node.lineno}: duplicate layout constant "
                                f"assignment {target.id}"
                            )
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    if node.target.id in LAYOUT_CONST_NAMES:
                        self.fail(
                            f"{rel}:{node.lineno}: duplicate layout constant "
                            f"assignment {node.target.id}"
                        )
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, int)
                    and not isinstance(node.value, bool)
                    and node.value in SENSITIVE_LAYOUT_LITERALS
                ):
                    self.fail(
                        f"{rel}:{node.lineno}: hardcoded layout dimension literal "
                        f"{node.value}"
                    )

    def test_script_parsers_expose_ssot_choices_and_defaults(self) -> None:
        expected = {
            "run_v38_pipeline": ("build_parser", ov.OBS_VERSION_CHOICES, "v9_all_deck"),
            "run_v32a_converge": (
                "build_parser",
                ov.OBS_VERSION_CHOICES,
                "v9_all_deck",
            ),
            "run_v31c_converge": (
                "_build_parser",
                ov.OBS_VERSION_CHOICES,
                "v8_physics",
            ),
        }
        for name, (parser_fn, choices, default) in expected.items():
            with self.subTest(script=name):
                parser = _load_script_parser(name, parser_fn=parser_fn)
                action = next(
                    item for item in parser._actions if "--obs-version" in item.option_strings
                )
                self.assertEqual(tuple(action.choices or ()), choices)
                self.assertEqual(action.default, default)

    def test_all_obs_versions_imports_resolve_to_declared_symbols(self) -> None:
        declared = set(ov.__all__)
        for name in sorted(declared):
            self.assertTrue(hasattr(ov, name), f"obs_versions.__all__ has missing {name}")
        checked_files = 0
        checked_imports = 0
        paths = sorted((REPO / "scripts").rglob("*.py"))
        paths.extend(sorted((REPO / "src" / "balatro_fsd").rglob("*.py")))
        for path in paths:
            if "__pycache__" in path.parts or path.name == "obs_versions.py":
                continue
            rel = path.relative_to(REPO).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            file_checked = False
            for node in ast.walk(tree):
                if (
                    not isinstance(node, ast.ImportFrom)
                    or node.module != "balatro_fsd.training.obs_versions"
                ):
                    continue
                file_checked = True
                for alias in node.names:
                    if alias.name == "*":
                        self.assertTrue(declared)
                        continue
                    checked_imports += 1
                    self.assertIn(
                        alias.name,
                        declared,
                        f"{rel}:{node.lineno}: {alias.name} missing from obs_versions.__all__",
                    )
                    self.assertTrue(
                        hasattr(ov, alias.name),
                        f"{rel}:{node.lineno}: missing obs_versions attr {alias.name}",
                    )
            if file_checked:
                checked_files += 1
        self.assertGreater(checked_files, 0)
        self.assertGreater(checked_imports, 0)

    def test_verify_bit_exact_script_help_import_smoke(self) -> None:
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy required for verify_bit_exact help smoke")
        env = os.environ.copy()
        src = str(REPO / "src")
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{src}{os.pathsep}{existing}" if existing else src
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(REPO / "scripts" / "verify_bit_exact_256x128.py"),
                "--help",
            ],
            cwd=str(REPO),
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("usage:", proc.stdout)
        self.assertNotIn("ImportError", proc.stderr)
        self.assertNotIn("ModuleNotFoundError", proc.stderr)


if __name__ == "__main__":
    unittest.main()
