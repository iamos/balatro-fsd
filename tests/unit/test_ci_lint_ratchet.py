"""Unit tests for the diff-aware CI ruff ratchet helper."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "ci_lint_changed_lines.py"


def _load_ratchet():
    spec = importlib.util.spec_from_file_location("_test_ci_lint_ratchet", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestCiLintRatchet(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_ratchet()

    def test_parse_added_ranges_handles_hunks_and_filters_paths(self) -> None:
        diff = "\n".join(
            [
                "diff --git a/src/foo.py b/src/foo.py",
                "--- a/src/foo.py",
                "+++ b/src/foo.py",
                "@@ -10,2 +10,3 @@ def f():",
                " old1",
                "+added1",
                "+added2",
                " old2",
                "@@ -30 +31,0 @@",
                "-deleted",
                "@@ -40,0 +42 @@",
                "+single",
                "diff --git a/README.md b/README.md",
                "--- a/README.md",
                "+++ b/README.md",
                "@@ -1 +1 @@",
                "+doc line",
                "diff --git a/scripts/bar.py b/scripts/bar.py",
                "--- /dev/null",
                "+++ b/scripts/bar.py",
                "@@ -0,0 +1,2 @@",
                "+line1",
                "+line2",
                "diff --git a/src/gone.py b/src/gone.py",
                "--- a/src/gone.py",
                "+++ /dev/null",
                "@@ -1 +0,0 @@",
                "-gone",
            ]
        )
        ranges = self.mod.parse_added_ranges(diff)
        self.assertEqual(
            ranges["src/foo.py"], [(10, 12), (42, 42)]
        )
        self.assertEqual(ranges["scripts/bar.py"], [(1, 2)])
        self.assertNotIn("README.md", ranges)
        self.assertNotIn("src/gone.py", ranges)

    def test_parse_added_ranges_merges_adjacent_and_overlaps(self) -> None:
        diff = "\n".join(
            [
                "+++ b/tests/test_x.py",
                "@@ -1 +1,2 @@",
                "+a",
                "+b",
                "@@ -3 +3,2 @@",
                "+c",
                "+d",
                "@@ -10,0 +10,2 @@",
                "+e",
                "+f",
            ]
        )
        ranges = self.mod.parse_added_ranges(diff)
        self.assertEqual(ranges["tests/test_x.py"], [(1, 4), (10, 11)])

    def test_filter_new_diagnostics_only_changed_lines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ranges = {"src/foo.py": [(10, 12)], "scripts/bar.py": [(1, 2)]}
            diagnostics = [
                {
                    "filename": str(root / "src/foo.py"),
                    "code": "E501",
                    "message": "long line",
                    "location": {"row": 11},
                },
                {
                    "filename": str(root / "src/foo.py"),
                    "code": "F401",
                    "message": "old unused import",
                    "location": {"row": 5},
                },
                {
                    "filename": "src/foo.py",
                    "code": "I001",
                    "message": "unsorted import",
                    "location": {"row": 12},
                },
                {
                    "filename": "scripts/bar.py",
                    "code": "F841",
                    "message": "unused variable",
                    "location": {"row": 3},
                },
                {
                    "filename": "tests/other.py",
                    "code": "F401",
                    "message": "other file",
                    "location": {"row": 1},
                },
                {
                    "filename": "scripts/bar.py",
                    "code": "B905",
                    "message": "bad location",
                    "location": {"row": "1"},
                },
            ]
            new = self.mod.filter_new_diagnostics(
                diagnostics, ranges, repo_root=root
            )
            self.assertEqual(
                [(d["relative_path"], d["line"], d["code"]) for d in new],
                [("src/foo.py", 11, "E501"), ("src/foo.py", 12, "I001")],
            )
            text = self.mod.format_diagnostic(new[0])
            self.assertIn("src/foo.py:11: E501", text)

    def test_pinned_ruff_spec_constant_helper(self) -> None:
        parser = self.mod.build_parser()
        args = parser.parse_args(["--base", "HEAD^"])
        self.assertEqual(args.ruff_spec, "ruff==0.17.8")
        self.assertEqual(args.head, "HEAD")


if __name__ == "__main__":
    unittest.main()
