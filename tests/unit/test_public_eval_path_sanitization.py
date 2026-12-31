"""Public-release regression tests for eval metadata path sanitization."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from balatro_fsd.util.public_paths import (
    find_personal_absolute_paths,
    public_path_label,
)

REPO = Path(__file__).resolve().parents[2]


class PublicEvalPathSanitizationTest(unittest.TestCase):
    def test_public_path_label_reduces_absolute_posix_and_windows_paths(self) -> None:
        self.assertEqual(
            public_path_label(
                "/Users/iamos/workspace/balatro-fsd/target/release/balatro-infer"
            ),
            "balatro-infer",
        )
        self.assertEqual(
            public_path_label("/home/alice/repo/artifacts/model.pt"),
            "model.pt",
        )
        self.assertEqual(
            public_path_label(r"C:\Users\alice\repo\target\release\balatro-infer.exe"),
            "balatro-infer.exe",
        )
        self.assertEqual(
            public_path_label("C:/Users/alice/repo/artifacts/model.pt"),
            "model.pt",
        )

    def test_public_path_label_preserves_relative_paths(self) -> None:
        self.assertEqual(public_path_label("artifacts/model.pt"), "artifacts/model.pt")
        self.assertEqual(
            public_path_label("target/release/balatro-infer"),
            "target/release/balatro-infer",
        )

    def test_eval_summary_has_no_personal_absolute_paths(self) -> None:
        payload = {
            "checkpoint": public_path_label(
                "/Users/iamos/workspace/balatro-fsd/artifacts/model.pt"
            ),
            "teacher": public_path_label("/home/alice/models/teacher.zip"),
            "infer_bin": public_path_label(
                r"C:\Users\alice\balatro-fsd\target\release\balatro-infer.exe"
            ),
            "results": {"student": {"wins": 1}},
        }
        encoded = json.dumps(payload)
        self.assertEqual(find_personal_absolute_paths(encoded), [])
        self.assertEqual(payload["checkpoint"], "model.pt")
        self.assertEqual(payload["teacher"], "teacher.zip")
        self.assertEqual(payload["infer_bin"], "balatro-infer.exe")

    def test_eval_script_uses_public_path_label_for_metadata(self) -> None:
        source = (REPO / "scripts" / "eval_token_transformer.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('"checkpoint": public_path_label(args.checkpoint)', source)
        self.assertIn('"teacher": public_path_label(args.teacher)', source)
        self.assertIn('"infer_bin": public_path_label(args.infer_bin)', source)
        self.assertNotIn('"infer_bin": str(args.infer_bin)', source)


if __name__ == "__main__":
    unittest.main()
