"""Static contract checks for the GitHub Actions CI and release workflows."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CI_WORKFLOW = REPO / ".github" / "workflows" / "ci.yml"
RELEASE_WORKFLOW = REPO / ".github" / "workflows" / "release-native.yml"
RUST_TOOLCHAIN = REPO / "rust-toolchain.toml"
CI_REQUIREMENTS = REPO / "requirements-ci.txt"

RUST_VERSION = "1.101.0"


def _job_block(workflow: str, job_id: str) -> str:
    pattern = re.compile(
        rf"(?ms)^  {re.escape(job_id)}:\n(.*?)(?=^  [a-z0-9_-]+:\n|\Z)"
    )
    match = pattern.search(workflow)
    if match is None:
        raise AssertionError(f"job {job_id!r} not found")
    return match.group(0)


class TestCiWorkflowContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ci = CI_WORKFLOW.read_text(encoding="utf-8")
        cls.release = RELEASE_WORKFLOW.read_text(encoding="utf-8")
        cls.toolchain = RUST_TOOLCHAIN.read_text(encoding="utf-8")
        cls.requirements = CI_REQUIREMENTS.read_text(encoding="utf-8")

    def test_ci_least_privilege_triggers_and_concurrency(self) -> None:
        self.assertIn("permissions:\n  contents: read", self.ci)
        self.assertIn("concurrency:\n", self.ci)
        self.assertIn("cancel-in-progress: ${{ github.event_name == 'pull_request' }}", self.ci)
        self.assertIn("push:\n    branches: [main]", self.ci)
        self.assertIn("pull_request:\n    branches: [main]", self.ci)

    def test_ci_jobs_are_pinned_bounded_and_cached(self) -> None:
        for job_id, timeout in (("lint", 15), ("native", 60), ("luajit-oracles", 20)):
            job = _job_block(self.ci, job_id)
            self.assertIn("runs-on: ubuntu-24.04", job, job_id)
            self.assertIn(f"timeout-minutes: {timeout}", job, job_id)
        for job_id in ("native", "luajit-oracles"):
            job = _job_block(self.ci, job_id)
            self.assertIn("uses: Swatinem/rust-cache@v2", job, job_id)
            self.assertIn(f"uses: dtolnay/rust-toolchain@{RUST_VERSION}", job, job_id)
        native = _job_block(self.ci, "native")
        self.assertIn("components: rustfmt, clippy", native)

    def test_ci_actions_use_verified_stable_majors(self) -> None:
        for action in (
            "actions/checkout@v7",
            "actions/setup-python@v7",
            "astral-sh/setup-uv@v10.4.2",
            "Swatinem/rust-cache@v2",
            f"dtolnay/rust-toolchain@{RUST_VERSION}",
        ):
            self.assertIn(f"uses: {action}", self.ci, action)
        for retired in (
            "actions/checkout@v6",
            "actions/setup-python@v5",
            "astral-sh/setup-uv@v5",
            "dtolnay/rust-toolchain@stable",
        ):
            self.assertNotIn(retired, self.ci, retired)
        # setup-uv has no floating v10 major tag; only the exact patch tag exists.
        self.assertNotIn("uses: astral-sh/setup-uv@v10\n", self.ci)

    def test_ci_builds_balatro_infer_cli_before_python_unit_suite(self) -> None:
        native = _job_block(self.ci, "native")
        self.assertIn(
            "cargo build --locked --release -p balatro-py --features pyo3/extension-module",
            native,
        )
        infer_build = (
            "cargo build --locked --release -p balatro-infer --features legacy-heuristic "
            "--bin balatro-infer"
        )
        self.assertIn(infer_build, native)
        build_index = native.index("Build release balatro-infer CLI")
        suite_index = native.index("Full Python unit suite")
        self.assertLess(build_index, suite_index)
        self.assertIn("target/release/balatro-infer", native)

    def test_ci_python_requirements_include_gymnasium_and_pins(self) -> None:
        self.assertIn("--requirement requirements-ci.txt", self.ci)
        self.assertIn("gymnasium==1.4.0", self.requirements)
        self.assertIn("numpy==2.5.4", self.requirements)
        self.assertIn("torch==2.16.0+cpu", self.requirements)
        self.assertIn("--extra-index-url https://download.pytorch.org/whl/cpu", self.requirements)
        for unpinned in (
            "python -m pip install numpy\n",
            "python -m pip install torch --index-url",
        ):
            self.assertNotIn(unpinned, self.ci, unpinned)

    def test_rust_toolchain_pin_matches_workflows(self) -> None:
        self.assertIn(f'channel = "{RUST_VERSION}"', self.toolchain)
        self.assertIn(f"dtolnay/rust-toolchain@{RUST_VERSION}", self.release)
        self.assertNotIn("dtolnay/rust-toolchain@stable", self.release)

    def test_release_workflow_contract_preserved_and_modernized(self) -> None:
        self.assertIn("permissions:\n  contents: read", self.release)
        self.assertIn("contents: write", self.release)
        self.assertIn("cancel-in-progress: false", self.release)
        self.assertIn("runs-on: windows-latest", self.release)
        self.assertIn("runs-on: ubuntu-24.04", self.release)
        self.assertIn("persist-credentials: false", self.release)
        for action in (
            "actions/checkout@v7",
            "actions/setup-python@v7",
            "actions/upload-artifact@v7",
            "actions/download-artifact@v8",
            f"dtolnay/rust-toolchain@{RUST_VERSION}",
        ):
            self.assertIn(f"uses: {action}", self.release, action)
        for retired in (
            "actions/checkout@v6",
            "actions/setup-python@v5",
            "actions/upload-artifact@v4",
            "actions/download-artifact@v4",
        ):
            self.assertNotIn(retired, self.release, retired)
        for job_id, timeout in (("build-windows-native", 90), ("attach-release-assets", 15)):
            job = _job_block(self.release, job_id)
            self.assertIn(f"timeout-minutes: {timeout}", job, job_id)


if __name__ == "__main__":
    unittest.main()
