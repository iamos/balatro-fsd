"""Focused unit tests for Win11 PIMC-off launcher defaults and physics backend telemetry."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import tempfile
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
START_PS1 = REPO / "scripts" / "win11" / "start_balatrobot_agent.ps1"
SYNC_PS1 = REPO / "scripts" / "win11" / "sync_and_launch_live.ps1"
AGENT_PY = REPO / "scripts" / "run_balatrobot_agent.py"

PWSH = shutil.which("pwsh") or shutil.which("powershell")


def _load_agent_module():
    spec = importlib.util.spec_from_file_location("run_balatrobot_agent_test", AGENT_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _eval_start_ps1_args(extra_args: list[str]) -> tuple[str, str]:
    """Run start_balatrobot_agent.ps1 with a stub python executable and capture args."""
    assert PWSH is not None
    with tempfile.TemporaryDirectory() as tmp:
        stub_py = Path(tmp) / "stub_py.sh"
        stub_py.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
        stub_py.chmod(0o755)
        cmd = [
            PWSH,
            "-NoProfile",
            "-File",
            str(START_PS1),
            "-Checkpoint",
            "artifacts/dummy.pt",
            "-Device",
            "cpu",
            "-Python",
            str(stub_py),
            *extra_args,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise AssertionError(
                f"start_balatrobot_agent.ps1 failed rc={proc.returncode}\n"
                f"stdout={proc.stdout}\nstderr={proc.stderr}"
            )
        return proc.stdout, proc.stderr


class Win11PimcOffDefaultTests(unittest.TestCase):
    def test_start_ps1_default_omits_live_overlap_pimc(self) -> None:
        text = START_PS1.read_text(encoding="utf-8")
        self.assertIn("[switch]$EnableLiveOverlapPimc", text)
        self.assertIn("[switch]$NoLiveOverlapPimc", text)
        self.assertIn("$LiveOverlapPimcEnabled = $false", text)
        self.assertIn(
            'if ($PSBoundParameters.ContainsKey("EnableLiveOverlapPimc") '
            "-and $EnableLiveOverlapPimc)",
            text,
        )
        self.assertIn("if ($NoLiveOverlapPimc)", text)
        self.assertIn('if ($StateSource -ne "exporter")', text)
        self.assertIn("if ($LiveOverlapPimcEnabled)", text)
        self.assertNotIn("if (-not $NoLiveOverlapPimc)", text)

    def test_sync_ps1_default_omits_live_overlap_pimc(self) -> None:
        text = SYNC_PS1.read_text(encoding="utf-8")
        self.assertIn("[switch]$EnableLiveOverlapPimc", text)
        self.assertIn("[switch]$NoLiveOverlapPimc", text)
        self.assertIn("$script:EnableLiveOverlapPimc = [bool]$EnableLiveOverlapPimc", text)
        self.assertIn("$script:NoLiveOverlapPimc = [bool]$NoLiveOverlapPimc", text)
        self.assertIn(
            'if (($script:StateSource -eq "exporter") '
            "-and $script:EnableLiveOverlapPimc "
            "-and (-not $script:NoLiveOverlapPimc))",
            text,
        )

    @unittest.skipUnless(PWSH is not None, "pwsh/powershell unavailable")
    def test_start_ps1_runtime_flag_matrix(self) -> None:
        out_default, _ = _eval_start_ps1_args([])
        self.assertNotIn("--live-overlap-pimc", out_default.splitlines())
        self.assertIn("live_overlap_pimc=False", out_default)

        out_on, _ = _eval_start_ps1_args(["-EnableLiveOverlapPimc"])
        self.assertIn("--live-overlap-pimc", out_on.splitlines())
        self.assertIn("live_overlap_pimc=True", out_on)

        out_no, _ = _eval_start_ps1_args(["-NoLiveOverlapPimc"])
        self.assertNotIn("--live-overlap-pimc", out_no.splitlines())
        self.assertIn("live_overlap_pimc=False", out_no)

        out_both, _ = _eval_start_ps1_args(
            ["-EnableLiveOverlapPimc", "-NoLiveOverlapPimc"]
        )
        self.assertNotIn("--live-overlap-pimc", out_both.splitlines())
        self.assertIn("live_overlap_pimc=False", out_both)

        out_rpc, _ = _eval_start_ps1_args(
            ["-StateSource", "balatrobot", "-EnableLiveOverlapPimc"]
        )
        self.assertNotIn("--live-overlap-pimc", out_rpc.splitlines())
        self.assertIn("live_overlap_pimc=False", out_rpc)


class LivePhysicsBackendTelemetryTests(unittest.TestCase):
    def test_live_physics_record_fields_rust_native(self) -> None:
        mod = _load_agent_module()
        policy = types.SimpleNamespace(
            live_physics_backend="rust_native",
            live_physics_fallback_reason="",
        )
        self.assertEqual(
            mod._live_physics_record_fields(policy),
            {"live_physics_backend": "rust_native"},
        )

    def test_live_physics_record_fields_python_fallback_with_reason(self) -> None:
        mod = _load_agent_module()
        policy = types.SimpleNamespace(
            live_physics_backend="python_fallback",
            live_physics_fallback_reason="native_error:RuntimeError",
        )
        self.assertEqual(
            mod._live_physics_record_fields(policy),
            {
                "live_physics_backend": "python_fallback",
                "live_physics_fallback_reason": "native_error:RuntimeError",
            },
        )

    def test_live_physics_record_fields_absent_on_stub_policy(self) -> None:
        mod = _load_agent_module()
        self.assertEqual(mod._live_physics_record_fields(types.SimpleNamespace()), {})
        self.assertEqual(
            mod._live_physics_record_fields(
                types.SimpleNamespace(
                    live_physics_backend="",
                    live_physics_fallback_reason="ignored",
                )
            ),
            {},
        )

    def test_agent_emits_live_physics_fields_in_step_records(self) -> None:
        src = AGENT_PY.read_text(encoding="utf-8")
        # 1 helper call in _live_log_step_fields + 4 JSONL step/error records
        self.assertGreaterEqual(src.count("_live_physics_record_fields(policy)"), 5)


if __name__ == "__main__":
    unittest.main()
