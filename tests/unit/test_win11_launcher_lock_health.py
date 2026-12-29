"""Regression tests for Win11 launcher lock ownership and agent RPC recovery.

The launcher is Windows PowerShell 5.1 code, so the executable checks here are
static contracts plus a small Python policy simulation (this repo's CPU test
environment has no pwsh).  The simulation writes real lock-file JSON formats
used by ``sync_and_launch_live.ps1`` and ``SingleInstanceLock`` in
``scripts/run_balatrobot_agent.py`` and verifies the launcher's decision table.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tests.unit.test_win11_live_autolaunch import (
    _assert_ps_delimiters_balanced,
    _extract_ps_block,
    _extract_ps_function,
    _ps_main,
)

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER_PATH = ROOT / "scripts" / "win11" / "sync_and_launch_live.ps1"
AGENT_SCRIPT_PATH = ROOT / "scripts" / "run_balatrobot_agent.py"


def _agent_lock_json(pid: int, started_at: float = 1000.0) -> str:
    """Same compact JSON payload format as SingleInstanceLock._payload()."""

    return json.dumps(
        {
            "pid": pid,
            "started_at": started_at,
            "updated_at": started_at + 1.0,
            "heartbeat_at": started_at + 1.0,
        },
        separators=(",", ":"),
    )


def _launcher_lock_json(pid: int, started_at: str = "2026-12-29T12:00:00.0000000+09:00") -> str:
    """Same JSON payload shape as Acquire-LauncherLock."""

    return json.dumps(
        {
            "pid": pid,
            "started_at": started_at,
            "script": "sync_and_launch_live.ps1",
        },
        separators=(",", ":"),
    )


def _simulate_lock_status(
    path: Path,
    *,
    alive_pids: set[int],
    process_cmdlines: dict[int, str | None],
    expected_marker: str,
) -> tuple[str, int, str]:
    """Mirror Get-LockStatus(state/pid/reason) including PID reuse validation."""

    if not path.exists():
        return ("free", 0, "missing")
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        pid = int(obj.get("pid", 0))
    except Exception:
        return ("stale", 0, "invalid-lock")
    if pid <= 0 or pid not in alive_pids:
        return ("stale", max(pid, 0), "dead-pid")
    cmdline = process_cmdlines.get(pid)
    if cmdline is not None and expected_marker.lower() not in cmdline.lower():
        return ("stale", pid, "pid-reused")
    return ("active", pid, "active")


def _simulate_agent_preflight(
    agent_lock: Path,
    *,
    alive_pids: set[int],
    process_cmdlines: dict[int, str | None],
    rpc_healthy: bool,
) -> dict[str, object]:
    """Mirror Resolve-AgentLaunchPreflight decision table (no process kill in sim)."""

    state, pid, reason = _simulate_lock_status(
        agent_lock,
        alive_pids=alive_pids,
        process_cmdlines=process_cmdlines,
        expected_marker="run_balatrobot_agent.py",
    )
    if state == "free":
        return {"Action": "launch", "Pid": 0, "Killed": [], "LockRemoved": False}
    if state == "stale":
        if reason == "pid-reused":
            agent_lock.unlink()
            return {"Action": "launch", "Pid": 0, "Killed": [], "LockRemoved": True}
        return {"Action": "launch", "Pid": pid, "Killed": [], "LockRemoved": False}
    if rpc_healthy:
        return {"Action": "adopt", "Pid": pid, "Killed": [], "LockRemoved": False}
    cmdline = process_cmdlines.get(pid)
    if cmdline is not None and "run_balatrobot_agent.py" in cmdline:
        alive_pids.discard(pid)
        agent_lock.unlink()
        return {"Action": "launch", "Pid": pid, "Killed": [pid], "LockRemoved": True}
    return {"Action": "blocked", "Pid": pid, "Killed": [], "LockRemoved": False}


class Win11LauncherLockHealthStaticTest(unittest.TestCase):
    def setUp(self) -> None:
        self.text = LAUNCHER_PATH.read_text(encoding="utf-8")
        self.main = _ps_main(self.text)

    def test_delimiters_ps51_and_new_helpers_present(self) -> None:
        _assert_ps_delimiters_balanced(self.text)
        self.assertIn("#requires -Version 5.1", self.text)
        self.assertIn("Set-StrictMode -Version Latest", self.text)
        for name in (
            "Get-ProcessIdentity",
            "Test-ProcessIdentityMarker",
            "Get-LockStatus",
            "Get-AgentLockPath",
            "Get-AgentLockStatus",
            "Remove-AgentLockIfOwner",
            "Stop-AgentLockOwner",
            "Resolve-AgentLaunchPreflight",
            "Wait-ExistingAgentProcess",
        ):
            self.assertIn(f"function {name}", self.text)
            _extract_ps_function(self.text, name)
        # No accidental PS7-only operator syntax in the new helpers.
        for forbidden in ("??", "?.", "ForEach-Object -Parallel"):
            self.assertNotIn(forbidden, self.text)

    def test_process_identity_validation_and_pid_reuse(self) -> None:
        identity = _extract_ps_function(self.text, "Get-ProcessIdentity")
        self.assertIn("Get-CimInstance -ClassName Win32_Process", identity)
        self.assertIn("CommandLine", identity)
        self.assertIn("Get-Process -Id $ProcessId", identity)
        self.assertIn("CommandLineKnown", identity)

        marker = _extract_ps_function(self.text, "Test-ProcessIdentityMarker")
        self.assertIn("[switch]$RequireStrong", marker)
        self.assertIn("OrdinalIgnoreCase", marker)
        self.assertIn('$markerLower -eq "sync_and_launch_live.ps1"', marker)
        self.assertIn('$markerLower -eq "run_balatrobot_agent.py"', marker)
        self.assertIn("$result.Strong = $true", marker)
        self.assertIn("if ($info.CommandLineKnown -and $info.CommandLine)", marker)

        status_fn = _extract_ps_function(self.text, "Get-LockStatus")
        self.assertIn("[string]$ExpectedMarker", status_fn)
        self.assertIn(
            "Test-ProcessIdentityMarker -ProcessId $info.Pid -Marker $ExpectedMarker",
            status_fn,
        )
        self.assertIn('Reason = "pid-reused"', status_fn)
        self.assertIn('State = "stale"', status_fn)
        self.assertIn('State = "active"', status_fn)
        self.assertIn('Reason = "dead-pid"', status_fn)
        self.assertIn('Reason = "invalid-lock"', status_fn)

    def test_stale_launcher_lock_reclaim_checks_live_agent_lock(self) -> None:
        acquire = _extract_ps_function(self.text, "Acquire-LauncherLock")
        self.assertIn(
            'Get-LockStatus -Path $script:LockPath '
            '-ExpectedMarker "sync_and_launch_live.ps1"',
            acquire,
        )
        self.assertIn("Get-AgentLockPath -HudDirectory $script:HudDir", acquire)
        self.assertIn("fsd_agent.lock", acquire)
        self.assertIn(
            "pre-launch check will adopt or safely recover without duplicate agent",
            acquire,
        )
        self.assertIn("reclaiming stale launcher lock", acquire)
        self.assertIn("[System.IO.FileMode]::CreateNew", acquire)
        self.assertLess(
            acquire.index("Get-AgentLockPath -HudDirectory $script:HudDir"),
            acquire.index('Write-LiveLog "WARN" ("reclaiming stale launcher lock'),
        )
        # Stale reclaim still removes only the launcher lock, never the agent lock.
        self.assertNotIn("Remove-Item -LiteralPath (Get-AgentLockPath", acquire)
        self.assertNotIn("Remove-Item -LiteralPath $agentLockPath", acquire)

    def test_preflight_adopts_healthy_live_agent_without_duplicate_spawn(self) -> None:
        preflight = _extract_ps_function(self.text, "Resolve-AgentLaunchPreflight")
        self.assertIn("Get-AgentLockStatus -Path $AgentLockPath", preflight)
        self.assertIn("Test-BalatroBotServerHealth -Url $ServerUrl", preflight)
        self.assertIn('$decision.Action = "adopt"', preflight)
        self.assertIn('$decision.Action = "blocked"', preflight)
        self.assertIn("adopting running agent without duplicate launch", preflight)
        self.assertLess(
            preflight.index("$decision.Action = \"adopt\""),
            preflight.index(
                "Stop-AgentLockOwner -AgentLockPath $AgentLockPath "
                "-ProcessId $status.Pid"
            ),
        )
        self.assertNotIn("Stop-Process", preflight)
        self.assertNotIn("Start-Process", preflight)

        adopt_branch = _extract_ps_block(
            self.main, 'if ($preflight.Action -eq "adopt") {'
        )
        self.assertIn("Wait-ExistingAgentProcess -ProcessId $preflight.Pid", adopt_branch)
        self.assertIn("holding launcher lock while adopting existing agent pid=", adopt_branch)
        self.assertIn("no duplicate agent launched", adopt_branch)
        self.assertNotIn("Start-Process", adopt_branch)

        wait_fn = _extract_ps_function(self.text, "Wait-ExistingAgentProcess")
        self.assertIn("Test-ProcessAlive -ProcessId $ProcessId", wait_fn)
        self.assertIn(
            "Test-ProcessIdentityMarker -ProcessId $ProcessId "
            '-Marker "run_balatrobot_agent.py"',
            wait_fn,
        )
        self.assertIn("PID reuse?", wait_fn)
        self.assertIn("Start-Sleep -Milliseconds 1000", wait_fn)

    def test_rpc_unhealthy_with_live_agent_lock_recovers_safely(self) -> None:
        preflight = _extract_ps_function(self.text, "Resolve-AgentLaunchPreflight")
        self.assertIn("for ($i = 0; $i -lt $retries; $i++)", preflight)
        self.assertIn("[Math]::Max(0, $HealthRetries)", preflight)
        self.assertIn("HealthRetryDelayMs", preflight)
        self.assertIn("BalatroBot RPC health failed", preflight)
        self.assertIn("attempting safe recovery", preflight)
        self.assertLess(
            preflight.index("BalatroBot RPC health failed"),
            preflight.index(
                "Stop-AgentLockOwner -AgentLockPath $AgentLockPath "
                "-ProcessId $status.Pid"
            ),
        )

        stop = _extract_ps_function(self.text, "Stop-AgentLockOwner")
        self.assertIn("Get-LockInfo -Path $AgentLockPath", stop)
        self.assertIn("$current.Pid -ne $ProcessId", stop)
        self.assertIn(
            "Test-ProcessIdentityMarker -ProcessId $ProcessId "
            '-Marker "run_balatrobot_agent.py" -RequireStrong',
            stop,
        )
        self.assertIn("refusing to terminate", stop)
        self.assertEqual(stop.count("Stop-Process -Id"), 1)
        self.assertIn("Stop-Process -Id $ProcessId -Force -ErrorAction Stop", stop)
        self.assertIn("AddSeconds(5)", stop)
        self.assertIn("Remove-AgentLockIfOwner -Path $AgentLockPath -ExpectedPid $ProcessId", stop)
        self.assertLess(
            stop.index("$current.Pid -ne $ProcessId"),
            stop.index("Stop-Process -Id $ProcessId -Force"),
        )
        self.assertLess(
            stop.index("$identity.Strong -and $identity.Matches"),
            stop.index("Stop-Process -Id $ProcessId -Force"),
        )

        remove_fn = _extract_ps_function(self.text, "Remove-AgentLockIfOwner")
        self.assertIn("Get-LockInfo -Path $Path", remove_fn)
        self.assertIn("$info.Pid -ne $ExpectedPid", remove_fn)
        self.assertIn("Remove-Item -LiteralPath $Path -Force -ErrorAction Stop", remove_fn)

        blocked_branch = _extract_ps_block(
            self.main, 'elseif ($preflight.Action -eq "blocked") {'
        )
        self.assertIn("skipping agent launch", blocked_branch)
        self.assertNotIn("Start-Process", blocked_branch)

    def test_pid_reused_agent_lock_reclaimed_without_killing_unrelated_process(self) -> None:
        preflight = _extract_ps_function(self.text, "Resolve-AgentLaunchPreflight")
        pid_reused_block = _extract_ps_block(
            preflight, 'if ($status.Reason -eq "pid-reused") {'
        )
        self.assertIn("Remove-AgentLockIfOwner", pid_reused_block)
        self.assertIn("without terminating unrelated process", pid_reused_block)
        self.assertNotIn("Stop-Process", pid_reused_block)
        self.assertNotIn("Stop-AgentLockOwner", pid_reused_block)
        # Dead/invalid lock is left for the agent's own atomic SingleInstanceLock.
        self.assertIn("new agent will reclaim via single-instance lock", preflight)
        agent_src = AGENT_SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn("SingleInstanceLock(args.single_instance_lock)", agent_src)
        self.assertIn("class SingleInstanceLock", agent_src)

    def test_main_order_and_explicit_launch_branch(self) -> None:
        ensure_idx = self.main.index("Ensure-BalatroBotServer -Url")
        preflight_idx = self.main.index(
            "Resolve-AgentLaunchPreflight -AgentLockPath $agentLockPath"
        )
        launch_idx = self.main.index("Start-Process @startParams")
        self.assertLess(ensure_idx, preflight_idx)
        self.assertLess(preflight_idx, launch_idx)
        launch_branch = _extract_ps_block(
            self.main, 'elseif ($preflight.Action -eq "launch") {'
        )
        self.assertIn("Start-Process @startParams", launch_branch)
        self.assertIn("agent started pid=", launch_branch)
        self.assertIn("$agentProcess.WaitForExit()", launch_branch)


class Win11LauncherLockHealthSimulationTest(unittest.TestCase):
    def test_live_agent_lock_and_stale_launcher_lock_scenarios(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher_lock = root / "live_autolaunch.lock"
            agent_lock = root / "fsd_agent.lock"
            launcher_lock.write_text(_launcher_lock_json(33376), encoding="utf-8")
            agent_lock.write_text(_agent_lock_json(23048), encoding="utf-8")
            alive = {23048}
            cmdlines = {23048: r"pythonw.exe C:\repo\scripts\run_balatrobot_agent.py --mode auto"}

            # Stale launcher lock (dead launcher PID) while old agent is alive.
            state, pid, reason = _simulate_lock_status(
                launcher_lock,
                alive_pids=alive,
                process_cmdlines=cmdlines,
                expected_marker="sync_and_launch_live.ps1",
            )
            self.assertEqual((state, pid, reason), ("stale", 33376, "dead-pid"))

            # Healthy RPC + live agent lock: adopt, never spawn duplicate.
            healthy = _simulate_agent_preflight(
                agent_lock,
                alive_pids=alive,
                process_cmdlines=cmdlines,
                rpc_healthy=True,
            )
            self.assertEqual(healthy["Action"], "adopt")
            self.assertEqual(healthy["Pid"], 23048)
            self.assertEqual(healthy["Killed"], [])
            self.assertTrue(agent_lock.exists())

            # Unhealthy RPC + strongly validated live agent: bounded safe recovery.
            unhealthy = _simulate_agent_preflight(
                agent_lock,
                alive_pids=alive,
                process_cmdlines=cmdlines,
                rpc_healthy=False,
            )
            self.assertEqual(unhealthy["Action"], "launch")
            self.assertEqual(unhealthy["Killed"], [23048])
            self.assertFalse(agent_lock.exists())

    def test_pid_reuse_and_unvalidated_identity_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            agent_lock = root / "fsd_agent.lock"
            agent_lock.write_text(_agent_lock_json(4242), encoding="utf-8")
            # Recorded PID is alive but belongs to an unrelated process (PID reuse).
            alive = {4242}
            cmdlines = {4242: r"C:\Windows\System32\notepad.exe C:\notes.txt"}
            result = _simulate_agent_preflight(
                agent_lock,
                alive_pids=alive,
                process_cmdlines=cmdlines,
                rpc_healthy=False,
            )
            self.assertEqual(result["Action"], "launch")
            self.assertEqual(result["Killed"], [])
            self.assertTrue(result["LockRemoved"])
            self.assertFalse(agent_lock.exists())

            # Alive PID without strong identity evidence: refuse to kill, block launch.
            agent_lock.write_text(_agent_lock_json(4242), encoding="utf-8")
            result = _simulate_agent_preflight(
                agent_lock,
                alive_pids=alive,
                process_cmdlines={4242: None},
                rpc_healthy=False,
            )
            self.assertEqual(result["Action"], "blocked")
            self.assertEqual(result["Killed"], [])
            self.assertTrue(agent_lock.exists())

    def test_lock_formats_match_single_instance_and_launcher_parsers(self) -> None:
        agent = json.loads(_agent_lock_json(123))
        self.assertEqual(set(agent), {"pid", "started_at", "updated_at", "heartbeat_at"})
        self.assertIsInstance(agent["pid"], int)
        self.assertIsInstance(agent["started_at"], float)
        launcher = json.loads(_launcher_lock_json(456))
        self.assertEqual(set(launcher), {"pid", "started_at", "script"})
        self.assertIsInstance(launcher["pid"], int)
        self.assertIsInstance(launcher["started_at"], str)
        self.assertEqual(launcher["script"], "sync_and_launch_live.ps1")

        get_info = _extract_ps_function(
            LAUNCHER_PATH.read_text(encoding="utf-8"), "Get-LockInfo"
        )
        self.assertIn('$obj.PSObject.Properties.Name -contains "pid"', get_info)
        self.assertIn("ConvertFrom-Json", get_info)
        agent_src = AGENT_SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn('"heartbeat_at": self.updated_at', agent_src)
        self.assertIn('"pid": self.pid', agent_src)


if __name__ == "__main__":
    unittest.main()
