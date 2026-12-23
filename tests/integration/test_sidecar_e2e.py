import json
import socket
import subprocess
import time
import unittest
from pathlib import Path

from balatro_fsd.schema import SCHEMA_VERSION, OperationMode
from balatro_fsd.strategy.sidecar_client import SidecarClient

ROOT_DIR = Path(__file__).resolve().parents[2]
FIXTURES_DIR = ROOT_DIR / "tests" / "fixtures"
BINARY_PATH = ROOT_DIR / "target" / "release" / "balatro-infer"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class SidecarE2EIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not BINARY_PATH.exists():
            raise unittest.SkipTest(f"Missing release binary: {BINARY_PATH}")
        port = _free_port()
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.proc = subprocess.Popen(
            [str(BINARY_PATH), "--serve", f"127.0.0.1:{port}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        cls.client = SidecarClient(cls.base_url)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                health = cls.client.health()
                if health.get("status") == "ok":
                    return
            except Exception:
                time.sleep(0.05)
        cls.tearDownClass()
        raise RuntimeError("balatro-infer sidecar failed to become healthy")

    @classmethod
    def tearDownClass(cls) -> None:
        proc = getattr(cls, "proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
        if proc is not None and proc.stderr is not None:
            proc.stderr.close()

    def test_health_and_decide_across_all_modes_and_phases(self) -> None:
        health = self.client.health()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["schema_version"], SCHEMA_VERSION)

        for phase_name in ["blind_select", "selecting_hand", "round_eval", "shop", "pack_opening"]:
            fixture = json.loads((FIXTURES_DIR / f"{phase_name}.json").read_text(encoding="utf-8"))
            snap = fixture["snapshot"]
            mask = fixture["mask"]

            dec_adv = self.client.decide(snap, mask, mode=OperationMode.ADVISOR)
            self.assertFalse(dec_adv.should_execute)
            self.assertIsNotNone(dec_adv.action)

            dec_auto = self.client.decide(snap, mask, mode=OperationMode.AUTOPILOT)
            if phase_name == "selecting_hand":
                self.assertTrue(dec_auto.should_execute)
            else:
                self.assertFalse(dec_auto.should_execute)

            dec_fsd = self.client.decide(snap, mask, mode=OperationMode.FSD)
            self.assertTrue(dec_fsd.should_execute)
            self.assertIsNotNone(dec_fsd.action)


if __name__ == "__main__":
    unittest.main()
