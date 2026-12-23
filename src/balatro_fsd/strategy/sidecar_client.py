"""Lightweight stdlib HTTP client for the `balatro-infer` local sidecar."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

from balatro_fsd.schema import ActionDecision, OperationMode


class SidecarClient:
    """Talks to a running `balatro-infer --serve` HTTP sidecar over loopback TCP."""

    def __init__(self, base_url: str = "http://127.0.0.1:47810", timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def decide(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        mode: OperationMode = OperationMode.FSD,
        combat: dict[str, Any] | None = None,
    ) -> ActionDecision:
        payload = json.dumps(
            {
                "mode": str(mode),
                "snapshot": snapshot,
                "mask": mask,
                "combat": combat,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/decide",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return ActionDecision.from_dict(json.loads(resp.read().decode("utf-8")))
