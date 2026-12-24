"""External HTTP policy server for 500-seed Arena evaluation (BC Entity Transformer & Laya)."""

from __future__ import annotations

import argparse
import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from balatro_fsd.schema import SCHEMA_VERSION, OperationMode


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve entity-token policy over HTTP /decide.")
    parser.add_argument(
        "--backend",
        choices=["token-transformer"],
        default="token-transformer",
    )
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=47820)
    args = parser.parse_args()

    from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

    policy: Any = TokenTransformerPolicy(args.ckpt)

    infer_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *_msg_args: Any) -> None:
            return

        def _write_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._write_json(
                    200,
                    {"status": "ok", "engine": policy.name, "schema_version": SCHEMA_VERSION},
                )
            else:
                self._write_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/decide":
                self._write_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                mode = OperationMode(body.get("mode", "fsd"))
                with infer_lock:
                    dec = policy.decide(
                        body["snapshot"],
                        body["mask"],
                        mode=mode,
                        combat=body.get("combat"),
                    )
                self._write_json(
                    200,
                    {
                        "schema_version": dec.schema_version,
                        "mode": str(dec.mode),
                        "should_execute": dec.should_execute,
                        "action": dec.action,
                        "proposals": [
                            {
                                "action": p.action,
                                "score": p.score,
                                "prob": p.prob,
                                "label": p.label,
                            }
                            for p in dec.proposals
                        ],
                        "expected_score": dec.expected_score,
                        "p_win": dec.p_win,
                        "latency_ms": dec.latency_ms,
                        "source": dec.source,
                    },
                )
            except Exception as exc:
                traceback.print_exc()
                self._write_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    server = HTTPServer((args.host, args.port), Handler)
    print(f"{policy.name} serving on http://{args.host}:{server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
