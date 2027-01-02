from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from patchcraft.worker import PatchCraftRedisWorker


class _StubRedis:
    def __init__(self) -> None:
        self.read_calls = 0

    def xreadgroup(self, *args: Any, **kwargs: Any) -> list[Any]:
        self.read_calls += 1
        return []


def test_python_worker_registers_fleet_heartbeat_and_honors_remote_drain() -> None:
    received: list[dict[str, Any]] = []
    drain_flag = {"draining": False}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path == "/internal/workers/heartbeat":
                assert self.headers.get("X-Craft-Internal-Token") == "secret-int-tok"
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received.append(body)
                ack = json.dumps(
                    {
                        "workerId": body["workerId"],
                        "draining": drain_flag["draining"],
                        "status": "DRAINING" if drain_flag["draining"] else "ONLINE",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(ack)))
                self.end_headers()
                self.wfile.write(ack)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        stub_redis = _StubRedis()
        worker = PatchCraftRedisWorker(
            redis_client=stub_redis,
            consumer_name="worker-pod-01",
            control_plane_url=f"http://127.0.0.1:{port}",
            internal_token="secret-int-tok",
            max_concurrency=8,
            supported_models=["deepseek-chat", "deepseek-reasoner"],
        )
        ack1 = worker.send_fleet_heartbeat()
        assert ack1["status"] == "ONLINE" and worker.draining is False
        assert received[0]["maxConcurrency"] == 8
        worker.poll_once(block_ms=10)
        assert stub_redis.read_calls == 1

        # CraftRuntime flips draining=True -> worker stops polling new tasks!
        drain_flag["draining"] = True
        ack2 = worker.send_fleet_heartbeat()
        assert ack2["draining"] is True and worker.draining is True
        worker.poll_once(block_ms=10)
        assert stub_redis.read_calls == 1
    finally:
        server.shutdown()
        server.server_close()
