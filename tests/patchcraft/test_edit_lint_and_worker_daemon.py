from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from patchcraft.tools.editor import StructuredFileEditor
from patchcraft.worker.redis_worker import PatchCraftRedisWorker


class _StubRedis:
    def __init__(self) -> None:
        self.reads = 0

    def xreadgroup(self, *args: Any, **kwargs: Any) -> list[Any]:
        self.reads += 1
        return []


def test_structured_editor_emits_edit_time_semantic_lint_advisories(tmp_path: Path) -> None:
    target = tmp_path / "service.py"
    target.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

    editor = StructuredFileEditor(tmp_path, enable_semantic_lint=True)

    # Clean edit produces zero semantic warnings
    clean_res = editor.str_replace("service.py", "return a + b", "return int(a) + int(b)")
    assert clean_res.ok
    assert clean_res.semantic_warnings == []
    assert "[SEMANTIC LINT ADVISORY]" not in clean_res.message

    # Edit introducing unused import (F401) + mutable default (B006) + bare except (E722)
    noisy_res = editor.str_replace(
        "service.py",
        "def add(a: int, b: int) -> int:\n    return int(a) + int(b)",
        "import os\ndef add(a: int, items: list = []) -> int:\n    try:\n        return a\n    except:\n        return 0",
    )
    assert noisy_res.ok
    joined = "\n".join(noisy_res.semantic_warnings)
    assert "F401" in joined
    assert "B006" in joined
    assert "E722" in joined
    assert "[SEMANTIC LINT ADVISORY]" in noisy_res.message

    # Batch edit also attaches semantic warnings without falsely rolling back valid syntax
    helper = tmp_path / "helper.py"
    helper.write_text("def dup() -> dict:\n    return {'a': 1}\n", encoding="utf-8")
    batch_res = editor.apply_batch(
        [{"path": "helper.py", "old_str": "return {'a': 1}", "new_str": "return {'a': 1, 'a': 2}"}]
    )
    assert batch_res.ok
    assert any("F601" in w for w in batch_res.semantic_warnings)


def test_worker_background_heartbeat_daemon_ticks_and_syncs_remote_drain() -> None:
    received: list[dict[str, Any]] = []
    drain_flag = {"value": False}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(body)
            if len(received) >= 2:
                drain_flag["value"] = True
            resp = json.dumps({"workerId": body["workerId"], "draining": drain_flag["value"]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        stub_redis = _StubRedis()
        worker = PatchCraftRedisWorker(
            redis_client=stub_redis,
            consumer_name="worker-daemon-test",
            control_plane_url=f"http://127.0.0.1:{port}",
            capabilities=["treesitter", "lsp-diagnostics", "java-17"],
            max_concurrency=3,
        )
        worker.start_fleet_heartbeat_loop(interval_s=0.08)
        assert worker.heartbeat_loop_running

        deadline = time.time() + 3.0
        while time.time() < deadline and not worker.draining:
            time.sleep(0.05)

        worker.stop_fleet_heartbeat_loop()
        assert not worker.heartbeat_loop_running
        assert worker.heartbeat_count >= 2
        assert worker.draining is True
        assert "java-17" in received[0]["capabilities"]
        # Drained worker pauses polling immediately
        assert worker.poll_once() == 0
        assert stub_redis.reads == 0
    finally:
        server.shutdown()
        server.server_close()
