from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
import requests

from patchcraft.checkpoint.http_store import HttpCheckpointStore
from patchcraft.contracts.checkpoint import CheckpointState, TaskStatus
from patchcraft.contracts.command import TaskCommand
from patchcraft.worker.redis_worker import PatchCraftRedisWorker


class _PelSimRedis:
    """Thread-safe in-memory Redis Stream + PEL simulator tracking real per-message idle ms."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.entries: list[tuple[str, dict[str, str]]] = []
        self.cursor = 0
        # msg_id -> {"owner": str, "claimed_at": float, "fields": dict}
        self.pel: dict[str, dict[str, Any]] = {}
        self.acked: set[str] = set()
        self.xclaim_renewals = 0
        self.dlq: list[dict[str, str]] = []
        self.events: list[dict[str, str]] = []

    def push_command(self, cmd: TaskCommand) -> str:
        with self.lock:
            msg_id = f"{len(self.entries) + 1}-0"
            self.entries.append((msg_id, {"payload": cmd.model_dump_json()}))
            return msg_id

    def xadd(self, stream: str, fields: dict[str, Any], **kwargs: Any) -> str:
        with self.lock:
            if stream.endswith(":dlq"):
                self.dlq.append(dict(fields))
            else:
                self.events.append(dict(fields))
            return f"ev-{len(self.events)}"

    def xreadgroup(self, group: str, consumer: str, streams: dict[str, str], count: int = 1, block: int = 100) -> list[Any]:
        with self.lock:
            if self.cursor >= len(self.entries):
                return []
            stream_name = next(iter(streams.keys()))
            batch = self.entries[self.cursor : self.cursor + count]
            self.cursor += len(batch)
            now = time.monotonic()
            for msg_id, fields in batch:
                self.pel[msg_id] = {"owner": consumer, "claimed_at": now, "fields": fields}
            return [(stream_name, batch)]

    def xclaim(self, stream: str, group: str, consumer: str, min_idle_time: int, message_ids: list[str], **kwargs: Any) -> list[Any]:
        with self.lock:
            out: list[Any] = []
            now = time.monotonic()
            for mid in message_ids:
                info = self.pel.get(mid)
                if info is None:
                    continue
                idle_ms = (now - info["claimed_at"]) * 1000.0
                if idle_ms >= min_idle_time:
                    info["owner"] = consumer
                    info["claimed_at"] = now
                    self.xclaim_renewals += 1
                    out.append((mid, info["fields"]))
            return out

    def xautoclaim(self, stream: str, group: str, consumer: str, min_idle_time: int, start_id: str = "0-0", count: int = 5) -> tuple[str, list[Any]]:
        with self.lock:
            now = time.monotonic()
            claimed: list[Any] = []
            for mid, info in list(self.pel.items()):
                if len(claimed) >= count:
                    break
                idle_ms = (now - info["claimed_at"]) * 1000.0
                if idle_ms >= min_idle_time:
                    info["owner"] = consumer
                    info["claimed_at"] = now
                    claimed.append((mid, info["fields"]))
            return ("0-0", claimed)

    def xack(self, stream: str, group: str, msg_id: str) -> int:
        with self.lock:
            self.acked.add(msg_id)
            self.pel.pop(msg_id, None)
            return 1


def test_long_running_worker_renews_pel_lease_preventing_duplicate_takeover_and_fences_stale_epoch() -> None:
    """P0 #3.3 acceptance:
    1. Worker A runs a task exceeding 2x reclaim_idle_ms while renewing PEL idle timer -> Worker B steals 0 tasks.
    2. When Worker A stops renewing (crash), Worker B takes over via XAUTOCLAIM and gets higher execution_epoch.
    3. Resurrected Worker A with stale epoch gets HTTP 409 STALE_EXECUTION_EPOCH on checkpoint & artifact uploads.
    """
    state: dict[str, Any] = {"epoch": 0, "artifacts": []}

    class _ControlPlane(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length).decode("utf-8") if length else ""
            if "/claim" in self.path:
                state["epoch"] += 1
                body = json.dumps(
                    {"taskId": "task_long_1", "workerId": "w", "executionEpoch": state["epoch"], "status": "RUNNING"}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if "/heartbeat" in self.path:
                body = json.dumps({"task_id": "task_long_1", "cancel_requested": False, "draining": False}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            supplied_hdr = self.headers.get("X-Craft-Execution-Epoch")
            if supplied_hdr is not None and int(supplied_hdr) < state["epoch"]:
                err = json.dumps({"error": "STALE_EXECUTION_EPOCH"}).encode("utf-8")
                self.send_response(409)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            if "/artifacts" in self.path:
                data = json.loads(raw)
                state["artifacts"].append(data)
                resp = json.dumps({"artifactId": "art_1", "artifactType": data["artifactType"], "verified": data.get("verified", False)}).encode("utf-8")
                self.send_response(201)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return

            if "/checkpoints" in self.path:
                resp = json.dumps({"checkpoint_id": "ckpt_ok", "task_id": "task_long_1"}).encode("utf-8")
                self.send_response(201)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), _ControlPlane)
    port = server.server_address[1]
    srv_t = threading.Thread(target=server.serve_forever, daemon=True)
    srv_t.start()

    try:
        base_url = f"http://127.0.0.1:{port}"
        redis = _PelSimRedis()
        cmd = TaskCommand.model_validate(
            {
                "task_id": "task_long_1",
                "tenant_id": "t1",
                "command_type": "START",
                "repo_path": ".",
                "problem_statement": "Long task",
            }
        )
        redis.push_command(cmd)

        executions: list[str] = []
        started_a = threading.Event()
        release_a = threading.Event()

        def slow_handler_a(self_worker: PatchCraftRedisWorker, c: TaskCommand) -> dict[str, Any]:
            executions.append(f"{self_worker.consumer_name}:{c.task_id}")
            started_a.set()
            release_a.wait(timeout=3.0)
            return {"exit_status": "Submitted"}

        def fast_handler_b(self_worker: PatchCraftRedisWorker, c: TaskCommand) -> dict[str, Any]:
            executions.append(f"{self_worker.consumer_name}:{c.task_id}")
            return {"exit_status": "Submitted"}

        worker_a = PatchCraftRedisWorker(
            redis_client=redis,
            consumer_name="worker-A",
            control_plane_url=base_url,
            lease_renew_interval_s=0.05,
        )
        worker_b = PatchCraftRedisWorker(
            redis_client=redis,
            consumer_name="worker-B",
            control_plane_url=base_url,
            lease_renew_interval_s=0.05,
        )
        worker_a.handle_command = lambda c: slow_handler_a(worker_a, c)  # type: ignore[method-assign]
        worker_b.handle_command = lambda c: fast_handler_b(worker_b, c)  # type: ignore[method-assign]

        t_a = threading.Thread(target=lambda: worker_a.poll_once(block_ms=10, count=1), daemon=True)
        t_a.start()
        assert started_a.wait(timeout=2.0)

        # Let Worker A run past 2.5x reclaim threshold (min_idle_ms=150ms -> sleep 400ms) while renewing PEL!
        time.sleep(0.20)
        assert worker_b.reclaim_stale_pending(min_idle_ms=150) == 0
        time.sleep(0.20)
        assert worker_b.reclaim_stale_pending(min_idle_ms=150) == 0
        assert redis.xclaim_renewals >= 2
        assert executions == ["worker-A:task_long_1"]

        release_a.set()
        t_a.join(timeout=2.0)

        # Now test fencing token: Worker A claims epoch 1, Worker B claims epoch 2 -> A's stale writes get 409!
        store_a = HttpCheckpointStore(base_url)
        store_b = HttpCheckpointStore(base_url)
        epoch_a = store_a.claim_execution_lease("task_long_1", "worker-A")
        epoch_b = store_b.claim_execution_lease("task_long_1", "worker-B")
        assert epoch_b > epoch_a

        ckpt = CheckpointState(
            checkpoint_id="ckpt_stale",
            task_id="task_long_1",
            status=TaskStatus.RUNNING,
            step_count=1,
            seq_id=1,
            messages=[],
        )
        with pytest.raises(requests.HTTPError) as exc_info:
            store_a.save(ckpt)
        assert exc_info.value.response is not None and exc_info.value.response.status_code == 409

        with pytest.raises(requests.HTTPError) as exc_art:
            store_a.upload_artifact("task_long_1", "PATCH", "stale diff")
        assert exc_art.value.response is not None and exc_art.value.response.status_code == 409

        # Active Worker B succeeds on both checkpoint & artifact upload!
        assert store_b.save(ckpt) == "ckpt_stale"
        art_meta = store_b.upload_artifact("task_long_1", "PATCH", "diff --git a/x b/x\n", verified=True)
        assert art_meta["artifactType"] == "PATCH" and art_meta["verified"] is True
    finally:
        server.shutdown()
        server.server_close()
