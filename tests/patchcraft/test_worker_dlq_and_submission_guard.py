from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from minisweagent.models.test_models import DeterministicModel, make_output
from patchcraft import (
    CommandType,
    InMemoryEventSink,
    LocalWorkspaceEnvironment,
    PatchCraftAgent,
    PatchCraftRedisWorker,
    SubmissionGuard,
    SubmissionGuardConfig,
    TaskCommand,
)


class _FakeRedisWithDlqAndClaim:
    def __init__(self, initial_entries: list[tuple[str, dict[str, str]]], stale_entries: list[tuple[str, dict[str, str]]] | None = None) -> None:
        self.initial_entries = list(initial_entries)
        self.stale_entries = list(stale_entries or [])
        self.acked: list[tuple[str, str, str]] = []
        self.added: list[tuple[str, dict[str, Any]]] = []

    def xreadgroup(self, group: str, consumer: str, streams: dict[str, str], count: int = 1, block: int = 1000) -> list[Any]:
        if not self.initial_entries:
            return []
        batch = self.initial_entries[:count]
        self.initial_entries = self.initial_entries[count:]
        return [("agent:commands", batch)]

    def xautoclaim(self, stream: str, group: str, consumer: str, *, min_idle_time: int, start_id: str, count: int) -> tuple[str, list[Any], list[Any]]:
        batch = self.stale_entries[:count]
        self.stale_entries = self.stale_entries[count:]
        return ("0-0", batch, [])

    def xadd(self, stream: str, fields: dict[str, Any]) -> str:
        self.added.append((stream, dict(fields)))
        return f"1700000000-{len(self.added)}"

    def xack(self, stream: str, group: str, msg_id: str) -> int:
        self.acked.append((stream, group, str(msg_id)))
        return 1


def test_redis_worker_routes_poison_commands_to_dlq_and_reclaims_stale_pending(tmp_path: Path) -> None:
    valid_cmd = TaskCommand(
        command_type=CommandType.CANCEL,
        task_id="task-cancel-ok",
        tenant_id="tenant-1",
    )
    stale_cmd = TaskCommand(
        command_type=CommandType.CANCEL,
        task_id="task-reclaimed",
        tenant_id="tenant-1",
    )
    fake_redis = _FakeRedisWithDlqAndClaim(
        initial_entries=[
            ("1-0", {"payload": valid_cmd.model_dump_json()}),
            ("2-0", {"payload": "{corrupt-json"}),
            ("3-0", {"wrong_field": "no payload"}),
        ],
        stale_entries=[
            ("9-0", {"payload": stale_cmd.model_dump_json()}),
        ],
    )
    worker = PatchCraftRedisWorker(redis_client=fake_redis, consumer_name="worker-2")

    processed = worker.poll_once(count=5)
    assert processed == 1
    assert [m for _, _, m in fake_redis.acked] == ["1-0", "2-0", "3-0"]

    dlq_entries = [fields for stream, fields in fake_redis.added if stream == "agent:commands:dlq"]
    assert len(dlq_entries) == 2
    assert dlq_entries[0]["original_id"] == "2-0"
    assert dlq_entries[1]["original_id"] == "3-0"

    reclaimed = worker.reclaim_stale_pending(min_idle_ms=30_000, count=5)
    assert reclaimed == 1
    assert ("agent:commands", "patchcraft-workers", "9-0") in fake_redis.acked


def test_submission_guard_blocks_syntax_error_and_allows_self_correction(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@patchcraft.dev"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft"], cwd=str(tmp_path), check=True)
    (tmp_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    # Break syntax before attempting premature submission
    (tmp_path / "app.py").write_text("def greet(:\n    return 'hi'\n", encoding="utf-8")

    sink = InMemoryEventSink()
    model = DeterministicModel(
        outputs=[
            make_output(
                "Submit prematurely with syntax error.",
                [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nDone"}],
            ),
            make_output(
                "Fix the Python syntax error using structured editor.",
                [
                    {
                        "command": 'patchcraft-edit {"path": "app.py", "old_str": "def greet(:", "new_str": "def greet():"}'
                    }
                ],
            ),
            make_output(
                "Re-submit cleanly.",
                [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nFixed and clean"}],
            ),
        ]
    )
    env = LocalWorkspaceEnvironment(cwd=str(tmp_path))
    agent = PatchCraftAgent(
        model=model,
        env=env,
        event_sink=sink,
        task_id="task-sub-guard",
        cost_limit=10.0,
        enable_repo_map=False,
        workspace_root_for_editor=str(tmp_path),
        submission_guard=SubmissionGuardConfig(enabled=True, check_python_syntax=True, disallow_test_edits=True),
        system_template="You are PatchCraft.",
        instance_template="{{ task }}",
    )
    res = agent.run("Fix greet() cleanly")

    assert res["exit_status"] == "Submitted"
    assert "def greet():" in (tmp_path / "app.py").read_text(encoding="utf-8")
    blocked_events = [e for e in sink.events if e.payload.get("submission_blocked") is True]
    assert len(blocked_events) == 1
    assert "syntax error" in blocked_events[0].payload["issues"][0].lower()


def test_submission_guard_flags_disallowed_test_file_modification(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@patchcraft.dev"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft"], cwd=str(tmp_path), check=True)
    (tmp_path / "test_service.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    (tmp_path / "test_service.py").write_text("def test_ok():\n    assert 1 == 1\n", encoding="utf-8")
    verdict = SubmissionGuard(tmp_path, SubmissionGuardConfig(enabled=True, disallow_test_edits=True)).validate()
    assert verdict.allowed is False
    assert any("test_service.py" in issue for issue in verdict.issues)
