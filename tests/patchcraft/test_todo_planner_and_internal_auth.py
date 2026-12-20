from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from minisweagent.models.test_models import DeterministicModel, make_output
from patchcraft import (
    ApprovalDecision,
    EventType,
    HttpCheckpointStore,
    InMemoryEventSink,
    LocalFileCheckpointStore,
    LocalWorkspaceEnvironment,
    PatchCraftAgent,
    PolicyConfig,
    TodoStatus,
)


def test_patchcraft_todo_planner_emits_progress_and_survives_hitl_checkpoint_resume(tmp_path: Path) -> None:
    sink = InMemoryEventSink()
    store = LocalFileCheckpointStore(tmp_path / "ckpts")
    env = LocalWorkspaceEnvironment(cwd=str(tmp_path))
    policy = PolicyConfig(require_approval_patterns=[r"git\s+push"])

    plan = [
        {"id": "1", "content": "Inspect failing module", "status": "done"},
        {"id": "2", "content": "Push fix branch", "status": "in_progress"},
    ]

    model1 = DeterministicModel(
        outputs=[
            make_output(
                "Create persistent execution plan.",
                [{"command": "patchcraft-todo set " + json.dumps(plan)}],
            ),
            make_output(
                "Attempt high-risk git push (triggers HITL pause).",
                [{"command": "git push origin fix/todo"}],
            ),
        ]
    )
    worker1 = PatchCraftAgent(
        model=model1,
        env=env,
        event_sink=sink,
        checkpoint_store=store,
        task_id="task-todo-resume",
        policy=policy,
        cost_limit=10.0,
        enable_repo_map=False,
        system_template="You are PatchCraft.",
        instance_template="{{ task }}",
    )
    res1 = worker1.run("Fix issue with tracked todo plan")
    assert res1["exit_status"] == "WaitingApproval"
    assert len(worker1.todo_items) == 2

    # Resume on brand-new stateless Worker 2 -> todo_items restored cleanly from CheckpointState JSON!
    model2 = DeterministicModel(
        outputs=[
            make_output("Verify restored plan.", [{"command": "patchcraft-todo list"}]),
            make_output("Mark step 2 done.", [{"command": "patchcraft-todo update 2 done"}]),
            make_output("Submit.", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nDone"}]),
        ]
    )
    worker2 = PatchCraftAgent(
        model=model2,
        env=env,
        event_sink=sink,
        checkpoint_store=store,
        task_id="task-todo-resume",
        policy=policy,
        cost_limit=10.0,
        enable_repo_map=False,
        system_template="You are PatchCraft.",
        instance_template="{{ task }}",
    )
    res2 = worker2.resume_from_checkpoint(
        res1["checkpoint_id"],
        approval_decision=ApprovalDecision(
            approval_id=res1["approval_id"],
            approved=True,
            modified_command="echo safe-push-ok",
            reviewer_id="lead",
        ),
    )
    assert res2["exit_status"] == "Submitted"
    assert [t.status for t in worker2.todo_items] == [TodoStatus.DONE, TodoStatus.DONE]

    metric_events = [e for e in sink.events if e.event_type == EventType.METRIC_UPDATE]
    assert len(metric_events) == 2
    assert metric_events[0].payload["completed_todos"] == 1
    assert metric_events[1].payload["completed_todos"] == 2


def test_http_checkpoint_store_attaches_internal_token_header(monkeypatch: Any) -> None:
    captured_headers: dict[str, str] = {}

    class _FakeResp:
        status_code = 200
        text = '{"checkpoint_ids": ["ckpt_1"]}'

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"checkpoint_ids": ["ckpt_1"]}

    class _FakeSession:
        def get(self, url: str, *, headers: dict[str, str], timeout: int) -> _FakeResp:
            captured_headers.update(headers)
            return _FakeResp()

    monkeypatch.setenv("PATCHCRAFT_INTERNAL_TOKEN", "prod-secret-token")
    store = HttpCheckpointStore("http://craft-runtime:8080", session=_FakeSession())
    assert store.list_checkpoints("task-1") == ["ckpt_1"]
    assert captured_headers["X-Craft-Internal-Token"] == "prod-secret-token"
