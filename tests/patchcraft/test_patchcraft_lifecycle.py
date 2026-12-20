from __future__ import annotations

from pathlib import Path
from typing import Any

from minisweagent.exceptions import Submitted
from minisweagent.models.test_models import DeterministicModel, make_output

from patchcraft import (
    ApprovalDecision,
    EventType,
    PatchCraftAgent,
    InMemoryEventSink,
    LocalFileCheckpointStore,
    PolicyConfig,
    TaskStatus,
)


class FakeEnvironment:
    """In-memory fake environment for fast deterministic lifecycle tests."""

    def __init__(self, responses: dict[str, dict[str, Any]] | None = None) -> None:
        self.config: dict[str, Any] = {}
        self.executed_commands: list[str] = []
        self._responses = responses or {}

    def execute(self, action: dict, cwd: str = "") -> dict[str, Any]:
        cmd = action.get("command", "")
        self.executed_commands.append(cmd)
        if cmd.startswith("submit:"):
            submission = cmd.removeprefix("submit:")
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )
        return self._responses.get(cmd, {"output": f"ok:{cmd}", "returncode": 0, "exception_info": ""})

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return dict(kwargs)

    def serialize(self) -> dict[str, Any]:
        return {"info": {"config": {"environment_type": "FakeEnvironment"}}}


def _base_agent_kwargs(task_id: str, policy: PolicyConfig | None = None) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "system_template": "You are a coding agent.",
        "instance_template": "Task: {{ task }}",
        "context": {"context_class": "full"},
        "policy": policy or PolicyConfig(),
    }


def test_happy_path_emits_monotonic_events_and_chains_checkpoints(tmp_path: Path) -> None:
    model = DeterministicModel(
        outputs=[
            make_output("Inspect repo", [{"command": "ls -la"}], cost=0.1),
            make_output("Submit fix", [{"command": "submit:diff --git a/a.py b/a.py"}], cost=0.2),
        ]
    )
    env = FakeEnvironment()
    sink = InMemoryEventSink()
    store = LocalFileCheckpointStore(tmp_path / "ckpts")

    agent = PatchCraftAgent(
        model=model,
        env=env,
        event_sink=sink,
        checkpoint_store=store,
        **_base_agent_kwargs("task_happy"),
    )
    result = agent.run("Fix bug in a.py")

    assert result["exit_status"] == "Submitted"
    assert "diff --git" in result["submission"]
    assert env.executed_commands == ["ls -la", "submit:diff --git a/a.py b/a.py"]

    seq_ids = [e.seq_id for e in sink.events]
    assert seq_ids == list(range(1, len(seq_ids) + 1))
    event_types = [e.event_type for e in sink.events]
    assert event_types[0] == EventType.TASK_STARTED
    assert event_types[-1] == EventType.TASK_FINISHED
    assert EventType.CHECKPOINT_SAVED in event_types

    latest = store.load_latest("task_happy")
    assert latest is not None
    assert latest.status == TaskStatus.COMPLETED
    assert latest.parent_checkpoint_id is not None


def test_policy_deny_blocks_execution_without_crashing(tmp_path: Path) -> None:
    model = DeterministicModel(
        outputs=[
            make_output("Dangerous cleanup", [{"command": "rm -rf /"}], cost=0.1),
            make_output("Okay submit safely", [{"command": "submit:safe patch"}], cost=0.1),
        ]
    )
    env = FakeEnvironment()
    sink = InMemoryEventSink()
    store = LocalFileCheckpointStore(tmp_path / "ckpts")
    policy = PolicyConfig(deny_patterns=[r"rm\s+-rf\s+/"])

    agent = PatchCraftAgent(
        model=model,
        env=env,
        event_sink=sink,
        checkpoint_store=store,
        **_base_agent_kwargs("task_deny", policy=policy),
    )
    result = agent.run("Clean up temp files")

    assert result["exit_status"] == "Submitted"
    assert "rm -rf /" not in env.executed_commands
    assert env.executed_commands == ["submit:safe patch"]
    assert any(
        e.event_type == EventType.TOOL_RESULT and e.payload.get("blocked") is True
        for e in sink.events
    )


def test_hitl_suspend_and_stateless_resume_on_new_worker(tmp_path: Path) -> None:
    policy = PolicyConfig(require_approval_patterns=[r"git\s+push"])
    store = LocalFileCheckpointStore(tmp_path / "ckpts")
    sink = InMemoryEventSink()
    env = FakeEnvironment()

    # Worker 1 runs until hitting high-risk git push, then suspends cleanly
    worker1_model = DeterministicModel(
        outputs=[
            make_output("Run tests", [{"command": "pytest"}], cost=0.1),
            make_output("Push fix", [{"command": "git push origin main"}], cost=0.1),
        ]
    )
    worker1 = PatchCraftAgent(
        model=worker1_model,
        env=env,
        event_sink=sink,
        checkpoint_store=store,
        **_base_agent_kwargs("task_hitl", policy=policy),
    )
    suspend_result = worker1.run("Fix and push")

    assert suspend_result["exit_status"] == "WaitingApproval"
    ckpt_id = suspend_result["checkpoint_id"]
    approval_id = suspend_result["approval_id"]
    assert env.executed_commands == ["pytest"]  # git push MUST NOT have executed yet

    saved_ckpt = store.load("task_hitl", ckpt_id)
    assert saved_ckpt.status == TaskStatus.WAITING_APPROVAL
    assert saved_ckpt.pending_approval is not None
    assert saved_ckpt.pending_approval.command == "git push origin main"

    # Worker 2 is a brand-new stateless instance resuming with reviewer's modified command
    worker2_model = DeterministicModel(
        outputs=[
            make_output("All done", [{"command": "submit:pushed to feature branch"}], cost=0.1),
        ]
    )
    worker2 = PatchCraftAgent(
        model=worker2_model,
        env=env,
        event_sink=sink,
        checkpoint_store=store,
        **_base_agent_kwargs("task_hitl", policy=policy),
    )
    final_result = worker2.resume_from_checkpoint(
        ckpt_id,
        approval_decision=ApprovalDecision(
            approval_id=approval_id,
            approved=True,
            modified_command="git push origin fix/safe-branch",
            reviewer_id="lead_eng",
        ),
    )

    assert final_result["exit_status"] == "Submitted"
    assert env.executed_commands == [
        "pytest",
        "git push origin fix/safe-branch",
        "submit:pushed to feature branch",
    ]

    # Critical Event Sourcing invariant: seq_id across Worker 1 + Worker 2 must be strictly 1..N with zero collisions!
    seq_ids = [e.seq_id for e in sink.events]
    assert seq_ids == list(range(1, len(seq_ids) + 1))
    assert any(e.event_type == EventType.APPROVAL_REQUIRED for e in sink.events)
    assert sink.events[-1].event_type == EventType.TASK_FINISHED


def test_hitl_rejection_feeds_observation_and_allows_recovery(tmp_path: Path) -> None:
    policy = PolicyConfig(protected_paths=["application-prod.yml"])
    store = LocalFileCheckpointStore(tmp_path / "ckpts")
    env = FakeEnvironment()

    worker1 = PatchCraftAgent(
        model=DeterministicModel(
            outputs=[make_output("Edit prod", [{"command": "echo x >> application-prod.yml"}], cost=0.1)]
        ),
        env=env,
        checkpoint_store=store,
        **_base_agent_kwargs("task_reject", policy=policy),
    )
    suspend_result = worker1.run("Adjust config")
    assert suspend_result["exit_status"] == "WaitingApproval"
    assert env.executed_commands == []

    worker2 = PatchCraftAgent(
        model=DeterministicModel(
            outputs=[
                make_output("Edit dev config instead", [{"command": "echo x >> application-dev.yml"}], cost=0.1),
                make_output("Done", [{"command": "submit:updated dev config"}], cost=0.1),
            ]
        ),
        env=env,
        checkpoint_store=store,
        **_base_agent_kwargs("task_reject", policy=policy),
    )
    result = worker2.resume_from_checkpoint(
        suspend_result["checkpoint_id"],
        approval_decision=ApprovalDecision(
            approval_id=suspend_result["approval_id"],
            approved=False,
            comment="Never edit prod config directly; use application-dev.yml",
        ),
    )
    assert result["exit_status"] == "Submitted"
    assert env.executed_commands == [
        "echo x >> application-dev.yml",
        "submit:updated dev config",
    ]
