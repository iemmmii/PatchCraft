from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from patchcraft.contracts import (
    AgentEvent,
    ApprovalDecision,
    CheckpointState,
    CommandType,
    EventType,
    ExternalizedOutputRef,
    LimitsConfig,
    LlmConfig,
    PendingApproval,
    PolicyConfig,
    RunMetrics,
    TaskCommand,
    TaskStatus,
    TodoItem,
    TodoStatus,
)

CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "contracts"


def _load_validator(schema_filename: str) -> Draft202012Validator:
    schema_path = CONTRACTS_DIR / schema_filename
    assert schema_path.is_file(), f"Missing contract schema: {schema_path}"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return Draft202012Validator(schema, format_checker=FormatChecker())


def test_task_command_matches_shared_json_schema() -> None:
    validator = _load_validator("task_command.schema.json")
    cmd = TaskCommand(
        command_type=CommandType.START,
        task_id="task_001",
        tenant_id="tenant_42",
        container_id="c7f8a91b2e3d",
        problem_statement="Fix race condition in order cancel flow",
        llm_config=LlmConfig(
            base_url="http://localhost:8080/v1",
            api_key="scoped-token",
            primary_model="deepseek-chat",
            fast_model="deepseek-chat-lite",
        ),
        limits=LimitsConfig(max_steps=30, max_total_tokens=100000, max_cost_usd=2.0),
        policy=PolicyConfig(
            require_approval_patterns=["git push"],
            protected_paths=["pom.xml"],
            deny_patterns=["rm -rf /"],
        ),
    )
    validator.validate(cmd.model_dump(mode="json"))

    resume_cmd = TaskCommand(
        command_type=CommandType.RESUME,
        task_id="task_001",
        tenant_id="tenant_42",
        checkpoint_ref="ckpt_0003_abcd1234",
        approval_decision=ApprovalDecision(
            approval_id="appr_1234",
            approved=True,
            comment="LGTM",
            reviewer_id="dev_1",
        ),
    )
    validator.validate(resume_cmd.model_dump(mode="json"))

    verify_cmd = TaskCommand(
        command_type=CommandType.VERIFY,
        command_id="cmd_verify_001",
        task_id="task_001",
        tenant_id="tenant_42",
        repo_path="/workspace",
        base_commit="abc1234",
        revision_id="revp_001",
        verification_run_id="vrun_001",
        target_patch_sha256="a" * 64,
        llm_config=None,
    )
    validator.validate(verify_cmd.model_dump(mode="json"))


def test_agent_event_matches_shared_json_schema() -> None:
    validator = _load_validator("agent_event.schema.json")
    for idx, event_type in enumerate(EventType, start=1):
        event = AgentEvent(
            task_id="task_001",
            seq_id=idx,
            step_count=idx,
            event_type=event_type,
            trace_id="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            payload={"sample": True},
        )
        validator.validate(event.model_dump(mode="json"))


def test_checkpoint_state_matches_shared_json_schema() -> None:
    validator = _load_validator("checkpoint_state.schema.json")
    state = CheckpointState(
        task_id="task_001",
        checkpoint_id="ckpt_0002_deadbeef",
        parent_checkpoint_id="ckpt_0001_cafebabe",
        step_count=2,
        seq_id=9,
        status=TaskStatus.WAITING_APPROVAL,
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "fix bug"},
            {"role": "assistant", "content": "running git push"},
        ],
        todo_items=[TodoItem(id="t1", content="Add unit test", status=TodoStatus.IN_PROGRESS)],
        externalized_outputs={
            "out_1": ExternalizedOutputRef(
                ref_id="out_1",
                path_in_sandbox="/tmp/agent_outputs/step_001.log",
                total_lines=520,
                total_chars=24000,
                summary="3 failed tests in OrderServiceTest",
            )
        },
        recent_error_signatures=["AssertionError:expected 1 got 2"],
        pending_approval=PendingApproval(
            approval_id="appr_999",
            tool_name="bash",
            command="git push origin fix/order-lock",
            risk_reason="Matches require_approval_patterns: git push",
            raw_action={"command": "git push origin fix/order-lock"},
        ),
        metrics=RunMetrics(
            prompt_tokens=4200,
            completion_tokens=650,
            cached_tokens=3000,
            cost_usd=0.042,
            compaction_count=1,
            doom_loop_triggers=0,
        ),
    )
    validator.validate(state.model_dump(mode="json"))
