from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from minisweagent.models.test_models import DeterministicModel, make_output
from patchcraft import (
    CommandType,
    LocalFileCheckpointStore,
    LocalWorkspaceEnvironment,
    PatchCraftAgent,
    PatchCraftRedisWorker,
    PolicyConfig,
    StructuredFileEditor,
    TaskCommand,
)
from patchcraft.policy import ApprovalRequired


def test_structured_editor_create_file_overwrite_guard_syntax_diags_and_rollback(tmp_path: Path) -> None:
    editor = StructuredFileEditor(tmp_path)

    # 1. Create nested Python file -> succeeds with zero diagnostics
    res1 = editor.create_file("pkg/retry.py", "def should_retry(code: int) -> bool:\n    return code == 429\n")
    assert res1.ok is True
    assert res1.backup_id is not None
    assert res1.diagnostics == []
    assert (tmp_path / "pkg" / "retry.py").is_file()

    # 2. Accidental overwrite refused unless overwrite=True
    refused = editor.create_file("pkg/retry.py", "BROKEN = 1\n", overwrite=False)
    assert refused.ok is False
    assert "already exists" in refused.message

    # 3. Overwrite with syntax error fires diagnostics immediately -> rollback restores clean original
    bad = editor.create_file("pkg/retry.py", "def broken(:\n    pass\n", overwrite=True)
    assert bad.ok is True
    assert len(bad.diagnostics) == 1
    assert "[DIAGNOSTIC WARNINGS]" in bad.message
    assert bad.backup_id is not None
    rb_over = editor.rollback(bad.backup_id)
    assert rb_over.ok is True
    assert "def should_retry" in (tmp_path / "pkg" / "retry.py").read_text(encoding="utf-8")

    # 4. Rollback of newly created file cleanly removes it
    rb_new = editor.rollback(res1.backup_id)
    assert rb_new.ok is True
    assert not (tmp_path / "pkg" / "retry.py").exists()

    # 5. Path escape strictly denied
    with pytest.raises(PermissionError):
        editor.create_file("../escape.py", "x = 1\n")


def test_agent_create_file_enforces_policy_guard_and_hitl_approval(tmp_path: Path) -> None:
    class _DummyModel:
        def query(self, messages):  # pragma: no cover
            raise NotImplementedError

        def format_message(self, **kwargs):
            return kwargs

        def format_observation_messages(self, message, outputs, template_vars=None):
            return [{"role": "user", "content": o["output"], "output": o["output"], "returncode": o["returncode"]} for o in outputs]

        def get_template_vars(self):
            return {}

    agent = PatchCraftAgent(
        model=_DummyModel(),
        env=LocalWorkspaceEnvironment(cwd=str(tmp_path)),
        workspace_root_for_editor=str(tmp_path),
        policy=PolicyConfig(deny_patterns=[r"\.env"], protected_paths=["application-prod.yml"]),
        step_limit=5,
        system_template="sys",
        instance_template="{{task}}",
    )

    # 1. Native `create_file` works cleanly for normal files
    r_ok = agent.execute_actions(
        {
            "extra": {
                "actions": [
                    {
                        "tool_name": "create_file",
                        "arguments": json.dumps({"path": "helpers/math_extra.py", "content": "def sq(x: int) -> int:\n    return x * x\n"}),
                    }
                ]
            }
        }
    )
    assert r_ok[0]["returncode"] == 0
    assert (tmp_path / "helpers" / "math_extra.py").is_file()

    # 2. Creating denied `.env` file blocked with 126
    r_deny = agent.execute_actions(
        {
            "extra": {
                "actions": [
                    {
                        "tool_name": "create_file",
                        "arguments": {"path": ".env", "content": "SECRET=1"},
                    }
                ]
            }
        }
    )
    assert r_deny[0]["returncode"] == 126
    assert "POLICY DENIED" in r_deny[0]["output"]
    assert not (tmp_path / ".env").exists()

    # 3. Creating protected `application-prod.yml` raises HITL ApprovalRequired!
    with pytest.raises(ApprovalRequired):
        agent.execute_actions(
            {
                "extra": {
                    "actions": [
                        {
                            "tool_name": "create_file",
                            "arguments": {"path": "application-prod.yml", "content": "server:\n  port: 8080\n"},
                        }
                    ]
                }
            }
        )
    assert not (tmp_path / "application-prod.yml").exists()


def test_redis_worker_wires_fast_model_factory_into_subagent_and_router(tmp_path: Path) -> None:
    class _FakeRedis:
        def __init__(self) -> None:
            self.streams: dict[str, list[tuple[str, dict[str, Any]]]] = {}

        def xadd(self, name: str, fields: dict[str, Any], maxlen: int | None = None, approximate: bool = True) -> str:
            self.streams.setdefault(name, []).append(("1-0", dict(fields)))
            return "1-0"

    primary_model = DeterministicModel(
        outputs=[
            make_output("Delegate subagent", [{"command": 'patchcraft-explore "check repo"'}], cost=0.05),
            make_output("Submit", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nDone"}], cost=0.05),
        ],
        cost_per_call=0.05,
    )
    fast_model = DeterministicModel(
        outputs=[
            make_output("Subagent done", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nFound files"}], cost=0.005),
        ],
        cost_per_call=0.005,
    )

    worker = PatchCraftRedisWorker(
        redis_client=_FakeRedis(),
        checkpoint_store=LocalFileCheckpointStore(tmp_path / "ckpts"),
        model_factory=lambda _cmd: primary_model,
        fast_model_factory=lambda _cmd: fast_model,
        env_factory=lambda _cmd: LocalWorkspaceEnvironment(cwd=str(tmp_path)),
    )
    cmd = TaskCommand(
        command_type=CommandType.START,
        task_id="task_dual_worker_1",
        tenant_id="tenant_w",
        problem_statement="Explore and submit",
    )
    result = worker.handle_command(cmd)
    assert result["exit_status"] == "Submitted"
    # Fast model handled the subagent call while primary handled main loop!
    assert fast_model.current_index == 0
    assert primary_model.current_index == 1
