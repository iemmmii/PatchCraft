from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.guards.submission import SubmissionGuard, SubmissionGuardConfig
from patchcraft.memory import EpisodicMemoryStore
from patchcraft.sinks.base import InMemoryEventSink


class _ScriptedSubmitModel:
    context_window = 64_000

    def __init__(self, actions: list[str]) -> None:
        self._actions = list(actions)
        self._idx = 0

    def query(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        cmd = self._actions[min(self._idx, len(self._actions) - 1)]
        self._idx += 1
        return {
            "role": "assistant",
            "content": f"```bash\n{cmd}\n```",
            "extra": {"actions": [{"command": cmd}], "cost": 0.0},
        }

    def format_message(self, **kwargs: Any) -> dict[str, Any]:
        return dict(kwargs)

    def format_observation_messages(
        self,
        message: dict[str, Any],
        outputs: list[dict[str, Any]],
        template_vars: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return [{"role": "user", "content": "\n".join(str(o.get("output", "")) for o in outputs)}]

    def get_template_vars(self) -> dict[str, Any]:
        return {"model_name": "scripted"}

    def serialize(self) -> dict[str, Any]:
        return {"model_name": "scripted"}


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True)
    (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_app.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)


def test_submission_guard_zero_retries_fails_hard_and_skips_memory(tmp_path: Path) -> None:
    repo = tmp_path / "repo_zero"
    _init_git_repo(repo)
    (repo / "tests" / "test_app.py").write_text("def test_ok():\n    assert 1 == 1\n", encoding="utf-8")

    sink = InMemoryEventSink()
    mem = EpisodicMemoryStore(tmp_path / "mem.jsonl")
    agent = PatchCraftAgent(
        model=_ScriptedSubmitModel(["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]),
        env=LocalWorkspaceEnvironment(cwd=str(repo)),
        event_sink=sink,
        memory_store=mem,
        enable_episodic_memory=True,
        workspace_root_for_editor=str(repo),
        max_submission_retries=0,
        submission_guard=SubmissionGuardConfig(enabled=True, disallow_test_edits=True),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent.run("Fix app without touching tests")
    assert res["exit_status"] == "SubmissionGuardFailed"
    assert any(e.event_type.value == "TASK_FAILED" for e in sink.events)
    assert not any(e.event_type.value == "TASK_FINISHED" for e in sink.events)
    assert len(mem.load_all()) == 0


def test_submission_guard_exhausted_retries_never_silently_passes(tmp_path: Path) -> None:
    repo = tmp_path / "repo_exhaust"
    _init_git_repo(repo)
    # Introduce broken Python syntax
    (repo / "app.py").write_text("def add(a, b:\n    return a + b\n", encoding="utf-8")

    sink = InMemoryEventSink()
    agent = PatchCraftAgent(
        model=_ScriptedSubmitModel(["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"] * 5),
        env=LocalWorkspaceEnvironment(cwd=str(repo)),
        event_sink=sink,
        workspace_root_for_editor=str(repo),
        max_submission_retries=2,
        submission_guard=SubmissionGuardConfig(enabled=True, check_python_syntax=True),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent.run("Submit broken syntax repeatedly")
    assert res["exit_status"] == "SubmissionGuardFailed"
    assert agent._submission_rejections == 2
    assert any(e.event_type.value == "TASK_FAILED" for e in sink.events)
    assert not any(e.event_type.value == "TASK_FINISHED" for e in sink.events)


def test_submission_guard_final_attempt_fix_succeeds(tmp_path: Path) -> None:
    repo = tmp_path / "repo_recover"
    _init_git_repo(repo)
    (repo / "app.py").write_text("def add(a, b:\n    return a + b\n", encoding="utf-8")

    sink = InMemoryEventSink()
    fix_cmd = 'patchcraft-edit {"path": "app.py", "old_str": "def add(a, b:", "new_str": "def add(a, b):"}'
    agent = PatchCraftAgent(
        model=_ScriptedSubmitModel(
            [
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",  # rejection 1
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",  # rejection 2
                fix_cmd,
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",  # attempt 3 passes!
            ]
        ),
        env=LocalWorkspaceEnvironment(cwd=str(repo)),
        event_sink=sink,
        workspace_root_for_editor=str(repo),
        max_submission_retries=2,
        submission_guard=SubmissionGuardConfig(enabled=True, check_python_syntax=True),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent.run("Fix before final submission")
    assert res["exit_status"] == "Submitted"
    assert any(e.event_type.value == "TASK_FINISHED" for e in sink.events)


def test_submission_guard_exception_and_missing_workspace_fail_explicitly(tmp_path: Path) -> None:
    repo = tmp_path / "repo_exc"
    _init_git_repo(repo)

    class _ExplodingGuard(SubmissionGuard):
        def validate(self) -> Any:
            raise RuntimeError("git status crashed")

    sink_exc = InMemoryEventSink()
    agent_exc = PatchCraftAgent(
        model=_ScriptedSubmitModel(["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]),
        env=LocalWorkspaceEnvironment(cwd=str(repo)),
        event_sink=sink_exc,
        workspace_root_for_editor=str(repo),
        submission_guard=SubmissionGuardConfig(enabled=True),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    agent_exc.submission_guard = _ExplodingGuard(repo, SubmissionGuardConfig(enabled=True))
    res_exc = agent_exc.run("Trigger exploding guard")
    assert res_exc["exit_status"] == "SubmissionGuardFailed"
    assert any(e.event_type.value == "TASK_FAILED" for e in sink_exc.events)

    # Enabled guard with non-existent workspace must fail explicitly instead of silently passing
    missing_dir = tmp_path / "does_not_exist_workspace"
    sink_missing = InMemoryEventSink()
    agent_missing = PatchCraftAgent(
        model=_ScriptedSubmitModel(["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]),
        env=LocalWorkspaceEnvironment(cwd=str(repo)),
        event_sink=sink_missing,
        workspace_root_for_editor=str(missing_dir),
        submission_guard=SubmissionGuardConfig(enabled=True),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res_missing = agent_missing.run("Missing workspace")
    assert res_missing["exit_status"] == "SubmissionGuardFailed"
    assert any(e.event_type.value == "TASK_FAILED" for e in sink_missing.events)


def test_doom_loop_circuit_breaker_blocks_third_identical_command(tmp_path: Path) -> None:
    repo = tmp_path / "repo_doom_cb"
    _init_git_repo(repo)

    sink = InMemoryEventSink()
    agent = PatchCraftAgent(
        model=_ScriptedSubmitModel(
            [
                "python -c \"print('probe')\"",
                "python -c \"print('probe')\"",
                "python -c \"print('probe')\"",  # 3rd identical command -> circuit broken!
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        ),
        env=LocalWorkspaceEnvironment(cwd=str(repo)),
        event_sink=sink,
        workspace_root_for_editor=str(repo),
        enable_doom_loop_detection=True,
        submission_guard=SubmissionGuardConfig(enabled=False),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent.run("Break out of identical loop")
    assert res["exit_status"] == "Submitted"
    assert any(
        e.event_type.value == "DOOM_LOOP_DETECTED" and e.payload.get("circuit_broken") is True
        for e in sink.events
    )
    all_obs = "\n".join(str(m.get("content", "")) for m in agent.messages)
    assert "CIRCUIT BREAKER" in all_obs


def test_doom_loop_circuit_breaker_blocks_near_duplicate_incremental_probes(tmp_path: Path) -> None:
    repo = tmp_path / "repo_near_dup"
    _init_git_repo(repo)

    sink = InMemoryEventSink()
    agent = PatchCraftAgent(
        model=_ScriptedSubmitModel(
            [
                "python -c \"import app; print(app.add(1, 2)); print(app.add(2, 3))\"",
                "python -c \"import app; print(app.add(1, 2)); print(app.add(2, 3)); print(app.add(3, 4))\"",
                "python -c \"import app; print(app.add(1, 2)); print(app.add(2, 3)); print(app.add(3, 4)); print(app.add(4, 5))\"",
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        ),
        env=LocalWorkspaceEnvironment(cwd=str(repo)),
        event_sink=sink,
        workspace_root_for_editor=str(repo),
        enable_doom_loop_detection=True,
        submission_guard=SubmissionGuardConfig(enabled=False),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent.run("Break out of incremental near-duplicate probe loop")
    assert res["exit_status"] == "Submitted"
    assert any(
        e.event_type.value == "DOOM_LOOP_DETECTED"
        and e.payload.get("trigger_type") == "NEAR_DUPLICATE_COMMAND_CIRCUIT_BREAKER"
        and e.payload.get("circuit_broken") is True
        for e in sink.events
    )


def test_doom_loop_streak_resets_after_structured_edit(tmp_path: Path) -> None:
    repo = tmp_path / "repo_streak_reset"
    _init_git_repo(repo)

    py = f'"{sys.executable}"'
    sink = InMemoryEventSink()
    agent = PatchCraftAgent(
        model=_ScriptedSubmitModel(
            [
                f'{py} -c "import app; print(app.add(1, 2))"',
                'patchcraft-edit {"path": "app.py", "old_str": "return a + b", "new_str": "return a + b + 0"}',
                f'{py} -c "import app; print(app.add(1, 2))"',
                'patchcraft-edit {"path": "app.py", "old_str": "return a + b + 0", "new_str": "return a + b"}',
                f'{py} -c "import app; print(app.add(1, 2))"',
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        ),
        env=LocalWorkspaceEnvironment(cwd=str(repo), env={"PYTHONPATH": str(repo)}),
        event_sink=sink,
        workspace_root_for_editor=str(repo),
        enable_doom_loop_detection=True,
        submission_guard=SubmissionGuardConfig(enabled=False),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent.run("Interleaved edit and re-test must never falsely trip circuit breaker")
    assert res["exit_status"] == "Submitted"
    assert not any(e.event_type.value == "DOOM_LOOP_DETECTED" for e in sink.events)
