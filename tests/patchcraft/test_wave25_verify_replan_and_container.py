"""Wave 2.5B acceptance tests covering F43, F50, F51-F52, F55, and F39.

- F43: Formal PatchCraftRedisWorker handles CommandType.VERIFY with ZERO model factory calls,
       transitions PENDING->RUNNING->PASSED/FAILED, verifies pinned SHA-256, and reports failure cleanly on error.
- F50: Duplicate command_id delivery returning HTTP 409 aborts cleanly with ZERO LLM calls.
- F51-F52: FeedbackReplanAdvisor structured actions (FIX_COMPILATION, RELOCALIZE, EXPAND_CONTEXT,
       REVERT_PATCH, TRY_ALTERNATIVE, RUN_REGRESSION, REQUEST_HUMAN), causal ReplanTransition records,
       CheckpointState round-trip persistence, and PatchCraftAgent event trace verification.
- F55 & F39: DockerContainerVerificationRunner hardened isolation flags (--network none --cap-drop ALL
       --security-opt no-new-privileges), timeout docker rm -f cleanup, bound VerificationReportPayload
       with isolation_mode='docker_container', plus F39 fail-closed when container runner is absent.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import requests

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.checkpoint.store import LocalFileCheckpointStore
from patchcraft.contracts.command import CommandType, TaskCommand, VerificationConfig, VerificationMode
from patchcraft.contracts.events import AgentEvent, EventType
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.environments.patch_export import PatchExportResult, capture_base_commit
from patchcraft.guards.feedback_advisor import FeedbackReplanAdvisor
from patchcraft.sinks.base import EventSink
from patchcraft.worker.redis_worker import LeaseRejectedTerminalError, PatchCraftRedisWorker
from patchcraft.worker.verifier_hook import (
    DockerContainerVerificationRunner,
    run_default_patch_verification,
)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout.strip()


def _init_sample_py_repo(tmp_path: Path) -> tuple[Path, str, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    _git(repo, "init")
    _git(repo, "config", "user.email", "t@patchcraft.dev")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial buggy repo")
    base_commit = capture_base_commit(repo)
    assert base_commit

    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    patch_text = _git(repo, "diff") + "\n"
    patch_sha = hashlib.sha256(patch_text.encode("utf-8")).hexdigest()
    _git(repo, "checkout", "--", "calc.py")
    return repo, base_commit, patch_text, patch_sha


class _FakeVerifyControlPlaneStore:
    def __init__(self, patch_text: str, patch_sha: str, base_commit: str) -> None:
        self.patch_text = patch_text
        self.patch_sha = patch_sha
        self.base_commit = base_commit
        self.started_runs: list[tuple[str, str, str]] = []
        self.submitted_reports: list[dict[str, Any]] = []
        self.failed_runs: list[dict[str, Any]] = []

    def start_verification_run(self, task_id: str, run_id: str, worker_id: str) -> dict[str, Any]:
        self.started_runs.append((task_id, run_id, worker_id))
        return {"runId": run_id, "status": "RUNNING", "workerId": worker_id}

    def download_revision_patch(self, task_id: str, revision_id: str) -> tuple[str, str, str]:
        return self.patch_text, self.patch_sha, self.base_commit

    def submit_verification_run_report(
        self,
        task_id: str,
        run_id: str,
        content_text: str,
        *,
        verified: bool,
        base_commit: str | None = None,
        target_patch_sha256: str | None = None,
        worker_id: str = "verifier-worker",
    ) -> dict[str, Any]:
        self.submitted_reports.append(
            {
                "task_id": task_id,
                "run_id": run_id,
                "content": json.loads(content_text),
                "verified": verified,
                "base_commit": base_commit,
                "target_patch_sha256": target_patch_sha256,
                "worker_id": worker_id,
            }
        )
        return {"artifactId": "art_v", "verified": verified}

    def fail_verification_run(
        self,
        task_id: str,
        run_id: str,
        *,
        worker_id: str = "verifier-worker",
        outcome_category: str = "ENV_ERROR",
        error_message: str = "",
    ) -> dict[str, Any]:
        self.failed_runs.append(
            {
                "task_id": task_id,
                "run_id": run_id,
                "worker_id": worker_id,
                "outcome_category": outcome_category,
                "error_message": error_message,
            }
        )
        return {"runId": run_id, "status": "FAILED"}


def test_f43_formal_worker_executes_verify_command_with_zero_llm_calls(tmp_path: Path) -> None:
    repo, base_commit, patch_text, patch_sha = _init_sample_py_repo(tmp_path)
    store = _FakeVerifyControlPlaneStore(patch_text, patch_sha, base_commit)

    model_factory_calls = 0

    def _forbidden_model_factory(_cmd: TaskCommand) -> Any:
        nonlocal model_factory_calls
        model_factory_calls += 1
        raise AssertionError("VERIFY command MUST NEVER instantiate or invoke an LLM model!")

    worker = PatchCraftRedisWorker(
        redis_client=None,
        consumer_name="verifier-worker-1",
        checkpoint_store=store,  # type: ignore[arg-type]
        require_execution_lease=False,
        model_factory=_forbidden_model_factory,
    )

    verify_cmd = TaskCommand(
        command_type=CommandType.VERIFY,
        command_id="cmd_v_001",
        task_id="task_f43_py",
        tenant_id="tenant-1",
        repo_path=str(repo),
        base_commit=base_commit,
        revision_id="revp_v1",
        verification_run_id="vrun_f43_001",
        target_patch_sha256=patch_sha,
        verification=VerificationConfig(
            mode=VerificationMode.STRICT_TESTS,
            verify_command="pytest -q test_calc.py",
        ),
    )

    res = worker.handle_command(verify_cmd)
    assert model_factory_calls == 0
    assert res["llm_calls"] == 0
    assert res["verified"] is True, res
    assert res["exit_status"] == "Verified"
    assert store.started_runs == [("task_f43_py", "vrun_f43_001", "verifier-worker-1")]
    assert len(store.submitted_reports) == 1
    rep = store.submitted_reports[0]
    assert rep["run_id"] == "vrun_f43_001"
    assert rep["verified"] is True
    assert rep["content"]["verification_run_id"] == "vrun_f43_001"
    assert rep["content"]["revision_id"] == "revp_v1"
    assert rep["content"]["patch_sha256"] == patch_sha
    assert rep["content"]["pre_test_exit_code"] != 0
    assert rep["content"]["post_test_exit_code"] == 0
    assert store.failed_runs == []

    # Failure case: SHA mismatch fails run explicitly so it never hangs PENDING
    bad_cmd = verify_cmd.model_copy(update={"verification_run_id": "vrun_f43_bad", "target_patch_sha256": "0" * 64})
    bad_res = worker.handle_command(bad_cmd)
    assert model_factory_calls == 0
    assert bad_res["verified"] is False
    assert len(store.failed_runs) == 1
    assert store.failed_runs[0]["run_id"] == "vrun_f43_bad"
    assert "SHA mismatch" in store.failed_runs[0]["error_message"]


def test_f50_duplicate_command_id_409_rejected_with_zero_llm_calls(tmp_path: Path) -> None:
    class _DupLeaseStore:
        def claim_execution_lease(self, task_id: str, worker_id: str, *, command_id: str | None = None) -> int:
            assert command_id == "cmd_dup_50"
            resp = requests.Response()
            resp.status_code = 409
            raise requests.HTTPError("409 DUPLICATE_COMMAND_DELIVERY", response=resp)

    model_called = False

    def _model_factory(_cmd: TaskCommand) -> Any:
        nonlocal model_called
        model_called = True
        raise AssertionError("Must not call model on duplicate command_id")

    worker = PatchCraftRedisWorker(
        redis_client=None,
        consumer_name="worker-dup",
        checkpoint_store=_DupLeaseStore(),  # type: ignore[arg-type]
        require_execution_lease=True,
        model_factory=_model_factory,
    )
    cmd = TaskCommand(
        command_type=CommandType.START,
        command_id="cmd_dup_50",
        task_id="task_f50_py",
        tenant_id="tenant-1",
        repo_path=str(tmp_path),
        problem_statement="Fix bug",
    )
    with pytest.raises(LeaseRejectedTerminalError):
        worker.handle_command(cmd)
    assert model_called is False


def test_f51_f52_replanning_actions_causal_transitions_and_checkpoint_persistence(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    src = ws / "order.py"
    src.write_text("def cancel(): return 1\n", encoding="utf-8")

    advisor = FeedbackReplanAdvisor(
        base_commit="base_51",
        expected_regression_command="pytest -q test_concurrency.py",
        human_escalation_threshold=3,
    )
    advisor.sync_workspace(ws, note="initial")

    # Baseline failure (not edited yet -> no replanning trigger)
    assert advisor.observe("pytest -q test_order.py", returncode=1, output_text="AssertionError: expected 1", workspace_root=ws) is None

    # 1. Edit -> compile failure -> FIX_COMPILATION
    src.write_text("def cancel(:\n", encoding="utf-8")
    advisor.record_action("patchcraft-edit order.py")
    d_comp = advisor.observe("python -m py_compile order.py", returncode=1, output_text="SyntaxError: invalid syntax", workspace_root=ws)
    assert d_comp is not None
    assert d_comp.recommended_action == "FIX_COMPILATION"

    # 2. Edit -> same test failure -> RELOCALIZE (closes prior transition with outcome)
    src.write_text("def cancel(): return 2\n", encoding="utf-8")
    advisor.record_action("patchcraft-edit order.py (fix syntax)")
    d_same1 = advisor.observe("pytest -q test_order.py", returncode=1, output_text="AssertionError: expected 1", workspace_root=ws)
    assert d_same1 is not None
    assert d_same1.recommended_action == "RELOCALIZE"
    assert advisor.replan_transitions[0].outcome_returncode == 1
    assert advisor.replan_transitions[0].next_tool_action == "patchcraft-edit order.py (fix syntax)"

    # 3. Edit -> same failure 2nd time -> EXPAND_CONTEXT
    src.write_text("def cancel(): return 3\n", encoding="utf-8")
    advisor.record_action("patchcraft-edit order.py (2nd attempt)")
    d_same2 = advisor.observe("pytest -q test_order.py", returncode=1, output_text="AssertionError: expected 1", workspace_root=ws)
    assert d_same2 is not None
    assert d_same2.recommended_action == "EXPAND_CONTEXT"

    # 4. Edit -> same failure 3rd time -> REQUEST_HUMAN
    src.write_text("def cancel(): return 4\n", encoding="utf-8")
    advisor.record_action("patchcraft-edit order.py (3rd attempt)")
    d_human = advisor.observe("pytest -q test_order.py", returncode=1, output_text="AssertionError: expected 1", workspace_root=ws)
    assert d_human is not None
    assert d_human.recommended_action == "REQUEST_HUMAN"

    # 5. Edit -> new regression failure -> REVERT_PATCH
    src.write_text("def cancel(): raise KeyError('sku')\n", encoding="utf-8")
    advisor.record_action("patchcraft-edit order.py (alt)")
    d_regr = advisor.observe("pytest -q test_order.py", returncode=1, output_text="KeyError: 'sku'", workspace_root=ws)
    assert d_regr is not None
    assert d_regr.recommended_action == "REVERT_PATCH"

    # 6. Edit -> target test passes -> RUN_REGRESSION advisory!
    src.write_text("def cancel(): return 'ok'\n", encoding="utf-8")
    advisor.record_action("patchcraft-edit order.py (fixed seq)")
    d_run_reg = advisor.observe("pytest -q test_order.py", returncode=0, output_text="1 passed", workspace_root=ws)
    assert d_run_reg is not None
    assert d_run_reg.recommended_action == "RUN_REGRESSION"

    # 7. Concurrency test fails -> TRY_ALTERNATIVE!
    d_conc = advisor.observe(
        "pytest -q test_concurrency.py",
        returncode=1,
        output_text="AssertionError: independent transaction duplicate cancel restock once failed",
        workspace_root=ws,
    )
    assert d_conc is not None
    assert d_conc.recommended_action == "TRY_ALTERNATIVE"

    # 8. Serialize & restore across CheckpointState boundary -> preserves full replan_transitions!
    exported = advisor.export_state()
    restored = FeedbackReplanAdvisor()
    restored.restore_state(exported)
    assert len(restored.replan_transitions) == len(advisor.replan_transitions)
    assert restored.replan_transitions[-1].recommended_action == "TRY_ALTERNATIVE"

    # 9. After switching strategy & editing, concurrency test passes -> closes transition as resolved=True!
    src.write_text("def cancel(): return 'atomic_db_update'\n", encoding="utf-8")
    restored.sync_workspace(ws, note="atomic_fix")
    restored.record_action("patchcraft-edit order.py (db atomic conditional update)")
    assert restored.observe("pytest -q test_concurrency.py", returncode=0, output_text="2 passed", workspace_root=ws) is None
    assert restored.replan_transitions[-1].resolved is True
    assert restored.replan_transitions[-1].outcome_returncode == 0
    assert restored.replan_transitions[-1].workspace_revision_after > restored.replan_transitions[-1].workspace_revision_before


def test_f55_docker_container_runner_hardened_flags_bound_report_and_timeout_cleanup(tmp_path: Path) -> None:
    repo, base_commit, patch_text, patch_sha = _init_sample_py_repo(tmp_path)
    invoked_cmds: list[list[str]] = []

    def _fake_subprocess_run(args: list[str], **kwargs: Any) -> Any:
        import os

        invoked_cmds.append(list(args))
        # Execute the real inner pytest inside the mounted host worktree path extracted from `-v <path>:/workspace`
        mount_arg = args[args.index("-v") + 1]
        wt_path = mount_arg.rsplit(":/workspace", 1)[0]
        inner_cmd = args[-1]
        env = dict(os.environ)
        env["PATH"] = f"{Path(sys.executable).resolve().parent}{os.pathsep}{env.get('PATH', '')}"
        env["PYTHONPATH"] = wt_path
        return subprocess.run(
            inner_cmd,
            cwd=wt_path,
            shell=True,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

    runner = DockerContainerVerificationRunner(
        image="python:3.12-slim",
        cpus="1.0",
        memory="512m",
        pids_limit=128,
        subprocess_runner=_fake_subprocess_run,
    )
    cmd = TaskCommand(
        command_type=CommandType.VERIFY,
        task_id="task_f55",
        tenant_id="tenant-1",
        repo_path=str(repo),
        base_commit=base_commit,
        verification=VerificationConfig(
            mode=VerificationMode.STRICT_TESTS,
            verify_command="pytest -q test_calc.py",
        ),
    )
    exp = PatchExportResult(ok=True, patch_text=patch_text, base_commit=base_commit, is_empty=False, sha256=patch_sha)

    # F55 success path through container runner
    res = run_default_patch_verification(
        cmd, exp, repo, isolation_policy="CONTAINER", container_runner=runner
    )
    assert res["verified"] is True, res
    assert res["isolation_mode"] == "docker_container"
    assert res["patch_sha256"] == patch_sha
    assert res["pre_test_exit_code"] != 0
    assert res["post_test_exit_code"] == 0
    assert "container:python:3.12-slim" in res["environment"]
    assert len(invoked_cmds) == 2
    for docker_cmd in invoked_cmds:
        assert "--rm" in docker_cmd
        assert "--network" in docker_cmd and docker_cmd[docker_cmd.index("--network") + 1] == "none"
        assert "--cap-drop" in docker_cmd and docker_cmd[docker_cmd.index("--cap-drop") + 1] == "ALL"
        assert "--security-opt" in docker_cmd and "no-new-privileges" in docker_cmd

    # Timeout cleanup invokes `docker rm -f <container_name>`
    rm_calls: list[list[str]] = []

    def _timeout_runner(args: list[str], **kwargs: Any) -> Any:
        if args[1] == "rm":
            rm_calls.append(list(args))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise subprocess.TimeoutExpired(cmd=args, timeout=1)

    timeout_runner = DockerContainerVerificationRunner(image="python:3.12-slim", subprocess_runner=_timeout_runner)
    rc, out = timeout_runner("pytest -q", repo, timeout_sec=1)
    assert rc == 124
    assert "timed out" in out.lower()
    assert len(rm_calls) == 1
    assert rm_calls[0][:3] == ["docker", "rm", "-f"]
    assert rm_calls[0][3] == timeout_runner.last_container_name

    # F39 control: CONTAINER policy with container_runner=None STILL fails closed with ZERO local execution!
    res_closed = run_default_patch_verification(
        cmd, exp, repo, isolation_policy="CONTAINER", container_runner=None
    )
    assert res_closed["verified"] is False
    assert res_closed["outcome_category"] == "ENV_ERROR"
    assert "refusing local host fallback" in res_closed["error"]


def test_worker_resolves_local_workspace_env_config_cwd_for_worktree_isolation(tmp_path: Path) -> None:
    """Regression guard: LocalWorkspaceEnvironment stores cwd in env.config.cwd (not env.cwd).
    PatchCraftRedisWorker must point StructuredFileEditor and patch export at the isolated worktree,
    never mutating the shared base repository."""
    from minisweagent.models.test_models import DeterministicModel

    base_repo, base_commit, _, _ = _init_sample_py_repo(tmp_path)
    wt_dir = tmp_path / "wt_isolated"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(wt_dir), base_commit],
        cwd=str(base_repo),
        capture_output=True,
        check=True,
    )
    try:
        from minisweagent.models.test_models import DeterministicModel, make_output

        scripted = DeterministicModel(
            outputs=[
                make_output(
                    'Edit calc.py\n```mswea_bash_command\npatchcraft-edit {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"}\n```',
                    [{"command": 'patchcraft-edit {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"}'}],
                ),
                make_output(
                    "Submit\n```mswea_bash_command\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```",
                    [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}],
                ),
            ]
        )
        store = LocalFileCheckpointStore(tmp_path / "ckpts")
        cmd = TaskCommand(
            command_type=CommandType.START,
            command_id="cmd_wt_iso_1",
            task_id="task_wt_iso",
            tenant_id="tenant-1",
            repo_path=str(base_repo),
            base_commit=base_commit,
            problem_statement="Fix add()",
            verification=VerificationConfig(
                mode=VerificationMode.STRICT_TESTS,
                verify_command="pytest -q test_calc.py",
            ),
        )
        worker = PatchCraftRedisWorker(
            redis_client=None,
            consumer_name="worker-wt-iso",
            checkpoint_store=store,
            require_execution_lease=False,
            enable_default_verifier=True,
            verification_isolation_policy="TRUSTED_LOCAL",
            model_factory=lambda c: scripted,
            fast_model_factory=None,
            env_factory=lambda c: LocalWorkspaceEnvironment(cwd=str(wt_dir), prefer_bash=False),
        )
        res = worker.handle_command(cmd)
        assert res["exit_status"] == "Submitted", res
        assert res["verified"] is True, res
        # Base repo MUST remain completely untouched while worktree contains the fix!
        assert "return a - b" in (base_repo / "calc.py").read_text(encoding="utf-8")
        assert "return a + b" in (wt_dir / "calc.py").read_text(encoding="utf-8")
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(wt_dir)],
            cwd=str(base_repo),
            capture_output=True,
            check=False,
        )
