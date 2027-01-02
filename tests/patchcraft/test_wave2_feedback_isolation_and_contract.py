"""Wave 2.0 & 2.2 automated acceptance tests (F27, F31, F37, F38, F39, D4, W1-7):
- F31: Formal PatchCraftRedisWorker preserves `schema_version`, `outcome_category`, `baseline_reproduced`,
       and `isolation_mode` end-to-end into uploaded VERIFICATION_REPORT JSON matching `verification_report.schema.json`.
- F37: Edit (structured OR script/bash) -> passing compile (`javac` / `py_compile`) -> failing target test
       preserves edit attribution on that exact workspace revision and emits feedback decision.
- F38: Workspace content A -> B -> A rollback advances `workspace_revision` 1 -> 2 -> 3 while rev 1 and rev 3
       share identical `content_fingerprint` and rev 2 failed observations remain intact.
- F27: FeedbackReplanAdvisor + WorkspaceChangeTracker state persists in `CheckpointState` and restores cleanly
       across pause/resume without losing edit/error context.
- F39: CONTAINER verification isolation policy fails closed BEFORE any local shell execution when no container
       runner is available (`outcome_category="ENV_ERROR"`, `isolation_mode="docker_container"`, 0 local commands run).
- D4: Java Tree-sitter AST extractor annotates `@Transactional(...)` & repository writes cleanly on symbols.
- W1-7: Importing `patchcraft` in a fresh Python subprocess does NOT eagerly load `patchcraft.eval`.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.checkpoint.store import LocalFileCheckpointStore
from patchcraft.codebase.treesitter_extractor import extract_with_treesitter, is_treesitter_available
from patchcraft.contracts.command import (
    ApprovalDecision,
    CommandType,
    LimitsConfig,
    PolicyConfig,
    TaskCommand,
    VerificationConfig,
    VerificationMode,
)
from patchcraft.contracts.events import EventType
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.environments.patch_export import capture_base_commit, export_git_patch
from patchcraft.guards.feedback_advisor import FeedbackReplanAdvisor
from patchcraft.sinks import InMemoryEventSink
from patchcraft.worker.redis_worker import PatchCraftRedisWorker
from patchcraft.worker.verifier_hook import run_default_patch_verification


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return res.stdout.strip()


def _init_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@patchcraft.dev")
    _git(repo, "config", "user.name", "PatchCraft Test")
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    return capture_base_commit(repo)


class _ScriptedModel:
    def __init__(self, commands: list[str]) -> None:
        self._commands = list(commands)
        self.cost = 0.0
        self.n_calls = 0
        self.context_window = 64000

    def get_template_vars(self) -> dict[str, Any]:
        return {}

    def serialize(self) -> dict[str, Any]:
        return {"info": {"config": {"model": {"model_name": "scripted"}}}}

    def format_message(self, **kwargs: Any) -> dict[str, Any]:
        return dict(kwargs)

    def format_observation_messages(
        self, message: dict[str, Any], outputs: list[dict[str, Any]], template_vars: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return [{"role": "user", "content": "\n".join(str(o.get("output", "")) for o in outputs)}]

    def query(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        self.n_calls += 1
        cmd = self._commands.pop(0) if self._commands else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
        return {
            "role": "assistant",
            "content": f"```bash\n{cmd}\n```",
            "extra": {"actions": [{"command": cmd}], "cost": 0.0},
        }


class _CaptureStore:
    def __init__(self) -> None:
        self.uploaded: list[dict[str, Any]] = []
        self.checkpoints: dict[str, Any] = {}

    def claim_execution_lease(self, task_id: str, worker_id: str) -> int:
        return 1

    def get_claimed_last_seq_id(self, task_id: str) -> int:
        return 0

    def save(self, state: Any) -> str:
        self.checkpoints[state.checkpoint_id] = state
        return state.checkpoint_id

    def load(self, task_id: str, checkpoint_id: str) -> Any:
        return self.checkpoints[checkpoint_id]

    def send_heartbeat(self, task_id: str) -> bool:
        return False

    def upload_artifact(
        self,
        task_id: str,
        artifact_type: str,
        content_text: str,
        *,
        filename: str | None = None,
        verified: bool = False,
        base_commit: str | None = None,
        target_patch_sha256: str | None = None,
    ) -> dict[str, Any]:
        sha = hashlib.sha256(content_text.encode("utf-8")).hexdigest()
        rec = {
            "artifact_type": artifact_type,
            "content_text": content_text,
            "verified": verified,
            "base_commit": base_commit,
            "target_patch_sha256": target_patch_sha256,
            "sha256Checksum": sha,
        }
        self.uploaded.append(rec)
        return rec


class _DummyRedis:
    def xadd(self, *args: Any, **kwargs: Any) -> str:
        return "1-0"


def test_f31_formal_worker_preserves_verification_report_contract_fields(tmp_path: Path) -> None:
    """F31: PatchCraftRedisWorker preserves outcome_category, baseline_reproduced, isolation_mode,
    and schema_version from run_default_patch_verification into uploaded VERIFICATION_REPORT JSON."""
    repo = tmp_path / "repo_f31"
    base = _init_repo(repo)
    store = _CaptureStore()
    py_cmd = f'"{sys.executable}" -B -m pytest -q'

    worker = PatchCraftRedisWorker(
        redis_client=_DummyRedis(),
        consumer_name="w-f31",
        control_plane_url="http://mock-cp",
        checkpoint_store=store,
        model_factory=lambda _c: _ScriptedModel(
            [
                'patchcraft-edit {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"}',
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        ),
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo)),
    )
    res = worker.handle_command(
        TaskCommand(
            command_type=CommandType.START,
            task_id="task_f31",
            tenant_id="t",
            repo_path=str(repo),
            base_commit=base,
            verification=VerificationConfig(mode=VerificationMode.STRICT_TESTS, verify_command=py_cmd),
            problem_statement="Fix add()",
            limits=LimitsConfig(max_steps=6),
        )
    )
    assert res["verified"] is True
    ver_art = next(u for u in store.uploaded if u["artifact_type"] == "VERIFICATION_REPORT")
    payload = json.loads(ver_art["content_text"])

    assert payload["schema_version"] == "1.0"
    assert payload["outcome_category"] == "VERIFIED_FIX"
    assert payload["baseline_reproduced"] is True
    assert payload["isolation_mode"] == "git_worktree_local"
    assert payload["pre_test_exit_code"] != 0
    assert payload["post_test_exit_code"] == 0
    assert payload["base_commit"] == base

    # Validate uploaded report against shared contracts/verification_report.schema.json!
    schema_path = Path(__file__).resolve().parents[2] / "contracts" / "verification_report.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=payload, schema=schema)


def test_f37_and_f38_compile_pass_preserves_edit_attribution_and_aba_rollback_tracks_history(tmp_path: Path) -> None:
    """F37 & F38:
    - F37: Edit (structured OR script write) -> compile succeeds (`javac`/`py_compile`) -> target test fails
           STILL attributes the failure to the new workspace revision and triggers FeedbackDecision!
    - F38: Content A -> B -> A increments workspace_revision 1 -> 2 -> 3 with identical fingerprint at 1 and 3,
           preserving rev 2's observations in history.
    """
    ws = tmp_path / "ws_f37_f38"
    ws.mkdir()
    src = ws / "Order.java"
    src.write_text("class Order { int v = 1; }\n", encoding="utf-8")

    adv = FeedbackReplanAdvisor(base_commit="base_aaa")
    adv.sync_workspace(ws, note="initial")
    assert adv.workspace_revision == 1
    fp_a = adv.content_fingerprint

    # Baseline target test fails on rev 1
    assert adv.observe("java -cp out OrderTest", returncode=1, output_text="AssertionError: expected 10 got 20", workspace_root=ws) is None

    # Edit via raw script write (NOT structured editor) -> rev 2 (B)
    src.write_text("class Order { int v = 2; }\n", encoding="utf-8")
    # Step 1: compile succeeds (`javac` rc=0) -> MUST NOT wipe edit attribution for `target_test`!
    assert adv.observe("javac -d out Order.java", returncode=0, output_text="", workspace_root=ws) is None
    assert adv.workspace_revision == 2
    fp_b = adv.content_fingerprint
    assert fp_b != fp_a

    # Step 2: target test fails on rev 2 -> MUST fire SAME_FAILURE_AFTER_EDIT with rev=2!
    decision = adv.observe("java -cp out OrderTest", returncode=1, output_text="AssertionError: expected 10 got 20", workspace_root=ws)
    assert decision is not None
    assert decision.category == "SAME_FAILURE_AFTER_EDIT"
    assert decision.workspace_revision == 2
    assert decision.check_kind == "target_test"

    # Build/cache outputs under `out/` or `*.class` MUST NOT bump workspace_revision!
    (ws / "out").mkdir()
    (ws / "out" / "Order.class").write_bytes(b"\xca\xfe\xba\xbe")
    assert adv.sync_workspace(ws) is False
    assert adv.workspace_revision == 2

    # F38: Rollback B -> A -> revision advances to 3, content_fingerprint matches rev 1, rev 2 observation stays!
    src.write_text("class Order { int v = 1; }\n", encoding="utf-8")
    assert adv.sync_workspace(ws, note="rollback") is True
    assert adv.workspace_revision == 3
    assert adv.content_fingerprint == fp_a
    assert len(adv.tracker.revision_history) == 3
    assert any(o.workspace_revision == 2 and o.returncode == 1 for o in adv.observations)


def test_f27_feedback_advisor_state_persists_across_checkpoint_pause_and_resume(tmp_path: Path) -> None:
    """F27: Workspace revision and error observations survive CheckpointState save & cross-agent resume."""
    repo = tmp_path / "repo_f27"
    base = _init_repo(repo)
    ckpt_store = LocalFileCheckpointStore(tmp_path / "ckpts")
    py = f'"{sys.executable}" -B -m pytest -q'
    policy = PolicyConfig(require_approval_patterns=[r"git tag pause-f27"])

    # Agent 1: baseline pytest fails -> edits calc.py -> hits HITL pause
    agent1 = PatchCraftAgent(
        model=_ScriptedModel(
            [
                py,
                'patchcraft-edit {"path": "calc.py", "old_str": "return a - b", "new_str": "return a - b + 0"}',
                "git tag pause-f27",
            ]
        ),
        env=LocalWorkspaceEnvironment(cwd=str(repo)),
        checkpoint_store=ckpt_store,
        task_id="task_f27",
        base_commit=base,
        policy=policy,
        workspace_root_for_editor=str(repo),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    pause_res = agent1.run("Fix calc")
    assert pause_res["exit_status"] == "WaitingApproval"
    ckpt_id = pause_res["checkpoint_id"]
    saved_ckpt = ckpt_store.load("task_f27", ckpt_id)
    assert "feedback_advisor" in saved_ckpt.context_state
    assert saved_ckpt.context_state["feedback_advisor"]["tracker"]["workspace_revision"] == 2

    # Fresh Agent 2 resumes -> restores rev 2 & baseline error signature -> running pytest immediately fires feedback!
    sink2 = InMemoryEventSink()
    agent2 = PatchCraftAgent(
        model=_ScriptedModel([py, "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]),
        env=LocalWorkspaceEnvironment(cwd=str(repo)),
        checkpoint_store=ckpt_store,
        event_sink=sink2,
        task_id="task_f27",
        base_commit=base,
        policy=policy,
        workspace_root_for_editor=str(repo),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    agent2.resume_from_checkpoint(
        ckpt_id,
        approval_decision=ApprovalDecision(
            approval_id=pause_res["approval_id"],
            approved=True,
            modified_command="echo continue",
        ),
    )
    fb_events = [
        e for e in sink2.events
        if e.event_type == EventType.METRIC_UPDATE and e.payload.get("kind") == "test_feedback"
    ]
    assert len(fb_events) == 1
    assert fb_events[0].payload["category"] == "SAME_FAILURE_AFTER_EDIT"
    assert fb_events[0].payload["workspace_revision"] == 2


def test_f39_container_isolation_fails_closed_without_executing_local_command(tmp_path: Path, monkeypatch: Any) -> None:
    """F39 (D6): When isolation_policy='CONTAINER' and no container runner is available, verifier fails closed
    BEFORE creating worktrees or running ANY local host shell command."""
    repo = tmp_path / "repo_f39"
    base = _init_repo(repo)
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    exp = export_git_patch(repo, base_ref=base)

    local_exec_called = False

    def _forbid_local(*args: Any, **kwargs: Any) -> tuple[int, str]:
        nonlocal local_exec_called
        local_exec_called = True
        raise AssertionError("Local host shell MUST NOT be called under CONTAINER isolation!")

    monkeypatch.setattr("patchcraft.worker.verifier_hook._run_shell_command", _forbid_local)

    cmd = TaskCommand(
        command_type=CommandType.START,
        task_id="task_f39",
        tenant_id="t",
        repo_path=str(repo),
        base_commit=base,
        verification=VerificationConfig(mode=VerificationMode.STRICT_TESTS, verify_command="pytest -q"),
        problem_statement="Must run in container",
    )
    rep = run_default_patch_verification(cmd, exp, repo, isolation_policy="CONTAINER", container_runner=None)
    assert local_exec_called is False
    assert rep["verified"] is False
    assert rep["outcome_category"] == "ENV_ERROR"
    assert rep["isolation_mode"] == "docker_container"
    assert rep["repair_verdict"] == "VERIFICATION_FAILED"
    assert "refusing local host fallback" in rep["error"]


def test_d4_java_transactional_boundary_summary_in_treesitter_extractor() -> None:
    """D4: Tree-sitter Java extractor surfaces @Transactional attributes, non-public visibility warning,
    repository writes, and self-invocation cleanly from AST source text."""
    assert is_treesitter_available("java")
    java_src = """
    package com.commerce.service;
    import org.springframework.transaction.annotation.Transactional;

    @Transactional(readOnly = true)
    public class OrderCancelService {
        @Transactional(rollbackFor = Exception.class)
        public boolean cancelOrder(String id) {
            orderRepo.save(order);
            inventoryRepo.saveAndFlush(inv);
            this.auditCancel(id);
            return true;
        }

        @Transactional
        private void auditCancel(String id) {
            auditRepo.save(id);
        }
    }
    """
    outline = extract_with_treesitter("src/com/commerce/service/OrderCancelService.java", java_src, "java")
    assert outline is not None
    by_name = {s.name: s.signature for s in outline.symbols}
    assert "@Transactional(readOnly = true)" in by_name["OrderCancelService"]
    assert "@Transactional(rollbackFor = Exception.class)" in by_name["cancelOrder"]
    assert "writes=orderRepo.save,inventoryRepo.saveAndFlush" in by_name["cancelOrder"]
    assert "self_call=auditCancel" in by_name["cancelOrder"]
    assert "visibility=private[non-proxyable]" in by_name["auditCancel"]


def test_w1_7_top_level_import_patchcraft_does_not_eagerly_load_eval() -> None:
    """W1-7: Importing `patchcraft` in a fresh interpreter must NOT eagerly load `patchcraft.eval`,
    while lazy attribute access `patchcraft.AblationEvalRunner` continues to work transparently."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, patchcraft; "
            "assert 'patchcraft.eval' not in sys.modules, f'eager eval load: {list(k for k in sys.modules if \"eval\" in k)}'; "
            "cls = patchcraft.AblationEvalRunner; "
            "assert cls.__name__ == 'AblationEvalRunner' and 'patchcraft.eval' in sys.modules; "
            "print('LAZY_EVAL_OK')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "LAZY_EVAL_OK" in proc.stdout
