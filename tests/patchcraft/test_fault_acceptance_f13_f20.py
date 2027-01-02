from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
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
from patchcraft.environments.patch_export import capture_base_commit
from patchcraft.guards.feedback_advisor import FeedbackReplanAdvisor
from patchcraft.memory import EpisodicMemoryStore
from patchcraft.sinks.base import InMemoryEventSink
from patchcraft.worker.redis_worker import PatchCraftRedisWorker


class _ScriptedModel:
    context_window = 64_000

    def __init__(self, actions: list[str]) -> None:
        self._actions = list(actions)
        self.calls = 0

    def query(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        cmd = self._actions[min(self.calls, len(self._actions) - 1)]
        self.calls += 1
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


def _init_repo(repo: Path, *, buggy: bool = True) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True)
    expr = "a - b" if buggy else "a + b"
    (repo / "calc.py").write_text(f"def add(a, b):\n    return {expr}\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "base commit A"], cwd=str(repo), check=True, capture_output=True)
    base = capture_base_commit(repo)
    assert base is not None
    return base


class _LuaAtomicFakeRedis:
    """Thread-safe fake Redis supporting atomic Lua `eval` for ownership-checked renew/ack, plus XAUTOCLAIM cursor."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self.pel_owner: dict[str, str] = {}
        self.acked: list[tuple[str, str]] = []
        self.xautoclaim_requests: list[tuple[str, int]] = []
        self.eval_calls: int = 0
        self.raise_on_ownership: bool = False
        self.pending_entries: list[tuple[str, dict[str, str]]] = []
        self._seq = 0

    def xadd(self, stream: str, fields: dict[str, str], **kwargs: Any) -> str:
        self._seq += 1
        mid = f"{self._seq}-0"
        self.streams.setdefault(stream, []).append((mid, dict(fields)))
        return mid

    def xgroup_create(self, *args: Any, **kwargs: Any) -> None:
        return None

    def xpending_range(self, stream: str, group: str, *, min: str, max: str, count: int = 1) -> list[dict[str, Any]]:
        if self.raise_on_ownership:
            raise ConnectionError("Redis XPENDING blip")
        owner = self.pel_owner.get(min)
        if owner is None:
            return []
        return [{"message_id": min, "consumer": owner, "time_since_delivered": 100, "times_delivered": 1}]

    def eval(self, script: str, numkeys: int, stream: str, group: str, consumer: str, msg_id: str) -> int:
        if self.raise_on_ownership:
            raise ConnectionError("Redis Lua eval blip")
        with self.lock:
            self.eval_calls += 1
            owner = self.pel_owner.get(msg_id)
            if owner != consumer:
                return 0
            if "XACK" in script:
                self.acked.append((stream, msg_id))
                self.pel_owner.pop(msg_id, None)
                return 1
            # XCLAIM renew
            return 1

    def xack(self, stream: str, group: str, msg_id: str) -> int:
        with self.lock:
            self.acked.append((stream, msg_id))
            self.pel_owner.pop(msg_id, None)
            return 1

    def xautoclaim(
        self,
        stream: str,
        group: str,
        consumer: str,
        min_idle_time: int,
        start_id: str = "0-0",
        count: int = 5,
    ) -> tuple[str, list[tuple[str, dict[str, str]]]]:
        with self.lock:
            self.xautoclaim_requests.append((start_id, count))
            taken = self.pending_entries[:count]
            self.pending_entries = self.pending_entries[count:]
            for mid, _ in taken:
                self.pel_owner[mid] = consumer
            next_cursor = f"{len(self.pending_entries)}-0" if self.pending_entries else "0-0"
            return (next_cursor, taken)


class _MemStore:
    def __init__(self, *, epoch: int = 1) -> None:
        self.epoch = epoch
        self.checkpoints: dict[str, Any] = {}
        self.uploaded: list[dict[str, Any]] = []
        self._epochs: dict[str, int] = {}

    def claim_execution_lease(self, task_id: str, worker_id: str) -> int:
        self._epochs[task_id] = self.epoch
        return self.epoch

    def get_execution_epoch(self, task_id: str) -> int | None:
        return self._epochs.get(task_id)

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
            "filename": filename,
            "content_text": content_text,
            "verified": verified,
            "base_commit": base_commit,
            "target_patch_sha256": target_patch_sha256,
            "sha256Checksum": sha,
        }
        self.uploaded.append(rec)
        return rec


def test_f13_mid_task_commit_before_hitl_pause_and_post_resume_edits_export_full_patch_from_base_a(
    tmp_path: Path,
) -> None:
    """P0-2 & F13: Create in-task commit B on base A, pause for approval, resume on fresh worker,
    add a new file + edit existing file -> final patch replays cleanly on clean base A with ALL changes."""
    repo = tmp_path / "repo_f13"
    base_a = _init_repo(repo, buggy=True)
    redis_fake = _LuaAtomicFakeRedis()
    store = _MemStore(epoch=1)
    policy = PolicyConfig(require_approval_patterns=[r"git tag pause-gate"])
    py_cmd = f'"{sys.executable}" -B -m pytest -q'

    # Stage 1: Fix calc.py, commit as B inside the task, then trigger HITL pause
    worker_1 = PatchCraftRedisWorker(
        redis_client=redis_fake,
        consumer_name="worker-1",
        control_plane_url="http://mock-cp",
        checkpoint_store=store,
        model_factory=lambda _c: _ScriptedModel(
            [
                'patchcraft-edit {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"}',
                'git add calc.py && git commit -m "phase 1 commit B"',
                "git tag pause-gate",
            ]
        ),
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo)),
    )
    start_cmd = TaskCommand(
        command_type=CommandType.START,
        task_id="task_f13",
        tenant_id="tenant-a",
        repo_path=str(repo),
        base_commit=base_a,
        verification=VerificationConfig(mode=VerificationMode.STRICT_TESTS, verify_command=py_cmd),
        problem_statement="Fix add() and add helper module",
        policy=policy,
        limits=LimitsConfig(max_steps=8),
    )
    pause_res = worker_1.handle_command(start_cmd)
    assert pause_res["exit_status"] == "WaitingApproval"
    # Verify HEAD moved past base_a (commit B exists!) and checkpoint persisted immutable base_a!
    head_after_pause = capture_base_commit(repo)
    assert head_after_pause != base_a
    saved_ckpt = store.load("task_f13", pause_res["checkpoint_id"])
    assert saved_ckpt.base_commit == base_a

    # Stage 2: Fresh worker resumes WITHOUT base_commit in RESUME cmd -> recovers base_a from checkpoint!
    worker_2 = PatchCraftRedisWorker(
        redis_client=redis_fake,
        consumer_name="worker-2",
        control_plane_url="http://mock-cp",
        checkpoint_store=store,
        model_factory=lambda _c: _ScriptedModel(
            [
                'patchcraft-create-file {"path": "extra.py", "content": "BONUS = 1\\n"}',
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        ),
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo)),
    )
    resume_cmd = TaskCommand(
        command_type=CommandType.RESUME,
        task_id="task_f13",
        tenant_id="tenant-a",
        repo_path=str(repo),
        checkpoint_ref=pause_res["checkpoint_id"],
        verification=VerificationConfig(mode=VerificationMode.STRICT_TESTS, verify_command=py_cmd),
        approval_decision=ApprovalDecision(
            approval_id=pause_res["approval_id"],
            approved=True,
            modified_command="echo approved-continue",
        ),
        policy=policy,
        limits=LimitsConfig(max_steps=8),
    )
    final_res = worker_2.handle_command(resume_cmd)
    assert final_res["exit_status"] == "Submitted"
    assert final_res["repair_verdict"] == "VERIFIED"
    assert final_res["base_commit"] == base_a

    patch_art = next(u for u in store.uploaded if u["artifact_type"] == "PATCH")
    ver_art = next(u for u in store.uploaded if u["artifact_type"] == "VERIFICATION_REPORT")
    assert patch_art["base_commit"] == base_a
    assert ver_art["verified"] is True
    assert ver_art["target_patch_sha256"] == patch_art["sha256Checksum"]

    # Replay uploaded patch onto clean base A -> MUST contain BOTH commit B (calc.py fix) AND extra.py!
    clean = tmp_path / "clean_base_a"
    subprocess.run(["git", "worktree", "add", "--detach", str(clean), base_a], cwd=str(repo), check=True, capture_output=True)
    apply_p = subprocess.run(
        ["git", "apply", "--binary", "-"],
        input=patch_art["content_text"].encode("utf-8"),
        cwd=str(clean),
        capture_output=True,
        check=False,
    )
    assert apply_p.returncode == 0, apply_p.stderr.decode("utf-8", errors="replace")
    assert "return a + b" in (clean / "calc.py").read_text(encoding="utf-8")
    assert (clean / "extra.py").read_text(encoding="utf-8") == "BONUS = 1\n"


def test_f14_f15_f16_serial_reclaim_cap_atomic_lua_ack_and_fail_closed_unknown_ownership(tmp_path: Path) -> None:
    """P0-3 & F14/F15/F16:
    - F14: Serial worker reclaims at most count=1 (capped to max_concurrency) and advances scan cursor.
    - F15: Atomic Lua XACK refuses to ACK when ownership transferred to worker-B before commit.
    - F16: Uncertain/failing Redis ownership probe refuses renewal and refuses blind XACK.
    """
    repo = tmp_path / "repo_f14"
    _init_repo(repo, buggy=False)
    redis_fake = _LuaAtomicFakeRedis()

    # F14: Put 5 pending messages, call reclaim_stale_pending(count=5) on serial worker (max_concurrency=1)
    for i in range(5):
        cmd = TaskCommand(
            command_type=CommandType.START,
            task_id=f"task_q_{i}",
            tenant_id="t",
            repo_path=str(repo),
            problem_statement="noop",
            limits=LimitsConfig(max_steps=3),
        )
        redis_fake.pending_entries.append((f"{i + 1}-0", {"payload": cmd.model_dump_json()}))

    worker = PatchCraftRedisWorker(
        redis_client=redis_fake,
        consumer_name="worker-serial",
        max_concurrency=1,
        model_factory=lambda _c: _ScriptedModel(["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]),
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo)),
    )
    assert worker.reclaim_stale_pending(min_idle_ms=1000, count=5) == 1
    assert redis_fake.xautoclaim_requests[0] == ("0-0", 1)
    assert worker._reclaim_cursor != "0-0"
    assert len(redis_fake.pending_entries) == 4  # Did NOT hoard remaining 4 un-renewed!

    # F15: Concurrent takeover between execution and XACK -> atomic Lua XACK returns 0, B's message stays untouched!
    redis_fake.pel_owner["50-0"] = "worker-B"
    lease_lost = threading.Event()
    assert worker._atomic_ack_if_owned("agent:commands", "50-0", lease_lost) is False
    assert lease_lost.is_set() is True
    assert redis_fake.pel_owner["50-0"] == "worker-B"
    assert ("agent:commands", "50-0") not in redis_fake.acked

    # F16: Redis error -> unknown ownership -> refuses renew AND refuses XACK (fail-closed)!
    redis_fake.pel_owner["60-0"] = "worker-serial"
    redis_fake.raise_on_ownership = True
    assert worker._atomic_renew_pel("agent:commands", "60-0") == "UNKNOWN"
    assert worker._atomic_ack_if_owned("agent:commands", "60-0", threading.Event()) is False
    assert ("agent:commands", "60-0") not in redis_fake.acked


def test_f17_and_f20_strict_missing_verifier_and_distinct_empty_outcomes(tmp_path: Path) -> None:
    """P0-1 & F17/F20:
    - F17: STRICT_TESTS task without verify_command/verifier fails fast with 0 LLM calls and VERIFICATION_FAILED.
    - F20a: Clean repo where baseline tests ALREADY pass + empty diff -> ALREADY_RESOLVED with verified evidence.
    - F20b: Buggy repo + empty diff -> NO_CHANGES (never VERIFIED, never writes memory).
    """
    repo_buggy = tmp_path / "repo_buggy"
    _init_repo(repo_buggy, buggy=True)
    repo_clean = tmp_path / "repo_clean"
    _init_repo(repo_clean, buggy=False)
    py_cmd = f'"{sys.executable}" -B -m pytest -q'

    # F17: STRICT_TESTS missing verify_command -> 0 LLM calls!
    created_models: list[_ScriptedModel] = []

    def _mf(_c: TaskCommand) -> _ScriptedModel:
        m = _ScriptedModel(["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"])
        created_models.append(m)
        return m

    redis_17 = _LuaAtomicFakeRedis()
    store_17 = _MemStore(epoch=1)
    w_17 = PatchCraftRedisWorker(
        redis_client=redis_17,
        consumer_name="w-17",
        control_plane_url="http://mock-cp",
        checkpoint_store=store_17,
        model_factory=_mf,
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo_buggy)),
    )
    res_17 = w_17.handle_command(
        TaskCommand(
            command_type=CommandType.START,
            task_id="task_f17",
            tenant_id="t",
            repo_path=str(repo_buggy),
            verification=VerificationConfig(mode=VerificationMode.STRICT_TESTS, verify_command=None),
            problem_statement="Strict task missing verify command",
            limits=LimitsConfig(max_steps=4),
        )
    )
    assert res_17["exit_status"] == "VerifierMissing"
    assert res_17["repair_verdict"] == "VERIFICATION_FAILED"
    assert len(created_models) == 0  # Zero LLM budget wasted!

    # F20a: Already resolved repo + empty diff -> ALREADY_RESOLVED with baseline test report!
    store_20a = _MemStore(epoch=1)
    w_20a = PatchCraftRedisWorker(
        redis_client=_LuaAtomicFakeRedis(),
        consumer_name="w-20a",
        control_plane_url="http://mock-cp",
        checkpoint_store=store_20a,
        model_factory=lambda _c: _ScriptedModel(["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]),
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo_clean)),
    )
    res_20a = w_20a.handle_command(
        TaskCommand(
            command_type=CommandType.START,
            task_id="task_f20a",
            tenant_id="t",
            repo_path=str(repo_clean),
            verification=VerificationConfig(mode=VerificationMode.STRICT_TESTS, verify_command=py_cmd),
            problem_statement="Already fixed on base",
            limits=LimitsConfig(max_steps=4),
        )
    )
    assert res_20a["exit_status"] == "Submitted"
    assert res_20a["repair_verdict"] == "ALREADY_RESOLVED"
    assert res_20a["verified"] is True
    ver_rep_a = next(u for u in store_20a.uploaded if u["artifact_type"] == "VERIFICATION_REPORT")
    assert json.loads(ver_rep_a["content_text"])["already_resolved"] is True

    # F20b: Buggy repo + empty diff under STRICT_TESTS -> NO_CHANGES & TASK_FAILED!
    store_20b = _MemStore(epoch=1)
    w_20b = PatchCraftRedisWorker(
        redis_client=_LuaAtomicFakeRedis(),
        consumer_name="w-20b",
        control_plane_url="http://mock-cp",
        checkpoint_store=store_20b,
        model_factory=lambda _c: _ScriptedModel(["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]),
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo_buggy)),
    )
    res_20b = w_20b.handle_command(
        TaskCommand(
            command_type=CommandType.START,
            task_id="task_f20b",
            tenant_id="t",
            repo_path=str(repo_buggy),
            verification=VerificationConfig(mode=VerificationMode.STRICT_TESTS, verify_command=py_cmd),
            problem_statement="Still failing with no changes",
            limits=LimitsConfig(max_steps=4),
        )
    )
    assert res_20b["repair_verdict"] == "NO_CHANGES"
    assert res_20b["verified"] is False


def test_section_41_feedback_replan_advisor_guides_compile_same_and_new_regression(tmp_path: Path) -> None:
    """§4.1: Verify FeedbackReplanAdvisor distinguishes COMPILE_REGRESSION, SAME_FAILURE_AFTER_EDIT,
    and NEW_REGRESSION_INTRODUCED across edit->test transitions and emits structured telemetry."""
    adv = FeedbackReplanAdvisor()
    # Baseline failure before edit -> records signature, no advisory yet
    assert adv.observe("pytest -q", returncode=1, output_text="AssertionError: assert -1 == 5") is None

    # Edit introduces SyntaxError -> COMPILE_REGRESSION
    adv.mark_workspace_edited()
    d1 = adv.observe("pytest -q", returncode=2, output_text="SyntaxError: invalid syntax at calc.py:2")
    assert d1 is not None and d1.category == "COMPILE_REGRESSION"

    # Reset baseline to original failure, edit does not fix it -> SAME_FAILURE_AFTER_EDIT
    adv2 = FeedbackReplanAdvisor()
    adv2.observe("pytest -q", returncode=1, output_text="AssertionError: assert -1 == 5")
    adv2.mark_workspace_edited()
    d2 = adv2.observe("pytest -q", returncode=1, output_text="AssertionError: assert -1 == 5")
    assert d2 is not None and d2.category == "SAME_FAILURE_AFTER_EDIT"

    # Edit changes failure to a different regression -> NEW_REGRESSION_INTRODUCED
    adv2.mark_workspace_edited()
    d3 = adv2.observe("pytest -q", returncode=1, output_text="TypeError: unsupported operand type(s) in order.py")
    assert d3 is not None and d3.category == "NEW_REGRESSION_INTRODUCED"

    # Integration check inside PatchCraftAgent: edit -> failing pytest injects [TEST FEEDBACK: ...] & METRIC_UPDATE!
    repo = tmp_path / "repo_fb"
    _init_repo(repo, buggy=True)
    sink = InMemoryEventSink()
    mem = EpisodicMemoryStore(tmp_path / "mem.jsonl")
    py = f'"{sys.executable}" -B -m pytest -q'
    agent = PatchCraftAgent(
        model=_ScriptedModel(
            [
                py,
                'patchcraft-edit {"path": "calc.py", "old_str": "return a - b", "new_str": "return a - b + 0"}',
                py,
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        ),
        env=LocalWorkspaceEnvironment(cwd=str(repo)),
        event_sink=sink,
        memory_store=mem,
        enable_episodic_memory=True,
        workspace_root_for_editor=str(repo),
        pre_finalize_hook=lambda _e: {"ok": True, "verified": False, "repair_verdict": "SUBMITTED_UNVERIFIED"},
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    agent.run("Fix calc")
    fb_events = [
        e for e in sink.events
        if e.event_type == EventType.METRIC_UPDATE and e.payload.get("kind") == "test_feedback"
    ]
    assert len(fb_events) == 1
    assert fb_events[0].payload["category"] == "SAME_FAILURE_AFTER_EDIT"
    # P0-1 strict memory guard: SUBMITTED_UNVERIFIED must NOT pollute EpisodicMemoryStore!
    assert len(mem.load_all()) == 0
