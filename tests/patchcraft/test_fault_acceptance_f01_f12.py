from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import requests

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.checkpoint.http_store import HttpCheckpointStore
from patchcraft.checkpoint.store import LocalFileCheckpointStore
from patchcraft.contracts.command import ApprovalDecision, CommandType, LimitsConfig, PolicyConfig, TaskCommand
from patchcraft.contracts.events import AgentEvent, EventType
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.environments.patch_export import capture_base_commit, export_git_patch
from patchcraft.guards.submission import SubmissionGuardConfig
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


def _init_git_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True)
    (repo / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "legacy.py").write_text("OLD = 1\n", encoding="utf-8")
    (repo / "old_name.py").write_text("def helper():\n    return 42\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), check=True, capture_output=True)
    base = capture_base_commit(repo)
    assert base is not None
    return base


class _OwnershipAwareFakeRedis:
    """In-memory Redis Streams double modeling XPENDING consumer ownership, XCLAIM, XACK, and DLQ."""

    def __init__(self) -> None:
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self.pel_owner: dict[str, str] = {}
        self.acked: list[tuple[str, str]] = []
        self.xclaim_calls: list[tuple[str, str]] = []
        self.xautoclaim_calls: int = 0
        self.xreadgroup_calls: int = 0
        self._seq = 0

    def xadd(self, stream: str, fields: dict[str, str], **kwargs: Any) -> str:
        self._seq += 1
        mid = f"{self._seq}-0"
        self.streams.setdefault(stream, []).append((mid, dict(fields)))
        return mid

    def xgroup_create(self, *args: Any, **kwargs: Any) -> None:
        return None

    def xpending_range(self, stream: str, group: str, *, min: str, max: str, count: int = 1) -> list[dict[str, Any]]:
        owner = self.pel_owner.get(min)
        if owner is None:
            return []
        return [{"message_id": min, "consumer": owner, "time_since_delivered": 100, "times_delivered": 1}]

    def xclaim(self, stream: str, group: str, consumer: str, min_idle_time: int, message_ids: list[str]) -> list[Any]:
        for mid in message_ids:
            self.xclaim_calls.append((consumer, mid))
            self.pel_owner[mid] = consumer
        return []

    def xack(self, stream: str, group: str, msg_id: str) -> int:
        self.acked.append((stream, msg_id))
        self.pel_owner.pop(msg_id, None)
        return 1

    def xreadgroup(self, *args: Any, **kwargs: Any) -> list[Any]:
        self.xreadgroup_calls += 1
        return []

    def xautoclaim(self, *args: Any, **kwargs: Any) -> tuple[str, list[Any]]:
        self.xautoclaim_calls += 1
        return ("0-0", [])


class _OrderedRecordingStore:
    """Checkpoint & artifact store recording strict chronological order relative to Redis events."""

    def __init__(
        self,
        timeline: list[str],
        *,
        upload_delay_s: float = 0.0,
        fail_uploads_times: int = 0,
        claim_last_seq: int = 0,
        epoch: int = 1,
    ) -> None:
        self.timeline = timeline
        self.upload_delay_s = upload_delay_s
        self.fail_uploads_remaining = fail_uploads_times
        self.claim_last_seq = claim_last_seq
        self.epoch = epoch
        self.uploaded: list[dict[str, Any]] = []
        self.checkpoints: dict[str, Any] = {}
        self._epochs: dict[str, int] = {}
        self._last_seqs: dict[str, int] = {}

    def claim_execution_lease(self, task_id: str, worker_id: str) -> int:
        self._epochs[task_id] = self.epoch
        self._last_seqs[task_id] = self.claim_last_seq
        self.timeline.append(f"CLAIM:{worker_id}:epoch={self.epoch}")
        return self.epoch

    def get_execution_epoch(self, task_id: str) -> int | None:
        return self._epochs.get(task_id)

    def get_claimed_last_seq_id(self, task_id: str) -> int:
        return self._last_seqs.get(task_id, 0)

    def save(self, state: Any) -> str:
        self.checkpoints[state.checkpoint_id] = state
        self.timeline.append(f"CKPT:{state.status.value}")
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
        if self.upload_delay_s > 0:
            time.sleep(self.upload_delay_s)
        if self.fail_uploads_remaining > 0:
            self.fail_uploads_remaining -= 1
            raise RuntimeError("Simulated CraftRuntime 503 during upload")
        sha = hashlib.sha256(content_text.encode("utf-8")).hexdigest()
        rec = {
            "task_id": task_id,
            "artifact_type": artifact_type,
            "filename": filename,
            "content_text": content_text,
            "verified": verified,
            "base_commit": base_commit,
            "target_patch_sha256": target_patch_sha256,
            "sha256Checksum": sha,
        }
        self.uploaded.append(rec)
        self.timeline.append(f"UPLOAD:{artifact_type}:verified={verified}")
        return rec


def test_f05_patch_uploaded_strictly_before_task_finished_normal_and_hitl_resume(tmp_path: Path) -> None:
    """P0 #2.1 & F05: Delayed patch upload MUST complete before TASK_FINISHED on BOTH normal and HITL resume."""
    repo = tmp_path / "repo_order"
    _init_git_repo(repo)
    timeline: list[str] = []

    class _TimelineRedis(_OwnershipAwareFakeRedis):
        def xadd(self, stream: str, fields: dict[str, str], **kwargs: Any) -> str:
            if stream == "agent:events":
                timeline.append(f"EVENT:{fields.get('event_type')}:epoch={fields.get('execution_epoch')}")
            return super().xadd(stream, fields, **kwargs)

    redis_fake = _TimelineRedis()
    store = _OrderedRecordingStore(timeline, upload_delay_s=0.05, epoch=3)
    worker = PatchCraftRedisWorker(
        redis_client=redis_fake,
        consumer_name="worker-order",
        control_plane_url="http://mock-cp",
        checkpoint_store=store,
        model_factory=lambda _c: _ScriptedModel(
            [
                'patchcraft-edit {"path": "app.py", "old_str": "return a - b", "new_str": "return a + b"}',
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        ),
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo)),
    )

    cmd = TaskCommand(
        command_type=CommandType.START,
        task_id="task_order_normal",
        tenant_id="tenant-a",
        repo_path=str(repo),
        problem_statement="Fix add()",
        limits=LimitsConfig(max_steps=8),
    )
    res = worker.handle_command(cmd)
    assert res["exit_status"] == "Submitted"
    # Verify strict ordering: UPLOAD:PATCH -> CKPT:COMPLETED -> EVENT:TASK_FINISHED
    idx_upload = timeline.index("UPLOAD:PATCH:verified=False")
    idx_finished = timeline.index("EVENT:TASK_FINISHED:epoch=3")
    assert idx_upload < idx_finished, f"PATCH uploaded after TASK_FINISHED! timeline={timeline}"

    # Now verify HITL RESUME path shares the exact same pre-finalize delivery order!
    repo2 = tmp_path / "repo_hitl"
    _init_git_repo(repo2)
    timeline2: list[str] = []

    class _TimelineRedis2(_OwnershipAwareFakeRedis):
        def xadd(self, stream: str, fields: dict[str, str], **kwargs: Any) -> str:
            if stream == "agent:events":
                timeline2.append(f"EVENT:{fields.get('event_type')}")
            return super().xadd(stream, fields, **kwargs)

    store2 = _OrderedRecordingStore(timeline2, upload_delay_s=0.05, epoch=4)
    # Force approval on echo submit so approval resume hits Submitted immediately!
    policy = PolicyConfig(require_approval_patterns=[r"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"])
    worker2 = PatchCraftRedisWorker(
        redis_client=_TimelineRedis2(),
        consumer_name="worker-hitl",
        control_plane_url="http://mock-cp",
        checkpoint_store=store2,
        model_factory=lambda _c: _ScriptedModel(
            [
                'patchcraft-edit {"path": "app.py", "old_str": "return a - b", "new_str": "return a + b"}',
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        ),
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo2)),
    )
    start_cmd = TaskCommand(
        command_type=CommandType.START,
        task_id="task_order_hitl",
        tenant_id="tenant-a",
        repo_path=str(repo2),
        problem_statement="Fix add() with approval",
        policy=policy,
        limits=LimitsConfig(max_steps=8),
    )
    pause_res = worker2.handle_command(start_cmd)
    assert pause_res["exit_status"] == "WaitingApproval"
    assert "EVENT:TASK_FINISHED" not in timeline2

    resume_cmd = TaskCommand(
        command_type=CommandType.RESUME,
        task_id="task_order_hitl",
        tenant_id="tenant-a",
        repo_path=str(repo2),
        checkpoint_ref=pause_res["checkpoint_id"],
        approval_decision=ApprovalDecision(
            approval_id=pause_res["approval_id"],
            approved=True,
            comment="approved by alice",
        ),
        policy=policy,
        limits=LimitsConfig(max_steps=8),
    )
    res2 = worker2.handle_command(resume_cmd)
    assert res2["exit_status"] == "Submitted"
    idx_up2 = timeline2.index("UPLOAD:PATCH:verified=False")
    idx_fin2 = timeline2.index("EVENT:TASK_FINISHED")
    assert idx_up2 < idx_fin2, f"HITL resume uploaded patch AFTER TASK_FINISHED! timeline={timeline2}"


def test_f04_upload_failure_emits_task_failed_and_never_task_finished(tmp_path: Path) -> None:
    """P0 #2.1 & F04: Failed deliverable upload MUST emit TASK_FAILED, never TASK_FINISHED."""
    repo = tmp_path / "repo_fail_up"
    _init_git_repo(repo)
    timeline: list[str] = []
    redis_fake = _OwnershipAwareFakeRedis()
    store = _OrderedRecordingStore(timeline, fail_uploads_times=5, epoch=2)

    worker = PatchCraftRedisWorker(
        redis_client=redis_fake,
        consumer_name="worker-fail-up",
        control_plane_url="http://mock-cp",
        checkpoint_store=store,
        model_factory=lambda _c: _ScriptedModel(
            [
                'patchcraft-edit {"path": "app.py", "old_str": "return a - b", "new_str": "return a + b"}',
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        ),
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo)),
    )
    res = worker.handle_command(
        TaskCommand(
            command_type=CommandType.START,
            task_id="task_fail_upload",
            tenant_id="tenant-a",
            repo_path=str(repo),
            problem_statement="Fix add()",
            limits=LimitsConfig(max_steps=6),
        )
    )
    assert res["exit_status"] == "ArtifactDeliveryFailed"
    ev_types = [f["event_type"] for _, f in redis_fake.streams.get("agent:events", [])]
    assert "TASK_FAILED" in ev_types
    assert "TASK_FINISHED" not in ev_types


def test_f01_f02_two_worker_takeover_epoch_stamping_and_ownership_guarded_pel(tmp_path: Path) -> None:
    """P0 #2.2 + #2.3 + F01/F02: Stale Worker A loses PEL to B -> stops renewing, never ACKs B's message;
    Worker B continues strictly above lastSeqId with epoch=2 and worker_id='worker-B'."""
    repo = tmp_path / "repo_takeover"
    _init_git_repo(repo)
    redis_fake = _OwnershipAwareFakeRedis()
    msg_id = "100-0"
    redis_fake.pel_owner[msg_id] = "worker-A"

    # Worker A starts slow task; mid-flight PEL owner switches to worker-B!
    def _slow_model_factory(_cmd: TaskCommand) -> Any:
        class _SlowModel(_ScriptedModel):
            def query(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
                if self.calls == 0:
                    redis_fake.pel_owner[msg_id] = "worker-B"  # B reclaimed msg while A paused!
                    redis_fake.xclaim_calls.clear()  # Track any illegal post-takeover reclaim attempts
                    time.sleep(0.08)
                return super().query(messages)

        return _SlowModel(["echo step1", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"])

    store_a = _OrderedRecordingStore([], epoch=1, claim_last_seq=0)
    worker_a = PatchCraftRedisWorker(
        redis_client=redis_fake,
        consumer_name="worker-A",
        control_plane_url="http://mock-cp",
        checkpoint_store=store_a,
        lease_renew_interval_s=0.02,
        model_factory=_slow_model_factory,
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo)),
    )
    cmd = TaskCommand(
        command_type=CommandType.START,
        task_id="task_takeover",
        tenant_id="tenant-a",
        repo_path=str(repo),
        problem_statement="Fix add()",
        limits=LimitsConfig(max_steps=6),
    )
    ok_a = worker_a._process_stream_entry("agent:commands", msg_id, {"payload": cmd.model_dump_json()})
    assert ok_a is False
    # Worker A MUST NOT have stolen msg back via xclaim or ACKed B's message!
    assert redis_fake.pel_owner.get(msg_id) == "worker-B"
    assert ("agent:commands", msg_id) not in redis_fake.acked
    assert not any(c == "worker-A" for c, _ in redis_fake.xclaim_calls)

    # Worker B now claims epoch=2 with lastSeqId=5 -> its events start at seq_id=6 with execution_epoch=2 & worker_id='worker-B'!
    store_b = _OrderedRecordingStore([], epoch=2, claim_last_seq=5)
    worker_b = PatchCraftRedisWorker(
        redis_client=redis_fake,
        consumer_name="worker-B",
        control_plane_url="http://mock-cp",
        checkpoint_store=store_b,
        model_factory=lambda _c: _ScriptedModel(
            [
                'patchcraft-edit {"path": "app.py", "old_str": "return a - b", "new_str": "return a + b"}',
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        ),
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo)),
    )
    ok_b = worker_b._process_stream_entry("agent:commands", msg_id, {"payload": cmd.model_dump_json()})
    assert ok_b is True
    assert ("agent:commands", msg_id) in redis_fake.acked

    b_events = [
        AgentEvent.model_validate_json(f["payload"])
        for _, f in redis_fake.streams.get("agent:events", [])
        if f.get("worker_id") == "worker-B"
    ]
    assert len(b_events) >= 3
    assert b_events[0].seq_id == 6
    assert all(e.execution_epoch == 2 and e.worker_id == "worker-B" for e in b_events)


def test_f07_lease_claim_failure_causes_zero_llm_calls_and_zero_repo_edits(tmp_path: Path) -> None:
    """P0 #2.3 & F07: Transient or terminal lease claim failure executes 0 model calls and 0 edits."""
    repo = tmp_path / "repo_lease_fail"
    base_sha = _init_git_repo(repo)
    model_holder: list[_ScriptedModel] = []

    def _mf(_cmd: TaskCommand) -> _ScriptedModel:
        m = _ScriptedModel(["echo should-never-run"])
        model_holder.append(m)
        return m

    # Case 1: Transient network failure -> 0 calls, 0 edits, NOT acked & NOT DLQ'd!
    class _TransientFailStore:
        def claim_execution_lease(self, task_id: str, worker_id: str) -> int:
            raise requests.ConnectionError("control plane unreachable")

    redis_1 = _OwnershipAwareFakeRedis()
    redis_1.pel_owner["200-0"] = "worker-fail"
    w1 = PatchCraftRedisWorker(
        redis_client=redis_1,
        consumer_name="worker-fail",
        control_plane_url="http://mock-cp",
        checkpoint_store=_TransientFailStore(),
        lease_claim_retries=1,
        lease_claim_backoff_s=0.01,
        model_factory=_mf,
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo)),
    )
    cmd = TaskCommand(
        command_type=CommandType.START,
        task_id="task_no_lease",
        tenant_id="tenant-a",
        repo_path=str(repo),
        problem_statement="Fix",
        limits=LimitsConfig(max_steps=4),
    )
    assert w1._process_stream_entry("agent:commands", "200-0", {"payload": cmd.model_dump_json()}) is False
    assert len(model_holder) == 0
    assert export_git_patch(repo, base_ref=base_sha).is_empty is True
    assert ("agent:commands", "200-0") not in redis_1.acked
    assert "agent:commands:dlq" not in redis_1.streams

    # Case 2: HTTP 409 terminal rejection -> 0 calls, 0 edits, ACKed cleanly without DLQ!
    class _Terminal409Store:
        def claim_execution_lease(self, task_id: str, worker_id: str) -> int:
            resp = requests.Response()
            resp.status_code = 409
            raise requests.HTTPError("409 terminal", response=resp)

    redis_2 = _OwnershipAwareFakeRedis()
    redis_2.pel_owner["201-0"] = "worker-fail"
    w2 = PatchCraftRedisWorker(
        redis_client=redis_2,
        consumer_name="worker-fail",
        control_plane_url="http://mock-cp",
        checkpoint_store=_Terminal409Store(),
        model_factory=_mf,
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo)),
    )
    assert w2._process_stream_entry("agent:commands", "201-0", {"payload": cmd.model_dump_json()}) is False
    assert len(model_holder) == 0
    assert ("agent:commands", "201-0") in redis_2.acked
    assert "agent:commands:dlq" not in redis_2.streams


def test_f09_draining_worker_refuses_new_polls_and_reclaim_stale_pending() -> None:
    """P0 #2.6 & F09: Draining worker must NOT poll new tasks OR reclaim stale pending tasks."""
    redis_fake = _OwnershipAwareFakeRedis()
    worker = PatchCraftRedisWorker(redis_client=redis_fake, consumer_name="worker-drain")
    worker.draining = True

    assert worker.reclaim_stale_pending(min_idle_ms=1000, count=5) == 0
    assert worker.poll_once(block_ms=50, count=1) == 0
    assert redis_fake.xautoclaim_calls == 0
    assert redis_fake.xreadgroup_calls == 0


def test_f10_complete_git_patch_export_round_trip_new_delete_rename_binary_and_commit(tmp_path: Path) -> None:
    """P0 #2.5 & F10: Patch export against fixed base_commit captures new files, deletes, renames,
    binary files, and in-task commits, excludes internal artifacts, and replays identically on clean clone."""
    repo = tmp_path / "repo_export"
    base_sha = _init_git_repo(repo)

    # 1. Clean repo -> ok=True, is_empty=True
    empty_res = export_git_patch(repo, base_ref=base_sha)
    assert empty_res.ok is True and empty_res.is_empty is True

    # 2. Missing/non-git paths -> ok=False with explicit error
    assert export_git_patch(tmp_path / "missing_dir").ok is False
    plain_dir = tmp_path / "plain_dir"
    plain_dir.mkdir()
    assert export_git_patch(plain_dir).ok is False

    # 3. Perform rich multi-kind mutations + mid-task commit + internal ignored noise
    (repo / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-m", "mid-task agent commit"], cwd=str(repo), check=True, capture_output=True)

    (repo / "brand_new.py").write_text("VALUE = 'created'\n", encoding="utf-8")
    (repo / "legacy.py").unlink()
    (repo / "old_name.py").rename(repo / "renamed_name.py")
    bin_bytes = bytes([0x00, 0x89, 0x50, 0x4E, 0x47, 0xFF, 0x10, 0x20, 0x00, 0xAB])
    (repo / "asset.bin").write_bytes(bin_bytes)

    # Internal PatchCraft/Python noise MUST be excluded from exported patch
    (repo / ".patchcraft_backups").mkdir()
    (repo / ".patchcraft_backups" / "bak_1.txt").write_text("noise", encoding="utf-8")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "app.cpython-313.pyc").write_bytes(b"\x00\x01\x02")

    exp = export_git_patch(repo, base_ref=base_sha)
    assert exp.ok is True
    assert exp.is_empty is False
    assert exp.has_binary is True
    assert exp.base_commit == base_sha
    assert ".patchcraft_backups" not in exp.patch_text
    assert "__pycache__" not in exp.patch_text
    assert "brand_new.py" in exp.patch_text
    assert "app.py" in exp.patch_text

    # 4. Replay patch onto a brand-new isolated worktree checked out at base_sha -> byte-exact match!
    clean = tmp_path / "clean_replay"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(clean), base_sha],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )

    apply_proc = subprocess.run(
        ["git", "apply", "--binary", "-"],
        input=exp.patch_text.encode("utf-8"),
        cwd=str(clean),
        capture_output=True,
        check=False,
    )
    assert apply_proc.returncode == 0, apply_proc.stderr.decode("utf-8", errors="replace")
    assert (clean / "app.py").read_text(encoding="utf-8") == "def add(a, b):\n    return a + b\n"
    assert (clean / "brand_new.py").read_text(encoding="utf-8") == "VALUE = 'created'\n"
    assert not (clean / "legacy.py").exists()
    assert not (clean / "old_name.py").exists()
    assert (clean / "renamed_name.py").read_text(encoding="utf-8") == "def helper():\n    return 42\n"
    assert (clean / "asset.bin").read_bytes() == bin_bytes
    assert not (clean / ".patchcraft_backups").exists()


def test_f11_failed_verification_never_marks_verified_or_writes_episodic_memory(tmp_path: Path) -> None:
    """P0 #2.4 & F11: Failed independent verification must emit TASK_FAILED, never mark verified,
    and never write a success lesson into EpisodicMemoryStore."""
    repo = tmp_path / "repo_verify"
    _init_git_repo(repo)
    mem = EpisodicMemoryStore(tmp_path / "mem.jsonl")
    sink = InMemoryEventSink()

    # Verify via PatchCraftAgent directly with pre_finalize_hook returning verified=False, ok=False
    agent_fail = PatchCraftAgent(
        model=_ScriptedModel(
            [
                'patchcraft-edit {"path": "app.py", "old_str": "return a - b", "new_str": "return a * b"}',
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        ),
        env=LocalWorkspaceEnvironment(cwd=str(repo)),
        event_sink=sink,
        memory_store=mem,
        enable_episodic_memory=True,
        workspace_root_for_editor=str(repo),
        submission_guard=SubmissionGuardConfig(enabled=True),
        pre_finalize_hook=lambda _e: {
            "ok": False,
            "exit_status": "VerificationFailed",
            "reason": "holdout_test_failed",
            "verified": False,
        },
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent_fail.run("Fix add()")
    assert res["exit_status"] == "VerificationFailed"
    assert any(e.event_type == EventType.TASK_FAILED for e in sink.events)
    assert not any(e.event_type == EventType.TASK_FINISHED for e in sink.events)
    assert len(mem.load_all()) == 0

    # Also verify worker with failing patch_verifier uploads PATCH(verified=False) + VERIFICATION_REPORT(verified=False)
    redis_fake = _OwnershipAwareFakeRedis()
    store = _OrderedRecordingStore([], epoch=1)
    worker = PatchCraftRedisWorker(
        redis_client=redis_fake,
        consumer_name="worker-ver",
        control_plane_url="http://mock-cp",
        checkpoint_store=store,
        model_factory=lambda _c: _ScriptedModel(["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]),
        env_factory=lambda _c: LocalWorkspaceEnvironment(cwd=str(repo)),
        patch_verifier=lambda _cmd, _exp: {"verified": False, "exit_code": 1, "error": "assert add(2,3)==5 failed"},
    )
    w_res = worker.handle_command(
        TaskCommand(
            command_type=CommandType.START,
            task_id="task_ver_fail",
            tenant_id="tenant-a",
            repo_path=str(repo),
            problem_statement="Fix add()",
            limits=LimitsConfig(max_steps=4),
        )
    )
    assert w_res["exit_status"] == "VerificationFailed"
    patch_arts = [u for u in store.uploaded if u["artifact_type"] == "PATCH"]
    ver_arts = [u for u in store.uploaded if u["artifact_type"] == "VERIFICATION_REPORT"]
    assert len(patch_arts) == 1 and patch_arts[0]["verified"] is False
    assert len(ver_arts) == 1 and ver_arts[0]["verified"] is False
    assert ver_arts[0]["target_patch_sha256"] == patch_arts[0]["sha256Checksum"]
    ev_types = [f["event_type"] for _, f in redis_fake.streams.get("agent:events", [])]
    assert "TASK_FAILED" in ev_types and "TASK_FINISHED" not in ev_types


def test_p0_26_worker_cli_lifecycle_starts_and_stops_fleet_heartbeat(monkeypatch: Any) -> None:
    """P0 #2.6: Formal `patchcraft worker` CLI starts fleet heartbeat daemon and stops it cleanly on exit."""
    import redis as redis_mod
    from typer.testing import CliRunner

    from patchcraft.cli.main import app as cli_app
    from patchcraft.worker import PatchCraftRedisWorker as WorkerCls

    lifecycle_events: list[str] = []

    class _DummyRedis:
        def xgroup_create(self, *args: Any, **kwargs: Any) -> None:
            lifecycle_events.append("ensure_group")

    def _fake_start(self: Any, *, interval_s: float = 15.0, timeout_sec: float = 5.0) -> Any:
        lifecycle_events.append(f"start_hb:{self.consumer_name}:{interval_s}")
        return None

    def _fake_stop(self: Any, *, join_timeout_s: float = 2.0) -> None:
        lifecycle_events.append(f"stop_hb:{self.consumer_name}")

    def _fake_poll(self: Any, **kwargs: Any) -> int:
        lifecycle_events.append("poll")
        raise KeyboardInterrupt()

    monkeypatch.setattr(redis_mod.Redis, "from_url", classmethod(lambda cls, *a, **kw: _DummyRedis()))
    monkeypatch.setattr(WorkerCls, "start_fleet_heartbeat_loop", _fake_start)
    monkeypatch.setattr(WorkerCls, "stop_fleet_heartbeat_loop", _fake_stop)
    monkeypatch.setattr(WorkerCls, "reclaim_stale_pending", lambda self, **kw: 0)
    monkeypatch.setattr(WorkerCls, "poll_once", _fake_poll)

    res = CliRunner().invoke(
        cli_app,
        [
            "worker",
            "--consumer-name",
            "cli-worker-2",
            "--control-plane-url",
            "http://cp.local:8080",
            "--heartbeat-interval",
            "5",
        ],
    )
    assert res.exit_code == 0, res.output
    assert lifecycle_events == ["ensure_group", "start_hb:cli-worker-2:5.0", "poll", "stop_hb:cli-worker-2"]
