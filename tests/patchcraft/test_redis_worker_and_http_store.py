from __future__ import annotations

from pathlib import Path
from typing import Any

from minisweagent.exceptions import Submitted
from minisweagent.models.test_models import DeterministicModel, make_output

from patchcraft.checkpoint import HttpCheckpointStore, LocalFileCheckpointStore
from patchcraft.contracts import (
    AgentEvent,
    ApprovalDecision,
    CheckpointState,
    CommandType,
    EventType,
    PolicyConfig,
    TaskCommand,
    TaskStatus,
)
from patchcraft.environments import LocalWorkspaceEnvironment
from patchcraft.sinks import RedisStreamEventSink
from patchcraft.worker import PatchCraftRedisWorker


class FakeRedisClient:
    """In-memory subset of redis.Redis supporting Streams & Consumer Groups for unit tests."""

    def __init__(self) -> None:
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self.groups: dict[tuple[str, str], int] = {}
        self.acked: list[tuple[str, str, str]] = []
        self._id_counter = 0

    def xgroup_create(self, name: str, groupname: str, id: str = "0", mkstream: bool = False) -> None:
        if (name, groupname) in self.groups:
            raise RuntimeError("BUSYGROUP Consumer Group name already exists")
        if mkstream:
            self.streams.setdefault(name, [])
        self.groups[(name, groupname)] = 0

    def xadd(self, name: str, fields: dict[str, str], maxlen: int | None = None, approximate: bool = True) -> str:
        self._id_counter += 1
        msg_id = f"{self._id_counter}-0"
        self.streams.setdefault(name, []).append((msg_id, dict(fields)))
        return msg_id

    def xreadgroup(
        self,
        groupname: str,
        consumername: str,
        streams: dict[str, str],
        count: int = 1,
        block: int = 0,
    ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]:
        out = []
        for stream_name in streams:
            cursor = self.groups.get((stream_name, groupname), 0)
            entries = self.streams.get(stream_name, [])[cursor : cursor + count]
            if entries:
                self.groups[(stream_name, groupname)] = cursor + len(entries)
                out.append((stream_name, entries))
        return out

    def xack(self, name: str, groupname: str, *ids: str) -> int:
        for msg_id in ids:
            self.acked.append((name, groupname, msg_id))
        return len(ids)


class FakeHttpSession:
    def __init__(self) -> None:
        self.db: dict[tuple[str, str], str] = {}
        self.latest: dict[str, str] = {}

    class Resp:
        def __init__(self, status_code: int, text: str = "", json_body: Any = None) -> None:
            self.status_code = status_code
            self.text = text
            self._json = json_body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> Any:
            return self._json

    def post(self, url: str, data: str, headers: dict[str, str], timeout: int = 15) -> FakeHttpSession.Resp:
        state = CheckpointState.model_validate_json(data)
        self.db[(state.task_id, state.checkpoint_id)] = data
        self.latest[state.task_id] = state.checkpoint_id
        return self.Resp(201, text='{"ok": true}')

    def get(self, url: str, headers: dict[str, str], timeout: int = 15) -> FakeHttpSession.Resp:
        parts = url.rstrip("/").split("/")
        if parts[-1] == "latest":
            task_id = parts[-3]
            cid = self.latest.get(task_id)
            if not cid:
                return self.Resp(404)
            return self.Resp(200, text=self.db[(task_id, cid)])
        if parts[-1] == "checkpoints":
            task_id = parts[-2]
            ids = sorted(cid for (tid, cid) in self.db if tid == task_id)
            return self.Resp(200, json_body={"checkpoint_ids": ids})
        task_id, cid = parts[-3], parts[-1]
        if (task_id, cid) not in self.db:
            return self.Resp(404)
        return self.Resp(200, text=self.db[(task_id, cid)])


def test_http_checkpoint_store_roundtrip() -> None:
    session = FakeHttpSession()
    store = HttpCheckpointStore("http://craft-runtime:8080", auth_token="secret", session=session)
    assert store.load_latest("task_http_1") is None

    state = CheckpointState(
        task_id="task_http_1",
        checkpoint_id="ckpt_0001_aaaa",
        step_count=1,
        seq_id=4,
        status=TaskStatus.RUNNING,
        messages=[{"role": "system", "content": "sys"}],
    )
    store.save(state)

    loaded = store.load("task_http_1", "ckpt_0001_aaaa")
    assert loaded.checkpoint_id == "ckpt_0001_aaaa"
    assert store.load_latest("task_http_1") is not None
    assert store.list_checkpoints("task_http_1") == ["ckpt_0001_aaaa"]


def test_redis_worker_start_suspend_and_resume_end_to_end(tmp_path: Path) -> None:
    redis = FakeRedisClient()
    store = LocalFileCheckpointStore(tmp_path / "ckpts")

    class FakeEnv:
        config: dict[str, Any] = {"cwd": "/workspace"}
        executed: list[str] = []

        def execute(self, action: dict, cwd: str = "") -> dict[str, Any]:
            cmd = str(action.get("command", ""))
            self.executed.append(cmd)
            if cmd == "submit:done":
                raise Submitted(
                    {"role": "exit", "content": "done", "extra": {"exit_status": "Submitted", "submission": "done"}}
                )
            return {"output": f"ran:{cmd}", "returncode": 0, "exception_info": ""}

        def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
            return {"cwd": "/workspace", **kwargs}

        def serialize(self) -> dict[str, Any]:
            return {}

    env = FakeEnv()
    model_queue = [
        DeterministicModel(outputs=[make_output("Need push", [{"command": "git push origin fix"}], cost=0.1)]),
        DeterministicModel(outputs=[make_output("Submit", [{"command": "submit:done"}], cost=0.1)]),
    ]

    worker = PatchCraftRedisWorker(
        redis_client=redis,
        checkpoint_store=store,
        model_factory=lambda _cmd: model_queue.pop(0),
        env_factory=lambda _cmd: env,
    )
    worker.ensure_consumer_group()

    # 1. CraftRuntime dispatches START command
    start_cmd = TaskCommand(
        command_type=CommandType.START,
        task_id="task_redis_1",
        tenant_id="tenant_a",
        problem_statement="Fix and push",
        policy=PolicyConfig(require_approval_patterns=[r"git\s+push"]),
    )
    redis.xadd("agent:commands", {"payload": start_cmd.model_dump_json()})
    assert worker.poll_once() == 1

    # Verify APPROVAL_REQUIRED was published to Redis Stream
    stream_entries = redis.streams["agent:events:task_redis_1"]
    parsed_events = [AgentEvent.model_validate_json(fields["payload"]) for _, fields in stream_entries]
    approval_ev = next(e for e in parsed_events if e.event_type == EventType.APPROVAL_REQUIRED)
    ckpt_id = approval_ev.payload["checkpoint_id"]
    approval_id = approval_ev.payload["approval_id"]

    # 2. CraftRuntime dispatches RESUME command after human approves
    resume_cmd = TaskCommand(
        command_type=CommandType.RESUME,
        task_id="task_redis_1",
        tenant_id="tenant_a",
        checkpoint_ref=ckpt_id,
        approval_decision=ApprovalDecision(approval_id=approval_id, approved=True, reviewer_id="alice"),
    )
    redis.xadd("agent:commands", {"payload": resume_cmd.model_dump_json()})
    assert worker.poll_once() == 1
    assert len(redis.acked) == 2

    all_events = [AgentEvent.model_validate_json(fields["payload"]) for _, fields in redis.streams["agent:events:task_redis_1"]]
    assert [e.seq_id for e in all_events] == list(range(1, len(all_events) + 1))
    assert all_events[-1].event_type == EventType.TASK_FINISHED


def test_local_workspace_environment_executes_and_submits(tmp_path: Path) -> None:
    env = LocalWorkspaceEnvironment(cwd=str(tmp_path))
    res = env.execute({"command": "echo hello_patchcraft"})
    assert res["returncode"] == 0
    assert "hello_patchcraft" in res["output"]

    # 1. Single-line submission
    try:
        env.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})
        raised = False
    except Submitted:
        raised = True
    assert raised is True

    # 2. Multiline submission prose must work identically under Linux/Git Bash without executing line 2 as a binary
    try:
        env.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nFixed race condition in OrderService"})
        raised_multi = False
        sub_text = ""
    except Submitted as exc:
        raised_multi = True
        sub_text = str(exc.messages[-1]["extra"]["submission"])
    assert raised_multi is True
    assert "Fixed race condition in OrderService" in sub_text

    # 3. Standard shell-chained echo submission also works
    try:
        env.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && echo Done"})
        raised_chain = False
    except Submitted:
        raised_chain = True
    assert raised_chain is True

    # 4. Non-matching marker does not spuriously submit
    non_sub = env.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT_EXTRA"})
    assert non_sub["returncode"] == 0


def test_redis_stream_event_sink_emits_expected_fields() -> None:
    redis = FakeRedisClient()
    sink = RedisStreamEventSink(redis)
    ev = AgentEvent(task_id="t1", seq_id=1, step_count=0, event_type=EventType.TASK_STARTED, payload={"a": 1})
    sink.emit(ev)
    assert "agent:events:t1" in redis.streams
    _, fields = redis.streams["agent:events:t1"][0]
    assert fields["seq_id"] == "1"
    assert fields["event_type"] == "TASK_STARTED"
