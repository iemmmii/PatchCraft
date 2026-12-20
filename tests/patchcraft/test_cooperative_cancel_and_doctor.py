from __future__ import annotations

from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from minisweagent.models.test_models import DeterministicModel, make_output

from patchcraft import EventType, HttpCheckpointStore, InMemoryEventSink, LocalFileCheckpointStore, PatchCraftAgent, TaskStatus
from patchcraft.cli.main import app


class _DummyEnv:
    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.commands: list[str] = []

    def execute(self, action: dict, cwd: str = "") -> dict[str, Any]:
        cmd = str(action.get("command", ""))
        self.commands.append(cmd)
        return {"output": f"ran: {cmd}", "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return dict(kwargs)

    def serialize(self) -> dict[str, Any]:
        return {}


def test_cooperative_cancellation_aborts_before_next_llm_call_with_zero_wasted_tokens(tmp_path: Path) -> None:
    checks = {"count": 0}

    def cancel_after_step_one() -> bool:
        checks["count"] += 1
        # Allow step 1, signal CANCELLED right before step 2!
        return checks["count"] >= 2

    model = DeterministicModel(
        outputs=[
            make_output("Step 1 inspect", [{"command": "ls"}], cost=0.02),
            make_output("Step 2 MUST NEVER RUN", [{"command": "echo should_not_execute"}], cost=0.99),
        ]
    )
    env = _DummyEnv()
    sink = InMemoryEventSink()
    store = LocalFileCheckpointStore(tmp_path / "ckpts")

    agent = PatchCraftAgent(
        model=model,
        env=env,
        event_sink=sink,
        checkpoint_store=store,
        cancellation_checker=cancel_after_step_one,
        task_id="task_cancel_coop",
        step_limit=5,
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent.run("long running task")

    assert res["exit_status"] == "Cancelled"
    # Strictly 1 LLM call executed; step 2 ($0.99) was NEVER invoked!
    assert agent.n_calls == 1
    assert len(env.commands) == 1
    latest = store.load_latest("task_cancel_coop")
    assert latest is not None
    assert latest.status == TaskStatus.FAILED
    assert any(e.event_type == EventType.TASK_FAILED and e.payload.get("exit_status") == "Cancelled" for e in sink.events)


def test_http_checkpoint_store_heartbeat_and_cancel_probe() -> None:
    class _StubResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict[str, Any]:
            return self._payload

    class _StubSession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def get(self, url: str, headers: dict, timeout: int) -> _StubResp:
            self.calls.append(("GET", url))
            return _StubResp(200, {"cancel_requested": True, "status": "CANCELLED"})

        def post(self, url: str, headers: dict, timeout: int) -> _StubResp:
            self.calls.append(("POST", url))
            return _StubResp(200, {"cancel_requested": False, "status": "RUNNING"})

    sess = _StubSession()
    store = HttpCheckpointStore("http://craft.local:8080", internal_token="secret", session=sess)
    assert store.send_heartbeat("task_1") is False
    assert store.is_task_cancelled("task_1") is True
    assert sess.calls == [
        ("POST", "http://craft.local:8080/internal/tasks/task_1/heartbeat"),
        ("GET", "http://craft.local:8080/internal/tasks/task_1/status"),
    ]


def test_patchcraft_doctor_cli_reports_environment_health() -> None:
    res = CliRunner().invoke(app, ["doctor"])
    assert res.exit_code == 0
    assert "PatchCraft Doctor" in res.stdout
    assert "Tree-sitter" in res.stdout
    assert "Python" in res.stdout
