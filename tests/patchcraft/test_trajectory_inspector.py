from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.contracts.checkpoint import (
    CheckpointState,
    ExternalizedOutputRef,
    RunMetrics,
    TaskStatus,
    TodoItem,
    TodoStatus,
)
from patchcraft.contracts.events import AgentEvent, EventType
from patchcraft.eval import TrajectoryAnalyzer


def test_trajectory_analyzer_detects_kv_cache_breaks_and_profiles_checkpoint(tmp_path: Path) -> None:
    ckpt = CheckpointState(
        task_id="task_cache_diag",
        checkpoint_id="ckpt_0003_aaaa1111",
        step_count=3,
        seq_id=10,
        status=TaskStatus.COMPLETED,
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "fix bug"},
            {
                "role": "assistant",
                "content": "turn 1",
                "extra": {
                    "actions": [{"command": "patchcraft-find-symbol cancelOrder"}],
                    "response": {"usage": {"prompt_tokens": 1000, "completion_tokens": 120, "prompt_tokens_details": {"cached_tokens": 0}}},
                },
            },
            {
                "role": "assistant",
                "content": "turn 2",
                "extra": {
                    "actions": [{"command": "patchcraft-edit ..."}],
                    "response": {"usage": {"prompt_tokens": 1500, "completion_tokens": 200, "prompt_tokens_details": {"cached_tokens": 1200}}},
                },
            },
            {
                "role": "assistant",
                "content": "turn 3 (prefix accidentally mutated!)",
                "extra": {
                    "actions": [{"command": "pytest -q"}],
                    "response": {"usage": {"prompt_tokens": 1800, "completion_tokens": 90, "prompt_tokens_details": {"cached_tokens": 0}}},
                },
            },
        ],
        todo_items=[
            TodoItem(id="1", content="Locate bug", status=TodoStatus.DONE),
            TodoItem(id="2", content="Add test", status=TodoStatus.IN_PROGRESS),
        ],
        externalized_outputs={
            "out_1": ExternalizedOutputRef(
                ref_id="out_1",
                path_in_sandbox=".patchcraft_outputs/out_1.log",
                total_lines=300,
                total_chars=12000,
                summary="300 lines",
            )
        },
        metrics=RunMetrics(cost_usd=0.0042, compaction_count=1, doom_loop_triggers=1),
    )
    ckpt_file = tmp_path / "ckpt.json"
    ckpt_file.write_text(ckpt.model_dump_json(indent=2), encoding="utf-8")

    report = TrajectoryAnalyzer().analyze_file(ckpt_file)
    assert report.source_kind == "checkpoint"
    assert report.task_id == "task_cache_diag"
    assert len(report.turns) == 3
    assert report.prompt_tokens == 4300
    assert report.cached_tokens == 1200
    assert report.todos_done == 1
    assert report.todos_total == 2
    assert report.externalized_chars_saved == 12000
    # Turn 2 had 80.0% cache hit -> Turn 3 dropped to 0.0% => flagged!
    assert len(report.cache_breaks) == 1
    assert report.cache_breaks[0].turn_index == 3
    assert report.cache_breaks[0].drop_pp == 80.0

    md = report.render_markdown()
    assert "KV-Cache Break Alerts" in md
    assert "patchcraft-find-symbol cancelOrder" in md


def test_trajectory_analyzer_profiles_jsonl_event_log_and_cli_inspect(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    events = [
        AgentEvent(task_id="task_ev_1", seq_id=1, step_count=0, event_type=EventType.TASK_STARTED, timestamp=t0, payload={"mode": "fresh"}),
        AgentEvent(
            task_id="task_ev_1",
            seq_id=2,
            step_count=1,
            event_type=EventType.OUTPUT_EXTERNALIZED,
            timestamp=t0 + timedelta(seconds=2),
            payload={"chars_saved": 9500},
        ),
        AgentEvent(
            task_id="task_ev_1",
            seq_id=3,
            step_count=1,
            event_type=EventType.APPROVAL_REQUIRED,
            timestamp=t0 + timedelta(seconds=5),
            payload={"approval_id": "appr_1"},
        ),
        AgentEvent(
            task_id="task_ev_1",
            seq_id=4,
            step_count=1,
            event_type=EventType.TASK_STARTED,
            timestamp=t0 + timedelta(seconds=25),
            payload={"mode": "resume"},
        ),
        AgentEvent(
            task_id="task_ev_1",
            seq_id=6,  # intentional gap 4 -> 6 to test anomaly detector
            step_count=2,
            event_type=EventType.TASK_FINISHED,
            timestamp=t0 + timedelta(seconds=30),
            payload={"metrics": {"prompt_tokens": 2000, "cached_tokens": 1500, "completion_tokens": 300, "cost_usd": 0.002}},
        ),
    ]
    jsonl_file = tmp_path / "events.jsonl"
    jsonl_file.write_text("\n".join(e.model_dump_json() for e in events) + "\n", encoding="utf-8")

    report = TrajectoryAnalyzer().analyze_file(jsonl_file)
    assert report.source_kind == "event_log"
    assert report.status == "COMPLETED"
    assert report.wall_duration_sec == 30.0
    assert report.hitl_wait_sec == 20.0
    assert report.externalized_chars_saved == 9500
    assert report.overall_cache_hit_pct == 75.0
    assert report.seq_monotonic_ok is False
    assert any("Sequence gap" in a for a in report.seq_anomalies)

    cli_res = CliRunner().invoke(app, ["inspect", str(jsonl_file)])
    assert cli_res.exit_code == 0
    assert "PatchCraft Trajectory Forensic Report" in cli_res.stdout
    assert "HITL Wait" in cli_res.stdout
