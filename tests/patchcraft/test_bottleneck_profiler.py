from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.eval import TrajectoryBottleneckAnalyzer


def test_trajectory_bottleneck_analyzer_grades_cache_and_surfaces_hot_turns(tmp_path: Path) -> None:
    ndjson = tmp_path / "run.ndjson"
    ndjson.write_text(
        "\n".join(
            [
                json.dumps({"task_id": "t_prof", "seq_id": 1, "step_count": 1, "event_type": "TASK_STARTED", "timestamp": "2027-01-02T00:00:00Z", "payload": {}}),
                json.dumps({"task_id": "t_prof", "seq_id": 2, "step_count": 2, "event_type": "TOOL_RESULT", "timestamp": "2027-01-02T00:00:01Z", "payload": {"returncode": 1}}),
                json.dumps({"task_id": "t_prof", "seq_id": 3, "step_count": 3, "event_type": "TOOL_RESULT", "timestamp": "2027-01-02T00:00:02Z", "payload": {"returncode": 1}}),
                json.dumps({"task_id": "t_prof", "seq_id": 4, "step_count": 4, "event_type": "TOOL_RESULT", "timestamp": "2027-01-02T00:00:03Z", "payload": {"returncode": 1}}),
                json.dumps(
                    {
                        "task_id": "t_prof",
                        "seq_id": 5,
                        "step_count": 5,
                        "event_type": "TASK_FINISHED",
                        "timestamp": "2027-01-02T00:00:04Z",
                        "payload": {
                            "exit_status": "Submitted",
                            "metrics": {"prompt_tokens": 10000, "cached_tokens": 8800, "completion_tokens": 400, "cost_usd": 0.0008},
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rep = TrajectoryBottleneckAnalyzer().analyze_file(ndjson)
    assert rep.task_id == "t_prof"
    assert rep.cache_efficiency_grade == "A"
    assert rep.uncached_prompt_tokens == 1200
    assert rep.failed_tool_calls == 3
    assert any("non-zero tool calls" in r for r in rep.recommendations)

    cli_res = CliRunner().invoke(app, ["profile-run", str(ndjson), "--json"])
    assert cli_res.exit_code == 0
    assert json.loads(cli_res.output)["cache_efficiency_grade"] == "A"
