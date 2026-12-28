from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.eval import RegressionGatePolicy, TrajectoryRegressionGate


def test_trajectory_regression_gate_passes_improvements_and_blocks_policy_regressions(tmp_path: Path) -> None:
    base_file = tmp_path / "baseline.json"
    good_file = tmp_path / "candidate_good.json"
    bad_file = tmp_path / "candidate_bad.json"
    ndjson_file = tmp_path / "craft_export.ndjson"

    base_file.write_text(
        json.dumps(
            {
                "verification": {"resolved": True, "total_churn": 12},
                "security_scan_clean": True,
                "trajectory_profile": {
                    "total_steps": 6,
                    "cost_usd": 0.0010,
                    "prompt_tokens": 10000,
                    "cached_tokens": 8500,
                    "overall_cache_hit_pct": 85.0,
                    "cache_breaks": [],
                },
            }
        ),
        encoding="utf-8",
    )
    good_file.write_text(
        json.dumps(
            {
                "verification": {"resolved": True, "total_churn": 10},
                "security_scan_clean": True,
                "trajectory_profile": {
                    "total_steps": 5,
                    "cost_usd": 0.0009,
                    "prompt_tokens": 9000,
                    "cached_tokens": 8100,
                    "overall_cache_hit_pct": 90.0,
                    "cache_breaks": [],
                },
            }
        ),
        encoding="utf-8",
    )
    bad_file.write_text(
        json.dumps(
            {
                "verification": {"resolved": True, "total_churn": 40},
                "security_scan_clean": False,
                "trajectory_profile": {
                    "total_steps": 12,
                    "cost_usd": 0.0020,
                    "prompt_tokens": 12000,
                    "cached_tokens": 6000,
                    "overall_cache_hit_pct": 50.0,
                    "cache_breaks": [{"turn_index": 4, "reason": "prefix_mutated"}],
                },
            }
        ),
        encoding="utf-8",
    )
    # CraftRuntime NDJSON interop export (exact AgentEvent contract emitted by GET /api/tasks/{id}/events/export)
    ndjson_lines = [
        json.dumps({"task_id": "t_nd", "seq_id": 1, "step_count": 1, "event_type": "TASK_STARTED", "timestamp": "2026-12-28T00:00:00Z", "payload": {}}),
        json.dumps({"task_id": "t_nd", "seq_id": 2, "step_count": 4, "event_type": "TOOL_CALL", "timestamp": "2026-12-28T00:00:01Z", "payload": {"tool_name": "call_graph"}}),
        json.dumps(
            {
                "task_id": "t_nd",
                "seq_id": 3,
                "step_count": 5,
                "event_type": "TASK_FINISHED",
                "timestamp": "2026-12-28T00:00:02Z",
                "payload": {
                    "exit_status": "Submitted",
                    "metrics": {"prompt_tokens": 10000, "cached_tokens": 8600, "completion_tokens": 300, "cost_usd": 0.0008},
                },
            }
        ),
    ]
    ndjson_file.write_text("\n".join(ndjson_lines) + "\n", encoding="utf-8")

    gate = TrajectoryRegressionGate(RegressionGatePolicy(max_step_delta=2, max_cost_delta_pct=25.0, max_kv_cache_drop_pp=5.0, max_churn_delta=10))
    ok = gate.evaluate(base_file, good_file)
    assert ok.passed is True
    assert ok.violations == []
    assert "**PASS**" in ok.render_markdown()

    # Cross-format CraftRuntime NDJSON candidate vs JSON baseline
    nd_ok = gate.evaluate(base_file, ndjson_file)
    assert nd_ok.passed is True

    # Multiple violations caught simultaneously
    fail = gate.evaluate(base_file, bad_file)
    assert fail.passed is False
    violated_rules = {v.rule for v in fail.violations}
    assert violated_rules == {
        "require_security_clean",
        "require_zero_cache_breaks",
        "max_step_delta",
        "max_cost_delta_pct",
        "max_kv_cache_drop_pp",
        "max_churn_delta",
    }

    cli_ok = CliRunner().invoke(app, ["check-regression", str(base_file), str(good_file)])
    assert cli_ok.exit_code == 0
    cli_fail = CliRunner().invoke(app, ["check-regression", str(base_file), str(bad_file), "--max-churn-delta", "10"])
    assert cli_fail.exit_code == 1
    assert "**FAIL**" in cli_fail.output
