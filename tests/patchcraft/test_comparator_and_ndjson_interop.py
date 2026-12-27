from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.eval import RunComparator, TrajectoryAnalyzer


def test_run_comparator_detects_improvement_regression_and_cli_diff_runs(tmp_path: Path) -> None:
    base_file = tmp_path / "base_results.json"
    cand_better = tmp_path / "cand_better.json"
    cand_regressed = tmp_path / "cand_regressed.json"

    base_file.write_text(
        json.dumps(
            {
                "exit_status": "Submitted",
                "wall_time_sec": 18.0,
                "security_scan_clean": True,
                "verification": {"resolved": True, "total_churn": 24},
                "trajectory_profile": {
                    "total_steps": 10,
                    "cost_usd": 0.0020,
                    "prompt_tokens": 20000,
                    "cached_tokens": 14000,
                    "overall_cache_hit_pct": 70.0,
                    "cache_breaks": [],
                },
            }
        ),
        encoding="utf-8",
    )
    cand_better.write_text(
        json.dumps(
            {
                "exit_status": "Submitted",
                "wall_time_sec": 9.5,
                "security_scan_clean": True,
                "verification": {"resolved": True, "total_churn": 8},
                "trajectory_profile": {
                    "total_steps": 6,
                    "cost_usd": 0.0011,
                    "prompt_tokens": 12000,
                    "cached_tokens": 10200,
                    "overall_cache_hit_pct": 85.0,
                    "cache_breaks": [],
                },
            }
        ),
        encoding="utf-8",
    )
    cand_regressed.write_text(
        json.dumps(
            {
                "exit_status": "LimitsExceeded",
                "wall_time_sec": 30.0,
                "security_scan_clean": True,
                "verification": {"resolved": False, "total_churn": 40},
                "trajectory_profile": {
                    "total_steps": 15,
                    "cost_usd": 0.0040,
                    "prompt_tokens": 30000,
                    "cached_tokens": 15000,
                    "overall_cache_hit_pct": 50.0,
                    "cache_breaks": [],
                },
            }
        ),
        encoding="utf-8",
    )

    comp = RunComparator()
    improved = comp.compare(base_file, cand_better)
    assert improved.verdict == "IMPROVED"
    assert improved.delta_steps == -4
    assert improved.delta_kv_cache_pp == 15.0
    assert improved.delta_churn == -16
    assert "**IMPROVED**" in improved.render_markdown()

    regressed = comp.compare(base_file, cand_regressed)
    assert regressed.verdict == "REGRESSED"
    assert any("resolution regressed" in r for r in regressed.reasons)

    cli_ok = CliRunner().invoke(app, ["diff-runs", str(base_file), str(cand_better), "--json"])
    assert cli_ok.exit_code == 0, cli_ok.output
    assert json.loads(cli_ok.output)["verdict"] == "IMPROVED"

    cli_fail = CliRunner().invoke(
        app, ["diff-runs", str(base_file), str(cand_regressed), "--fail-on-regression"]
    )
    assert cli_fail.exit_code == 1


def test_trajectory_analyzer_natively_parses_craftruntime_ndjson_export(tmp_path: Path) -> None:
    ndjson_file = tmp_path / "task_java_export.ndjson"
    lines = [
        json.dumps(
            {
                "schema_version": "1.0",
                "task_id": "task_java_1",
                "seq_id": 1,
                "step_count": 0,
                "event_type": "TASK_STARTED",
                "timestamp": "2026-12-27T05:00:00Z",
                "payload": {"mode": "fresh"},
            }
        ),
        json.dumps(
            {
                "schema_version": "1.0",
                "task_id": "task_java_1",
                "seq_id": 2,
                "step_count": 1,
                "event_type": "TOOL_CALL",
                "timestamp": "2026-12-27T05:00:02Z",
                "payload": {"tool_name": "bash", "command": "pytest -q"},
            }
        ),
        json.dumps(
            {
                "schema_version": "1.0",
                "task_id": "task_java_1",
                "seq_id": 3,
                "step_count": 2,
                "event_type": "TASK_FINISHED",
                "timestamp": "2026-12-27T05:00:05Z",
                "payload": {
                    "exit_status": "Submitted",
                    "metrics": {
                        "prompt_tokens": 5000,
                        "cached_tokens": 4200,
                        "completion_tokens": 300,
                        "cost_usd": 0.0005,
                    },
                },
            }
        ),
    ]
    ndjson_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = TrajectoryAnalyzer().analyze_file(ndjson_file)
    assert report.source_kind == "event_log"
    assert report.task_id == "task_java_1"
    assert report.status == "COMPLETED"
    assert report.total_events == 3
    assert report.seq_monotonic_ok is True
    assert report.overall_cache_hit_pct == 84.0
    assert report.wall_duration_sec == 5.0
