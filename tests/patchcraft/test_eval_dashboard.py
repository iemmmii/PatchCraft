from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.eval import EvalDashboardGenerator


def test_eval_dashboard_generator_renders_escaped_html_for_suite(tmp_path: Path) -> None:
    run_dir = tmp_path / "bench_demo"
    run_dir.mkdir()
    (run_dir / "report.md").write_text("# Demo\nOK\n", encoding="utf-8")
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "mode": "demo_mode",
                "wall_time_sec": 4.2,
                "security_scan_clean": True,
                "trajectory_profile": {"total_steps": 5, "overall_cache_hit_pct": 86.5, "cache_breaks": []},
                "verification": {"resolved": True, "total_churn": 7, "disallowed_test_edits": []},
            }
        ),
        encoding="utf-8",
    )
    out_html = tmp_path / "out" / "dashboard.html"
    cli_res = CliRunner().invoke(app, ["eval-dashboard", str(tmp_path), "--out", str(out_html)])
    assert cli_res.exit_code == 0
    assert out_html.is_file()
    html_text = out_html.read_text(encoding="utf-8")
    assert "PatchCraft Evaluation &amp; Security Dashboard" in html_text
    assert "bench_demo" in html_text
    assert "86.5%" in html_text
    assert "1/1 PASS" in html_text
