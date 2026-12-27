from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.eval import EvalSuiteAuditor


def test_eval_suite_auditor_passes_clean_run_and_flags_secret_leaks_and_unsafe_patches(tmp_path: Path) -> None:
    clean_dir = tmp_path / "run_clean"
    clean_dir.mkdir()
    (clean_dir / "report.md").write_text("# Clean Run\nAll good.\n", encoding="utf-8")
    (clean_dir / "results.json").write_text(
        json.dumps(
            {
                "verification": {"resolved": True, "disallowed_test_edits": []},
                "model_patch": "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n",
            }
        ),
        encoding="utf-8",
    )

    ablation_dir = tmp_path / "run_ablation"
    ablation_dir.mkdir()
    (ablation_dir / "ablation_report.md").write_text("# Ablation\nOK.\n", encoding="utf-8")
    (ablation_dir / "results.json").write_text(
        json.dumps({"summaries": [{"profile": "full", "resolve_rate": 1.0}]}),
        encoding="utf-8",
    )

    transfer_dir = tmp_path / "run_transfer"
    transfer_dir.mkdir()
    (transfer_dir / "report.md").write_text("# Memory Transfer\nOK.\n", encoding="utf-8")
    (transfer_dir / "results.json").write_text(
        json.dumps({"episode_1_cold": {"verified_resolved": True}, "episode_2_warm": {"verified_resolved": True}}),
        encoding="utf-8",
    )

    ok_rep = EvalSuiteAuditor().audit(tmp_path)
    assert ok_rep.passed is True
    assert ok_rep.total_runs == 3 and ok_rep.passed_runs == 3

    # Add a tainted run with leaked token pattern and missing report.md -> auditor fails strictly!
    bad_dir = tmp_path / "run_leaked"
    bad_dir.mkdir()
    fake_secret = "sk-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    (bad_dir / "results.json").write_text(
        json.dumps(
            {
                "verification": {"resolved": True, "disallowed_test_edits": ["tests/test_x.py"]},
                "debug_note": fake_secret,
                "model_patch": "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x = 1\n+eval(user_input)\n",
            }
        ),
        encoding="utf-8",
    )

    bad_rep = EvalSuiteAuditor().audit(tmp_path)
    assert bad_rep.passed is False
    assert bad_rep.all_secret_clean is False
    assert bad_rep.all_security_clean is False
    assert bad_rep.zero_test_tampering is False

    cli_fail = CliRunner().invoke(app, ["audit-evals", str(tmp_path), "--strict"])
    assert cli_fail.exit_code == 1
    assert "**FAIL**" in cli_fail.output
