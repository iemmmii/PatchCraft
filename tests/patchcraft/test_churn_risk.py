from __future__ import annotations

import json
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.codebase import GitChurnRiskAnalyzer
from patchcraft.tools.native_tools import NativeToolSchemaRegistry


def test_git_churn_risk_ranks_fix_dense_hotspots_above_stable_files(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@test.local"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=str(tmp_path), check=True)

    stable = tmp_path / "stable.py"
    hot = tmp_path / "hot_engine.py"
    stable.write_text("def noop():\n    return 1\n", encoding="utf-8")
    hot.write_text("def a(): return 1\ndef b(): return 2\ndef c(): return 3\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "chore: initial import"], cwd=str(tmp_path), check=True, capture_output=True)

    for idx in range(3):
        hot.write_text(
            f"def a(): return {idx}\ndef b(): return {idx + 1}\ndef c(): return {idx + 2}\ndef d_{idx}(): return {idx}\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "add", "hot_engine.py"], cwd=str(tmp_path), check=True)
        subprocess.run(["git", "commit", "-m", f"fix: resolve race bug #{idx}"], cwd=str(tmp_path), check=True, capture_output=True)

    rep = GitChurnRiskAnalyzer(tmp_path).analyze(days=30, top_n=10)
    assert rep.commits_analyzed == 4
    assert len(rep.hotspots) == 2
    assert rep.hotspots[0].rel_path == "hot_engine.py"
    assert rep.hotspots[0].fix_commits == 3
    assert rep.hotspots[0].risk_score > rep.hotspots[1].risk_score
    assert rep.hotspots[0].risk_level in ("HIGH", "MEDIUM")

    reg = NativeToolSchemaRegistry()
    assert reg.has_tool("git_churn_risk")
    act = reg.translate_to_action("git_churn_risk", {"days": 30, "top_n": 5})
    assert act["command"].startswith("patchcraft-churn-risk ")

    cli_res = CliRunner().invoke(app, ["churn-risk", str(tmp_path), "--days", "30", "--json"])
    assert cli_res.exit_code == 0
    parsed = json.loads(cli_res.output)
    assert parsed["hotspots"][0]["rel_path"] == "hot_engine.py"
