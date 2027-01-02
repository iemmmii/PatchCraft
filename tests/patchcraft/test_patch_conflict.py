from __future__ import annotations

import subprocess
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.tools import PatchConflictAnalyzer


def test_patch_conflict_analyzer_detects_overlaps_and_verifies_git_3way_compose(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@test.local"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=str(tmp_path), check=True)

    (tmp_path / "a.py").write_text("x = 1\ny = 2\nz = 3\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("m = 10\nn = 20\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    patch_a = "--- a/a.py\n+++ b/a.py\n@@ -1,3 +1,3 @@\n-x = 1\n+x = 100\n y = 2\n z = 3\n"
    patch_b_clean = "--- a/b.py\n+++ b/b.py\n@@ -1,2 +1,2 @@\n-m = 10\n+m = 99\n n = 20\n"
    patch_b_conflict = "--- a/a.py\n+++ b/a.py\n@@ -1,3 +1,3 @@\n-x = 1\n+x = 999\n y = 2\n z = 3\n"

    analyzer = PatchConflictAnalyzer()
    clean_rep = analyzer.analyze(patch_a, patch_b_clean, repo_root=tmp_path)
    assert clean_rep.has_conflicts is False
    assert clean_rep.clean_git_compose_ok is True
    assert clean_rep.shared_files == []

    conflict_rep = analyzer.analyze(patch_a, patch_b_conflict, repo_root=tmp_path)
    assert conflict_rep.has_conflicts is True
    assert conflict_rep.clean_git_compose_ok is False
    assert conflict_rep.shared_files == ["a.py"]
    assert len(conflict_rep.overlaps) == 1 and conflict_rep.overlaps[0].overlap_lines == 3

    pa = tmp_path / "a.patch"
    pb_ok = tmp_path / "b_ok.patch"
    pb_bad = tmp_path / "b_bad.patch"
    pa.write_text(patch_a, encoding="utf-8")
    pb_ok.write_text(patch_b_clean, encoding="utf-8")
    pb_bad.write_text(patch_b_conflict, encoding="utf-8")

    cli_ok = CliRunner().invoke(app, ["check-conflicts", str(pa), str(pb_ok), "--repo", str(tmp_path)])
    assert cli_ok.exit_code == 0 and "**CLEAN**" in cli_ok.output

    cli_bad = CliRunner().invoke(app, ["check-conflicts", str(pa), str(pb_bad), "--repo", str(tmp_path)])
    assert cli_bad.exit_code == 1 and "**CONFLICT**" in cli_bad.output
