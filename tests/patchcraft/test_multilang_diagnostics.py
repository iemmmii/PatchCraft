from __future__ import annotations

import subprocess
from pathlib import Path

from patchcraft import StructuredFileEditor, SubmissionGuard, SubmissionGuardConfig, check_syntax


def test_treesitter_diagnostics_detect_java_typescript_json_and_yaml_syntax_errors(tmp_path: Path) -> None:
    # 1. Broken Java (missing semicolon + malformed method)
    bad_java = tmp_path / "OrderService.java"
    bad_java.write_text(
        "public class OrderService {\n    public int total(int a) {\n        return a + \n    }\n}\n",
        encoding="utf-8",
    )
    java_issues = check_syntax(bad_java)
    assert len(java_issues) >= 1
    assert any(issue.line in {3, 4} for issue in java_issues)

    # Valid Java -> zero issues
    good_java = tmp_path / "ValidService.java"
    good_java.write_text(
        "public record Order(String id, int amount) {\n    public int doubled() { return amount * 2; }\n}\n",
        encoding="utf-8",
    )
    assert check_syntax(good_java) == []

    # 2. Broken TypeScript
    bad_ts = tmp_path / "client.ts"
    bad_ts.write_text("export function run(x: number): number {\n  return x + ;\n}\n", encoding="utf-8")
    ts_issues = check_syntax(bad_ts)
    assert len(ts_issues) >= 1

    # 3. Broken JSON & YAML
    bad_json = tmp_path / "config.json"
    bad_json.write_text('{\n  "a": 1,\n}\n', encoding="utf-8")
    assert len(check_syntax(bad_json)) == 1

    bad_yaml = tmp_path / "app.yml"
    bad_yaml.write_text("server:\n  port: [8080\n", encoding="utf-8")
    assert len(check_syntax(bad_yaml)) == 1


def test_structured_editor_and_submission_guard_catch_broken_java_syntax(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@patchcraft.dev"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft"], cwd=str(tmp_path), check=True)
    java_file = tmp_path / "Calc.java"
    java_file.write_text("public class Calc {\n    public int add(int a, int b) {\n        return a + b;\n    }\n}\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    editor = StructuredFileEditor(tmp_path)
    # Introduce Java missing-semicolon syntax error (balanced braces, so old regex check would miss it!)
    edit_res = editor.str_replace("Calc.java", "return a + b;", "return a + b")
    assert edit_res.ok is True
    assert len(edit_res.diagnostics) >= 1
    assert "[DIAGNOSTIC WARNINGS]" in edit_res.message

    # SubmissionGuard also catches the broken Java file before allowing submission
    verdict = SubmissionGuard(tmp_path, SubmissionGuardConfig(enabled=True, check_python_syntax=True)).validate()
    assert verdict.allowed is False
    assert any("Calc.java" in issue for issue in verdict.issues)

    # Rollback cleanly restores valid Java syntax
    assert edit_res.backup_id is not None
    rb = editor.rollback(edit_res.backup_id)
    assert rb.ok is True
    assert check_syntax(java_file) == []
