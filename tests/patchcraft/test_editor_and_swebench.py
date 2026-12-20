from __future__ import annotations

import json
from pathlib import Path

import pytest

from patchcraft.eval.swebench_adapter import (
    export_swebench_predictions,
    load_swebench_jsonl,
    select_stratified_subset,
)
from patchcraft.tools import StructuredFileEditor


def test_structured_file_editor_unique_replace_diagnostics_and_rollback(tmp_path: Path) -> None:
    py_file = tmp_path / "calc.py"
    py_file.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    editor = StructuredFileEditor(tmp_path)
    view = editor.view_range("calc.py", 1, 10)
    assert "L0001: def add(a, b):" in view

    # Apply valid edit -> backup created, zero syntax errors
    ok_res = editor.str_replace("calc.py", "return a - b", "return a + b")
    assert ok_res.ok is True
    assert ok_res.backup_id is not None
    assert ok_res.diagnostics == []
    assert "return a + b" in py_file.read_text(encoding="utf-8")

    # Apply broken Python syntax edit -> post-edit diagnostic warning fires immediately!
    bad_res = editor.str_replace("calc.py", "def add(a, b):", "def add(a, b:")
    assert bad_res.ok is True
    assert len(bad_res.diagnostics) == 1
    assert "[DIAGNOSTIC WARNINGS]" in bad_res.message

    # Rollback restores clean pre-edit file
    assert bad_res.backup_id is not None
    rb = editor.rollback(bad_res.backup_id)
    assert rb.ok is True
    assert "def add(a, b):" in py_file.read_text(encoding="utf-8")


def test_structured_file_editor_rejects_ambiguous_edits_and_escape_paths(tmp_path: Path) -> None:
    java_file = tmp_path / "Order.java"
    java_file.write_text(
        "public class Order {\n  void a() { int x = 1; }\n  void b() { int x = 1; }\n}\n",
        encoding="utf-8",
    )
    editor = StructuredFileEditor(tmp_path)

    amb = editor.str_replace("Order.java", "int x = 1;", "int x = 2;")
    assert amb.ok is False
    assert "matched 2 times" in amb.message

    # Unclosed brace diagnostic for Java
    bad_java = editor.str_replace("Order.java", "void a() { int x = 1; }", "void a() { int x = 1;")
    assert bad_java.ok is True
    assert len(bad_java.diagnostics) == 1
    assert "Unclosed delimiter" in bad_java.diagnostics[0].message

    with pytest.raises(PermissionError):
        editor.str_replace("../outside.py", "a", "b")


def test_swebench_adapter_loads_stratifies_and_exports_preds(tmp_path: Path) -> None:
    jsonl = tmp_path / "mini_swebench.jsonl"
    rows = [
        {"instance_id": "psf__requests-1", "repo": "psf/requests", "problem_statement": "Fix header"},
        {"instance_id": "psf__requests-2", "repo": "psf/requests", "problem_statement": "Fix timeout"},
        {"instance_id": "pallets__flask-1", "repo": "pallets/flask", "problem_statement": "Fix route"},
        {"instance_id": "spring-projects__spring-1", "repo": "spring-projects/spring-boot", "language": "java", "problem_statement": "Fix bean"},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    tasks = load_swebench_jsonl(jsonl)
    assert len(tasks) == 4
    assert tasks[3].language == "java"
    assert tasks[3].verify_command == "mvn test"

    subset = select_stratified_subset(tasks, target_count=3)
    assert len(subset) == 3
    repos = {t.metadata["repo"] for t in subset}
    assert repos == {"psf/requests", "pallets/flask", "spring-projects/spring-boot"}

    preds_path = export_swebench_predictions(
        [{"instance_id": "psf__requests-1", "model_patch": "diff --git a/x b/x\n"}],
        tmp_path / "preds.json",
    )
    exported = json.loads(preds_path.read_text(encoding="utf-8"))
    assert exported[0]["instance_id"] == "psf__requests-1"
    assert exported[0]["model_name_or_path"] == "patchcraft-v3-deepseek"
