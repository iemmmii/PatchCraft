from __future__ import annotations

import json
import subprocess
from pathlib import Path

from minisweagent.models.test_models import DeterministicModel, make_output

from patchcraft import PatchCraftAgent, SubmissionGuard, SubmissionGuardConfig
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.tools import StructuredFileEditor


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@patchcraft.dev"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft"], cwd=str(repo), check=True)


def test_atomic_batch_editor_commits_multi_file_python_and_java_edits(tmp_path: Path) -> None:
    py_file = tmp_path / "calc.py"
    java_file = tmp_path / "Order.java"
    py_file.write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    java_file.write_text("public class Order { int qty = 0; }\n", encoding="utf-8")

    editor = StructuredFileEditor(tmp_path)
    res = editor.apply_batch(
        [
            {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"},
            {"path": "Order.java", "old_str": "int qty = 0;", "new_str": "int qty = 1;"},
        ]
    )
    assert res.ok is True
    assert res.rolled_back is False
    assert res.applied_files == ["calc.py", "Order.java"]
    assert "return a + b" in py_file.read_text(encoding="utf-8")
    assert "int qty = 1;" in java_file.read_text(encoding="utf-8")


def test_atomic_batch_editor_rolls_back_all_files_on_java_syntax_error(tmp_path: Path) -> None:
    py_file = tmp_path / "calc.py"
    java_file = tmp_path / "Order.java"
    orig_py = "def add(a: int, b: int) -> int:\n    return a - b\n"
    orig_java = "public class Order { int qty = 0; }\n"
    py_file.write_text(orig_py, encoding="utf-8")
    java_file.write_text(orig_java, encoding="utf-8")

    editor = StructuredFileEditor(tmp_path)
    res = editor.apply_batch(
        [
            {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"},
            # Deliberate broken Java syntax (missing closing brace + semicolon)
            {"path": "Order.java", "old_str": "int qty = 0; }", "new_str": "int qty = 1"},
        ],
        fail_on_syntax_error=True,
    )
    assert res.ok is False
    assert res.rolled_back is True
    assert len(res.diagnostics) >= 1
    assert "ROLLED BACK" in res.message
    # Critical invariant: calc.py MUST be restored byte-for-byte even though edit #1 itself was valid!
    assert py_file.read_text(encoding="utf-8") == orig_py
    assert java_file.read_text(encoding="utf-8") == orig_java


def test_atomic_batch_editor_aborts_before_disk_write_on_missing_match(tmp_path: Path) -> None:
    f1 = tmp_path / "a.py"
    f2 = tmp_path / "b.py"
    f1.write_text("x = 1\n", encoding="utf-8")
    f2.write_text("y = 2\n", encoding="utf-8")

    editor = StructuredFileEditor(tmp_path)
    res = editor.apply_batch(
        [
            {"path": "a.py", "old_str": "x = 1", "new_str": "x = 99"},
            {"path": "b.py", "old_str": "NON_EXISTENT", "new_str": "y = 42"},
        ]
    )
    assert res.ok is False
    assert res.rolled_back is False
    assert f1.read_text(encoding="utf-8") == "x = 1\n"
    assert f2.read_text(encoding="utf-8") == "y = 2\n"


def test_patchcraft_agent_batch_edit_diff_and_submission_churn_guard(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    app_py = tmp_path / "app.py"
    app_py.write_text("def compute() -> int:\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    batch_payload = json.dumps(
        [{"path": "app.py", "old_str": "return 1", "new_str": "return 42"}]
    )
    env = LocalWorkspaceEnvironment(cwd=str(tmp_path), timeout=20)
    model = DeterministicModel(
        outputs=[
            # Verify single-quoted Bash JSON syntax works seamlessly (real LLM behavior)
            make_output("Apply atomic batch edit", [{"command": f"patchcraft-apply-batch '{batch_payload}'"}], cost=0.01),
            make_output("Inspect diff", [{"command": "patchcraft-diff"}], cost=0.01),
            make_output("Submit", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}], cost=0.01),
        ]
    )
    agent = PatchCraftAgent(
        model=model,
        env=env,
        task_id="batch_agent_test",
        workspace_root_for_editor=str(tmp_path),
        submission_guard=SubmissionGuardConfig(enabled=True, max_diff_churn_lines=10),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent.run("change return value to 42")
    assert res["exit_status"] == "Submitted"
    assert "return 42" in app_py.read_text(encoding="utf-8")
    assert any("[UNIFIED DIFF]" in str(m.get("content", "")) for m in agent.messages)

    # Now verify SubmissionGuard blocks excessive churn exceeding max_diff_churn_lines
    app_py.write_text("\n".join(f"x_{i} = {i}" for i in range(30)) + "\n", encoding="utf-8")
    verdict = SubmissionGuard(tmp_path, SubmissionGuardConfig(enabled=True, max_diff_churn_lines=5)).validate()
    assert verdict.allowed is False
    assert any("exceeds max_diff_churn_lines=5" in issue for issue in verdict.issues)
