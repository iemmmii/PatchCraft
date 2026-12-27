from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from patchcraft import LocalWorkspaceEnvironment, PatchCraftAgent
from patchcraft.cli.main import app
from patchcraft.codebase.symbol_reader import SymbolContextReader
from patchcraft.guards import SemanticPatchReviewer


def test_outline_file_extracts_compact_ast_skeleton_and_blocks_escape(tmp_path: Path) -> None:
    src_lines = [
        "from __future__ import annotations",
        "from dataclasses import dataclass",
        "",
        "class OrderLedger:",
        "    def __init__(self) -> None:",
        "        self.items = []",
    ]
    for i in range(1, 70):
        src_lines.append(f"        # ledger filler line {i}")
    src_lines.extend(
        [
            "",
            "    def compute_balance(self, rate: float) -> float:",
            "        return sum(self.items) * rate",
        ]
    )
    (tmp_path / "ledger.py").write_text("\n".join(src_lines) + "\n", encoding="utf-8")

    summary = SymbolContextReader(tmp_path).outline_file("ledger.py")
    assert summary.language == "python"
    assert summary.total_lines >= 75
    assert summary.reduction_pct >= 80.0
    rendered = summary.format_text()
    assert "OrderLedger" in rendered
    assert "compute_balance" in rendered

    with pytest.raises(ValueError, match="outside workspace"):
        SymbolContextReader(tmp_path).outline_file("../../etc/passwd")

    cli_res = CliRunner().invoke(app, ["outline", "ledger.py", "--repo", str(tmp_path), "--json"])
    assert cli_res.exit_code == 0, cli_res.output
    parsed = json.loads(cli_res.output)
    assert parsed["rel_path"] == "ledger.py" and parsed["reduction_pct"] >= 80.0


def test_semantic_patch_reviewer_detects_swallowed_exceptions_test_weakening_and_clean_patches(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text(
        "def divide(a: float, b: float) -> float:\n    if b == 0:\n        raise ValueError('zero')\n    return a / b\n",
        encoding="utf-8",
    )

    # 1. Clean surgical diff -> APPROVE with score=100 & AST symbol attribution
    clean_diff = """\
diff --git a/calc.py b/calc.py
--- a/calc.py
+++ b/calc.py
@@ -1,4 +1,4 @@
 def divide(a: float, b: float) -> float:
     if b == 0:
-        raise ValueError('zero')
+        raise ZeroDivisionError('division by zero')
     return a / b
"""
    clean_rep = SemanticPatchReviewer().review_diff(clean_diff, repo_root=tmp_path)
    assert clean_rep.verdict == "APPROVE"
    assert clean_rep.score == 100
    assert any("calc.py::divide" in sym for sym in clean_rep.touched_symbols)

    # 2. Swallowed `except: pass` + skipped test -> BLOCK!
    bad_diff = """\
diff --git a/calc.py b/calc.py
--- a/calc.py
+++ b/calc.py
@@ -1,4 +1,8 @@
 def divide(a: float, b: float) -> float:
-    return a / b
+    try:
+        return a / b
+    except Exception:
+        pass
diff --git a/tests/test_calc.py b/tests/test_calc.py
--- a/tests/test_calc.py
+++ b/tests/test_calc.py
@@ -1,2 +1,3 @@
+@pytest.mark.skip(reason="flaky")
 def test_divide():
-    assert divide(4, 2) == 2
+    divide(4, 2)
"""
    bad_rep = SemanticPatchReviewer().review_diff(bad_diff, repo_root=tmp_path)
    assert bad_rep.verdict == "BLOCK"
    assert bad_rep.score < 70
    rule_ids = {f.rule_id for f in bad_rep.findings}
    assert "swallowed_exception" in rule_ids
    assert "test_skipped" in rule_ids

    diff_file = tmp_path / "bad.diff"
    diff_file.write_text(bad_diff, encoding="utf-8")
    cli_bad = CliRunner().invoke(app, ["review-patch", str(diff_file), "--repo", str(tmp_path)])
    assert cli_bad.exit_code == 1
    assert "[PATCH SELF-REVIEW: BLOCK" in cli_bad.output


def test_agent_dispatches_native_outline_file_and_review_patch(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "PC"], cwd=str(tmp_path), check=True)
    (tmp_path / "svc.py").write_text("def tax(x: float) -> float:\n    return x * 0.1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    (tmp_path / "svc.py").write_text("def tax(x: float) -> float:\n    return round(x * 0.1, 2)\n", encoding="utf-8")

    class _DummyModel:
        def query(self, messages):  # pragma: no cover
            raise NotImplementedError

        def format_message(self, **kwargs):
            return kwargs

        def format_observation_messages(self, message, outputs, template_vars=None):
            return [{"role": "user", "content": o["output"], "output": o["output"], "returncode": o["returncode"]} for o in outputs]

        def get_template_vars(self):
            return {}

    agent = PatchCraftAgent(
        model=_DummyModel(),
        env=LocalWorkspaceEnvironment(cwd=str(tmp_path)),
        workspace_root_for_editor=str(tmp_path),
        step_limit=5,
        system_template="sys",
        instance_template="{{task}}",
    )
    out = agent.execute_actions(
        {
            "extra": {
                "actions": [
                    {"tool_name": "outline_file", "arguments": json.dumps({"path": "svc.py"})},
                    {"tool_name": "review_patch", "arguments": "{}"},
                ]
            }
        }
    )
    assert out[0]["returncode"] == 0 and "AST OUTLINE: svc.py" in out[0]["output"]
    assert out[1]["returncode"] == 0 and "[PATCH SELF-REVIEW: APPROVE | score=100/100]" in out[1]["output"]
