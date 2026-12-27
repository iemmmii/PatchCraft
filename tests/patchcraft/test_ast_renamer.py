from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from patchcraft import LocalWorkspaceEnvironment, PatchCraftAgent
from patchcraft.cli.main import app
from patchcraft.tools.renamer import AstSymbolRenamer


def test_ast_symbol_renamer_python_and_java_preserves_strings_comments_and_substrings(tmp_path: Path) -> None:
    (tmp_path / "svc.py").write_text(
        "# compute_fee comment must stay untouched\n"
        "def compute_fee(amount: float) -> float:\n"
        "    msg = 'compute_fee invoked'\n"
        "    return amount * 0.05\n\n"
        "def compute_fee_legacy(amount: float) -> float:\n"
        "    return compute_fee(amount) + 1.0\n",
        encoding="utf-8",
    )
    (tmp_path / "Order.java").write_text(
        "public class Order {\n"
        "    // compute_fee comment\n"
        "    String note = \"compute_fee\";\n"
        "    double compute_fee(double x) { return x * 0.1; }\n"
        "    double total(double x) { return compute_fee(x) + compute_fee_legacy(x); }\n"
        "    double compute_fee_legacy(double x) { return x; }\n"
        "}\n",
        encoding="utf-8",
    )

    renamer = AstSymbolRenamer(tmp_path)

    # 1. Dry-run previews diff without modifying disk
    preview = renamer.rename("compute_fee", "calculate_service_fee", dry_run=True)
    assert preview.ok is True and preview.dry_run is True
    assert preview.total_occurrences == 4  # 2 in svc.py + 2 in Order.java
    assert "def compute_fee(" in (tmp_path / "svc.py").read_text(encoding="utf-8")

    # 2. Apply atomically across Python & Java while preserving comments, strings & `compute_fee_legacy`!
    applied = renamer.rename("compute_fee", "calculate_service_fee", dry_run=False)
    assert applied.ok is True and applied.rolled_back is False
    py_text = (tmp_path / "svc.py").read_text(encoding="utf-8")
    java_text = (tmp_path / "Order.java").read_text(encoding="utf-8")

    assert "def calculate_service_fee(amount: float)" in py_text
    assert "return calculate_service_fee(amount) + 1.0" in py_text
    assert "# compute_fee comment must stay untouched" in py_text
    assert "msg = 'compute_fee invoked'" in py_text
    assert "def compute_fee_legacy(" in py_text

    assert "double calculate_service_fee(double x)" in java_text
    assert "return calculate_service_fee(x) + compute_fee_legacy(x);" in java_text
    assert 'String note = "compute_fee";' in java_text
    assert "// compute_fee comment" in java_text

    # 3. Invalid identifier names rejected cleanly
    with pytest.raises(ValueError, match="Invalid"):
        renamer.rename("123bad", "good_name")

    # 4. CLI dry-run & apply work cleanly
    cli_res = CliRunner().invoke(
        app, ["rename-symbol", "calculate_service_fee", "calc_fee", "--repo", str(tmp_path), "--glob", "*.py", "--json"]
    )
    assert cli_res.exit_code == 0, cli_res.output
    data = json.loads(cli_res.output)
    assert data["dry_run"] is True and data["total_occurrences"] == 2


def test_agent_dispatches_native_rename_symbol_with_auto_snapshot(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "PC"], cwd=str(tmp_path), check=True)
    (tmp_path / "a.py").write_text("def old_fn(x):\n    return x + 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("from a import old_fn\nVAL = old_fn(2)\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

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
                    {
                        "tool_name": "rename_symbol",
                        "arguments": json.dumps({"old_name": "old_fn", "new_name": "new_fn", "dry_run": False}),
                    }
                ]
            }
        }
    )
    assert out[0]["returncode"] == 0
    assert "[AST RENAME SYMBOL: APPLIED]" in out[0]["output"]
    assert "from a import new_fn" in (tmp_path / "b.py").read_text(encoding="utf-8")
