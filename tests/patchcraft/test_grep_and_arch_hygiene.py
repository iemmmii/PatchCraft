from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.cli.main import app
from patchcraft.codebase import CodebaseSearchIndex
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment


def test_codebase_grep_binds_treesitter_ast_symbols_honors_glob_and_rejects_bad_regex(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "OrderService.java").write_text(
        "public class OrderService {\n"
        "    public void cancelOrder(String id) {\n"
        "        throw new IllegalStateException(\"ERR_LOCK_TIMEOUT: cannot acquire lock\");\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "limiter.py").write_text(
        "class SlidingWindow:\n"
        "    def allow(self, now: float) -> bool:\n"
        "        # ERR_LOCK_TIMEOUT fallback note\n"
        "        return True\n",
        encoding="utf-8",
    )
    (tmp_path / "application.yml").write_text("craft:\n  errorCode: ERR_LOCK_TIMEOUT\n", encoding="utf-8")
    # Ignored directory MUST be skipped
    (tmp_path / "target").mkdir()
    (tmp_path / "target" / "Compiled.java").write_text("// ERR_LOCK_TIMEOUT\n", encoding="utf-8")

    idx = CodebaseSearchIndex(tmp_path)
    hits = idx.grep("ERR_LOCK_TIMEOUT")
    paths = [h.rel_path for h in hits]
    assert "src/OrderService.java" in paths
    assert "src/limiter.py" in paths
    assert "application.yml" in paths
    assert "target/Compiled.java" not in paths

    java_hit = next(h for h in hits if h.rel_path == "src/OrderService.java")
    assert java_hit.line == 3
    assert java_hit.enclosing_symbol == "OrderService.cancelOrder"

    py_hit = next(h for h in hits if h.rel_path == "src/limiter.py")
    assert py_hit.line == 3
    assert py_hit.enclosing_symbol == "SlidingWindow.allow"

    # Glob + regex + case-insensitive filter
    java_only = idx.grep("err_lock_[a-z]+", regex=True, case_sensitive=False, glob_pattern="*.java")
    assert len(java_only) == 1
    assert java_only[0].rel_path == "src/OrderService.java"

    # Malformed regex cleanly rejected
    with pytest.raises(ValueError, match="Invalid regular expression"):
        idx.grep("[unclosed(", regex=True)

    # CLI smoke check
    cli_res = CliRunner().invoke(app, ["grep", "ERR_LOCK_TIMEOUT", "--repo", str(tmp_path), "--glob", "*.java"])
    assert cli_res.exit_code == 0
    assert "OrderService.cancelOrder" in cli_res.stdout


def test_patchcraft_agent_executes_grep_virtual_cmd_and_native_grep_code_tool(tmp_path: Path) -> None:
    (tmp_path / "billing.py").write_text(
        "class BillingService:\n"
        "    def charge(self, amount: int) -> int:\n"
        "        if amount <= 0:\n"
        "            raise ValueError('ERR_NEGATIVE_CHARGE')\n"
        "        return amount\n",
        encoding="utf-8",
    )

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

    # 1. Virtual shell command `patchcraft-grep`
    r1 = agent.execute_actions({"extra": {"actions": [{"command": "cd . && patchcraft-grep ERR_NEGATIVE_CHARGE -g '*.py'"}]}})
    assert r1[0]["returncode"] == 0
    assert "BillingService.charge" in r1[0]["output"]

    # 2. Native Draft 2020-12 OpenAI tool `grep_code`
    r2 = agent.execute_actions(
        {
            "extra": {
                "actions": [
                    {
                        "tool_name": "grep_code",
                        "arguments": json.dumps({"pattern": "err_negative", "case_sensitive": False, "glob": "*.py"}),
                    }
                ]
            }
        }
    )
    assert r2[0]["returncode"] == 0
    assert "BillingService.charge" in r2[0]["output"]


def test_treesitter_extractor_has_no_circular_import_back_to_repo_map() -> None:
    ts_path = Path(__file__).resolve().parents[2] / "src" / "patchcraft" / "codebase" / "treesitter_extractor.py"
    tree = ast.parse(ts_path.read_text(encoding="utf-8"))
    imported_modules = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "patchcraft.codebase.repo_map" not in imported_modules
    assert "patchcraft.codebase.models" in imported_modules
