from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.cli.main import app
from patchcraft.contracts.command import PolicyConfig
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment
from patchcraft.tools import NativeToolSchemaRegistry


def _init_repo(root: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(root), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(root), check=True)
    subprocess.run(["git", "config", "user.name", "PC"], cwd=str(root), check=True)
    (root / "calc.py").write_text("def multiply(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (root / "test_calc.py").write_text(
        "from calc import multiply\ndef test_mul():\n    assert multiply(3, 4) == 12\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(root), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(root), check=True, capture_output=True)


def test_native_tool_schema_registry_validates_schemas_and_rejects_bad_args() -> None:
    reg = NativeToolSchemaRegistry()
    openai_tools = reg.to_openai_tools()
    assert len(openai_tools) >= 12
    names = {t["function"]["name"] for t in openai_tools}
    assert {"bash", "read_symbol", "edit_file", "apply_batch_edits", "select_affected_tests", "workspace_snapshot", "submit_patch"} <= names

    # Valid call translates cleanly
    translated = reg.translate_to_action("edit_file", {"path": "calc.py", "old_str": "a + b", "new_str": "a * b"})
    assert translated["command"].startswith("patchcraft-edit ")

    # Invalid extra key or missing required field rejected by Draft 2020-12 JSON Schema
    with pytest.raises(ValueError, match="Invalid arguments"):
        reg.translate_to_action("edit_file", {"path": "calc.py", "old_str": "x"})
    with pytest.raises(ValueError, match="Invalid arguments"):
        reg.translate_to_action("read_symbol", {"query": "multiply", "hallucinated_param": 123})
    with pytest.raises(ValueError, match="requires a non-empty 'label'"):
        reg.translate_to_action("workspace_snapshot", {"action": "restore"})


def test_patchcraft_agent_dispatches_native_structured_tool_calls_through_policy_and_snapshot(tmp_path: Path) -> None:
    _init_repo(tmp_path)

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
        policy=PolicyConfig(deny_patterns=[r"secret\.env"]),
        step_limit=8,
        system_template="sys",
        instance_template="{{task}}",
    )
    assert len(agent.get_openai_tool_schemas()) >= 12

    # 1. Native read_symbol call (JSON string arguments like OpenAI/DeepSeek tool_calls)
    r1 = agent.execute_actions(
        {"extra": {"actions": [{"tool_name": "read_symbol", "arguments": json.dumps({"query": "multiply"})}]}}
    )
    assert r1[0]["returncode"] == 0
    assert "def multiply(" in r1[0]["output"]

    # 2. Native edit_file call blocked by PolicyGuard when targeting denied pattern
    r_deny = agent.execute_actions(
        {
            "extra": {
                "actions": [
                    {
                        "tool_name": "edit_file",
                        "arguments": {"path": "secret.env", "old_str": "A=1", "new_str": "A=2"},
                    }
                ]
            }
        }
    )
    assert r_deny[0]["returncode"] == 126
    assert "POLICY DENIED" in r_deny[0]["output"]

    # 3. Native apply_batch_edits -> auto snapshot + edit -> select_affected_tests -> snapshot restore
    r_batch = agent.execute_actions(
        {
            "extra": {
                "actions": [
                    {
                        "tool_name": "apply_batch_edits",
                        "arguments": {"edits": [{"path": "calc.py", "old_str": "return a + b", "new_str": "return a * b"}]},
                    }
                ]
            }
        }
    )
    assert r_batch[0]["returncode"] == 0
    assert "auto_pre_batch_1" in r_batch[0]["output"]
    assert "return a * b" in (tmp_path / "calc.py").read_text(encoding="utf-8")

    r_sel = agent.execute_actions({"extra": {"actions": [{"tool_name": "select_affected_tests", "arguments": {}}]}})
    assert r_sel[0]["returncode"] == 0
    assert "test_calc.py" in r_sel[0]["output"]

    # 4. Schema validation error returns returncode=2 cleanly without raising
    r_bad = agent.execute_actions(
        {"extra": {"actions": [{"tool_name": "read_symbol", "arguments": {"bad_field": 1}}]}}
    )
    assert r_bad[0]["returncode"] == 2
    assert "TOOL VALIDATION ERROR" in r_bad[0]["output"]


def test_cli_tools_schema_and_export_swebench_jsonl(tmp_path: Path) -> None:
    runner = CliRunner()
    schema_res = runner.invoke(app, ["tools-schema", "--format", "openai"])
    assert schema_res.exit_code == 0
    parsed = json.loads(schema_res.stdout)
    assert isinstance(parsed, list) and any(t["function"]["name"] == "apply_batch_edits" for t in parsed)

    run_dir = tmp_path / "run_demo"
    run_dir.mkdir()
    (run_dir / "results.json").write_text(
        json.dumps({"instance_id": "demo__repo-1", "model_patch": "diff --git a/a.py b/a.py\n+x=1\n"}),
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "preds.jsonl"
    exp_res = runner.invoke(app, ["export-swebench", str(tmp_path), "--out", str(out_jsonl), "--model", "patchcraft-test"])
    assert exp_res.exit_code == 0
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["instance_id"] == "demo__repo-1"
    assert rec["model_name_or_path"] == "patchcraft-test"
    assert "diff --git" in rec["model_patch"]
