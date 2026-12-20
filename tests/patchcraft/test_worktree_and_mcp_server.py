from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from minisweagent.models.test_models import DeterministicModel, make_output
from patchcraft.agents import PatchCraftAgent
from patchcraft.environments import GitWorktreeManager, LocalWorkspaceEnvironment
from patchcraft.mcp import StdioMcpClient, ToolSearchRegistry


def _init_temp_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Test"], cwd=str(repo_dir), check=True)
    (repo_dir / "calculator.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)


def test_git_worktree_isolates_edits_exports_unified_patch_and_cleans_up(tmp_path: Path) -> None:
    repo_dir = tmp_path / "demo_repo"
    _init_temp_git_repo(repo_dir)

    manager = GitWorktreeManager(repo_dir, worktree_base_dir=tmp_path / "worktrees")
    with manager.session("task/fix-calc-01") as wt:
        assert wt.worktree_path.exists()
        assert wt.worktree_path != repo_dir

        # Edit existing file + create new test file inside isolated worktree
        (wt.worktree_path / "calculator.py").write_text(
            "def add(a: int, b: int) -> int:\n    return a + b\n",
            encoding="utf-8",
        )
        (wt.worktree_path / "test_calc.py").write_text(
            "from calculator import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
            encoding="utf-8",
        )
        # Build artifacts like __pycache__/*.pyc must NEVER pollute exported patches
        pycache = wt.worktree_path / "__pycache__"
        pycache.mkdir(exist_ok=True)
        (pycache / "test_calc.cpython-313.pyc").write_bytes(b"\x00\x01fake-pyc")

        # Primary checkout remains completely untouched!
        assert "return a - b" in (repo_dir / "calculator.py").read_text(encoding="utf-8")
        assert not (repo_dir / "test_calc.py").exists()

        changed = manager.changed_files(wt.worktree_path)
        assert "calculator.py" in changed
        assert "test_calc.py" in changed

        patch = manager.export_patch(wt.worktree_path)
        assert "diff --git a/calculator.py b/calculator.py" in patch
        assert "-    return a - b" in patch
        assert "+    return a + b" in patch
        assert "diff --git a/test_calc.py b/test_calc.py" in patch
        assert "__pycache__" not in patch

    # After context exit, worktree directory is removed and main repo is pristine
    assert not wt.worktree_path.exists()
    wt_list = subprocess.run(["git", "worktree", "list"], cwd=str(repo_dir), capture_output=True, text=True, check=True)
    assert "task_fix-calc-01" not in wt_list.stdout


def test_patchcraft_agent_executes_built_in_stdio_mcp_server_end_to_end(tmp_path: Path) -> None:
    repo_dir = tmp_path / "mcp_repo"
    _init_temp_git_repo(repo_dir)
    (repo_dir / "OrderService.java").write_text(
        "public class OrderService {\n    public int calculateTotal(int a, int b) { return a + b; }\n}\n",
        encoding="utf-8",
    )

    registry = ToolSearchRegistry()
    cmd = [sys.executable, "-m", "patchcraft.mcp.stdio_server", "--repo", str(repo_dir)]

    with StdioMcpClient(cmd) as mcp_client:
        registered = mcp_client.register_into(registry, server_name="codebase")
        assert set(registered) == {
            "codebase__repomap_query",
            "codebase__find_symbol",
            "codebase__git_diff_summary",
        }

        # Wire live MCP registry directly into PatchCraftAgent: search -> lazy activate -> JSON-RPC invoke -> submit
        model = DeterministicModel(
            outputs=[
                make_output(
                    "Search MCP tools for symbol lookup.",
                    [{"command": "patchcraft-tool-search find_symbol"}],
                ),
                make_output(
                    "Invoke real stdio MCP server find_symbol.",
                    [
                        {
                            "command": "patchcraft-mcp-call codebase__find_symbol "
                            + json.dumps({"name": "calculateTotal"})
                        }
                    ],
                ),
                make_output(
                    "Found target symbol.",
                    [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nLocated OrderService.calculateTotal"}],
                ),
            ]
        )
        env = LocalWorkspaceEnvironment(cwd=str(repo_dir))
        agent = PatchCraftAgent(
            model=model,
            env=env,
            task_id="task-live-mcp-agent",
            tool_registry=registry,
            enable_repo_map=False,
            system_template="You are PatchCraft.",
            instance_template="{{ task }}",
        )
        result = agent.run("Locate calculateTotal in the repository")

    assert result["exit_status"] == "Submitted"
    combined_obs = "\n".join(str(m.get("content", "")) for m in agent.messages if m.get("role") == "user")
    assert "OrderService.java" in combined_obs
    assert "calculateTotal" in combined_obs
