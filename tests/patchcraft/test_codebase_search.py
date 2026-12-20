from __future__ import annotations

from pathlib import Path

from minisweagent.models.test_models import DeterministicModel, make_output
from patchcraft import CodebaseSearchIndex, LocalWorkspaceEnvironment, PatchCraftAgent


def test_codebase_search_finds_java_python_definitions_and_references(tmp_path: Path) -> None:
    (tmp_path / "OrderService.java").write_text(
        "public class OrderService {\n"
        "    public void cancelOrder(String id) {\n"
        "        // cancel logic\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "OrderController.java").write_text(
        "public class OrderController {\n"
        "    private OrderService svc;\n"
        "    public void handle(String id) { svc.cancelOrder(id); }\n"
        "}\n",
        encoding="utf-8",
    )
    # Build output dir should be ignored automatically
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    (target_dir / "Generated.java").write_text("void cancelOrder() {}\n", encoding="utf-8")

    idx = CodebaseSearchIndex(tmp_path)
    defs = idx.find_definitions("cancelOrder")
    assert len(defs) == 1
    assert defs[0].rel_path == "OrderService.java"
    assert defs[0].line == 2

    refs = idx.find_references("cancelOrder")
    ref_files = {r.rel_path for r in refs}
    assert ref_files == {"OrderService.java", "OrderController.java"}


def test_patchcraft_agent_executes_builtin_symbol_and_ref_navigation(tmp_path: Path) -> None:
    (tmp_path / "billing.py").write_text(
        "def compute_invoice(amount: int) -> int:\n    return amount * 2\n",
        encoding="utf-8",
    )
    (tmp_path / "api.py").write_text(
        "from billing import compute_invoice\n\ndef endpoint():\n    return compute_invoice(10)\n",
        encoding="utf-8",
    )

    model = DeterministicModel(
        outputs=[
            make_output("Find definition.", [{"command": "patchcraft-find-symbol compute_invoice"}]),
            make_output("Find callers.", [{"command": "patchcraft-find-refs compute_invoice"}]),
            make_output("Submit.", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nLocated definition & callers"}]),
        ]
    )
    agent = PatchCraftAgent(
        model=model,
        env=LocalWorkspaceEnvironment(cwd=str(tmp_path)),
        workspace_root_for_editor=str(tmp_path),
        enable_repo_map=False,
        cost_limit=10.0,
        system_template="You are PatchCraft.",
        instance_template="{{ task }}",
    )
    res = agent.run("Locate compute_invoice definition and callers")
    assert res["exit_status"] == "Submitted"
    obs = "\n".join(str(m.get("content", "")) for m in agent.messages if m.get("role") == "user")
    assert "billing.py:1" in obs
    assert "api.py:4" in obs
