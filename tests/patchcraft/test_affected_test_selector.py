from __future__ import annotations

import subprocess
from pathlib import Path

from typer.testing import CliRunner

from minisweagent.models.test_models import DeterministicModel, make_output

from patchcraft import PatchCraftAgent
from patchcraft.cli.main import app
from patchcraft.codebase import AffectedTestSelector
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment


def test_affected_test_selector_ranks_python_direct_and_transitive_tests(tmp_path: Path) -> None:
    (tmp_path / "billing").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "billing" / "tax.py").write_text(
        "class TaxEngine:\n    def compute_tax(self, x: float) -> float:\n        return x * 0.1\n",
        encoding="utf-8",
    )
    (tmp_path / "billing" / "checkout.py").write_text(
        "from billing.tax import TaxEngine\n"
        "class CheckoutFlow:\n"
        "    def run(self) -> float:\n"
        "        return TaxEngine().compute_tax(10.0)\n",
        encoding="utf-8",
    )
    (tmp_path / "billing" / "unrelated.py").write_text(
        "def ping() -> str:\n    return 'pong'\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_tax.py").write_text(
        "from billing.tax import TaxEngine\n"
        "def test_tax_calc():\n"
        "    assert TaxEngine().compute_tax(10.0) == 1.0\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_checkout.py").write_text(
        "from billing.checkout import CheckoutFlow\n"
        "def test_checkout_flow():\n"
        "    assert CheckoutFlow().run() == 1.0\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_unrelated.py").write_text(
        "from billing.unrelated import ping\n"
        "def test_ping():\n"
        "    assert ping() == 'pong'\n",
        encoding="utf-8",
    )

    sel = AffectedTestSelector(tmp_path).select(["billing/tax.py"])
    selected_paths = [t.rel_path for t in sel.selected_tests]
    assert selected_paths[0] == "tests/test_tax.py"
    assert "tests/test_checkout.py" in selected_paths
    assert "tests/test_unrelated.py" not in selected_paths
    assert any("pytest -q tests/test_tax.py" in cmd for cmd in sel.suggested_commands)


def test_affected_test_selector_maven_multi_module_and_cli_integration(tmp_path: Path) -> None:
    # Build realistic 2-module Maven repo layout
    mod_a = tmp_path / "mod-pool"
    mod_b = tmp_path / "mod-app"
    (mod_a / "src" / "main" / "java" / "com" / "ex").mkdir(parents=True)
    (mod_a / "src" / "test" / "java" / "com" / "ex").mkdir(parents=True)
    (mod_b / "src" / "test" / "java" / "com" / "ex").mkdir(parents=True)
    (mod_a / "pom.xml").write_text("<project/>", encoding="utf-8")
    (mod_b / "pom.xml").write_text("<project/>", encoding="utf-8")

    (mod_a / "src" / "main" / "java" / "com" / "ex" / "WarmPool.java").write_text(
        "package com.ex;\npublic class WarmPool { public String borrow() { return \"c1\"; } }\n",
        encoding="utf-8",
    )
    (mod_a / "src" / "test" / "java" / "com" / "ex" / "WarmPoolTest.java").write_text(
        "package com.ex;\nclass WarmPoolTest { void t() { new WarmPool().borrow(); } }\n",
        encoding="utf-8",
    )
    (mod_b / "src" / "test" / "java" / "com" / "ex" / "OtherTest.java").write_text(
        "package com.ex;\nclass OtherTest { void t() {} }\n",
        encoding="utf-8",
    )

    cli_res = CliRunner().invoke(
        app,
        ["select-tests", str(tmp_path), "--changed", "mod-pool/src/main/java/com/ex/WarmPool.java"],
    )
    assert cli_res.exit_code == 0
    assert "WarmPoolTest.java" in cli_res.stdout
    assert "mvn -pl mod-pool -Dtest=WarmPoolTest test" in cli_res.stdout
    assert "OtherTest.java" not in cli_res.stdout


def test_patchcraft_agent_executes_select_tests_builtin_from_git_status(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "PC"], cwd=str(tmp_path), check=True)

    (tmp_path / "calc.py").write_text("def double_val(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(
        "from calc import double_val\ndef test_double():\n    assert double_val(3) == 6\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    # Modify calc.py in working tree
    (tmp_path / "calc.py").write_text("def double_val(x: int) -> int:\n    return x + x\n", encoding="utf-8")

    env = LocalWorkspaceEnvironment(cwd=str(tmp_path), timeout=20)
    model = DeterministicModel(
        outputs=[
            make_output("Select impacted tests", [{"command": "patchcraft-select-tests"}], cost=0.01),
            make_output("Submit", [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}], cost=0.01),
        ]
    )
    agent = PatchCraftAgent(
        model=model,
        env=env,
        task_id="sel_agent_test",
        workspace_root_for_editor=str(tmp_path),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent.run("verify calc changes")
    assert res["exit_status"] == "Submitted"
    assert any("pytest -q test_calc.py" in str(m.get("content", "")) for m in agent.messages)
