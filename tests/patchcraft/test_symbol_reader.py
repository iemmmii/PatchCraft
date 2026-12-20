from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.cli.main import app
from patchcraft.codebase import SymbolContextReader
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment


def test_symbol_context_reader_slices_exact_ast_spans_across_python_java_ts(tmp_path: Path) -> None:
    # 1. Large Python file with decorated method
    py_padding = "\n".join(f"CONST_{i} = {i}" for i in range(80))
    (tmp_path / "billing.py").write_text(
        "from decimal import Decimal\n"
        f"{py_padding}\n"
        "class InvoiceEngine:\n"
        "    @staticmethod\n"
        "    def calculate_tax(amount: Decimal) -> Decimal:\n"
        "        return amount * Decimal('0.10')\n\n"
        "    def unrelated(self) -> int:\n"
        "        return 42\n",
        encoding="utf-8",
    )

    # 2. Large Java file with JavaDoc + method
    java_pad = "\n".join(f"    private static final int PAD_{i} = {i};" for i in range(60))
    (tmp_path / "OrderSvc.java").write_text(
        "package com.shop;\n"
        "import java.util.Map;\n"
        "public class OrderSvc {\n"
        f"{java_pad}\n"
        "    /** Cancels an order idempotently. */\n"
        "    public boolean cancelOrder(String id) {\n"
        "        return id != null && !id.isBlank();\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )

    # 3. TypeScript file
    (tmp_path / "cart.ts").write_text(
        "import { Item } from './types';\n"
        "export class Cart {\n"
        "  total(items: Item[]): number {\n"
        "    return items.length;\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )

    reader = SymbolContextReader(tmp_path)

    py_slices = reader.read_symbol("InvoiceEngine.calculate_tax")
    assert len(py_slices) == 1
    assert py_slices[0].reduction_pct >= 90.0
    assert "@staticmethod" in py_slices[0].numbered_code
    assert "def calculate_tax" in py_slices[0].numbered_code
    assert "unrelated" not in py_slices[0].numbered_code
    assert any("Decimal" in imp for imp in py_slices[0].imports_summary)

    java_slices = reader.read_symbol("OrderSvc.cancelOrder")
    assert len(java_slices) == 1
    assert java_slices[0].reduction_pct >= 90.0
    assert "Cancels an order idempotently" in java_slices[0].numbered_code
    assert "public boolean cancelOrder" in java_slices[0].numbered_code

    ts_slices = reader.read_symbol("cart.ts::Cart.total")
    assert len(ts_slices) == 1
    assert "total(items: Item[])" in ts_slices[0].numbered_code

    # CLI verification
    res = CliRunner().invoke(app, ["read-symbol", "OrderSvc.cancelOrder", "--repo", str(tmp_path)])
    assert res.exit_code == 0
    assert "cancelOrder" in res.stdout
    assert "saved " in res.stdout


def test_patchcraft_agent_executes_read_symbol_virtual_cmd_with_escape_guard(tmp_path: Path) -> None:
    (tmp_path / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\ndef mul(a: int, b: int) -> int:\n    return a * b\n",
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
    outs = agent.execute_actions({"extra": {"actions": [{"command": "cd . && patchcraft-read-symbol mul"}]}})
    assert outs[0]["returncode"] == 0
    assert "def mul(" in outs[0]["output"]
    assert "def add(" not in outs[0]["output"]

    # Path escape rejected
    esc = agent.execute_actions({"extra": {"actions": [{"command": "patchcraft-read-symbol ../../etc/passwd::root"}]}})
    assert esc[0]["returncode"] == 1
    assert "Refused" in esc[0]["output"]
