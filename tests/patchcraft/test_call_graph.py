from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from patchcraft.agents import PatchCraftAgent
from patchcraft.cli.main import app
from patchcraft.codebase import AstCallGraphAnalyzer
from patchcraft.environments import LocalWorkspaceEnvironment
from patchcraft.tools.native_tools import NativeToolSchemaRegistry


class _CallGraphScriptedModel:
    def __init__(self, commands: list[str]) -> None:
        self._commands = list(commands)
        self.cost = 0.0
        self.n_calls = 0
        self.context_window = 64_000

    def query(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        cmd = self._commands[self.n_calls]
        self.n_calls += 1
        return {
            "role": "assistant",
            "content": cmd,
            "extra": {"actions": [{"command": cmd}]},
        }

    def format_message(self, **kwargs: Any) -> dict[str, Any]:
        return dict(kwargs)

    def format_observation_messages(
        self,
        message: dict[str, Any],
        outputs: list[dict[str, Any]],
        template_vars: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return [{"role": "user", "content": "\n".join(o.get("output", "") for o in outputs)}]

    def serialize(self) -> dict[str, Any]:
        return {"model": "scripted"}

    def get_template_vars(self) -> dict[str, Any]:
        return {}


def test_python_and_java_multi_hop_call_graph_ignores_comments_strings_and_handles_cycles(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "leaf.py").write_text(
        "def normalize_cents(raw: int) -> int:\n"
        "    # normalize_cents comment\n"
        "    return max(0, raw)\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "mid.py").write_text(
        "from pkg.leaf import normalize_cents\n\n"
        "def compute_subtotal(items: list[int]) -> int:\n"
        "    note = 'normalize_cents(999)'\n"
        "    return sum(normalize_cents(x) for x in items)\n\n"
        "def ping(n: int) -> int:\n"
        "    return pong(n - 1) if n > 0 else 0\n\n"
        "def pong(n: int) -> int:\n"
        "    return ping(n - 1) if n > 0 else 0\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "api.py").write_text(
        "from pkg.mid import compute_subtotal\n\n"
        "def create_invoice(items: list[int]) -> int:\n"
        "    return compute_subtotal(items)\n\n"
        "def fake_mention() -> str:\n"
        "    # create_invoice() and normalize_cents() only in comment/string\n"
        "    return 'normalize_cents()'\n",
        encoding="utf-8",
    )
    # Cross-file Java call chain
    java_dir = tmp_path / "src" / "com" / "demo"
    java_dir.mkdir(parents=True)
    (java_dir / "TaxCalc.java").write_text(
        "package com.demo;\n"
        "public class TaxCalc {\n"
        "    public int computeTax(int base) { return base / 10; }\n"
        "}\n",
        encoding="utf-8",
    )
    (java_dir / "BillingSvc.java").write_text(
        "package com.demo;\n"
        "public class BillingSvc {\n"
        "    private final TaxCalc calc = new TaxCalc();\n"
        "    public int total(int base) { return base + calc.computeTax(base); }\n"
        "}\n",
        encoding="utf-8",
    )

    analyzer = AstCallGraphAnalyzer(tmp_path)
    rep = analyzer.analyze("normalize_cents", direction="callers", max_depth=2)
    hop_pairs = {(h.depth, h.from_symbol, h.to_symbol) for h in rep.upstream_hops}
    assert (1, "compute_subtotal", "normalize_cents") in hop_pairs
    assert (2, "create_invoice", "compute_subtotal") in hop_pairs
    assert all(h.from_symbol != "fake_mention" for h in rep.upstream_hops)
    assert set(rep.impacted_files) == {"pkg/api.py", "pkg/leaf.py", "pkg/mid.py"}
    assert "flowchart LR" in rep.render_mermaid()

    # Downstream trace from create_invoice -> compute_subtotal -> normalize_cents
    down = analyzer.analyze("create_invoice", direction="callees", max_depth=2)
    down_pairs = {(h.depth, h.from_symbol, h.to_symbol) for h in down.downstream_hops}
    assert (1, "create_invoice", "compute_subtotal") in down_pairs
    assert (2, "compute_subtotal", "normalize_cents") in down_pairs

    # Mutual recursion cycle terminates cleanly without infinite loop
    cyc = analyzer.analyze("ping", direction="both", max_depth=4)
    assert any(h.from_symbol == "pong" and h.to_symbol == "ping" for h in cyc.upstream_hops)
    assert any(h.from_symbol == "ping" and h.to_symbol == "pong" for h in cyc.downstream_hops)

    # Java AST cross-file method call resolution
    jrep = analyzer.analyze("computeTax", direction="callers", max_depth=2)
    assert any(h.from_symbol == "BillingSvc.total" for h in jrep.upstream_hops)

    # NativeToolSchemaRegistry translation + CLI JSON & Mermaid checks
    reg = NativeToolSchemaRegistry()
    assert reg.has_tool("call_graph")
    action = reg.translate_to_action("call_graph", {"symbol": "normalize_cents", "direction": "callers", "depth": 2})
    assert action["command"].startswith("patchcraft-call-graph ")

    cli_res = CliRunner().invoke(app, ["call-graph", str(tmp_path), "normalize_cents", "--direction", "callers", "--json"])
    assert cli_res.exit_code == 0
    parsed = json.loads(cli_res.output)
    assert len(parsed["upstream_hops"]) == 2

    # Agent virtual command integration
    agent = PatchCraftAgent(
        model=_CallGraphScriptedModel(
            [
                action["command"],
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
            ]
        ),
        env=LocalWorkspaceEnvironment(cwd=str(tmp_path)),
        workspace_root_for_editor=str(tmp_path),
        step_limit=5,
        system_template="sys",
        instance_template="{{ task }}",
    )
    res = agent.run("inspect callers")
    assert res["exit_status"] == "Submitted"
    joined = "\n".join(str(m.get("content", "")) for m in agent.messages)
    assert "[AST CALL GRAPH: normalize_cents]" in joined
    assert "create_invoice -> compute_subtotal" in joined
