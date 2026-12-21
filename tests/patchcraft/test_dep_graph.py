from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.codebase import AstDependencyGraphAnalyzer


def test_ast_dependency_graph_ranks_hotspots_detects_tarjan_cycles_and_renders_mermaid(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    # Core hub referenced by all modules
    (tmp_path / "pkg" / "models.py").write_text(
        "class OrderRecord:\n    pass\n",
        encoding="utf-8",
    )
    # Cycle: service_a <-> service_b
    (tmp_path / "pkg" / "service_a.py").write_text(
        "from pkg.models import OrderRecord\n"
        "from pkg.service_b import BillingCoordinator\n"
        "class OrderCoordinator:\n"
        "    def run(self, r: OrderRecord, b: BillingCoordinator) -> None:\n"
        "        pass\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "service_b.py").write_text(
        "from pkg.models import OrderRecord\n"
        "from pkg.service_a import OrderCoordinator\n"
        "class BillingCoordinator:\n"
        "    def settle(self, r: OrderRecord, o: OrderCoordinator) -> None:\n"
        "        pass\n",
        encoding="utf-8",
    )

    report = AstDependencyGraphAnalyzer(tmp_path).analyze()
    assert report.total_files == 3
    assert report.total_edges >= 4
    # models.py has fan_in == 2, fan_out == 0 (instability 0.0)
    models_node = next(n for n in report.hotspots if n.rel_path == "pkg/models.py")
    assert models_node.fan_in == 2
    assert models_node.fan_out == 0
    assert models_node.instability == 0.0

    # Tarjan SCC detects the 2-file circular dependency between service_a and service_b
    assert len(report.cycles) == 1
    assert report.cycles[0] == ["pkg/service_a.py", "pkg/service_b.py"]

    mermaid = report.render_mermaid()
    assert mermaid.startswith("flowchart LR")
    assert "OrderRecord" in mermaid

    cli_res = CliRunner().invoke(app, ["dep-graph", str(tmp_path), "--format", "markdown"])
    assert cli_res.exit_code == 0
    assert "Circular Dependency Cycles Detected" in cli_res.stdout
    assert "pkg/models.py" in cli_res.stdout
