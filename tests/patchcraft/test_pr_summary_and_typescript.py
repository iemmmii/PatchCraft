from __future__ import annotations

import subprocess
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.codebase import AffectedTestSelector, RepoMapGenerator
from patchcraft.eval import PrReportGenerator
from patchcraft.tools import StructuredFileEditor


def test_pr_report_generator_attributes_ast_symbols_and_cli_renders_markdown(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "PC"], cwd=str(tmp_path), check=True)

    service = tmp_path / "OrderService.java"
    service.write_text(
        "public class OrderService {\n"
        "    public boolean cancelOrder(String id) {\n"
        "        return false;\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    service.write_text(
        "public class OrderService {\n"
        "    public boolean cancelOrder(String id) {\n"
        "        return id != null;\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    diff_text = subprocess.run(
        ["git", "diff", "HEAD"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    patch_file = tmp_path / "fix.patch"
    patch_file.write_text(diff_text, encoding="utf-8")

    report = PrReportGenerator().generate(diff_text, title="Fix cancelOrder null safety", repo_root=tmp_path)
    assert report.total_added == 1
    assert report.total_deleted == 1
    assert report.files[0].rel_path == "OrderService.java"
    assert any("cancelOrder" in s for s in report.files[0].impacted_symbols)

    cli_res = CliRunner().invoke(
        app,
        ["pr-summary", str(patch_file), "--repo", str(tmp_path), "--title", "Fix cancelOrder"],
    )
    assert cli_res.exit_code == 0
    assert "## Fix cancelOrder" in cli_res.stdout
    assert "OrderService.java" in cli_res.stdout
    assert "cancelOrder" in cli_res.stdout

    # Diff-only fallback (no --repo checkout) still attributes method signatures from diff hunks
    offline_report = PrReportGenerator().generate(diff_text, title="Offline Diff")
    assert "cancelOrder" in offline_report.files[0].impacted_symbols


def test_typescript_multifile_treesitter_batch_rollback_and_test_selector(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "cart.ts").write_text(
        "export class CartCalculator {\n"
        "  total(price: number, qty: number): number {\n"
        "    return price * qty;\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "cart.test.ts").write_text(
        "import { CartCalculator } from './cart';\n"
        "export function testTotal() {\n"
        "  const c = new CartCalculator();\n"
        "  return c.total(10, 2);\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "unrelated.test.ts").write_text(
        "export function testOther() { return 1; }\n",
        encoding="utf-8",
    )

    repo_map = RepoMapGenerator().render(tmp_path)
    assert "CartCalculator" in repo_map

    sel = AffectedTestSelector(tmp_path).select(["src/cart.ts"])
    assert [t.rel_path for t in sel.selected_tests] == ["src/cart.test.ts"]
    assert any("npx vitest run src/cart.test.ts" in cmd for cmd in sel.suggested_commands)

    # Verify atomic batch editor rolls back broken TypeScript syntax cleanly via Tree-sitter TS grammar
    editor = StructuredFileEditor(tmp_path)
    orig = (tmp_path / "src" / "cart.ts").read_text(encoding="utf-8")
    bad_batch = editor.apply_batch(
        [{"path": "src/cart.ts", "old_str": "return price * qty;", "new_str": "return price * ;;; ((("}],
        fail_on_syntax_error=True,
    )
    assert bad_batch.ok is False
    assert bad_batch.rolled_back is True
    assert (tmp_path / "src" / "cart.ts").read_text(encoding="utf-8") == orig
