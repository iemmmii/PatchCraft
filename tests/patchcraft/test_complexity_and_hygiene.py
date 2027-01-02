from __future__ import annotations

import subprocess
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.codebase import CodeComplexityAnalyzer
from patchcraft.guards import PatchHygieneChecker


def test_ast_complexity_and_patch_hygiene_analyzers_flag_real_defects(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@test.local"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=str(tmp_path), check=True)

    py_f = tmp_path / "engine.py"
    py_f.write_text("def simple(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    java_f = tmp_path / "Logic.java"
    java_f.write_text(
        "public class Logic {\n"
        "    public int branchy(int x, boolean a, boolean b) {\n"
        "        if (x > 0 && a) {\n"
        "            for (int i = 0; i < x; i++) {\n"
        "                if (b || i == 3) return i;\n"
        "            }\n"
        "        }\n"
        "        return 0;\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    # 1. AST Complexity catches nested Java branches & Python complex function
    py_f.write_text(
        "def messy(a, b, c, d):\n"
        "    if a:\n"
        "        for i in range(b):\n"
        "            if c and d:\n"
        "                while i > 0:\n"
        "                    i -= 1\n"
        "    return 1\n",
        encoding="utf-8",
    )
    rep = CodeComplexityAnalyzer(tmp_path).analyze_repo(max_cc=4)
    assert rep.passed is False
    assert rep.functions_scanned == 2
    by_name = {f.qual_name: f for f in rep.top_complex}
    assert by_name["messy"].cyclomatic >= 5 and by_name["messy"].max_nesting >= 4
    assert by_name["Logic.branchy"].cyclomatic >= 5

    cli_cc = CliRunner().invoke(app, ["check-complexity", str(tmp_path), "--max-cc", "4"])
    assert cli_cc.exit_code == 1 and "**FAIL**" in cli_cc.output

    # 2. Patch Hygiene catches breakpoint(), print(), tab indent, and merge conflict marker ONLY on added lines
    bad_diff = (
        "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,6 @@\n"
        " def run():\n"
        "+\tprint('debug')\n"
        "+    breakpoint()\n"
        "+<<<<<<< HEAD\n"
        "+    return 1   \n"
    )
    hy = PatchHygieneChecker().scan_diff(bad_diff, strict_warnings=True)
    assert hy.clean is False
    rules = {i.rule for i in hy.issues}
    assert {"PYTHON_TAB_INDENT", "DEBUG_PRINT_PY", "DEBUG_BREAKPOINT", "MERGE_CONFLICT_MARKER", "TRAILING_WHITESPACE"}.issubset(rules)

    # Clean diff passes strictly
    good_diff = "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n def run():\n-    return 0\n+    return 1\n"
    assert PatchHygieneChecker().scan_diff(good_diff, strict_warnings=True).clean is True
