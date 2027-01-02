from __future__ import annotations

import subprocess
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.guards import ApiBreakingChangeDetector
from patchcraft.tools.native_tools import NativeToolSchemaRegistry


def test_api_breaking_change_detector_catches_breaks_and_allows_optional_param_evolution(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@test.local"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=str(tmp_path), check=True)

    api_py = tmp_path / "service.py"
    api_py.write_text(
        "def compute_quote(amount: float, currency: str = 'USD') -> float:\n"
        "    return amount\n\n"
        "def _private_helper(x: int) -> int:\n"
        "    return x\n",
        encoding="utf-8",
    )
    svc_java = tmp_path / "OrderSvc.java"
    svc_java.write_text(
        "public class OrderSvc {\n"
        "    public int quote(int cents) { return cents; }\n"
        "    private int helper(int x) { return x; }\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init public api"], cwd=str(tmp_path), check=True, capture_output=True)

    # 1. Backwards-compatible change: add optional default arg & remove private helper -> CLEAN!
    api_py.write_text(
        "def compute_quote(amount: float, currency: str = 'USD', *, tax_free: bool = False) -> float:\n"
        "    return amount\n",
        encoding="utf-8",
    )
    ok_rep = ApiBreakingChangeDetector().check_working_tree(tmp_path)
    assert ok_rep.clean is True
    assert ok_rep.compatible_changes == 1

    # 2. Breaking changes: add new REQUIRED param in Python + change Java public signature -> BREAKING!
    api_py.write_text(
        "def compute_quote(amount: float, region: str, currency: str = 'USD') -> float:\n"
        "    return amount\n",
        encoding="utf-8",
    )
    svc_java.write_text(
        "public class OrderSvc {\n"
        "    public int quote(long cents) { return (int) cents; }\n"
        "}\n",
        encoding="utf-8",
    )
    bad_rep = ApiBreakingChangeDetector().check_working_tree(tmp_path)
    assert bad_rep.clean is False
    kinds = {f.kind for f in bad_rep.findings}
    assert "REQUIRED_PARAM_ADDED" in kinds
    assert "SIGNATURE_TYPE_CHANGED" in kinds

    reg = NativeToolSchemaRegistry()
    assert reg.has_tool("check_breaking_changes")
    assert reg.translate_to_action("check_breaking_changes", {})["command"] == "patchcraft-check-breaking HEAD"

    cli_fail = CliRunner().invoke(app, ["check-breaking", str(tmp_path)])
    assert cli_fail.exit_code == 1 and "**BREAKING**" in cli_fail.output
