from __future__ import annotations

import subprocess
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.guards import SubmissionGuard, SubmissionGuardConfig
from patchcraft.guards.patch_security import FindingSeverity, PatchSecurityScanner


def test_patch_security_scanner_flags_added_secrets_and_sinks_but_ignores_removed_lines(tmp_path: Path) -> None:
    # Removed line has an old secret (cleaning it up must NOT trigger a finding!)
    # Added lines have a leaked API key, eval(), and breakpoint()
    sample_diff = """\
diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1,3 +1,6 @@
-OLD_KEY = "sk-REMOVED01234567890123456789"
+API_TOKEN = "sk-LEAKED012345678901234567890"
+def run(expr: str):
+    breakpoint()
+    return eval(expr)
"""
    report = PatchSecurityScanner().scan_diff(sample_diff)
    assert report.clean is False
    rule_ids = {f.rule_id for f in report.findings}
    assert "SECRET_API_KEY" in rule_ids
    assert "PY_CODE_EXECUTION" in rule_ids
    assert "DEBUG_BREAKPOINT" in rule_ids
    assert report.critical_count == 1
    assert report.high_count == 1
    assert all(f.severity in set(FindingSeverity) for f in report.findings)
    # Audit fix #1: SECRET findings MUST redact raw secret material in snippet
    secret_finding = next(f for f in report.findings if f.rule_id == "SECRET_API_KEY")
    assert secret_finding.snippet == "[REDACTED SECRET]"
    assert "sk-LEAKED" not in secret_finding.snippet

    # Audit fix #1b: method calls like regex.exec(line) and comments about eval() must NOT false-positive
    safe_diff = """\
diff --git a/parser.ts b/parser.ts
--- a/parser.ts
+++ b/parser.ts
@@ -1,2 +1,4 @@
+// Do not use eval() in production parsers
+const match = pattern.exec(inputLine);
"""
    safe_report = PatchSecurityScanner().scan_diff(safe_diff)
    assert safe_report.clean is True, f"Unexpected false positive: {safe_report.findings}"

    patch_file = tmp_path / "bad.patch"
    patch_file.write_text(sample_diff, encoding="utf-8")
    cli_bad = CliRunner().invoke(app, ["scan-patch", str(patch_file)])
    assert cli_bad.exit_code == 1
    assert "SECRET_API_KEY" in cli_bad.stdout

    clean_diff = """\
diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1,2 +1,2 @@
-return a - b
+return a + b
"""
    clean_file = tmp_path / "good.patch"
    clean_file.write_text(clean_diff, encoding="utf-8")
    cli_good = CliRunner().invoke(app, ["scan-patch", str(clean_file)])
    assert cli_good.exit_code == 0
    assert "CLEAN" in cli_good.stdout


def test_submission_guard_blocks_hardcoded_secret_or_eval_before_submit(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@patchcraft.dev"], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "config", "user.name", "PC"], cwd=str(tmp_path), check=True)

    f = tmp_path / "service.py"
    f.write_text("def handle(x: str) -> str:\n    return x\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    f.write_text("def handle(x: str) -> str:\n    return str(eval(x))\n", encoding="utf-8")
    verdict = SubmissionGuard(tmp_path, SubmissionGuardConfig(enabled=True)).validate()
    assert verdict.allowed is False
    assert any("PY_CODE_EXECUTION" in issue for issue in verdict.issues)
