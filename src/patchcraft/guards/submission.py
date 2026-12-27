from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

from patchcraft.codebase.diagnostics import check_syntax
from patchcraft.eval.verifier import is_test_path, parse_diff_stats
from patchcraft.guards.patch_security import FindingSeverity, PatchSecurityScanner


class SubmissionGuardConfig(BaseModel):
    """Configuration for pre-submission workspace self-audit inside PatchCraftAgent."""

    enabled: bool = False
    disallow_test_edits: bool = True
    check_python_syntax: bool = True
    require_non_empty_diff: bool = False
    max_diff_churn_lines: int = Field(default=0, ge=0)
    block_critical_security_findings: bool = True


class SubmissionVerdict(BaseModel):
    allowed: bool
    issues: list[str] = Field(default_factory=list)
    touched_files: list[str] = Field(default_factory=list)

    def to_feedback_message(self) -> str:
        bullet_list = "\n".join(f"- {issue}" for issue in self.issues)
        return (
            "[SUBMISSION GUARD BLOCKED] Premature submission intercepted before exiting:\n"
            f"{bullet_list}\n"
            "Fix the issue(s) above, re-verify tests, and submit again."
        )


class SubmissionGuard:
    """Validates workspace edits before allowing PatchCraftAgent to accept COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT."""

    def __init__(self, workspace_root: Path | str, config: SubmissionGuardConfig | None = None) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.config = config or SubmissionGuardConfig(enabled=True)

    _IGNORED_PATH_PARTS = frozenset(
        {
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            ".patchcraft_backups",
            ".patchcraft_outputs",
            "node_modules",
        }
    )

    @classmethod
    def _is_ignored_artifact(cls, norm_path: str) -> bool:
        parts = [p for p in norm_path.rstrip("/").split("/") if p]
        if any(p in cls._IGNORED_PATH_PARTS or p.startswith(".patchcraft_") for p in parts):
            return True
        return norm_path.endswith((".pyc", ".pyo", ".class"))

    def _detect_touched_files(self) -> list[str]:
        if (self.workspace_root / ".git").exists():
            res = subprocess.run(
                ["git", "status", "--porcelain", "-uall"],
                cwd=str(self.workspace_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if res.returncode == 0:
                files: list[str] = []
                for line in res.stdout.splitlines():
                    if len(line) >= 4:
                        rel = line[3:].strip().strip('"')
                        if " -> " in rel:
                            rel = rel.split(" -> ", 1)[1].strip().strip('"')
                        norm = rel.replace("\\", "/")
                        if not self._is_ignored_artifact(norm):
                            files.append(norm)
                return files

        # Non-git fallback: scan Python files directly in workspace root
        py_files: list[str] = []
        for p in self.workspace_root.rglob("*.py"):
            rel = p.relative_to(self.workspace_root).as_posix()
            if "__pycache__" not in rel.split("/") and ".venv" not in rel.split("/"):
                py_files.append(rel)
        return sorted(py_files)

    def validate(self) -> SubmissionVerdict:
        if not self.config.enabled:
            return SubmissionVerdict(allowed=True)

        touched = self._detect_touched_files()
        issues: list[str] = []

        if self.config.require_non_empty_diff and not touched:
            issues.append("No modified files detected in workspace; expected a code fix before submitting.")

        if self.config.disallow_test_edits:
            bad_tests = [f for f in touched if is_test_path(f)]
            if bad_tests:
                issues.append(f"Disallowed edits to test file(s): {', '.join(bad_tests)}. Revert test changes.")

        if self.config.check_python_syntax:
            for rel in touched:
                abs_path = self.workspace_root / rel
                if not abs_path.is_file():
                    continue
                diags = check_syntax(abs_path)
                for diag in diags:
                    issues.append(f"Syntax error in {rel}:{diag.line}: {diag.message}")

        if (self.config.max_diff_churn_lines > 0 or self.config.block_critical_security_findings) and (
            self.workspace_root / ".git"
        ).exists():
            diff_proc = subprocess.run(
                ["git", "diff"],
                cwd=str(self.workspace_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if diff_proc.returncode == 0 and diff_proc.stdout.strip():
                if self.config.max_diff_churn_lines > 0:
                    _, added, deleted = parse_diff_stats(diff_proc.stdout)
                    churn = added + deleted
                    if churn > self.config.max_diff_churn_lines:
                        issues.append(
                            f"Diff churn ({churn} lines: +{added}/-{deleted}) exceeds max_diff_churn_lines="
                            f"{self.config.max_diff_churn_lines}. Keep the fix minimal and surgical."
                        )
                if self.config.block_critical_security_findings:
                    sec_report = PatchSecurityScanner().scan_diff(diff_proc.stdout)
                    for finding in sec_report.findings:
                        if finding.severity in (FindingSeverity.CRITICAL, FindingSeverity.HIGH):
                            issues.append(
                                f"Security finding [{finding.severity.value}/{finding.rule_id}] at "
                                f"{finding.file_path}:{finding.line}: {finding.message}"
                            )

        return SubmissionVerdict(
            allowed=len(issues) == 0,
            issues=issues,
            touched_files=touched,
        )
