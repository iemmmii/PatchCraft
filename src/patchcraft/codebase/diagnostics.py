from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DiagnosticIssue:
    file_path: str
    line: int
    message: str
    severity: str = "ERROR"


def check_python_syntax(file_path: Path | str) -> list[DiagnosticIssue]:
    """Fast stdlib syntax check for Python files (zero external LSP dependency)."""
    path = Path(file_path)
    if not path.is_file() or path.suffix.lower() != ".py":
        return []
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        ast.parse(source, filename=str(path))
        return []
    except SyntaxError as exc:
        return [
            DiagnosticIssue(
                file_path=str(path),
                line=exc.lineno or 1,
                message=exc.msg or str(exc),
                severity="ERROR",
            )
        ]


def format_diagnostics(issues: list[DiagnosticIssue]) -> str:
    if not issues:
        return ""
    lines = ["[DIAGNOSTIC WARNINGS]"]
    for issue in issues:
        lines.append(f"- {issue.severity} {issue.file_path}:{issue.line}: {issue.message}")
    return "\n".join(lines)
